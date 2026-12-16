#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/chat_dialect.hpp"
#include "src/cli/serve/chat_internal.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/quote_tracker.hpp"
#include "src/cli/serve/response_format.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/utf8.hpp"
#include "src/models/deepseek_v4_flash/chat_template.hpp"
#include "src/models/deepseek_v4_flash/tool_calls.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace mbufo::server::chat_internal {
bool IsKnownRole(std::string_view role) {
  return role == "system" || role == "developer" || role == "user" ||
         role == "assistant" || role == "tool";
}

tokenization::ChatRole ParseRole(std::string_view role) {
  if (role == "system") {
    return tokenization::ChatRole::kSystem;
  }
  if (role == "developer") {
    return tokenization::ChatRole::kDeveloper;
  }
  if (role == "assistant") {
    return tokenization::ChatRole::kAssistant;
  }
  if (role == "tool") {
    return tokenization::ChatRole::kTool;
  }
  return tokenization::ChatRole::kUser;
}

bool ParseContent(const json::Value* content,
                  tokenization::ChatMessage* message,
                  core::ImageReadBudget& budget, std::string* error) {
  auto* output = &message->content;
  if (content == nullptr || content->is_null()) {
    return true;
  }
  if (content->is_string()) {
    *output = content->get_str();
    return true;
  }
  if (!content->is_array()) {
    *error = "message content must be a string, null, or content-part array";
    return false;
  }

  for (const auto& part : content->items()) {
    if (!part.is_object()) {
      *error = "message content parts must be objects";
      return false;
    }
    const std::string type = part.member_str("type", "text");
    if (type == "image_url") {
      const auto* image = part.find("image_url");
      const auto* url =
          image != nullptr && image->is_object() ? image->find("url") : nullptr;
      if ((message->role != tokenization::ChatRole::kUser &&
           message->role != tokenization::ChatRole::kTool) ||
          url == nullptr || !url->is_string()) {
        *error = "image_url requires a user or tool message and a string URL";
        return false;
      }
      // Resolution is model-owned. The standard detail values are accepted
      // and all behave as 'auto', since clients such as Codex always send
      // one; anything else is still a malformed request.
      const auto* detail = image->find("detail");
      if (detail != nullptr &&
          (!detail->is_string() ||
           (detail->get_str() != "auto" && detail->get_str() != "low" &&
            detail->get_str() != "high" && detail->get_str() != "original"))) {
        *error = "image_url.detail must be 'auto', 'low', 'high' or 'original'";
        return false;
      }
      try {
        message->images.push_back(
            {output->size(), std::make_shared<const std::vector<std::uint8_t>>(
                                 core::ReadImageUrl(url->get_str(), budget))});
      } catch (const std::exception& exception) {
        *error = exception.what();
        return false;
      }
      continue;
    }
    if (type != "text" && type != "input_text") {
      *error = "message content parts must use text or image_url";
      return false;
    }
    const json::Value* text = part.find("text");
    if (text == nullptr || !text->is_string()) {
      *error = "text message content parts require a string 'text'";
      return false;
    }
    output->append(text->get_str());
  }
  return true;
}

// Declared names reach Qwen and DeepSeek unescaped inside "<function=NAME>"
// and "name=\"NAME\"", so the characters that frame a call
// are excluded. The dots, colons and slashes that agent harnesses give bridged
// tool names are data and are kept. Non-ASCII bytes are excluded as well: a
// name is placed in a prompt the model reads and in operator logs, where
// confusable and invisible characters buy a client nothing.
// Historical names reach the same renderers unchanged; they describe past
// output and do not declare a tool the model is allowed to call now.
constexpr std::string_view kToolNameRule =
    "function names require 1-64 printable ASCII characters other than "
    "spaces, '<', '>', '\"' and '\\'";

bool RenderableToolName(std::string_view name) {
  return !name.empty() && name.size() <= 64 &&
         std::ranges::none_of(name, [](unsigned char c) {
           return c <= 0x20 || c >= 0x7F || c == '<' || c == '>' || c == '"' ||
                  c == '\\';
         });
}

bool ParseArguments(std::string_view arguments,
                    std::vector<tokenization::ChatMessage::ToolArgument>* out,
                    std::string* error) {
  json::Value parsed;
  try {
    parsed = json::parse(arguments);
  } catch (const std::exception& exception) {
    *error =
        std::string("tool arguments are not valid JSON: ") + exception.what();
    return false;
  }
  if (!parsed.is_object()) {
    *error = "tool arguments must encode a JSON object";
    return false;
  }
  // Render typed values as the reference chat templates' tojson does (and as
  // llama.cpp's Jinja runtime does), so a replayed call matches the tokens
  // the model generated and its continuation checkpoint is reused.
  for (const auto& [name, value] : parsed.members()) {
    out->push_back({
        .name = name,
        .value = value.is_string() ? value.get_str() : value.tojson(),
        .is_string = value.is_string(),
    });
  }
  return true;
}

bool ParseHistoricalFunction(const json::Value& function,
                             tokenization::ChatMessage::ToolCall* call,
                             std::string* error) {
  const auto* name = function.find("name");
  const auto* arguments = function.find("arguments");
  if (!name || !name->is_string() || name->str().empty() || !arguments ||
      !arguments->is_string()) {
    *error =
        "historical function calls require a non-empty name and string "
        "arguments";
    return false;
  }
  // History is a record, not a declaration of a tool the model may call now.
  // Preserve names as llama.cpp common/chat.cpp does at
  // f1cee9941b0e843ea260bf8dd9a090fbd9711b6a. NUL cannot pass through the
  // DeepSeek tokenizer's C-string interface.
  if (name->str().find('\0') != std::string::npos) {
    *error = "historical function names cannot contain NUL";
    return false;
  }
  call->name = name->str();
  return ParseArguments(arguments->str(), &call->arguments, error);
}

// --- Consecutive repeated-history washing ---------------------------------
// Identical consecutive history carries no information beyond its count, but
// a non-thinking model reads a long run of the same tool call + result as a
// pattern to continue (observed in production: one identical bash call and
// result repeated 2134 times consecutively). Collapsing each run to its
// first unit, with a count note appended to that unit, removes the attractor
// while keeping tool call/result pairing intact. Only CONSECUTIVE repeats
// collapse (including a verbatim two-step A-B-A-B cycle); the same call
// at distant points may be legitimate. Signatures ignore per-call ids,
// argument key order, description labels, and trailing whitespace.
// System and
// developer turns and image-bearing messages are never collapsed. A run
// reaching the end of the history keeps its last unit so generation framing
// is unchanged. Disable with MBUFO_DEDUP_REPEATED_HISTORY=0.
bool RepeatedHistoryDedupEnabled() {
  static const bool enabled = [] {
    const char* value = std::getenv("MBUFO_DEDUP_REPEATED_HISTORY");
    return value == nullptr || (std::string_view(value) != "0" &&
                                std::string_view(value) != "off" &&
                                std::string_view(value) != "false");
  }();
  return enabled;
}

void AppendSignatureField(std::string_view field, std::string* signature) {
  signature->append(std::to_string(field.size()));
  signature->push_back(':');
  signature->append(field);
  signature->push_back('\x1f');
}

std::string_view TrimmedSignatureView(std::string_view text) {
  while (!text.empty() && (text.back() == ' ' || text.back() == '\t' ||
                           text.back() == '\r' || text.back() == '\n')) {
    text.remove_suffix(1);
  }
  return text;
}

void AppendMessageSignature(const tokenization::ChatMessage& message,
                            std::string* signature) {
  AppendSignatureField(std::to_string(static_cast<int>(message.role)),
                       signature);
  AppendSignatureField(message.name, signature);
  AppendSignatureField(TrimmedSignatureView(message.content), signature);
  AppendSignatureField(message.framing_suffix, signature);
  AppendSignatureField(TrimmedSignatureView(message.thought), signature);
  // Per-call ids are identity, not content, and argument order is not
  // semantic, so neither participates in the signature.
  std::vector<std::size_t> calls(message.tool_calls.size());
  for (std::size_t i = 0; i < calls.size(); ++i)
    calls[i] = i;
  std::ranges::sort(calls, [&](std::size_t a, std::size_t b) {
    return message.tool_calls[a].name < message.tool_calls[b].name;
  });
  AppendSignatureField(std::to_string(calls.size()), signature);
  for (const std::size_t index : calls) {
    const auto& call = message.tool_calls[index];
    AppendSignatureField(call.name, signature);
    std::vector<std::size_t> args(call.arguments.size());
    for (std::size_t i = 0; i < args.size(); ++i)
      args[i] = i;
    std::ranges::sort(args, [&](std::size_t a, std::size_t b) {
      return call.arguments[a].name < call.arguments[b].name;
    });
    for (const std::size_t arg_index : args) {
      const auto& argument = call.arguments[arg_index];
      // A description argument is a harness label for the call, not its
      // semantics; relabeling attempts must not disguise a repeat.
      if (argument.name == "description")
        continue;
      AppendSignatureField(argument.name, signature);
      AppendSignatureField(argument.value, signature);
      AppendSignatureField(argument.is_string ? "s" : "r", signature);
    }
  }
}

void CollapseConsecutiveRepeatedHistory(
    std::vector<tokenization::ChatMessage>* messages,
    std::size_t* tail_repeat_count) {
  if (tail_repeat_count != nullptr)
    *tail_repeat_count = 0;
  std::size_t max_tail_repeats = 0;
  auto& history = *messages;
  if (history.size() < 2)
    return;
  struct Unit {
    std::size_t begin;
    std::size_t end;
    std::string signature;
    bool collapsible;
  };
  std::vector<Unit> units;
  for (std::size_t begin = 0; begin < history.size();) {
    std::size_t end = begin + 1;
    if (history[begin].role == tokenization::ChatRole::kAssistant &&
        !history[begin].tool_calls.empty()) {
      while (end < history.size() &&
             history[end].role == tokenization::ChatRole::kTool) {
        ++end;
      }
    }
    bool collapsible =
        history[begin].role != tokenization::ChatRole::kSystem &&
        history[begin].role != tokenization::ChatRole::kDeveloper;
    std::string signature;
    for (std::size_t i = begin; i < end; ++i) {
      if (!history[i].images.empty())
        collapsible = false;
      AppendMessageSignature(history[i], &signature);
    }
    units.push_back({begin, end, std::move(signature), collapsible});
    begin = end;
  }
  std::vector<char> keep(units.size(), 1);
  bool removed_any = false;
  auto append_note = [&](std::size_t unit, std::size_t removed) {
    history[units[unit].end - 1].content +=
        "\n[Repeated consecutively " + std::to_string(removed) +
        " more time(s) in the original history; the duplicates were "
        "omitted by the server to break a repetition loop.]";
  };
  for (std::size_t begin = 0; begin < units.size();) {
    if (!units[begin].collapsible) {
      ++begin;
      continue;
    }
    // Period 1: the same unit back to back.
    std::size_t end = begin + 1;
    while (end < units.size() && units[end].collapsible &&
           units[end].signature == units[begin].signature) {
      ++end;
    }
    if (end - begin >= 2) {
      const bool at_end = end == units.size();
      if (at_end)
        max_tail_repeats = std::max(max_tail_repeats, end - begin);
      const std::size_t removed =
          at_end ? (end - begin - 2) : (end - begin - 1);
      if (removed > 0) {
        removed_any = true;
        for (std::size_t u = begin + 1; u < end; ++u) {
          if (at_end && u == end - 1)
            continue;
          keep[u] = 0;
        }
        append_note(begin, removed);
        if (at_end) {
          history[units[end - 1].end - 1].content +=
              (end - begin >= 4)
                  ? "\n[Server loop guard: tool calling has been paused for "
                    "this turn to break an infinite loop. Summarize what you "
                    "have found so far and answer the user directly.]"
                  : "\n[Server loop guard: this exact action already repeated; "
                    "do not repeat it again -- use a different command/tool or "
                    "answer directly.]";
        }
      }
      begin = end;
      continue;
    }
    // Period 2: two distinct units alternating verbatim (A B A B ...).
    // Requires at least two complete cycles; a lone A B A is preserved.
    if (begin + 3 < units.size() && units[begin + 1].collapsible &&
        units[begin + 2].collapsible && units[begin + 3].collapsible &&
        units[begin].signature != units[begin + 1].signature &&
        units[begin + 2].signature == units[begin].signature &&
        units[begin + 3].signature == units[begin + 1].signature) {
      std::size_t cycle_end = begin + 4;
      while (cycle_end + 1 < units.size() && units[cycle_end].collapsible &&
             units[cycle_end + 1].collapsible &&
             units[cycle_end].signature == units[begin].signature &&
             units[cycle_end + 1].signature == units[begin + 1].signature) {
        cycle_end += 2;
      }
      const bool partial = cycle_end < units.size() &&
                           units[cycle_end].collapsible &&
                           units[cycle_end].signature == units[begin].signature;
      const std::size_t segment_end = cycle_end + (partial ? 1 : 0);
      const bool at_end = segment_end == units.size();
      const std::size_t cycles = (segment_end - begin) / 2;
      std::size_t keep_from = segment_end;
      if (at_end && cycles >= 2) {
        max_tail_repeats = std::max(max_tail_repeats, cycles);
        keep_from = segment_end - (partial ? 1 : 2);
      } else if (partial) {
        keep_from = segment_end - 1;
      }
      const std::size_t removed_cycles =
          cycles - 1 - (at_end && cycles >= 2 ? 1 : 0);
      if (removed_cycles > 0) {
        removed_any = true;
        for (std::size_t u = begin + 2; u < keep_from; ++u) {
          keep[u] = 0;
        }
        append_note(begin + 1, removed_cycles);
      }
      begin = segment_end;
      continue;
    }
    ++begin;
  }
  // Also catch interleaved / bouncing loops (e.g. A -> B -> C -> A -> B -> A)
  // in the recent 10-unit tail window.
  {
    const std::size_t window_begin =
        units.size() > 10 ? units.size() - 10 : 0;
    std::size_t window_max = 0;
    for (std::size_t i = window_begin; i < units.size(); ++i) {
      if (!units[i].collapsible)
        continue;
      std::size_t count = 1;
      for (std::size_t j = i + 1; j < units.size(); ++j) {
        if (units[j].collapsible && units[j].signature == units[i].signature)
          ++count;
      }
      if (count > window_max)
        window_max = count;
    }
    if (window_max >= 3 && !removed_any) {
      history[units.back().end - 1].content +=
          (window_max >= 4)
              ? "\n[Server loop guard: tool calling has been paused for this "
                "turn to break an infinite loop. Summarize what you have found "
                "so far and answer the user directly.]"
              : "\n[Server loop guard: an identical action has repeated " +
                    std::to_string(window_max) +
                    " times in recent turns; do not repeat it again -- use a "
                    "different tool/command or answer directly.]";
    }
    max_tail_repeats = std::max(max_tail_repeats, window_max);
  }
  if (tail_repeat_count != nullptr)
    *tail_repeat_count = max_tail_repeats;
  if (!removed_any)
    return;
  std::vector<tokenization::ChatMessage> kept;
  kept.reserve(history.size());
  for (std::size_t u = 0; u < units.size(); ++u) {
    if (!keep[u])
      continue;
    for (std::size_t i = units[u].begin; i < units[u].end; ++i) {
      kept.push_back(std::move(history[i]));
    }
  }
  history = std::move(kept);
}

bool ParseMessage(const json::Value& value, tokenization::ChatMessage* message,
                  core::ImageReadBudget& budget, std::string* error) {
  if (!value.is_object()) {
    *error = "each message must be an object";
    return false;
  }
  const std::string role = value.member_str("role");
  if (!IsKnownRole(role)) {
    *error = "message role must be system, developer, user, assistant, or tool";
    return false;
  }
  message->role = ParseRole(role);
  message->name = value.member_str("name");
  message->tool_call_id = value.member_str("tool_call_id");
  if (!ParseContent(value.find("content"), message, budget, error)) {
    return false;
  }
  if (const json::Value* reasoning = value.find("reasoning_content");
      reasoning != nullptr && !reasoning->is_null()) {
    if (message->role != tokenization::ChatRole::kAssistant ||
        !reasoning->is_string()) {
      *error =
          "'reasoning_content' is only valid as a string on assistant "
          "messages";
      return false;
    }
    message->thought = reasoning->get_str();
  }

  const json::Value* tool_calls = value.find("tool_calls");
  if (tool_calls == nullptr) {
    return true;
  }
  if (message->role != tokenization::ChatRole::kAssistant ||
      !tool_calls->is_array()) {
    *error = "'tool_calls' is only valid as an array on assistant messages";
    return false;
  }
  for (const auto& item : tool_calls->items()) {
    if (!item.is_object() ||
        item.member_str("type", "function") != "function") {
      *error = "only function tool calls are supported";
      return false;
    }
    const json::Value* function = item.find("function");
    if (function == nullptr || !function->is_object()) {
      *error = "assistant tool calls require a function object";
      return false;
    }
    tokenization::ChatMessage::ToolCall call;
    call.id = item.member_str("id");
    if (!ParseHistoricalFunction(*function, &call, error))
      return false;
    message->tool_calls.push_back(std::move(call));
  }
  return true;
}

bool ParseTools(const json::Value* tools,
                std::vector<tokenization::ChatTool>* output, std::string* error,
                bool allow_non_function) {
  if (tools == nullptr || tools->is_null()) {
    return true;
  }
  if (!tools->is_array()) {
    *error = "'tools' must be an array";
    return false;
  }
  for (const auto& item : tools->items()) {
    if (!item.is_object()) {
      *error = "'tools' entries must be objects";
      return false;
    }
    if (allow_non_function && item.member_str("type") == "namespace") {
      // A Responses namespace only groups client-executed function tools for
      // organization; calls replay by the plain function name. Flatten the
      // nested functions and let the uniqueness check reject ambiguous
      // namespaces. Nested hosted tools skip like top-level hosted types.
      const auto* nested = item.find("tools");
      if (nested == nullptr || !nested->is_array()) {
        *error = "namespace tools require a tools array";
        return false;
      }
      if (!ParseTools(nested, output, error, allow_non_function))
        return false;
      continue;
    }
    if (item.member_str("type") != "function") {
      // The Responses API declares hosted tool types (web_search, file_search,
      // code_interpreter, mcp, ...) that only the provider can execute.
      // Skip them so the request still reaches the function tools the model can
      // call; Chat Completions declares only functions and keeps its contract.
      if (allow_non_function)
        continue;
      *error = "only function tools are supported";
      return false;
    }

    const json::Value* function = item.find("function");
    if (function != nullptr && !function->is_object()) {
      *error = "'function' must be an object";
      return false;
    }
    const json::Value* src = function != nullptr ? function : &item;
    if (const auto* strict = src->find("strict");
        strict && !strict->is_null() && !strict->is_bool()) {
      *error = "function strict must be a boolean or null";
      return false;
    }
    // OpenAI uses "parameters"; some agent clients send parametersJsonSchema.
    const json::Value* params_src = src->find("parameters");
    if (params_src == nullptr || params_src->is_null()) {
      params_src = src->find("parametersJsonSchema");
    }

    tokenization::ChatTool tool;
    tool.name = src->member_str("name");
    tool.description = src->member_str("description");
    if (!RenderableToolName(tool.name)) {
      *error = std::string(kToolNameRule);
      return false;
    }
    if (std::ranges::any_of(*output, [&](const auto& previous) {
          return previous.name == tool.name;
        })) {
      *error = "function names must be unique";
      return false;
    }
    if (params_src != nullptr && !params_src->is_null() &&
        !params_src->is_object()) {
      *error = "function tools require an object parameters schema";
      return false;
    }
    // Preserve nested definitions and their field order. For flat tools, move
    // the complete function body (including strict) under "function".
    json::Value function_obj = json::Value::object();
    for (const auto& [key, value] : src->members()) {
      if (key == "parametersJsonSchema" ||
          (function == nullptr && key == "type")) {
        continue;
      }
      function_obj.append_member(key, value);
    }
    function_obj["parameters"] =
        params_src != nullptr && params_src->is_object()
            ? *params_src
            : json::Value::object();
    if (const auto* strict = function_obj.find("strict");
        strict && strict->as_bool()) {
      // Omitting parameters defines a function with no arguments.
      if (!params_src || params_src->is_null())
        function_obj["parameters"] = json::parse(
            R"({"type":"object","properties":{},"required":[],"additionalProperties":false})");
      try {
        sampling::JsonConstraint::Compile(*function_obj.find("parameters"),
                                          true);
      } catch (const std::exception& exception) {
        *error = exception.what();
        return false;
      }
    }
    tool.parameters_json = function_obj.find("parameters")->dump();
    json::Value definition = function != nullptr ? item : json::Value::object();
    definition["type"] = "function";
    definition["function"] = std::move(function_obj);
    tool.definition_json = definition.dump();
    // Counted per flattened function, so namespace recursion cannot exceed
    // the cap by ordering hosted-adjacent entries around a full namespace.
    if (output->size() >= 128) {
      *error = "'tools' supports at most 128 functions";
      return false;
    }
    output->push_back(std::move(tool));
  }
  return true;
}

bool ParseToolChoice(const json::Value* value, ParsedChatRequest* request,
                     std::string* error) {
  if (value == nullptr || value->is_null()) {
    return true;
  }
  if (value->is_string()) {
    const std::string choice = value->get_str();
    request->chat.forced_tool_name.clear();
    if (choice == "auto") {
      request->chat.tool_choice = ChatRequest::ToolChoice::kAuto;
      return true;
    }
    if (choice == "none") {
      request->chat.tool_choice = ChatRequest::ToolChoice::kNone;
      return true;
    }
    if (choice == "required") {
      request->chat.tool_choice = ChatRequest::ToolChoice::kRequired;
      return true;
    }
  }
  if (value->is_object() && value->member_str("type") == "function") {
    const auto* function = value->find("function");
    const auto name =
        function ? function->member_str("name") : value->member_str("name");
    auto& tools = request->chat.tools;
    const auto found = std::ranges::find_if(
        tools, [&](const auto& tool) { return tool.name == name; });
    if (found != tools.end()) {
      auto tool = *found;
      tools = {std::move(tool)};
      request->chat.tool_choice = ChatRequest::ToolChoice::kRequired;
      request->chat.forced_tool_name = name;
      return true;
    }
    *error = "'tool_choice' must name a declared function";
    return false;
  }
  *error = "'tool_choice' must be auto, none, required, or a declared function";
  return false;
}

bool AssignReasoningEnabled(ReasoningOptions* options, bool enabled,
                            std::string* error) {
  if (options->enabled.has_value() && *options->enabled != enabled) {
    *error = "reasoning controls disagree about whether thinking is enabled";
    return false;
  }
  options->enabled = enabled;
  return true;
}

bool AssignReasoningEffort(ReasoningOptions* options, std::string_view value,
                           std::string* error, bool enable_thinking) {
  if (value == "off" || value == "none") {
    return AssignReasoningEnabled(options, false, error);
  }
  const auto effort = ParseReasoningEffortName(value);
  if (!effort.has_value()) {
    *error =
        "reasoning_effort must be none, minimal, low, medium, high, xhigh, or "
        "max";
    return false;
  }
  if (options->effort.has_value() && options->effort != effort) {
    *error = "top-level and chat_template_kwargs reasoning_effort disagree";
    return false;
  }
  options->effort = effort;
  return !enable_thinking || AssignReasoningEnabled(options, true, error);
}

bool ParseReasoningOptions(const json::Value& body, ReasoningOptions* options,
                           std::string* error) {
  if (const json::Value* thinking = body.find("thinking")) {
    if (!thinking->is_object()) {
      *error = "'thinking' must be an object";
      return false;
    }
    const json::Value* type = thinking->find("type");
    if (type == nullptr || !type->is_string()) {
      *error = "'thinking.type' must be enabled or disabled";
      return false;
    }
    const std::string value = type->get_str();
    if (value != "enabled" && value != "disabled") {
      *error = "'thinking.type' must be enabled or disabled";
      return false;
    }
    if (!AssignReasoningEnabled(options, value == "enabled", error)) {
      return false;
    }
  }

  if (const json::Value* effort = body.find("reasoning_effort");
      effort != nullptr && !effort->is_null()) {
    if (!effort->is_string() ||
        !AssignReasoningEffort(options, effort->get_str(), error)) {
      if (error->empty()) {
        *error = "'reasoning_effort' must be a string";
      }
      return false;
    }
  }

  const json::Value* kwargs = body.find("chat_template_kwargs");
  if (kwargs == nullptr) {
    return true;
  }
  if (!kwargs->is_object()) {
    *error = "'chat_template_kwargs' must be an object";
    return false;
  }
  if (const json::Value* enabled = kwargs->find("enable_thinking")) {
    if (!enabled->is_bool() ||
        !AssignReasoningEnabled(options, enabled->as_bool(), error)) {
      if (error->empty()) {
        *error = "'chat_template_kwargs.enable_thinking' must be a boolean";
      }
      return false;
    }
  }
  if (const json::Value* mode = kwargs->find("thinking_mode")) {
    if (!mode->is_string()) {
      *error = "'chat_template_kwargs.thinking_mode' must be a string";
      return false;
    }
    const std::string value = mode->get_str();
    if (value != "auto") {
      const bool enabled = value == "thinking" || value == "on";
      if ((!enabled && value != "chat" && value != "off" && value != "none") ||
          !AssignReasoningEnabled(options, enabled, error)) {
        if (error->empty()) {
          *error =
              "'chat_template_kwargs.thinking_mode' must be auto, thinking, "
              "or chat";
        }
        return false;
      }
    }
  }
  if (const json::Value* effort = kwargs->find("reasoning_effort")) {
    if (!effort->is_string() ||
        !AssignReasoningEffort(options, effort->get_str(), error,
                               options->enabled.value_or(true))) {
      if (error->empty()) {
        *error = "'chat_template_kwargs.reasoning_effort' must be a string";
      }
      return false;
    }
  }
  if (const json::Value* preserve = kwargs->find("preserve_thinking")) {
    if (!preserve->is_bool()) {
      *error = "'chat_template_kwargs.preserve_thinking' must be a boolean";
      return false;
    }
    options->preserve_thinking = preserve->as_bool();
  }
  return true;
}

// Match llama.cpp's canonical field and its older compatibility spelling.
// An explicit canonical value takes precedence; -1 keeps the server default.
std::optional<HttpResponse> ParseReasoningBudget(const json::Value& body,
                                                 ReasoningOptions* options) {
  const char* field = "reasoning_budget_tokens";
  const auto* budget = body.find(field);
  if (budget == nullptr || budget->is_null()) {
    field = "thinking_budget_tokens";
    budget = body.find(field);
  }
  if (budget == nullptr || budget->is_null())
    return {};
  const double value = budget->is_number() ? budget->as_double() : -2.0;
  if (!std::isfinite(value) || value < -1.0 ||
      value > std::numeric_limits<std::int32_t>::max() ||
      std::floor(value) != value)
    return Error(400, "Bad Request",
                 "'" + std::string(field) +
                     "' must be an integer between -1 and 2147483647",
                 "invalid_reasoning");
  if (value >= 0.0)
    options->budget_tokens = static_cast<std::size_t>(value);
  return {};
}

std::optional<HttpResponse> ParseToolControls(const json::Value& body,
                                              ParsedChatRequest* output,
                                              bool nullable_parallel,
                                              bool allow_non_function) {
  std::string parse_error;
  if (!ParseTools(body.find("tools"), &output->chat.tools, &parse_error,
                  allow_non_function) ||
      !ParseToolChoice(body.find("tool_choice"), output, &parse_error)) {
    return Error(400, "Bad Request", std::move(parse_error), "invalid_tools");
  }
  if (output->chat.tool_choice == ChatRequest::ToolChoice::kRequired &&
      output->chat.tools.empty()) {
    return Error(400, "Bad Request",
                 "'tool_choice' cannot be required without tools",
                 "invalid_tool_choice");
  }
  if (const auto* parallel = body.find("parallel_tool_calls");
      parallel && !(nullable_parallel && parallel->is_null())) {
    if (!parallel->is_bool())
      return Error(400, "Bad Request",
                   "'parallel_tool_calls' must be a boolean", "invalid_tools");
    output->chat.parallel_tool_calls = parallel->as_bool();
  }
  if (const auto* choice = body.find("tool_choice");
      choice && choice->is_object())
    output->chat.parallel_tool_calls =
        false;  // Forced functions execute exactly once.
  output->chat.constrained_tools =
      !output->chat.tools.empty() &&
      output->chat.tool_choice != ChatRequest::ToolChoice::kNone;

  return {};
}

std::optional<HttpResponse> ParseRequest(const HttpRequest& request,
                                         TextGenerationBackend& backend,
                                         ParsedChatRequest* output) {
  json::Value body;
  try {
    body = json::parse(request.body);
  } catch (const std::exception& exception) {
    return Error(400, "Bad Request", exception.what(), "parse_error");
  }
  if (!body.is_object()) {
    return Error(400, "Bad Request", "request body must be a JSON object",
                 "invalid_body");
  }

  if (const auto* model = body.find("model");
      model != nullptr && !model->is_null() && !model->is_string()) {
    return Error(400, "Bad Request", "'model' must be a string",
                 "invalid_model");
  }
  output->model = body.member_str("model");
  if (output->model.empty()) {
    // No explicit selection: use the backend the router dispatched to (the
    // default model). Adopt its primary id so responses report it.
    output->model = backend.model_id();
  } else if (!backend.serves_model(output->model)) {
    return Error(404, "Not Found",
                 "model '" + output->model + "' is not served by this process",
                 "model_not_found");
  }

  try {
    output->chat.response_format =
        ParseResponseFormat(body.find("response_format"));
    if (output->chat.response_format) {
      if (const auto* specification =
              body.find("response_format")->find("json_schema"))
        output->chat.response_format_description =
            specification->member_str("description");
    }
  } catch (const std::exception& error) {
    return Error(400, "Bad Request", error.what(), "invalid_response_format");
  }
  output->chat.client_id = request.client_id;
  // As in llama-server, null keeps the default.
  if (const auto* cache_prompt = body.find("cache_prompt");
      cache_prompt != nullptr && !cache_prompt->is_null()) {
    if (!cache_prompt->is_bool()) {
      return Error(400, "Bad Request", "'cache_prompt' must be a boolean",
                   "invalid_cache_prompt");
    }
    output->chat.cache_prompt = cache_prompt->as_bool();
  }
  if (const auto* cache_capture = body.find("cache_capture");
      cache_capture != nullptr && !cache_capture->is_null()) {
    if (!cache_capture->is_bool()) {
      return Error(400, "Bad Request", "'cache_capture' must be a boolean",
                   "invalid_cache_capture");
    }
    output->chat.cache_capture = cache_capture->as_bool();
  }
  if (const auto error =
          ParseStopSequences(body.find("stop"), StopSequenceFormat::kOpenAi,
                             &output->chat.stop_sequences)) {
    return Error(400, "Bad Request", *error, "invalid_stop");
  }

  const json::Value* messages = body.find("messages");
  if (messages == nullptr || !messages->is_array() || messages->empty()) {
    return Error(400, "Bad Request", "'messages' must be a non-empty array",
                 "missing_messages");
  }
  core::ImageReadBudget image_budget;
  image_budget.remaining_bytes = request.image_budget_bytes;
  image_budget.accepts_images = backend.supports_images();
  for (const auto& item : messages->items()) {
    tokenization::ChatMessage message;
    std::string parse_error;
    if (!ParseMessage(item, &message, image_budget, &parse_error)) {
      return Error(400, "Bad Request", std::move(parse_error),
                   "invalid_messages");
    }
    output->chat.messages.push_back(std::move(message));
  }
  std::size_t tail_repeat_count = 0;
  if (RepeatedHistoryDedupEnabled()) {
    CollapseConsecutiveRepeatedHistory(&output->chat.messages,
                                       &tail_repeat_count);
  }

  if (auto error = ParseToolControls(body, output))
    return error;
  if (tail_repeat_count >= 4 && !output->chat.tools.empty() &&
      output->chat.tool_choice == ChatRequest::ToolChoice::kAuto) {
    // Circuit breaker: after 4 repeats in the tail window, pause tool calling
    // for this turn so the model answers the user directly instead of looping.
    output->chat.tool_choice = ChatRequest::ToolChoice::kNone;
    output->chat.constrained_tools = false;
  }
  std::string parse_error;

  if (!ParseReasoningOptions(body, &output->chat.reasoning, &parse_error)) {
    return Error(400, "Bad Request", std::move(parse_error),
                 "invalid_reasoning");
  }
  if (auto error = ParseReasoningBudget(body, &output->chat.reasoning))
    return error;
  if (const auto* kwargs = body.find("chat_template_kwargs")) {
    if (const auto* vision_id = kwargs->find("add_vision_id")) {
      if (!vision_id->is_bool())
        return Error(400, "Bad Request",
                     "'chat_template_kwargs.add_vision_id' must be a boolean",
                     "invalid_template_options");
      output->chat.add_vision_id = vision_id->as_bool();
    }
  }
  const ReasoningOptions defaults = backend.reasoning_defaults();
  // Resolve the request against the loaded model family's thinking contract:
  // unsupported off-switches fail fast, efforts collapse to native steps,
  // budgets clamp. The applied values travel with the parsed request for
  // per-response feedback.
  std::string resolve_error;
  if (!ResolveEffectiveReasoning(backend.reasoning_capability(),
                                 &output->chat.reasoning, defaults,
                                 &output->reasoning_applied, &resolve_error)) {
    return Error(400, "Bad Request", resolve_error, "invalid_reasoning");
  }

  if (const json::Value* stream = body.find("stream");
      stream != nullptr && !stream->is_null()) {
    if (!stream->is_bool()) {
      return Error(400, "Bad Request", "'stream' must be a boolean",
                   "invalid_stream");
    }
    output->stream = stream->as_bool();
  }
  if (const json::Value* progress = body.find("return_progress");
      progress != nullptr && !progress->is_null()) {
    if (!progress->is_bool()) {
      return Error(400, "Bad Request", "'return_progress' must be a boolean",
                   "invalid_return_progress");
    }
    output->chat.return_progress = progress->as_bool();
  }
  if (const json::Value* options = body.find("stream_options");
      options != nullptr && !options->is_null()) {
    if (!options->is_object()) {
      return Error(400, "Bad Request", "'stream_options' must be an object",
                   "invalid_stream_options");
    }
    if (const json::Value* include_usage = options->find("include_usage")) {
      if (!include_usage->is_bool()) {
        return Error(400, "Bad Request",
                     "'stream_options.include_usage' must be a boolean",
                     "invalid_stream_options");
      }
      output->include_usage = include_usage->as_bool();
    }
  }

  const char* max_tokens_field = "max_completion_tokens";
  const json::Value* max_tokens = body.find(max_tokens_field);
  if (max_tokens == nullptr || max_tokens->is_null()) {
    max_tokens_field = "max_tokens";
    max_tokens = body.find(max_tokens_field);
  }
  if (max_tokens != nullptr && !max_tokens->is_null()) {
    const double value =
        max_tokens->is_number() ? max_tokens->as_double() : 0.0;
    if (!max_tokens->is_number() || !std::isfinite(value) ||
        std::floor(value) != value || value < 1.0 ||
        value >
            static_cast<double>(std::numeric_limits<std::uint32_t>::max())) {
      return Error(
          400, "Bad Request",
          "'" + std::string(max_tokens_field) + "' must be a positive integer",
          "invalid_max_tokens");
    }
    output->max_tokens = max_tokens->as_size();
  }

  sampling::SamplingConfig parsed_sampling;
  if (const auto sampling_error = ParseSamplingConfig(
          body,
          backend.sampling_defaults().Resolve(output->chat.reasoning.enabled),
          &parsed_sampling)) {
    return Error(400, "Bad Request", sampling_error->message,
                 sampling_error->code.c_str());
  }
  if (tail_repeat_count >= 2 && parsed_sampling.temperature > 0.0F) {
    // Only relax sampling for this turn when a repetition loop is active at
    // the tail of history; normal turns keep the model preset untouched.
    parsed_sampling.temperature = std::max(parsed_sampling.temperature, 0.85F);
    parsed_sampling.top_p = std::max(parsed_sampling.top_p, 0.95F);
    if (parsed_sampling.top_k > 0) {
      parsed_sampling.top_k = std::max(parsed_sampling.top_k, 40);
    }
  }
  output->sampling = parsed_sampling;
  output->logprobs_count = parsed_sampling.logprobs;

  if (const json::Value* choices = body.find("n");
      choices != nullptr && !choices->is_null() &&
      (!choices->is_number() || choices->as_double() != 1.0)) {
    return Error(400, "Bad Request", "only n=1 is supported", "unsupported_n");
  }
  // Raw Completions owns the fixed-length benchmark contract. Rejecting the
  // field here keeps a harness from measuring silently shortened runs.
  if (const auto* value = body.find("ignore_eos");
      value != nullptr && !value->is_null()) {
    return Error(400, "Bad Request",
                 "request field 'ignore_eos' is not supported on this endpoint",
                 "unsupported_field");
  }
  for (const std::string_view unsupported :
       {"modalities", "audio"}) {
    if (const auto* value = body.find(std::string(unsupported));
        value != nullptr && !value->is_null()) {
      if ((unsupported == "modalities" && value->is_array() &&
           value->size() == 1 && value->items().front().is_string() &&
           value->items().front().str() == "text"))
        continue;
      return Error(
          400, "Bad Request",
          "request field '" + std::string(unsupported) + "' is not implemented",
          "unsupported_field");
    }
  }
  return std::nullopt;
}

// `value` without its trailing whitespace.

}  // namespace mbufo::server::chat_internal
