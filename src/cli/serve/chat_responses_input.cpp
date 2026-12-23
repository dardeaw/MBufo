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
#include "src/cli/serve/chat_streaming.hpp"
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

namespace mbufo::server {

using namespace chat_internal;
bool ParseOpenAiResponseMessage(const json::Value& item,
                                tokenization::ChatMessage* message,
                                core::ImageReadBudget& budget,
                                std::string* error) {
  auto converted = item;
  const auto kind = item.member_str("type");
  if (kind == "function_call" || kind == "function_call_output" ||
      kind == "custom_tool_call" || kind == "custom_tool_call_output") {
    const auto* id = item.find("call_id");
    if (!id || !id->is_string() || id->str().empty()) {
      *error = "function items require a nonempty call_id";
      return false;
    }
    if (kind == "function_call" || kind == "custom_tool_call") {
      tokenization::ChatMessage::ToolCall call;
      call.id = id->str();
      json::Value custom_function;
      const auto* function = &item;
      if (kind == "custom_tool_call") {
        const auto* input = item.find("input");
        if (!input || !input->is_string()) {
          *error = "historical custom tool calls require string input";
          return false;
        }
        // Custom calls carry one free-form input. Preserve it as literal
        // argument data in the model's native tool-history representation.
        auto arguments = json::Value::object();
        arguments["input"] = *input;
        custom_function = item;
        custom_function["arguments"] = arguments.dump();
        function = &custom_function;
      }
      if (!ParseHistoricalFunction(*function, &call, error))
        return false;
      message->role = tokenization::ChatRole::kAssistant;
      message->tool_calls.push_back(std::move(call));
      return true;
    }
    converted = json::Value::object();
    converted["role"] = "tool";
    converted["tool_call_id"] = id->str();
    const auto* output = item.find("output");
    if (!output || (!output->is_string() && !output->is_array())) {
      *error = "function output requires a string or content array";
      return false;
    }
    converted["content"] = *output;
  }
  if (const auto* parts = converted.find("content");
      parts && parts->is_array()) {
    auto content = json::Value::array();
    for (const auto& part : parts->items()) {
      auto value = part;
      const auto type = part.member_str("type");
      if (type == "input_image") {
        if (!part.find("image_url") || !part.find("image_url")->is_string() ||
            part.contains("file_id")) {
          *error = "input_image requires an image_url";
          return false;
        }
        value = json::Value::object();
        value["type"] = "image_url";
        value["image_url"] = json::Value::object();
        value["image_url"]["url"] = *part.find("image_url");
        if (const auto* detail = part.find("detail"))
          value["image_url"]["detail"] = *detail;
      } else if (type == "input_audio") {
        const auto* data = part.find("data");
        if (!data || !data->is_string()) {
          *error = "input_audio requires a string 'data'";
          return false;
        }
        value = json::Value::object();
        value["type"] = "input_audio";
        value["input_audio"] = json::Value::object();
        value["input_audio"]["data"] = *data;
        if (const auto* fmt = part.find("format"))
          value["input_audio"]["format"] = *fmt;
      } else if (type == "input_text" || type == "output_text")
        value["type"] = "text";
      else if (type != "text") {
        *error = "unsupported Responses input content type";
        return false;
      }
      content.push_back(std::move(value));
    }
    converted["content"] = std::move(content);
  }
  return ParseMessage(converted, message, budget, error);
}

std::optional<HttpResponse> ParseOpenAiResponseControls(const json::Value& body,
                                                        ChatRequest* chat) {
  ParsedChatRequest parsed;
  parsed.chat = *chat;
  // Responses declares host tools (namespace/web_search) that only OpenAI can
  // execute; skip them rather than reject the whole request.
  if (auto error = ParseToolControls(body, &parsed, true, true))
    return error;
  // Clients route namespaced calls by namespace and name, so keep the
  // namespace of each flattened function and echo it on its calls.
  // ParseToolControls has validated the namespace tools arrays.
  if (const auto* tools = body.find("tools"); tools && tools->is_array()) {
    for (const auto& item : tools->items()) {
      const auto name = item.member_str("name");
      if (item.member_str("type") != "namespace" || name.empty())
        continue;
      for (const auto& tool : item.find("tools")->items())
        if (tool.member_str("type") == "function")
          parsed.chat.tool_namespaces[tool.member_str("name")] = name;
    }
  }
  // Like llama.cpp, retain the supplied parameter schema when strict is
  // omitted or null. Promoting optional fields to required ones forces agents
  // to invent values. ParseToolControls still validates explicit strict:true
  // and enables tool constraints regardless of strictness.
  *chat = std::move(parsed.chat);

  if (const auto* progress = body.find("return_progress");
      progress != nullptr && !progress->is_null()) {
    if (!progress->is_bool())
      return Error(400, "Bad Request", "'return_progress' must be a boolean",
                   "invalid_return_progress");
    chat->return_progress = progress->as_bool();
  }
  if (const auto* cache = body.find("cache_prompt");
      cache != nullptr && !cache->is_null()) {
    if (!cache->is_bool())
      return Error(400, "Bad Request", "'cache_prompt' must be a boolean",
                   "invalid_cache_prompt");
    chat->cache_prompt = cache->as_bool();
  }
  if (const auto* capture = body.find("cache_capture");
      capture != nullptr && !capture->is_null()) {
    if (!capture->is_bool())
      return Error(400, "Bad Request", "'cache_capture' must be a boolean",
                   "invalid_cache_capture");
    chat->cache_capture = capture->as_bool();
  }
  if (const auto* reasoning = body.find("reasoning");
      reasoning && !reasoning->is_null()) {
    if (!reasoning->is_object())
      return Error(400, "Bad Request", "'reasoning' must be an object",
                   "invalid_reasoning");
    for (const auto& [key, value] : reasoning->members()) {
      if (key == "summary")
        continue;  // Requests reasoning text; local reasoning is always sent.
      if (key != "effort")
        return Error(400, "Bad Request", "unsupported reasoning member: " + key,
                     "invalid_reasoning");
      if (value.is_null())
        continue;
      ReasoningOptions options;
      std::string error;
      if (!value.is_string() ||
          !AssignReasoningEffort(&options, value.str(), &error))
        return Error(
            400, "Bad Request",
            error.empty() ? "'reasoning.effort' must be a string" : error,
            "invalid_reasoning");
      if (options.enabled)
        chat->reasoning.enabled = options.enabled;
      if (options.effort)
        chat->reasoning.effort = options.effort;
    }
  }
  if (auto error = ParseReasoningBudget(body, &chat->reasoning))
    return error;
  if (const auto* text = body.find("text"); text && !text->is_null()) {
    if (!text->is_object())
      return Error(400, "Bad Request", "'text' must be an object",
                   "invalid_response_format");
    for (const auto& [key, value] : text->members()) {
      if (key == "verbosity")
        continue;  // Verbosity has no native equivalent; accept and ignore.
      if (key != "format")
        return Error(400, "Bad Request", "unsupported text member: " + key,
                     "invalid_response_format");
      try {
        chat->response_format = ParseResponseFormat(&value, true);
        if (chat->response_format)
          chat->response_format_description = value.member_str("description");
      } catch (const std::exception& error) {
        return Error(400, "Bad Request", error.what(),
                     "invalid_response_format");
      }
    }
  }
  return {};
}

}  // namespace mbufo::server
