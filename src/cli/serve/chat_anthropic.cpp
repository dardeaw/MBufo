#include "src/cli/serve/chat_anthropic.hpp"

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

namespace mbufo::server {

using namespace chat_internal;
std::optional<HttpResponse> ParseAnthropicToolControls(const json::Value& body,
                                                       ChatRequest* chat) {
  const auto* tools = body.find("tools");
  const auto* choice = body.find("tool_choice");
  if (tools == nullptr && choice == nullptr)
    return {};
  // Rewrite the Messages declarations as Chat tools so validation, schema
  // constraints and tool framing stay on the single Chat tool path.
  json::Value converted = json::Value::object();
  if (tools != nullptr) {
    if (!tools->is_array())
      return Error(400, "Bad Request", "'tools' must be an array",
                   "invalid_tools");
    auto functions = json::Value::array();
    for (const auto& tool : tools->items()) {
      if (!tool.is_object() || tool.member_str("type", "custom") != "custom" ||
          !tool.contains("input_schema"))
        return Error(400, "Bad Request",
                     "only custom tools with an input_schema are supported",
                     "invalid_tools");
      json::Value function = json::Value::object();
      for (const auto* key : {"name", "description"})
        if (const auto* value = tool.find(key))
          function[key] = *value;
      function["parameters"] = *tool.find("input_schema");
      json::Value wrapped = json::Value::object();
      wrapped["type"] = "function";
      wrapped["function"] = std::move(function);
      functions.push_back(std::move(wrapped));
    }
    converted["tools"] = std::move(functions);
  }
  if (choice != nullptr) {
    const auto type = choice->is_object() ? choice->member_str("type") : "";
    if (type == "auto" || type == "none") {
      converted["tool_choice"] = type;
    } else if (type == "any") {
      converted["tool_choice"] = "required";
    } else if (type == "tool") {
      json::Value forced = json::Value::object();
      forced["type"] = "function";
      forced["function"] = json::Value::object();
      if (const auto* name = choice->find("name"))
        forced["function"]["name"] = *name;
      converted["tool_choice"] = std::move(forced);
    } else {
      return Error(400, "Bad Request",
                   "'tool_choice.type' must be auto, any, tool or none",
                   "invalid_tool_choice");
    }
    if (const auto* single = choice->find("disable_parallel_tool_use")) {
      if (!single->is_bool())
        return Error(400, "Bad Request",
                     "'disable_parallel_tool_use' must be a boolean",
                     "invalid_tools");
      if (type != "tool")
        converted["parallel_tool_calls"] = !single->as_bool();
    }
  }
  ParsedChatRequest parsed;
  parsed.chat = *chat;
  if (auto error = ParseToolControls(converted, &parsed))
    return error;
  *chat = std::move(parsed.chat);
  return {};
}

bool ParseAnthropicImage(const json::Value& block,
                         tokenization::ChatMessage* message,
                         core::ImageReadBudget& budget, std::string* error) {
  const auto* source = block.find("source");
  const auto type = source != nullptr && source->is_object()
                        ? source->member_str("type")
                        : std::string();
  std::string url;
  if (type == "base64") {
    const auto* media = source->find("media_type");
    const auto* data = source->find("data");
    if (media == nullptr || !media->is_string() || data == nullptr ||
        !data->is_string()) {
      *error = "base64 image sources require string media_type and data";
      return false;
    }
    url = "data:" + media->str() + ";base64," + data->str();
  } else if (type == "url") {
    const auto* spelled = source->find("url");
    if (spelled == nullptr || !spelled->is_string()) {
      *error = "url image sources require a string url";
      return false;
    }
    url = spelled->str();
  } else {
    *error = "image blocks require a base64 or url source";
    return false;
  }
  try {
    message->images.push_back(
        {message->content.size(),
         std::make_shared<const std::vector<std::uint8_t>>(
             core::ReadImageUrl(url, budget))});
  } catch (const std::exception& exception) {
    *error = exception.what();
    return false;
  }
  return true;
}

bool ParseAnthropicToolMessage(const json::Value& item,
                               std::vector<tokenization::ChatMessage>* messages,
                               core::ImageReadBudget& budget,
                               std::string* error) {
  const auto role = item.member_str("role");
  const auto* content = item.find("content");
  if (!item.is_object() || (role != "user" && role != "assistant") ||
      content == nullptr || !content->is_array()) {
    *error = "tool blocks require a user or assistant content array";
    return false;
  }
  const auto read_text = [&](const json::Value& part, std::string* out) {
    const auto* text = part.find("text");
    if (part.member_str("type") != "text" || text == nullptr ||
        !text->is_string()) {
      *error = "unsupported Messages content block";
      return false;
    }
    *out += text->str();
    return true;
  };
  // User text and tool results may also carry images.
  const auto read_part = [&](const json::Value& part,
                             tokenization::ChatMessage* target) {
    if (part.is_object() && part.member_str("type") == "image")
      return ParseAnthropicImage(part, target, budget, error);
    return read_text(part, &target->content);
  };
  if (role == "assistant") {
    tokenization::ChatMessage message(tokenization::ChatRole::kAssistant, "");
    for (const auto& part : content->items()) {
      const auto type = part.is_object() ? part.member_str("type") : "";
      if (type == "thinking") {
        const auto* thinking = part.find("thinking");
        if (thinking == nullptr || !thinking->is_string()) {
          *error = "thinking blocks require thinking text";
          return false;
        }
        message.thought += thinking->str();
      } else if (type == "tool_use") {
        const auto* id = part.find("id");
        const auto* input = part.find("input");
        if (id == nullptr || !id->is_string() || id->str().empty() ||
            input == nullptr || !input->is_object()) {
          *error = "tool_use blocks require a non-empty id and an object input";
          return false;
        }
        json::Value function = json::Value::object();
        if (const auto* name = part.find("name"))
          function["name"] = *name;
        function["arguments"] = input->dump();
        tokenization::ChatMessage::ToolCall call;
        call.id = id->str();
        if (!ParseHistoricalFunction(function, &call, error))
          return false;
        message.tool_calls.push_back(std::move(call));
      } else if (!read_text(part, &message.content)) {
        return false;
      }
    }
    messages->push_back(std::move(message));
    return true;
  }
  // One user turn carries the results of the previous calls, then any text.
  std::optional<tokenization::ChatMessage> text;
  for (const auto& part : content->items()) {
    if (!part.is_object() || part.member_str("type") != "tool_result") {
      if (!text)
        text.emplace(tokenization::ChatRole::kUser, "");
      if (!read_part(part, &*text))
        return false;
      continue;
    }
    if (text) {
      messages->push_back(std::move(*text));
      text.reset();
    }
    const auto* id = part.find("tool_use_id");
    const auto* failed = part.find("is_error");
    if (id == nullptr || !id->is_string() || id->str().empty() ||
        (failed != nullptr && !failed->is_bool())) {
      *error = "tool_result blocks require a non-empty tool_use_id";
      return false;
    }
    tokenization::ChatMessage result(tokenization::ChatRole::kTool, "");
    result.tool_call_id = id->str();
    if (const auto* output = part.find("content")) {
      if (output->is_string()) {
        result.content = output->str();
      } else if (!output->is_array()) {
        *error = "tool_result content must be a string, text or image blocks";
        return false;
      } else {
        for (const auto& block : output->items())
          if (!read_part(block, &result))
            return false;
      }
    }
    messages->push_back(std::move(result));
  }
  if (text)
    messages->push_back(std::move(*text));
  return true;
}

}  // namespace mbufo::server
