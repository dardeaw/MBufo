#ifndef MBUFO_MODELS_HY4_FLASH_EXT_COMPAT_HPP_
#define MBUFO_MODELS_HY4_FLASH_EXT_COMPAT_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/reasoning.hpp"

namespace mbufo::models::hy4_flash::ext {

enum class ChatRole : std::uint8_t {
  kSystem,
  kDeveloper,
  kUser,
  kAssistant,
  kTool,
};

struct ChatTool {
  std::string name;
  std::string description;
  std::string parameters_json{"{}"};
  std::string definition_json;
};

struct ChatMessage {
  struct ToolArgument {
    std::string name;
    std::string value;
    bool is_string{true};
  };

  struct ToolCall {
    std::string name;
    std::vector<ToolArgument> arguments;
    std::string id;
  };

  struct ImagePart {
    std::size_t offset{0};
    std::shared_ptr<const std::vector<std::uint8_t>> bytes;
  };

  ChatRole role{ChatRole::kUser};
  std::string content;
  std::string framing_suffix;
  std::string thought;
  std::string reasoning_content;
  std::vector<ToolCall> tool_calls;
  std::string tool_call_id;
  std::vector<ImagePart> images;
};

struct ChatRequest {
  enum class ToolChoice : std::uint8_t {
    kAuto,
    kNone,
    kRequired,
  };

  std::vector<ChatMessage> messages;
  std::vector<ChatTool> tools;
  ToolChoice tool_choice{ToolChoice::kAuto};
  ReasoningOptions reasoning;
  bool add_vision_id{false};
};

struct ScannedToolArgument {
  std::string name;
  std::string value;
  bool is_string{false};
  bool complete{false};
};

struct ScannedToolCall {
  std::string name;
  std::vector<ScannedToolArgument> arguments;
  std::optional<ScannedToolArgument> unfinished;
  bool valid{false};
  bool complete{false};
};

struct TaggedArguments {
  std::string parameter_open;
  std::string raw_value_open;
  std::string typed_value_open;
  std::string value_close;
  std::string parameter_separator;
};

struct ToolSyntax {
  std::string open;
  std::string name_prefix;
  std::string name_suffix;
  std::string close;
  std::string block_close;
  std::string name_delimiters;
  std::string values;
  TaggedArguments tagged;
  bool reasoning_header{false};
};

using ToolCallScanner = void (*)(
    std::string_view text, std::span<const std::string_view> markers,
    std::vector<ScannedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans, bool partial);

struct ToolDialect {
  std::vector<std::string_view> markers;
  std::vector<std::string_view> reasoning_markers;
  std::vector<std::string_view> closers;
  ToolCallScanner scan_tool_calls{nullptr};
  std::string id;
  ToolSyntax syntax;
};

}  // namespace mbufo::models::hy4_flash::ext

#endif  // MBUFO_MODELS_HY4_FLASH_EXT_COMPAT_HPP_
