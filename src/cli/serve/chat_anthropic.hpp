#ifndef MBUFO_SERVER_CHAT_ANTHROPIC_HPP_
#define MBUFO_SERVER_CHAT_ANTHROPIC_HPP_

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

#include "src/cli/serve/chat_internal.hpp"
#include "src/cli/serve/chat_streaming.hpp"

namespace mbufo::server::chat_internal {

class AnthropicOutput {
public:
  AnthropicOutput(std::string model, HttpResponse::BodyWriter writer,
                  const ChatRequest&,
                  std::optional<std::uint32_t> = {})
      : writer_(std::move(writer)) {
    message_ = json::Value::object();
    message_["id"] = RandomId("msg_");
    message_["type"] = "message";
    message_["role"] = "assistant";
    message_["model"] = std::move(model);
    message_["content"] = json::Value::array();
    message_["stop_reason"] = json::Value();
    message_["stop_sequence"] = json::Value();
    // Prompt accounting is final only with the result; message_delta carries
    // the complete usage.
    message_["usage"] = json::Value::object();
    message_["usage"]["input_tokens"] = 0;
    message_["usage"]["output_tokens"] = 0;
  }

  bool Begin() {
    auto event = Event("message_start");
    event["message"] = message_;
    return Emit(std::move(event));
  }

  bool Progress(const TextGenerationBackend::PromptProgress&) {
    return connected_;
  }

  void SeedLogprobs(const std::vector<DecodedLogprobs>&) {}

  bool Append(std::string_view text, bool reasoning,
              const DecodedLogprobs* = nullptr) {
    if (!text.empty() && !CloseTool(false))
      return false;
    // Clear the preceding block's held whitespace before collecting this
    // block's first piece; otherwise CloseBlock discards its trailing space.
    if ((!active_ || reasoning_ != reasoning) && !CloseBlock())
      return false;
    std::string piece;
    if (reasoning) {
      // Thinking blocks carry the reasoning trimmed as Chat reports it: drop
      // leading whitespace and hold trailing whitespace until more follows.
      if (!active_ || !reasoning_)
        while (!text.empty() &&
               std::isspace(static_cast<unsigned char>(text.front())) != 0)
          text.remove_prefix(1);
      const auto body = TrimTrailing(text);
      if (body.empty()) {
        held_.append(text);
        return true;
      }
      piece = std::exchange(held_, std::string(text.substr(body.size())));
      piece.append(body);
      text = piece;
    }
    if (text.empty())
      return true;
    if (!active_ || reasoning_ != reasoning) {
      reasoning_ = reasoning;
      active_ = true;
      text_.clear();
      if (!Emit(BlockStart(Block())))
        return false;
    }
    text_.append(text);
    auto delta = json::Value::object();
    delta["type"] = reasoning ? "thinking_delta" : "text_delta";
    delta[reasoning ? "thinking" : "text"] = std::string(text);
    return Emit(BlockDelta(std::move(delta)));
  }

  bool Tool(const ToolDelta& call) {
    if (!call.id.empty()) {
      if (!CloseBlock())
        return false;
      tool_ = json::Value::object();
      tool_["type"] = "tool_use";
      tool_["id"] = call.id;
      tool_["name"] = call.name;
      tool_["input"] = json::Value::object();
      tool_arguments_.clear();
      if (!Emit(BlockStart(tool_)))
        return false;
    }
    tool_arguments_ += call.arguments;
    if (!call.arguments.empty()) {
      auto delta = json::Value::object();
      delta["type"] = "input_json_delta";
      delta["partial_json"] = call.arguments;
      if (!Emit(BlockDelta(std::move(delta))))
        return false;
    }
    return !call.complete || CloseTool(true);
  }

  bool CloseTool(bool complete) {
    if (tool_.is_null())
      return connected_;
    if (complete) {
      tool_["input"] = json::parse(tool_arguments_);
      tool_use_ = true;
    }
    message_["content"].push_back(std::move(tool_));
    tool_ = json::Value();
    return BlockStop();
  }

  json::Value Complete(const TextGenerationBackend::Result& result) {
    CloseTool(false);
    CloseBlock();
    if (message_["content"].empty()) {
      text_.clear();
      reasoning_ = false;
      active_ = true;
      Emit(BlockStart(Block()));
      CloseBlock();
    }
    // Same precedence as Chat finish_reason: a truncated or stopped turn is
    // reported as such even when complete calls precede the cut.
    using Finish = TextGenerationBackend::FinishReason;
    message_["stop_reason"] =
        result.finish_reason == Finish::kStopSequence ? "stop_sequence"
        : result.finish_reason == Finish::kLength     ? "max_tokens"
        : tool_use_                                   ? "tool_use"
                                                      : "end_turn";
    message_["stop_sequence"] = result.finish_reason == Finish::kStopSequence
                                    ? json::Value(result.stop_sequence)
                                    : json::Value();
    auto usage = json::Value::object();
    // Anthropic reports cache reads separately; input_tokens counts only the
    // uncached prompt, so the three input fields add up to the prompt length.
    usage["input_tokens"] =
        result.prompt_tokens -
        std::min(result.cached_prompt_tokens, result.prompt_tokens);
    usage["output_tokens"] = result.completion_tokens;
    usage["cache_creation_input_tokens"] = 0;
    usage["cache_read_input_tokens"] = result.cached_prompt_tokens;
    message_["usage"] = usage;
    message_["timings"] = GenerationTimings(result);
    auto delta = Event("message_delta");
    delta["delta"]["stop_reason"] = message_["stop_reason"];
    delta["delta"]["stop_sequence"] = message_["stop_sequence"];
    delta["usage"] = std::move(usage);
    if (Emit(std::move(delta)))
      Emit(Event("message_stop"));
    return message_;
  }

  bool Fail(std::string_view message) {
    auto event = Event("error");
    event["error"]["type"] = "api_error";
    event["error"]["message"] = std::string(message);
    return Emit(std::move(event));
  }

private:
  static json::Value Event(std::string_view type) {
    auto event = json::Value::object();
    event["type"] = std::string(type);
    return event;
  }

  json::Value Block() const {
    auto block = json::Value::object();
    block["type"] = reasoning_ ? "thinking" : "text";
    block[reasoning_ ? "thinking" : "text"] = text_;
    // Local reasoning is not signed; clients replay the block unchanged.
    if (reasoning_)
      block["signature"] = "";
    return block;
  }

  json::Value BlockStart(json::Value block) const {
    auto event = Event("content_block_start");
    event["index"] = index_;
    event["content_block"] = std::move(block);
    return event;
  }

  json::Value BlockDelta(json::Value delta) const {
    auto event = Event("content_block_delta");
    event["index"] = index_;
    event["delta"] = std::move(delta);
    return event;
  }

  bool BlockStop() {
    auto event = Event("content_block_stop");
    event["index"] = index_++;
    return Emit(std::move(event));
  }

  bool CloseBlock() {
    held_.clear();
    if (!active_)
      return connected_;
    message_["content"].push_back(Block());
    active_ = false;
    return BlockStop();
  }

  bool Emit(json::Value event) {
    if (!writer_)
      return true;
    if (!connected_)
      return false;
    connected_ =
        writer_("event: " + event.member_str("type") + "\n" + Sse(event));
    return connected_;
  }

  HttpResponse::BodyWriter writer_;
  json::Value message_;
  json::Value tool_;
  std::string tool_arguments_;
  std::string text_;
  /// Trailing reasoning whitespace, emitted only if more reasoning follows.
  std::string held_;
  std::size_t index_{0};
  bool active_{false};
  bool reasoning_{false};
  bool tool_use_{false};
  bool connected_{true};
};

}  // namespace mbufo::server::chat_internal

#endif  // MBUFO_SERVER_CHAT_ANTHROPIC_HPP_
