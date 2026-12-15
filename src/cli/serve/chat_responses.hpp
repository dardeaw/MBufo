#ifndef MBUFO_SERVER_CHAT_RESPONSES_HPP_
#define MBUFO_SERVER_CHAT_RESPONSES_HPP_

#include <cstddef>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/chat_internal.hpp"
#include "src/cli/serve/chat_streaming.hpp"

namespace mbufo::server::chat_internal {

class ResponsesOutput {
public:
  ResponsesOutput(std::string model, HttpResponse::BodyWriter writer,
                  const ChatRequest& chat,
                  std::optional<std::uint32_t> logprobs_count = {})
      : writer_(std::move(writer)),
        namespaces_(chat.tool_namespaces),
        logprobs_count_(logprobs_count) {
    response_ = json::Value::object();
    response_["id"] = RandomId("resp_");
    response_["object"] = "response";
    response_["created_at"] = Now();
    response_["model"] = std::move(model);
    response_["status"] = "in_progress";
    response_["error"] = json::Value();
    response_["incomplete_details"] = json::Value();
    response_["usage"] = json::Value();
    response_["output"] = json::Value::array();
    response_["store"] = false;
    response_["parallel_tool_calls"] =
        !chat.tools.empty() && chat.parallel_tool_calls;
    response_["tool_choice"] =
        chat.tools.empty() || chat.tool_choice == ChatRequest::ToolChoice::kNone
            ? "none"
        : chat.tool_choice == ChatRequest::ToolChoice::kRequired ? "required"
                                                                 : "auto";
    if (!chat.forced_tool_name.empty()) {
      response_["tool_choice"] = json::Value::object();
      response_["tool_choice"]["type"] = "function";
      response_["tool_choice"]["name"] = chat.forced_tool_name;
    }
    response_["tools"] = json::Value::array();
    for (const auto& tool : chat.tools) {
      const auto definition = json::parse(tool.definition_json);
      auto function = *definition.find("function");
      function["type"] = "function";
      response_["tools"].push_back(std::move(function));
    }
  }

  bool Begin() {
    return Lifecycle("response.created") && Lifecycle("response.in_progress");
  }

  bool Progress(const TextGenerationBackend::PromptProgress& progress) {
    auto event = json::Value::object();
    event["type"] = "response.in_progress";
    event["response"] = response_;
    event["prompt_progress"] = PromptProgressJson(progress);
    return Emit(std::move(event));
  }

  bool Append(std::string_view text, bool reasoning,
              const DecodedLogprobs* logprobs = nullptr) {
    if (logprobs && logprobs_count_ && !reasoning)
      pending_logprobs_.push_back(*logprobs);
    if (text.empty())
      return true;
    if (!CloseTool("incomplete"))
      return false;
    if (!active_ || reasoning_ != reasoning) {
      if (!CloseItem("completed"))
        return false;
      reasoning_ = reasoning;
      active_ = true;
      item_ = json::Value::object();
      item_["id"] = RandomId(reasoning ? "rs_" : "msg_");
      item_["type"] = reasoning ? "reasoning" : "message";
      item_["status"] = "in_progress";
      item_[reasoning ? "summary" : "content"] = json::Value::array();
      if (!reasoning)
        item_["role"] = "assistant";
      auto added = IndexedEvent("response.output_item.added");
      added["item"] = item_;
      if (!Emit(std::move(added)))
        return false;
      text_.clear();
      auto part = PartEvent(reasoning ? "response.reasoning_summary_part.added"
                                      : "response.content_part.added");
      part["part"] = Part();
      if (!Emit(std::move(part)))
        return false;
    }
    text_.append(text);
    auto delta = PartEvent(reasoning ? "response.reasoning_summary_text.delta"
                                     : "response.output_text.delta");
    delta["delta"] = std::string(text);
    if (!reasoning) {
      delta["logprobs"] = ResponsesLogprobsJson(pending_logprobs_);
      if (!pending_logprobs_.empty()) {
        accumulated_logprobs_.insert(accumulated_logprobs_.end(),
                                     pending_logprobs_.begin(),
                                     pending_logprobs_.end());
        pending_logprobs_.clear();
      }
    }
    return Emit(std::move(delta));
  }

  bool Tool(const ToolDelta& call) {
    if (!call.id.empty()) {
      if (!CloseItem("completed"))
        return false;
      tool_ = json::Value::object();
      tool_["id"] = RandomId("fc_");
      tool_["type"] = "function_call";
      tool_["call_id"] = call.id;
      tool_["name"] = call.name;
      if (const auto it = namespaces_.find(call.name); it != namespaces_.end())
        tool_["namespace"] = it->second;
      tool_["arguments"] = "";
      tool_["status"] = "in_progress";
      tool_arguments_.clear();
      auto added = IndexedEvent("response.output_item.added");
      added["item"] = tool_;
      if (!Emit(std::move(added)))
        return false;
    }
    tool_arguments_ += call.arguments;
    if (!call.arguments.empty()) {
      auto delta = IndexedEvent("response.function_call_arguments.delta");
      delta["item_id"] = tool_.member_str("id");
      delta["delta"] = call.arguments;
      if (!Emit(std::move(delta)))
        return false;
    }
    return !call.complete || CloseTool("completed");
  }

  bool CloseTool(const char* status) {
    if (tool_.is_null())
      return connected_;
    unfinished_tool_ |= std::string_view(status) == "incomplete";
    auto done = IndexedEvent("response.function_call_arguments.done");
    done["item_id"] = tool_.member_str("id");
    done["name"] = tool_.member_str("name");
    done["arguments"] = tool_arguments_;
    if (!Emit(std::move(done)))
      return false;
    tool_["arguments"] = tool_arguments_;
    tool_["status"] = status;
    auto closed = IndexedEvent("response.output_item.done");
    closed["item"] = tool_;
    response_["output"].push_back(std::move(tool_));
    tool_ = json::Value();
    ++output_index_;
    return Emit(std::move(closed));
  }

  // Non-streaming seeding. The caller invokes this after the text filter has
  // emitted, so text_ holds the visible output. result.logprobs may end with
  // the terminal stop token, which is not output text and is dropped.
  void SeedLogprobs(const std::vector<DecodedLogprobs>& logprobs) {
    if (!accumulated_logprobs_.empty() || !pending_logprobs_.empty())
      return;
    std::size_t visible = 0;
    for (const auto& entry : logprobs) {
      const auto& piece = entry.entries.at(0).token;
      if (!text_.empty() && visible + piece.size() > text_.size())
        break;
      accumulated_logprobs_.push_back(entry);
      visible += piece.size();
    }
    if (accumulated_logprobs_.empty() && text_.empty())
      accumulated_logprobs_ = logprobs;
  }

  json::Value Complete(const TextGenerationBackend::Result& result) {
    SeedLogprobs(result.logprobs);
    const bool limited =
        result.finish_reason == TextGenerationBackend::FinishReason::kLength;
    CloseTool("incomplete");
    CloseItem(limited ? "incomplete" : "completed");
    response_["status"] =
        limited || unfinished_tool_ ? "incomplete" : "completed";
    if (limited)
      response_["incomplete_details"]["reason"] = "max_output_tokens";
    else if (unfinished_tool_)
      response_["incomplete_details"] = json::Value::object();
    auto usage = json::Value::object();
    usage["input_tokens"] = result.prompt_tokens;
    usage["input_tokens_details"]["cached_tokens"] =
        result.cached_prompt_tokens;
    usage["input_tokens_details"]["cache_write_tokens"] = result.prefill_tokens;
    usage["output_tokens"] = result.completion_tokens;
    usage["output_tokens_details"]["reasoning_tokens"] =
        result.reasoning_tokens;
    usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
    response_["usage"] = std::move(usage);
    response_["timings"] = GenerationTimings(result);
    Lifecycle(limited || unfinished_tool_ ? "response.incomplete"
                                          : "response.completed");
    return response_;
  }

  bool Fail(std::string_view message) {
    response_["status"] = "failed";
    // Responses defines a closed error-code enum. Keep the specific runtime
    // code in the request log, rather than emitting an invalid wire value.
    response_["error"]["code"] = "server_error";
    response_["error"]["message"] = std::string(message);
    return Lifecycle("response.failed");
  }

private:
  json::Value IndexedEvent(std::string_view type) const {
    auto event = json::Value::object();
    event["type"] = std::string(type);
    event["output_index"] = output_index_;
    return event;
  }

  json::Value PartEvent(std::string_view type) const {
    auto event = IndexedEvent(type);
    event["item_id"] = item_.member_str("id");
    event[reasoning_ ? "summary_index" : "content_index"] = 0;
    return event;
  }

  json::Value ResponsesLogprobsJson(
      const std::vector<DecodedLogprobs>& tokens) const {
    auto result = json::Value::array();
    for (const auto& token : tokens) {
      auto entry = LogprobJson(token.entries.at(0));
      entry["top_logprobs"] = json::Value::array();
      const std::size_t top =
          logprobs_count_
              ? std::min<std::size_t>(*logprobs_count_, token.entries.size())
              : 0;
      for (std::size_t i = 0; i < top; ++i)
        entry["top_logprobs"].push_back(LogprobJson(token.entries[i]));
      result.push_back(std::move(entry));
    }
    return result;
  }

  json::Value Part() const {
    auto part = json::Value::object();
    part["type"] = reasoning_ ? "summary_text" : "output_text";
    part["text"] = text_;
    if (!reasoning_) {
      part["annotations"] = json::Value::array();
      part["logprobs"] = accumulated_logprobs_.empty()
                             ? json::Value::array()
                             : ResponsesLogprobsJson(accumulated_logprobs_);
    }
    return part;
  }

  bool CloseItem(const char* status) {
    if (!active_)
      return connected_;
    auto done = PartEvent(reasoning_ ? "response.reasoning_summary_text.done"
                                     : "response.output_text.done");
    done["text"] = text_;
    if (!reasoning_)
      done["logprobs"] = accumulated_logprobs_.empty()
                             ? json::Value::array()
                             : ResponsesLogprobsJson(accumulated_logprobs_);
    if (!Emit(std::move(done)))
      return false;
    auto part = Part();
    auto part_done =
        PartEvent(reasoning_ ? "response.reasoning_summary_part.done"
                             : "response.content_part.done");
    part_done["part"] = part;
    if (!Emit(std::move(part_done)))
      return false;
    item_[reasoning_ ? "summary" : "content"].push_back(std::move(part));
    item_["status"] = status;
    auto item_done = IndexedEvent("response.output_item.done");
    item_done["item"] = item_;
    response_["output"].push_back(item_);
    active_ = false;
    ++output_index_;
    return Emit(std::move(item_done));
  }

  bool Lifecycle(std::string_view type) {
    auto event = json::Value::object();
    event["type"] = std::string(type);
    event["response"] = response_;
    return Emit(std::move(event));
  }

  bool Emit(json::Value event) {
    if (!writer_)
      return true;
    if (!connected_)
      return false;
    event["sequence_number"] = sequence_++;
    connected_ =
        writer_("event: " + event.member_str("type") + "\n" + Sse(event));
    return connected_;
  }

  HttpResponse::BodyWriter writer_;
  std::map<std::string, std::string> namespaces_;
  json::Value response_;
  json::Value item_;
  json::Value tool_;
  std::string tool_arguments_;
  std::string text_;
  std::optional<std::uint32_t> logprobs_count_;
  std::vector<DecodedLogprobs> pending_logprobs_;
  std::vector<DecodedLogprobs> accumulated_logprobs_;
  std::size_t sequence_{0};
  std::size_t output_index_{0};
  bool active_{false};
  bool reasoning_{false};
  bool connected_{true};
  bool unfinished_tool_{false};
};

std::string ReasoningAppliedHeader(const ReasoningApplied& applied);
HttpResponse NonStreamingResponse(
    const ParsedChatRequest& request, TextGenerationBackend& backend,
    const std::shared_ptr<TextGenerationBackend::GenerationRequest>& generation,
    TextGenerationBackend::InitialOutputState initial_output_state);
HttpResponse StreamingResponse(
    const ParsedChatRequest& parsed, TextGenerationBackend& backend,
    std::shared_ptr<TextGenerationBackend::GenerationRequest> generation,
    TextGenerationBackend::InitialOutputState initial_output_state);

}  // namespace mbufo::server::chat_internal

#endif  // MBUFO_SERVER_CHAT_RESPONSES_HPP_
