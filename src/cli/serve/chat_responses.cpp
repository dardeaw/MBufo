#include "src/cli/serve/chat_responses.hpp"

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

namespace mbufo::server::chat_internal {

HttpResponse NonStreamingResponse(
    const ParsedChatRequest& request, TextGenerationBackend& backend,
    const std::shared_ptr<TextGenerationBackend::GenerationRequest>& generation,
    TextGenerationBackend::InitialOutputState initial_output_state) {
  const auto result = generation->Wait();
  const auto format = generation->ToolFormat();
  const auto markers = ToolMarkers(format);
  const auto closers = ToolClosers(format);
  core::Utf8Decoder decoder;
  const auto decoded = decoder.Push(result.text, true);
  QuoteTracker quotes;
  const ParsedGeneration generated =
      request.chat.response_format || request.chat.constrained_tools
          ? ParseStructuredGeneration(
                decoded, initial_output_state, request.chat.tools,
                request.chat.tool_choice,
                result.finish_reason ==
                    TextGenerationBackend::FinishReason::kStop,
                request.chat.constrained_tools && !request.chat.response_format,
                markers, closers, quotes)
          : ParseGeneration(decoded, initial_output_state, request.chat.tools,
                            request.chat.tool_choice,
                            result.finish_reason ==
                                TextGenerationBackend::FinishReason::kStop,
                            markers, closers, quotes);

  json::Value response = json::Value::object();
  response["id"] = RandomId("chatcmpl-");
  response["object"] = "chat.completion";
  response["created"] = Now();
  response["model"] = request.model;
  json::Value choices = json::Value::array();
  json::Value choice = json::Value::object();
  choice["index"] = 0;
  json::Value message = json::Value::object();
  message["role"] = "assistant";
  if (!generated.reasoning_content.empty()) {
    message["reasoning_content"] = generated.reasoning_content;
  }
  if (generated.text.empty() && !generated.tool_calls.empty()) {
    message["content"] = json::Value();
  } else {
    message["content"] = generated.text;
  }
  if (!generated.tool_calls.empty()) {
    message["tool_calls"] = ToolCallsJson(generated.tool_calls);
  }
  choice["message"] = std::move(message);
  if (request.logprobs_count)
    choice["logprobs"] = ChatLogprobs(result.logprobs,
                                      *request.logprobs_count);
  choice["finish_reason"] = FinishReason(result, !generated.tool_calls.empty());
  choices.push_back(std::move(choice));
  response["choices"] = std::move(choices);
  response["usage"] = Usage(result);
  response["timings"] = GenerationTimings(result);
  json::Value metadata = json::Value::object();
  metadata["reasoning_applied"] =
      ReasoningAppliedJson(request.reasoning_applied);
  response["metadata"] = std::move(metadata);
  RecordServerMetrics(result);

  std::ostringstream timing;
  timing << std::fixed << std::setprecision(3) << "ttft;dur=" << result.ttft_ms
         << ", inter_token;dur=" << result.mean_inter_token_ms
         << ", max_inter_token;dur=" << result.max_inter_token_ms;

  std::string applied =
      request.reasoning_applied.enabled
          ? "on effort=" + std::string(ReasoningEffortName(
                               request.reasoning_applied.effort))
          : "off";
  if (request.reasoning_applied.effort_mapped)
    applied += " effort_mapped";
  if (request.reasoning_applied.budget_clamped)
    applied += " budget_clamped";
  return {
      .status = 200,
      .reason = "OK",
      .body = response.dump(),
      .headers = {{"Server-Timing", timing.str()},
                  {"X-Mbufo-Reasoning-Applied", applied}},
      .streaming_body = {},
      .log_details = GenerationLogDetails(result),
  };
}

std::string ReasoningAppliedHeader(const ReasoningApplied& applied) {
  if (!applied.enabled)
    return "off";
  std::string out =
      "on effort=" + std::string(ReasoningEffortName(applied.effort));
  if (applied.effort_mapped)
    out += " effort_mapped";
  if (applied.budget_clamped)
    out += " budget_clamped";
  return out;
}

HttpResponse StreamingResponse(
    const ParsedChatRequest& request, TextGenerationBackend& backend,
    std::shared_ptr<TextGenerationBackend::GenerationRequest> generation,
    TextGenerationBackend::InitialOutputState initial_output_state) {
  const std::string id = RandomId("chatcmpl-");
  const long long created = Now();
  const std::string model = request.model;
  const auto format = generation->ToolFormat();
  const auto markers = ToolMarkers(format);
  const auto closers = ToolClosers(format);
  auto stream_log = std::make_shared<HttpResponse::StreamLog>();
  return {
      .status = 200,
      .reason = "OK",
      .body = {},
      .headers =
          {
              {"Content-Type", "text/event-stream"},
              {"Cache-Control", "no-cache"},
              {"X-Accel-Buffering", "no"},
              {"X-Mbufo-Reasoning-Applied",
               ReasoningAppliedHeader(request.reasoning_applied)},
          },
      .streaming_body =
          [request, generation = std::move(generation), id, created, model,
           initial_output_state, markers, closers,
           stream_log](const HttpResponse::BodyWriter& writer) {
            bool connected = true;
            bool started = false;
            const auto begin = [&] {
              if (!started) {
                started = true;
                json::Value role_delta = json::Value::object();
                role_delta["role"] = "assistant";
                connected = writer(Sse(
                    ChoiceChunk(id, created, model, std::move(role_delta))));
              }
              return connected;
            };
            if (request.chat.return_progress && !begin()) {
              generation->Cancel();
              return;
            }
            QuoteTracker quotes;
            StreamingTextFilter filter(
                initial_output_state,
                [&](std::string_view text, bool is_reasoning) {
                  if (text.empty()) {
                    return true;
                  }
                  json::Value delta = json::Value::object();
                  if (is_reasoning) {
                    delta["reasoning_content"] = std::string(text);
                  } else {
                    delta["content"] = std::string(text);
                  }
                  connected = writer(
                      Sse(ChoiceChunk(id, created, model, std::move(delta))));
                  return connected;
                },
                request.chat.response_format != nullptr,
                request.chat.constrained_tools && !request.chat.response_format,
                !request.chat.tools.empty() &&
                    request.chat.tool_choice != ChatRequest::ToolChoice::kNone,
                markers, closers, request.chat.tools,
                DialectForMarkers(markers).GetReasoningEnvelope().opener,
                DialectForMarkers(markers).GetReasoningEnvelope().closer);
            StreamingToolCalls tools([&](const ToolDelta& call) {
              // Completion without additional arguments needs no Chat delta.
              if (call.id.empty() && call.arguments.empty())
                return connected;
              auto item = json::Value::object();
              item["index"] = call.index;
              if (!call.id.empty()) {
                item["id"] = call.id;
                item["type"] = "function";
                item["function"]["name"] = call.name;
              }
              item["function"]["arguments"] = call.arguments;
              auto delta = json::Value::object();
              delta["tool_calls"] = json::Value::array();
              delta["tool_calls"].push_back(std::move(item));
              connected = writer(
                  Sse(ChoiceChunk(id, created, model, std::move(delta))));
              return connected;
            });

            TextGenerationBackend::ProgressCallback on_progress;
            if (request.chat.return_progress) {
              on_progress =
                  [&](const TextGenerationBackend::PromptProgress& progress) {
                    auto chunk =
                        ChoiceChunk(id, created, model, json::Value::object());
                    chunk["prompt_progress"] = PromptProgressJson(progress);
                    connected = begin() && writer(Sse(chunk));
                    return connected;
                  };
            }

            try {
              TextGenerationBackend::FunctionTokenSink token_sink(
                  [&](const TokenPiece& piece_view) {
                    const std::string_view piece = piece_view.text;
                    if (!begin() || !filter.Push(piece))
                      return false;
                    if (request.logprobs_count && piece_view.logprobs &&
                        !filter.in_tools()) {
                      const std::span<const DecodedLogprobs> span(
                          piece_view.logprobs, 1);
                      auto lp = ChatLogprobs(span,
                                             *request.logprobs_count);
                      connected = writer(Sse(ChoiceChunk(
                          id, created, model, json::Value::object(),
                          nullptr, &lp)));
                      if (!connected)
                        return false;
                    }
                    return !filter.in_tools() || markers.size() > 2 ||
                           tools.Update(StreamingGeneration(
                                            filter, request.chat,
                                            initial_output_state, markers,
                                            closers, quotes, false, true)
                                            .tool_calls);
                  });
              const auto result =
                  generation->Wait(&token_sink, on_progress, begin);
              stream_log->details = GenerationLogDetails(result);
              RecordServerMetrics(result);
              if (!connected || result.cancelled) {
                return;
              }
              if (!begin())
                return;
              if (!filter.Push({}, true))
                return;

              const bool interrupted =
                  result.finish_reason !=
                  TextGenerationBackend::FinishReason::kStop;
              const auto generated = StreamingGeneration(
                  filter, request.chat, initial_output_state, markers, closers,
                  quotes, !interrupted);
              if (!tools.Finish(generated.tool_calls, interrupted))
                return;
              if (!filter.Finish(generated.hide_tool_markup, generated.text,
                                 generated.reasoning_content)) {
                return;
              }
              json::Value terminal_delta = json::Value::object();
              auto terminal_chunk = ChoiceChunk(
                  id, created, model, std::move(terminal_delta),
                  FinishReason(result, !generated.tool_calls.empty()));
              // llama.cpp reports timings on the terminal choice regardless
              // of the optional OpenAI usage chunk. Proxies need these even
              // when a client does not request stream_options.include_usage.
              terminal_chunk["timings"] = GenerationTimings(result);
              if (!writer(Sse(terminal_chunk))) {
                return;
              }
              if (request.include_usage) {
                json::Value usage_chunk = BaseChunk(id, created, model);
                usage_chunk["choices"] = json::Value::array();
                usage_chunk["usage"] = Usage(result);
                usage_chunk["timings"] = GenerationTimings(result);
                if (!writer(Sse(usage_chunk))) {
                  return;
                }
              }
              (void)writer("data: [DONE]\n\n");
            } catch (const TextGenerationError& exception) {
              if (!started)
                throw;
              stream_log->error_code = exception.stable_code();
              json::Value error = json::Value::object();
              json::Value detail = json::Value::object();
              detail["message"] = exception.what();
              detail["type"] = "server_error";
              detail["code"] = exception.stable_code();
              error["error"] = std::move(detail);
              stream_log->error_event_sent = writer(Sse(error));
              (void)writer("data: [DONE]\n\n");
            } catch (const std::exception& error) {
              if (!started)
                throw;
              // Retain the cause in logs alongside the client's stable code.
              Logger::Error("chat", error.what());
              stream_log->error_code = "generation_failed";
              json::Value err = json::Value::object();
              json::Value detail = json::Value::object();
              const char* message = error.what();
              detail["message"] =
                  message && *message ? message : "generation failed";
              detail["type"] = "server_error";
              detail["code"] = "generation_failed";
              err["error"] = std::move(detail);
              stream_log->error_event_sent = writer(Sse(err));
              (void)writer("data: [DONE]\n\n");
            }
          },
      .stream_log = std::move(stream_log),
      .defer_stream_headers = !request.chat.return_progress,
  };
}

}  // namespace mbufo::server::chat_internal
