#include "src/cli/serve/openai_chat.hpp"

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

#include "src/cli/serve/chat_anthropic.hpp"
#include "src/cli/serve/chat_dialect.hpp"
#include "src/cli/serve/chat_internal.hpp"
#include "src/cli/serve/chat_responses.hpp"
#include "src/cli/serve/chat_streaming.hpp"
#include "src/cli/serve/logging.hpp"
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
namespace {



using namespace chat_internal;

struct StreamingTokenSink final
    : public TextGenerationBackend::ITokenSink {
  StreamingTokenSink(StreamingTextFilter& f, StreamingToolCalls& t,
                     const std::shared_ptr<TextGenerationBackend::
                                                GenerationRequest>& g,
                     std::function<bool()> b, const ChatRequest& c,
                     TextGenerationBackend::InitialOutputState i,
                     const ToolMarkerSet& m, const ToolCloserSet& cl,
                     QuoteTracker& q,
                     const DecodedLogprobs*& pending)
      : filter(f),
        tools(t),
        generation(g),
        begin(std::move(b)),
        chat(c),
        initial(i),
        markers(m),
        closers(cl),
        quotes(q),
        pending_piece_logprobs(pending) {}
  bool OnPiece(const TokenPiece& piece_view) override {
    pending_piece_logprobs = piece_view.logprobs;
    const std::string_view piece = piece_view.text;
    if (!begin() || !filter.Push(piece)) {
      pending_piece_logprobs = nullptr;
      return false;
    }
    pending_piece_logprobs = nullptr;
    return !filter.in_tools() || markers.size() > 2 ||
           tools.Update(StreamingGeneration(filter, chat, initial,
                                            markers, closers, quotes,
                                            false, true)
                            .tool_calls);
  }
  StreamingTextFilter& filter;
  StreamingToolCalls& tools;
  const std::shared_ptr<TextGenerationBackend::GenerationRequest>& generation;
  std::function<bool()> begin;
  const ChatRequest& chat;
  TextGenerationBackend::InitialOutputState initial;
  const ToolMarkerSet& markers;
  const ToolCloserSet& closers;
  QuoteTracker& quotes;
  const DecodedLogprobs*& pending_piece_logprobs;
};

template<typename Output>
HttpResponse CreateCompatibilityResponse(
    const HttpRequest& request, TextGenerationBackend& backend,
    ChatRequest chat, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling, bool stream,
    std::string_view requested_model) {
  // Single choke point for the Messages/Responses families: resolve the
  // request against the loaded model family's thinking contract before any
  // prompt is rendered. Unsupported off-switches fail fast, efforts collapse
  // to native steps, budgets clamp; the applied values feed the response
  // headers below.
  ReasoningApplied reasoning_applied;
  {
    std::string resolve_error;
    if (!ResolveEffectiveReasoning(
            backend.reasoning_capability(), &chat.reasoning,
            backend.reasoning_defaults(), &reasoning_applied, &resolve_error)) {
      return Error(400, "Bad Request", resolve_error, "invalid_reasoning");
    }
  }
  const auto initial = backend.initial_output_state(chat);
  auto generation = backend.start_chat(chat, max_tokens, sampling,
                                       request.is_cancelled, stream);
  const auto format = generation->ToolFormat();
  const auto markers = ToolMarkers(format);
  const auto closers = ToolClosers(format);
  auto stream_log = std::make_shared<HttpResponse::StreamLog>();
  auto timing = std::make_shared<std::string>();
  const auto run = [generation, initial, chat, markers, closers,
                    logprobs_count = sampling.logprobs,
                    model = requested_model.empty()
                                ? backend.model_id()
                                : std::string(requested_model),
                    stream_log,
                    timing](const HttpResponse::BodyWriter& writer) {
    Output output(model, writer, chat, logprobs_count);
    bool started = false;
    const auto begin = [&] {
      if (started)
        return true;
      started = true;
      if (output.Begin())
        return true;
      generation->Cancel();
      return false;
    };
    if (writer && chat.return_progress && !begin())
      return json::Value();
    QuoteTracker quotes;
    const DecodedLogprobs* pending_piece_logprobs = nullptr;
    StreamingTextFilter filter(
        initial,
        [&](std::string_view piece, bool reasoning) {
          if (output.Append(piece, reasoning, pending_piece_logprobs))
            return true;
          generation->Cancel();
          return false;
        },
        chat.response_format != nullptr,
        chat.constrained_tools && !chat.response_format,
        !chat.tools.empty() &&
            chat.tool_choice != ChatRequest::ToolChoice::kNone,
        markers, closers, chat.tools,
        DialectForMarkers(markers).GetReasoningEnvelope().opener,
        DialectForMarkers(markers).GetReasoningEnvelope().closer);
    StreamingToolCalls tools([&](const ToolDelta& call) {
      if (output.Tool(call))
        return true;
      generation->Cancel();
      return false;
    });
    try {
      TextGenerationBackend::ProgressCallback on_progress;
      if (writer && chat.return_progress) {
        on_progress =
            [&](const TextGenerationBackend::PromptProgress& progress) {
              return begin() && output.Progress(progress);
            };
      }
      StreamingTokenSink token_sink(filter, tools, generation, begin, chat,
                                    initial, markers, closers, quotes,
                                    pending_piece_logprobs);
      const auto result =
          writer ? generation->Wait(&token_sink, on_progress, begin)
                 : generation->Wait();
      stream_log->details = GenerationLogDetails(result);
      RecordServerMetrics(result);
      if (!writer) {
        std::ostringstream value;
        value << std::fixed << std::setprecision(3)
              << "ttft;dur=" << result.ttft_ms
              << ", inter_token;dur=" << result.mean_inter_token_ms
              << ", max_inter_token;dur=" << result.max_inter_token_ms;
        *timing = value.str();
      }
      if (result.cancelled)
        return json::Value();
      if (!begin())
        return json::Value();
      if (!writer)
        filter.Push(result.text);
      if (!filter.Push({}, true)) {
        generation->Cancel();
        return json::Value();
      }
      const bool interrupted =
          result.finish_reason != TextGenerationBackend::FinishReason::kStop;
      const auto generated = StreamingGeneration(filter, chat, initial, markers,
                                                 closers, quotes, !interrupted);
      if (!tools.Finish(generated.tool_calls, interrupted)) {
        generation->Cancel();
        return json::Value();
      }
      if (!filter.Finish(generated.hide_tool_markup, generated.text,
                         generated.reasoning_content)) {
        generation->Cancel();
        return json::Value();
      }
      if (!writer)
        output.SeedLogprobs(result.logprobs);
      return output.Complete(result);
    } catch (const std::exception& error) {
      if (!writer || !started)
        throw;
      const auto* generation_error =
          dynamic_cast<const TextGenerationError*>(&error);
      // Retain the cause in logs alongside the client's stable code.
      if (generation_error == nullptr)
        Logger::Error("chat", error.what());
      stream_log->error_code = generation_error
                                   ? generation_error->stable_code()
                                   : "generation_failed";
      const char* message = error.what();
      stream_log->error_event_sent =
          output.Fail(message && *message ? message : "generation failed");
      generation->Cancel();
      return json::Value();
    }
  };
  if (stream) {
    return {.status = 200,
            .reason = "OK",
            .body = {},
            .headers = {{"Content-Type", "text/event-stream"},
                        {"Cache-Control", "no-cache"},
                        {"X-Accel-Buffering", "no"},
                        {"X-Mbufo-Reasoning-Applied",
                         ReasoningAppliedHeader(reasoning_applied)}},
            .streaming_body =
                [run](const HttpResponse::BodyWriter& writer) {
                  (void)run(writer);
                },
            .stream_log = std::move(stream_log),
            .defer_stream_headers = !chat.return_progress};
  }
  auto response = run({});
  return {.status = 200,
          .reason = "OK",
          .body = response.dump(),
          .headers = {{"Server-Timing", *timing},
                      {"X-Mbufo-Reasoning-Applied",
                       ReasoningAppliedHeader(reasoning_applied)}},
          .log_details = stream_log->details};
}

}  // namespace

HttpResponse CreateOpenAiResponse(const HttpRequest& request,
                                  TextGenerationBackend& backend,
                                  const ChatRequest& chat,
                                  std::size_t max_tokens,
                                  const sampling::SamplingConfig& sampling,
                                  bool stream, std::string_view model) {
  return CreateCompatibilityResponse<ResponsesOutput>(
      request, backend, chat, max_tokens, sampling, stream, model);
}

HttpResponse CreateAnthropicMessage(const HttpRequest& request,
                                    TextGenerationBackend& backend,
                                    const ChatRequest& chat,
                                    std::size_t max_tokens,
                                    const sampling::SamplingConfig& sampling,
                                    bool stream, std::string_view model) {
  return CreateCompatibilityResponse<AnthropicOutput>(
      request, backend, chat, max_tokens, sampling, stream, model);
}

HttpResponse HandleOpenAiChat(const HttpRequest& request,
                              TextGenerationBackend& backend) {
  ParsedChatRequest parsed;
  const auto defaults = backend.sampling_defaults();
  parsed.max_tokens = defaults.max_tokens;
  parsed.sampling = defaults.sampling;
  if (auto error = ParseRequest(request, backend, &parsed); error.has_value()) {
    return std::move(*error);
  }
  try {
    const auto initial_output_state = backend.initial_output_state(parsed.chat);
    auto generation =
        backend.start_chat(parsed.chat, parsed.max_tokens, parsed.sampling,
                           request.is_cancelled, parsed.stream);
    if (parsed.stream) {


      return StreamingResponse(parsed, backend, std::move(generation),
                               initial_output_state);
    }
    return NonStreamingResponse(parsed, backend, generation,
                                initial_output_state);
  } catch (const TextGenerationError& exception) {
    return GenerationError(exception);
  } catch (const std::invalid_argument& exception) {
    return Error(400, "Bad Request", exception.what(), "invalid_prompt");
  } catch (const std::length_error& exception) {
    return Error(400, "Bad Request", exception.what(),
                 "context_length_exceeded");
  }
}

HttpResponse HandleApplyTemplate(const HttpRequest& request,
                                 TextGenerationBackend& backend) {
  ParsedChatRequest parsed;
  const auto defaults = backend.sampling_defaults();
  parsed.max_tokens = defaults.max_tokens;
  parsed.sampling = defaults.sampling;
  if (auto error = ParseRequest(request, backend, &parsed); error.has_value()) {
    return std::move(*error);
  }
  // As in llama-server, `stream` is ignored: the prompt is one JSON response.
  try {
    auto prompt = backend.render_chat_prompt(parsed.chat);
    if (!prompt) {
      json::Value response = json::Value::object();
      json::Value error = json::Value::object();
      error["message"] = "endpoint not implemented on this text model";
      error["type"] = "server_error";
      error["code"] = "not_implemented";
      response["error"] = std::move(error);
      HttpResponse unavailable;
      unavailable.status = 501;
      unavailable.reason = "Not Implemented";
      unavailable.body = response.dump();
      return unavailable;
    }
    json::Value response = json::Value::object();
    response["prompt"] = std::move(*prompt);
    HttpResponse rendered;
    rendered.body = response.dump();
    return rendered;
  } catch (const std::invalid_argument& exception) {
    return Error(400, "Bad Request", exception.what(), "invalid_prompt");
  } catch (const std::length_error& exception) {
    return Error(400, "Bad Request", exception.what(),
                 "context_length_exceeded");
  }
}

}  // namespace mbufo::server
