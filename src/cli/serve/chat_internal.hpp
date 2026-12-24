#ifndef MBUFO_SERVER_CHAT_INTERNAL_HPP_
#define MBUFO_SERVER_CHAT_INTERNAL_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/chat_dialect.hpp"
#include "src/cli/serve/gemma_channels.hpp"
#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/quote_tracker.hpp"

namespace mbufo::server::chat_internal {

struct ParsedChatRequest {
  ChatRequest chat;
  ReasoningApplied reasoning_applied;
  std::string model;

  // Compact per-response echo of the resolved thinking contract, so agents can
  // verify the interlock instead of trusting it blindly. Mirrors
  // ReasoningAppliedJson for header-only surfaces (SSE, streaming).
  std::size_t max_tokens{0};
  sampling::SamplingConfig sampling;
  std::optional<std::uint32_t> logprobs_count;
  bool stream{false};
  bool include_usage{false};
};

struct ParsedToolCall {
  std::string id;
  std::string name;
  std::vector<tokenization::ChatMessage::ToolArgument> arguments;
  // An append-only JSON prefix; absent on complete calls.
  std::optional<std::string> partial_arguments;
};

struct ParsedGeneration {
  std::string text;
  std::string reasoning_content;
  std::vector<ParsedToolCall> tool_calls;
  bool hide_tool_markup{false};
};

class StreamingTextFilter;
class StreamingToolCalls;

struct ToolDelta {
  std::size_t index;
  std::string id;
  std::string name;
  std::string arguments;
  bool complete{false};
};

using ToolMarkerSet = std::span<const std::string_view>;
using ToolCloserSet = std::span<const std::string_view>;

long long Now();
std::string RandomId(std::string_view prefix);
HttpResponse Error(int status, const char* reason, std::string message,
                   const char* code);
HttpResponse GenerationError(const TextGenerationError& exception);

ToolMarkerSet ToolMarkers(
    std::optional<sampling::JsonConstraint::ToolFormat> format);
ToolMarkerSet ReasoningToolMarkers(ToolMarkerSet markers);
ToolCloserSet ToolClosers(
    std::optional<sampling::JsonConstraint::ToolFormat> format);

std::string_view TrimTrailing(std::string_view value);
std::string_view Trim(std::string_view value);
std::string_view AfterReasoningSeparator(std::string_view value,
                                         ToolMarkerSet markers);
std::string PythonLiteralsToJson(std::string_view value);
std::optional<json::Value> TryParseJson(std::string_view value) noexcept;
std::size_t EarliestMarker(std::string_view full, ToolMarkerSet markers,
                           QuoteTracker& quotes, std::size_t from = 0);
std::size_t ReasoningToolMarker(std::string_view full, ToolMarkerSet markers,
                                QuoteTracker& quotes, std::size_t from = 0);
std::size_t HeldMarkerPrefix(std::string_view full, std::size_t end,
                             ToolMarkerSet markers, QuoteTracker& quotes);
bool ToolMarkerPrefix(std::string_view text, ToolMarkerSet markers);
template<std::size_t N>
std::size_t LastUnquotedTag(std::string_view full, std::size_t stop,
                            std::size_t floor,
                            const std::array<std::string_view, N>& tags,
                            QuoteTracker& quotes);
std::string_view ContentBefore(std::string_view full, std::size_t begin,
                               std::size_t end, ToolCloserSet closers,
                               QuoteTracker& quotes,
                               std::span<const tokenization::ChatTool> tools,
                               bool after_call = false);
bool DeclaredEnvelope(std::string_view tag,
                      std::span<const tokenization::ChatTool> tools);
std::size_t EnvelopeBlockStart(std::string_view full, std::size_t stop,
                               std::size_t floor, ToolCloserSet closers,
                               std::span<const tokenization::ChatTool> tools,
                               bool after_call, QuoteTracker& quotes);
std::size_t FramingHold(std::string_view full, std::size_t end,
                        std::size_t floor, ToolCloserSet closers,
                        QuoteTracker& quotes,
                        std::span<const tokenization::ChatTool> tools);
std::string ArgumentsJson(
    std::span<const tokenization::ChatMessage::ToolArgument> arguments);

const char* FinishReason(const TextGenerationBackend::Result& result,
                         bool has_tool_calls);
json::Value Usage(const TextGenerationBackend::Result& result);
json::Value ToolCallsJson(std::span<const ParsedToolCall> calls);
std::string Sse(const json::Value& value);
json::Value BaseChunk(std::string_view id, long long created,
                      std::string_view model);
json::Value ChoiceChunk(std::string_view id, long long created,
                        std::string_view model, json::Value delta,
                        const char* finish_reason = nullptr,
                        const json::Value* logprobs = nullptr);
bool ParseMessage(const json::Value& value, tokenization::ChatMessage* message,
                  core::ImageReadBudget& budget, std::string* error);
bool ParseHistoricalFunction(const json::Value& function,
                             tokenization::ChatMessage::ToolCall* call,
                             std::string* error);
std::optional<HttpResponse> ParseToolControls(const json::Value& body,
                                              ParsedChatRequest* output,
                                              bool nullable_parallel = false,
                                              bool allow_non_function = false);
bool AssignReasoningEnabled(ReasoningOptions* options, bool enabled,
                            std::string* error);
bool AssignReasoningEffort(ReasoningOptions* options, std::string_view value,
                           std::string* error, bool enable_thinking = true);
bool ParseTools(const json::Value* tools,
                std::vector<tokenization::ChatTool>* output, std::string* error,
                bool allow_non_function = false);
bool RepeatedHistoryDedupEnabled();
void CollapseConsecutiveRepeatedHistory(
    std::vector<tokenization::ChatMessage>* messages);
std::optional<HttpResponse> ParseRequest(const HttpRequest& request,
                                         TextGenerationBackend& backend,
                                         ParsedChatRequest* output);
bool ParseReasoningOptions(const json::Value& body, ReasoningOptions* options,
                           std::string* error);
std::optional<HttpResponse> ParseReasoningBudget(const json::Value& body,
                                                 ReasoningOptions* options);

ParsedGeneration ParseGeneration(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial = false);
/// Where the Gemma channel normalizer starts for a response phase.
GemmaChannelNormalizer::Start GemmaStart(
    TextGenerationBackend::InitialOutputState initial);

ParsedGeneration ParseStructuredGeneration(
    std::string_view raw, TextGenerationBackend::InitialOutputState initial,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required, bool tool_only,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial = false);

}  // namespace mbufo::server::chat_internal

#endif  // MBUFO_SERVER_CHAT_INTERNAL_HPP_
