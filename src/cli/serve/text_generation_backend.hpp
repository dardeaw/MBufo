#ifndef MBUFO_SERVER_TEXT_GENERATION_BACKEND_HPP_
#define MBUFO_SERVER_TEXT_GENERATION_BACKEND_HPP_

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/component_cache_metrics.hpp"
#include "src/cli/serve/logprobs.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"
#include "src/core/text_sampling_defaults.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::server {

enum class TextGenerationErrorCode : std::uint8_t {
  kQueueFull,
  kClientQueueFull,
  kDeadlineExceeded,
  kOutputLimit,
  kOutputBackpressure,
  kSchedulerStopping,
  kToolChoiceUnsatisfied,
  kDeviceLost,
};

/// Client-facing message for a GPU context that can no longer execute work.
inline constexpr const char* kDeviceLostMessage =
    "GPU context lost; restart required";

class TextGenerationError final : public std::runtime_error {
public:
  TextGenerationError(TextGenerationErrorCode code, const std::string& message)
      : std::runtime_error(message), code_(code) {}

  [[nodiscard]] TextGenerationErrorCode code() const noexcept { return code_; }
  [[nodiscard]] int http_status() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
      case TextGenerationErrorCode::kClientQueueFull:
        return 429;
      case TextGenerationErrorCode::kDeadlineExceeded:
        return 408;
      case TextGenerationErrorCode::kOutputLimit:
      case TextGenerationErrorCode::kOutputBackpressure:
      case TextGenerationErrorCode::kSchedulerStopping:
      case TextGenerationErrorCode::kDeviceLost:
        return 503;
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return 502;
    }
    return 500;
  }
  [[nodiscard]] const char* stable_code() const noexcept {
    switch (code_) {
      case TextGenerationErrorCode::kQueueFull:
        return "queue_full";
      case TextGenerationErrorCode::kClientQueueFull:
        return "client_queue_full";
      case TextGenerationErrorCode::kDeadlineExceeded:
        return "deadline_exceeded";
      case TextGenerationErrorCode::kOutputLimit:
        return "output_limit";
      case TextGenerationErrorCode::kOutputBackpressure:
        return "output_backpressure";
      case TextGenerationErrorCode::kSchedulerStopping:
        return "scheduler_stopping";
      case TextGenerationErrorCode::kToolChoiceUnsatisfied:
        return "tool_choice_unsatisfied";
      case TextGenerationErrorCode::kDeviceLost:
        return "device_lost";
    }
    return "generation_error";
  }
  [[nodiscard]] bool retryable() const noexcept {
    return code_ != TextGenerationErrorCode::kOutputLimit &&
           code_ != TextGenerationErrorCode::kToolChoiceUnsatisfied &&
           code_ != TextGenerationErrorCode::kDeviceLost;
  }

private:
  TextGenerationErrorCode code_;
};

struct ChatRequest {
  enum class ToolChoice : std::uint8_t {
    kAuto,
    kNone,
    kRequired,
  };

  ChatRequest() = default;
  explicit ChatRequest(std::vector<tokenization::ChatMessage> chat_messages)
      : messages(std::move(chat_messages)) {}

  std::vector<tokenization::ChatMessage> messages;
  std::vector<tokenization::ChatTool> tools;
  std::string client_id{"anonymous"};
  ToolChoice tool_choice{ToolChoice::kAuto};
  std::string forced_tool_name;
  /// Responses namespace of each flattened function, echoed on its calls.
  std::map<std::string, std::string> tool_namespaces;
  bool constrained_tools{false};
  bool parallel_tool_calls{true};
  ReasoningOptions reasoning;
  bool add_vision_id{false};
  /// Bypass prompt reuse for this request; its completed state may be retained.
  bool cache_prompt{true};
  /// Read-only cache use: restore matches but retain nothing new (no RAM,
  /// disk, or live-frontier checkpoints) from this request.
  bool cache_capture{true};
  /// Optional streaming prompt progress; never changes prompt or cache
  /// identity.
  bool return_progress{false};
  std::vector<std::string> stop_sequences;
  std::shared_ptr<const sampling::JsonConstraint> response_format;
  std::string response_format_description;
};

/// Fixed-length sentence embedding from a single prefill, with no decode and
/// no retained KV: the executor that produced it is released with the call.
/// Served by POST /v1/embeddings; every backend refuses by default and only
/// models that declare a GGUF pooling strategy opt in.
struct EmbeddingResult {
  std::vector<float> values;
  std::size_t prompt_tokens{0};
  double prefill_ms{0.0};
};

/// Relevance scores for one query against N documents, from one prefill
/// per pair and no decode. Served by POST /v1/reranking; every backend
/// refuses by default and reranker model kinds opt in.
struct RerankResult {
  std::vector<float> scores;  // input-document order, sigmoid (0, 1)
  std::size_t prompt_tokens{0};
  double prefill_ms{0.0};
};

struct DiskCacheEntryInfo {
  std::uint64_t checkpoint_id{0};
  std::uint64_t lineage_id{0};
  std::string manifest_file;
  std::string compatibility_hex;
  std::size_t token_count{0};
  std::size_t chunk_count{0};
  std::uint64_t chunk_bytes{0};
  std::uint64_t private_bytes{0};
  std::uint64_t manifest_bytes{0};
  std::int64_t mtime_epoch{0};
  std::string purpose;
  bool compatible{false};
  bool invalid{false};
};

struct DiskCacheSnapshot {
  bool enabled{false};
  std::string directory;
  std::uint64_t capacity_bytes{0};
  std::uint64_t managed_bytes{0};
  std::string active_compatibility;
  std::vector<DiskCacheEntryInfo> entries;
};

struct DiskCacheDeleteResult {
  std::size_t deleted{0};
  std::size_t skipped_pinned{0};
  std::size_t skipped_busy{0};
  std::size_t not_found{0};
  std::uint64_t remaining_managed_bytes{0};
};

/// Model-agnostic text generation boundary used by the HTTP transport.
///
/// Implementations retain ownership of tokenization, templates, complete
/// continuation state, and execution resources. The transport observes only
/// generated text pieces and aggregate request metrics.
class TextGenerationBackend {
public:
  using CancellationCheck = std::function<bool()>;
  /// Streaming token sink: every generation path (GPU scheduler, CPU
  /// fallback, NPU vision) MUST deliver generated pieces through this
  /// interface. Return false to stop generation (client disconnect).
  class ITokenSink {
   public:
    virtual ~ITokenSink() = default;
    virtual bool OnPiece(const TokenPiece& piece) = 0;
  };
  using TokenCallback = ITokenSink*;
  /// Adapter for legacy lambda producers (tests, Responses API). The
  /// scheduler/engine side only ever sees ITokenSink*.
  class FunctionTokenSink final : public ITokenSink {
   public:
    explicit FunctionTokenSink(std::function<bool(const TokenPiece&)> fn)
        : fn_(std::move(fn)) {}
    bool OnPiece(const TokenPiece& piece) override { return fn_(piece); }

   private:
    std::function<bool(const TokenPiece&)> fn_;
  };

  /// llama-server `prompt_progress`; `processed` includes cached tokens.
  struct PromptProgress {
    std::size_t total{0};
    std::size_t cache{0};
    std::size_t processed{0};
    std::int64_t time_ms{0};
  };
  using ProgressCallback = std::function<bool(const PromptProgress&)>;
  /// Called at most once, before progress or output, when a streaming request
  /// starts work or has waited in the queue for a bounded time.
  using StartCallback = std::function<bool()>;

  /// One execution session for llama-server `/slots`. Idle sessions report
  /// zero counts rather than the previous request's.
  struct SessionState {
    bool processing{false};
    bool speculative{false};
    std::uint64_t request_id{0};
    std::size_t prompt_tokens{0};
    std::size_t cached_prompt_tokens{0};
    /// Prompt tokens prefilled so far, excluding cached tokens.
    std::size_t processed_prompt_tokens{0};
    std::size_t generated_tokens{0};
    std::size_t remaining_tokens{0};
  };

  enum class FinishReason : std::uint8_t {
    kStop,
    kStopSequence,
    kLength,
    kCancelled,
  };

  enum class InitialOutputState : std::uint8_t {
    kAuto,
    kReasoning,
    kContent,
  };

  struct SamplingDefaults {
    /// Zero means generate until EOS or the remaining context is exhausted.
    std::size_t max_tokens{0};
    sampling::SamplingConfig sampling;
    sampling::TextModelPreset model{sampling::TextModelPreset::kUnspecified};
    sampling::SamplingOverrides supplied{sampling::SamplingOverrides::All()};

    [[nodiscard]] sampling::SamplingConfig Resolve(
        std::optional<bool> thinking) const {
      return sampling::ResolveTextSampling(model, thinking, sampling, supplied);
    }
  };

  struct Result {
    std::optional<ComponentCacheMetrics> component_cache;
    std::string text;
    std::vector<DecodedLogprobs> logprobs;
    std::vector<tokenization::TokenId> tokens;
    std::size_t prompt_tokens{0};
    std::size_t cached_prompt_tokens{0};
    std::size_t cache_restore_bytes{0};
    std::size_t cache_snapshot_bytes{0};
    /// Bytes admitted to background persistence; completion is logged by cache.
    std::size_t cache_disk_queued_bytes{0};
    std::size_t cache_shared_bytes{0};
    /// Shared-prefix snapshots queued while prefilling this request.
    std::size_t cache_shared_prefix_snapshots{0};
    std::size_t cache_shared_prefix_bytes{0};
    std::size_t completion_tokens{0};
    /// Generated reasoning tokens, excluding the closing template delimiter.
    std::size_t reasoning_tokens{0};
    /// Number of speculative verification rounds actually executed.
    std::size_t draft_rounds{0};
    std::size_t draft_tokens{0};
    std::size_t draft_accepted_tokens{0};
    std::size_t lookup_tokens{0};
    std::size_t lookup_accepted_tokens{0};
    /// Hashed n-gram embedding rows gathered for this request, split by how
    /// each was served.
    std::size_t ngram_rows{0};
    std::size_t ngram_dedup_rows{0};
    std::size_t ngram_cache_hits{0};
    std::size_t ngram_disk_reads{0};
    std::size_t prefill_tokens{0};
    std::size_t prefill_chunks{0};
    std::size_t active_decode_prefill_chunks{0};
    std::size_t max_prefill_chunk_tokens{0};
    std::size_t max_consecutive_active_prefill_chunks{0};
    std::size_t configured_active_prefill_tokens{0};
    std::size_t queue_depth_at_submit{0};
    std::size_t client_queue_depth_at_submit{0};
    std::size_t resident_requests_at_admission{0};
    std::size_t requested_logical_concurrency{1};
    std::size_t physical_execution_width{1};
    std::size_t mixed_step_attempts{0};
    std::size_t mixed_step_hits{0};
    std::size_t mixed_step_refusals{0};
    std::size_t max_draft_batch_width{0};
    std::size_t max_buffered_output_bytes{0};
    double queue_ms{0.0};
    /// Part of queue_ms spent waiting for a concurrent request to publish
    /// the prompt prefix both share.
    double shared_prefix_wait_ms{0.0};
    double cache_restore_ms{0.0};
    double cache_snapshot_ms{0.0};
    double cache_disk_enqueue_ms{0.0};
    double cache_shared_prefix_ms{0.0};
    double ttft_ms{0.0};
    double mean_inter_token_ms{0.0};
    double max_inter_token_ms{0.0};
    double prefill_ms{0.0};
    double decode_ms{0.0};
    std::string client_id{"anonymous"};
    std::string execution_plan{"serial-c1"};
    std::string prefill_fallback_reason;
    std::string cache_miss_reason;
    std::size_t cache_common_prefix_tokens{0};
    std::size_t cache_checkpoint_tokens{0};
    FinishReason finish_reason{FinishReason::kStop};
    std::string stop_sequence;
    bool incremental_prefill_supported{false};
    bool cache_hit{false};
    bool cache_disk_hit{false};
    bool cancelled{false};
    /// Internal: the scheduler recorded this request's `/metrics` counters.
    bool token_metrics_recorded{false};
  };

  class GenerationRequest {
  public:
    GenerationRequest() = default;
    virtual ~GenerationRequest() = default;

    GenerationRequest(const GenerationRequest&) = delete;
    GenerationRequest& operator=(const GenerationRequest&) = delete;
    GenerationRequest(GenerationRequest&&) = delete;
    GenerationRequest& operator=(GenerationRequest&&) = delete;

    /// Streaming requests may report their start and prompt progress before
    /// any token. Backends without a queue may never report the start.
    virtual Result Wait(const TokenCallback& on_token = {},
                        const ProgressCallback& on_progress = {},
                        const StartCallback& on_start = {}) = 0;
    virtual void Cancel() noexcept = 0;
    /// Effective constrained tool format, including any schema fallback.
    /// Available before Wait and stable for this admitted request. Backends
    /// without this metadata retain the adapter's legacy format detection.
    [[nodiscard]] virtual std::optional<sampling::JsonConstraint::ToolFormat>
    ToolFormat() const {
      return std::nullopt;
    }
  };

  TextGenerationBackend() = default;
  virtual ~TextGenerationBackend() = default;

  TextGenerationBackend(const TextGenerationBackend&) = delete;
  TextGenerationBackend& operator=(const TextGenerationBackend&) = delete;
  TextGenerationBackend(TextGenerationBackend&&) = delete;
  TextGenerationBackend& operator=(TextGenerationBackend&&) = delete;

  [[nodiscard]] virtual std::string model_id() const = 0;
  /// Every name requests may select this model by, model_id() first.
  [[nodiscard]] virtual std::vector<std::string> model_ids() const {
    return {model_id()};
  }
  [[nodiscard]] bool serves_model(std::string_view name) const {
    const auto names = model_ids();
    return std::ranges::find(names, name) != names.end();
  }
  [[nodiscard]] virtual bool ready() const = 0;
  /// Release all device memory held by this backend so eject returns UMA /
  /// VRAM residency to the OS. Pure virtual at the backend contract: every
  /// concrete backend MUST implement compliant release (forwarding to its
  /// runner/engine). Idempotent; the serve layer calls it before dropping
  /// the backend on eject.
  virtual void ReleaseDeviceMemory() const = 0;
  /// Drop retained cache slots (destroying their Sessions) BEFORE
  /// ReleaseDeviceMemory: a surviving Session destructor reaches back
  /// into the Model/Executor, so freeing device memory first turns
  /// teardown into a use-after-free. Default: no retained caches.
  virtual void ClearRetainedCaches() {}
  /// True device residency (weights + vision encoder, never estimate):
  /// what the Unified Memory bar segments and subtracts from the
  /// OS-reported used total to derive the System & KV residual.
  /// 0 = not measurable (encoder/NPU backends); caller falls back
  /// to its file-size estimate.
  [[nodiscard]] virtual std::size_t device_resident_bytes() const {
    return 0;
  }
  /// True once a failed generation showed that the execution device can no
  /// longer run work, for example after a GPU reset. The loss is permanent.
  [[nodiscard]] virtual bool device_lost() const { return false; }
  /// Maximum tokens accepted by the loaded model under the configured context.
  /// Zero when no text model is loaded.
  [[nodiscard]] virtual std::uint32_t max_context() const { return 0; }
  /// Live execution sessions; empty when the backend has no session pool.
  [[nodiscard]] virtual std::vector<SessionState> session_states() const {
    return {};
  }
  /// Whether the loaded backend accepts image inputs in chat requests.
  [[nodiscard]] virtual bool supports_images() const { return false; }
  /// The served model file and build revision, as llama-server's /props
  /// reports them. Empty when unknown.
  [[nodiscard]] virtual std::string model_path() const { return {}; }
  [[nodiscard]] virtual std::string device_target() const { return "gpu"; }
  [[nodiscard]] virtual std::optional<DiskCacheSnapshot> disk_cache_snapshot()
      const {
    return std::nullopt;
  }
  virtual DiskCacheDeleteResult retire_disk_cache(
      const std::vector<std::uint64_t>&, bool, bool) {
    return {};
  }
  [[nodiscard]] virtual std::string build_info() const { return {}; }
  [[nodiscard]] virtual SamplingDefaults sampling_defaults() const {
    return {};
  }
  [[nodiscard]] virtual ReasoningOptions reasoning_defaults() const {
    return {};
  }
  /// Machine-readable thinking contract of the loaded model family.
  /// Transports resolve request reasoning against it and advertise it on
  /// /v1/models. Default is unknown (pass-through, never fail-fast), which
  /// keeps fakes and future backends compiling and behaving.
  [[nodiscard]] virtual ReasoningCapability reasoning_capability() const {
    return {};
  }
  /// Replace the server-level reasoning defaults (admin override surface).
  /// Returns false when the backend keeps no mutable defaults.
  virtual bool set_reasoning_defaults(const ReasoningOptions&) {
    return false;
  }
  /// The loaded tokenizer's control tokens, or null when it owns none. The
  /// parser treats a pipe-wrapped spelling as call framing only when this trie
  /// knows it; every other lookalike stays literal argument data (#383).
  [[nodiscard]] virtual InitialOutputState initial_output_state(
      const ChatRequest&) const {
    return InitialOutputState::kAuto;
  }

  virtual Result complete(std::string_view prompt, std::size_t max_tokens,
                          const sampling::SamplingConfig& sampling,
                          const CancellationCheck& is_cancelled = {},
                          const TokenCallback& on_token = {},
                          std::string_view client_id = "anonymous",
                          const std::vector<std::string>& stop_sequences = {},
                          bool cache_prompt = true,
                          bool cache_capture = true) = 0;

  virtual Result chat(const ChatRequest& request, std::size_t max_tokens,
                      const sampling::SamplingConfig& sampling,
                      const CancellationCheck& is_cancelled = {},
                      const TokenCallback& on_token = {}) = 0;

  Result complete(std::string_view prompt, std::size_t max_tokens,
                  float temperature, const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  const std::vector<std::string>& stop_sequences = {}) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return complete(prompt, max_tokens, config, is_cancelled, on_token,
                    "anonymous", stop_sequences);
  }

  Result chat(const ChatRequest& request, std::size_t max_tokens,
              float temperature, const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return chat(request, max_tokens, config, is_cancelled, on_token);
  }

  /// Reserves admission before a streaming response commits successful headers.
  ///
  /// Backends with an asynchronous scheduler override this. The default
  /// request defers the existing blocking chat call until Wait().
  virtual std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false);

  /// Raw prompt generation with admission reserved before SSE headers.
  virtual std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true,
      bool cache_capture = true);

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens, float temperature,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false) {
    sampling::SamplingConfig config;
    config.temperature = temperature;
    return start_chat(request, max_tokens, config, is_cancelled, stream_output);
  }

  [[nodiscard]] virtual std::size_t count_tokens(
      std::string_view text) const = 0;

  /// Prompt tokens a chat request would use after template rendering, without
  /// generating. Empty when the backend cannot tell.
  [[nodiscard]] virtual std::optional<std::size_t> count_chat_tokens(
      const ChatRequest&) const {
    return std::nullopt;
  }

  /// Token ids of raw text as a raw prompt tokenizes: control-token spellings
  /// become their special tokens and nothing is prepended. Empty when the
  /// backend cannot tell.
  [[nodiscard]] virtual std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view) const {
    return std::nullopt;
  }

  /// The prompt text a chat request renders to through the model's chat
  /// template, before tokenization. Empty when the backend cannot tell.
  [[nodiscard]] virtual std::optional<std::string> render_chat_prompt(
      const ChatRequest&) const {
    return std::nullopt;
  }

  /// Embeds raw texts into fixed-length L2-normalized vectors, one per text in
  /// input order. The default refuses explicitly; a model kind opts in by
  /// overriding and running one prefill per text (no decode, no KV retention),
  /// fused across the texts where its encoder supports it. Returning nullopt
  /// must always carry a human-readable reason in `error` -- never a silent
  /// fallback vector.
  [[nodiscard]] virtual std::optional<std::vector<EmbeddingResult>> EmbedBatch(
      const std::vector<std::string>& texts, std::string* error) {
    (void)texts;
    if (error != nullptr) *error = "embedding is not supported by this model";
    return std::nullopt;
  }

  /// One text; a batch of one.
  [[nodiscard]] std::optional<EmbeddingResult> Embed(const std::string& text,
                                                     std::string* error) {
    auto batch = EmbedBatch(std::vector<std::string>{text}, error);
    if (!batch.has_value() || batch->size() != 1) return std::nullopt;
    return std::move(batch->front());
  }

  /// Scores each document against the query with a single relevance value.
  /// Exactly one prefill runs per (query, document) pair (no decode, no KV
  /// retention). Returning nullopt must always carry a human-readable reason
  /// in `error` -- never a silent score.
  [[nodiscard]] virtual std::optional<RerankResult> Rerank(
      const std::string& query, const std::vector<std::string>& documents,
      std::string* error) {
    (void)query;
    (void)documents;
    if (error != nullptr) *error = "reranking is not supported by this model";
    return std::nullopt;
  }
};

inline std::shared_ptr<TextGenerationBackend::GenerationRequest>
TextGenerationBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt, bool cache_capture) {
  (void)stream_output;
  (void)return_progress;
  if (ignore_eos)
    throw std::invalid_argument("backend does not support ignore_eos");
  class DeferredGenerationRequest final : public GenerationRequest {
  public:
    DeferredGenerationRequest(TextGenerationBackend& backend,
                              std::string prompt, std::size_t max_tokens,
                              sampling::SamplingConfig sampling,
                              CancellationCheck cancellation,
                              std::string client_id,
                              std::vector<std::string> stop_sequences,
                              bool cache_prompt, bool cache_capture)
        : backend_(backend),
          prompt_(std::move(prompt)),
          max_tokens_(max_tokens),
          sampling_(sampling),
          cancellation_(std::move(cancellation)),
          client_id_(std::move(client_id)),
          stop_sequences_(std::move(stop_sequences)),
          cache_prompt_(cache_prompt),
          cache_capture_(cache_capture) {}

    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel))
        throw std::logic_error("generation request was already consumed");
      return backend_.complete(
          prompt_, max_tokens_, sampling_,
          [this] {
            return cancelled_.load(std::memory_order_acquire) ||
                   (cancellation_ && cancellation_());
          },
          on_token, client_id_, stop_sequences_, cache_prompt_,
          cache_capture_);
    }
    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    TextGenerationBackend& backend_;
    std::string prompt_;
    std::size_t max_tokens_;
    sampling::SamplingConfig sampling_;
    CancellationCheck cancellation_;
    std::string client_id_;
    std::vector<std::string> stop_sequences_;
    bool cache_prompt_;
    bool cache_capture_;
    std::atomic<bool> waited_{false};
    std::atomic<bool> cancelled_{false};
  };
  return std::make_shared<DeferredGenerationRequest>(
      *this, std::string(prompt), max_tokens, sampling, is_cancelled,
      std::string(client_id), stop_sequences, cache_prompt, cache_capture);
}

inline std::shared_ptr<TextGenerationBackend::GenerationRequest>
TextGenerationBackend::start_chat(const ChatRequest& request,
                                  std::size_t max_tokens,
                                  const sampling::SamplingConfig& sampling,
                                  const CancellationCheck& is_cancelled,
                                  bool stream_output) {
  (void)stream_output;
  class DeferredGenerationRequest final : public GenerationRequest {
  public:
    DeferredGenerationRequest(TextGenerationBackend& backend,
                              ChatRequest chat_request, std::size_t token_limit,
                              sampling::SamplingConfig sampling_config,
                              CancellationCheck external_cancellation)
        : backend_(backend),
          request_(std::move(chat_request)),
          max_tokens_(token_limit),
          sampling_(sampling_config),
          external_cancellation_(std::move(external_cancellation)) {}

    Result Wait(const TokenCallback& on_token, const ProgressCallback&,
                const StartCallback&) override {
      if (waited_.exchange(true, std::memory_order_acq_rel)) {
        throw std::logic_error("generation request was already consumed");
      }
      return backend_.chat(
          request_, max_tokens_, sampling_,
          [this] {
            return cancelled_.load(std::memory_order_acquire) ||
                   (external_cancellation_ && external_cancellation_());
          },
          on_token);
    }

    void Cancel() noexcept override {
      cancelled_.store(true, std::memory_order_release);
    }

  private:
    TextGenerationBackend& backend_;
    ChatRequest request_;
    std::size_t max_tokens_;
    sampling::SamplingConfig sampling_;
    CancellationCheck external_cancellation_;
    std::atomic<bool> waited_{false};
    std::atomic<bool> cancelled_{false};
  };

  return std::make_shared<DeferredGenerationRequest>(*this, request, max_tokens,
                                                     sampling, is_cancelled);
}

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_TEXT_GENERATION_BACKEND_HPP_
