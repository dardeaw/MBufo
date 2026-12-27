#if !defined(_WIN32)
#include <unistd.h>
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#endif

#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/npu_warmup.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/pooling_norm.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/vision/image_cache.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/cli/serve/encoder_runner.hpp"
#include "src/core/compute/npu/npu_lane.hpp"
#include "src/core/compute/npu/npu_scheduler.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/core/hip/committed_backing.hpp"
#include "src/mem/shared_rows.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/bge_m3/engine.hpp"
#include "src/models/bge_reranker/engine.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/deepseek_v4_flash/engine_adapter.hpp"
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/gemma4/engine_adapter.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/gptoss/engine_adapter.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/laguna/engine.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/engine_adapter.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/engine_adapter.hpp"
#include "src/models/qwen_reranker/engine.hpp"
#ifdef MBUFO_ENABLE_NPU
#include "src/core/compute/npu/npu_graph_models.hpp"
#endif
#endif

// Process-wide NPU scheduler shared by every dual-capable encoder model.
// Lazy singleton: created on first NPU-targeted load, never at boot.
namespace mbufo::server {
namespace {
#if defined(ENGINE_ENABLE_HIP)

struct QwenImageContext final : TextPromptContext {
  std::shared_ptr<const models::qwen::vision::Prompt> prompt;
};

tokenization::ChatTemplateOptions QwenChatOptions(
    const ChatRequest& request, std::uint32_t max_context,
    bool qwen4_reasoning = false) {
  auto options = tokenization::ResolveQwenChatOptions(request.reasoning,
                                                      request.add_vision_id);
  options.qwen4_reasoning = qwen4_reasoning;
  // mbufo #285: the rendered prompt may be as long as the context can hold.
  options.max_output_bytes =
      tokenization::RenderedPromptBoundBytes(max_context);
  return options;
}

// The text before tokenization. An image renders as its one placeholder, not
// the visual tokens Prepare expands it into. Template errors are request
// errors, as in Prepare.
std::optional<std::string> RenderQwenPrompt(const ChatRequest& request,
                                            std::uint32_t max_context,
                                            bool qwen4_reasoning = false) {
  std::string error;
  auto rendered = tokenization::QwenChatTemplate::Render(
      request.messages,
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools},
      QwenChatOptions(request, max_context, qwen4_reasoning), &error);
  if (!rendered)
    throw std::invalid_argument(error);
  return rendered;
}

std::optional<std::size_t> CountQwenPromptTokens(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    bool qwen4_reasoning = false) {
  const auto options = QwenChatOptions(request, max_context, qwen4_reasoning);
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  if (std::ranges::none_of(request.messages,
                           [](const auto& m) { return !m.images.empty(); })) {
    const auto tokens = tokenization::QwenChatTemplate::RenderAndTokenize(
        tokenizer, request.messages, tools, options);
    if (!tokens)
      return std::nullopt;
    return tokens->size();
  }
  // Reuse generation's CPU image preparation, including resize, token
  // expansion and projector validation. Counting does not encode images on
  // the GPU or admit the prompt to an execution context. Keep only the shared
  // layout's signed position limit so oversized prompts can still be sized.
  return models::qwen::vision::Prepare(
             tokenizer, request.messages, tools, options,
             encoder ? encoder->identity() : std::string_view{},
             std::numeric_limits<std::int32_t>::max(),
             request.cache_prompt ? &image_cache : nullptr)
      .tokens.size();
}

TextPreparedPrompt PrepareQwenPrompt(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    bool qwen4_reasoning = false) {
  const bool has_images = std::ranges::any_of(
      request.messages, [](const auto& m) { return !m.images.empty(); });
  const auto options = QwenChatOptions(request, max_context, qwen4_reasoning);
  auto prompt = std::make_shared<models::qwen::vision::Prompt>(
      models::qwen::vision::Prepare(
          tokenizer, request.messages,
          request.tool_choice == ChatRequest::ToolChoice::kNone
              ? std::span<const tokenization::ChatTool>{}
              : std::span<const tokenization::ChatTool>{request.tools},
          options,
          encoder && has_images ? encoder->identity() : std::string_view{},
          max_context, request.cache_prompt ? &image_cache : nullptr));
  if (has_images && Logger::Enabled(LogLevel::kDebug)) {
    const auto stats = image_cache.GetStats();
    Logger::LogFormatted(LogLevel::kDebug, "vision",
                         "event=image_cache enabled=%d entries=%zu "
                         "pixel_bytes=%zu encoded_bytes=%zu "
                         "hits=%zu misses=%zu evictions=%zu",
                         static_cast<int>(request.cache_prompt), stats.entries,
                         stats.pixel_bytes, stats.encoded_bytes, stats.hits,
                         stats.misses, stats.evictions);
  }
  const auto cache_prefix = prompt->stable_prefix_tokens;
  if (prompt->images.empty())
    return {std::move(prompt->tokens), {}, cache_prefix};
  if (!encoder)
    throw std::invalid_argument(
        "image input requires a matching --mmproj BF16 sidecar");
  auto context = std::make_shared<QwenImageContext>();
  context->cache_identity = prompt->cache_identity;
  for (const auto& image : prompt->images) {
    const auto identity = prompt->IdentityForPrefix(image.grid.offset);
    context->cache_prefixes.push_back(
        {image.grid.offset, {identity.begin(), identity.end()}});
  }
  context->prompt = prompt;
  return {prompt->tokens, std::move(context), cache_prefix};
}

std::shared_ptr<const models::qwen::vision::Prompt> QwenPrompt(
    const std::shared_ptr<const TextPromptContext>& context) {
  if (!context)
    return {};
  const auto* image = dynamic_cast<const QwenImageContext*>(context.get());
  if (!image)
    throw std::invalid_argument("invalid Qwen prompt context");
  return image->prompt;
}

// Hash the sidecar and upload its weights while the model loads, before the
// runner claims state capacity and the RAM cache is sized. Otherwise the first
// image request hashes the whole sidecar in its queue time and uploads the
// weights in its prefill, after admission and the cache were sized without
// them.
void PrepareVision(
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder) {
  if (!encoder)
    return;
  const auto started = Clock::now();
  (void)encoder->identity();
  const auto hashed = Clock::now();
  try {
    encoder->Upload();
  } catch (const std::exception& e) {
    throw std::runtime_error(
        std::string("could not upload the Qwen vision sidecar: ") + e.what());
  }
  const auto uploaded = Clock::now();
  std::size_t heap_free = 0, heap_total = 0;
  (void)hipMemGetInfo(&heap_free, &heap_total);
  using Milliseconds = std::chrono::duration<double, std::milli>;
  Logger::Info("loader",
               "event=vision_prepared resident_bytes=" +
                   std::to_string(encoder->ResidentBytes()) + " identity_ms=" +
                   std::to_string(Milliseconds(hashed - started).count()) +
                   " upload_ms=" +
                   std::to_string(Milliseconds(uploaded - hashed).count()) +
                   " device_heap_free_bytes=" + std::to_string(heap_free) +
                   " " + Logger::MemoryStatus());
}

constexpr std::string_view kDeepSeekStateAbi =
    "deepseek-v4-flash-gfx1151-state-v4";
constexpr std::uint32_t kQwenComponentPayloadVersion = 2;
constexpr std::size_t kQwenMaxResumeTokens = 9;

constexpr std::string_view QwenStateAbi(bool speculative,
                                        bool fp16_attention_kv,
                                        bool bf16_recurrent_state) noexcept {
  if (bf16_recurrent_state) {
    if (speculative) {
      return fp16_attention_kv
                 ? "qwen-gfx1151-dflash-state-v4-fp16-kv-bf16-recurrent"
                 : "qwen-gfx1151-dflash-state-v4-fp32-kv-bf16-recurrent";
    }
    return fp16_attention_kv ? "qwen-gfx1151-state-v3-fp16-kv-bf16-recurrent"
                             : "qwen-gfx1151-state-v3-fp32-kv-bf16-recurrent";
  }
  if (speculative) {
    return fp16_attention_kv ? "qwen-gfx1151-dflash-state-v3-fp16-kv"
                             : "qwen-gfx1151-dflash-state-v3-fp32-kv";
  }
  return fp16_attention_kv ? "qwen-gfx1151-state-v2-fp16-kv"
                           : "qwen-gfx1151-state-v2-fp32-kv";
}

bool DiskCacheEnabled(const TextDiskCacheConfig& config) noexcept {
  return !config.directory.empty();
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char character) {
           return (character >= '0' && character <= '9') ||
                  (character >= 'a' && character <= 'f');
         });
}

std::vector<std::uint8_t> DeepSeekCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view support_fingerprint,
    std::uint32_t max_context, std::uint32_t max_draft_tokens) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "DeepSeek disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=mbufo-text-continuation-v2\n"
           << "model_kind=deepseek4\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=joyai-byte-bpe-v1\n"
           << "chat_template=" << models::deepseek_v4_flash::ChatTemplateId()
           << '\n'
           << "chat_template_reference_sha256="
           << models::deepseek_v4_flash::EncoderReferenceSha256() << '\n'
           << "state_abi=" << kDeepSeekStateAbi << '\n'
           << "payload_layout=ds4-rocm-v4-window128-continuation\n"
           // Cached frontiers also depend on the compiled numerical routes.
           << "numerics=ds4-scalar-verifier-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=deepseek4-compiled-v1\n"
           << "adapters=none\n";
  identity << "support_id=" << core::kGgufIdentityScheme << ':'
           << support_fingerprint << '\n'
           << "max_draft_tokens=" << max_draft_tokens << '\n'
           << "draft_policy=dspark-cost-v5-window128\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> QwenFlashNextCompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view mtp_fingerprint,
    bool has_mtp, std::uint32_t max_context, std::uint32_t max_draft_tokens,
    std::uint32_t decode_concurrency, std::string_view kv_cache_quant,
    std::string_view position_policy) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen3.8-Flash-Next disk cache requires an artifact fingerprint");
  }
  if (has_mtp && !IsSha256Hex(mtp_fingerprint)) {
    throw std::invalid_argument(
        "Qwen3.8-Flash-Next MTP disk cache requires a draft artifact "
        "fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=mbufo-text-continuation-v2\n"
           << "model_kind=qwen38-flash-next\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=qwen38-reasoning-compiled-v3\n"
           << "chat_template_reference_sha256="
           << tokenization::QwenChatTemplate::OfficialTemplateSha256() << '\n'
           << "state_abi=qwen38-flash-next-rocm-session-v1\n"
           << "payload_layout=qfn-rocm-session-snapshot-v"
           << models::qwen38_flash_next::Session::kSnapshotPayloadVersion
           << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=" << position_policy << '\n'
           << "kv_quant=" << kv_cache_quant << "\n"
           << "adapters=none\n";
  if (has_mtp) {
    identity << "draft_backend=qfn-mtp-v1\n"
             << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
             << mtp_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n'
             << "draft_cost_concurrency=" << decode_concurrency << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> QwenCompatibilityIdentity(
    std::string_view artifact_fingerprint,
    std::string_view draft_artifact_fingerprint, std::uint32_t max_context,
    const hip::QwenExecutionPolicy& execution_policy, bool speculative,
    const speculative::SpeculativeOptions& speculative_options) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen disk cache requires an artifact fingerprint");
  }
  if (speculative && !IsSha256Hex(draft_artifact_fingerprint)) {
    throw std::invalid_argument(
        "Qwen DFlash disk cache requires a draft artifact fingerprint");
  }
  std::string state_abi = std::string(
      QwenStateAbi(speculative, execution_policy.UsesFp16AttentionKv(),
                   execution_policy.UsesBf16RecurrentState()));
  if (execution_policy.UsesBlockedAttentionKv()) {
    // Blocked-Q8 decode reads quantized sidecars: same weights, different
    // numerics and a different state layout. Never share entries with f16.
    state_abi += "-blocked-q8";
  }
  std::ostringstream identity;
  identity << "schema=mbufo-text-continuation-v2\n"
           << "model_kind=qwen3.8\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=qwen38-reasoning-compiled-v3\n"
           << "chat_template_reference_sha256="
           << tokenization::QwenChatTemplate::OfficialTemplateSha256() << '\n'
           << "state_abi=" << state_abi << "-component-v2\n"
           << "payload_layout=qwen-component-v2\n"
           // Older learned boundaries could keep logits from an earlier
           // prefix. Their payload has no readiness tag to distinguish them.
           << "checkpoint_frontier=complete-prefix-v1\n"
           << "numerics=qwen-bf16-fp32-prefill-v1\n"
           << "rmsnorm=fused-square-sum-v1\n"
           << "prefill_attention=visible-causal-tail-v1\n"
           << "attention_split_min_context="
           << hip::detail::kSplitKDecodeAttentionMinContext << '\n'
           << "attention_split_count="
           << hip::detail::kSplitKDecodeAttentionMaxSplits << '\n'
           << "kv_storage="
           << (execution_policy.UsesFp16AttentionKv() ? "fp16" : "fp32") << '\n'
           << "kv_blocked_q8="
           << (execution_policy.UsesBlockedAttentionKv() ? "true" : "false")
           << '\n'
           << "recurrent_storage="
           << (execution_policy.UsesBf16RecurrentState() ? "bf16" : "fp32")
           << '\n'
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=qwen-gguf-config-v1\n"
           << "adapters=none\n";
  if (speculative) {
    identity
        << "draft_backend=dflash2-gfx1151-v1\n"
        << "draft_artifact_id=" << core::kGgufIdentityScheme << ':'
        << draft_artifact_fingerprint << '\n'
        << "draft_state_layout=dflash-window-kv-and-frontier-v4\n"
        << "draft_policy="
        << speculative::DFlashDraftPolicyName(speculative_options.dflash_policy)
        << "-v3\n"
        << "draft_max_tokens=" << speculative_options.max_draft_tokens << '\n'
        << "draft_min_tokens=" << speculative_options.min_draft_tokens << '\n'
        << "draft_initial_tokens=" << speculative_options.initial_draft_tokens
        << '\n'
        << "draft_rolling_window=" << speculative_options.rolling_window << '\n'
        << std::setprecision(std::numeric_limits<float>::max_digits10)
        << "draft_target_acceptance="
        << speculative_options.target_acceptance_rate << '\n'
        << "draft_adaptive="
        << (speculative_options.enable_adaptive_draft_length ? "true" : "false")
        << '\n'
        << "draft_batched_verification="
        << (speculative_options.use_batched_verification ? "true" : "false")
        << '\n'
        << "draft_target_verification=decode-equivalent-v1\n";
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

class QwenTextRunnerState final : public TextRunnerState {
public:
  QwenTextRunnerState(std::shared_ptr<const hip::QwenGpuModel> model,
                      models::qwen::ContinuationAdapter& adapter,
                      cache::Slot& slot,
                      speculative::SpeculativeOptions options)
      : model_(std::move(model)),
        executor_(&adapter.GetExecutor(slot)),
        draft_backend_(adapter.GetDraftBackend(slot)),
        adapter_(&adapter),
        slot_(&slot),
        frontier_(adapter.GetFrontier(slot).token),
        frontier_logits_(adapter.GetFrontier(slot).logits),
        frontier_published_(adapter.GetFrontier(slot).published),
        resume_tokens_(adapter.GetFrontier(slot).pending) {
    resume_tokens_.reserve(kQwenMaxResumeTokens);
    rollback_tokens_.reserve(kQwenMaxResumeTokens);
    if (draft_backend_) {
      verifier_ = std::make_unique<speculative::SpeculativeVerifier>(
          *executor_, *draft_backend_, options);
      executor_->SetPromptHiddenCapture(true,
                                        draft_backend_->TargetHiddenLayerIds());
    }
  }

  void SetCancellationCheck(const CancellationCheck& check) override {
    executor_->SetCancellationCheck(check);
  }
  ~QwenTextRunnerState() override { executor_->SetCancellationCheck({}); }

  class PrefillScope {
  public:
    explicit PrefillScope(QwenTextRunnerState& state)
        : state_(state), pending_size_(state.resume_tokens_.size()) {
      std::ranges::copy(state.resume_tokens_, pending_.begin());
      state_.adapter_->BeginPrefill(*state_.slot_);
    }
    ~PrefillScope() { state_.adapter_->FinishPrefill(*state_.slot_); }
    void Rollback() {
      state_.adapter_->RollbackPrefill(*state_.slot_);
      state_.resume_tokens_.assign(pending_.begin(),
                                   pending_.begin() + pending_size_);
    }
    PrefillScope(const PrefillScope&) = delete;
    PrefillScope& operator=(const PrefillScope&) = delete;

  private:
    QwenTextRunnerState& state_;
    std::array<TextRunnerToken, kQwenMaxResumeTokens> pending_{};
    std::size_t pending_size_;
  };
  [[nodiscard]] PrefillScope BeginPrefill() { return PrefillScope(*this); }

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    sequence_.clear();
    position_ = 0;
    frontier_.reset();
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
    rollback_position_.reset();
    rollback_tokens_.clear();
    rollback_logits_.clear();
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    try {
      auto usage = executor_->GetMemoryUsage();
      if (draft_backend_ != nullptr) {
        const auto draft = draft_backend_->GetMemoryUsage();
        usage.request_state_bytes += draft.request_state_bytes;
        usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      }
      return {
          .per_request_state_bytes = usage.request_state_bytes,
          .temporary_scratch_bytes = usage.temporary_scratch_bytes,
      };
    } catch (...) {
      return {};
    }
  }

  [[nodiscard]] bool HasDecodeFrontier() const {
    return adapter_->HasDecodeFrontier(*slot_);
  }

  [[nodiscard]] bool speculative() const noexcept {
    return verifier_ != nullptr;
  }

  void PrimeSpeculative(std::span<const TextRunnerToken> prompt,
                        bool decode_ready) {
    if (verifier_ == nullptr) {
      throw std::logic_error("Qwen state has no speculative verifier");
    }
    AcceptPrimed(prompt, verifier_->Prime(prompt, decode_ready), decode_ready);
  }

  /// Prepares this session's chunk for a prompt pass shared with others.
  void BeginSharedPrefill() {
    if (verifier_ != nullptr)
      verifier_->BeginPrompt(static_cast<std::uint32_t>(position_));
  }

  /// Takes over the shared pass's result for `tokens` at the current position.
  void FinishSharedPrefill(std::span<const TextRunnerToken> tokens,
                           TextRunnerToken next, bool decode_ready) {
    if (verifier_ == nullptr) {
      set_position(position_ + tokens.size());
      if (decode_ready)
        set_frontier(next);
      return;
    }
    verifier_->FinishPrompt(tokens, static_cast<std::uint32_t>(position_),
                            next);
    if (position_ == 0)
      AcceptPrimed(tokens, next, decode_ready);
    else
      AcceptExtended(tokens, next, decode_ready);
  }

  void PreparePrefixReuse(std::span<const TextRunnerToken> prefix) {
    if (position_ != prefix.size() || !frontier_.has_value()) {
      throw std::logic_error(
          "Qwen retained prefix does not match its target state");
    }
    if (verifier_ != nullptr) {
      verifier_->BeginRequest();
      sequence_.assign(prefix.begin(), prefix.end());
      // Verification's frontier may be a sampled draw. A new request must
      // select from its distribution again, including when it switches to
      // greedy sampling or omits the previously published pending token.
      if (!resume_tokens_.empty() && !frontier_logits_.empty()) {
        sampling::SamplerState greedy;
        frontier_ = greedy.Sample(frontier_logits_);
      }
    }
    frontier_published_ = false;
    rollback_position_.reset();
  }

  [[nodiscard]] bool HasResumeTokens() const noexcept { return !resume_tokens_.empty(); }

  bool ResumeGeneratedToken(TextRunnerToken token, bool decode_ready) {
    if (resume_tokens_.empty())
      return false;
    if (resume_tokens_.front() != token) {
      resume_tokens_.clear();
      return false;
    }
    resume_tokens_.erase(resume_tokens_.begin());
    // This token was already published by the previous request. Consume it
    // with decode arithmetic, exactly as AR did, before chunking the new
    // prompt suffix. Including it in a prefill chunk changes recurrent state.
    const auto position = static_cast<std::uint32_t>(position_);
    frontier_ = verifier_ != nullptr
                    ? verifier_->AdvanceCommittedToken(token, position)
                    : executor_->ForwardToken(token, position);
    if (verifier_ != nullptr)
      sequence_.push_back(token);
    ++position_;
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = executor_->CopyLastLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    return true;
  }

  void ExtendSpeculative(std::span<const TextRunnerToken> suffix,
                         bool decode_ready) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative prefix is not initialized");
    }
    if (sequence_.size() != position_) {
      throw std::logic_error(
          "Qwen speculative sequence does not match retained position");
    }
    AcceptExtended(
        suffix,
        verifier_->ExtendPrompt(suffix, static_cast<std::uint32_t>(position_),
                                decode_ready),
        decode_ready);
  }

  void AcceptPrimed(std::span<const TextRunnerToken> prompt,
                    TextRunnerToken next, bool decode_ready) {
    sequence_.clear();
    position_ = 0;
    AcceptExtended(prompt, next, decode_ready);
    resume_tokens_.clear();
    rollback_position_.reset();
  }

  void AcceptExtended(std::span<const TextRunnerToken> suffix,
                      TextRunnerToken next, bool decode_ready) {
    frontier_ = next;
    sequence_.insert(sequence_.end(), suffix.begin(), suffix.end());
    position_ += suffix.size();
    frontier_logits_.clear();
    if (decode_ready) {
      const auto logits = verifier_->CopyLastTargetLogits();
      frontier_logits_.assign(logits.begin(), logits.end());
    }
    frontier_published_ = false;
  }

  [[nodiscard]] TextRunnerToken SelectFrontier(
      sampling::SamplerState& sampler) const {
    if (!frontier_.has_value()) {
      throw std::logic_error("Qwen state has no next-token frontier");
    }
    if (sampler.config().can_use_unmodified_argmax() ||
        (verifier_ == nullptr && sampler.CanSelectArgmax(*frontier_))) {
      return *frontier_;
    }
    if (frontier_logits_.empty()) {
      return executor_->SampleLastLogits(sampler);
    }
    return executor_->SampleCachedLogits(frontier_logits_, sampler);
  }

  [[nodiscard]] bool PrepareSpeculativeDecode(std::size_t max_tokens,
                                              sampling::SamplerState& sampler,
                                              TextDecodeStep& result) {
    if (verifier_ == nullptr || !frontier_.has_value()) {
      throw std::logic_error("Qwen speculative state has no frontier");
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen speculative decode budget must be at least one token");
    }
    resume_tokens_.clear();
    if (!frontier_published_) {
      if (!sampler.config().can_use_unmodified_argmax())
        frontier_ = SelectFrontier(sampler);
      const auto logprobs =
          sampler.config().logprobs
              ? sampling::CollectLogprobs(CopyFrontierLogits(), *frontier_,
                                          sampler.config().logprobs)
              : std::nullopt;
      if (!AppendSpeculativeSelection(*frontier_, sampler, result, logprobs))
        return false;
      frontier_published_ = true;
    }
    return result.selections.size() < max_tokens;
  }

  [[nodiscard]] speculative::SpeculativeVerifier::StepRequest
  VerificationRequest(std::size_t remaining, sampling::SamplerState& sampler) {
    rollback_position_ = position_;
    rollback_tokens_.assign(1, *frontier_);
    rollback_logits_ = std::move(frontier_logits_);
    // Verification keeps its own EOS handling: the tokenizer stop set already
    // covers EOS, so a sentinel id here would change nothing. An ignore-EOS
    // request instead publishes the stop token in AppendSpeculativeSelection
    // and continues, at the cost of a window clipped on every EOS crossing.
    return {*verifier_,
            sequence_,
            static_cast<std::uint32_t>(position_),
            *frontier_,
            model_->GetTokenizer().GetEosTokenId(),
            static_cast<std::uint32_t>(std::min<std::size_t>(
                remaining, std::numeric_limits<std::uint32_t>::max())),
            sampler};
  }

  void FinishSpeculativeDecode(
      speculative::SpeculativeVerifier::StepResult verification,
      sampling::SamplerState& sampler, TextDecodeStep& result) {
    result.draft_rounds = verification.draft_count > 0 ? 1 : 0;
    result.draft_tokens = verification.draft_count;
    result.draft_accepted_tokens = verification.accepted_count;
    result.lookup_tokens = verification.lookup_tokens;
    result.lookup_accepted_tokens = verification.lookup_accepted_tokens;
    result.execution_plan = {
        .kind = verification.physical_width > 1
                    ? TextExecutionPlanKind::kBatched
                    : TextExecutionPlanKind::kSerial,
        .physical_width = verification.physical_width,
    };
    std::size_t index = 0;
    for (const TextRunnerToken token : verification.emitted_tokens) {
      auto logprobs = verification.logprobs.empty()
                          ? std::nullopt
                          : std::optional(verification.logprobs.at(index++));
      // Each prediction consumes one input, including a terminal prediction.
      // EOS itself remains the unconsumed frontier and is not published.
      ++position_;
      if (!AppendSpeculativeSelection(token, sampler, result,
                                      std::move(logprobs)))
        break;
      rollback_tokens_.push_back(token);
    }
    frontier_ = verification.next_token;
    frontier_logits_ = std::move(verification.next_token_logits);
    frontier_published_ = !result.stop;
    set_pending_token(frontier_published_ ? frontier_ : std::nullopt);
    if (verification.draft_count == 0)
      rollback_position_.reset();
  }

  void PrepareCancellation() {
    if (!rollback_position_)
      return;
    if (rollback_tokens_.empty() ||
        rollback_tokens_.size() > kQwenMaxResumeTokens ||
        rollback_logits_.empty())
      throw std::logic_error(
          "Qwen cancelled verification has no exact frontier");
    // Verification already saved the target state. Its target features are
    // still pending in the draft, so rewinding needs no new per-step copy.
    draft_backend_->DiscardPendingTargetContext(
        static_cast<std::uint32_t>(*rollback_position_));
    executor_->RestoreState();
    executor_->FinishVerification();
    position_ = *rollback_position_;
    sequence_.resize(position_);
    frontier_logits_ = std::move(rollback_logits_);
    sampling::SamplerState greedy;
    frontier_ = greedy.Sample(frontier_logits_);
    frontier_published_ = false;
    resume_tokens_ = std::move(rollback_tokens_);
    rollback_position_.reset();
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculative(
      std::size_t max_tokens, sampling::SamplerState& sampler) {
    TextDecodeStep result;
    sampling::SamplerState working_sampler = sampler;
    if (PrepareSpeculativeDecode(max_tokens, working_sampler, result)) {
      const auto request = VerificationRequest(
          max_tokens - result.selections.size(), working_sampler);
      auto verification = verifier_->VerifyStep(
          sequence_, request.position, request.current_token, request.eos_id,
          request.max_emitted_tokens, working_sampler);
      FinishSpeculativeDecode(std::move(verification), working_sampler, result);
    }
    sampler.SetRngState(working_sampler.rng_state());
    return result;
  }

  [[nodiscard]] hip::QwenGpuExecutor& executor() const { return *executor_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] const std::optional<TextRunnerToken>& frontier()
      const noexcept {
    return frontier_;
  }
  void set_frontier(TextRunnerToken frontier) noexcept {
    frontier_ = frontier;
    frontier_logits_.clear();
    frontier_published_ = false;
    resume_tokens_.clear();
  }
  [[nodiscard]] std::vector<float> CopyFrontierLogits() const {
    if (!frontier_logits_.empty()) {
      return frontier_logits_;
    }
    const auto logits = executor_->CopyLastLogits();
    return {logits.begin(), logits.end()};
  }
  void RestoreFrontierLogits(std::vector<float> logits) {
    frontier_logits_ = std::move(logits);
  }
  [[nodiscard]] const std::vector<TextRunnerToken>& pending_tokens()
      const noexcept {
    return resume_tokens_;
  }
  void set_pending_token(std::optional<TextRunnerToken> token) {
    resume_tokens_.clear();
    if (token)
      resume_tokens_.push_back(*token);
  }
  void RestorePendingTokens(std::span<const TextRunnerToken> tokens) {
    resume_tokens_.assign(tokens.begin(), tokens.end());
    rollback_position_.reset();
  }

private:
  bool AppendSpeculativeSelection(
      TextRunnerToken token, sampling::SamplerState& sampler,
      TextDecodeStep& result,
      std::optional<sampling::TokenLogprobs> logprobs = {}) {
    if (stop_at_eos() && model_->GetTokenizer().IsStopToken(token)) {
      result.terminal_logprobs = std::move(logprobs);
      result.stop = true;
      return false;
    }
    result.selections.push_back({
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    });
    sequence_.push_back(token);
    set_pending_token(token);
    sampler.Accept(token);
    return true;
  }

  std::shared_ptr<const hip::QwenGpuModel> model_;
  hip::QwenGpuExecutor* executor_{};
  std::unique_ptr<speculative::SpeculativeVerifier> verifier_;
  // Owned by the verifier for standalone execution, or by the component slot.
  hip::QwenDFlashGpuDraftBackend* draft_backend_{nullptr};
  models::qwen::ContinuationAdapter* adapter_{};
  cache::Slot* slot_{};
  std::vector<TextRunnerToken> sequence_;
  std::size_t position_{0};
  std::optional<TextRunnerToken>& frontier_;
  std::vector<float>& frontier_logits_;
  bool& frontier_published_;
  std::vector<TextRunnerToken>& resume_tokens_;
  std::optional<std::size_t> rollback_position_;
  std::vector<TextRunnerToken> rollback_tokens_;
  std::vector<float> rollback_logits_;
};

QwenTextRunnerState& RequireQwenState(TextRunnerState& state) {
  auto* qwen = dynamic_cast<QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

const QwenTextRunnerState& RequireQwenState(const TextRunnerState& state) {
  const auto* qwen = dynamic_cast<const QwenTextRunnerState*>(&state);
  if (qwen == nullptr) {
    throw std::logic_error("text runner state is not Qwen");
  }
  return *qwen;
}

// Owns a four-byte device buffer and a private stream from load, so probing
// a lost context needs no allocation. HIP context loss is sticky: after a GPU
// reset even this memset fails with a hard error. Only such an error marks the
// device lost; a memset still pending at the deadline may be queued behind
// long kernels on the shared hardware queues, so it counts as usable.
class HipTextModelRunner : public TextModelRunner {
public:
  HipTextModelRunner() {
    HIP_CHECK(hipStreamCreateWithFlags(&probe_stream_, hipStreamNonBlocking));
    if (const auto error = hipMalloc(&probe_buffer_, sizeof(std::uint32_t));
        error != hipSuccess) {
      hip::LogCleanupError(hipStreamDestroy(probe_stream_));
      throw std::runtime_error(std::string("device probe allocation: ") +
                               hipGetErrorString(error));
    }
  }
  ~HipTextModelRunner() override {
    hip::LogCleanupError(hipFree(probe_buffer_));
    hip::LogCleanupError(hipStreamDestroy(probe_stream_));
  }
  HipTextModelRunner(const HipTextModelRunner&) = delete;
  HipTextModelRunner& operator=(const HipTextModelRunner&) = delete;
  HipTextModelRunner(HipTextModelRunner&&) = delete;
  HipTextModelRunner& operator=(HipTextModelRunner&&) = delete;

  [[nodiscard]] DeviceProbeStatus PollDevice() const override {
    if (!probe_pending_) {
      // Clear the failed work unit's thread-local error before probing.
      (void)hipGetLastError();
      if (hipMemsetAsync(probe_buffer_, 0, sizeof(std::uint32_t),
                         probe_stream_) != hipSuccess ||
          hipGetLastError() != hipSuccess)
        return DeviceProbeStatus::kLost;
      probe_pending_ = true;
    }
    const auto status = hipStreamQuery(probe_stream_);
    if (status == hipErrorNotReady)
      return DeviceProbeStatus::kPending;
    probe_pending_ = false;
    return status == hipSuccess ? DeviceProbeStatus::kUsable
                                : DeviceProbeStatus::kLost;
  }

  [[nodiscard]] bool DeviceUsable() const override {
    constexpr auto kTimeout = std::chrono::seconds(5);
    const auto deadline = Clock::now() + kTimeout;
    for (;;) {
      const auto status = PollDevice();
      if (status == DeviceProbeStatus::kUsable)
        return true;
      if (status == DeviceProbeStatus::kLost)
        return false;
      if (Clock::now() >= deadline) {
        Logger::Warn("scheduler", "event=device_probe_timeout timeout_s=" +
                                      std::to_string(kTimeout.count()));
        return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }

private:
  hipStream_t probe_stream_{};
  void* probe_buffer_{};
  mutable bool probe_pending_{false};
};

template<typename AdapterType>
std::unique_ptr<ComponentCacheResources> CreateHipComponentCacheResources(
    std::unique_ptr<AdapterType> adapter, cache::ResourceLedger& ledger) {
  struct Backing {
    hip::TransferPool streams{64};
    std::unique_ptr<hip::CommittedBackingPool> pool;
    std::map<std::uint32_t, std::size_t> component_classes;
    // Keeps checkpoint rows in the session pages that hold them; null where
    // rows are copied to the pool instead.
    std::shared_ptr<mem::SharedRows> shared;
    std::atomic<std::size_t> shared_bytes{0};
    std::size_t payload_capacity{0};
  };
  auto result = std::make_unique<ComponentCacheResources>();
  result->adapter = std::move(adapter);
  auto backing = std::make_shared<Backing>();
  result->transfer_batch_size = 16;
  const auto rounded = [](std::size_t bytes) {
    return (bytes + 4095) / 4096 * 4096;
  };
  for (const auto& d : result->adapter->Components()) {
    const auto bytes = rounded(d.kind == cache::ComponentKind::kPrivateState
                                   ? d.state_bytes
                                   : d.row_bytes * d.rows_per_chunk);
    backing->component_classes.emplace(d.id.value, bytes);
  }
  // The remainder belongs to index, histories, disk catalog and queue
  // metadata. The pools charge their own per-block allocator headroom.
  result->commit_backing = [backing, &ledger, adapter = result->adapter.get()](
                               std::size_t budget) {
    const auto plan = static_cast<AdapterType*>(adapter)->BackingPlan(budget);
    if (plan.size() != 1)
      throw std::invalid_argument("insufficient component backing budget");
    const auto& allocation = plan.front();
    // Pages commit as captures need them. A payload cannot span segments,
    // so segments of about 128 MiB bound registration pauses and stranded
    // edge space, fitting at least two of the largest payloads. Prefill
    // chunks prepare backing before GPU work, after any fallback capture.
    // Growth stops when the host keeps less than its reserve.
    std::size_t largest = 0;
    for (const auto& [id, bytes] : backing->component_classes)
      largest = std::max(largest, bytes);
    const auto block = allocation.block_bytes;
    const auto target =
        std::max<std::size_t>(std::size_t{128} << 20, 2 * largest) / block;
    const auto parts =
        std::max<std::size_t>((allocation.blocks + target - 1) / target, 1);
    const auto segment = (allocation.blocks + parts - 1) / parts * block;
    struct Limited {
      std::mutex mutex;
      std::chrono::steady_clock::time_point refused;
      bool active{};
    };
    backing->pool = std::make_unique<hip::CommittedBackingPool>(
        ledger,
        hip::BackingPoolConfig{
            allocation.blocks * allocation.block_bytes +
                allocation.metadata_bytes,
            allocation.block_bytes, allocation.metadata_bytes, segment,
            [limited = std::make_shared<Limited>()](std::size_t bytes) {
              const std::lock_guard lock(limited->mutex);
              const auto now = std::chrono::steady_clock::now();
              // Pressure retries ask once per capture; recheck at most
              // once a second while the host is short.
              if (limited->active &&
                  now - limited->refused < std::chrono::seconds(1))
                return false;
              const auto ceiling = HostSnapshotCeilingBytes();
              // Pinned host pages come out of the same device heap that
              // session and scratch allocations draw on; keep its dispatch
              // reserve so they do not fall back to managed memory.
              std::size_t heap_free = 0, heap_total = 0;
              const bool heap_fits =
                  hipMemGetInfo(&heap_free, &heap_total) == hipSuccess &&
                  hip::HeapFitsAboveReserve(heap_free, bytes);
              if (ceiling >= bytes && heap_fits) {
                limited->active = false;
                return true;
              }
              if (!limited->active)
                Logger::Warn(
                    "cache",
                    "schema=component-cache-v1 "
                    "event=backing_limited reason=" +
                        std::string(heap_fits ? "host_reserve "
                                              : "device_heap_reserve ") +
                        "segment_bytes=" + std::to_string(bytes) +
                        " host_headroom_bytes=" + std::to_string(ceiling) +
                        " device_heap_free_bytes=" + std::to_string(heap_free));
              limited->active = true;
              limited->refused = now;
              return false;
            }});
    // Prepare a bounded reserve before readiness. The first shared-prefix
    // capture needs more than one segment; preparing 2 GiB avoids moving
    // registration onto that request's capture or decode path.
    backing->pool->GrowAhead(2ULL << 30);
    backing->pool->WaitForGrowth();
    Logger::Info(
        "cache",
        "schema=component-cache-v1 event=backing_prepared committed_bytes=" +
            std::to_string(backing->pool->CommittedBytes()) +
            " long_term_pinned_bytes=" +
            std::to_string(backing->pool->LongTermPinnedBytes()));
    backing->payload_capacity = allocation.blocks * allocation.block_bytes;
    backing->shared = mem::CreateSharedRows();
  };
  result->prepare_prefill = [backing](std::size_t tokens) {
    // Prepare after any fallback capture, alongside actual prefill work.
    // Short turns need a smaller reserve for private states and row tails.
    backing->pool->GrowAhead((tokens >= 512 ? 2ULL : 1ULL) << 30);
  };
  result->prepare_capture = [backing](std::size_t bytes) {
    if (backing->pool)
      backing->pool->GrowAhead(bytes);
  };
  result->await_capture = [backing] {
    if (backing->pool)
      backing->pool->WaitForGrowth();
  };
  result->committed_backing_bytes = [backing] {
    return backing->pool ? backing->pool->CommittedBytes() : std::size_t{0};
  };
  result->can_capture = [backing](auto payloads) {
    return backing->pool->CanFit(payloads);
  };
  result->owner = backing;
  result->stream = [backing]() -> std::unique_ptr<cache::Stream> {
    return backing->streams.TryAcquire();
  };
  result->share =
      [backing, &ledger](
          const cache::PayloadRequest& request,
          std::span<const std::byte> view) -> std::optional<cache::Payload> {
    if (!backing->shared || view.size() != request.bytes)
      return std::nullopt;
    // Within the part of the budget the pool has not committed. Past it
    // the budget is in pool blocks, free or not: the rows go there.
    const auto committed = backing->pool ? backing->pool->CommittedBytes() : 0;
    if (committed + backing->shared_bytes.load(std::memory_order_relaxed) +
            request.bytes >
        backing->payload_capacity)
      return std::nullopt;
    auto rows = backing->shared->Share(view);
    if (!rows)
      return std::nullopt;
    cache::ResourceReservation reservation;
    try {
      reservation = ledger.ReserveShared(request.bytes);
    } catch (const cache::ResourceExhausted&) {
      return std::nullopt;
    }
    // The payload's owner: the shared page, counted until it is dropped.
    struct Counted {
      std::shared_ptr<const void> rows;
      std::shared_ptr<Backing> backing;
      std::size_t bytes;
      ~Counted() {
        backing->shared_bytes.fetch_sub(bytes, std::memory_order_relaxed);
      }
    };
    const auto* const data = rows.get();
    backing->shared_bytes.fetch_add(request.bytes, std::memory_order_relaxed);
    auto counted =
        std::make_shared<Counted>(std::move(rows), backing, request.bytes);
    return cache::Payload::Committed(
        reservation.Convert(),
        std::shared_ptr<const void>(std::move(counted), data));
  };
  result->allocate = [backing](const cache::PayloadRequest& request) {
    // Bound the logical capture, then assign whole shared backing pages.
    const auto capacity =
        backing->component_classes.at(request.component.value);
    if (request.bytes > capacity)
      throw std::logic_error("component capture exceeds its backing class");
    const auto category =
        request.category == cache::ResourceCategory::kBackingAssigned
            ? cache::ResourceCategory::kBackingAssigned
            : request.category;
    const auto segments = backing->pool->PageCommitAllocations();
    const auto started = std::chrono::steady_clock::now();
    auto block = backing->pool->TryAcquire(category, request.bytes);
    if (backing->pool->PageCommitAllocations() != segments)
      Logger::Info(
          "cache",
          "schema=component-cache-v1 event=backing_grown committed_bytes=" +
              std::to_string(backing->pool->CommittedBytes()) + " segments=" +
              std::to_string(backing->pool->PageCommitAllocations()) +
              " long_term_pinned_bytes=" +
              std::to_string(backing->pool->LongTermPinnedBytes()) +
              " acquire_ms=" +
              std::to_string(std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - started)
                                 .count()));
    if (!block)
      throw cache::ResourceExhausted();
    // Do not start registration between a capture's allocations and copies.
    // Each prefill chunk prepares its own reserve before GPU work.
    auto owner = std::make_shared<hip::BackingBlock>(std::move(*block));
    return ComponentCaptureBuffer{
        owner->Bytes(),
        [owner] {
          owner->Convert();
          return std::move(*owner).TakePayload();
        },
        backing->pool.get(),
        [owner, request](cache::SlotLease& lease, auto source) {
          return cache::Payload::Borrowed(
              std::move(*owner).Borrow(lease, request.component, request.first,
                                       request.end, request.bytes, source));
        }};
  };
  result->staging = [](std::size_t bytes) {
    auto allocation = std::make_shared<hip::HostAllocations>();
    void* data = nullptr;
    const auto status =
        allocation->Allocate(&data, bytes, hipHostMallocCoherent);
    if (status != hipSuccess)
      throw std::runtime_error(hipGetErrorString(status));
    auto owner = std::shared_ptr<void>(std::move(allocation), data);
    std::memset(data, 0, bytes);
    return cache::StagingAllocation{std::move(owner),
                                    {static_cast<std::uint8_t*>(data), bytes}};
  };
  result->copy_observed_rows = [](auto source, auto destination,
                                  cache::Stream& stream) {
    return dynamic_cast<hip::TransferStream&>(stream).Copy(
        destination.data(), source.data(), destination.size(),
        hip::CopyDirection::kDeviceToHost, destination.size());
  };
  return result;
}

class QwenTextRunner final : public HipTextModelRunner {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  // Batch contract (see TextModelRunner): native DecodeBatch/AdvanceBatch;
  // native merged advance + prefill chunk (non-DFlash); native merged DFlash
  // decode + prefill chunk (DecodeBatchWithPrefillChunk, lanes then chunk).
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return mbufo::models::qwen::DecodeKernel();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  /// Shared weights for serve-side single-prefill features (embeddings).
  /// The weights stay owned by the runner; the backend caches one executor
  /// over them (see Impl) instead of rebuilding it per request.
  [[nodiscard]] std::shared_ptr<const hip::QwenGpuModel> QwenModel()
      const noexcept {
    return model_;
  }
  [[nodiscard]] std::shared_ptr<const void> QwenSharedWeights() const override {
    return model_;
  }
  [[nodiscard]] std::pair<std::shared_ptr<const void>,
                          std::shared_ptr<const void>>
  QwenRerankBundle() const override {
    return {model_,
            std::shared_ptr<const void>(
                std::make_shared<hip::QwenExecutionPolicy>(execution_policy_))};
  }
  [[nodiscard]] hip::QwenExecutionPolicy ExecutionPolicy() const noexcept {
    return execution_policy_;
  }
  QwenTextRunner(
      std::shared_ptr<const hip::QwenGpuModel> model, std::uint32_t max_context,
      std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model = nullptr,
      speculative::SpeculativeOptions speculative_options = {},
      std::string artifact_fingerprint = {},
      std::string draft_artifact_fingerprint = {},
      hip::QwenExecutionPolicy execution_policy =
          hip::QwenExecutionPolicy::Production())
      : model_(std::move(model)),
        dflash_model_(std::move(dflash_model)),
        max_context_(max_context),
        speculative_options_(speculative_options),
        execution_policy_(execution_policy) {
    if (!artifact_fingerprint.empty()) {
      const bool speculative = dflash_model_ != nullptr;
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = QwenCompatibilityIdentity(
              artifact_fingerprint, draft_artifact_fingerprint, max_context_,
              execution_policy_, speculative, speculative_options_),
          .payload_version = kQwenComponentPayloadVersion,
      };
      component_identity_ = persistence_->compatibility_identity;
    } else {
      std::ostringstream identity;
      identity << "schema=mbufo-process-qwen-component-v2\n"
               << "model_instance=" << model_.get() << '\n'
               << "draft_instance=" << dflash_model_.get() << '\n'
               << "context_tokens=" << max_context_ << '\n';
      const auto canonical = identity.str();
      component_identity_.assign(canonical.begin(), canonical.end());
    }
  }

  [[nodiscard]] bool UsesComponentCache() const override { return true; }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto resources = CreateHipComponentCacheResources(
        std::make_unique<models::qwen::ContinuationAdapter>(
            model_, max_context_, component_identity_, execution_policy_,
            dflash_model_,
            hip::QwenDFlashGpuDraftConfig{
                .max_context = max_context_,
                .max_draft_tokens = speculative_options_.max_draft_tokens,
                .policy = speculative_options_.dflash_policy},
            &ledger),
        ledger);
    // Qwen's 256-row chunks are small. Preserve a bounded group before
    // waiting, instead of synchronizing every half-MiB range individually.
    resources->reassignment_batch_size = 16;
    const auto& adapter =
        static_cast<models::qwen::ContinuationAdapter&>(*resources->adapter);
    resources->pinned_bytes = [qwen = &adapter] {
      return qwen->PinnedCaptureBytes();
    };
    return resources;
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    return std::make_unique<QwenTextRunnerState>(
        model_, dynamic_cast<models::qwen::ContinuationAdapter&>(adapter), slot,
        speculative_options_);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& qwen = RequireQwenState(state);
    qwen.set_position(position);
    if (!qwen.frontier())
      qwen.set_frontier(
          0);  // Partial prefill: the suffix computes its frontier.
  }
  [[nodiscard]] bool HasDecodeFrontier(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).HasDecodeFrontier();
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool speculative_enabled = dflash_model_ != nullptr;
    return {
        .model_id = model_->GetConfig().model_name,
        .state_abi =
            std::string(QwenStateAbi(
                speculative_enabled, execution_policy_.UsesFp16AttentionKv(),
                execution_policy_.UsesBf16RecurrentState())) +
            "-component-v2",
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = !speculative_enabled,
                .incremental_text_is_exact = true,
                .multi_token_decode = speculative_enabled,
                .batched_multi_token_decode =
                    speculative_enabled && MaximumDecodeBatchWidth() > 1,
                .batched_multi_token_decode_max_width =
                    speculative_enabled ? MaximumDecodeBatchWidth() : 0,
                .prefix_reuse = true,
                .partial_prefill_retention = true,
                .prefill_rollback = true,
                .mixed_prefill_decode = true,
                .layered_prefill = true,
                .prefill_chunks_at_frontier = true,
                .shared_prefill_chunks = true,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    auto usage = hip::QwenGpuExecutor::EstimateMemoryUsage(
        model_->GetConfig(), max_context_, execution_policy_);
    usage.request_state_bytes += hip::QwenGpuArena::RecurrentStateBytes(
        model_->GetConfig(), execution_policy_);
    std::size_t resident_weights = model_->GetResidentBytes();
    if (dflash_model_ != nullptr) {
      const auto draft = hip::QwenDFlashGpuExecutor::EstimateMemoryUsage(
          *dflash_model_, max_context_, MaximumDecodeBatchWidth());
      usage.request_state_bytes += draft.request_state_bytes;
      usage.temporary_scratch_bytes += draft.temporary_scratch_bytes;
      resident_weights += dflash_model_->GetPackedWeightBytes();
    }
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    // Snapshot buffers are device allocations, but on a unified-memory APU
    // they are carved from the same RAM as every host allocation, and HIP's
    // free figure does not see host pressure. Cap them by the host budget too.
    std::size_t snapshot_capacity = HostSnapshotBudgetBytes();
    std::size_t snapshot_ceiling = HostSnapshotCeilingBytes();
    if (capacity.has_value()) {
      snapshot_capacity = std::min(snapshot_capacity, *capacity);
      snapshot_ceiling = std::min(snapshot_ceiling, *capacity);
    }
    return {
        .resident_weights_bytes = resident_weights,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = usage.request_state_bytes,
        .temporary_scratch_bytes = usage.temporary_scratch_bytes,
        .retained_snapshot_capacity_bytes = snapshot_capacity,
        .retained_snapshot_ceiling_bytes = snapshot_ceiling,
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    // Report actual session widths, including C6. Speculation reserves up to
    // eight token rows per session in the coordinator's existing scratch.
    // (Qwen3.8 Flash-Next MTP is different: 17 rows per session —
    // max_draft_tokens 16 + anchor — see rocm::kMtpMaxChain.)
    for (std::size_t width = 2; width <= MaximumDecodeBatchWidth(); ++width) {
      plans.push_back({
          .kind = TextExecutionPlanKind::kBatched,
          .physical_width = width,
      });
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->GetTokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->GetTokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->GetTokenizer().GetVocabSize());
  }

  // llama.cpp's Qwen3-Coder format forces "\n</think>" and also ends
  // reasoning at a tool call.
  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kQwen);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "\n</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::qwen::DescribeQwenAttentionGeometry(*model_),
        models::qwen::DescribeQwenAttentionKernels(),
        models::qwen::DescribeQwenKvSupport(model_->GetConfig().head_dim)};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto moe_geom = models::qwen::DescribeQwenMoeGeometry(*model_);
    const bool is_moe = moe_geom.moe_layers > 0;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = is_moe ? "qwen35moe" : "qwen";
    d.moe = is_moe;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    d.moe_geometry = moe_geom;
    if (is_moe) {
      d.moe_kernels = models::qwen::DescribeQwenMoeKernels();
    }
    d.continuation = {ContinuationFeature::Yes(), ContinuationFeature::Yes(),
                      ContinuationFeature::Yes()};
    return d;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->GetTokenizer().Encode(text);
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderQwenPrompt(request, max_context_);
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->GetTokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    return PrepareQwenPrompt(request, model_->GetTokenizer(),
                             model_->VisionEncoder(), max_context_,
                             image_cache_);
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    return CountQwenPromptTokens(request, model_->GetTokenizer(),
                                 model_->VisionEncoder(), max_context_,
                                 image_cache_);
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    RequireQwenState(state).executor().ConfigureVision(QwenPrompt(context),
                                                       model_->VisionEncoder());
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_).enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->GetTokenizer().Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error(
        "Qwen execution slots are owned by the component cache");
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& qwen = RequireQwenState(state);
    qwen.PreparePrefixReuse(prefix);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qwen = RequireQwenState(state);
    // Keep the entry recurrence pinned so cancellation can stop between
    // layers without discarding already completed prompt work.
    auto activity = qwen.BeginPrefill();
    // Arm the layer-group yield the scheduler asked for (1 = unsplit).
    struct YieldScope {
      hip::QwenGpuExecutor& executor;
      explicit YieldScope(hip::QwenGpuExecutor& e) : executor(e) {}
      ~YieldScope() { executor.SetPrefillYield(1, {}); }
    } yield_scope(qwen.executor());
    if (state.prefill_yield_groups() > 1)
      qwen.executor().SetPrefillYield(state.prefill_yield_groups(),
                                      [&state] { state.YieldPrefill(); });
    try {
      if (offset != qwen.position()) {
        throw std::logic_error(
            "Qwen prefill offset does not match retained state");
      }
      if (offset >= prompt.size()) {
        throw std::logic_error("Qwen prefill has no remaining input");
      }
      max_input_tokens = std::min<std::size_t>(
          max_input_tokens, qwen.executor().GetMaxPromptBatch());
      if (max_input_tokens != 0 && offset != 0 &&
          qwen.ResumeGeneratedToken(prompt[offset],
                                    offset + 1 == prompt.size())) {
        return {.consumed_tokens = 1,
                .decode_ready = offset + 1 == prompt.size()};
      }
      if (qwen.speculative()) {
        if (offset == 0) {
          const auto consumed = std::min(max_input_tokens, prompt.size());
          if (consumed == 0) {
            throw std::logic_error(
                "Qwen prefill requires a nonzero token budget");
          }
          qwen.PrimeSpeculative(prompt.first(consumed),
                                consumed == prompt.size());
          return {.consumed_tokens = consumed,
                  .decode_ready = consumed == prompt.size()};
        }
        const std::size_t consumed =
            std::min(max_input_tokens, prompt.size() - offset);
        if (consumed == 0) {
          throw std::logic_error(
              "Qwen DFlash retained prefix has no suffix to prefill");
        }
        qwen.ExtendSpeculative(prompt.subspan(offset, consumed),
                               offset + consumed == prompt.size());
        return {
            .consumed_tokens = consumed,
            .decode_ready = offset + consumed == prompt.size(),
        };
      }

      const std::size_t consumed =
          std::min(max_input_tokens, prompt.size() - offset);
      const bool decode_ready = offset + consumed == prompt.size();
      const auto frontier = qwen.executor().ForwardPromptBatch(
          prompt.subspan(offset, consumed), static_cast<std::uint32_t>(offset),
          decode_ready);
      qwen.set_position(offset + consumed);
      if (decode_ready) {
        qwen.set_frontier(frontier);
      }
      return {
          .consumed_tokens = consumed,
          .decode_ready = decode_ready,
      };
    } catch (const hip::QwenPrefillCancelled&) {
      activity.Rollback();
      return {.interrupted = true};
    }
  }

  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return &mixed_batch_;
  }
  [[nodiscard]] const JointPrefillCapable* JointPrefillOps()
      const noexcept override {
    return &joint_prefill_;
  }
  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return (dflash_model_ != nullptr && MaximumDecodeBatchWidth() > 1)
               ? &batched_decode_
               : nullptr;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return dflash_model_ == nullptr ? &batched_advance_ : nullptr;
  }
  [[nodiscard]] const CooperativePrefillCapable* CooperativePrefillOps()
      const noexcept override {
    return &cooperative_prefill_;
  }

  struct CooperativePrefillImpl final : public CooperativePrefillCapable {
    [[nodiscard]] bool SupportsYield() const noexcept override { return true; }
    [[nodiscard]] bool SupportsRollback() const noexcept override {
      return true;
    }
  };

  // Concurrently admitted prompts join one pass over their concatenated rows
  // (QwenGpuExecutor::ForwardPromptBatchMulti), so every weight is read once;
  // with DFlash each session's draft then reads its own captured states.
  struct JointPrefillImpl final : public JointPrefillCapable {
    const QwenTextRunner* owner;
    explicit JointPrefillImpl(const QwenTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus PrefillChunks(
        std::span<TextRunnerPrefillLane> lanes) const override {
      constexpr std::size_t kMaxLanes = 8;
      struct Pick {
        std::size_t lane;
        std::size_t consumed;
        bool last;
      };
      std::vector<Pick> picks;
      std::size_t rows = 0;
      std::size_t cap = 0;
      for (std::size_t i = 0; i < lanes.size() && picks.size() < kMaxLanes;
           ++i) {
        auto& lane = lanes[i];
        auto& qwen = RequireQwenState(lane.state.get());
        if (qwen.HasResumeTokens() || lane.offset != qwen.position() ||
            lane.offset >= lane.prompt.size() || lane.max_input_tokens == 0)
          continue;
        if (cap == 0)
          cap = qwen.executor().GetMaxPromptBatch();
        const std::size_t consumed = std::min<std::size_t>(
            {lane.max_input_tokens, lane.prompt.size() - lane.offset,
             qwen.executor().GetMaxPromptBatch()});
        if (rows + consumed > cap)
          continue;
        rows += consumed;
        picks.push_back(
            {i, consumed, lane.offset + consumed == lane.prompt.size()});
      }
      if (picks.size() < 2)
        return BatchExecStatus::kRefused;
      std::vector<hip::QwenPromptBatchItem> items;
      items.reserve(picks.size());
      std::vector<std::unique_ptr<QwenTextRunnerState::PrefillScope>> scopes;
      scopes.reserve(picks.size());
      for (const auto& pick : picks) {
        auto& lane = lanes[pick.lane];
        auto& qwen = RequireQwenState(lane.state.get());
        scopes.push_back(
            std::make_unique<QwenTextRunnerState::PrefillScope>(qwen));
        items.push_back({&qwen.executor(),
                         lane.prompt.subspan(lane.offset, pick.consumed),
                         static_cast<std::uint32_t>(lane.offset), pick.last});
      }
      std::vector<TextRunnerToken> frontiers;
      try {
        for (const auto& pick : picks)
          RequireQwenState(lanes[pick.lane].state.get()).BeginSharedPrefill();
        frontiers = hip::QwenGpuExecutor::ForwardPromptBatchMulti(items);
      } catch (const hip::QwenPrefillCancelled&) {
        // One request stopped; the others go on without it.
        for (auto& scope : scopes)
          scope->Rollback();
        return BatchExecStatus::kRefused;
      } catch (const std::logic_error&) {
        for (auto& scope : scopes)
          scope->Rollback();
        return BatchExecStatus::kRefused;
      } catch (...) {
        for (auto& scope : scopes)
          scope->Rollback();
        throw;
      }
      if (std::getenv("MBUFO_MIXED_TRACE") != nullptr)
        std::cerr << "[qwen-multiprefill] lanes=" << picks.size()
                  << " rows=" << rows << '\n';
      for (std::size_t k = 0; k < picks.size(); ++k) {
        auto& lane = lanes[picks[k].lane];
        auto& qwen = RequireQwenState(lane.state.get());
        qwen.FinishSharedPrefill(
            lane.prompt.subspan(lane.offset, picks[k].consumed), frontiers[k],
            picks[k].last);
        lane.step = {.consumed_tokens = picks[k].consumed,
                     .decode_ready = picks[k].last};
        lane.ran = true;
      }
      return BatchExecStatus::kExecuted;
    }
  };

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    const TextRunnerToken token = qwen.SelectFrontier(sampler);
    auto logprobs =
        sampler.config().logprobs
            ? sampling::CollectLogprobs(qwen.CopyFrontierLogits(), token,
                                        sampler.config().logprobs)
            : std::nullopt;
    if (EndsTurn(qwen, model_->GetTokenizer(), token))
      return {.stop = true,
              .token = token,
              .piece = {},
              .logprobs = std::move(logprobs)};
    // Keep the selected token separate from the argmax frontier: sampled
    // cancellation and prompt snapshot restore must not replace that argmax.
    qwen.set_pending_token(token);
    return {
        .stop = false,
        .token = token,
        .piece = std::string(model_->GetTokenizer().DecodeToken(token)),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& qwen = RequireQwenState(state);
    if (qwen.speculative()) {
      throw std::logic_error(
          "Qwen DFlash decoding requires a multi-token decode step");
    }
    if (!qwen.frontier().has_value()) {
      throw std::logic_error("Qwen decode state has no retained frontier");
    }
    const auto frontier = qwen.executor().ForwardToken(
        token, static_cast<std::uint32_t>(qwen.position()));
    qwen.set_position(qwen.position() + 1);
    qwen.set_frontier(frontier);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  // The verifier draws every token through a copy of the request's own sampler
  // (temperature, penalties, grammar, reasoning budget), and a DFlash session
  // has no single-token step to fall back to.
  [[nodiscard]] bool SupportsConstrainedSpeculative() const noexcept override {
    return dflash_model_ != nullptr;
  }
  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& qwen = RequireQwenState(state);
    if (!qwen.speculative()) {
      return DecodeSingleStep(state, sampler);
    }
    return qwen.DecodeSpeculative(max_tokens, sampler);
  }

  struct BatchedDecodeImpl final : public BatchedDecodeCapable {
    const QwenTextRunner* owner;
    explicit BatchedDecodeImpl(const QwenTextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override {
      return owner->MaximumDecodeBatchWidth();
    }
    [[nodiscard]] BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (owner->dflash_model_ == nullptr || decodes.size() < 2 ||
          decodes.size() > owner->MaximumDecodeBatchWidth()) {
        return BatchExecStatus::kRefused;
      }
      *steps_out = owner->DecodeSpeculativeLanes(decodes);
      return BatchExecStatus::kExecuted;
    }
  };

  // One DFlash speculative step for every lane (two or more): per-lane draft
  // and accept logic, one shared verify pass (VerifyBatch). Used unchanged by
  // DecodeBatch and by the merged step, so both run the same lane arithmetic.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeSpeculativeLanes(
      std::span<const TextRunnerDecode> decodes) const {
    std::vector<TextDecodeStep> steps(decodes.size());
    std::vector<QwenTextRunnerState*> states;
    std::vector<sampling::SamplerState> samplers;
    std::vector<speculative::SpeculativeVerifier::StepRequest> requests;
    std::vector<std::size_t> indices;
    states.reserve(decodes.size());
    samplers.reserve(decodes.size());
    requests.reserve(decodes.size());
    indices.reserve(decodes.size());
    for (std::size_t index = 0; index < decodes.size(); ++index) {
      const auto& decode = decodes[index];
      auto& state = RequireQwenState(decode.state.get());
      states.push_back(&state);
      auto& sampler = samplers.emplace_back(decode.sampler.get());
      if (state.PrepareSpeculativeDecode(decode.max_tokens, sampler,
                                         steps[index])) {
        requests.push_back(state.VerificationRequest(
            decode.max_tokens - steps[index].selections.size(), sampler));
        indices.push_back(index);
      }
    }
    auto verified = speculative::SpeculativeVerifier::VerifyBatch(requests);
    for (std::size_t item = 0; item < indices.size(); ++item) {
      const std::size_t index = indices[item];
      states[index]->FinishSpeculativeDecode(std::move(verified[item]),
                                             samplers[index], steps[index]);
    }
    for (std::size_t index = 0; index < decodes.size(); ++index)
      decodes[index].sampler.get().SetRngState(samplers[index].rng_state());
    return steps;
  }

  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const QwenTextRunner* owner;
    explicit BatchedAdvanceImpl(const QwenTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (owner->dflash_model_ != nullptr) {
        throw std::logic_error(
            "Qwen DFlash sessions do not support batch advance");
      }
      if (advances.size() < 2 || advances.size() > 8) {
        throw std::invalid_argument(
            "Qwen batched decode requires two to eight sessions");
      }
      // Blocked-Q8 KV (the production default) has no batched decode kernel:
      // ForwardTokenBatch refuses it, so the host runs each session serially.
      if (owner->execution_policy_.UsesBlockedAttentionKv()) {
        return BatchExecStatus::kRefused;
      }

      std::vector<hip::QwenGpuBatchItem> items;
      std::vector<QwenTextRunnerState*> states;
      items.reserve(advances.size());
      states.reserve(advances.size());
      for (const auto& advance : advances) {
        auto& qwen = RequireQwenState(advance.state.get());
        if (!qwen.frontier().has_value()) {
          throw std::logic_error("Qwen batched state has no retained frontier");
        }
        states.push_back(&qwen);
        items.push_back({
            .executor = &qwen.executor(),
            .token_id = advance.token,
            .position = static_cast<std::uint32_t>(qwen.position()),
        });
      }

      const auto frontiers = hip::QwenGpuExecutor::ForwardTokenBatch(items);
      if (frontiers.size() != states.size()) {
        throw std::runtime_error(
            "Qwen batched decode returned an invalid frontier count");
      }
      for (std::size_t index = 0; index < states.size(); ++index) {
        states[index]->set_position(states[index]->position() + 1);
        states[index]->set_frontier(frontiers[index]);
      }
      return BatchExecStatus::kExecuted;
    }
  };

  // Merged plain-advance + prefill chunk. Every lane runs exactly the code its
  // unmerged advance runs (AdvanceLanes: ForwardTokenBatch on the decode
  // kernels for two or more lanes on F16 KV, the per-session decode core
  // otherwise) and the chunk runs the unchanged Prefill core
  // (ForwardPromptBatch, blocked-Q8 and vision aware), so each half is
  // arithmetically identical to its separate run. Lanes and chunk live in
  // different executors, hence in different arenas and streams, and run back to
  // back (an experiment that submitted the lane pass from a helper thread while
  // the chunk ran changed neither bits nor speed). DFlash sessions refuse here
  // and use DecodeBatchWithPrefillChunk.
  struct MixedBatchImpl final : public MixedBatchCapable {
    const QwenTextRunner* owner;
    explicit MixedBatchImpl(const QwenTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      static const bool trace = std::getenv("MBUFO_MIXED_TRACE") != nullptr;
      if (owner->dflash_model_ != nullptr)
        return BatchExecStatus::kRefused;
      auto& chunk = RequireQwenState(prefill_state);
      if (advances.empty() || advances.size() > 8 ||
          advance_failures.size() < advances.size() || max_input_tokens == 0 ||
          offset != chunk.position() || offset >= prompt.size() ||
          chunk.speculative())
        return BatchExecStatus::kRefused;
      for (std::size_t i = 0; i < advances.size(); ++i) {
        auto& lane = RequireQwenState(advances[i].state.get());
        if (&lane == &chunk || lane.speculative() ||
            !lane.frontier().has_value() ||
            lane.position() >= owner->max_context_ ||
            advances[i].token > std::numeric_limits<std::uint32_t>::max())
          return BatchExecStatus::kRefused;
        for (std::size_t j = 0; j < i; ++j)
          if (&RequireQwenState(advances[j].state.get()) == &lane)
            return BatchExecStatus::kRefused;
      }
      for (std::size_t i = 0; i < advances.size(); ++i)
        advance_failures[i] = nullptr;

      TextPrefillStep step;
      std::exception_ptr chunk_failure;
      const auto run_chunk = [&] {
        try {
          step = owner->Prefill(prefill_state, prompt, offset, max_input_tokens);
        } catch (...) {
          chunk_failure = std::current_exception();
        }
      };
      owner->AdvanceLanes(advances, advance_failures);
      // A failed shared lane pass leaves every lane failed; the chunk is not
      // run.
      if (advances.size() >= 2 && advance_failures[0])
        return BatchExecStatus::kError;
      run_chunk();
      if (chunk_failure) {
        if (trace) {
          try {
            std::rethrow_exception(chunk_failure);
          } catch (const std::exception& error) {
            std::cerr << "[qwen-mixed] chunk failed: " << error.what() << '\n';
          } catch (...) {
          }
        }
        // Lanes already advanced; only the chunk request is reported failed.
        return BatchExecStatus::kError;
      }
      if (trace)
        std::cerr << "[qwen-mixed] lanes=" << advances.size()
                  << " chunk=" << step.consumed_tokens << " offset=" << offset
                  << '\n';
      if (step.interrupted || step.consumed_tokens == 0)
        return BatchExecStatus::kError;
      chunk_step = step;
      return BatchExecStatus::kExecuted;
    }

    // Merged DFlash decode + prefill chunk. Every lane runs its DFlash step
    // (draft, one shared verify pass, per-lane accept and KV rollback) through
    // the same DecodeSpeculativeLanes the unmerged DecodeBatch runs, and the
    // chunk runs the unchanged Prefill (blocked-Q8, F16, vision, resume tokens
    // and cancellation aware), so each half is arithmetically what its unmerged
    // run is. Refuses (nothing mutated) for anything but DFlash lanes plus a
    // DFlash prefilling session.
    [[nodiscard]] BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode> decodes,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step,
        std::vector<TextDecodeStep>* decode_steps_out) const override {
      static const bool trace = std::getenv("MBUFO_MIXED_TRACE") != nullptr;
      if (owner->dflash_model_ == nullptr)
        return BatchExecStatus::kRefused;
      auto& chunk = RequireQwenState(prefill_state);
      if (decodes.empty() || decodes.size() > owner->MaximumDecodeBatchWidth() ||
          max_input_tokens == 0 || offset != chunk.position() ||
          offset >= prompt.size() || !chunk.speculative())
        return BatchExecStatus::kRefused;
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        auto& lane = RequireQwenState(decodes[i].state.get());
        if (&lane == &chunk || !lane.speculative() ||
            !lane.frontier().has_value() || decodes[i].max_tokens == 0)
          return BatchExecStatus::kRefused;
        for (std::size_t j = 0; j < i; ++j)
          if (&RequireQwenState(decodes[j].state.get()) == &lane)
            return BatchExecStatus::kRefused;
      }
      std::vector<TextDecodeStep> steps;
      std::exception_ptr lane_failure;
      using TraceClock = std::chrono::steady_clock;
      double lanes_ms = 0.0, chunk_ms = 0.0;
      const auto elapsed_ms = [](TraceClock::time_point from) {
        return std::chrono::duration<double, std::milli>(TraceClock::now() -
                                                        from)
            .count();
      };
      const auto run_lanes = [&] {
        const auto began = TraceClock::now();
        struct Stamp {
          double& out;
          TraceClock::time_point from;
          ~Stamp() {
            out = std::chrono::duration<double, std::milli>(TraceClock::now() -
                                                            from)
                      .count();
          }
        } stamp{lanes_ms, began};
        try {
          if (decodes.size() == 1) {
            steps.emplace_back(
                RequireQwenState(decodes[0].state.get())
                    .DecodeSpeculative(decodes[0].max_tokens,
                                       decodes[0].sampler.get()));
          } else {
            steps = owner->DecodeSpeculativeLanes(decodes);
          }
        } catch (...) {
          lane_failure = std::current_exception();
        }
      };
      TextPrefillStep step;
      std::exception_ptr chunk_failure;
      const auto run_chunk = [&] {
        const auto began = TraceClock::now();
        try {
          step =
              owner->Prefill(prefill_state, prompt, offset, max_input_tokens);
        } catch (...) {
          chunk_failure = std::current_exception();
        }
        chunk_ms = elapsed_ms(began);
      };
      const auto step_began = TraceClock::now();
      // Lanes then chunk, back to back. Running the lane step on a helper
      // thread next to the chunk (own executors, arenas and streams) measured no
      // gain on gfx1151 even with the lane streams at the highest HIP priority;
      // see docs/MIXED_BATCH.md.
      run_lanes();
      run_chunk();
      if (lane_failure) {
        // A failed shared pass poisons every lane of it; the chunk is
        // independent.
        steps.assign(decodes.size(), {});
        for (auto& lane : steps)
          lane.failure = lane_failure;
      }
      for (auto& lane : steps)
        if (!lane.failure && lane.execution_plan.physical_width == 0)
          lane.execution_plan.physical_width = 1;
      if (chunk_failure) {
        if (trace) {
          try {
            std::rethrow_exception(chunk_failure);
          } catch (const std::exception& error) {
            std::cerr << "[qwen-mixed] chunk failed: " << error.what() << '\n';
          } catch (...) {
          }
        }
        // Lanes already advanced; only the chunk request is reported failed.
        chunk_step = {
            .consumed_tokens = 0, .decode_ready = false, .interrupted = true};
        *decode_steps_out = std::move(steps);
        return BatchExecStatus::kExecuted;
      }
      if (trace)
        std::cerr << "[qwen-mixed] dflash lanes=" << decodes.size()
                  << " chunk=" << step.consumed_tokens << " offset=" << offset
                  << " lanes_ms=" << lanes_ms << " chunk_ms=" << chunk_ms
                  << " step_ms=" << elapsed_ms(step_began) << '\n';
      chunk_step = step;
      *decode_steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenState(state).position();
  }
  void PrepareCancellation(TextRunnerState& state) const override {
    RequireQwenState(state).PrepareCancellation();
  }

private:
  // Advances every lane by one token and records per-lane failures (never
  // throws). Two or more lanes on F16 KV share one ForwardTokenBatch weight
  // pass (a failure poisons every lane of that pass); a single lane, or
  // blocked-Q8 KV (no batched decode kernel), runs the per-session decode core.
  void AdvanceLanes(std::span<const TextRunnerAdvance> advances,
                    std::span<std::exception_ptr> failures) const noexcept {
    if (advances.size() >= 2 && !execution_policy_.UsesBlockedAttentionKv()) {
      try {
        std::vector<hip::QwenGpuBatchItem> items;
        std::vector<QwenTextRunnerState*> states;
        items.reserve(advances.size());
        states.reserve(advances.size());
        for (const auto& advance : advances) {
          auto& qwen = RequireQwenState(advance.state.get());
          states.push_back(&qwen);
          items.push_back(
              {.executor = &qwen.executor(),
               .token_id = advance.token,
               .position = static_cast<std::uint32_t>(qwen.position())});
        }
        const auto frontiers = hip::QwenGpuExecutor::ForwardTokenBatch(items);
        if (frontiers.size() != states.size())
          throw std::runtime_error(
              "Qwen batched decode returned an invalid frontier count");
        for (std::size_t i = 0; i < states.size(); ++i) {
          states[i]->set_position(states[i]->position() + 1);
          states[i]->set_frontier(frontiers[i]);
        }
      } catch (...) {
        for (std::size_t i = 0; i < advances.size(); ++i)
          failures[i] = std::current_exception();
      }
      return;
    }
    for (std::size_t i = 0; i < advances.size(); ++i) {
      try {
        Advance(advances[i].state.get(), advances[i].token);
      } catch (...) {
        failures[i] = std::current_exception();
      }
    }
  }
  [[nodiscard]] std::size_t MaximumDecodeBatchWidth() const noexcept {
    const std::size_t rows_per_session = dflash_model_ != nullptr ? 8 : 1;
    return std::clamp<std::size_t>(max_context_ / rows_per_session, 1, 16);
  }

  mutable models::qwen::vision::ImageCache image_cache_;
  std::shared_ptr<const hip::QwenGpuModel> model_;
  std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model_;
  std::uint32_t max_context_;
  speculative::SpeculativeOptions speculative_options_;
  hip::QwenExecutionPolicy execution_policy_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  cache::Identity component_identity_;
  MixedBatchImpl mixed_batch_{this};
  JointPrefillImpl joint_prefill_{this};
  BatchedDecodeImpl batched_decode_{this};
  BatchedAdvanceImpl batched_advance_{this};
  CooperativePrefillImpl cooperative_prefill_;
};

std::vector<TextRunnerToken> DeepSeekRunnerTokens(std::span<const int> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const int token : tokens) {
    if (token < 0) {
      throw std::invalid_argument("DeepSeek token ID must not be negative");
    }
    converted.push_back(static_cast<TextRunnerToken>(token));
  }
  return converted;
}

std::vector<int> DeepSeekEngineTokens(std::span<const TextRunnerToken> tokens) {
  std::vector<int> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    converted.push_back(static_cast<int>(token));
  }
  return converted;
}

std::string_view ChatRoleName(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
      return "system";
    case tokenization::ChatRole::kDeveloper:
      return "developer";
    case tokenization::ChatRole::kAssistant:
      return "assistant";
    case tokenization::ChatRole::kTool:
      return "tool";
    case tokenization::ChatRole::kUser:
      return "user";
  }
  return "user";
}

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeQwenRunner(
    std::shared_ptr<const ::mbufo::hip::QwenGpuModel> model,
    std::uint32_t max_context,
    std::shared_ptr<const ::mbufo::hip::QwenDFlashGpuModel> dflash_model,
    ::mbufo::speculative::SpeculativeOptions speculative_options,
    std::string artifact_fingerprint, std::string draft_artifact_fingerprint,
    ::mbufo::hip::QwenExecutionPolicy execution_policy) {
  return std::make_shared<QwenTextRunner>(
      std::move(model), max_context, std::move(dflash_model),
      std::move(speculative_options), std::move(artifact_fingerprint),
      std::move(draft_artifact_fingerprint), execution_policy);
}

#endif

}  // namespace mbufo::server
