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
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/bge_m3/engine.hpp"
#include "src/models/bge_reranker/engine.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/gptoss/contract_descriptors.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/laguna/engine.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/contract_descriptors.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/contract_descriptors.hpp"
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

/// How a model of this engine wants its turns rendered.
struct PromptStyle {
  bool qwen4_reasoning{false};
  std::string_view identity_system{};
};

tokenization::ChatTemplateOptions QwenChatOptions(const ChatRequest& request,
                                                  std::uint32_t max_context,
                                                  PromptStyle style = {}) {
  auto options = tokenization::ResolveQwenChatOptions(request.reasoning,
                                                      request.add_vision_id);
  options.qwen4_reasoning = style.qwen4_reasoning;
  options.identity_system = style.identity_system;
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
                                            PromptStyle style = {}) {
  std::string error;
  auto rendered = tokenization::QwenChatTemplate::Render(
      request.messages,
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools},
      QwenChatOptions(request, max_context, style), &error);
  if (!rendered)
    throw std::invalid_argument(error);
  return rendered;
}

std::optional<std::size_t> CountQwenPromptTokens(
    const ChatRequest& request, const tokenization::QwenTokenizer& tokenizer,
    const std::shared_ptr<models::qwen::vision::Encoder>& encoder,
    std::uint32_t max_context, models::qwen::vision::ImageCache& image_cache,
    PromptStyle style = {}) {
  const auto options = QwenChatOptions(request, max_context, style);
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
    PromptStyle style = {}) {
  const bool has_images = std::ranges::any_of(
      request.messages, [](const auto& m) { return !m.images.empty(); });
  const auto options = QwenChatOptions(request, max_context, style);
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

// Each Flash-Next request owns its recurrent/KV state and snapshots. Target
// projections share batches; sampling and rollback remain request-local.
constexpr std::string_view kQwenFlashNextStateAbi =
    "qwen38-flash-next-rocm-session-v1";

using QwenFlashNextModel = models::qwen38_flash_next::Model;
using QwenFlashNextSession = models::qwen38_flash_next::Session;

std::vector<std::int32_t> QwenFlashNextEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

class QwenFlashNextTextRunnerState final : public TextRunnerState {
public:
  QwenFlashNextTextRunnerState(QwenFlashNextSession& session,
                               cache::Adapter& adapter, cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    session_->SetCancellationCheck(check);
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] QwenFlashNextSession& session() const { return *session_; }
  [[nodiscard]] models::qwen38_flash_next::ContinuationAdapter& adapter()
      const {
    return dynamic_cast<models::qwen38_flash_next::ContinuationAdapter&>(
        *adapter_);
  }
  [[nodiscard]] cache::Slot& slot() const { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  QwenFlashNextSession* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::size_t position_{0};
};

QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    TextRunnerState& state) {
  auto* qfn = dynamic_cast<QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

const QwenFlashNextTextRunnerState& RequireQwenFlashNextState(
    const TextRunnerState& state) {
  const auto* qfn = dynamic_cast<const QwenFlashNextTextRunnerState*>(&state);
  if (qfn == nullptr) {
    throw std::logic_error("text runner state is not Qwen3.8-Flash-Next");
  }
  return *qfn;
}

class QwenFlashNextTextRunner final : public HipTextModelRunner {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return mbufo::models::qwen38_flash_next::DecodeKernel();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  QwenFlashNextTextRunner(std::shared_ptr<QwenFlashNextModel> model,
                          std::uint32_t max_context, bool use_mtp,
                          std::uint32_t max_draft_tokens,
                          std::string artifact_fingerprint = {},
                          std::string mtp_fingerprint = {},
                          std::string kv_cache_quant = "f16")
      : model_(std::move(model)),
        max_context_(max_context),
        use_mtp_(use_mtp),
        max_draft_tokens_(max_draft_tokens),
        kv_cache_quant_(std::move(kv_cache_quant)) {
    // The typed in-process API owns an immutable loaded model but need not
    // supply file fingerprints when disk caching is disabled. Its model
    // lifetime is an exact process-local identity; durable caches still
    // require the validated full artifact fingerprints below.
    if (!artifact_fingerprint.empty()) {
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = QwenFlashNextCompatibilityIdentity(
              artifact_fingerprint, use_mtp_ ? mtp_fingerprint : std::string{},
              use_mtp_, max_context_, max_draft_tokens_,
              model_->DecodeConcurrency(), kv_cache_quant_,
              models::qwen38_flash_next::RopePositionPolicy(
                  model_->config().rope_scaling)),
          .payload_version =
              models::qwen38_flash_next::Session::kSnapshotPayloadVersion,
      };
      component_identity_ = persistence_->compatibility_identity;
    } else {
      std::ostringstream identity;
      identity << "schema=mbufo-process-text-continuation-v1\n"
               << "model_instance=" << model_.get() << '\n'
               << "context_tokens=" << max_context_ << '\n'
               << "mtp=" << use_mtp_ << '\n'
               << "draft_max_tokens=" << max_draft_tokens_ << '\n'
               << "draft_cost_concurrency=" << model_->DecodeConcurrency()
               << '\n';
      const auto canonical = identity.str();
      component_identity_.assign(canonical.begin(), canonical.end());
    }
  }

  [[nodiscard]] bool UsesComponentCache() const override { return true; }
  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    return CreateHipComponentCacheResources(
        std::make_unique<models::qwen38_flash_next::ContinuationAdapter>(
            model_,
            use_mtp_ ? core::SessionMode::kSpeculative
                     : core::SessionMode::kAutoregressive,
            max_context_, component_identity_),
        ledger);
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& flash =
        dynamic_cast<models::qwen38_flash_next::ContinuationAdapter&>(adapter);
    return std::make_unique<QwenFlashNextTextRunnerState>(
        flash.GetSession(slot), adapter, slot);
  }
  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    RequireQwenFlashNextState(state).set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kQwenFlashNextStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = use_mtp_,
                .batched_multi_token_decode_max_width = use_mtp_ ? 16u : 0u,
                .prefix_reuse = true,
                .in_pass_checkpoint = true,
                .partial_prefill_retention = true,
                .mixed_prefill_decode = true,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      const auto deferred = model_->DeferredScratchBytes();
      capacity = free_bytes > deferred ? free_bytes - deferred : 0;
    }
    // Admission charges complete snapshot payloads. Flash-Next can retain
    // mutable state and protected K/V rows in private device storage.
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = model_->SessionBytes(
            use_mtp_ ? mbufo::core::SessionMode::kSpeculative
                     : mbufo::core::SessionMode::kAutoregressive,
            max_context_),
        // Runtime scratch is shared and already allocated at model load;
        // reserve its remaining lazy buffers once from aggregate capacity.
        .temporary_scratch_bytes = 0,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= 16; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->tokenizer().GetVocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), tokenizer.IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->tokenizer().GetVocabSize());
  }

  /// The Qwen4-35B layer geometry, which Agnes 3.1 Flash shares.
  [[nodiscard]] bool IsQwen4() const noexcept {
    const auto& c = model_->config();
    return c.hidden_size == 2048;
  }
  [[nodiscard]] bool IsAgnes() const noexcept {
    return IsQwen4() && model_->config().num_layers == 48;
  }
  [[nodiscard]] PromptStyle Style() const noexcept {
    return {IsQwen4(), IsAgnes() ? tokenization::AgnesIdentitySystem()
                                 : std::string_view{}};
  }

  // llama.cpp's Qwen3-Coder format forces "\n</think>" and also ends
  // reasoning at a tool call; Qwen4 uses compact "</think>".
  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kFlashNext);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    if (IsQwen4()) {
      return {"<think>", "</think>", {"</think>", "<tool_call>"}};
    }
    return {"<think>", "\n</think>", {"</think>", "<tool_call>"}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::qwen38_flash_next::DescribeAttentionGeometry(*model_),
        models::qwen38_flash_next::DescribeAttentionKernels(),
        models::qwen38_flash_next::DescribeKvSupport(model_->RopeScaled())};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto moe_geom = models::qwen38_flash_next::DescribeMoeGeometry(*model_);
    const bool is_moe = moe_geom.moe_layers > 0;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "qwen38_flash_next";
    d.moe = is_moe;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    if (is_moe) {
      d.moe_geometry = moe_geom;
      d.moe_kernels = models::qwen38_flash_next::DescribeMoeKernels();
    }
    d.continuation = {ContinuationFeature::Yes(), ContinuationFeature::Yes(),
                      ContinuationFeature::Yes()};
    return d;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return model_->tokenizer().Encode(text);
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderQwenPrompt(request, max_context_, Style());
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return tokenization::QwenChatTemplate::RenderAndTokenize(
        model_->tokenizer(), request.messages,
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools},
        QwenChatOptions(request, max_context_, Style()));
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    return PrepareQwenPrompt(request, model_->tokenizer(),
                             model_->VisionEncoder(), max_context_,
                             image_cache_, Style());
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    return CountQwenPromptTokens(request, model_->tokenizer(),
                                 model_->VisionEncoder(), max_context_,
                                 image_cache_, Style());
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    RequireQwenFlashNextState(state).session().ConfigureVision(
        QwenPrompt(context));
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return QwenChatOptions(request, max_context_).enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    return model_->tokenizer().Decode(tokens);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error(
        "Flash-Next execution slots are owned by the component cache");
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() != prefix.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next reused prefix does not match checkpoint");
    }
    qfn.session().ResetDraftPolicy();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (offset != qfn.position()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error(
          "Qwen3.8-Flash-Next prefill has no remaining input");
    }
    const std::size_t remaining = prompt.size() - offset;
    const std::size_t consumed =
        std::min<std::size_t>({max_input_tokens, remaining,
                               remaining <= model_->PrefillThroughCapacity()
                                   ? model_->PrefillThroughCapacity()
                                   : model_->PrefillCapacity()});
    const std::size_t next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    // The next step most likely takes the same budget; its n-gram rows are
    // read during this one and used for the tokens it shares. A step ending
    // at a cache frontier continues into the pool's lookahead.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    const std::size_t after = rest.size();
    const auto next = QwenFlashNextEngineTokens(rest.subspan(
        0, std::min<std::size_t>({max_input_tokens, after,
                                  after <= model_->PrefillThroughCapacity()
                                      ? model_->PrefillThroughCapacity()
                                      : model_->PrefillCapacity()})));
    std::string error;
    if (!qfn.session().Sync(prefix, &error, next)) {
      qfn.set_position(0);
      throw std::runtime_error("Qwen3.8-Flash-Next prefill failed: " + error);
    }
    qfn.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget,
      std::size_t boundary) const override {
    const auto& qfn = RequireQwenFlashNextState(state);
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    if (boundary <= offset + 1 || boundary >= offset + consumed ||
        offset + consumed - boundary > 8)
      return std::nullopt;
    const auto bytes = qfn.session().PrefillCheckpointBytes(
        static_cast<std::uint32_t>(boundary));
    return bytes ? std::optional<std::size_t>(bytes) : std::nullopt;
  }

  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t budget, std::size_t boundary,
      std::unique_ptr<TextRunnerSnapshot>* checkpoint,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& capture)
      const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (!checkpoint || !capture || offset != qfn.position())
      throw std::logic_error("invalid component in-pass checkpoint request");
    const auto consumed = std::min<std::size_t>(
        {budget, prompt.size() - offset, model_->PrefillThroughCapacity()});
    const auto next_position = offset + consumed;
    const auto prefix = QwenFlashNextEngineTokens(prompt.first(next_position));
    double capture_ms = 0;
    try {
      qfn.adapter().PrefillThrough(
          qfn.slot(), prefix, static_cast<std::uint32_t>(boundary), [&] {
            const auto started = std::chrono::steady_clock::now();
            try {
              *checkpoint = capture();
            } catch (...) {
              // Optional retention may refuse; the complete live prefill is
              // valid.
              checkpoint->reset();
            }
            capture_ms += std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - started)
                              .count();
          });
    } catch (...) {
      qfn.set_position(0);
      throw;
    }
    qfn.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size(),
            .checkpoint_ms = capture_ms};
  }

  // The engine stops before committing EOS when the request enables it.
  // Every returned token is committed work and is emitted exactly once.
  void ResolveStepTokens(QwenFlashNextTextRunnerState&, bool engine_stopped,
                         std::span<const std::int32_t> tokens,
                         TextDecodeStep* step,
                         const QwenFlashNextSession::DecodeResult* decoded =
                             nullptr) const {
    step->stop = engine_stopped;
    step->selections.reserve(tokens.size());
    std::size_t index = 0;
    for (const std::int32_t token : tokens) {
      auto logprobs =
          decoded && index < decoded->logprobs.size()
              ? std::optional(decoded->logprobs[index])
              : std::nullopt;
      ++index;
      step->selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->TokenText(token),
          .logprobs = std::move(logprobs),
      });
    }
    if (decoded && decoded->terminal_logprobs)
      step->terminal_logprobs = decoded->terminal_logprobs;
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = qfn.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error(
          "Qwen3.8-Flash-Next token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto logprobs = sampling::CollectLogprobs(logits, static_cast<sampling::TokenId>(token), sampler.config().logprobs);
    if (EndsTurn(qfn, *model_, token)) {
      return {.stop = true, .token = static_cast<TextRunnerToken>(token), .piece = {}, .logprobs = std::move(logprobs)};
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = model_->TokenText(token),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next token ID exceeds engine range");
    }
    auto& qfn = RequireQwenFlashNextState(state);
    std::string error;
    if (!qfn.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("Qwen3.8-Flash-Next decode failed: " + error);
    }
    qfn.set_position(qfn.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  // The engine verifies every draft against the full sampler (penalties,
  // grammar constraints, reasoning budgets, random sampling), so sampled and
  // penalised requests may speculate. Without this the NVI gate in
  // TextModelRunner::DecodeStep sends them down the single-token path: Qwen's
  // non-thinking defaults (temperature 0.7, presence penalty 1.5) then never
  // use MTP.
  [[nodiscard]] bool SupportsConstrainedSpeculative() const noexcept override {
    return use_mtp_;
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_mtp_ || max_tokens == 1) {
      return DecodeSingleStep(state, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Qwen3.8-Flash-Next MTP decode budget must be at least one token");
    }
    auto& qfn = RequireQwenFlashNextState(state);
    if (qfn.position() >= max_context_) {
      return {.selections = {}, .stop = true};
    }
    const auto stats_before = qfn.session().Statistics();
    sampling::SamplerState working_sampler = sampler;
    QwenFlashNextSession::DecodeResult decoded;
    std::string error;
    const auto budget =
        std::min<std::size_t>(max_tokens, std::uint64_t{max_draft_tokens_} + 1);
    // Use the same request policy as SelectNext and the batched MTP path.
    // The engine stops before committing EOS or work beyond it.
    if (!qfn.session().DecodeStep(budget, working_sampler, &decoded, &error,
                                  qfn.stop_at_eos())) {
      throw std::runtime_error("Qwen3.8-Flash-Next MTP decode failed: " +
                               error);
    }
    // The pool accepts the returned tokens once. Publish the RNG and residual
    // draw so the next batch retains the rejection-conditioned distribution.
    sampler.CopyDrawStateFrom(working_sampler);
    TextDecodeStep step;
    ResolveStepTokens(qfn, decoded.stop, decoded.tokens, &step, &decoded);
    qfn.set_position(qfn.session().Position());
    const auto stats_after = qfn.session().Statistics();
    step.draft_rounds = stats_after.cycles - stats_before.cycles;
    step.draft_tokens = stats_after.drafted - stats_before.drafted;
    step.draft_accepted_tokens = stats_after.accepted - stats_before.accepted;
    step.lookup_tokens = stats_after.lookup - stats_before.lookup;
    step.lookup_accepted_tokens =
        stats_after.lookup_accepted - stats_before.lookup_accepted;
    return step;
  }

  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return &mixed_batch_;
  }
  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return use_mtp_ ? &batched_decode_ : nullptr;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }

  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const QwenFlashNextTextRunner* owner;
    explicit BatchedAdvanceImpl(const QwenFlashNextTextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 16u; }
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.size() < 2) {
        return BatchExecStatus::kRefused;
      }
      std::vector<QwenFlashNextSession::BatchOutcome> outcomes(advances.size());
      std::vector<QwenFlashNextSession::AdvanceRequest> requests;
      for (const auto& advance : advances) {
        if (advance.token > static_cast<TextRunnerToken>(
                                std::numeric_limits<std::int32_t>::max())) {
          throw std::invalid_argument("Flash-Next token exceeds engine range");
        }
        requests.push_back(
            {&RequireQwenFlashNextState(advance.state.get()).session(),
             static_cast<std::int32_t>(advance.token),
             &outcomes[requests.size()]});
      }
      std::string error;
      (void)QwenFlashNextSession::EvaluateBatch(requests, &error);
      for (std::size_t i = 0; i < advances.size(); ++i) {
        const auto& advance = advances[i];
        if (!outcomes[i].completed) {
          auto failure = std::make_exception_ptr(std::runtime_error(
              "Flash-Next advance failed: " + outcomes[i].error));
          if (!advance.failure) std::rethrow_exception(failure);
          *advance.failure = failure;
          continue;
        }
        auto& state = RequireQwenFlashNextState(advance.state.get());
        state.set_position(state.session().Position());
      }
      return BatchExecStatus::kExecuted;
    }
  };

  struct MixedBatchImpl final : public MixedBatchCapable {
    const QwenFlashNextTextRunner* owner;
    explicit MixedBatchImpl(const QwenFlashNextTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      auto& qfn = RequireQwenFlashNextState(prefill_state);
      if (advances.empty() || offset != qfn.position() ||
          offset >= prompt.size() || max_input_tokens == 0)
        return BatchExecStatus::kRefused;
      const std::size_t remaining = prompt.size() - offset;
      const std::size_t consumed = std::min<std::size_t>(
          {max_input_tokens, remaining,
           remaining <= owner->model_->PrefillThroughCapacity()
               ? owner->model_->PrefillThroughCapacity()
               : owner->model_->PrefillCapacity()});
      if (consumed == 0 || advances.size() + consumed > 1024)
        return BatchExecStatus::kRefused;
      if (offset + consumed >= prompt.size())
        return BatchExecStatus::kRefused;
      std::vector<QwenFlashNextSession::BatchOutcome> outcomes(advances.size());
      std::vector<QwenFlashNextSession::AdvanceRequest> requests;
      for (const auto& advance : advances) {
        if (advance.token > static_cast<TextRunnerToken>(
                                std::numeric_limits<std::int32_t>::max()))
          return BatchExecStatus::kRefused;
        requests.push_back(
            {&RequireQwenFlashNextState(advance.state.get()).session(),
             static_cast<std::int32_t>(advance.token),
             &outcomes[requests.size()]});
      }
      const auto chunk_ids =
          QwenFlashNextEngineTokens(prompt.subspan(offset, consumed));
      std::string error;
      const bool ok = QwenFlashNextSession::EvaluateBatchWithChunk(
          requests, &qfn.session(), std::span<const std::int32_t>(chunk_ids),
          &error);
      bool attempted = false;
      for (const auto& outcome : outcomes) {
        if (outcome.completed || !outcome.error.empty()) {
          attempted = true;
          break;
        }
      }
      if (!ok && !attempted) return BatchExecStatus::kRefused;
      for (std::size_t i = 0; i < advances.size(); ++i) {
        if (!outcomes[i].completed) {
          advance_failures[i] = std::make_exception_ptr(std::runtime_error(
              "Flash-Next mixed advance failed: " + outcomes[i].error));
          continue;
        }
        advance_failures[i] = nullptr;
        auto& state = RequireQwenFlashNextState(advances[i].state.get());
        state.set_position(state.session().Position());
      }
      if (!ok) return BatchExecStatus::kError;
      qfn.set_position(offset + consumed);
      chunk_step = {.consumed_tokens = consumed,
                    .decode_ready = (offset + consumed) == prompt.size()};
      return BatchExecStatus::kExecuted;
    }

    [[nodiscard]] BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode> decodes,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step,
        std::vector<TextDecodeStep>* decode_steps_out) const override {
      auto& qfn = RequireQwenFlashNextState(prefill_state);
      if (!owner->use_mtp_ || decodes.empty() || decodes.size() > 8 ||
          offset != qfn.position() || offset >= prompt.size() ||
          max_input_tokens == 0)
        return BatchExecStatus::kRefused;
      const std::size_t remaining = prompt.size() - offset;
      const std::size_t verify_rows =
          decodes.size() * (std::size_t{owner->max_draft_tokens_} + 1);
      if (verify_rows >= 1024) return BatchExecStatus::kRefused;
      const std::size_t consumed = std::min<std::size_t>(
          {max_input_tokens, remaining, 1024 - verify_rows,
           remaining <= owner->model_->PrefillThroughCapacity()
               ? owner->model_->PrefillThroughCapacity()
               : owner->model_->PrefillCapacity()});
      if (consumed == 0) return BatchExecStatus::kRefused;
      const auto count = decodes.size();
      std::vector<sampling::SamplerState> samplers;
      std::vector<QwenFlashNextSession::DecodeResult> results(count);
      std::vector<QwenFlashNextSession::BatchOutcome> outcomes(count);
      std::vector<QwenFlashNextSession::SpeculativeStats> before;
      std::vector<QwenFlashNextSession::DecodeRequest> requests;
      samplers.reserve(count);
      before.reserve(count);
      requests.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        auto& state = RequireQwenFlashNextState(decodes[i].state.get());
        auto& session = state.session();
        auto& sampler = samplers.emplace_back(decodes[i].sampler.get());
        before.push_back(session.Statistics());
        requests.push_back(
            {&session,
             std::min<std::size_t>(
                 decodes[i].max_tokens,
                 std::uint64_t{owner->max_draft_tokens_} + 1),
             &sampler, &results[i], state.stop_at_eos(), &outcomes[i]});
      }
      const auto chunk_ids =
          QwenFlashNextEngineTokens(prompt.subspan(offset, consumed));
      QwenFlashNextSession::BatchOutcome chunk_outcome;
      std::string error;
      const bool ok = QwenFlashNextSession::DecodeBatchWithChunk(
          requests, &qfn.session(), std::span<const std::int32_t>(chunk_ids),
          &chunk_outcome, &error);
      bool attempted = chunk_outcome.completed || !chunk_outcome.error.empty();
      for (const auto& outcome : outcomes)
        attempted = attempted || outcome.completed || !outcome.error.empty();
      if (!ok && !attempted) return BatchExecStatus::kRefused;
      const auto active_count = static_cast<std::size_t>(std::count_if(
          results.begin(), results.end(),
          [](const auto& result) { return !result.tokens.empty(); }));
      std::vector<TextDecodeStep> steps(count);
      for (std::size_t i = 0; i < count; ++i) {
        if (!outcomes[i].completed) {
          steps[i].failure = std::make_exception_ptr(std::runtime_error(
              "Flash-Next merged MTP failed: " + outcomes[i].error));
          continue;
        }
        auto& state = RequireQwenFlashNextState(decodes[i].state.get());
        decodes[i].sampler.get().CopyDrawStateFrom(samplers[i]);
        state.set_position(state.session().Position());
        auto& step = steps[i];
        owner->ResolveStepTokens(state, results[i].stop, results[i].tokens,
                                 &step, &results[i]);
        step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                               .physical_width = active_count + 1};
        const auto stats = state.session().Statistics();
        step.draft_rounds = stats.cycles - before[i].cycles;
        step.draft_tokens = stats.drafted - before[i].drafted;
        step.draft_accepted_tokens = stats.accepted - before[i].accepted;
        step.lookup_tokens = stats.lookup - before[i].lookup;
        step.lookup_accepted_tokens =
            stats.lookup_accepted - before[i].lookup_accepted;
      }
      if (!chunk_outcome.completed) {
        chunk_step = {
            .consumed_tokens = 0, .decode_ready = false, .interrupted = true};
        *decode_steps_out = std::move(steps);
        return BatchExecStatus::kExecuted;
      }
      qfn.set_position(offset + consumed);
      chunk_step = {.consumed_tokens = consumed,
                    .decode_ready = (offset + consumed) == prompt.size()};
      *decode_steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };

  struct BatchedDecodeImpl final : public BatchedDecodeCapable {
    const QwenFlashNextTextRunner* owner;
    explicit BatchedDecodeImpl(const QwenFlashNextTextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 16u; }
    [[nodiscard]] BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (decodes.size() < 2 || !owner->use_mtp_) {
        return BatchExecStatus::kRefused;
      }
      const auto count = decodes.size();
      std::vector<sampling::SamplerState> samplers;
      std::vector<QwenFlashNextSession::DecodeResult> results(count);
      std::vector<QwenFlashNextSession::BatchOutcome> outcomes(count);
      std::vector<QwenFlashNextSession::SpeculativeStats> before;
      std::vector<QwenFlashNextSession::DecodeRequest> requests;
      samplers.reserve(count);
      before.reserve(count);
      requests.reserve(count);
      for (std::size_t i = 0; i < count; ++i) {
        auto& state = RequireQwenFlashNextState(decodes[i].state.get());
        auto& session = state.session();
        auto& sampler = samplers.emplace_back(decodes[i].sampler.get());
        before.push_back(session.Statistics());
        requests.push_back(
            {&session,
             std::min<std::size_t>(
                 decodes[i].max_tokens,
                 std::uint64_t{owner->max_draft_tokens_} + 1),
             &sampler, &results[i], state.stop_at_eos(), &outcomes[i]});
      }
      std::string error;
      (void)QwenFlashNextSession::DecodeBatch(requests, &error);
      const auto active_count = static_cast<std::size_t>(std::count_if(
          results.begin(), results.end(),
          [](const auto& result) { return !result.tokens.empty(); }));
      std::vector<TextDecodeStep> steps(count);
      for (std::size_t i = 0; i < count; ++i) {
        if (!outcomes[i].completed) {
          steps[i].failure = std::make_exception_ptr(std::runtime_error(
              "Flash-Next MTP failed: " + outcomes[i].error));
          continue;
        }
        auto& state = RequireQwenFlashNextState(decodes[i].state.get());
        decodes[i].sampler.get().CopyDrawStateFrom(samplers[i]);
        state.set_position(state.session().Position());
        auto& step = steps[i];
        owner->ResolveStepTokens(state, results[i].stop, results[i].tokens,
                                 &step, &results[i]);
        if (active_count > 1 && !results[i].tokens.empty()) {
          step.execution_plan = {.kind = TextExecutionPlanKind::kBatched,
                                 .physical_width = active_count};
        }
        const auto stats = state.session().Statistics();
        step.draft_rounds = stats.cycles - before[i].cycles;
        step.draft_tokens = stats.drafted - before[i].drafted;
        step.draft_accepted_tokens = stats.accepted - before[i].accepted;
        step.lookup_tokens = stats.lookup - before[i].lookup;
        step.lookup_accepted_tokens =
            stats.lookup_accepted - before[i].lookup_accepted;
      }
      *steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };
  MixedBatchImpl mixed_batch_{this};
  BatchedDecodeImpl batched_decode_{this};
  BatchedAdvanceImpl batched_advance_{this};

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireQwenFlashNextState(state).position();
  }

  [[nodiscard]] TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const override {
    const auto totals =
        RequireQwenFlashNextState(state).session().NgramRowTotals();
    return {totals.rows, totals.dedup_rows, totals.cache_hits,
            totals.disk_reads};
  }

private:
  mutable models::qwen::vision::ImageCache image_cache_;
  std::shared_ptr<QwenFlashNextModel> model_;
  std::uint32_t max_context_;
  bool use_mtp_;
  std::uint32_t max_draft_tokens_;
  std::string kv_cache_quant_ = "f16";
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  cache::Identity component_identity_;
};

// ---------------------------------------------------------------------------
// Gemma 4 HTTP backend: plain Sync/Evaluate sessions owned per request slot,
// no MTP sidecar and no continuation snapshots in serve. Prompt framing
// mirrors the GGUF canonical template with enable_thinking=false; tool calls
// round-trip through the native <|tool_call>call:NAME{...}<tool_call|>
// envelope (parsed back in openai_chat.cpp ParseGemmaCalls).
// ---------------------------------------------------------------------------
// ---------------------------------------------------------------------------
// GPT-OSS HTTP backend: plain Sync/Evaluate sessions owned per request slot,
// no MTP/draft sidecar and no continuation snapshots in serve. Prompt framing
// mirrors `mbufo prompt` (harmony channels, same system block); tools are
// listed in the developer message and round-trip through the generic JSON
// <tool_call> envelope (instruction + grammar from text_model_runner.cpp,
// parsed back by ParseQwenCalls' compatibility form). Reasoning channels pass
// through as content: no thinking split, so greedy serve output matches
// `mbufo prompt` token for token.
// ---------------------------------------------------------------------------
constexpr std::string_view kGptOssStateAbi = "gptoss-gfx1151-state-v1";

using GptOssModel = models::gptoss::Model;
using GptOssSession = models::gptoss::Session;

std::vector<std::int32_t> GptOssEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("GPT-OSS token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

std::string GptOssReasoningEffort(const ChatRequest& request) {
  if (!request.reasoning.effort)
    return "medium";
  switch (*request.reasoning.effort) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kHigh:
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      return "high";
    case ReasoningEffort::kMedium:
      return "medium";
  }
  return "medium";
}

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeFlashNextRunner(
    std::shared_ptr<models::qwen38_flash_next::Model> model,
    std::uint32_t max_context, bool use_mtp, std::uint32_t max_draft_tokens,
    std::string artifact_fingerprint, std::string mtp_fingerprint,
    std::string kv_cache_quant) {
  return std::make_shared<QwenFlashNextTextRunner>(
      std::move(model), max_context, use_mtp, max_draft_tokens,
      std::move(artifact_fingerprint), std::move(mtp_fingerprint),
      kv_cache_quant);
}

#endif

}  // namespace mbufo::server
