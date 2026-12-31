#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#include "src/cli/serve/inference_backend.hpp"

#if !defined(_WIN32)
#include <unistd.h>
#endif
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
#include <new>
#include <optional>
#include <shared_mutex>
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
#include "src/core/engine/moe_contract.hpp"  // HIP-free; used unguarded below.
#include "src/core/crypto/sha256.hpp"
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
#include "src/core/hip/committed_backing.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/lfm3/engine.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/flint/contract_descriptors.hpp"
#include "src/models/flint/engine.hpp"
#include "src/models/laguna/engine.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/deepseek41flash/continuation_adapter.hpp"
#include "src/models/deepseek41flash/engine.hpp"
#include "src/models/hy4_flash/engine_adapter.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen/contract_descriptors.hpp"
#include "src/models/qwen38_flash_next/contract_descriptors.hpp"
#include "src/models/gptoss/contract_descriptors.hpp"
#include "src/models/gemma4/contract_descriptors.hpp"
#include "src/models/deepseek_v4_flash/contract_descriptors.hpp"
#include "src/models/glimmer/contract_descriptors.hpp"
#include "src/models/inkling/contract_descriptors.hpp"
#include "src/models/laguna/contract_descriptors.hpp"
#include "src/models/lfm3/contract_descriptors.hpp"
#include "src/models/llama/contract_descriptors.hpp"
#include "src/models/bge_m3/engine.hpp"
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/bge_reranker/engine.hpp"
#include "src/models/qwen_reranker/engine.hpp"
#include "src/cli/serve/encoder_runner.hpp"
#include "src/core/compute/npu/npu_scheduler.hpp"
#include "src/core/compute/npu/npu_lane.hpp"
#ifdef MBUFO_ENABLE_NPU
#include "src/core/compute/npu/npu_graph_models.hpp"
#endif
#endif

// Process-wide NPU scheduler shared by every dual-capable encoder model.
// Lazy singleton: created on first NPU-targeted load, never at boot.
namespace mbufo::server {

struct InferenceBackend::Impl {
#if defined(ENGINE_ENABLE_HIP)
  struct State {
    std::shared_ptr<TextGenerationScheduler> scheduler;
    std::string model_id;
    std::vector<std::string> extra_model_ids;
    SamplingDefaults sampling_defaults;
    std::uint32_t max_context{0};
    bool supports_images{false};
    ReasoningOptions reasoning_defaults;
    std::string model_path;
    std::string build_info;
  };

  class ScheduledGenerationRequest final : public GenerationRequest {
  public:
    ScheduledGenerationRequest(
        std::shared_ptr<const State> model_state,
        TextGenerationScheduler::Request scheduled_request,
        InitialOutputState initial = InitialOutputState::kContent,
        std::optional<sampling::JsonConstraint::ToolFormat> tool_format = {})
        : state_(std::move(model_state)),
          request_(std::move(scheduled_request)),
          tool_format_(tool_format) {
      if (initial == InitialOutputState::kReasoning)
        reasoning_end_ =
            state_->scheduler->runner().TokenizeControl("</think>");
    }

    Result Wait(const TokenCallback& on_token,
                const ProgressCallback& on_progress,
                const StartCallback& on_start) override {
      auto result = request_.Wait(on_token, on_progress, on_start);
      if (!reasoning_end_.empty()) {
        const auto end =
            std::search(result.tokens.begin(), result.tokens.end(),
                        reasoning_end_.begin(), reasoning_end_.end());
        result.reasoning_tokens =
            static_cast<std::size_t>(end - result.tokens.begin());
      }
      return result;
    }

    void Cancel() noexcept override { request_.Cancel(); }

    std::optional<sampling::JsonConstraint::ToolFormat> ToolFormat()
        const override {
      return tool_format_;
    }

  private:
    std::shared_ptr<const State> state_;
    TextGenerationScheduler::Request request_;
    std::vector<tokenization::TokenId> reasoning_end_;
    const std::optional<sampling::JsonConstraint::ToolFormat> tool_format_;
  };

  [[nodiscard]] std::shared_ptr<const State> Snapshot() const {
    const std::lock_guard<std::mutex> lock(state_mutex);
    return state;
  }

  Result GenerateScheduled(
      std::shared_ptr<const State> current,
      std::vector<TextRunnerToken> prompt_tokens,
      Clock::time_point request_start, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled, const TokenCallback& on_token,
      std::string client_id,
      std::shared_ptr<const TextPromptContext> context = {},
      bool cache_prompt = true, bool cache_capture = true,
      std::size_t cache_prefix_tokens = 0,
      const std::vector<std::string>& stop_sequences = {},
      InitialOutputState initial = InitialOutputState::kContent) const {
    Result result;
    result.prompt_tokens = prompt_tokens.size();
    result.client_id = client_id.empty() ? "anonymous" : client_id;
    if (current == nullptr || prompt_tokens.empty()) {
      return result;
    }
    if (is_cancelled && is_cancelled()) {
      result.cancelled = true;
      return result;
    }

    auto request = current->scheduler->Submit(
        std::move(prompt_tokens), max_tokens, sampling, is_cancelled,
        static_cast<bool>(on_token),
        TextRequestMetadata{
            .client_id = std::move(client_id),
            .deadline = std::nullopt,
            .request_start = request_start,
            .prompt_context = std::move(context),
            .cache_prompt = cache_prompt,
            .cache_capture = cache_capture,
            .cache_prefix_tokens = cache_prefix_tokens,
            .stop_sequences = stop_sequences,
        });
    ScheduledGenerationRequest generation(std::move(current),
                                          std::move(request), initial);
    return generation.Wait(on_token, {}, {});
  }

  mutable std::mutex state_mutex;
  std::shared_ptr<const State> state;
  // Encoder runners (encoder_runner.hpp). A dedicated encoder artifact
  // (EmbeddingGemma 2, bge-m3, bge-reranker) installs its runner at load with
  // a null key; Qwen embedding / reranking runners are built lazily on the
  // shared Qwen weights and keyed by the model identity, so a reload retires
  // the stale one. encoder_mutex guards the pointers only: a request copies the
  // pointer and holds encoder_use shared while it runs, so that requests reach
  // the NPU scheduler together; eject takes encoder_use exclusively.
  mutable std::mutex encoder_mutex;
  mutable std::shared_mutex encoder_use;
  std::shared_ptr<EmbeddingRunner> embedder;
  const void* embedder_key{nullptr};
  std::shared_ptr<RerankRunner> reranker;
  const void* reranker_key{nullptr};
  std::string device_target{"gpu"};

  bool PublishLoadedTextRunner(
      std::shared_ptr<State> new_state,
      std::shared_ptr<TextModelRunner> runner,
      std::size_t session_count,
      TextPrefillPolicy prefill_policy,
      TextSchedulerPolicy scheduler_policy,
      std::optional<TextRunnerDiskCacheOptions> runner_disk_cache,
      const TextRunnerRamCacheOptions& ram_cache_config,
      std::string* error) {
    if (runner == nullptr) {
      SetError(error, "Text model runner must not be null");
      return false;
    }
    const auto decl = runner->ContractDeclarations();
    if (!decl.has_value()) {
      SetError(error, "Runner '" + runner->Descriptor().model_id +
                          "' returned no ContractDeclarations()");
      return false;
    }
    const auto report = ValidateRunnerContracts(*runner);
    if (!report.ok()) {
      SetError(error, report.problems.front());
      return false;
    }
    if ((device_target == "fusion") != decl->fusion.has_value()) {
      SetError(error, "Runner '" + decl->engine_name + "' was loaded for '" +
                          device_target + "' but " +
                          (decl->fusion.has_value() ? "declares"
                                                    : "does not declare") +
                          " a Fusion spec");
      return false;
    }
    for (const auto& warning : report.warnings) {
      Logger::Warn("kv", "[kv-contract] " + decl->engine_name + ": " + warning);
    }
    if (decl->kv_support.has_value()) {
      std::cerr << "[kv-contract] " << decl->engine_name << ": native="
                << core::engine::KvModeMaskString(decl->kv_support->native_modes)
                << ", default_fallback="
                << core::engine::KvModeName(decl->kv_support->default_fallback)
                << '\n';
    }
    if (decl->moe && decl->moe_geometry.has_value() &&
        decl->moe_geometry->moe_layers != 0 &&
        decl->moe_kernels.has_value()) {
      std::cerr << "[moe-contract] " << decl->engine_name << ": "
                << decl->moe_geometry->moe_layers << " MoE layers, "
                << decl->moe_geometry->experts << " experts top-"
                << decl->moe_geometry->top_k << ", kernels "
                << core::engine::MoeKernelOriginName(decl->moe_kernels->origin)
                << ", routed bytes/token "
                << static_cast<double>(
                       core::engine::ExpectedRoutedBytesPerToken(
                           *decl->moe_geometry)) /
                       1e9
                << " GB\n";
    }
    new_state->model_id = runner->Descriptor().model_id;
    if (new_state->max_context == 0) {
      new_state->max_context = runner->Descriptor().max_context;
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    const std::lock_guard<std::mutex> lock(state_mutex);
    state = std::move(new_state);
    return true;
  }

  struct ArchLoadContext;
  struct ArchSpec {
    std::string_view architecture;
    bool supports_npu;
    bool supports_yarn;
    bool (*load)(ArchLoadContext& ctx);
    bool supports_fusion = false;
  };
  static bool ResolveArchKv(ArchLoadContext& ctx,
                            const core::engine::KvSupport& support,
                            std::string* engine_kv_out,
                            bool pass_q8_for_4bit = true,
                            core::engine::KvMode* effective_out = nullptr);
  static bool LoadDeepSeek4Arch(ArchLoadContext& ctx);
  static bool LoadDeepSeek41Arch(ArchLoadContext& ctx);
  static bool LoadHy4FlashArch(ArchLoadContext& ctx);
  static bool LoadQwen4ExpArch(ArchLoadContext& ctx);
  static bool LoadGemma4Arch(ArchLoadContext& ctx);
#ifdef MBUFO_ENABLE_NPU
  static bool LoadQwen3NpuArch(ArchLoadContext& ctx);
#endif
  static bool LoadEmbeddingGemma2Arch(ArchLoadContext& ctx);
  static bool LoadBertArch(ArchLoadContext& ctx);
  static bool LoadNemoChonkArch(ArchLoadContext& ctx);
  static bool LoadGlimmerArch(ArchLoadContext& ctx);
  static bool LoadFlintArch(ArchLoadContext& ctx);
  static bool LoadLagunaArch(ArchLoadContext& ctx);
  static bool LoadInkling2Arch(ArchLoadContext& ctx);
  static bool LoadLlamaArch(ArchLoadContext& ctx);
  static bool LoadLfm3Arch(ArchLoadContext& ctx);
  static bool LoadGptOssArch(ArchLoadContext& ctx);
  static bool LoadQwenArch(ArchLoadContext& ctx);
  static bool LoadQwen3Arch(ArchLoadContext& ctx);
  static const ArchSpec* FindArchSpec(std::string_view architecture) noexcept;
#endif
};

InferenceBackend::InferenceBackend() : impl_(std::make_unique<Impl>()) {
#if defined(ENGINE_ENABLE_HIP)
  // Set releaseThreshold=0 for the whole backend lifetime so every hipFree
  // returns blocks to the OS immediately. Setting it only in the destructor
  // is too late: blocks allocated under a high threshold stay in the pool's
  // free list (and in its reserved VA) even after TrimTo(0).
  hipMemPool_t pool = nullptr;
  if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool != nullptr) {
    (void)hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold,
                                 reinterpret_cast<void*>(std::uintptr_t{0}));
  }
#endif
}

void InferenceBackend::ClearRetainedCaches() {
#if defined(ENGINE_ENABLE_HIP)
  std::shared_ptr<const Impl::State> state;
  {
    const std::lock_guard<std::mutex> lock(impl_->state_mutex);
    state = impl_->state;
  }
  if (state != nullptr && state->scheduler != nullptr) {
    state->scheduler->runner_pool().ClearRetainedCaches();
  }
#endif
}

std::size_t InferenceBackend::device_resident_bytes() const {
#if defined(ENGINE_ENABLE_HIP)
  std::shared_ptr<const Impl::State> state;
  {
    const std::lock_guard<std::mutex> lock(impl_->state_mutex);
    state = impl_->state;
  }
  if (state == nullptr || state->scheduler == nullptr) return 0;
  return state->scheduler->runner()
      .ResourceClaim()
      .resident_weights_bytes.value_or(0);
#else
  return 0;
#endif
}

void InferenceBackend::ReleaseDeviceMemory() const {
#if defined(ENGINE_ENABLE_HIP)
  if (device_lost()) return;
  std::shared_ptr<const Impl::State> state;
  {
    const std::lock_guard<std::mutex> lock(impl_->state_mutex);
    state = impl_->state;
  }
  if (state != nullptr && state->scheduler != nullptr) {
    // Join the scheduler worker BEFORE freeing device buffers: a decode
    // step still in flight on the worker thread faults the GPU when its
    // allocations disappear (the eject-under-load SIGABRT).
    state->scheduler->Stop();
    state->scheduler->runner().ReleaseAllDeviceMemory();
  }
  {
    const std::lock_guard<std::mutex> lock(impl_->encoder_mutex);
    const std::unique_lock<std::shared_mutex> idle(impl_->encoder_use);
    if (impl_->embedder != nullptr) impl_->embedder->ReleaseAllDeviceMemory();
    if (impl_->reranker != nullptr) impl_->reranker->ReleaseAllDeviceMemory();
  }
#endif
}

InferenceBackend::~InferenceBackend() {
#if defined(ENGINE_ENABLE_HIP)
  const bool lost = device_lost();
  if (!lost) {
    // Lower the default pool's release threshold BEFORE impl_ frees its
    // allocations, so every hipFree returns its blocks to the OS instead
    // of leaving them in the pool's free list (rocm-smi kept attributing
    // ~100GiB to this process after eject). Do NOT destroy/recreate the
    // default pool: destroy fails while other streams/allocations still
    // reference it and leaks the old pool's reservation each cycle.
    hipMemPool_t pool = nullptr;
    if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool != nullptr) {
      (void)hipMemPoolSetAttribute(pool, hipMemPoolAttrReleaseThreshold,
                                   reinterpret_cast<void*>(std::uintptr_t{0}));
    }
  }
  ReleaseDeviceMemory();
  impl_.reset();
  if (!lost) {
    (void)hipDeviceSynchronize();
    hipMemPool_t pool = nullptr;
    if (hipDeviceGetDefaultMemPool(&pool, 0) == hipSuccess && pool != nullptr) {
      (void)hipMemPoolTrimTo(pool, 0);
    }
  }
#else
  impl_.reset();
#endif
#if defined(__GLIBC__)
  ::malloc_trim(0);
#endif
}

#if defined(ENGINE_ENABLE_HIP)

struct InferenceBackend::Impl::ArchLoadContext {
  InferenceBackend& backend;
  InferenceBackend::Impl& impl;
  const std::string& model_path;
  const std::shared_ptr<const core::GgufReader>& reader;
  std::string_view architecture;
  const std::string& target_dev;
  const std::string& npu_quant;
  std::uint32_t max_context;
  std::size_t session_count;
  TextPrefillPolicy prefill_policy;
  TextSchedulerPolicy scheduler_policy;
  const TextSpeculativeConfig& speculative_config;
  TextDiskCacheConfig resolved_disk_cache_config;
  const std::string& vision_model_path;
  TextRunnerRamCacheOptions ram_cache_config;
  const std::string& kv_cache_quant;
  bool enable_yarn;
  bool kv_cache_quant_supplied;
  const std::shared_ptr<const std::atomic<bool>>& load_cancel;
  std::string* error;
  std::uint32_t native_context{0};
  std::string load_error;

  [[nodiscard]] bool Cancelled() const noexcept {
    return load_cancel != nullptr &&
           load_cancel->load(std::memory_order_relaxed);
  }
};

bool InferenceBackend::Impl::ResolveArchKv(
    ArchLoadContext& ctx, const core::engine::KvSupport& support,
    std::string* engine_kv_out, bool pass_q8_for_4bit,
    core::engine::KvMode* effective_out) {
  core::engine::KvMode effective = core::engine::KvMode::kF16;
  std::string note;
  if (!core::engine::ResolveKvMode(support, ctx.kv_cache_quant,
                                   ctx.kv_cache_quant_supplied, &effective,
                                   &note, ctx.error)) {
    return false;
  }
  const std::string effective_name(core::engine::KvModeName(effective));
  Logger::Info("kv", "[kv-contract] " + std::string(ctx.architecture) +
                         ": effective=" + effective_name +
                         " requested=" +
                         (ctx.kv_cache_quant.empty() ? std::string("<default>")
                                                     : ctx.kv_cache_quant) +
                         " supplied=" +
                         (ctx.kv_cache_quant_supplied ? "yes" : "no") +
                         (note.empty() ? std::string() : " — " + note));
  if (effective_out != nullptr) {
    *effective_out = effective;
  }
  if (engine_kv_out != nullptr) {
    if (pass_q8_for_4bit &&
        (effective == core::engine::KvMode::kK8V4 ||
         effective == core::engine::KvMode::kK4V8 ||
         effective == core::engine::KvMode::kQ4)) {
      *engine_kv_out = "q8";
    } else {
      *engine_kv_out = core::engine::KvModeName(effective);
    }
  }
  return true;
}

bool InferenceBackend::Impl::LoadDeepSeek4Arch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  if (!ResolveArchKv(ctx, models::deepseek_v4_flash::DescribeKvSupport(),
                     &resolved_kv)) {
    return false;
  }
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "DeepSeek does not support --mmproj");
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kDSpark) {
    SetError(ctx.error,
             "DeepSeek HTTP models support only DSpark speculative decoding");
    return false;
  }
  if (ctx.speculative_config.backend == TextSpeculativeBackend::kDSpark &&
      ctx.speculative_config.draft_model_path.empty()) {
    SetError(ctx.error, "DeepSeek DSpark HTTP decoding requires --dspark-model");
    return false;
  }
  if (!models::deepseek_v4_flash::ValidateGgufTemplate(*ctx.reader,
                                                       &ctx.load_error)) {
    SetError(ctx.error,
             "Unsupported DeepSeek chat template: " + ctx.load_error);
    return false;
  }
  auto model = models::deepseek_v4_flash::Model::Load(
      ctx.model_path,
      models::deepseek_v4_flash::ModelOptions{
          .max_context = ctx.max_context,
          .dspark_model_path =
              ctx.speculative_config.backend == TextSpeculativeBackend::kDSpark
                  ? ctx.speculative_config.draft_model_path
                  : std::string{},
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create DeepSeek model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "DeepSeek", *ctx.reader,
          &ctx.resolved_disk_cache_config.model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.speculative_config.backend == TextSpeculativeBackend::kDSpark &&
      ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
      !FingerprintArtifactFile(
          "DSpark", ctx.speculative_config.draft_model_path,
          &ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config,
      models::deepseek_v4_flash::DescribeAttentionGeometry(*ctx.reader),
      models::deepseek_v4_flash::DescribeMoeGeometry(*ctx.reader));
}


bool InferenceBackend::Impl::LoadHy4FlashArch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::hy4_flash::DescribeHy4FlashKvSupport(),
                     &resolved_kv, /*pass_q8_for_4bit=*/false, &effective_kv)) {
    return false;
  }
  models::hy4_flash::ServingOptions opts;
  opts.max_context = ctx.max_context;
  switch (effective_kv) {
    case core::engine::KvMode::kQ8: opts.kv_mode = 1; break;
    case core::engine::KvMode::kK8V4: opts.kv_mode = 2; break;
    case core::engine::KvMode::kK4V8: opts.kv_mode = 3; break;
    case core::engine::KvMode::kQ4: opts.kv_mode = 4; break;
    case core::engine::KvMode::kF16:
    default: opts.kv_mode = 0; break;
  }
  opts.dfly_model_path = ctx.speculative_config.draft_model_path;
  opts.vision_model_path = ctx.vision_model_path;
  opts.max_draft_tokens = ctx.speculative_config.max_draft_tokens;
  auto model = models::hy4_flash::ServingModel::Load(
      ctx.model_path, opts, &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error,
             "Failed to load Hy4-Flash model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "Hy4-Flash", *ctx.reader,
          &ctx.resolved_disk_cache_config.model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      model->HasDrafter() &&
      ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint.empty()) {
    try {
      // DFly2 is a safetensors artifact, unlike the target GGUF.
      ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint =
          crypto::Sha256FileHex(ctx.speculative_config.draft_model_path);
    } catch (const std::exception& exception) {
      SetError(ctx.error,
               "Failed to fingerprint Hy4-Flash DSpark draft: " +
                   std::string(exception.what()));
      return false;
    }
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config,
      models::hy4_flash::DescribeHy4FlashAttentionGeometry(*ctx.reader),
      models::hy4_flash::DescribeHy4FlashMoeGeometry(*ctx.reader));
}

bool InferenceBackend::Impl::LoadDeepSeek41Arch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  if (!ResolveArchKv(ctx, DescribeDeepSeek41KvSupport(), &resolved_kv)) {
    return false;
  }
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "DeepSeek V4.1 does not support --mmproj yet");
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kDSpark) {
    SetError(ctx.error,
             "DeepSeek V4.1 HTTP models support only DSpark speculative "
             "decoding");
    return false;
  }
  if (ctx.speculative_config.backend == TextSpeculativeBackend::kDSpark &&
      ctx.speculative_config.draft_model_path.empty()) {
    SetError(ctx.error,
             "DeepSeek V4.1 DSpark HTTP decoding requires --dspark-model");
    return false;
  }
  if (!models::deepseek41flash::ValidateGgufTemplate(*ctx.reader,
                                                     &ctx.load_error)) {
    SetError(ctx.error,
             "Unsupported DeepSeek V4.1 chat template: " + ctx.load_error);
    return false;
  }
  auto model = models::deepseek41flash::Model::Load(
      ctx.model_path,
      models::deepseek41flash::ModelOptions{
          .max_context = ctx.max_context,
          .dspark_model_path =
              ctx.speculative_config.backend == TextSpeculativeBackend::kDSpark
                  ? ctx.speculative_config.draft_model_path
                  : std::string{},
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error,
             "Failed to create DeepSeek V4.1 model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "DeepSeek41", *ctx.reader,
          &ctx.resolved_disk_cache_config.model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.speculative_config.backend == TextSpeculativeBackend::kDSpark &&
      ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
      !FingerprintArtifactFile(
          "DSpark", ctx.speculative_config.draft_model_path,
          &ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config,
      DescribeDeepSeek41AttentionGeometry(*ctx.reader),
      DescribeDeepSeek41MoeGeometry(*ctx.reader));
}

bool InferenceBackend::Impl::LoadQwen4ExpArch(ArchLoadContext& ctx) {
  std::optional<models::qwen38_flash_next::RopeScaling> rope_scaling;
  if (!models::qwen38_flash_next::ResolveRopeScaling(
          ctx.max_context, ctx.native_context, ctx.enable_yarn, &rope_scaling,
          ctx.error)) {
    return false;
  }
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(
          ctx,
          models::qwen38_flash_next::DescribeKvSupport(rope_scaling.has_value()),
          &resolved_kv, /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kMtp &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kDFlash) {
    SetError(ctx.error,
             "Qwen3.8-Flash-Next HTTP models support only MTP or DFlash2 "
             "speculative decoding");
    return false;
  }
  if ((ctx.speculative_config.backend == TextSpeculativeBackend::kMtp ||
       ctx.speculative_config.backend == TextSpeculativeBackend::kDFlash) &&
      ctx.speculative_config.draft_model_path.empty()) {
    SetError(ctx.error,
             "Qwen3.8-Flash-Next speculative decoding requires a draft model");
    return false;
  }
  if ((ctx.speculative_config.backend == TextSpeculativeBackend::kMtp ||
       ctx.speculative_config.backend == TextSpeculativeBackend::kDFlash) &&
      (ctx.speculative_config.max_draft_tokens == 0 ||
       ctx.speculative_config.min_draft_tokens != 1)) {
    SetError(ctx.error,
             "Flash-Next speculative decoding requires a positive draft "
             "limit and --min-draft-tokens 1");
    return false;
  }
  if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(*ctx.reader,
                                                            &ctx.load_error)) {
    SetError(ctx.error,
             "Unsupported Qwen3.8-Flash-Next chat template: " + ctx.load_error);
    return false;
  }
  auto model = models::qwen38_flash_next::Model::Load(
      ctx.model_path,
      models::qwen38_flash_next::ModelOptions{
          .max_context = ctx.max_context,
          .mtp_model_path =
              ctx.speculative_config.backend == TextSpeculativeBackend::kMtp
                  ? ctx.speculative_config.draft_model_path
                  : std::string{},
          .dflash_model_path =
              ctx.speculative_config.backend == TextSpeculativeBackend::kDFlash
                  ? ctx.speculative_config.draft_model_path
                  : std::string{},
          .max_draft_tokens = ctx.speculative_config.max_draft_tokens,
          .vision_model_path = ctx.vision_model_path,
          .decode_concurrency = static_cast<std::uint32_t>(
              std::clamp<std::size_t>(ctx.session_count, 1, 8)),
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                          effective_kv == core::engine::KvMode::kK4V8),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                            effective_kv == core::engine::KvMode::kK8V4),
          .rope_scaling = rope_scaling,
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error,
             "Failed to create Qwen3.8-Flash-Next model: " + ctx.load_error);
    return false;
  }
  if (rope_scaling) {
    Logger::Info(
        "loader",
        "event=yarn factor=" + std::to_string(rope_scaling->factor) +
            " original_context=" + std::to_string(ctx.native_context) +
            " context=" + std::to_string(ctx.max_context));
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "Qwen3.8-Flash-Next", *ctx.reader,
          &ctx.resolved_disk_cache_config.model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.speculative_config.backend == TextSpeculativeBackend::kMtp &&
      ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
      !FingerprintArtifactFile(
          "Qwen3.8-Flash-Next MTP", ctx.speculative_config.draft_model_path,
          &ctx.resolved_disk_cache_config.draft_model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

bool InferenceBackend::Impl::LoadGemma4Arch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::gemma4::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kMtp) {
    SetError(ctx.error,
             "Gemma4 HTTP models support only MTP speculative decoding "
             "(--speculative mtp --mtp-model)");
    return false;
  }
  if (ctx.speculative_config.backend == TextSpeculativeBackend::kMtp &&
      ctx.speculative_config.draft_model_path.empty()) {
    SetError(ctx.error, "Gemma4 MTP HTTP decoding requires --mtp-model");
    return false;
  }
  if (ctx.speculative_config.backend == TextSpeculativeBackend::kMtp &&
      (ctx.speculative_config.max_draft_tokens == 0 ||
       ctx.speculative_config.max_draft_tokens > 16)) {
    SetError(ctx.error,
             "Gemma4 MTP requires a draft limit in [1, 16] (--draft-tokens)");
    return false;
  }
  auto model = models::gemma4::Model::Load(
      ctx.model_path,
      models::gemma4::ModelOptions{
          .max_context = ctx.max_context,
          .decode_concurrency = static_cast<std::uint32_t>(
              std::clamp<std::size_t>(ctx.session_count, 1, 8)),
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                          effective_kv == core::engine::KvMode::kK4V8),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                            effective_kv == core::engine::KvMode::kK8V4),
          .vision_model_path = ctx.vision_model_path,
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create Gemma4 model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "Gemma4 HTTP models do not support the persistent disk cache");
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

#ifdef MBUFO_ENABLE_NPU
bool InferenceBackend::Impl::LoadQwen3NpuArch(ArchLoadContext& ctx) {
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "Qwen3 NPU encoders do not support --mmproj");
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) ||
      ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(ctx.error,
             "Qwen3 NPU encoders: no disk cache or speculative decoding");
    return false;
  }
  if (!ctx.npu_quant.empty() && ctx.npu_quant != "q8") {
    SetError(ctx.error,
             "Qwen3 NPU encoders run Q8 (bfp16ebs8) only; got npu_quant='" +
                 ctx.npu_quant + "'");
    return false;
  }
  std::string ident(ctx.reader->GetMetadataString("general.name").value_or(""));
  ident += ' ';
  ident += ctx.reader->GetMetadataString("general.basename").value_or("");
  for (auto& ch : ident) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  const auto pooling_type = ctx.reader->GetMetadataUint32("qwen3.pooling_type");
  const bool qwen_is_rerank =
      (pooling_type.has_value() && pooling_type.value() == 4) ||
      (!pooling_type.has_value() && ident.find("rerank") != std::string::npos);
  const bool qwen_is_embed = pooling_type.has_value() && !qwen_is_rerank;
  if (!qwen_is_embed && !qwen_is_rerank) {
    SetError(ctx.error,
             "NPU qwen3 supports only Qwen3-Embedding (pooling_type declared) "
             "and Qwen3-Reranker GGUFs");
    return false;
  }
  using NpuEnc = mbufo::core::npu::NpuQwen3Encoder;
  const auto qwen_role =
      qwen_is_embed ? NpuEnc::Role::kEmbedding : NpuEnc::Role::kReranker;
  const std::string qwen_id =
      qwen_is_embed ? "qwen3-embedding" : "qwen3-reranker";
  std::unique_ptr<NpuEnc> enc;
  auto qwen_slot = std::make_shared<NpuEnc*>(nullptr);
  std::string npu_err;
  const bool q_ok = LoadNpuServable(
      qwen_id,
      [&](std::string* e) {
        enc = NpuEnc::Load(ctx.model_path, qwen_role,
                           mbufo::core::npu::graph::LinearBackend::kNpuQ8, e);
        *qwen_slot = enc.get();
        return enc != nullptr;
      },
      [&](std::string* e) {
        if (qwen_is_embed) {
          NpuEnc::Ids ids;
          std::vector<float> v;
          return enc->EncodeText("npu warmup", &ids, e) &&
                 enc->Forward(ids, &v, nullptr, e);
        }
        const std::vector<std::string> docs{"warmup document",
                                            "another document"};
        std::vector<float> scores;
        return enc->Score("warmup query", docs, "", &scores, nullptr, nullptr,
                          e);
      },
      [qwen_slot]() {
        if (*qwen_slot != nullptr) (*qwen_slot)->Release();
      },
      &npu_err);
  if (!q_ok) {
    SetError(ctx.error, "Qwen3 NPU load failed: " + npu_err);
    return false;
  }
  Logger::Info("loader", "event=npu_loaded model=" + qwen_id +
                             " runtime=NpuOpGraph quant=q8");
  const std::uint32_t qwen_cap = static_cast<std::uint32_t>(enc->MaxTokens());
  std::uint32_t effective_context = ctx.max_context;
  if (effective_context == 0 || effective_context > qwen_cap) {
    effective_context = qwen_cap;
  }
  {
    auto new_state = std::make_shared<InferenceBackend::Impl::State>();
    new_state->model_id = qwen_id;
    new_state->max_context = effective_context;
    new_state->model_path = ctx.model_path;
    const std::lock_guard<std::mutex> lock(ctx.impl.state_mutex);
    ctx.impl.state = std::move(new_state);
  }
  {
    const std::lock_guard<std::mutex> lock(ctx.impl.encoder_mutex);
    ctx.impl.embedder.reset();
    ctx.impl.reranker.reset();
    ctx.impl.embedder_key = nullptr;
    ctx.impl.reranker_key = nullptr;
    if (qwen_is_embed) {
      ctx.impl.embedder = MakeNpuQwenEmbeddingRunner(std::move(enc));
    } else {
      ctx.impl.reranker = MakeNpuQwenRerankRunner(std::move(enc));
    }
  }
  return true;
}
#endif

bool InferenceBackend::Impl::LoadEmbeddingGemma2Arch(ArchLoadContext& ctx) {
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "EmbeddingGemma 2 does not support --mmproj");
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) ||
      ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(ctx.error,
             "EmbeddingGemma 2 is an embedding encoder: no disk cache or "
             "speculative decoding");
    return false;
  }
  std::string eg_error;
  auto eg_model =
      models::embeddinggemma2::EngineModel::Create(ctx.model_path, &eg_error);
  if (eg_model == nullptr) {
    SetError(ctx.error, "Failed to create EmbeddingGemma 2 model: " + eg_error);
    return false;
  }
  if (ctx.target_dev == "npu") {
#ifdef MBUFO_ENABLE_NPU
    if (!ctx.npu_quant.empty()) {
#if defined(_WIN32)
      (void)_putenv_s("MBUFO_NPU_QUANT",
                      ctx.npu_quant == "bf16" ? "" : ctx.npu_quant.c_str());
#else
      if (ctx.npu_quant == "bf16") {
        ::unsetenv("MBUFO_NPU_QUANT");
      } else {
        ::setenv("MBUFO_NPU_QUANT", ctx.npu_quant.c_str(), 1);
      }
#endif
    }
    std::string npu_err;
    const bool eg_ok = LoadNpuServable(
        "embeddinggemma-2",
        [&](std::string* e) {
          if (!eg_model->LoadNpuWeights(e)) return false;
          eg_model->SetNpuScheduler(&GlobalNpuScheduler());
          eg_model->SetNpuLaneConfig(NpuLaneConfigForDevice("npu"));
          return true;
        },
        [&](std::string* e) {
          const std::vector<std::vector<std::uint32_t>> texts{
              {2, 4, 5, 6, 7, 8, 9, 10}, std::vector<std::uint32_t>(140, 6)};
          return eg_model->EmbedBatch(texts, e).has_value();
        },
        [m = eg_model.get()]() { m->UnloadNpuWeights(); }, &npu_err);
    if (!eg_ok) {
      SetError(ctx.error, "EmbeddingGemma 2 NPU weight load failed: " + npu_err);
      return false;
    }
    Logger::Info("loader",
                 "event=npu_loaded model=embeddinggemma-2 quant=" +
                     std::string(ctx.npu_quant == "q4" ? "q4" : "q8"));
#else
    SetError(ctx.error,
             "NPU backend is disabled in this build (rebuild with "
             "-DMBUFO_ENABLE_NPU=ON)");
    return false;
#endif
  } else {
    eg_model->SetNpuLaneConfig(NpuLaneConfigForDevice("gpu"));
  }
  std::uint32_t effective_context = ctx.max_context;
  if (effective_context == 0 ||
      effective_context > models::embeddinggemma2::kMaxTokens) {
    effective_context = models::embeddinggemma2::kMaxTokens;
  }
  {
    auto new_state = std::make_shared<InferenceBackend::Impl::State>();
    new_state->model_id = "embeddinggemma-2";
    new_state->max_context = effective_context;
    new_state->model_path = ctx.model_path;
    const std::lock_guard<std::mutex> lock(ctx.impl.state_mutex);
    ctx.impl.state = std::move(new_state);
  }
  {
    const std::lock_guard<std::mutex> lock(ctx.impl.encoder_mutex);
    ctx.impl.embedder = MakeEmbeddingGemma2Runner(std::move(eg_model));
    ctx.impl.embedder_key = nullptr;
    ctx.impl.reranker.reset();
    ctx.impl.reranker_key = nullptr;
  }
  return true;
}

bool InferenceBackend::Impl::LoadBertArch(ArchLoadContext& ctx) {
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "BERT reranker models do not support --mmproj");
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "BERT reranker models do not support the persistent disk cache");
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(ctx.error,
             "BERT reranker models do not support speculative decoding");
    return false;
  }
  if (ctx.reader->GetMetadataUint32("bert.pooling_type").has_value()) {
    std::string bge_error;
    auto bge_model =
        models::bge_m3::EngineModel::Create(ctx.model_path, &bge_error);
    if (bge_model == nullptr) {
      SetError(ctx.error, "Failed to create BERT embedding model: " + bge_error);
      return false;
    }
    if (ctx.target_dev == "npu") {
#ifdef MBUFO_ENABLE_NPU
      std::string npu_err;
      const bool bge_ok = LoadNpuServable(
          "bge-m3",
          [&](std::string* e) { return bge_model->LoadNpuWeights("", e); },
          [&](std::string* e) {
            std::vector<std::vector<std::uint32_t>> texts{
                {0, 6, 4, 5, 2}, std::vector<std::uint32_t>(70, 6)};
            std::vector<std::vector<float>> cls;
            return bge_model->RunNpuCls(texts, &cls, nullptr, e);
          },
          [m = bge_model.get()]() { m->UnloadNpuWeights(); }, &npu_err);
      if (!bge_ok) {
        SetError(ctx.error, "bge-m3 NPU weight load failed: " + npu_err);
        return false;
      }
      Logger::Info("loader",
                   "event=npu_loaded model=bge-m3 runtime=NpuOpGraph quant=q8");
#else
      SetError(ctx.error,
               "NPU backend is disabled in this build (rebuild with "
               "-DMBUFO_ENABLE_NPU=ON)");
      return false;
#endif
    }
    const std::uint32_t native_context =
        bge_model->Config().max_position_embeddings;
    std::uint32_t effective_context = ctx.max_context;
    if (effective_context == 0 || effective_context > native_context) {
      effective_context = native_context;
    }
    if (effective_context < 2) {
      SetError(ctx.error, "HTTP context exceeds the BERT embedding context");
      return false;
    }
    {
      auto new_state = std::make_shared<InferenceBackend::Impl::State>();
      new_state->model_id = bge_model->Config().model_name;
      new_state->max_context = effective_context;
      new_state->model_path = ctx.model_path;
      const std::lock_guard<std::mutex> lock(ctx.impl.state_mutex);
      ctx.impl.state = std::move(new_state);
    }
    {
      std::function<void(models::bge_m3::EngineSession&)> configure;
#ifdef MBUFO_ENABLE_NPU
      if (ctx.target_dev == "npu") {
        configure = [](models::bge_m3::EngineSession& session) {
          session.SetNpuScheduler(&GlobalNpuScheduler());
          session.SetNpuLaneConfig(NpuLaneConfigForDevice("npu"));
        };
      }
#endif
      const std::lock_guard<std::mutex> lock(ctx.impl.encoder_mutex);
      ctx.impl.embedder = MakeBgeM3EmbeddingRunner(
          std::move(bge_model), /*on_npu=*/ctx.target_dev == "npu",
          std::move(configure));
      ctx.impl.embedder_key = nullptr;
      ctx.impl.reranker.reset();
      ctx.impl.reranker_key = nullptr;
    }
    return true;
  }
  std::string rerank_error;
  auto rerank_model =
      models::bge_reranker::EngineModel::Create(ctx.model_path, &rerank_error);
  if (rerank_model == nullptr) {
    SetError(ctx.error,
             "Failed to create BERT reranker model: " + rerank_error);
    return false;
  }
  if (ctx.target_dev == "npu") {
#ifdef MBUFO_ENABLE_NPU
    std::string npu_err;
    const bool rr_ok = LoadNpuServable(
        "bge-reranker",
        [&](std::string* e) { return rerank_model->LoadNpuWeights("", e); },
        [&](std::string* e) {
          const std::vector<std::vector<std::uint32_t>> pairs{
              {0, 6, 4, 2, 5, 7, 2}, {0, 6, 4, 2, 8, 9, 10, 2}};
          std::vector<std::vector<float>> cls;
          return rerank_model->Encoder().RunNpuCls(pairs, &cls, nullptr, e);
        },
        [m = rerank_model.get()]() { m->UnloadNpuWeights(); }, &npu_err);
    if (!rr_ok) {
      SetError(ctx.error, "bge-reranker NPU weight load failed: " + npu_err);
      return false;
    }
    Logger::Info(
        "loader",
        "event=npu_loaded model=bge-reranker runtime=NpuOpGraph quant=q8");
#else
    SetError(ctx.error,
             "NPU backend is disabled in this build (rebuild with "
             "-DMBUFO_ENABLE_NPU=ON)");
    return false;
#endif
  }
  const std::uint32_t native_context =
      rerank_model->Config().max_position_embeddings;
  std::uint32_t effective_context = ctx.max_context;
  if (effective_context == 0) effective_context = native_context;
  if (effective_context < 2 || effective_context > native_context) {
    SetError(ctx.error, "HTTP context exceeds the BERT reranker context");
    return false;
  }
  {
    auto new_state = std::make_shared<InferenceBackend::Impl::State>();
    new_state->model_id = rerank_model->Config().model_name;
    new_state->max_context = effective_context;
    new_state->model_path = ctx.model_path;
    const std::lock_guard<std::mutex> lock(ctx.impl.state_mutex);
    ctx.impl.state = std::move(new_state);
  }
  {
    std::function<void(models::bge_reranker::EngineSession&)> configure;
#ifdef MBUFO_ENABLE_NPU
    if (ctx.target_dev == "npu") {
      configure = [](models::bge_reranker::EngineSession& session) {
        session.SetNpuScheduler(&GlobalNpuScheduler());
        session.SetNpuLaneConfig(NpuLaneConfigForDevice("npu"));
      };
    }
#endif
    const std::lock_guard<std::mutex> lock(ctx.impl.encoder_mutex);
    ctx.impl.reranker =
        MakeBgeRerankRunner(std::move(rerank_model), std::move(configure));
    ctx.impl.reranker_key = nullptr;
    ctx.impl.embedder.reset();
    ctx.impl.embedder_key = nullptr;
  }
  return true;
}

bool InferenceBackend::Impl::LoadNemoChonkArch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, DescribeNemoChonkKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kMtp) {
    SetError(ctx.error,
             "NemoChonk HTTP models support only MTP speculative decoding "
             "(--speculative mtp --draft-model <sidecar.gguf>)");
    return false;
  }
  if (ctx.speculative_config.backend == TextSpeculativeBackend::kMtp &&
      ctx.speculative_config.draft_model_path.empty()) {
    SetError(ctx.error,
             "NemoChonk MTP needs the sidecar GGUF as --draft-model");
    return false;
  }
  if (ctx.session_count == 0) {
    SetError(ctx.error, "HTTP session count must be at least one");
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "NemoChonk HTTP models do not support the persistent disk cache");
    return false;
  }
  if (ctx.Cancelled()) {
    SetError(ctx.error, "load cancelled");
    return false;
  }
  try {
    auto runner = MakeNemoChonkRunner(
        ctx.model_path, ctx.max_context, ctx.error,
        ctx.speculative_config.backend == TextSpeculativeBackend::kMtp
            ? ctx.speculative_config.draft_model_path
            : std::string{},
        ctx.speculative_config.max_draft_tokens,
        ctx.speculative_config.min_draft_tokens, ctx.vision_model_path,
        resolved_kv,
        effective_kv == core::engine::KvMode::kK4V8 ||
            effective_kv == core::engine::KvMode::kQ4,
        effective_kv == core::engine::KvMode::kK8V4 ||
            effective_kv == core::engine::KvMode::kQ4);
    if (runner == nullptr) return false;
    auto new_state = std::make_shared<InferenceBackend::Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kMistralNano;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = !ctx.vision_model_path.empty();
    return ctx.impl.PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), ctx.session_count,
        ctx.prefill_policy, ctx.scheduler_policy, std::nullopt,
        ctx.ram_cache_config, ctx.error);
  } catch (const std::exception& exception) {
    SetError(ctx.error, exception.what());
    return false;
  }
}

bool InferenceBackend::Impl::LoadGlimmerArch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::glimmer::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kDFlash) {
    SetError(ctx.error,
             "Glimmer HTTP models support only DFlash speculative decoding "
             "(--speculative dflash2 --dflash-model PATH) or --speculative off");
    return false;
  }
  if (ctx.Cancelled()) {
    SetError(ctx.error, "load cancelled");
    return false;
  }
  auto model = models::glimmer::Model::Load(
      ctx.model_path,
      models::glimmer::ModelOptions{
          .max_context = ctx.max_context,
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                          effective_kv == core::engine::KvMode::kK4V8),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                            effective_kv == core::engine::KvMode::kK8V4),
          .load_cancel = ctx.load_cancel,
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create Glimmer model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "Glimmer HTTP models do not support the persistent disk cache");
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config,
      ctx.vision_model_path);
}

bool InferenceBackend::Impl::LoadFlintArch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::flint::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "Flint HTTP models do not support --mmproj");
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kDFlash) {
    SetError(ctx.error,
             "Flint HTTP models support only DFlash speculative decoding "
             "(pass --speculative off or --speculative dflash --dflash-model)");
    return false;
  }
  if (ctx.Cancelled()) {
    SetError(ctx.error, "load cancelled");
    return false;
  }
  auto model = models::flint::Model::Load(
      ctx.model_path,
      models::flint::ModelOptions{
          .max_context = ctx.max_context,
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kK4V8 ||
                          effective_kv == core::engine::KvMode::kQ4),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kK8V4 ||
                            effective_kv == core::engine::KvMode::kQ4),
          .load_cancel = ctx.load_cancel,
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create Flint model: " + ctx.load_error);
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

bool InferenceBackend::Impl::LoadLagunaArch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::laguna::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "Laguna HTTP models do not support --mmproj");
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(ctx.error,
             "Laguna HTTP models do not support speculative decoding yet "
             "(pass --speculative off)");
    return false;
  }
  if (ctx.Cancelled()) {
    SetError(ctx.error, "load cancelled");
    return false;
  }
  auto model = models::laguna::Model::Load(
      ctx.model_path,
      models::laguna::ModelOptions{
          .max_context = ctx.max_context,
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kK4V8 ||
                          effective_kv == core::engine::KvMode::kQ4),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kK8V4 ||
                            effective_kv == core::engine::KvMode::kQ4),
          .load_cancel = ctx.load_cancel,
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create Laguna model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "Laguna HTTP models do not support the persistent disk cache");
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

bool InferenceBackend::Impl::LoadInkling2Arch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::inkling::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/false, &effective_kv)) {
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kDSpark &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kMtp &&
      ctx.speculative_config.backend != TextSpeculativeBackend::kDFlash) {
    SetError(ctx.error,
             "Inkling HTTP models support DSpark or DFlash2 speculative "
             "decoding (--speculative dspark|dflash2 --dspark-model PATH) "
             "or --speculative off");
    return false;
  }
  const bool want_dspark =
      ctx.speculative_config.backend == TextSpeculativeBackend::kDSpark ||
      ctx.speculative_config.backend == TextSpeculativeBackend::kMtp ||
      ctx.speculative_config.backend == TextSpeculativeBackend::kDFlash;
  if (want_dspark && ctx.speculative_config.draft_model_path.empty()) {
    SetError(ctx.error,
             "Inkling speculative decoding requires --dspark-model "
             "(or --mtp-model/--dflash-model)");
    return false;
  }
  if (ctx.target_dev == "fusion") {
#if !defined(MBUFO_NPU_MIKE_XRT)
    SetError(ctx.error,
             "Fusion mode requires an XRT-enabled NPU build "
             "(MBUFO_NPU_MIKE_XRT is disabled in this binary)");
    return false;
#endif
  }
  auto model = models::inkling::Model::Load(
      ctx.model_path,
      models::inkling::ModelOptions{
          .max_context = ctx.max_context,
          .kv_cache_quant = resolved_kv,
          .kv_cache_quant_supplied = ctx.kv_cache_quant_supplied,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kK4V8 ||
                          effective_kv == core::engine::KvMode::kQ4),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kK8V4 ||
                            effective_kv == core::engine::KvMode::kQ4),
          .vision_model_path = ctx.vision_model_path,
          .dspark_model_path = want_dspark
                                   ? ctx.speculative_config.draft_model_path
                                   : std::string{},
          .device_target = ctx.target_dev,
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create Inkling model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "Inkling HTTP models do not support the persistent disk cache");
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

bool InferenceBackend::Impl::LoadLlamaArch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::llama::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "Llama HTTP models do not support --mmproj");
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(ctx.error,
             "Llama HTTP models do not support speculative decoding "
             "(pass --speculative off)");
    return false;
  }
  auto model = models::llama::Model::Load(
      ctx.model_path,
      models::llama::ModelOptions{
          .max_context = ctx.max_context,
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                          effective_kv == core::engine::KvMode::kK4V8),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                            effective_kv == core::engine::KvMode::kK8V4),
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create Llama model: " + ctx.load_error);
    return false;
  }
  std::cerr << "[llama] kv_cache_quant=" << resolved_kv << '\n';
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "Llama HTTP models do not support the persistent disk cache");
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

bool InferenceBackend::Impl::LoadLfm3Arch(ArchLoadContext& ctx) {
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(ctx.error,
             "LFM3 HTTP models do not support speculative decoding "
             "(pass --speculative off)");
    return false;
  }
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::lfm3::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  auto model = models::lfm3::Model::Load(
      ctx.model_path,
      models::lfm3::ModelOptions{
          .max_context = ctx.max_context,
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kK4V8 ||
                          effective_kv == core::engine::KvMode::kQ4),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kK8V4 ||
                            effective_kv == core::engine::KvMode::kQ4),
          .vision_model_path = ctx.vision_model_path,
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create LFM3 model: " + ctx.load_error);
    return false;
  }
  std::cerr << "[lfm3] kv_cache_quant=" << resolved_kv
            << " vision=" << (!ctx.vision_model_path.empty() ? "on" : "off")
            << '\n';
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "LFM3 HTTP models do not support the persistent disk cache");
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

bool InferenceBackend::Impl::LoadGptOssArch(ArchLoadContext& ctx) {
  std::string resolved_kv;
  core::engine::KvMode effective_kv = core::engine::KvMode::kF16;
  if (!ResolveArchKv(ctx, models::gptoss::DescribeKvSupport(), &resolved_kv,
                     /*pass_q8_for_4bit=*/true, &effective_kv)) {
    return false;
  }
  if (!ctx.vision_model_path.empty()) {
    SetError(ctx.error, "GPT-OSS HTTP models do not support --mmproj");
    return false;
  }
  if (ctx.speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(ctx.error,
             "GPT-OSS HTTP models do not support speculative decoding "
             "(MTP and draft backends have no serve path; pass "
             "--speculative off)");
    return false;
  }
  auto model = models::gptoss::Model::Load(
      ctx.model_path,
      models::gptoss::ModelOptions{
          .max_context = ctx.max_context,
          .kv_cache_quant = resolved_kv,
          .kv_key_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                          effective_kv == core::engine::KvMode::kK4V8),
          .kv_value_4bit = (effective_kv == core::engine::KvMode::kQ4 ||
                            effective_kv == core::engine::KvMode::kK8V4),
      },
      &ctx.load_error);
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create GPT-OSS model: " + ctx.load_error);
    return false;
  }
  std::cerr << "[gpt-oss] kv_cache_quant=" << resolved_kv << '\n';
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config)) {
    SetError(ctx.error,
             "GPT-OSS HTTP models do not support the persistent disk cache");
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config);
}

bool InferenceBackend::Impl::LoadQwenArch(ArchLoadContext& ctx) {
  if (ctx.kv_cache_quant_supplied &&
      !core::engine::ResolveKvMode(models::qwen::DescribeQwenKvSupport(256),
                                   ctx.kv_cache_quant, true, nullptr, nullptr,
                                   ctx.error)) {
    return false;
  }
  std::shared_ptr<models::qwen::vision::Encoder> vision;
  try {
    const auto qwen_embed_len =
        ctx.reader->GetMetadataUint64("qwen35.embedding_length")
            .value_or(
                ctx.reader->GetMetadataUint64("qwen35moe.embedding_length")
                    .value_or(0));
    if (qwen_embed_len == 5120 || qwen_embed_len == 2048 ||
        qwen_embed_len == 2560) {
      vision = models::qwen::vision::Encoder::Open(
          ctx.model_path, ctx.vision_model_path,
          static_cast<std::uint32_t>(qwen_embed_len));
    } else if (!ctx.vision_model_path.empty()) {
      throw std::invalid_argument(
          "image input supports Qwen3.8-27B, Flash-Next, and "
          "Qwen3.5/Ornith 35B-A3B");
    }
  } catch (const std::exception& e) {
    SetError(ctx.error, e.what());
    return false;
  }
  Logger::Info("loader", "event=load_phase phase=target_weights " +
                             Logger::MemoryStatus());
  auto model = hip::QwenGpuModel::CreateFromGguf(ctx.reader, &ctx.load_error,
                                                 std::move(vision));
  if (model == nullptr) {
    SetError(ctx.error, "Failed to create GPU model: " + ctx.load_error);
    return false;
  }
  if (DiskCacheEnabled(ctx.resolved_disk_cache_config) &&
      ctx.resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "Qwen", *ctx.reader,
          &ctx.resolved_disk_cache_config.model_artifact_fingerprint,
          ctx.error)) {
    return false;
  }
  return ctx.backend.load(
      std::move(model), ctx.error, ctx.max_context, ctx.session_count,
      ctx.prefill_policy, ctx.scheduler_policy, ctx.speculative_config,
      std::move(ctx.resolved_disk_cache_config), ctx.ram_cache_config,
      ctx.kv_cache_quant, ctx.kv_cache_quant_supplied);
}

bool InferenceBackend::Impl::LoadQwen3Arch(ArchLoadContext& ctx) {
#ifdef MBUFO_ENABLE_NPU
  if (ctx.target_dev == "npu") {
    return LoadQwen3NpuArch(ctx);
  }
#endif
  return LoadQwenArch(ctx);
}

const InferenceBackend::Impl::ArchSpec* InferenceBackend::Impl::FindArchSpec(
    std::string_view architecture) noexcept {
  static constexpr ArchSpec kArchLoaders[] = {
      {"bert", true, false, &LoadBertArch},
      {"deepseek4", false, false, &LoadDeepSeek4Arch},
      {"deepseek41", false, false, &LoadDeepSeek41Arch},
      {"hy_v4_flash", false, false, &LoadHy4FlashArch},
      {"embedding_gemma2", true, false, &LoadEmbeddingGemma2Arch},
      {"gemma4", false, false, &LoadGemma4Arch},
      {"gpt-oss", false, false, &LoadGptOssArch},
      {"inkling2", false, false, &LoadInkling2Arch, true},
      {"flint", false, false, &LoadFlintArch},
      {"laguna", false, false, &LoadLagunaArch},
      {"lfm3", false, false, &LoadLfm3Arch},
      {"llama", false, false, &LoadLlamaArch},
      {"muse-glimmer", false, false, &LoadGlimmerArch},
      {"nemochonk", false, false, &LoadNemoChonkArch},
      {"qwen", false, false, &LoadQwenArch},
      {"qwen2", false, false, &LoadQwenArch},
      {"qwen3", true, false, &LoadQwen3Arch},
      {"qwen35", false, false, &LoadQwenArch},
      {"qwen35moe", false, false, &LoadQwenArch},
      {"qwen3_next", false, false, &LoadQwenArch},
      {"qwen3moe", false, false, &LoadQwenArch},
      {"qwen4", false, false, &LoadQwenArch},
      {"qwen4exp", false, true, &LoadQwen4ExpArch},
      {"qwen4moe", false, false, &LoadQwenArch},
  };
  for (const auto& entry : kArchLoaders) {
    if (entry.architecture == architecture) return &entry;
  }
  return nullptr;
}

#endif  // ENGINE_ENABLE_HIP

bool InferenceBackend::load(const std::string& model_path, std::string* error,
                            std::uint32_t max_context,
                            std::size_t session_count,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            const TextSpeculativeConfig& speculative_config,
                            const TextDiskCacheConfig& disk_cache_config,
                            const std::string& vision_model_path,
                            TextRunnerRamCacheOptions ram_cache_config,
                            const std::string& kv_cache_quant,
                            bool enable_yarn,
                            bool kv_cache_quant_supplied,
                            const std::string& device_target,
                            const std::string& npu_quant,
                            const std::shared_ptr<const std::atomic<bool>>&
                                load_cancel) {
#ifndef MBUFO_ENABLE_NPU
  (void)npu_quant;
#endif
  const auto load_cancelled = [&load_cancel]() {
    return load_cancel != nullptr &&
           load_cancel->load(std::memory_order_relaxed);
  };
  if (load_cancelled()) {
    SetError(error, "load cancelled");
    return false;
  }
#if defined(ENGINE_ENABLE_HIP)
  const std::string target_dev =
      device_target.empty() ? std::string("gpu") : device_target;
  {
    const std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->device_target = target_dev;
  }
  std::string load_error;
  auto reader_owner = core::GgufReader::OpenFile(model_path, &load_error, core::GgufOpenOptions{.allow_unsized_tensors = true});
  if (reader_owner == nullptr) {
    SetError(error, "Failed to open GGUF: " + load_error);
    return false;
  }
  const std::shared_ptr<const core::GgufReader> reader(std::move(reader_owner));
  if (load_cancelled()) {
    SetError(error, "load cancelled");
    return false;
  }
  const auto architecture =
      reader->GetMetadataString("general.architecture").value_or("");
  const auto* arch_spec = Impl::FindArchSpec(architecture);
  if (arch_spec == nullptr) {
    SetError(error,
             "Unsupported GGUF architecture '" + std::string(architecture) + "'");
    return false;
  }
  if (target_dev == "npu" && !arch_spec->supports_npu) {
    SetError(error,
             "NPU device is only supported for bge-m3, bge-reranker-v2-m3, "
             "embeddinggemma-2, Qwen3-Embedding and Qwen3-Reranker GGUFs "
             "(got architecture '" +
                 std::string(architecture) + "')");
    return false;
  }
  if (target_dev == "fusion" && !arch_spec->supports_fusion) {
    SetError(error, "Fusion device is not supported for GGUF architecture '" +
                        std::string(architecture) + "'");
    return false;
  }
  if (enable_yarn && !arch_spec->supports_yarn) {
    SetError(error, "--enable-yarn applies only to Qwen3.8-Flash-Next");
    return false;
  }
  const std::uint64_t native =
      reader->GetMetadataUint64(std::string(architecture) + ".context_length")
          .value_or(0);
  if (max_context == 0) {
    if (native < 2 || native > std::numeric_limits<std::uint32_t>::max()) {
      SetError(error,
               "GGUF has no valid native context length; specify --context");
      return false;
    }
    max_context = static_cast<std::uint32_t>(native);
  }
  Impl::ArchLoadContext ctx{
      .backend = *this,
      .impl = *impl_,
      .model_path = model_path,
      .reader = reader,
      .architecture = architecture,
      .target_dev = target_dev,
      .npu_quant = npu_quant,
      .max_context = max_context,
      .session_count = session_count,
      .prefill_policy = prefill_policy,
      .scheduler_policy = scheduler_policy,
      .speculative_config = speculative_config,
      .resolved_disk_cache_config = disk_cache_config,
      .vision_model_path = vision_model_path,
      .ram_cache_config = ram_cache_config,
      .kv_cache_quant = kv_cache_quant,
      .enable_yarn = enable_yarn,
      .kv_cache_quant_supplied = kv_cache_quant_supplied,
      .load_cancel = load_cancel,
      .error = error,
      .native_context =
          native <= std::numeric_limits<std::uint32_t>::max()
              ? static_cast<std::uint32_t>(native)
              : 0u,
  };
  return arch_spec->load(ctx);
#else
  (void)model_path;
  (void)max_context;
  (void)session_count;
  (void)prefill_policy;
  (void)scheduler_policy;
  (void)speculative_config;
  (void)disk_cache_config;
  (void)vision_model_path;
  (void)ram_cache_config;
  (void)kv_cache_quant;
  (void)enable_yarn;
  (void)kv_cache_quant_supplied;
  (void)device_target;
  (void)npu_quant;
  SetError(error, "HTTP inference requires the HIP backend");
  return false;
#endif
}

#if defined(ENGINE_ENABLE_HIP)
bool InferenceBackend::load(std::shared_ptr<const hip::QwenGpuModel> model,
                            std::string* error, std::uint32_t max_context,
                            std::size_t session_count,
                            TextPrefillPolicy prefill_policy,
                            TextSchedulerPolicy scheduler_policy,
                            TextSpeculativeConfig speculative_config,
                            TextDiskCacheConfig disk_cache_config,
                            TextRunnerRamCacheOptions ram_cache_config,
                            const std::string& kv_cache_quant,
                            bool kv_cache_quant_supplied) {
  if (model == nullptr) {
    SetError(error, "Qwen GPU model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->GetConfig().context_length;
  if (max_context < 2 || max_context > model->GetConfig().context_length) {
    SetError(error, "HTTP context exceeds the loaded Qwen model context");
    return false;
  }

  if (speculative_config.backend == TextSpeculativeBackend::kDSpark) {
    SetError(error, "DSpark HTTP decoding requires a DeepSeek model");
    return false;
  }
  if (speculative_config.backend == TextSpeculativeBackend::kMtp) {
    SetError(error, "MTP HTTP decoding requires a Qwen Flash-Next model");
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (!disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "Qwen persistent disk cache configuration is invalid");
    return false;
  }
  if (speculative_config.max_draft_tokens == 0 ||
      speculative_config.min_draft_tokens == 0 ||
      speculative_config.min_draft_tokens >
          speculative_config.max_draft_tokens) {
    SetError(error, "HTTP speculative draft limits are invalid");
    return false;
  }
  if (speculative_config.backend == TextSpeculativeBackend::kDFlash &&
      speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DFlash2 requires --min-draft-tokens 1; bound blocks with "
             "--draft-tokens");
    return false;
  }
  // Blocked-Q8 attention KV for Qwen3.8-27B-class models. An explicit
  // --kv-quant flag (or admin kv_cache_quant field) wins over the `mbufo
  // prompt` env switch (QWEN_KV_QUANT); with neither, f16 stays the default.
  // QwenGpuModel::CreateFromGguf needs no policy parameter: the policy
  // applies at executor/adapter level, not weight loading.
  auto qwen_policy = hip::QwenExecutionPolicy::Production();
  // Diagnostic: run the unfused QK-norm / RoPE / KV-write chain in decode and
  // prefill instead of the fused kernel (the chain ForwardTokenBatch always uses).
  if (const char* e = std::getenv("MBUFO_QWEN_NO_FUSE_QKROPE");
      e != nullptr && e[0] != '\0' && e[0] != '0')
    qwen_policy.fuse_qk_norm_rope_kv = false;
  const auto qwen_kv_support =
      models::qwen::DescribeQwenKvSupport(model->GetConfig().head_dim);
  std::string requested_qwen_kv = kv_cache_quant;
  bool requested_supplied = kv_cache_quant_supplied;
  const char* qwen_kv_source = requested_supplied ? "flag" : "default";
  if (!requested_supplied) {
    if (const char* kv_quant = std::getenv("QWEN_KV_QUANT");
        kv_quant != nullptr && kv_quant[0] != '\0') {
      requested_qwen_kv = kv_quant;
      requested_supplied = true;
      qwen_kv_source = "env";
    }
  }
  core::engine::KvMode effective_qwen_kv = core::engine::KvMode::kF16;
  std::string qwen_kv_note;
  if (!core::engine::ResolveKvMode(qwen_kv_support, requested_qwen_kv,
                                   requested_supplied, &effective_qwen_kv,
                                   &qwen_kv_note, error)) {
    return false;
  }
  const std::string qwen_kv_quant = core::engine::KvModeName(effective_qwen_kv);
  Logger::Info("kv", "[kv-contract] qwen: effective=" + qwen_kv_quant +
                         " source=" + qwen_kv_source +
                         (qwen_kv_note.empty() ? std::string()
                                               : " — " + qwen_kv_note));
  qwen_policy.blocked_q8_attention =
      (effective_qwen_kv != core::engine::KvMode::kF16);
  qwen_policy.kv_key_4bit =
      (effective_qwen_kv == core::engine::KvMode::kK4V8 ||
       effective_qwen_kv == core::engine::KvMode::kQ4);
  qwen_policy.kv_value_4bit =
      (effective_qwen_kv == core::engine::KvMode::kK8V4 ||
       effective_qwen_kv == core::engine::KvMode::kQ4);
  std::cerr << "[qwen] kv_cache_quant=" << qwen_kv_quant
            << " source=" << qwen_kv_source << '\n';
  if (qwen_policy.blocked_q8_attention &&
      speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      speculative_config.backend != TextSpeculativeBackend::kDFlash) {
    SetError(error,
             "q8 KV cache supports only --speculative dflash2 "
             "(MTP has no blocked-KV path); pass --speculative dflash2 or off");
    return false;
  }

  try {
    std::shared_ptr<const hip::QwenDFlashGpuModel> dflash_model;
    speculative::SpeculativeOptions speculative_options;
    if (speculative_config.backend == TextSpeculativeBackend::kDFlash) {
      if (speculative_config.draft_model_path.empty()) {
        SetError(error, "DFlash HTTP decoding requires --dflash-model");
        return false;
      }
      std::string dflash_error;
      auto dflash_reader_owner = core::GgufReader::OpenFile(
          speculative_config.draft_model_path, &dflash_error);
      if (dflash_reader_owner == nullptr) {
        SetError(error, "Failed to open DFlash GGUF: " + dflash_error);
        return false;
      }
      std::shared_ptr<const core::GgufReader> dflash_reader(
          std::move(dflash_reader_owner));
      if (DiskCacheEnabled(disk_cache_config) &&
          disk_cache_config.draft_model_artifact_fingerprint.empty() &&
          !FingerprintArtifact(
              "DFlash", *dflash_reader,
              &disk_cache_config.draft_model_artifact_fingerprint, error)) {
        return false;
      }
      if (DiskCacheEnabled(disk_cache_config) &&
          !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) {
        SetError(error,
                 "Qwen DFlash persistent disk cache configuration is "
                 "invalid");
        return false;
      }
      Logger::Info("loader", "event=load_phase phase=draft_weights " +
                                 Logger::MemoryStatus());
      dflash_model = hip::QwenDFlashGpuModel::Create(std::move(dflash_reader),
                                                     model, &dflash_error);
      if (dflash_model == nullptr) {
        SetError(error, "Failed to create DFlash model: " + dflash_error);
        return false;
      }

      speculative_options.dflash_policy = speculative_config.dflash_policy;
      speculative_options.max_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.min_draft_tokens =
          speculative_config.min_draft_tokens;
      speculative_options.initial_draft_tokens =
          speculative_config.max_draft_tokens;
      speculative_options.use_batched_verification =
          std::getenv("MBUFO_NO_BATCHED_VERIFY") == nullptr;
      speculative_options.retain_frontier_logits = true;
      speculative_options.enable_adaptive_draft_length = false;
    }

    PrepareVision(model->VisionEncoder());
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextPreset(model->GetConfig());
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->VisionEncoder() != nullptr;
    auto runner = MakeQwenRunner(
        std::move(model), max_context, std::move(dflash_model),
        speculative_options, disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint, qwen_policy);
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    Logger::Info("loader",
                 "event=load_phase phase=sessions " + Logger::MemoryStatus());
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::move(runner_disk_cache), ram_cache_config,
        error);
  } catch (const std::bad_alloc&) {
    SetError(error,
             "out of memory while allocating Qwen sessions for max_context=" +
                 std::to_string(max_context) +
                 "; free memory or load with a smaller max_context");
    return false;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::deepseek_v4_flash::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    std::optional<core::engine::AttentionGeometry> attention_geometry,
    std::optional<core::engine::MoeGeometry> moe_geometry) {
  if (model == nullptr) {
    SetError(error, "DeepSeek model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  const bool use_dspark =
      speculative_config.backend == TextSpeculativeBackend::kDSpark;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      (!use_dspark || !model->HasDspark())) {
    SetError(error, "DeepSeek DSpark requires a loaded support model");
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded DeepSeek model context");
    return false;
  }
  if (use_dspark && (speculative_config.max_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens >
                         speculative_config.max_draft_tokens)) {
    SetError(error, "DeepSeek DSpark draft limits are invalid");
    return false;
  }
  if (use_dspark && speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DSpark uses model-owned adaptive drafting; custom draft "
             "floors are unsupported");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (use_dspark &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "DeepSeek persistent disk cache configuration is invalid");
    return false;
  }

  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kDeepSeekV4Flash;
    new_state->sampling_defaults.supplied = {};
    auto runner = MakeDeepSeekRunner(
        std::move(model), max_context, use_dspark,
        speculative_config.max_draft_tokens,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint,
        std::move(attention_geometry), std::move(moe_geometry));
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::move(runner_disk_cache), ram_cache_config,
        error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}


std::shared_ptr<TextModelRunner> MakeHy4FlashRunner(
    std::shared_ptr<models::hy4_flash::ServingModel> model,
    std::uint32_t max_context,
    std::optional<core::engine::AttentionGeometry> attention_geometry,
    std::optional<core::engine::MoeGeometry> moe_geometry,
    std::string artifact_fingerprint, std::string draft_fingerprint);

bool InferenceBackend::load(
    std::shared_ptr<models::hy4_flash::ServingModel> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    std::optional<core::engine::AttentionGeometry> attention_geometry,
    std::optional<core::engine::MoeGeometry> moe_geometry) {
  if (model == nullptr) {
    SetError(error, "Hy4-Flash model must not be null");
    return false;
  }
  if (max_context == 0) max_context = model->MaxContext();
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (model->HasDrafter() &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error,
             "Hy4-Flash persistent disk cache configuration is invalid");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->max_context = max_context;
    new_state->supports_images = model->HasVision();
    auto runner = MakeHy4FlashRunner(
        std::move(model), max_context, std::move(attention_geometry),
        std::move(moe_geometry), disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint);
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::move(runner_disk_cache), ram_cache_config, error);
  } catch (const std::exception& e) {
    SetError(error, std::string("Failed to initialize Hy4-Flash runner: ") + e.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::deepseek41flash::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    std::optional<core::engine::AttentionGeometry> attention_geometry,
    std::optional<core::engine::MoeGeometry> moe_geometry) {
  if (model == nullptr) {
    SetError(error, "DeepSeek41 model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  const bool use_dspark =
      speculative_config.backend == TextSpeculativeBackend::kDSpark;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      (!use_dspark || !model->HasDspark())) {
    SetError(error, "DeepSeek41 DSpark requires a loaded support model");
    return false;
  }
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded DeepSeek41 model context");
    return false;
  }
  if (use_dspark && (speculative_config.max_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens == 0 ||
                     speculative_config.min_draft_tokens >
                         speculative_config.max_draft_tokens)) {
    SetError(error, "DeepSeek41 DSpark draft limits are invalid");
    return false;
  }
  if (use_dspark && speculative_config.min_draft_tokens != 1) {
    SetError(error,
             "DSpark uses model-owned adaptive drafting; custom draft "
             "floors are unsupported");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       (use_dspark &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error, "DeepSeek41 persistent disk cache configuration is invalid");
    return false;
  }

  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kDeepSeekV4Flash;
    new_state->sampling_defaults.supplied = {};
    // The prompt-cache share per session for a streamed expert cache:
    // room for a whole-context checkpoint per session (one in all with a
    // disk cache), at least 1 GiB in all. Serving bounds the automatic RAM
    // prompt-cache budget by it times the sessions, and sizes the expert
    // cache from what remains.
    std::size_t ram_share = 0;
    if (model->StreamsExperts()) {
      const auto checkpoint =
          models::deepseek41flash::ContinuationAdapter::
              FullContextBackingBytes(
                  max_context, use_dspark,
                  static_cast<std::size_t>(model->VocabSize()));
      const bool disk_cache = DiskCacheEnabled(disk_cache_config);
      const auto most = std::numeric_limits<std::size_t>::max();
      const auto per_session =
          checkpoint > most / session_count ? most : checkpoint * session_count;
      const auto total =
          std::max(disk_cache ? checkpoint : per_session,
                   std::size_t{1} << 30);
      ram_share = total / session_count + (total % session_count != 0);
      Logger::Info(
          "cache", "deepseek41 prompt-cache share per session: " +
                       std::to_string(ram_share) + " bytes (" +
                       std::to_string(checkpoint) + " for a " +
                       std::to_string(max_context) + "-token checkpoint, " +
                       (disk_cache ? "one in all with the disk cache"
                                   : "one per session") +
                       ", at least 1 GiB in all" + ")");
    }
    auto runner = MakeDeepSeek41Runner(
        std::move(model), max_context, use_dspark,
        speculative_config.max_draft_tokens,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint, ram_share,
        session_count, std::move(attention_geometry), std::move(moe_geometry));
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::move(runner_disk_cache), ram_cache_config,
        error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}


bool InferenceBackend::load(
    std::shared_ptr<models::qwen38_flash_next::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Qwen3.8-Flash-Next model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(
        error,
        "HTTP context exceeds the loaded Qwen3.8-Flash-Next model context");
    return false;
  }
  const bool spec_mtp =
      speculative_config.backend == TextSpeculativeBackend::kMtp;
  const bool spec_dflash =
      speculative_config.backend == TextSpeculativeBackend::kDFlash;
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      !((spec_mtp && model->HasMtp()) ||
        (spec_dflash && model->HasDflash2()))) {
    SetError(error,
             "Flash-Next speculative decoding requires a loaded draft model");
    return false;
  }
  if ((spec_mtp || spec_dflash) &&
      (speculative_config.max_draft_tokens == 0 ||
       speculative_config.min_draft_tokens != 1)) {
    SetError(error,
             "Qwen3.8-Flash-Next speculative drafts require a positive limit "
             "and --min-draft-tokens 1");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config) &&
      (!IsSha256Hex(disk_cache_config.model_artifact_fingerprint) ||
       ((spec_mtp || spec_dflash) &&
        !IsSha256Hex(disk_cache_config.draft_model_artifact_fingerprint)) ||
       disk_cache_config.capacity_bytes == 0)) {
    SetError(error,
             "Qwen3.8-Flash-Next persistent disk cache configuration is "
             "invalid");
    return false;
  }
  try {
    PrepareVision(model->VisionEncoder());
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kQwen38;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->VisionEncoder() != nullptr;
    const std::string kv_cache_quant = model->KvCacheQuant();
    auto runner = MakeFlashNextRunner(
        std::move(model), max_context,
        spec_mtp || spec_dflash,
        speculative_config.max_draft_tokens,
        disk_cache_config.model_artifact_fingerprint,
        disk_cache_config.draft_model_artifact_fingerprint, kv_cache_quant);
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::move(runner_disk_cache), ram_cache_config,
        error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::glimmer::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config,
    const std::string& vision_model_path) {
  if (model == nullptr) {
    SetError(error, "Glimmer model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Glimmer model context");
    return false;
  }
  auto shared_draft = decltype(models::glimmer::GlimmerDflashDraftBackend::LoadShared(model, std::string{}, 0, nullptr)){};
  if (speculative_config.backend == TextSpeculativeBackend::kDFlash) {
    if (speculative_config.draft_model_path.empty()) {
      SetError(error, "Glimmer DFlash speculative decoding requires --dflash-model");
      return false;
    }
    std::string draft_error;
    shared_draft = models::glimmer::GlimmerDflashDraftBackend::LoadShared(model, speculative_config.draft_model_path,
                                                                          max_context, &draft_error);
    if (shared_draft == nullptr) {
      SetError(error, "Failed to load the Glimmer DFlash draft: " + draft_error);
      return false;
    }
  } else if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error,
             "Glimmer HTTP models support only DFlash speculative decoding");
    return false;
  }
  // No continuation snapshots exist for Glimmer sessions, so the disk cache
  // has no identity to key on; the RAM pool owns every execution slot.
  if (DiskCacheEnabled(disk_cache_config)) {
    SetError(error,
             "Glimmer HTTP models do not support the persistent disk cache");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kGlimmer;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = !vision_model_path.empty();
    const bool plain_session = shared_draft == nullptr;
    const std::uint32_t draft_tokens =
        // 15 draft tokens (16 verify rows = one WMMA token tile) measured best on Glimmer Q4 (mean 37.9 tok/s over six
        // prompts vs 33.4 at 7, 26.6 at 20); the CLI default of 5 is treated as "unspecified" (pass any other value to override).
        std::min<std::uint32_t>(speculative_config.max_draft_tokens == 5 ? 15u : speculative_config.max_draft_tokens,
                                models::glimmer::kMaxDraftTokens);
    std::shared_ptr<void> shared_alias = shared_draft;
    auto runner = MakeGlimmerRunner(std::move(model), max_context, shared_alias, draft_tokens, vision_model_path);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::gptoss::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "GPT-OSS model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded GPT-OSS model context");
    return false;
  }
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error,
             "GPT-OSS HTTP models do not support speculative decoding");
    return false;
  }
  // No continuation snapshots exist for GPT-OSS sessions, so the disk cache
  // has no identity to key on; the RAM pool owns every execution slot.
  if (DiskCacheEnabled(disk_cache_config)) {
    SetError(error,
             "GPT-OSS HTTP models do not support the persistent disk cache");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = false;
    auto runner =
        MakeGptOssRunner(std::move(model), max_context);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::inkling::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Inkling model must not be null");
    return false;
  }
  if (max_context == 0) max_context = model->MaxContext();
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Inkling model context");
    return false;
  }
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      speculative_config.backend != TextSpeculativeBackend::kDSpark &&
      speculative_config.backend != TextSpeculativeBackend::kMtp &&
      speculative_config.backend != TextSpeculativeBackend::kDFlash) {
    SetError(error,
             "Inkling HTTP models support DSpark or DFlash2 speculative "
             "decoding or --speculative off");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config)) {
    SetError(error, "Inkling HTTP models do not support the persistent disk cache");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kInkling;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->HasVision();
    const bool want_dspark =
        (speculative_config.backend == TextSpeculativeBackend::kDSpark ||
         speculative_config.backend == TextSpeculativeBackend::kMtp ||
         speculative_config.backend == TextSpeculativeBackend::kDFlash) &&
        model->HasDspark();
    const std::uint32_t max_draft = want_dspark
        ? (speculative_config.max_draft_tokens > 0
               ? std::min(speculative_config.max_draft_tokens,
                          model->MaxDraftTokens())
               : model->MaxDraftTokens())
        : 0;
    auto runner = MakeInklingRunner(
        std::move(model), max_context,
        want_dspark ? speculative_config.draft_model_path : std::string{},
        max_draft);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::flint::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Flint model must not be null");
    return false;
  }
  if (max_context == 0) max_context = model->MaxContext();
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Flint model context");
    return false;
  }
  std::shared_ptr<models::glimmer::draft::DraftModel> draft_model;
  std::uint32_t max_draft_tokens = 0;
  if (speculative_config.backend == TextSpeculativeBackend::kDFlash) {
    if (speculative_config.draft_model_path.empty()) {
      SetError(error, "Flint DFlash speculative decoding requires --dflash-model");
      return false;
    }
    models::glimmer::draft::DraftModelOptions draft_opts;
    draft_opts.max_context = max_context;
    std::string draft_error;
    draft_model = models::glimmer::draft::DraftModel::Load(
        speculative_config.draft_model_path, draft_opts, {}, &draft_error);
    if (draft_model == nullptr) {
      SetError(error, "Failed to load Flint DFlash draft: " + draft_error);
      return false;
    }
    const auto& fw = model->weights();
    const auto& tc = fw.config;
    if (tc.hidden_size != draft_model->HiddenSize()) {
      SetError(error, "Flint DFlash hidden size mismatch");
      return false;
    }
    if (draft_model->MaskTokenId() == 0 ||
        draft_model->MaskTokenId() >= tc.vocab_size) {
      SetError(error, "Flint DFlash mask token id is invalid");
      return false;
    }
    models::glimmer::draft::TargetHead head;
    head.output.data = fw.output.data;
    head.output.device = fw.output.device;
    head.output.size_bytes = fw.output.size_bytes;
    head.output.type = fw.output.type;
    head.output.cols = fw.output.cols;
    head.output.rows = fw.output.rows;
    head.logit_scale = 1.0F;
    head.final_logit_softcapping = 0.0F;
    head.vocab_size = tc.vocab_size;
    draft_model->SetTargetHead(head);
    models::glimmer::draft::TargetEmbed embed;
    embed.device = fw.token_embd.device;
    embed.type = fw.token_embd.type;
    draft_model->SetTargetEmbed(embed);
    max_draft_tokens = speculative_config.max_draft_tokens;
  } else if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error, "Flint HTTP models support only DFlash speculative decoding");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = false;
    std::shared_ptr<void> shared_alias = draft_model;
    auto runner = MakeFlintRunner(std::move(model), max_context, shared_alias,
                                  max_draft_tokens);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& e) {
    SetError(error, std::string("Failed to initialize Flint runner: ") + e.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::laguna::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Laguna model must not be null");
    return false;
  }
  if (max_context == 0) max_context = model->MaxContext();
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Laguna model context");
    return false;
  }
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error, "Laguna HTTP models do not support speculative decoding");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config)) {
    SetError(error, "Laguna HTTP models do not support the persistent disk cache");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model = sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = false;
    auto runner = MakeLagunaRunner(std::move(model), max_context);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::llama::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Llama model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Llama model context");
    return false;
  }
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error,
             "Llama HTTP models do not support speculative decoding");
    return false;
  }
  // No continuation snapshots exist for Llama sessions, so the disk cache
  // has no identity to key on; the RAM pool owns every execution slot.
  if (DiskCacheEnabled(disk_cache_config)) {
    SetError(error,
             "Llama HTTP models do not support the persistent disk cache");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = false;
    auto runner =
        MakeLlamaRunner(std::move(model), max_context);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::lfm3::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "LFM3 model must not be null");
    return false;
  }
  if (max_context == 0) max_context = model->MaxContext();
  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded LFM3 model context");
    return false;
  }
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
    SetError(error, "LFM3 HTTP models do not support speculative decoding");
    return false;
  }
  if (DiskCacheEnabled(disk_cache_config)) {
    SetError(error,
             "LFM3 HTTP models do not support the persistent disk cache");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->HasVision();
    auto runner = MakeLfm3Runner(std::move(model), max_context);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::gemma4::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
  if (model == nullptr) {
    SetError(error, "Gemma4 model must not be null");
    return false;
  }
  if (max_context == 0)
    max_context = model->MaxContext();

  if (session_count == 0) {
    SetError(error, "HTTP session count must be at least one");
    return false;
  }
  if (max_context == 0 || max_context > model->MaxContext()) {
    SetError(error, "HTTP context exceeds the loaded Gemma4 model context");
    return false;
  }
  if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
      speculative_config.backend != TextSpeculativeBackend::kMtp) {
    SetError(error,
             "Gemma4 HTTP models support only MTP speculative decoding "
             "(--speculative mtp --mtp-model)");
    return false;
  }
  if (speculative_config.backend == TextSpeculativeBackend::kMtp) {
    if (speculative_config.draft_model_path.empty()) {
      SetError(error, "Gemma4 MTP HTTP decoding requires --mtp-model");
      return false;
    }
    if (speculative_config.max_draft_tokens == 0 ||
        speculative_config.max_draft_tokens > 16) {
      SetError(error,
               "Gemma4 MTP requires a draft limit in [1, 16] "
               "(--draft-tokens)");
      return false;
    }
  }
  // No continuation snapshots exist for Gemma4 sessions, so the disk cache
  // has no identity to key on; the RAM pool owns every execution slot.
  if (DiskCacheEnabled(disk_cache_config)) {
    SetError(error,
             "Gemma4 HTTP models do not support the persistent disk cache");
    return false;
  }
  try {
    auto new_state = std::make_shared<Impl::State>();
    new_state->sampling_defaults.model =
        sampling::TextModelPreset::kUnspecified;
    new_state->sampling_defaults.supplied = {};
    new_state->supports_images = model->HasVision();
    const bool use_mtp =
        speculative_config.backend == TextSpeculativeBackend::kMtp;
    auto runner = MakeGemma4Runner(
        std::move(model), max_context,
        use_mtp ? speculative_config.draft_model_path : std::string{},
        use_mtp ? speculative_config.max_draft_tokens : 0u);
    new_state->max_context = max_context;
    return impl_->PublishLoadedTextRunner(
        std::move(new_state), std::move(runner), session_count, prefill_policy,
        scheduler_policy, std::nullopt, ram_cache_config, error);
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}
#endif

std::string InferenceBackend::model_id() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_id : "unknown";
#else
  return "unknown";
#endif
}

std::vector<std::string> InferenceBackend::model_ids() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr)
    return {"unknown"};
  std::vector<std::string> ids{state->model_id};
  ids.insert(ids.end(), state->extra_model_ids.begin(),
             state->extra_model_ids.end());
  return ids;
#else
  return {"unknown"};
#endif
}

bool InferenceBackend::ready() const {
#if defined(ENGINE_ENABLE_HIP)
  return impl_->Snapshot() != nullptr;
#else
  return false;
#endif
}

bool InferenceBackend::device_lost() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler != nullptr &&
         state->scheduler->device_lost();
#else
  return false;
#endif
}

bool InferenceBackend::supports_images() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->supports_images;
#else
  return false;
#endif
}

std::uint32_t InferenceBackend::max_context() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->max_context : 0;
#else
  return 0;
#endif
}

std::vector<InferenceBackend::SessionState> InferenceBackend::session_states()
    const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr && state->scheduler != nullptr
             ? state->scheduler->SessionStates()
             : std::vector<SessionState>{};
#else
  return {};
#endif
}

InferenceBackend::SamplingDefaults InferenceBackend::sampling_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->sampling_defaults : SamplingDefaults{};
#else
  return {};
#endif
}

mbufo::ReasoningCapability InferenceBackend::reasoning_capability() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state != nullptr && state->scheduler != nullptr) {
    return state->scheduler->runner().reasoning_capability();
  }
#endif
  return {};
}

ReasoningOptions InferenceBackend::reasoning_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->reasoning_defaults : ReasoningOptions{};
#else
  return {};
#endif
}

InferenceBackend::InitialOutputState InferenceBackend::initial_output_state(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr) {
    return InitialOutputState::kContent;
  }
  return state->scheduler->runner().InitialOutputState(request);
#else
  (void)request;
  return InitialOutputState::kAuto;
#endif
}

std::string InferenceBackend::model_path() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->model_path : std::string{};
#else
  return {};
#endif
}

std::string InferenceBackend::device_target() const {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  return impl_->device_target.empty() ? std::string("gpu")
                                      : impl_->device_target;
#else
  return "gpu";
#endif
}

std::optional<DiskCacheSnapshot> InferenceBackend::disk_cache_snapshot() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state != nullptr && state->scheduler != nullptr)
    return state->scheduler->ListDiskCache();
#endif
  return std::nullopt;
}

DiskCacheDeleteResult InferenceBackend::retire_disk_cache(
    const std::vector<std::uint64_t>& ids, bool delete_all,
    bool delete_incompatible) {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state != nullptr && state->scheduler != nullptr)
    return state->scheduler->RetireDiskCache(ids, delete_all,
                                             delete_incompatible);
#else
  (void)ids;
  (void)delete_all;
  (void)delete_incompatible;
#endif
  return {};
}

std::string InferenceBackend::build_info() const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  return state != nullptr ? state->build_info : std::string{};
#else
  return {};
#endif
}

void InferenceBackend::set_served_artifact(const std::string& model_path,
                                           const std::string& build_info) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_path = model_path;
  updated->build_info = build_info;
  impl_->state = std::move(updated);
#else
  (void)model_path;
  (void)build_info;
#endif
}

void InferenceBackend::set_model_ids(std::vector<std::string> model_ids) {
#if defined(ENGINE_ENABLE_HIP)
  if (model_ids.empty()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->model_id = std::move(model_ids.front());
  updated->extra_model_ids.assign(
      std::make_move_iterator(model_ids.begin() + 1),
      std::make_move_iterator(model_ids.end()));
  impl_->state = std::move(updated);
#else
  (void)model_ids;
#endif
}

void InferenceBackend::set_sampling_defaults(
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    sampling::SamplingOverrides supplied) {
#if defined(ENGINE_ENABLE_HIP)
  sampling_config.Validate();
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->sampling_defaults.max_tokens = max_tokens;
  updated->sampling_defaults.sampling = sampling_config;
  updated->sampling_defaults.supplied = supplied;
  impl_->state = std::move(updated);
#else
  (void)max_tokens;
  (void)sampling_config;
  (void)supplied;
#endif
}

bool InferenceBackend::set_reasoning_defaults(
    const ReasoningOptions& reasoning) {
#if defined(ENGINE_ENABLE_HIP)
  const std::lock_guard<std::mutex> lock(impl_->state_mutex);
  if (impl_->state == nullptr) {
    return false;
  }
  auto updated = std::make_shared<Impl::State>(*impl_->state);
  updated->reasoning_defaults = reasoning;
  impl_->state = std::move(updated);
  return true;
#else
  (void)reasoning;
  return false;
#endif
}

InferenceBackend::Result InferenceBackend::complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool cache_prompt, bool cache_capture) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  if (state->scheduler == nullptr) {
    throw std::invalid_argument(
        "this model serves rerank requests only (no text generation)");
  }
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  return impl_->GenerateScheduled(
      state, std::move(prompt_tokens), request_start, max_tokens,
      sampling_config, is_cancelled, on_token, std::string(client_id), {},
      cache_prompt, cache_capture, 0, stop_sequences);
#else
  (void)cache_prompt;
  (void)cache_capture;
  (void)client_id;
  (void)stop_sequences;
  (void)prompt;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const ChatRequest& request, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, const TokenCallback& on_token) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return {};
  }
  if (state->scheduler == nullptr) {
    throw std::invalid_argument(
        "this model serves rerank requests only (no text generation)");
  }
  auto effective_sampling = sampling_config;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return {};
  }
  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  if (request.reasoning.budget_tokens &&
      initial == TextGenerationBackend::InitialOutputState::kReasoning)
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(
            *request.reasoning.budget_tokens, prompt->tokens);
  return impl_->GenerateScheduled(
      state, std::move(prompt->tokens), request_start, max_tokens,
      effective_sampling, is_cancelled, on_token, request.client_id,
      std::move(prompt->context), request.cache_prompt,
      request.cache_capture, prompt->cache_prefix_tokens,
      request.stop_sequences, initial);
#else
  (void)request;
  (void)max_tokens;
  (void)sampling_config;
  (void)is_cancelled;
  (void)on_token;
  return {};
#endif
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_complete(
    std::string_view prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled, bool stream_output, bool ignore_eos,
    std::string_view client_id, const std::vector<std::string>& stop_sequences,
    bool return_progress, bool cache_prompt, bool cache_capture) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr) {
    return TextGenerationBackend::start_complete(
        prompt, max_tokens, sampling_config, is_cancelled, stream_output,
        ignore_eos, client_id, stop_sequences, return_progress, cache_prompt,
        cache_capture);
  }
  auto prompt_tokens = state->scheduler->runner().Tokenize(prompt);
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt_tokens), max_tokens, sampling_config, is_cancelled,
      stream_output,
      TextRequestMetadata{
          .client_id = client_id.empty() ? "anonymous" : std::string(client_id),
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = {},
          .cache_prompt = cache_prompt,
          .cache_capture = cache_capture,
          .cache_prefix_tokens = 0,
          .stop_at_eos = !ignore_eos,
          .stop_sequences = stop_sequences,
          .return_progress = return_progress,
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request),
      TextGenerationBackend::InitialOutputState::kContent,
      state->scheduler->runner().ToolFormat());
#else
  return TextGenerationBackend::start_complete(
      prompt, max_tokens, sampling_config, is_cancelled, stream_output,
      ignore_eos, client_id, stop_sequences, return_progress, cache_prompt,
        cache_capture);
#endif
}

std::shared_ptr<InferenceBackend::GenerationRequest>
InferenceBackend::start_chat(const ChatRequest& request, std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling_config,
                             const CancellationCheck& is_cancelled,
                             bool stream_output) {
#if defined(ENGINE_ENABLE_HIP)
  const auto request_start = Clock::now();
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  auto effective_sampling = sampling_config;
  std::optional<sampling::JsonConstraint::ToolFormat> tool_format;
  auto constrained = ConstrainChatRequest(request, state->scheduler->runner(),
                                          &effective_sampling, &tool_format);
  const auto& effective_request = constrained ? *constrained : request;
  auto prompt = state->scheduler->runner().PreparePrompt(effective_request);
  if (!prompt.has_value() || prompt->tokens.empty()) {
    return TextGenerationBackend::start_chat(
        request, max_tokens, sampling_config, is_cancelled, stream_output);
  }

  const auto initial =
      state->scheduler->runner().InitialOutputState(effective_request);
  if (request.reasoning.budget_tokens &&
      initial == TextGenerationBackend::InitialOutputState::kReasoning)
    effective_sampling.reasoning_budget =
        state->scheduler->runner().BuildReasoningBudget(
            *request.reasoning.budget_tokens, prompt->tokens);
  const std::string client_id =
      request.client_id.empty() ? "anonymous" : request.client_id;
  auto scheduled_request = state->scheduler->Submit(
      std::move(prompt->tokens), max_tokens, effective_sampling, is_cancelled,
      stream_output,
      TextRequestMetadata{
          .client_id = client_id,
          .deadline = std::nullopt,
          .request_start = request_start,
          .prompt_context = std::move(prompt->context),
          .cache_prompt = request.cache_prompt,
          .cache_capture = request.cache_capture,
          .cache_prefix_tokens = prompt->cache_prefix_tokens,
          .stop_sequences = request.stop_sequences,
          .return_progress = request.return_progress,
      });
  return std::make_shared<Impl::ScheduledGenerationRequest>(
      state, std::move(scheduled_request), initial, tool_format);
#else
  return TextGenerationBackend::start_chat(request, max_tokens, sampling_config,
                                           is_cancelled, stream_output);
#endif
}

InferenceBackend::Result InferenceBackend::chat(
    const std::vector<tokenization::ChatMessage>& messages,
    std::size_t max_tokens, const sampling::SamplingConfig& sampling_config,
    const CancellationCheck& is_cancelled) {
  return chat(ChatRequest{messages}, max_tokens, sampling_config, is_cancelled);
}

std::size_t InferenceBackend::count_tokens(std::string_view text) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr) {
    return 0;
  }
  return state->scheduler->runner().Tokenize(text).size();
#else
  (void)text;
  return 0;
#endif
}
std::optional<std::vector<std::uint32_t>> InferenceBackend::tokenize(
    std::string_view text) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr) {
    return std::nullopt;
  }
  return state->scheduler->runner().Tokenize(text);
#else
  (void)text;
  return std::nullopt;
#endif
}

std::optional<std::size_t> InferenceBackend::count_chat_tokens(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr) {
    return std::nullopt;
  }
  // The same preparation as chat(): constrained tool or format requests add
  // prompt text before the template is rendered.
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().CountPromptTokens(effective_request);
#else
  (void)request;
  return std::nullopt;
#endif
}

std::optional<std::string> InferenceBackend::render_chat_prompt(
    const ChatRequest& request) const {
#if defined(ENGINE_ENABLE_HIP)
  const auto state = impl_->Snapshot();
  if (state == nullptr || state->scheduler == nullptr) {
    return std::nullopt;
  }
  // The same preparation as chat()/count_chat_tokens(): constrained tool or
  // format requests add prompt text before the template is rendered.
  auto sampling = sampling::SamplingConfig{};
  auto constrained =
      ConstrainChatRequest(request, state->scheduler->runner(), &sampling);
  const auto& effective_request = constrained ? *constrained : request;
  return state->scheduler->runner().RenderPrompt(effective_request);
#else
  (void)request;
  return std::nullopt;
#endif
}

// Rerank dispatch: BERT cross-encoder when a bert artifact is loaded,
// Qwen yes/no head for Qwen dense artifacts.
std::optional<RerankResult> InferenceBackend::Rerank(
    const std::string& query, const std::vector<std::string>& documents,
    std::string* error) {
#if defined(ENGINE_ENABLE_HIP)
  auto refuse = [&](const std::string& message) {
    if (error != nullptr) *error = message;
    return std::optional<RerankResult>{};
  };
  const auto current = impl_->Snapshot();
  if (current == nullptr) return refuse("no model is loaded");
  if (query.empty()) return refuse("rerank query must not be empty");
  if (documents.empty()) return refuse("rerank documents must not be empty");
  std::unique_lock<std::mutex> lock(impl_->encoder_mutex);
  // A dedicated reranker (bge-reranker) was installed at load with a null key.
  // Otherwise the Qwen yes/no head shares the loaded Qwen weights and is
  // (re)built whenever the model identity changes.
  if (impl_->reranker == nullptr || impl_->reranker_key != nullptr) {
    if (current->scheduler == nullptr) {
      impl_->reranker.reset();
      impl_->reranker_key = nullptr;
      return refuse("rerank is not supported by this model");
    }
    const auto qwen_weights = current->scheduler->runner().QwenSharedWeights();
    const auto* qwen_model =
        static_cast<const hip::QwenGpuModel*>(qwen_weights.get());
    if (qwen_model == nullptr) {
      impl_->reranker.reset();
      impl_->reranker_key = nullptr;
      return refuse(
          "rerank requires a Qwen dense or BERT reranker model; this backend "
          "serves a different model kind");
    }
    const void* key = static_cast<const void*>(qwen_model);
    if (impl_->reranker == nullptr || impl_->reranker_key != key) {
      std::string wrap_error;
      const auto bundle = current->scheduler->runner().QwenRerankBundle();
      const auto policy = *static_cast<const hip::QwenExecutionPolicy*>(bundle.second.get());
      auto runner = MakeQwenRerankRunner(
          std::shared_ptr<const hip::QwenGpuModel>(bundle.first, qwen_model),
          policy, &wrap_error);
      if (runner == nullptr) return refuse(wrap_error);
      impl_->reranker = std::move(runner);
      impl_->reranker_key = key;
    }
  }
  const auto runner = impl_->reranker;
  const std::shared_lock<std::shared_mutex> in_use(impl_->encoder_use);
  lock.unlock();
  return runner->RerankBatch(query, documents, error);
#else
  (void)query;
  (void)documents;
  if (error != nullptr) *error = "reranking requires the HIP backend";
  return std::nullopt;
#endif
}

// Embeddings for POST /v1/embeddings: the loaded model's EmbeddingRunner runs
// one prefill per text (no decode, no KV retention), fused across the texts
// when the encoder supports it. Qwen3-Embedding is built lazily on the shared
// Qwen weights.
std::optional<std::vector<EmbeddingResult>> InferenceBackend::EmbedBatch(
    const std::vector<std::string>& texts, std::string* error) {
#if defined(ENGINE_ENABLE_HIP)
  auto refuse = [&](const std::string& message) {
    if (error != nullptr) *error = message;
    return std::optional<std::vector<EmbeddingResult>>{};
  };
  const auto current = impl_->Snapshot();
  if (current == nullptr) return refuse("no model is loaded");
  if (texts.empty()) return refuse("embedding input must not be empty");
  std::unique_lock<std::mutex> lock(impl_->encoder_mutex);
  if (impl_->embedder == nullptr || impl_->embedder_key != nullptr) {
    if (current->scheduler == nullptr) {
      impl_->embedder.reset();
      impl_->embedder_key = nullptr;
      return refuse(
          "embeddings require a Qwen dense or BGE-M3 model; this backend serves "
          "a reranker-only model kind");
    }
    const auto qwen_weights = current->scheduler->runner().QwenSharedWeights();
    const auto* qwen_model =
        static_cast<const hip::QwenGpuModel*>(qwen_weights.get());
    if (qwen_model == nullptr) {
      impl_->embedder.reset();
      impl_->embedder_key = nullptr;
      return refuse(
          "embeddings require a Qwen dense model; this backend serves a "
          "different model kind");
    }
    const auto model = std::shared_ptr<const hip::QwenGpuModel>(
        qwen_weights, qwen_model);
    if (model == nullptr) return refuse("Qwen model is unavailable");
    const void* key = model.get();
    if (impl_->embedder == nullptr || impl_->embedder_key != key) {
      // Leg-1 window: the cached executor sizes its KV arena to this bound
      // once, so longer inputs are refused explicitly instead of
      // oversubscribing.
      constexpr std::uint32_t kEmbeddingMaxTokens = 4096;
      const std::uint32_t embed_context =
          std::min(current->max_context, kEmbeddingMaxTokens);
      // Weak: a stale runner must not keep a replaced model state alive.
      std::weak_ptr<const Impl::State> weak = current;
      TokenizeFn tokenize = [weak](const std::string& text) {
        const auto state = weak.lock();
        if (state == nullptr || state->scheduler == nullptr)
          throw std::runtime_error("the embedding model was replaced");
        const auto tokens = state->scheduler->runner().Tokenize(text);
        return std::vector<std::uint32_t>(tokens.begin(), tokens.end());
      };
      const auto bundle = current->scheduler->runner().QwenRerankBundle();
      const auto policy = *static_cast<const hip::QwenExecutionPolicy*>(bundle.second.get());
      impl_->embedder = MakeQwenEmbeddingRunner(
          model, policy, embed_context, current->model_id,
          std::move(tokenize));
      impl_->embedder_key = key;
    }
  }
  const auto runner = impl_->embedder;
  const std::shared_lock<std::shared_mutex> in_use(impl_->encoder_use);
  lock.unlock();
  return runner->EmbedBatch(texts, error);
#else
  (void)texts;
  if (error != nullptr) *error = "embeddings require the HIP backend";
  return std::nullopt;
#endif
}

}  // namespace mbufo::server
