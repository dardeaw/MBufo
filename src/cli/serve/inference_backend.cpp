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
#include "src/models/laguna/engine.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/deepseek41flash/continuation_adapter.hpp"
#include "src/models/deepseek41flash/engine.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen/engine_adapter.hpp"
#include "src/models/qwen38_flash_next/engine_adapter.hpp"
#include "src/models/gptoss/engine_adapter.hpp"
#include "src/models/gemma4/engine_adapter.hpp"
#include "src/models/deepseek_v4_flash/engine_adapter.hpp"
#include "src/core/engine/moe_contract.hpp"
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

// MoE engines must declare their geometry, expert formats and decode-kernel origin (core/engine/moe_contract.hpp). The registry enforces it
// for models it creates; serve loads engines directly, so the same check runs here on the loaded model, and the declaration is logged.
bool EnforceMoeContract(const char* engine, const core::engine::MoeGeometry& geometry,
                        const core::engine::MoeKernelInfo& kernels, std::string* error) {
  const auto report = core::engine::ValidateMoeContract(geometry, kernels);
  if (!report.ok()) {
    SetError(error, std::string(engine) + " violates the MoE contract: " + report.problems.front());
    return false;
  }
  if (geometry.moe_layers != 0) {
    std::cerr << "[moe-contract] " << engine << ": " << geometry.moe_layers << " MoE layers, " << geometry.experts << " experts top-"
              << geometry.top_k << ", kernels " << core::engine::MoeKernelOriginName(kernels.origin) << ", routed bytes/token "
              << static_cast<double>(core::engine::ExpectedRoutedBytesPerToken(geometry)) / 1e9 << " GB\n";
  }
  return true;
}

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
  TextDiskCacheConfig resolved_disk_cache_config = disk_cache_config;
  const std::string target_dev =
      device_target.empty() ? std::string("gpu") : device_target;
  {
    const std::lock_guard<std::mutex> lock(impl_->state_mutex);
    impl_->device_target = target_dev;
  }
  std::string load_error;
  auto reader_owner = core::GgufReader::OpenFile(model_path, &load_error);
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
  if (target_dev == "npu" && architecture != "embedding_gemma2" &&
      architecture != "bert" && architecture != "qwen3") {
    SetError(error,
             "NPU device is only supported for bge-m3, bge-reranker-v2-m3, "
             "embeddinggemma-2, Qwen3-Embedding and Qwen3-Reranker GGUFs "
             "(got architecture '" +
                 std::string(architecture) + "')");
    return false;
  }
  if (enable_yarn && architecture != "qwen4exp") {
    SetError(error, "--enable-yarn applies only to Qwen3.8-Flash-Next");
    return false;
  }
  // Read once, reused below to derive YaRN from --context for qwen4exp.
  const std::uint32_t qwen4exp_native_context =
      architecture == "qwen4exp"
          ? reader->GetMetadataUint32("qwen4exp.context_length").value_or(0)
          : 0;
  if (max_context == 0) {
    const std::uint64_t native =
        architecture == "qwen4exp"
            ? qwen4exp_native_context
            : reader
                  ->GetMetadataUint64(std::string(architecture) +
                                      ".context_length")
                  .value_or(0);
    if (native < 2 || native > std::numeric_limits<std::uint32_t>::max()) {
      SetError(error,
               "GGUF has no valid native context length; specify --context");
      return false;
    }
    max_context = static_cast<std::uint32_t>(native);
  }
  // Static YaRN changes every request, so a context above Flash-Next's
  // native one needs --enable-yarn. Checked before any weights load.
  std::optional<models::qwen38_flash_next::RopeScaling> rope_scaling;
  if (architecture == "qwen4exp" &&
      !models::qwen38_flash_next::ResolveRopeScaling(
          max_context, qwen4exp_native_context, enable_yarn, &rope_scaling,
          error)) {
    return false;
  }

  if (reader->GetMetadataString("general.architecture") == "deepseek4") {
    if (!vision_model_path.empty()) {
      SetError(error, "DeepSeek does not support --mmproj");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDSpark) {
      SetError(error,
               "DeepSeek HTTP models support only DSpark speculative decoding");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        speculative_config.draft_model_path.empty()) {
      SetError(error, "DeepSeek DSpark HTTP decoding requires --dspark-model");
      return false;
    }
    if (!models::deepseek_v4_flash::ValidateGgufTemplate(*reader,
                                                         &load_error)) {
      SetError(error, "Unsupported DeepSeek chat template: " + load_error);
      return false;
    }
    auto model = models::deepseek_v4_flash::Model::Load(
        model_path,
        models::deepseek_v4_flash::ModelOptions{
            .max_context = max_context,
            .dspark_model_path =
                speculative_config.backend == TextSpeculativeBackend::kDSpark
                    ? speculative_config.draft_model_path
                    : std::string{},
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create DeepSeek model: " + load_error);
      return false;
    }
    if (!EnforceMoeContract("deepseek_v4_flash", models::deepseek_v4_flash::DescribeMoeGeometry(*reader), models::deepseek_v4_flash::DescribeMoeKernels(), error)) return false;
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "DeepSeek", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "DSpark", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  if (reader->GetMetadataString("general.architecture") == "deepseek41") {
    if (!vision_model_path.empty()) {
      SetError(error, "DeepSeek V4.1 does not support --mmproj yet");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDSpark) {
      SetError(error,
               "DeepSeek V4.1 HTTP models support only DSpark speculative "
               "decoding");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        speculative_config.draft_model_path.empty()) {
      SetError(error, "DeepSeek V4.1 DSpark HTTP decoding requires --dspark-model");
      return false;
    }
    if (!models::deepseek41flash::ValidateGgufTemplate(*reader,
                                                       &load_error)) {
      SetError(error, "Unsupported DeepSeek V4.1 chat template: " + load_error);
      return false;
    }
    auto model = models::deepseek41flash::Model::Load(
        model_path,
        models::deepseek41flash::ModelOptions{
            .max_context = max_context,
            .dspark_model_path =
                speculative_config.backend == TextSpeculativeBackend::kDSpark
                    ? speculative_config.draft_model_path
                    : std::string{},
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create DeepSeek V4.1 model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "DeepSeek41", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        speculative_config.backend == TextSpeculativeBackend::kDSpark &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "DSpark", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  if (reader->GetMetadataString("general.architecture") == "qwen4exp") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kMtp &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error,
               "Qwen3.8-Flash-Next HTTP models support only MTP or DFlash2 "
               "speculative decoding");
      return false;
    }
    if ((speculative_config.backend == TextSpeculativeBackend::kMtp ||
         speculative_config.backend == TextSpeculativeBackend::kDFlash) &&
        speculative_config.draft_model_path.empty()) {
      SetError(error,
               "Qwen3.8-Flash-Next speculative decoding requires a draft model");
      return false;
    }
    if ((speculative_config.backend == TextSpeculativeBackend::kMtp ||
         speculative_config.backend == TextSpeculativeBackend::kDFlash) &&
        (speculative_config.max_draft_tokens == 0 ||
         speculative_config.min_draft_tokens != 1)) {
      SetError(error,
               "Flash-Next speculative decoding requires a positive draft "
               "limit and --min-draft-tokens 1");
      return false;
    }
    // The compiled Qwen3.8 chat template renders through the artifact's
    // own tokenizer (the same vocabulary and pre-tokenizer as Qwen3.8).
    if (!tokenization::QwenChatTemplate::ValidateGgufTemplate(*reader,
                                                              &load_error)) {
      SetError(error,
               "Unsupported Qwen3.8-Flash-Next chat template: " + load_error);
      return false;
    }
    // The model owns prefill geometry for both bulk and scheduled requests.
    auto model = models::qwen38_flash_next::Model::Load(
        model_path,
        models::qwen38_flash_next::ModelOptions{
            .max_context = max_context,
            .mtp_model_path =
                speculative_config.backend == TextSpeculativeBackend::kMtp
                    ? speculative_config.draft_model_path
                    : std::string{},
            .dflash_model_path =
                speculative_config.backend == TextSpeculativeBackend::kDFlash
                    ? speculative_config.draft_model_path
                    : std::string{},
            .max_draft_tokens = speculative_config.max_draft_tokens,
            .vision_model_path = vision_model_path,
            .decode_concurrency = static_cast<std::uint32_t>(
                std::clamp<std::size_t>(session_count, 1, 8)),
            .kv_cache_quant = kv_cache_quant,
            .rope_scaling = rope_scaling,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error,
               "Failed to create Qwen3.8-Flash-Next model: " + load_error);
      return false;
    }
    if (!EnforceMoeContract("qwen38_flash_next", models::qwen38_flash_next::DescribeMoeGeometry(*model), models::qwen38_flash_next::DescribeMoeKernels(), error)) return false;
    if (rope_scaling) {
      Logger::Info(
          "loader",
          "event=yarn factor=" + std::to_string(rope_scaling->factor) +
              " original_context=" + std::to_string(qwen4exp_native_context) +
              " context=" + std::to_string(max_context));
    }
    // RAM checkpoints cannot outlive this loaded model. Their process-local
    // identity is sufficient; hashing every shard here adds a complete model
    // read on each fresh container start even when disk caching is disabled.
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
        !FingerprintArtifact(
            "Qwen3.8-Flash-Next", *reader,
            &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) &&
        speculative_config.backend == TextSpeculativeBackend::kMtp &&
        resolved_disk_cache_config.draft_model_artifact_fingerprint.empty() &&
        !FingerprintArtifactFile(
            "Qwen3.8-Flash-Next MTP", speculative_config.draft_model_path,
            &resolved_disk_cache_config.draft_model_artifact_fingerprint,
            error)) {
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  if (reader->GetMetadataString("general.architecture") == "gemma4") {

    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kMtp) {
      SetError(error,
               "Gemma4 HTTP models support only MTP speculative decoding "
               "(--speculative mtp --mtp-model)");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
        speculative_config.draft_model_path.empty()) {
      SetError(error, "Gemma4 MTP HTTP decoding requires --mtp-model");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
        (speculative_config.max_draft_tokens == 0 ||
         speculative_config.max_draft_tokens > 16)) {
      SetError(error,
               "Gemma4 MTP requires a draft limit in [1, 16] "
               "(--draft-tokens)");
      return false;
    }
    auto model = models::gemma4::Model::Load(
        model_path,
        models::gemma4::ModelOptions{
            .max_context = max_context,
            .decode_concurrency = static_cast<std::uint32_t>(
                std::clamp<std::size_t>(session_count, 1, 8)),
            .kv_cache_quant = kv_cache_quant,
            .vision_model_path = vision_model_path,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Gemma4 model: " + load_error);
      return false;
    }
    if (!EnforceMoeContract("gemma4", models::gemma4::DescribeMoeGeometry(*model), models::gemma4::DescribeMoeKernels(), error)) return false;
    // Gemma4 sessions reprocess the prompt from position 0 and expose no
    // continuation snapshots, so there is no persistent disk-cache identity.
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error,
               "Gemma4 HTTP models do not support the persistent disk cache");
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
#ifdef MBUFO_ENABLE_NPU
  if (target_dev == "npu" && architecture == "qwen3") {
    if (!vision_model_path.empty()) {
      SetError(error, "Qwen3 NPU encoders do not support --mmproj");
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) ||
        speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error,
               "Qwen3 NPU encoders: no disk cache or speculative decoding");
      return false;
    }
    if (!npu_quant.empty() && npu_quant != "q8") {
      SetError(error,
               "Qwen3 NPU encoders run Q8 (bfp16ebs8) only; got "
               "npu_quant='" +
                   npu_quant + "'");
      return false;
    }
    std::string ident(reader->GetMetadataString("general.name").value_or(""));
    ident += ' ';
    ident += reader->GetMetadataString("general.basename").value_or("");
    for (auto& ch : ident) {
      ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    }
    // pooling_type: 3 = Qwen3-Embedding (last-token), 4 = Qwen3-Reranker
    // (last-token + yes/no head). Presence alone misroutes rerankers to the
    // embedder, so key on the value; fall back to the name check when the
    // metadata is absent.
    const auto pooling_type = reader->GetMetadataUint32("qwen3.pooling_type");
    const bool qwen_is_rerank =
        (pooling_type.has_value() && pooling_type.value() == 4) ||
        (!pooling_type.has_value() &&
         ident.find("rerank") != std::string::npos);
    const bool qwen_is_embed = pooling_type.has_value() && !qwen_is_rerank;
    if (!qwen_is_embed && !qwen_is_rerank) {
      SetError(error,
               "NPU qwen3 supports only Qwen3-Embedding (pooling_type "
               "declared) and Qwen3-Reranker GGUFs");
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
          enc = NpuEnc::Load(model_path, qwen_role,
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
          if (*qwen_slot != nullptr)
            (*qwen_slot)->Release();
        },
        &npu_err);
    if (!q_ok) {
      SetError(error, "Qwen3 NPU load failed: " + npu_err);
      return false;
    }
    Logger::Info("loader", "event=npu_loaded model=" + qwen_id +
                               " runtime=NpuOpGraph quant=q8");
    const std::uint32_t qwen_cap = static_cast<std::uint32_t>(enc->MaxTokens());
    if (max_context == 0 || max_context > qwen_cap)
      max_context = qwen_cap;
    {
      auto new_state = std::make_shared<Impl::State>();
      new_state->model_id = qwen_id;
      new_state->max_context = max_context;
      new_state->model_path = model_path;
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    {
      const std::lock_guard<std::mutex> lock(impl_->encoder_mutex);
      impl_->embedder.reset();
      impl_->reranker.reset();
      impl_->embedder_key = nullptr;
      impl_->reranker_key = nullptr;
      if (qwen_is_embed)
        impl_->embedder = MakeNpuQwenEmbeddingRunner(std::move(enc));
      else
        impl_->reranker = MakeNpuQwenRerankRunner(std::move(enc));
    }
    return true;
  }
#endif
  if (architecture == "embedding_gemma2") {
    if (!vision_model_path.empty()) {
      SetError(error, "EmbeddingGemma 2 does not support --mmproj");
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config) ||
        speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error,
               "EmbeddingGemma 2 is an embedding encoder: no disk cache or "
               "speculative decoding");
      return false;
    }
    std::string eg_error;
    auto eg_model =
        models::embeddinggemma2::EngineModel::Create(model_path, &eg_error);
    if (eg_model == nullptr) {
      SetError(error, "Failed to create EmbeddingGemma 2 model: " + eg_error);
      return false;
    }
    // NPU path: upload weights & kernels when target_dev == "npu".
    if (target_dev == "npu") {
#ifdef MBUFO_ENABLE_NPU
      if (!npu_quant.empty()) {
#if defined(_WIN32)
        // No unsetenv on MSVC; an empty value reads back as "not q8/q4"
        // like an absent one (see MBUFO_NPU_QUANT readers).
        (void)_putenv_s("MBUFO_NPU_QUANT",
                        npu_quant == "bf16" ? "" : npu_quant.c_str());
#else
        if (npu_quant == "bf16") {
          ::unsetenv("MBUFO_NPU_QUANT");
        } else {
          ::setenv("MBUFO_NPU_QUANT", npu_quant.c_str(), 1);
        }
#endif
      }
      std::string npu_err;
      const bool eg_ok = LoadNpuServable(
          "embeddinggemma-2",
          [&](std::string* e) {
            if (!eg_model->LoadNpuWeights(e))
              return false;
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
        SetError(error, "EmbeddingGemma 2 NPU weight load failed: " + npu_err);
        return false;
      }
      Logger::Info("loader", "event=npu_loaded model=embeddinggemma-2 quant=" +
                                 std::string(npu_quant == "q4" ? "q4" : "q8"));
#else
      SetError(error,
               "NPU backend is disabled in this build (rebuild with "
               "-DMBUFO_ENABLE_NPU=ON)");
      return false;
#endif
    } else {
      eg_model->SetNpuLaneConfig(NpuLaneConfigForDevice("gpu"));
    }
    if (max_context == 0 || max_context > models::embeddinggemma2::kMaxTokens) {
      max_context = models::embeddinggemma2::kMaxTokens;
    }
    {
      auto new_state = std::make_shared<Impl::State>();
      new_state->model_id = "embeddinggemma-2";
      new_state->max_context = max_context;
      new_state->model_path = model_path;
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    {
      const std::lock_guard<std::mutex> lock(impl_->encoder_mutex);
      impl_->embedder = MakeEmbeddingGemma2Runner(std::move(eg_model));
      impl_->embedder_key = nullptr;
      impl_->reranker.reset();
      impl_->reranker_key = nullptr;
    }
    return true;
  }
  if (architecture == "bert") {
    if (!vision_model_path.empty()) {
      SetError(error, "BERT reranker models do not support --mmproj");
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error,
               "BERT reranker models do not support the persistent disk "
               "cache");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error,
               "BERT reranker models do not support speculative decoding");
      return false;
    }
    if (reader->GetMetadataUint32("bert.pooling_type").has_value()) {
      // BERT embedding encoder (e.g. bge-m3): serves /v1/embeddings.
      std::string bge_error;
      auto bge_model =
          models::bge_m3::EngineModel::Create(model_path, &bge_error);
      if (bge_model == nullptr) {
        SetError(error, "Failed to create BERT embedding model: " + bge_error);
        return false;
      }
      if (target_dev == "npu") {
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
          SetError(error, "bge-m3 NPU weight load failed: " + npu_err);
          return false;
        }
        Logger::Info(
            "loader",
            "event=npu_loaded model=bge-m3 runtime=NpuOpGraph quant=q8");
#else
        SetError(error,
                 "NPU backend is disabled in this build (rebuild with "
                 "-DMBUFO_ENABLE_NPU=ON)");
        return false;
#endif
      }
      // NPU scheduler/lane attach to the EngineSession (see Embed() below);
      // SetNpuLaneConfig lives on EngineSession, not EngineModel.
      const std::uint32_t native_context =
          bge_model->Config().max_position_embeddings;
      if (max_context == 0 || max_context > native_context) {
        max_context = native_context;
      }
      if (max_context < 2) {
        SetError(error, "HTTP context exceeds the BERT embedding context");
        return false;
      }
      {
        auto new_state = std::make_shared<Impl::State>();
        new_state->model_id = bge_model->Config().model_name;
        new_state->max_context = max_context;
        new_state->model_path = model_path;
        const std::lock_guard<std::mutex> lock(impl_->state_mutex);
        impl_->state = std::move(new_state);
      }
      {
        std::function<void(models::bge_m3::EngineSession&)> configure;
#ifdef MBUFO_ENABLE_NPU
        if (target_dev == "npu") {
          configure = [](models::bge_m3::EngineSession& session) {
            session.SetNpuScheduler(&GlobalNpuScheduler());
            session.SetNpuLaneConfig(NpuLaneConfigForDevice("npu"));
          };
        }
#endif
        const std::lock_guard<std::mutex> lock(impl_->encoder_mutex);
        impl_->embedder = MakeBgeM3EmbeddingRunner(
            std::move(bge_model), /*on_npu=*/target_dev == "npu",
            std::move(configure));
        impl_->embedder_key = nullptr;
        impl_->reranker.reset();
        impl_->reranker_key = nullptr;
      }
      return true;
    }
    // Rerank-only encoder model: no text runner, no scheduler, no disk
    // cache. chat/complete refuse explicitly; Rerank + /v1/reranking serve
    // it. served_model_names/build_info are set by the caller as usual.
    std::string rerank_error;
    auto rerank_model =
        models::bge_reranker::EngineModel::Create(model_path, &rerank_error);
    if (rerank_model == nullptr) {
      SetError(error,
               "Failed to create BERT reranker model: " + rerank_error);
      return false;
    }
    if (target_dev == "npu") {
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
        SetError(error, "bge-reranker NPU weight load failed: " + npu_err);
        return false;
      }
      Logger::Info(
          "loader",
          "event=npu_loaded model=bge-reranker runtime=NpuOpGraph quant=q8");
#else
      SetError(error,
               "NPU backend is disabled in this build (rebuild with "
               "-DMBUFO_ENABLE_NPU=ON)");
      return false;
#endif
    }
    // NPU scheduler attaches when the rerank session is created (see below);
    // SetNpuLaneConfig lives on EngineSession, not EngineModel.
    const std::uint32_t native_context =
        rerank_model->Config().max_position_embeddings;
    if (max_context == 0) {
      max_context = native_context;
    }
    if (max_context < 2 || max_context > native_context) {
      SetError(error, "HTTP context exceeds the BERT reranker context");
      return false;
    }
    {
      auto new_state = std::make_shared<Impl::State>();
      new_state->model_id = rerank_model->Config().model_name;
      new_state->max_context = max_context;
      new_state->model_path = model_path;
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    {
      std::function<void(models::bge_reranker::EngineSession&)> configure;
#ifdef MBUFO_ENABLE_NPU
      if (target_dev == "npu") {
        configure = [](models::bge_reranker::EngineSession& session) {
          session.SetNpuScheduler(&GlobalNpuScheduler());
          session.SetNpuLaneConfig(NpuLaneConfigForDevice("npu"));
        };
      }
#endif
      const std::lock_guard<std::mutex> lock(impl_->encoder_mutex);
      impl_->reranker = MakeBgeRerankRunner(std::move(rerank_model),
                                            std::move(configure));
      impl_->reranker_key = nullptr;
      impl_->embedder.reset();
      impl_->embedder_key = nullptr;
    }
    return true;
  }

  if (reader->GetMetadataString("general.architecture") == "nemochonk") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kMtp) {
      SetError(error, "NemoChonk HTTP models support only MTP speculative decoding (--speculative mtp --draft-model <sidecar.gguf>)");
      return false;
    }
    if (speculative_config.backend == TextSpeculativeBackend::kMtp &&
        speculative_config.draft_model_path.empty()) {
      SetError(error, "NemoChonk MTP needs the sidecar GGUF as --draft-model");
      return false;
    }
    if (session_count == 0) {
      SetError(error, "HTTP session count must be at least one");
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error, "NemoChonk HTTP models do not support the persistent disk cache");
      return false;
    }
    if (load_cancelled()) {
      SetError(error, "load cancelled");
      return false;
    }
    try {
      auto runner = MakeNemoChonkRunner(
          model_path, max_context, error,
          speculative_config.backend == TextSpeculativeBackend::kMtp
              ? speculative_config.draft_model_path
              : std::string{},
          speculative_config.max_draft_tokens,
          speculative_config.min_draft_tokens, vision_model_path);
      if (runner == nullptr)
        return false;
      auto new_state = std::make_shared<Impl::State>();
      new_state->sampling_defaults.model =
          sampling::TextModelPreset::kMistralNano;
      new_state->sampling_defaults.supplied = {};
      new_state->supports_images = !vision_model_path.empty();
      new_state->model_id = runner->Descriptor().model_id;
      new_state->max_context = runner->Descriptor().max_context;
      auto runner_pool = std::make_shared<TextRunnerPool>(std::move(runner), session_count, std::nullopt, ram_cache_config);
      new_state->scheduler = std::make_shared<TextGenerationScheduler>(std::move(runner_pool), prefill_policy, scheduler_policy);
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
      return true;
    } catch (const std::exception& exception) {
      SetError(error, exception.what());
      return false;
    }
  }

  if (reader->GetMetadataString("general.architecture") == "muse-glimmer") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error,
               "Glimmer HTTP models support only DFlash speculative decoding "
               "(--speculative dflash2 --dflash-model PATH) or --speculative off");
      return false;
    }
    if (load_cancelled()) {
      SetError(error, "load cancelled");
      return false;
    }
    auto model = models::glimmer::Model::Load(
        model_path,
        models::glimmer::ModelOptions{
            .max_context = max_context,
            .kv_cache_quant = kv_cache_quant,
            .load_cancel = load_cancel,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Glimmer model: " + load_error);
      return false;
    }
    // Glimmer sessions expose no continuation snapshots, so there is no
    // persistent disk-cache identity; the RAM pool owns every session.
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error,
               "Glimmer HTTP models do not support the persistent disk cache");
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config,
                vision_model_path);
  }

  if (reader->GetMetadataString("general.architecture") == "laguna") {
    if (!vision_model_path.empty()) {
      SetError(error, "Laguna HTTP models do not support --mmproj");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error, "Laguna HTTP models do not support speculative decoding yet (pass --speculative off)");
      return false;
    }
    if (load_cancelled()) {
      SetError(error, "load cancelled");
      return false;
    }
    auto model = models::laguna::Model::Load(
        model_path,
        models::laguna::ModelOptions{
            .max_context = max_context,
            .kv_cache_quant = kv_cache_quant,
            .load_cancel = load_cancel,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Laguna model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error, "Laguna HTTP models do not support the persistent disk cache");
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }


  if (reader->GetMetadataString("general.architecture") == "inkling2") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled &&
        speculative_config.backend != TextSpeculativeBackend::kDSpark &&
        speculative_config.backend != TextSpeculativeBackend::kMtp &&
        speculative_config.backend != TextSpeculativeBackend::kDFlash) {
      SetError(error,
               "Inkling HTTP models support DSpark or DFlash2 speculative "
               "decoding (--speculative dspark|dflash2 --dspark-model PATH) "
               "or --speculative off");
      return false;
    }
    const bool want_dspark =
        speculative_config.backend == TextSpeculativeBackend::kDSpark ||
        speculative_config.backend == TextSpeculativeBackend::kMtp ||
        speculative_config.backend == TextSpeculativeBackend::kDFlash;
    if (want_dspark && speculative_config.draft_model_path.empty()) {
      SetError(error, "Inkling speculative decoding requires --dspark-model (or --mtp-model/--dflash-model)");
      return false;
    }
    auto model = models::inkling::Model::Load(
        model_path,
        models::inkling::ModelOptions{
            .max_context = max_context,
            .kv_cache_quant = kv_cache_quant,
            .kv_cache_quant_supplied = kv_cache_quant_supplied,
            .vision_model_path = vision_model_path,
            .dspark_model_path =
                want_dspark ? speculative_config.draft_model_path
                            : std::string{},
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Inkling model: " + load_error);
      return false;
    }
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error, "Inkling HTTP models do not support the persistent disk cache");
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }

  if (reader->GetMetadataString("general.architecture") == "llama") {
    if (!vision_model_path.empty()) {
      SetError(error, "Llama HTTP models do not support --mmproj");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error,
               "Llama HTTP models do not support speculative decoding "
               "(pass --speculative off)");
      return false;
    }
    auto model = models::llama::Model::Load(
        model_path,
        models::llama::ModelOptions{
            .max_context = max_context,
            .kv_cache_quant = kv_cache_quant,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create Llama model: " + load_error);
      return false;
    }
    std::cerr << "[llama] kv_cache_quant=" << kv_cache_quant << '\n';
    // Llama sessions expose no continuation snapshots, so there is no
    // persistent disk-cache identity; the RAM pool owns every session.
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error,
               "Llama HTTP models do not support the persistent disk cache");
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }

  if (reader->GetMetadataString("general.architecture") == "lfm3") {
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error,
               "LFM3 HTTP models do not support speculative decoding "
               "(pass --speculative off)");
      return false;
    }
    if (kv_cache_quant != "f16") {
      SetError(error, "LFM3 HTTP models only support --kv-cache-quant f16");
      return false;
    }
    auto model = models::lfm3::Model::Load(
        model_path,
        models::lfm3::ModelOptions{
            .max_context = max_context,
            .kv_cache_quant = kv_cache_quant,
            .vision_model_path = vision_model_path,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create LFM3 model: " + load_error);
      return false;
    }
    std::cerr << "[lfm3] kv_cache_quant=" << kv_cache_quant
              << " vision=" << (!vision_model_path.empty() ? "on" : "off")
              << '\n';
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error,
               "LFM3 HTTP models do not support the persistent disk cache");
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }

  if (reader->GetMetadataString("general.architecture") == "gpt-oss") {
    if (!vision_model_path.empty()) {
      SetError(error, "GPT-OSS HTTP models do not support --mmproj");
      return false;
    }
    if (speculative_config.backend != TextSpeculativeBackend::kDisabled) {
      SetError(error,
               "GPT-OSS HTTP models do not support speculative decoding "
               "(MTP and draft backends have no serve path; pass "
               "--speculative off)");
      return false;
    }
    auto model = models::gptoss::Model::Load(
        model_path,
        models::gptoss::ModelOptions{
            .max_context = max_context,
            .kv_cache_quant = kv_cache_quant,
        },
        &load_error);
    if (model == nullptr) {
      SetError(error, "Failed to create GPT-OSS model: " + load_error);
      return false;
    }
    if (!EnforceMoeContract("gptoss", models::gptoss::DescribeMoeGeometry(*model), models::gptoss::DescribeMoeKernels(), error)) return false;
    std::cerr << "[gpt-oss] kv_cache_quant=" << kv_cache_quant << '\n';
    // GPT-OSS sessions expose no continuation snapshots, so there is no
    // persistent disk-cache identity; the RAM pool owns every session.
    if (DiskCacheEnabled(resolved_disk_cache_config)) {
      SetError(error,
               "GPT-OSS HTTP models do not support the persistent disk cache");
      return false;
    }
    return load(std::move(model), error, max_context, session_count,
                prefill_policy, scheduler_policy, speculative_config,
                std::move(resolved_disk_cache_config), ram_cache_config);
  }
  std::shared_ptr<models::qwen::vision::Encoder> vision;
  try {
    const auto qwen_embed_len =
        reader->GetMetadataUint64("qwen35.embedding_length")
            .value_or(reader->GetMetadataUint64("qwen35moe.embedding_length")
                          .value_or(0));
    if (qwen_embed_len == 5120 || qwen_embed_len == 2048 ||
        qwen_embed_len == 2560) {
      vision = models::qwen::vision::Encoder::Open(
          model_path, vision_model_path,
          static_cast<std::uint32_t>(qwen_embed_len));
    } else if (!vision_model_path.empty()) {
      throw std::invalid_argument(
          "image input supports Qwen3.8-27B, Flash-Next, and Qwen3.5/Ornith 35B-A3B");
    }
  } catch (const std::exception& e) {
    SetError(error, e.what());
    return false;
  }
  Logger::Info("loader", "event=load_phase phase=target_weights " +
                             Logger::MemoryStatus());
  auto model =
      hip::QwenGpuModel::CreateFromGguf(reader, &load_error, std::move(vision));
  if (model == nullptr) {
    SetError(error, "Failed to create GPU model: " + load_error);
    return false;
  }
  if (DiskCacheEnabled(resolved_disk_cache_config) &&
      resolved_disk_cache_config.model_artifact_fingerprint.empty() &&
      !FingerprintArtifact(
          "Qwen", *reader,
          &resolved_disk_cache_config.model_artifact_fingerprint, error)) {
    return false;
  }
  return load(std::move(model), error, max_context, session_count,
              prefill_policy, scheduler_policy, speculative_config,
              std::move(resolved_disk_cache_config), ram_cache_config,
              kv_cache_quant, kv_cache_quant_supplied);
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
  if (!EnforceMoeContract("qwen", models::qwen::DescribeQwenMoeGeometry(*model), models::qwen::DescribeQwenMoeKernels(), error)) return false;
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
  std::string qwen_kv_quant = "f16";
  const char* qwen_kv_source = "default";
  if (kv_cache_quant_supplied) {
    qwen_kv_quant = kv_cache_quant;
    qwen_kv_source = "flag";
  } else if (const char* kv_quant = std::getenv("QWEN_KV_QUANT")) {
    qwen_kv_quant = kv_quant;
    qwen_kv_source = "env";
  }
  if (qwen_kv_quant != "f16" && qwen_kv_quant != "q8") {
    SetError(error, "kv_cache_quant must be f16 or q8 (flag or QWEN_KV_QUANT)");
    return false;
  }
  if (qwen_kv_quant == "q8" && model->GetConfig().head_dim != 256) {
    qwen_kv_quant = "f16";
    qwen_kv_source = "auto-f16(head_dim!=256)";
  }
  qwen_policy.blocked_q8_attention = (qwen_kv_quant == "q8");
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
    new_state->model_id = runner->Descriptor().model_id;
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
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    TextRunnerRamCacheOptions ram_cache_config) {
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
        disk_cache_config.draft_model_artifact_fingerprint);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return false;
  }
}

bool InferenceBackend::load(
    std::shared_ptr<models::deepseek41flash::Model> model, std::string* error,
    std::uint32_t max_context, std::size_t session_count,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy,
    TextSpeculativeConfig speculative_config,
    TextDiskCacheConfig disk_cache_config,
    TextRunnerRamCacheOptions ram_cache_config) {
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
        session_count);
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    std::optional<TextRunnerDiskCacheOptions> runner_disk_cache;
    if (DiskCacheEnabled(disk_cache_config)) {
      runner_disk_cache = TextRunnerDiskCacheOptions{
          .directory = std::move(disk_cache_config.directory),
          .capacity_bytes = disk_cache_config.capacity_bytes,
          .staging_capacity_bytes = disk_cache_config.staging_capacity_bytes,
      };
    }
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::move(runner_disk_cache),
        ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt, ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt, ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt, ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt, ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt, ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt, ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
    new_state->model_id = runner->Descriptor().model_id;
    new_state->max_context = max_context;
    auto runner_pool = std::make_shared<TextRunnerPool>(
        std::move(runner), session_count, std::nullopt, ram_cache_config);
    new_state->scheduler = std::make_shared<TextGenerationScheduler>(
        std::move(runner_pool), prefill_policy, scheduler_policy);
    {
      const std::lock_guard<std::mutex> lock(impl_->state_mutex);
      impl_->state = std::move(new_state);
    }
    return true;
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
