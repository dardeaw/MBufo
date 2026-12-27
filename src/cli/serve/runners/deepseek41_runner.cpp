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
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/hip/expert_stream/store.hpp"  // complete Store (see below)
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
#include "src/core/platform/os_info.hpp"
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
#include "src/models/deepseek41flash/continuation_adapter.hpp"
#include "src/models/deepseek41flash/dspark_sampler.hpp"
#include "src/models/deepseek41flash/engine.hpp"
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/laguna/engine.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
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
constexpr std::string_view kDeepSeek41StateAbi =
    "deepseek41flash-gfx1151-state-v1";

// The memory left to a streamed model's expert cache depends on the RAM cache,
// so its automatic budget is room for checkpoints of a whole context: one per
// session, or one in all with a disk cache, from which conversations evicted
// from RAM restore in milliseconds.
// The budget is at least this much in all. One checkpoint per session leaves
// a single session nothing to branch from: the conversation's frontier evicts
// the checkpoint a rewritten reply or a side request would restore, and the
// whole history prefills again. With a disk cache, serving also charges the
// disk checkpoints' token lists to the RAM cache's metadata, about a tenth of
// the budget, and they grow with the conversations on disk.
constexpr std::size_t kRamFloorBytes = std::size_t{1} << 30;
// Free memory the expert cache leaves once serving sizes it after the
// sessions: buffers the first prompt still allocates (~0.8 GiB measured at 1,
// 2 and 4 sessions upstream), transient prefill peaks (~0.3-0.6 GiB) and
// margin against swap.
constexpr std::size_t kExpertHeadroomBytes = std::size_t{2} << 30;
// Free memory a wide prefill keeps beside its rows and the expert store's
// floor: the routed kernels' per-pass temporaries, which double with the
// batch, and the dense kernels' scratch growing to the wide batch.
constexpr std::uint64_t kWidePrefillMarginBytes = std::uint64_t{512} << 20;
// Prompt-cache transfer streams besides each session's own: one capture or
// restore batch leases at most this many. The generic default of 64 holds
// about 0.4 GiB more GPU memory, which streamed builds lose from the expert
// cache.
constexpr std::size_t kBatchTransferStreams = 16;

// The RAM cache's host limit. The automatic budget, half the RAM still
// available, may use the fixed reserve; it shrinks as the backing commits,
// so the host keeps at least as much as the cache takes.
std::size_t DeepSeek41CacheCeilingBytes() {
  return std::max(HostSnapshotCeilingBytes(), HostSnapshotBudgetBytes());
}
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

std::vector<std::uint8_t> DeepSeek41CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view support_fingerprint,
    std::uint32_t max_context, std::uint32_t max_draft_tokens) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "DeepSeek disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=mbufo-text-continuation-v2\n"
           << "model_kind=deepseek41\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=joyai-byte-bpe-v1\n"
           << "chat_template=" << models::deepseek41flash::ChatTemplateId()
           << '\n'
           << "chat_template_reference_sha256="
           << models::deepseek41flash::EncoderReferenceSha256() << '\n'
           << "state_abi=" << kDeepSeek41StateAbi << '\n'
           << "payload_layout=ds41-rocm-v1-continuation\n"
           // Cached frontiers also depend on the compiled numerical routes.
           << "numerics=ds41-scalar-verifier-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "rope_window_policy=deepseek41-compiled-v1\n"
           << "adapters=none\n";
  identity << "support_id=" << core::kGgufIdentityScheme << ':'
           << support_fingerprint << '\n'
           << "max_draft_tokens=" << max_draft_tokens << '\n'
           << "draft_policy=dspark-cost-v5-window128\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

// Without file fingerprints the loaded model is the identity; it is valid only
// inside this process, so it can never match a durable cache.
std::vector<std::uint8_t> DeepSeek41ProcessIdentity(
    const void* model, std::uint32_t max_context, bool use_dspark,
    std::uint32_t max_draft_tokens) {
  std::ostringstream identity;
  identity << "schema=mbufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n'
           << "dspark=" << use_dspark << '\n'
           << "draft_max_tokens=" << max_draft_tokens << '\n';
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<TextRunnerToken> DeepSeek41RunnerTokens(
    std::span<const int> tokens) {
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

// The wide prefill rows of one long prompt. One session holds them at a
// time; they are released when its prompt ends, fails or its request ends,
// and at idle. A session whose acquire failed does not retry, and so does not
// release more of the expert cache, until its prompt ends.
class DeepSeek41WidePrefill {
public:
  explicit DeepSeek41WidePrefill(
      std::shared_ptr<models::deepseek41flash::Model> model)
      : model_(std::move(model)) {}

  // Makes room for the wide rows in the expert cache and maps them. Without
  // room or a mapping the prompt keeps the default batch.
  void Acquire(models::deepseek41flash::Session& session,
               std::size_t remaining) {
    const std::lock_guard lock(mutex_);
    auto* store = model_->ExpertStore();
    const std::uint64_t bytes = session.WideScratchBytes();
    if (owner_ || refused_ == &session || !bytes)
      return;
    const auto start = std::chrono::steady_clock::now();
    const std::uint64_t need =
        bytes + (store ? store->FloorBytes() : 0) + kWidePrefillMarginBytes;
    const std::uint64_t available = platform::AvailableMemoryBytes();
    const std::uint64_t released =
        store && available < need ? store->Release(need - available) : 0;
    const bool held = store && available < need;
    const auto mapping = std::chrono::steady_clock::now();
    const std::uint64_t after = platform::AvailableMemoryBytes();
    const bool mapped = after >= need && session.MapWideScratch();
    const auto end = std::chrono::steady_clock::now();
    const auto ms = [](auto from, auto to) {
      return std::to_string(
          std::chrono::duration<double, std::milli>(to - from).count());
    };
    if (!mapped && held)
      (void)store->Restore();
    owner_ = mapped ? &session : nullptr;
    refused_ = mapped ? nullptr : &session;
    store_held_ = mapped && held;
    Logger::Info(
        "prefill",
        std::string("event=wide_prefill_acquire mapped=") +
            (mapped ? "1" : "0") +
            " remaining_tokens=" + std::to_string(remaining) +
            " wide_bytes=" + std::to_string(bytes) +
            " released_bytes=" + std::to_string(released) +
            " release_ms=" + ms(start, mapping) + " map_ms=" + ms(mapping, end) +
            " available_before_bytes=" + std::to_string(available) +
            " available_after_release_bytes=" + std::to_string(after));
  }

  // Ends `session`'s prompt: releases the rows if it holds them.
  void End(const models::deepseek41flash::Session& session) noexcept {
    const std::lock_guard lock(mutex_);
    if (refused_ == &session)
      refused_ = nullptr;
    if (owner_ == &session)
      ReleaseLocked();
  }

  // Releases the rows whoever holds them.
  void Idle() noexcept {
    const std::lock_guard lock(mutex_);
    refused_ = nullptr;
    if (owner_)
      ReleaseLocked();
  }

private:
  // Unmaps the wide rows and lets the expert cache grow back.
  // Runs on request teardown, so it never throws.
  void ReleaseLocked() noexcept {
    const bool store_held = store_held_;
    owner_ = nullptr;
    store_held_ = false;
    try {
      const auto start = std::chrono::steady_clock::now();
      model_->ReleaseWideScratch();
      const auto unmapped = std::chrono::steady_clock::now();
      std::uint64_t raised = 0;
      if (auto* store = model_->ExpertStore(); store && store_held)
        raised = store->Restore();
      Logger::Info(
          "prefill",
          "event=wide_prefill_release unmap_ms=" +
              std::to_string(
                  std::chrono::duration<double, std::milli>(unmapped - start)
                      .count()) +
              " restored_bytes=" + std::to_string(raised));
    } catch (...) {
    }
  }

  std::shared_ptr<models::deepseek41flash::Model> model_;
  std::mutex mutex_;
  const models::deepseek41flash::Session* owner_{};
  const models::deepseek41flash::Session* refused_{};
  bool store_held_{false};
};

class DeepSeek41TextRunnerState final : public TextRunnerState {
public:
  // Component-cache path: the session lives in the adapter slot.
  DeepSeek41TextRunnerState(models::deepseek41flash::Session& session,
                            cache::Adapter& adapter, cache::Slot& slot,
                            std::shared_ptr<DeepSeek41WidePrefill> wide)
      : session_(&session),
        adapter_(&adapter),
        slot_(&slot),
        wide_(std::move(wide)) {}

  // Native snapshot path (legacy pool only).
  DeepSeek41TextRunnerState(
      const std::shared_ptr<models::deepseek41flash::Model>& model,
      std::uint32_t max_context, bool use_dspark) {
    std::string error;
    owned_session_ = model->CreateSession(
        use_dspark ? mbufo::core::SessionMode::kSpeculative
                   : mbufo::core::SessionMode::kAutoregressive,
        max_context, &error);
    if (owned_session_ == nullptr) {
      throw std::runtime_error("Failed to create DeepSeek session: " + error);
    }
    session_ = owned_session_.get();
  }

  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    session_->SetCancellationCheck(is_cancelled);
    if (wide_ && !is_cancelled)
      wide_->End(*session_);
  }

  void Invalidate() noexcept override {
    session_->SetCancellationCheck({});
    if (wide_)
      wide_->End(*session_);
    if (slot_ != nullptr) {
      (void)adapter_->Invalidate(*slot_);
    } else {
      session_->Invalidate();
    }
    position_ = 0;
  }

  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    const std::uint64_t bytes = session_->PayloadBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      return {};
    }
    return {
        .per_request_state_bytes = static_cast<std::size_t>(bytes),
        .temporary_scratch_bytes = std::nullopt,
    };
  }

  [[nodiscard]] models::deepseek41flash::Session& session() const {
    return *session_;
  }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<models::deepseek41flash::Session> owned_session_;
  models::deepseek41flash::Session* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::shared_ptr<DeepSeek41WidePrefill> wide_;
  std::size_t position_{0};
};

class DeepSeek41TextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  DeepSeek41TextRunnerSnapshot(
      std::shared_ptr<models::deepseek41flash::Model> model,
      std::unique_ptr<models::deepseek41flash::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    if (snapshot == nullptr ||
        snapshot->SizeBytes() > static_cast<std::uint64_t>(
                                    std::numeric_limits<std::size_t>::max())) {
      return 0;
    }
    return static_cast<std::size_t>(snapshot->SizeBytes());
  }

  std::shared_ptr<models::deepseek41flash::Model> model;
  std::unique_ptr<models::deepseek41flash::SessionSnapshot> snapshot;
  std::size_t position;
};

DeepSeek41TextRunnerState& RequireDeepSeek41State(TextRunnerState& state) {
  auto* deepseek = dynamic_cast<DeepSeek41TextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

const DeepSeek41TextRunnerState& RequireDeepSeek41State(
    const TextRunnerState& state) {
  const auto* deepseek = dynamic_cast<const DeepSeek41TextRunnerState*>(&state);
  if (deepseek == nullptr) {
    throw std::logic_error("text runner state is not DeepSeek");
  }
  return *deepseek;
}

class DeepSeek41TextRunner final : public HipTextModelRunner,
                                   public ISnapshotCapable {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return use_dspark_ ? &batched_decode_ : nullptr;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return mbufo::models::deepseek41flash::DecodeKernel();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kDeepSeek;
  }
  DeepSeek41TextRunner(
      std::shared_ptr<models::deepseek41flash::Model> model,
      std::uint32_t max_context, bool use_dspark,
      std::uint32_t max_draft_tokens, std::string artifact_fingerprint = {},
      std::string support_fingerprint = {}, std::size_t ram_share_bytes = 0,
      std::size_t sessions = 1,
      std::optional<core::engine::AttentionGeometry> attention_geometry =
          std::nullopt,
      std::optional<core::engine::MoeGeometry> moe_geometry = std::nullopt)
      : model_(std::move(model)),
        wide_(std::make_shared<DeepSeek41WidePrefill>(model_)),
        max_context_(max_context),
        use_dspark_(use_dspark),
        max_draft_tokens_(std::max(max_draft_tokens, 1u)),
        ram_share_bytes_(ram_share_bytes),
        sessions_(sessions),
        attention_geometry_(std::move(attention_geometry)),
        moe_geometry_(std::move(moe_geometry)) {
    if (!artifact_fingerprint.empty()) {
      if (use_dspark_ && !IsSha256Hex(support_fingerprint)) {
        throw std::invalid_argument(
            "DSpark disk cache requires a support SHA-256 fingerprint");
      }
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = DeepSeek41CompatibilityIdentity(
              artifact_fingerprint,
              use_dspark_ ? support_fingerprint : std::string{}, max_context_,
              max_draft_tokens_),
          .payload_version = 1u,
      };
      component_identity_ = persistence_->compatibility_identity;
    } else {
      component_identity_ = DeepSeek41ProcessIdentity(
          model_.get(), max_context_, use_dspark_, max_draft_tokens_);
    }
  }

  [[nodiscard]] bool UsesComponentCache() const override { return true; }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto adapter =
        std::make_unique<models::deepseek41flash::ContinuationAdapter>(
            model_, max_context_, component_identity_, use_dspark_);
    auto resources = CreateHipComponentCacheResources(std::move(adapter),
                                                      ledger);
    // One transfer batch leases at most kBatchTransferStreams streams
    // besides each session's own; the generic default holds more GPU memory
    // than a streamed build can spare from the expert cache.
    (void)kBatchTransferStreams;
    (void)sessions_;
    return resources;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& deepseek =
        dynamic_cast<models::deepseek41flash::ContinuationAdapter&>(adapter);
    return std::make_unique<DeepSeek41TextRunnerState>(
        deepseek.GetSession(slot), adapter, slot, wide_);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& deepseek = RequireDeepSeek41State(state);
    if (deepseek.session().Position() != static_cast<int>(position)) {
      throw std::logic_error("DeepSeek component state position differs");
    }
    deepseek.set_position(position);
  }

  [[nodiscard]] bool CanContinue(const TextRunnerState& state,
                                 std::size_t prompt_tokens) const override {
    return RequireDeepSeek41State(state).session().CanContinue(prompt_tokens);
  }

  void Idle() const override { wide_->Idle(); }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool dspark = use_dspark_;
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kDeepSeek41StateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = dspark,
                .batched_multi_token_decode = dspark,
                .batched_multi_token_decode_max_width = 16u,
                .prefix_reuse = true,
            },
        .persistence = persistence_,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    // Serving sizes a streamed expert cache after the sessions and the
    // prompt cache, whose automatic budget is the share per session.
    TextRunnerResourceClaim::ExpertCacheClaim experts{};
    if (auto* store = model_->ExpertStore()) {
      experts.store = store;
      experts.headroom_bytes = kExpertHeadroomBytes;
      experts.prompt_cache_share_per_session_bytes = ram_share_bytes_;
    }
    return {
        .resident_weights_bytes = std::nullopt,
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = DeepSeek41CacheCeilingBytes(),
        .requires_device_runtime_lock = true,
        .expert_cache = experts,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {
            .kind = TextExecutionPlanKind::kSerial,
            .physical_width = 1,
        },
    };
    for (std::size_t width = 2; width <= 16; ++width) {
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
        model_->VocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              model_->DecodeToken(static_cast<int>(id)),
              model_->IsStopToken(static_cast<int>(id))};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(model_->VocabSize());
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return DeepSeek41RunnerTokens(model_->Tokenize(text));
  }
  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    return DeepSeek41RunnerTokens(model_->Tokenize(text, true));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<models::deepseek41flash::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      models::deepseek41flash::ChatMessage converted{
          .role = std::string(ChatRoleName(message.role)),
          .content = message.content + message.framing_suffix,
          .reasoning_content = message.thought,
          .tool_calls = {},
          .tool_call_id = message.tool_call_id,
      };
      converted.tool_calls.reserve(message.tool_calls.size());
      for (const auto& call : message.tool_calls) {
        models::deepseek41flash::ChatMessage::ToolCall converted_call{
            .name = call.name,
            .arguments = {},
            .id = call.id,
        };
        converted_call.arguments.reserve(call.arguments.size());
        for (const auto& argument : call.arguments) {
          converted_call.arguments.push_back({
              .name = argument.name,
              .value = argument.value,
              .is_string = argument.is_string,
          });
        }
        converted.tool_calls.push_back(std::move(converted_call));
      }
      messages.push_back(std::move(converted));
    }

    std::vector<models::deepseek41flash::ChatTool> tools;
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      tools.reserve(request.tools.size());
      for (const auto& tool : request.tools) {
        tools.push_back({
            .name = tool.name,
            .description = tool.description,
            .parameters_json = tool.parameters_json,
            .definition_json =
                tool.definition_json.empty()
                    ? std::string{}
                    : json::parse(tool.definition_json)["function"].dump(),
        });
      }
    }
    auto options =
        models::deepseek41flash::ResolveDeepSeekChatOptions(request.reasoning);
    options.tools_present =
        !request.tools.empty() &&
        request.tool_choice != ChatRequest::ToolChoice::kNone;
    auto tokens =
        DeepSeek41RunnerTokens(model_->EncodeChat(messages, tools, options));
    if (tokens.empty()) {
      return std::nullopt;
    }
    return tokens;
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    std::vector<models::deepseek41flash::ChatMessage> messages;
    messages.reserve(request.messages.size());
    for (const auto& message : request.messages) {
      models::deepseek41flash::ChatMessage converted{
          .role = std::string(ChatRoleName(message.role)),
          .content = message.content + message.framing_suffix,
          .reasoning_content = message.thought,
          .tool_calls = {},
          .tool_call_id = message.tool_call_id,
      };
      converted.tool_calls.reserve(message.tool_calls.size());
      for (const auto& call : message.tool_calls) {
        models::deepseek41flash::ChatMessage::ToolCall converted_call{
            .name = call.name,
            .arguments = {},
            .id = call.id,
        };
        converted_call.arguments.reserve(call.arguments.size());
        for (const auto& argument : call.arguments) {
          converted_call.arguments.push_back({
              .name = argument.name,
              .value = argument.value,
              .is_string = argument.is_string,
          });
        }
        converted.tool_calls.push_back(std::move(converted_call));
      }
      messages.push_back(std::move(converted));
    }

    std::vector<models::deepseek41flash::ChatTool> tools;
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      tools.reserve(request.tools.size());
      for (const auto& tool : request.tools) {
        tools.push_back({
            .name = tool.name,
            .description = tool.description,
            .parameters_json = tool.parameters_json,
            .definition_json =
                tool.definition_json.empty()
                    ? std::string{}
                    : json::parse(tool.definition_json)["function"].dump(),
        });
      }
    }
    auto options =
        models::deepseek41flash::ResolveDeepSeekChatOptions(request.reasoning);
    options.tools_present =
        !request.tools.empty() &&
        request.tool_choice != ChatRequest::ToolChoice::kNone;
    return models::deepseek41flash::RenderChat(messages, tools, options);
  }

  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kDeepSeek);
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return models::deepseek41flash::ResolveDeepSeekChatOptions(
               request.reasoning)
                   .enable_thinking
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    auto prepared = TextModelRunner::PreparePrompt(request);
    if (prepared) {
      // DeepSeek joins adjacent user/tool messages into one user block.
      // A new user turn after a discarded assistant can therefore also change
      // the final BPE token before the generation suffix (e.g. ">\n\n").
      // Find the exact stable frontier using the renderer/tokenizer instead
      // of assuming the suffix alone is the only changed part of the prompt.
      auto continuation = request;
      continuation.messages.emplace_back(tokenization::ChatRole::kUser, "");
      const auto continued = RenderAndTokenize(continuation);
      if (continued) {
        prepared->cache_prefix_tokens = static_cast<std::size_t>(
            std::mismatch(prepared->tokens.begin(), prepared->tokens.end(),
                          continued->begin(), continued->end())
                .first -
            prepared->tokens.begin());
      }
    }
    return prepared;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const TextRunnerToken token : tokens) {
      if (token >
          static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("DeepSeek token ID exceeds engine range");
      }
      text += model_->DecodeToken(static_cast<int>(token));
    }
    return text;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error(
        "DeepSeek execution slots are owned by the component cache");
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& deepseek = RequireDeepSeek41State(state);
    if (deepseek.position() != prefix.size()) {
      throw std::logic_error(
          "DeepSeek reused prefix does not match checkpoint");
    }
    deepseek.session().BeginRequest();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& deepseek = RequireDeepSeek41State(state);
    if (offset != deepseek.position()) {
      throw std::logic_error(
          "DeepSeek prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("DeepSeek prefill has no remaining input");
    }
    // A prompt prefilled from its start is a new request, like one that
    // reuses a prefix (PreparePrefixReuse): its draft policy starts afresh.
    if (offset == 0) {
      deepseek.session().BeginRequest();
    }

    // A long prompt that runs alone takes wider passes: the expert cache
    // gives back the memory of their rows for the prompt (WidePrefill).
    // `prompt` ends at the next capture; the whole prompt ends here.
    const std::size_t whole_end =
        std::max(prompt.size(), state.prefill_prompt_end());
    if (max_input_tokens > model_->PrefillBatch() &&
        deepseek.session().WantsWidePrefill(whole_end - offset)) {
      wide_->Acquire(deepseek.session(), whole_end - offset);
    }
    // A prompt that fails ends here, as one that reaches its end.
    struct EndOnThrow {
      DeepSeek41WidePrefill& wide;
      const models::deepseek41flash::Session& session;
      int exceptions = std::uncaught_exceptions();
      ~EndOnThrow() {
        if (std::uncaught_exceptions() > exceptions)
          wide.End(session);
      }
    } end_on_throw{*wide_, deepseek.session()};
    const std::size_t consumed =
        std::min<std::size_t>({max_input_tokens, prompt.size() - offset,
                               deepseek.session().PrefillCapacity()});
    const std::size_t next_position = offset + consumed;
    const auto prefix = DeepSeekEngineTokens(prompt.first(next_position));
    // The next step's tokens, whose Engram rows this step reads ahead. A step
    // ending at a cache frontier continues into the host's lookahead.
    const auto rest = next_position == prompt.size()
                          ? state.prefill_lookahead()
                          : prompt.subspan(next_position);
    const std::size_t after_size = std::min<std::size_t>(
        {rest.size(), max_input_tokens, deepseek.session().PrefillCapacity()});
    const auto after = DeepSeekEngineTokens(rest.first(after_size));
    std::string error;
    // The decoder layers run over the whole prompt's last tokens only, also
    // when this step ends at a cache boundary: a capture there continues only
    // prompts whose replay starts within the rows it holds (CanContinue).
    if (!deepseek.session().Sync(prefix, &error, whole_end, {}, after)) {
      deepseek.set_position(0);
      throw std::runtime_error("DeepSeek prefill failed: " + error);
    }
    deepseek.set_position(next_position);
    if (next_position >= whole_end) {
      wide_->End(deepseek.session());
    }
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeek41State(state);
    if (deepseek.position() >= max_context_)
      return {.stop = true, .piece = {}};
    // A speculative step's last token may be unevaluated.
    std::string error;
    if (!deepseek.session().EvaluatePending(&error)) {
      throw std::runtime_error("DeepSeek decode failed: " + error);
    }
    deepseek.set_position(deepseek.session().Position());
    std::vector<float> logits = deepseek.session().CopyLogits(&error);
    if (logits.empty()) {
      throw std::runtime_error("DeepSeek token selection failed: " + error);
    }
    const int token = static_cast<int>(sampler.Sample(logits));
    const bool stop = deepseek.stop_at_eos() && model_->IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : model_->DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
      throw std::invalid_argument("DeepSeek token ID exceeds engine range");
    }
    auto& deepseek = RequireDeepSeek41State(state);
    std::string error;
    if (!deepseek.session().Evaluate(static_cast<int>(token), &error)) {
      throw std::runtime_error("DeepSeek decode failed: " + error);
    }
    deepseek.set_position(deepseek.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& deepseek = RequireDeepSeek41State(state);
    if (deepseek.position() >= max_context_)
      return TextDecodeSelection{.stop = true, .piece = {}};
    std::string error;
    const auto logits = deepseek.session().CopyLogits(&error);
    if (logits.empty())
      throw std::runtime_error("DeepSeek token preview failed: " + error);
    const auto token = sampler.Sample(logits);
    return TextDecodeSelection{
        .stop = deepseek.stop_at_eos() &&
                model_->IsStopToken(static_cast<int>(token)),
        .token = token,
        .piece = model_->DecodeToken(static_cast<int>(token)),
        .logprobs =
            sampling::CollectLogprobs(logits, token, sampler.config().logprobs),
    };
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_dspark_) {
      return DecodeSingleStep(state, sampler);
    }
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "DeepSeek DSpark decode budget must be at least one token");
    }

    auto& deepseek = RequireDeepSeek41State(state);
    if (deepseek.position() >= max_context_)
      return {.selections = {}, .stop = true};
    const auto stats_before = deepseek.session().DsparkStatistics();
    std::optional<models::deepseek41flash::DsparkSamplerBridge> bridge;
    if (!sampler.config().can_use_unmodified_argmax() ||
        sampler.config().logprobs) {
      bridge.emplace(sampler);
    }
    std::vector<int> emitted;
    std::string error;
    if (!deepseek.session().DsparkStep(
            max_tokens, max_draft_tokens_, &emitted, &error,
            bridge ? bridge->hook() : nullptr, deepseek.stop_at_eos())) {
      throw std::runtime_error("DeepSeek DSpark decode failed: " + error);
    }
    if (emitted.empty()) {
      throw std::runtime_error("DeepSeek DSpark decode produced no tokens");
    }
    if (bridge) {
      sampler.SetRngState(bridge->rng_state());
    }

    TextDecodeStep step;
    deepseek.set_position(deepseek.session().Position());
    step.selections.reserve(emitted.size());
    for (const int token : emitted) {
      auto logprobs =
          bridge && sampler.config().logprobs
              ? std::optional(bridge->logprobs().at(step.selections.size()))
              : std::nullopt;
      if (deepseek.stop_at_eos() && model_->IsStopToken(token)) {
        step.terminal_logprobs = std::move(logprobs);
        step.stop = true;
        break;
      }
      step.selections.push_back({
          .stop = false,
          .token = static_cast<TextRunnerToken>(token),
          .piece = model_->DecodeToken(token),
          .logprobs = std::move(logprobs),
      });
    }
    const auto stats_after = deepseek.session().DsparkStatistics();
    step.draft_rounds = stats_after.steps - stats_before.steps;
    step.draft_tokens =
        stats_after.support_drafted - stats_before.support_drafted;
    step.draft_accepted_tokens =
        stats_after.support_accepted - stats_before.support_accepted;
    step.lookup_tokens =
        stats_after.lookup_copied - stats_before.lookup_copied;
    step.lookup_accepted_tokens =
        stats_after.lookup_accepted - stats_before.lookup_accepted;
    return step;
  }

  struct BatchedDecodeImpl final : public BatchedDecodeCapable {
    const DeepSeek41TextRunner* owner;
    explicit BatchedDecodeImpl(const DeepSeek41TextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 16u; }
    [[nodiscard]] BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (!owner->use_dspark_ || decodes.size() < 2 || decodes.size() > 8) {
        return BatchExecStatus::kRefused;
      }
      if (std::any_of(decodes.begin(), decodes.end(), [&](const auto& item) {
            return RequireDeepSeek41State(item.state.get()).position() >=
                   owner->max_context_;
          })) {
        std::vector<TextRunnerDecode> active;
        std::vector<std::size_t> active_indices;
        std::vector<TextDecodeStep> steps(decodes.size());
        for (std::size_t i = 0; i < decodes.size(); ++i) {
          if (RequireDeepSeek41State(decodes[i].state.get()).position() >=
              owner->max_context_) {
            steps[i].stop = true;
          } else {
            active.push_back(decodes[i]);
            active_indices.push_back(i);
          }
        }
        if (!active.empty()) {
          std::vector<TextDecodeStep> active_steps;
          const auto status = DecodeBatch(active, &active_steps);
          if (status != BatchExecStatus::kExecuted) {
            return status;
          }
          for (std::size_t i = 0; i < active.size(); ++i)
            steps[active_indices[i]] = std::move(active_steps[i]);
        }
        *steps_out = std::move(steps);
        return BatchExecStatus::kExecuted;
      }
      std::array<models::deepseek41flash::SessionDsparkBatchItem, 16> items{};
      std::array<DeepSeek41TextRunnerState*, 16> states{};
      std::array<models::deepseek41flash::Session::DsparkStats, 16>
          stats_before{};
      std::array<std::vector<int>, 16> emitted{};
      std::array<std::optional<models::deepseek41flash::DsparkSamplerBridge>, 16>
          bridges{};
      for (std::size_t index = 0; index < decodes.size(); ++index) {
        auto& deepseek = RequireDeepSeek41State(decodes[index].state.get());
        states[index] = &deepseek;
        stats_before[index] = deepseek.session().DsparkStatistics();
        auto& sampler = decodes[index].sampler.get();
        if (!sampler.config().can_use_unmodified_argmax() ||
            sampler.config().logprobs) {
          bridges[index].emplace(sampler);
        }
        items[index] = {
            .session = &deepseek.session(),
            .max_tokens = decodes[index].max_tokens,
            .max_draft_tokens = owner->max_draft_tokens_,
            .emitted = &emitted[index],
            .sampler = bridges[index] ? bridges[index]->hook() : nullptr,
            .stop_at_eos = states[index]->stop_at_eos(),
        };
      }

      std::string error;
      bool interrupted = false;
      if (!owner->model_->DsparkStepBatch(
              std::span<const models::deepseek41flash::SessionDsparkBatchItem>(
                  items.data(), decodes.size()),
              &error, &interrupted)) {
        if (interrupted) return BatchExecStatus::kRefused;
        throw std::runtime_error("DeepSeek DSpark batch decode failed: " +
                                 error);
      }

      std::vector<TextDecodeStep> steps(decodes.size());
      for (std::size_t index = 0; index < decodes.size(); ++index) {
        if (emitted[index].empty()) {
          throw std::runtime_error("DeepSeek DSpark batch produced no tokens");
        }
        if (bridges[index]) {
          decodes[index].sampler.get().SetRngState(bridges[index]->rng_state());
        }
        auto& step = steps[index];
        step.execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = decodes.size(),
        };
        states[index]->set_position(states[index]->session().Position());
        step.selections.reserve(emitted[index].size());
        for (const int token : emitted[index]) {
          auto logprobs =
              bridges[index] && decodes[index].sampler.get().config().logprobs
                  ? std::optional(
                        bridges[index]->logprobs().at(step.selections.size()))
                  : std::nullopt;
          if (states[index]->stop_at_eos() && owner->model_->IsStopToken(token)) {
            step.terminal_logprobs = std::move(logprobs);
            step.stop = true;
            break;
          }
          step.selections.push_back({
              .stop = false,
              .token = static_cast<TextRunnerToken>(token),
              .piece = owner->model_->DecodeToken(token),
              .logprobs = std::move(logprobs),
          });
        }
        const auto stats_after = states[index]->session().DsparkStatistics();
        step.draft_rounds = stats_after.steps - stats_before[index].steps;
        step.draft_tokens = stats_after.support_drafted -
                            stats_before[index].support_drafted;
        step.draft_accepted_tokens = stats_after.support_accepted -
                                     stats_before[index].support_accepted;
        step.lookup_tokens =
            stats_after.lookup_copied - stats_before[index].lookup_copied;
        step.lookup_accepted_tokens = stats_after.lookup_accepted -
                                      stats_before[index].lookup_accepted;
      }
      *steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };

  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const DeepSeek41TextRunner* owner;
    explicit BatchedAdvanceImpl(const DeepSeek41TextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 8u; }
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.size() < 2 || advances.size() > 8) {
        throw std::invalid_argument(
            "DeepSeek batched decode requires two to eight sessions");
      }

      std::array<models::deepseek41flash::SessionBatchItem, 16> items{};
      std::array<DeepSeek41TextRunnerState*, 16> states{};
      std::size_t item_count = 0;
      for (const auto& advance : advances) {
        if (advance.token >
            static_cast<TextRunnerToken>(std::numeric_limits<int>::max())) {
          throw std::invalid_argument("DeepSeek token ID exceeds engine range");
        }
        auto& deepseek = RequireDeepSeek41State(advance.state.get());
        states[item_count] = &deepseek;
        items[item_count] = {
            .session = &deepseek.session(),
            .token = static_cast<int>(advance.token),
        };
        ++item_count;
      }

      std::string error;
      bool interrupted = false;
      if (!owner->model_->EvaluateBatch(
              std::span<const models::deepseek41flash::SessionBatchItem>(
                  items.data(), item_count),
              &error, &interrupted)) {
        if (interrupted) {
          return BatchExecStatus::kRefused;
        }
        throw std::runtime_error("DeepSeek batch decode failed: " + error);
      }
      for (std::size_t index = 0; index < item_count; ++index) {
        states[index]->set_position(states[index]->position() + 1);
      }
      return BatchExecStatus::kExecuted;
    }
  };
  BatchedDecodeImpl batched_decode_{this};
  BatchedAdvanceImpl batched_advance_{this};

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireDeepSeek41State(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& session = RequireDeepSeek41State(state).session();
    if (use_dspark_ && session.DsparkStatistics().context_tokens !=
                           static_cast<uint32_t>(session.Position())) {
      throw std::runtime_error("DSpark prefix lacks complete support state");
    }
    const std::uint64_t bytes = session.PayloadBytes();
    if (bytes == 0 || bytes > static_cast<std::uint64_t>(
                                  std::numeric_limits<std::size_t>::max())) {
      throw std::overflow_error("DeepSeek snapshot size is unavailable");
    }
    return static_cast<std::size_t>(bytes);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }

  // ISnapshotCapable: native snapshot/fork contract (OOP Task 2).
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& deepseek = RequireDeepSeek41State(state);
    std::string error;
    auto snapshot = deepseek.session().SaveSnapshot(&error);
    if (snapshot == nullptr) {
      throw std::runtime_error("DeepSeek snapshot failed: " + error);
    }
    return std::make_unique<DeepSeek41TextRunnerSnapshot>(
        model_, std::move(snapshot), deepseek.position());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeek41TextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "DeepSeek snapshot does not belong to this model");
    }
    auto& restored = RequireDeepSeek41State(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(*deepseek_snapshot->snapshot,
                                            &error)) {
      throw std::runtime_error("DeepSeek snapshot restore failed: " + error);
    }
    restored.set_position(deepseek_snapshot->position);
  }

  [[nodiscard]] std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeek41TextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "DeepSeek persistent snapshot does not belong to this model");
    }
    return deepseek_snapshot->PayloadBytes();
  }

  [[nodiscard]] std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const override {
    const auto* deepseek_snapshot =
        dynamic_cast<const DeepSeek41TextRunnerSnapshot*>(&snapshot);
    if (deepseek_snapshot == nullptr ||
        deepseek_snapshot->model.get() != model_.get() ||
        deepseek_snapshot->snapshot == nullptr ||
        destination.size() != deepseek_snapshot->PayloadBytes() ||
        !deepseek_snapshot->snapshot->CopyTo(destination)) {
      throw std::invalid_argument(
          "DeepSeek persistent snapshot serialization failed");
    }
    return destination.size();
  }

  void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                const SnapshotSink& sink) const override {
    (void)PersistentSnapshotPayloadBytes(snapshot);
    sink(dynamic_cast<const DeepSeek41TextRunnerSnapshot&>(snapshot)
             .snapshot->bytes());
  }

  void RestorePersistentSnapshot(
      TextRunnerState& state,
      std::span<const std::uint8_t> payload) const override {
    auto& restored = RequireDeepSeek41State(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(payload, &error)) {
      throw std::runtime_error("DeepSeek persistent snapshot restore failed: " +
                               error);
    }
    const int position = restored.session().Position();
    if (position <= 0 || static_cast<std::uint64_t>(position) > max_context_) {
      restored.session().Invalidate();
      throw std::runtime_error(
          "DeepSeek persistent snapshot restored an invalid position");
    }
    restored.set_position(static_cast<std::size_t>(position));
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    if (!attention_geometry_.has_value()) return std::nullopt;
    return core::engine::AttentionDeclaration{
        *attention_geometry_,
        DescribeDeepSeek41AttentionKernels(),
        DescribeDeepSeek41KvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    RunnerContractDeclarations d;
    d.engine_name = "deepseek41flash";
    d.moe = moe_geometry_.has_value() ? moe_geometry_->moe_layers > 0 : true;
    d.attention = true;
    d.attention_geometry = attention_geometry_;
    d.attention_kernels = DescribeDeepSeek41AttentionKernels();
    d.kv_support = DescribeDeepSeek41KvSupport();
    d.moe_geometry = moe_geometry_;
    if (d.moe) {
      d.moe_kernels = DescribeDeepSeek41MoeKernels();
    }
    d.continuation = {ContinuationFeature::Yes(), ContinuationFeature::Yes(),
                      ContinuationFeature::Yes()};
    return d;
  }

private:
  std::shared_ptr<models::deepseek41flash::Model> model_;
  std::shared_ptr<DeepSeek41WidePrefill> wide_;
  std::uint32_t max_context_;
  bool use_dspark_;
  std::uint32_t max_draft_tokens_;
  std::size_t ram_share_bytes_;
  std::optional<core::engine::AttentionGeometry> attention_geometry_;
  std::optional<core::engine::MoeGeometry> moe_geometry_;
  std::size_t sessions_;
  cache::Identity component_identity_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
};

/// Derives the content identity that keys persistent continuations for one
/// GGUF artifact. Full digests are cached by the open file metadata.
bool FingerprintArtifact(std::string_view label, const core::GgufReader& reader,
                         std::string* fingerprint, std::string* error) {
  const auto start = std::chrono::steady_clock::now();
  Logger::Info("loader", "event=load_phase phase=artifact_identity model=" +
                             std::string(label));
  try {
    *fingerprint = core::GgufIdentityHex(reader);
  } catch (const std::exception& exception) {
    SetError(error, std::string("Failed to fingerprint ") + std::string(label) +
                        " GGUF: " + exception.what());
    return false;
  }
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
  std::ostringstream message;
  message << "Fingerprinted " << label << " artifact ("
          << core::kGgufIdentityScheme << ", " << reader.GetTensorCount()
          << " tensors) in " << std::fixed << std::setprecision(0) << elapsed_ms
          << " ms";
  Logger::Info("engine", message.str());
  return true;
}

bool FingerprintArtifactFile(std::string_view label,
                             const std::filesystem::path& path,
                             std::string* fingerprint, std::string* error) {
  std::string open_error;
  const auto reader = core::GgufReader::OpenFile(path, &open_error);
  if (reader == nullptr) {
    SetError(error, std::string("Failed to open ") + std::string(label) +
                        " GGUF for fingerprinting: " + open_error);
    return false;
  }
  return FingerprintArtifact(label, *reader, fingerprint, error);
}

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeDeepSeek41Runner(
    std::shared_ptr<models::deepseek41flash::Model> model,
    std::uint32_t max_context, bool use_dspark, std::uint32_t max_draft_tokens,
    std::string artifact_fingerprint, std::string support_fingerprint,
    std::size_t ram_share_bytes, std::size_t sessions,
    std::optional<core::engine::AttentionGeometry> attention_geometry,
    std::optional<core::engine::MoeGeometry> moe_geometry) {
  if ((!attention_geometry.has_value() || !moe_geometry.has_value()) &&
      model != nullptr && !model->ModelPath().empty()) {
    if (const auto reader = core::GgufReader::OpenFile(model->ModelPath(), nullptr)) {
      if (!attention_geometry.has_value()) {
        attention_geometry = DescribeDeepSeek41AttentionGeometry(*reader);
      }
      if (!moe_geometry.has_value()) {
        moe_geometry = DescribeDeepSeek41MoeGeometry(*reader);
      }
    }
  }
  return std::make_shared<DeepSeek41TextRunner>(
      std::move(model), max_context, use_dspark, max_draft_tokens,
      std::move(artifact_fingerprint), std::move(support_fingerprint),
      ram_share_bytes, sessions, std::move(attention_geometry),
      std::move(moe_geometry));
}

#endif

core::engine::AttentionGeometry DescribeDeepSeek41AttentionGeometry(
    const core::GgufReader& reader) {
  auto u32 = [&](const char* key) {
    return reader.GetMetadataUint32(key).value_or(0);
  };
  core::engine::AttentionGeometry g;
  core::engine::AttentionGroup a;
  a.kind = core::engine::AttentionKind::kMla;
  a.heads = u32("deepseek41.attention.head_count");
  a.kv_heads = u32("deepseek41.attention.head_count_kv");
  a.head_dim = u32("deepseek41.attention.key_length");
  a.kv_format = core::engine::AttentionKvFormat::kModelSpecific;
  for (std::uint32_t i = 0; i < u32("deepseek41.block_count"); ++i) {
    g.AddLayer(a);
  }
  return g;
}

core::engine::AttentionKernelInfo DescribeDeepSeek41AttentionKernels() {
  core::engine::AttentionKernelInfo k;
  k.decode = {core::engine::AttentionKernelOrigin::kModelPrivate,
              "ds41 compressed MLA + indexer + decoder SWA replay decode",
              "compressed MLA KV and candidate-block indexer; core "
              "softmax-GQA kernels cannot serve it",
              "", false,
              core::engine::SplitKOrigin::kNone,
              "ds41 compressed MLA + SWA replay decodes directly without core split-K"};
  k.prefill = {core::engine::AttentionKernelOrigin::kModelPrivate,
               "ds41 compressed MLA + indexer prefill",
               "compressed MLA KV and candidate-block indexer; core WMMA "
               "prefill kernels cannot serve it",
               "", false};
  return k;
}

core::engine::KvSupport DescribeDeepSeek41KvSupport() {
  core::engine::KvSupport kv;
  kv.native_modes = core::engine::KvMode::kF16;
  kv.default_fallback = core::engine::KvMode::kF16;
  kv.fallback_reason =
      "compressed MLA + upstream FP4 KV cache uses fixed F16/compressed layout";
  kv.baseline_gap_reason =
      "deepseek41flash uses compressed MLA/FP4 KV; blocked Q8/K8V4 N/A unless tiered (B-1)";
  return kv;
}

core::engine::MoeGeometry DescribeDeepSeek41MoeGeometry(
    const core::GgufReader& reader) {
  auto u32 = [&](const char* key) {
    return reader.GetMetadataUint32(key).value_or(0);
  };
  core::engine::MoeGeometry g;
  const std::uint32_t layers = u32("deepseek41.block_count");
  const std::uint32_t experts = u32("deepseek41.expert_count");
  if (experts == 0) return g;
  for (std::uint32_t i = 0; i < layers; ++i) {
    const std::string base = "blk." + std::to_string(i) + ".";
    const auto* gate = reader.FindTensor(base + "ffn_gate_exps.weight");
    const auto* up = reader.FindTensor(base + "ffn_up_exps.weight");
    const auto* down = reader.FindTensor(base + "ffn_down_exps.weight");
    if (gate == nullptr || up == nullptr || down == nullptr) continue;
    g.AddLayer(static_cast<int>(gate->type), static_cast<int>(up->type),
               static_cast<int>(down->type));
  }
  g.experts = experts;
  g.top_k = u32("deepseek41.expert_used_count");
  g.hidden = u32("deepseek41.embedding_length");
  g.expert_ff = u32("deepseek41.expert_feed_forward_length");
  g.shared_ff = g.expert_ff * u32("deepseek41.expert_shared_count");
  return g;
}

core::engine::MoeKernelInfo DescribeDeepSeek41MoeKernels() {
  core::engine::MoeKernelInfo k;
  k.origin = core::engine::MoeKernelOrigin::kModelPrivate;
  k.gate_up_kernel = "ds41 ds41_gemv / ds41_routed_f16 / mmq";
  k.down_kernel = "ds41 ds41_gemv / ds41_routed_f16 / mmq";
  k.private_reason =
      "DeepSeek V4.1 Flash uses streamed expert weights with custom "
      "vectorized GEMV and MMQ kernels";
  k.masks_inactive_slots = true;
  k.graph_capture_safe = true;
  return k;
}

}  // namespace mbufo::server
