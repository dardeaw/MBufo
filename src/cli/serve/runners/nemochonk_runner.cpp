// NemoChonk-Nano 95B-A7B text runner: tokenizer + Mistral chat template,
// engine sessions with serial one-token decode. No prefix snapshots, MTP,
// vision or tool-call parsing yet (see docs/models/mistral-5-nano/README.md).
#include <algorithm>
#include <chrono>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <list>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/core/image.hpp"
#include "src/core/sampling.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/nemochonk/nemochonk_engine.hpp"
#include "src/models/nemochonk/nemochonk_speculative.hpp"
#include "src/models/nemochonk/nemochonk_weights.hpp"
#include "src/models/nemochonk/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk/text/nemochonk_tokenizer.hpp"
#include "src/models/nemochonk/vision.hpp"

#if defined(ENGINE_ENABLE_HIP)
namespace mbufo::server {
namespace {

namespace nc = ::mbufo::models::nemochonk;
namespace nt = ::nemochonk::text;

constexpr std::string_view kStateAbi = "nemochonk-hip-v1";

void HipOk(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    (void)hipGetLastError();
    throw std::runtime_error(std::string("nemochonk: ") + what + ": " +
                             hipGetErrorString(e));
  }
}

/// Owns the engine so eject frees the weights and the wide scratch.
class NemoOwner final : public core::engine::DeviceMemoryOwner {
public:
  explicit NemoOwner(std::unique_ptr<nc::Engine> engine)
      : engine_(std::move(engine)) {}
  void ReleaseAllDeviceMemory() const override {
    const std::lock_guard lock(mutex);
    engine_.reset();
  }
  [[nodiscard]] nc::Engine& engine() const { return *engine_; }
  mutable std::mutex mutex;  ///< engine calls are not thread-safe
  mutable hip::PinnedCopier snapshot_copier;  ///< used under mutex

private:
  mutable std::unique_ptr<nc::Engine> engine_;
};

/// Image inputs of one request: embedding rows that replace the token
/// embeddings of [first, first + count) (the [IMG] / [IMG_BREAK] positions).
struct NemoImageContext final : TextPromptContext {
  struct Span {
    std::size_t first{0};
    std::size_t count{0};
    std::size_t feature_row{0};  ///< Row of `features` the span starts at.
  };
  std::vector<float> features;  ///< Rows of 3072 F32, all images in order.
  std::vector<Span> spans;
};

class NemoState final : public TextRunnerState, public nc::NemoChonkSlot {
public:
  explicit NemoState(std::shared_ptr<NemoOwner> owner)
      : owner_(std::move(owner)) {
    Renew();
  }
  void Renew() {
    const std::lock_guard lock(owner_->mutex);
    frontiers.clear();
    session_.reset();
    session_ = owner_->engine().NewSession();
    if (!image_rows_.empty())
      session_->SetInputRows(image_rows_);
    has_logits = false;
    pending.reset();
  }
  ~NemoState() override {
    if (image_dev_ != nullptr)
      (void)hipFree(image_dev_);
  }
  /// Replaces the request's image rows (device copy, kept until replaced).
  void SetImages(const NemoImageContext* context) {
    const std::lock_guard lock(owner_->mutex);
    if (session_)
      session_->SetInputRows({});
    image_rows_.clear();
    if (image_dev_ != nullptr) {
      (void)hipFree(image_dev_);
      image_dev_ = nullptr;
    }
    if (context == nullptr || context->features.empty())
      return;
    HipOk(hipMalloc(&image_dev_, context->features.size() * sizeof(float)),
          "image rows alloc");
    HipOk(hipMemcpy(image_dev_, context->features.data(),
                    context->features.size() * sizeof(float),
                    hipMemcpyHostToDevice),
          "image rows upload");
    for (const auto& span : context->spans)
      image_rows_.push_back(
          {span.first, span.count, image_dev_ + span.feature_row * 3072});
    session_->SetInputRows(image_rows_);
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  CancellationCheck cancelled;
  void Invalidate() noexcept override {
    try {
      Renew();
    } catch (...) {
    }
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_ ? session_->allocated_bytes() : 0,
            .temporary_scratch_bytes = 0};
  }
  [[nodiscard]] nc::Session& session() const override { return *session_; }
  std::optional<TextDecodeSelection> pending;  ///< selected, not yet run
  /// Checkpoints inside the last prefill step, until the state moves on.
  std::vector<nc::PassFrontier> frontiers;
  [[nodiscard]] const nc::PassFrontier& Frontier(std::size_t position) const {
    const auto it =
        std::ranges::find(frontiers, position, &nc::PassFrontier::position);
    if (it == frontiers.end())
      throw std::runtime_error("NemoChonk snapshot position was not marked");
    return *it;
  }
  std::unique_ptr<nc::NemoChonkTargetExecutor> target;
  std::unique_ptr<speculative::SpeculativeVerifier> verifier;
  std::vector<float> host_logits;
  std::optional<hip::PinnedCopier> logits_copier;

private:
  std::shared_ptr<NemoOwner> owner_;
  std::unique_ptr<nc::Session> session_;
  float* image_dev_{nullptr};
  std::vector<nc::Session::InputRows> image_rows_;
};

NemoState& Require(TextRunnerState& state) {
  auto* s = dynamic_cast<NemoState*>(&state);
  if (s == nullptr)
    throw std::logic_error("text runner state is not NemoChonk");
  return *s;
}
const NemoState& Require(const TextRunnerState& state) {
  const auto* s = dynamic_cast<const NemoState*>(&state);
  if (s == nullptr)
    throw std::logic_error("text runner state is not NemoChonk");
  return *s;
}

std::string_view EffortName(const ReasoningOptions& r) {
  if (r.enabled && !*r.enabled)
    return "low";
  if (!r.effort)
    return {};
  switch (*r.effort) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kMedium:
    case ReasoningEffort::kHigh:
      return "high";
    default:
      return "max";
  }
}

class NemoTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  NemoTextRunnerSnapshot(std::shared_ptr<NemoOwner> owner,
                         std::unique_ptr<nc::SessionSnapshot> snapshot)
      : owner(std::move(owner)), snapshot(std::move(snapshot)) {}
  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return snapshot == nullptr ? 0 : snapshot->SizeBytes();
  }
  std::shared_ptr<NemoOwner> owner;
  std::unique_ptr<nc::SessionSnapshot> snapshot;
};

class NemoRunner final : public HipTextModelRunner, public ISnapshotCapable {
public:
  NemoRunner(std::shared_ptr<NemoOwner> owner,
             std::unique_ptr<nt::Tokenizer> tokenizer, std::uint32_t max_context,
             std::string model_id)
      : owner_(std::move(owner)),
        tok_(std::move(tokenizer)),
        max_context_(max_context),
        model_id_(std::move(model_id)) {
    HipOk(hipMalloc(&argmax_dev_, sizeof(std::int32_t)), "argmax buffer");
  }
  ~NemoRunner() override {
    if (argmax_dev_ != nullptr)
      (void)hipFree(argmax_dev_);
  }

  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return mbufo::models::nemochonk::DecodeKernel();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kMistral;
  }
  void EnableVision(std::unique_ptr<nc::vision::Encoder> encoder) {
    vision_ = std::move(encoder);
  }
  [[nodiscard]] bool HasVision() const noexcept { return vision_ != nullptr; }
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return owner_.get();
  }
  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return spec_ != nullptr ? &batched_decode_ : nullptr;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }
  [[nodiscard]] const CooperativePrefillCapable* CooperativePrefillOps()
      const noexcept override {
    return &cooperative_;
  }

  struct BatchedDecodeImpl final : public BatchedDecodeCapable {
    const NemoRunner* owner;
    explicit BatchedDecodeImpl(const NemoRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override {
      return static_cast<std::size_t>(nc::Engine::kMaxDecodeBatch);
    }
    [[nodiscard]] BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (!owner->spec_ || decodes.size() < 2)
        return BatchExecStatus::kRefused;
      const std::size_t n = decodes.size();
      std::vector<TextDecodeStep> steps(n);
      std::vector<sampling::SamplerState> working;
      working.reserve(n);
      std::vector<std::array<tokenization::TokenId, 1>> current(n);
      std::vector<std::size_t> spec;
      std::vector<std::uint32_t> budgets(n, 0);
      for (std::size_t i = 0; i < n; ++i) {
        const auto& d = decodes[i];
        working.emplace_back(d.sampler.get());
        if (d.max_tokens == 0) continue;
        try {
          auto& st = Require(d.state.get());
          if (!owner->Anchor(st, working[i], steps[i])) continue;
          const std::size_t budget = owner->Budget(st, d.max_tokens);
          if (budget == 0) {
            owner->Advance(st, steps[i].selections.front().token);
            continue;
          }
          st.frontiers.clear();
          budgets[i] = static_cast<std::uint32_t>(budget);
          current[i][0] = static_cast<tokenization::TokenId>(
              steps[i].selections.front().token);
          spec.push_back(i);
        } catch (...) {
          steps[i].failure = std::current_exception();
        }
      }
      const auto group_width = static_cast<std::size_t>(nc::Engine::kMaxVerifyBatch);
      for (std::size_t g0 = 0; g0 < spec.size(); g0 += group_width) {
        const auto group = std::span(spec).subspan(
            g0, std::min(group_width, spec.size() - g0));
        const auto lane_rows = static_cast<std::uint32_t>(std::min(
            static_cast<std::size_t>(nc::Engine::kMaxVerifyRows),
            static_cast<std::size_t>(nc::Engine::kMaxBatchRows) / group.size()));
        std::vector<speculative::SpeculativeVerifier::StepRequest> requests;
        for (const std::size_t i : group) {
          auto& st = Require(decodes[i].state.get());
          requests.push_back({*st.verifier, current[i],
                              static_cast<std::uint32_t>(st.session().position()),
                              current[i][0], owner->tok_->eos_id(),
                              std::min(budgets[i], lane_rows), working[i]});
        }
        std::vector<speculative::SpeculativeVerifier::StepResult> results;
        try {
          const std::lock_guard lock(owner->owner_->mutex);
          results = speculative::SpeculativeVerifier::VerifyBatch(requests);
          owner->spec_->SettleAll();
        } catch (...) {
          owner->spec_->Abandon();
          for (const std::size_t i : group) {
            auto& st = Require(decodes[i].state.get());
            st.pending.reset();
            st.Invalidate();
            steps[i].failure = std::current_exception();
          }
          continue;
        }
        for (std::size_t k = 0; k < group.size(); ++k) {
          const std::size_t i = group[k];
          auto& st = Require(decodes[i].state.get());
          owner->Finish(st, std::move(results[k]), working[i], steps[i]);
          if (group.size() >= 2) {
            steps[i].execution_plan = {
                .kind = TextExecutionPlanKind::kBatched,
                .physical_width = group.size()};
          }
        }
      }
      for (std::size_t i = 0; i < n; ++i)
        decodes[i].sampler.get().CopyDrawStateFrom(working[i]);
      *steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };

  // The core SpeculativeVerifier threads the sampler through verification
  // (the draft backend returns exact sampled probabilities for lossless
  // rejection), so sampled and constrained requests may speculate. Without
  // this the NVI gate in TextModelRunner::DecodeStep sends every
  // non-greedy request down the single-token path and MTP never engages
  // above temperature 0.
  [[nodiscard]] bool SupportsConstrainedSpeculative() const noexcept override {
    return spec_ != nullptr;
  }

  /// MTP decoding through the core speculative verifier: the step's first
  /// token is the verifier's current token; the MTP head drafts after it and
  /// one Verify runs them all. Greedy verification rows have the arithmetic of
  /// one-token decodes, so greedy output is that of plain decoding.
  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!spec_ || max_tokens < 2)
      return DecodeSingleStep(state, sampler);
    auto& st = Require(state);
    TextDecodeStep step;
    sampling::SamplerState working(sampler);
    if (Anchor(st, working, step)) {
      const std::size_t budget = Budget(st, max_tokens);
      if (budget == 0) {
        Advance(st, step.selections.front().token);
      } else {
        const std::array<tokenization::TokenId, 1> current{
            static_cast<tokenization::TokenId>(step.selections.front().token)};
        speculative::SpeculativeVerifier::StepResult result;
        st.frontiers.clear();
        try {
          const std::lock_guard lock(owner_->mutex);
          result = st.verifier->VerifyStep(
              current, static_cast<std::uint32_t>(st.session().position()),
              current[0], tok_->eos_id(), static_cast<std::uint32_t>(budget),
              working);
          spec_->SettleAll();
        } catch (...) {
          spec_->Abandon();
          st.pending.reset();
          st.Invalidate();
          throw;
        }
        Finish(st, std::move(result), working, step);
      }
    }
    sampler.CopyDrawStateFrom(working);
    return step;
  }

  /// Turns on MTP decoding with the sidecar the engine loaded.
  void EnableMtp(std::uint32_t max_drafts, std::uint32_t min_drafts) {
    spec_ = std::make_unique<nc::NemoChonkVerifyShared>(owner_->engine(), *tok_);
    spec_options_ = nc::NemoChonkSpeculativeOptions(max_drafts, min_drafts);
  }

  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const NemoRunner* owner;
    explicit BatchedAdvanceImpl(const NemoRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override {
      return static_cast<std::size_t>(nc::Engine::kMaxDecodeBatch);
    }
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      constexpr auto kMax = static_cast<std::size_t>(nc::Engine::kMaxDecodeBatch);
      if (advances.size() < 2 || advances.size() > kMax) {
        return BatchExecStatus::kRefused;
      }
      std::vector<NemoState*> states;
      std::vector<nc::Session*> sessions;
      std::vector<std::int32_t> ids;
      std::vector<std::exception_ptr*> failures;
      const auto fail = [](const TextRunnerAdvance& a) {
        if (a.failure == nullptr) throw;
        *a.failure = std::current_exception();
      };
      for (const auto& a : advances) {
        try {
          auto& st = Require(a.state.get());
          const std::size_t pos = st.session().position();
          if (pos >= owner->max_context_)
            throw std::runtime_error("NemoChonk context is full");
          st.has_logits = false;
          st.frontiers.clear();
          states.push_back(&st);
          sessions.push_back(&st.session());
          ids.push_back(static_cast<std::int32_t>(a.token));
          failures.push_back(a.failure);
        } catch (...) {
          fail(a);
        }
      }
      if (sessions.empty()) return BatchExecStatus::kExecuted;
      try {
        const std::lock_guard lock(owner->owner_->mutex);
        auto& e = owner->owner_->engine();
        e.DecodeBatch(sessions, ids);
        HipOk(hipStreamSynchronize(e.stream()), "batched decode");
      } catch (...) {
        for (std::size_t i = 0; i < states.size(); ++i) {
          states[i]->Invalidate();
          if (failures[i] == nullptr) throw;
          *failures[i] = std::current_exception();
        }
        return BatchExecStatus::kError;
      }
      for (auto* st : states) st->has_logits = true;
      return BatchExecStatus::kExecuted;
    }
  };
  struct CooperativeImpl final : public CooperativePrefillCapable {
    [[nodiscard]] bool SupportsYield() const noexcept override { return true; }
    [[nodiscard]] bool SupportsMarks() const noexcept override { return true; }
  };
  BatchedDecodeImpl batched_decode_{this};
  BatchedAdvanceImpl batched_advance_{this};
  CooperativeImpl cooperative_{};

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& session = Require(state).session();
    const std::size_t bytes =
        session.SnapshotBytes() + session.history().size() * sizeof(std::int32_t);
    if (bytes == 0)
      throw std::runtime_error("NemoChonk snapshot has no computed state");
    return bytes;
  }
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& st = Require(state);
    if (st.session().position() == 0)
      throw std::logic_error("NemoChonk snapshot of an empty session");
    const std::lock_guard lock(owner_->mutex);
    HipOk(hipStreamSynchronize(owner_->engine().stream()), "snapshot sync");
    return std::make_unique<NemoTextRunnerSnapshot>(
        owner_, st.session().SaveSnapshot(owner_->snapshot_copier));
  }
  // A checkpoint inside a prefill step: the rows below it never change
  // afterwards, and the step kept the recurrent state and logits it had there.
  [[nodiscard]] std::size_t SnapshotBytesAt(
      const TextRunnerState& state, std::size_t position) const override {
    return Require(state).session().SnapshotBytesAt(position) +
           position * sizeof(std::int32_t);
  }
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> SnapshotAt(
      const TextRunnerState& state, std::size_t position) const override {
    const auto& st = Require(state);
    const auto& frontier = st.Frontier(position);
    const std::lock_guard lock(owner_->mutex);
    HipOk(hipStreamSynchronize(owner_->engine().stream()), "snapshot sync");
    return std::make_unique<NemoTextRunnerSnapshot>(
        owner_, st.session().SaveSnapshotAt(frontier, owner_->snapshot_copier));
  }
  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* snap = dynamic_cast<const NemoTextRunnerSnapshot*>(&snapshot);
    if (snap == nullptr || snap->owner.get() != owner_.get() ||
        snap->snapshot == nullptr)
      throw std::invalid_argument(
          "NemoChonk snapshot does not belong to this model");
    auto& st = Require(state);
    st.pending.reset();
    st.frontiers.clear();
    const std::lock_guard lock(owner_->mutex);
    HipOk(hipStreamSynchronize(owner_->engine().stream()), "restore sync");
    try {
      st.session().RestoreSnapshot(*snap->snapshot, owner_->snapshot_copier);
    } catch (...) {
      st.session().set_position(0);
      throw;
    }
    st.has_logits = true;
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {.model_id = model_id_,
            .state_abi = std::string(kStateAbi),
            .max_context = max_context_,
            .capabilities =
                TextRunnerCapabilities{
                    .incremental_prefill = true,
                    .snapshot = true,  // snapshots carry the MTP rows and h_last
                    .fork = true,
                    .final_token_advance_required = false,
                    .incremental_text_is_exact = true,
                    .multi_token_decode = spec_ != nullptr,
                    .batched_multi_token_decode = spec_ != nullptr,
                    .batched_multi_token_decode_max_width =
                        spec_ != nullptr
                            ? static_cast<std::size_t>(nc::Engine::kMaxDecodeBatch)
                            : 0,
                    .prefix_reuse = true,
                    .in_pass_checkpoint = true,
                    .mixed_prefill_decode = false,
                    // Prompt passes split into layer groups; the scheduler's
                    // decode round runs between them (the mixed schedule).
                    .layered_prefill = true,
                    // A pass keeps the state of the positions inside it that
                    // need a checkpoint, so they do not split it.
                    .prefill_marks = true,
                },
            .persistence = std::nullopt};
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0, total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
    return {.resident_weights_bytes = owner_->engine().weight_bytes(),
            .state_capacity_bytes = capacity,
            .per_request_state_bytes = owner_->engine().session_bytes(),
            .temporary_scratch_bytes = std::nullopt,
            .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
            .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
            .requires_device_runtime_lock = true};
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (int w = 2; w <= nc::Engine::kMaxDecodeBatch; ++w)
      plans.push_back({.kind = TextExecutionPlanKind::kBatched,
                       .physical_width = static_cast<std::size_t>(w)});
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        tok_->VocabSize(), [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              std::string(tok_->TokenBytes(id)), tok_->IsStop(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return static_cast<std::uint32_t>(tok_->VocabSize());
  }
  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kNemoChonk);
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"", "", {}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    const auto decl = ContractDeclarations();
    if (!decl.has_value()) return std::nullopt;
    return core::engine::AttentionDeclaration{
        *decl->attention_geometry, *decl->attention_kernels,
        DescribeNemoChonkKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::AttentionGeometry;
    using core::engine::AttentionGroup;
    using core::engine::AttentionKernelInfo;
    using core::engine::AttentionKernelOrigin;
    using core::engine::AttentionKind;
    using core::engine::AttentionKvFormat;
    using core::engine::ContinuationFeature;
    using core::engine::MoeGeometry;
    using core::engine::MoeKernelInfo;
    using core::engine::MoeKernelOrigin;

    std::string bind_err;
    const auto weights =
        nc::TrunkWeights::Bind(owner_->engine().reader(), &bind_err);
    if (!weights.has_value()) {
      return std::nullopt;
    }

    AttentionGeometry attn;
    MoeGeometry moe;
    moe.experts = nc::Config::kExperts;
    moe.top_k = nc::Config::kExpertsUsed;
    moe.hidden = nc::Config::kLatent;
    moe.expert_ff = nc::Config::kExpertFf;
    moe.shared_ff = nc::Config::kExpertFf;
    for (const auto& bw : weights->blocks) {
      AttentionGroup a;
      if (bw.kind.mixer == nc::Mixer::kGdp) {
        a.kind = AttentionKind::kLinearRecurrent;
        a.heads = nc::Config::kGdpHeads;
        a.kv_heads = nc::Config::kGdpHeads;
        a.head_dim = nc::Config::kGdpKey;
      } else {
        a.kind = AttentionKind::kSoftmaxGqa;
        a.heads = nc::Config::kHeads;
        a.kv_heads = 1u;
        a.head_dim = nc::Config::kHeadDim;
      }
      a.kv_format = AttentionKvFormat::kModelSpecific;
      attn.AddLayer(a);

      if (bw.kind.ffn == nc::Ffn::kMoe) {
        moe.AddLayer(static_cast<int>(bw.moe.up_exps->type),
                     static_cast<int>(bw.moe.up_exps->type),
                     static_cast<int>(bw.moe.down_exps->type));
      }
    }

    AttentionKernelInfo attn_k;
    attn_k.decode = {
        AttentionKernelOrigin::kModelPrivate,
        "nemochonk hybrid Gated DeltaProduct + indexed sparse MQA decode",
        "sparse indexer top-k MQA paired with Gated DeltaProduct recurrent "
        "blocks; core softmax-GQA kernels cannot serve either",
        "", false,
        core::engine::SplitKOrigin::kModelPrivate,
        "nemochonk sparse MQA decodes with private F16 split-K over indexed tokens"};
    attn_k.prefill = {
        AttentionKernelOrigin::kModelPrivate,
        "nemochonk hybrid Gated DeltaProduct + indexed sparse MQA prefill",
        "sparse indexer top-k MQA paired with Gated DeltaProduct recurrent "
        "blocks; core WMMA prefill kernels cannot serve either",
        "", false};

    MoeKernelInfo moe_k;
    moe_k.origin = MoeKernelOrigin::kModelPrivate;
    moe_k.gate_up_kernel =
        "nemochonk latent subspace down/up + MXFP4 routed gate/up";
    moe_k.down_kernel =
        "nemochonk MXFP4 routed down + shared expert ColQ8 weighted scatter";
    moe_k.private_reason =
        "latent MoE routes through rank-768 projection and custom MXFP4 "
        "expert tiles outside core RowDot";
    moe_k.masks_inactive_slots = true;
    moe_k.graph_capture_safe = true;

    RunnerContractDeclarations d;
    d.engine_name = "nemochonk";
    d.moe = moe.moe_layers > 0;
    d.attention = true;
    d.attention_geometry = std::move(attn);
    d.attention_kernels = std::move(attn_k);
    d.kv_support = DescribeNemoChonkKvSupport();
    d.moe_geometry = std::move(moe);
    d.moe_kernels = std::move(moe_k);
    d.continuation = {
        ContinuationFeature::Yes(), ContinuationFeature::Yes(),
        ContinuationFeature::No("runner-level snapshot only; no cache::Adapter")};
    return d;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> out{1};  // <s>
    for (const auto id : tok_->Encode(text, /*parse_special=*/false))
      out.push_back(id);
    return out;
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<nt::ImageTokens> grids;
    if (HasImages(request))
      for (const auto& image : DecodeImages(request)) {
        const auto size = nc::vision::TargetSize(image.width, image.height);
        grids.push_back({static_cast<int>(size.width / nc::vision::kAlign),
                         static_cast<int>(size.height / nc::vision::kAlign)});
      }
    const nt::PromptTokens prompt = BuildPrompt(request, grids);
    return std::vector<TextRunnerToken>(prompt.ids.begin(), prompt.ids.end());
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (!HasImages(request)) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens)
        return std::nullopt;
      return TextPreparedPrompt{std::move(*tokens), {}, 0};
    }
    const auto decoded = DecodeImages(request);
    std::vector<std::shared_ptr<const EncodedImage>> encoded;
    std::vector<nt::ImageTokens> grids;
    for (const auto& image : decoded) {
      encoded.push_back(Encode(image));
      grids.push_back({static_cast<int>(encoded.back()->cols),
                       static_cast<int>(encoded.back()->rows)});
    }
    const nt::PromptTokens prompt = BuildPrompt(request, grids);
    auto context = std::make_shared<NemoImageContext>();
    std::vector<std::uint8_t> running;
    for (const auto& span : prompt.images) {
      const auto& e = *encoded.at(static_cast<std::size_t>(span.image));
      const std::size_t count =
          (static_cast<std::size_t>(span.grid.cols) + 1) *
              static_cast<std::size_t>(span.grid.rows) - 1;
      if (e.features.size() != count * 3072)
        throw std::logic_error("NemoChonk image feature rows do not match the prompt");
      context->cache_prefixes.push_back({span.first, running});
      running.insert(running.end(), e.identity.begin(), e.identity.end());
      context->spans.push_back(
          {span.first, count, context->features.size() / 3072});
      context->features.insert(context->features.end(), e.features.begin(),
                               e.features.end());
    }
    context->cache_identity = std::move(running);
    return TextPreparedPrompt{
        std::vector<TextRunnerToken>(prompt.ids.begin(), prompt.ids.end()),
        std::move(context), 0};
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    const auto tokens = RenderAndTokenize(request);
    if (!tokens)
      return std::nullopt;
    return tokens->size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& st = Require(state);
    if (!context) {
      st.SetImages(nullptr);
      return;
    }
    const auto* image = dynamic_cast<const NemoImageContext*>(context.get());
    if (image == nullptr)
      throw std::invalid_argument("invalid NemoChonk prompt context");
    st.SetImages(image);
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest&) const override {
    return TextGenerationBackend::InitialOutputState::kAuto;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<nt::TokenId> ids(tokens.begin(), tokens.end());
    return tok_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    auto state = std::make_unique<NemoState>(owner_);
    if (spec_) {
      state->target =
          std::make_unique<nc::NemoChonkTargetExecutor>(*spec_, *state);
      state->verifier = std::make_unique<speculative::SpeculativeVerifier>(
          *state->target,
          std::make_unique<nc::NemoChonkMtpDraftBackend>(*spec_, *state),
          spec_options_);
    }
    return state;
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& st = Require(state);
    if (offset == 0 && st.session().position() != 0)
      st.Renew();
    if (offset != st.session().position())
      throw std::logic_error("NemoChonk prefill offset does not match state");
    if (offset >= prompt.size())
      throw std::logic_error("NemoChonk prefill has no input");
    std::size_t n = std::min({max_input_tokens, prompt.size() - offset,
                              static_cast<std::size_t>(nc::Engine::kPassRows)});
    if (offset + n > max_context_)
      throw std::runtime_error("NemoChonk prompt exceeds the context");
    st.has_logits = false;
    st.pending.reset();
    st.frontiers.clear();
    if (st.session().history().size() != offset) {
      const std::vector<std::int32_t> known(prompt.begin(),
                                            prompt.begin() + offset);
      st.session().SetHistory(known);
    }
    // Layered prefill: the host's decode round runs between block groups
    // without the engine lock (the engine finishes its group before yielding,
    // and decode uses its own scratch).
    std::unique_lock lock(owner_->mutex);
    std::vector<std::size_t> inside;
    const auto find_inside = [&] {
      inside.clear();
      for (const std::size_t mark : st.prefill_marks())
        if (mark > offset && mark < offset + n)
          inside.push_back(mark);
    };
    find_inside();
    if (!inside.empty()) {
      // Captures live in one pass: the step ends where that pass must.
      constexpr auto kMost =
          static_cast<std::size_t>(nc::Engine::kMaxPassCheckpoints);
      if (inside.size() > kMost)
        n = inside[kMost] - offset;
      n = owner_->engine().PrefillPassRows(n);
      find_inside();
    }
    const bool last = offset + n == prompt.size();
    const std::vector<std::int32_t> ids(prompt.begin() + offset,
                                        prompt.begin() + offset + n);
    const nc::PrefillYield yield{
        static_cast<int>(st.prefill_yield_groups()),
        [&] {
          lock.unlock();
          try {
            st.YieldPrefill();
          } catch (...) {
            lock.lock();
            throw;
          }
          lock.lock();
        },
        st.cancelled};
    const nc::PrefillYield* y =
        yield.groups >= 2 || yield.cancelled ? &yield : nullptr;
    try {
      auto& e = owner_->engine();
      if (inside.empty())
        e.Prefill(st.session(), ids, last, y);
      else
        st.frontiers = e.PrefillCapture(st.session(), ids, last, inside,
                                        owner_->snapshot_copier, y);
      HipOk(hipStreamSynchronize(e.stream()), "prefill");
    } catch (...) {
      if (lock.owns_lock())
        lock.unlock();
      st.Invalidate();
      throw;
    }
    st.has_logits = last;
    return {.consumed_tokens = n, .decode_ready = last};
  }

  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t position) const override {
    const std::size_t n =
        std::min({max_input_tokens, prompt.size() - offset,
                  static_cast<std::size_t>(nc::Engine::kPassRows)});
    const std::lock_guard lock(owner_->mutex);
    const auto& e = owner_->engine();
    if (!e.CanCaptureInPass(offset, n, position) || !e.CanPrefillPassRows(n))
      return std::nullopt;
    return SnapshotBytesAt(state, position);
  }
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens, std::size_t position,
      std::unique_ptr<TextRunnerSnapshot>* captured,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& = {})
      const override {
    std::vector<std::size_t> marks(state.prefill_marks().begin(),
                                   state.prefill_marks().end());
    if (!std::ranges::binary_search(marks, position))
      marks.insert(std::ranges::upper_bound(marks, position), position);
    state.SetPrefillMarks(std::move(marks));
    auto step = Prefill(state, prompt, offset, max_input_tokens);
    if (offset + step.consumed_tokens > position) {
      const auto started = std::chrono::steady_clock::now();
      *captured = SnapshotAt(state, position);
      step.checkpoint_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    }
    return step;
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    if (st.pending) {
      auto sel = std::move(*st.pending);
      st.pending.reset();
      return sel;
    }
    if (st.session().position() >= max_context_)
      return {.stop = true, .piece = {}};
    if (!st.has_logits)
      throw std::runtime_error("NemoChonk token selection has no logits");
    const std::lock_guard lock(owner_->mutex);
    return SelectRow(st, sampler, st.session().logits());
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& st = Require(state);
    const std::size_t pos = st.session().position();
    if (pos >= max_context_)
      throw std::runtime_error("NemoChonk context is full");
    const std::int32_t id = static_cast<std::int32_t>(token);
    st.has_logits = false;
    st.frontiers.clear();
    try {
      const std::lock_guard lock(owner_->mutex);
      auto& e = owner_->engine();
      e.Decode(st.session(), std::span<const std::int32_t>(&id, 1), nullptr);
      HipOk(hipStreamSynchronize(e.stream()), "decode");
    } catch (...) {
      st.Invalidate();
      throw;
    }
    st.has_logits = true;
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    auto selection = SelectNext(st, sampler);
    if (!selection.stop)
      st.pending = selection;
    return selection;
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return Require(state).session().position();
  }

private:
  [[nodiscard]] TextDecodeSelection Selection(
      NemoState& st, TextRunnerToken token,
      std::optional<sampling::TokenLogprobs> logprobs) const {
    const bool stop = st.stop_at_eos() && tok_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : PieceOf(token),
            .logprobs = std::move(logprobs)};
  }

  /// A selection from a device logits row (the engine lock held): the device
  /// argmax for greedy requests without logprobs, else the host sampler.
  [[nodiscard]] TextDecodeSelection SelectRow(NemoState& st,
                                              sampling::SamplerState& sampler,
                                              const float* logits) const {
    auto& e = owner_->engine();
    if (sampler.config().temperature == 0.0F && !sampler.config().logprobs) {
      std::int32_t id = -1;
      e.Argmax(logits, 1, argmax_dev_);
      HipOk(hipMemcpyAsync(&id, argmax_dev_, sizeof id, hipMemcpyDeviceToHost,
                           e.stream()),
            "argmax copy");
      HipOk(hipStreamSynchronize(e.stream()), "argmax");
      float value = 0.0F;
      if (id >= 0 && static_cast<std::uint32_t>(id) < nc::Config::kVocab) {
        HipOk(hipMemcpyAsync(&value, logits + id, sizeof value,
                             hipMemcpyDeviceToHost, e.stream()),
              "argmax logit");
        HipOk(hipStreamSynchronize(e.stream()), "argmax logit");
      }
      if (id >= 0 && static_cast<std::size_t>(id) < tok_->VocabSize() &&
          std::isfinite(value) &&
          sampler.CanSelectArgmax(static_cast<tokenization::TokenId>(id)))
        return Selection(st, static_cast<TextRunnerToken>(id), {});
    }
    if (logits == st.session().logits() && st.session().logits_screened())
      e.FullLogits(st.session());
    st.host_logits.resize(nc::Config::kVocab);
    const std::size_t bytes = st.host_logits.size() * sizeof(float);
    if (!st.logits_copier)
      st.logits_copier.emplace(e.stream(), bytes);
    HipOk(st.logits_copier->ToHost(st.host_logits.data(), logits, bytes),
          "logits copy");
    const std::span<const float> host =
        std::span<const float>(st.host_logits)
            .first(std::min<std::size_t>(st.host_logits.size(), tok_->VocabSize()));
    const auto token = static_cast<TextRunnerToken>(sampler.Sample(host));
    return Selection(st, token,
                     sampling::CollectLogprobs(
                         host, static_cast<tokenization::TokenId>(token),
                         sampler.config().logprobs));
  }

  /// The step's first token (SelectNext's), published. False at a stop.
  [[nodiscard]] bool Anchor(NemoState& st, sampling::SamplerState& working,
                            TextDecodeStep& step) const {
    TextDecodeSelection anchor = SelectNext(st, working);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      return false;
    }
    working.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));
    return true;
  }

  /// Tokens the verifier may emit after the first token.
  [[nodiscard]] std::size_t Budget(const NemoState& st,
                                   std::size_t max_tokens) const {
    const std::size_t pos = st.session().position();
    if (pos + 1 >= max_context_)
      return 0;
    return std::min<std::size_t>({max_tokens - 1, max_context_ - pos - 1,
                                  std::numeric_limits<std::uint32_t>::max()});
  }

  /// Publishes the verifier's accepted drafts; its correction becomes the
  /// pending first token of the next step (or this step's stop).
  void Finish(NemoState& st, speculative::SpeculativeVerifier::StepResult result,
              sampling::SamplerState& working, TextDecodeStep& step) const {
    const auto& emitted = result.emitted_tokens;
    for (std::size_t i = 0; i < emitted.size(); ++i) {
      auto logprobs = i < result.logprobs.size()
                          ? std::optional(std::move(result.logprobs[i]))
                          : std::nullopt;
      auto sel = Selection(st, static_cast<TextRunnerToken>(emitted[i]),
                           std::move(logprobs));
      if (sel.stop) {
        step.stop = true;
        step.terminal_logprobs = std::move(sel.logprobs);
        break;
      }
      if (i + 1 == emitted.size()) {
        st.pending = std::move(sel);
        break;
      }
      working.Accept(sel.token);
      step.selections.push_back(std::move(sel));
    }
    step.draft_rounds = result.draft_count > 0 ? 1 : 0;
    step.draft_tokens = result.draft_count;
    step.draft_accepted_tokens = result.accepted_count;
  }

  [[nodiscard]] std::string PieceOf(TextRunnerToken t) const {
    const auto bytes = tok_->TokenBytes(t);
    if (bytes == "[THINK]")
      return "<think>";
    if (bytes == "[/THINK]")
      return "</think>";
    return std::string(bytes);
  }

  std::shared_ptr<NemoOwner> owner_;
  std::unique_ptr<nt::Tokenizer> tok_;
  std::uint32_t max_context_;
  std::string model_id_;
  std::int32_t* argmax_dev_{nullptr};
  std::unique_ptr<nc::NemoChonkVerifyShared> spec_;  // engine with MTP
  speculative::SpeculativeOptions spec_options_;
  std::unique_ptr<nc::vision::Encoder> vision_;

  struct EncodedImage {
    std::uint32_t cols{0};
    std::uint32_t rows{0};
    std::vector<float> features;
    std::vector<std::uint8_t> identity;  ///< sha256 of weights id + pixels.
  };
  mutable std::mutex image_mutex_;
  mutable std::list<std::pair<std::string, std::shared_ptr<const EncodedImage>>>
      image_lru_;
  mutable std::unordered_map<
      std::string,
      decltype(image_lru_)::iterator>
      image_index_;
  mutable std::size_t image_bytes_{0};
  static constexpr std::size_t kImageCacheBytes = std::size_t{512} << 20;

  static bool HasImages(const ChatRequest& request) {
    for (const auto& m : request.messages)
      if (!m.images.empty())
        return true;
    return false;
  }

  /// Decoded RGB8 images in request order.
  [[nodiscard]] std::vector<core::Image> DecodeImages(
      const ChatRequest& request) const {
    if (!vision_)
      throw std::invalid_argument(
          "image input requires the vision projector (--mmproj mmproj-*.gguf)");
    std::vector<core::Image> out;
    for (const auto& m : request.messages)
      for (const auto& image : m.images) {
        if (!image.bytes)
          throw std::invalid_argument("image part has no data");
        out.push_back(core::DecodeImage(*image.bytes));
      }
    return out;
  }

  /// Features of one image, from the LRU when its pixels were seen before.
  [[nodiscard]] std::shared_ptr<const EncodedImage> Encode(
      const core::Image& image) const {
    crypto::Sha256Hasher hasher;
    const std::string& id = vision_->identity();
    hasher.Update({reinterpret_cast<const std::uint8_t*>(id.data()), id.size()});
    const std::uint32_t dims[2] = {image.width, image.height};
    hasher.Update({reinterpret_cast<const std::uint8_t*>(dims), sizeof dims});
    hasher.Update(image.pixels);
    const auto digest = hasher.Finish();
    const std::string key(reinterpret_cast<const char*>(digest.data()),
                          digest.size());
    {
      const std::lock_guard lock(image_mutex_);
      const auto found = image_index_.find(key);
      if (found != image_index_.end()) {
        image_lru_.splice(image_lru_.begin(), image_lru_, found->second);
        return found->second->second;
      }
    }
    const auto pre = nc::vision::Preprocess(image);
    auto out = std::make_shared<EncodedImage>();
    std::string error;
    if (!vision_->Encode(pre, &out->features, &error))
      throw std::runtime_error("NemoChonk vision encode failed: " + error);
    out->cols = pre.cols;
    out->rows = pre.rows;
    out->identity.assign(digest.begin(), digest.end());
    const std::lock_guard lock(image_mutex_);
    if (image_index_.find(key) == image_index_.end()) {
      image_bytes_ += out->features.size() * sizeof(float);
      image_lru_.emplace_front(key, out);
      image_index_[key] = image_lru_.begin();
      while (image_bytes_ > kImageCacheBytes && image_lru_.size() > 1) {
        image_bytes_ -= image_lru_.back().second->features.size() * sizeof(float);
        image_index_.erase(image_lru_.back().first);
        image_lru_.pop_back();
      }
    }
    return out;
  }

  /// The chat template's prompt; `grids` holds one entry per request image.
  [[nodiscard]] nt::PromptTokens BuildPrompt(
      const ChatRequest& request,
      const std::vector<nt::ImageTokens>& grids) const {
    std::vector<nt::Message> messages;
    int next_image = 0;
    for (const auto& m : request.messages) {
      nt::Message out;
      switch (m.role) {
        case tokenization::ChatRole::kSystem:
        case tokenization::ChatRole::kDeveloper:
          out.role = "system";
          break;
        case tokenization::ChatRole::kAssistant:
          out.role = "assistant";
          break;
        case tokenization::ChatRole::kTool:
          out.role = "tool";
          break;
        default:
          out.role = "user";
      }
      if (m.images.empty()) {
        out.content = m.content + m.framing_suffix;
      } else {
        out.content_kind = nt::Message::Content::kParts;
        std::size_t cursor = 0;
        for (const auto& image : m.images) {
          (void)image;
          const std::size_t at = std::min(image.offset, m.content.size());
          if (at > cursor) {
            nt::ContentPart text;
            text.kind = nt::ContentPart::Kind::kText;
            text.text = m.content.substr(cursor, at - cursor);
            out.parts.push_back(std::move(text));
          }
          nt::ContentPart part;
          part.kind = nt::ContentPart::Kind::kImage;
          part.image = next_image++;
          out.parts.push_back(std::move(part));
          cursor = at;
        }
        const std::string rest = m.content.substr(cursor) + m.framing_suffix;
        if (!rest.empty()) {
          nt::ContentPart text;
          text.kind = nt::ContentPart::Kind::kText;
          text.text = rest;
          out.parts.push_back(std::move(text));
        }
      }
      out.reasoning = m.thought;
      out.tool_call_id = m.tool_call_id;
      for (const auto& call : m.tool_calls) {
        nt::ToolCall c;
        c.id = call.id;
        c.name = call.name;
        c.arguments = nt::json::Value::Object();
        for (const auto& a : call.arguments) {
          nt::json::Value v;
          std::string why;
          if (a.is_string || !nt::json::Parse(a.value, &v, &why))
            v = nt::json::Value::String(a.value);
          c.arguments.Set(a.name, std::move(v));
        }
        out.tool_calls.push_back(std::move(c));
      }
      messages.push_back(std::move(out));
    }
    std::vector<nt::json::Value> tools;
    if (request.tool_choice != ChatRequest::ToolChoice::kNone) {
      for (const auto& t : request.tools) {
        nt::json::Value def;
        std::string why;
        if (!nt::json::Parse(t.definition_json, &def, &why))
          throw std::invalid_argument("bad tool definition: " + why);
        if (def.Find("type") == nullptr) {
          nt::json::Value wrapped = nt::json::Value::Object();
          wrapped.Set("type", nt::json::Value::String("function"));
          wrapped.Set("function", std::move(def));
          def = std::move(wrapped);
        }
        tools.push_back(std::move(def));
      }
    }
    nt::RenderOptions options;
    if (const auto effort = EffortName(request.reasoning); !effort.empty())
      options.reasoning_effort = std::string(effort);
    nt::Rendered rendered;
    std::string error;
    if (!nt::RenderChat(messages, tools, options, &rendered, &error))
      throw std::invalid_argument(error);
    nt::PromptTokens prompt;
    if (!nt::Tokenize(*tok_, rendered, grids, &prompt, &error))
      throw std::invalid_argument(error);
    // <s> leads every prompt (Tokenize above renders the template's text).
    return prompt;
  }
};

}  // namespace

std::shared_ptr<TextModelRunner> MakeNemoChonkRunner(
    const std::string& model_path, std::uint32_t max_context,
    std::string* error, const std::string& mtp_model_path,
    std::uint32_t max_drafts, std::uint32_t min_drafts,
    const std::string& vision_model_path, const std::string& kv_cache_quant,
    bool kv_key_4bit, bool kv_value_4bit) {
  try {
    std::string why;
    nc::Engine::KvOptions kv_opts{
        .mode = kv_cache_quant,
        .key_4bit = kv_key_4bit,
        .value_4bit = kv_value_4bit,
    };
    auto engine = nc::Engine::Load(model_path, max_context, &why,
                                   mtp_model_path, {}, kv_opts);
    if (engine == nullptr) {
      SetError(error, "nemochonk: " + why);
      return nullptr;
    }
    auto tok = nt::Tokenizer::CreateFromGguf(engine->reader(), &why);
    if (tok == nullptr) {
      SetError(error, "nemochonk: tokenizer: " + why);
      return nullptr;
    }
    const auto context = static_cast<std::uint32_t>(engine->max_context());
    auto owner = std::make_shared<NemoOwner>(std::move(engine));
    auto runner = std::make_shared<NemoRunner>(
        std::move(owner), std::move(tok), context, "nemochonk-nano-95b-a7b");
    if (!mtp_model_path.empty())
      runner->EnableMtp(max_drafts, min_drafts);
    if (!vision_model_path.empty()) {
      auto encoder = nc::vision::Encoder::Load(vision_model_path, &why);
      if (encoder == nullptr) {
        SetError(error, "nemochonk: vision: " + why);
        return nullptr;
      }
      runner->EnableVision(std::move(encoder));
    }
    return runner;
  } catch (const std::exception& exception) {
    SetError(error, std::string("nemochonk: ") + exception.what());
    return nullptr;
  }
}

core::engine::KvSupport DescribeNemoChonkKvSupport() {
  core::engine::KvSupport kv;
  kv.native_modes = core::engine::kKvAllFive;
  kv.default_fallback = core::engine::KvMode::kK8V4;
  return kv;
}

}  // namespace mbufo::server
#endif  // ENGINE_ENABLE_HIP
