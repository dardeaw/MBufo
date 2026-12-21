// NemoChonk-Nano 95B-A7B text runner: tokenizer + Mistral chat template,
// engine sessions with serial one-token decode. No prefix snapshots, MTP,
// vision or tool-call parsing yet (see docs/models/mistral-5-nano/README.md).
#include <algorithm>
#include <iostream>
#include <array>
#include <memory>
#include <cmath>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/sampling.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/nemochonk/nemochonk_engine.hpp"
#include "src/models/nemochonk/nemochonk_speculative.hpp"
#include "src/models/nemochonk/text/nemochonk_chat_template.hpp"
#include "src/models/nemochonk/text/nemochonk_tokenizer.hpp"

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

private:
  mutable std::unique_ptr<nc::Engine> engine_;
};

class NemoState final : public TextRunnerState, public nc::NemoChonkSlot {
public:
  explicit NemoState(std::shared_ptr<NemoOwner> owner)
      : owner_(std::move(owner)) {
    Renew();
  }
  void Renew() {
    const std::lock_guard lock(owner_->mutex);
    session_.reset();
    session_ = owner_->engine().NewSession();
    has_logits = false;
    pending.reset();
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
  std::unique_ptr<nc::NemoChonkTargetExecutor> target;
  std::unique_ptr<speculative::SpeculativeVerifier> verifier;
  std::vector<float> host_logits;

private:
  std::shared_ptr<NemoOwner> owner_;
  std::unique_ptr<nc::Session> session_;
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

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kMistral;
  }
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return owner_.get();
  }
  /// Several MTP sessions at once: each step is DecodeStep's, and the
  /// sessions' verifications run together (VerifyBatch).
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const override {
    if (!spec_ || decodes.size() < 2)
      return SerialDecodeBatch(decodes);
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
      if (d.max_tokens == 0)
        continue;
      try {
        auto& st = Require(d.state.get());
        if (!Anchor(st, working[i], steps[i]))
          continue;
        const std::size_t budget = Budget(st, d.max_tokens);
        if (budget == 0) {
          Advance(st, steps[i].selections.front().token);
          continue;
        }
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
      const auto group =
          std::span(spec).subspan(g0, std::min(group_width, spec.size() - g0));
      const auto lane_rows = static_cast<std::uint32_t>(
          group.size() <= 4
              ? static_cast<std::size_t>(nc::Engine::kMaxBatchRows) / group.size()
              : 1);
      std::vector<speculative::SpeculativeVerifier::StepRequest> requests;
      for (const std::size_t i : group) {
        auto& st = Require(decodes[i].state.get());
        requests.push_back({*st.verifier, current[i],
                            static_cast<std::uint32_t>(st.session().position()),
                            current[i][0], tok_->eos_id(),
                            std::min(budgets[i], lane_rows), working[i]});
      }
      std::vector<speculative::SpeculativeVerifier::StepResult> results;
      try {
        const std::lock_guard lock(owner_->mutex);
        results = speculative::SpeculativeVerifier::VerifyBatch(requests);
        spec_->SettleAll();
      } catch (...) {
        spec_->Abandon();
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
        Finish(st, std::move(results[k]), working[i], steps[i]);
      }
    }
    for (std::size_t i = 0; i < n; ++i)
      decodes[i].sampler.get().CopyDrawStateFrom(working[i]);
    return steps;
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

  /// One token for each of several sessions in one engine pass (the weights
  /// are read once for all rows; each row is bit-equal to a lone Decode).
  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    constexpr auto kMax = static_cast<std::size_t>(nc::Engine::kMaxDecodeBatch);
    if (advances.size() < 2 || advances.size() > kMax) {
      SerialAdvanceBatch(advances);
      return;
    }
    std::vector<NemoState*> states;
    std::vector<nc::Session*> sessions;
    std::vector<std::int32_t> ids;
    std::vector<std::exception_ptr*> failures;
    const auto fail = [](const TextRunnerAdvance& a) {
      if (a.failure == nullptr)
        throw;
      *a.failure = std::current_exception();
    };
    for (const auto& a : advances) {
      try {
        auto& st = Require(a.state.get());
        const std::size_t pos = st.session().position();
        if (pos >= max_context_)
          throw std::runtime_error("NemoChonk context is full");
        st.has_logits = false;
        states.push_back(&st);
        sessions.push_back(&st.session());
        ids.push_back(static_cast<std::int32_t>(a.token));
        failures.push_back(a.failure);
      } catch (...) {
        fail(a);
      }
    }
    if (sessions.empty())
      return;
    try {
      const std::lock_guard lock(owner_->mutex);
      auto& e = owner_->engine();
      e.DecodeBatch(sessions, ids);
      HipOk(hipStreamSynchronize(e.stream()), "batched decode");
    } catch (...) {
      for (std::size_t i = 0; i < states.size(); ++i) {
        states[i]->Invalidate();
        if (failures[i] == nullptr)
          throw;
        *failures[i] = std::current_exception();
      }
      return;
    }
    for (auto* st : states)
      st->has_logits = true;
  }
  MBUFO_RUNNER_NO_MIXED_BATCH()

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
        owner_, st.session().SaveSnapshot());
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
    const std::lock_guard lock(owner_->mutex);
    HipOk(hipStreamSynchronize(owner_->engine().stream()), "restore sync");
    try {
      st.session().RestoreSnapshot(*snap->snapshot);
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
                    .snapshot = spec_ == nullptr,  // MTP rows/h_last restore untested
                    .fork = spec_ == nullptr,
                    .final_token_advance_required = false,
                    .incremental_text_is_exact = true,
                    .multi_token_decode = spec_ != nullptr,
                    .batched_multi_token_decode = spec_ != nullptr,
                    .batched_multi_token_decode_max_width =
                        spec_ != nullptr
                            ? static_cast<std::size_t>(nc::Engine::kMaxDecodeBatch)
                            : 0,
                    .prefix_reuse = spec_ == nullptr,
                    .mixed_prefill_decode = false,
                    // Prompt passes split into layer groups; the scheduler's
                    // decode round runs between them (the mixed schedule).
                    .layered_prefill = true,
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
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kUnknown);
  }
  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"", "", {}};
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
    std::vector<nt::Message> messages;
    for (const auto& m : request.messages) {
      if (!m.images.empty())
        throw std::invalid_argument("NemoChonk images are not supported yet");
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
      out.content = m.content + m.framing_suffix;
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
    if (!nt::Tokenize(*tok_, rendered, {}, &prompt, &error))
      throw std::invalid_argument(error);
    std::vector<TextRunnerToken> out(prompt.ids.begin(), prompt.ids.end());
    return out;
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
    const std::size_t n = std::min({max_input_tokens, prompt.size() - offset,
                                    static_cast<std::size_t>(nc::Engine::kPassRows)});
    if (offset + n > max_context_)
      throw std::runtime_error("NemoChonk prompt exceeds the context");
    const bool last = offset + n == prompt.size();
    std::vector<std::int32_t> ids(prompt.begin() + offset,
                                  prompt.begin() + offset + n);
    st.has_logits = false;
    st.pending.reset();
    if (st.session().history().size() != offset) {
      const std::vector<std::int32_t> known(prompt.begin(),
                                            prompt.begin() + offset);
      st.session().SetHistory(known);
    }
    // Layered prefill: the host's decode round runs between block groups
    // without the engine lock (the engine finishes its group before yielding,
    // and decode uses its own scratch).
    std::unique_lock lock(owner_->mutex);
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
      e.Prefill(st.session(), ids, last, y);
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

  // Concurrently admitted prompts: every eligible lane takes its next chunk in this one call. Each lane runs the
  // unchanged single-session Prefill (same arithmetic, same layer yield), so this is parity by construction; it
  // wires the interface so one cross-session MoE pass can replace the loop later.
  [[nodiscard]] bool PrefillChunks(
      std::span<TextRunnerPrefillLane> lanes) const override {
    if (lanes.size() < 2)
      throw MixedBatchRefused("NemoChonk multi-prefill needs two lanes");
    std::size_t eligible = 0;
    for (auto& lane : lanes) {
      auto& st = Require(lane.state.get());
      if (lane.offset == st.session().position() && lane.offset < lane.prompt.size() &&
          lane.max_input_tokens != 0)
        ++eligible;
    }
    if (eligible < 2)
      throw MixedBatchRefused("NemoChonk multi-prefill has fewer than two eligible lanes");
    for (auto& lane : lanes) {
      auto& st = Require(lane.state.get());
      if (lane.offset != st.session().position() || lane.offset >= lane.prompt.size() ||
          lane.max_input_tokens == 0)
        continue;
      lane.step = Prefill(lane.state.get(), lane.prompt, lane.offset, lane.max_input_tokens);
      lane.ran = true;
    }
    static const bool trace = std::getenv("MBUFO_MIXED_TRACE") != nullptr;
    if (trace)
      std::cerr << "[nemochonk-multiprefill] lanes=" << eligible << '\n';
    return true;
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
    HipOk(hipMemcpyAsync(st.host_logits.data(), logits,
                         st.host_logits.size() * sizeof(float),
                         hipMemcpyDeviceToHost, e.stream()),
          "logits copy");
    HipOk(hipStreamSynchronize(e.stream()), "logits copy");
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
};

}  // namespace

std::shared_ptr<TextModelRunner> MakeNemoChonkRunner(
    const std::string& model_path, std::uint32_t max_context,
    std::string* error, const std::string& mtp_model_path,
    std::uint32_t max_drafts, std::uint32_t min_drafts) {
  try {
    std::string why;
    auto engine = nc::Engine::Load(model_path, max_context, &why, mtp_model_path);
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
    return runner;
  } catch (const std::exception& exception) {
    SetError(error, std::string("nemochonk: ") + exception.what());
    return nullptr;
  }
}

}  // namespace mbufo::server
#endif  // ENGINE_ENABLE_HIP
