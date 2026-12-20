// NemoChonk-Nano 95B-A7B text runner: tokenizer + Mistral chat template,
// engine sessions with serial one-token decode. No prefix snapshots, MTP,
// vision or tool-call parsing yet (see docs/models/nemochonk-nano/README.md).
#include <algorithm>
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
#include "src/models/nemochonk/nemochonk_engine.hpp"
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

class NemoState final : public TextRunnerState {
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
  [[nodiscard]] nc::Session& session() const { return *session_; }
  bool has_logits{false};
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

class NemoRunner final : public HipTextModelRunner {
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

  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return owner_.get();
  }
  MBUFO_RUNNER_SERIAL_DECODE_BATCH()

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

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {.model_id = model_id_,
            .state_abi = std::string(kStateAbi),
            .max_context = max_context_,
            .capabilities =
                TextRunnerCapabilities{
                    .incremental_prefill = true,
                    .snapshot = false,
                    .fork = false,
                    .final_token_advance_required = false,
                    .incremental_text_is_exact = true,
                    .multi_token_decode = false,
                    .batched_multi_token_decode = false,
                    .batched_multi_token_decode_max_width = 0,
                    .prefix_reuse = false,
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
    return std::make_unique<NemoState>(owner_);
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

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = Require(state);
    if (st.session().position() >= max_context_)
      return {.stop = true, .piece = {}};
    if (!st.has_logits)
      throw std::runtime_error("NemoChonk token selection has no logits");
    const std::lock_guard lock(owner_->mutex);
    auto& e = owner_->engine();
    const float* logits = st.session().logits();
    if (st.session().logits_screened())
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
    auto logprobs = sampling::CollectLogprobs(
        host, static_cast<sampling::TokenId>(token), sampler.config().logprobs);
    const bool stop = st.stop_at_eos() && tok_->IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : PieceOf(token),
            .logprobs = std::move(logprobs)};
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
    return SelectNext(state, sampler);
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return Require(state).session().position();
  }

private:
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
};

}  // namespace

std::shared_ptr<TextModelRunner> MakeNemoChonkRunner(
    const std::string& model_path, std::uint32_t max_context,
    std::string* error) {
  try {
    std::string why;
    auto engine = nc::Engine::Load(model_path, max_context, &why);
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
    return std::make_shared<NemoRunner>(std::move(owner), std::move(tok),
                                        context, "nemochonk-nano-95b-a7b");
  } catch (const std::exception& exception) {
    SetError(error, std::string("nemochonk: ") + exception.what());
    return nullptr;
  }
}

}  // namespace mbufo::server
#endif  // ENGINE_ENABLE_HIP
