#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <hip/hip_runtime_api.h>

#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"
#include "src/models/flint/continuation_adapter.hpp"
#include "src/models/flint/contract_descriptors.hpp"
#include "src/models/flint/engine.hpp"
#include "src/models/glimmer/draft_engine.hpp"

namespace mbufo::server {
namespace {

using FlintModel = models::flint::Model;
using FlintSession = models::flint::Session;
constexpr std::string_view kFlintStateAbi = "mbufo.flint.state.v1";

class FlintDecodeKernel final
    : public core::compute::flash_sink::IFlashDecodeKernel {
 public:
  [[nodiscard]] bool Decode(
      const core::compute::flash_sink::FlashDecodeArgs& args) const override {
    return core::compute::flash_sink::FlashSinkDecodeKernelSingleton().Decode(
        args);
  }
  [[nodiscard]] std::string_view Name() const override {
    return "flint_hybrid_swa_nope_sink";
  }
};

const FlintDecodeKernel& DecodeKernel() {
  static const FlintDecodeKernel kKernel;
  return kKernel;
}

std::string ReplaceAll(std::string s, std::string_view from,
                       std::string_view to) {
  std::size_t pos = 0;
  while ((pos = s.find(from, pos)) != std::string::npos) {
    s.replace(pos, from.size(), to);
    pos += to.size();
  }
  return s;
}

// Mirrors flint_text() macro from unsloth/flint-v1.1-GGUF chat template.
std::string EscapeFlintText(std::string_view text) {
  std::string s(text);
  std::erase(s, '\0');
  s = ReplaceAll(std::move(s), "<think>", "");
  s = ReplaceAll(std::move(s), "</think>", "");
  s = ReplaceAll(std::move(s), "<|begin_of_text|>", "&lt;|begin_of_text|&gt;");
  s = ReplaceAll(std::move(s), "<|end_of_text|>", "&lt;|end_of_text|&gt;");
  s = ReplaceAll(std::move(s), "<|system|>", "&lt;|system|&gt;");
  s = ReplaceAll(std::move(s), "<|developer|>", "&lt;|developer|&gt;");
  s = ReplaceAll(std::move(s), "<|user|>", "&lt;|user|&gt;");
  s = ReplaceAll(std::move(s), "<|assistant|>", "&lt;|assistant|&gt;");
  s = ReplaceAll(std::move(s), "<|observation|>", "&lt;|observation|&gt;");
  return s;
}

std::string RenderToolPreamble(const ChatRequest& request) {
  if (request.tools.empty() ||
      request.tool_choice == ChatRequest::ToolChoice::kNone) {
    return {};
  }
  std::string out;
  out += "<|system|>\n# Tools\n\n";
  out += "You may call one or more functions to assist with the user query.\n\n";
  out += "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
  for (const auto& tool : request.tools) {
    if (!tool.definition_json.empty()) {
      try {
        auto parsed = json::parse(tool.definition_json);
        if (parsed.is_object()) {
          if (const auto* fn = parsed.find("function"); fn != nullptr) {
            out += fn->dump();
          } else {
            out += parsed.dump();
          }
          out += '\n';
          continue;
        }
      } catch (const std::exception&) {
      }
    }
    json::Value fn = json::Value::object();
    fn["name"] = tool.name;
    if (!tool.description.empty()) fn["description"] = tool.description;
    if (!tool.parameters_json.empty()) {
      try {
        fn["parameters"] = json::parse(tool.parameters_json);
      } catch (const std::exception&) {
        fn["parameters"] = json::Value::object();
      }
    } else {
      fn["parameters"] = json::Value::object();
    }
    out += fn.dump();
    out += '\n';
  }
  out += "</tools>\n\n";
  out += "For each function call, output the function name and arguments within the following XML format:\n";
  out += "<tool_call>{function-name}<arg_key>{arg-key-1}</arg_key><arg_value>{arg-value-1}</arg_value>...</tool_call>\n";
  return out;
}

std::string FlintRenderPrompt(const ChatRequest& request) {
  const std::string preamble = RenderToolPreamble(request);
  bool tools_pending = true;
  std::string out;
  for (const auto& m : request.messages) {
    if (tools_pending && m.role != tokenization::ChatRole::kSystem) {
      out += preamble;
      tools_pending = false;
    }
    switch (m.role) {
      case tokenization::ChatRole::kSystem:
        out += "<|system|>";
        out += EscapeFlintText(m.content);
        break;
      case tokenization::ChatRole::kDeveloper:
        out += "<|developer|>";
        out += EscapeFlintText(m.content);
        break;
      case tokenization::ChatRole::kUser:
        out += "<|user|>";
        out += EscapeFlintText(m.content);
        break;
      case tokenization::ChatRole::kAssistant:
        out += "<|assistant|>";
        if (!m.thought.empty()) {
          out += "<think>";
          out += m.thought;
          out += "</think>";
        }
        if (!m.content.empty()) {
          out += m.content;
        }
        for (const auto& tc : m.tool_calls) {
          out += "<tool_call>";
          out += tc.name;
          for (const auto& arg : tc.arguments) {
            out += "<arg_key>";
            out += arg.name;
            out += "</arg_key><arg_value>";
            out += arg.value;
            out += "</arg_value>";
          }
          out += "</tool_call>";
        }
        break;
      case tokenization::ChatRole::kTool:
        out += "<|observation|><tool_response>";
        out += EscapeFlintText(m.content);
        out += "</tool_response>";
        break;
    }
  }
  if (tools_pending) {
    out += preamble;
  }
  out += "<|assistant|>";
  return out;
}

class FlintTextRunnerState final : public TextRunnerState {
 public:
  FlintTextRunnerState(
      FlintSession& session, cache::Adapter& adapter, cache::Slot& slot,
      std::shared_ptr<models::glimmer::draft::DraftModel> draft_model = {},
      std::vector<std::uint32_t> draft_taps = {})
      : session_(&session),
        adapter_(&adapter),
        slot_(&slot),
        draft_model_(std::move(draft_model)),
        draft_taps_(std::move(draft_taps)) {
    if (draft_model_ != nullptr) {
      std::string err;
      draft_session_ = draft_model_->CreateSession(&err);
      if (draft_session_ != nullptr) {
        feat_width_ = static_cast<std::uint32_t>(draft_taps_.size()) *
                      draft_model_->HiddenSize();
        const std::uint32_t win = draft_model_->SlidingWindow();
        draft_window_rows_ = win == 0 ? 4096U : (win + 64U);
      }
    }
  }

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    ResetDraft();
  }
  void ResetDraft() noexcept {
    draft_primed_ = false;
    speculative_pending_ = false;
    pending_token_ = 0;
    tail_feats_.clear();
    prime_feats_.clear();
    prime_start_pos_ = 0;
    prime_end_pos_ = 0;
    draft_drafted_ = 0;
    draft_accepted_ = 0;
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    is_cancelled_ = check;
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {.per_request_state_bytes = session_->AllocatedBytes(),
            .temporary_scratch_bytes = 0};
  }

  [[nodiscard]] FlintSession& session() const noexcept { return *session_; }
  [[nodiscard]] models::flint::ContinuationAdapter& adapter() const {
    return dynamic_cast<models::flint::ContinuationAdapter&>(*adapter_);
  }
  [[nodiscard]] cache::Slot& slot() const noexcept { return *slot_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] bool stop_at_eos() const noexcept { return stop_at_eos_; }
  void set_stop_at_eos(bool stop) noexcept { stop_at_eos_ = stop; }

  [[nodiscard]] models::glimmer::draft::DraftSession* draft_session()
      const noexcept {
    return draft_session_.get();
  }
  [[nodiscard]] const std::vector<std::uint32_t>& draft_taps() const noexcept {
    return draft_taps_;
  }
  [[nodiscard]] std::uint32_t feat_width() const noexcept { return feat_width_; }
  [[nodiscard]] std::uint32_t draft_window_rows() const noexcept {
    return draft_window_rows_;
  }
  [[nodiscard]] bool draft_primed() const noexcept { return draft_primed_; }
  void set_draft_primed(bool v) noexcept { draft_primed_ = v; }
  [[nodiscard]] bool speculative_pending() const noexcept {
    return speculative_pending_;
  }
  void set_speculative_pending(bool v) noexcept { speculative_pending_ = v; }
  [[nodiscard]] std::int32_t pending_token() const noexcept {
    return pending_token_;
  }
  void set_pending_token(std::int32_t t) noexcept { pending_token_ = t; }
  [[nodiscard]] std::vector<float>& tail_feats() noexcept { return tail_feats_; }
  [[nodiscard]] std::vector<float>& prime_feats() noexcept {
    return prime_feats_;
  }
  [[nodiscard]] std::uint32_t prime_start_pos() const noexcept {
    return prime_start_pos_;
  }
  [[nodiscard]] std::uint32_t prime_end_pos() const noexcept {
    return prime_end_pos_;
  }
  void set_prime_range(std::uint32_t s, std::uint32_t e) noexcept {
    prime_start_pos_ = s;
    prime_end_pos_ = e;
  }
  [[nodiscard]] std::uint64_t draft_drafted() const noexcept {
    return draft_drafted_;
  }
  [[nodiscard]] std::uint64_t draft_accepted() const noexcept {
    return draft_accepted_;
  }
  void add_draft_stats(std::uint64_t d, std::uint64_t a) noexcept {
    draft_drafted_ += d;
    draft_accepted_ += a;
  }

 private:
  FlintSession* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::size_t position_{0};
  bool stop_at_eos_{true};
  CancellationCheck is_cancelled_;

  std::shared_ptr<models::glimmer::draft::DraftModel> draft_model_;
  std::unique_ptr<models::glimmer::draft::DraftSession> draft_session_;
  std::vector<std::uint32_t> draft_taps_;
  std::uint32_t feat_width_{0};
  std::uint32_t draft_window_rows_{2112};
  bool draft_primed_{false};
  bool speculative_pending_{false};
  std::int32_t pending_token_{0};
  std::vector<float> tail_feats_;
  std::vector<float> prime_feats_;
  std::uint32_t prime_start_pos_{0};
  std::uint32_t prime_end_pos_{0};
  std::uint64_t draft_drafted_{0};
  std::uint64_t draft_accepted_{0};
};

FlintTextRunnerState& RequireFlintState(TextRunnerState& state) {
  auto* st = dynamic_cast<FlintTextRunnerState*>(&state);
  if (st == nullptr) {
    throw std::logic_error("text runner state is not Flint");
  }
  return *st;
}

const FlintTextRunnerState& RequireFlintState(const TextRunnerState& state) {
  const auto* st = dynamic_cast<const FlintTextRunnerState*>(&state);
  if (st == nullptr) {
    throw std::logic_error("text runner state is not Flint");
  }
  return *st;
}

std::vector<std::int32_t> ToEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> out;
  out.reserve(tokens.size());
  for (const auto t : tokens) {
    out.push_back(static_cast<std::int32_t>(t));
  }
  return out;
}

class FlintTextRunner final : public HipTextModelRunner {
 public:
  FlintTextRunner(
      std::shared_ptr<FlintModel> model, std::uint32_t max_context,
      std::shared_ptr<models::glimmer::draft::DraftModel> draft_model = {},
      std::uint32_t max_draft_tokens = 0)
      : model_(std::move(model)),
        max_context_(max_context),
        draft_model_(std::move(draft_model)),
        batched_decode_(*this),
        batched_advance_(*this),
        mixed_batch_(*this) {
    if (draft_model_ != nullptr) {
      const std::uint32_t n_layers = model_->weights().config.num_layers;
      for (const std::uint32_t encoded : draft_model_->TargetLayerIds()) {
        if (encoded > 0 && encoded <= n_layers) {
          draft_taps_.push_back(encoded - 1U);
        }
      }
      if (draft_taps_.size() != draft_model_->TargetLayerIds().size()) {
        draft_model_.reset();
        draft_taps_.clear();
      } else {
        const std::uint32_t cap =
            draft_model_->BlockSize() > 1 ? draft_model_->BlockSize() - 1U : 7U;
        max_draft_tokens_ =
            max_draft_tokens == 0 ? cap : std::min(max_draft_tokens, cap);
        max_draft_tokens_ =
            std::min<std::uint32_t>(max_draft_tokens_, FlintSession::kMaxVerify - 1U);
      }
    }
    std::ostringstream identity;
    identity << "schema=mbufo-process-text-continuation-v1\n"
             << "engine=flint\n"
             << "model_instance=" << model_.get() << '\n'
             << "context_tokens=" << max_context_ << '\n'
             << "kv_mode=" << model_->KvModeTag() << '\n';
    const auto canonical = identity.str();
    component_identity_.assign(canonical.begin(), canonical.end());
  }

  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }

  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return DecodeKernel();
  }

  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return draft_model_ != nullptr ? &batched_decode_ : nullptr;
  }

  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }

  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return &mixed_batch_;
  }

  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kFlint;
  }

  [[nodiscard]] bool UsesComponentCache() const override { return true; }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    return CreateHipComponentCacheResources(
        std::make_unique<models::flint::ContinuationAdapter>(
            model_, max_context_, component_identity_),
        ledger);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& flint_adapter =
        dynamic_cast<models::flint::ContinuationAdapter&>(adapter);
    return std::make_unique<FlintTextRunnerState>(
        flint_adapter.GetSession(slot), adapter, slot, draft_model_,
        draft_taps_);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& st = RequireFlintState(state);
    const std::uint32_t len = st.session().Length();
    const std::uint32_t pos = static_cast<std::uint32_t>(position);
    if (len != pos) {
      if (st.speculative_pending() && len + 1U == pos) {
        st.set_position(position);
        return;
      }
      throw std::logic_error("Flint component state position differs");
    }
    if (st.speculative_pending()) {
      st.set_speculative_pending(false);
      st.set_draft_primed(false);
    }
    st.set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kFlintStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = (draft_model_ != nullptr),
                .batched_multi_token_decode = (draft_model_ != nullptr),
                .batched_multi_token_decode_max_width =
                    (draft_model_ != nullptr) ? 8U : 0U,
                .prefix_reuse = true,
                .mixed_prefill_decode = true,
            },
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= 8; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(), [this](std::uint32_t id) {
          const auto& tok = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tok.DecodeTokenCopy(id),
              model_->IsStopToken(static_cast<std::int32_t>(id))};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->VocabSize();
  }

  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kFlint);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::flint::DescribeAttentionGeometry(*model_),
        models::flint::DescribeAttentionKernels(),
        models::flint::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    const auto moe_geom = models::flint::DescribeMoeGeometry(*model_);
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "flint";
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    d.moe = moe_geom.moe_layers > 0;
    if (d.moe) {
      d.moe_geometry = moe_geom;
      d.moe_kernels = models::flint::DescribeMoeKernels();
    }
    d.continuation = models::flint::DescribeContinuation();
    return d;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> out;
    for (const std::int32_t id : model_->Tokenize(text, /*add_bos=*/false)) {
      out.push_back(static_cast<TextRunnerToken>(id));
    }
    return out;
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    std::vector<TextRunnerToken> out;
    for (const std::int32_t id : model_->TokenizeControl(text)) {
      out.push_back(static_cast<TextRunnerToken>(id));
    }
    return out;
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    const std::string prompt = FlintRenderPrompt(request);
    if (prompt.empty()) return std::nullopt;
    return Tokenize(prompt);
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    const bool disabled =
        request.reasoning.enabled.has_value() && !*request.reasoning.enabled;
    return disabled ? TextGenerationBackend::InitialOutputState::kContent
                    : TextGenerationBackend::InitialOutputState::kReasoning;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<std::int32_t> ids;
    ids.reserve(tokens.size());
    for (const auto t : tokens) {
      ids.push_back(static_cast<std::int32_t>(t));
    }
    return model_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error(
        "Flint execution slots are owned by the component cache");
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    const auto& st = RequireFlintState(state);
    if (st.position() != prefix.size()) {
      throw std::logic_error(
          "Flint reused prefix does not match checkpoint");
    }
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& st = RequireFlintState(state);
    if (offset == 0) {
      if (st.position() != 0 && !st.adapter().Invalidate(st.slot())) {
        throw std::runtime_error("Flint failed to reset component slot");
      }
      st.set_position(0);
      st.ResetDraft();
    } else if (offset != st.position()) {
      throw std::logic_error(
          "Flint prefill offset does not match retained state");
    }
    const std::size_t remain =
        prompt.size() > offset ? prompt.size() - offset : 0;
    if (remain == 0) {
      return {.consumed_tokens = 0, .decode_ready = true};
    }
    const std::size_t chunk_len = std::min({
        remain,
        max_input_tokens > 0 ? max_input_tokens : remain,
        FlintSession::MaxChunkTokens(),
    });
    const auto ids = ToEngineTokens(prompt.subspan(offset, chunk_len));
    std::string err;
    const bool decode_ready = (offset + chunk_len) >= prompt.size();
    auto* ds = st.draft_session();
    if (ds != nullptr && !st.draft_taps().empty()) {
      const auto& taps = st.draft_taps();
      const std::uint32_t hidden = model_->weights().config.hidden_size;
      const std::uint32_t fw = st.feat_width();
      const std::uint32_t win = st.draft_window_rows();
      const std::uint32_t keep_rows = std::min<std::uint32_t>(
          static_cast<std::uint32_t>(chunk_len), win);
      const std::uint32_t keep_off =
          static_cast<std::uint32_t>(chunk_len) - keep_rows;
      std::vector<float> chunk_fused(static_cast<std::size_t>(keep_rows) * fw);
      FlintSession::TapSink sink;
      sink.layers = taps;
      sink.fn = [&](std::uint32_t layer, const float* d_rows,
                    std::uint32_t n_toks, std::uint32_t) {
        if (n_toks != chunk_len) return;
        for (std::size_t s = 0; s < taps.size(); ++s) {
          if (taps[s] != layer) continue;
          std::vector<float> host(static_cast<std::size_t>(keep_rows) * hidden);
          const hipStream_t s_tap = st.session().Stream();
          (void)hipMemcpyAsync(host.data(),
                               d_rows + static_cast<std::size_t>(keep_off) * hidden,
                               host.size() * sizeof(float),
                               hipMemcpyDeviceToHost, s_tap);
          (void)hipStreamSynchronize(s_tap);
          for (std::uint32_t r = 0; r < keep_rows; ++r) {
            std::memcpy(chunk_fused.data() + static_cast<std::size_t>(r) * fw +
                            s * hidden,
                        host.data() + static_cast<std::size_t>(r) * hidden,
                        hidden * sizeof(float));
          }
          break;
        }
      };
      if (!st.session().ForwardWithTaps(
              ids, static_cast<std::uint32_t>(offset), &sink, &err)) {
        throw std::runtime_error("Flint prefill failed: " + err);
      }
      auto& pf = st.prime_feats();
      const std::uint32_t c_start = static_cast<std::uint32_t>(offset) + keep_off;
      const std::uint32_t c_end = static_cast<std::uint32_t>(offset + chunk_len);
      if (keep_rows >= win || pf.empty() || st.prime_end_pos() != c_start) {
        pf = std::move(chunk_fused);
        st.set_prime_range(c_start, c_end);
      } else {
        pf.insert(pf.end(), chunk_fused.begin(), chunk_fused.end());
        const std::size_t total_rows = pf.size() / fw;
        if (total_rows > win) {
          const std::size_t drop = total_rows - win;
          pf.erase(pf.begin(), pf.begin() + static_cast<std::ptrdiff_t>(drop * fw));
          st.set_prime_range(st.prime_start_pos() + static_cast<std::uint32_t>(drop),
                             c_end);
        } else {
          st.set_prime_range(st.prime_start_pos(), c_end);
        }
      }
      if (decode_ready && st.prime_end_pos() == prompt.size() && !pf.empty()) {
        const auto rows = static_cast<std::uint32_t>(pf.size() / fw);
        std::string derr;
        if (ds->PrimeRows(pf, rows, st.prime_start_pos(), &derr)) {
          st.tail_feats().assign(pf.end() - fw, pf.end());
          st.set_draft_primed(true);
        } else {
          st.set_draft_primed(false);
        }
        pf.clear();
      }
    } else {
      if (!st.session().Forward(ids, static_cast<std::uint32_t>(offset), &err)) {
        throw std::runtime_error("Flint prefill failed: " + err);
      }
    }
    st.set_position(offset + chunk_len);
    return {.consumed_tokens = chunk_len, .decode_ready = decode_ready};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = RequireFlintState(state);
    if (st.speculative_pending()) {
      std::string err;
      if (!st.session().Evaluate(st.pending_token(), &err)) {
        throw std::runtime_error("Flint flush pending failed: " + err);
      }
      st.set_speculative_pending(false);
      st.set_draft_primed(false);
      st.set_position(st.session().Length());
    }
    if (st.position() >= max_context_) {
      return {.stop = true, .piece = {}};
    }
    const auto logits = st.session().Logits();
    const auto token = sampler.Sample(logits);
    const std::int32_t tok_i32 = static_cast<std::int32_t>(token);
    const bool stop = st.stop_at_eos() && model_->IsStopToken(tok_i32);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{}
                          : model_->Decode(std::span<const std::int32_t>{&tok_i32, 1}),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& st = RequireFlintState(state);
    std::string err;
    if (!st.session().Evaluate(static_cast<std::int32_t>(token), &err)) {
      throw std::runtime_error("Flint advance failed: " + err);
    }
    st.set_position(st.position() + 1);
  }

  [[nodiscard]] bool SupportsConstrainedSpeculative() const noexcept override {
    return draft_model_ != nullptr;
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "Flint decode step budget must be at least one token");
    }
    auto& st = RequireFlintState(state);
    auto* ds = st.draft_session();
    const bool can_spec = draft_model_ != nullptr && ds != nullptr &&
                          st.draft_primed() &&
                          !sampler.ForcedToken().has_value() &&
                          !sampler.NeedsConstraintMask();
    if (!can_spec) {
      if (st.speculative_pending()) {
        std::string err;
        if (!st.session().Evaluate(st.pending_token(), &err)) {
          throw std::runtime_error("Flint flush pending failed: " + err);
        }
        st.set_speculative_pending(false);
        st.set_draft_primed(false);
      }
      return DecodeSingleStep(state, sampler);
    }

    TextDecodeStep result;
    if (st.position() >= max_context_) {
      result.stop = true;
      return result;
    }

    auto emit_token = [&](std::int32_t tok) {
      if (result.stop) return;
      if (st.stop_at_eos() && model_->IsStopToken(tok)) {
        result.stop = true;
        return;
      }
      result.selections.push_back(TextDecodeSelection{
          .stop = false,
          .token = static_cast<TextRunnerToken>(tok),
          .piece = model_->Decode(std::span<const std::int32_t>{&tok, 1}),
          .logprobs = std::nullopt});
    };

    if (!st.speculative_pending()) {
      const auto first_tok =
          static_cast<std::int32_t>(sampler.Sample(st.session().Logits()));
      emit_token(first_tok);
      if (result.stop) {
        std::string err;
        (void)st.session().Evaluate(first_tok, &err);
        st.set_position(st.session().Length());
      } else {
        st.set_pending_token(first_tok);
        st.set_speculative_pending(true);
        st.set_position(st.session().Length() + 1);
      }
      return result;
    }

    const std::uint32_t L = st.session().Length();
    const std::int32_t pending = st.pending_token();
    if (L == 0 || L + 1 >= max_context_ || ds->Length() != L) {
      std::string err;
      if (!st.session().Evaluate(pending, &err)) {
        throw std::runtime_error("Flint pending advance failed: " + err);
      }
      st.set_speculative_pending(false);
      st.set_draft_primed(false);
      return DecodeSingleStep(state, sampler);
    }

    const std::uint32_t k = std::min<std::uint32_t>({
        max_draft_tokens_,
        FlintSession::kMaxVerify - 1U,
        max_context_ - L - 1U,
        max_tokens > 1 ? static_cast<std::uint32_t>(max_tokens - 1) : 0U,
    });
    if (k == 0) {
      std::string err;
      if (!st.session().Evaluate(pending, &err)) {
        throw std::runtime_error("Flint decode failed: " + err);
      }
      st.set_speculative_pending(false);
      st.set_draft_primed(false);
      const auto tok =
          static_cast<std::int32_t>(sampler.Sample(st.session().Logits()));
      emit_token(tok);
      st.set_position(st.session().Length());
      return result;
    }

    models::glimmer::draft::DraftSession::BlockLane lane;
    lane.session = ds;
    lane.anchor = pending;
    lane.start_pos = L;
    lane.count = k;
    std::string derr;
    if (!models::glimmer::draft::DraftSession::ProposeBlocks({&lane, 1}, &derr) ||
        lane.tokens.empty()) {
      std::string err;
      if (!st.session().Evaluate(pending, &err)) {
        throw std::runtime_error("Flint fallback decode failed: " + err);
      }
      st.set_speculative_pending(false);
      st.set_draft_primed(false);
      const auto tok =
          static_cast<std::int32_t>(sampler.Sample(st.session().Logits()));
      emit_token(tok);
      st.set_position(st.session().Length());
      return result;
    }
    const auto drafted_n = static_cast<std::uint32_t>(lane.tokens.size());
    const std::uint32_t v_rows = drafted_n + 1U;
    std::vector<std::int32_t> vtoks;
    vtoks.reserve(v_rows);
    vtoks.push_back(pending);
    for (std::uint32_t i = 0; i < drafted_n; ++i) vtoks.push_back(lane.tokens[i]);

    const auto& taps = st.draft_taps();
    const std::uint32_t hidden = model_->weights().config.hidden_size;
    const std::uint32_t fw = st.feat_width();
    std::vector<float> verify_raw(taps.size() * static_cast<std::size_t>(v_rows) * hidden);
    std::vector<float> verify_fused(static_cast<std::size_t>(v_rows) * fw);
    FlintSession::TapSink sink;
    sink.layers = taps;
    sink.fn = [&](std::uint32_t layer, const float* d_rows,
                  std::uint32_t n_toks, std::uint32_t) {
      if (n_toks != v_rows) return;
      for (std::size_t s = 0; s < taps.size(); ++s) {
        if (taps[s] != layer) continue;
        float* dst = verify_raw.data() +
                     s * static_cast<std::size_t>(v_rows) * hidden;
        (void)hipMemcpyAsync(
            dst, d_rows, static_cast<std::size_t>(v_rows) * hidden * sizeof(float),
            hipMemcpyDeviceToHost, st.session().Stream());
        break;
      }
    };

    std::vector<std::int32_t> vbest;
    std::string verr;
    if (!st.session().Verify(vtoks, L, vbest, &verr, &sink)) {
      throw std::runtime_error("Flint verify failed: " + verr);
    }
    for (std::size_t s = 0; s < taps.size(); ++s) {
      const float* src =
          verify_raw.data() + s * static_cast<std::size_t>(v_rows) * hidden;
      for (std::uint32_t r = 0; r < v_rows; ++r) {
        std::memcpy(verify_fused.data() + static_cast<std::size_t>(r) * fw +
                        s * hidden,
                    src + static_cast<std::size_t>(r) * hidden,
                    hidden * sizeof(float));
      }
    }

    sampling::SamplerState working = sampler;
    const bool plain_greedy = !sampler.config().uses_random_sampling() &&
                              !sampler.config().penalties_enabled();
    const std::size_t vocab = model_->VocabSize();
    std::vector<float> row_host;
    auto choose = [&](std::uint32_t row_idx) -> std::int32_t {
      if (plain_greedy && !working.NeedsConstraintMask()) return vbest[row_idx];
      row_host.resize(vocab);
      const hipStream_t s_tap = st.session().Stream();
      if (hipMemcpyAsync(row_host.data(),
                         st.session().VerifyLogitsDevice() +
                             static_cast<std::size_t>(row_idx) * vocab,
                         vocab * sizeof(float), hipMemcpyDeviceToHost,
                         s_tap) != hipSuccess ||
          hipStreamSynchronize(s_tap) != hipSuccess) {
        throw std::runtime_error("Flint verify logit copy failed");
      }
      return static_cast<std::int32_t>(working.Sample(row_host));
    };

    std::uint32_t accepted = 0;
    std::int32_t bonus = 0;
    for (std::uint32_t i = 0; i < drafted_n; ++i) {
      const std::int32_t picked = choose(i);
      if (picked == lane.tokens[i]) {
        working.Accept(static_cast<sampling::TokenId>(picked));
        ++accepted;
      } else {
        bonus = picked;
        break;
      }
    }
    if (accepted == drafted_n) {
      bonus = choose(drafted_n);
    }
    sampler.CopyDrawStateFrom(working);

    st.add_draft_stats(drafted_n, accepted);
    result.draft_rounds = 1;
    result.draft_tokens = drafted_n;
    result.draft_accepted_tokens = accepted;

    for (std::uint32_t i = 0; i < accepted; ++i) {
      emit_token(lane.tokens[i]);
    }
    emit_token(bonus);

    const std::uint32_t commit_rows = accepted + 1U;
    st.session().TruncateTo(L + commit_rows);

    if (result.stop) {
      const std::uint32_t visible =
          L + 1U + static_cast<std::uint32_t>(result.selections.size());
      if (visible < st.session().Length()) {
        st.session().TruncateTo(visible);
      }
      st.set_speculative_pending(false);
      st.set_draft_primed(false);
      st.set_position(st.session().Length());
      return result;
    }

    // Replace the draft block at L with true verified target features.
    if (ds->Rewind(L, &derr)) {
      if (ds->PrimeRows(verify_fused, commit_rows, L, &derr)) {
        st.tail_feats().assign(
            verify_fused.begin() +
                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(accepted) * fw),
            verify_fused.begin() +
                static_cast<std::ptrdiff_t>(static_cast<std::size_t>(commit_rows) * fw));
      } else {
        st.set_draft_primed(false);
      }
    } else {
      st.set_draft_primed(false);
    }

    st.set_pending_token(bonus);
    st.set_speculative_pending(true);
    st.set_position(L + commit_rows + 1U);
    return result;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireFlintState(state).position();
  }

 private:
  class BatchedDecodeOp final : public BatchedDecodeCapable {
   public:
    explicit BatchedDecodeOp(const FlintTextRunner& owner) : owner_(owner) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 8; }
    [[nodiscard]] bool TrySpeculativeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const {
      const std::size_t n = decodes.size();
      if (owner_.draft_model_ == nullptr || n < 2 ||
          n > FlintSession::kMaxVerify) {
        return false;
      }
      struct SpecLane {
        std::size_t lane_idx{0};
        FlintTextRunnerState* st{nullptr};
        models::glimmer::draft::DraftSession* ds{nullptr};
        std::uint32_t L{0};
        std::int32_t pending{0};
        std::uint32_t k{0};
        std::vector<std::int32_t> vtoks;
        std::vector<float> verify_raw;
        FlintSession::TapSink sink;
      };
      std::vector<std::size_t> first_lanes;
      std::vector<SpecLane> spec_lanes;
      first_lanes.reserve(n);
      spec_lanes.reserve(n);

      for (std::size_t i = 0; i < n; ++i) {
        auto& st = RequireFlintState(decodes[i].state.get());
        auto* ds = st.draft_session();
        auto& sampler = decodes[i].sampler.get();
        if (decodes[i].max_tokens == 0 || ds == nullptr || !st.draft_primed() ||
            st.position() >= owner_.max_context_ ||
            sampler.ForcedToken().has_value() ||
            sampler.config().constraint != nullptr ||
            sampler.NeedsConstraintMask() ||
            sampler.config().logprobs.has_value()) {
          return false;
        }
        const std::uint32_t L = st.session().Length();
        if (L == 0 || L + 1 >= owner_.max_context_ || ds->Length() != L) {
          return false;
        }
        if (st.speculative_pending()) {
          spec_lanes.push_back(SpecLane{
              .lane_idx = i,
              .st = &st,
              .ds = ds,
              .L = L,
              .pending = st.pending_token(),
          });
        } else {
          if (st.session().Logits().empty()) return false;
          first_lanes.push_back(i);
        }
      }

      const std::uint32_t spec_n = static_cast<std::uint32_t>(spec_lanes.size());
      if (spec_n > 0) {
        // Keep 2-lane speculative verify within total_rows <= 8 so it stays on
        // the fused MoeVerifyQ4KQ5KUnique kernel (~33 ms/round vs ~57 ms on
        // RoutedF16PairGemm at n=16). Higher concurrency amortizes the tiled
        // MoE path and benefits from the full draft width.
        const std::uint32_t unique_cap =
            (spec_n == 2U) ? (FlintSession::kMaxVerify / 2U - 1U)
                           : (FlintSession::kMaxVerify - 1U);
        const std::uint32_t max_k_by_batch = std::min<std::uint32_t>(
            unique_cap, (FlintSession::kMaxVerifyBatch / spec_n) - 1U);
        for (SpecLane& sl : spec_lanes) {
          const std::size_t max_tokens = decodes[sl.lane_idx].max_tokens;
          sl.k = std::min<std::uint32_t>({
              owner_.max_draft_tokens_,
              max_k_by_batch,
              owner_.max_context_ - sl.L - 1U,
              max_tokens > 1 ? static_cast<std::uint32_t>(max_tokens - 1) : 0U,
          });
          if (sl.k == 0) return false;
        }
      }

      std::vector<TextDecodeStep> steps(n);
      auto emit_token = [&](FlintTextRunnerState& st, TextDecodeStep& out,
                            std::int32_t tok) {
        if (out.stop) return;
        if (st.stop_at_eos() && owner_.model_->IsStopToken(tok)) {
          out.stop = true;
          return;
        }
        out.selections.push_back(TextDecodeSelection{
            .stop = false,
            .token = static_cast<TextRunnerToken>(tok),
            .piece = owner_.model_->Decode(
                std::span<const std::int32_t>{&tok, 1}),
            .logprobs = std::nullopt});
      };

      if (spec_n > 0) {
        std::vector<models::glimmer::draft::DraftSession::BlockLane> block_lanes(
            spec_n);
        for (std::uint32_t idx = 0; idx < spec_n; ++idx) {
          block_lanes[idx].session = spec_lanes[idx].ds;
          block_lanes[idx].anchor = spec_lanes[idx].pending;
          block_lanes[idx].start_pos = spec_lanes[idx].L;
          block_lanes[idx].count = spec_lanes[idx].k;
        }
        std::string derr;
        if (!models::glimmer::draft::DraftSession::ProposeBlocks(block_lanes,
                                                                 &derr)) {
          return false;
        }
        for (std::uint32_t idx = 0; idx < spec_n; ++idx) {
          if (block_lanes[idx].tokens.empty()) return false;
        }

        const std::uint32_t hidden =
            owner_.model_->weights().config.hidden_size;
        const std::size_t vocab = owner_.model_->VocabSize();
        const hipStream_t lead_stream = spec_lanes[0].st->session().Stream();
        std::vector<FlintSession::VerifyBatchItem> vitems(spec_n);
        for (std::uint32_t idx = 0; idx < spec_n; ++idx) {
          SpecLane& sl = spec_lanes[idx];
          const auto drafted_n =
              static_cast<std::uint32_t>(block_lanes[idx].tokens.size());
          const std::uint32_t v_rows = drafted_n + 1U;
          sl.vtoks.reserve(v_rows);
          sl.vtoks.push_back(sl.pending);
          for (std::uint32_t t = 0; t < drafted_n; ++t) {
            sl.vtoks.push_back(block_lanes[idx].tokens[t]);
          }
          const auto& taps = sl.st->draft_taps();
          sl.verify_raw.resize(
              taps.size() * static_cast<std::size_t>(v_rows) * hidden);
          sl.sink.layers = taps;
          SpecLane* slp = &sl;
          sl.sink.fn = [slp, &taps, hidden, v_rows, lead_stream](
                           std::uint32_t layer, const float* d_rows,
                           std::uint32_t n_toks, std::uint32_t) {
            if (n_toks != v_rows) return;
            for (std::size_t s = 0; s < taps.size(); ++s) {
              if (taps[s] != layer) continue;
              float* dst = slp->verify_raw.data() +
                           s * static_cast<std::size_t>(v_rows) * hidden;
              (void)hipMemcpyAsync(
                  dst, d_rows,
                  static_cast<std::size_t>(v_rows) * hidden * sizeof(float),
                  hipMemcpyDeviceToHost, lead_stream);
              break;
            }
          };
          vitems[idx] = FlintSession::VerifyBatchItem{
              .session = &sl.st->session(),
              .tokens = sl.vtoks,
              .start_pos = sl.L,
              .tap_sink = &sl.sink,
          };
        }

        std::vector<std::vector<std::int32_t>> vbest;
        std::vector<std::uint32_t> row_offsets;
        std::string verr;
        const float* logits_base = nullptr;
        if (spec_n >= 2) {
          if (!FlintSession::VerifyBatch(vitems, vbest, row_offsets, &verr)) {
            throw std::runtime_error("Flint VerifyBatch failed: " + verr);
          }
          logits_base = spec_lanes[0].st->session().VerifyBatchLogitsDevice();
        } else {
          vbest.resize(1);
          row_offsets = {0U};
          if (!spec_lanes[0].st->session().Verify(
                  spec_lanes[0].vtoks, spec_lanes[0].L, vbest[0], &verr,
                  &spec_lanes[0].sink)) {
            throw std::runtime_error("Flint Verify failed: " + verr);
          }
          logits_base = spec_lanes[0].st->session().VerifyLogitsDevice();
        }

        std::vector<float> row_host;
        std::vector<std::vector<float>> prime_feats_buf;
        std::vector<models::glimmer::draft::DraftSession::PrimeLane>
            prime_lanes;
        std::vector<SpecLane*> prime_owners;
        std::vector<std::uint32_t> prime_accepted;
        prime_feats_buf.reserve(spec_n);
        prime_lanes.reserve(spec_n);
        prime_owners.reserve(spec_n);
        prime_accepted.reserve(spec_n);

        for (std::uint32_t idx = 0; idx < spec_n; ++idx) {
          SpecLane& sl = spec_lanes[idx];
          FlintTextRunnerState& st = *sl.st;
          TextDecodeStep& result = steps[sl.lane_idx];
          auto& sampler = decodes[sl.lane_idx].sampler.get();
          const auto drafted_n =
              static_cast<std::uint32_t>(block_lanes[idx].tokens.size());
          const std::uint32_t v_rows = drafted_n + 1U;
          const auto& taps = st.draft_taps();
          const std::uint32_t fw = st.feat_width();

          sampling::SamplerState working = sampler;
          const bool plain_greedy = !sampler.config().uses_random_sampling() &&
                                    !sampler.config().penalties_enabled();
          auto choose = [&](std::uint32_t row_idx) -> std::int32_t {
            if (plain_greedy && !working.NeedsConstraintMask()) {
              return vbest[idx][row_idx];
            }
            row_host.resize(vocab);
            const float* src =
                logits_base +
                static_cast<std::size_t>(row_offsets[idx] + row_idx) * vocab;
            if (hipMemcpyAsync(row_host.data(), src, vocab * sizeof(float),
                               hipMemcpyDeviceToHost,
                               lead_stream) != hipSuccess ||
                hipStreamSynchronize(lead_stream) != hipSuccess) {
              throw std::runtime_error("Flint batch verify logit copy failed");
            }
            return static_cast<std::int32_t>(working.Sample(row_host));
          };

          std::uint32_t accepted = 0;
          std::int32_t bonus = 0;
          for (std::uint32_t t = 0; t < drafted_n; ++t) {
            const std::int32_t picked = choose(t);
            if (picked == block_lanes[idx].tokens[t]) {
              working.Accept(static_cast<sampling::TokenId>(picked));
              ++accepted;
            } else {
              bonus = picked;
              break;
            }
          }
          if (accepted == drafted_n) {
            bonus = choose(drafted_n);
          }
          sampler.CopyDrawStateFrom(working);

          st.add_draft_stats(drafted_n, accepted);
          result.execution_plan = {
              .kind = spec_lanes.size() > 1 ? TextExecutionPlanKind::kBatched
                                            : TextExecutionPlanKind::kSerial,
              .physical_width = spec_lanes.size(),
          };
          result.draft_rounds = 1;
          result.draft_tokens = drafted_n;
          result.draft_accepted_tokens = accepted;
          for (std::uint32_t t = 0; t < accepted; ++t) {
            emit_token(st, result, block_lanes[idx].tokens[t]);
          }
          emit_token(st, result, bonus);

          const std::uint32_t commit_rows = accepted + 1U;
          st.session().TruncateTo(sl.L + commit_rows);
          if (result.stop) {
            const std::uint32_t visible =
                sl.L + 1U + static_cast<std::uint32_t>(result.selections.size());
            if (visible < st.session().Length()) {
              st.session().TruncateTo(visible);
            }
            st.set_speculative_pending(false);
            st.set_draft_primed(false);
            st.set_position(st.session().Length());
            continue;
          }

          auto& verify_fused = prime_feats_buf.emplace_back(
              static_cast<std::size_t>(commit_rows) * fw);
          for (std::size_t s = 0; s < taps.size(); ++s) {
            const float* src =
                sl.verify_raw.data() +
                s * static_cast<std::size_t>(v_rows) * hidden;
            for (std::uint32_t r = 0; r < commit_rows; ++r) {
              std::memcpy(
                  verify_fused.data() + static_cast<std::size_t>(r) * fw +
                      s * hidden,
                  src + static_cast<std::size_t>(r) * hidden,
                  hidden * sizeof(float));
            }
          }
          std::string perr;
          if (sl.ds->Rewind(sl.L, &perr)) {
            prime_lanes.push_back(
                models::glimmer::draft::DraftSession::PrimeLane{
                    .session = sl.ds,
                    .feats = verify_fused,
                    .count = commit_rows,
                    .start_pos = sl.L,
                });
            prime_owners.push_back(&sl);
            prime_accepted.push_back(accepted);
          } else {
            st.set_draft_primed(false);
          }
          st.set_pending_token(bonus);
          st.set_speculative_pending(true);
          st.set_position(sl.L + commit_rows + 1U);
        }

        if (!prime_lanes.empty()) {
          std::string perr;
          if (models::glimmer::draft::DraftSession::PrimeRowsBatch(prime_lanes,
                                                                   &perr)) {
            for (std::size_t p = 0; p < prime_lanes.size(); ++p) {
              SpecLane& sl = *prime_owners[p];
              const std::uint32_t fw = sl.st->feat_width();
              const auto& vf = prime_lanes[p].feats;
              sl.st->tail_feats().assign(
                  vf.begin() +
                      static_cast<std::ptrdiff_t>(
                          static_cast<std::size_t>(prime_accepted[p]) * fw),
                  vf.end());
            }
          } else {
            for (SpecLane* sl : prime_owners) {
              sl->st->set_draft_primed(false);
            }
          }
        }
      }

      for (const std::size_t i : first_lanes) {
        auto& st = RequireFlintState(decodes[i].state.get());
        auto& sampler = decodes[i].sampler.get();
        TextDecodeStep& result = steps[i];
        const auto first_tok =
            static_cast<std::int32_t>(sampler.Sample(st.session().Logits()));
        emit_token(st, result, first_tok);
        if (result.stop) {
          std::string err;
          (void)st.session().Evaluate(first_tok, &err);
          st.set_position(st.session().Length());
          st.set_speculative_pending(false);
          st.set_draft_primed(false);
        } else {
          st.set_pending_token(first_tok);
          st.set_speculative_pending(true);
          st.set_position(st.session().Length() + 1);
        }
      }

      *steps_out = std::move(steps);
      return true;
    }

    [[nodiscard]] core::engine::BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (decodes.size() < 2 || steps_out == nullptr) {
        return core::engine::BatchExecStatus::kRefused;
      }
      if (TrySpeculativeBatch(decodes, steps_out)) {
        return core::engine::BatchExecStatus::kExecuted;
      }
      std::vector<TextDecodeStep> steps(decodes.size());
      std::vector<std::size_t> active;
      std::vector<FlintSession*> sessions;
      std::vector<std::int32_t> tokens;
      std::vector<std::optional<sampling::TokenLogprobs>> logprobs;
      active.reserve(decodes.size());
      sessions.reserve(decodes.size());
      tokens.reserve(decodes.size());
      logprobs.reserve(decodes.size());
      // Several resident requests share one drafter: flush any pending token
      // once when joining a concurrent batch, then run shared-weight batched
      // decode for every lane in one ForwardBatch pass.
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        auto& st = RequireFlintState(decodes[i].state.get());
        if (st.speculative_pending()) {
          std::string err;
          if (!st.session().Evaluate(st.pending_token(), &err)) {
            steps[i].failure = std::make_exception_ptr(
                std::runtime_error("Flint flush pending failed: " + err));
            continue;
          }
          st.set_speculative_pending(false);
          st.set_draft_primed(false);
          st.set_position(st.session().Length());
        } else if (st.draft_primed()) {
          st.set_draft_primed(false);
        }
        if (st.position() >= owner_.max_context_) {
          steps[i].stop = true;
          continue;
        }
        const auto logits = st.session().Logits();
        if (logits.empty()) {
          steps[i].failure = std::make_exception_ptr(
              std::runtime_error("Flint batched decode has no logits"));
          continue;
        }
        const auto tok = decodes[i].sampler.get().Sample(logits);
        const std::int32_t tok_i32 = static_cast<std::int32_t>(tok);
        if (st.stop_at_eos() && owner_.model_->IsStopToken(tok_i32)) {
          steps[i].stop = true;
          continue;
        }
        active.push_back(i);
        sessions.push_back(&st.session());
        tokens.push_back(tok_i32);
        logprobs.push_back(sampling::CollectLogprobs(
            logits, tok, decodes[i].sampler.get().config().logprobs));
      }
      if (!active.empty()) {
        std::string err;
        const auto status = FlintSession::AdvanceBatchWithChunk(
            sessions, tokens, nullptr, {}, 0, &err);
        if (status != core::engine::BatchExecStatus::kExecuted) {
          return status;
        }
        for (std::size_t k = 0; k < active.size(); ++k) {
          const std::size_t lane = active[k];
          auto& st = RequireFlintState(decodes[lane].state.get());
          st.set_position(st.position() + 1);
          const std::int32_t tok_i32 = tokens[k];
          steps[lane].execution_plan = {
              .kind = active.size() > 1 ? TextExecutionPlanKind::kBatched
                                        : TextExecutionPlanKind::kSerial,
              .physical_width = active.size(),
          };
          steps[lane].selections.push_back(TextDecodeSelection{
              .stop = false,
              .token = static_cast<TextRunnerToken>(tok_i32),
              .piece = owner_.model_->Decode(
                  std::span<const std::int32_t>{&tok_i32, 1}),
              .logprobs = std::move(logprobs[k]),
          });
        }
      }
      *steps_out = std::move(steps);
      return core::engine::BatchExecStatus::kExecuted;
    }
   private:
    const FlintTextRunner& owner_;
  };

  class BatchedAdvanceOp final : public BatchedAdvanceCapable {
   public:
    explicit BatchedAdvanceOp(const FlintTextRunner& owner) : owner_(owner) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 8; }
    [[nodiscard]] core::engine::BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.empty()) return core::engine::BatchExecStatus::kExecuted;
      std::vector<FlintSession*> sessions;
      std::vector<std::int32_t> tokens;
      sessions.reserve(advances.size());
      tokens.reserve(advances.size());
      for (const auto& adv : advances) {
        auto& st = RequireFlintState(adv.state.get());
        if (st.speculative_pending()) {
          return core::engine::BatchExecStatus::kRefused;
        }
        sessions.push_back(&st.session());
        tokens.push_back(static_cast<std::int32_t>(adv.token));
      }
      std::string err;
      const auto status = FlintSession::AdvanceBatchWithChunk(
          sessions, tokens, nullptr, {}, 0, &err);
      if (status == core::engine::BatchExecStatus::kExecuted) {
        for (const auto& adv : advances) {
          auto& st = RequireFlintState(adv.state.get());
          st.set_position(st.position() + 1);
        }
      }
      return status;
    }
   private:
    const FlintTextRunner& owner_;
  };

  class MixedBatchOp final : public MixedBatchCapable {
   public:
    explicit MixedBatchOp(const FlintTextRunner& owner) : owner_(owner) {}
    [[nodiscard]] core::engine::BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      (void)advance_failures;
      auto& pst = RequireFlintState(prefill_state);
      if (offset != pst.position()) {
        return core::engine::BatchExecStatus::kRefused;
      }
      const std::size_t remain =
          prompt.size() > offset ? prompt.size() - offset : 0;
      const std::size_t chunk_len = std::min({
          remain,
          max_input_tokens > 0 ? max_input_tokens : remain,
          FlintSession::MaxChunkTokens(),
      });
      if (chunk_len == 0) {
        return core::engine::BatchExecStatus::kRefused;
      }
      std::vector<FlintSession*> sessions;
      std::vector<std::int32_t> tokens;
      sessions.reserve(advances.size());
      tokens.reserve(advances.size());
      for (const auto& adv : advances) {
        auto& ast = RequireFlintState(adv.state.get());
        if (ast.speculative_pending()) {
          return core::engine::BatchExecStatus::kRefused;
        }
        sessions.push_back(&ast.session());
        tokens.push_back(static_cast<std::int32_t>(adv.token));
      }
      const auto prefix = ToEngineTokens(prompt.first(offset + chunk_len));
      std::string err;
      const auto status = FlintSession::AdvanceBatchWithChunk(
          sessions, tokens, &pst.session(), prefix, offset, &err);
      if (status != core::engine::BatchExecStatus::kExecuted) {
        return status;
      }
      for (const auto& adv : advances) {
        auto& st = RequireFlintState(adv.state.get());
        st.set_position(st.position() + 1);
      }
      pst.set_position(offset + chunk_len);
      chunk_step = {.consumed_tokens = chunk_len,
                    .decode_ready = (offset + chunk_len) >= prompt.size()};
      return core::engine::BatchExecStatus::kExecuted;
    }
    [[nodiscard]] core::engine::BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode>, TextRunnerState&,
        std::span<const TextRunnerToken>, std::size_t, std::size_t,
        TextPrefillStep&, std::vector<TextDecodeStep>*) const override {
      return core::engine::BatchExecStatus::kRefused;
    }
   private:
    const FlintTextRunner& owner_;
  };

  std::shared_ptr<FlintModel> model_;
  std::uint32_t max_context_{0};
  std::shared_ptr<models::glimmer::draft::DraftModel> draft_model_;
  std::vector<std::uint32_t> draft_taps_;
  std::uint32_t max_draft_tokens_{0};
  cache::Identity component_identity_;
  BatchedDecodeOp batched_decode_;
  BatchedAdvanceOp batched_advance_;
  MixedBatchOp mixed_batch_;
};

}  // namespace

std::shared_ptr<TextModelRunner> MakeFlintRunner(
    std::shared_ptr<models::flint::Model> model, std::uint32_t max_context,
    const std::shared_ptr<void>& shared_draft, std::uint32_t max_draft_tokens) {
  auto dm = std::static_pointer_cast<models::glimmer::draft::DraftModel>(
      shared_draft);
  return std::make_shared<FlintTextRunner>(std::move(model), max_context,
                                           std::move(dm), max_draft_tokens);
}

}  // namespace mbufo::server
