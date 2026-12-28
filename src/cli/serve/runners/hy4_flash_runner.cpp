#include <algorithm>
#include <cstdint>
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

#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"
#include "src/models/hy4_flash/chat_template.hpp"
#include "src/models/hy4_flash/continuation_adapter.hpp"
#include "src/models/hy4_flash/engine_adapter.hpp"
#include "src/models/hy4_flash/ext_compat.hpp"
#include "src/models/hy4_flash/runtime/hy4_dfly.hpp"
#include "src/models/hy4_flash/image_cache.hpp"
#include "src/models/hy4_flash/runtime/hy4_runtime.hpp"
#include "src/models/hy4_flash/runtime/hy4_vision.hpp"
#include "src/models/hy4_flash/vision_prompt.hpp"
#include "src/models/hy4_flash/runtime/tokenizer.hpp"
#include "src/models/hy4_flash/text_contract.hpp"
#include "src/models/hy4_flash/tool_calls.hpp"

namespace mbufo::server {

namespace hy4 = models::hy4_flash;

namespace {


class Hy4ImageInputs final : public hy4::ImageInputs {
 public:
  Hy4ImageInputs(hy4::VisionEncoder* vision,
                 std::shared_ptr<const hy4::ImagePrompt> prompt)
      : vision_(vision), prompt_(std::move(prompt)) {
    spans_.reserve(prompt_->images.size());
    encoded_.resize(prompt_->images.size());
    for (const auto& img : prompt_->images) spans_.push_back(img.span);
  }
  [[nodiscard]] std::span<const hy4::ImageSpan> Spans() const override {
    return spans_;
  }
  [[nodiscard]] const float* Embeddings(std::size_t index,
                                        std::string* error) override {
    if (index >= prompt_->images.size()) {
      if (error) *error = "image index out of range";
      return nullptr;
    }
    if (!encoded_[index]) {
      const auto& img = *prompt_->images[index].image;
      encoded_[index] =
          vision_->Encode(img.pixels.pixels.data(), img.pixels.width, img.pixels.height, error);
      if (!encoded_[index]) return nullptr;
    }
    return encoded_[index]->data();
  }

 private:
  hy4::VisionEncoder* vision_;
  std::shared_ptr<const hy4::ImagePrompt> prompt_;
  std::vector<hy4::ImageSpan> spans_;
  std::vector<std::shared_ptr<const hy4::DeviceRows>> encoded_;
};

struct Hy4ImageContext final : TextPromptContext {
  std::shared_ptr<Hy4ImageInputs> inputs;
  std::shared_ptr<const hy4::ImagePrompt> prompt;
};

inline constexpr std::string_view kHy4FlashStateAbi =
    "hy4flash-gfx1151-state-v1";

// The target GGUF covers its embedded tokenizer and chat template. DFly2 and
// vision are separate artifacts and therefore need their own SHA-256 keys.
std::vector<std::uint8_t> Hy4CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::string_view draft_fingerprint,
    std::string_view vision_fingerprint, std::uint32_t max_context,
    std::uint32_t max_draft_tokens, int kv_mode, bool has_drafter,
    bool has_vision, bool draft_from_anchor, bool draft_confidence) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "Hy4 disk cache requires a target artifact fingerprint");
  }
  if (has_drafter && !IsSha256Hex(draft_fingerprint)) {
    throw std::invalid_argument(
        "Hy4 disk cache requires a DFly2 artifact fingerprint");
  }
  if (has_vision && !IsSha256Hex(vision_fingerprint)) {
    throw std::invalid_argument(
        "Hy4 disk cache requires a vision artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=mbufo-text-continuation-v2\n"
           << "model_kind=hy4_flash\n"
           << "artifact_id=" << core::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=embedded-in-artifact\n"
           << "chat_template=embedded-in-artifact\n"
           << "state_abi=" << kHy4FlashStateAbi << '\n'
           << "payload_layout=hy4-component-layout-v4\n"
           << "context_tokens=" << max_context << '\n'
           << "kv_mode=" << kv_mode << '\n'
           << "adapters=none\n";
  if (has_drafter) {
    identity << "draft_backend=hy4-dfly2\n"
             << "draft_artifact_id=sha256:" << draft_fingerprint << '\n'
             << "draft_max_tokens=" << max_draft_tokens << '\n'
             << "draft_from_anchor=" << draft_from_anchor << '\n'
             << "draft_confidence=" << draft_confidence << '\n';
  }
  if (has_vision) {
    identity << "vision_artifact_id=sha256:" << vision_fingerprint << '\n';
  }
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

class Hy4FlashDecodeKernel final
    : public core::compute::flash_sink::IFlashDecodeKernel {
 public:
  [[nodiscard]] bool Decode(
      const core::compute::flash_sink::FlashDecodeArgs&) const override {
    return false;
  }
  [[nodiscard]] std::string_view Name() const override {
    return "hy4_flash_hybrid_mla_swa";
  }
};

const Hy4FlashDecodeKernel& DecodeKernel() {
  static const Hy4FlashDecodeKernel kKernel;
  return kKernel;
}

hy4::ext::ChatRole ConvertRole(tokenization::ChatRole role) {
  switch (role) {
    case tokenization::ChatRole::kSystem:
      return hy4::ext::ChatRole::kSystem;
    case tokenization::ChatRole::kDeveloper:
      return hy4::ext::ChatRole::kDeveloper;
    case tokenization::ChatRole::kUser:
      return hy4::ext::ChatRole::kUser;
    case tokenization::ChatRole::kAssistant:
      return hy4::ext::ChatRole::kAssistant;
    case tokenization::ChatRole::kTool:
      return hy4::ext::ChatRole::kTool;
  }
  return hy4::ext::ChatRole::kUser;
}

hy4::ext::ChatRequest ConvertRequest(const ChatRequest& req) {
  hy4::ext::ChatRequest out;
  out.reasoning = req.reasoning;
  out.add_vision_id = req.add_vision_id;
  switch (req.tool_choice) {
    case ChatRequest::ToolChoice::kAuto:
      out.tool_choice = hy4::ext::ChatRequest::ToolChoice::kAuto;
      break;
    case ChatRequest::ToolChoice::kNone:
      out.tool_choice = hy4::ext::ChatRequest::ToolChoice::kNone;
      break;
    case ChatRequest::ToolChoice::kRequired:
      out.tool_choice = hy4::ext::ChatRequest::ToolChoice::kRequired;
      break;
  }
  out.tools.reserve(req.tools.size());
  for (const auto& t : req.tools) {
    out.tools.push_back(hy4::ext::ChatTool{
        .name = t.name,
        .description = t.description,
        .parameters_json = t.parameters_json,
        .definition_json = t.definition_json,
    });
  }
  out.messages.reserve(req.messages.size());
  for (const auto& m : req.messages) {
    hy4::ext::ChatMessage cm;
    cm.role = ConvertRole(m.role);
    cm.content = m.content;
    cm.reasoning_content = m.thought;
    cm.thought = m.thought;
    cm.tool_call_id = m.tool_call_id;
    for (const auto& tc : m.tool_calls) {
      hy4::ext::ChatMessage::ToolCall ctc;
      ctc.name = tc.name;
      ctc.id = tc.id;
      for (const auto& arg : tc.arguments) {
        ctc.arguments.push_back(hy4::ext::ChatMessage::ToolArgument{
            .name = arg.name,
            .value = arg.value,
            .is_string = arg.is_string,
        });
      }
      cm.tool_calls.push_back(std::move(ctc));
    }
    for (const auto& img : m.images) {
      cm.images.push_back(hy4::ext::ChatMessage::ImagePart{
          .offset = img.offset,
          .bytes = img.bytes,
      });
    }
    out.messages.push_back(std::move(cm));
  }
  return out;
}

class Hy4FlashTextRunnerState final : public TextRunnerState {
 public:
  Hy4FlashTextRunnerState(hy4::Session& session, cache::Adapter& adapter,
                          cache::Slot& slot, std::uint32_t max_context)
      : session_(&session),
        adapter_(&adapter),
        slot_(&slot),
        max_context_(max_context) {}

  void SetCancellationCheck(const CancellationCheck& is_cancelled) override {
    is_cancelled_ = is_cancelled;
  }
  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    pending.reset();
  }
  [[nodiscard]] bool valid() const noexcept { return valid_; }
  void set_valid(bool v) noexcept { valid_ = v; }
  [[nodiscard]] hy4::Session& session() const noexcept { return *session_; }
  [[nodiscard]] hy4::ContinuationAdapter& adapter() const {
    return dynamic_cast<hy4::ContinuationAdapter&>(*adapter_);
  }
  [[nodiscard]] cache::Slot& slot() const noexcept { return *slot_; }
  [[nodiscard]] std::uint32_t max_context() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t p) noexcept { position_ = p; }
  [[nodiscard]] bool stop_at_eos() const noexcept { return stop_at_eos_; }
  void set_stop_at_eos(bool v) noexcept { stop_at_eos_ = v; }
  std::optional<TextDecodeSelection> pending;  ///< selected, not yet run

  [[nodiscard]] std::size_t ActiveMemoryBytes() const noexcept {
    return 0u;
  }

 private:
  hy4::Session* session_{};
  cache::Adapter* adapter_{};
  cache::Slot* slot_{};
  std::uint32_t max_context_{0};
  std::size_t position_{0};
  bool stop_at_eos_{true};
  bool valid_{true};
  CancellationCheck is_cancelled_;
};

Hy4FlashTextRunnerState& RequireHy4State(TextRunnerState& state) {
  auto* s = dynamic_cast<Hy4FlashTextRunnerState*>(&state);
  if (s == nullptr || !s->valid()) {
    throw std::invalid_argument("Invalid Hy4-Flash runner state");
  }
  return *s;
}

const Hy4FlashTextRunnerState& RequireHy4State(const TextRunnerState& state) {
  const auto* s = dynamic_cast<const Hy4FlashTextRunnerState*>(&state);
  if (s == nullptr || !s->valid()) {
    throw std::invalid_argument("Invalid Hy4-Flash runner state");
  }
  return *s;
}

std::int32_t ArgmaxLogits(hy4::Session& s, std::uint32_t row, bool frontier) {
  if (frontier) {
    if (auto am = s.LastArgmax()) return *am;
  } else {
    if (auto am = s.Argmax(row)) return *am;
  }
  const auto span =
      frontier ? std::span<const float>(s.LastLogits()) : s.PassLogits(row);
  float best = span[0];
  std::int32_t id = 0;
  for (std::size_t j = 1; j < span.size(); ++j) {
    if (span[j] > best) {
      best = span[j];
      id = static_cast<std::int32_t>(j);
    }
  }
  return id;
}

class Hy4FlashTextRunner final : public HipTextModelRunner {
 public:
  Hy4FlashTextRunner(
      std::shared_ptr<hy4::ServingModel> model, std::uint32_t max_context,
      std::optional<core::engine::AttentionGeometry> attention_geometry,
      std::optional<core::engine::MoeGeometry> moe_geometry,
      std::string artifact_fingerprint, std::string draft_fingerprint)
      : model_(std::move(model)),
        max_context_(max_context),
        attention_geometry_(std::move(attention_geometry)),
        moe_geometry_(std::move(moe_geometry)),
        batched_decode_(*this),
        batched_advance_(*this),
        mixed_batch_(*this) {
    if (!artifact_fingerprint.empty()) {
      const std::string vision_fingerprint =
          model_->HasVision() ? model_->Vision()->Identity() : std::string{};
      persistence_ = TextRunnerPersistenceDescriptor{
          .compatibility_identity = Hy4CompatibilityIdentity(
              artifact_fingerprint,
              model_->HasDrafter() ? draft_fingerprint : std::string{},
              vision_fingerprint, max_context_, model_->MaxDraftTokens(),
              model_->Target().KvMode(), model_->HasDrafter(),
              model_->HasVision(),
              model_->HasDrafter() && model_->Draft()->SamplesFromAnchor(),
              model_->HasDrafter() && model_->Draft()->HasConfidenceHead()),
          .payload_version = 4u,
      };
      component_identity_ = persistence_->compatibility_identity;
    } else {
      // Without file fingerprints the loaded model is the identity; this is
      // valid only inside this process and is used when disk cache is off.
      std::ostringstream identity;
      identity << "schema=mbufo-process-text-continuation-v1\n"
               << "engine=hy4_flash\n"
               << "model_instance=" << model_.get() << '\n'
               << "context_tokens=" << max_context_ << '\n'
               << "kv_mode=" << model_->Target().KvMode() << '\n'
               << "drafter=" << model_->HasDrafter() << '\n'
               << "vision=" << model_->HasVision() << '\n';
      const auto canonical = identity.str();
      component_identity_.assign(canonical.begin(), canonical.end());
    }
  }

  [[nodiscard]] bool UsesComponentCache() const override { return true; }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    std::vector<std::uint32_t> tap_layers;
    if (model_->HasDrafter()) {
      const auto layers = model_->Draft()->TargetLayers();
      tap_layers.assign(layers.begin(), layers.end());
    }
    return CreateHipComponentCacheResources(
        std::make_unique<hy4::ContinuationAdapter>(
            model_->TargetShared(), max_context_, component_identity_,
            std::move(tap_layers)),
        ledger);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& hy4_adapter = dynamic_cast<hy4::ContinuationAdapter&>(adapter);
    return std::make_unique<Hy4FlashTextRunnerState>(
        hy4_adapter.GetSession(slot), adapter, slot, max_context_);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& st = RequireHy4State(state);
    if (st.session().Position() != static_cast<std::uint32_t>(position)) {
      throw std::logic_error("Hy4-Flash component state position differs");
    }
    st.set_position(position);
    st.pending.reset();
    st.set_valid(true);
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
    return model_->HasDrafter() ? &batched_decode_ : nullptr;
  }

  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }

  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return &mixed_batch_;
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    const bool has_draft = model_->HasDrafter();
    return {
        .model_id = model_->ModelDisplayName(),
        .state_abi = std::string(kHy4FlashStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = has_draft,
                .batched_multi_token_decode = has_draft,
                .batched_multi_token_decode_max_width =
                    static_cast<std::size_t>(hy4::Model::kVecMax),
                .prefix_reuse = true,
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
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes =
            static_cast<std::size_t>(model_->ResidentBytes()),
        .state_capacity_bytes = capacity,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t w = 2; w <= hy4::Model::kVecMax; ++w) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = w});
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    const std::int32_t eos = model_->Tok().eos();
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(), [this, eos](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              model_->Tok().Decode(static_cast<std::int32_t>(id)),
              static_cast<std::int32_t>(id) == eos};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->VocabSize();
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    const auto ids = model_->Tok().Encode(text);
    return {ids.begin(), ids.end()};
  }

  [[nodiscard]] std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const override {
    const auto ids = model_->Tok().EncodeWithSpecials(text);
    return {ids.begin(), ids.end()};
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    const auto hy_req = ConvertRequest(request);
    std::vector<hy4::ContentSpan> spans;
    const std::string rendered = hy4::RenderChat(hy_req, nullptr, &spans);
    const auto ids = model_->Tok().EncodeWithSpecials(rendered, spans);
    return std::vector<TextRunnerToken>(ids.begin(), ids.end());
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string out;
    for (const auto t : tokens) {
      out += model_->Tok().Decode(static_cast<std::int32_t>(t));
    }
    return out;
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {
        std::string(hy4::Hy4Tokens::kThinkOpen),
        std::string(hy4::Hy4Tokens::kThinkClose),
        {std::string(hy4::Hy4Tokens::kThinkClose)},
    };
  }

  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kHy4Flash);
  }


  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    const bool has_images = std::ranges::any_of(
        request.messages, [](const auto& m) { return !m.images.empty(); });
    if (!has_images) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens) return std::nullopt;
      return TextPreparedPrompt{std::move(*tokens), {}, 0};
    }
    if (!model_->HasVision()) {
      throw std::invalid_argument(
          "image input requires mmproj-Hy4-flash-bf16.gguf");
    }
    hy4::ext::ChatRequest hy_req = ConvertRequest(request);
    auto prompt = std::make_shared<hy4::ImagePrompt>(hy4::PrepareImagePrompt(
        model_->Tok(), hy_req, model_->Vision()->Identity(), max_context_,
        request.cache_prompt ? &image_cache_ : nullptr));
    TextPreparedPrompt out;
    out.tokens.reserve(prompt->tokens.size());
    for (const std::int32_t t : prompt->tokens) {
      out.tokens.push_back(static_cast<TextRunnerToken>(t));
    }
    out.cache_prefix_tokens = prompt->stable_prefix_tokens;
    auto ctx = std::make_shared<Hy4ImageContext>();
    ctx->inputs = std::make_shared<Hy4ImageInputs>(model_->Vision(), prompt);
    ctx->prompt = std::move(prompt);
    out.context = std::move(ctx);
    return out;
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto* sp = dynamic_cast<Hy4FlashTextRunnerState*>(&state);
    if (sp == nullptr) {
      throw std::invalid_argument("Invalid Hy4-Flash runner state");
    }
    auto& st = *sp;
    if (!context) {
      st.session().SetImages(nullptr);
      return;
    }
    const auto* img = dynamic_cast<const Hy4ImageContext*>(context.get());
    if (!img) {
      throw std::invalid_argument("Invalid Hy4-Flash prompt context");
    }
    st.session().SetImages(img->inputs);
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    const auto effort = hy4::ReasoningEffortName(request.reasoning);
    return effort == "no_think"
               ? TextGenerationBackend::InitialOutputState::kContent
               : TextGenerationBackend::InitialOutputState::kReasoning;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    throw std::logic_error(
        "Hy4-Flash execution slots are owned by the component cache");
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    auto& st = RequireHy4State(state);
    if (st.position() != prefix.size()) {
      throw std::logic_error(
          "Hy4-Flash reused prefix does not match checkpoint");
    }
    st.pending.reset();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto* sp = dynamic_cast<Hy4FlashTextRunnerState*>(&state);
    if (sp == nullptr) {
      throw std::invalid_argument("Invalid Hy4-Flash runner state");
    }
    auto& st = *sp;
    if (offset == 0) {
      if (st.position() != 0 && !st.adapter().Invalidate(st.slot())) {
        throw std::runtime_error("Hy4-Flash failed to reset component slot");
      }
      st.set_position(0);
      st.pending.reset();
      st.set_valid(true);
    } else if (!st.valid()) {
      throw std::invalid_argument("Invalid Hy4-Flash runner state");
    } else if (offset != st.position()) {
      throw std::logic_error(
          "Hy4-Flash prefill offset does not match retained state");
    }
    const std::size_t remain = prompt.size() > offset ? prompt.size() - offset : 0;
    const std::size_t chunk_len = std::min(
        {remain, max_input_tokens > 0 ? max_input_tokens : remain,
         static_cast<std::size_t>(model_->Target().MaxChunk())});
    std::vector<std::int32_t> chunk;
    chunk.reserve(chunk_len);
    for (std::size_t i = 0; i < chunk_len; ++i) {
      chunk.push_back(static_cast<std::int32_t>(prompt[offset + i]));
    }
    std::string err;
    if (!st.session().Prompt(chunk, &err)) {
      throw std::runtime_error("Hy4-Flash Prefill failed: " + err);
    }
    st.set_position(offset + chunk_len);
    return {.consumed_tokens = chunk_len,
            .decode_ready = (offset + chunk_len) >= prompt.size()};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = RequireHy4State(state);
    if (st.pending) {
      auto selection = std::move(*st.pending);
      st.pending.reset();
      return selection;
    }
    if (st.position() >= st.max_context()) {
      return {.stop = true, .piece = {}};
    }
    const auto& logits = st.session().LastLogits();
    const auto token = sampler.Sample(logits);
    const bool stop = st.stop_at_eos() &&
                      static_cast<std::int32_t>(token) == model_->Tok().eos();
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{}
                          : model_->Tok().Decode(static_cast<std::int32_t>(token)),
            .logprobs = sampling::CollectLogprobs(logits, token,
                                                  sampler.config().logprobs)};
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = RequireHy4State(state);
    auto selection = SelectNext(state, sampler);
    if (!selection.stop) st.pending = selection;
    return selection;
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& st = RequireHy4State(state);
    const std::int32_t id = static_cast<std::int32_t>(token);
    std::string err;
    if (!st.session().Step({&id, 1}, &err)) {
      throw std::runtime_error("Hy4-Flash Advance failed: " + err);
    }
    st.set_position(st.position() + 1);
    st.pending.reset();
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& st = RequireHy4State(state);
    if (!model_->HasDrafter() || max_tokens == 0 || !st.session().TapsReady()) {
      // Restored sessions have no draft taps until a new decode pass. The
      // shared fallback samples and advances exactly one token.
      return DecodeSingleStep(state, sampler);
    }
    const TextRunnerDecode req{
        .state = state,
        .max_tokens = max_tokens,
        .sampler = sampler,
    };
    std::vector<TextDecodeStep> steps;
    const auto status = batched_decode_.DecodeBatch({&req, 1}, &steps);
    if (status == core::engine::BatchExecStatus::kRefused) {
      return DecodeSingleStep(state, sampler);
    }
    if (status != core::engine::BatchExecStatus::kExecuted || steps.empty()) {
      throw std::runtime_error("Hy4-Flash DecodeBatch failed");
    }
    return std::move(steps.front());
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireHy4State(state).position();
  }

  [[nodiscard]] sampling::JsonConstraint::ToolFormat ToolFormat()
      const override {
    return sampling::JsonConstraint::ToolFormat::kJson;
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    if (!attention_geometry_.has_value()) return std::nullopt;
    // Hy4-Flash decodes sparse MLA + SWA rings directly (SplitKOrigin::kNone).
    return core::engine::AttentionDeclaration{
        *attention_geometry_,
        hy4::DescribeHy4FlashAttentionKernels(),
        hy4::DescribeHy4FlashKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    RunnerContractDeclarations d;
    d.engine_name = "hy4_flash";
    d.attention = true;
    d.attention_geometry = attention_geometry_;
    d.attention_kernels = hy4::DescribeHy4FlashAttentionKernels();
    d.kv_support = hy4::DescribeHy4FlashKvSupport();
    d.moe = moe_geometry_.has_value() ? moe_geometry_->moe_layers > 0 : true;
    d.moe_geometry = moe_geometry_;
    if (d.moe) {
      d.moe_kernels = hy4::DescribeHy4FlashMoeKernels();
    }
    d.continuation = hy4::DescribeHy4FlashContinuation();
    return d;
  }

 private:
  class BatchedDecodeOp final : public BatchedDecodeCapable {
   public:
    explicit BatchedDecodeOp(const Hy4FlashTextRunner& owner) : owner_(owner) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override {
      return static_cast<std::size_t>(hy4::Model::kVecMax);
    }
    [[nodiscard]] core::engine::BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (steps_out == nullptr) return core::engine::BatchExecStatus::kRefused;
      steps_out->assign(decodes.size(), TextDecodeStep{});
      auto& results = *steps_out;
      if (decodes.empty()) return core::engine::BatchExecStatus::kExecuted;
      const std::size_t n = decodes.size();
      const TextExecutionPlan plan{
          .kind = n > 1 ? TextExecutionPlanKind::kBatched
                        : TextExecutionPlanKind::kSerial,
          .physical_width = n,
      };
      for (const auto& decode : decodes) {
        if (decode.max_tokens == 0) {
          return core::engine::BatchExecStatus::kRefused;
        }
      }
      if (!owner_.model_->HasDrafter()) {
        for (std::size_t i = 0; i < n; ++i) {
          auto selection = owner_.SelectNext(decodes[i].state.get(),
                                             decodes[i].sampler.get());
          results[i].execution_plan = plan;
          if (selection.stop) {
            results[i].stop = true;
            results[i].terminal_logprobs = std::move(selection.logprobs);
          } else {
            results[i].selections.push_back(std::move(selection));
            owner_.Advance(decodes[i].state.get(), results[i].selections.back().token);
          }
        }
        return core::engine::BatchExecStatus::kExecuted;
      }

      const std::uint32_t max_draft = owner_.model_->MaxDraftTokens();
      const std::uint32_t total_budget =
          hy4::Model::kVecMax > n
              ? static_cast<std::uint32_t>(hy4::Model::kVecMax - n)
              : 0u;
      const std::uint32_t per_lane =
          n > 0 ? std::min<std::uint32_t>(
                      max_draft, total_budget / static_cast<std::uint32_t>(n))
                : 0u;

      std::vector<Hy4FlashTextRunnerState*> states(n);
      for (std::size_t i = 0; i < n; ++i) {
        states[i] = &RequireHy4State(decodes[i].state.get());
        if (!states[i]->session().TapsReady()) {
          return core::engine::BatchExecStatus::kRefused;
        }
      }

      std::vector<const hy4::Session*> d_sessions(n);
      std::vector<std::int32_t> anchors(n);
      std::vector<std::uint32_t> counts(n, 0u);
      std::vector<std::vector<std::int32_t>> draft_bufs(n);
      std::vector<std::vector<std::int32_t>*> draft_ptrs(n);
      std::vector<std::size_t> max_toks(n);
      std::vector<bool> active(n, false);
      std::size_t any_draft = 0;
      for (std::size_t i = 0; i < n; ++i) {
        auto anchor = owner_.SelectNext(decodes[i].state.get(),
                                        decodes[i].sampler.get());
        results[i].execution_plan = plan;
        if (anchor.stop) {
          results[i].stop = true;
          results[i].terminal_logprobs = std::move(anchor.logprobs);
          continue;
        }
        anchors[i] = static_cast<std::int32_t>(anchor.token);
        results[i].selections.push_back(std::move(anchor));
        states[i]->set_position(states[i]->position() + 1);
        active[i] = true;
        d_sessions[i] = &states[i]->session();
        draft_ptrs[i] = &draft_bufs[i];
        max_toks[i] = decodes[i].max_tokens;
        const std::uint32_t lane_cap =
            max_toks[i] > 1
                ? static_cast<std::uint32_t>(
                      std::min<std::size_t>(per_lane, max_toks[i] - 1))
                : 0u;
        counts[i] = lane_cap;
        any_draft += lane_cap;
      }

      std::string err;
      if (any_draft > 0) {
        std::vector<const hy4::Session*> active_s;
        std::vector<std::int32_t> active_a;
        std::vector<std::uint32_t> active_c;
        std::vector<std::vector<std::int32_t>*> active_p;
        for (std::size_t i = 0; i < n; ++i) {
          if (!active[i] || counts[i] == 0) continue;
          active_s.push_back(d_sessions[i]);
          active_a.push_back(anchors[i]);
          active_c.push_back(counts[i]);
          active_p.push_back(draft_ptrs[i]);
        }
        if (!owner_.model_->Draft()->DraftBatch(
                active_s, active_a, active_c, 0.55f, active_p, &err,
                total_budget)) {
          throw std::runtime_error("Hy4-Flash DraftBatch failed: " + err);
        }
      }

      std::vector<hy4::Session*> v_sessions;
      std::vector<std::vector<std::int32_t>> v_toks(n);
      std::vector<std::span<const std::int32_t>> v_spans;
      v_sessions.reserve(n);
      v_spans.reserve(n);
      for (std::size_t i = 0; i < n; ++i) {
        if (!active[i]) continue;
        v_toks[i].push_back(anchors[i]);
        v_toks[i].insert(v_toks[i].end(), draft_bufs[i].begin(),
                         draft_bufs[i].end());
      }
      for (std::size_t i = 0; i < n; ++i) {
        if (!active[i]) continue;
        v_sessions.push_back(&states[i]->session());
        v_spans.push_back(v_toks[i]);
      }
      if (!v_sessions.empty() &&
          !hy4::Session::DecodeBatch(v_sessions, v_spans, &err)) {
        throw std::runtime_error("Hy4-Flash DecodeBatch failed: " + err);
      }

      const std::int32_t eos = owner_.model_->Tok().eos();
      for (std::size_t i = 0; i < n; ++i) {
        if (!active[i]) continue;
        auto& st = *states[i];
        const auto& drafts = draft_bufs[i];
        auto& out = results[i];
        out.draft_rounds = drafts.empty() ? 0u : 1u;
        out.draft_tokens = drafts.size();
        std::size_t n_acc = 0u;
        std::uint32_t keep = 1u;
        bool stopped = false;
        std::int32_t next_tok = -1;

        for (std::size_t j = 0; j < drafts.size(); ++j) {
          const std::int32_t target =
              ArgmaxLogits(st.session(), static_cast<std::uint32_t>(j), false);
          if (target == drafts[j]) {
            const bool is_eos = st.stop_at_eos() && target == eos;
            if (is_eos) {
              out.stop = true;
              stopped = true;
              break;
            }
            if (out.selections.size() >= max_toks[i] ||
                st.position() >= st.max_context()) {
              stopped = true;
              break;
            }
            ++n_acc;
            ++keep;
            out.selections.push_back(
                {.stop = false,
                 .token = static_cast<TextRunnerToken>(target),
                 .piece = owner_.model_->Tok().Decode(target)});
            st.set_position(st.position() + 1);
            if (out.selections.size() >= max_toks[i] ||
                st.position() >= st.max_context()) {
              stopped = true;
              break;
            }
          } else {
            next_tok = target;
            break;
          }
        }
        if (!stopped) {
          if (next_tok < 0) {
            next_tok = drafts.empty()
                           ? ArgmaxLogits(st.session(), 0, true)
                           : ArgmaxLogits(
                                 st.session(),
                                 static_cast<std::uint32_t>(drafts.size()), false);
          }
          const bool is_eos = st.stop_at_eos() && next_tok == eos;
          if (is_eos) {
            out.stop = true;
          } else if (out.selections.size() < max_toks[i] &&
                     st.position() < st.max_context()) {
            // The correction/bonus token is published by the next step. Keeping
            // it here makes SelectNext/Advance and cache positions agree.
            st.pending = TextDecodeSelection{
                .stop = false,
                .token = static_cast<TextRunnerToken>(next_tok),
                .piece = owner_.model_->Tok().Decode(next_tok),
            };
          }
        }
        out.draft_accepted_tokens = n_acc;
        // A zero-draft lane uses Step(), not Verify(); Keep() requires a
        // multi-token Verify pass and its pass_pos0_ row set.
        if (!drafts.empty()) {
          st.session().Keep(keep);
        }
      }
      return core::engine::BatchExecStatus::kExecuted;
    }

   private:
    const Hy4FlashTextRunner& owner_;
  };

  class BatchedAdvanceOp final : public BatchedAdvanceCapable {
   public:
    explicit BatchedAdvanceOp(const Hy4FlashTextRunner& owner)
        : owner_(owner) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override {
      return static_cast<std::size_t>(hy4::Model::kVecMax);
    }
    [[nodiscard]] core::engine::BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.empty()) return core::engine::BatchExecStatus::kExecuted;
      std::vector<hy4::Session*> sessions(advances.size());
      std::vector<std::int32_t> toks(advances.size());
      std::vector<std::span<const std::int32_t>> spans(advances.size());
      for (std::size_t i = 0; i < advances.size(); ++i) {
        auto& st = RequireHy4State(advances[i].state.get());
        sessions[i] = &st.session();
        toks[i] = static_cast<std::int32_t>(advances[i].token);
        spans[i] = {&toks[i], 1};
      }
      std::string err;
      if (!hy4::Session::DecodeBatch(sessions, spans, &err)) {
        return core::engine::BatchExecStatus::kError;
      }
      for (std::size_t i = 0; i < advances.size(); ++i) {
        auto& st = RequireHy4State(advances[i].state.get());
        st.set_position(st.position() + 1);
        st.pending.reset();
      }
      return core::engine::BatchExecStatus::kExecuted;
    }

   private:
    const Hy4FlashTextRunner& owner_;
  };

  std::shared_ptr<hy4::ServingModel> model_;
  mutable hy4::ImageCache image_cache_;
  std::uint32_t max_context_{0};
  cache::Identity component_identity_;
  std::optional<TextRunnerPersistenceDescriptor> persistence_;
  std::optional<core::engine::AttentionGeometry> attention_geometry_;
  std::optional<core::engine::MoeGeometry> moe_geometry_;
  class MixedBatchOp final : public MixedBatchCapable {
   public:
    explicit MixedBatchOp(const Hy4FlashTextRunner& owner) : owner_(owner) {}

    [[nodiscard]] core::engine::BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      if (advances.empty() || advances.size() > static_cast<std::size_t>(hy4::Model::kVecMax) ||
          advance_failures.size() != advances.size() ||
          offset >= prompt.size() || max_input_tokens == 0) {
        return core::engine::BatchExecStatus::kRefused;
      }
      auto& prefill_st = RequireHy4State(prefill_state);
      if (offset != prefill_st.position() || !prefill_st.valid()) {
        return core::engine::BatchExecStatus::kRefused;
      }
      for (std::size_t i = 0; i < advances.size(); ++i) {
        auto* st = &advances[i].state.get();
        if (st == &prefill_state) {
          return core::engine::BatchExecStatus::kRefused;
        }
        for (std::size_t j = 0; j < i; ++j) {
          if (&advances[j].state.get() == st) {
            return core::engine::BatchExecStatus::kRefused;
          }
        }
      }
      const auto adv_status = owner_.batched_advance_.AdvanceBatch(advances);
      if (adv_status != core::engine::BatchExecStatus::kExecuted) {
        return adv_status;
      }
      for (auto& f : advance_failures) f = nullptr;
      chunk_step = owner_.Prefill(prefill_state, prompt, offset, max_input_tokens);
      return core::engine::BatchExecStatus::kExecuted;
    }

    [[nodiscard]] core::engine::BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode> decodes,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (!owner_.model_->HasDrafter() || steps_out == nullptr ||
          decodes.empty() ||
          decodes.size() > static_cast<std::size_t>(hy4::Model::kVecMax) ||
          offset >= prompt.size() || max_input_tokens == 0) {
        return core::engine::BatchExecStatus::kRefused;
      }
      auto& prefill_st = RequireHy4State(prefill_state);
      if (offset != prefill_st.position() || !prefill_st.valid()) {
        return core::engine::BatchExecStatus::kRefused;
      }
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        auto* st = &decodes[i].state.get();
        if (st == &prefill_state || decodes[i].max_tokens == 0) {
          return core::engine::BatchExecStatus::kRefused;
        }
        auto& hst = RequireHy4State(*st);
        if (!hst.session().TapsReady()) {
          return core::engine::BatchExecStatus::kRefused;
        }
        for (std::size_t j = 0; j < i; ++j) {
          if (&decodes[j].state.get() == st) {
            return core::engine::BatchExecStatus::kRefused;
          }
        }
      }
      std::vector<TextDecodeStep> steps;
      const auto dec_status = owner_.batched_decode_.DecodeBatch(decodes, &steps);
      if (dec_status != core::engine::BatchExecStatus::kExecuted) {
        return dec_status;
      }
      for (auto& step : steps) {
        step.execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = decodes.size() + 1};
      }
      *steps_out = std::move(steps);
      chunk_step = owner_.Prefill(prefill_state, prompt, offset, max_input_tokens);
      return core::engine::BatchExecStatus::kExecuted;
    }

   private:
    const Hy4FlashTextRunner& owner_;
  };

  BatchedDecodeOp batched_decode_;
  BatchedAdvanceOp batched_advance_;
  MixedBatchOp mixed_batch_;
};

}  // namespace

std::shared_ptr<TextModelRunner> MakeHy4FlashRunner(
    std::shared_ptr<models::hy4_flash::ServingModel> model,
    std::uint32_t max_context,
    std::optional<core::engine::AttentionGeometry> attention_geometry,
    std::optional<core::engine::MoeGeometry> moe_geometry,
    std::string artifact_fingerprint, std::string draft_fingerprint) {
  return std::make_shared<Hy4FlashTextRunner>(
      std::move(model), max_context, std::move(attention_geometry),
      std::move(moe_geometry), std::move(artifact_fingerprint),
      std::move(draft_fingerprint));
}

}  // namespace mbufo::server
