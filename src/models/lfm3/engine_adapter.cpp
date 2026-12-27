// Lfm3 adapter: thin forwarding over lfm3::Model/Session plus the one-line
// "lfm3" EngineRegistry registration.
#include "src/models/lfm3/engine_adapter.hpp"

#include <utility>

namespace mbufo::models::lfm3 {

Lfm3EngineSession::Lfm3EngineSession(std::shared_ptr<Model> model,
                                     std::unique_ptr<Session> inner)
    : model_(std::move(model)), inner_(std::move(inner)) {}

bool Lfm3EngineSession::Sync(std::span<const std::int32_t> prompt,
                             std::string* error_msg) {
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "lfm3 session is closed";
    return false;
  }
  return inner_->Sync(prompt, error_msg);
}

bool Lfm3EngineSession::Evaluate(std::int32_t token, std::string* error_msg) {
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "lfm3 session is closed";
    return false;
  }
  return inner_->Evaluate(token, error_msg);
}

bool Lfm3EngineSession::Forward(std::span<const std::int32_t> tokens,
                                std::uint32_t start_pos,
                                std::string* error_msg) {
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "lfm3 session is closed";
    return false;
  }
  return inner_->Forward(tokens, start_pos, error_msg);
}

std::span<const float> Lfm3EngineSession::Logits() const noexcept {
  return inner_->Logits();
}

std::uint32_t Lfm3EngineSession::Length() const noexcept {
  return inner_->Length();
}

std::int32_t Lfm3EngineSession::SampleGreedy() {
  return inner_->SampleGreedy();
}

std::size_t Lfm3EngineSession::SnapshotPayloadBytes() const {
  return inner_ == nullptr ? 0 : inner_->SnapshotPayloadBytes();
}

bool Lfm3EngineSession::Snapshot(std::span<std::uint8_t> destination,
                                 std::string* error_msg) const {
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "session is closed";
    return false;
  }
  return inner_->WriteSnapshot(destination, error_msg);
}

bool Lfm3EngineSession::RestoreSnapshot(std::span<const std::uint8_t> payload,
                                        std::string* error_msg) {
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "session is closed";
    return false;
  }
  return inner_->RestoreFromPayload(payload, error_msg);
}

bool Lfm3EngineSession::DecodeStep(std::uint32_t /*max_draft_tokens*/,
                                   core::engine::DecodeOutcome* outcome,
                                   std::string* error_msg) {
  if (outcome == nullptr) {
    if (error_msg != nullptr) *error_msg = "lfm3 DecodeStep: null outcome";
    return false;
  }
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "lfm3 session is closed";
    return false;
  }
  const std::int32_t token = inner_->SampleGreedy();
  if (!inner_->Evaluate(token, error_msg)) return false;
  outcome->token = token;
  outcome->stop = model_->IsStopToken(token);
  outcome->tokens_committed = 1;
  return true;
}

Lfm3EngineModel::Lfm3EngineModel(std::shared_ptr<Model> model)
    : model_(std::move(model)) {}

std::shared_ptr<Lfm3EngineModel> Lfm3EngineModel::Load(
    const std::string& model_path, const ModelOptions& options,
    std::string* error_msg) {
  auto inner = Model::Load(model_path, options, error_msg);
  if (!inner) return nullptr;
  return std::shared_ptr<Lfm3EngineModel>(new Lfm3EngineModel(std::move(inner)));
}

std::shared_ptr<Lfm3EngineModel> Lfm3EngineModel::Load(
    const std::string& model_path, std::string* error_msg) {
  return Load(model_path, ModelOptions{}, error_msg);
}

std::unique_ptr<core::engine::EngineSession> Lfm3EngineModel::CreateSession(
    std::string* error_msg) {
  auto inner = model_->CreateSession(error_msg);
  if (!inner) return nullptr;
  return std::unique_ptr<core::engine::EngineSession>(
      new Lfm3EngineSession(model_, std::move(inner)));
}

std::vector<std::int32_t> Lfm3EngineModel::Tokenize(std::string_view text,
                                                    bool add_bos) const {
  return model_->Tokenize(text, add_bos);
}

std::uint32_t Lfm3EngineModel::VocabSize() const noexcept {
  return model_->VocabSize();
}

std::uint32_t Lfm3EngineModel::MaxContext() const noexcept {
  return model_->MaxContext();
}

std::size_t Lfm3EngineModel::ResidentBytes() const noexcept {
  return model_->ResidentBytes();
}

core::engine::AttentionGeometry DescribeAttentionGeometry(const Model& model) {
  const auto& c = model.weights().config;
  core::engine::AttentionGeometry g;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    core::engine::AttentionGroup a;
    if (c.LayerHasKv(il)) {
      a.kind = core::engine::AttentionKind::kSoftmaxGqa;
      a.heads = c.num_heads;
      a.kv_heads = c.num_kv_heads;
      a.head_dim = c.head_dim;
    } else {
      a.kind = core::engine::AttentionKind::kLinearRecurrent;
      a.kv_format = core::engine::AttentionKvFormat::kModelSpecific;
    }
    g.AddLayer(a);
  }
  return g;
}

core::engine::AttentionKernelInfo DescribeAttentionKernels() {
  core::engine::AttentionKernelInfo k;
  const std::string reason =
      "LFM3 needs per-head sigmoid gating, per-type zero-tail RoPE and a "
      "sliding window; the core dispatcher covers none of these.";
  k.decode = {core::engine::AttentionKernelOrigin::kModelPrivate,
              "lfm3 AttentionF16Window (dense F16 KV, sliding window on SWA layers)",
              reason, "", true,
              core::engine::SplitKOrigin::kModelPrivate,
              "lfm3 uses private F16 split-K reduction with per-head sigmoid gating and zero-tail RoPE"};
  k.prefill = {core::engine::AttentionKernelOrigin::kModelPrivate,
               "lfm3 AttentionF16Window (dense causal, windowed on SWA layers)",
               reason, "", false};
  return k;
}

core::engine::KvSupport DescribeKvSupport() {
  core::engine::KvSupport kv;
  kv.native_modes = core::engine::kKvAllFive;
  kv.default_fallback = core::engine::KvMode::kK8V4;
  return kv;
}

core::engine::AttentionGeometry Lfm3EngineModel::AttentionGeometryInfo() const {
  return DescribeAttentionGeometry(*model_);
}

core::engine::ContinuationDeclaration Lfm3EngineModel::Continuation() const {
  using core::engine::ContinuationFeature;
  return {ContinuationFeature::Yes(), ContinuationFeature::Yes(),
          ContinuationFeature::No("runner-level snapshot only; no cache::Adapter")};
}

core::engine::AttentionKernelInfo Lfm3EngineModel::AttentionKernelsInfo() const {
  return DescribeAttentionKernels();
}

std::string Lfm3EngineModel::ModelName() const { return model_->ModelName(); }

std::string Lfm3EngineModel::Decode(
    std::span<const std::int32_t> tokens) const {
  return model_->Decode(tokens);
}

bool Lfm3EngineModel::IsStopToken(std::int32_t token) const noexcept {
  return model_->IsStopToken(token);
}

std::int32_t Lfm3EngineModel::EosToken() const noexcept {
  return model_->EosToken();
}

namespace {

// One-line "lfm3" registration: maps the generic load request onto
// lfm3::ModelOptions (zero/empty fields keep engine defaults).
const core::engine::EngineRegistrar kRegisterLfm3Engine(
    core::engine::EngineBackendInfo{
        "lfm3", "LFM3 hybrid decoder (conv/full/sliding, f16 KV)"},
    [](const core::engine::EngineLoadRequest& request,
       std::string* error_msg) -> std::shared_ptr<core::engine::EngineModel> {
      ModelOptions options;
      if (request.max_context != 0) {
        options.max_context = request.max_context;
      }
      if (!request.kv_cache_quant.empty()) {
        options.kv_cache_quant = request.kv_cache_quant;
      }
      return Lfm3EngineModel::Load(request.model_path, options, error_msg);
    });

}  // namespace

}  // namespace mbufo::models::lfm3
