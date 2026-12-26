#include "src/models/laguna/engine_adapter.hpp"

#include <utility>

namespace mbufo::models::laguna {

LagunaEngineSession::LagunaEngineSession(std::shared_ptr<Model> model,
                                         std::unique_ptr<Session> inner)
    : model_(std::move(model)), inner_(std::move(inner)) {}

bool LagunaEngineSession::Sync(std::span<const std::int32_t> prompt,
                               std::string* error_msg) {
  return inner_->Sync(prompt, error_msg);
}

bool LagunaEngineSession::Evaluate(std::int32_t token, std::string* error_msg) {
  return inner_->Evaluate(token, error_msg);
}

bool LagunaEngineSession::Forward(std::span<const std::int32_t> tokens,
                                  std::uint32_t start_pos,
                                  std::string* error_msg) {
  return inner_->Forward(tokens, start_pos, error_msg);
}

std::span<const float> LagunaEngineSession::Logits() const noexcept {
  return inner_->Logits();
}

std::uint32_t LagunaEngineSession::Length() const noexcept {
  return inner_->Length();
}

std::int32_t LagunaEngineSession::SampleGreedy() {
  return inner_->SampleGreedy();
}

std::size_t LagunaEngineSession::SnapshotPayloadBytes() const {
  return inner_ == nullptr ? 0 : inner_->SnapshotPayloadBytes();
}

bool LagunaEngineSession::Snapshot(std::span<std::uint8_t> destination, std::string* error_msg) const {
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "session is closed";
    return false;
  }
  return inner_->WriteSnapshot(destination, error_msg);
}

bool LagunaEngineSession::RestoreSnapshot(std::span<const std::uint8_t> payload, std::string* error_msg) {
  if (inner_ == nullptr) {
    if (error_msg != nullptr) *error_msg = "session is closed";
    return false;
  }
  return inner_->RestoreFromPayload(payload, error_msg);
}

bool LagunaEngineSession::DecodeStep(std::uint32_t,
                                     core::engine::DecodeOutcome* outcome,
                                     std::string* error_msg) {
  const std::int32_t tok = inner_->SampleGreedy();
  if (!inner_->Evaluate(tok, error_msg)) return false;
  if (outcome != nullptr) {
    outcome->token = tok;
    outcome->stop = model_->IsStopToken(tok);
    outcome->tokens_committed = 1;
  }
  return true;
}

LagunaEngineModel::LagunaEngineModel(std::shared_ptr<Model> model)
    : model_(std::move(model)) {}

std::shared_ptr<LagunaEngineModel> LagunaEngineModel::Load(
    const std::string& model_path, const ModelOptions& options,
    std::string* error_msg) {
  auto m = Model::Load(model_path, options, error_msg);
  if (m == nullptr) return nullptr;
  return std::shared_ptr<LagunaEngineModel>(new LagunaEngineModel(std::move(m)));
}

std::unique_ptr<core::engine::EngineSession> LagunaEngineModel::CreateSession(
    std::string* error_msg) {
  auto s = model_->CreateSession(error_msg);
  if (s == nullptr) return nullptr;
  return std::make_unique<LagunaEngineSession>(model_, std::move(s));
}

std::vector<std::int32_t> LagunaEngineModel::Tokenize(std::string_view text,
                                                      bool add_bos) const {
  return model_->Tokenize(text, add_bos);
}

std::uint32_t LagunaEngineModel::VocabSize() const noexcept {
  return model_->VocabSize();
}

std::uint32_t LagunaEngineModel::MaxContext() const noexcept {
  return model_->MaxContext();
}

std::size_t LagunaEngineModel::ResidentBytes() const noexcept {
  return model_->ResidentBytes();
}

std::string LagunaEngineModel::ModelName() const {
  return model_->ModelName();
}

core::engine::AttentionGeometry DescribeAttentionGeometry(const Model& model) {
  const auto& cfg = model.weights().config;
  core::engine::AttentionGeometry g;
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    core::engine::AttentionGroup a;
    a.heads = cfg.q_heads_per_layer[l];
    a.kv_heads = cfg.num_kv_heads;
    a.head_dim = cfg.head_dim;
    a.window = cfg.is_swa_layer[l] ? cfg.sliding_window : 0U;
    a.sink = false;
    g.AddLayer(a);
  }
  return g;
}

core::engine::AttentionGeometry LagunaEngineModel::AttentionGeometryInfo() const {
  return DescribeAttentionGeometry(*model_);
}

core::engine::ContinuationDeclaration LagunaEngineModel::Continuation() const {
  using core::engine::ContinuationFeature;
  return {ContinuationFeature::Yes(), ContinuationFeature::Yes(), ContinuationFeature::No("runner-level snapshot only; no cache::Adapter")};
}

core::engine::AttentionKernelInfo DescribeAttentionKernels() {
  core::engine::AttentionKernelInfo k;
  k.decode = {core::engine::AttentionKernelOrigin::kModelPrivate,
              "laguna f16 SWA+per-head-gate decode",
              "F16 SWA with per-head attention gate; core dispatcher does not carry per-head gated softmax attention",
              "", false,
              core::engine::SplitKOrigin::kModelPrivate,
              "laguna decodes F16 SWA with per-head attention gate via private split-K kernel"};
  k.prefill = {core::engine::AttentionKernelOrigin::kModelPrivate,
               "laguna f16 SWA+per-head-gate prefill",
               "F16 SWA with per-head attention gate; core WMMA prefill kernels do not carry per-head gated attention",
               "", false};
  return k;
}

core::engine::KvSupport DescribeKvSupport() {
  core::engine::KvSupport kv;
  kv.native_modes = core::engine::KvMode::kF16;
  kv.default_fallback = core::engine::KvMode::kF16;
  kv.fallback_reason = "laguna attention kernels currently support F16 KV only";
  kv.baseline_gap_reason = "laguna supports F16 only; BlockedKvView Q8/K8V4 integration is tracked for B-1";
  return kv;
}

core::engine::AttentionKernelInfo LagunaEngineModel::AttentionKernelsInfo() const {
  return DescribeAttentionKernels();
}

core::engine::MoeGeometry DescribeMoeGeometry(const Model& model) {
  const auto& w = model.weights();
  const auto& cfg = w.config;
  core::engine::MoeGeometry g;
  g.experts = cfg.expert_count;
  g.top_k = cfg.expert_used_count;
  g.hidden = cfg.hidden_size;
  g.expert_ff = cfg.expert_ffn_size;
  g.shared_ff = cfg.shared_expert_ffn_size;
  for (const auto& l : w.layers) {
    if (!l.is_moe) continue;
    g.AddLayer(static_cast<int>(l.ffn_gate_exps.type),
               static_cast<int>(l.ffn_up_exps.type),
               static_cast<int>(l.ffn_down_exps.type));
  }
  return g;
}

core::engine::MoeGeometry LagunaEngineModel::MoeGeometryInfo() const {
  return DescribeMoeGeometry(*model_);
}

core::engine::MoeKernelInfo DescribeMoeKernels() {
  core::engine::MoeKernelInfo k;
  k.origin = core::engine::MoeKernelOrigin::kCoreRowDot;
  k.gate_up_kernel = "core LaunchDecodeMoeKQuant / RoutedF16Gemm";
  k.down_kernel = "core LaunchDecodeMoeKQuant / RoutedF16Gemm";
  k.masks_inactive_slots = true;
  return k;
}

core::engine::MoeKernelInfo LagunaEngineModel::MoeKernelsInfo() const {
  return DescribeMoeKernels();
}

namespace {
const core::engine::EngineRegistrar kLagunaRegistrar(
    core::engine::EngineBackendInfo{
        .name = "laguna",
        .description = "Laguna 2.1 S/XS hybrid SWA+YaRN MoE (f16 KV)",
        .moe = true,
        .attention = true,
    },
    [](const core::engine::EngineLoadRequest& req, std::string* err)
        -> std::shared_ptr<core::engine::EngineModel> {
      ModelOptions opts;
      if (req.max_context > 0) opts.max_context = req.max_context;
      if (!req.kv_cache_quant.empty()) opts.kv_cache_quant = req.kv_cache_quant;
      return LagunaEngineModel::Load(req.model_path, opts, err);
    });
}  // namespace

}  // namespace mbufo::models::laguna
