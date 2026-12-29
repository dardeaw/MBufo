#include "src/models/hy4_flash/engine.hpp"

#include <algorithm>
#include <limits>

#include "src/core/speculative/draft_plan.hpp"
#include "src/core/speculative/draft_registry.hpp"

namespace mbufo::models::hy4_flash {

using namespace mbufo::core::engine;

std::unique_ptr<EngineSession> Model::CreateSession(std::string* /*error_msg*/) {
  return std::make_unique<Session>(*this);
}

std::vector<std::int32_t> Model::Tokenize(std::string_view /*text*/,
                                          bool /*add_bos*/) const {
  // TODO(port): lift tokenizer.{hpp,cpp} + pretokenizer.{hpp,cpp} from ref-hy4-gufo-extension.
  return {};
}

ContinuationDeclaration Model::Continuation() const {
  // Declared unsupported until device serialization kernels are ported from
  // ref-hy4-gufo-extension/continuation_adapter.{hpp,cpp}.
  return ContinuationDeclaration{
      .snapshot = ContinuationFeature::No(
          "hy4_flash scaffold: MLA/indexer + SWA ring + Engram snapshot serialization not yet ported"),
      .runner_prefix_reuse = ContinuationFeature::No(
          "hy4_flash scaffold: hy4_flash_runner prefix Snapshot/RestoreOrFork not yet wired"),
      .component_cache = ContinuationFeature::No(
          "hy4_flash scaffold: requires snapshot support before cache::Adapter integration"),
  };
}

AttentionGeometry Model::AttentionGeometryInfo() const {
  AttentionGeometry geo;
  const AttentionKvFormat kv_fmt =
      cfg_.kv_mode == KvMode::kF16         ? AttentionKvFormat::kF16
      : cfg_.kv_mode == KvMode::kBlockedQ8 ? AttentionKvFormat::kBlockedQ8
                                           : AttentionKvFormat::kModelSpecific;
  for (std::uint32_t l = 0; l < cfg_.num_hidden_layers; ++l) {
    if (Hy4Config::IsSparseMlaLayer(l)) {
      geo.AddLayer(AttentionGroup{
          .kind = AttentionKind::kMla,
          .heads = cfg_.num_attention_heads,
          .kv_heads = cfg_.num_key_value_heads,
          .head_dim = cfg_.kv_lora_rank + cfg_.qk_rope_head_dim,
          .window = 0,
          .sink = false,
          .kv_format = kv_fmt,
      });
    } else {
      geo.AddLayer(AttentionGroup{
          .kind = AttentionKind::kSoftmaxGqa,
          .heads = cfg_.swa_num_attention_heads,
          .kv_heads = cfg_.swa_num_attention_heads,
          .head_dim = cfg_.qk_nope_head_dim + cfg_.qk_rope_head_dim,
          .window = cfg_.sliding_window,
          .sink = cfg_.learnable_sink,
          .kv_format = kv_fmt,
      });
    }
  }
  return geo;
}

AttentionKernelInfo Model::AttentionKernelsInfo() const {
  AttentionKernelInfo info;
  info.decode.origin = AttentionKernelOrigin::kModelPrivate;
  info.decode.kernel = "hy4_mla_dsa_and_swa_sink";
  info.decode.private_reason =
      "11 layers use MLA with compressed top-k indexer (kv_lora_rank=512, topk=2048); "
      "31 layers use 512-token SWA ring buffer with learnable sinks";
  info.decode.row_invariant = true;
  info.prefill.origin = AttentionKernelOrigin::kModelPrivate;
  info.prefill.kernel = "hy4_prefill_mla_swa";
  info.prefill.private_reason = info.decode.private_reason;
  info.prefill.row_invariant = false;
  return info;
}

MoeGeometry Model::MoeGeometryInfo() const {
  MoeGeometry geo;
  for (std::uint32_t l = cfg_.first_k_dense_replace; l < cfg_.num_hidden_layers; ++l) {
    geo.AddLayer(/*gate_type=*/12, /*up_type=*/12, /*down_type=*/12);
  }
  geo.experts = cfg_.n_routed_experts;
  geo.top_k = cfg_.num_experts_per_tok;
  geo.hidden = cfg_.hidden_size;
  geo.expert_ff = cfg_.moe_intermediate_size;
  geo.shared_ff = cfg_.moe_intermediate_size * cfg_.n_shared_experts;
  return geo;
}

MoeKernelInfo Model::MoeKernelsInfo() const {
  MoeKernelInfo info;
  info.origin = MoeKernelOrigin::kModelPrivate;
  info.gate_up_kernel = "hy4_latent_moe_gu";
  info.down_kernel = "hy4_latent_moe_down";
  info.private_reason =
      "LatentMoE with sigmoid top-16 router, expert correction bias, routed scaling 3.998, "
      "and 4-stream Identity Hyper-Connections (iHC)";
  info.masks_inactive_slots = true;
  info.graph_capture_safe = true;
  return info;
}

bool Model::AttachImage(std::span<const std::uint8_t> encoded_image,
                        std::string* error_msg) {
  if (encoded_image.empty()) {
    if (error_msg != nullptr) *error_msg = "hy4_flash AttachImage: empty payload";
    return false;
  }
  // TODO(port): wire vision encoder from ref-hy4-gufo-extension/runtime/hy4_vision*.
  return true;
}

Session::Session(const Model& model)
    : model_(model), logits_(model.VocabSize(), 0.0f) {
  kv_view_.mode = model_.Config().kv_mode;
  drafter_.BindSharedKv(kv_view_);
}

void Session::MaskPadding(std::span<float> row_logits) const noexcept {
  const std::size_t usable = model_.Config().vocab_unpadded;
  if (usable >= row_logits.size()) return;
  std::fill(row_logits.begin() + static_cast<std::ptrdiff_t>(usable),
            row_logits.end(), -std::numeric_limits<float>::infinity());
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg) {
  const auto action = ClassifySyncPrefix(history_, prompt, model_.MaxContext());
  switch (action) {
    case SyncPrefix::kInvalid:
      if (error_msg != nullptr) *error_msg = "hy4_flash Sync: empty prompt or context overflow";
      return false;
    case SyncPrefix::kIdentical:
      return true;
    case SyncPrefix::kAppend: {
      const auto tail = prompt.subspan(history_.size());
      return Forward(tail, static_cast<std::uint32_t>(history_.size()), error_msg);
    }
    case SyncPrefix::kReset:
      history_.clear();
      kv_view_.committed_len = 0;
      drafter_.Reset();
      return Forward(prompt, 0, error_msg);
  }
  return false;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  const std::int32_t one[1] = {token};
  return Forward(one, static_cast<std::uint32_t>(history_.size()), error_msg);
}

bool Session::Forward(std::span<const std::int32_t> tokens,
                      std::uint32_t start_pos, std::string* error_msg) {
  if (tokens.empty()) return true;
  if (start_pos + tokens.size() > model_.MaxContext()) {
    if (error_msg != nullptr) *error_msg = "hy4_flash Forward: context overflow";
    return false;
  }
  // TODO(port): lift hy4_forward.cpp + kernels/rocm/hy4_*.hip.cpp from ref-hy4-gufo-extension.
  if (start_pos == 0) history_.clear();
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  MaskPadding(logits_);
  kv_view_.committed_len = static_cast<std::uint32_t>(history_.size());
  drafter_.BindSharedKv(kv_view_);
  return true;
}

std::int32_t Session::SampleGreedy() {
  MaskPadding(logits_);
  return static_cast<std::int32_t>(
      std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
}

bool Session::DecodeStep(std::uint32_t max_draft_tokens,
                         DecodeOutcome* outcome, std::string* error_msg) {
  if (outcome == nullptr) {
    if (error_msg != nullptr) *error_msg = "hy4_flash DecodeStep: null outcome";
    return false;
  }
  const std::int32_t tok = SampleGreedy();
  if (!Evaluate(tok, error_msg)) return false;
  // TODO(port): invoke drafter_.Propose(..., max_draft_tokens) + verify loop once DFly2 kernels land.
  (void)max_draft_tokens;
  outcome->token = tok;
  outcome->stop = (tok == model_.Config().eos_token_id);
  outcome->tokens_committed = 1;
  return true;
}

bool Session::AttendSegment(const Hy4Segment& seg, std::uint32_t layer,
                            std::string* /*error_msg*/) {
  (void)seg;
  (void)layer;
  return true;
}

bool Session::ForwardJoint(const Hy4JointBatchPlan& plan,
                           std::string* error_msg) {
  if (plan.empty()) return true;
  Session& lead = *plan.segments.front().session;
  const Hy4Config& cfg = lead.model_.Config();

  for (std::uint32_t l = 0; l < cfg.num_hidden_layers; ++l) {
    if (Hy4Config::IsEngramLayer(l) && lead.model_.engram_.IsOpen()) {
      std::vector<float> unused_emb;
      if (!lead.model_.engram_.LookupRows(l, plan.packed_tokens, &unused_emb,
                                          error_msg)) {
        return false;
      }
    }
    for (const auto& seg : plan.segments) {
      if (!seg.session->AttendSegment(seg, l, error_msg)) return false;
    }
  }

  for (const auto& seg : plan.segments) {
    Session& s = *seg.session;
    if (seg.pos == 0) s.history_.clear();
    s.history_.insert(s.history_.end(), seg.tokens.begin(), seg.tokens.end());
    s.MaskPadding(s.logits_);
    s.kv_view_.committed_len = static_cast<std::uint32_t>(s.history_.size());
    s.drafter_.BindSharedKv(s.kv_view_);
  }
  return true;
}

bool Session::AdvanceJoint(std::span<Session* const> lanes,
                           std::span<const std::int32_t> tokens,
                           Session* chunk,
                           std::span<const std::int32_t> chunk_tokens,
                           std::string* error_msg) {
  if (lanes.size() != tokens.size()) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash AdvanceJoint: lanes/tokens size mismatch";
    }
    return false;
  }
  if (lanes.empty() && (chunk == nullptr || chunk_tokens.empty())) return true;
  Session* ref = !lanes.empty() ? lanes.front() : chunk;
  const Hy4Config& cfg = ref->model_.Config();

  std::vector<Hy4Segment> raw;
  raw.reserve(lanes.size() + (chunk != nullptr && !chunk_tokens.empty() ? 1 : 0));
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    Hy4Segment seg;
    seg.session = lanes[i];
    seg.pos = lanes[i] != nullptr ? lanes[i]->Length() : 0;
    seg.n = 1;
    seg.kind = Hy4SegmentKind::kDecode;
    seg.tokens = tokens.subspan(i, 1);
    raw.push_back(seg);
  }
  if (chunk != nullptr && !chunk_tokens.empty()) {
    Hy4Segment seg;
    seg.session = chunk;
    seg.pos = chunk->Length();
    seg.n = static_cast<std::uint32_t>(chunk_tokens.size());
    seg.kind = Hy4SegmentKind::kPrefillChunk;
    seg.tokens = chunk_tokens;
    raw.push_back(seg);
  }

  Hy4JointBatchPlan plan;
  if (!BuildHy4JointBatchPlan(raw, ref->model_.MaxContext(), cfg, &plan,
                              error_msg)) {
    return false;
  }
  return ForwardJoint(plan, error_msg);
}

bool Session::PrefillJointBatch(std::span<const Hy4PrefillRequest> requests,
                                std::string* error_msg) {
  if (requests.empty()) return true;
  Session* ref = requests.front().session;
  if (ref == nullptr) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash PrefillJointBatch: null session";
    }
    return false;
  }
  std::vector<Hy4JointBatchPlan> plans;
  if (!BuildHy4JointPrefillPlans(requests, ref->model_.MaxContext(),
                                 ref->model_.Config(), &plans, error_msg)) {
    return false;
  }
  for (const auto& plan : plans) {
    if (!ForwardJoint(plan, error_msg)) return false;
  }
  return true;
}

mbufo::speculative::DraftProposal DflyDraftBackend::Propose(
    std::span<const tokenization::TokenId> /*prompt_tokens*/,
    std::uint32_t current_pos, std::uint32_t /*max_tokens*/) {
  // TODO(port): lift hy4_dfly.cpp using shared_kv_ (KV Share + Index Share).
  mbufo::speculative::DraftProposal p;
  p.start_pos = current_pos;
  return p;
}

void DflyDraftBackend::AcceptFeedback(
    std::span<const tokenization::TokenId> accepted,
    tokenization::TokenId /*correction_token*/) {
  if (last_drafted_ > 0) {
    accept_model_.Observe(last_drafted_, accepted.size());
    last_drafted_ = 0;
  }
}

std::vector<mbufo::speculative::DraftProposal> DflyDraftBackend::ProposeBatch(
    std::span<const mbufo::speculative::DraftProposalRequest> requests) {
  auto proposals = mbufo::speculative::IDraftBackend::ProposeBatch(requests);
  // Apply MBufo shared PlanDrafts with measured per-step acceptance until the
  // DFly2 head emits per-token confidence probabilities.
  std::vector<std::vector<float>> reach(proposals.size());
  for (std::size_t i = 0; i < proposals.size(); ++i) {
    reach[i].resize(proposals[i].tokens.size());
    accept_model_.FillReach(reach[i]);
  }
  constexpr std::size_t kMaxVerifyRows = 16;
  const auto keep = mbufo::speculative::PlanDrafts(
      reach, /*fixed=*/0, kMaxVerifyRows,
      [](std::size_t rows) { return 20.0f + 2.0f * static_cast<float>(rows); });
  for (std::size_t i = 0; i < proposals.size(); ++i) {
    if (keep[i] < proposals[i].tokens.size()) {
      proposals[i].tokens.resize(keep[i]);
    }
  }
  if (!proposals.empty()) {
    last_drafted_ = proposals[0].tokens.size();
  }
  return proposals;
}

namespace {

bool RegisterHy4DflyDraftBackend() {
  mbufo::speculative::RegisterDraftBackend(
      mbufo::speculative::DraftBackendInfo{
          .name = "hy4-dfly",
          .description =
              "Hy4-Flash DFly2/2.1 draft backend (zero extra KV; shares target "
              "sparse MLA KV and indexer selections)",
          .requires_target_model = false,
          .requires_session = false,
      },
      [](const mbufo::speculative::DraftBackendRequest&,
         std::string*) -> std::unique_ptr<mbufo::speculative::IDraftBackend> {
        return std::make_unique<DflyDraftBackend>();
      });
  return true;
}

const bool kHy4DflyDraftRegistered = RegisterHy4DflyDraftBackend();

}  // namespace


bool EngramTable::LookupRows(std::uint32_t /*layer_id*/,
                             std::span<const std::int32_t> /*tokens*/,
                             std::vector<float>* out_embeddings,
                             std::string* error_msg) const {
  if (!open_) {
    if (error_msg != nullptr) *error_msg = "EngramTable is not open";
    return false;
  }
  if (out_embeddings != nullptr) out_embeddings->clear();
  return true;
}

}  // namespace mbufo::models::hy4_flash
