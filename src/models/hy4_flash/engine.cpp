#include "src/models/hy4_flash/engine.hpp"

#include <algorithm>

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
  // 41 sparse LatentMoE layers (layer 0 is dense).
  for (std::uint32_t l = cfg_.first_k_dense_replace; l < cfg_.num_hidden_layers; ++l) {
    geo.AddLayer(/*gate_type=*/12, /*up_type=*/12, /*down_type=*/12);  // Q4_K default placeholder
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

Session::Session(const Model& model)
    : model_(model), logits_(model.VocabSize(), 0.0f) {
  kv_view_.mode = model_.Config().kv_mode;
  drafter_.BindSharedKv(kv_view_);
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
  kv_view_.committed_len = static_cast<std::uint32_t>(history_.size());
  drafter_.BindSharedKv(kv_view_);
  return true;
}

std::int32_t Session::SampleGreedy() {
  return static_cast<std::int32_t>(
      std::max_element(logits_.begin(), logits_.end()) - logits_.begin());
}

mbufo::speculative::DraftProposal DflyDraftBackend::Propose(
    std::span<const tokenization::TokenId> /*prompt_tokens*/,
    std::uint32_t current_pos, std::uint32_t /*max_tokens*/) {
  // TODO(port): lift hy4_dfly.cpp using shared_kv_ (KV Share + Index Share).
  mbufo::speculative::DraftProposal p;
  p.start_pos = current_pos;
  return p;
}

std::vector<mbufo::speculative::DraftProposal> DflyDraftBackend::ProposeBatch(
    std::span<const mbufo::speculative::DraftProposalRequest> requests) {
  // Joint DFly2 batch pass (weights read once per round; paired with PlanJointDrafts).
  return mbufo::speculative::IDraftBackend::ProposeBatch(requests);
}

}  // namespace mbufo::models::hy4_flash
