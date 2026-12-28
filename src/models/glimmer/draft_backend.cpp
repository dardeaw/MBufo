// GlimmerDflashDraftBackend IDraftBackend surface + "glimmer-dflash"
// registration (27B DFlash2 pattern: target-bound, requires_target_model).
//
// The round-critical paths (prime/append/propose over fused target
// features) live here; the greedy accept comparison and the target commit
// stay model-side in Session::SpeculativeRound. The draft is block
// diffusion (reference: llama.cpp draft-dflash): fused features seed the
// draft KV, proposals decode [id_last, mask * k] non-causally.

#include "src/models/glimmer/draft_backend.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "src/core/speculative/draft_registry.hpp"
#include "src/models/glimmer/engine.hpp"

namespace mbufo::models::glimmer {

std::shared_ptr<GlimmerDflashDraftBackend::SharedDraft> GlimmerDflashDraftBackend::LoadShared(
    std::shared_ptr<const Model> target, const std::string& draft_model_path, std::uint32_t max_context,
    std::string* error_msg) {
  if (target == nullptr) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = "glimmer-dflash backend needs a target model";
    return nullptr;
  }
  if (draft_model_path.empty()) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = "glimmer-dflash backend needs draft_model_path";
    return nullptr;
  }
  std::string error;
  draft::DraftModelOptions draft_options;
  draft_options.max_context = max_context != 0 ? max_context : target->MaxContext();
  auto draft_model = draft::DraftModel::Load(draft_model_path, draft_options, {}, &error);
  if (draft_model == nullptr) {
    if (error_msg != nullptr) *error_msg = "glimmer-dflash draft load failed: " + error;
    return nullptr;
  }
  // Normalize the artifact's 1-based layer-input taps to zero-based layer outputs (27B DFlash2 convention: the
  // converter numbers layer inputs, MBufo taps layer outputs).
  std::vector<std::uint32_t> taps;
  taps.reserve(draft_model->TargetLayerIds().size());
  const std::uint32_t num_target_layers = target->weights().config.num_layers;
  for (const std::uint32_t encoded : draft_model->TargetLayerIds()) {
    if (encoded == 0 || encoded > num_target_layers) {
      if (error_msg != nullptr) *error_msg = "glimmer-dflash tap layer out of range";
      return nullptr;
    }
    taps.push_back(encoded - 1);
  }
  if (taps.empty()) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = "glimmer-dflash draft has no tap layers";
    return nullptr;
  }
  const auto& tc = target->weights().config;
  draft::TargetHead head;
  head.output = target->weights().output;
  head.logit_scale = tc.logit_scale;
  head.final_logit_softcapping = tc.final_logit_softcapping;
  head.vocab_size = tc.vocab_size;
  if (head.output.empty() || head.vocab_size == 0) {
    if (error_msg != nullptr) *error_msg = "glimmer-dflash target head is missing";
    return nullptr;
  }
  draft_model->SetTargetHead(head);
  draft::TargetEmbed embed;
  embed.device = target->weights().token_embd.device;
  embed.type = target->weights().token_embd.type;
  if (embed.device == nullptr) {
    if (error_msg != nullptr) *error_msg = "glimmer-dflash target embedding is missing";
    return nullptr;
  }
  if (tc.hidden_size != draft_model->HiddenSize()) {
    if (error_msg != nullptr) *error_msg = "glimmer-dflash target/draft hidden size mismatch";
    return nullptr;
  }
  if (draft_model->MaskTokenId() == 0 || draft_model->MaskTokenId() >= tc.vocab_size) {
    if (error_msg != nullptr) *error_msg = "glimmer-dflash mask token id is invalid";
    return nullptr;
  }
  draft_model->SetTargetEmbed(embed);
  auto shared = std::make_shared<SharedDraft>();
  shared->model = std::move(draft_model);
  shared->taps = std::move(taps);
  return shared;
}

std::unique_ptr<GlimmerDflashDraftBackend> GlimmerDflashDraftBackend::CreateFromShared(
    std::shared_ptr<SharedDraft> shared, std::uint32_t max_draft_tokens, std::string* error_msg) {
  if (shared == nullptr || shared->model == nullptr) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = "glimmer-dflash backend needs loaded draft weights";
    return nullptr;
  }
  if (max_draft_tokens == 0) max_draft_tokens = 4;
  if (max_draft_tokens > kMaxDraftTokens) max_draft_tokens = kMaxDraftTokens;
  if (shared->model->IsDflash2() && shared->model->BlockSize() > 1 && max_draft_tokens > shared->model->BlockSize() - 1)
    max_draft_tokens = shared->model->BlockSize() - 1;  // the selector is trained on one block  // target verify width - 1 (anchor row)
  std::string error;
  auto session = shared->model->CreateSession(&error);
  if (session == nullptr) {
    if (error_msg != nullptr) *error_msg = "glimmer-dflash session failed: " + error;
    return nullptr;
  }
  const std::uint32_t feat_width = static_cast<std::uint32_t>(shared->taps.size()) * shared->model->HiddenSize();
  return std::unique_ptr<GlimmerDflashDraftBackend>(new GlimmerDflashDraftBackend(
      shared->model, std::move(session), shared->taps, max_draft_tokens, feat_width));
}

std::unique_ptr<GlimmerDflashDraftBackend> GlimmerDflashDraftBackend::Create(
    std::shared_ptr<const Model> target, const std::string& draft_model_path, std::uint32_t max_context,
    std::uint32_t max_draft_tokens, std::string* error_msg) {
  auto shared = LoadShared(std::move(target), draft_model_path, max_context, error_msg);
  if (shared == nullptr) return nullptr;
  return CreateFromShared(std::move(shared), max_draft_tokens, error_msg);
}

std::size_t GlimmerDflashDraftBackend::ContextRows() const noexcept {
  const std::size_t window = draft_model_->SlidingWindow();
  // The visible range is aligned down to 4 rows and a block may rewind behind
  // the frontier by its own length.
  return window == 0 ? std::numeric_limits<std::size_t>::max()
                     : window + 2 * (kMaxDraftTokens + 1);
}

bool GlimmerDflashDraftBackend::PrimeTargetContext(
    const speculative::DraftTargetContext& context) {
  if (context.prompt_tokens.empty() || context.hidden_size != feat_width_ ||
      context.prompt_hidden_states.size() !=
          context.prompt_tokens.size() * feat_width_) {
    Reset();
    return false;
  }
  return PrimeWindow(context.prompt_hidden_states, 0);
}

bool GlimmerDflashDraftBackend::PrimeWindow(std::span<const float> features,
                                            std::uint32_t first) {
  Reset();
  if (features.empty() || features.size() % feat_width_ != 0)
    return false;
  const auto rows = static_cast<std::uint32_t>(features.size() / feat_width_);
  if (rows > draft_model_->MaxContext() ||
      first > draft_model_->MaxContext() - rows)
    return false;
  std::string error;
  if (!draft_session_->PrimeRows(features, rows, first, &error))
    return false;
  // Carry the last primed row: the next block overwrites position rows-1
  // with the anchor, and the commit restores it from this saved copy
  // (reference: the verify batch re-injects the anchor position with true
  // target features).
  tail_feats_.assign(features.end() - feat_width_, features.end());
  has_tail_ = true;
  primed_ = true;
  return true;
}

bool GlimmerDflashDraftBackend::AppendTargetContext(
    const speculative::DraftTargetContext& context, std::uint32_t position) {
  if (!primed_ || context.hidden_size != feat_width_ ||
      context.prompt_hidden_states.size() !=
          context.prompt_tokens.size() * feat_width_ ||
      context.prompt_tokens.empty()) {
    return false;
  }
  // Drop the last speculative chain, then encode the committed rows at
  // their exact positions (re-encoding from true features keeps the draft
  // KV position-exact; the bonus row is included). The proposal stays
  // active across the rewind: AcceptFeedback (called after the commit)
  // consumes the drafted/accepted counters and clears it.
  // The block overlaps the committed prefix by one row (the anchor
  // overwrote position propose_pos_): rewind there, then the commit rows
  // land exactly at [position, ...). The overwritten anchor row is restored
  // from the carried tail (true target features saved at the previous
  // prime/commit); without this the most recent prefix row stays
  // anchor-derived and later masks lose coordination.
  std::vector<float> commit_feats;
  std::uint32_t commit_pos = position;
  std::uint32_t commit_rows =
      static_cast<std::uint32_t>(context.prompt_tokens.size());
  if (proposal_active_) {
    std::string error;
    if (!draft_session_->Rewind(propose_pos_, &error)) {
      return false;
    }
    if (draft_session_->Length() != propose_pos_) {
      return false;
    }
    if (has_tail_ && tail_feats_.size() == feat_width_ &&
        propose_pos_ + 1 == position) {
      commit_feats.reserve(
          (static_cast<std::size_t>(commit_rows) + 1) * feat_width_);
      commit_feats.insert(commit_feats.end(), tail_feats_.begin(),
                          tail_feats_.end());
      commit_feats.insert(commit_feats.end(),
                          context.prompt_hidden_states.begin(),
                          context.prompt_hidden_states.end());
      commit_pos = position - 1;
      commit_rows += 1;
    }
  } else if (draft_session_->Length() != position) {
    return false;
  }
  std::string error;
  const float* feat_ptr = commit_feats.empty()
                              ? context.prompt_hidden_states.data()
                              : commit_feats.data();
  if (!draft_session_->PrimeRows(
          std::span<const float>(feat_ptr,
                                 static_cast<std::size_t>(commit_rows) *
                                     feat_width_),
          commit_rows, commit_pos, &error)) {
    return false;
  }
  // Carry the last committed row for the next anchor restore.
  tail_feats_.assign(context.prompt_hidden_states.end() - feat_width_,
                     context.prompt_hidden_states.end());
  has_tail_ = true;
  return true;
}

speculative::DraftProposal GlimmerDflashDraftBackend::Propose(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t current_pos, std::uint32_t max_tokens) {
  speculative::DraftProposal out;
  out.start_pos = current_pos;
  out.from_lookup = false;
  if (!primed_ || max_tokens == 0)
    return out;
  auto& session = *draft_session_;
  if (session.Length() != current_pos)
    return out;
  // The anchor is the last committed token (reference block position 0).
  if (prompt_tokens.size() != current_pos || prompt_tokens.empty())
    return out;
  if (current_pos == 0)
    return out;
  // Reference block layout (llama.cpp draft-dflash): the anchor overwrites
  // the last committed row, masks append after it. Block rows cover
  // [P-1, P+k); the draft length advances by k (one overlapping row).
  std::uint32_t k = std::min(max_tokens, max_draft_tokens_);
  if (current_pos + k > draft_model_->MaxContext()) {
    k = current_pos < draft_model_->MaxContext()
            ? draft_model_->MaxContext() - current_pos
            : 0;
  }
  if (k == 0)
    return out;
  const std::uint32_t base = session.Length();
  const std::uint32_t block_pos = base - 1;
  draft::DraftSession::BlockLane lane{
      .session = &session,
      .anchor = static_cast<std::int32_t>(prompt_tokens.back()),
      .start_pos = block_pos,
      .count = k};
  if (!draft::DraftSession::ProposeBlocks({&lane, 1})) {
    (void)session.Rewind(base, nullptr);
    return speculative::DraftProposal{};
  }
  out.tokens.assign(lane.tokens.begin(), lane.tokens.end());
  propose_pos_ = block_pos;
  proposed_ = k;
  proposal_active_ = true;
  return out;
}

std::vector<speculative::DraftProposal> GlimmerDflashDraftBackend::ProposeBatch(
    std::span<const speculative::DraftProposalRequest> requests) {
  if (requests.size() < 2)
    return IDraftBackend::ProposeBatch(requests);
  std::vector<GlimmerDflashDraftBackend*> backends;
  backends.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto* backend =
        dynamic_cast<GlimmerDflashDraftBackend*>(requests[index].backend);
    if (backend == nullptr || backend->draft_model_ != draft_model_ ||
        requests[index].temperature > 0.0F) {
      return IDraftBackend::ProposeBatch(requests);
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (backends[previous] == backend)
        throw std::invalid_argument("Glimmer DFlash batch repeats a session");
    }
    backends.push_back(backend);
  }
  std::vector<speculative::DraftProposal> out(requests.size());
  std::vector<draft::DraftSession::BlockLane> lanes;
  std::vector<std::size_t> owners;
  std::vector<std::uint32_t> bases;
  lanes.reserve(requests.size());
  owners.reserve(requests.size());
  bases.reserve(requests.size());
  for (std::size_t index = 0; index < requests.size(); ++index) {
    auto& self = *backends[index];
    const auto& req = requests[index];
    out[index].start_pos = req.position;
    if (!self.primed_ || req.tokens.empty() || req.max_tokens == 0)
      continue;
    auto& session = *self.draft_session_;
    const std::uint32_t base = session.Length();
    if (base == 0 || req.position != base)
      continue;
    std::uint32_t k = std::min(req.max_tokens, self.max_draft_tokens_);
    const std::uint32_t room = self.draft_model_->MaxContext();
    if (req.position + k > room)
      k = req.position < room ? room - req.position : 0;
    if (k == 0)
      continue;
    lanes.push_back({.session = &session,
                     .anchor = static_cast<std::int32_t>(req.tokens.back()),
                     .start_pos = base - 1,
                     .count = k});
    owners.push_back(index);
    bases.push_back(base);
  }
  if (lanes.empty())
    return out;
  if (!draft::DraftSession::ProposeBlocks(lanes)) {
    for (std::size_t i = 0; i < lanes.size(); ++i)
      (void)lanes[i].session->Rewind(bases[i], nullptr);
    return std::vector<speculative::DraftProposal>(requests.size());
  }
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const std::size_t owner = owners[i];
    auto& self = *backends[owner];
    auto& lane = lanes[i];
    out[owner].tokens.assign(lane.tokens.begin(), lane.tokens.end());
    self.propose_pos_ = lane.start_pos;
    self.proposed_ = lane.count;
    self.proposal_active_ = true;
  }
  return out;
}

bool GlimmerDflashDraftBackend::ProposePending(
    std::span<PendingProposal> requests) {
  std::vector<draft::DraftSession::BlockLane> lanes;
  std::vector<PendingProposal*> owners;
  for (PendingProposal& request : requests) {
    auto& self = *request.backend;
    request.tokens.clear();
    request.reach.clear();
    // The draft holds features for every committed token but the anchor.
    const std::uint32_t base = self.draft_session_->Length();
    const std::uint32_t room = self.draft_model_->MaxContext();
    const std::uint32_t k =
        std::min({request.max_tokens, self.max_draft_tokens_,
                  base + 1 < room ? room - base - 1 : 0});
    if (!self.primed_ || k == 0 || base != request.position)
      continue;
    lanes.push_back({.session = self.draft_session_.get(),
                     .anchor = request.anchor,
                     .start_pos = base,
                     .count = k});
    owners.push_back(&request);
  }
  if (lanes.empty())
    return true;
  if (!draft::DraftSession::ProposeBlocks(lanes)) {
    for (const auto& lane : lanes)
      (void)lane.session->Rewind(lane.start_pos, nullptr);
    return false;
  }
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    auto& self = *owners[i]->backend;
    auto& lane = lanes[i];
    lane.probabilities.resize(lane.tokens.size(),
                              static_cast<float>(self.AcceptRate()));
    float reach = 1.0F;
    for (const float p : lane.probabilities)
      owners[i]->reach.push_back(reach *= p);
    owners[i]->tokens = std::move(lane.tokens);
    self.propose_pos_ = lane.start_pos;
    self.proposed_ = lane.count;
    self.proposal_active_ = true;
  }
  return true;
}

void GlimmerDflashDraftBackend::KeepProposed(std::uint32_t count) noexcept {
  proposed_ = std::min(proposed_, count);
}

void GlimmerDflashDraftBackend::AcceptFeedback(
    std::span<const tokenization::TokenId> accepted,
    tokenization::TokenId correction_token) {
  (void)correction_token;
  if (!proposal_active_)
    return;
  drafted_ += proposed_;
  const std::size_t hits =
      std::min(accepted.size(), static_cast<std::size_t>(proposed_));
  accepted_ += hits;
  constexpr double kKeep = 0.85;
  recent_hits_ = recent_hits_ * kKeep + static_cast<double>(hits);
  recent_misses_ = recent_misses_ * kKeep + (hits < proposed_ ? 1.0 : 0.0);
  proposal_active_ = false;
}

void GlimmerDflashDraftBackend::Reset() noexcept {
  (void)draft_session_->Rewind(0, nullptr);
  drafted_ = 0;
  accepted_ = 0;
  recent_hits_ = kPriorHits;
  recent_misses_ = kPriorMisses;
  proposal_active_ = false;
  primed_ = false;
  tail_feats_.clear();
  has_tail_ = false;
}

namespace {

bool RegisterGlimmerDflashDraftBackend() {
  speculative::RegisterDraftBackend(
      speculative::DraftBackendInfo{
          .name = "glimmer-dflash",
          .description =
              "Muse-Glimmer DFlash EAGLE-style feature draft "
              "(target-bound; prompt-first priming on fused tapped-layer "
              "features, greedy only, draft KV on the shared blocked-Q8 "
              "grid, predicts with the target head)",
          .requires_target_model = true,
          .requires_session = false,
      },
      [](const speculative::DraftBackendRequest& request,
         std::string* error_msg) -> std::unique_ptr<speculative::IDraftBackend> {
        if (request.target_kind != "glimmer" ||
            request.target_model == nullptr) {
          if (error_msg != nullptr) {
            *error_msg =
                "glimmer-dflash backend requires a glimmer target model "
                "(target_kind=\"glimmer\")";
          }
          return nullptr;
        }
        if (request.draft_model_path.empty()) {
          if (error_msg != nullptr) {
            *error_msg = "glimmer-dflash backend requires draft_model_path "
                         "(muse-glimmer DFlash GGUF)";
          }
          return nullptr;
        }
        auto target =
            std::static_pointer_cast<const Model>(request.target_model);
        std::uint32_t max_tokens = request.max_draft_tokens == 0
                                       ? 4u
                                       : request.max_draft_tokens;
        if (max_tokens > kMaxDraftTokens) {
          max_tokens = kMaxDraftTokens;
        }
        return GlimmerDflashDraftBackend::Create(
            std::move(target), request.draft_model_path, request.max_context,
            max_tokens, error_msg);
      });
  return true;
}

const bool kGlimmerDflashDraftRegistered = RegisterGlimmerDflashDraftBackend();

}  // namespace

}  // namespace mbufo::models::glimmer
