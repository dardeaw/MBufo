#ifndef MBUFO_MODELS_GLIMMER_DRAFT_BACKEND_HPP_
#define MBUFO_MODELS_GLIMMER_DRAFT_BACKEND_HPP_

// Glimmer DFlash draft backend: block-diffusion target-bound feature draft.
//
// The muse-glimmer companion draft (dflash-kquant, depth-pruned dense
// decoder) consumes FUSED TARGET hidden states — `fc.weight` maps the
// concatenated tapped-layer features [n_taps * hidden] to the model width
// — and predicts with the TARGET's output head, so temperature-0 greedy
// proposals only. Draft KV lives on the shared blocked-Q8 grid (see
// draft_engine.hpp); no F16 mirror is kept. Reference: llama.cpp
// draft-dflash (fused features injected as draft KV, non-causal block
// decode over [id_last, mask * k]).
//
// Lifecycle mapping onto IDraftBackend:
//   TargetHiddenLayerIds() -> zero-based tapped target layer outputs
//                             (artifact 1-based layer-input numbering
//                             normalized with the 27B N-1 convention).
//   PrimeTargetContext(...)   -> prompt-first priming: fuses every prompt
//                             row (fc + enc norm) and injects it as draft
//                             KV at [0, P) (the draft transformer never
//                             runs over fused rows).
//   AppendTargetContext(...)  -> commit path: rewinds past the last
//                             speculative chain, then encodes the accepted
//                             rows plus the bonus row (positions must extend
//                             the draft length exactly; re-encoding accepted
//                             rows from true features keeps the draft KV
//                             position-exact, no self-loop drift).
//   UpdateTargetHidden(...)   -> unused (base no-op): proposals sample
//                             from the current draft logits, so no per-step
//                             anchor injection is needed; history arrives
//                             via Prime/Append.
//   Propose(...)              -> embeds [id_last, mask * k] with the
//                             target embedding and decodes the block once
//                             (non-causal, full prefix+block visibility),
//                             sampling each mask position greedily. Empty
//                             when not primed, out of room, or
//                             max_tokens == 0.
//   AcceptFeedback(...)       -> records drafted/accepted counters only
//                             (positioning already happened in Append).
//   Rollback semantics        -> the Append rewind; no target KV touched.
//   Snapshots                 -> unsupported (draft sessions expose no
//                             continuation snapshots); base throws.
//   RequiresTargetHiddenStates() == true: every Propose consumes fused
//                             target features (prompt-first, then commits).

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/speculative/draft_backend.hpp"
#include "src/models/glimmer/draft_engine.hpp"
#include "src/models/glimmer/engine.hpp"

namespace mbufo::models::glimmer {

/// Most draft tokens one round proposes: the target verifies [anchor, drafts...] in one batch of at most 32 rows.
inline constexpr std::uint32_t kMaxDraftTokens = 31;

/// Target-bound block-diffusion DFlash draft backend (greedy only).
class GlimmerDflashDraftBackend final : public speculative::IDraftBackend {
 public:
  /// Draft weights bound to one target (head, embedding, tap list); shared by every session's backend.
  struct SharedDraft {
    std::shared_ptr<draft::DraftModel> model;
    std::vector<std::uint32_t> taps;  ///< zero-based tapped target layer outputs
  };
  /// Loads the draft artifact, normalizes the tap list and binds the target output head and embedding.
  [[nodiscard]] static std::shared_ptr<SharedDraft> LoadShared(std::shared_ptr<const Model> target,
                                                              const std::string& draft_model_path,
                                                              std::uint32_t max_context,
                                                              std::string* error_msg = nullptr);
  /// Opens a draft session over already loaded shared draft weights (no weight loading).
  [[nodiscard]] static std::unique_ptr<GlimmerDflashDraftBackend> CreateFromShared(
      std::shared_ptr<SharedDraft> shared, std::uint32_t max_draft_tokens, std::string* error_msg = nullptr);
  /// Creates the backend: loads the draft artifact, normalizes the tap
  /// list, binds the target output head and embedding, and opens a draft
  /// session.
  /// Returns nullptr and sets *error_msg on failure.
  [[nodiscard]] static std::unique_ptr<GlimmerDflashDraftBackend> Create(
      std::shared_ptr<const Model> target,
      const std::string& draft_model_path, std::uint32_t max_context,
      std::uint32_t max_draft_tokens, std::string* error_msg = nullptr);

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "GlimmerDflashDraftBackend";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  [[nodiscard]] std::span<const std::uint32_t> TargetHiddenLayerIds()
      const noexcept override {
    return tap_layers_;
  }

  [[nodiscard]] bool PrimeTargetContext(
      const speculative::DraftTargetContext& context) override;

  /// Primes with the fused features of rows [first, first + rows) only. Every
  /// draft layer attends inside the sliding window, so the last ContextRows()
  /// rows before the frontier (or all of a shorter prefix) give the same
  /// proposals as the whole prefix.
  [[nodiscard]] bool PrimeWindow(std::span<const float> features,
                                 std::uint32_t first);
  /// Trailing target rows a primed draft can still read; SIZE_MAX when the
  /// draft has no window.
  [[nodiscard]] std::size_t ContextRows() const noexcept;

  [[nodiscard]] bool AppendTargetContext(
      const speculative::DraftTargetContext& context,
      std::uint32_t position) override;

  /// Samples the current draft head (position Length) and chains
  /// self-loop rows for the rest. `prompt_tokens`/`current_pos` are
  /// advisory (position must equal the draft length); temperature-0 path
  /// only, sampled proposals are unsupported.
  [[nodiscard]] speculative::DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override;

  [[nodiscard]] std::vector<speculative::DraftProposal> ProposeBatch(
      std::span<const speculative::DraftProposalRequest> requests) override;

  /// One session's part of a joint pending-anchor proposal.
  struct PendingProposal {
    GlimmerDflashDraftBackend* backend{nullptr};
    std::int32_t anchor{0};       ///< last committed token, not forwarded yet
    std::uint32_t position{0};    ///< its position
    std::uint32_t max_tokens{0};  ///< 0: this session does not draft
    std::vector<std::int32_t> tokens;  ///< out: drafts, empty when none
    /// Out: chance that the target accepts drafts 0..i, from the draft's own
    /// probabilities.
    std::vector<float> reach;
  };
  /// Drafts for several sessions of one draft model in one pass (llama.cpp
  /// draft-dflash flow): each block [anchor, mask * k] is decoded at Length(),
  /// the anchor's position. After the target verified [anchor, drafts...],
  /// AppendTargetContext rewinds the block and commits the true rows. False on
  /// a device error.
  [[nodiscard]] static bool ProposePending(std::span<PendingProposal> requests);
  /// Only the first `count` drafts of the last proposal are verified.
  void KeepProposed(std::uint32_t count) noexcept;

  [[nodiscard]] bool SupportsSampledProposals() const noexcept override {
    return false;
  }

  void AcceptFeedback(
      std::span<const tokenization::TokenId> accepted,
      tokenization::TokenId correction_token) override;

  void Reset() noexcept override;

  [[nodiscard]] std::uint64_t drafted() const noexcept { return drafted_; }
  [[nodiscard]] std::uint64_t accepted() const noexcept { return accepted_; }
  [[nodiscard]] bool primed() const noexcept { return primed_; }
  /// Recent chance that the target accepts the next drafted token.
  [[nodiscard]] double AcceptRate() const noexcept {
    return recent_hits_ / (recent_hits_ + recent_misses_);
  }

private:
  GlimmerDflashDraftBackend(std::shared_ptr<draft::DraftModel> draft_model,
                            std::unique_ptr<draft::DraftSession> session,
                            std::vector<std::uint32_t> tap_layers,
                            std::uint32_t max_draft_tokens,
                            std::uint32_t feat_width)
      : draft_model_(std::move(draft_model)),
        draft_session_(std::move(session)),
        tap_layers_(std::move(tap_layers)),
        max_draft_tokens_(max_draft_tokens),
        feat_width_(feat_width) {}

  std::shared_ptr<draft::DraftModel> draft_model_;
  std::unique_ptr<draft::DraftSession> draft_session_;
  std::vector<std::uint32_t> tap_layers_;
  std::uint32_t max_draft_tokens_;
  std::uint32_t feat_width_;
  std::uint32_t propose_pos_{0};
  std::uint32_t proposed_{0};
  bool proposal_active_{false};
  bool primed_{false};
  std::uint64_t drafted_{0};
  std::uint64_t accepted_{0};
  static constexpr double kPriorHits = 3.0;
  static constexpr double kPriorMisses = 1.0;
  double recent_hits_{kPriorHits};
  double recent_misses_{kPriorMisses};
  // Last committed fused-feature row (host, [n_taps * hidden]): the block
  // anchor overwrites it and the next commit restores it, mirroring the
  // reference verify re-injection of the anchor position.
  std::vector<float> tail_feats_;
  bool has_tail_{false};
};

}  // namespace mbufo::models::glimmer

#endif  // MBUFO_MODELS_GLIMMER_DRAFT_BACKEND_HPP_
