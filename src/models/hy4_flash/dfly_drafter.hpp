#ifndef MBUFO_MODELS_HY4_FLASH_DFLY_DRAFTER_HPP_
#define MBUFO_MODELS_HY4_FLASH_DFLY_DRAFTER_HPP_

// DFly2 / DFly2.1 speculative draft backend implementing MBufo IDraftBackend.
// Zero extra KV overhead: shares target sparse MLA KV and compressed indexer
// selections via Hy4SharedKvView. Supports ProposeBatch() for concurrent
// PlanJointDrafts verification (same pattern as Inkling DsparkBatch).
// Implementation ports ref-hy4-gufo-extension/runtime/hy4_dfly.{hpp,cpp}.

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/speculative/draft_backend.hpp"
#include "src/core/speculative/draft_plan.hpp"
#include "src/models/hy4_flash/kv_scheme.hpp"

namespace mbufo::models::hy4_flash {

class DflyDraftBackend final : public mbufo::speculative::IDraftBackend {
 public:
  DflyDraftBackend() = default;
  ~DflyDraftBackend() override = default;

  [[nodiscard]] std::string_view Name() const noexcept override {
    return "Hy4Dfly2";
  }

  [[nodiscard]] bool RequiresTargetHiddenStates() const noexcept override {
    return true;
  }

  void BindSharedKv(Hy4SharedKvView view) noexcept { shared_kv_ = view; }

  [[nodiscard]] mbufo::speculative::DraftProposal Propose(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t current_pos, std::uint32_t max_tokens) override;

  /// Joint batch drafting across concurrent lanes (weights read once per round).
  [[nodiscard]] std::vector<mbufo::speculative::DraftProposal> ProposeBatch(
      std::span<const mbufo::speculative::DraftProposalRequest> requests) override;

  void AcceptFeedback(std::span<const tokenization::TokenId> accepted,
                      tokenization::TokenId correction_token) override;

  void Reset() noexcept override {
    shared_kv_.committed_len = 0;
    accept_model_.Reset();
    last_drafted_ = 0;
  }

 private:
  Hy4SharedKvView shared_kv_{};
  mbufo::speculative::MeasuredAcceptModel accept_model_{0.90, 0.70, 2.0};
  std::size_t last_drafted_{0};
};

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_DFLY_DRAFTER_HPP_
