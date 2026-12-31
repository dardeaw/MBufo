#ifndef MBUFO_MODELS_INKLING_DSPARK_HPP_
#define MBUFO_MODELS_INKLING_DSPARK_HPP_

#include <hip/hip_runtime.h>

#include <array>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/inkling/weights.hpp"

namespace mbufo::models::inkling {

/// Block-diffusion drafter for Inkling-2-Mini: the model's own 3-layer
/// DSpark, or incoai's 5-layer DFlash2 (gguf arch `dflash`, 5 blocks, with a
/// candidate selector). Both propose up to 7 tokens after an anchor; the
/// target verifies every proposal exactly, so drafter arithmetic is not part
/// of the numerical contract. The class name is historic: `DsparkModel`
/// serves all kinds, discriminated by `kind()`.
/// Neutrino-2's eagle3 head (`Kind::kEagle3`, declared by
/// `neutrino2.draft_kind=eagle3_v2_nf4_g128_v2`) shares the 3-layer ctx
/// shape but mixes per-channel and recurs through `rec_norm` over a
/// restricted vocabulary; its taps are the loop-pass outputs + final
/// norm, not the DSpark taps, so it must never be served by the DSpark
/// forward paths (they fail loudly for this kind until wired).
class DsparkModel {
public:
  enum class Kind { kDspark, kDflash2, kEagle3 };
  static constexpr std::uint32_t kNumLayers = 3;  // DSpark layers (DFlash2: 5)
  static constexpr std::uint32_t kBlockSize = 8;
  static constexpr std::uint32_t kMaxDraft = kBlockSize - 1;  // 7
  static constexpr std::uint32_t kNumTargetLayers = 4;

  ~DsparkModel();
  DsparkModel(const DsparkModel&) = delete;
  DsparkModel& operator=(const DsparkModel&) = delete;

  [[nodiscard]] static std::unique_ptr<DsparkModel> Load(
      const std::string& dspark_path, std::uint32_t hidden_size,
      std::uint32_t vocab_size, std::string* error_msg);

  [[nodiscard]] std::size_t ResidentBytes() const noexcept {
    return resident_bytes_;
  }
  [[nodiscard]] std::uint32_t MaxDraft() const noexcept { return kMaxDraft; }
  [[nodiscard]] Kind kind() const noexcept { return kind_; }
  /// Drafter layer count (3 for DSpark, 5 for DFlash2).
  [[nodiscard]] std::uint32_t NumLayers() const noexcept {
    return kind_ == Kind::kDflash2 ? 5U : kNumLayers;
  }
  [[nodiscard]] const std::array<std::uint32_t, kNumTargetLayers>&
  TargetLayers() const noexcept {
    return target_layers_;
  }

  struct Impl;
  [[nodiscard]] Impl& impl() const noexcept { return *impl_; }

private:
  DsparkModel() = default;
  std::unique_ptr<Impl> impl_;
  Kind kind_{Kind::kDspark};
  std::size_t resident_bytes_{0};
  std::array<std::uint32_t, kNumTargetLayers> target_layers_{5, 23, 41, 48};
};

class DsparkSession {
public:
  ~DsparkSession();
  DsparkSession(const DsparkSession&) = delete;
  DsparkSession& operator=(const DsparkSession&) = delete;

  [[nodiscard]] static std::unique_ptr<DsparkSession> Create(
      const DsparkModel& model, std::uint32_t max_context,
      std::uint32_t vocab_rows, hipStream_t stream, std::string* error_msg);

  /// Store target hidden states [4][n_tokens, hidden] at
  /// [start_pos..start_pos+n_tokens) into DSpark context KV cache.
  [[nodiscard]] bool CaptureContext(
      const std::array<const float*, DsparkModel::kNumTargetLayers>& target_h,
      std::uint32_t start_pos, std::uint32_t n_tokens, std::string* error_msg);

  /// Propose `n_draft` (1..7) tokens from `anchor_token` at `anchor_pos`.
  [[nodiscard]] bool DraftBlock(
      std::int32_t anchor_token, std::uint32_t anchor_pos,
      std::uint32_t n_draft, const TensorRef& target_token_embd,
      const TensorRef& target_output, std::vector<std::int32_t>* out_drafts,
      std::string* error_msg,
      const TensorRef* target_token_embd_norm = nullptr);

  struct Snapshot {
    std::uint32_t pos{0};
    std::uint32_t kv_dim{0};
    std::uint32_t hidden{0};
    // Sized for the 5-layer DFlash2; DSpark uses the first 3.
    std::array<std::vector<std::uint16_t>, 5> k_ctx;
    std::array<std::vector<std::uint16_t>, 5> v_ctx;
    std::vector<float> markov_ctx;
    // Eagle3: recurrent states of the last captured rows and their positions.
    std::vector<float> eagle_states;
    std::uint32_t eagle_base{0};
    std::uint32_t eagle_count{0};
    // Range of positions with valid context.
    std::uint32_t ctx_first{0};
    std::uint32_t ctx_valid{0};

    [[nodiscard]] std::size_t PayloadBytes() const noexcept {
      std::size_t total =
          (markov_ctx.size() + eagle_states.size()) * sizeof(float);
      for (std::size_t i = 0; i < k_ctx.size(); ++i) {
        total += (k_ctx[i].size() + v_ctx[i].size()) * sizeof(std::uint16_t);
      }
      return total;
    }
  };

  [[nodiscard]] std::size_t SnapshotBytes(std::uint32_t pos) const noexcept;
  [[nodiscard]] bool SaveSnapshot(std::uint32_t pos, Snapshot* out,
                                  std::string* error_msg) const;
  [[nodiscard]] bool RestoreSnapshot(const Snapshot& snap,
                                     std::string* error_msg);

  /// Keeps the drafting context at the end of the prompt, and returns to it
  /// after generation moved on. Rewind only after a successful mark.
  [[nodiscard]] bool MarkFrontier(std::string* error_msg);
  [[nodiscard]] bool RewindToFrontier(std::string* error_msg);

private:
  [[nodiscard]] bool CopyFrontier(bool save, std::string* error_msg);
  // First context row of `layer` a snapshot at `pos` has to keep.
  [[nodiscard]] std::uint32_t FirstContextRow(std::uint32_t layer,
                                              std::uint32_t pos) const noexcept;
  friend class DsparkBatch;
  DsparkSession() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// DFlash2 drafting and context capture for several sessions in one pass, so
/// the drafter's weights are read once per round. One instance per model.
class DsparkBatch {
public:
  static constexpr std::uint32_t kMaxLanes = 8;
  static constexpr std::uint32_t kMaxRows = kMaxLanes * DsparkModel::kBlockSize;

  struct Capture {
    DsparkSession* session{nullptr};
    std::uint32_t row{0};  // first row in the target features
    std::uint32_t n{0};
    std::uint32_t pos{0};
  };
  struct Draft {
    DsparkSession* session{nullptr};
    std::int32_t anchor_token{0};
    std::uint32_t anchor_pos{0};
    std::array<std::int32_t, DsparkModel::kMaxDraft> tokens{};
    /// The selector's probability of each token among its candidates.
    std::array<float, DsparkModel::kMaxDraft> confidence{};
  };

  ~DsparkBatch();
  DsparkBatch(const DsparkBatch&) = delete;
  DsparkBatch& operator=(const DsparkBatch&) = delete;

  /// Null for a DSpark drafter (per-lane drafting) or when device memory is
  /// short; DFlash2 and Eagle3 drafters get merged batch drafting/capture.
  [[nodiscard]] static std::unique_ptr<DsparkBatch> Create(
      const DsparkModel& model, std::uint32_t vocab_rows,
      std::uint32_t usable_vocab, std::string* error_msg);

  /// Stores the target features of every lane; at most kMaxRows rows.
  [[nodiscard]] bool CaptureContext(
      const std::array<const float*, DsparkModel::kNumTargetLayers>& target_h,
      std::span<const Capture> lanes, hipStream_t stream,
      std::string* error_msg);

  /// Proposes a full block (kMaxDraft tokens) for every lane.
  [[nodiscard]] bool DraftBlocks(std::span<Draft> lanes,
                                 const TensorRef& target_token_embd,
                                 const TensorRef& target_output,
                                 const TensorRef& target_token_embd_norm,
                                 hipStream_t stream, std::string* error_msg);

private:
  DsparkBatch() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mbufo::models::inkling

#endif  // MBUFO_MODELS_INKLING_DSPARK_HPP_
