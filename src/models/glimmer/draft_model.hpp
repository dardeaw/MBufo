#ifndef MBUFO_MODELS_GLIMMER_DRAFT_MODEL_HPP_
#define MBUFO_MODELS_GLIMMER_DRAFT_MODEL_HPP_

// DFlash draft artifact description: `dflash` GGUF (EAGLE-style feature
// draft, e.g. 5 layers x hidden 6656, QK-norm, no attention gate, no
// post-norms, all-SWA). The draft consumes fused TARGET hidden states —
// `fc.weight` maps the concatenated tapped-layer features
// [n_taps * hidden] to the model width — and predicts with the TARGET's
// output head, so the artifact carries no embedding and no vocabulary
// head of its own (vocab comes from the target at backend bind time).
// Q4_K/Q6_K weights are dequantized to F32 once at load (the draft is
// tiny); KV lives on the shared blocked-Q8 grid.
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace mbufo::models::glimmer::draft {

struct DraftConfig {
  std::uint32_t num_layers{0};
  std::uint32_t hidden_size{0};
  std::uint32_t intermediate_size{0};
  std::uint32_t num_heads{0};
  std::uint32_t num_kv_heads{0};
  std::uint32_t head_dim{0};
  // No vocabulary in the artifact (the draft predicts with the target
  // head); the backend fills this from the target model.
  std::uint32_t vocab_size{0};
  std::uint32_t context_length{0};
  float rope_theta{500000.0F};
  float rms_eps{1e-5F};
  std::uint32_t sliding_window{2048};
  // GGUF layer-INPUT numbering (1-based); the backend normalizes these to
  // zero-based tapped layer outputs (27B DFlash2 convention).
  std::vector<std::uint32_t> target_layer_ids;
  // Block-diffusion mask token (`tokenizer.ggml.mask_token_id` in the
  // artifact): proposals decode [id_last, mask * k] in one block.
  std::uint32_t mask_token_id{0};
  // DFlash2 (muse-glimmer 1.5): per-layer dynamic short convolutions and a
  // selector lattice over the top-k candidates. All zero for DFlash1.
  std::uint32_t block_size{16};
  std::uint32_t conv_kernel{0};
  std::uint32_t conv_group{0};
  std::uint32_t selector_rank{0};
  std::uint32_t selector_top_k{0};
  float logit_scale{0.0F};              ///< draft-side scale of the head logits (0 = none)
  float final_logit_softcapping{0.0F};  ///< draft-side soft cap of the head logits (0 = none)
  [[nodiscard]] bool dflash2() const noexcept { return selector_rank != 0; }
  [[nodiscard]] std::uint32_t conv_projected() const noexcept {
    return conv_group == 0 ? 0 : 2 * conv_kernel * (hidden_size / conv_group);
  }

  [[nodiscard]] static std::optional<DraftConfig> FromGguf(
      const core::GgufReader& gguf, std::string* error_msg = nullptr);
};

struct DraftTensorRef {
  // Device-resident weights. Q4_K matrices stay PACKED (type 12; read through the shared K-quant GEMV, ~0.56 byte/weight), Q6_K too (type 14,
  // through the multi-token WMMA kernel, ~0.82 byte/weight);
  // other matrices (Q8_0, ...) are dequantized once to F16 (type 1) and vectors (norms) to F32 (type 0). The block
  // forward of the draft is weight-bandwidth bound, so the old all-F32 mirror (10 GB) made every proposal cost ~100 ms.
  // Matrices follow the GGUF [K, M] convention (reduction dim contiguous): GEMM callers pass
  // m = rows(out-dim), k = cols(in-dim) with the matching config sizes.
  const void* device{nullptr};
  int type{0};  ///< GgmlType code of the device bytes: 0 = F32, 1 = F16, 12 = Q4_K (packed), 14 = Q6_K (packed)
  std::uint64_t cols{0};  ///< file dims[0] (reduction dim)
  std::uint64_t rows{0};  ///< file dims[1] (output dim)
  [[nodiscard]] bool empty() const noexcept { return device == nullptr; }
};

struct DraftLayerWeights {
  DraftTensorRef attn_norm;
  DraftTensorRef wq;
  DraftTensorRef wk;
  DraftTensorRef wv;
  DraftTensorRef attn_q_norm;
  DraftTensorRef attn_k_norm;
  DraftTensorRef wo;
  DraftTensorRef ffn_norm;
  DraftTensorRef ffn_gate;
  DraftTensorRef ffn_up;
  DraftTensorRef ffn_down;
  // DFlash2 only: F32 [side][tap][hidden] base taps and F16 projections
  // hidden -> 2 * kernel * groups of the per-token tap coefficients.
  DraftTensorRef attn_conv_base;
  DraftTensorRef attn_conv_proj;
  DraftTensorRef ffn_conv_base;
  DraftTensorRef ffn_conv_proj;
};

struct DraftModelWeights {
  DraftConfig config;
  std::vector<DraftLayerWeights> layers;
  /// Feature-fusion projection [n_taps * hidden -> hidden] (file order).
  DraftTensorRef fc;
  /// RMSNorm over the fused features (encoder norm).
  DraftTensorRef enc_norm;
  DraftTensorRef output_norm;
  // DFlash2 only: F16 selector tables [vocab][rank] and the [rank][hidden]
  // gate projection.
  DraftTensorRef selector_hidden;
  DraftTensorRef selector_prev;
  DraftTensorRef selector_next;

  [[nodiscard]] static std::optional<DraftModelWeights> Bind(
      const core::GgufReader& reader,
      std::vector<void*>& owned /* device mirrors live here */,
      std::string* error_msg = nullptr);
};

}  // namespace mbufo::models::glimmer::draft

#endif  // MBUFO_MODELS_GLIMMER_DRAFT_MODEL_HPP_
