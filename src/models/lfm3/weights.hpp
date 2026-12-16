#ifndef MBUFO_MODELS_LFM3_WEIGHTS_HPP_
#define MBUFO_MODELS_LFM3_WEIGHTS_HPP_

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/lfm3/config.hpp"

namespace mbufo::models::lfm3 {

/// Non-owning view of one GGUF tensor (llama convention): `cols` is the
/// contiguous reduction length (ne[0]) and `rows` is ne[1]; each row holds
/// `cols` elements. `device` is the engine-owned device mirror (the GGUF
/// mmap is host-only); null until Model::Load mirrors it.
struct TensorRef {
  const void* data{nullptr};
  const void* device{nullptr};
  std::size_t size_bytes{0};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  /// Encoded bytes of one row (`cols` elements) in this format.
  [[nodiscard]] std::size_t RowBytes() const noexcept;
};

struct LayerWeights {
  bool is_attention{false};   ///< attention layer (else gated short-conv).
  bool is_sliding{false};     ///< sliding_attention subset of attention.

  TensorRef attn_norm;              ///< [hidden] operator_norm
  TensorRef post_attention_norm;    ///< [hidden] post_operator_norm (sandwich)
  TensorRef ffn_norm;               ///< [hidden]
  TensorRef post_ffn_norm;          ///< [hidden] post_ffn_norm (sandwich)

  // Attention tensors (empty on conv layers).
  TensorRef wq;          ///< [hidden -> heads * head_dim]
  TensorRef wk;          ///< [hidden -> kv_heads * head_dim]
  TensorRef wv;          ///< [hidden -> kv_heads * head_dim]
  TensorRef wo;          ///< [heads * head_dim -> hidden]
  TensorRef attn_gate;   ///< [heads] per-head sigmoid gate projection
  TensorRef attn_q_norm; ///< [head_dim] per-head RMSNorm gain
  TensorRef attn_k_norm; ///< [head_dim] per-head RMSNorm gain

  // Conv tensors (empty on attention layers).
  TensorRef ssm_in;      ///< [hidden -> 3*hidden] B/C/x projection
  TensorRef ssm_conv1d;  ///< [hidden, conv_kernel] depthwise causal conv (tap-major rows)
  TensorRef ssm_out;     ///< [hidden -> hidden]

  TensorRef ffn_gate;    ///< [hidden -> intermediate]
  TensorRef ffn_up;      ///< [hidden -> intermediate]
  TensorRef ffn_down;    ///< [intermediate -> hidden]
};

struct ModelWeights {
  Config config;
  std::vector<LayerWeights> layers;
  TensorRef token_embd;   ///< [hidden -> vocab]
  TensorRef output_norm;  ///< [hidden] embedding_norm
  TensorRef output;       ///< [hidden -> vocab], tied to token_embd when empty

  /// Binds and validates the artifact. Tensor payloads stay mapped.
  [[nodiscard]] static std::optional<ModelWeights> Bind(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

}  // namespace mbufo::models::lfm3

#endif  // MBUFO_MODELS_LFM3_WEIGHTS_HPP_
