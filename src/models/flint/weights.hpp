#ifndef MBUFO_MODELS_FLINT_WEIGHTS_HPP_
#define MBUFO_MODELS_FLINT_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/flint/config.hpp"

namespace mbufo::models::flint {

struct TensorRef {
  const void* data{nullptr};
  void* device{nullptr};
  void* tiled_f16{nullptr};  // optional pre-tiled F16 copy for 38-TFLOP/s prefill
  core::GgmlType type{core::GgmlType::kF32};
  std::size_t size_bytes{0};
  std::uint64_t rows{0};
  std::uint64_t cols{0};
  std::uint64_t depth{1};

  [[nodiscard]] bool empty() const noexcept { return data == nullptr; }
  [[nodiscard]] std::uint64_t RowBytes() const noexcept {
    if (rows == 0 || depth == 0) return 0;
    return size_bytes / (rows * depth);
  }
  [[nodiscard]] std::uint64_t ExpertStrideBytes() const noexcept {
    if (depth == 0) return 0;
    return size_bytes / depth;
  }
};

struct LayerWeights {
  bool is_swa{false};
  bool has_rope{false};
  bool is_moe{false};

  TensorRef attn_norm;
  TensorRef wq;
  TensorRef wk;
  TensorRef wv;
  TensorRef wo;
  TensorRef attn_q_norm;
  TensorRef attn_k_norm;
  TensorRef attn_sinks;
  void* wqkv_tiled_f16{nullptr};  // concatenated [wq; wk; wv] tiled F16 for prefill

  TensorRef ffn_norm;
  // Dense (layer < leading_dense_blocks)
  TensorRef ffn_gate;
  TensorRef ffn_up;
  TensorRef ffn_down;

  // MoE (layer >= leading_dense_blocks)
  TensorRef ffn_gate_inp;
  TensorRef ffn_gate_exps;
  TensorRef ffn_up_exps;
  TensorRef ffn_down_exps;
  TensorRef ffn_gate_shexp;
  TensorRef ffn_up_shexp;
  TensorRef ffn_down_shexp;
};

struct ModelWeights {
  FlintConfig config;
  TensorRef token_embd;
  TensorRef output_norm;
  TensorRef output;
  std::vector<LayerWeights> layers;

  [[nodiscard]] static std::optional<ModelWeights> LoadFromGguf(
      const core::GgufReader& reader, std::string* error_msg = nullptr);
};

}  // namespace mbufo::models::flint

#endif  // MBUFO_MODELS_FLINT_WEIGHTS_HPP_
