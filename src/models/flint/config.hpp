#ifndef MBUFO_MODELS_FLINT_CONFIG_HPP_
#define MBUFO_MODELS_FLINT_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace mbufo::models::flint {

/// Parsed hyperparameters for `general.architecture == "flint"` GGUF artifacts
/// (Recursive Flint v1.1 39.8B-A2.5B: 2 dense + 47 MoE layers, 256 experts
/// top-6 + shared expert, hybrid SWA-513/RoPE + Full/NoPE GQA with learned
/// per-head attention sinks).
struct FlintConfig {
  std::string model_name;
  std::uint32_t vocab_size{150144};
  std::uint32_t hidden_size{2048};
  std::uint32_t intermediate_size{6144};
  std::uint32_t num_layers{49};
  std::uint32_t num_q_heads{32};
  std::uint32_t num_kv_heads{4};
  std::uint32_t head_dim{128};
  std::vector<bool> is_swa_layer;
  std::vector<bool> has_rope_layer;

  std::uint32_t context_length{262144};
  std::uint32_t sliding_window{513};
  float rms_norm_eps{1e-6F};
  float rope_theta{10000.0F};

  // Leading dense layers + Sigmoid-routed MoE + Shared Expert.
  std::uint32_t leading_dense_blocks{2};
  std::uint32_t expert_count{256};
  std::uint32_t expert_used_count{6};
  std::uint32_t expert_ffn_size{512};
  std::uint32_t shared_expert_ffn_size{1024};
  bool expert_weights_norm{true};
  float expert_weights_scale{1.0F};
  std::uint32_t expert_gating_func{2};  // 2 = sigmoid

  std::vector<std::int32_t> eog_token_ids;

  [[nodiscard]] static std::optional<FlintConfig> FromGguf(
      const core::GgufReader& gguf, std::string* error_msg = nullptr);
};

}  // namespace mbufo::models::flint

#endif  // MBUFO_MODELS_FLINT_CONFIG_HPP_
