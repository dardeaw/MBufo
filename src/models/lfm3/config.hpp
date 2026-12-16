#ifndef MBUFO_MODELS_LFM3_CONFIG_HPP_
#define MBUFO_MODELS_LFM3_CONFIG_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "src/core/gguf_reader.hpp"

namespace mbufo::models::lfm3 {

enum class LayerKind : std::uint8_t {
  kConv,
  kFullAttention,
  kSlidingAttention,
};

/// Architecture parameters of an `lfm3` GGUF artifact (the format produced by
/// tools/convert/lfm3_vl_to_gguf.py). Every value is read from the file; the
/// runtime is the 24-layer hybrid (gated short-conv / full / sliding
/// attention) decoder with sandwich norms.
struct Config {
  std::uint32_t num_layers{0};        ///< lfm3.block_count, 24.
  std::uint32_t hidden_size{0};       ///< lfm3.embedding_length, 2048.
  std::uint32_t intermediate_size{0}; ///< lfm3.feed_forward_length, 7680.
  std::uint32_t num_heads{0};         ///< lfm3.attention.head_count, 16.
  std::uint32_t num_kv_heads{0};      ///< lfm3.attention.head_count_kv, 4.
  std::uint32_t head_dim{0};          ///< lfm3.head_dim, 128.
  std::uint32_t vocab_size{0};        ///< from token_embd shape, 128000.
  std::uint32_t context_length{0};    ///< lfm3.context_length, 128000.
  float rms_eps{1e-5F};               ///< lfm3.attention.layer_norm_rms_epsilon.

  bool sandwich_norm{true};           ///< lfm3.sandwich_norm.
  std::uint32_t sliding_window{0};    ///< lfm3.sliding_window, 256.
  std::uint32_t conv_kernel{7};       ///< lfm3.conv_kernel (conv_L_cache).
  float rope_theta_full{1e6F};        ///< lfm3.rope.full_theta.
  float rope_partial_full{0.5F};      ///< lfm3.rope.full_partial.
  float rope_theta_sliding{1e4F};     ///< lfm3.rope.sliding_theta.

  std::vector<LayerKind> layer_kinds;  ///< lfm3.layer_types, per layer.

  [[nodiscard]] bool LayerIsAttention(std::uint32_t layer) const noexcept {
    return layer < layer_kinds.size() &&
           layer_kinds[layer] != LayerKind::kConv;
  }
  [[nodiscard]] bool LayerIsSliding(std::uint32_t layer) const noexcept {
    return layer < layer_kinds.size() &&
           layer_kinds[layer] == LayerKind::kSlidingAttention;
  }
  /// Layers that own a KV cache (attention layers; conv layers keep only the
  /// short-conv rolling state).
  [[nodiscard]] bool LayerHasKv(std::uint32_t layer) const noexcept {
    return LayerIsAttention(layer);
  }

  [[nodiscard]] static std::optional<Config> FromGguf(
      const core::GgufReader& gguf, std::string* error_msg = nullptr);
};

}  // namespace mbufo::models::lfm3

#endif  // MBUFO_MODELS_LFM3_CONFIG_HPP_
