#pragma once
// Host multi-head attention on already normalised / rotated Q, K, V (the op
// graph's reference path while no NPU attention kernel exists; also what the
// NPU attention work is measured against, see tools/bench/npu_attn_bench.cpp).
//
// Layouts are row-major [n, heads * head_dim] for Q and [n, kv_heads *
// head_dim] for K and V; `ctx` is [n, heads * head_dim]. Grouped-query
// attention maps head h to kv head h / (heads / kv_heads).

#include <cstddef>
#include <span>

namespace mbufo::core::npu {

/// Rows [begin, end) of a batch that form one text. Its keys are the first
/// `prefix` rows of HostAttentionParams::prefix_k / prefix_v, then its own.
struct HostAttentionSegment {
  std::size_t begin{0};
  std::size_t end{0};
  std::size_t prefix{0};
};

/// Bias of a key's place on a grid of `cols` columns (SAM's decomposed relative
/// positions), added to the scaled score: row[i, h, j / cols] +
/// col[i, h, j % cols] for query i, head h and key j of its text.
struct HostAttentionGridBias {
  const float* row{nullptr};  ///< [n, heads, rows]
  const float* col{nullptr};  ///< [n, heads, cols]
  std::size_t rows{0};
  std::size_t cols{0};
};

struct HostAttentionParams {
  std::size_t n{0};
  std::size_t heads{0};
  std::size_t kv_heads{0};
  std::size_t head_dim{0};
  float scale{1.0F};      ///< score multiplier (1/sqrt(head_dim) usually)
  bool causal{false};     ///< key j visible to query i only for j <= i
  std::size_t window{0};  ///< > 0: only keys with |i - j| <= window
  /// Texts that must not see each other; empty = the n rows are one text.
  std::span<const HostAttentionSegment> segments{};
  /// Keys and values of rows computed earlier, same layout as K and V.
  const float* prefix_k{nullptr};
  const float* prefix_v{nullptr};
  /// Every text must then hold grid->rows * grid->cols keys.
  const HostAttentionGridBias* grid{nullptr};
};

/// Computes ctx = softmax(scale * Q K^T + mask) V. `ctx` is fully written.
void HostAttention(const float* q, const float* k, const float* v,
                   const HostAttentionParams& p, float* ctx);

}  // namespace mbufo::core::npu
