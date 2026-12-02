#pragma once
// Host multi-head attention on already normalised / rotated Q, K, V (the op
// graph's reference path while no NPU attention kernel exists; also what the
// NPU attention work is measured against, see tools/bench/npu_attn_bench.cpp).
//
// Layouts are row-major [n, heads * head_dim] for Q and [n, kv_heads *
// head_dim] for K and V; `ctx` is [n, heads * head_dim]. Grouped-query
// attention maps head h to kv head h / (heads / kv_heads).

#include <cstddef>

namespace mbufo::core::npu {

struct HostAttentionParams {
  std::size_t n{0};
  std::size_t heads{0};
  std::size_t kv_heads{0};
  std::size_t head_dim{0};
  float scale{1.0F};      ///< score multiplier (1/sqrt(head_dim) usually)
  bool causal{false};     ///< key j visible to query i only for j <= i
  std::size_t window{0};  ///< > 0: only keys with |i - j| <= window
};

/// Computes ctx = softmax(scale * Q K^T + mask) V. `ctx` is fully written.
void HostAttention(const float* q, const float* k, const float* v,
                   const HostAttentionParams& p, float* ctx);

}  // namespace mbufo::core::npu