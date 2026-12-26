#ifndef MBUFO_MODELS_HY4_FLASH_KV_SCHEME_HPP_
#define MBUFO_MODELS_HY4_FLASH_KV_SCHEME_HPP_

// MBufo Hybrid KV Cache scheme for Hy4-Flash (hy_v4_flash):
//   - 11 Sparse/MLA layers: compressed latent KV (kv_lora_rank=512 + rope=64)
//     stored in F16 / Blocked-Q8 (34 B per 32 elems) / K8V4, paired with the
//     compressed indexer cache (index_head_dim=128, topk=2048).
//   - 31 Sliding-Window layers: fixed 512-token ring buffer (zero growth past
//     window=512) with learnable softmax sinks.
//   - DFly2 / DFly2.1 drafter: zero extra KV allocation (KV Share + Index Share
//     directly referencing the target's sparse MLA KV and indexer selections).

#include <cstddef>
#include <cstdint>

#include "src/models/hy4_flash/config.hpp"

namespace mbufo::models::hy4_flash {

struct Hy4KvBudget {
  std::size_t mla_bytes_per_token{0};       // across all 11 sparse MLA layers
  std::size_t indexer_bytes_per_token{0};   // across all 11 compressed indexers
  std::size_t swa_ring_bytes_fixed{0};      // constant per session across 31 SWA layers
  std::size_t total_session_bytes(std::uint32_t context_len) const noexcept {
    return static_cast<std::size_t>(context_len) *
               (mla_bytes_per_token + indexer_bytes_per_token) +
           swa_ring_bytes_fixed;
  }
};

[[nodiscard]] inline std::size_t BytesForDim(std::uint32_t dim, KvMode mode) noexcept {
  switch (mode) {
    case KvMode::kF16:
      return static_cast<std::size_t>(dim) * 2;
    case KvMode::kBlockedQ8:
      // 34-byte blocks: 32 int8 values + 2-byte F16 scale
      return ((static_cast<std::size_t>(dim) + 31) / 32) * 34;
    case KvMode::kK8V4:
      // Compact 4-bit value path (~0.625 bytes/elem average over K+V planes)
      return ((static_cast<std::size_t>(dim) + 31) / 32) * 20;
  }
  return static_cast<std::size_t>(dim) * 2;
}

[[nodiscard]] inline Hy4KvBudget EstimateHy4KvBudget(const Hy4Config& cfg) noexcept {
  Hy4KvBudget b;
  const std::uint32_t mla_layers = 11;
  const std::uint32_t swa_layers = 31;
  const std::size_t latent_dim = cfg.kv_lora_rank + cfg.qk_rope_head_dim;  // 576
  b.mla_bytes_per_token = mla_layers * BytesForDim(static_cast<std::uint32_t>(latent_dim), cfg.kv_mode);
  b.indexer_bytes_per_token = mla_layers * BytesForDim(cfg.index_head_dim, cfg.kv_mode);
  const std::size_t swa_per_tok =
      static_cast<std::size_t>(cfg.swa_num_attention_heads) *
      (BytesForDim(cfg.qk_nope_head_dim + cfg.qk_rope_head_dim, cfg.kv_mode) +
       BytesForDim(cfg.v_head_dim, cfg.kv_mode));
  b.swa_ring_bytes_fixed = swa_layers * static_cast<std::size_t>(cfg.sliding_window) * swa_per_tok;
  return b;
}

/// Shared read-only view handed to DflyDraftBackend (zero extra KV allocation).
struct Hy4SharedKvView {
  void* mla_kv_arena{nullptr};
  void* indexer_arena{nullptr};
  void* indexer_topk_ids{nullptr};
  std::uint32_t committed_len{0};
  KvMode mode{KvMode::kBlockedQ8};
};

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_KV_SCHEME_HPP_
