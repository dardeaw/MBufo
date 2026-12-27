#ifndef MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_BIAS_HPP_
#define MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_BIAS_HPP_

// Shared WMMA flash-attention prefill (flash_wmma_kernel.hpp) with a learned
// relative-position bias, one attention sink per query and head, ring-buffered
// windows and F16 or blocked-quantized KV. Host-safe header.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "src/core/compute/attention/blocked_kv_codec.hpp"

namespace mbufo::core::compute::flash_wmma_gqa {

struct BiasPrefillInput {
  const float* q;         ///< [n_tokens][heads][head_dim]
  const float* sinks;     ///< [n_tokens][heads] raw logits, nullable
  const float* rel;       ///< [n_tokens][heads][16]
  const float* rel_bank;  ///< [rel_extent][16]
  float* out;             ///< like q
  std::uint32_t n_tokens;
  std::uint32_t start_pos;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t window;  ///< visible keys per query; 0 = dense causal
  std::uint32_t ring;    ///< KV rows wrap at this multiple of 64; 0 = linear
  std::uint32_t rel_extent;
  float score_scale;
  hipStream_t stream;
};

/// head_dim 128 with three query heads per KV head.
[[nodiscard]] constexpr bool IsFlashWmmaBiasSupported(
    const BiasPrefillInput& in) noexcept {
  return in.head_dim == 128 && in.kv_heads != 0 &&
         in.heads == in.kv_heads * 3 && in.ring % 64 == 0;
}

/// Each returns false with nothing launched on an unsupported shape.
/// Stream-ordered.
[[nodiscard]] bool FlashWmmaPrefillBias(const BiasPrefillInput& in,
                                        const __half* k, const __half* v);
[[nodiscard]] bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& v);
[[nodiscard]] bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& v);
[[nodiscard]] bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& v);
[[nodiscard]] bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& v);

}  // namespace mbufo::core::compute::flash_wmma_gqa

#endif  // MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_BIAS_HPP_
