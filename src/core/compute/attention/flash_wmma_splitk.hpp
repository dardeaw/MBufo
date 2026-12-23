#ifndef MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_SPLITK_HPP_
#define MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_SPLITK_HPP_

// Split-KV variant of the WMMA flash-attention prefill kernel (see
// flash_wmma_gqa.hip.cpp for the plain kernel and its contract). Lives in
// its own translation unit so the plain kernel's code generation stays
// bit-identical to the pre-split version. Each block walks one slice of
// the key range and writes unnormalized partials; a merge kernel combines
// them with the usual online-softmax rescaling.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace mbufo::core::compute::flash_wmma_gqa {

/// Launches the split-KV prefill for large kv_len. `splits` and
/// `tiles_per_split` come from the caller's split law. Returns false (no
/// launch) on unsupported geometry so the caller keeps the plain kernel.
[[nodiscard]] bool LaunchFlashWmmaSplitKV(const float* q, const __half* k,
                                          const __half* v, const float* sinks,
                                          float* out, std::uint32_t n_tokens,
                                          std::uint32_t start_pos,
                                          std::uint32_t heads,
                                          std::uint32_t kv_heads,
                                          std::uint32_t head_dim,
                                          std::uint32_t window, float scale,
                                          hipStream_t stream,
                                          std::uint32_t qb,
                                          std::uint32_t splits);

}  // namespace mbufo::core::compute::flash_wmma_gqa

#endif  // MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_SPLITK_HPP_
