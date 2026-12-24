// Launcher of the shared WMMA flash-attention prefill for dense F16 KV planes; the kernel is in flash_wmma_kernel.hpp.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
#include "src/core/compute/attention/flash_wmma_kernel.hpp"
#include "src/core/compute/attention/flash_wmma_splitk.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdlib>
#include <cstddef>
#include <cstdint>

namespace mbufo::core::compute::flash_wmma_gqa {
namespace {

template <std::uint32_t kHeadDim>
static void Launch(const float* q, const __half* k, const __half* v, const float* sinks, float* out,
                   std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t heads, std::uint32_t kv_heads,
                   std::uint32_t window, float scale, hipStream_t stream) {
  const std::uint32_t qpg = heads / kv_heads;
  const F16DenseKv kv{k, v, static_cast<std::size_t>(kv_heads) * kHeadDim, kHeadDim};
  // A block = kHeadWaves query heads of one KV group x kQBlocks consecutive 16-query blocks, all sharing one K/V tile.
  // Wider query tiles (QB=4) amortize K/V tile loads at long context but
  // shrink the grid for small batches; keep QB=2 there for occupancy.
  const std::uint32_t qb = n_tokens >= 1024 ? 4u : QB;
  if (qpg % 4 == 0) {
    const dim3 grid((n_tokens + kRows * qb - 1) / (kRows * qb), heads / 4);
    if (qb == 4)
      hipLaunchKernelGGL((FlashWmmaKernel<kHeadDim, 4, 4, F16DenseKv, false>), grid, dim3(32 * 4 * 4), 0, stream, q, kv, sinks, out,
                         start_pos, n_tokens, heads, kv_heads, window, scale, RelBias{});
    else
      hipLaunchKernelGGL((FlashWmmaKernel<kHeadDim, 4, QB, F16DenseKv, false>), grid, dim3(32 * 4 * QB), 0, stream, q, kv, sinks, out,
                         start_pos, n_tokens, heads, kv_heads, window, scale, RelBias{});
  } else {
    const dim3 grid((n_tokens + kRows * qb - 1) / (kRows * qb), heads / 2);
    if (qb == 4)
      hipLaunchKernelGGL((FlashWmmaKernel<kHeadDim, 2, 4, F16DenseKv, false>), grid, dim3(32 * 2 * 4), 0, stream, q, kv, sinks, out,
                         start_pos, n_tokens, heads, kv_heads, window, scale, RelBias{});
    else
      hipLaunchKernelGGL((FlashWmmaKernel<kHeadDim, 2, QB, F16DenseKv, false>), grid, dim3(32 * 2 * QB), 0, stream, q, kv, sinks, out,
                         start_pos, n_tokens, heads, kv_heads, window, scale, RelBias{});
  }
}

}  // namespace

bool FlashWmmaPrefill(const float* q, const __half* k_cache, const __half* v_cache, const float* sinks, float* out,
                      std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t heads, std::uint32_t kv_heads,
                      std::uint32_t head_dim, std::uint32_t window, float score_scale, hipStream_t stream) {
  if (!IsFlashWmmaSupported(heads, kv_heads, head_dim) || q == nullptr || k_cache == nullptr || v_cache == nullptr ||
      out == nullptr || n_tokens == 0) {
    return false;
  }
  {
    // Split-KV path for long contexts with a small plain grid (see
    // flash_wmma_splitk). Falls through to the plain kernel on refusal.
    // Four query blocks per block (n >= 1024) already fill the GPU: there the
    // partials and the merge only add work, most of all on windowed layers.
    const std::uint32_t qpg = heads / kv_heads;
    const std::uint32_t qb = n_tokens >= 1024 ? 4u : 2u;
    const std::uint32_t groups = qpg % 4 == 0 ? heads / 4 : heads / 2;
    const std::uint32_t units =
        ((n_tokens + 16u * qb - 1) / (16u * qb)) * groups;
    const std::uint32_t kv_len = start_pos + n_tokens;
    const char* env = std::getenv("MBUFO_FLASH_SPLITKV");
    const bool enabled = env == nullptr || env[0] != '0';
    std::uint32_t splits = 1;
    if (enabled && qb == 2u && kv_len >= 16384 && units > 0 && units < 320) {
      splits = std::min(16u, (320u + units - 1) / units);
      const std::size_t per_split =
          static_cast<std::size_t>(n_tokens) * heads * (head_dim + 2u) * sizeof(float);
      while (splits > 1 && per_split * splits > (std::size_t{256} << 20)) --splits;
      const std::uint32_t max_by_tiles = std::max(1u, (kv_len / 64u) / 4u);
      if (splits > max_by_tiles) splits = max_by_tiles;
      if (splits > 1 &&
          LaunchFlashWmmaSplitKV(q, k_cache, v_cache, sinks, out, n_tokens,
                                 start_pos, heads, kv_heads, head_dim, window,
                                 score_scale, stream, qb, splits))
        return true;
    }
  }
  if (head_dim == 128)
    Launch<128>(q, k_cache, v_cache, sinks, out, n_tokens, start_pos, heads, kv_heads, window, score_scale, stream);
  else
    Launch<64>(q, k_cache, v_cache, sinks, out, n_tokens, start_pos, heads, kv_heads, window, score_scale, stream);
  return true;
}

}  // namespace mbufo::core::compute::flash_wmma_gqa

#endif  // defined(ENGINE_ENABLE_HIP)