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
#include <cstring>

namespace mbufo::core::compute::flash_wmma_gqa {
namespace {

__device__ __forceinline__ float HwExp2(float x) {
#if defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  float y;
  asm("v_exp_f32 %0, %1" : "=v"(y) : "v"(x));
  return y;
#else
  return exp2f(x);
#endif
}

__device__ __forceinline__ unsigned Perm16(unsigned v) {
#if defined(__gfx1151__) || defined(__gfx1152__) || defined(__gfx1153__)
  return static_cast<unsigned>(__builtin_amdgcn_permlanex16(
      static_cast<int>(v), static_cast<int>(v), 0x76543210, 0xfedcba98, false,
      false));
#else
  return static_cast<unsigned>(__shfl_xor(static_cast<int>(v), 16));
#endif
}

// Double-buffered K=32 FlashAttention-2 kernel tuned for gfx1151 WGP mode:
// keeps VGPRs <= 192 (spill=0) and LDS = 37,888 B so two 512-thread blocks
// co-reside per WGP (32 waves/WGP, ~36.8 TFLOP/s vs ~28.1 TFLOP/s for K=64).
template <std::uint32_t kHeadDim, std::uint32_t kHeadWaves,
          std::uint32_t kQBlocks, typename Kv>
__global__ __launch_bounds__(32 * kHeadWaves * kQBlocks)
#if defined(__gfx1151__)
__attribute__((amdgpu_waves_per_eu(8, 8)))
#endif
void FlashWmmaDbl32Kernel(
    const float* __restrict__ q, Kv kv_rows, const float* __restrict__ sinks,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t window,
    float scale) {
  constexpr std::uint32_t kK = 32;
  constexpr std::uint32_t kKB = kK / 16;  // 2
  constexpr std::uint32_t kWaves = kHeadWaves * kQBlocks;
  constexpr std::uint32_t kThreads = 32 * kWaves;
  constexpr std::uint32_t kKSteps = kHeadDim / 16;
  constexpr std::uint32_t kDimTiles = kHeadDim / 16;
  constexpr std::uint32_t kKStride = kHeadDim + 8;
  constexpr std::uint32_t kVtStride = kK + 8;
  constexpr float kLog2E = 1.4426950408889634f;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t head = blockIdx.y * kHeadWaves + (wave % kHeadWaves);
  const std::uint32_t qblk = wave / kHeadWaves;
  const std::uint32_t qpg = heads / kv_heads;
  const std::uint32_t kv_head = (blockIdx.y * kHeadWaves) / qpg;
  const std::uint32_t block_q0 = blockIdx.x * kQBlocks * kRows;
  const std::uint32_t query_start = block_q0 + qblk * kRows;

  __shared__ __half k_lds[2][kK][kKStride];
  __shared__ __half vt_lds[2][kHeadDim][kVtStride];

  const std::uint32_t qrel = query_start + sub;
  const bool row_live = qrel < n_tokens;
  const std::uint32_t qpos = start_pos + qrel;
  const float q_scale = scale * kLog2E;

  v16h q_frag[kKSteps];
  {
    const float* qrow =
        q + (static_cast<std::size_t>(row_live ? qrel : 0) * heads + head) *
                kHeadDim;
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
      for (std::uint32_t e = 0; e < 16; ++e) {
        q_frag[ks][e] = static_cast<_Float16>(
            row_live ? qrow[ks * 16u + e] * q_scale : 0.0F);
      }
    }
  }

  v8f o_acc[kDimTiles] = {};
  float m_run = sinks != nullptr ? sinks[head] * kLog2E : -INFINITY;
  float l_run = (sinks != nullptr && half_id == 0) ? 1.0F : 0.0F;

  const std::uint32_t n_keys_all = start_pos + n_tokens;
  std::uint32_t key_hi = start_pos + block_q0 + kQBlocks * kRows;
  if (key_hi > n_keys_all) key_hi = n_keys_all;
  const std::uint32_t first_q_pos = start_pos + block_q0;
  const std::uint32_t key_lo =
      (window != 0 && first_q_pos + 1 > window) ? first_q_pos + 1 - window : 0;
  const std::uint32_t kb_begin = key_lo / kK;
  const std::uint32_t kb_end = (key_hi + kK - 1u) / kK;

  auto load_tile = [&](std::uint32_t kb,
                       std::uint32_t buf) __attribute__((always_inline)) {
    const std::uint32_t key_start = kb * kK;
    const std::uint32_t slot = kv_rows.Base(key_start);
    for (std::uint32_t i = tid; i < kK * (kHeadDim / 8); i += kThreads) {
      const std::uint32_t r = i / (kHeadDim / 8);
      const std::uint32_t c8 = (i % (kHeadDim / 8)) * 8u;
      const std::uint32_t kr = key_start + r;
      uint4 kv = kr < key_hi ? kv_rows.K(slot + r, kv_head, c8)
                             : make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&k_lds[buf][r][c8]) = kv;
    }
    for (std::uint32_t u = tid; u < (kK / 8) * (kHeadDim / 8); u += kThreads) {
      const std::uint32_t kg = u % (kK / 8);
      const std::uint32_t c8 = (u / (kK / 8)) * 8u;
      unsigned w[8][4];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        const std::uint32_t kr = key_start + kg * 8u + j;
        uint4 vv = kr < key_hi ? kv_rows.V(slot + kg * 8u + j, kv_head, c8)
                               : make_uint4(0, 0, 0, 0);
        w[j][0] = vv.x;
        w[j][1] = vv.y;
        w[j][2] = vv.z;
        w[j][3] = vv.w;
      }
      const std::uint32_t col = (kg >> 1) * 16u + (kg & 1u) * 4u;
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        const std::uint32_t sh = (e & 1u) * 16u;
        const std::uint32_t wi = e >> 1;
        auto H = [&](std::uint32_t j) { return (w[j][wi] >> sh) & 0xffffu; };
        *reinterpret_cast<uint2*>(&vt_lds[buf][c8 + e][col]) =
            make_uint2(H(0) | (H(2) << 16), H(4) | (H(6) << 16));
        *reinterpret_cast<uint2*>(&vt_lds[buf][c8 + e][col + 8u]) =
            make_uint2(H(1) | (H(3) << 16), H(5) | (H(7) << 16));
      }
    }
  };

  auto compute_tile = [&](std::uint32_t kb,
                          std::uint32_t buf) __attribute__((always_inline)) {
    const std::uint32_t key_start = kb * kK;
    v8f s_acc[kKB] = {};
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKB; ++kbk) {
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
        s_acc[kbk] = Wmma(LoadFrag(&k_lds[buf][kbk * 16u + sub][ks * 16u]),
                          q_frag[ks], s_acc[kbk]);
      }
    }
    const std::uint32_t wave_qpos_min = start_pos + query_start;
    const bool full =
        key_start + kK <= key_hi &&
        key_start + kK - 1u <= wave_qpos_min &&
        (window == 0 || key_start + window > wave_qpos_min + kRows - 1u);
    if (!full) {
#pragma unroll
      for (std::uint32_t kbk = 0; kbk < kKB; ++kbk) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t kc = key_start + kbk * 16u + 2u * i + half_id;
          const bool valid = row_live && kc < key_hi && kc <= qpos &&
                             (window == 0 || kc + window > qpos);
          s_acc[kbk][i] = valid ? s_acc[kbk][i] : -INFINITY;
        }
      }
    }
    float part_max = -INFINITY;
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKB; ++kbk) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        part_max = fmaxf(part_max, s_acc[kbk][i]);
      }
    }
    part_max = fmaxf(part_max,
                     __builtin_bit_cast(
                         float, Perm16(__builtin_bit_cast(unsigned, part_max))));
    const float m_new = fmaxf(m_run, part_max);
    const float alpha =
        (m_new > -INFINITY && m_run > -INFINITY) ? HwExp2(m_run - m_new) : 0.0F;
    m_run = m_new;
    if (alpha != 1.0F) {
#pragma unroll
      for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) o_acc[dt] *= alpha;
    }
    float psum = 0.0F;
    unsigned own[kKB][4];
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKB; ++kbk) {
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        const float p0 = (s_acc[kbk][2 * t] > -INFINITY)
                             ? HwExp2(s_acc[kbk][2 * t] - m_new)
                             : 0.0F;
        const float p1 = (s_acc[kbk][2 * t + 1] > -INFINITY)
                             ? HwExp2(s_acc[kbk][2 * t + 1] - m_new)
                             : 0.0F;
        psum += p0 + p1;
        own[kbk][t] = PackHalves(p0, p1);
      }
    }
    l_run = l_run * alpha + psum;
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKB; ++kbk) {
      v8u bu;
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        const unsigned other = Perm16(own[kbk][t]);
        bu[t] = half_id == 0 ? own[kbk][t] : other;
        bu[4 + t] = half_id == 0 ? other : own[kbk][t];
      }
      const v16h pb = __builtin_bit_cast(v16h, bu);
#pragma unroll
      for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) {
        o_acc[dt] = Wmma(LoadFrag(&vt_lds[buf][dt * 16u + sub][kbk * 16u]), pb,
                         o_acc[dt]);
      }
    }
  };

  if (kb_begin < kb_end) {
    load_tile(kb_begin, 0);
    __syncthreads();
    for (std::uint32_t kb = kb_begin; kb < kb_end; ++kb) {
      const std::uint32_t cur = (kb - kb_begin) & 1u;
      if (kb + 1u < kb_end) load_tile(kb + 1u, cur ^ 1u);
      compute_tile(kb, cur);
      __syncthreads();
    }
  }

  const float l_tot =
      l_run + __builtin_bit_cast(float,
                                 Perm16(__builtin_bit_cast(unsigned, l_run)));
  const float inv = l_tot > 0.0F ? 1.0F / l_tot : 0.0F;
  if (row_live) {
    float* orow =
        out + (static_cast<std::size_t>(qrel) * heads + head) * kHeadDim;
#pragma unroll
    for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        orow[dt * 16u + 2u * i + half_id] = o_acc[dt][i] * inv;
      }
    }
  }
}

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
    if (qb == 4) {
      if constexpr (kHeadDim == 128) {
        static const bool is_gfx1151 = []() {
          int dev = 0;
          hipDeviceProp_t prop{};
          if (hipGetDevice(&dev) != hipSuccess ||
              hipGetDeviceProperties(&prop, dev) != hipSuccess) {
            return false;
          }
          return std::strstr(prop.gcnArchName, "gfx1151") != nullptr;
        }();
        if (is_gfx1151) {
          hipLaunchKernelGGL((FlashWmmaDbl32Kernel<128, 4, 4, F16DenseKv>), grid,
                             dim3(32 * 4 * 4), 0, stream, q, kv, sinks, out,
                             start_pos, n_tokens, heads, kv_heads, window,
                             scale);
          return;
        }
      }
      hipLaunchKernelGGL((FlashWmmaKernel<kHeadDim, 4, 4, F16DenseKv, false>), grid, dim3(32 * 4 * 4), 0, stream, q, kv, sinks, out,
                         start_pos, n_tokens, heads, kv_heads, window, scale, RelBias{});
    } else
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