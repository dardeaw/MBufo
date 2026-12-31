// Split-KV variant of FlashWmmaKernel (see flash_wmma_gqa.hip.cpp).
// Kept in its own translation unit so the plain kernel's code generation
// is unchanged by the split path's presence.
#if defined(ENGINE_ENABLE_HIP)
#include "src/core/compute/attention/flash_wmma_splitk.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <unordered_map>

#include "src/core/hip/managed_alloc.hpp"

namespace mbufo::core::compute::flash_wmma_gqa {
namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v8u = __attribute__((__vector_size__(8 * sizeof(unsigned)))) unsigned;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

__device__ __forceinline__ unsigned PackHalves(float a, float b) {
  return __builtin_bit_cast(unsigned, __floats2half2_rn(a, b));
}

constexpr std::uint32_t kRows = 16;
constexpr std::uint32_t kKeys = 64;
constexpr std::uint32_t kKeyBlocks = kKeys / 16;
constexpr std::uint32_t kVtStride = kKeys + 8;

template <std::uint32_t kHeadDim, std::uint32_t kHeadWaves, std::uint32_t kQBlocks>
__global__ __launch_bounds__(32 * kHeadWaves * kQBlocks) void FlashWmmaSplitKKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const float* __restrict__ sinks, float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t window, float scale,
    float* __restrict__ partials, std::uint32_t tiles_per_split) {
  constexpr std::uint32_t kWaves = kHeadWaves * kQBlocks;  // waves: kHeadWaves heads x kQBlocks query blocks
  constexpr std::uint32_t kThreads = 32 * kWaves;
  constexpr std::uint32_t kKSteps = kHeadDim / 16;    // WMMA k-steps for QK^T
  constexpr std::uint32_t kDimTiles = kHeadDim / 16;  // output dim tiles for PV
  constexpr std::uint32_t kKStride = kHeadDim + 8;    // K tile row stride (halves): 16B-aligned fragment reads
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t head = blockIdx.y * kHeadWaves + (wave % kHeadWaves);
  const std::uint32_t qblk = wave / kHeadWaves;
  const std::uint32_t qpg = heads / kv_heads;
  const std::uint32_t kv_head = (blockIdx.y * kHeadWaves) / qpg;  // all kHeadWaves heads share one KV head
  const std::uint32_t block_q0 = blockIdx.x * kQBlocks * kRows;  // first query of the block
  const std::uint32_t query_start = block_q0 + qblk * kRows;     // first query of this wave
  const std::size_t kv_width = static_cast<std::size_t>(kv_heads) * kHeadDim;

  __shared__ __half k_lds[kKeys][kKStride];
  __shared__ __half vt_lds[kHeadDim][kVtStride];

  // This lane's query column.
  const std::uint32_t qrel = query_start + sub;
  const bool row_live = qrel < n_tokens;
  const std::uint32_t qpos = start_pos + qrel;

  // Q fragments (B operand of S^T = K Q^T): lane owns query `sub`; F32 -> F16 with the score scale folded in.
  v16h q_frag[kKSteps];
  {
    const float* qrow = q + (static_cast<std::size_t>(row_live ? qrel : 0) * heads + head) * kHeadDim;
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
      for (std::uint32_t e = 0; e < 16; ++e) {
        q_frag[ks][e] = static_cast<_Float16>(row_live ? qrow[ks * 16u + e] * scale : 0.0F);
      }
    }
  }

  v8f o_acc[kDimTiles] = {};  // O^T[dim = 2i + half within tile][query = sub]
  // The sink is one extra softmax term (value zero): max starts at its raw logit, the denominator at 1 (held by
  // one lane of the pair; the two partial sums are added in the epilogue).
  const bool carries_sink = blockIdx.z == 0;
  float m_run = (sinks != nullptr && carries_sink) ? sinks[head] : -INFINITY;
  float l_run = (sinks != nullptr && carries_sink && half_id == 0) ? 1.0F : 0.0F;

  // Key range this block can see: keys <= its last query (causal), and with a window only from the first key
  // its first query still reaches.
  const std::uint32_t n_keys_all = start_pos + n_tokens;
  std::uint32_t key_hi = start_pos + block_q0 + kQBlocks * kRows;
  if (key_hi > n_keys_all) key_hi = n_keys_all;
  const std::uint32_t first_q_pos = start_pos + block_q0;
  const std::uint32_t key_lo = (window != 0 && first_q_pos + 1 > window) ? first_q_pos + 1 - window : 0;
  const std::uint32_t kb_begin = key_lo / kKeys;
  const std::uint32_t kb_end = (key_hi + kKeys - 1u) / kKeys;
  std::uint32_t kb_lo = kb_begin + blockIdx.z * tiles_per_split;
  std::uint32_t kb_hi = std::min(kb_end, kb_lo + tiles_per_split);
  if (kb_lo > kb_hi) kb_lo = kb_hi;

  for (std::uint32_t kb = kb_lo; kb < kb_hi; ++kb) {
    const std::uint32_t key_start = kb * kKeys;
    __syncthreads();  // previous tile's K/V^T reads are done
    // Cooperative tile load. K: 16 B per thread per step, row-major. V: each thread owns 8 consecutive keys of one
    // 8-dim chunk, transposes the 8x8 half block in registers and writes vt_lds[dim][pos(key)] with 8-byte stores
    // (pos = (r & 1) * 8 + ((r & 15) >> 1) inside each 16-key group: even keys first, then odd keys).
    for (std::uint32_t i = tid; i < kKeys * (kHeadDim / 8); i += kThreads) {
      const std::uint32_t r = i / (kHeadDim / 8);
      const std::uint32_t c8 = (i % (kHeadDim / 8)) * 8u;
      const std::uint32_t kr = key_start + r;
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (kr < key_hi)
        kv = *reinterpret_cast<const uint4*>(k_cache + static_cast<std::size_t>(kr) * kv_width +
                                             static_cast<std::size_t>(kv_head) * kHeadDim + c8);
      *reinterpret_cast<uint4*>(&k_lds[r][c8]) = kv;
    }
    for (std::uint32_t u = tid; u < (kKeys / 8) * (kHeadDim / 8); u += kThreads) {
      const std::uint32_t kg = u % (kKeys / 8);      // key group of 8 (fastest: lanes read 8 rows x 4 chunks)
      const std::uint32_t c8 = (u / (kKeys / 8)) * 8u;
      unsigned w[8][4];
#pragma unroll
      for (std::uint32_t j = 0; j < 8; ++j) {
        const std::uint32_t kr = key_start + kg * 8u + j;
        uint4 vv = make_uint4(0, 0, 0, 0);
        if (kr < key_hi)
          vv = *reinterpret_cast<const uint4*>(v_cache + static_cast<std::size_t>(kr) * kv_width +
                                               static_cast<std::size_t>(kv_head) * kHeadDim + c8);
        w[j][0] = vv.x; w[j][1] = vv.y; w[j][2] = vv.z; w[j][3] = vv.w;
      }
      const std::uint32_t col = (kg >> 1) * 16u + (kg & 1u) * 4u;
#pragma unroll
      for (std::uint32_t e = 0; e < 8; ++e) {
        const std::uint32_t sh = (e & 1u) * 16u;
        const std::uint32_t wi = e >> 1;
        auto H = [&](std::uint32_t j) { return (w[j][wi] >> sh) & 0xffffu; };
        const uint2 ev = make_uint2(H(0) | (H(2) << 16), H(4) | (H(6) << 16));
        const uint2 od = make_uint2(H(1) | (H(3) << 16), H(5) | (H(7) << 16));
        *reinterpret_cast<uint2*>(&vt_lds[c8 + e][col]) = ev;
        *reinterpret_cast<uint2*>(&vt_lds[c8 + e][col + 8u]) = od;
      }
    }
    __syncthreads();

    // S^T = K Q^T for 4 key blocks (16 keys each): C[key = 2i + half][query = sub].
    v8f s_acc[kKeyBlocks] = {};
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
        const v16h kf = LoadFrag(&k_lds[kbk * 16u + sub][ks * 16u]);
        s_acc[kbk] = Wmma(kf, q_frag[ks], s_acc[kbk]);
      }
    }

    // Mask + online softmax: this lane's 32 scores belong to ONE query; its partner lane (lane ^ 16) holds the other
    // keys of the same query.
    const std::uint32_t wave_qpos_min = start_pos + query_start;
    const bool full = key_start + kKeys <= key_hi && key_start + kKeys - 1u <= wave_qpos_min &&
                      (window == 0 || key_start + window > wave_qpos_min + kRows - 1u);
    float part_max = -INFINITY;
    if (!full) {
#pragma unroll
      for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk)
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t kc = key_start + kbk * 16u + 2u * i + half_id;
          const bool valid = row_live && kc < key_hi && kc <= qpos && (window == 0 || kc + window > qpos);
          s_acc[kbk][i] = valid ? s_acc[kbk][i] : -INFINITY;
        }
    }
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk)
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) part_max = fmaxf(part_max, s_acc[kbk][i]);
    part_max = fmaxf(part_max, __shfl_xor(part_max, 16));
    const float m_new = fmaxf(m_run, part_max);
    const float alpha = isfinite(m_run) ? __expf(m_run - m_new) : 0.0F;
    m_run = m_new;
    float psum = 0.0F;
    unsigned own[kKeyBlocks][4];
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
      float pw[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        pw[i] = isfinite(s_acc[kbk][i]) ? __expf(s_acc[kbk][i] - m_new) : 0.0F;
        psum += pw[i];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) own[kbk][t] = PackHalves(pw[2 * t], pw[2 * t + 1]);
    }
    l_run = l_run * alpha + psum;
    if (alpha != 1.0F) {
#pragma unroll
      for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) o_acc[dt] *= alpha;
    }

    // O^T += V^T P^T: B operand per key block = [even keys 0..14 | odd keys 1..15] of this lane's query.
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
      v8u bu;
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        const unsigned other = static_cast<unsigned>(__shfl_xor(static_cast<int>(own[kbk][t]), 16));
        bu[t] = half_id == 0 ? own[kbk][t] : other;       // even keys
        bu[4 + t] = half_id == 0 ? other : own[kbk][t];   // odd keys
      }
      const v16h pb = __builtin_bit_cast(v16h, bu);
#pragma unroll
      for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) {
        const v16h vf = LoadFrag(&vt_lds[dt * 16u + sub][kbk * 16u]);
        o_acc[dt] = Wmma(vf, pb, o_acc[dt]);
      }
    }
  }

  // Epilogue (split mode): store the unnormalized partial (O scaled to
  // m_run, plus (m_run, l_tot)) for the merge kernel to combine.
  const float l_tot = l_run + __shfl_xor(l_run, 16);
  if (row_live) {
    float* prow = partials +
                  (((static_cast<std::size_t>(blockIdx.z) * n_tokens + qrel) * heads + head) *
                   (kHeadDim + 2u));
#pragma unroll
    for (std::uint32_t dt = 0; dt < kDimTiles; ++dt)
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) prow[dt * 16u + 2u * i + half_id] = o_acc[dt][i];
    if (half_id == 0) {
      prow[kHeadDim] = m_run;
      prow[kHeadDim + 1u] = l_tot;
    }
  }
}

template <std::uint32_t kHeadDim>
__global__ __launch_bounds__(128) void FlashWmmaMergeKernel(const float* __restrict__ partials,
                                                            float* __restrict__ out,
                                                            std::uint32_t rows,
                                                            std::uint32_t splits) {
  const std::uint32_t row = blockIdx.x;
  if (row >= rows) return;
  constexpr std::uint32_t kStride = kHeadDim + 2u;
  float mx = -INFINITY;
  float w[16];
  float denom = 0.0F;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* pr = partials + (static_cast<std::size_t>(s) * rows + row) * kStride;
    mx = fmaxf(mx, pr[kHeadDim]);
  }
#pragma unroll
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* pr = partials + (static_cast<std::size_t>(s) * rows + row) * kStride;
    const float wi = isfinite(pr[kHeadDim]) ? __expf(pr[kHeadDim] - mx) : 0.0F;
    w[s] = wi;
    denom += wi * pr[kHeadDim + 1u];
  }
  const float inv = denom > 0.0F ? 1.0F / denom : 0.0F;
  float* orow = out + static_cast<std::size_t>(row) * kHeadDim;
  for (std::uint32_t d = threadIdx.x; d < kHeadDim; d += blockDim.x) {
    float acc = 0.0F;
#pragma unroll
    for (std::uint32_t s = 0; s < splits; ++s) {
      const float* pr = partials + (static_cast<std::size_t>(s) * rows + row) * kStride;
      acc += w[s] * pr[d];
    }
    orow[d] = acc * inv;
  }
}

// Partial results of the split kernel, one arena per stream. Launches on a
// stream run in order, so consecutive layers can share it. hipMallocAsync is
// not used: on this ROCm a block reused right after hipFreeAsync can race with
// kernels in flight (qfn_ggml_stubs.hip.cpp has the same rule).
struct PartialsArena {
  float* data = nullptr;
  std::size_t bytes = 0;
};
std::mutex g_partials_mutex;

// Requires g_partials_mutex, held until both kernels are launched.
float* ReservePartials(hipStream_t stream, std::size_t bytes) {
  static auto& arenas = *new std::unordered_map<hipStream_t, PartialsArena>();
  PartialsArena& arena = arenas[stream];
  if (bytes <= arena.bytes)
    return arena.data;
  if (arena.data != nullptr) {
    if (hipStreamSynchronize(stream) != hipSuccess)
      return nullptr;
    (void)hipFree(arena.data);
    arena = {};
  }
  if (mbufo::hip::AllocateDevice(&arena.data, bytes) != hipSuccess) {
    arena = {};
    return nullptr;
  }
  arena.bytes = bytes;
  return arena.data;
}

}  // namespace

bool LaunchFlashWmmaSplitKV(const float* q, const __half* k, const __half* v,
                            const float* sinks, float* out,
                            std::uint32_t n_tokens, std::uint32_t start_pos,
                            std::uint32_t heads, std::uint32_t kv_heads,
                            std::uint32_t head_dim, std::uint32_t window,
                            float scale, hipStream_t stream, std::uint32_t qb,
                            std::uint32_t splits) {
  if (splits <= 1 || q == nullptr || k == nullptr || v == nullptr ||
      out == nullptr || n_tokens == 0 || qb == 0 ||
      (head_dim != 128 && head_dim != 64) || stream == hipStreamPerThread)
    return false;
  const std::size_t per_split =
      static_cast<std::size_t>(n_tokens) * heads * (head_dim + 2u) * sizeof(float);
  const std::lock_guard lock(g_partials_mutex);
  float* partials = ReservePartials(stream, per_split * splits);
  if (partials == nullptr) return false;
  const std::uint32_t kv_len = start_pos + n_tokens;
  const std::uint32_t tiles_total = (kv_len + kKeys - 1u) / kKeys;
  const std::uint32_t tiles_per_split = (tiles_total + splits - 1u) / splits;
  const std::uint32_t qpg = heads / kv_heads;
  if (head_dim == 128) {
    if (qpg % 4 == 0) {
      const dim3 grid((n_tokens + kRows * qb - 1) / (kRows * qb), heads / 4, splits);
      if (qb == 4)
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<128u, 4u, 4u>), grid, dim3(32 * 4 * 4), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
      else
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<128u, 4u, 2u>), grid, dim3(32 * 4 * 2), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
    } else {
      const dim3 grid((n_tokens + kRows * qb - 1) / (kRows * qb), heads / 2, splits);
      if (qb == 4)
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<128u, 2u, 4u>), grid, dim3(32 * 2 * 4), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
      else
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<128u, 2u, 2u>), grid, dim3(32 * 2 * 2), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
    }
  } else {
    if (qpg % 4 == 0) {
      const dim3 grid((n_tokens + kRows * qb - 1) / (kRows * qb), heads / 4, splits);
      if (qb == 4)
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<64u, 4u, 4u>), grid, dim3(32 * 4 * 4), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
      else
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<64u, 4u, 2u>), grid, dim3(32 * 4 * 2), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
    } else {
      const dim3 grid((n_tokens + kRows * qb - 1) / (kRows * qb), heads / 2, splits);
      if (qb == 4)
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<64u, 2u, 4u>), grid, dim3(32 * 2 * 4), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
      else
        hipLaunchKernelGGL((FlashWmmaSplitKKernel<64u, 2u, 2u>), grid, dim3(32 * 2 * 2), 0, stream, q, k, v, sinks, out,
                           start_pos, n_tokens, heads, kv_heads, window, scale, partials, tiles_per_split);
    }
  }
  if (head_dim == 128)
    hipLaunchKernelGGL((FlashWmmaMergeKernel<128u>), dim3(n_tokens * heads),
                       dim3(128), 0, stream, partials, out, n_tokens * heads, splits);
  else
    hipLaunchKernelGGL((FlashWmmaMergeKernel<64u>), dim3(n_tokens * heads),
                       dim3(128), 0, stream, partials, out, n_tokens * heads, splits);
  return true;
}

}  // namespace mbufo::core::compute::flash_wmma_gqa

#endif  // defined(ENGINE_ENABLE_HIP)
