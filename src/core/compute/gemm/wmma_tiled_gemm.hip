#ifdef ENGINE_ENABLE_HIP

// Shared prefill GEMM for weights that are already F16 in the TILED layout (see gemm.hpp, kTiledRows):
//   Y[t][r] = sum_k X[t][k] * W[r][k]      X F16 row-major [batch][k], Y F32 [batch][m].
// Why a tiled weight layout: with the row-major weight (row stride 13-40 KB) every K step of a block touches 128-256
// different rows for only 64 bytes each, and the memory system serves that at ~12-20 TFLOPS even when everything is
// in cache. Tiled storage makes each block's K step a contiguous 8 KB read and the same kernel reaches ~37-39 TFLOPS
// (WMMA-only ceiling on gfx1151 measured at ~54, no-memory version of this kernel ~40).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/compute/gemm/gemm.hpp"

namespace mbufo::core::compute::gemm {
namespace {

typedef _Float16 v16h_t __attribute__((ext_vector_type(16)));
typedef float v8f_t __attribute__((ext_vector_type(8)));
typedef unsigned v4u_t __attribute__((ext_vector_type(4)));
typedef unsigned v8u_t __attribute__((ext_vector_type(8)));

// 16-byte chunks of a 64-byte LDS row are xor-swizzled by (row >> 1) & 3 so a 16-lane fragment read is conflict-free.
__device__ __forceinline__ v16h_t TiledLoadFrag(const __half* base, int row, int ks) {
  const int sw = (row >> 1) & 3;
  const v4u_t lo = *reinterpret_cast<const v4u_t*>(base + row * 32 + (((2 * ks) ^ sw) * 8));
  const v4u_t hi = *reinterpret_cast<const v4u_t*>(base + row * 32 + (((2 * ks + 1) ^ sw) * 8));
  const v8u_t v = {lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]};
  return __builtin_bit_cast(v16h_t, v);
}

// Block = 8 waves; tile BM weight rows x BN tokens; K stepped 32 at a time
// through a double-buffered LDS stage (global loads for step k+1 are issued
// before the WMMAs of step k and committed after them: one barrier per step).
// kSwiGlu: the 256 LDS rows are 128 rows of w (gate) and the same 128 rows of
// w2 (up); every wave owns 32 rows of both, so silu(gate) * up is formed in
// registers and stored as the F16 input of the down projection.
template<bool kSwiGlu, int BM, int BN, int WM, int WN>
__launch_bounds__(256) __global__
    void TiledGemmKernel(const __half* __restrict__ w,
                         const __half* __restrict__ w2,
                         const __half* __restrict__ x, void* __restrict__ out,
                         int batch, int m, int k) {
  static_assert(WM * WN == 8);
  constexpr int WRT = BM / WM / 16;
  constexpr int WTT = BN / WN / 16;
  static_assert(!kSwiGlu || (BM == 256 && WRT == 4));
  constexpr int kOutRows = kSwiGlu ? BM / 2 : BM;
  constexpr int A_CHUNKS = BM * 4;
  constexpr int B_CHUNKS = BN * 4;
  static_assert(A_CHUNKS % 256 == 0 && B_CHUNKS % 256 == 0);
  constexpr int A_PER = A_CHUNKS / 256;
  constexpr int B_PER = B_CHUNKS / 256;
  __shared__ __attribute__((aligned(16))) __half lds[2][(BM + BN) * 32];

  const int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31, sub = lane & 15, half_id = lane >> 4;
  const int wr = wave / WN, wt = wave % WN;
  const int r0 = blockIdx.y * kOutRows, t0 = blockIdx.x * BN;
  const int nk = k / 32;

  v4u_t a_reg[A_PER], b_reg[B_PER];
  const __half* a_src[A_PER];
  const __half* b_src[B_PER];
#pragma unroll
  for (int p = 0; p < A_PER; ++p) {
    const int idx = p * 256 + tid;
    const __half* base = w;
    int row = idx >> 2;
    if constexpr (kSwiGlu) {
      if (row >= kOutRows)
        base = w2;
      row &= kOutRows - 1;
    }
    row = min(r0 + row, m - 1);
    a_src[p] =
        base +
        (static_cast<std::size_t>(row >> 7) * nk * 128 + (row & 127)) * 32 +
        (idx & 3) * 8;
  }
#pragma unroll
  for (int p = 0; p < B_PER; ++p) {
    const int idx = p * 256 + tid;
    b_src[p] = x + static_cast<std::size_t>(min(t0 + (idx >> 2), batch - 1)) * k + (idx & 3) * 8;
  }

#define TG_GLOAD(KB)                                                        \
  _Pragma("unroll") for (int p = 0; p < A_PER; ++p) a_reg[p] =              \
      *reinterpret_cast<const v4u_t*>(a_src[p] +                            \
                                      static_cast<std::size_t>(KB) * 4096); \
  _Pragma("unroll") for (int p = 0; p < B_PER; ++p) b_reg[p] =              \
      *reinterpret_cast<const v4u_t*>(b_src[p] +                            \
                                      static_cast<std::size_t>(KB) * 32);
#define TG_SSTORE(BUF)                                                                                       \
  {                                                                                                          \
    __half* sa = lds[BUF];                                                                                   \
    __half* sb = lds[BUF] + BM * 32;                                                                         \
    _Pragma("unroll") for (int p = 0; p < A_PER; ++p) {                                                      \
      const int idx = p * 256 + tid;                                                                         \
      *reinterpret_cast<v4u_t*>(sa + (idx >> 2) * 32 + (((idx & 3) ^ (((idx >> 2) >> 1) & 3)) * 8)) =        \
          a_reg[p];                                                                                          \
    }                                                                                                        \
    _Pragma("unroll") for (int p = 0; p < B_PER; ++p) {                                                      \
      const int idx = p * 256 + tid;                                                                         \
      *reinterpret_cast<v4u_t*>(sb + (idx >> 2) * 32 + (((idx & 3) ^ (((idx >> 2) >> 1) & 3)) * 8)) =        \
          b_reg[p];                                                                                          \
    }                                                                                                        \
  }

  v8f_t acc[WRT][WTT];
#pragma unroll
  for (int i = 0; i < WRT; ++i)
#pragma unroll
    for (int j = 0; j < WTT; ++j) acc[i][j] = v8f_t{0, 0, 0, 0, 0, 0, 0, 0};

  // First LDS row of the wave's tile i: contiguous rows, or two gate tiles
  // followed by the matching up tiles.
  const auto tile_row = [&](int i) {
    if constexpr (kSwiGlu)
      return (i >> 1) * kOutRows + wr * 32 + (i & 1) * 16;
    return wr * WRT * 16 + i * 16;
  };
  TG_GLOAD(0)
  TG_SSTORE(0)
  __syncthreads();
  for (int kb = 0; kb < nk; ++kb) {
    const int cur = kb & 1;
    TG_GLOAD(min(kb + 1, nk - 1))  // the last step re-reads a valid stage and discards it
    const __half* sa = lds[cur];
    const __half* sb = lds[cur] + BM * 32;
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      v16h_t af[WRT], bf[WTT];
#pragma unroll
      for (int i = 0; i < WRT; ++i)
        af[i] = TiledLoadFrag(sa, tile_row(i) + sub, ks);
#pragma unroll
      for (int j = 0; j < WTT; ++j) bf[j] = TiledLoadFrag(sb, wt * WTT * 16 + j * 16 + sub, ks);
#pragma unroll
      for (int i = 0; i < WRT; ++i)
#pragma unroll
        for (int j = 0; j < WTT; ++j)
          acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[i], bf[j], acc[i][j]);
    }
    TG_SSTORE(cur ^ 1)
    __syncthreads();
  }
#undef TG_GLOAD
#undef TG_SSTORE
  // C layout: lane holds S[row = 2l + half_id][col = sub] of each 16x16 tile (row = weight row, col = token).
  if constexpr (kSwiGlu) {
#pragma unroll
    for (int i = 0; i < 2; ++i)
#pragma unroll
      for (int j = 0; j < WTT; ++j) {
        const int tok = t0 + wt * WTT * 16 + j * 16 + sub;
        float v[8];
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const float g = acc[i][j][l];
          v[l] = (g / (1.0f + expf(-g))) * acc[i + 2][j][l];
        }
        // The two lanes of a token hold its even and odd rows: swap halves so
        // each stores 8 consecutive ones.
        unsigned packed[4];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
          const float give = half_id ? v[l] : v[4 + l];
          const float got = __shfl_sync(0xffffffffull, give, lane ^ 16);
          const float even = half_id ? got : v[l];
          const float odd = half_id ? v[4 + l] : got;
          packed[l] =
              __builtin_bit_cast(unsigned, __floats2half2_rn(even, odd));
        }
        if (tok < batch) {
          const v4u_t row8 = {packed[0], packed[1], packed[2], packed[3]};
          *reinterpret_cast<v4u_t*>(static_cast<__half*>(out) +
                                    static_cast<std::size_t>(tok) * m + r0 +
                                    wr * 32 + i * 16 + half_id * 8) = row8;
        }
      }
    return;
  }
  float* y = static_cast<float*>(out);
#pragma unroll
  for (int i = 0; i < WRT; ++i)
#pragma unroll
    for (int j = 0; j < WTT; ++j) {
      const int tok = t0 + wt * WTT * 16 + j * 16 + sub;
      if (tok < batch) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const int row = r0 + wr * WRT * 16 + i * 16 + 2 * l + half_id;
          if (row < m) y[static_cast<std::size_t>(tok) * m + row] = acc[i][j][l];
        }
      }
    }
}

bool ValidTiledShape(std::size_t batch, std::size_t m, std::size_t k) {
  return batch != 0 && m != 0 && k != 0 && m % kTiledRows == 0 && k % 32 == 0 &&
         batch <= 0x7fffffffu && m <= 0x7fffffffu;
}

}  // namespace

bool TiledF16Gemm(const __half* w_tiled, const __half* x, float* y,
                  std::size_t batch, std::size_t m, std::size_t k,
                  hipStream_t stream) {
  if (w_tiled == nullptr || x == nullptr || y == nullptr ||
      !ValidTiledShape(batch, m, k))
    return false;
  const __half* none = nullptr;
  const unsigned tok_tiles = static_cast<unsigned>((batch + 127) / 128);
  if (m % 256 == 0) {
    hipLaunchKernelGGL((TiledGemmKernel<false, 256, 128, 4, 2>),
                       dim3(tok_tiles, static_cast<unsigned>(m / 256)),
                       dim3(256), 0, stream, w_tiled, none, x, y,
                       static_cast<int>(batch), static_cast<int>(m),
                       static_cast<int>(k));
  } else {
    hipLaunchKernelGGL((TiledGemmKernel<false, 128, 128, 2, 4>),
                       dim3(tok_tiles, static_cast<unsigned>(m / 128)),
                       dim3(256), 0, stream, w_tiled, none, x, y,
                       static_cast<int>(batch), static_cast<int>(m),
                       static_cast<int>(k));
  }
  return true;
}

bool TiledF16SwiGlu(const __half* gate_tiled, const __half* up_tiled,
                    const __half* x, __half* y, std::size_t batch,
                    std::size_t m, std::size_t k, hipStream_t stream) {
  if (gate_tiled == nullptr || up_tiled == nullptr || x == nullptr ||
      y == nullptr || x == y || !ValidTiledShape(batch, m, k))
    return false;
  hipLaunchKernelGGL((TiledGemmKernel<true, 256, 128, 4, 2>),
                     dim3(static_cast<unsigned>((batch + 127) / 128),
                          static_cast<unsigned>(m / 128)),
                     dim3(256), 0, stream, gate_tiled, up_tiled, x, y,
                     static_cast<int>(batch), static_cast<int>(m),
                     static_cast<int>(k));
  return true;
}

}  // namespace mbufo::core::compute::gemm

#endif  // ENGINE_ENABLE_HIP