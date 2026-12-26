#if defined(ENGINE_ENABLE_HIP)
// Multi-row (2..8) decode GEMM for Q4_K weights against Q8_1-quantized activations, after llama.cpp's mul_mat_vec_q
// (ggml-cuda/mmvq.cu + vecdotq.cuh, MIT): every weight byte is read once, the nibbles are dotted with the int8
// activations 4 at a time (v_dot4), one accumulator per output column. Compared with the WMMA kernel (QuantGemvMulti)
// the per-weight ALU is a fraction (no F16 decode, no LDS staging, no barriers), so the kernel stays memory bound.
//   y[t][r] = sum_k W[r][k] * X[t][k], X pre-quantized by PrequantizeQ8_1 (36-byte blocks of 32, row stride in blocks).
// Numerics: activations are rounded to int8 per 32 values (as llama.cpp does); the result differs from the F32/F16
// activation kernels at the 1e-3 relative level.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/quant/int_dot.hpp"

namespace mbufo::core::compute::gemm {
namespace {

struct Q8Segs {
  const std::uint8_t* w[4];
  float* y[4];
  std::uint32_t m[4];
  std::uint32_t start[5];  // first block of each segment
  int n;
};

#ifndef Q8M_RPW
#define Q8M_RPW 2
#endif
constexpr int kRowsPerWave = Q8M_RPW;
#ifndef Q8M_WPB
#define Q8M_WPB 4
#endif
constexpr int kWavesPerBlock = Q8M_WPB;
constexpr std::uint32_t kRowsPerBlock = kRowsPerWave * kWavesPerBlock;

// One lane = 2 ints (8 weight bytes) of a 144-byte Q4_K block; 16 lanes cover a block, a wave covers 2 blocks per step.
template <int N>
__global__ __launch_bounds__(kWavesPerBlock * 32) void Q8MultiKernel(Q8Segs segs, std::size_t row_bytes,
                                                                    const std::uint8_t* __restrict__ xq,
                                                                    std::size_t x_row_bytes, std::uint32_t m_total_unused,
                                                                    std::uint32_t k) {
  (void)m_total_unused;
  int seg = 0;
#pragma unroll
  for (int i = 1; i < 4; ++i)
    if (i < segs.n && blockIdx.x >= segs.start[i]) seg = i;
  const std::uint8_t* __restrict__ w = segs.w[seg];
  float* __restrict__ y = segs.y[seg];
  const std::uint32_t m = segs.m[seg];
  const std::uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
  const std::uint32_t row0 = ((blockIdx.x - segs.start[seg]) * kWavesPerBlock + wave) * kRowsPerWave;
  if (row0 >= m) return;
  const std::uint32_t t = lane & 15u, half_blk = lane >> 4u;
  const std::uint32_t bq8_off = 2u * (t >> 2), wq = t & 3u;  // which pair of Q8_1 blocks / which int of 4 inside it
  const std::uint32_t j = bq8_off >> 1, jm = j & 1u;
  const std::uint32_t hi = static_cast<std::uint32_t>(-static_cast<std::int32_t>(j >= 2));
  const std::uint8_t* wr[kRowsPerWave];
#pragma unroll
  for (int r = 0; r < kRowsPerWave; ++r) wr[r] = w + static_cast<std::size_t>(row0 + r < m ? row0 + r : row0) * row_bytes;
  const std::uint32_t nblk = k / 256u;
  float acc[kRowsPerWave][N];
#pragma unroll
  for (int r = 0; r < kRowsPerWave; ++r)
#pragma unroll
    for (int c = 0; c < N; ++c) acc[r][c] = 0.0f;
  for (std::uint32_t kb = half_blk; kb < nblk; kb += 2u) {
    // activations of this block: Q8_1 blocks 8*kb + bq8_off + {0,1}
    int u[N][4];
    float d8[N][2];
    int usum[N][2];  // sum of this lane's 8 activation bytes per Q8_1 block: independent of the weights, shared by all rows
#pragma unroll
    for (int c = 0; c < N; ++c) {
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const std::uint8_t* q8b = xq + static_cast<std::size_t>(c) * x_row_bytes + static_cast<std::size_t>(8u * kb + bq8_off + i) * 36u;
        __half d8h{};
        __builtin_memcpy(&d8h, q8b, sizeof(d8h));
        d8[c][i] = __half2float(d8h);
        const int* q8 = reinterpret_cast<const int*>(q8b + 4) + wq;
        u[c][2 * i + 0] = q8[0];
        u[c][2 * i + 1] = q8[4];
        usum[c][i] = quant::intdot::Dot4U4S8(0x01010101, u[c][2 * i + 1], quant::intdot::Dot4U4S8(0x01010101, u[c][2 * i + 0], 0));
      }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerWave; ++r) {
      const std::uint8_t* b = wr[r] + static_cast<std::size_t>(kb) * 144u;
      const unsigned dm = *reinterpret_cast<const unsigned*>(b);
      const int* q4 = reinterpret_cast<const int*>(b + 16 + 16u * bq8_off + 4u * wq);
      const int v0 = q4[0], v1 = q4[4];
      const std::uint16_t* scales = reinterpret_cast<const std::uint16_t*>(b + 4);
      const std::uint32_t s0 = scales[jm + 0], s2 = scales[jm + 2], s4 = scales[jm + 4];
      std::uint16_t aux[2];
      aux[0] = static_cast<std::uint16_t>(((s0 & 0x3f3fu) & ~hi) | ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & hi));
      aux[1] = static_cast<std::uint16_t>(((s2 & 0x3f3fu) & ~hi) | ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & hi));
      const std::uint8_t* sc = reinterpret_cast<const std::uint8_t*>(aux);
      const std::uint8_t* mn = sc + 2;
      const float dmx = __half2float(__builtin_bit_cast(__half, static_cast<std::uint16_t>(dm & 0xFFFFu)));
      const float dmy = __half2float(__builtin_bit_cast(__half, static_cast<std::uint16_t>(dm >> 16)));
#pragma unroll
      for (int c = 0; c < N; ++c) {
        float sumf_d = 0.0f, sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const int v0i = (v0 >> (4 * i)) & 0x0F0F0F0F;
          const int v1i = (v1 >> (4 * i)) & 0x0F0F0F0F;
          const int dot1 = quant::intdot::Dot4U4S8(v1i, u[c][2 * i + 1], quant::intdot::Dot4U4S8(v0i, u[c][2 * i + 0], 0));
          sumf_d += d8[c][i] * static_cast<float>(dot1 * sc[i]);
          sumf_m += d8[c][i] * static_cast<float>(usum[c][i] * mn[i]);
        }
        acc[r][c] += dmx * sumf_d - dmy * sumf_m;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < kRowsPerWave; ++r)
#pragma unroll
    for (int c = 0; c < N; ++c) {
      float v = acc[r][c];
#pragma unroll
      for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
      if (lane == 0 && row0 + r < m) y[static_cast<std::size_t>(c) * m + row0 + r] = v;
    }
}

template <int N>
void LaunchN(const Q8Segs& s, std::size_t row_bytes, const void* xq, std::size_t xrb, std::uint32_t k, hipStream_t st) {
  hipLaunchKernelGGL((Q8MultiKernel<N>), dim3(s.start[s.n]), dim3(kWavesPerBlock * 32), 0, st, s, row_bytes,
                     static_cast<const std::uint8_t*>(xq), xrb, 0u, k);
}

}  // namespace

bool QuantGemvQ8Group(const void* const* w, float* const* y, const std::size_t* m, int n_weights, const void* x_q8,
                      std::size_t x_stride_blocks, std::size_t n_tokens, std::size_t k, hipStream_t stream) {
  if (w == nullptr || y == nullptr || m == nullptr || x_q8 == nullptr || n_weights < 1 || n_weights > 4 ||
      n_tokens < 1 || n_tokens > 8 || k == 0 || k % 256 != 0 || reinterpret_cast<std::uintptr_t>(x_q8) % 4 != 0)
    return false;
  Q8Segs s{};
  s.n = n_weights;
  for (int i = 0; i < n_weights; ++i) {
    if (w[i] == nullptr || y[i] == nullptr || m[i] == 0 || reinterpret_cast<std::uintptr_t>(w[i]) % 16 != 0) return false;
    s.w[i] = static_cast<const std::uint8_t*>(w[i]);
    s.y[i] = y[i];
    s.m[i] = static_cast<std::uint32_t>(m[i]);
    s.start[i + 1] = s.start[i] + static_cast<std::uint32_t>((m[i] + kRowsPerBlock - 1) / kRowsPerBlock);
  }
  const std::size_t row_bytes = k / 256 * 144, xrb = x_stride_blocks * 36;
  const std::uint32_t kk = static_cast<std::uint32_t>(k);
  switch (n_tokens) {
    case 1: LaunchN<1>(s, row_bytes, x_q8, xrb, kk, stream); break;
    case 2: LaunchN<2>(s, row_bytes, x_q8, xrb, kk, stream); break;
    case 3: LaunchN<3>(s, row_bytes, x_q8, xrb, kk, stream); break;
    case 4: LaunchN<4>(s, row_bytes, x_q8, xrb, kk, stream); break;
    case 5: LaunchN<5>(s, row_bytes, x_q8, xrb, kk, stream); break;
    case 6: LaunchN<6>(s, row_bytes, x_q8, xrb, kk, stream); break;
    case 7: LaunchN<7>(s, row_bytes, x_q8, xrb, kk, stream); break;
    default: LaunchN<8>(s, row_bytes, x_q8, xrb, kk, stream); break;
  }
  return true;
}

}  // namespace mbufo::core::compute::gemm

#endif  // ENGINE_ENABLE_HIP
