// Block-float (v8bfp16ebs8) staging kernels for the XDNA2 GEMM slice path:
// activations/weights encoded on-GPU into pinned NPU staging buffers and
// results decoded on-GPU. Ported from gufo-org/gufo (MIT) via mikealanni's
// fork (src/families/qwen/qwen4exp_engine/rocm/kernels.hip.cpp), trimmed to
// the Q8_0-weight / non-residual paths this plug-in uses.

#if defined(__HIP__)

#include "src/core/compute/npu/mike/mike_npu_gemm.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mbufo::core::npu::mike {
namespace {

constexpr int kTileM = 128;
constexpr int kTileK = 64;
constexpr int kTileN = 128;
constexpr int kTileRowsC = 4 * kTileM;  // 512
constexpr unsigned kThreads = 256;

__host__ __device__ constexpr std::uint32_t PaddedRows(std::uint32_t tokens) {
  return (tokens + kTileRowsC - 1) / kTileRowsC * kTileRowsC;
}

unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

struct Q8_0Block {
  __half d;
  std::int8_t qs[32];
};

// One group of 8 values -> [exponent][8 mantissas]: value = q * 2^(e-127)/64.
__device__ inline void EncodeGroup(const float* v, std::uint8_t* out) {
  unsigned max_exp = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    max_exp = max(max_exp, (__float_as_uint(v[i]) >> 23) & 0xFFu);
  }
  const float inv = __uint_as_float(max_exp >= 7 ? (260u - max_exp) << 23 : 0u);
  out[0] = static_cast<std::uint8_t>(max_exp);
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float q = fminf(127.0F, fmaxf(-128.0F, rintf(v[i] * inv)));
    out[1 + i] = static_cast<std::uint8_t>(static_cast<std::int8_t>(q));
  }
}

__global__ void __launch_bounds__(256)
    EncodeActivationsKernel(const __half* __restrict__ x,
                            std::uint8_t* __restrict__ out,
                            std::uint32_t k_slice, std::uint32_t k_offset,
                            std::uint32_t k_valid, std::size_t ldx,
                            std::uint32_t valid_rows) {
  __shared__ __align__(16) __half tile[kTileM * kTileK];
  __shared__ __align__(16) std::uint8_t staged[kTileM * kTileK / 8 * 9];
  const std::uint32_t tiles_k = k_slice / kTileK;
  const std::uint32_t tile_row = blockIdx.x / tiles_k;
  const std::uint32_t tile_col = blockIdx.x % tiles_k;
  const std::uint32_t t = threadIdx.x;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t row = (t >> 3) + 32 * j;
    const std::uint32_t vec = t & 7;
    const std::uint32_t col = tile_col * kTileK + vec * 8;
    uint4 raw = make_uint4(0, 0, 0, 0);
    const std::size_t abs_row = std::size_t{tile_row} * kTileM + row;
    if (abs_row < valid_rows && k_offset + col + 8 <= k_valid) {
      raw = *reinterpret_cast<const uint4*>(&x[abs_row * ldx + k_offset + col]);
    }
    *reinterpret_cast<uint4*>(&tile[row * kTileK + vec * 8]) = raw;
  }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const std::uint32_t gi = t + 256 * j;
    const std::uint32_t rib = gi & 7;
    const std::uint32_t block = (gi >> 3) & 1;
    const std::uint32_t sc = (gi >> 4) & 7;
    const std::uint32_t sr = gi >> 7;
    const std::uint32_t row = sr * 16 + block * 8 + rib;
    const uint4 raw =
        *reinterpret_cast<const uint4*>(&tile[row * kTileK + sc * 8]);
    const __half* h = reinterpret_cast<const __half*>(&raw);
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __half2float(h[i]);
    EncodeGroup(v, staged + gi * 9);
  }
  __syncthreads();
  const uint4* src = reinterpret_cast<const uint4*>(staged);
  uint4* dst =
      reinterpret_cast<uint4*>(out + static_cast<std::size_t>(blockIdx.x) *
                                         (kTileM * kTileK / 8 * 9));
  for (std::uint32_t i = t; i < kTileM * kTileK / 8 * 9 / 16; i += 256) {
    dst[i] = src[i];
  }
}

__global__ void EncodeWeightsQ8Kernel(const Q8_0Block* __restrict__ w,
                                      std::uint8_t* __restrict__ out,
                                      std::uint32_t row0, std::uint32_t cols,
                                      std::uint32_t k_slice,
                                      std::uint32_t k_offset,
                                      std::uint32_t k_valid,
                                      std::uint32_t k_total) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total = std::size_t{k_slice} * cols / 8;
  if (g >= total) return;
  constexpr std::uint32_t kGroupsPerTile = kTileK * kTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_k = k_slice / kTileK;
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile / tiles_k);
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile % tiles_k);
  const std::uint32_t cib = gi & 7;
  const std::uint32_t block = (gi >> 3) & 1;
  const std::uint32_t sr = (gi >> 4) & 7;
  const std::uint32_t sc2 = gi >> 7;
  const std::uint32_t kk = k_offset + tile_row * kTileK + sr * 8;
  const std::uint32_t nn = tile_col * kTileN + (sc2 * 2 + block) * 8 + cib;
  float v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (kk + 8 <= k_valid) {
    const Q8_0Block& b =
        w[static_cast<std::size_t>(row0 + nn) * (k_total / 32) + kk / 32];
    const float scale = __half2float(b.d);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      v[i] = scale * static_cast<float>(b.qs[(kk % 32) + i]);
    }
  }
  EncodeGroup(v, out + g * 9);
}

__global__ void DecodeOutputKernel(const std::uint8_t* __restrict__ in,
                                   float* __restrict__ out,
                                   std::uint32_t tokens, std::uint32_t cols,
                                   std::size_t out_pitch, std::uint32_t col0,
                                   std::uint32_t valid_cols) {
  const std::size_t g = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  const std::size_t total_groups = std::size_t{PaddedRows(tokens)} * cols / 8;
  __shared__ __align__(16) std::uint8_t staged[256 * 9];
  const bool full_block =
      (std::size_t{blockIdx.x} + 1) * blockDim.x <= total_groups;
  if (full_block) {
    const uint4* src = reinterpret_cast<const uint4*>(
        in + std::size_t{blockIdx.x} * blockDim.x * 9);
    if (threadIdx.x < 144) {
      reinterpret_cast<uint4*>(staged)[threadIdx.x] = src[threadIdx.x];
    }
    __syncthreads();
  } else if (g >= total_groups) {
    return;
  }
  constexpr std::uint32_t kGroupsPerTile = kTileRowsC * kTileN / 8;
  const std::size_t tile = g / kGroupsPerTile;
  const std::uint32_t gi = static_cast<std::uint32_t>(g % kGroupsPerTile);
  const std::uint32_t tiles_n = cols / kTileN;
  const std::uint32_t tile_row = static_cast<std::uint32_t>(tile / tiles_n);
  const std::uint32_t tile_col = static_cast<std::uint32_t>(tile % tiles_n);
  const std::uint32_t rib = gi & 7;
  const std::uint32_t bc = (gi >> 3) & 1;
  const std::uint32_t br = (gi >> 4) & 1;
  const std::uint32_t sc = (gi >> 5) & 7;
  const std::uint32_t sr = gi >> 8;
  const std::size_t row =
      std::size_t{tile_row} * kTileRowsC + (sr * 2 + br) * 8 + rib;
  const std::uint32_t col = tile_col * kTileN + (sc * 2 + bc) * 8;
  if (row >= tokens || (valid_cols != 0 && col >= valid_cols)) return;
  const std::uint8_t* p = full_block ? staged + threadIdx.x * 9 : in + g * 9;
  const float mult = ldexpf(1.0F, static_cast<int>(p[0]) - 127) / 64.0F;
  float* dst = out + row * out_pitch + col0 + col;
  if (((out_pitch | col0) & 3) != 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      dst[i] = static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
    }
    return;
  }
  float4 r0, r1;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float v =
        static_cast<float>(static_cast<std::int8_t>(p[1 + i])) * mult;
    if (i < 4) {
      reinterpret_cast<float*>(&r0)[i] = v;
    } else {
      reinterpret_cast<float*>(&r1)[i - 4] = v;
    }
  }
  *reinterpret_cast<float4*>(dst) = r0;
  *reinterpret_cast<float4*>(dst + 4) = r1;
}

}  // namespace

void EncodeActivations(const __half* x, std::size_t ldx, std::uint32_t tokens,
                       std::uint32_t k_slice, std::uint32_t k_offset,
                       std::uint32_t k_valid, void* dst, hipStream_t stream) {
  const dim3 grid(((tokens + kTileM - 1) / kTileM) * (k_slice / kTileK));
  hipLaunchKernelGGL(EncodeActivationsKernel, grid, dim3(256), 0, stream, x,
                     static_cast<std::uint8_t*>(dst), k_slice, k_offset, k_valid,
                     ldx, tokens);
}

void EncodeWeights(const void* q8, std::uint32_t k_total, std::uint32_t row0,
                   std::uint32_t cols, std::uint32_t k_slice,
                   std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                   hipStream_t stream) {
  const std::size_t groups = std::size_t{k_slice} * cols / 8;
  hipLaunchKernelGGL(EncodeWeightsQ8Kernel, dim3(Blocks(groups)), dim3(kThreads), 0,
                     stream, static_cast<const Q8_0Block*>(q8),
                     static_cast<std::uint8_t*>(dst), row0, cols, k_slice, k_offset,
                     k_valid, k_total);
}

void DecodeOutput(const void* src, float* out, std::uint32_t tokens,
                  std::uint32_t cols, std::size_t out_pitch, std::uint32_t col0,
                  hipStream_t stream) {
  const std::size_t groups = std::size_t{PaddedRows(tokens)} * cols / 8;
  hipLaunchKernelGGL(DecodeOutputKernel, dim3(Blocks(groups)), dim3(kThreads), 0,
                     stream, static_cast<const std::uint8_t*>(src), out, tokens,
                     cols, out_pitch, col0, std::uint32_t{0});
}

}  // namespace mbufo::core::npu::mike

#endif  // ENGINE_ENABLE_HIP
