#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mbufo::core::npu::fusion_kernels {
namespace {

constexpr int kMaxMembers = 4;

__device__ __forceinline__ float Bf16ToFloatDev(std::uint16_t b) {
  return __uint_as_float(static_cast<std::uint32_t>(b) << 16);
}

struct ScatterArgs {
  float* dst[kMaxMembers];
  std::uint32_t col_off[kMaxMembers];
  std::uint32_t col_len[kMaxMembers];
  std::uint32_t count;
};

__global__ void ScatterBf16ToF32Kernel(const std::uint16_t* __restrict__ src,
                                       const float* __restrict__ row_scales,
                                       const float* __restrict__ col_scales,
                                       std::uint32_t rows,
                                       std::uint32_t total_n,
                                       ScatterArgs args) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(rows) * total_n;
  if (idx >= total) return;
  const std::uint32_t r = static_cast<std::uint32_t>(idx / total_n);
  const std::uint32_t c =
      static_cast<std::uint32_t>(idx - static_cast<std::size_t>(r) * total_n);
  float val = Bf16ToFloatDev(src[idx]);
  if (row_scales != nullptr) val *= row_scales[r] * col_scales[c];
  for (std::uint32_t m = 0; m < args.count; ++m) {
    if (c >= args.col_off[m] && c < args.col_off[m] + args.col_len[m]) {
      if (args.dst[m] != nullptr) {
        args.dst[m][static_cast<std::size_t>(r) * args.col_len[m] +
                    (c - args.col_off[m])] = val;
      }
      return;
    }
  }
}

__global__ void QuantizeF16ToI8PerRowKernel(const __half* __restrict__ src,
                                            std::int8_t* __restrict__ dst,
                                            float* __restrict__ row_scales,
                                            std::uint32_t rows,
                                            std::uint32_t cols) {
  const std::uint32_t r = blockIdx.x;
  if (r >= rows) return;
  const __half* row_src = src + static_cast<std::size_t>(r) * cols;
  std::int8_t* row_dst = dst + static_cast<std::size_t>(r) * cols;

  // Fast single-pass path: cache up to 16 elems/thread (cols <= 4096, covers
  // 2304 and 3072) in registers using vectorized half2 loads and warp-shuffle
  // reduction (1 __syncthreads() total instead of 2 global passes + 8 barriers).
  const bool aligned2 = ((cols & 1u) == 0u) &&
                        ((reinterpret_cast<std::uintptr_t>(row_src) & 3u) == 0u);
  float local_max = 0.0f;
  float reg_vals[16];
  const std::uint32_t num_h2 = cols >> 1;
  const bool use_cache = aligned2 && (cols <= 4096u);

  if (use_cache) {
    const auto* row_h2 = reinterpret_cast<const __half2*>(row_src);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::uint32_t idx2 = threadIdx.x + static_cast<std::uint32_t>(k) * blockDim.x;
      if (idx2 < num_h2) {
        const float2 fv = __half22float2(row_h2[idx2]);
        reg_vals[k * 2] = fv.x;
        reg_vals[k * 2 + 1] = fv.y;
        const float ax = fabsf(fv.x);
        const float ay = fabsf(fv.y);
        if (ax > local_max) local_max = ax;
        if (ay > local_max) local_max = ay;
      }
    }
  } else {
    for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
      const float v = fabsf(__half2float(row_src[c]));
      if (v > local_max) local_max = v;
    }
  }

  // Wavefront reduction.
  for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
    const float other = __shfl_xor(local_max, offset);
    if (other > local_max) local_max = other;
  }
  __shared__ float s_warp[16];
  const std::uint32_t lane = threadIdx.x & (warpSize - 1);
  const std::uint32_t wid = threadIdx.x / warpSize;
  const std::uint32_t nwarps = blockDim.x / warpSize;
  if (lane == 0) s_warp[wid] = local_max;
  __syncthreads();

  if (wid == 0) {
    float v = (lane < nwarps) ? s_warp[lane] : 0.0f;
    for (int offset = warpSize >> 1; offset > 0; offset >>= 1) {
      const float other = __shfl_xor(v, offset);
      if (other > v) v = other;
    }
    if (lane == 0) s_warp[0] = v;
  }
  __syncthreads();

  const float row_max = s_warp[0];
  const float scale = row_max > 0.0f ? (row_max / 127.0f) : 1.0f;
  const float inv = row_max > 0.0f ? (127.0f / row_max) : 0.0f;
  if (threadIdx.x == 0) row_scales[r] = scale;

  if (use_cache) {
    auto* row_dst2 = reinterpret_cast<std::int16_t*>(row_dst);
    const bool out_aligned2 =
        (reinterpret_cast<std::uintptr_t>(row_dst) & 1u) == 0u;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
      const std::uint32_t idx2 = threadIdx.x + static_cast<std::uint32_t>(k) * blockDim.x;
      if (idx2 < num_h2) {
        int q0 = __float2int_rn(reg_vals[k * 2] * inv);
        int q1 = __float2int_rn(reg_vals[k * 2 + 1] * inv);
        if (q0 > 127) q0 = 127;
        if (q0 < -127) q0 = -127;
        if (q1 > 127) q1 = 127;
        if (q1 < -127) q1 = -127;
        if (out_aligned2) {
          const std::uint16_t packed =
              static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q0))) |
              (static_cast<std::uint16_t>(static_cast<std::uint8_t>(static_cast<std::int8_t>(q1))) << 8);
          row_dst2[idx2] = static_cast<std::int16_t>(packed);
        } else {
          row_dst[idx2 * 2] = static_cast<std::int8_t>(q0);
          row_dst[idx2 * 2 + 1] = static_cast<std::int8_t>(q1);
        }
      }
    }
  } else {
    for (std::uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
      int q = __float2int_rn(__half2float(row_src[c]) * inv);
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      row_dst[c] = static_cast<std::int8_t>(q);
    }
  }
}

}  // namespace

void LaunchScatterBf16ToF32(const std::uint16_t* src, std::uint32_t rows,
                            std::uint32_t total_n, float* const* dsts,
                            const std::uint32_t* col_offs,
                            const std::uint32_t* col_lens, std::uint32_t count,
                            hipStream_t stream,
                            const float* row_scales,
                            const float* col_scales) {
  const std::size_t total = static_cast<std::size_t>(rows) * total_n;
  if (total == 0 || count == 0) return;
  ScatterArgs args{};
  args.count = count > kMaxMembers ? kMaxMembers : count;
  for (std::uint32_t i = 0; i < args.count; ++i) {
    args.dst[i] = dsts[i];
    args.col_off[i] = col_offs[i];
    args.col_len[i] = col_lens[i];
  }
  constexpr int kBlock = 256;
  const int grid = static_cast<int>((total + kBlock - 1) / kBlock);
  ScatterBf16ToF32Kernel<<<grid, kBlock, 0, stream>>>(src, row_scales,
                                                      col_scales, rows,
                                                      total_n, args);
}

void LaunchQuantizeF16ToI8PerRow(const void* src_f16, std::int8_t* dst,
                                 float* row_scales, std::uint32_t rows,
                                 std::uint32_t cols, hipStream_t stream) {
  if (rows == 0 || cols == 0) return;
  QuantizeF16ToI8PerRowKernel<<<rows, 256, 0, stream>>>(
      static_cast<const __half*>(src_f16), dst, row_scales, rows, cols);
}

}  // namespace mbufo::core::npu::fusion_kernels
