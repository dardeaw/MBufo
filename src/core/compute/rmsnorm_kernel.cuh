#pragma once

// Shared RMSNorm kernel (llama/glimmer copies were verbatim-identical;
// other families keep their own variants documented in their TUs).

static __global__ void RmsNormKernel(const float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     float* __restrict__ out, std::uint32_t dim,
                                     float eps) {
  const std::uint32_t t = blockIdx.x;
  const float* row = x + static_cast<std::size_t>(t) * dim;
  float* orow = out + static_cast<std::size_t>(t) * dim;
  __shared__ float red[32];
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  float v = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float x0 = row[i];
    v += x0 * x0;
  }
  v += __shfl_down_sync(0xffffffffull, v, 16);
  v += __shfl_down_sync(0xffffffffull, v, 8);
  v += __shfl_down_sync(0xffffffffull, v, 4);
  v += __shfl_down_sync(0xffffffffull, v, 2);
  v += __shfl_down_sync(0xffffffffull, v, 1);
  if (lane == 0)
    red[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (threadIdx.x < 8)
    total = red[threadIdx.x];
  total += __shfl_down_sync(0xffffffffull, total, 4);
  total += __shfl_down_sync(0xffffffffull, total, 2);
  total += __shfl_down_sync(0xffffffffull, total, 1);
  // Broadcasts never cross wavefronts: share lane 0's sum through LDS.
  __shared__ float inv_s;
  if (threadIdx.x == 0)
    inv_s = rsqrtf(total / static_cast<float>(dim) + eps);
  __syncthreads();
  const float inv = inv_s;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    orow[i] = row[i] * inv * gamma[i];
  }
}
