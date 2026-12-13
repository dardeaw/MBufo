#pragma once

// Shared device math helpers (single source; previously copied verbatim
// into five kernel TUs). Kept as free __device__ functions per the repo
// rule that kernels stay non-virtual.

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float SoftplusF(float x) {
  return x > 20.0f ? x : log1pf(__expf(x));
}

__device__ __forceinline__ float SiluF(float x) {
  return x * SigmoidF(x);
}
