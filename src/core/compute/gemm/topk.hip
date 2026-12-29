#if defined(ENGINE_ENABLE_HIP)

#include "src/core/compute/gemm/gemm.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <limits>

namespace mbufo::core::compute::gemm {
namespace {

constexpr std::uint32_t kTopK = 16U;
constexpr std::uint32_t kBlockThreads = 256U;

__device__ __forceinline__ bool Better(float av, std::int32_t ai, float bv,
                                       std::int32_t bi) {
  return (av > bv) || (av == bv && ai < bi);
}

__device__ void MergeIntoTop16(TopKCandidate* top, const TopKCandidate* buf,
                               std::uint32_t count) {
  for (std::uint32_t j = 0; j < count; ++j) {
    const float v = buf[j].value;
    const std::int32_t id = buf[j].index;
    if (!Better(v, id, top[kTopK - 1U].value, top[kTopK - 1U].index))
      continue;
    std::uint32_t slot = kTopK - 1U;
    while (slot > 0U && Better(v, id, top[slot - 1U].value, top[slot - 1U].index)) {
      top[slot] = top[slot - 1U];
      --slot;
    }
    top[slot] = {v, id};
  }
}

__global__ __launch_bounds__(kBlockThreads) void Top16Stage1Kernel(
    const float* __restrict__ logits, TopKCandidate* __restrict__ partials,
    std::uint32_t vocab, std::uint32_t stride, std::uint32_t parts) {
  __shared__ TopKCandidate s_top[kTopK];
  __shared__ TopKCandidate s_buf[kBlockThreads];
  __shared__ std::uint32_t s_count;

  const std::uint32_t part = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;

  if (tid < kTopK) {
    s_top[tid] = {-INFINITY, INT32_MAX};
  }
  __syncthreads();

  const std::uint32_t chunk = (vocab + parts - 1U) / parts;
  const std::uint32_t begin = part * chunk;
  const std::uint32_t end = min(vocab, begin + chunk);
  const float* row = logits + static_cast<std::size_t>(tok) * stride;

  float floor_val = -INFINITY;
  std::int32_t floor_id = INT32_MAX;

  for (std::uint32_t base = begin; base < end; base += kBlockThreads) {
    const std::uint32_t idx = base + tid;
    bool hit = false;
    float v = -INFINITY;
    if (idx < end) {
      v = row[idx];
      if (!isnan(v) && Better(v, static_cast<std::int32_t>(idx), floor_val, floor_id)) {
        hit = true;
      }
    }
    if (tid == 0)
      s_count = 0U;
    __syncthreads();
    if (hit) {
      const std::uint32_t pos = atomicAdd(&s_count, 1U);
      s_buf[pos] = {v, static_cast<std::int32_t>(idx)};
    }
    __syncthreads();
    if (s_count != 0U) {
      if (tid == 0) {
        MergeIntoTop16(s_top, s_buf, s_count);
      }
      __syncthreads();
      floor_val = s_top[kTopK - 1U].value;
      floor_id = s_top[kTopK - 1U].index;
    }
  }

  if (tid < kTopK) {
    partials[(static_cast<std::size_t>(tok) * parts + part) * kTopK + tid] =
        s_top[tid];
  }
}

__global__ __launch_bounds__(kBlockThreads) void Top16Stage2Kernel(
    const TopKCandidate* __restrict__ partials, float* __restrict__ out_vals,
    std::int32_t* __restrict__ out_ids, std::uint32_t total_cands) {
  __shared__ TopKCandidate s_top[kTopK];
  __shared__ TopKCandidate s_buf[kBlockThreads];
  __shared__ std::uint32_t s_count;

  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;

  if (tid < kTopK) {
    s_top[tid] = {-INFINITY, INT32_MAX};
  }
  __syncthreads();

  const TopKCandidate* row = partials + static_cast<std::size_t>(tok) * total_cands;
  float floor_val = -INFINITY;
  std::int32_t floor_id = INT32_MAX;

  for (std::uint32_t base = 0; base < total_cands; base += kBlockThreads) {
    const std::uint32_t idx = base + tid;
    bool hit = false;
    TopKCandidate c{-INFINITY, INT32_MAX};
    if (idx < total_cands) {
      c = row[idx];
      if (c.index != INT32_MAX && !isnan(c.value) &&
          Better(c.value, c.index, floor_val, floor_id)) {
        hit = true;
      }
    }
    if (tid == 0)
      s_count = 0U;
    __syncthreads();
    if (hit) {
      const std::uint32_t pos = atomicAdd(&s_count, 1U);
      s_buf[pos] = c;
    }
    __syncthreads();
    if (s_count != 0U) {
      if (tid == 0) {
        MergeIntoTop16(s_top, s_buf, s_count);
      }
      __syncthreads();
      floor_val = s_top[kTopK - 1U].value;
      floor_id = s_top[kTopK - 1U].index;
    }
  }

  if (tid < kTopK) {
    const std::size_t dst = static_cast<std::size_t>(tok) * kTopK + tid;
    const TopKCandidate c = s_top[tid];
    out_vals[dst] = c.index == INT32_MAX ? -INFINITY : c.value;
    out_ids[dst] = c.index == INT32_MAX ? -1 : c.index;
  }
}

}  // namespace

void Top16(const float* logits, TopKCandidate* scratch, float* out_vals,
           std::int32_t* out_ids, std::uint32_t n_tokens, std::uint32_t vocab,
           std::uint32_t stride, hipStream_t stream) {
  if (n_tokens == 0 || vocab == 0 || stride < vocab || logits == nullptr ||
      scratch == nullptr || out_vals == nullptr || out_ids == nullptr) {
    return;
  }
  const std::uint32_t parts =
      vocab <= 4096U ? 8U : (vocab <= 32768U ? 32U : kTopKMaxParts);
  hipLaunchKernelGGL(Top16Stage1Kernel, dim3(parts, n_tokens),
                     dim3(kBlockThreads), 0, stream, logits, scratch, vocab,
                     stride, parts);
  hipLaunchKernelGGL(Top16Stage2Kernel, dim3(n_tokens), dim3(kBlockThreads), 0,
                     stream, scratch, out_vals, out_ids, parts * kTopK);
}

}  // namespace mbufo::core::compute::gemm

#endif  // ENGINE_ENABLE_HIP
