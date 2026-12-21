// DFlash2 draft kernels (muse-glimmer 1.5 companion draft): the per-layer
// dynamic short convolutions and the selector lattice. Ports of llama.cpp's
// build_dflash2_conv / build_dflash2_selector; single block per call (one
// draft session), so no sequence dimension.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/models/glimmer/kernels/kernels.hpp"

namespace mbufo::models::glimmer::kernels {
namespace {

// out[t][c] = sum_{tap < min(K, n)} [t >= tap] *
//     (dyn[t][g(c) + n_groups * (tap + K * side)] + base[c + hidden * (tap + K * side)])
//     * x[t - tap][c]
// `dyn` is the per-token projection of the pre-conv activations: layout per
// token [side][tap][group], group = c / group_size.
__global__ void Dflash2ConvKernel(const float* __restrict__ x,
                                  const float* __restrict__ dyn,
                                  const float* __restrict__ base,
                                  float* __restrict__ out,
                                  std::uint32_t n_tokens, std::uint32_t hidden,
                                  std::uint32_t kernel, std::uint32_t group_size,
                                  std::uint32_t side) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (c >= hidden || t >= n_tokens)
    return;
  const std::uint32_t n_groups = hidden / group_size;
  const std::uint32_t g = c / group_size;
  const std::size_t dyn_stride = static_cast<std::size_t>(2) * kernel * n_groups;
  float acc = 0.0F;
  for (std::uint32_t tap = 0; tap < kernel && tap <= t; ++tap) {
    const std::uint32_t slot = tap + kernel * side;
    const float coeff = dyn[static_cast<std::size_t>(t) * dyn_stride + g +
                            static_cast<std::size_t>(n_groups) * slot] +
                        base[c + static_cast<std::size_t>(hidden) * slot];
    acc += coeff * x[static_cast<std::size_t>(t - tap) * hidden + c];
  }
  out[static_cast<std::size_t>(t) * hidden + c] = acc;
}

// Per-row top-k (k <= 32), two stages. Stage 1: each (row, split) block loads its vocab slice into LDS and takes its
// top-k by k block-wide argmax passes (taken entries are overwritten with -inf). Stage 2: one block per row merges the
// split winners the same way. Ties keep the lowest index in both stages, so the result equals a single global pass.
constexpr std::uint32_t kTopKThreads = 256;
constexpr std::uint32_t kTopKMax = 32;
constexpr std::uint32_t kTopKSlice = 8192;
constexpr std::uint32_t kTopKMaxSplits = 64;

__device__ inline bool TopKBetter(float v, std::int32_t i, float bv, std::int32_t bi) {
  return v > bv || (v == bv && i < bi);
}

__device__ inline void TopKBlockArgmax(float* s_val, std::int32_t* s_idx) {
  for (std::uint32_t stride = kTopKThreads / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride &&
        TopKBetter(s_val[threadIdx.x + stride], s_idx[threadIdx.x + stride], s_val[threadIdx.x], s_idx[threadIdx.x])) {
      s_val[threadIdx.x] = s_val[threadIdx.x + stride];
      s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
    }
    __syncthreads();
  }
}

__global__ void Dflash2TopKSliceKernel(const float* __restrict__ logits, std::int32_t* __restrict__ tmp_ids,
                                       float* __restrict__ tmp_vals, std::uint32_t vocab, std::uint32_t k,
                                       std::uint32_t splits) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t split = blockIdx.y;
  const std::uint32_t begin = split * kTopKSlice;
  const std::uint32_t end = min(begin + kTopKSlice, vocab);
  __shared__ float slice[kTopKSlice];
  __shared__ float s_val[kTopKThreads];
  __shared__ std::int32_t s_idx[kTopKThreads];
  const float* src = logits + static_cast<std::size_t>(row) * vocab;
  for (std::uint32_t i = begin + threadIdx.x; i < end; i += kTopKThreads) slice[i - begin] = src[i];
  __syncthreads();
  const std::size_t base = (static_cast<std::size_t>(row) * splits + split) * k;
  for (std::uint32_t pass = 0; pass < k; ++pass) {
    float best = -INFINITY;
    std::int32_t best_i = 0x7fffffff;
    for (std::uint32_t i = begin + threadIdx.x; i < end; i += kTopKThreads) {
      const float v = slice[i - begin];
      if (TopKBetter(v, static_cast<std::int32_t>(i), best, best_i)) {
        best = v;
        best_i = static_cast<std::int32_t>(i);
      }
    }
    s_val[threadIdx.x] = best;
    s_idx[threadIdx.x] = best_i;
    __syncthreads();
    TopKBlockArgmax(s_val, s_idx);
    if (threadIdx.x == 0) {
      tmp_ids[base + pass] = s_idx[0];
      tmp_vals[base + pass] = s_val[0];
      if (s_idx[0] != 0x7fffffff) slice[s_idx[0] - begin] = -INFINITY;
    }
    __syncthreads();
  }
}

__global__ void Dflash2TopKMergeKernel(const std::int32_t* __restrict__ tmp_ids, const float* __restrict__ tmp_vals,
                                       std::int32_t* __restrict__ out_ids, float* __restrict__ out_vals,
                                       std::uint32_t k, std::uint32_t splits) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t n = splits * k;
  __shared__ float cv[kTopKMaxSplits * kTopKMax];
  __shared__ std::int32_t ci[kTopKMaxSplits * kTopKMax];
  __shared__ float s_val[kTopKThreads];
  __shared__ std::int32_t s_idx[kTopKThreads];
  __shared__ std::uint32_t s_pos[kTopKThreads];
  const std::size_t base = static_cast<std::size_t>(row) * n;
  for (std::uint32_t i = threadIdx.x; i < n; i += kTopKThreads) {
    cv[i] = tmp_vals[base + i];
    ci[i] = tmp_ids[base + i];
  }
  __syncthreads();
  for (std::uint32_t pass = 0; pass < k; ++pass) {
    float best = -INFINITY;
    std::int32_t best_i = 0x7fffffff;
    std::uint32_t best_p = 0;
    for (std::uint32_t i = threadIdx.x; i < n; i += kTopKThreads) {
      if (TopKBetter(cv[i], ci[i], best, best_i)) {
        best = cv[i];
        best_i = ci[i];
        best_p = i;
      }
    }
    s_val[threadIdx.x] = best;
    s_idx[threadIdx.x] = best_i;
    s_pos[threadIdx.x] = best_p;
    __syncthreads();
    for (std::uint32_t stride = kTopKThreads / 2; stride > 0; stride >>= 1) {
      if (threadIdx.x < stride &&
          TopKBetter(s_val[threadIdx.x + stride], s_idx[threadIdx.x + stride], s_val[threadIdx.x], s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = s_val[threadIdx.x + stride];
        s_idx[threadIdx.x] = s_idx[threadIdx.x + stride];
        s_pos[threadIdx.x] = s_pos[threadIdx.x + stride];
      }
      __syncthreads();
    }
    if (threadIdx.x == 0) {
      out_ids[static_cast<std::size_t>(row) * k + pass] = s_idx[0];
      out_vals[static_cast<std::size_t>(row) * k + pass] = s_val[0];
      cv[s_pos[0]] = -INFINITY;
      ci[s_pos[0]] = 0x7fffffff;
    }
    __syncthreads();
  }
}

// Lattice row r (block position r + 1): [k candidate ids as f32][k*k scores],
// score[s + k * p] = succ[cand[s]] . (prev[pred_p] * gate) + unary[s], where
// the predecessors are the previous position's candidates (the anchor token
// for the first row, one predecessor replicated over p).
__global__ void Dflash2LatticeKernel(const std::int32_t* __restrict__ cand,
                                     const float* __restrict__ unary,
                                     const float* __restrict__ gate,
                                     const __half* __restrict__ sel_prev,
                                     const __half* __restrict__ sel_next,
                                     std::int32_t anchor, float* __restrict__ out,
                                     std::uint32_t top_k, std::uint32_t rank,
                                     float softcap) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t pair = threadIdx.x;  // s + top_k * p
  const std::uint32_t row_width = top_k + top_k * top_k;
  float* out_row = out + static_cast<std::size_t>(r) * row_width;
  if (pair < top_k)
    out_row[pair] = static_cast<float>(cand[static_cast<std::size_t>(r) * top_k + pair]);
  if (pair >= top_k * top_k)
    return;
  const std::uint32_t s = pair % top_k;
  const std::uint32_t p = pair / top_k;
  const std::int32_t succ_id = cand[static_cast<std::size_t>(r) * top_k + s];
  const std::int32_t pred_id =
      r == 0 ? anchor : cand[static_cast<std::size_t>(r - 1) * top_k + p];
  const __half* succ = sel_next + static_cast<std::size_t>(succ_id) * rank;
  const __half* pred = sel_prev + static_cast<std::size_t>(pred_id) * rank;
  const float* g = gate + static_cast<std::size_t>(r) * rank;
  float acc = 0.0F;
  for (std::uint32_t i = 0; i < rank; ++i)
    acc += __half2float(succ[i]) * (__half2float(pred[i]) * g[i]);
  acc += unary[static_cast<std::size_t>(r) * top_k + s];
  if (softcap > 0.0F)
    acc = softcap * tanhf(acc / softcap);
  out_row[top_k + pair] = acc;
}

}  // namespace

void Dflash2Conv(const float* x, const float* dyn, const float* base, float* out,
                 std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t kernel, std::uint32_t group_size,
                 std::uint32_t side, hipStream_t stream) {
  if (n_tokens == 0)
    return;
  const std::uint32_t bs = 256;
  hipLaunchKernelGGL(Dflash2ConvKernel, dim3((hidden + bs - 1) / bs, n_tokens),
                     dim3(bs), 0, stream, x, dyn, base, out, n_tokens, hidden,
                     kernel, group_size, side);
}

void Dflash2TopK(const float* logits, std::int32_t* out_ids, float* out_vals, std::int32_t* tmp_ids,
                 float* tmp_vals, std::uint32_t rows, std::uint32_t vocab, std::uint32_t k, hipStream_t stream) {
  if (rows == 0 || k == 0 || k > kTopKMax)
    return;
  const std::uint32_t splits = (vocab + kTopKSlice - 1) / kTopKSlice;
  if (splits == 0 || splits > kTopKMaxSplits)
    return;
  hipLaunchKernelGGL(Dflash2TopKSliceKernel, dim3(rows, splits), dim3(kTopKThreads), 0, stream, logits, tmp_ids,
                     tmp_vals, vocab, k, splits);
  hipLaunchKernelGGL(Dflash2TopKMergeKernel, dim3(rows), dim3(kTopKThreads), 0, stream, tmp_ids, tmp_vals, out_ids,
                     out_vals, k, splits);
}

void Dflash2Lattice(const std::int32_t* cand, const float* unary,
                    const float* gate, const void* sel_prev,
                    const void* sel_next, std::int32_t anchor, float* out,
                    std::uint32_t rows, std::uint32_t top_k, std::uint32_t rank,
                    float softcap, hipStream_t stream) {
  if (rows == 0 || top_k == 0 || top_k * top_k > 1024)
    return;
  hipLaunchKernelGGL(Dflash2LatticeKernel, dim3(rows),
                     dim3(top_k * top_k > top_k ? top_k * top_k : top_k), 0,
                     stream, cand, unary, gate,
                     static_cast<const __half*>(sel_prev),
                     static_cast<const __half*>(sel_next), anchor, out, top_k,
                     rank, softcap);
}

}  // namespace mbufo::models::glimmer::kernels
