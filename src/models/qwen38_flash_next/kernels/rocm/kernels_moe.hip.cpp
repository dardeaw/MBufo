#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <hipcub/block/block_radix_sort.hpp>

#include "src/core/compute/device_math.cuh"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels_common.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"

namespace mbufo::models::qwen38_flash_next::rocm {
namespace {

template<unsigned MaxExperts>
__global__ void RouterTopKKernel(const float* logits, std::uint32_t stride,
                                 std::int32_t* ids, float* weights,
                                 std::uint32_t n_experts, std::uint32_t k) {
  __shared__ float probs[1024];
  __shared__ float shared[32];
  __shared__ std::uint32_t chosen[32];
  __shared__ float chosen_p[32];
  const std::uint32_t t = blockIdx.x;
  const float* src = logits + static_cast<std::size_t>(t) * stride;
  float local_max = -INFINITY;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    local_max = fmaxf(local_max, src[e]);
  }
  const float max_logit = BlockMax(local_max, shared);
  float local_sum = 0.0f;
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] = __expf(src[e] - max_logit);
    local_sum += probs[e];
  }
  const float denom = BlockSum(local_sum, shared);
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    probs[e] /= denom;
  }
  __syncthreads();

  if (threadIdx.x >= 32)
    return;
  constexpr unsigned Items = MaxExperts / 32;
  float values[Items];
#pragma unroll
  for (unsigned j = 0; j < Items; ++j) {
    unsigned e = threadIdx.x + j * 32;
    values[j] = e < n_experts ? probs[e] : -1.0f;
  }
  for (unsigned slot = 0; slot < k; ++slot) {
    float best = -1.0f;
    unsigned index = 0xffffffffu;
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      unsigned e = threadIdx.x + j * 32;
      if (values[j] > best) {
        best = values[j];
        index = e;
      }
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      float other = XorLane(best, offset);
      unsigned oi = XorLane(index, offset);
      if (other > best || (other == best && oi < index)) {
        best = other;
        index = oi;
      }
    }
    if (threadIdx.x == 0) {
      chosen[slot] = index;
      chosen_p[slot] = best;
    }
#pragma unroll
    for (unsigned j = 0; j < Items; ++j) {
      if (threadIdx.x + j * 32 == index)
        values[j] = -1.0f;
    }
  }
  if (threadIdx.x == 0) {
    float sum = 0.0f;
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      sum += chosen_p[slot];
    }
    sum = fmaxf(sum, 6.103515625e-5f);
    for (std::uint32_t slot = 0; slot < k; ++slot) {
      ids[t * k + slot] = static_cast<std::int32_t>(chosen[slot]);
      weights[t * k + slot] = chosen_p[slot] / sum;
    }
  }
}

/// grid (tokens, dim chunks of kThreads). Up to kMaxSlots slots, every read
/// is issued before the first product (a slot loop waits out each load in
/// turn), and the sum still runs slot by slot from zero.
__global__ void MoeEpilogueKernel(const float* expert_out, const float* weights,
                                  const float* shared_out, const float* gate,
                                  std::uint32_t gate_stride, float* out,
                                  std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= dim) {
    return;
  }
  constexpr std::uint32_t kMaxSlots = 16;
  if (k <= kMaxSlots) {
    const float* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
    float w[kMaxSlots];
    float v[kMaxSlots];
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      w[s] = s < k ? weights[t * k + s] : 0.0f;
      v[s] = s < k ? rows[static_cast<std::size_t>(s) * dim] : 0.0f;
    }
    const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
    const float sh = shared_out[idx];
    const float g = gate[static_cast<std::size_t>(t) * gate_stride];
    float acc = Materialize(0.0f);
#pragma unroll
    for (std::uint32_t s = 0; s < kMaxSlots; ++s) {
      if (s < k) {
        acc = Materialize(acc + w[s] * v[s]);
      }
    }
    out[idx] = acc + SigmoidF(g) * sh;
    return;
  }
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < k; ++s) {
    acc += weights[t * k + s] *
           expert_out[(static_cast<std::size_t>(t) * k + s) * dim + i];
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  out[idx] = acc + SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]) *
                       shared_out[idx];
}

/// Four adjacent output lanes per thread: the same reduction over the top-k
/// slots with a quarter of the waves, so the per-wave issue overhead no
/// longer hides the streaming reads.
/// `ExpertT` is float, or __half when the routed down projection wrote its
/// rows as F16.
template<typename ExpertT>
__global__ void MoeEpilogueVec4Kernel(const ExpertT* expert_out,
                                      const float* weights,
                                      const float* shared_out,
                                      const float* gate,
                                      std::uint32_t gate_stride, float* out,
                                      std::uint32_t k, std::uint32_t dim) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  if (i >= dim) {
    return;
  }
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
  const ExpertT* rows = expert_out + static_cast<std::size_t>(t) * k * dim + i;
  for (std::uint32_t s = 0; s < k; ++s) {
    const float w = weights[t * k + s];
    const float4 v = Load4(rows + static_cast<std::size_t>(s) * dim);
    acc.x += w * v.x;
    acc.y += w * v.y;
    acc.z += w * v.z;
    acc.w += w * v.w;
  }
  const std::size_t idx = static_cast<std::size_t>(t) * dim + i;
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  const float4 sh = *reinterpret_cast<const float4*>(shared_out + idx);
  acc.x += g * sh.x;
  acc.y += g * sh.y;
  acc.z += g * sh.z;
  acc.w += g * sh.w;
  *reinterpret_cast<float4*>(out + idx) = acc;
}

/// dst[t] = row < 0 ? alt[t] : base[(row + t)]: the draft block's hidden
/// input, a kept trunk row or its own carried residual.
__global__ void MtpHiddenKernel(const float* base, const float* alt,
                                const std::int32_t* row, float* dst,
                                std::uint32_t width) {
  const std::uint32_t t = blockIdx.x;
  const float* src = *row < 0
                         ? alt + static_cast<std::size_t>(t) * width
                         : base + (static_cast<std::size_t>(*row) + t) * width;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) {
    dst[static_cast<std::size_t>(t) * width + i] = src[i];
  }
}

/// MtpHiddenKernel in 16-byte pieces over grid (tokens, chunks of kThreads).
__global__ void MtpHiddenVec4Kernel(const float4* base, const float4* alt,
                                    const std::int32_t* row, float4* dst,
                                    std::uint32_t width4) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= width4) {
    return;
  }
  const float4* src =
      *row < 0 ? alt + static_cast<std::size_t>(t) * width4
               : base + (static_cast<std::size_t>(*row) + t) * width4;
  dst[static_cast<std::size_t>(t) * width4 + i] = src[i];
}

__global__ void MtpAddEmbeddingKernel(const float* embedding, float* residual,
                                      std::uint32_t hidden,
                                      std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < streams * hidden; i += blockDim.x) {
    residual[static_cast<std::size_t>(t) * streams * hidden + i] +=
        embedding[static_cast<std::size_t>(t) * hidden + i % hidden];
  }
}

/// MtpAddEmbeddingKernel in 16-byte pieces over grid (tokens, chunks of
/// kThreads): the same one add per element. `hidden4` is hidden / 4.
__global__ void MtpAddEmbeddingVec4Kernel(const float4* embedding,
                                          float4* residual,
                                          std::uint32_t hidden4,
                                          std::uint32_t streams) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= streams * hidden4) {
    return;
  }
  const float4 a =
      embedding[static_cast<std::size_t>(t) * hidden4 + i % hidden4];
  float4& r = residual[static_cast<std::size_t>(t) * streams * hidden4 + i];
  float4 v = r;
  v.x += a.x;
  v.y += a.y;
  v.z += a.z;
  v.w += a.w;
  r = v;
}

__device__ __forceinline__ ArgmaxCandidate BetterCandidate(ArgmaxCandidate a,
                                                           ArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ ArgmaxCandidate ArgmaxBlock(ArgmaxCandidate best,
                                       ArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1) {
    best = BetterCandidate(
        best, {XorLane(best.value, offset), XorLane(best.index, offset)});
  }
  if (lane == 0) {
    shared[wave] = best;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w) {
      best = BetterCandidate(best, shared[w]);
    }
  }
  return best;
}

__global__ void ArgmaxPartialKernel(const float* logits,
                                    ArgmaxCandidate* partial,
                                    std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.y;
  const float* src = logits + static_cast<std::size_t>(t) * vocab;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (std::uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < vocab;
       i += kArgmaxParts * kThreads) {
    best = BetterCandidate(best, {src[i], static_cast<std::int32_t>(i)});
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    partial[t * kArgmaxParts + blockIdx.x] = best;
  }
}

__global__ void ArgmaxFinishKernel(const float* logits,
                                   const ArgmaxCandidate* partial,
                                   std::int32_t* out, std::uint32_t vocab) {
  __shared__ ArgmaxCandidate shared[kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  ArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts) {
    best = partial[t * kArgmaxParts + threadIdx.x];
  }
  best = ArgmaxBlock(best, shared);
  if (threadIdx.x == 0) {
    // std::max_element keeps element zero when it is NaN; later NaNs
    // never replace a finite candidate.
    out[t] =
        isnan(logits[static_cast<std::size_t>(t) * vocab]) ? 0 : best.index;
  }
}

__device__ __forceinline__ PenaltyArgmaxCandidate
BetterPenaltyCandidate(PenaltyArgmaxCandidate a, PenaltyArgmaxCandidate b) {
  return b.value > a.value || (b.value == a.value && b.index < a.index) ? b : a;
}

__device__ PenaltyArgmaxCandidate PenaltyArgmaxBlock(
    PenaltyArgmaxCandidate best, PenaltyArgmaxCandidate* shared) {
  const unsigned lane = threadIdx.x & 31u;
  const unsigned wave = threadIdx.x >> 5u;
  for (int offset = 16; offset > 0; offset >>= 1)
    best = BetterPenaltyCandidate(
        best, {__shfl_xor(best.value, offset), __shfl_xor(best.index, offset)});
  if (lane == 0)
    shared[wave] = best;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (unsigned w = 1; w < kThreads / 32; ++w)
      best = BetterPenaltyCandidate(best, shared[w]);
  }
  return best;
}

__global__ void PenaltyArgmaxPartialKernel(const float* logits,
                                           GreedyPenaltyRows penalties,
                                           float repeat, float frequency,
                                           float presence,
                                           PenaltyArgmaxCandidate* partial,
                                           std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const unsigned row = blockIdx.y;
  const auto* src = logits + std::size_t(row) * vocab;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  for (unsigned token = blockIdx.x * kThreads + threadIdx.x; token < vocab;
       token += kArgmaxParts * kThreads) {
    if (!isfinite(src[token]))
      continue;
    auto begin = penalties.offsets[row];
    auto end = penalties.offsets[row + 1];
    while (begin < end) {
      const auto mid = begin + (end - begin) / 2;
      if (penalties.penalties[mid].token < token)
        begin = mid + 1;
      else
        end = mid;
    }
    double value = src[token];
    if (begin < penalties.offsets[row + 1] &&
        penalties.penalties[begin].token == token) {
      const auto penalty = penalties.penalties[begin];
      // Preserve the CPU's FP64 operations. In particular, do not narrow
      // the adjusted logit before comparing close candidates.
      if (penalty.repeated && repeat != 1.0F)
        value = value <= 0 ? __dmul_rn(value, double(repeat))
                           : __ddiv_rn(value, double(repeat));
      value = __dadd_rn(value, -__dmul_rn(double(frequency),
                                          double(penalty.generated_count)));
      if (penalty.generated_count != 0)
        value = __dadd_rn(value, -double(presence));
    }
    best =
        BetterPenaltyCandidate(best, {value, static_cast<std::int32_t>(token)});
  }
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    partial[row * kArgmaxParts + blockIdx.x] = best;
}

__global__ void PenaltyArgmaxFinishKernel(const float* logits,
                                          const PenaltyArgmaxCandidate* partial,
                                          ArgmaxCandidate* out,
                                          std::uint32_t vocab) {
  __shared__ PenaltyArgmaxCandidate shared[kThreads / 32];
  const auto row = blockIdx.x;
  PenaltyArgmaxCandidate best{-INFINITY, INT32_MAX};
  if (threadIdx.x < kArgmaxParts)
    best = partial[row * kArgmaxParts + threadIdx.x];
  best = PenaltyArgmaxBlock(best, shared);
  if (threadIdx.x == 0)
    out[row] =
        best.index < vocab
            ? ArgmaxCandidate{logits[std::size_t(row) * vocab + best.index],
                              best.index}
            : ArgmaxCandidate{NAN, -1};
}

constexpr unsigned kMtpCandidateTile = 1024;

__global__ void GatherArgmaxCandidatesKernel(const float* logits,
                                             const std::uint32_t* ids,
                                             ArgmaxCandidate* out,
                                             std::uint32_t rows,
                                             std::uint32_t vocab) {
  const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row < rows) {
    const auto id = ids[row];
    out[row] = id < vocab
                   ? ArgmaxCandidate{logits[std::size_t(row) * vocab + id],
                                     static_cast<std::int32_t>(id)}
                   : ArgmaxCandidate{NAN, -1};
  }
}

// A token excluded from its tile's top Keep cannot enter the global top Keep.
// Reduce tiles repeatedly, retaining the original order of equal scores.
// Only token IDs need to survive between passes; the original logit buffer
// supplies scores and preserves the sign of zero in the final output.
template<unsigned Keep>
__global__ void MtpCandidateTileKernel(const float* logits,
                                       const std::uint32_t* input,
                                       std::uint32_t* output, float* scores,
                                       std::uint32_t size,
                                       std::uint32_t vocab) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const std::size_t i =
        std::size_t(blockIdx.x) * kMtpCandidateTile + threadIdx.x * 4 + j;
    const auto id = i < size ? (input != nullptr ? input[i] : i) : UINT32_MAX;
    ids[j] = static_cast<std::uint32_t>(id);
    const float value = id < vocab ? logits[id] : -INFINITY;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const unsigned rank = threadIdx.x * 4 + j;
    if (rank < min(Keep, size)) {
      output[blockIdx.x * Keep + rank] = ids[j];
      if (scores != nullptr) {
        const float value = ids[j] < vocab ? logits[ids[j]] : -INFINITY;
        scores[rank] = isfinite(value) ? value : -INFINITY;
      }
    }
  }
}

__global__ void CopyKernel(const float* src, float* dst, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    dst[i] = src[i];
  }
}

template<bool First>
__global__ void VerificationCandidateTileKernel(
    const float* logits, GreedyPenaltyRows penalties,
    const std::uint32_t* input, std::uint32_t* output, std::uint32_t size,
    std::uint32_t vocab, std::uint32_t stride) {
  using Sort = hipcub::BlockRadixSort<float, kThreads, 4, std::uint32_t>;
  __shared__ Sort::TempStorage scratch;
  __shared__ unsigned excluded[kMtpCandidateTile / 32];
  __shared__ unsigned first_penalty;
  const unsigned row = blockIdx.y;
  const auto begin = blockIdx.x * kMtpCandidateTile;
  if constexpr (First) {
    if (threadIdx.x < kMtpCandidateTile / 32)
      excluded[threadIdx.x] = 0;
    if (threadIdx.x == 0) {
      auto lo = penalties.offsets[row];
      auto hi = penalties.offsets[row + 1];
      while (lo < hi) {
        const auto mid = lo + (hi - lo) / 2;
        if (penalties.penalties[mid].token < begin)
          lo = mid + 1;
        else
          hi = mid;
      }
      first_penalty = lo;
    }
    __syncthreads();
    for (auto i = first_penalty + threadIdx.x; i < penalties.offsets[row + 1];
         i += blockDim.x) {
      const auto token = penalties.penalties[i].token;
      if (token >= begin + kMtpCandidateTile)
        break;
      const auto offset = token - begin;
      atomicOr(&excluded[offset / 32], 1U << (offset % 32));
    }
    __syncthreads();
  }
  float keys[4];
  std::uint32_t ids[4];
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto offset = threadIdx.x * 4 + j;
    const auto i = begin + offset;
    auto id = i < size ? (First ? i : input[std::size_t(row) * stride + i])
                       : UINT32_MAX;
    if constexpr (First) {
      if ((excluded[offset / 32] >> (offset % 32)) & 1U)
        id = UINT32_MAX;
    }
    const float value =
        id < vocab ? logits[std::size_t(row) * vocab + id] : -INFINITY;
    // Drop the ID too: a subsequent pass must never resurrect an excluded
    // or nonfinite entry by reading its original logit.
    ids[j] = isfinite(value) ? id : UINT32_MAX;
    keys[j] = isfinite(value) ? (value == 0.0F ? 0.0F : value) : -INFINITY;
  }
  Sort(scratch).SortDescending(keys, ids);
#pragma unroll
  for (unsigned j = 0; j < 4; ++j) {
    const auto rank = threadIdx.x * 4 + j;
    if (rank < kMtpCandidates)
      output[std::size_t(row) * stride + blockIdx.x * kMtpCandidates + rank] =
          ids[j];
  }
}

__global__ void GatherVerificationCandidatesKernel(
    const float* logits, GreedyPenaltyRows penalties, const std::uint32_t* ids,
    sampling::LogitCandidate* out, std::uint32_t vocab, std::uint32_t stride) {
  const auto row = blockIdx.x;
  const auto count =
      kMtpCandidates + penalties.offsets[row + 1] - penalties.offsets[row];
  auto* destination = out + row * kMtpCandidates + penalties.offsets[row];
  for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
    const auto id =
        i < kMtpCandidates
            ? ids[std::size_t(row) * stride + i]
            : penalties.penalties[penalties.offsets[row] + i - kMtpCandidates]
                  .token;
    destination[i] =
        id < vocab
            ? sampling::LogitCandidate{id,
                                       logits[std::size_t(row) * vocab + id]}
            : sampling::LogitCandidate{UINT32_MAX, -INFINITY};
  }
}

// A barrier for kernels whose waves exchange data through LDS only.
// __syncthreads also waits for every outstanding global load and drops the
// L0 cache, which serializes register prefetches behind the barrier. The
// global inputs are read-only here, so completing LDS traffic is enough.
__device__ __forceinline__ __attribute__((convergent)) void SyncLds() {
  asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
  __builtin_amdgcn_s_barrier();
  asm volatile("" ::: "memory");
}

// Masked prefill attention on the WMMA matrix cores, ported from the Qwen
// 27B route (src/models/qwen/hip/kernels/attention_wmma.hip) to this
// model's 24 x 256 query heads over two KV heads. Wave32 fragment layout: A
// holds row L%16 and 16 contiguous k, B holds column L%16 and 16 contiguous
// k, and C element i is row 2i + L/16, column L%16. Every block owns 32
// queries x 2 heads = 64 rows against one 16-key tile at a time; eight waves
// split as four S tiles x two halves of the head dimension, and the next
// tile's K/V is prefetched into registers behind the current tile's S,
// softmax and PV phases. V reaches LDS transposed with one key per lane so
// the writes stay conflict-free. The optional block mask follows the model's
// sparse selection: keys at or past the query's incomplete tail block are
// always visible, earlier blocks only when their bit is set.

/// Two row layouts share the kernel. The dense window packs 16 queries x 2
/// heads (a row block is 16 queries of one head, grid.y over head pairs).
/// The sparse window packs four queries x twelve heads into three row
/// blocks without padding, with adjacent blocks covering both KV heads: the key
/// tiles are gathered from the union of the block's query selections and
/// four selections overlap far less than 32 (measured at 16k depth: 846
/// versus 2,478 selected blocks against 512 per query).
using int32x4_t = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using int32x8_t = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int32x8_t WmmaI8(int32x4_t a, int32x4_t b,
                                            int32x8_t c) {
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
}

/// Eight signed 8-bit codes times an F16 block scale, as F16. Each code is
/// placed in the low byte of the F16 1024 (0x6400 | (code ^ 0x80) is exactly
/// 1152 + code), the bias subtracted exactly and the scale applied with one
/// packed F16 multiply. The exact product of two F16 values fits in F32, so
/// the single F16 rounding equals DequantizeKvRows' __float2half(code * scale).
__device__ __forceinline__ uint4 BlkQ8x8ToHalf(std::uint64_t codes,
                                               __half scale) {
  const std::uint32_t lo = static_cast<std::uint32_t>(codes) ^ 0x80808080U;
  const std::uint32_t hi =
      static_cast<std::uint32_t>(codes >> 32) ^ 0x80808080U;
  const __half2 bias =
      __halves2half2(__ushort_as_half(0x6480), __ushort_as_half(0x6480));
  const __half2 sc2 = __halves2half2(scale, scale);
  const auto pair = [&](std::uint32_t word, std::uint32_t sel) {
    const std::uint32_t bits = __builtin_amdgcn_perm(0x64646464U, word, sel);
    __half2 h;
    __builtin_memcpy(&h, &bits, sizeof(bits));
    h = __hmul2(__hsub2(h, bias), sc2);
    std::uint32_t out;
    __builtin_memcpy(&out, &h, sizeof(out));
    return out;
  };
  return make_uint4(pair(lo, 0x04010400U), pair(lo, 0x04030402U),
                    pair(hi, 0x04010400U), pair(hi, 0x04030402U));
}

/// Eight signed 4-bit codes (element i in nibble i of `packed`) times an F16
/// block scale, as F16; the same exact-bias construction with 1032.
__device__ __forceinline__ uint4 BlkQ4x8ToHalf(std::uint32_t packed,
                                               __half scale) {
  const std::uint32_t x = packed ^ 0x88888888U;
  const __half2 bias =
      __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));
  const __half2 sc2 = __halves2half2(scale, scale);
  const auto pair = [&](std::uint32_t shift) {
    const std::uint32_t bits = 0x64006400U | ((x >> shift) & 0xFU) |
                               (((x >> (shift + 4)) & 0xFU) << 16);
    __half2 h;
    __builtin_memcpy(&h, &bits, sizeof(bits));
    h = __hmul2(__hsub2(h, bias), sc2);
    std::uint32_t out;
    __builtin_memcpy(&out, &h, sizeof(out));
    return out;
  };
  return make_uint4(pair(0), pair(8), pair(16), pair(24));
}

/// `kBlkF16` reads the blocked (int8 or packed 4-bit) K/V caches in place and
/// dequantizes both to F16 in registers, then runs the unchanged F16 score,
/// softmax and PV sequence. The values equal DequantizeKvRows' staging output
/// (float(code) * scale narrowed to F16), without the context-sized F16 copy.
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kPackHeads,
         bool kI8Mma, bool kBlkF16 = false, std::uint32_t kGqa = kWmmaGqa>
__launch_bounds__(256, 2) __global__ void WmmaCausalAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const std::uint32_t* __restrict__ mask, std::uint32_t mask_words,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t first_query_group = 0, std::uint32_t k_block_bytes = 0,
    std::uint32_t v_block_bytes = 0) {
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(
      !kPackHeads || (kQueryRows * kGqa <= 48 && (kQueryRows * kGqa) % 16 == 0),
      "packed queries fill whole 16-row tiles");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kSTiles == kRowBlocks * kKeyBlocks && 2 * kSTiles <= 8,
                "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t linear = blockIdx.y * gridDim.x + blockIdx.x;
  const std::uint32_t query_group =
      first_query_group + (kPackHeads ? linear / kWmmaKvHeads : blockIdx.x);
  const std::uint32_t query_start = query_group * kQueryRows;
  const std::uint32_t kv_head =
      kPackHeads ? linear % kWmmaKvHeads : blockIdx.y / (kGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      kPackHeads ? kv_head * kGqa
                 : (kv_head * kGqa) +
                       ((blockIdx.y % (kGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Row (row block rb, row r) -> (local query, query head, live).
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? query_start + (rb * 16 + r) / kGqa
                      : query_start + ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return kPackHeads ? first_query_head + (rb * 16 + r) % kGqa
                      : first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_query(rb, r) < n_tokens &&
           (!kPackHeads || rb * 16 + r < kQueryRows * kGqa);
  };

  // K and V^T have their own buffers so the next tile's S overlaps this
  // tile's PV (see the key sweep below).
  __shared__ __half k_lds[kKeys * kWmmaKStride];
  // Per-(key,block) rotated flags written by load_k, read by the inverse
  // transform below (avoids a global scale load per block on its path).
  // (rotated-block inverse transform is fused into load_k below)
  __shared__ __attribute__((aligned(16))) __half v_lds[kHeadDim * kVtStride];
  // int8 path staging (only touched when kI8Mma; f16 buffers stay).
  __shared__ std::uint8_t k_i8[2 * kKeys * 272];
  __shared__ float k_scl[2 * kKeys * 8];
  __shared__ float q0_scl[kRows * 16];
  __shared__ float q1_scl[kRows * 8];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  // Dense score rows are padded to 20 floats: the WMMA scatter stays nearly
  // conflict-free and each softmax lane reads its four scores as a float4.
  // The sparse window keeps 17-float rows and scalar reads (faster there).
  constexpr bool kVectorSoftmax = !kPackHeads;
  constexpr std::uint32_t kScoreStride = kVectorSoftmax ? 20 : 17;
  static_assert(kKeys / kSoftmaxLanes == 4, "one float4 of scores per lane");
  __shared__
      __attribute__((aligned(16))) float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __attribute__((aligned(16))) __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  // Rescale factors grouped as [row block][row parity][row / 2]: a lane of
  // the PV phase needs the eight rows of its parity, read as two float4.
  __shared__ __attribute__((aligned(16))) float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kI8Mma ? 1 : kKStepsPerWave];
  // int8 Q codes: 8 blocks x 8 int32 (32 codes each, 4 per int32).
  int q0w[kI8Mma ? 32 : 1];
  int q1w[kI8Mma ? 32 : 1];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q +
        (static_cast<std::size_t>(live ? local_query : 0) *
         (kGqa * kWmmaKvHeads * kHeadDim)) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
    if constexpr (kI8Mma) {
      (void)q_frag;
      // Two-level Q: Q0 captures range (incl. outliers), R1 the
      // remainder. Per-wave-half blocks (bb); pure scales published (the
      // attention scale folds once at rescale). All loop bounds are
      // compile-time; scalars only, no extra register arrays.
      const std::uint32_t my_row = (s_rb * 16) + sub;
#pragma unroll
      for (std::uint32_t bb = 0; bb < 4; ++bb) {
        const std::uint32_t b = (s_kh * 4) + bb;
        float m0[2] = {0.0F, 0.0F};
#pragma unroll
        for (std::uint32_t h = 0; h < 2; ++h) {
#pragma unroll
          for (std::uint32_t v = 0; v < 4; ++v) {
            const auto* fp = reinterpret_cast<const float4*>(
                q_row + (b * 32) + ((h * 16) + (v * 4)));
            const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            m0[h] = fmaxf(m0[h], fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)),
                                       fmaxf(fabsf(f.z), fabsf(f.w))));
          }
        }
        const float d0[2] = {live ? (m0[0] / 127.0F) : 0.0F,
                             live ? (m0[1] / 127.0F) : 0.0F};
        const float id0[2] = {(live && m0[0] > 0.0F) ? (127.0F / m0[0]) : 0.0F,
                              (live && m0[1] > 0.0F) ? (127.0F / m0[1]) : 0.0F};
        q0_scl[(my_row * 16) + (b * 2)] = d0[0];
        q0_scl[(my_row * 16) + (b * 2) + 1] = d0[1];
#pragma unroll
        for (std::uint32_t v = 0; v < 8; ++v) {
          const float idh = id0[v / 4];
          const auto* fp =
              reinterpret_cast<const float4*>(q_row + (b * 32) + (v * 4));
          const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          const std::uint32_t c0 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.x * idh)));
          const std::uint32_t c1 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.y * idh)));
          const std::uint32_t c2 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.z * idh)));
          const std::uint32_t c3 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.w * idh)));
          q0w[(bb * 8) + v] =
              static_cast<int>(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
        }
        float m1 = 0.0F;
#pragma unroll
        for (std::uint32_t v = 0; v < 8; ++v) {
          const auto* fp =
              reinterpret_cast<const float4*>(q_row + (b * 32) + (v * 4));
          const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          const int w = q0w[(bb * 8) + v];
          const float dh = q0_scl[(my_row * 16) + (b * 2) + (v / 4)];
          const float e0 =
              f.x - static_cast<float>(static_cast<std::int8_t>(w & 0xFF)) * dh;
          const float e1 =
              f.y -
              static_cast<float>(static_cast<std::int8_t>((w >> 8) & 0xFF)) *
                  dh;
          const float e2 =
              f.z -
              static_cast<float>(static_cast<std::int8_t>((w >> 16) & 0xFF)) *
                  dh;
          const float e3 =
              f.w -
              static_cast<float>(static_cast<std::int8_t>((w >> 24) & 0xFF)) *
                  dh;
          m1 = fmaxf(m1, fmaxf(fmaxf(fabsf(e0), fabsf(e1)),
                               fmaxf(fabsf(e2), fabsf(e3))));
        }
        const float d1 = live ? (m1 / 127.0F) : 0.0F;
        const float id1 = (live && m1 > 0.0F) ? (127.0F / m1) : 0.0F;
        q1_scl[(my_row * 8) + b] = d1;
#pragma unroll
        for (std::uint32_t v = 0; v < 8; ++v) {
          const auto* fp =
              reinterpret_cast<const float4*>(q_row + (b * 32) + (v * 4));
          const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          const int w = q0w[(bb * 8) + v];
          const float dh = q0_scl[(my_row * 16) + (b * 2) + (v / 4)];
          const float e0 =
              f.x - static_cast<float>(static_cast<std::int8_t>(w & 0xFF)) * dh;
          const float e1 =
              f.y -
              static_cast<float>(static_cast<std::int8_t>((w >> 8) & 0xFF)) *
                  dh;
          const float e2 =
              f.z -
              static_cast<float>(static_cast<std::int8_t>((w >> 16) & 0xFF)) *
                  dh;
          const float e3 =
              f.w -
              static_cast<float>(static_cast<std::int8_t>((w >> 24) & 0xFF)) *
                  dh;
          const std::uint32_t c0 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e0 * id1)));
          const std::uint32_t c1 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e1 * id1)));
          const std::uint32_t c2 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e2 * id1)));
          const std::uint32_t c3 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e3 * id1)));
          q1w[(bb * 8) + v] =
              static_cast<int>(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
        }
      }
    } else {
      (void)q0w;
      (void)q1w;
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
        for (std::uint32_t v = 0; v < 4; ++v) {
          const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          q_frag[ks][(v * 4) + 0] =
              static_cast<_Float16>(f.x * attention_scale);
          q_frag[ks][(v * 4) + 1] =
              static_cast<_Float16>(f.y * attention_scale);
          q_frag[ks][(v * 4) + 2] =
              static_cast<_Float16>(f.z * attention_scale);
          q_frag[ks][(v * 4) + 3] =
              static_cast<_Float16>(f.w * attention_scale);
        }
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = start_pos + n_tokens;
  const std::uint32_t max_visible =
      min(context_end, start_pos + query_start + kQueryRows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((start_pos + query_start + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Four 512-block selections plus their incomplete tail. The same LDS
  // stores a mask for arbitrary wider selections used by operator callers.
  constexpr unsigned kListCapacity = 4 * 512 + 4;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  constexpr unsigned kMemberShift = 28;
  static_assert(kMaskRows <= 32 - kMemberShift, "membership bits fit");
  __shared__ unsigned union_words[kListCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  if (sparse) {
    // Consecutive word ranges per thread make the prefix scan preserve
    // increasing block order, including ties and the always-visible tail.
    const unsigned live_rows = min(kQueryRows, n_tokens - query_start);
    const unsigned word_count = (n_blocks + 31) / 32;
    const unsigned words_per_thread = (word_count + 255) / 256;
    unsigned local_words[8];
    unsigned row_words[8][kMaskRows];
    unsigned count = 0;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned w = tid * words_per_thread + j;
      unsigned bits = 0;
#pragma unroll
      for (unsigned r = 0; r < kMaskRows; ++r)
        row_words[j][r] = 0;
      if (j < words_per_thread && w < word_count) {
#pragma unroll
        for (unsigned r = 0; r < kMaskRows; ++r) {
          if (r < live_rows) {
            row_words[j][r] = mask[size_t(query_start + r) * mask_words + w];
            bits |= row_words[j][r];
          }
        }
        if (w * 32 >= tail_block)
          bits = ~0u;
        else if ((w + 1) * 32 > tail_block)
          bits |= ~0u << (tail_block % 32);
        if ((w + 1) * 32 > n_blocks)
          bits &= (1u << (n_blocks % 32)) - 1u;
      }
      local_words[j] = bits;
      count += __popc(bits);
    }
    unsigned scan = count;
#pragma unroll
    for (unsigned offset = 1; offset < 32; offset *= 2) {
      unsigned before = __shfl_up(scan, offset, 32);
      if (lane >= offset)
        scan += before;
    }
    if (lane == 31)
      wave_counts[wave] = scan;
    __syncthreads();
    unsigned prefix = scan - count;
#pragma unroll
    for (unsigned w = 0; w < 8; ++w) {
      if (w < wave)
        prefix += wave_counts[w];
      selected += wave_counts[w];
    }
    compact = selected <= kListCapacity;
#pragma unroll
    for (unsigned j = 0; j < 8; ++j) {
      const unsigned word = tid * words_per_thread + j;
      unsigned bits = local_words[j];
      if (compact) {
        while (bits) {
          unsigned bit = __builtin_ctz(bits);
          unsigned members = 0;
#pragma unroll
          for (unsigned r = 0; r < kMaskRows; ++r)
            members |= ((row_words[j][r] >> bit) & 1u) << r;
          union_words[prefix++] = (word * 32 + bit) | (members << kMemberShift);
          bits &= bits - 1;
        }
      } else if (j < words_per_thread && word < word_count) {
        union_words[word] = bits;
      }
    }
    __syncthreads();
  }
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_words[b / 32] >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if constexpr (!sparse) {
      // The dense window's tiles are four consecutive blocks.
      tile.count = min(kBlocksPerTile, n_blocks - min(b, n_blocks));
      tile.members = 0;
#pragma unroll
      for (std::uint32_t i = 0; i < kBlocksPerTile; ++i)
        tile.block[i] = b + i < n_blocks ? b + i : n_blocks;
      return b + tile.count;
    }
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
        tile.block[i] =
            b + i < selected ? entry & ((1u << kMemberShift) - 1u) : n_blocks;
        tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    if constexpr (!sparse) {
      const std::uint32_t blk = tile.block[0] + (r / ratio);
      return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
    }
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base =
      v_cache + (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = k_cache + (static_cast<std::size_t>(kv_head) * kHeadDim);

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    if constexpr (kI8Mma || kBlkF16) {
      if (v_block_bytes == 18 || v_block_bytes == 34) {
        const std::uint32_t key_position = tile_key(tile, v_key);
        const bool live = key_position < context_end;
        const std::size_t head_bytes =
            (static_cast<std::size_t>(kHeadDim) / 32) * v_block_bytes;
        const std::size_t row_bytes = head_bytes * kWmmaKvHeads;
        const std::uint8_t* vrow =
            reinterpret_cast<const std::uint8_t*>(v_cache) +
            (static_cast<std::size_t>(live ? key_position : 0) * row_bytes) +
            (static_cast<std::size_t>(kv_head) * head_bytes);
#pragma unroll
        for (std::uint32_t j = 0; j < kVRegs; ++j) {
          uint4 reg = make_uint4(0u, 0u, 0u, 0u);
          if constexpr (kBlkF16) {
            if (live) {
              const std::uint32_t dim = v_slice + (j * 8);
              const std::uint8_t* vent = vrow + ((dim / 32) * v_block_bytes);
              if (v_block_bytes == 34) {
                std::uint64_t codes = 0;
                __builtin_memcpy(&codes, vent + (dim % 32), sizeof(codes));
                reg = BlkQ8x8ToHalf(
                    codes, *reinterpret_cast<const __half*>(vent + 32));
              } else {
                std::uint32_t packed = 0;
                __builtin_memcpy(&packed, vent + ((dim % 32) / 2),
                                 sizeof(std::uint32_t));
                reg = BlkQ4x8ToHalf(
                    packed, *reinterpret_cast<const __half*>(vent + 16));
              }
            }
            dst[j] = reg;
            continue;
          }
          if (live) {
            const std::uint32_t dim = v_slice + (j * 8);
            const std::uint8_t* vent = vrow + ((dim / 32) * v_block_bytes);
            auto* hp = reinterpret_cast<__half*>(&reg);
            if (v_block_bytes == 34) {
              const float sc =
                  __half2float(*reinterpret_cast<const __half*>(vent + 32));
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const int q = static_cast<int>(
                    static_cast<std::int8_t>(vent[(dim % 32) + i]));
                hp[i] = __float2half(static_cast<float>(q) * sc);
              }
            } else {
              const float sc =
                  __half2float(*reinterpret_cast<const __half*>(vent + 16));
              std::uint32_t packed = 0;
              __builtin_memcpy(&packed, vent + ((dim % 32) / 2),
                               sizeof(std::uint32_t));
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const int q = static_cast<int>((packed >> (4 * i)) & 0xFu);
                const int val = q - (q & 8 ? 16 : 0);
                hp[i] = __float2half(static_cast<float>(val) * sc);
              }
            }
          }
          dst[j] = reg;
        }
        return;
      }
    }
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    const auto* src =
        v_base +
        (static_cast<std::size_t>(live ? key_position : 0) * kWmmaKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst, int kbank) {
    if constexpr (kI8Mma) {
      (void)dst;
      (void)kbank;
      // One thread per (key, 16-dim slice): 256 threads cover 16 keys x
      // 16 slices. Data lands directly in the int8 LDS (no staging), so
      // this doubles as the stage step; the f16 stage_k is skipped below.
      const std::uint32_t key = tid % kKeys;
      const std::uint32_t slice = (tid / kKeys) * 16;
      const std::uint32_t key_position = tile_key(tile, key);
      const bool live = key_position < context_end;
      const std::size_t head_bytes =
          (static_cast<std::size_t>(kHeadDim) / 32) * k_block_bytes;
      const std::size_t row_bytes = head_bytes * kWmmaKvHeads;
      const std::uint8_t* k_blk_base =
          reinterpret_cast<const std::uint8_t*>(k_cache);
      const std::uint8_t* krow =
          k_blk_base +
          (static_cast<std::size_t>(live ? key_position : 0) * row_bytes) +
          (static_cast<std::size_t>(kv_head) * head_bytes) +
          ((slice / 32) * k_block_bytes);
      std::uint8_t* out = &k_i8[(kbank * kKeys * 272) + (key * 272) + slice];
      float sc = 0.0F;
      if (live) {
        if (k_block_bytes == 34) {
          sc = __half2float(*reinterpret_cast<const __half*>(
              krow + 32));  // prod: codes-first
          __builtin_memcpy(out, krow + (slice % 32), 16);
        } else {
          // 18-byte 4-bit block: 16 nibble bytes + f16 scale at byte 16.
          // Nibble code semantics match the f16 unpack path below
          // (q - (q & 8 ? 16 : 0)); only the narrowing is skipped.
          sc = __half2float(*reinterpret_cast<const __half*>(krow + 16));
          const std::uint8_t* nib = krow + ((slice % 32) / 2);
#pragma unroll
          for (std::uint32_t i = 0; i < 16; ++i) {
            const std::uint8_t byte = nib[i / 2];
            const int q = (i % 2 == 0) ? (byte & 0xFu) : (byte >> 4);
            out[i] = static_cast<std::uint8_t>(q - (q & 8 ? 16 : 0));
          }
        }
      } else {
        const std::uint8_t z[16] = {};
        __builtin_memcpy(out, z, 16);
      }
      if ((slice % 32) == 0) {
        k_scl[(kbank * kKeys * 8) + (key * 8) + (slice / 32)] = sc;
      }
      return;
    }
    if constexpr (kBlkF16) {
      (void)kbank;
      // Same thread-to-element map as the F16 load below: eight dims of one
      // key per register, decoded from their 32-element block in place.
      const std::size_t head_bytes =
          (static_cast<std::size_t>(kHeadDim) / 32) * k_block_bytes;
      const std::size_t row_bytes = head_bytes * kWmmaKvHeads;
      const std::uint8_t* k_blk_base =
          reinterpret_cast<const std::uint8_t*>(k_cache) +
          (static_cast<std::size_t>(kv_head) * head_bytes);
#pragma unroll
      for (std::uint32_t n = 0; n < kKRegs; ++n) {
        const std::uint32_t idx = tid + (n * 256);
        const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
        const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
        const bool live = key_position < context_end;
        uint4 reg = make_uint4(0u, 0u, 0u, 0u);
        bool blk_rot = false;
        if (live) {
          const std::uint8_t* kent =
              k_blk_base +
              (static_cast<std::size_t>(key_position) * row_bytes) +
              ((d8 / 32) * k_block_bytes);
          if (k_block_bytes == 34) {
            const __half sc = *reinterpret_cast<const __half*>(kent + 32);
            blk_rot = (__half_as_ushort(sc) & 0x8000u) != 0u;
            std::uint64_t codes = 0;
            __builtin_memcpy(&codes, kent + (d8 % 32), sizeof(codes));
            reg = BlkQ8x8ToHalf(
                codes, __ushort_as_half(__half_as_ushort(sc) & 0x7FFFu));
          } else {
            const __half sc = *reinterpret_cast<const __half*>(kent + 16);
            blk_rot = (__half_as_ushort(sc) & 0x8000u) != 0u;
            std::uint32_t packed = 0;
            __builtin_memcpy(&packed, kent + ((d8 % 32) / 2),
                             sizeof(std::uint32_t));
            reg = BlkQ4x8ToHalf(
                packed, __ushort_as_half(__half_as_ushort(sc) & 0x7FFFu));
          }
        }
        if (__ballot_sync(0xFFFFFFFFFFFFFFFFull, blk_rot) != 0ull) {
          // Fused inverse rotation for flagged blocks: this thread holds
          // dims [d8, d8+8) of one block; len 1/2/4 stages are register
          // local, len 8/16 exchange with the block's other chunk threads
          // (lanes ^1 / ^2, which share this block's flag). Non-flagged
          // lanes compute along (ballot-uniform) and restore their input.
          float vals[8];
          float orig[8];
          auto* hp = reinterpret_cast<__half*>(&reg);
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            orig[r] = __half2float(hp[r]);
            vals[r] = orig[r];
          }
#pragma unroll
          for (std::uint32_t len = 1; len < 8; len <<= 1) {
#pragma unroll
            for (std::uint32_t i = 0; i < 8; i += 2 * len) {
#pragma unroll
              for (std::uint32_t j = 0; j < len; ++j) {
                const float u = vals[i + j];
                const float w = vals[i + j + len];
                vals[i + j] = u + w;
                vals[i + j + len] = u - w;
              }
            }
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const float other =
                __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, vals[r], 1);
            vals[r] = (lane & 1u) == 0 ? vals[r] + other : other - vals[r];
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const float other =
                __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, vals[r], 2);
            vals[r] = (lane & 2u) == 0 ? vals[r] + other : other - vals[r];
          }
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            if (!blk_rot) {
              vals[r] = orig[r];
            } else {
              const std::uint32_t pos =
                  ((lane & 3u) * 8u) + static_cast<std::uint32_t>(r);
              const float sign =
                  ((0xA5A5F0F3u >> (pos & 31u)) & 1u) != 0u ? -1.0f : 1.0f;
              vals[r] *= (1.0f / 32.0f) * sign;
            }
            hp[r] = __float2half(vals[r]);
          }
        }
        dst[n] = reg;
      }
      return;
    }
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      dst[n] =
          live ? *reinterpret_cast<const uint4*>(
                     k_base +
                     (static_cast<std::size_t>(key_position) * kWmmaKvWidth) +
                     d8)
               : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  const auto stage_k = [&](const uint4* regs) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[(key_row * kWmmaKStride) + d8]) =
          regs[n];
    }
  };
  const auto stage_v = [&](const uint4* regs) {
    // Neighbouring lanes hold neighbouring keys of the same dims. Swapping
    // one half with the partner lets each lane store a key pair of one dim
    // as a word: the even lane the even dim, the odd lane the odd dim.
    const bool odd = (v_key & 1u) != 0u;
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const std::uint32_t words[4] = {regs[j].x, regs[j].y, regs[j].z,
                                      regs[j].w};
#pragma unroll
      for (std::uint32_t w = 0; w < 4; ++w) {
        const std::uint32_t own = words[w];
        const auto partner =
            static_cast<std::uint32_t>(__builtin_amdgcn_mov_dpp(
                static_cast<int>(own), 0xB1, 0xF, 0xF, false));
        const std::uint32_t pair =
            odd ? __builtin_amdgcn_perm(partner, own, 0x03020706U)
                : __builtin_amdgcn_perm(partner, own, 0x05040100U);
        const std::uint32_t dim = v_slice + (j * 8) + (2 * w) + (odd ? 1 : 0);
        *reinterpret_cast<std::uint32_t*>(
            &v_lds[(dim * kVtStride) + (v_key & ~1u)]) = pair;
      }
    }
  };

  // --- S = Q K^T of the tile in k_lds. Each half writes its own slot; the
  // reader sums them.
  const auto scores = [&](int sbank) {
    if constexpr (kI8Mma) {
      if (wave < 2 * kSTiles) {
        // Per-32-dim-block int32 accumulate, immediately rescaled by
        // q_scale[row][blk] * k_scale[col][blk] (fp32). Row/col mapping is
        // the validated oracle layout: acc[l] = (row 2*l+half, col sub).
        float s_acc[8] = {};
#pragma unroll
        for (std::uint32_t bb = 0; bb < 4; ++bb) {
          const std::uint32_t blk = (s_kh * 4) + bb;
          int32x8_t c0l = {0, 0, 0, 0, 0, 0, 0, 0};
          int32x8_t c0h = {0, 0, 0, 0, 0, 0, 0, 0};
          int32x8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};
          int32x4_t a0, a1, r0, r1, b0, b1;
          __builtin_memcpy(&a0, &q0w[(bb * 8)], 16);
          __builtin_memcpy(&a1, &q0w[(bb * 8) + 4], 16);
          __builtin_memcpy(&r0, &q1w[(bb * 8)], 16);
          __builtin_memcpy(&r1, &q1w[(bb * 8) + 4], 16);
          __builtin_memcpy(
              &b0, &k_i8[(sbank * kKeys * 272) + (sub * 272) + (blk * 32)], 16);
          __builtin_memcpy(
              &b1, &k_i8[(sbank * kKeys * 272) + (sub * 272) + (blk * 32) + 16],
              16);
          c0l = WmmaI8(a0, b0, c0l);
          c0h = WmmaI8(a1, b1, c0h);
          c1 = WmmaI8(r0, b0, c1);
          c1 = WmmaI8(r1, b1, c1);
          const float kscale = k_scl[(sbank * kKeys * 8) + (sub * 8) + blk];
#pragma unroll
          for (std::uint32_t l = 0; l < 8; ++l) {
            const std::uint32_t row = (s_rb * 16) + ((2 * l) + half_id);
            s_acc[l] +=
                attention_scale * kscale *
                (q0_scl[(row * 16) + (blk * 2)] * static_cast<float>(c0l[l]) +
                 q0_scl[(row * 16) + (blk * 2) + 1] *
                     static_cast<float>(c0h[l]) +
                 q1_scl[(row * 8) + blk] * static_cast<float>(c1[l]));
          }
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
        }
      }
    }

    else if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&k_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
        if constexpr (kPackHeads) {
          // Bound temporary K fragments without changing the dot-product
          // sequence. Hoisting all eight LDS fragments raises register use.
          if ((ks + 1) % 2 == 0)
            __builtin_amdgcn_sched_barrier(0);
        }
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };

  // --- online softmax of the scores in s_lds: kSoftmaxLanes threads per
  // query row ---
  const auto softmax = [&](const Tile& tile) {
    const std::uint32_t rg = tid / kSoftmaxLanes;
    if (rg < kRows) {
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query = row_query(rb, row);
      const bool live_row = row_live(rb, row);
      const std::uint32_t absolute_query = start_pos + local_query;
      // Keys in the query's own incomplete block are always visible; earlier
      // blocks follow the selection mask.
      const std::uint32_t tail_start = ((absolute_query + 1) / ratio) * ratio;
      // The dense window runs without a selection mask.
      const std::uint32_t* words =
          !sparse || mask == nullptr || !live_row
              ? nullptr
              : mask + static_cast<std::size_t>(local_query) * mask_words;
      float part_max = -INFINITY;
      float vals[kPerLane];
      float s0v[kPerLane];
      float s1v[kPerLane];
      // A lane's four keys form one selection block, so the sparse window
      // decides its mask bit once per lane instead of once per key.
      static_assert(kPerLane == ratio, "one selection block per lane");
      bool block_selected = true;
      std::uint32_t blk = 0;
      if constexpr (sparse) {
        blk = n_blocks;
#pragma unroll
        for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
          if (seg == j) {
            blk = tile.block[j];
          }
        }
        if (words != nullptr && blk < n_blocks && blk * ratio < tail_start) {
          const std::uint32_t member =
              (seg * kMaskRows) + (local_query - query_start);
          block_selected = compact
                               ? ((tile.members >> member) & 1u) != 0u
                               : ((words[blk / 32] >> (blk % 32)) & 1u) != 0u;
        }
      }
      if constexpr (kVectorSoftmax) {
        const float4 s0 = *reinterpret_cast<const float4*>(
            &s_lds[0][rb][row][seg * kPerLane]);
        const float4 s1 = *reinterpret_cast<const float4*>(
            &s_lds[1][rb][row][seg * kPerLane]);
        s0v[0] = s0.x, s0v[1] = s0.y, s0v[2] = s0.z, s0v[3] = s0.w;
        s1v[0] = s1.x, s1v[1] = s1.y, s1v[2] = s1.z, s1v[3] = s1.w;
      } else {
        // Only lanes with a visible block read their scores, which saves
        // LDS bandwidth, but under one condition so the reads share a wait.
#pragma unroll
        for (std::uint32_t m = 0; m < kPerLane; ++m)
          s0v[m] = s1v[m] = 0.0F;
        if (live_row && block_selected && blk < n_blocks) {
#pragma unroll
          for (std::uint32_t m = 0; m < kPerLane; ++m) {
            const std::uint32_t col = (seg * kPerLane) + m;
            const std::uint32_t s_index = ((col / 16) * kRowBlocks) + rb;
            s0v[m] = s_lds[0][s_index][row][col % 16];
            s1v[m] = s_lds[1][s_index][row][col % 16];
          }
        }
      }
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = tile_key(tile, col);
        const bool valid = live_row && key_position <= absolute_query &&
                           key_position < context_end && block_selected;
        vals[m] = valid ? (s0v[m] + s1v[m]) : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, XorLane(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
      __half p[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p[m] = static_cast<__half>(w);
        if constexpr (!kVectorSoftmax)
          p_lds[rg][(seg * kPerLane) + m] = p[m];
      }
      if constexpr (kVectorSoftmax)
        __builtin_memcpy(&p_lds[rg][seg * kPerLane], p, sizeof(p));
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += XorLane(part_sum, off);
      }
      running_max = next_max;
      // The completed partial sum, then one fused update: written out so
      // fast-math cannot reassociate the reduction into the update.
      running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
      if (seg == 0) {
        row_scale[kVectorSoftmax ? (rb * 16) + ((row % 2) * 8) + (row / 2)
                                 : rg] = prior_scale;
      }
    }
  };

  // --- rescale the running O by the tile's new maximum, then O += P V. A
  // lane touches only rows 2i + half_id, so the factors are read once per
  // row block.
  const auto accumulate = [&](const Tile& tile) {
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
      if constexpr (kVectorSoftmax) {
        const auto* factors = reinterpret_cast<const float4*>(
            &row_scale[(rb * 16) + (half_id * 8)]);
        const float4 f0 = factors[0];
        const float4 f1 = factors[1];
        scale[0] = f0.x, scale[1] = f0.y, scale[2] = f0.z, scale[3] = f0.w;
        scale[4] = f1.x, scale[5] = f1.y, scale[6] = f1.z, scale[7] = f1.w;
      } else {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i)
          scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] =
            LoadFrag(&v_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = tile.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > start_pos + query_start) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query =
                    start_pos + row_query(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            v_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }
  };

  // Software-pipelined key sweep. Phase A of step j accumulates tile j's PV
  // while the score waves compute tile j + 1's S; phase B runs tile j + 1's
  // softmax while staging K for tile j + 2 and V for tile j + 1, whose
  // registers were loaded one step earlier. Every row sees the same S, P,
  // rescale and accumulation sequence as a sequential sweep.
  uint4 k_regs[kKRegs] = {};
  uint4 v_regs[kVRegs] = {};
  // int8 K banks: loads run one tile ahead of scores; the tile being
  // scored and the tile being loaded must live in different banks.
  int bcur = 0, bnext = 1, bfree = 0, bk_tile = 0;
  Tile cur;     // tile j: P in p_lds, V in v_lds
  Tile next;    // tile j + 1: K in k_lds
  Tile k_tile;  // tile j + 2: K in k_regs
  Tile v_tile;  // tile j + 1 V in v_regs
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_regs, bcur);
    load_v(cur, v_regs);
  }
  if constexpr (!kI8Mma)
    stage_k(k_regs);
  stage_v(v_regs);
  cursor = gather_tile(cursor, next);
  if (next.count != 0) {
    load_k(next, k_regs, bnext);
    load_v(next, v_regs);
  }
  SyncLds();
  if (cur.count != 0)
    scores(bcur);
  SyncLds();
  if (cur.count != 0)
    softmax(cur);
  if constexpr (!kI8Mma)
    stage_k(k_regs);
  v_tile = next;
  cursor = gather_tile(cursor, k_tile);
  if (k_tile.count != 0) {
    load_k(k_tile, k_regs, bfree);
    bk_tile = bfree;
    bfree ^= 1;
  }
  SyncLds();

  while (cur.count != 0) {
    // Phase A: k_lds = K(j + 1), v_lds = V(j), p_lds = P(j).
    if (next.count != 0)
      scores(bnext);
    accumulate(cur);
    // Finish PV before the barrier. Left alone, the compiler sinks these
    // WMMAs into phase B behind the softmax, which is the critical path.
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb)
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t)
        asm volatile("" : "+v"(o_acc[rb][t]));
    SyncLds();
    // Phase B.
    if (next.count != 0)
      softmax(next);
    stage_v(v_regs);
    if constexpr (!kI8Mma)
      stage_k(k_regs);
    cur = next;
    next = k_tile;
    bcur = bnext;
    bnext = bk_tile;
    v_tile = next;
    cursor = gather_tile(cursor, k_tile);
    if (k_tile.count != 0) {
      load_k(k_tile, k_regs, bfree);
      bk_tile = bfree;
      bfree ^= 1;
    }
    if (v_tile.count != 0)
      load_v(v_tile, v_regs);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) *
             (kGqa * kWmmaKvHeads * kHeadDim)) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        out[offset] = value;
      }
    }
  }
}

// W8A8 int8 WMMA GEMM over the GGUF Q8_0 weights, ported from the Qwen 27B
// route (src/models/qwen/hip/kernels/prefill_quant_gemm.hip,
// opt-c163-blocked-w8a8 with the opt-c179 addressing). Weights stay in their
// row-major 34-byte block_q8_0 layout; activations are quantized per 32-wide
// block into WMMA B-fragment order:
//
//   tile(tt, kb) = [b0: 16 tokens x 16 bytes]   offset   0
//                  [b1: 16 tokens x 16 bytes]   offset 256
//                  [16 fp32 token scales    ]   offset 512
//
// with tt = token / 16 and kb the 32-element K block, 576 bytes per tile.
static_assert(sizeof(Q8_0Block) == 34, "block_q8_0 must be 34 bytes");
/// W8A8TailKernel limits: tokens past the last full tile and K width.

/// Four elements per lane, eight lanes per 32-wide K block, four blocks per
/// wave: per-block absmax scale, four codes stored as one word straight
/// into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledVec4Kernel(const float* __restrict__ x,
                                          void* __restrict__ y,
                                          std::size_t batch, std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) >> 3u;
  const std::uint32_t lane8 = threadIdx.x & 7u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float4 v = *reinterpret_cast<const float4*>(x + (tok * k) + (blk * 32) +
                                                    (lane8 * 4));
  float max_abs =
      fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
  for (int off = 4; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.x * id))));
  const auto q1 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.y * id))));
  const auto q2 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.z * id))));
  const auto q3 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(static_cast<std::int8_t>(roundf(v.w * id))));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::uint32_t pos = lane8 * 4;  // 0, 4, ..., 28
  *reinterpret_cast<std::uint32_t*>(tile + ((pos >> 4u) * 256) + (tl * 16) +
                                    (pos & 15u)) =
      q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
  if (lane8 == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

/// One wave per (token, 32-wide K block): per-block absmax scale, codes
/// written straight into the fragment order the GEMM stages from.
__global__ void QuantizeQ8TiledKernel(const float* __restrict__ x,
                                      void* __restrict__ y, std::size_t batch,
                                      std::size_t k) {
  const std::size_t num_blocks = k / 32;
  const std::size_t b_idx =
      (blockIdx.x * (blockDim.x >> 5u)) + (threadIdx.x >> 5u);
  const std::size_t lane_id = threadIdx.x & 31u;
  if (b_idx >= batch * num_blocks) {
    return;
  }
  const std::size_t tok = b_idx / num_blocks;
  const std::size_t blk = b_idx % num_blocks;
  const float val = x[(tok * k) + (blk * 32) + lane_id];
  float max_abs = fabsf(val);
  for (int off = 16; off > 0; off >>= 1) {
    max_abs = fmaxf(max_abs, XorLane(max_abs, off));
  }
  const float d = max_abs / 127.0F;
  const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
  const auto q = static_cast<std::int8_t>(roundf(val * id));
  const std::size_t tt = tok / kQ8ActTileTokens;
  const std::size_t tl = tok % kQ8ActTileTokens;
  std::int8_t* tile = Q8ActTile(y, num_blocks, tt, blk);
  const std::size_t half = lane_id >> 4u;
  const std::size_t pos = lane_id & 15u;
  tile[(half * 256) + (tl * 16) + pos] = q;
  if (lane_id == 0) {
    *reinterpret_cast<float*>(tile + kQ8ActScaleOffset + (tl * sizeof(float))) =
        d;
  }
}

// Preserve the separate scale/SiLU kernel's F32 intermediates before narrowing.
// Without these compiler boundaries, fused F16 output can round differently.

/// Mixed-batch varlen twin of WmmaCausalAttentionKernel (dense only).
/// Each block serves ONE MixedBlk: rows from a single session packed into Q.
/// Per-block {q_off, kv bases, kv_len, q_pos_base, n_rows} replaces the
/// uniform (start_pos, n_tokens) geometry; the math below is untouched.
template<std::uint32_t kQueryRows, std::uint32_t kKeys, bool kI8Mma>
__launch_bounds__(256, 2) __global__ void WmmaMixedAttentionKernel(
    const float* __restrict__ q, const float* __restrict__ gate,
    const MixedBlk* __restrict__ blks, const std::uint32_t* __restrict__ mask,
    std::uint32_t mask_words, float* __restrict__ out, std::uint32_t n_blks,
    std::uint32_t k_block_bytes, std::uint32_t v_block_bytes,
    std::uint32_t first_blk = 0) {
  // Dense only: packed heads and the sparse selection machinery are compiled
  // out; mask/words stay in the signature for call-site symmetry.
  constexpr bool kPackHeads = false;
  (void)mask;
  (void)mask_words;
  (void)n_blks;
  // The launcher accepts only four-token selection blocks. Keep that
  // geometry constant throughout the key sweep.
  constexpr std::uint32_t ratio = kWmmaRatio;
  constexpr std::uint32_t kHeadDim = kWmmaHeadDim;
  constexpr std::uint32_t kRowBlocks = kPackHeads
                                           ? (kQueryRows * kWmmaGqa + 15) / 16
                                           : (kQueryRows / 16) * kWmmaHeads;
  static_assert(!kPackHeads || kQueryRows * kWmmaGqa == 48,
                "four queries pack twelve heads into three tiles");
  constexpr std::uint32_t kKeyBlocks = kKeys / 16;
  constexpr std::uint32_t kSTiles = kRowBlocks * kKeyBlocks;
  constexpr std::uint32_t kKStepsPerWave = kWmmaKSteps / 2;
  constexpr std::uint32_t kRows = kRowBlocks * 16;
  constexpr std::uint32_t kOTilesPerWave = (kRowBlocks * kWmmaKSteps) / 8;
  constexpr std::uint32_t kSoftmaxLanes = 4;
  constexpr std::uint32_t kVtStride = kKeys + 8;
  static_assert(kSTiles == (kPackHeads ? 3 : 2), "two waves per S tile");
  static_assert(kOTilesPerWave == 2 * kRowBlocks, "O tiles per wave");
  static_assert(kKeys % 16 == 0 && (kPackHeads || kQueryRows % 16 == 0),
                "16-row WMMA tiles");
  static_assert(kKStepsPerWave * 2 == kWmmaKSteps, "k split");
  static_assert(kWmmaKStride % 8 == 0 && kVtStride % 8 == 0,
                "fragment rows must start on a 16-byte boundary");
  static_assert(kSoftmaxLanes * (kKeys / kSoftmaxLanes) == kKeys, "softmax");

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;

  // Keep the two KV heads of nearby queries together in the launch order.
  // This improves cache reuse without changing any query's key sweep.
  const std::uint32_t blk_idx = first_blk + blockIdx.x;
  const MixedBlk blk = blks[blk_idx];
  const std::uint32_t kv_head = blockIdx.y / (kWmmaGqa / kWmmaHeads);
  const std::uint32_t first_query_head =
      (kv_head * kWmmaGqa) +
      ((blockIdx.y % (kWmmaGqa / kWmmaHeads)) * kWmmaHeads);
  constexpr float attention_scale = 1.0F / 16.0F;

  // Packed rows: local row lr = (rb / kWmmaHeads) * 16 + r lives at packed
  // index blk.q_off + lr with absolute position blk.q_pos_base + lr.
  const auto row_local = [&](std::uint32_t rb, std::uint32_t r) {
    return ((rb / kWmmaHeads) * 16) + r;
  };
  const auto row_query = [&](std::uint32_t rb, std::uint32_t r) {
    return blk.q_off + row_local(rb, r);
  };
  const auto row_head = [&](std::uint32_t rb, std::uint32_t r) {
    return first_query_head + (rb % kWmmaHeads);
  };
  const auto row_live = [&](std::uint32_t rb, std::uint32_t r) {
    return row_local(rb, r) < blk.n_rows;
  };
  const auto row_qpos = [&](std::uint32_t rb, std::uint32_t r) {
    return blk.q_pos_base + row_local(rb, r);
  };

  // K and V^T have their own buffers so the next tile's S overlaps this
  // tile's PV (see the key sweep below).
  __shared__ __half k_lds[kKeys * kWmmaKStride];
  __shared__ __half v_lds[kHeadDim * kVtStride];
  // int8 path staging (only touched when kI8Mma; the f16 buffers above
  // stay for the fallback). k rows are 272 bytes so every 16-byte fragment
  // read stays 16-byte aligned while consecutive keys spread LDS banks.
  __shared__ std::uint8_t k_i8[2 * kKeys * 272];
  __shared__ float k_scl[2 * kKeys * 8];
  __shared__ float q0_scl[kRows * 16];
  __shared__ float q1_scl[kRows * 8];
  // Pad score rows for the four-lane softmax reads and probability rows
  // for the WMMA fragments. Both transposes otherwise repeat LDS banks.
  __shared__ float s_lds[2][kSTiles][16][17];
  __shared__ __half p_lds[kRows][kKeys + 8];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kI8Mma ? 1 : kKStepsPerWave];
  // int8 Q codes: 8 blocks x 8 int32 (32 codes each, 4 per int32).
  int q0w[kI8Mma ? 32 : 1];
  int q1w[kI8Mma ? 32 : 1];
  if (wave < 2 * kSTiles) {
    const std::uint32_t local_query = row_query(s_rb, sub);
    const bool live = row_live(s_rb, sub);
    const float* q_row =
        q +
        (static_cast<std::size_t>(live ? local_query : 0) * kWmmaAttnWidth) +
        (static_cast<std::size_t>(live ? row_head(s_rb, sub) : 0) * kHeadDim);
    if constexpr (kI8Mma) {
      (void)q_frag;
      // Two-level Q: Q0 captures range (incl. outliers), R1 the
      // remainder. Per-wave-half blocks (bb); pure scales published (the
      // attention scale folds once at rescale). All loop bounds are
      // compile-time; scalars only, no extra register arrays.
      const std::uint32_t my_row = (s_rb * 16) + sub;
#pragma unroll
      for (std::uint32_t bb = 0; bb < 4; ++bb) {
        const std::uint32_t b = (s_kh * 4) + bb;
        float m0[2] = {0.0F, 0.0F};
#pragma unroll
        for (std::uint32_t h = 0; h < 2; ++h) {
#pragma unroll
          for (std::uint32_t v = 0; v < 4; ++v) {
            const auto* fp = reinterpret_cast<const float4*>(
                q_row + (b * 32) + ((h * 16) + (v * 4)));
            const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
            m0[h] = fmaxf(m0[h], fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)),
                                       fmaxf(fabsf(f.z), fabsf(f.w))));
          }
        }
        const float d0[2] = {live ? (m0[0] / 127.0F) : 0.0F,
                             live ? (m0[1] / 127.0F) : 0.0F};
        const float id0[2] = {(live && m0[0] > 0.0F) ? (127.0F / m0[0]) : 0.0F,
                              (live && m0[1] > 0.0F) ? (127.0F / m0[1]) : 0.0F};
        q0_scl[(my_row * 16) + (b * 2)] = d0[0];
        q0_scl[(my_row * 16) + (b * 2) + 1] = d0[1];
#pragma unroll
        for (std::uint32_t v = 0; v < 8; ++v) {
          const float idh = id0[v / 4];
          const auto* fp =
              reinterpret_cast<const float4*>(q_row + (b * 32) + (v * 4));
          const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          const std::uint32_t c0 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.x * idh)));
          const std::uint32_t c1 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.y * idh)));
          const std::uint32_t c2 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.z * idh)));
          const std::uint32_t c3 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(f.w * idh)));
          q0w[(bb * 8) + v] =
              static_cast<int>(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
        }
        float m1 = 0.0F;
#pragma unroll
        for (std::uint32_t v = 0; v < 8; ++v) {
          const auto* fp =
              reinterpret_cast<const float4*>(q_row + (b * 32) + (v * 4));
          const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          const int w = q0w[(bb * 8) + v];
          const float dh = q0_scl[(my_row * 16) + (b * 2) + (v / 4)];
          const float e0 =
              f.x - static_cast<float>(static_cast<std::int8_t>(w & 0xFF)) * dh;
          const float e1 =
              f.y -
              static_cast<float>(static_cast<std::int8_t>((w >> 8) & 0xFF)) *
                  dh;
          const float e2 =
              f.z -
              static_cast<float>(static_cast<std::int8_t>((w >> 16) & 0xFF)) *
                  dh;
          const float e3 =
              f.w -
              static_cast<float>(static_cast<std::int8_t>((w >> 24) & 0xFF)) *
                  dh;
          m1 = fmaxf(m1, fmaxf(fmaxf(fabsf(e0), fabsf(e1)),
                               fmaxf(fabsf(e2), fabsf(e3))));
        }
        const float d1 = live ? (m1 / 127.0F) : 0.0F;
        const float id1 = (live && m1 > 0.0F) ? (127.0F / m1) : 0.0F;
        q1_scl[(my_row * 8) + b] = d1;
#pragma unroll
        for (std::uint32_t v = 0; v < 8; ++v) {
          const auto* fp =
              reinterpret_cast<const float4*>(q_row + (b * 32) + (v * 4));
          const float4 f = live ? *fp : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          const int w = q0w[(bb * 8) + v];
          const float dh = q0_scl[(my_row * 16) + (b * 2) + (v / 4)];
          const float e0 =
              f.x - static_cast<float>(static_cast<std::int8_t>(w & 0xFF)) * dh;
          const float e1 =
              f.y -
              static_cast<float>(static_cast<std::int8_t>((w >> 8) & 0xFF)) *
                  dh;
          const float e2 =
              f.z -
              static_cast<float>(static_cast<std::int8_t>((w >> 16) & 0xFF)) *
                  dh;
          const float e3 =
              f.w -
              static_cast<float>(static_cast<std::int8_t>((w >> 24) & 0xFF)) *
                  dh;
          const std::uint32_t c0 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e0 * id1)));
          const std::uint32_t c1 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e1 * id1)));
          const std::uint32_t c2 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e2 * id1)));
          const std::uint32_t c3 = static_cast<std::uint8_t>(
              static_cast<std::int8_t>(roundf(e3 * id1)));
          q1w[(bb * 8) + v] =
              static_cast<int>(c0 | (c1 << 8) | (c2 << 16) | (c3 << 24));
        }
      }
    } else {
      (void)q0w;
      (void)q1w;
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const auto* qp = reinterpret_cast<const float4*>(q_row + d0);
#pragma unroll
        for (std::uint32_t v = 0; v < 4; ++v) {
          const float4 f = live ? qp[v] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
          q_frag[ks][(v * 4) + 0] =
              static_cast<_Float16>(f.x * attention_scale);
          q_frag[ks][(v * 4) + 1] =
              static_cast<_Float16>(f.y * attention_scale);
          q_frag[ks][(v * 4) + 2] =
              static_cast<_Float16>(f.z * attention_scale);
          q_frag[ks][(v * 4) + 3] =
              static_cast<_Float16>(f.w * attention_scale);
        }
      }
    }
  }

  // This wave owns dim tiles `wave` and `wave + 8` for every row block.
  v8f o_acc[kRowBlocks][2] = {};
  // The same four threads own each softmax row throughout the key sweep.
  // Keep its running statistics in registers; only the final denominator
  // and each tile's rescale factor need to cross waves.
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t context_end = blk.kv_len;
  const std::uint32_t max_visible =
      min(context_end, blk.q_pos_base + blk.n_rows);

  // Key tiles are gathered from `kBlocksPerTile` selection blocks (ratio
  // keys each). In the sparse window the blocks come from the union of this
  // block's query masks (every row still applies its own mask below), then
  // every block from the earliest row's tail on; the dense window walks the
  // blocks in order. The sweep therefore costs the union of the selected
  // windows, not the context.
  constexpr std::uint32_t kBlocksPerTile = kKeys / 4;
  static_assert(kBlocksPerTile == 4, "a tile is four selection blocks");
  const std::uint32_t n_blocks = (max_visible + ratio - 1) / ratio;
  const std::uint32_t tail_block =
      ((blk.q_pos_base + 1) / ratio);  // first always-visible block
  constexpr bool sparse = kPackHeads;
  // Four 512-block selections plus their incomplete tail. The same LDS
  // stores a mask for arbitrary wider selections used by operator callers.
  constexpr unsigned kListCapacity = 4 * 512 + 4;
  // A compact entry also carries which of the packed queries selected the
  // block, so the softmax reads its mask bits from the tile, not global.
  constexpr unsigned kMaskRows = kPackHeads ? kQueryRows : 1;
  constexpr unsigned kMemberShift = 28;
  static_assert(kMaskRows <= 32 - kMemberShift, "membership bits fit");
  __shared__ unsigned union_words[kListCapacity];
  __shared__ unsigned wave_counts[8];
  bool compact = false;
  unsigned selected = 0;
  if (sparse) {
    // Dense-only twin: the selection machinery above is compiled out.
    compact = false;
    selected = 0;
  }
  // First visible block at or after `b` (n_blocks when none). Uniform across
  // the block: every thread walks the same words.
  const auto next_block = [&](std::uint32_t b) -> std::uint32_t {
    if (!sparse) {
      return b;
    }
    while (b < tail_block && b < n_blocks) {
      const std::uint32_t bits = union_words[b / 32] >> (b % 32);
      // Never jump past the tail: from tail_block on every block is visible.
      if (bits != 0) {
        return min(b + static_cast<std::uint32_t>(__builtin_ctz(bits)),
                   tail_block);
      }
      b = min(((b / 32) + 1) * 32u, tail_block);
    }
    return b;
  };
  struct Tile {
    std::uint32_t block[kBlocksPerTile];
    std::uint32_t count;
    std::uint32_t members;  // kMaskRows bits per block, compact lists only
  };
  // Gathers the next tile starting the search at block `b`; returns the
  // block to continue from.
  const auto gather_tile = [&](std::uint32_t b, Tile& tile) {
    if (compact) {
      tile.count = min(kBlocksPerTile, selected - min(b, selected));
      tile.members = 0;
#pragma unroll
      for (unsigned i = 0; i < kBlocksPerTile; ++i) {
        const unsigned entry = b + i < selected ? union_words[b + i] : 0u;
        tile.block[i] =
            b + i < selected ? entry & ((1u << kMemberShift) - 1u) : n_blocks;
        tile.members |= (entry >> kMemberShift) << (i * kMaskRows);
      }
      return b + tile.count;
    }
    tile.count = 0;
    tile.members = 0;
#pragma unroll
    for (std::uint32_t i = 0; i < kBlocksPerTile; ++i) {
      b = next_block(b);
      const bool have = b < n_blocks;
      tile.block[i] = have ? b : n_blocks;
      tile.count += have ? 1u : 0u;
      b = have ? b + 1 : b;
    }
    return b;
  };
  // Key position of tile row `r` (0..15), or context_end past the tile.
  const auto tile_key = [&](const Tile& tile, std::uint32_t r) {
    const std::uint32_t i = r / ratio;
    std::uint32_t blk = n_blocks;
#pragma unroll
    for (std::uint32_t j = 0; j < kBlocksPerTile; ++j) {
      if (i == j) {
        blk = tile.block[j];
      }
    }
    return blk < n_blocks ? (blk * ratio) + (r % ratio) : context_end;
  };

  // One key per lane for V, a 16-dim slice per thread: a strided global read
  // in exchange for conflict-free transpose writes.
  constexpr std::uint32_t kVRegs = (kKeys * kHeadDim) / (256 * 8);
  constexpr std::uint32_t kKRegs = (kKeys * (kHeadDim / 8)) / 256;
  static_assert(kKRegs * 256 == kKeys * (kHeadDim / 8), "K stages evenly");
  const std::uint32_t v_key = lane % kKeys;
  const std::uint32_t v_slice = (tid / kKeys) * (kVRegs * 8);
  const auto* v_base = reinterpret_cast<const __half*>(blk.v_ptr) +
                       (static_cast<std::size_t>(kv_head) * kHeadDim) + v_slice;
  const auto* k_base = reinterpret_cast<const __half*>(blk.k_ptr) +
                       (static_cast<std::size_t>(kv_head) * kHeadDim);

  const auto load_v = [&](const Tile& tile, uint4* dst) {
    if constexpr (kI8Mma) {
      if (v_block_bytes == 34) {
        // Blocked 8-bit values, codes-first: dequantize straight to f16
        // registers. The PV core stays f16; only scores ride int8.
        const std::uint32_t key_position = tile_key(tile, v_key);
        const bool live = key_position < context_end;
        const std::size_t head_bytes =
            (static_cast<std::size_t>(kHeadDim) / 32) * 34;
        const std::size_t row_bytes = head_bytes * kWmmaKvHeads;
        const auto* row =
            reinterpret_cast<const std::uint8_t*>(blk.v_ptr) +
            static_cast<std::size_t>(live ? key_position : 0) * row_bytes +
            static_cast<std::size_t>(kv_head) * head_bytes;
#pragma unroll
        for (std::uint32_t j = 0; j < kVRegs; ++j) {
          uint4 reg = make_uint4(0u, 0u, 0u, 0u);
          if (live) {
            const std::uint32_t dim = v_slice + (j * 8);
            const std::uint8_t* blk34 = row + (dim / 32) * 34;
            const float sc =
                __half2float(*reinterpret_cast<const __half*>(blk34 + 32));
            auto* hp = reinterpret_cast<__half*>(&reg);
#pragma unroll
            for (std::uint32_t i = 0; i < 8; ++i) {
              hp[i] = __float2half(static_cast<float>(static_cast<std::int8_t>(
                                       blk34[(dim % 32) + i])) *
                                   sc);
            }
          }
          dst[j] = reg;
        }
        return;
      }
    }
    const std::uint32_t key_position = tile_key(tile, v_key);
    const bool live = key_position < context_end;
    if (v_block_bytes == 18) {
      // Packed 4-bit values: 18 bytes per 32-element block. Each register
      // still holds eight contiguous dims, i.e. four payload bytes and the
      // block's f16 scale.
      constexpr std::uint32_t kVRowBytes = (kWmmaKvWidth / 32) * 18;
      constexpr std::uint32_t kVHeadBytes = (kHeadDim / 32) * 18;
      const auto* row =
          reinterpret_cast<const std::uint8_t*>(blk.v_ptr) +
          static_cast<std::size_t>(live ? key_position : 0) * kVRowBytes +
          static_cast<std::size_t>(kv_head) * kVHeadBytes;
#pragma unroll
      for (std::uint32_t j = 0; j < kVRegs; ++j) {
        uint4 reg = make_uint4(0u, 0u, 0u, 0u);
        if (live) {
          const std::uint32_t dim = v_slice + (j * 8);
          const std::uint8_t* blk18 = row + (dim / 32) * 18 + ((dim % 32) / 2);
          std::uint32_t packed = 0;
          __builtin_memcpy(&packed, blk18, sizeof(std::uint32_t));
          const float sc = __half2float(
              *reinterpret_cast<const __half*>(row + (dim / 32) * 18 + 16));
          auto* hp = reinterpret_cast<__half*>(&reg);
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            const int q = static_cast<int>((packed >> (4 * i)) & 0xFu);
            const int val = q - (q & 8 ? 16 : 0);
            hp[i] = __float2half(static_cast<float>(val) * sc);
          }
        }
        dst[j] = reg;
      }
      return;
    }
    const auto* src =
        v_base +
        (static_cast<std::size_t>(live ? key_position : 0) * kWmmaKvWidth);
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      dst[j] = live ? *reinterpret_cast<const uint4*>(src + (j * 8))
                    : make_uint4(0u, 0u, 0u, 0u);
    }
  };
  // Coalesced: a wave reads one key row's 512 contiguous bytes.
  const auto load_k = [&](const Tile& tile, uint4* dst, int kbank) {
    if constexpr (kI8Mma) {
      (void)dst;
      (void)kbank;
      // One thread per (key, 16-dim slice): 256 threads cover 16 keys x
      // 16 slices. Data lands directly in the int8 LDS (no staging), so
      // this doubles as the stage step; the f16 stage_k is skipped below.
      const std::uint32_t key = tid % kKeys;
      const std::uint32_t slice = (tid / kKeys) * 16;
      const std::uint32_t key_position = tile_key(tile, key);
      const bool live = key_position < context_end;
      const std::size_t head_bytes =
          (static_cast<std::size_t>(kHeadDim) / 32) * k_block_bytes;
      const std::size_t row_bytes = head_bytes * kWmmaKvHeads;
      const std::uint8_t* krow =
          reinterpret_cast<const std::uint8_t*>(blk.k_ptr) +
          (static_cast<std::size_t>(live ? key_position : 0) * row_bytes) +
          (static_cast<std::size_t>(kv_head) * head_bytes) +
          ((slice / 32) * k_block_bytes);
      std::uint8_t* out = &k_i8[(kbank * kKeys * 272) + (key * 272) + slice];
      float sc = 0.0F;
      if (live) {
        if (k_block_bytes == 34) {
          sc = __half2float(*reinterpret_cast<const __half*>(
              krow + 32));  // prod: codes-first
          __builtin_memcpy(out, krow + (slice % 32), 16);
        } else {
          // 18-byte 4-bit block: 16 nibble bytes + f16 scale at byte 16.
          // Nibble code semantics match the f16 unpack path below
          // (q - (q & 8 ? 16 : 0)); only the narrowing is skipped.
          sc = __half2float(*reinterpret_cast<const __half*>(krow + 16));
          const std::uint8_t* nib = krow + ((slice % 32) / 2);
#pragma unroll
          for (std::uint32_t i = 0; i < 16; ++i) {
            const std::uint8_t byte = nib[i / 2];
            const int q = (i % 2 == 0) ? (byte & 0xFu) : (byte >> 4);
            out[i] = static_cast<std::uint8_t>(q - (q & 8 ? 16 : 0));
          }
        }
      } else {
        const std::uint8_t z[16] = {};
        __builtin_memcpy(out, z, 16);
      }
      if ((slice % 32) == 0) {
        k_scl[(kbank * kKeys * 8) + (key * 8) + (slice / 32)] = sc;
      }
      return;
    }
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_position = tile_key(tile, idx / (kHeadDim / 8));
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      const bool live = key_position < context_end;
      if (k_block_bytes == 18) {
        // Packed 4-bit keys: 18 bytes per 32-element block. Each register
        // still holds eight contiguous dims, i.e. four payload bytes and the
        // block's f16 scale.
        constexpr std::uint32_t kKRowBytes = (kWmmaKvWidth / 32) * 18;
        constexpr std::uint32_t kKHeadBytes = (kHeadDim / 32) * 18;
        uint4 reg = make_uint4(0u, 0u, 0u, 0u);
        if (live) {
          const auto* row =
              reinterpret_cast<const std::uint8_t*>(blk.k_ptr) +
              static_cast<std::size_t>(key_position) * kKRowBytes +
              static_cast<std::size_t>(kv_head) * kKHeadBytes;
          const std::uint8_t* blk18 = row + (d8 / 32) * 18 + ((d8 % 32) / 2);
          std::uint32_t packed = 0;
          __builtin_memcpy(&packed, blk18, sizeof(std::uint32_t));
          const float sc = __half2float(
              *reinterpret_cast<const __half*>(row + (d8 / 32) * 18 + 16));
          auto* hp = reinterpret_cast<__half*>(&reg);
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i) {
            const int q = static_cast<int>((packed >> (4 * i)) & 0xFu);
            const int val = q - (q & 8 ? 16 : 0);
            hp[i] = __float2half(static_cast<float>(val) * sc);
          }
        }
        dst[n] = reg;
      } else {
        dst[n] =
            live ? *reinterpret_cast<const uint4*>(
                       k_base +
                       (static_cast<std::size_t>(key_position) * kWmmaKvWidth) +
                       d8)
                 : make_uint4(0u, 0u, 0u, 0u);
      }
    }
  };

  const auto stage_k = [&](const uint4* regs) {
#pragma unroll
    for (std::uint32_t n = 0; n < kKRegs; ++n) {
      const std::uint32_t idx = tid + (n * 256);
      const std::uint32_t key_row = idx / (kHeadDim / 8);
      const std::uint32_t d8 = (idx % (kHeadDim / 8)) * 8;
      *reinterpret_cast<uint4*>(&k_lds[(key_row * kWmmaKStride) + d8]) =
          regs[n];
    }
  };
  const auto stage_v = [&](const uint4* regs) {
#pragma unroll
    for (std::uint32_t j = 0; j < kVRegs; ++j) {
      const auto* packed = reinterpret_cast<const __half*>(&regs[j]);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        v_lds[((v_slice + (j * 8) + i) * kVtStride) + v_key] = packed[i];
      }
    }
  };

  // --- S = Q K^T of the tile in k_lds. Each half writes its own slot; the
  // reader sums them.
  const auto scores = [&](int sbank) {
    (void)sbank;
    if constexpr (kI8Mma) {
      if (wave < 2 * kSTiles) {
        // Per-32-dim-block int32 accumulate, immediately rescaled by
        // q_scale[row][blk] * k_scale[col][blk] (fp32). Row/col mapping is
        // the validated oracle layout: acc[l] = (row 2*l+half, col sub).
        float s_acc[8] = {};
#pragma unroll
        for (std::uint32_t bb = 0; bb < 4; ++bb) {
          const std::uint32_t blk = (s_kh * 4) + bb;
          int32x8_t c0l = {0, 0, 0, 0, 0, 0, 0, 0};
          int32x8_t c0h = {0, 0, 0, 0, 0, 0, 0, 0};
          int32x8_t c1 = {0, 0, 0, 0, 0, 0, 0, 0};
          int32x4_t a0, a1, r0, r1, b0, b1;
          __builtin_memcpy(&a0, &q0w[(bb * 8)], 16);
          __builtin_memcpy(&a1, &q0w[(bb * 8) + 4], 16);
          __builtin_memcpy(&r0, &q1w[(bb * 8)], 16);
          __builtin_memcpy(&r1, &q1w[(bb * 8) + 4], 16);
          __builtin_memcpy(
              &b0, &k_i8[(sbank * kKeys * 272) + (sub * 272) + (blk * 32)], 16);
          __builtin_memcpy(
              &b1, &k_i8[(sbank * kKeys * 272) + (sub * 272) + (blk * 32) + 16],
              16);
          c0l = WmmaI8(a0, b0, c0l);
          c0h = WmmaI8(a1, b1, c0h);
          c1 = WmmaI8(r0, b0, c1);
          c1 = WmmaI8(r1, b1, c1);
          const float kscale = k_scl[(sbank * kKeys * 8) + (sub * 8) + blk];
#pragma unroll
          for (std::uint32_t l = 0; l < 8; ++l) {
            const std::uint32_t row = (s_rb * 16) + ((2 * l) + half_id);
            s_acc[l] +=
                attention_scale * kscale *
                (q0_scl[(row * 16) + (blk * 2)] * static_cast<float>(c0l[l]) +
                 q0_scl[(row * 16) + (blk * 2) + 1] *
                     static_cast<float>(c0h[l]) +
                 q1_scl[(row * 8) + blk] * static_cast<float>(c1[l]));
          }
        }
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
        }
      }
    } else if (wave < 2 * kSTiles) {
      v8f s_acc = {};
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
        const std::uint32_t d0 = ((s_kh * kKStepsPerWave) + ks) * 16;
        const v16h k_frag =
            LoadFrag(&k_lds[(((s_kb * 16) + sub) * kWmmaKStride) + d0]);
        s_acc = Wmma(q_frag[ks], k_frag, s_acc);
      }
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        s_lds[s_kh][s_tile][(2 * i) + half_id][sub] = s_acc[i];
      }
    }
  };

  // --- online softmax of the scores in s_lds: kSoftmaxLanes threads per
  // query row ---
  const auto softmax = [&](const Tile& tile) {
    const std::uint32_t rg = tid / kSoftmaxLanes;
    if (rg < kRows) {
      const std::uint32_t seg = tid % kSoftmaxLanes;
      constexpr std::uint32_t kPerLane = kKeys / kSoftmaxLanes;
      const std::uint32_t rb = rg / 16;
      const std::uint32_t row = rg % 16;
      const std::uint32_t local_query = row_query(rb, row);
      const bool live_row = row_live(rb, row);
      const std::uint32_t absolute_query = row_qpos(rb, row);
      // Dense twin: no selection mask (mask is always null here); per-row
      // causality is already enforced by valid above.
      float part_max = -INFINITY;
      float vals[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = (seg * kPerLane) + m;
        const std::uint32_t key_position = tile_key(tile, col);
        const bool valid = live_row && key_position <= absolute_query &&
                           key_position < context_end;
        const std::uint32_t s_index = ((col / 16) * kRowBlocks) + rb;
        vals[m] = valid ? (s_lds[0][s_index][row][col % 16] +
                           s_lds[1][s_index][row][col % 16])
                        : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_max = fmaxf(part_max, XorLane(part_max, off));
      }
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][(seg * kPerLane) + m] = static_cast<__half>(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1) {
        part_sum += XorLane(part_sum, off);
      }
      running_max = next_max;
      // The completed partial sum, then one fused update: written out so
      // fast-math cannot reassociate the reduction into the update.
      running_sum = __fmaf_rn(prior_scale, running_sum, part_sum);
      if (seg == 0) {
        row_scale[rg] = prior_scale;
      }
    }
  };

  // --- rescale the running O by the tile's new maximum, then O += P V. A
  // lane touches only rows 2i + half_id, so the factors are read once per
  // row block.
  const auto accumulate = [&](const Tile& tile) {
#pragma unroll
    for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
      float scale[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        scale[i] = row_scale[(rb * 16) + (2 * i) + half_id];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 2; ++t) {
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          o_acc[rb][t][i] *= scale[i];
        }
      }
    }
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
      v16h v_frag[kKeyBlocks];
#pragma unroll
      for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
        v_frag[kb] =
            LoadFrag(&v_lds[(((dim_tile * 16) + sub) * kVtStride) + (kb * 16)]);
      }
#pragma unroll
      for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
        for (std::uint32_t kb = 0; kb < kKeyBlocks; ++kb) {
          const v16h p_frag = LoadFrag(&p_lds[(rb * 16) + sub][kb * 16]);
          v8f next = Wmma(p_frag, v_frag[kb], o_acc[rb][t]);
          if constexpr (!kPackHeads) {
            const std::uint32_t first_key = tile.block[0] * ratio;
            // WMMA's dot accumulation can change its last bits when zero
            // probabilities multiply populated future values instead of the
            // zero padding at a chunk boundary. Accumulate each query's final
            // partial tile over its visible keys only. Earlier complete tiles
            // retain the matrix-core path.
            if (first_key + kKeys - 1 > blk.q_pos_base) {
#pragma unroll
              for (std::uint32_t i = 0; i < 8; ++i) {
                const std::uint32_t row = (2 * i) + half_id;
                const std::uint32_t absolute_query = row_qpos(rb, row);
                if (absolute_query < first_key + kKeys - 1) {
                  float acc = o_acc[rb][t][i];
                  for (std::uint32_t key = 0;
                       key < kKeys && first_key + key <= absolute_query;
                       ++key) {
                    acc = fmaf(
                        __half2float(p_lds[(rb * 16) + row][key]),
                        __half2float(
                            v_lds[((dim_tile * 16) + sub) * kVtStride + key]),
                        acc);
                  }
                  next[i] = acc;
                }
              }
            }
          }
          o_acc[rb][t] = next;
        }
      }
    }
  };

  // Software-pipelined key sweep. Phase A of step j accumulates tile j's PV
  // while the score waves compute tile j + 1's S; phase B runs tile j + 1's
  // softmax while staging K for tile j + 2 and V for tile j + 1, whose
  // registers were loaded one step earlier. Every row sees the same S, P,
  // rescale and accumulation sequence as a sequential sweep.
  uint4 k_regs[kKRegs] = {};
  uint4 v_regs[kVRegs] = {};
  // int8 K banks: loads run one tile ahead of scores, so the tile being
  // scored and the tile being loaded must live in different banks.
  int bcur = 0, bnext = 1, bfree = 0, bk_tile = 0;
  Tile cur;     // tile j: P in p_lds, V in v_lds
  Tile next;    // tile j + 1: K in k_lds
  Tile k_tile;  // tile j + 2: K in k_regs
  Tile v_tile;  // tile j + 1 V in v_regs
  std::uint32_t cursor = gather_tile(0, cur);
  if (cur.count != 0) {
    load_k(cur, k_regs, bcur);
    load_v(cur, v_regs);
  }
  if constexpr (!kI8Mma)
    stage_k(k_regs);
  stage_v(v_regs);
  cursor = gather_tile(cursor, next);
  if (next.count != 0) {
    load_k(next, k_regs, bnext);
    load_v(next, v_regs);
  }
  SyncLds();
  if (cur.count != 0)
    scores(bcur);
  SyncLds();
  if (cur.count != 0)
    softmax(cur);
  if constexpr (!kI8Mma)
    stage_k(k_regs);
  v_tile = next;
  cursor = gather_tile(cursor, k_tile);
  if (k_tile.count != 0) {
    load_k(k_tile, k_regs, bfree);
    bk_tile = bfree;
    bfree ^= 1;
  }
  SyncLds();

  while (cur.count != 0) {
    // Phase A: k_lds = K(j + 1), v_lds = V(j), p_lds = P(j).
    if (next.count != 0)
      scores(bnext);
    accumulate(cur);
    SyncLds();
    // Phase B.
    if (next.count != 0)
      softmax(next);
    stage_v(v_regs);
    if constexpr (!kI8Mma)
      stage_k(k_regs);
    cur = next;
    next = k_tile;
    bcur = bnext;
    bnext = bk_tile;
    v_tile = next;
    cursor = gather_tile(cursor, k_tile);
    if (k_tile.count != 0) {
      load_k(k_tile, k_regs, bfree);
      bk_tile = bfree;
      bfree ^= 1;
    }
    if (v_tile.count != 0)
      load_v(v_tile, v_regs);
    SyncLds();
  }
  if (tid < kRows * kSoftmaxLanes && tid % kSoftmaxLanes == 0)
    row_sum[tid / kSoftmaxLanes] = running_sum;
  SyncLds();

  // --- epilogue: normalize and apply the sigmoid output gate ---
#pragma unroll
  for (std::uint32_t rb = 0; rb < kRowBlocks; ++rb) {
#pragma unroll
    for (std::uint32_t t = 0; t < 2; ++t) {
      const std::uint32_t dim_tile = wave + (t * 8);
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        const std::uint32_t row = (2 * i) + half_id;
        if (!row_live(rb, row)) {
          continue;
        }
        const float denominator = row_sum[(rb * 16) + row];
        const std::size_t offset =
            (static_cast<std::size_t>(row_query(rb, row)) * kWmmaAttnWidth) +
            (static_cast<std::size_t>(row_head(rb, row)) * kHeadDim) +
            (dim_tile * 16) + sub;
        float value =
            (denominator > 0.0F) ? (o_acc[rb][t][i] / denominator) : 0.0F;
        if (gate != nullptr) {
          value *= SigmoidF(gate[offset]);
        }
        out[offset] = value;
      }
    }
  }
}

/// Two-dimensionally blocked W8A8 WMMA GEMM: block = BM rows x BN tokens, BK
/// 32-element K blocks per LDS stage, waves = WM row groups x WN token groups.
/// Out-of-range rows and K blocks are clamped and their scale zeroed, so
/// they contribute exactly zero without divergence. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  const std::size_t r_block = static_cast<std::size_t>(blockIdx.y) * BM;
  const std::size_t t_block = static_cast<std::size_t>(blockIdx.x) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            // The order fast-math compiled (dw * dx) * c to, written out
            // so W8A8TailKernel can repeat it: (dx * c), then one FMA.
            acc[i][j][l] = __fmaf_rn(__fmul_rn(dx, static_cast<float>(c[l])),
                                     dw[i][l], acc[i][j][l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

// Routed expert GEMMs: assignment rows are compacted by expert with every
// bucket padded to a 16-row tile (`pad_bounds`), so a token tile never
// straddles experts; `rows_out` maps a compact row to its (token, slot)
// output row or -1 for padding.
constexpr std::size_t kRoutedTileTokens = 16;

struct Q4KBlock {
  __half d;
  __half dmin;
  std::uint8_t scales[12];
  std::uint8_t qs[128];
};
static_assert(sizeof(Q4KBlock) == 144, "block_q4_K must be 144 bytes");

struct Q5_1Block {
  __half d;
  __half m;
  std::uint32_t qh;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q5_1Block) == 24, "block_q5_1 must be 24 bytes");

struct Q4_1Block {
  __half d;
  __half m;
  std::uint8_t qs[16];
};
static_assert(sizeof(Q4_1Block) == 20, "block_q4_1 must be 20 bytes");

// Routed F16 WMMA expert GEMM. The int8 kernel above pays a float epilogue
// and an activation-sum correction every K block because the per-32 scales
// of both operands sit outside the integer dot product; here the weights are
// dequantized to F16 right after the LDS read (each wave decodes only its own
// sixteen rows) and the activations are F16 rows, so the matrix core
// accumulates the whole K extent in F32 with no per-block work. The codes
// stay packed in LDS (4 bits for Q4_K, 4 + 1 for Q5_1), which keeps a
// two-K-block stage at 11-12 KB and five blocks resident per WGP.
//
// A code becomes a half through a byte permute into the mantissa of 1024.0
// (0x6400 | q = 1024 + q exactly for q < 32, the half's unit being 1 there),
// a packed subtract of 1024 (exact), then one packed FMA:
//
//     w = q * scale + bias
//
// with (scale, bias) = (d * sc, -dmin * mn) for Q4_K and (d, m) for Q5_1,
// staged per (row, K block) as a half2.
//
// grid (m / BM, tiles): `tiles[y]` packs the expert in the low 16 bits and
// the token macro tile index in the high 16, so no block is launched for an
// empty tile; the row blocks of one tile are consecutive in dispatch order so
// they share the tile's gathered activations through L2. Block (x, y)
// computes rows x*BM.. of the expert against its
// compact rows [pad_bounds[e] + j*BN, +BN) and scatters them to
// out[rows_out[c]][row] (F32, or F16 with the SwiGLU applied when `out_half`
// is given: the up projection then writes the down projection's input).

/// block_q5_K: the Q4_K header, 32 high-bit bytes (bit s of byte j is the
/// fifth bit of element j of K block s), then the Q4_K nibble layout.
constexpr std::size_t kQ5KBlockBytes = 176;
constexpr std::size_t kQ6KBlockBytes = 210;

template<WeightType kType>
__device__ __forceinline__ std::size_t RoutedF16RowBytes(std::size_t k) {
  return kType == WeightType::kQ4_K   ? (k / 256) * sizeof(Q4KBlock)
         : kType == WeightType::kQ5_K ? (k / 256) * kQ5KBlockBytes
         : kType == WeightType::kQ6_K ? (k / 256) * kQ6KBlockBytes
         : kType == WeightType::kQ5_1 ? (k / 32) * sizeof(Q5_1Block)
         : kType == WeightType::kQ4_0_ROCMFP4_FAST ? (k / 32) * 17
         : kType == WeightType::kMXFP4             ? (k / 32) * 17
         : kType == WeightType::kQ4_0              ? (k / 32) * 18
                                      : (k / 32) * sizeof(Q8_0Block);
}

/// Bit `s` of each of the four bytes of `w`, packed into bits 0-3.
__device__ __forceinline__ std::uint32_t GatherBit(std::uint32_t w, int s) {
  // 0x01020408 moves byte b's bit to bit 24 + b.
  return (((w >> s) & 0x01010101U) * 0x01020408U) >> 24U;
}

/// Four packed 5-bit codes: `nib` holds the 4-bit parts one per byte, `bits`
/// bits j..j+3 of the Q5_1 high-bit word, spread to bit 4 of each byte.
__device__ __forceinline__ std::uint32_t SpreadHighBits(std::uint32_t bits) {
  // 0x00204081 = 1 + 2^7 + 2^14 + 2^21: bit b of `bits` lands at 8b, every
  // cross term falls off the 0x01010101 mask.
  return (__umul24(bits, 0x00204081U) & 0x01010101U) << 4U;
}

/// Four halves from four code bytes: 1024 + q as F16, minus `magic` (1024,
/// or 1152 for a signed byte carried as q + 128), then the affine.

// ROCmFP4-FAST: 16-entry E2M1-derived codebook {0,1,2,3,4,6,8,10,0,-1,...}
// with one unsigned E4M3 scale per 32-value block. The routed F16 path expands
// each 4-bit code to its codebook byte and then reuses the Q8_0 dequant (the
// 1152 magic), so FAST rides the same fp16 WMMA core as the production experts.
__constant__ int8_t kFastCodebook[16] = {0, 1,  2,  3,  4,  6,  8,  10,
                                         0, -1, -2, -3, -4, -6, -8, -10};

// MXFP4: E2M1 codebook {0,.5,1,1.5,2,3,4,6} times 16 (sign in bit 3),
// one E8M0 scale per 32-value block. Same Q8_0 presentation as FAST with
// a halved scale, matching the native MXFP4 vec MoE math bit-for-bit.
__constant__ int8_t kMxfp4Q8Codes[16] = {0, 8,  16,  24,  32,  48,  64,  96,
                                         0, -8, -16, -24, -32, -48, -64, -96};

__device__ __forceinline__ float FastScaleUe4m3(std::uint8_t e) {
  if (e > 0x7e)
    return 0.0f;
  const std::uint32_t exp = e >> 3;
  const std::uint32_t mant = e & 7u;
  if (exp == 0)
    return static_cast<float>(mant) * 0x1p-10f;
  return __uint_as_float(((exp + 119u) << 23) | (mant << 20));
}

// Two code bytes -> their codebook bytes via the perm LUT, matching
// get_int_from_table_16 in the mmq path.
__device__ __forceinline__ int2 FastTable16(std::uint32_t q4) {
  const std::uint32_t* values =
      reinterpret_cast<const std::uint32_t*>(kFastCodebook);
  const std::uint32_t q_even = q4;
  const std::uint32_t q_odd = (q4 >> 4);
  const std::uint32_t ve_low =
      __builtin_amdgcn_perm(values[1], values[0], q_even & 0x07070707U);
  const std::uint32_t vo_low =
      __builtin_amdgcn_perm(values[1], values[0], q_odd & 0x07070707U);
  const std::uint32_t ve_high =
      __builtin_amdgcn_perm(values[3], values[2], q_even & 0x07070707U);
  const std::uint32_t vo_high =
      __builtin_amdgcn_perm(values[3], values[2], q_odd & 0x07070707U);
  const std::uint32_t mask_even = 0x03020100U | ((q_even & 0x08080808U) >> 1);
  const std::uint32_t mask_odd = 0x03020100U | ((q_odd & 0x08080808U) >> 1);
  return make_int2(__builtin_amdgcn_perm(ve_high, ve_low, mask_even),
                   __builtin_amdgcn_perm(vo_high, vo_low, mask_odd));
}

// Tuning notes (2026-11-15), from qwen38_flash_next_routed_gemm_bench with
// 512 active experts, one layer (configure with -DBUILD_TESTING=ON, run with
// LD_LIBRARY_PATH=/opt/rocm/lib):
//   2048 tokens: gate/up 6.195 ms (152 GB/s), down 4.001 ms (157 GB/s)
//   4096 tokens: gate/up 10.111 ms (93 GB/s),  down 6.231 ms (101 GB/s)
// At 4096 tokens the kernels are bound by WMMA and activation gathers, not by
// the weight stream. At 2048 the gap to ~200 GB/s is at most ~20% of a ~35%
// share, i.e. 3-4% of pp2048, inside the 2-5% run-to-run noise. The obvious
// levers are already recorded as rejected in
// docs/models/qwen3.8-flash-next/EXPERIMENTS.md ("Routed GEMM bounding",
// "Prefill tiling and bandwidth limits"): register double buffers, per-expert
// tile dispatch order, non-temporal loads, LDS fragment prefetch, 128-token
// down tiles. Read those before trying another.
template<WeightType kType, int BM, int BN, int BK, bool kPair = false>
__launch_bounds__(256) __global__
    void RoutedF16GEMMKernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             const float* __restrict__ swiglu_gate,
                             float* __restrict__ out,
                             __half* __restrict__ out_half, std::size_t m,
                             std::size_t k, const void* __restrict__ w_up) {
  static_assert(BM == 128 || BM == 256, "eight waves, 16-row tiles");
  static_assert(!kPair || BM == 128);
  static_assert(BN % 16 == 0 && BN / 16 <= 8);
  static_assert(BK == 2, "one stage is one 32-byte Q4_K nibble group");
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = BM / 128;  // 16-row tiles per wave
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ8 = kType == WeightType::kQ8_0;
  constexpr bool kFast = kType == WeightType::kQ4_0_ROCMFP4_FAST;
  constexpr bool kMxfp4 = kType == WeightType::kMXFP4;
  constexpr bool kQ40 = kType == WeightType::kQ4_0;
  constexpr bool kQ8Like = kQ8 || kFast || kQ40 || kMxfp4;
  constexpr bool kKQuant = kType == WeightType::kQ4_K || kQ5K;
  // 16-byte code chunks per row and stage: Q4_K's nibble pair and Q5_1's
  // two nibble blocks are two, Q8_0's two byte blocks are four.
  constexpr int kChunks = kQ8Like ? 2 * BK : BK;

  // Separate projections stage codes and affine parameters in LDS, with
  // nearby rows permuted across the bank groups. Paired waves keep them in
  // registers: each half owns the same rows' first or second K16 fragment.
  // Both paths share the activation plane,
  // [kb][16-element quarter][token][16 B] so a fragment read is 256
  // contiguous bytes; the epilogue reuses it all.
  // Q5_1 rows stage their blocks as stored: a row's BK blocks are 16-byte
  // aligned, so whole 16-byte chunks load coalesced and each wave reads its
  // rows' scale, high bits and codes from LDS.
  constexpr int kQ5Bytes = BK * 24;  // one row's blocks per stage
  constexpr int kCodeBytes = kPair ? 0
                             : kQ5 ? BM * kQ5Bytes
                                   : BM * kChunks * 16;
  constexpr int kHighBytes = !kPair && kQ5K ? BK * BM * 4 : 0;
  constexpr int kScaleBytes = kPair || kQ5 ? 0 : BK * BM * 4;
  // One slot of padding per activation quarter plane: the eight chunks of
  // a token then land on eight bank groups when they are written.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // The epilogue transposes one 16x16 tile per wave through the same
  // bytes (8 KB), which the narrow tile's stages do not reach.
  constexpr int kStageBytes = kCodeBytes + kHighBytes + kScaleBytes + kActBytes;
  constexpr int kEpilogueBytes = kPair ? BN * (BM / 2 + 2) * 2 : 8 * 1024;
  constexpr int kLdsBytes =
      kStageBytes > kEpilogueBytes ? kStageBytes : kEpilogueBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_codes = reinterpret_cast<uint4*>(lds);
  auto* s_high = reinterpret_cast<std::uint32_t*>(lds + kCodeBytes);
  auto* s_scale =
      reinterpret_cast<std::uint32_t*>(lds + kCodeBytes + kHighBytes);
  auto* s_act =
      reinterpret_cast<uint4*>(lds + kCodeBytes + kHighBytes + kScaleBytes);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = RoutedF16RowBytes<kType>(k);
  const auto* w_expert = static_cast<const std::uint8_t*>(w) +
                         static_cast<std::size_t>(expert) * m * row_bytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  constexpr int kRows = kPair ? BM / 2 : BM;
  const int r_block = static_cast<int>(blockIdx.x) * kRows;

  // A paired wave owns eight gate rows and their matching eight up rows.
  // Its halves load the two 16-byte chunks of each row's nibble group;
  // each chunk carries one K16 fragment in both K32 blocks. Separate
  // projections use row=tid/2+128u and chunk=tid%2 instead.
  const int f_c = kPair ? half_id : tid & 1;
  const std::uint8_t* f_ptr[kWaveRowTiles];
  bool f_live[kWaveRowTiles];
  uint4 f_header[kWaveRowTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r =
        r_block + (kPair ? wave_id * 8 + sub_lane % 8 : (tid >> 1) + (u * 128));
    f_live[u] = r < m_i;
    const std::uint8_t* weights = w_expert;
    if constexpr (kPair) {
      if ((sub_lane & 8) != 0) {
        weights = static_cast<const std::uint8_t*>(w_up) +
                  static_cast<std::size_t>(expert) * m * row_bytes;
      }
    }
    f_ptr[u] = weights +
               static_cast<std::size_t>(f_live[u] ? r : (m_i - 1)) * row_bytes;
    f_header[u] = make_uint4(0u, 0u, 0u, 0u);
  }
  // The next stage's weights and activations, fetched one stage ahead. The
  // (scale, bias) pair is derived from the raw header word only when the
  // stage is committed, so nothing waits on the loads before the compute.
  uint4 f_codes[kWaveRowTiles];
  // Paired gate/up tiles reuse the full quantized block over four stages.
  // Keep its remaining codes in registers alongside the cached header.
  uint4 code_cache[kWaveRowTiles][4];
  uint4 f_codes_hi[kWaveRowTiles];  ///< Q8_0: the block's second 16 codes
  uint4 f_qh[kWaveRowTiles][2];     ///< Q5_K: the superblock's high bits
  std::uint32_t f_high[kWaveRowTiles];
  std::uint32_t f_dm[kWaveRowTiles];  ///< Q8_0: d
  int f_sb32[kWaveRowTiles];          ///< Q4_K: the K block in its superblock
  constexpr int kActFetch = BN <= 64 ? 2 : 4;
  uint4 a_data[kActFetch];
  // Q5_1 chunk c is part c % kQ5Parts of row c / kQ5Parts.
  constexpr int kQ5Parts = kQ5Bytes / 16;
  constexpr int kQ5Chunks = BM * kQ5Parts;
  constexpr int kQ5Fetch = kQ5 ? (kQ5Chunks + 255) / 256 : 1;
  static_assert(!kQ5 || kQ5Bytes % 16 == 0);
  const std::uint8_t* q5_src[kQ5Fetch];
  uint4 f_q5[kQ5Fetch];
  if constexpr (kQ5) {
#pragma unroll
    for (int i = 0; i < kQ5Fetch; ++i) {
      const int chunk = tid + (i * 256);
      const int r = r_block + (chunk / kQ5Parts);
      q5_src[i] = chunk < kQ5Chunks
                      ? w_expert +
                            (static_cast<std::size_t>(r < m_i ? r : m_i - 1) *
                             row_bytes) +
                            ((chunk % kQ5Parts) * 16)
                      : nullptr;
    }
  }

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; each thread fetches consecutive 256-chunk
  // strides, up to four for a 128-token tile.
  constexpr int kActChunks = BN * BK * 4;
  static_assert(kActChunks <= kActFetch * 256);
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src = (chunk < kActChunks && c_row < bucket_rows)
                                 ? rows_in[bucket_begin + c_row]
                                 : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    // s_act[(kb * 4 + quarter) * kActStride + t]
    a_slot[i] = chunk < kActChunks ? (sub * kActStride) + t : -1;
  }

  const auto swizzle = [](int row, int c) {
    return (row * kChunks) +
           (c ^ (kChunks == 4 ? ((row >> 1) & 3) : ((row >> 2) & 1)));
  };

  const auto fetch_stage = [&](int kb0, int code_group) {
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        f_q5[i] = q5_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(q5_src[i] + (kb0 * 24))
                      : make_uint4(0u, 0u, 0u, 0u);
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      if constexpr (kQ8) {
        // block_q8_0 is 34 bytes, so the code loads are 2-byte aligned.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 34);
        f_dm[u] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&f_codes[u], blk + 2, 16);
        __builtin_memcpy(&f_codes_hi[u], blk + 18, 16);
      } else if constexpr (kQ40) {
        // GGML Q4_0 block is 18 bytes: F16 scale + 16 nibble bytes (low
        // nibbles are elements 0-15, high nibbles 16-31, value = nibble-8).
        // Lossless Q8_0 presentation (same math as DequantQ40ToQ8Kernel):
        // d8 = d/16, q8 = (q-8)*16, so d8*q8 == d*(q-8) exactly.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 18);
        const float d = __half2float(*reinterpret_cast<const __half*>(blk));
        f_dm[u] = __builtin_bit_cast(std::uint32_t,
                                     __floats2half2_rn(d * 0.0625F, 0.0f));
        uint4 q;
        __builtin_memcpy(&q, blk + 2, 16);
        std::uint8_t qs[16];
        __builtin_memcpy(qs, &q, 16);
        std::int8_t c0[16], c1[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          c0[j] = static_cast<std::int8_t>((static_cast<int>(qs[j] & 0xF) - 8) *
                                           16);
          c1[j] =
              static_cast<std::int8_t>((static_cast<int>(qs[j] >> 4) - 8) * 16);
        }
        __builtin_memcpy(&f_codes[u], c0, 16);
        __builtin_memcpy(&f_codes_hi[u], c1, 16);
      } else if constexpr (kFast) {
        // block_rocmfp4_fast is 17 bytes: 16 packed 4-bit codes then one
        // UE4M3 scale. Expand the codes to codebook bytes (low nibbles are
        // elements 0-15, high nibbles 16-31) and present them as Q8_0-shaped
        // signed bytes so the shared dequant path takes over.
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 17);
        const float sc = FastScaleUe4m3(blk[16]);
        f_dm[u] =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(sc, 0.0f));
        uint4 q;
        __builtin_memcpy(&q, blk, 16);
        const int2 r0 = FastTable16(q.x);
        const int2 r1 = FastTable16(q.y);
        const int2 r2 = FastTable16(q.z);
        const int2 r3 = FastTable16(q.w);
        f_codes[u] = make_uint4(r0.x, r1.x, r2.x, r3.x);
        f_codes_hi[u] = make_uint4(r0.y, r1.y, r2.y, r3.y);
      } else if constexpr (kMxfp4) {
        // GGML MXFP4 block is 17 bytes: one E8M0 scale byte then 16 packed
        // 4-bit codes (low nibbles are elements 0-15, high nibbles 16-31).
        const auto* blk = f_ptr[u] + ((kb0 + f_c) * 17);
        const float d = exp2f(static_cast<float>(blk[0]) - 128.0F);
        f_dm[u] = __builtin_bit_cast(std::uint32_t,
                                     __floats2half2_rn(d * 0.125F, 0.0f));
        uint4 q;
        __builtin_memcpy(&q, blk + 1, 16);
        std::uint8_t qs[16];
        __builtin_memcpy(qs, &q, 16);
        std::int8_t c0[16], c1[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) {
          c0[j] = kMxfp4Q8Codes[qs[j] & 0xF];
          c1[j] = kMxfp4Q8Codes[qs[j] >> 4];
        }
        __builtin_memcpy(&f_codes[u], c0, 16);
        __builtin_memcpy(&f_codes_hi[u], c1, 16);
      } else {
        constexpr int kBlockChunks = kQ5K ? 11 : 9;
        constexpr int kCodeChunk = kQ5K ? 3 : 1;
        const int block = kb0 / 8;
        const auto* blk =
            reinterpret_cast<const uint4*>(f_ptr[u]) + (block * kBlockChunks);
        // The K sweep enters a new superblock every eight Q8-sized blocks.
        if (kPair ? code_group == 0 : kb0 % 8 == 0) {
          f_header[u] = blk[0];
          if constexpr (kPair) {
#pragma unroll
            for (int group = 0; group < 4; ++group)
              code_cache[u][group] = blk[kCodeChunk + group * 2 + f_c];
          }
          if constexpr (kQ5K) {
            f_qh[u][0] = blk[1];
            f_qh[u][1] = blk[2];
          }
        }
        const int sb32 = (kPair ? code_group * 2 : kb0 % 8) + f_c;
        if constexpr (kPair) {
          // Each unrolled stage supplies a fixed index; no cache selector
          // or addressable private array remains in the compiled loop.
          f_codes[u] = code_cache[u][code_group];
        } else {
          f_codes[u] = blk[kCodeChunk + (sb32 / 2) * 2 + f_c];
        }
        f_sb32[u] = sb32;
        if constexpr (kQ5K) {
          // Bit sb32 of the 32 high-bit bytes, packed as the Q5_1 word.
          const std::uint32_t qh[8] = {f_qh[u][0].x, f_qh[u][0].y, f_qh[u][0].z,
                                       f_qh[u][0].w, f_qh[u][1].x, f_qh[u][1].y,
                                       f_qh[u][1].z, f_qh[u][1].w};
          std::uint32_t high = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            high |= GatherBit(qh[i], sb32) << (4 * i);
          }
          f_high[u] = high;
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      a_data[i] = a_src[i] != nullptr
                      ? *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32))
                      : make_uint4(0u, 0u, 0u, 0u);
    }
  };

  // Keep this stage's codes and affine/high-bit parameters live while the
  // next fetch can replace its quantization header and code-cache group.
  uint4 own_codes[kWaveRowTiles];
  std::uint32_t own_scale[kWaveRowTiles];
  std::uint32_t own_high[kWaveRowTiles];
  const auto commit_stage = [&]() {
    if constexpr (kQ5) {
#pragma unroll
      for (int i = 0; i < kQ5Fetch; ++i) {
        if (q5_src[i] != nullptr)
          s_codes[tid + (i * 256)] = f_q5[i];
      }
    }
#pragma unroll
    for (int u = 0; u < (kQ5 ? 0 : kWaveRowTiles); ++u) {
      const int row = (tid >> 1) + (u * 128);
      std::uint32_t scale_bias = 0;
      if constexpr (kPair) {
        own_codes[u] = f_codes[u];
        if constexpr (kQ5K)
          own_high[u] = f_high[u];
      } else if constexpr (kQ8Like) {
        s_codes[swizzle(row, 2 * f_c)] = f_codes[u];
        s_codes[swizzle(row, (2 * f_c) + 1)] = f_codes_hi[u];
        scale_bias = f_live[u] ? f_dm[u] : 0U;  // half2 (d, 0)
      } else {
        s_codes[swizzle(row, f_c)] = f_codes[u];
      }
      if constexpr (kQ5K && !kPair) {
        s_high[(f_c * BM) + row] = f_high[u];
      }
      if constexpr (kQ8Like) {
      } else {
        const int sb32 = f_sb32[u];
        // The first four scale/min bytes live in y/z. Their remaining
        // low nibbles share w; the high two bits reuse those same y/z bytes.
        // Decode the fixed words directly, avoiding header-member selection.
        const uint4 h = f_header[u];
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const std::uint32_t scale_byte = h.y >> shift;
        const std::uint32_t min_byte = h.z >> shift;
        std::uint32_t sc;
        std::uint32_t mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const std::uint32_t packed = h.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, f_header[u].x);
        const float scale =
            f_live[u] ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            f_live[u] ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        scale_bias = __builtin_bit_cast(std::uint32_t,
                                        __floats2half2_rn(scale, -offset));
      }
      if constexpr (kPair)
        own_scale[u] = scale_bias;
      else
        s_scale[(f_c * BM) + row] = scale_bias;
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_slot[i] >= 0) {
        s_act[a_slot[i]] = a_data[i];
      }
    }
  };

  v8f acc[kWaveRowTiles][kTokTiles];
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  const __half2 magic = __floats2half2_rn(kQ8Like ? -1152.0F : -1024.0F,
                                          kQ8Like ? -1152.0F : -1024.0F);
  const auto compute_stage = [&]() {
    uint4 raw[kWaveRowTiles][BK];
    if constexpr (!kQ8Like && !kQ5 && !kPair) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        const int row = (wave_id * 16) + (u * 128) + sub_lane;
#pragma unroll
        for (int c = 0; c < BK; ++c) {
          raw[u][c] = s_codes[swizzle(row, c)];
        }
      }
    }
    std::uint32_t peer_scale[kWaveRowTiles];
    std::uint32_t peer_high[kWaveRowTiles];
    if constexpr (kPair) {
#pragma unroll
      for (int u = 0; u < kWaveRowTiles; ++u) {
        peer_scale[u] = XorLane(own_scale[u], 16);
        if constexpr (kQ5K)
          peer_high[u] = XorLane(own_high[u], 16);
      }
    }
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
      if constexpr (kPair) {
        // Decode each K16 fragment once, then duplicate its packed F16 bits
        // across the wave halves for WMMA. No weight data passes through LDS.
        using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          const __half2 sb = __builtin_bit_cast(
              __half2, half_id == kb ? own_scale[u] : peer_scale[u]);
          const __half2 scale2 = __low2half2(sb);
          const __half2 bias2 = __high2half2(sb);
          const uint4 codes = own_codes[u];
          const std::uint32_t words[4] = {codes.x, codes.y, codes.z, codes.w};
          const std::uint32_t high =
              kQ5K ? ((half_id == kb ? own_high[u] : peer_high[u]) >>
                      (16U * half_id))
                   : 0U;
          __half2 h[8];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            std::uint32_t nib = (words[i] >> (4U * kb)) & 0x0F0F0F0FU;
            if constexpr (kQ5K)
              nib |= SpreadHighBits((high >> (4 * i)) & 0xFU);
            CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
          v16h own;
          __builtin_memcpy(&own, &h[0], 32);
          const v8u packed = __builtin_bit_cast(v8u, own);
          v8u peer;
#pragma unroll
          for (int i = 0; i < 8; ++i)
            peer[i] = XorLane(packed[i], 16);
          a_lo[u] = __builtin_bit_cast(v16h, half_id == 0 ? packed : peer);
          a_hi[u] = __builtin_bit_cast(v16h, half_id == 1 ? packed : peer);
        }
      } else {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          const int row = (wave_id * 16) + (u * 128) + sub_lane;
          // Q5_1 block kb of the row: d | m, the high-bit word, 16 codes.
          uint2 q5_head{};
          uint2 q5_lo{};
          uint2 q5_hi{};
          std::uint32_t scale_bias;
          if constexpr (kQ5) {
            const std::uint8_t* blk = lds + (row * kQ5Bytes) + (kb * 24);
            q5_head = *reinterpret_cast<const uint2*>(blk);
            q5_lo = *reinterpret_cast<const uint2*>(blk + 8);
            q5_hi = *reinterpret_cast<const uint2*>(blk + 16);
            scale_bias = r_block + row < m_i ? q5_head.x : 0U;
          } else {
            scale_bias = s_scale[(kb * BM) + row];
          }
          const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
          const __half2 scale2 = __low2half2(sb);
          const __half2 bias2 = __high2half2(sb);
          std::uint32_t nib[8];
          if constexpr (kQ8Like) {
            // Q8_0: the block's 32 signed bytes are chunks 2 kb and 2 kb + 1;
            // flipping the sign bit carries q + 128, which the 1152 magic
            // takes back out.
            const uint4 c0 = s_codes[swizzle(row, 2 * kb)];
            const uint4 c1 = s_codes[swizzle(row, (2 * kb) + 1)];
            const std::uint32_t words[8] = {c0.x, c0.y, c0.z, c0.w,
                                            c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              nib[i] = words[i] ^ 0x80808080U;
            }
          } else if constexpr (kQ5) {
            // Q5_1: elements 0-15 take the low nibbles of the 16 code
            // bytes, 16-31 the high, plus bit j of the high-bit word.
            const std::uint32_t high = q5_head.y;
            const std::uint32_t words[4] = {q5_lo.x, q5_lo.y, q5_hi.x, q5_hi.y};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
              nib[i] = (words[i] & 0x0F0F0F0FU) |
                       SpreadHighBits((high >> (4 * i)) & 0xFU);
              nib[4 + i] = ((words[i] >> 4U) & 0x0F0F0F0FU) |
                           SpreadHighBits((high >> (16 + 4 * i)) & 0xFU);
            }
          } else {
            // Q4_K / Q5_K: elements 0-15 of K block kb0 + kb are the low
            // (kb = 0) or high (kb = 1) nibbles of chunk 0, elements 16-31
            // of chunk 1; Q5_K adds bit j of the staged high-bit word.
            const unsigned shift = 4U * static_cast<unsigned>(kb);
            const std::uint32_t words[8] = {
                raw[u][0].x, raw[u][0].y, raw[u][0].z, raw[u][0].w,
                raw[u][1].x, raw[u][1].y, raw[u][1].z, raw[u][1].w};
            const std::uint32_t high = kQ5K ? s_high[(kb * BM) + row] : 0U;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              nib[i] = (words[i] >> shift) & 0x0F0F0F0FU;
              if constexpr (kQ5K) {
                nib[i] |= SpreadHighBits((high >> (4 * i)) & 0xFU);
              }
            }
          }
          __half2 h[16];
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            CodesToHalves(nib[i], magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
          }
          __builtin_memcpy(&a_lo[u], &h[0], 32);
          __builtin_memcpy(&a_hi[u], &h[8], 32);
        }
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        if constexpr (kPair || ((kQ5 || kQ8Like) && BN >= 48)) {
          // Keep one token tile's LDS fragments live at a time. Hoisting
          // all eight tiles spills registers and defeats the wider tile's
          // reuse of each weight decode. This is a compiler barrier only.
          asm volatile("" ::: "memory");
        }
        // A short expert bucket has no output in the remaining token
        // tiles, so omit their WMMA work.
        if constexpr ((kPair || ((kQ5 || kQ8Like) && BN >= 48)) &&
                      kTokTiles > 1) {
          if (j >= live_tok_tiles)
            continue;
        }
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          b[q] = frag[q * kActStride];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
          acc[u][j] = Wmma(a_lo[u], b_lo, acc[u][j]);
          acc[u][j] = Wmma(a_hi[u], b_hi, acc[u][j]);
        }
      }
    }
  };

  const auto run_stage = [&](int kb0, int next_group) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK, next_group);
    }
    compute_stage();
    __syncthreads();
  };
  fetch_stage(0, 0);
  if constexpr (kPair) {
    // K-quant launchers require complete 256-element blocks. Expose their
    // four stages so cached code selection and scale shifts are constant.
    for (int kb0 = 0; kb0 < num_kb; kb0 += 8) {
      run_stage(kb0, 1);
      run_stage(kb0 + 2, 2);
      run_stage(kb0 + 4, 3);
      run_stage(kb0 + 6, 0);
    }
  } else {
    for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
      run_stage(kb0, 0);
    }
  }

  if constexpr (kPair) {
    // A tile has eight gate rows followed by their matching up rows. Each
    // lane's two projections stay in registers through SwiGLU. Stage all
    // F16 results once so stores cover the full 64-column output row; two
    // padding halves distribute the producer writes across LDS banks.
    constexpr int kPairStride = kRows + 2;
    static_assert(BN * kPairStride * sizeof(__half) <= kLdsBytes);
    __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
      if (j >= live_tok_tiles)
        continue;
#pragma unroll
      for (int l = 0; l < 4; ++l) {
        float product = acc[0][j][l + 4] * acc[0][j][l];
        asm volatile("" : "+v"(product));
        float value = product * SigmoidF(acc[0][j][l]);
        asm volatile("" : "+v"(value));
        scratch[(j * 16 + sub_lane) * kPairStride + wave_id * 8 + 2 * l +
                half_id] = __float2half(value);
      }
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < BN * kRows / (2 * 256); ++unit) {
      const int flat = (unit * 256 + tid) * 2;
      const int t = t_local + flat / kRows;
      const int r = r_block + flat % kRows;
      if (t < bucket_rows && r < m_i) {
        const std::int32_t dst = rows_out[bucket_begin + t];
        if (dst >= 0) {
          const auto offset = static_cast<std::size_t>(dst) * m + r;
          const int src = (flat / kRows) * kPairStride + flat % kRows;
          if (m % 2 == 0 && r + 1 < m_i) {
            *reinterpret_cast<__half2*>(out_half + offset) =
                *reinterpret_cast<const __half2*>(scratch + src);
          } else {
            out_half[offset] = scratch[src];
            if (r + 1 < m_i)
              out_half[offset + 1] = scratch[src + 1];
          }
        }
      }
    }
    return;
  }

  // One wave writes a complete 128-byte line of F16 output. Padding the
  // shared row by two floats also makes the accumulator scatter conflict-free.
  // Narrow buckets keep the lighter wave-local epilogue below.
  if constexpr (BN >= 48) {
    static_assert(kLdsBytes >= 16 * (BM + 2) * sizeof(float));
    if (out_half != nullptr) {
      constexpr unsigned stride = BM + 2;
      float* scratch = reinterpret_cast<float*>(lds);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
        for (int u = 0; u < kWaveRowTiles; ++u) {
#pragma unroll
          for (int l = 0; l < 8; ++l)
            scratch[sub_lane * stride + wave_id * 16 + u * 128 + 2 * l +
                    half_id] = acc[u][j][l];
        }
        __syncthreads();
#pragma unroll
        for (int round = 0; round < 16 * BM / (256 * 2); ++round) {
          const unsigned flat = (round * 256 + tid) * 2;
          const unsigned tr = flat / BM, row = flat % BM;
          const unsigned t = t_local + j * 16 + tr, r = r_block + row;
          if (t < unsigned(bucket_rows) && r < m) {
            const int dst = rows_out[bucket_begin + t];
            if (dst >= 0) {
              float2 v =
                  *reinterpret_cast<const float2*>(scratch + tr * stride + row);
              const size_t o = size_t(dst) * m + r;
              if (swiglu_gate != nullptr) {
                v.x *= SiluF(swiglu_gate[o]);
                if (r + 1 < m)
                  v.y *= SiluF(swiglu_gate[o + 1]);
              }
              if (m % 2 == 0 && r + 1 < m)
                *reinterpret_cast<__half2*>(out_half + o) =
                    __floats2half2_rn(v.x, v.y);
              else {
                out_half[o] = __float2half(v.x);
                if (r + 1 < m)
                  out_half[o + 1] = __float2half(v.y);
              }
            }
          }
        }
        __syncthreads();
      }
      return;
    }
  }
  // Transpose each 16x16 tile through LDS, then scatter the 16 rows of each
  // token to its output row.
  float* tile_scratch = reinterpret_cast<float*>(lds) + (wave_id * 256);
#pragma unroll
  for (int u = 0; u < kWaveRowTiles; ++u) {
    const int r0 = r_block + (wave_id * 16) + (u * 128);
#pragma unroll
    for (int j = 0; j < kTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * 16) + (2 * l) + half_id] = acc[u][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const int t0 = t_local + (j * 16);
#pragma unroll
      for (int s = 0; s < 8; ++s) {
        const int flat = (s * 32) + lane_id;
        const int t = t0 + (flat >> 4);
        const int r = r0 + (flat & 15);
        if (t < bucket_rows && r < m_i) {
          const std::int32_t dst = rows_out[bucket_begin + t];
          if (dst >= 0) {
            const std::size_t o = (static_cast<std::size_t>(dst) * m) +
                                  static_cast<std::size_t>(r);
            float v = tile_scratch[flat];
            if (out_half != nullptr) {
              out_half[o] = __float2half(
                  swiglu_gate != nullptr ? v * SiluF(swiglu_gate[o]) : v);
            } else {
              out[o] = v;
            }
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

/// Compacts the routed assignments by expert with 16-row padded buckets.
/// One block: exclusive scan of the padded counts into pad_bounds[0..E].
__global__ void RoutedPadBoundsKernel(const std::uint32_t* __restrict__ counts,
                                      std::int32_t* __restrict__ pad_bounds,
                                      std::int32_t* __restrict__ cursors,
                                      std::int32_t* __restrict__ rows_token,
                                      std::int32_t* __restrict__ rows_slot,
                                      std::uint32_t n_experts) {
  __shared__ std::int32_t padded[1024];
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    padded[e] = static_cast<std::int32_t>((counts[e] + 15u) / 16u * 16u);
    cursors[e] = 0;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    std::int32_t running = 0;
    for (std::uint32_t e = 0; e < n_experts; ++e) {
      pad_bounds[e] = running;
      running += padded[e];
    }
    pad_bounds[n_experts] = running;
  }
  __syncthreads();
  // Scatter overwrites every occupied row. Only the padding can retain a
  // previous batch's assignments; clear it while the bucket bounds are hot.
  for (std::uint32_t e = threadIdx.x; e < n_experts; e += blockDim.x) {
    for (std::uint32_t row = counts[e];
         row < static_cast<std::uint32_t>(padded[e]); ++row) {
      const auto at = pad_bounds[e] + row;
      rows_token[at] = -1;
      rows_slot[at] = -1;
    }
  }
}

/// rows_token[c] / rows_slot[c] for every routed (token, slot); the order
/// inside a bucket is whatever the atomics produce, which changes nothing:
/// every output row is computed from its own inputs only.
__global__ void RoutedScatterKernel(const std::int32_t* __restrict__ ids,
                                    const std::int32_t* __restrict__ pad_bounds,
                                    std::int32_t* __restrict__ cursors,
                                    std::int32_t* __restrict__ rows_token,
                                    std::int32_t* __restrict__ rows_slot,
                                    std::uint32_t slots, std::uint32_t k) {
  const std::uint32_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  if (slot >= slots) {
    return;
  }
  const std::int32_t e = ids[slot];
  if (e < 0) {
    return;
  }
  const std::int32_t c = pad_bounds[e] + atomicAdd(&cursors[e], 1);
  rows_token[c] = static_cast<std::int32_t>(slot / k);
  rows_slot[c] = static_cast<std::int32_t>(slot);
}

// grid (ceil(m / 128), tiles): `tiles[y]` is expert | (128-token tile << 16).
template<WeightType kType>
__launch_bounds__(256) __global__
    void RoutedDownF16Kernel(const void* __restrict__ w,
                             const __half* __restrict__ x,
                             const std::int32_t* __restrict__ tiles,
                             const std::int32_t* __restrict__ pad_bounds,
                             const std::int32_t* __restrict__ rows_in,
                             const std::int32_t* __restrict__ rows_out,
                             __half* __restrict__ out, std::size_t m,
                             std::size_t k) {
  constexpr int BN = 128;
  constexpr int BK = 2;  // K32 blocks per stage
  constexpr int kTokTiles = BN / 16;
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  // Q5_K: 256-element superblocks (header, high bits, codes), decoded per
  // K32 block as RoutedF16GEMMKernel does.
  constexpr bool kQ5K = kType == WeightType::kQ5_K;
  constexpr bool kQ6K = kType == WeightType::kQ6_K;
  constexpr int kBlockBytes = kQ5 ? 24 : 34;
  // Activation stage: [kb][16-element quarter][token][16 B], as in
  // RoutedF16GEMMKernel, one padding slot per quarter plane.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // Epilogue: half the tile's F16 results at a time, rows padded to keep
  // 16-byte alignment and spread the 2-byte writes across banks.
  constexpr int kOutStride = 128 + 8;
  constexpr int kEpiTokens = 64;
  constexpr int kEpiBytes = kEpiTokens * kOutStride * 2;
  constexpr int kLdsBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = kQ6K   ? (k / 256) * kQ6KBlockBytes
                                : kQ5K ? (k / 256) * kQ5KBlockBytes
                                       : (k / 32) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * 128;
  // The K16 half this lane decodes: lo where the WMMA reads A, hi in the
  // partner lane.
  const int f_c = half_id ^ (sub_lane & 1);
  const int row = r_block + (wave_id * 16) + sub_lane;
  const bool row_live = row < m_i;
  const std::uint8_t* w_row =
      static_cast<const std::uint8_t*>(w) +
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
          row_bytes;

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token; four per thread.
  constexpr int kActFetch = BN * BK * 4 / 256;
  const __half* a_src[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * 256);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                        : nullptr;
    a_slot[i] = (sub * kActStride) + t;
  }

  // Raw weights (scale word and 16 code bytes per K32 block) in two sets:
  // a stage computes from one while the next stage loads into the other.
  // Activations pass through registers into LDS before each stage.
  uint4 w_codes[2][BK];
  std::uint32_t w_head[2][BK];  ///< Q8_0: d; Q5_1: d | m; Q5_K: scale | bias
  std::uint32_t w_high[2][BK];  ///< Q5_1: the block's high-bit word; Q5_K:
                                ///< this lane's half, as Q5_1's half
  // Padding tokens keep whatever their slots held: their columns are never
  // stored, and WMMA columns do not mix.
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);
  const auto fetch_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int b = 0; b < BK; ++b) {
      if constexpr (kQ6K) {
        const int kb = kb0 + b;
        const int sb32 = kb % 8;
        const int half = sb32 >> 2;
        const int seg = sb32 & 3;
        const std::uint8_t* sb =
            w_row + static_cast<std::size_t>(kb / 8) * kQ6KBlockBytes;
        const std::uint8_t* ql_ptr =
            sb + (half * 64) + ((seg & 1) * 32) + (f_c * 16);
        const std::uint8_t* qh_ptr = sb + 128 + (half * 32) + (f_c * 16);
        uint4 ql_v;
        uint4 qh_v;
        __builtin_memcpy(&ql_v, ql_ptr, 16);
        __builtin_memcpy(&qh_v, qh_ptr, 16);
        const unsigned nib_shift = (seg & 2) ? 4U : 0U;
        const unsigned qh_shift = static_cast<unsigned>(seg) * 2U;
        const std::uint32_t ql_w[4] = {ql_v.x, ql_v.y, ql_v.z, ql_v.w};
        const std::uint32_t qh_w[4] = {qh_v.x, qh_v.y, qh_v.z, qh_v.w};
        std::uint32_t c_w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t lo4 = (ql_w[i] >> nib_shift) & 0x0F0F0F0FU;
          const std::uint32_t hi2 = ((qh_w[i] >> qh_shift) & 0x03030303U) << 4U;
          c_w[i] = lo4 | hi2;
        }
        w_codes[S][b] = make_uint4(c_w[0], c_w[1], c_w[2], c_w[3]);
        std::uint16_t d_bits = 0;
        __builtin_memcpy(&d_bits, sb + 208, 2);
        const __half d_h = __builtin_bit_cast(__half, d_bits);
        const int sc_i8 = static_cast<const std::int8_t*>(
            static_cast<const void*>(sb + 192))[half * 8 + seg * 2 + f_c];
        const float scale =
            row_live ? __half2float(d_h) * static_cast<float>(sc_i8) : 0.0F;
        w_head[S][b] =
            __builtin_bit_cast(std::uint32_t, __floats2half2_rn(scale, 0.0F));
        continue;
      }
      if constexpr (kQ5K) {
        // Superblock: d, dmin, 12 scale/min bytes | 32 high-bit bytes |
        // 128 code bytes, two K32 blocks per 32 bytes (low, high nibbles).
        const int kb = kb0 + b;
        const int sb32 = kb % 8;
        const auto* sb = reinterpret_cast<const uint4*>(
            w_row + static_cast<std::size_t>(kb / 8) * kQ5KBlockBytes);
        const uint4 h = sb[0];
        const uint4 qh = sb[1 + f_c];
        const uint4 codes = sb[3 + (sb32 / 2) * 2 + f_c];
        const unsigned shift = 8U * (static_cast<unsigned>(sb32) & 3U);
        const std::uint32_t scale_byte = h.y >> shift;
        const std::uint32_t min_byte = h.z >> shift;
        std::uint32_t sc;
        std::uint32_t mn;
        if (sb32 < 4) {
          sc = scale_byte & 0x3FU;
          mn = min_byte & 0x3FU;
        } else {
          const std::uint32_t packed = h.w >> shift;
          sc = (packed & 0x0FU) | ((scale_byte & 0xC0U) >> 2U);
          mn = ((packed >> 4U) & 0x0FU) | ((min_byte & 0xC0U) >> 2U);
        }
        const __half2 dm = __builtin_bit_cast(__half2, h.x);
        const float scale =
            row_live ? __low2float(dm) * static_cast<float>(sc) : 0.0F;
        const float offset =
            row_live ? __high2float(dm) * static_cast<float>(mn) : 0.0F;
        w_head[S][b] = __builtin_bit_cast(std::uint32_t,
                                          __floats2half2_rn(scale, -offset));
        const std::uint32_t qhw[4] = {qh.x, qh.y, qh.z, qh.w};
        std::uint32_t high = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          high |= GatherBit(qhw[i], sb32) << (4 * i);
        // Nibble select folded in: codes keep only this block's nibbles.
        const unsigned nib_shift = 4U * (static_cast<unsigned>(sb32) & 1U);
        w_high[S][b] = high;
        w_codes[S][b] = make_uint4((codes.x >> nib_shift) & 0x0F0F0F0FU,
                                   (codes.y >> nib_shift) & 0x0F0F0F0FU,
                                   (codes.z >> nib_shift) & 0x0F0F0F0FU,
                                   (codes.w >> nib_shift) & 0x0F0F0F0FU);
        continue;
      }
      const std::uint8_t* blk = w_row + ((kb0 + b) * kBlockBytes);
      if constexpr (kQ5) {
        const uint2 head = *reinterpret_cast<const uint2*>(blk);
        w_head[S][b] = head.x;
        w_high[S][b] = head.y;
        w_codes[S][b] = *reinterpret_cast<const uint4*>(blk + 8);
      } else {
        w_head[S][b] = *reinterpret_cast<const std::uint16_t*>(blk);
        __builtin_memcpy(&w_codes[S][b], blk + 2 + (16 * f_c), 16);
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if (a_src[i] != nullptr)
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
    }
  };

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  constexpr float kMagic =
      kQ6K ? -1056.0F : (kQ5 || kQ5K ? -1024.0F : -1152.0F);
  const __half2 magic = __floats2half2_rn(kMagic, kMagic);
  const auto compute_stage = [&]<int S>() {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      // This lane's K16 half of the row's block, as RoutedF16GEMMKernel
      // forms it: (scale, bias) = (d, 0) for Q8_0, (d, m) for Q5_1.
      const std::uint32_t scale_bias =
          kQ5 || kQ5K || kQ6K ? w_head[S][kb] : (row_live ? w_head[S][kb] : 0U);
      const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
      const __half2 scale2 = __low2half2(sb);
      const __half2 bias2 = __high2half2(sb);
      const uint4 c = w_codes[S][kb];
      const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
      __half2 h[8];
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        std::uint32_t nib;
        if constexpr (kQ5) {
          nib = ((words[i] >> (4U * f_c)) & 0x0F0F0F0FU) |
                SpreadHighBits((w_high[S][kb] >> (16 * f_c + 4 * i)) & 0xFU);
        } else if constexpr (kQ5K) {
          nib = words[i] | SpreadHighBits((w_high[S][kb] >> (4 * i)) & 0xFU);
        } else if constexpr (kQ6K) {
          nib = words[i];
        } else {
          nib = words[i] ^ 0x80808080U;
        }
        CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
      }
      using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
      v8u own;
      __builtin_memcpy(&own, &h[0], 32);
      v8u peer;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        peer[i] = SwapHalves(own[i]);
      const v16h a_lo = __builtin_bit_cast(v16h, own);
      const v16h a_hi = __builtin_bit_cast(v16h, peer);
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        acc[j] = Wmma(a_lo, b_lo, acc[j]);
        acc[j] = Wmma(a_hi, b_hi, acc[j]);
      }
    }
  };

  const auto run_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
    __syncthreads();
    if (kb0 + BK < num_kb)
      fetch_stage.template operator()<1 - S>(kb0 + BK);
    compute_stage.template operator()<S>();
    __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
    run_stage.template operator()<0>(kb0);
    if (kb0 + BK < num_kb)
      run_stage.template operator()<1>(kb0 + BK);
  }

  // Lane (token n, rows 2i + half) holds acc[j][i]: stage F16 values per
  // half tile, then store each token's 128 rows as 16-byte chunks.
  __half* scratch = reinterpret_cast<__half*>(lds);
#pragma unroll
  for (int part = 0; part < BN / kEpiTokens; ++part) {
    if (part * (kEpiTokens / 16) >= live_tok_tiles)
      break;
    if (part > 0)
      __syncthreads();
#pragma unroll
    for (int jj = 0; jj < kEpiTokens / 16; ++jj) {
      const int j = part * (kEpiTokens / 16) + jj;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        scratch[((jj * 16) + sub_lane) * kOutStride + (wave_id * 16) + (2 * i) +
                half_id] = __float2half(acc[j][i]);
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < kEpiTokens * 16 / 256; ++unit) {
      const int flat = (unit * 256) + tid;
      const int tr = flat / 16;
      const int chunk = flat % 16;
      const int t = t_local + (part * kEpiTokens) + tr;
      const int r = r_block + (chunk * 8);
      if (t >= bucket_rows || r >= m_i)
        continue;
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst < 0)
        continue;
      const __half* src = scratch + (tr * kOutStride) + (chunk * 8);
      __half* o = out + (static_cast<std::size_t>(dst) * m) + r;
      if (m % 8 == 0) {
        *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(src);
      } else {
        for (int e = 0; e < 8 && r + e < m_i; ++e)
          o[e] = src[e];
      }
    }
  }
}

}  // namespace

std::size_t RoutedCompactRows(std::size_t slots, std::size_t n_experts) {
  return slots + (n_experts * (kRoutedTileTokens - 1));
}
void RoutedCompact(const std::int32_t* ids, const std::uint32_t* counts,
                   std::int32_t* pad_bounds, std::int32_t* cursors,
                   std::int32_t* rows_token, std::int32_t* rows_slot,
                   std::uint32_t n_tokens, std::uint32_t k,
                   std::uint32_t n_experts, hipStream_t stream) {
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(RoutedPadBoundsKernel, dim3(1), dim3(1024), 0, stream,
                     counts, pad_bounds, cursors, rows_token, rows_slot,
                     n_experts);
  hipLaunchKernelGGL(RoutedScatterKernel, dim3(Blocks(slots)), dim3(kThreads),
                     0, stream, ids, pad_bounds, cursors, rows_token, rows_slot,
                     static_cast<std::uint32_t>(slots), k);
}
template<int BN>
bool LaunchRoutedF16(const void* w, WeightType type, const __half* x,
                     const std::int32_t* tiles, std::uint32_t n_tiles,
                     const std::int32_t* pad_bounds,
                     const std::int32_t* rows_in, const std::int32_t* rows_out,
                     const float* swiglu_gate, float* out, __half* out_half,
                     std::size_t m, std::size_t k, hipStream_t stream) {
  constexpr int kBM = 128;
  constexpr int kBK = 2;
  const dim3 grid(static_cast<unsigned int>((m + kBM - 1) / kBM), n_tiles);
  switch (type) {
    case WeightType::kQ4_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ4_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    case WeightType::kQ5_1:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ5_1, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr);
      return true;
    case WeightType::kQ8_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ8_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr);
      return true;
    case WeightType::kQ4_0:
      hipLaunchKernelGGL((RoutedF16GEMMKernel<WeightType::kQ4_0, kBM, BN, kBK>),
                         grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, swiglu_gate, out,
                         out_half, m, k, nullptr);
      return true;
    case WeightType::kQ4_0_ROCMFP4_FAST:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0_ROCMFP4_FAST, kBM, BN, kBK>),
          grid, dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
          rows_out, swiglu_gate, out, out_half, m, k, nullptr);
      return true;
    case WeightType::kMXFP4:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kMXFP4, kBM, BN, kBK>), grid,
          dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in, rows_out,
          swiglu_gate, out, out_half, m, k, nullptr);
      return true;
    case WeightType::kQ5_K:
      if constexpr (BN > 48) {
        return false;
      } else {
        hipLaunchKernelGGL(
            (RoutedF16GEMMKernel<WeightType::kQ5_K, kBM, BN, kBK>), grid,
            dim3(kThreads), 0, stream, w, x, tiles, pad_bounds, rows_in,
            rows_out, swiglu_gate, out, out_half, m, k, nullptr);
        return true;
      }
    default:
      return false;
  }
}
bool RoutedF16Gemm(const void* w, WeightType type, const __half* x,
                   const std::int32_t* tiles, std::uint32_t n_tiles,
                   std::uint32_t tile_rows, const std::int32_t* pad_bounds,
                   const std::int32_t* rows_in, const std::int32_t* rows_out,
                   const float* swiglu_gate, float* out, __half* out_half,
                   std::size_t m, std::size_t k, hipStream_t stream) {
  const std::size_t block_elems =
      (type == WeightType::kQ4_K || type == WeightType::kQ5_K ||
       type == WeightType::kQ6_K)
          ? 256
          : 64;
  if (m == 0 || k == 0 || k % block_elems != 0 || n_tiles == 0 ||
      (out_half == nullptr) == (out == nullptr)) {
    return false;
  }
  switch (tile_rows) {
    case 16:
      return LaunchRoutedF16<16>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 48:
      return LaunchRoutedF16<48>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 64:
      return LaunchRoutedF16<64>(w, type, x, tiles, n_tiles, pad_bounds,
                                 rows_in, rows_out, swiglu_gate, out, out_half,
                                 m, k, stream);
    case 128: {
      if (out_half == nullptr || swiglu_gate != nullptr)
        return false;
      const dim3 grid(static_cast<unsigned int>((m + 127) / 128), n_tiles);
      const auto kernel =
          type == WeightType::kQ5_1   ? RoutedDownF16Kernel<WeightType::kQ5_1>
          : type == WeightType::kQ8_0 ? RoutedDownF16Kernel<WeightType::kQ8_0>
          : type == WeightType::kQ5_K ? RoutedDownF16Kernel<WeightType::kQ5_K>
          : type == WeightType::kQ6_K ? RoutedDownF16Kernel<WeightType::kQ6_K>
                                      : nullptr;
      if (kernel == nullptr)
        return false;
      hipLaunchKernelGGL(kernel, grid, dim3(kThreads), 0, stream, w, x, tiles,
                         pad_bounds, rows_in, rows_out, out_half, m, k);
      return true;
    }
    default:
      return false;
  }
}
bool RoutedGatedF16Gemm(const void* gate, const void* up, WeightType type,
                        const __half* x, const std::int32_t* tiles,
                        std::uint32_t n_tiles, const std::int32_t* pad_bounds,
                        const std::int32_t* rows_in,
                        const std::int32_t* rows_out, __half* out,
                        std::size_t m, std::size_t k, hipStream_t stream) {
  // 128-token tiles decode each expert's weights once per wide bucket; in
  // prefill they also beat narrower tiles on short buckets.
  constexpr int BN = 128;
  if (m == 0 || k == 0 || k % 256 != 0 || n_tiles == 0 || out == nullptr) {
    return false;
  }
  const dim3 grid(static_cast<unsigned int>((m + 63) / 64), n_tiles);
  switch (type) {
    case WeightType::kQ4_0:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_0, 128, BN, 2, true>), grid,
          dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up);
      return true;
    case WeightType::kQ4_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ4_K, 128, BN, 2, true>), grid,
          dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up);
      return true;
    case WeightType::kQ5_K:
      hipLaunchKernelGGL(
          (RoutedF16GEMMKernel<WeightType::kQ5_K, 128, BN, 2, true>), grid,
          dim3(kThreads), 0, stream, gate, x, tiles, pad_bounds, rows_in,
          rows_out, nullptr, nullptr, out, m, k, up);
      return true;
    default:
      return false;
  }
}
__global__ void RequantQ8ToQ4_1Kernel(const Q8_0Block* __restrict__ src,
                                      Q4_1Block* __restrict__ dst,
                                      std::size_t blocks) {
  const std::size_t b = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const Q8_0Block in = src[b];
  const float scale = __half2float(in.d);
  float x[32];
  float lo = INFINITY;
  float hi = -INFINITY;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    x[j] = scale * static_cast<float>(in.qs[j]);
    lo = fminf(lo, x[j]);
    hi = fmaxf(hi, x[j]);
  }
  const float d = (hi - lo) / 15.0F;
  const float inv = d != 0.0F ? 1.0F / d : 0.0F;
  Q4_1Block out;
  out.d = __float2half(d);
  out.m = __float2half(lo);
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const auto q0 = static_cast<std::uint32_t>((x[j] - lo) * inv + 0.5F);
    const auto q1 = static_cast<std::uint32_t>((x[j + 16] - lo) * inv + 0.5F);
    out.qs[j] = static_cast<std::uint8_t>((q0 & 0x0FU) | ((q1 & 0x0FU) << 4U));
  }
  dst[b] = out;
}
bool RequantQ8_0ToQ4_1(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream) {
  if (blocks == 0) {
    return false;
  }
  hipLaunchKernelGGL(
      RequantQ8ToQ4_1Kernel, dim3(Blocks(blocks)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(src), static_cast<Q4_1Block*>(dst), blocks);
  return hipGetLastError() == hipSuccess;
}
__global__ void RequantQ8ToQ5_1Kernel(const Q8_0Block* __restrict__ src,
                                      Q5_1Block* __restrict__ dst,
                                      std::size_t blocks) {
  const std::size_t b = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (b >= blocks) {
    return;
  }
  const Q8_0Block in = src[b];
  const float scale = __half2float(in.d);
  float x[32];
  float lo = INFINITY;
  float hi = -INFINITY;
#pragma unroll
  for (int j = 0; j < 32; ++j) {
    x[j] = scale * static_cast<float>(in.qs[j]);
    lo = fminf(lo, x[j]);
    hi = fmaxf(hi, x[j]);
  }
  const float d = (hi - lo) / 31.0F;
  const float inv = d != 0.0F ? 1.0F / d : 0.0F;
  Q5_1Block out;
  out.d = __float2half(d);
  out.m = __float2half(lo);
  out.qh = 0;
#pragma unroll
  for (int j = 0; j < 16; ++j) {
    const auto q0 = static_cast<std::uint32_t>((x[j] - lo) * inv + 0.5F);
    const auto q1 = static_cast<std::uint32_t>((x[j + 16] - lo) * inv + 0.5F);
    out.qs[j] = static_cast<std::uint8_t>((q0 & 0x0FU) | ((q1 & 0x0FU) << 4U));
    out.qh |= ((q0 & 0x10U) >> 4U) << j;
    out.qh |= ((q1 & 0x10U) >> 4U) << (j + 16);
  }
  dst[b] = out;
}
bool RequantQ8_0ToQ5_1(const void* src, void* dst, std::size_t blocks,
                       hipStream_t stream) {
  if (blocks == 0) {
    return false;
  }
  hipLaunchKernelGGL(
      RequantQ8ToQ5_1Kernel, dim3(Blocks(blocks)), dim3(kThreads), 0, stream,
      static_cast<const Q8_0Block*>(src), static_cast<Q5_1Block*>(dst), blocks);
  return hipGetLastError() == hipSuccess;
}
__global__ void ExpertCountsKernel(const std::int32_t* ids,
                                   std::uint32_t* counts, std::size_t slots) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < slots && ids[i] >= 0) {
    atomicAdd(counts + ids[i], 1u);
  }
}
void RouterTopK(const float* logits, std::uint32_t stride, std::int32_t* ids,
                float* weights, std::uint32_t n_tokens, std::uint32_t n_experts,
                std::uint32_t k, hipStream_t stream) {
  if (n_experts <= 512) {
    hipLaunchKernelGGL((RouterTopKKernel<512>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  } else {
    hipLaunchKernelGGL((RouterTopKKernel<1024>), dim3(n_tokens), dim3(kThreads),
                       0, stream, logits, stride, ids, weights, n_experts, k);
  }
}

/// Tokens [first, batch) of a W8A8 GEMM with W8A8BlockedWmmaGEMMKernel's
/// arithmetic, one wave per output: lanes form the exact integer dot and
/// dx * c of every 32-wide K block, then the K blocks' FMAs run in order
/// through lane reads. A few tokens past the last full 128-token tile
/// otherwise cost the tiled kernel a second wave of blocks.
template<bool kHcDown>
__launch_bounds__(256) __global__ void W8A8TailKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t first, std::size_t m, std::size_t k) {
  constexpr int kMaxSteps = kW8A8TailMaxK / 32 / 32;
  const std::size_t row =
      (static_cast<std::size_t>(blockIdx.x) * 8) + (threadIdx.x >> 5u);
  const std::size_t tok = first + blockIdx.y;
  const int lane = static_cast<int>(threadIdx.x & 31u);
  if (row >= m) {
    return;
  }
  const int num_kb = static_cast<int>(k / 32);
  const auto* w_row = static_cast<const Q8_0Block*>(w) + (row * num_kb);
  const std::size_t tl = tok % kQ8ActTileTokens;
  float t[kMaxSteps];
  float dw[kMaxSteps];
#pragma unroll
  for (int s = 0; s < kMaxSteps; ++s) {
    const int kb = (s * 32) + lane;
    t[s] = 0.0F;
    dw[s] = 0.0F;
    if (kb < num_kb) {
      const Q8_0Block& blk = w_row[kb];
      int qs[8];
      __builtin_memcpy(qs, blk.qs, sizeof(qs));
      const auto* tile =
          static_cast<const std::int8_t*>(x_blocks) +
          ((((tok / kQ8ActTileTokens) * num_kb) + kb) * kQ8ActTileBytes);
      const auto lo = *reinterpret_cast<const int4*>(tile + (tl * 16));
      const auto hi = *reinterpret_cast<const int4*>(tile + 256 + (tl * 16));
      const int xs[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      int c = 0;
#pragma unroll
      for (int q = 0; q < 8; ++q) {
        c = __builtin_amdgcn_sudot4(true, qs[q], true, xs[q], c, false);
      }
      const float dx = *reinterpret_cast<const float*>(
          tile + kQ8ActScaleOffset + (tl * sizeof(float)));
      t[s] = __fmul_rn(dx, static_cast<float>(c));
      dw[s] = __half2float(blk.d);
    }
  }
  float acc = Materialize(0.0F);
#pragma unroll
  for (int s = 0; s < kMaxSteps; ++s) {
#pragma unroll
    for (int l = 0; l < 32; ++l) {
      if ((s * 32) + l < num_kb) {
        const float ts = __builtin_bit_cast(
            float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, t[s]), l));
        const float ws = __builtin_bit_cast(
            float,
            __builtin_amdgcn_readlane(__builtin_bit_cast(int, dw[s]), l));
        acc = __fmaf_rn(ts, ws, acc);
      }
    }
  }
  if (lane == 0) {
    if constexpr (kHcDown) {
      y[(tok * m) + row] = __float2half_rn(HcScaledSilu(acc));
    } else {
      y[(tok * m) + row] = acc;
    }
  }
}
std::size_t W8A8TailSplit(std::size_t batch, std::size_t k) {
  const std::size_t tail = batch % 128;
  return batch > 128 && tail != 0 && tail <= kW8A8TailMaxTokens &&
                 k <= kW8A8TailMaxK
             ? batch - tail
             : batch;
}
template<bool kHcDown>
void LaunchW8A8Tail(const void* w, const void* x_tiled,
                    std::conditional_t<kHcDown, __half, float>* out,
                    std::size_t first, std::size_t batch, std::size_t m,
                    std::size_t k, hipStream_t stream) {
  if (first < batch) {
    hipLaunchKernelGGL(W8A8TailKernel<kHcDown>,
                       dim3(static_cast<unsigned>((m + 7) / 8),
                            static_cast<unsigned>(batch - first)),
                       dim3(kThreads), 0, stream, w, x_tiled, out, first, m, k);
  }
}
bool HcDownF16Gemm(const void* w, const void* x_tiled, __half* out,
                   std::uint32_t n_tokens, hipStream_t stream,
                   std::uint32_t rank, std::uint32_t hc_dim) {
  if (n_tokens < 96 || w == nullptr || x_tiled == nullptr || out == nullptr ||
      rank == 0 || rank % 64 != 0 || hc_dim == 0 || hc_dim % 32 != 0)
    return false;
  const std::size_t tiled = W8A8TailSplit(n_tokens, hc_dim);
  hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64, 128, 4, 2, 4, true>),
                     dim3((tiled + 127) / 128, rank / 64), dim3(kThreads), 0,
                     stream, w, x_tiled, out, tiled, rank, hc_dim);
  LaunchW8A8Tail<true>(w, x_tiled, out, tiled, n_tokens, rank, hc_dim, stream);
  return true;
}
bool W8A8Gemm(const void* w, const void* x_tiled, float* out, std::size_t batch,
              std::size_t m, std::size_t k, hipStream_t stream) {
  if (m == 0 || k == 0 || batch == 0 || k % 32 != 0) {
    return false;
  }
  // Qwen's wave64 matrix kernel with four row groups improves the model's
  // large output projections while preserving every K32 accumulator update.
  if (batch >= 1024 && m == 2560 && k == 6144) {
    W8A8GemmWave64(w, x_tiled, out, batch, m, k, stream);
    return true;
  }
  // A 128-token macro tile is the throughput configuration; short chunks
  // would leave most of it idle and take the 64-token variant. A narrow
  // projection (the 320-row mixer down over K = 10240) gets 64-row tiles so
  // it still fills the device.
  constexpr int kBM = 128;
  if (m <= 512 && batch >= 96) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const std::size_t tiled = W8A8TailSplit(batch, k);
    const dim3 grid(static_cast<unsigned int>((tiled + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kNarrowBM - 1) / kNarrowBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kNarrowBM, kBN, 4, 2, 4>),
                       grid, dim3(kThreads), 0, stream, w, x_tiled, out, tiled,
                       m, k);
    LaunchW8A8Tail<false>(w, x_tiled, out, tiled, batch, m, k, stream);
  } else if (batch >= 96) {
    constexpr int kBN = 128;
    const std::size_t tiled = W8A8TailSplit(batch, k);
    const dim3 grid(static_cast<unsigned int>((tiled + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 2, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, tiled, m, k);
    LaunchW8A8Tail<false>(w, x_tiled, out, tiled, batch, m, k, stream);
  } else {
    constexpr int kBN = 64;
    const dim3 grid(static_cast<unsigned int>((batch + kBN - 1) / kBN),
                    static_cast<unsigned int>((m + kBM - 1) / kBM));
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(kThreads), 0, stream, w, x_tiled, out, batch, m, k);
  }
  return true;
}
bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only, std::uint32_t k_block_bytes,
                         std::uint32_t v_block_bytes, std::uint32_t i8) {
  if (WmmaCausalAttentionContextLimit(heads, kv_heads, d, ratio) == 0 ||
      n_tokens == 0) {
    return false;
  }
  // i8 == 2: blocked caches read in place, dequantized to F16 in registers.
  const bool blk_f16 = i8 == 2;
  if (blk_f16 && ((k_block_bytes != 34 && k_block_bytes != 18) ||
                  (v_block_bytes != 34 && v_block_bytes != 18))) {
    return false;
  }
  if (mask != nullptr) {
    // The kernel's union mask covers the LIVE visible extent; mask_words is
    // only the row stride and may be wider when the session capacity
    // exceeds 262,144 tokens.
    const std::uint64_t live_blocks =
        (std::uint64_t{start_pos} + n_tokens + kWmmaRatio - 1) / kWmmaRatio;
    const std::uint64_t live_words = (live_blocks + 31) / 32;
    if (live_words > kWmmaMaxMaskWords || live_words > mask_words)
      return false;
  }
  const auto launch_for_gqa = [&]<std::uint32_t kGqa>() {
    if (mask != nullptr) {
      constexpr std::uint32_t kPackedQueries = 4;
      const std::uint32_t first_group =
          last_only ? (n_tokens - 1) / kPackedQueries : 0;
      const dim3 grid(
          (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group,
          kWmmaKvHeads);
      if (blk_f16) {
        hipLaunchKernelGGL((WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys,
                                                      true, false, true, kGqa>),
                           grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                           v_cache, mask, mask_words, out, start_pos, n_tokens,
                           first_group, k_block_bytes, v_block_bytes);
      } else if (i8) {
        hipLaunchKernelGGL((WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys,
                                                      true, true, false, kGqa>),
                           grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                           v_cache, mask, mask_words, out, start_pos, n_tokens,
                           first_group, k_block_bytes, v_block_bytes);
      } else {
        hipLaunchKernelGGL(
            (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true, false,
                                       false, kGqa>),
            grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
            mask_words, out, start_pos, n_tokens, first_group, 0, 0);
      }
      return true;
    }
    const std::uint32_t first_group =
        last_only ? (n_tokens - 1) / kWmmaQueryRows : 0;
    const dim3 grid(
        (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
        kWmmaKvHeads * (kGqa / kWmmaHeads));
    if (blk_f16) {
      hipLaunchKernelGGL((WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys,
                                                    false, false, true, kGqa>),
                         grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                         v_cache, mask, mask_words, out, start_pos, n_tokens,
                         first_group, k_block_bytes, v_block_bytes);
    } else if (i8) {
      hipLaunchKernelGGL((WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys,
                                                    false, true, false, kGqa>),
                         grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                         v_cache, mask, mask_words, out, start_pos, n_tokens,
                         first_group, k_block_bytes, v_block_bytes);
    } else {
      hipLaunchKernelGGL((WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys,
                                                    false, false, false, kGqa>),
                         grid, dim3(kThreads), 0, stream, q, gate, k_cache,
                         v_cache, mask, mask_words, out, start_pos, n_tokens,
                         first_group, 0, 0);
    }
    return true;
  };
  if (heads == 16) {
    return launch_for_gqa.template operator()<8>();
  }
  return launch_for_gqa.template operator()<kWmmaGqa>();
}
bool WmmaMixedAttention(const float* q, const float* gate, const MixedBlk* blks,
                        std::uint32_t n_blks, float* out, std::uint32_t heads,
                        std::uint32_t kv_heads, std::uint32_t d,
                        std::uint32_t ratio, std::uint32_t key_block_bytes,
                        std::uint32_t value_block_bytes, hipStream_t stream,
                        bool i8) {
  if (heads != kWmmaQueryHeads || kv_heads != kWmmaKvHeads ||
      d != kWmmaHeadDim || ratio != kWmmaRatio || n_blks == 0) {
    return false;
  }
  for (std::uint32_t b = 0; b < n_blks; ++b) {
    if (blks[b].n_rows == 0 || blks[b].n_rows > kWmmaQueryRows ||
        blks[b].kv_len == 0) {
      return false;
    }
  }
  const dim3 grid(n_blks, kWmmaKvHeads * (kWmmaGqa / kWmmaHeads));
  if (i8) {
    hipLaunchKernelGGL(
        (WmmaMixedAttentionKernel<kWmmaQueryRows, kWmmaKeys, true>), grid,
        dim3(kThreads), 0, stream, q, gate, blks, nullptr, 0, out, n_blks,
        key_block_bytes, value_block_bytes, 0);
  } else {
    hipLaunchKernelGGL(
        (WmmaMixedAttentionKernel<kWmmaQueryRows, kWmmaKeys, false>), grid,
        dim3(kThreads), 0, stream, q, gate, blks, nullptr, 0, out, n_blks,
        key_block_bytes, value_block_bytes, 0);
  }
  return true;
}

void ExpertCounts(const std::int32_t* ids, std::uint32_t* counts,
                  std::uint32_t n_tokens, std::uint32_t n_experts,
                  std::uint32_t k, hipStream_t stream) {
  (void)hipMemsetAsync(counts, 0, n_experts * sizeof(std::uint32_t), stream);
  const std::size_t slots = static_cast<std::size_t>(n_tokens) * k;
  hipLaunchKernelGGL(ExpertCountsKernel, dim3(Blocks(slots)), dim3(kThreads), 0,
                     stream, ids, counts, slots);
}

void MoeEpilogue(const float* expert_out, const float* weights,
                 const float* shared, const float* gate,
                 std::uint32_t gate_stride, float* out, std::uint32_t n_tokens,
                 std::uint32_t k, std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueKernel, dim3(n_tokens, Blocks(dim)),
                     dim3(kThreads), 0, stream, expert_out, weights, shared,
                     gate, gate_stride, out, k, dim);
}

void MoeEpilogueVec4(const float* expert_out, const float* weights,
                     const float* shared, const float* gate,
                     std::uint32_t gate_stride, float* out,
                     std::uint32_t n_tokens, std::uint32_t k, std::uint32_t dim,
                     hipStream_t stream) {
  if (dim % 4 != 0) {
    MoeEpilogue(expert_out, weights, shared, gate, gate_stride, out, n_tokens,
                k, dim, stream);
    return;
  }
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<float>,
                     dim3(n_tokens, Blocks(dim / 4)), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MoeEpilogueVec4F16(const __half* expert_out, const float* weights,
                        const float* shared, const float* gate,
                        std::uint32_t gate_stride, float* out,
                        std::uint32_t n_tokens, std::uint32_t k,
                        std::uint32_t dim, hipStream_t stream) {
  hipLaunchKernelGGL(MoeEpilogueVec4Kernel<__half>,
                     dim3(n_tokens, Blocks(dim / 4)), dim3(kThreads), 0, stream,
                     expert_out, weights, shared, gate, gate_stride, out, k,
                     dim);
}

void MtpHidden(const float* base, const float* alt, const std::int32_t* row,
               float* dst, std::uint32_t n_tokens, std::uint32_t width,
               hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(base) |
                        reinterpret_cast<std::uintptr_t>(alt) |
                        reinterpret_cast<std::uintptr_t>(dst)) %
                           16 ==
                       0;
  if (aligned && width % 4 == 0) {
    hipLaunchKernelGGL(MtpHiddenVec4Kernel, dim3(n_tokens, Blocks(width / 4)),
                       dim3(kThreads), 0, stream,
                       reinterpret_cast<const float4*>(base),
                       reinterpret_cast<const float4*>(alt), row,
                       reinterpret_cast<float4*>(dst), width / 4);
    return;
  }
  hipLaunchKernelGGL(MtpHiddenKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     base, alt, row, dst, width);
}

void MtpAddEmbedding(const float* embedding, float* residual,
                     std::uint32_t n_tokens, std::uint32_t hidden,
                     std::uint32_t streams, hipStream_t stream) {
  const bool aligned = (reinterpret_cast<std::uintptr_t>(embedding) |
                        reinterpret_cast<std::uintptr_t>(residual)) %
                           16 ==
                       0;
  if (aligned && hidden % 4 == 0) {
    hipLaunchKernelGGL(
        MtpAddEmbeddingVec4Kernel, dim3(n_tokens, Blocks(streams * hidden / 4)),
        dim3(kThreads), 0, stream, reinterpret_cast<const float4*>(embedding),
        reinterpret_cast<float4*>(residual), hidden / 4, streams);
    return;
  }
  hipLaunchKernelGGL(MtpAddEmbeddingKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, embedding, residual, hidden, streams);
}

void Argmax(const float* logits, ArgmaxCandidate* scratch, std::int32_t* out,
            std::uint32_t n_tokens, std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxPartialKernel, dim3(kArgmaxParts, n_tokens),
                     dim3(kThreads), 0, stream, logits, scratch, vocab);
  hipLaunchKernelGGL(ArgmaxFinishKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, logits, scratch, out, vocab);
}

void PenalizedArgmax(const float* logits, GreedyPenaltyRows penalties,
                     float repeat, float frequency, float presence,
                     PenaltyArgmaxCandidate* partial, ArgmaxCandidate* out,
                     std::uint32_t rows, std::uint32_t vocab,
                     hipStream_t stream) {
  if (rows == 0 || rows > 7 || vocab == 0)
    throw std::invalid_argument("invalid penalty argmax shape");
  PenaltyArgmaxPartialKernel<<<dim3(kArgmaxParts, rows), kThreads, 0, stream>>>(
      logits, penalties, repeat, frequency, presence, partial, vocab);
  PenaltyArgmaxFinishKernel<<<rows, kThreads, 0, stream>>>(logits, partial, out,
                                                           vocab);
}

__global__ void MaskDraftLogitsKernel(float* logits, const std::int32_t* table,
                                      std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && table[i] < 0)
    logits[i] = -INFINITY;
}

void MaskDraftLogits(float* logits, const std::int32_t* table, std::uint32_t n,
                     hipStream_t stream) {
  hipLaunchKernelGGL(MaskDraftLogitsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, logits, table, n);
}

__global__ void GatherDraftLogitsKernel(float* logits,
                                        const std::int32_t* table,
                                        std::uint32_t prefix, std::uint32_t n) {
  // One block: every read finishes before any write, so the table rows can
  // overwrite the logits they are gathered from.
  const std::uint32_t i = threadIdx.x;
  float value = -INFINITY;
  if (i < n && table[i] >= 0)
    value = logits[table[i]];
  __syncthreads();
  if (i < n)
    logits[prefix + i] = value;
}

void GatherDraftLogits(float* logits, const std::int32_t* table,
                       std::uint32_t prefix, std::uint32_t n,
                       hipStream_t stream) {
  hipLaunchKernelGGL(GatherDraftLogitsKernel, dim3(1), dim3(n), 0, stream,
                     logits, table, prefix, n);
}

__global__ void RemapDraftIdsKernel(std::uint32_t* ids, std::uint32_t n,
                                    std::uint32_t prefix,
                                    const std::int32_t* table) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && ids[i] >= prefix)
    ids[i] = static_cast<std::uint32_t>(table[ids[i] - prefix]);
}

void RemapDraftIds(std::uint32_t* ids, std::uint32_t n, std::uint32_t prefix,
                   const std::int32_t* table, hipStream_t stream) {
  hipLaunchKernelGGL(RemapDraftIdsKernel, dim3(Blocks(n)), dim3(kThreads), 0,
                     stream, ids, n, prefix, table);
}

void GatherArgmaxCandidates(const float* logits, const std::uint32_t* ids,
                            ArgmaxCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  hipLaunchKernelGGL(GatherArgmaxCandidatesKernel, dim3(Blocks(rows)),
                     dim3(kThreads), 0, stream, logits, ids, out, rows, vocab);
}

template<unsigned Keep>
void SelectMtpCandidates(const float* logits, std::uint32_t* ids,
                         std::uint32_t* scratch_ids, float* scores,
                         std::uint32_t vocab, hipStream_t stream) {
  if (logits == nullptr || ids == nullptr || scratch_ids == nullptr ||
      vocab == 0) {
    throw std::invalid_argument("invalid MTP candidate selection");
  }
  const auto tiles = [](std::uint32_t n) {
    return 1U + (n - 1U) / kMtpCandidateTile;
  };
  unsigned passes = 1;
  for (auto size = vocab; size > kMtpCandidateTile; size = tiles(size) * Keep) {
    ++passes;
  }
  // Choose the first buffer so the final pass always lands in `ids`.
  auto* destination = passes % 2 != 0 ? ids : scratch_ids;
  const std::uint32_t* source = nullptr;
  auto size = vocab;
  for (;;) {
    const auto blocks = tiles(size);
    hipLaunchKernelGGL((MtpCandidateTileKernel<Keep>), dim3(blocks),
                       dim3(kThreads), 0, stream, logits, source, destination,
                       blocks == 1 ? scores : nullptr, size, vocab);
    if (blocks == 1) {
      break;
    }
    size = blocks * Keep;
    source = destination;
    destination = destination == ids ? scratch_ids : ids;
  }
}

std::uint32_t MtpCandidateWorkspaceSize(std::uint32_t vocab) {
  const auto tiles = (vocab + 1023) / 1024;
  return (tiles > 2 ? tiles : 2) * kMtpCandidates;
}

void VerificationCandidates(const float* logits, GreedyPenaltyRows penalties,
                            std::uint32_t* ids, std::uint32_t* scratch_ids,
                            sampling::LogitCandidate* out, std::uint32_t rows,
                            std::uint32_t vocab, hipStream_t stream) {
  if (!logits || !ids || !scratch_ids || !out || !vocab || !rows || rows > 7)
    throw std::invalid_argument("invalid verification candidate shape");
  const auto stride = MtpCandidateWorkspaceSize(vocab);
  const auto tiles = [](std::uint32_t n) { return 1U + (n - 1U) / 1024; };
  auto size = vocab;
  auto blocks = tiles(size);
  VerificationCandidateTileKernel<true>
      <<<dim3(blocks, rows), kThreads, 0, stream>>>(logits, penalties, nullptr,
                                                    ids, size, vocab, stride);
  auto* source = ids;
  auto* destination = scratch_ids;
  while (blocks > 1) {
    size = blocks * kMtpCandidates;
    blocks = tiles(size);
    VerificationCandidateTileKernel<false>
        <<<dim3(blocks, rows), kThreads, 0, stream>>>(
            logits, penalties, source, destination, size, vocab, stride);
    std::swap(source, destination);
  }
  GatherVerificationCandidatesKernel<<<rows, kThreads, 0, stream>>>(
      logits, penalties, source, out, vocab, stride);
}

void MtpTopCandidates(const float* logits, std::uint32_t* ids,
                      std::uint32_t* scratch_ids, float* scores,
                      std::uint32_t vocab, hipStream_t stream) {
  if (scores == nullptr)
    throw std::invalid_argument("invalid MTP candidate scores");
  SelectMtpCandidates<kMtpCandidates>(logits, ids, scratch_ids, scores, vocab,
                                      stream);
}

std::size_t Q8TiledBytes(std::size_t batch, std::size_t k) {
  // The GEMM stages whole 128-token macro tiles, so the buffer is sized to
  // the batch rounded up to one (the padding tiles are never read as
  // results, only staged).
  constexpr std::size_t kMacroTokens = 128;
  const std::size_t padded =
      (batch + kMacroTokens - 1) / kMacroTokens * kMacroTokens;
  return (padded / kQ8ActTileTokens) * (k / 32) * kQ8ActTileBytes;
}

void QuantizeQ8Tiled(const float* x, void* out, std::size_t batch,
                     std::size_t k, hipStream_t stream) {
  const std::size_t blocks = batch * (k / 32);
  if (batch * k >= 4096) {
    const std::size_t per_block = kThreads / 8;
    hipLaunchKernelGGL(QuantizeQ8TiledVec4Kernel,
                       dim3((blocks + per_block - 1) / per_block),
                       dim3(kThreads), 0, stream, x, out, batch, k);
    return;
  }
  const std::size_t waves = kThreads / 32;
  hipLaunchKernelGGL(QuantizeQ8TiledKernel, dim3((blocks + waves - 1) / waves),
                     dim3(kThreads), 0, stream, x, out, batch, k);
}

void LaunchCopy(const float* src, float* dst, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(CopyKernel, dim3(Blocks(count)), dim3(kThreads), 0, stream,
                     src, dst, count);
}

}  // namespace mbufo::models::qwen38_flash_next::rocm
