#include "src/models/inkling/kernels/kernels.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#include "src/core/compute/attention/blocked_kv_codec.hpp"
#include "src/core/compute/attention/flash_wmma_bias.hpp"

namespace mbufo::models::inkling::kernels {
namespace fwmma = ::mbufo::core::compute::flash_wmma_gqa;
namespace {


// ---------------------------------------------------------------------------
// Device kernels.
// ---------------------------------------------------------------------------

__device__ __forceinline__ float SigmoidF(float x) {
  return 1.0F / (1.0F + expf(-x));
}

// Block-wide sum over hidden (mirrors the laguna RMSNorm reduction shape so
// the numerics stay in the same family: per-thread strided sum, 32-lane
// shuffle fold, 8-way shared combine).
__device__ float BlockHiddenSum(float v) {
  for (int off = 16; off > 0; off /= 2) v += __shfl_down(v, off);
  __shared__ float s_sum[8];
  // The result needs its own slot: a following call writes s_sum before its
  // first barrier, while slower warps may still be reading this result.
  __shared__ float s_total;
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) s_sum[warp] = v;
  __syncthreads();
  float total = 0.0F;
  if (warp == 0) {
    total = (lane < static_cast<int>(blockDim.x >> 5)) ? s_sum[lane] : 0.0F;
    for (int off = 16; off > 0; off /= 2) total += __shfl_down(total, off);
  }
  // Broadcast the warp-0 total to every thread: only warp 0 computes it
  // above, so returning `total` directly leaves warps 1+ with 0 (which made
  // every RMS/clip norm past lane 31 read rsqrt(0 + eps)).
  if (threadIdx.x == 0)
    s_total = total;
  __syncthreads();
  return s_total;
}

__device__ __forceinline__ float WaveSum(float v) {
  for (int off = 16; off > 0; off /= 2)
    v += __shfl_xor(v, off);
  return v;
}

__device__ __forceinline__ float Dot4(const float4& a, const float4& b) {
  return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

__device__ __forceinline__ void StoreQuad(float* row, std::uint32_t i,
                                          const float4& v) {
  reinterpret_cast<float4*>(row)[i] = v;
}
__device__ __forceinline__ void StoreQuad(__half* row, std::uint32_t i,
                                          const float4& v) {
  reinterpret_cast<uint2*>(row)[i] =
      make_uint2(__builtin_bit_cast(unsigned, __floats2half2_rn(v.x, v.y)),
                 __builtin_bit_cast(unsigned, __floats2half2_rn(v.z, v.w)));
}

__device__ __forceinline__ float4 LoadQuad(const float* row, std::uint32_t i) {
  return reinterpret_cast<const float4*>(row)[i];
}
__device__ __forceinline__ float4 LoadQuad(const __half* row, std::uint32_t i) {
  const uint2 h = reinterpret_cast<const uint2*>(row)[i];
  const float2 lo = __half22float2(__builtin_bit_cast(__half2, h.x));
  const float2 hi = __half22float2(__builtin_bit_cast(__half2, h.y));
  return make_float4(lo.x, lo.y, hi.x, hi.y);
}

// A 256-thread block holds one hidden row in registers, three quads per thread
// at most, so every row kernel reads its inputs once.
constexpr std::uint32_t kRowQuads = 3;
constexpr std::uint32_t kMaxRowHidden = kRowQuads * 256U * 4U;

template<typename In, typename Out>
__global__ void RmsNormGammaKernel(const In* x, const float* w, Out* out,
                                   std::uint32_t hidden, float eps) {
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * hidden;
  float4 v[kRowQuads];
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < kRowQuads; ++j) {
    const std::uint32_t i = threadIdx.x + j * 256U;
    v[j] = i < hidden / 4U ? LoadQuad(x + base, i)
                           : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    sum += Dot4(v[j], v[j]);
  }
  const float inv =
      rsqrtf(BlockHiddenSum(sum) / static_cast<float>(hidden) + eps);
#pragma unroll
  for (std::uint32_t j = 0; j < kRowQuads; ++j) {
    const std::uint32_t i = threadIdx.x + j * 256U;
    if (i >= hidden / 4U)
      continue;
    if (w != nullptr) {
      const float4 g = reinterpret_cast<const float4*>(w)[i];
      StoreQuad(out + base, i,
                make_float4(v[j].x * inv * g.x, v[j].y * inv * g.y,
                            v[j].z * inv * g.z, v[j].w * inv * g.w));
    } else {
      StoreQuad(out + base, i,
                make_float4(v[j].x * inv, v[j].y * inv, v[j].z * inv,
                            v[j].w * inv));
    }
  }
}

__global__ void AddResidualKernel(float* a, const float* b,
                                  std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx < count) a[idx] += b[idx];
}

// Ring-windowed KV addressing: SWA layers keep only the last `window`
// rows (window == 0 means a global layer with full-context rows). Every read
// stays within [cur - window + 1, cur], so pos % window is collision-free.
__device__ __forceinline__ std::uint32_t KvSlot(std::uint32_t window,
                                                std::uint32_t pos) {
  return window ? (pos % window) : pos;
}

__global__ void StoreKvF16Kernel(const float* k_in, const float* v_in,
                                 __half* k_cache, __half* v_cache,
                                 std::uint32_t start_pos,
                                 std::uint32_t n_kv_heads,
                                 std::uint32_t head_dim,
                                 std::uint32_t wrap) {
  const std::uint32_t tok = blockIdx.x;
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * head_dim;
  const std::size_t src_off = static_cast<std::size_t>(tok) * kv_stride;
  const std::size_t dst_off =
      static_cast<std::size_t>(KvSlot(wrap, start_pos + tok)) * kv_stride;
  for (std::uint32_t i = threadIdx.x; i < kv_stride / 4U; i += blockDim.x) {
    StoreQuad(k_cache + dst_off, i,
              reinterpret_cast<const float4*>(k_in + src_off)[i]);
    StoreQuad(v_cache + dst_off, i,
              reinterpret_cast<const float4*>(v_in + src_off)[i]);
  }
}

// Static short-conv: exactly one thread owns each dim element and walks the
// tokens in order (blocks are dim-disjoint, no inter-block sync is needed).
// In-place safe (callers alias x == out): each element is read once, then
// overwritten by its sole owner thread. state[i*3+k] holds the input from
// k+1 steps ago for dim element i.

__global__ void StaticSconv1TokKernel(const float* __restrict__ x,
                                      float* __restrict__ state,
                                      const float* __restrict__ taps,
                                      float* __restrict__ out,
                                      std::uint32_t dim, float norm) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const float t0 = taps[i * 4 + 3];
  const float t1 = taps[i * 4 + 2];
  const float t2 = taps[i * 4 + 1];
  const float t3 = taps[i * 4];
  const float s0 = state[i * 3];
  const float s1 = state[i * 3 + 1];
  const float s2 = state[i * 3 + 2];
  const float cur = x[i];
  const float conv = t0 * cur + t1 * s0 + t2 * s1 + t3 * s2;
  out[i] = (conv + cur) * norm;
  state[i * 3] = cur;
  state[i * 3 + 1] = s0;
  state[i * 3 + 2] = s1;
}

__global__ void StaticSconv1TokAddKernel(const float* __restrict__ x,
                                         float* __restrict__ state,
                                         const float* __restrict__ taps,
                                         float* __restrict__ out,
                                         std::uint32_t dim, float norm) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const float t0 = taps[i * 4 + 3];
  const float t1 = taps[i * 4 + 2];
  const float t2 = taps[i * 4 + 1];
  const float t3 = taps[i * 4];
  const float s0 = state[i * 3];
  const float s1 = state[i * 3 + 1];
  const float s2 = state[i * 3 + 2];
  const float cur = x[i];
  const float conv = t0 * cur + t1 * s0 + t2 * s1 + t3 * s2;
  out[i] += (conv + cur) * norm;
  state[i * 3] = cur;
  state[i * 3 + 1] = s0;
  state[i * 3 + 2] = s1;
}

// Four neighbouring channels of a short convolution over a run of tokens. One
// thread keeps the filter window in registers, so every input row is read once
// per run. `delta` (nullable) adds per-token, per-head taps.
constexpr std::uint32_t kSconvRun = 16;

__global__ void SconvRunKernel(const float* __restrict__ src,
                               const float* __restrict__ state,
                               const float* __restrict__ taps,
                               const float* __restrict__ delta,
                               float* __restrict__ out, std::uint32_t n_tokens,
                               std::uint32_t dim, std::uint32_t head_dim,
                               float norm, bool accumulate) {
  const std::uint32_t quads = dim / 4U;
  const std::uint32_t at = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t first = at / quads * kSconvRun;
  const std::uint32_t quad = at % quads;
  if (first >= n_tokens)
    return;
  const auto* rows = reinterpret_cast<const float4*>(src) + quad;
  auto* dst = reinterpret_cast<float4*>(out) + quad;
  // t[c] holds channel c's taps, oldest input first.
  float4 t[4];
  float past[4][3];
#pragma unroll
  for (std::uint32_t c = 0; c < 4U; ++c)
    t[c] = reinterpret_cast<const float4*>(taps)[quad * 4U + c];
  // Input `back` steps before token `first`; the state holds the steps before
  // token 0, most recent first.
#pragma unroll
  for (std::uint32_t back = 1U; back <= 3U; ++back) {
    float4 v;
    if (first >= back) {
      v = rows[static_cast<std::size_t>(first - back) * quads];
    } else {
      const float* old = state + quad * 12U + (back - 1U - first);
      v = make_float4(old[0], old[3], old[6], old[9]);
    }
    past[0][back - 1U] = v.x;
    past[1][back - 1U] = v.y;
    past[2][back - 1U] = v.z;
    past[3][back - 1U] = v.w;
  }
  const std::uint32_t heads = delta != nullptr ? dim / head_dim : 0U;
  const std::uint32_t head = delta != nullptr ? quad * 4U / head_dim : 0U;
  const std::uint32_t end =
      first + kSconvRun < n_tokens ? first + kSconvRun : n_tokens;
  for (std::uint32_t tok = first; tok < end; ++tok) {
    const std::size_t row = static_cast<std::size_t>(tok) * quads;
    const float4 in = rows[row];
    const float4 dl =
        delta != nullptr
            ? reinterpret_cast<const float4*>(
                  delta)[static_cast<std::size_t>(tok) * heads + head]
            : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    const float cur[4] = {in.x, in.y, in.z, in.w};
    float y[4];
#pragma unroll
    for (std::uint32_t c = 0; c < 4U; ++c) {
      const float conv =
          (t[c].w + dl.x) * cur[c] + (t[c].z + dl.y) * past[c][0] +
          (t[c].y + dl.z) * past[c][1] + (t[c].x + dl.w) * past[c][2];
      y[c] = (conv + cur[c]) * norm;
      past[c][2] = past[c][1];
      past[c][1] = past[c][0];
      past[c][0] = cur[c];
    }
    float4 v = make_float4(y[0], y[1], y[2], y[3]);
    if (accumulate) {
      const float4 old = dst[row];
      v = make_float4(v.x + old.x, v.y + old.y, v.z + old.z, v.w + old.w);
    }
    dst[row] = v;
  }
}

void LaunchSconvRun(const float* src, const float* state, const float* taps,
                    const float* delta, float* out, std::uint32_t n_tokens,
                    std::uint32_t dim, std::uint32_t head_dim, float norm,
                    bool accumulate, hipStream_t stream) {
  const std::uint32_t runs = (n_tokens + kSconvRun - 1U) / kSconvRun;
  hipLaunchKernelGGL(SconvRunKernel, dim3((runs * (dim / 4U) + 255U) / 256U),
                     dim3(256), 0, stream, src, state, taps, delta, out,
                     n_tokens, dim, head_dim, norm, accumulate);
}

__global__ void DynamicSconv1TokKernel(const float* __restrict__ x,
                                       float* __restrict__ state,
                                       const float* __restrict__ taps,
                                       const float* __restrict__ delta,
                                       float* __restrict__ out,
                                       std::uint32_t dim,
                                       std::uint32_t head_dim, float norm) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const std::uint32_t head = i / head_dim;
  const float* dl = delta + head * 4;
  const float* tp = taps + static_cast<std::size_t>(i) * 4;
  const float cur = x[i];
  const float s0 = state[i * 3];
  const float s1 = state[i * 3 + 1];
  const float s2 = state[i * 3 + 2];
  const float conv = (tp[3] + dl[0]) * cur + (tp[2] + dl[1]) * s0 +
                     (tp[1] + dl[2]) * s1 + (tp[0] + dl[3]) * s2;
  out[i] = (conv + cur) * norm;
  state[i * 3] = cur;
  state[i * 3 + 1] = s0;
  state[i * 3 + 2] = s1;
}

__global__ void UpdateSconvStateKernel(const float* __restrict__ src,
                                       float* __restrict__ state,
                                       std::uint32_t n_tokens,
                                       std::uint32_t dim) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const float old0 = state[i * 3];
  const float old1 = state[i * 3 + 1];
  const float s0 = src[static_cast<std::size_t>(n_tokens - 1U) * dim + i];
  const float s1 = (n_tokens >= 2U) ? src[static_cast<std::size_t>(n_tokens - 2U) * dim + i] : old0;
  const float s2 = (n_tokens >= 3U) ? src[static_cast<std::size_t>(n_tokens - 3U) * dim + i]
                                    : (n_tokens == 2U ? old0 : old1);
  state[i * 3] = s0;
  state[i * 3 + 1] = s1;
  state[i * 3 + 2] = s2;
}

__global__ void StaticSconvSmallNKernel(const float* __restrict__ x,
                                        float* __restrict__ state,
                                        const float* __restrict__ taps,
                                        float* __restrict__ out,
                                        float* __restrict__ pfx_out,
                                        std::size_t pfx_stride,
                                        std::uint32_t n_tokens,
                                        std::uint32_t dim, float norm) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const float t0 = taps[i * 4 + 3];
  const float t1 = taps[i * 4 + 2];
  const float t2 = taps[i * 4 + 1];
  const float t3 = taps[i * 4];
  float s0 = state[i * 3];
  float s1 = state[i * 3 + 1];
  float s2 = state[i * 3 + 2];
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::size_t off = static_cast<std::size_t>(t) * dim + i;
    const float cur = x[off];
    const float conv = t0 * cur + t1 * s0 + t2 * s1 + t3 * s2;
    out[off] = (conv + cur) * norm;
    s2 = s1;
    s1 = s0;
    s0 = cur;
    if (pfx_out != nullptr) {
      float* dst = pfx_out + static_cast<std::size_t>(t) * pfx_stride;
      dst[i * 3] = s0;
      dst[i * 3 + 1] = s1;
      dst[i * 3 + 2] = s2;
    }
  }
  state[i * 3] = s0;
  state[i * 3 + 1] = s1;
  state[i * 3 + 2] = s2;
}

__global__ void DynamicSconvSmallNKernel(const float* __restrict__ x,
                                         float* __restrict__ state,
                                         const float* __restrict__ taps,
                                         const float* __restrict__ delta,
                                         float* __restrict__ out,
                                         float* __restrict__ pfx_out,
                                         std::size_t pfx_stride,
                                         std::uint32_t n_tokens,
                                         std::uint32_t dim,
                                         std::uint32_t head_dim, float norm) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  const std::uint32_t n_heads = dim / head_dim;
  const std::uint32_t head = i / head_dim;
  const float* tp = taps + static_cast<std::size_t>(i) * 4;
  const float tp0 = tp[0];
  const float tp1 = tp[1];
  const float tp2 = tp[2];
  const float tp3 = tp[3];
  float s0 = state[i * 3];
  float s1 = state[i * 3 + 1];
  float s2 = state[i * 3 + 2];
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const std::size_t off = static_cast<std::size_t>(t) * dim + i;
    const float cur = x[off];
    const float* dl =
        delta + (static_cast<std::size_t>(t) * n_heads + head) * 4;
    const float conv = (tp3 + dl[0]) * cur + (tp2 + dl[1]) * s0 +
                       (tp1 + dl[2]) * s1 + (tp0 + dl[3]) * s2;
    out[off] = (conv + cur) * norm;
    s2 = s1;
    s1 = s0;
    s0 = cur;
    if (pfx_out != nullptr) {
      float* dst = pfx_out + static_cast<std::size_t>(t) * pfx_stride;
      dst[i * 3] = s0;
      dst[i * 3 + 1] = s1;
      dst[i * 3 + 2] = s2;
    }
  }
  state[i * 3] = s0;
  state[i * 3 + 1] = s1;
  state[i * 3 + 2] = s2;
}

__global__ void SaveSconvPrefixesKernel(const float* __restrict__ src,
                                        const float* __restrict__ old_state,
                                        float* __restrict__ pfx_out,
                                        std::size_t pfx_stride,
                                        std::uint32_t n_tokens,
                                        std::uint32_t dim) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y;
  if (i >= dim || t >= n_tokens) return;
  const float old0 = old_state[i * 3];
  const float old1 = old_state[i * 3 + 1];
  const float s0 = src[static_cast<std::size_t>(t) * dim + i];
  const float s1 = (t >= 1U) ? src[static_cast<std::size_t>(t - 1U) * dim + i] : old0;
  const float s2 = (t >= 2U) ? src[static_cast<std::size_t>(t - 2U) * dim + i]
                             : (t == 1U ? old0 : old1);
  float* dst = pfx_out + static_cast<std::size_t>(t) * pfx_stride;
  dst[i * 3] = s0;
  dst[i * 3 + 1] = s1;
  dst[i * 3 + 2] = s2;
}

__global__ void StaticSconvKernel(const float* x, float* state,
                                  const float* taps, float* out,
                                  std::uint32_t n_tokens, std::uint32_t dim,
                                  std::uint32_t dim_off, float norm) {
  const std::uint32_t i = dim_off + threadIdx.x;
  if (i >= dim) return;
  // GGUF sconv taps are dim-major [dim, 4] (bit-exact vs HF torch
  // [dim,1,4] flat). Reference nn.Conv1d(K=4, padding=3) yields
  // out[t] = W3*x_t + W2*x_{t-1} + W1*x_{t-2} + W0*x_{t-3}: weight
  // index 0 taps the oldest lag, index 3 the current token (the
  // dynamic class documents the opposite convention for its own
  // static_weight, which the dynamic kernel keeps).
  const float t0 = taps[i * 4 + 3];
  const float t1 = taps[i * 4 + 2];
  const float t2 = taps[i * 4 + 1];
  const float t3 = taps[i * 4];
  float s0 = state[i * 3];
  float s1 = state[i * 3 + 1];
  float s2 = state[i * 3 + 2];
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float cur = x[static_cast<std::size_t>(t) * dim + i];
    const float conv = t0 * cur + t1 * s0 + t2 * s1 + t3 * s2;
    out[static_cast<std::size_t>(t) * dim + i] = (conv + cur) * norm;
    s2 = s1;
    s1 = s0;
    s0 = cur;
  }
  state[i * 3] = s0;
  state[i * 3 + 1] = s1;
  state[i * 3 + 2] = s2;
}

// Dynamic short-conv: one thread per dim element (same ownership rule as the
// static form, so the in-place x == out aliasing is race-free).
// tap_eff[head, j] = taps[j][dim] + delta[t, head, j].
__global__ void DynamicSconvKernel(const float* x, float* state,
                                   const float* taps, const float* delta,
                                   float* out, std::uint32_t n_tokens,
                                   std::uint32_t dim, std::uint32_t dim_off,
                                   std::uint32_t head_dim, float norm) {
  const std::uint32_t i = dim_off + threadIdx.x;
  if (i >= dim) return;
  const std::uint32_t head = i / head_dim;
  float s0 = state[i * 3];
  float s1 = state[i * 3 + 1];
  float s2 = state[i * 3 + 2];
  for (std::uint32_t t = 0; t < n_tokens; ++t) {
    const float* dl =
        delta + (static_cast<std::size_t>(t) * (dim / head_dim) + head) * 4;
    const float cur = x[static_cast<std::size_t>(t) * dim + i];
    // GGUF dynamic taps are oldest-first in memory (same file convention as
    // the static sconv taps): taps[i*4+3] weights the current token.
    // Forensics (least-squares vs transformers): effective tap[lag] must
    // equal torch static_weight[lag]; delta dl[lag] already aligns.
    const float* tp = taps + static_cast<std::size_t>(i) * 4;
    const float conv = (tp[3] + dl[0]) * cur + (tp[2] + dl[1]) * s0 +
                       (tp[1] + dl[2]) * s1 + (tp[0] + dl[3]) * s2;
    out[static_cast<std::size_t>(t) * dim + i] = (conv + cur) * norm;
    s2 = s1;
    s1 = s0;
    s0 = cur;
  }
  state[i * 3] = s0;
  state[i * 3 + 1] = s1;
  state[i * 3 + 2] = s2;
}

// Head rows [128], one wave per row, eight consecutive rows per block: blocks
// follow memory order, so wide batches stay sequential.
constexpr std::uint32_t kHeadRow = 128;
constexpr std::uint32_t kHeadRowsPerBlock = 8;

// x *= scale (nullable, [n_heads][128]), then clip the row norm to `clip`.
__global__ void ScaleClipRowsKernel(float* x, const float* scale,
                                    std::uint32_t rows, std::uint32_t n_heads,
                                    float clip) {
  const std::uint32_t row = blockIdx.x * kHeadRowsPerBlock + threadIdx.x / 32U;
  if (row >= rows)
    return;
  const std::uint32_t lane = threadIdx.x % 32U;
  float4* at =
      reinterpret_cast<float4*>(x + static_cast<std::size_t>(row) * kHeadRow) +
      lane;
  float4 v = *at;
  if (scale != nullptr) {
    const float4 s = reinterpret_cast<const float4*>(
        scale + static_cast<std::size_t>(row % n_heads) * kHeadRow)[lane];
    v = make_float4(v.x * s.x, v.y * s.y, v.z * s.z, v.w * s.w);
  }
  const float total = WaveSum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w);
  const float f = total > clip * clip ? clip / sqrtf(total) : 1.0F;
  if (scale == nullptr && f == 1.0F)
    return;
  *at = make_float4(v.x * f, v.y * f, v.z * f, v.w * f);
}

__global__ void RmsNormRowsKernel(const float* x, float* out,
                                  std::uint32_t rows, float eps) {
  const std::uint32_t row = blockIdx.x * kHeadRowsPerBlock + threadIdx.x / 32U;
  if (row >= rows)
    return;
  const std::uint32_t lane = threadIdx.x % 32U;
  const std::size_t base = static_cast<std::size_t>(row) * kHeadRow;
  const float4 v = reinterpret_cast<const float4*>(x + base)[lane];
  const float inv = rsqrtf(
      WaveSum(v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w) / kHeadRow + eps);
  reinterpret_cast<float4*>(out + base)[lane] =
      make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
}

// rel layout per token: [n_heads x 16]; clip layout: [n_heads x 16]
// (head-major, matching TensorRef [rows=heads, cols=16]). One thread per head.
__global__ void RelClipTauKernel(float* r, const float* clip, const float* tau,
                                 std::uint32_t rows, std::uint32_t n_heads,
                                 float clip_val) {
  const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= rows)
    return;
  float4* v = reinterpret_cast<float4*>(r) + static_cast<std::size_t>(row) * 4U;
  const float4* cl =
      reinterpret_cast<const float4*>(clip) + (row % n_heads) * 4U;
  float4 x[4];
  float total = 0.0F;
#pragma unroll
  for (std::uint32_t i = 0; i < 4U; ++i) {
    const float4 a = v[i];
    const float4 c = cl[i];
    x[i] = make_float4(a.x * c.x, a.y * c.y, a.z * c.z, a.w * c.w);
    total += Dot4(x[i], x[i]);
  }
  float f = tau[row / n_heads];
  if (total > clip_val * clip_val)
    f *= clip_val / sqrtf(total);
#pragma unroll
  for (std::uint32_t i = 0; i < 4U; ++i)
    v[i] = make_float4(x[i].x * f, x[i].y * f, x[i].z * f, x[i].w * f);
}

// Fused causal attention with per-token sinks and relative-bias gather.
// Mirrors the laguna scalar F16 kernel structure (per-(token, head) block,
// online softmax with warp-folded dot), extended with:
//   * score += <rel[t,h,:], bank[:, dist]> for 0 <= dist < extent (else 0)
//   * online softmax seeded with the sink logit (value 0): m = sink, l = 1.



using InklingV16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using InklingV8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using InklingV8u = __attribute__((__vector_size__(8 * sizeof(unsigned)))) unsigned;

__device__ __forceinline__ InklingV8f InklingWmma(InklingV16h a, InklingV16h b, InklingV8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ InklingV16h InklingLoadFrag(const __half* p) {
  union {
    InklingV16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

__device__ __forceinline__ unsigned InklingPackHalves(float a, float b) {
  return __builtin_bit_cast(unsigned, __floats2half2_rn(a, b));
}

template <std::uint32_t kHeadDim, std::uint32_t kHeadWaves, std::uint32_t kKeys>
__global__ __launch_bounds__(32 * kHeadWaves) void InklingAttnWmmaSplitKKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ split_buf, std::uint32_t start_pos,
    std::uint32_t n_tokens, std::uint32_t heads, std::uint32_t kv_heads,
    std::uint32_t window, std::uint32_t rel_extent, float scale,
    std::uint32_t n_splits) {
  constexpr std::uint32_t kKeyBlocks = kKeys / 16u;
  constexpr std::uint32_t kVtStride = kKeys + 8u;
  constexpr std::uint32_t kThreads = 32u * kHeadWaves;
  constexpr std::uint32_t kKSteps = kHeadDim / 16u;
  constexpr std::uint32_t kDimTiles = kHeadDim / 16u;
  constexpr std::uint32_t kKStride = kHeadDim + 8u;

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t kv_head = blockIdx.x;
  const std::uint32_t sp = blockIdx.y;
  const std::uint32_t head = kv_head * kHeadWaves + wave;
  const std::size_t kv_width = static_cast<std::size_t>(kv_heads) * kHeadDim;

  __shared__ __half k_lds[kKeys][kKStride];
  __shared__ __half vt_lds[kHeadDim][kVtStride];

  const bool row_live = sub < n_tokens;
  const std::uint32_t qpos = start_pos + sub;

  InklingV16h q_frag[kKSteps];
  {
    const float* qrow = q + (static_cast<std::size_t>(row_live ? sub : 0u) * heads + head) * kHeadDim;
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
      for (std::uint32_t e = 0; e < 16u; ++e) {
        q_frag[ks][e] = static_cast<_Float16>(row_live ? qrow[ks * 16u + e] * scale : 0.0F);
      }
    }
  }

  float rel_reg[16];
  const bool has_rel = (rel != nullptr && rel_bank != nullptr && row_live);
  if (has_rel) {
    const float* rrow = rel + (static_cast<std::size_t>(sub) * heads + head) * 16u;
#pragma unroll
    for (int e = 0; e < 16; ++e) rel_reg[e] = rrow[e];
  }

  InklingV8f o_acc[kDimTiles] = {};
  float m_run = (sp == 0u && sinks != nullptr && row_live)
                    ? sinks[static_cast<std::size_t>(sub) * heads + head]
                    : -INFINITY;
  float l_run = (sp == 0u && sinks != nullptr && row_live && half_id == 0u) ? 1.0F : 0.0F;

  const std::uint32_t key_hi = start_pos + n_tokens;
  const std::uint32_t key_lo = (window != 0u && start_pos + 1u > window) ? (start_pos + 1u - window) : 0u;
  const std::uint32_t kb_begin = key_lo / kKeys;
  const std::uint32_t kb_end = (key_hi + kKeys - 1u) / kKeys;
  const std::uint32_t n_kb = (kb_end > kb_begin) ? (kb_end - kb_begin) : 0u;
  const std::uint32_t kb_chunk = (n_kb + n_splits - 1u) / n_splits;
  const std::uint32_t sp_kb_begin = kb_begin + sp * kb_chunk;
  const std::uint32_t sp_kb_end =
      (sp_kb_begin < kb_end) ? ((sp_kb_begin + kb_chunk < kb_end) ? (sp_kb_begin + kb_chunk) : kb_end) : sp_kb_begin;

  for (std::uint32_t kb = sp_kb_begin; kb < sp_kb_end; ++kb) {
    const std::uint32_t key_start = kb * kKeys;
    __syncthreads();
    for (std::uint32_t i = tid; i < kKeys * (kHeadDim / 8u); i += kThreads) {
      const std::uint32_t r = i / (kHeadDim / 8u);
      const std::uint32_t c8 = (i % (kHeadDim / 8u)) * 8u;
      const std::uint32_t kr = key_start + r;
      uint4 kv = make_uint4(0, 0, 0, 0);
      if (kr >= key_lo && kr < key_hi) {
        kv = *reinterpret_cast<const uint4*>(k_cache + static_cast<std::size_t>(KvSlot(window, kr)) * kv_width +
                                             static_cast<std::size_t>(kv_head) * kHeadDim + c8);
      }
      *reinterpret_cast<uint4*>(&k_lds[r][c8]) = kv;
    }
    for (std::uint32_t u = tid; u < (kKeys / 8u) * (kHeadDim / 8u); u += kThreads) {
      const std::uint32_t kg = u % (kKeys / 8u);
      const std::uint32_t c8 = (u / (kKeys / 8u)) * 8u;
      unsigned w[8][4];
#pragma unroll
      for (std::uint32_t j = 0; j < 8u; ++j) {
        const std::uint32_t kr = key_start + kg * 8u + j;
        uint4 vv = make_uint4(0, 0, 0, 0);
        if (kr >= key_lo && kr < key_hi) {
          vv = *reinterpret_cast<const uint4*>(v_cache + static_cast<std::size_t>(KvSlot(window, kr)) * kv_width +
                                               static_cast<std::size_t>(kv_head) * kHeadDim + c8);
        }
        w[j][0] = vv.x; w[j][1] = vv.y; w[j][2] = vv.z; w[j][3] = vv.w;
      }
      const std::uint32_t col = (kg >> 1u) * 16u + (kg & 1u) * 4u;
#pragma unroll
      for (std::uint32_t e = 0; e < 8u; ++e) {
        const std::uint32_t sh = (e & 1u) * 16u;
        const std::uint32_t wi = e >> 1u;
        auto H = [&](std::uint32_t j) { return (w[j][wi] >> sh) & 0xffffu; };
        const uint2 ev = make_uint2(H(0) | (H(2) << 16), H(4) | (H(6) << 16));
        const uint2 od = make_uint2(H(1) | (H(3) << 16), H(5) | (H(7) << 16));
        *reinterpret_cast<uint2*>(&vt_lds[c8 + e][col]) = ev;
        *reinterpret_cast<uint2*>(&vt_lds[c8 + e][col + 8u]) = od;
      }
    }
    __syncthreads();

    InklingV8f s_acc[kKeyBlocks] = {};
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
        const InklingV16h kf = InklingLoadFrag(&k_lds[kbk * 16u + sub][ks * 16u]);
        s_acc[kbk] = InklingWmma(kf, q_frag[ks], s_acc[kbk]);
      }
    }

    float part_max = -INFINITY;
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8u; ++i) {
        const std::uint32_t kc = key_start + kbk * 16u + 2u * i + half_id;
        const bool valid = row_live && kc >= key_lo && kc < key_hi && kc <= qpos && (window == 0u || kc + window > qpos);
        float sc = s_acc[kbk][i];
        if (valid && has_rel) {
          const std::uint32_t dist = qpos - kc;
          if (dist < rel_extent) {
            float rb = 0.0F;
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              rb += rel_reg[e] * rel_bank[static_cast<std::size_t>(dist) * 16u + e];
            }
            sc += rb;
          }
        }
        sc = valid ? sc : -INFINITY;
        s_acc[kbk][i] = sc;
        part_max = fmaxf(part_max, sc);
      }
    }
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
      for (std::uint32_t i = 0; i < 8u; ++i) {
        pw[i] = isfinite(s_acc[kbk][i]) ? __expf(s_acc[kbk][i] - m_new) : 0.0F;
        psum += pw[i];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 4u; ++t) own[kbk][t] = InklingPackHalves(pw[2u * t], pw[2u * t + 1u]);
    }
    l_run = l_run * alpha + psum;
#pragma unroll
    for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) o_acc[dt] *= alpha;

#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
      InklingV8u bu;
#pragma unroll
      for (std::uint32_t t = 0; t < 4u; ++t) {
        const unsigned other = static_cast<unsigned>(__shfl_xor(static_cast<int>(own[kbk][t]), 16));
        bu[t] = half_id == 0u ? own[kbk][t] : other;
        bu[4u + t] = half_id == 0u ? other : own[kbk][t];
      }
      const InklingV16h pb = __builtin_bit_cast(InklingV16h, bu);
#pragma unroll
      for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) {
        const InklingV16h vf = InklingLoadFrag(&vt_lds[dt * 16u + sub][kbk * 16u]);
        o_acc[dt] = InklingWmma(vf, pb, o_acc[dt]);
      }
    }
  }

  const float l_tot = l_run + __shfl_xor(l_run, 16);
  if (row_live) {
    float* dst = split_buf + ((static_cast<std::size_t>(sub) * heads + head) * n_splits + sp) * 130u;
    if (half_id == 0u) {
      dst[0] = isfinite(m_run) ? m_run : -1e30F;
      dst[1] = l_tot;
    }
#pragma unroll
    for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) {
#pragma unroll
      for (std::uint32_t i = 0; i < 8u; ++i) {
        dst[2u + dt * 16u + 2u * i + half_id] = o_acc[dt][i];
      }
    }
  }
}

__global__ void __launch_bounds__(256) InklingAttnWave32Kernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ out, std::uint32_t start_pos,
    std::uint32_t min_pos_base, std::uint32_t window, std::uint32_t n_q_heads,
    std::uint32_t n_kv_heads, std::uint32_t rel_extent, float scale) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = start_pos + tok;
  const std::uint32_t min_pos =
      (window > 0 && cur_pos + 1 > window) ? (cur_pos + 1 - window) : 0U;
  const std::uint32_t lo = min_pos > min_pos_base ? min_pos : min_pos_base;

  const float* q_vec =
      q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U;
  const float4 q4 = *reinterpret_cast<const float4*>(q_vec + lane * 4U);

  const float* rel_vec =
      (rel != nullptr)
          ? rel + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 16U
          : nullptr;
  const float rv = (rel_vec != nullptr && lane < 16U) ? rel_vec[lane] : 0.0F;
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * 128U;
  const std::size_t kv_head_off = static_cast<std::size_t>(kvh) * 128U + lane * 4U;

  float m = (wave == 0U && sinks != nullptr)
                ? sinks[static_cast<std::size_t>(tok) * n_q_heads + qh]
                : -1e30F;
  float l = (wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
  float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

  for (std::uint32_t p = lo + wave; p <= cur_pos; p += 8U) {
    const std::size_t kv_off =
        static_cast<std::size_t>(KvSlot(window, p)) * kv_stride + kv_head_off;
    const uint2 k_raw = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const __half2* kh = reinterpret_cast<const __half2*>(&k_raw);
    const float2 k01 = __half22float2(kh[0]);
    const float2 k23 = __half22float2(kh[1]);
    float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
    for (int off = 16; off > 0; off /= 2) {
      dot += __shfl_xor(dot, off);
    }
    float score = dot * scale;
    if (rel_vec != nullptr && rel_bank != nullptr) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        float rb = (lane < 16U) ? (rv * rel_bank[static_cast<std::size_t>(dist) * 16U + lane]) : 0.0F;
        for (int off = 8; off > 0; off /= 2) {
          rb += __shfl_xor(rb, off);
        }
        score += __shfl(rb, 0);
      }
    }
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float w = __expf(score - m_new);
    const uint2 v_raw = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    const __half2* vh = reinterpret_cast<const __half2*>(&v_raw);
    const float2 v01 = __half22float2(vh[0]);
    const float2 v23 = __half22float2(vh[1]);
    acc.x = acc.x * alpha + w * v01.x;
    acc.y = acc.y * alpha + w * v01.y;
    acc.z = acc.z * alpha + w * v23.x;
    acc.w = acc.w * alpha + w * v23.y;
    l = l * alpha + w;
    m = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_acc[8][128];
  if (lane == 0U) {
    smem_m[wave] = m;
    smem_l[wave] = l;
  }
  *reinterpret_cast<float4*>(&smem_acc[wave][lane * 4U]) = acc;
  __syncthreads();

  if (wave == 0U) {
    float m_all = -1e30F;
    for (int w = 0; w < 8; ++w) {
      if (smem_l[w] > 0.0F) m_all = fmaxf(m_all, smem_m[w]);
    }
    float l_tot = 0.0F;
    float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int w = 0; w < 8; ++w) {
      const float lw = smem_l[w];
      if (lw > 0.0F) {
        const float sw = __expf(smem_m[w] - m_all);
        l_tot += sw * lw;
        const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[w][lane * 4U]);
        acc_tot.x += sw * aw.x;
        acc_tot.y += sw * aw.y;
        acc_tot.z += sw * aw.z;
        acc_tot.w += sw * aw.w;
      }
    }
    const float inv_l = (l_tot > 0.0F) ? (1.0F / l_tot) : 0.0F;
    float4 out4 = make_float4(acc_tot.x * inv_l, acc_tot.y * inv_l,
                              acc_tot.z * inv_l, acc_tot.w * inv_l);
    *reinterpret_cast<float4*>(
        out + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U + lane * 4U) = out4;
  }
}


__global__ void __launch_bounds__(256) InklingAttnSplitKKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ split_buf, std::uint32_t start_pos,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t window,
    std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
    std::uint32_t rel_extent, float scale, std::uint32_t n_splits) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t sp = blockIdx.z;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = (d_pos != nullptr ? *d_pos : start_pos) + tok;
  const std::uint32_t lo =
      (window > 0U && cur_pos + 1U > window) ? (cur_pos + 1U - window) : 0U;
  const std::uint32_t total_kv = (cur_pos >= lo) ? (cur_pos - lo + 1U) : 0U;
  const std::uint32_t chunk = (total_kv + n_splits - 1U) / n_splits;
  const std::uint32_t p_beg = lo + sp * chunk;
  const std::uint32_t p_end =
      (p_beg < cur_pos + 1U)
          ? ((p_beg + chunk < cur_pos + 1U) ? (p_beg + chunk) : (cur_pos + 1U))
          : p_beg;

  const float* q_vec =
      q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U;
  const float4 q4 = *reinterpret_cast<const float4*>(q_vec + lane * 4U);

  const float* rel_vec =
      (rel != nullptr)
          ? rel + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 16U
          : nullptr;
  const float rv = (rel_vec != nullptr && lane < 16U) ? rel_vec[lane] : 0.0F;
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * 128U;
  const std::size_t kv_head_off = static_cast<std::size_t>(kvh) * 128U + lane * 4U;

  float m = (sp == 0U && wave == 0U && sinks != nullptr)
                ? sinks[static_cast<std::size_t>(tok) * n_q_heads + qh]
                : -1e30F;
  float l = (sp == 0U && wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
  float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

  for (std::uint32_t p = p_beg + wave; p < p_end; p += 8U) {
    const std::size_t kv_off =
        static_cast<std::size_t>(KvSlot(window, p)) * kv_stride + kv_head_off;
    const uint2 k_raw = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const __half2* kh = reinterpret_cast<const __half2*>(&k_raw);
    const float2 k01 = __half22float2(kh[0]);
    const float2 k23 = __half22float2(kh[1]);
    float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
    for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
    float score = dot * scale;
    if (rel_vec != nullptr && rel_bank != nullptr) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        float rb = (lane < 16U) ? (rv * rel_bank[static_cast<std::size_t>(dist) * 16U + lane]) : 0.0F;
        for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
        score += __shfl(rb, 0);
      }
    }
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float w = __expf(score - m_new);
    const uint2 v_raw = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    const __half2* vh = reinterpret_cast<const __half2*>(&v_raw);
    const float2 v01 = __half22float2(vh[0]);
    const float2 v23 = __half22float2(vh[1]);
    acc.x = acc.x * alpha + w * v01.x;
    acc.y = acc.y * alpha + w * v01.y;
    acc.z = acc.z * alpha + w * v23.x;
    acc.w = acc.w * alpha + w * v23.y;
    l = l * alpha + w;
    m = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_acc[8][128];
  if (lane == 0U) {
    smem_m[wave] = m;
    smem_l[wave] = l;
  }
  *reinterpret_cast<float4*>(&smem_acc[wave][lane * 4U]) = acc;
  __syncthreads();

  if (wave == 0U) {
    float m_all = -1e30F;
    for (int w = 0; w < 8; ++w) {
      if (smem_l[w] > 0.0F) m_all = fmaxf(m_all, smem_m[w]);
    }
    float l_tot = 0.0F;
    float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int w = 0; w < 8; ++w) {
      const float lw = smem_l[w];
      if (lw > 0.0F) {
        const float sw = __expf(smem_m[w] - m_all);
        l_tot += sw * lw;
        const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[w][lane * 4U]);
        acc_tot.x += sw * aw.x;
        acc_tot.y += sw * aw.y;
        acc_tot.z += sw * aw.z;
        acc_tot.w += sw * aw.w;
      }
    }
    float* dst = split_buf + ((static_cast<std::size_t>(tok) * n_q_heads + qh) * n_splits + sp) * 130U;
    if (lane == 0U) {
      dst[0] = m_all;
      dst[1] = l_tot;
    }
    *reinterpret_cast<float4*>(dst + 2U + lane * 4U) = acc_tot;
  }
}


template <std::uint32_t kQpg>
__global__ void __launch_bounds__(256) InklingAttnSplitKGqaKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ split_buf, std::uint32_t start_pos,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t window,
    std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
    std::uint32_t rel_extent, float scale, std::uint32_t n_splits) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t kvh = blockIdx.y;
  const std::uint32_t sp = blockIdx.z;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t qh0 = kvh * kQpg;
  const std::uint32_t cur_pos = (d_pos != nullptr ? *d_pos : start_pos) + tok;
  const std::uint32_t lo =
      (window > 0U && cur_pos + 1U > window) ? (cur_pos + 1U - window) : 0U;
  const std::uint32_t total_kv = (cur_pos >= lo) ? (cur_pos - lo + 1U) : 0U;
  const std::uint32_t chunk = (total_kv + n_splits - 1U) / n_splits;
  const std::uint32_t p_beg = lo + sp * chunk;
  const std::uint32_t p_end =
      (p_beg < cur_pos + 1U)
          ? ((p_beg + chunk < cur_pos + 1U) ? (p_beg + chunk) : (cur_pos + 1U))
          : p_beg;

  float4 q4[kQpg];
  float rv[kQpg];
  float m[kQpg];
  float l[kQpg];
  float4 acc[kQpg];
#pragma unroll
  for (std::uint32_t g = 0; g < kQpg; ++g) {
    const std::uint32_t qh = qh0 + g;
    const float* q_vec =
        q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U;
    q4[g] = *reinterpret_cast<const float4*>(q_vec + lane * 4U);
    rv[g] = (rel != nullptr && lane < 16U)
                ? rel[(static_cast<std::size_t>(tok) * n_q_heads + qh) * 16U + lane]
                : 0.0F;
    m[g] = (sp == 0U && wave == 0U && sinks != nullptr)
               ? sinks[static_cast<std::size_t>(tok) * n_q_heads + qh]
               : -1e30F;
    l[g] = (sp == 0U && wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
    acc[g] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  }

  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * 128U;
  const std::size_t kv_head_off = static_cast<std::size_t>(kvh) * 128U + lane * 4U;
  const bool has_rel = (rel != nullptr && rel_bank != nullptr);

  std::uint32_t p = p_beg + wave;
  for (; p + 24U < p_end; p += 32U) {
    uint2 k_raw[4];
    uint2 v_raw[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const std::size_t kv_off =
          static_cast<std::size_t>(KvSlot(window, p + static_cast<std::uint32_t>(u) * 8U)) * kv_stride + kv_head_off;
      k_raw[u] = *reinterpret_cast<const uint2*>(k_cache + kv_off);
      v_raw[u] = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const std::uint32_t pu = p + static_cast<std::uint32_t>(u) * 8U;
      const __half2* kh = reinterpret_cast<const __half2*>(&k_raw[u]);
      const float2 k01 = __half22float2(kh[0]);
      const float2 k23 = __half22float2(kh[1]);
      const __half2* vh = reinterpret_cast<const __half2*>(&v_raw[u]);
      const float2 v01 = __half22float2(vh[0]);
      const float2 v23 = __half22float2(vh[1]);

      float bank_val = 0.0F;
      bool use_rel = false;
      if (has_rel) {
        const std::uint32_t dist = cur_pos - pu;
        if (dist < rel_extent) {
          use_rel = true;
          if (lane < 16U) {
            bank_val = rel_bank[static_cast<std::size_t>(dist) * 16U + lane];
          }
        }
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kQpg; ++g) {
        float dot = q4[g].x * k01.x + q4[g].y * k01.y + q4[g].z * k23.x + q4[g].w * k23.y;
        for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
        float score = dot * scale;
        if (use_rel) {
          float rb = rv[g] * bank_val;
          for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
          score += __shfl(rb, 0);
        }
        const float m_new = fmaxf(m[g], score);
        const float alpha = __expf(m[g] - m_new);
        const float w = __expf(score - m_new);
        acc[g].x = acc[g].x * alpha + w * v01.x;
        acc[g].y = acc[g].y * alpha + w * v01.y;
        acc[g].z = acc[g].z * alpha + w * v23.x;
        acc[g].w = acc[g].w * alpha + w * v23.y;
        l[g] = l[g] * alpha + w;
        m[g] = m_new;
      }
    }
  }
  for (; p < p_end; p += 8U) {
    const std::size_t kv_off =
        static_cast<std::size_t>(KvSlot(window, p)) * kv_stride + kv_head_off;
    const uint2 k_raw = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const __half2* kh = reinterpret_cast<const __half2*>(&k_raw);
    const float2 k01 = __half22float2(kh[0]);
    const float2 k23 = __half22float2(kh[1]);

    const uint2 v_raw = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    const __half2* vh = reinterpret_cast<const __half2*>(&v_raw);
    const float2 v01 = __half22float2(vh[0]);
    const float2 v23 = __half22float2(vh[1]);

    float bank_val = 0.0F;
    bool use_rel = false;
    if (has_rel) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        use_rel = true;
        if (lane < 16U) {
          bank_val = rel_bank[static_cast<std::size_t>(dist) * 16U + lane];
        }
      }
    }

#pragma unroll
    for (std::uint32_t g = 0; g < kQpg; ++g) {
      float dot = q4[g].x * k01.x + q4[g].y * k01.y + q4[g].z * k23.x + q4[g].w * k23.y;
      for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
      float score = dot * scale;
      if (use_rel) {
        float rb = rv[g] * bank_val;
        for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
        score += __shfl(rb, 0);
      }
      const float m_new = fmaxf(m[g], score);
      const float alpha = __expf(m[g] - m_new);
      const float w = __expf(score - m_new);
      acc[g].x = acc[g].x * alpha + w * v01.x;
      acc[g].y = acc[g].y * alpha + w * v01.y;
      acc[g].z = acc[g].z * alpha + w * v23.x;
      acc[g].w = acc[g].w * alpha + w * v23.y;
      l[g] = l[g] * alpha + w;
      m[g] = m_new;
    }
  }

  __shared__ float smem_m[kQpg][8];
  __shared__ float smem_l[kQpg][8];
  __shared__ float smem_acc[kQpg][8][128];
#pragma unroll
  for (std::uint32_t g = 0; g < kQpg; ++g) {
    if (lane == 0U) {
      smem_m[g][wave] = m[g];
      smem_l[g][wave] = l[g];
    }
    *reinterpret_cast<float4*>(&smem_acc[g][wave][lane * 4U]) = acc[g];
  }
  __syncthreads();

  if (wave < kQpg) {
    const std::uint32_t g = wave;
    const std::uint32_t qh = qh0 + g;
    float m_all = -1e30F;
    for (int w = 0; w < 8; ++w) {
      if (smem_l[g][w] > 0.0F) m_all = fmaxf(m_all, smem_m[g][w]);
    }
    float l_tot = 0.0F;
    float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int w = 0; w < 8; ++w) {
      const float lw = smem_l[g][w];
      if (lw > 0.0F) {
        const float sw = __expf(smem_m[g][w] - m_all);
        l_tot += sw * lw;
        const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[g][w][lane * 4U]);
        acc_tot.x += sw * aw.x;
        acc_tot.y += sw * aw.y;
        acc_tot.z += sw * aw.z;
        acc_tot.w += sw * aw.w;
      }
    }
    float* dst = split_buf + ((static_cast<std::size_t>(tok) * n_q_heads + qh) * n_splits + sp) * 130U;
    if (lane == 0U) {
      dst[0] = m_all;
      dst[1] = l_tot;
    }
    *reinterpret_cast<float4*>(dst + 2U + lane * 4U) = acc_tot;
  }
}


template <std::uint32_t kQpg, std::uint32_t kTok>
__global__ void __launch_bounds__(256) InklingAttnSplitKBatchGqaKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ split_buf, std::uint32_t start_pos,
    std::uint32_t window, std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
    std::uint32_t rel_extent, float scale, std::uint32_t n_splits) {
  const std::uint32_t kvh = blockIdx.x;
  const std::uint32_t sp = blockIdx.y;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t qh0 = kvh * kQpg;

  const std::uint32_t last_pos = start_pos + kTok - 1U;
  const std::uint32_t lo =
      (window > 0U && start_pos + 1U > window) ? (start_pos + 1U - window) : 0U;
  const std::uint32_t total_kv = (last_pos >= lo) ? (last_pos - lo + 1U) : 0U;
  const std::uint32_t chunk = (total_kv + n_splits - 1U) / n_splits;
  const std::uint32_t p_beg = lo + sp * chunk;
  const std::uint32_t p_end =
      (p_beg < last_pos + 1U)
          ? ((p_beg + chunk < last_pos + 1U) ? (p_beg + chunk) : (last_pos + 1U))
          : p_beg;

  __shared__ float4 s_q[kTok][kQpg][32];
  __shared__ float s_rv[kTok][kQpg][16];
  if (wave < kTok) {
    const std::uint32_t t = wave;
#pragma unroll
    for (std::uint32_t g = 0; g < kQpg; ++g) {
      const std::uint32_t qh = qh0 + g;
      const float* q_vec =
          q + (static_cast<std::size_t>(t) * n_q_heads + qh) * 128U;
      s_q[t][g][lane] = *reinterpret_cast<const float4*>(q_vec + lane * 4U);
      if (lane < 16U) {
        s_rv[t][g][lane] =
            (rel != nullptr)
                ? rel[(static_cast<std::size_t>(t) * n_q_heads + qh) * 16U + lane]
                : 0.0F;
      }
    }
  }
  __syncthreads();

  float4 q4[kTok][kQpg];
  float rv[kTok][kQpg];
  float m[kTok][kQpg];
  float l[kTok][kQpg];
  float4 acc[kTok][kQpg];
#pragma unroll
  for (std::uint32_t t = 0; t < kTok; ++t) {
#pragma unroll
    for (std::uint32_t g = 0; g < kQpg; ++g) {
      const std::uint32_t qh = qh0 + g;
      q4[t][g] = s_q[t][g][lane];
      rv[t][g] = (lane < 16U) ? s_rv[t][g][lane] : 0.0F;
      m[t][g] = (sp == 0U && wave == 0U && sinks != nullptr)
                    ? sinks[static_cast<std::size_t>(t) * n_q_heads + qh]
                    : -1e30F;
      l[t][g] = (sp == 0U && wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
      acc[t][g] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
  }
  __syncthreads();

  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * 128U;
  const std::size_t kv_head_off = static_cast<std::size_t>(kvh) * 128U + lane * 4U;
  const bool has_rel = (rel != nullptr && rel_bank != nullptr);

  for (std::uint32_t p = p_beg + wave; p < p_end; p += 8U) {
    const std::size_t kv_off =
        static_cast<std::size_t>(KvSlot(window, p)) * kv_stride + kv_head_off;
    const uint2 k_raw = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const __half2* kh = reinterpret_cast<const __half2*>(&k_raw);
    const float2 k01 = __half22float2(kh[0]);
    const float2 k23 = __half22float2(kh[1]);

    const uint2 v_raw = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    const __half2* vh = reinterpret_cast<const __half2*>(&v_raw);
    const float2 v01 = __half22float2(vh[0]);
    const float2 v23 = __half22float2(vh[1]);

#pragma unroll
    for (std::uint32_t t = 0; t < kTok; ++t) {
      const std::uint32_t cur_pos = start_pos + t;
      if (p > cur_pos) continue;
      if (window > 0U && p + window <= cur_pos) continue;

      float bank_val = 0.0F;
      bool use_rel = false;
      if (has_rel) {
        const std::uint32_t dist = cur_pos - p;
        if (dist < rel_extent) {
          use_rel = true;
          if (lane < 16U) {
            bank_val = rel_bank[static_cast<std::size_t>(dist) * 16U + lane];
          }
        }
      }

#pragma unroll
      for (std::uint32_t g = 0; g < kQpg; ++g) {
        float dot = q4[t][g].x * k01.x + q4[t][g].y * k01.y +
                    q4[t][g].z * k23.x + q4[t][g].w * k23.y;
        for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
        float score = dot * scale;
        if (use_rel) {
          float rb = rv[t][g] * bank_val;
          for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
          score += __shfl(rb, 0);
        }
        const float m_new = fmaxf(m[t][g], score);
        const float alpha = __expf(m[t][g] - m_new);
        const float w = __expf(score - m_new);
        acc[t][g].x = acc[t][g].x * alpha + w * v01.x;
        acc[t][g].y = acc[t][g].y * alpha + w * v01.y;
        acc[t][g].z = acc[t][g].z * alpha + w * v23.x;
        acc[t][g].w = acc[t][g].w * alpha + w * v23.y;
        l[t][g] = l[t][g] * alpha + w;
        m[t][g] = m_new;
      }
    }
  }

  __shared__ float smem_m[kQpg][8];
  __shared__ float smem_l[kQpg][8];
  __shared__ float smem_acc[kQpg][8][128];

  for (std::uint32_t t = 0; t < kTok; ++t) {
#pragma unroll
    for (std::uint32_t g = 0; g < kQpg; ++g) {
      if (lane == 0U) {
        smem_m[g][wave] = m[t][g];
        smem_l[g][wave] = l[t][g];
      }
      *reinterpret_cast<float4*>(&smem_acc[g][wave][lane * 4U]) = acc[t][g];
    }
    __syncthreads();

    if (wave < kQpg) {
      const std::uint32_t g = wave;
      const std::uint32_t qh = qh0 + g;
      float m_all = -1e30F;
      for (int w = 0; w < 8; ++w) {
        if (smem_l[g][w] > 0.0F) m_all = fmaxf(m_all, smem_m[g][w]);
      }
      float l_tot = 0.0F;
      float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      for (int w = 0; w < 8; ++w) {
        const float lw = smem_l[g][w];
        if (lw > 0.0F) {
          const float sw = __expf(smem_m[g][w] - m_all);
          l_tot += sw * lw;
          const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[g][w][lane * 4U]);
          acc_tot.x += sw * aw.x;
          acc_tot.y += sw * aw.y;
          acc_tot.z += sw * aw.z;
          acc_tot.w += sw * aw.w;
        }
      }
      float* dst = split_buf + ((static_cast<std::size_t>(t) * n_q_heads + qh) * n_splits + sp) * 130U;
      if (lane == 0U) {
        dst[0] = m_all;
        dst[1] = l_tot;
      }
      *reinterpret_cast<float4*>(dst + 2U + lane * 4U) = acc_tot;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(32) InklingAttnSplitKMergeKernel(
    const float* __restrict__ split_buf, float* __restrict__ out,
    std::uint32_t n_q_heads, std::uint32_t n_splits) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  float m_all = -1e30F;
  float l_tot = 0.0F;
  float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  for (std::uint32_t sp = 0; sp < n_splits; ++sp) {
    const float* src = split_buf + ((static_cast<std::size_t>(tok) * n_q_heads + qh) * n_splits + sp) * 130U;
    const float ms = src[0];
    const float ls = src[1];
    if (ls <= 0.0F) continue;
    const float4 as = *reinterpret_cast<const float4*>(src + 2U + lane * 4U);
    if (l_tot <= 0.0F) {
      m_all = ms;
      l_tot = ls;
      acc_tot = as;
    } else {
      const float m_new = fmaxf(m_all, ms);
      const float a_old = __expf(m_all - m_new);
      const float a_new = __expf(ms - m_new);
      l_tot = l_tot * a_old + ls * a_new;
      acc_tot.x = acc_tot.x * a_old + as.x * a_new;
      acc_tot.y = acc_tot.y * a_old + as.y * a_new;
      acc_tot.z = acc_tot.z * a_old + as.z * a_new;
      acc_tot.w = acc_tot.w * a_old + as.w * a_new;
      m_all = m_new;
    }
  }
  const float inv_l = (l_tot > 0.0F) ? (1.0F / l_tot) : 0.0F;
  *reinterpret_cast<float4*>(
      out + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U + lane * 4U) =
      make_float4(acc_tot.x * inv_l, acc_tot.y * inv_l,
                acc_tot.z * inv_l, acc_tot.w * inv_l);
}

__global__ void InklingAttnKernel(
    const float* q, const __half* k_cache, const __half* v_cache,
    const float* sinks, const float* rel, const float* rel_bank, float* out,
    std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t min_pos_base, std::uint32_t window, std::uint32_t n_q_heads,
    std::uint32_t n_kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_extent, float scale) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) return;

  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = start_pos + tok;
  const std::uint32_t min_pos =
      (window > 0 && cur_pos + 1 > window) ? (cur_pos + 1 - window) : 0U;
  const std::uint32_t lo = min_pos > min_pos_base ? min_pos : min_pos_base;

  const float* q_vec =
      q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * head_dim;
  const float q_val = q_vec[d];
  const float* rel_vec =
      (rel != nullptr)
          ? rel + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 16
          : nullptr;
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * head_dim;

  float m = (sinks != nullptr)
                ? sinks[static_cast<std::size_t>(tok) * n_q_heads + qh]
                : -1e30F;
  float l = (sinks != nullptr) ? 1.0F : 0.0F;
  float acc = 0.0F;

  for (std::uint32_t p = lo; p <= cur_pos; ++p) {
    const std::size_t kv_off =
        static_cast<std::size_t>(KvSlot(window, p)) * kv_stride +
        static_cast<std::size_t>(kvh) * head_dim;
    float dot = q_val * __half2float(k_cache[kv_off + d]);
    __shared__ float s_dot[4];
    for (int off = 16; off > 0; off /= 2) dot += __shfl_down(dot, off);
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) s_dot[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float t = (lane < 4) ? s_dot[lane] : 0.0F;
      for (int off = 16; off > 0; off /= 2) t += __shfl_down(t, off);
      if (lane == 0) s_dot[0] = t * scale;
    }
    __syncthreads();
    float score = s_dot[0];
    __syncthreads();
    if (rel_vec != nullptr && rel_bank != nullptr) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        const float* bank_row = rel_bank + static_cast<std::size_t>(dist) * 16U;
        float rb = 0.0F;
        for (std::uint32_t e = 0; e < 16; ++e) {
          rb += rel_vec[e] * bank_row[e];
        }
        score += rb;
      }
    }
    __syncthreads();
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float w = __expf(score - m_new);
    acc = acc * alpha + w * __half2float(v_cache[kv_off + d]);
    l = l * alpha + w;
    m = m_new;
  }

  out[(static_cast<std::size_t>(tok) * n_q_heads + qh) * head_dim + d] =
      (l > 0.0F) ? (acc / l) : 0.0F;
  (void)n_tokens;
}

// out = attn_out * sigmoid(gate) elementwise over the full q_dim, in memory
// order; out may alias attn_out.
template<typename Out>
__global__ void SigmoidGateMulKernel(const float* attn_out, const float* gate,
                                     Out* out, std::uint32_t quads) {
  const std::uint32_t first = blockIdx.x * 1024U;
  for (std::uint32_t j = 0; j < 4U; ++j) {
    const std::uint32_t i = first + j * 256U + threadIdx.x;
    if (i >= quads)
      return;
    const float4 v = reinterpret_cast<const float4*>(attn_out)[i];
    const float4 g = reinterpret_cast<const float4*>(gate)[i];
    StoreQuad(out, i,
              make_float4(v.x * SigmoidF(g.x), v.y * SigmoidF(g.y),
                          v.z * SigmoidF(g.z), v.w * SigmoidF(g.w)));
  }
}

// Wave32 parallel top-8 sigmoid router (replaces single-thread dim3(1) loop;
// exact tie-break: smallest expert index wins on equal score).
__global__ void __launch_bounds__(32) SigmoidRouterTop8Wave32Kernel(
    const float* __restrict__ logits, const float* __restrict__ bias,
    std::int32_t* __restrict__ ids, float* __restrict__ weights,
    std::uint32_t n_experts, std::uint32_t top_k, float route_scale,
    float eps) {
  __shared__ float s_sel[512];
  __shared__ float s_prob[512];
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;
  const float* row = logits + static_cast<std::size_t>(tok) * n_experts;
  for (std::uint32_t e = lane; e < n_experts; e += 32U) {
    const float p = SigmoidF(row[e]);
    const float b = (bias != nullptr) ? bias[e] : 0.0F;
    s_prob[e] = p;
    s_sel[e] = p + b;
  }
  __syncwarp();
  std::int32_t* out_ids = ids + static_cast<std::size_t>(tok) * top_k;
  float* out_w = weights + static_cast<std::size_t>(tok) * top_k;
  float best_prob[8];
  int best_idx[8];
  for (std::uint32_t k = 0; k < top_k; ++k) {
    float lv = -1e30F;
    int li = 0x7FFFFFFF;
    for (std::uint32_t e = lane; e < n_experts; e += 32U) {
      const float v = s_sel[e];
      if (v > lv) {
        lv = v;
        li = static_cast<int>(e);
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float ov = __shfl_xor(lv, off);
      const int oi = __shfl_xor(li, off);
      if (ov > lv || (ov == lv && oi < li)) {
        lv = ov;
        li = oi;
      }
    }
    if (lane == 0U) {
      best_idx[k] = li;
      best_prob[k] = (li < static_cast<int>(n_experts)) ? s_prob[li] : 0.0F;
      if (li < static_cast<int>(n_experts)) s_sel[li] = -1e30F;
    }
    __syncwarp();
  }
  if (lane == 0U) {
    float sum = 0.0F;
    for (std::uint32_t k = 0; k < top_k; ++k) sum += best_prob[k];
    const float inv = 1.0F / (sum + eps);
    for (std::uint32_t k = 0; k < top_k; ++k) {
      out_ids[k] = best_idx[k];
      out_w[k] = best_prob[k] * inv * route_scale;
    }
  }
}

__global__ void SigmoidRouterTop8Kernel(const float* logits, const float* bias,
                                        std::int32_t* ids, float* weights,
                                        std::uint32_t n_experts,
                                        std::uint32_t top_k, float route_scale,
                                        float eps) {
  const std::uint32_t tok = blockIdx.x;
  if (threadIdx.x != 0) return;

  const float* row = logits + static_cast<std::size_t>(tok) * n_experts;
  std::int32_t* out_ids = ids + static_cast<std::size_t>(tok) * top_k;
  float* out_w = weights + static_cast<std::size_t>(tok) * top_k;

  constexpr int kMaxK = 8;
  float best_sel[kMaxK];
  float best_prob[kMaxK];
  int best_idx[kMaxK];
  for (std::uint32_t k = 0; k < top_k; ++k) {
    best_sel[k] = -1e30F;
    best_prob[k] = 0.0F;
    best_idx[k] = -1;
  }

  for (std::uint32_t e = 0; e < n_experts; ++e) {
    const float p = SigmoidF(row[e]);
    const float b = (bias != nullptr) ? bias[e] : 0.0F;
    const float sel = p + b;
    if (sel > best_sel[top_k - 1]) {
      best_sel[top_k - 1] = sel;
      best_prob[top_k - 1] = p;
      best_idx[top_k - 1] = static_cast<int>(e);
      for (int j = static_cast<int>(top_k) - 1; j > 0; --j) {
        if (best_sel[j] > best_sel[j - 1]) {
          float ts = best_sel[j - 1];
          best_sel[j - 1] = best_sel[j];
          best_sel[j] = ts;
          float tp = best_prob[j - 1];
          best_prob[j - 1] = best_prob[j];
          best_prob[j] = tp;
          int ti = best_idx[j - 1];
          best_idx[j - 1] = best_idx[j];
          best_idx[j] = ti;
        } else {
          break;
        }
      }
    }
  }

  float sum = 0.0F;
  for (std::uint32_t k = 0; k < top_k; ++k) sum += best_prob[k];
  const float inv = 1.0F / (sum + eps);
  for (std::uint32_t k = 0; k < top_k; ++k) {
    out_ids[k] = best_idx[k];
    out_w[k] = best_prob[k] * inv * route_scale;
  }
}

__global__ void SituFuseHalfToF16Kernel(const __half* __restrict__ gateup,
                                        __half* __restrict__ act16,
                                        std::uint32_t ff) {
  const std::size_t row = blockIdx.x;
  const __half* gu = gateup + row * (2ULL * ff);
  __half* dst = act16 + row * ff;
  if ((ff & 7U) == 0U) {
    const std::uint32_t n8 = ff >> 3;
    const uint4* g8 = reinterpret_cast<const uint4*>(gu);
    const uint4* u8 = reinterpret_cast<const uint4*>(gu + ff);
    uint4* d8 = reinterpret_cast<uint4*>(dst);
    for (std::uint32_t idx = threadIdx.x; idx < n8; idx += blockDim.x) {
      const uint4 gv = g8[idx];
      const uint4 uv = u8[idx];
      const __half2* gh = reinterpret_cast<const __half2*>(&gv);
      const __half2* uh = reinterpret_cast<const __half2*>(&uv);
      uint4 outv;
      __half2* oh = reinterpret_cast<__half2*>(&outv);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float2 gf = __half22float2(gh[j]);
        const float2 uf = __half22float2(uh[j]);
        const float r0 = (4.0F * tanhf(gf.x * 0.25F)) * SigmoidF(gf.x) * (25.0F * tanhf(uf.x * 0.04F));
        const float r1 = (4.0F * tanhf(gf.y * 0.25F)) * SigmoidF(gf.y) * (25.0F * tanhf(uf.y * 0.04F));
        oh[j] = __floats2half2_rn(r0, r1);
      }
      d8[idx] = outv;
    }
    return;
  }
  for (std::uint32_t i = threadIdx.x; i < ff; i += blockDim.x) {
    const float g = __half2float(gu[i]);
    const float u = __half2float(gu[ff + i]);
    const float gs = 4.0F * tanhf(g * 0.25F);
    const float us = 25.0F * tanhf(u * 0.04F);
    dst[i] = __float2half(gs * SigmoidF(g) * us);
  }
}

__global__ void MoeEpilogueHalfKernel(const __half* __restrict__ expert_out,
                                      const float* __restrict__ weights,
                                      float* __restrict__ out, std::uint32_t k,
                                      std::uint32_t dim) {
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim) return;
  const std::size_t base_slot = static_cast<std::size_t>(tok) * k;
  float sum = 0.0F;
  for (std::uint32_t i = 0; i < k; ++i) {
    sum += weights[base_slot + i] *
           __half2float(expert_out[(base_slot + i) * dim + c]);
  }
  out[static_cast<std::size_t>(tok) * dim + c] = sum;
}

__global__ void SituFuseToF16Kernel(const float* __restrict__ gateup,
                                    __half* __restrict__ act16,
                                    std::uint32_t ff) {
  const std::size_t row = blockIdx.x;
  const float* gu = gateup + row * (2ULL * ff);
  __half* dst = act16 + row * ff;
  for (std::uint32_t i = threadIdx.x; i < ff; i += blockDim.x) {
    const float g = gu[i];
    const float u = gu[ff + i];
    const float gs = 4.0F * tanhf(g * 0.25F);
    const float us = 25.0F * tanhf(u * 0.04F);
    dst[i] = __float2half(gs * SigmoidF(g) * us);
  }
}

__global__ void SituFuseKernel(const float* gateup, float* act,
                               std::uint32_t ff) {
  const std::size_t row = blockIdx.x;
  for (std::uint32_t i = threadIdx.x; i < ff; i += blockDim.x) {
    const float g = gateup[row * (2 * ff) + i];
    const float u = gateup[row * (2 * ff) + ff + i];
    const float gs = 4.0F * tanhf(g * 0.25F);
    const float us = 25.0F * tanhf(u * 0.04F);
    act[row * ff + i] = gs * SigmoidF(g) * us;
  }
}

__global__ void GatherRowsKernel(const float* x, const std::int32_t* list,
                                 float* out, std::uint32_t batch,
                                 std::uint32_t hidden) {
  const std::uint32_t r = blockIdx.x;
  if (r >= batch) return;
  const std::int32_t src = list[r];
  const float* src_row = x + static_cast<std::size_t>(src) * hidden;
  float* dst_row = out + static_cast<std::size_t>(r) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dst_row[i] = (src >= 0) ? src_row[i] : 0.0F;
  }
}

__global__ void ScatterAddWeightedKernel(const float* x, const float* weights,
                                          const std::int32_t* list, float* out,
                                          std::uint32_t batch,
                                          std::uint32_t hidden) {
  const std::uint32_t r = blockIdx.x;
  if (r >= batch) return;
  const std::int32_t dst = list[r];
  if (dst < 0) return;
  const float w = weights[r];
  const float* src_row = x + static_cast<std::size_t>(r) * hidden;
  float* dst_row = out + static_cast<std::size_t>(dst) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    // Fixed slot order per expert loop on the host keeps this deterministic.
    dst_row[i] += w * src_row[i];
  }
}

// Bank attention with one query per output. The bank row and the extra state
// stay in registers, so norms, dots and the mix share a single read. `push`
// also appends the extra state to the bank.
constexpr std::uint32_t kMaxResStates = 5;
template<std::uint32_t kStates, std::uint32_t kOuts, typename Out>
__global__ void __launch_bounds__(256)
    ResAttnMixKernel(float* bank, std::uint32_t n_bank,
                     std::uint32_t bank_stride, const float* extra, bool push,
                     const float* query, Out* out0, Out* out1, Out* out2,
                     std::uint32_t hidden, float scale, float eps) {
  constexpr std::uint32_t kSums = kStates * (1U + kOuts);
  __shared__ float s_part[8][kSums];
  const std::size_t tok = blockIdx.x;
  const std::uint32_t quads = hidden / 4U;
  float* tok_bank = bank + tok * bank_stride;
  float4 v[kStates][kRowQuads];
#pragma unroll
  for (std::uint32_t s = 0; s < kStates; ++s) {
    const float4* st = reinterpret_cast<const float4*>(
        s < n_bank ? tok_bank + static_cast<std::size_t>(s) * hidden
                   : extra + tok * hidden);
#pragma unroll
    for (std::uint32_t j = 0; j < kRowQuads; ++j) {
      const std::uint32_t i = threadIdx.x + j * 256U;
      v[s][j] = i < quads ? st[i] : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
  }
  float part[kSums] = {};
#pragma unroll
  for (std::uint32_t j = 0; j < kRowQuads; ++j) {
    const std::uint32_t i = threadIdx.x + j * 256U;
    if (i >= quads)
      continue;
    if (push)
      StoreQuad(tok_bank + static_cast<std::size_t>(n_bank) * hidden, i,
                v[kStates - 1U][j]);
    float4 q[kOuts];
#pragma unroll
    for (std::uint32_t o = 0; o < kOuts; ++o)
      q[o] = reinterpret_cast<const float4*>(
          query + static_cast<std::size_t>(o) * hidden)[i];
#pragma unroll
    for (std::uint32_t s = 0; s < kStates; ++s) {
      part[s] += Dot4(v[s][j], v[s][j]);
#pragma unroll
      for (std::uint32_t o = 0; o < kOuts; ++o)
        part[kStates * (1U + o) + s] += Dot4(q[o], v[s][j]);
    }
  }
#pragma unroll
  for (std::uint32_t e = 0; e < kSums; ++e) {
    part[e] = WaveSum(part[e]);
    if (threadIdx.x % 32U == 0U)
      s_part[threadIdx.x / 32U][e] = part[e];
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t e = 0; e < kSums; ++e) {
    part[e] = 0.0F;
#pragma unroll
    for (std::uint32_t k = 0; k < 8U; ++k)
      part[e] += s_part[k][e];
  }
  Out* const outs[3] = {out0, out1, out2};
#pragma unroll
  for (std::uint32_t o = 0; o < kOuts; ++o) {
    float w[kStates];
    float inv[kStates];
    float top = -1e30F;
#pragma unroll
    for (std::uint32_t s = 0; s < kStates; ++s) {
      inv[s] = rsqrtf(part[s] / static_cast<float>(hidden) + eps);
      w[s] = part[kStates * (1U + o) + s] * inv[s] * scale;
      top = fmaxf(top, w[s]);
    }
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t s = 0; s < kStates; ++s) {
      w[s] = expf(w[s] - top);
      sum += w[s];
    }
#pragma unroll
    for (std::uint32_t s = 0; s < kStates; ++s)
      w[s] *= inv[s] / sum;
#pragma unroll
    for (std::uint32_t j = 0; j < kRowQuads; ++j) {
      const std::uint32_t i = threadIdx.x + j * 256U;
      if (i >= quads)
        continue;
      float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
#pragma unroll
      for (std::uint32_t s = 0; s < kStates; ++s) {
        acc.x += w[s] * v[s][j].x;
        acc.y += w[s] * v[s][j].y;
        acc.z += w[s] * v[s][j].z;
        acc.w += w[s] * v[s][j].w;
      }
      StoreQuad(outs[o] + tok * hidden, i, acc);
    }
  }
}

template<std::uint32_t kStates, typename Out>
void LaunchResAttnMix(std::uint32_t n_states, std::uint32_t n_tokens,
                      float* bank, std::uint32_t n_bank, std::uint32_t stride,
                      const float* extra, bool push, const float* query,
                      Out* out0, Out* out1, Out* out2, std::uint32_t hidden,
                      float scale, hipStream_t stream) {
  if constexpr (kStates < kMaxResStates) {
    if (n_states != kStates)
      return LaunchResAttnMix<kStates + 1U>(n_states, n_tokens, bank, n_bank,
                                            stride, extra, push, query, out0,
                                            out1, out2, hidden, scale, stream);
  }
  if (out1 != nullptr)
    hipLaunchKernelGGL((ResAttnMixKernel<kStates, 3U, Out>), dim3(n_tokens),
                       dim3(256), 0, stream, bank, n_bank, stride, extra, push,
                       query, out0, out1, out2, hidden, scale, 1e-6F);
  else
    hipLaunchKernelGGL((ResAttnMixKernel<kStates, 1U, Out>), dim3(n_tokens),
                       dim3(256), 0, stream, bank, n_bank, stride, extra, push,
                       query, out0, out1, out2, hidden, scale, 1e-6F);
}

// Multi-query attention over a small state bank (message / residual paths).
// Keys and values are RMS-normalized in passing (matching the reference,
// which attends over normalized states for both).
__global__ void MultiQueryResAttnDirectKernel(
    float* bank, std::uint32_t n_bank, std::uint32_t bank_stride,
    const float* extra_state, bool push_extra_to_bank, const float* queries,
    std::uint32_t n_queries, float* out0, float* out1, float* out2,
    std::uint32_t hidden, float scale, float eps) {
  const std::uint32_t tok = blockIdx.x;
  float* tok_bank =
      (bank != nullptr) ? (bank + static_cast<std::size_t>(tok) * bank_stride)
                        : nullptr;
  const float* tok_extra =
      (extra_state != nullptr)
          ? (extra_state + static_cast<std::size_t>(tok) * hidden)
          : nullptr;
  std::uint32_t n_states = n_bank + ((tok_extra != nullptr) ? 1U : 0U);
  __shared__ float s_tmp[16];
  __shared__ float s_w[24 * 16];
  if (n_states > 16) n_states = 16;
  if (n_queries > 24) n_queries = 24;

  auto state_ptr = [&](std::uint32_t s) -> const float* {
    if (s < n_bank) return tok_bank + static_cast<std::size_t>(s) * hidden;
    return tok_extra;
  };

  for (std::uint32_t s = 0; s < n_states; ++s) {
    const float* st = state_ptr(s);
    const bool do_push = (push_extra_to_bank && s == n_bank && tok_bank != nullptr);
    float* dst_bank =
        do_push ? (tok_bank + static_cast<std::size_t>(n_bank) * hidden)
                : nullptr;
    float sum = 0.0F;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
      const float v = st[i];
      if (do_push) dst_bank[i] = v;
      sum += v * v;
    }
    s_tmp[s] = rsqrtf(BlockHiddenSum(sum) / static_cast<float>(hidden) + eps);
  }
  __syncthreads();

  for (std::uint32_t q = 0; q < n_queries; ++q) {
    const float* qq = queries + static_cast<std::size_t>(q) * hidden;
    for (std::uint32_t s = 0; s < n_states; ++s) {
      const float* st = state_ptr(s);
      const float inv = s_tmp[s];
      float dot = 0.0F;
      for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
        dot += qq[i] * st[i] * inv;
      }
      s_w[q * 16 + s] = BlockHiddenSum(dot) * scale;
    }
  }
  __syncthreads();

  if (threadIdx.x == 0) {
    for (std::uint32_t q = 0; q < n_queries; ++q) {
      float m = -1e30F;
      for (std::uint32_t s = 0; s < n_states; ++s) {
        const float v = s_w[q * 16 + s];
        if (v > m) m = v;
      }
      float l = 0.0F;
      for (std::uint32_t s = 0; s < n_states; ++s) {
        const float w = expf(s_w[q * 16 + s] - m);
        s_w[q * 16 + s] = w;
        l += w;
      }
      const float inv = (l > 0.0F) ? (1.0F / l) : 0.0F;
      for (std::uint32_t s = 0; s < n_states; ++s) s_w[q * 16 + s] *= inv;
    }
  }
  __syncthreads();

  if (out1 != nullptr && out2 != nullptr && n_queries == 3U) {
    float* o0 = out0 + static_cast<std::size_t>(tok) * hidden;
    float* o1 = out1 + static_cast<std::size_t>(tok) * hidden;
    float* o2 = out2 + static_cast<std::size_t>(tok) * hidden;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
      float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F;
      for (std::uint32_t s = 0; s < n_states; ++s) {
        const float nv = state_ptr(s)[i] * s_tmp[s];
        a0 += s_w[0 * 16 + s] * nv;
        a1 += s_w[1 * 16 + s] * nv;
        a2 += s_w[2 * 16 + s] * nv;
      }
      o0[i] = a0;
      o1[i] = a1;
      o2[i] = a2;
    }
  } else {
    float* tok_out = out0 + static_cast<std::size_t>(tok) * hidden;
    const float qinv =
        (n_queries > 0) ? (1.0F / static_cast<float>(n_queries)) : 0.0F;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
      float acc = 0.0F;
      for (std::uint32_t s = 0; s < n_states; ++s) {
        float wsum_q = 0.0F;
        for (std::uint32_t q = 0; q < n_queries; ++q) {
          wsum_q += s_w[q * 16 + s];
        }
        acc += wsum_q * state_ptr(s)[i] * s_tmp[s];
      }
      tok_out[i] = acc * qinv;
    }
  }
}

__device__ __forceinline__ float Widen(float v) {
  return v;
}
__device__ __forceinline__ float Widen(__half v) {
  return __half2float(v);
}

template<typename Row>
__global__ void __launch_bounds__(256) FuseGateProjApplyWmmaPrefillKernel(
    const Row* __restrict__ h, const Row* __restrict__ msg,
    const float* __restrict__ g64, const __half* __restrict__ forget_w,
    const __half* __restrict__ gain_w, Row* __restrict__ out,
    std::uint32_t n_tokens, std::uint32_t hidden) {
  __shared__ __half s_g[32][72];
  __shared__ __half s_fw[64][72];
  __shared__ __half s_gw[64][72];

  const std::uint32_t tok_base = blockIdx.y * 32U;
  const std::uint32_t h_base = blockIdx.x * 64U;
  const std::uint32_t tid = threadIdx.x;

  // Load g64[32][64] -> s_g (32 * 64 = 2048 elems; 256 threads * 8 = 2048)
  for (std::uint32_t idx = tid; idx < 32U * 16U; idx += 256U) {
    const std::uint32_t tr = idx >> 4;
    const std::uint32_t kc = (idx & 15U) << 2;
    const std::uint32_t tok = tok_base + tr;
    if (tok < n_tokens) {
      const float4 gv = *reinterpret_cast<const float4*>(
          g64 + static_cast<std::size_t>(tok) * 64U + kc);
      s_g[tr][kc + 0] = __float2half(gv.x);
      s_g[tr][kc + 1] = __float2half(gv.y);
      s_g[tr][kc + 2] = __float2half(gv.z);
      s_g[tr][kc + 3] = __float2half(gv.w);
    } else {
      s_g[tr][kc + 0] = __float2half(0.0F);
      s_g[tr][kc + 1] = __float2half(0.0F);
      s_g[tr][kc + 2] = __float2half(0.0F);
      s_g[tr][kc + 3] = __float2half(0.0F);
    }
  }

  // Load forget_w[64][64] and gain_w[64][64] (64 * 8 uint4 = 512 uint4)
  for (std::uint32_t idx = tid; idx < 64U * 8U; idx += 256U) {
    const std::uint32_t hr = idx >> 3;
    const std::uint32_t kc = (idx & 7U) << 3;
    const std::uint32_t hi = h_base + hr;
    if (hi < hidden) {
      *reinterpret_cast<uint4*>(&s_fw[hr][kc]) = *reinterpret_cast<const uint4*>(
          forget_w + static_cast<std::size_t>(hi) * 64U + kc);
      *reinterpret_cast<uint4*>(&s_gw[hr][kc]) = *reinterpret_cast<const uint4*>(
          gain_w + static_cast<std::size_t>(hi) * 64U + kc);
    } else {
      *reinterpret_cast<uint4*>(&s_fw[hr][kc]) = make_uint4(0, 0, 0, 0);
      *reinterpret_cast<uint4*>(&s_gw[hr][kc]) = make_uint4(0, 0, 0, 0);
    }
  }
  __syncthreads();

  const std::uint32_t wave = tid >> 5;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t sub = lane & 15U;
  const std::uint32_t half_id = lane >> 4;
  const std::uint32_t wt = wave & 1U;
  const std::uint32_t wh = wave >> 1;

  InklingV8f fg_acc = {};
  InklingV8f mg_acc = {};
#pragma unroll
  for (std::uint32_t k = 0; k < 4U; ++k) {
    const InklingV16h g_frag = InklingLoadFrag(&s_g[wt * 16U + sub][k * 16U]);
    const InklingV16h fw_frag = InklingLoadFrag(&s_fw[wh * 16U + sub][k * 16U]);
    const InklingV16h gw_frag = InklingLoadFrag(&s_gw[wh * 16U + sub][k * 16U]);
    fg_acc = InklingWmma(g_frag, fw_frag, fg_acc);
    mg_acc = InklingWmma(g_frag, gw_frag, mg_acc);
  }

  const std::uint32_t hi = h_base + wh * 16U + sub;
  if (hi < hidden) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const std::uint32_t tok = tok_base + wt * 16U + static_cast<std::uint32_t>(e) * 2U + half_id;
      if (tok < n_tokens) {
        const std::size_t off = static_cast<std::size_t>(tok) * hidden + hi;
        const float v = (1.0F - tanhf(fg_acc[e])) * Widen(h[off]) +
                        tanhf(mg_acc[e]) * Widen(msg[off]);
        if constexpr (std::is_same_v<Row, __half>)
          out[off] = __float2half(v);
        else
          out[off] = v;
      }
    }
  }
}

__global__ void __launch_bounds__(256) FuseGateProjApplyWave64T8Kernel(
    const float* __restrict__ h, const float* __restrict__ msg,
    const float* __restrict__ g64, const __half* __restrict__ forget_w,
    const __half* __restrict__ gain_w, float* __restrict__ out,
    std::uint32_t hidden) {
  __shared__ float4 sg4[16];
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (tid < 16U) {
    sg4[tid] = reinterpret_cast<const float4*>(
        g64 + static_cast<std::size_t>(tok) * 64U)[tid];
  }
  __syncthreads();
  const std::uint32_t row_in_blk = tid >> 3;
  const std::uint32_t sub = tid & 7U;
  const std::uint32_t i = blockIdx.y * 32U + row_in_blk;
  if (i >= hidden) return;
  const float4 g0 = sg4[sub * 2U];
  const float4 g1 = sg4[sub * 2U + 1U];
  const uint4 fw = reinterpret_cast<const uint4*>(
      forget_w + static_cast<std::size_t>(i) * 64U)[sub];
  const uint4 gw = reinterpret_cast<const uint4*>(
      gain_w + static_cast<std::size_t>(i) * 64U)[sub];
  const __half2* f2 = reinterpret_cast<const __half2*>(&fw);
  const __half2* m2 = reinterpret_cast<const __half2*>(&gw);
  const float2 f0 = __half22float2(f2[0]), f1 = __half22float2(f2[1]);
  const float2 f2v = __half22float2(f2[2]), f3 = __half22float2(f2[3]);
  const float2 m0 = __half22float2(m2[0]), m1 = __half22float2(m2[1]);
  const float2 m2v = __half22float2(m2[2]), m3 = __half22float2(m2[3]);
  float fp[4] = {f0.x * g0.x + f0.y * g0.y, f1.x * g0.z + f1.y * g0.w,
                 f2v.x * g1.x + f2v.y * g1.y, f3.x * g1.z + f3.y * g1.w};
  float mp[4] = {m0.x * g0.x + m0.y * g0.y, m1.x * g0.z + m1.y * g0.w,
                 m2v.x * g1.x + m2v.y * g1.y, m3.x * g1.z + m3.y * g1.w};
#pragma unroll
  for (int j = 0; j < 4; ++j) {
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      fp[j] += __shfl_xor(fp[j], off);
      mp[j] += __shfl_xor(mp[j], off);
    }
  }
  const float fg = (fp[0] + fp[2]) + (fp[1] + fp[3]);
  const float mg = (mp[0] + mp[2]) + (mp[1] + mp[3]);
  if (sub == 0U) {
    const std::size_t off = static_cast<std::size_t>(tok) * hidden + i;
    out[off] = (1.0F - tanhf(fg)) * h[off] + tanhf(mg) * msg[off];
  }
}

__global__ void __launch_bounds__(256) FusedPairNormDownLds8Kernel(
    const float* __restrict__ h, const float* __restrict__ msg,
    const __half* __restrict__ down_w, float* __restrict__ out,
    std::uint32_t rank, std::uint32_t hs, float eps) {
  __shared__ float4 s_h[kMaxRowHidden / 4U];
  __shared__ float4 s_m[kMaxRowHidden / 4U];
  __shared__ float sm_h[8], sm_m[8];
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid >> 5;
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t row = blockIdx.x * 8U + wave;
  const float4* h4 =
      reinterpret_cast<const float4*>(h + static_cast<std::size_t>(tok) * hs);
  const float4* m4 =
      reinterpret_cast<const float4*>(msg + static_cast<std::size_t>(tok) * hs);
  const std::uint32_t hs4 = hs >> 2;
  float ss_h = 0.0F, ss_m = 0.0F;
  for (std::uint32_t i = tid; i < hs4; i += 256U) {
    const float4 hv = h4[i];
    const float4 mv = m4[i];
    s_h[i] = hv;
    s_m[i] = mv;
    ss_h += hv.x * hv.x + hv.y * hv.y + hv.z * hv.z + hv.w * hv.w;
    ss_m += mv.x * mv.x + mv.y * mv.y + mv.z * mv.z + mv.w * mv.w;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ss_h += __shfl_xor(ss_h, off);
    ss_m += __shfl_xor(ss_m, off);
  }
  if (lane == 0U) {
    sm_h[wave] = ss_h;
    sm_m[wave] = ss_m;
  }
  __syncthreads();
  if (row >= rank) return;
  float th = 0.0F, tm = 0.0F;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    th += sm_h[w];
    tm += sm_m[w];
  }
  const float inv_h = rsqrtf(th / static_cast<float>(hs) + eps);
  const float inv_m = rsqrtf(tm / static_cast<float>(hs) + eps);

  const std::uint32_t hs8 = hs >> 3;
  const uint4* wh8 = reinterpret_cast<const uint4*>(
      down_w + static_cast<std::size_t>(row) * hs * 2U);
  const uint4* wm8 = wh8 + hs8;
  float ah = 0.0F, am = 0.0F;
  for (std::uint32_t idx = lane; idx < hs8; idx += 32U) {
    const uint4 wv = wh8[idx];
    const uint4 wmv = wm8[idx];
    const float4 hv0 = s_h[idx * 2U];
    const float4 hv1 = s_h[idx * 2U + 1U];
    const float4 mv0 = s_m[idx * 2U];
    const float4 mv1 = s_m[idx * 2U + 1U];
    const __half2* wh2 = reinterpret_cast<const __half2*>(&wv);
    const __half2* wm2 = reinterpret_cast<const __half2*>(&wmv);
    const float2 w0 = __half22float2(wh2[0]), w1 = __half22float2(wh2[1]);
    const float2 w2 = __half22float2(wh2[2]), w3 = __half22float2(wh2[3]);
    ah += hv0.x * w0.x + hv0.y * w0.y + hv0.z * w1.x + hv0.w * w1.y +
          hv1.x * w2.x + hv1.y * w2.y + hv1.z * w3.x + hv1.w * w3.y;
    const float2 u0 = __half22float2(wm2[0]), u1 = __half22float2(wm2[1]);
    const float2 u2 = __half22float2(wm2[2]), u3 = __half22float2(wm2[3]);
    am += mv0.x * u0.x + mv0.y * u0.y + mv0.z * u1.x + mv0.w * u1.y +
          mv1.x * u2.x + mv1.y * u2.y + mv1.z * u3.x + mv1.w * u3.y;
  }
  float acc = ah * inv_h + am * inv_m;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off);
  }
  if (lane == 0U) out[static_cast<std::size_t>(tok) * rank + row] = acc;
}

__global__ void __launch_bounds__(256) FuseGateProjApplyWave64Kernel(
    const float* __restrict__ h, const float* __restrict__ msg,
    const float* __restrict__ g64, const __half* __restrict__ forget_w,
    const __half* __restrict__ gain_w, float* __restrict__ out,
    std::uint32_t hidden) {
  __shared__ float2 sg2[32];
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid >> 5;
  const std::uint32_t lane = tid & 31U;
  if (tid < 32U) {
    sg2[tid] = *reinterpret_cast<const float2*>(
        g64 + static_cast<std::size_t>(tok) * 64U + tid * 2U);
  }
  __syncthreads();

  const std::uint32_t i = blockIdx.y * 8U + wave;
  if (i >= hidden) return;

  const float2 g01 = sg2[lane];
  const __half2 f01 = reinterpret_cast<const __half2*>(
      forget_w + static_cast<std::size_t>(i) * 64U)[lane];
  const __half2 m01 = reinterpret_cast<const __half2*>(
      gain_w + static_cast<std::size_t>(i) * 64U)[lane];
  const float2 ff = __half22float2(f01);
  const float2 mm = __half22float2(m01);
  float fg = ff.x * g01.x + ff.y * g01.y;
  float mg = mm.x * g01.x + mm.y * g01.y;
  for (int off = 16; off > 0; off /= 2) {
    fg += __shfl_xor(fg, off);
    mg += __shfl_xor(mg, off);
  }
  if (lane == 0U) {
    const std::size_t off = static_cast<std::size_t>(tok) * hidden + i;
    out[off] = (1.0F - tanhf(fg)) * h[off] + tanhf(mg) * msg[off];
  }
}

__global__ void FuseGateProjApplyKernel(
    const float* __restrict__ h, const float* __restrict__ msg,
    const float* __restrict__ g64, const __half* __restrict__ forget_w,
    const __half* __restrict__ gain_w, float* __restrict__ out,
    std::uint32_t hidden, std::uint32_t rank) {
  __shared__ float sg[64];
  const std::uint32_t tok = blockIdx.x;
  if (threadIdx.x < rank) {
    sg[threadIdx.x] = g64[static_cast<std::size_t>(tok) * rank + threadIdx.x];
  }
  __syncthreads();
  const std::uint32_t i = blockIdx.y * blockDim.x + threadIdx.x;
  if (i >= hidden) return;
  const __half* fw = forget_w + static_cast<std::size_t>(i) * rank;
  const __half* gw = gain_w + static_cast<std::size_t>(i) * rank;
  float fg = 0.0F;
  float mg = 0.0F;
  for (std::uint32_t r = 0; r < rank; ++r) {
    const float g = sg[r];
    fg += __half2float(fw[r]) * g;
    mg += __half2float(gw[r]) * g;
  }
  const std::size_t off = static_cast<std::size_t>(tok) * hidden + i;
  out[off] = (1.0F - tanhf(fg)) * h[off] + tanhf(mg) * msg[off];
}


// Register-cached float4 fast path for MultiQueryResAttn4 (n_states == 2,
// 1 global read per state, 1 barrier total instead of 20 barriers).
template<typename Out>
__global__ void __launch_bounds__(256) MultiQueryResAttn4S2Kernel(
    const float* __restrict__ states, std::uint32_t state_stride,
    const float* __restrict__ q0, const float* __restrict__ q1,
    const float* __restrict__ q2, const float* __restrict__ q3,
    Out* __restrict__ out0, Out* __restrict__ out1, Out* __restrict__ out2,
    Out* __restrict__ out3, std::uint32_t hidden, float scale, float eps) {
  constexpr std::uint32_t kSums = 10U;  // ss0, ss1, d[0..3][0..1]
  __shared__ float s_part[8][kSums];
  const std::size_t tok = blockIdx.x;
  const std::uint32_t quads = hidden / 4U;
  const float4* st0 =
      reinterpret_cast<const float4*>(states + tok * state_stride);
  const float4* st1 =
      reinterpret_cast<const float4*>(states + tok * state_stride + hidden);
  float4 v0[kRowQuads];
  float4 v1[kRowQuads];
  float part[kSums] = {};
  const float4* qp0 = reinterpret_cast<const float4*>(q0);
  const float4* qp1 = reinterpret_cast<const float4*>(q1);
  const float4* qp2 = reinterpret_cast<const float4*>(q2);
  const float4* qp3 = reinterpret_cast<const float4*>(q3);
#pragma unroll
  for (std::uint32_t j = 0; j < kRowQuads; ++j) {
    const std::uint32_t i = threadIdx.x + j * 256U;
    if (i < quads) {
      const float4 a = st0[i];
      const float4 b = st1[i];
      v0[j] = a;
      v1[j] = b;
      const float4 qa = qp0[i];
      const float4 qb = qp1[i];
      const float4 qc = qp2[i];
      const float4 qd = qp3[i];
      part[0] += Dot4(a, a);
      part[1] += Dot4(b, b);
      part[2] += Dot4(qa, a);
      part[3] += Dot4(qa, b);
      part[4] += Dot4(qb, a);
      part[5] += Dot4(qb, b);
      part[6] += Dot4(qc, a);
      part[7] += Dot4(qc, b);
      part[8] += Dot4(qd, a);
      part[9] += Dot4(qd, b);
    } else {
      v0[j] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      v1[j] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    }
  }
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
#pragma unroll
  for (std::uint32_t e = 0; e < kSums; ++e) {
    const float wv = WaveSum(part[e]);
    if (lane == 0U) s_part[wave][e] = wv;
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t e = 0; e < kSums; ++e) {
    float s = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) s += s_part[w][e];
    part[e] = s;
  }
  const float inv0 = rsqrtf(part[0] / static_cast<float>(hidden) + eps);
  const float inv1 = rsqrtf(part[1] / static_cast<float>(hidden) + eps);
  Out* const outs[4] = {out0, out1, out2, out3};
#pragma unroll
  for (std::uint32_t q = 0; q < 4U; ++q) {
    const float s0 = part[2U + q * 2U] * inv0 * scale;
    const float s1 = part[3U + q * 2U] * inv1 * scale;
    const float mx = fmaxf(s0, s1);
    const float e0 = __expf(s0 - mx);
    const float e1 = __expf(s1 - mx);
    const float inv_l = 1.0F / (e0 + e1);
    const float w0 = e0 * inv_l * inv0;
    const float w1 = e1 * inv_l * inv1;
#pragma unroll
    for (std::uint32_t j = 0; j < kRowQuads; ++j) {
      const std::uint32_t i = threadIdx.x + j * 256U;
      if (i < quads) {
        const float4 acc = make_float4(
            w0 * v0[j].x + w1 * v1[j].x, w0 * v0[j].y + w1 * v1[j].y,
            w0 * v0[j].z + w1 * v1[j].z, w0 * v0[j].w + w1 * v1[j].w);
        StoreQuad(outs[q] + tok * hidden, i, acc);
      }
    }
  }
}

__global__ void MultiQueryResAttn4Kernel(
    const float* __restrict__ states, std::uint32_t n_states,
    std::uint32_t state_stride, const float* __restrict__ q0,
    const float* __restrict__ q1, const float* __restrict__ q2,
    const float* __restrict__ q3, float* __restrict__ out0,
    float* __restrict__ out1, float* __restrict__ out2,
    float* __restrict__ out3, std::uint32_t hidden, float scale) {
  const std::uint32_t tok = blockIdx.x;
  const float* tok_states = states + static_cast<std::size_t>(tok) * state_stride;
  __shared__ float s_inv[16];
  __shared__ float s_w[4][16];

  for (std::uint32_t s = 0; s < n_states; ++s) {
    const float* st = tok_states + static_cast<std::size_t>(s) * hidden;
    float ss = 0.0F;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
      const float v = st[i];
      ss += v * v;
    }
    const float inv = rsqrtf(BlockHiddenSum(ss) / static_cast<float>(hidden) + 1e-6F);
    if (threadIdx.x == 0) s_inv[s] = inv;
    float d0 = 0.0F, d1 = 0.0F, d2 = 0.0F, d3 = 0.0F;
    for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
      const float k = st[i] * inv;
      d0 += q0[i] * k;
      d1 += q1[i] * k;
      d2 += q2[i] * k;
      d3 += q3[i] * k;
    }
    d0 = BlockHiddenSum(d0) * scale;
    d1 = BlockHiddenSum(d1) * scale;
    d2 = BlockHiddenSum(d2) * scale;
    d3 = BlockHiddenSum(d3) * scale;
    if (threadIdx.x == 0) {
      s_w[0][s] = d0;
      s_w[1][s] = d1;
      s_w[2][s] = d2;
      s_w[3][s] = d3;
    }
    __syncthreads();
  }
  if (threadIdx.x < 4U) {
    const std::uint32_t q = threadIdx.x;
    float mx = -1e30F;
    for (std::uint32_t s = 0; s < n_states; ++s) mx = fmaxf(mx, s_w[q][s]);
    float l = 0.0F;
    for (std::uint32_t s = 0; s < n_states; ++s) {
      s_w[q][s] = __expf(s_w[q][s] - mx);
      l += s_w[q][s];
    }
    const float inv_l = (l > 0.0F) ? (1.0F / l) : 0.0F;
    for (std::uint32_t s = 0; s < n_states; ++s) s_w[q][s] *= inv_l;
  }
  __syncthreads();

  const std::size_t out_off = static_cast<std::size_t>(tok) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
    for (std::uint32_t s = 0; s < n_states; ++s) {
      const float v = tok_states[static_cast<std::size_t>(s) * hidden + i] * s_inv[s];
      a0 += s_w[0][s] * v;
      a1 += s_w[1][s] * v;
      a2 += s_w[2][s] * v;
      a3 += s_w[3][s] * v;
    }
    out0[out_off + i] = a0;
    out1[out_off + i] = a1;
    out2[out_off + i] = a2;
    out3[out_off + i] = a3;
  }
}

__global__ void GateFuseApplyKernel(const float* h, const float* msg,
                                      const float* fg_raw, const float* mg_raw,
                                      float* out, std::uint32_t hidden) {
  const std::uint32_t tok = blockIdx.x;
  const float* hr = h + static_cast<std::size_t>(tok) * hidden;
  const float* mr = msg + static_cast<std::size_t>(tok) * hidden;
  const float* fr = fg_raw + static_cast<std::size_t>(tok) * hidden;
  const float* gr = mg_raw + static_cast<std::size_t>(tok) * hidden;
  float* dst = out + static_cast<std::size_t>(tok) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    // Reference Inkling2LoopMessageGate: BOTH gates are tanh
    // (message_gate = tanh(message_gate_proj(...)), NOT sigmoid).
    const float fg = tanhf(fr[i]);
    const float mg = tanhf(gr[i]);
    dst[i] = (1.0F - fg) * hr[i] + mg * mr[i];
  }
}

__global__ void __launch_bounds__(256) FusedPairNormDownKernel(
    const float* __restrict__ h, const float* __restrict__ msg,
    const __half* __restrict__ down_w, float* __restrict__ out,
    std::uint32_t hs, float eps) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid >> 5;
  const std::uint32_t lane = tid & 31U;
  h += static_cast<std::size_t>(tok) * hs;
  msg += static_cast<std::size_t>(tok) * hs;
  out += static_cast<std::size_t>(tok) * gridDim.x;

  float ss_h = 0.0F;
  float ss_m = 0.0F;
  for (std::uint32_t i = tid; i < hs; i += 256U) {
    const float vh = h[i];
    const float vm = msg[i];
    ss_h += vh * vh;
    ss_m += vm * vm;
  }
  for (int off = 16; off > 0; off /= 2) {
    ss_h += __shfl_xor(ss_h, off);
    ss_m += __shfl_xor(ss_m, off);
  }
  __shared__ float sm_h[8];
  __shared__ float sm_m[8];
  if (lane == 0U) {
    sm_h[wave] = ss_h;
    sm_m[wave] = ss_m;
  }
  __syncthreads();
  if (tid == 0U) {
    float th = 0.0F;
    float tm = 0.0F;
    for (int w = 0; w < 8; ++w) {
      th += sm_h[w];
      tm += sm_m[w];
    }
    sm_h[0] = rsqrtf(th / static_cast<float>(hs) + eps);
    sm_m[0] = rsqrtf(tm / static_cast<float>(hs) + eps);
  }
  __syncthreads();

  const float inv_h = sm_h[0];
  const float inv_m = sm_m[0];
  const std::size_t k = static_cast<std::size_t>(hs) * 2U;
  const __half* w_row = down_w + static_cast<std::size_t>(row) * k;
  const __half* w_row_m = w_row + hs;

  float acc = 0.0F;
  // Vectorized 8-half loads (uint4 = 16 bytes = 8 __half) when hs is multiple of 8
  const std::uint32_t hs8 = hs / 8U;
  const float4* h4 = reinterpret_cast<const float4*>(h);
  const float4* m4 = reinterpret_cast<const float4*>(msg);
  const uint4* wh8 = reinterpret_cast<const uint4*>(w_row);
  const uint4* wm8 = reinterpret_cast<const uint4*>(w_row_m);
  for (std::uint32_t idx = tid; idx < hs8; idx += 256U) {
    const float4 hv0 = h4[idx * 2U];
    const float4 hv1 = h4[idx * 2U + 1U];
    const uint4 wv = wh8[idx];
    const __half2* wh2 = reinterpret_cast<const __half2*>(&wv);
    const float2 w0 = __half22float2(wh2[0]);
    const float2 w1 = __half22float2(wh2[1]);
    const float2 w2 = __half22float2(wh2[2]);
    const float2 w3 = __half22float2(wh2[3]);
    acc += (hv0.x * w0.x + hv0.y * w0.y + hv0.z * w1.x + hv0.w * w1.y +
            hv1.x * w2.x + hv1.y * w2.y + hv1.z * w3.x + hv1.w * w3.y) * inv_h;

    const float4 mv0 = m4[idx * 2U];
    const float4 mv1 = m4[idx * 2U + 1U];
    const uint4 wmv = wm8[idx];
    const __half2* wm2 = reinterpret_cast<const __half2*>(&wmv);
    const float2 u0 = __half22float2(wm2[0]);
    const float2 u1 = __half22float2(wm2[1]);
    const float2 u2 = __half22float2(wm2[2]);
    const float2 u3 = __half22float2(wm2[3]);
    acc += (mv0.x * u0.x + mv0.y * u0.y + mv0.z * u1.x + mv0.w * u1.y +
            mv1.x * u2.x + mv1.y * u2.y + mv1.z * u3.x + mv1.w * u3.y) * inv_m;
  }
  for (int off = 16; off > 0; off /= 2) {
    acc += __shfl_xor(acc, off);
  }
  if (lane == 0U) sm_h[wave] = acc;
  __syncthreads();
  if (tid == 0U) {
    float tot = 0.0F;
    for (int w = 0; w < 8; ++w) tot += sm_h[w];
    out[row] = tot;
  }
}

template<typename In, typename Out>
__global__ void PairNormConcatKernel(const In* h, const In* msg, Out* pair,
                                     std::uint32_t hidden, float eps) {
  const std::size_t base = static_cast<std::size_t>(blockIdx.x) * hidden;
  const In* src[2] = {h + base, msg + base};
#pragma unroll
  for (std::uint32_t side = 0; side < 2U; ++side) {
    float4 v[kRowQuads];
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t j = 0; j < kRowQuads; ++j) {
      const std::uint32_t i = threadIdx.x + j * 256U;
      v[j] = i < hidden / 4U ? LoadQuad(src[side], i)
                             : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      sum += Dot4(v[j], v[j]);
    }
    const float inv =
        rsqrtf(BlockHiddenSum(sum) / static_cast<float>(hidden) + eps);
#pragma unroll
    for (std::uint32_t j = 0; j < kRowQuads; ++j) {
      const std::uint32_t i = threadIdx.x + j * 256U;
      if (i < hidden / 4U)
        StoreQuad(pair + 2U * base + side * hidden, i,
                  make_float4(v[j].x * inv, v[j].y * inv, v[j].z * inv,
                              v[j].w * inv));
    }
  }
}

__global__ void ScaleRowsKernel(float* x, const float* scale,
                                std::uint32_t row_elems) {
  const std::uint32_t tok = blockIdx.x;
  const float s = scale[tok];
  float* row = x + static_cast<std::size_t>(tok) * row_elems;
  for (std::uint32_t i = threadIdx.x; i < row_elems; i += blockDim.x) {
    row[i] *= s;
  }
}

__global__ void BuildRoutedTilesKernel(const std::uint32_t* __restrict__ counts,
                                       std::uint32_t n_experts,
                                       std::uint32_t tile_rows,
                                       std::int32_t* __restrict__ tiles,
                                       std::uint32_t* __restrict__ n_tiles) {
  const std::uint32_t e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= n_experts) return;
  const std::uint32_t c = counts[e];
  const std::uint32_t chunks = (c + tile_rows - 1U) / tile_rows;
  for (std::uint32_t j = 0; j < chunks; ++j) {
    const std::uint32_t idx = atomicAdd(n_tiles, 1U);
    tiles[idx] = static_cast<std::int32_t>(e | (j << 16));
  }
}

__global__ void SnapPushKernel(const float* h, float* bank,
                               std::uint32_t hidden, std::uint32_t stride,
                               std::uint32_t slot) {
  const std::uint32_t tok = blockIdx.x;
  const float* src = h + static_cast<std::size_t>(tok) * hidden;
  float* dst = bank + static_cast<std::size_t>(tok) * stride +
               static_cast<std::size_t>(slot) * hidden;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = src[i];
  }
}

// Copies one bank slot into rows `dst_stride` apart.
__global__ void SnapSliceKernel(const float* bank, std::uint32_t stride,
                                std::uint32_t slot, float* dst,
                                std::uint32_t dst_stride, std::uint32_t width) {
  const std::size_t tok = blockIdx.x;
  const float4* src = reinterpret_cast<const float4*>(
      bank + tok * stride + static_cast<std::size_t>(slot) * width);
  for (std::uint32_t i = threadIdx.x; i < width / 4U; i += blockDim.x)
    reinterpret_cast<float4*>(dst + tok * dst_stride)[i] = src[i];
}

}  // namespace


const char* KernelsVersion() { return "inkling-fwd-v2-sconv1t"; }

bool HalfRowsSupported(std::uint32_t hidden) {
  return hidden != 0U && hidden % 64U == 0U && hidden <= kMaxRowHidden;
}

void RmsNormGamma(const float* x, const float* weight, float* out,
                  std::uint32_t n_tokens, std::uint32_t hidden, float eps,
                  hipStream_t stream) {
  if (n_tokens == 0 || x == nullptr || out == nullptr) return;
  if (hidden % 4U != 0U || hidden > kMaxRowHidden)
    return;
  hipLaunchKernelGGL((RmsNormGammaKernel<float, float>), dim3(n_tokens),
                     dim3(256), 0, stream, x, weight, out, hidden, eps);
}

void RmsNormGamma(const float* x, const float* weight, __half* out,
                  std::uint32_t n_tokens, std::uint32_t hidden, float eps,
                  hipStream_t stream) {
  if (n_tokens == 0 || x == nullptr || out == nullptr)
    return;
  if (hidden % 4U != 0U || hidden > kMaxRowHidden)
    return;
  hipLaunchKernelGGL((RmsNormGammaKernel<float, __half>), dim3(n_tokens),
                     dim3(256), 0, stream, x, weight, out, hidden, eps);
}

void RmsNormGamma(const __half* x, const float* weight, __half* out,
                  std::uint32_t n_tokens, std::uint32_t hidden, float eps,
                  hipStream_t stream) {
  if (n_tokens == 0 || !HalfRowsSupported(hidden))
    return;
  hipLaunchKernelGGL((RmsNormGammaKernel<__half, __half>), dim3(n_tokens),
                     dim3(256), 0, stream, x, weight, out, hidden, eps);
}

void RmsNormNoGamma(const float* x, float* out, std::uint32_t n_tokens,
                    std::uint32_t hidden, float eps, hipStream_t stream) {
  if (n_tokens == 0 || x == nullptr || out == nullptr) return;
  if (hidden == kHeadRow) {
    hipLaunchKernelGGL(RmsNormRowsKernel, dim3((n_tokens + 7U) / 8U), dim3(256),
                       0, stream, x, out, n_tokens, eps);
    return;
  }
  if (hidden % 4U != 0U || hidden > kMaxRowHidden) return;
  hipLaunchKernelGGL((RmsNormGammaKernel<float, float>), dim3(n_tokens),
                     dim3(256), 0, stream, x, nullptr, out, hidden, eps);
}

void AddResidual(float* a, const float* b, std::size_t count,
                 hipStream_t stream) {
  if (count == 0 || a == nullptr || b == nullptr) return;
  const std::size_t blocks = (count + 255) / 256;
  hipLaunchKernelGGL(AddResidualKernel, dim3(blocks), dim3(256), 0, stream, a,
                     b, count);
}

void StaticSconvForward(const float* x, float* state, const float* taps,
                        float* out, std::uint32_t n_tokens, std::uint32_t dim,
                        float norm, hipStream_t stream, float* scratch,
                        float* pfx_out, std::size_t pfx_stride,
                        bool accumulate) {
  if (n_tokens == 0 || x == nullptr || out == nullptr) return;
  const std::uint32_t blocks = (dim + 255) / 256;
  if (n_tokens == 1U && pfx_out == nullptr) {
    if (accumulate) {
      hipLaunchKernelGGL(StaticSconv1TokAddKernel, dim3(blocks), dim3(256), 0,
                         stream, x, state, taps, out, dim, norm);
    } else {
      hipLaunchKernelGGL(StaticSconv1TokKernel, dim3(blocks), dim3(256), 0,
                         stream, x, state, taps, out, dim, norm);
    }
    return;
  }
  if (n_tokens <= 8U) {
    hipLaunchKernelGGL(StaticSconvSmallNKernel, dim3(blocks), dim3(256), 0,
                       stream, x, state, taps, out, pfx_out, pfx_stride,
                       n_tokens, dim, norm);
    return;
  }
  const float* src = x;
  if (x == out && scratch != nullptr) {
    (void)hipMemcpyAsync(scratch, x,
                         static_cast<std::size_t>(n_tokens) * dim * sizeof(float),
                         hipMemcpyDeviceToDevice, stream);
    src = scratch;
  }
  if (src != out) {
    LaunchSconvRun(src, state, taps, nullptr, out, n_tokens, dim, dim, norm,
                   accumulate, stream);
    if (pfx_out != nullptr) {
      hipLaunchKernelGGL(SaveSconvPrefixesKernel, dim3(blocks, n_tokens),
                         dim3(256), 0, stream, src, state, pfx_out, pfx_stride,
                         n_tokens, dim);
    }
    hipLaunchKernelGGL(UpdateSconvStateKernel, dim3(blocks), dim3(256), 0,
                       stream, src, state, n_tokens, dim);
    return;
  }
  for (std::uint32_t b = 0; b < blocks; ++b) {
    hipLaunchKernelGGL(StaticSconvKernel, dim3(1), dim3(256), 0, stream, x,
                       state, taps, out, n_tokens, dim, b * 256, norm);
  }
}

void DynamicSconvForward(const float* x, float* state, const float* taps,
                         const float* delta, float* out,
                         std::uint32_t n_tokens, std::uint32_t dim,
                         std::uint32_t n_heads, float norm,
                         hipStream_t stream, float* scratch,
                         float* pfx_out, std::size_t pfx_stride) {
  if (n_tokens == 0 || x == nullptr || out == nullptr) return;
  if (n_heads == 0 || dim % n_heads != 0) return;
  const std::uint32_t head_dim = dim / n_heads;
  const std::uint32_t blocks = (dim + 255) / 256;
  if (n_tokens <= 8U) {
    hipLaunchKernelGGL(DynamicSconvSmallNKernel, dim3(blocks), dim3(256), 0,
                       stream, x, state, taps, delta, out, pfx_out, pfx_stride,
                       n_tokens, dim, head_dim, norm);
    return;
  }
  const float* src = x;
  if (x == out && scratch != nullptr) {
    (void)hipMemcpyAsync(scratch, x,
                         static_cast<std::size_t>(n_tokens) * dim * sizeof(float),
                         hipMemcpyDeviceToDevice, stream);
    src = scratch;
  }
  if (src != out) {
    LaunchSconvRun(src, state, taps, delta, out, n_tokens, dim, head_dim, norm,
                   false, stream);
    if (pfx_out != nullptr) {
      hipLaunchKernelGGL(SaveSconvPrefixesKernel, dim3(blocks, n_tokens),
                         dim3(256), 0, stream, src, state, pfx_out, pfx_stride,
                         n_tokens, dim);
    }
    hipLaunchKernelGGL(UpdateSconvStateKernel, dim3(blocks), dim3(256), 0,
                       stream, src, state, n_tokens, dim);
    return;
  }
  for (std::uint32_t b = 0; b < blocks; ++b) {
    hipLaunchKernelGGL(DynamicSconvKernel, dim3(1), dim3(256), 0, stream, x,
                       state, taps, delta, out, n_tokens, dim, b * 256,
                       head_dim, norm);
  }
}

void QScaleClip(float* x, const float* scale, std::uint32_t n_tokens,
                std::uint32_t n_heads, std::uint32_t head_dim, float clip,
                hipStream_t stream) {
  if (n_tokens == 0 || x == nullptr || scale == nullptr) return;
  if (head_dim != kHeadRow)
    return;
  const std::uint32_t rows = n_tokens * n_heads;
  hipLaunchKernelGGL(ScaleClipRowsKernel, dim3((rows + 7U) / 8U), dim3(256), 0,
                     stream, x, scale, rows, n_heads, clip);
}

void L2Clip(float* x, std::uint32_t n_tokens, std::uint32_t n_heads,
            std::uint32_t head_dim, float clip, hipStream_t stream) {
  if (n_tokens == 0 || x == nullptr) return;
  if (head_dim != kHeadRow)
    return;
  const std::uint32_t rows = n_tokens * n_heads;
  hipLaunchKernelGGL(ScaleClipRowsKernel, dim3((rows + 7U) / 8U), dim3(256), 0,
                     stream, x, nullptr, rows, n_heads, clip);
}


__global__ void FillLogScaleTauKernel(float* __restrict__ tau,
                                      std::uint32_t n_tokens,
                                      std::uint32_t start_pos,
                                      float inv_floor, float alpha,
                                      bool is_global) {
  const std::uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n_tokens) return;
  if (!is_global) {
    tau[t] = 1.0F;
    return;
  }
  const float eff = static_cast<float>(start_pos + t + 1U) * inv_floor;
  tau[t] = 1.0F + alpha * logf(eff > 1.0F ? eff : 1.0F);
}

void FillLogScaleTau(float* tau, std::uint32_t n_tokens,
                     std::uint32_t start_pos, std::uint32_t floor_val,
                     float alpha, bool is_global, hipStream_t stream) {
  if (n_tokens == 0 || tau == nullptr) return;
  const float inv_floor = 1.0F / static_cast<float>(floor_val);
  hipLaunchKernelGGL(FillLogScaleTauKernel, dim3((n_tokens + 255U) / 256U),
                     dim3(256), 0, stream, tau, n_tokens, start_pos, inv_floor,
                     alpha, is_global);
}

void RelClipTau(float* r, const float* clip, const float* tau,
                std::uint32_t n_tokens, std::uint32_t n_heads, float clip_val,
                hipStream_t stream) {
  if (n_tokens == 0 || r == nullptr || clip == nullptr || tau == nullptr) {
    return;
  }
  const std::uint32_t rows = n_tokens * n_heads;
  hipLaunchKernelGGL(RelClipTauKernel, dim3((rows + 255U) / 256U), dim3(256), 0,
                     stream, r, clip, tau, rows, n_heads, clip_val);
}

void AttentionDecode(const float* q, const __half* k_cache,
                     const __half* v_cache, const float* sinks,
                     const float* rel, const float* rel_bank, float* out,
                     std::uint32_t start_pos, std::uint32_t kv_len,
                     std::uint32_t window, std::uint32_t n_heads,
                     std::uint32_t n_kv_heads, std::uint32_t head_dim,
                     std::uint32_t rel_extent, float scale,
                     hipStream_t stream, float* splitk_scratch) {
  (void)kv_len;
  if (head_dim == 128U && splitk_scratch != nullptr && start_pos >= 512U && n_heads <= 32U) {
    const std::uint32_t n_splits = (window > 0U && window <= 2048U) ? 8U : 32U;
    if (n_heads == n_kv_heads * 3U) {
      hipLaunchKernelGGL((InklingAttnSplitKGqaKernel<3U>),
                         dim3(1U, n_kv_heads, n_splits), dim3(256), 0, stream,
                         q, k_cache, v_cache, sinks, rel, rel_bank,
                         splitk_scratch, start_pos, nullptr, window, n_heads,
                         n_kv_heads, rel_extent, scale, n_splits);
    } else {
      hipLaunchKernelGGL(InklingAttnSplitKKernel, dim3(1U, n_heads, n_splits),
                         dim3(256), 0, stream, q, k_cache, v_cache, sinks, rel,
                         rel_bank, splitk_scratch, start_pos, nullptr, window,
                         n_heads, n_kv_heads, rel_extent, scale, n_splits);
    }
    hipLaunchKernelGGL(InklingAttnSplitKMergeKernel, dim3(1U, n_heads),
                       dim3(32), 0, stream, splitk_scratch, out, n_heads,
                       n_splits);
    return;
  }
  if (head_dim == 128U) {
    hipLaunchKernelGGL(InklingAttnWave32Kernel, dim3(1, n_heads), dim3(256), 0,
                       stream, q, k_cache, v_cache, sinks, rel, rel_bank, out,
                       start_pos, 0, window, n_heads, n_kv_heads, rel_extent,
                       scale);
    return;
  }
  hipLaunchKernelGGL(InklingAttnKernel, dim3(1, n_heads), dim3(head_dim), 0,
                     stream, q, k_cache, v_cache, sinks, rel, rel_bank, out,
                     start_pos, 1, 0, window, n_heads, n_kv_heads, head_dim,
                     rel_extent, scale);
}

void AttentionPrefill(const float* q, const __half* k_cache,
                      const __half* v_cache, const float* sinks,
                      const float* rel, const float* rel_bank, float* out,
                      std::uint32_t n_tokens, std::uint32_t start_pos,
                      std::uint32_t kv_len, std::uint32_t window,
                      std::uint32_t n_heads, std::uint32_t n_kv_heads,
                      std::uint32_t head_dim, std::uint32_t rel_extent,
                      float scale, hipStream_t stream, float* splitk_scratch) {
  if (n_tokens == 0) return;
  (void)kv_len;
  if (head_dim == 128U && splitk_scratch != nullptr && n_tokens <= 8U &&
      n_heads <= 32U && start_pos >= 2048U) {
    const std::uint32_t n_splits = (window > 0U && window <= 2048U) ? 8U : 32U;
    if (n_heads == 24U && n_kv_heads == 8U && n_tokens >= 2U && n_tokens <= 16U) {
      hipLaunchKernelGGL((InklingAttnWmmaSplitKKernel<128U, 3U, 32U>),
                         dim3(n_kv_heads, n_splits), dim3(96), 0, stream,
                         q, k_cache, v_cache, sinks, rel, rel_bank,
                         splitk_scratch, start_pos, n_tokens, n_heads,
                         n_kv_heads, window, rel_extent, scale, n_splits);
      hipLaunchKernelGGL(InklingAttnSplitKMergeKernel, dim3(n_tokens, n_heads),
                         dim3(32), 0, stream, splitk_scratch, out, n_heads,
                         n_splits);
      return;
    }
    if (n_heads == n_kv_heads * 3U && n_tokens >= 2U && n_tokens <= 8U) {
      switch (n_tokens) {
        case 2U:
          hipLaunchKernelGGL((InklingAttnSplitKBatchGqaKernel<3U, 2U>),
                             dim3(n_kv_heads, n_splits), dim3(256), 0, stream,
                             q, k_cache, v_cache, sinks, rel, rel_bank,
                             splitk_scratch, start_pos, window, n_heads,
                             n_kv_heads, rel_extent, scale, n_splits);
          break;
        case 3U:
          hipLaunchKernelGGL((InklingAttnSplitKBatchGqaKernel<3U, 3U>),
                             dim3(n_kv_heads, n_splits), dim3(256), 0, stream,
                             q, k_cache, v_cache, sinks, rel, rel_bank,
                             splitk_scratch, start_pos, window, n_heads,
                             n_kv_heads, rel_extent, scale, n_splits);
          break;
        case 4U:
          hipLaunchKernelGGL((InklingAttnSplitKBatchGqaKernel<3U, 4U>),
                             dim3(n_kv_heads, n_splits), dim3(256), 0, stream,
                             q, k_cache, v_cache, sinks, rel, rel_bank,
                             splitk_scratch, start_pos, window, n_heads,
                             n_kv_heads, rel_extent, scale, n_splits);
          break;
        case 5U:
          hipLaunchKernelGGL((InklingAttnSplitKBatchGqaKernel<3U, 5U>),
                             dim3(n_kv_heads, n_splits), dim3(256), 0, stream,
                             q, k_cache, v_cache, sinks, rel, rel_bank,
                             splitk_scratch, start_pos, window, n_heads,
                             n_kv_heads, rel_extent, scale, n_splits);
          break;
        case 6U:
          hipLaunchKernelGGL((InklingAttnSplitKBatchGqaKernel<3U, 6U>),
                             dim3(n_kv_heads, n_splits), dim3(256), 0, stream,
                             q, k_cache, v_cache, sinks, rel, rel_bank,
                             splitk_scratch, start_pos, window, n_heads,
                             n_kv_heads, rel_extent, scale, n_splits);
          break;
        case 7U:
          hipLaunchKernelGGL((InklingAttnSplitKBatchGqaKernel<3U, 7U>),
                             dim3(n_kv_heads, n_splits), dim3(256), 0, stream,
                             q, k_cache, v_cache, sinks, rel, rel_bank,
                             splitk_scratch, start_pos, window, n_heads,
                             n_kv_heads, rel_extent, scale, n_splits);
          break;
        default:
          hipLaunchKernelGGL((InklingAttnSplitKBatchGqaKernel<3U, 8U>),
                             dim3(n_kv_heads, n_splits), dim3(256), 0, stream,
                             q, k_cache, v_cache, sinks, rel, rel_bank,
                             splitk_scratch, start_pos, window, n_heads,
                             n_kv_heads, rel_extent, scale, n_splits);
          break;
      }
    } else if (n_heads == n_kv_heads * 3U) {
      hipLaunchKernelGGL((InklingAttnSplitKGqaKernel<3U>),
                         dim3(n_tokens, n_kv_heads, n_splits), dim3(256), 0,
                         stream, q, k_cache, v_cache, sinks, rel, rel_bank,
                         splitk_scratch, start_pos, nullptr, window, n_heads,
                         n_kv_heads, rel_extent, scale, n_splits);
    } else {
      hipLaunchKernelGGL(InklingAttnSplitKKernel, dim3(n_tokens, n_heads, n_splits),
                         dim3(256), 0, stream, q, k_cache, v_cache, sinks, rel,
                         rel_bank, splitk_scratch, start_pos, nullptr, window,
                         n_heads, n_kv_heads, rel_extent, scale, n_splits);
    }
    hipLaunchKernelGGL(InklingAttnSplitKMergeKernel, dim3(n_tokens, n_heads),
                       dim3(32), 0, stream, splitk_scratch, out, n_heads,
                       n_splits);
    return;
  }
  // Session::Init admits only the geometry this launcher supports.
  (void)fwmma::FlashWmmaPrefillBias(
      {q, sinks, rel, rel_bank, out, n_tokens, start_pos, n_heads, n_kv_heads,
       head_dim, window, /*ring=*/0U, rel_extent, scale, stream},
      k_cache, v_cache);
}

void SigmoidGateMul(float* attn_out, const float* gate, __half* out16,
                    std::uint32_t n_tokens, std::uint32_t n_heads,
                    std::uint32_t head_dim, hipStream_t stream) {
  if (n_tokens == 0 || attn_out == nullptr || gate == nullptr) return;
  const std::uint32_t quads = n_tokens * n_heads * head_dim / 4U;
  const dim3 grid((quads + 1023U) / 1024U);
  if (out16 != nullptr)
    hipLaunchKernelGGL((SigmoidGateMulKernel<__half>), grid, dim3(256), 0,
                       stream, attn_out, gate, out16, quads);
  else
    hipLaunchKernelGGL((SigmoidGateMulKernel<float>), grid, dim3(256), 0,
                       stream, attn_out, gate, attn_out, quads);
}

void ScaleRows(float* x, const float* scale, std::uint32_t n_tokens,
               std::uint32_t row_elems, hipStream_t stream) {
  if (n_tokens == 0 || x == nullptr || scale == nullptr || row_elems == 0) {
    return;
  }
  hipLaunchKernelGGL(ScaleRowsKernel, dim3(n_tokens), dim3(256), 0, stream, x,
                     scale, row_elems);
}

void SnapPush(const float* h, float* bank, std::uint32_t n_tokens,
              std::uint32_t hidden, std::uint32_t stride, std::uint32_t slot,
              hipStream_t stream) {
  if (n_tokens == 0 || h == nullptr || bank == nullptr) return;
  hipLaunchKernelGGL(SnapPushKernel, dim3(n_tokens), dim3(256), 0, stream, h,
                     bank, hidden, stride, slot);
}

void SnapSlice(const float* bank, std::uint32_t stride, std::uint32_t slot,
               float* dst, std::uint32_t dst_stride, std::uint32_t n_tokens,
               std::uint32_t hidden, hipStream_t stream) {
  if (n_tokens == 0 || hidden % 4U != 0U)
    return;
  hipLaunchKernelGGL(SnapSliceKernel, dim3(n_tokens), dim3(256), 0, stream,
                     bank, stride, slot, dst, dst_stride, hidden);
}

void StoreKvF16(const float* k_in, const float* v_in, __half* k_cache,
                __half* v_cache, std::uint32_t n_tokens,
                std::uint32_t start_pos, std::uint32_t n_kv_heads,
                std::uint32_t head_dim, hipStream_t stream,
                std::uint32_t wrap) {
  if (n_tokens == 0 || k_in == nullptr || v_in == nullptr) return;
  hipLaunchKernelGGL(StoreKvF16Kernel, dim3(n_tokens), dim3(256), 0, stream,
                     k_in, v_in, k_cache, v_cache, start_pos, n_kv_heads,
                     head_dim, wrap);
}

void SigmoidRouterTop8(const float* logits, const float* bias,
                       std::int32_t* ids, float* weights,
                       std::uint32_t n_tokens, std::uint32_t n_experts,
                       float route_scale, hipStream_t stream) {
  if (n_tokens == 0 || logits == nullptr || ids == nullptr ||
      weights == nullptr) {
    return;
  }
  if (n_experts <= 512U) {
    hipLaunchKernelGGL(SigmoidRouterTop8Wave32Kernel, dim3(n_tokens), dim3(32),
                       0, stream, logits, bias, ids, weights, n_experts, 8,
                       route_scale, 1e-20F);
    return;
  }
  hipLaunchKernelGGL(SigmoidRouterTop8Kernel, dim3(n_tokens), dim3(1), 0,
                     stream, logits, bias, ids, weights, n_experts, 8,
                     route_scale, 1e-20F);
}

void MoeEpilogueHalf(const __half* expert_out, const float* weights,
                     float* out, std::uint32_t n_tokens, std::uint32_t k,
                     std::uint32_t dim, hipStream_t stream) {
  if (n_tokens == 0 || dim == 0 || k == 0) return;
  hipLaunchKernelGGL(MoeEpilogueHalfKernel, dim3((dim + 255U) / 256U, n_tokens),
                     dim3(256), 0, stream, expert_out, weights, out, k, dim);
}

void SituFuseHalfToF16(const __half* gateup, __half* act16, std::uint32_t rows,
                       std::uint32_t ff, hipStream_t stream) {
  if (rows == 0 || ff == 0) return;
  const std::uint32_t threads = ff < 256 ? ff : 256;
  hipLaunchKernelGGL(SituFuseHalfToF16Kernel, dim3(rows), dim3(threads), 0,
                     stream, gateup, act16, ff);
}

void SituFuseToF16(const float* gateup, __half* act16, std::uint32_t rows,
                   std::uint32_t ff, hipStream_t stream) {
  if (rows == 0 || gateup == nullptr || act16 == nullptr) return;
  const std::uint32_t block = std::min<std::uint32_t>(256, ff);
  hipLaunchKernelGGL(SituFuseToF16Kernel, dim3(rows), dim3(block), 0, stream,
                     gateup, act16, ff);
}

void SituFuse(const float* gateup, float* act, std::uint32_t rows,
              std::uint32_t ff, hipStream_t stream) {
  if (rows == 0 || gateup == nullptr || act == nullptr || ff == 0) return;
  const std::uint32_t block = ff > 1024 ? 1024 : ff;
  hipLaunchKernelGGL(SituFuseKernel, dim3(rows), dim3(block), 0, stream,
                     gateup, act, ff);
}

void GatherRows(const float* x, const std::int32_t* list, float* out,
                std::uint32_t batch, std::uint32_t hidden,
                hipStream_t stream) {
  if (batch == 0 || x == nullptr || out == nullptr) return;
  const std::uint32_t block = hidden > 256 ? 256 : hidden;
  hipLaunchKernelGGL(GatherRowsKernel, dim3(batch), dim3(block), 0, stream, x,
                     list, out, batch, hidden);
}

void ScatterAddWeighted(const float* x, const float* weights,
                        const std::int32_t* list, float* out,
                        std::uint32_t batch, std::uint32_t hidden,
                        hipStream_t stream) {
  if (batch == 0 || x == nullptr || out == nullptr) return;
  const std::uint32_t block = hidden > 256 ? 256 : hidden;
  hipLaunchKernelGGL(ScatterAddWeightedKernel, dim3(batch), dim3(block), 0,
                     stream, x, weights, list, out, batch, hidden);
}

void MultiQueryResAttn4(const float* states, std::uint32_t n_states,
                        std::uint32_t state_stride, const float* q0,
                        const float* q1, const float* q2, const float* q3,
                        float* out0, float* out1, float* out2, float* out3,
                        std::uint32_t n_tokens, std::uint32_t hidden,
                        float scale, hipStream_t stream) {
  if (n_tokens == 0 || n_states == 0 || n_states > 16U) return;
  if (n_states == 2U && (hidden % 4U) == 0U && hidden <= kMaxRowHidden) {
    hipLaunchKernelGGL(MultiQueryResAttn4S2Kernel<float>, dim3(n_tokens),
                       dim3(256), 0, stream, states, state_stride, q0, q1, q2,
                       q3, out0, out1, out2, out3, hidden, scale, 1e-6F);
    return;
  }
  hipLaunchKernelGGL(MultiQueryResAttn4Kernel, dim3(n_tokens), dim3(256), 0,
                     stream, states, n_states, state_stride, q0, q1, q2, q3,
                     out0, out1, out2, out3, hidden, scale);
}

void MultiQueryResAttn4(const float* states, std::uint32_t state_stride,
                        const float* q0, const float* q1, const float* q2,
                        const float* q3, __half* out0, __half* out1,
                        __half* out2, __half* out3, std::uint32_t n_tokens,
                        std::uint32_t hidden, float scale, hipStream_t stream) {
  if (n_tokens == 0 || !HalfRowsSupported(hidden))
    return;
  hipLaunchKernelGGL(MultiQueryResAttn4S2Kernel<__half>, dim3(n_tokens),
                     dim3(256), 0, stream, states, state_stride, q0, q1, q2, q3,
                     out0, out1, out2, out3, hidden, scale, 1e-6F);
}

void MultiQueryResAttnDirect(const float* bank, std::uint32_t n_bank,
                             std::uint32_t bank_stride,
                             const float* extra_state,
                             bool push_extra_to_bank, const float* queries,
                             std::uint32_t n_queries, float* out0,
                             float* out1, float* out2, std::uint32_t n_tokens,
                             std::uint32_t hidden, float scale,
                             hipStream_t stream) {
  const std::uint32_t n_states =
      n_bank + ((extra_state != nullptr) ? 1U : 0U);
  if (n_tokens == 0 || n_states == 0 || n_queries == 0 || queries == nullptr ||
      out0 == nullptr || (n_bank > 0 && bank == nullptr)) {
    return;
  }
  if (n_states > 16 || n_queries > 24) return;
  const bool one = n_queries == 1 && out1 == nullptr;
  const bool three = n_queries == 3 && out1 != nullptr && out2 != nullptr;
  if ((one || three) && n_states <= kMaxResStates && hidden % 4U == 0U &&
      hidden <= kMaxRowHidden) {
    LaunchResAttnMix<1U>(n_states, n_tokens, const_cast<float*>(bank), n_bank,
                         bank_stride, extra_state, push_extra_to_bank, queries,
                         out0, three ? out1 : nullptr, out2, hidden, scale,
                         stream);
    return;
  }
  hipLaunchKernelGGL(
      MultiQueryResAttnDirectKernel, dim3(n_tokens), dim3(256), 0, stream,
      const_cast<float*>(bank), n_bank, bank_stride, extra_state,
      push_extra_to_bank, queries, n_queries, out0, out1, out2, hidden, scale,
      1e-6F);
}

void MultiQueryResAttnDirect(const float* bank, std::uint32_t n_bank,
                             std::uint32_t bank_stride,
                             const float* extra_state, bool push_extra_to_bank,
                             const float* queries, __half* out0, __half* out1,
                             __half* out2, std::uint32_t n_tokens,
                             std::uint32_t hidden, float scale,
                             hipStream_t stream) {
  if (n_tokens == 0 || n_bank == 0 || n_bank >= kMaxResStates ||
      !HalfRowsSupported(hidden))
    return;
  LaunchResAttnMix<1U>(n_bank + 1U, n_tokens, const_cast<float*>(bank), n_bank,
                       bank_stride, extra_state, push_extra_to_bank, queries,
                       out0, out1, out2, hidden, scale, stream);
}

void MultiQueryResAttn(const float* states, std::uint32_t n_states,
                       std::uint32_t state_stride, const float* queries,
                       std::uint32_t n_queries, float* out,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       float scale, hipStream_t stream) {
  MultiQueryResAttnDirect(states, n_states, state_stride, nullptr, false,
                          queries, n_queries, out, nullptr, nullptr, n_tokens,
                          hidden, scale, stream);
}

void FuseGateProjApply(const __half* h, const __half* msg, const float* g64,
                       const __half* forget_w, const __half* gain_w,
                       __half* out, std::uint32_t n_tokens,
                       std::uint32_t hidden, hipStream_t stream) {
  if (n_tokens == 0 || !HalfRowsSupported(hidden))
    return;
  hipLaunchKernelGGL(FuseGateProjApplyWmmaPrefillKernel<__half>,
                     dim3(hidden / 64U, (n_tokens + 31U) / 32U), dim3(256), 0,
                     stream, h, msg, g64, forget_w, gain_w, out, n_tokens,
                     hidden);
}

void FuseGateProjApply(const float* h, const float* msg, const float* g64,
                       const __half* forget_w, const __half* gain_w, float* out,
                       std::uint32_t n_tokens, std::uint32_t hidden,
                       std::uint32_t rank, hipStream_t stream) {
  if (n_tokens == 0 || hidden == 0 || rank == 0 || rank > 64U) return;
  if (rank == 64U && n_tokens > 8U) {
    hipLaunchKernelGGL(FuseGateProjApplyWmmaPrefillKernel<float>,
                       dim3((hidden + 63U) / 64U, (n_tokens + 31U) / 32U),
                       dim3(256), 0, stream, h, msg, g64, forget_w, gain_w, out,
                       n_tokens, hidden);
    return;
  }
  if (rank == 64U) {
    hipLaunchKernelGGL(FuseGateProjApplyWave64T8Kernel,
                       dim3(n_tokens, (hidden + 31U) / 32U), dim3(256), 0,
                       stream, h, msg, g64, forget_w, gain_w, out, hidden);
    return;
  }
  hipLaunchKernelGGL(FuseGateProjApplyKernel,
                     dim3(n_tokens, (hidden + 255U) / 256U), dim3(256), 0,
                     stream, h, msg, g64, forget_w, gain_w, out, hidden, rank);
}

void GateFuseApply(const float* h, const float* msg, const float* fg_raw,
                   const float* mg_raw, float* out, std::uint32_t n_tokens,
                   std::uint32_t hidden, hipStream_t stream) {
  if (n_tokens == 0 || h == nullptr || msg == nullptr || out == nullptr) {
    return;
  }
  hipLaunchKernelGGL(GateFuseApplyKernel, dim3(n_tokens), dim3(256), 0, stream,
                     h, msg, fg_raw, mg_raw, out, hidden);
}

void FusedPairNormDown(const float* h, const float* msg, const __half* down_w,
                       float* out, std::uint32_t n_tokens, std::uint32_t hs,
                       std::uint32_t rank, float eps, hipStream_t stream) {
  if (n_tokens == 0 || rank == 0 || hs == 0 || (hs % 8U) != 0) return;
  if (hs <= kMaxRowHidden) {
    hipLaunchKernelGGL(FusedPairNormDownLds8Kernel,
                       dim3((rank + 7U) / 8U, n_tokens), dim3(256), 0, stream,
                       h, msg, down_w, out, rank, hs, eps);
    return;
  }
  hipLaunchKernelGGL(FusedPairNormDownKernel, dim3(rank, n_tokens), dim3(256),
                     0, stream, h, msg, down_w, out, hs, eps);
}

void PairNormConcat(const __half* h, const __half* msg, __half* pair,
                    std::uint32_t n_tokens, std::uint32_t hidden, float eps,
                    hipStream_t stream) {
  if (n_tokens == 0 || !HalfRowsSupported(hidden))
    return;
  hipLaunchKernelGGL((PairNormConcatKernel<__half, __half>), dim3(n_tokens),
                     dim3(256), 0, stream, h, msg, pair, hidden, eps);
}

void PairNormConcat(const float* h, const float* msg, float* pair,
                    __half* pair16, std::uint32_t n_tokens,
                    std::uint32_t hidden, float eps, hipStream_t stream) {
  if (n_tokens == 0 || h == nullptr || msg == nullptr)
    return;
  if (hidden % 4U != 0U || hidden > kMaxRowHidden)
    return;
  if (pair16 != nullptr)
    hipLaunchKernelGGL((PairNormConcatKernel<float, __half>), dim3(n_tokens),
                       dim3(256), 0, stream, h, msg, pair16, hidden, eps);
  else
    hipLaunchKernelGGL((PairNormConcatKernel<float, float>), dim3(n_tokens),
                       dim3(256), 0, stream, h, msg, pair, hidden, eps);
}

void BuildRoutedTiles(const std::uint32_t* counts, std::uint32_t n_experts,
                      std::uint32_t tile_rows, std::int32_t* tiles,
                      std::uint32_t* n_tiles, hipStream_t stream) {
  (void)hipMemsetAsync(n_tiles, 0, sizeof(std::uint32_t), stream);
  const unsigned blocks = static_cast<unsigned>((n_experts + 255U) / 256U);
  hipLaunchKernelGGL(BuildRoutedTilesKernel, dim3(blocks), dim3(256), 0,
                     stream, counts, n_experts, tile_rows, tiles, n_tiles);
}


__global__ void FillLogScaleTauByPosKernel(float* __restrict__ tau,
                                           const std::uint32_t* __restrict__ d_pos,
                                           float inv_floor, float alpha,
                                           bool is_global) {
  if (!is_global) {
    tau[0] = 1.0F;
    return;
  }
  const float eff = static_cast<float>(*d_pos + 1U) * inv_floor;
  tau[0] = 1.0F + alpha * logf(eff > 1.0F ? eff : 1.0F);
}

__global__ void StoreKvF16ByPosKernel(const float* __restrict__ k_in,
                                      const float* __restrict__ v_in,
                                      __half* __restrict__ k_cache,
                                      __half* __restrict__ v_cache,
                                      const std::uint32_t* __restrict__ d_pos,
                                      std::uint32_t kv_stride,
                                      std::uint32_t wrap) {
  const std::size_t dst_off =
      static_cast<std::size_t>(KvSlot(wrap, *d_pos)) * kv_stride;
  for (std::size_t i = threadIdx.x; i < kv_stride; i += blockDim.x) {
    k_cache[dst_off + i] = __float2half(k_in[i]);
    v_cache[dst_off + i] = __float2half(v_in[i]);
  }
}

__global__ void CopyKvSlotByPosKernel(__half* __restrict__ cache,
                                      __half* __restrict__ backup,
                                      const std::uint32_t* __restrict__ d_pos,
                                      std::uint32_t kv_dim, bool to_backup,
                                      std::uint32_t wrap) {
  const std::size_t off =
      static_cast<std::size_t>(KvSlot(wrap, *d_pos)) * kv_dim;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < kv_dim;
       i += gridDim.x * blockDim.x) {
    if (to_backup) {
      backup[i] = cache[off + i];
    } else {
      cache[off + i] = backup[i];
    }
  }
}

__global__ void __launch_bounds__(256) InklingAttnWave32ByPosKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ out, const std::uint32_t* __restrict__ d_pos,
    std::uint32_t window, std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
    std::uint32_t rel_extent, float scale) {
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = *d_pos;
  const std::uint32_t lo =
      (window > 0 && cur_pos + 1U > window) ? (cur_pos + 1U - window) : 0U;

  const float* q_vec = q + static_cast<std::size_t>(qh) * 128U;
  const float4 q4 = *reinterpret_cast<const float4*>(q_vec + lane * 4U);
  const float* rel_vec =
      (rel != nullptr) ? (rel + static_cast<std::size_t>(qh) * 16U) : nullptr;
  const float rv = (rel_vec != nullptr && lane < 16U) ? rel_vec[lane] : 0.0F;
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * 128U;
  const std::size_t kv_head_off = static_cast<std::size_t>(kvh) * 128U + lane * 4U;

  float m = (wave == 0U && sinks != nullptr) ? sinks[qh] : -1e30F;
  float l = (wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
  float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

  for (std::uint32_t p = lo + wave; p <= cur_pos; p += 8U) {
    const std::size_t kv_off =
        static_cast<std::size_t>(KvSlot(window, p)) * kv_stride + kv_head_off;
    const uint2 k_raw = *reinterpret_cast<const uint2*>(k_cache + kv_off);
    const __half2* kh = reinterpret_cast<const __half2*>(&k_raw);
    const float2 k01 = __half22float2(kh[0]);
    const float2 k23 = __half22float2(kh[1]);
    float dot = q4.x * k01.x + q4.y * k01.y + q4.z * k23.x + q4.w * k23.y;
    for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
    float score = dot * scale;
    if (rel_vec != nullptr && rel_bank != nullptr) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        float rb = (lane < 16U) ? (rv * rel_bank[static_cast<std::size_t>(dist) * 16U + lane]) : 0.0F;
        for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
        score += __shfl(rb, 0);
      }
    }
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float w = __expf(score - m_new);
    const uint2 v_raw = *reinterpret_cast<const uint2*>(v_cache + kv_off);
    const __half2* vh = reinterpret_cast<const __half2*>(&v_raw);
    const float2 v01 = __half22float2(vh[0]);
    const float2 v23 = __half22float2(vh[1]);
    acc.x = acc.x * alpha + w * v01.x;
    acc.y = acc.y * alpha + w * v01.y;
    acc.z = acc.z * alpha + w * v23.x;
    acc.w = acc.w * alpha + w * v23.y;
    l = l * alpha + w;
    m = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_acc[8][128];
  if (lane == 0U) {
    smem_m[wave] = m;
    smem_l[wave] = l;
  }
  *reinterpret_cast<float4*>(&smem_acc[wave][lane * 4U]) = acc;
  __syncthreads();

  if (wave == 0U) {
    float m_all = -1e30F;
    for (int w = 0; w < 8; ++w) {
      if (smem_l[w] > 0.0F) m_all = fmaxf(m_all, smem_m[w]);
    }
    float l_tot = 0.0F;
    float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int w = 0; w < 8; ++w) {
      const float lw = smem_l[w];
      if (lw > 0.0F) {
        const float sw = __expf(smem_m[w] - m_all);
        l_tot += sw * lw;
        const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[w][lane * 4U]);
        acc_tot.x += sw * aw.x;
        acc_tot.y += sw * aw.y;
        acc_tot.z += sw * aw.z;
        acc_tot.w += sw * aw.w;
      }
    }
    const float inv_l = (l_tot > 0.0F) ? (1.0F / l_tot) : 0.0F;
    float4 out4 = make_float4(acc_tot.x * inv_l, acc_tot.y * inv_l,
                              acc_tot.z * inv_l, acc_tot.w * inv_l);
    *reinterpret_cast<float4*>(out + static_cast<std::size_t>(qh) * 128U + lane * 4U) = out4;
  }
}

void FillLogScaleTauByPos(float* tau, const std::uint32_t* d_pos,
                          std::uint32_t floor_val, float alpha, bool is_global,
                          hipStream_t stream) {
  hipLaunchKernelGGL(FillLogScaleTauByPosKernel, dim3(1), dim3(1), 0, stream,
                     tau, d_pos, 1.0F / static_cast<float>(floor_val), alpha,
                     is_global);
}

void StoreKvF16ByPos(const float* k_in, const float* v_in, __half* k_cache,
                     __half* v_cache, const std::uint32_t* d_pos,
                     std::uint32_t n_kv_heads, std::uint32_t head_dim,
                     hipStream_t stream, std::uint32_t wrap) {
  const std::uint32_t kv_stride = n_kv_heads * head_dim;
  hipLaunchKernelGGL(StoreKvF16ByPosKernel, dim3(1), dim3(256), 0, stream,
                     k_in, v_in, k_cache, v_cache, d_pos, kv_stride, wrap);
}

void AttentionDecodeByPos(const float* q, const __half* k_cache,
                          const __half* v_cache, const float* sinks,
                          const float* rel, const float* rel_bank, float* out,
                          const std::uint32_t* d_pos, std::uint32_t window,
                          std::uint32_t n_heads, std::uint32_t n_kv_heads,
                          std::uint32_t head_dim, std::uint32_t rel_extent,
                          float scale, hipStream_t stream, float* splitk_scratch) {
  if (head_dim == 128U && splitk_scratch != nullptr && n_heads <= 32U) {
    const std::uint32_t n_splits = (window > 0U && window <= 2048U) ? 8U : 32U;
    if (n_heads == n_kv_heads * 3U) {
      hipLaunchKernelGGL((InklingAttnSplitKGqaKernel<3U>),
                         dim3(1U, n_kv_heads, n_splits), dim3(256), 0, stream,
                         q, k_cache, v_cache, sinks, rel, rel_bank,
                         splitk_scratch, 0U, d_pos, window, n_heads, n_kv_heads,
                         rel_extent, scale, n_splits);
    } else {
      hipLaunchKernelGGL(InklingAttnSplitKKernel, dim3(1U, n_heads, n_splits),
                         dim3(256), 0, stream, q, k_cache, v_cache, sinks, rel,
                         rel_bank, splitk_scratch, 0U, d_pos, window,
                         n_heads, n_kv_heads, rel_extent, scale, n_splits);
    }
    hipLaunchKernelGGL(InklingAttnSplitKMergeKernel, dim3(1U, n_heads),
                       dim3(32), 0, stream, splitk_scratch, out, n_heads,
                       n_splits);
    return;
  }
  hipLaunchKernelGGL(InklingAttnWave32ByPosKernel, dim3(1, n_heads), dim3(256),
                     0, stream, q, k_cache, v_cache, sinks, rel, rel_bank, out,
                     d_pos, window, n_heads, n_kv_heads, rel_extent, scale);
}

void CopyKvSlotByPos(__half* cache, __half* backup, const std::uint32_t* d_pos,
                     std::uint32_t kv_dim, bool to_backup, hipStream_t stream,
                     std::uint32_t wrap) {
  hipLaunchKernelGGL(CopyKvSlotByPosKernel, dim3((kv_dim + 255U) / 256U),
                     dim3(256), 0, stream, cache, backup, d_pos, kv_dim,
                     to_backup, wrap);
}

// ---------------------------------------------------------------------------
// Blocked-Q8 KV: shared 34-byte layout, inkling-local wrap-aware store and
// fused-dequant attention.
// Row layout (must match core::compute::blocked_kv::KvBlockedRowBytes with
// 34-byte blocks): each 32-element block holds 32 symmetric-INT8 codes
// (amax/127, rintf, codec-identical to blocked_kv::KvCodecQ8) followed by one
// f16 block scale. kv_dim == 1024 gives 32 blocks/row, 1088 bytes/row.
// Store/attention/copy take the ring `wrap` (0 = dense) and apply the same
// KvSlot rule as the F16 path, so SWA ring behavior is unchanged.
// NOTE (q4): keys are always Q8 (34B blocks); values may be Q8 (34B) or
// K8V4 packed nibbles (18B). Every V read/dequant below is templated on the
// value codec, so both layouts share one kernel body.
// ---------------------------------------------------------------------------

namespace bkv = ::mbufo::core::compute::blocked_kv;

// Fused-dequant load for one lane's 4 head elements from a blocked row.
// Codec math (quant grid, nibble packing, scale conversion) comes from the
// shared trait; only the lane->block addressing lives here. Q8 reads 4 int8
// codes; Q4 reads 2 payload bytes holding 4 nibbles.
template <typename Codec>
__device__ __forceinline__ float4 BlockedDequant4(
    const std::uint8_t* __restrict__ row, std::uint32_t lane) {
  constexpr std::uint32_t kBB = Codec::kBlockBytes;
  const std::uint32_t b = bkv::BlockOfLane(lane);
  const std::uint32_t off = bkv::OffsetOfLane(lane);
  const std::uint8_t* __restrict__ blk = row + b * kBB;
  const float sc = bkv::LoadScaleF16(blk + kBB - 2);
  if constexpr (std::is_same_v<Codec, bkv::KvCodecQ4>) {
    const std::uint16_t w =
        *reinterpret_cast<const std::uint16_t*>(blk + off / 2);
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const std::uint32_t nib = (w >> (8 * (i / 2) + 4 * (i & 1))) & 0xFu;
      v[i] = static_cast<float>(bkv::KvCodecQ4::DecodeNibble(nib)) * sc;
    }
    return make_float4(v[0], v[1], v[2], v[3]);
  } else {
    const std::int8_t* e = reinterpret_cast<const std::int8_t*>(blk + off);
    return make_float4(Codec::Decode(e[0]) * sc, Codec::Decode(e[1]) * sc,
                       Codec::Decode(e[2]) * sc, Codec::Decode(e[3]) * sc);
  }
}

// Graph-capture store: single token from *d_pos with ring wrap. The
// non-captured path instead calls shared blocked_kv::QuantizeKvRows (engine).
// One block per (kv-head, 32-elem block); 32 threads cooperatively quantize
// with per-side amax scales.
template <typename Codec>
__device__ __forceinline__ void StoreBlockedBlock(
    std::uint8_t* __restrict__ blk, float val, float scale,
    std::uint32_t lane, bool live) {
  if (lane == 0) {
    bkv::StoreScaleF16(blk + Codec::kBlockBytes - 2, scale);
  }
  if constexpr (std::is_same_v<Codec, bkv::KvCodecQ4>) {
    const std::uint32_t nib = bkv::KvCodecQ4::EncodeNibble(val / scale);
    const std::uint32_t s0 = (lane * 2U) & 31U;
    const std::uint32_t lo = __shfl_sync(0xFFFFFFFFFFFFFFFFull, nib, s0);
    const std::uint32_t hi = __shfl_sync(0xFFFFFFFFFFFFFFFFull, nib, s0 + 1U);
    if (live && lane < 16U) {
      blk[lane] = static_cast<std::uint8_t>(lo | (hi << 4));
    }
  } else if (live) {
    blk[lane] = Codec::Encode(val / scale);
  }
}

template <typename KCodec, typename VCodec>
__global__ void StoreKvQ8ByPosKernel(const float* __restrict__ k_in,
                                     const float* __restrict__ v_in,
                                     bkv::BlockedKvView<KCodec> k_cache,
                                     bkv::BlockedKvView<VCodec> v_cache,
                                     const std::uint32_t* __restrict__ d_pos,
                                     std::uint32_t head_dim,
                                     std::uint32_t wrap) {
  const std::uint32_t head = blockIdx.x;
  const std::uint32_t blk = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;  // < 32
  const std::uint32_t slot = KvSlot(wrap, *d_pos);
  const float* k_row = k_in + static_cast<std::size_t>(head) * head_dim +
                       static_cast<std::size_t>(blk) * 32U;
  const float* v_row = v_in + static_cast<std::size_t>(head) * head_dim +
                       static_cast<std::size_t>(blk) * 32U;
  const bool live = (blk * 32U + lane) < head_dim;
  const float kv = live ? k_row[lane] : 0.0F;
  const float vv = live ? v_row[lane] : 0.0F;
  float ak = fabsf(kv);
  float av = fabsf(vv);
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    ak = fmaxf(ak, __shfl_xor(ak, off));
    av = fmaxf(av, __shfl_xor(av, off));
  }
  const float sk = bkv::ScaleFromAmax(ak, KCodec::kRange);
  const float sv = bkv::ScaleFromAmax(av, VCodec::kRange);
  std::uint8_t* kb =
      k_cache.data + static_cast<std::size_t>(slot) * k_cache.row_stride +
      static_cast<std::size_t>(head) * k_cache.head_stride +
      static_cast<std::size_t>(blk) * KCodec::kBlockBytes;
  std::uint8_t* vb =
      v_cache.data + static_cast<std::size_t>(slot) * v_cache.row_stride +
      static_cast<std::size_t>(head) * v_cache.head_stride +
      static_cast<std::size_t>(blk) * VCodec::kBlockBytes;
  StoreBlockedBlock<KCodec>(kb, kv, sk, lane, live);
  StoreBlockedBlock<VCodec>(vb, vv, sv, lane, live);
}

template <std::uint32_t kQpg, typename KCodec, typename VCodec>
__global__ void __launch_bounds__(256) InklingAttnSplitKGqaQ8Kernel(
    const float* __restrict__ q, bkv::BlockedKvView<KCodec> k_cache,
    bkv::BlockedKvView<VCodec> v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ split_buf, std::uint32_t start_pos,
    const std::uint32_t* __restrict__ d_pos, std::uint32_t window,
    std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
    std::uint32_t rel_extent, float scale, std::uint32_t n_splits) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t kvh = blockIdx.y;
  const std::uint32_t sp = blockIdx.z;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t qh0 = kvh * kQpg;
  const std::uint32_t cur_pos = (d_pos != nullptr ? *d_pos : start_pos) + tok;
  const std::uint32_t lo =
      (window > 0U && cur_pos + 1U > window) ? (cur_pos + 1U - window) : 0U;
  const std::uint32_t total_kv = (cur_pos >= lo) ? (cur_pos - lo + 1U) : 0U;
  const std::uint32_t chunk = (total_kv + n_splits - 1U) / n_splits;
  const std::uint32_t p_beg = lo + sp * chunk;
  const std::uint32_t p_end =
      (p_beg < cur_pos + 1U)
          ? ((p_beg + chunk < cur_pos + 1U) ? (p_beg + chunk) : (cur_pos + 1U))
          : p_beg;

  float4 q4[kQpg];
  float rv[kQpg];
  float m[kQpg];
  float l[kQpg];
  float4 acc[kQpg];
#pragma unroll
  for (std::uint32_t g = 0; g < kQpg; ++g) {
    const std::uint32_t qh = qh0 + g;
    const float* q_vec =
        q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U;
    q4[g] = *reinterpret_cast<const float4*>(q_vec + lane * 4U);
    rv[g] = (rel != nullptr && lane < 16U)
                ? rel[(static_cast<std::size_t>(tok) * n_q_heads + qh) * 16U + lane]
                : 0.0F;
    m[g] = (sp == 0U && wave == 0U && sinks != nullptr)
               ? sinks[static_cast<std::size_t>(tok) * n_q_heads + qh]
               : -1e30F;
    l[g] = (sp == 0U && wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
    acc[g] = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
  }

  const std::size_t k_head_bytes =
      static_cast<std::size_t>(kvh) * k_cache.head_stride;
  const std::size_t v_head_bytes =
      static_cast<std::size_t>(kvh) * v_cache.head_stride;
  const bool has_rel = (rel != nullptr && rel_bank != nullptr);

  std::uint32_t p = p_beg + wave;
  for (; p + 24U < p_end; p += 32U) {
    float4 k4[4];
    float4 v4[4];
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const std::uint8_t* k_row =
          k_cache.data + static_cast<std::size_t>(KvSlot(window, p + static_cast<std::uint32_t>(u) * 8U)) * k_cache.row_stride + k_head_bytes;
      const std::uint8_t* v_row =
          v_cache.data + static_cast<std::size_t>(KvSlot(window, p + static_cast<std::uint32_t>(u) * 8U)) * v_cache.row_stride + v_head_bytes;
      k4[u] = BlockedDequant4<KCodec>(k_row, lane);
      v4[u] = BlockedDequant4<VCodec>(v_row, lane);
    }
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      const std::uint32_t pu = p + static_cast<std::uint32_t>(u) * 8U;
      float bank_val = 0.0F;
      bool use_rel = false;
      if (has_rel) {
        const std::uint32_t dist = cur_pos - pu;
        if (dist < rel_extent) {
          use_rel = true;
          if (lane < 16U) {
            bank_val = rel_bank[static_cast<std::size_t>(dist) * 16U + lane];
          }
        }
      }
#pragma unroll
      for (std::uint32_t g = 0; g < kQpg; ++g) {
        float dot = q4[g].x * k4[u].x + q4[g].y * k4[u].y + q4[g].z * k4[u].z + q4[g].w * k4[u].w;
        for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
        float score = dot * scale;
        if (use_rel) {
          float rb = rv[g] * bank_val;
          for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
          score += __shfl(rb, 0);
        }
        const float m_new = fmaxf(m[g], score);
        const float alpha = __expf(m[g] - m_new);
        const float w = __expf(score - m_new);
        acc[g].x = acc[g].x * alpha + w * v4[u].x;
        acc[g].y = acc[g].y * alpha + w * v4[u].y;
        acc[g].z = acc[g].z * alpha + w * v4[u].z;
        acc[g].w = acc[g].w * alpha + w * v4[u].w;
        l[g] = l[g] * alpha + w;
        m[g] = m_new;
      }
    }
  }
  for (; p < p_end; p += 8U) {
    const std::uint8_t* k_row =
        k_cache.data + static_cast<std::size_t>(KvSlot(window, p)) * k_cache.row_stride + k_head_bytes;
    const std::uint8_t* v_row =
        v_cache.data + static_cast<std::size_t>(KvSlot(window, p)) * v_cache.row_stride + v_head_bytes;
    const float4 k4 = BlockedDequant4<KCodec>(k_row, lane);
    const float4 v4 = BlockedDequant4<VCodec>(v_row, lane);

    float bank_val = 0.0F;
    bool use_rel = false;
    if (has_rel) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        use_rel = true;
        if (lane < 16U) {
          bank_val = rel_bank[static_cast<std::size_t>(dist) * 16U + lane];
        }
      }
    }

#pragma unroll
    for (std::uint32_t g = 0; g < kQpg; ++g) {
      float dot = q4[g].x * k4.x + q4[g].y * k4.y + q4[g].z * k4.z + q4[g].w * k4.w;
      for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
      float score = dot * scale;
      if (use_rel) {
        float rb = rv[g] * bank_val;
        for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
        score += __shfl(rb, 0);
      }
      const float m_new = fmaxf(m[g], score);
      const float alpha = __expf(m[g] - m_new);
      const float w = __expf(score - m_new);
      acc[g].x = acc[g].x * alpha + w * v4.x;
      acc[g].y = acc[g].y * alpha + w * v4.y;
      acc[g].z = acc[g].z * alpha + w * v4.z;
      acc[g].w = acc[g].w * alpha + w * v4.w;
      l[g] = l[g] * alpha + w;
      m[g] = m_new;
    }
  }

  __shared__ float smem_m[kQpg][8];
  __shared__ float smem_l[kQpg][8];
  __shared__ float smem_acc[kQpg][8][128];
#pragma unroll
  for (std::uint32_t g = 0; g < kQpg; ++g) {
    if (lane == 0U) {
      smem_m[g][wave] = m[g];
      smem_l[g][wave] = l[g];
    }
    *reinterpret_cast<float4*>(&smem_acc[g][wave][lane * 4U]) = acc[g];
  }
  __syncthreads();

  if (wave < kQpg) {
    const std::uint32_t g = wave;
    const std::uint32_t qh = qh0 + g;
    float m_all = -1e30F;
    for (int w = 0; w < 8; ++w) {
      if (smem_l[g][w] > 0.0F) m_all = fmaxf(m_all, smem_m[g][w]);
    }
    float l_tot = 0.0F;
    float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int w = 0; w < 8; ++w) {
      const float lw = smem_l[g][w];
      if (lw > 0.0F) {
        const float sw = __expf(smem_m[g][w] - m_all);
        l_tot += sw * lw;
        const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[g][w][lane * 4U]);
        acc_tot.x += sw * aw.x;
        acc_tot.y += sw * aw.y;
        acc_tot.z += sw * aw.z;
        acc_tot.w += sw * aw.w;
      }
    }
    float* dst = split_buf + ((static_cast<std::size_t>(tok) * n_q_heads + qh) * n_splits + sp) * 130U;
    if (lane == 0U) {
      dst[0] = m_all;
      dst[1] = l_tot;
    }
    *reinterpret_cast<float4*>(dst + 2U + lane * 4U) = acc_tot;
  }
}

// Q8 twin of InklingAttnWave32Kernel (generic tok-grid fallback + debug
// cross-check against the split-K path).
template <typename KCodec, typename VCodec>
__global__ void __launch_bounds__(256) InklingAttnWave32Q8Kernel(
    const float* __restrict__ q, bkv::BlockedKvView<KCodec> k_cache,
    bkv::BlockedKvView<VCodec> v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ out, std::uint32_t start_pos,
    std::uint32_t min_pos_base, std::uint32_t window, std::uint32_t n_q_heads,
    std::uint32_t n_kv_heads, std::uint32_t rel_extent, float scale) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = start_pos + tok;
  const std::uint32_t min_pos =
      (window > 0 && cur_pos + 1 > window) ? (cur_pos + 1 - window) : 0U;
  const std::uint32_t lo = min_pos > min_pos_base ? min_pos : min_pos_base;

  const float* q_vec =
      q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U;
  const float4 q4 = *reinterpret_cast<const float4*>(q_vec + lane * 4U);

  const float* rel_vec =
      (rel != nullptr)
          ? rel + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 16U
          : nullptr;
  const float rv = (rel_vec != nullptr && lane < 16U) ? rel_vec[lane] : 0.0F;
  const std::size_t k_head_bytes =
      static_cast<std::size_t>(kvh) * k_cache.head_stride;
  const std::size_t v_head_bytes =
      static_cast<std::size_t>(kvh) * v_cache.head_stride;

  float m = (wave == 0U && sinks != nullptr)
                ? sinks[static_cast<std::size_t>(tok) * n_q_heads + qh]
                : -1e30F;
  float l = (wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
  float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

  for (std::uint32_t p = lo + wave; p <= cur_pos; p += 8U) {
    const std::uint8_t* k_row =
        k_cache.data + static_cast<std::size_t>(KvSlot(window, p)) * k_cache.row_stride + k_head_bytes;
    const std::uint8_t* v_row =
        v_cache.data + static_cast<std::size_t>(KvSlot(window, p)) * v_cache.row_stride + v_head_bytes;
    const float4 k4 = BlockedDequant4<KCodec>(k_row, lane);
    float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
    for (int off = 16; off > 0; off /= 2) {
      dot += __shfl_xor(dot, off);
    }
    float score = dot * scale;
    if (rel_vec != nullptr && rel_bank != nullptr) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        float rb = (lane < 16U) ? (rv * rel_bank[static_cast<std::size_t>(dist) * 16U + lane]) : 0.0F;
        for (int off = 8; off > 0; off /= 2) {
          rb += __shfl_xor(rb, off);
        }
        score += __shfl(rb, 0);
      }
    }
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float w = __expf(score - m_new);
    const float4 v4 = BlockedDequant4<VCodec>(v_row, lane);
    acc.x = acc.x * alpha + w * v4.x;
    acc.y = acc.y * alpha + w * v4.y;
    acc.z = acc.z * alpha + w * v4.z;
    acc.w = acc.w * alpha + w * v4.w;
    l = l * alpha + w;
    m = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_acc[8][128];
  if (lane == 0U) {
    smem_m[wave] = m;
    smem_l[wave] = l;
  }
  *reinterpret_cast<float4*>(&smem_acc[wave][lane * 4U]) = acc;
  __syncthreads();

  if (wave == 0U) {
    float m_all = -1e30F;
    for (int w = 0; w < 8; ++w) {
      if (smem_l[w] > 0.0F) m_all = fmaxf(m_all, smem_m[w]);
    }
    float l_tot = 0.0F;
    float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int w = 0; w < 8; ++w) {
      const float lw = smem_l[w];
      if (lw > 0.0F) {
        const float sw = __expf(smem_m[w] - m_all);
        l_tot += sw * lw;
        const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[w][lane * 4U]);
        acc_tot.x += sw * aw.x;
        acc_tot.y += sw * aw.y;
        acc_tot.z += sw * aw.z;
        acc_tot.w += sw * aw.w;
      }
    }
    const float inv_l = (l_tot > 0.0F) ? (1.0F / l_tot) : 0.0F;
    float4 out4 = make_float4(acc_tot.x * inv_l, acc_tot.y * inv_l,
                              acc_tot.z * inv_l, acc_tot.w * inv_l);
    *reinterpret_cast<float4*>(
        out + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128U + lane * 4U) = out4;
  }
}

// Q8 twin of InklingAttnWave32ByPosKernel (graph-capture fallback).
template <typename KCodec, typename VCodec>
__global__ void __launch_bounds__(256) InklingAttnWave32Q8ByPosKernel(
    const float* __restrict__ q, bkv::BlockedKvView<KCodec> k_cache,
    bkv::BlockedKvView<VCodec> v_cache, const float* __restrict__ sinks,
    const float* __restrict__ rel, const float* __restrict__ rel_bank,
    float* __restrict__ out, const std::uint32_t* __restrict__ d_pos,
    std::uint32_t window, std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
    std::uint32_t rel_extent, float scale) {
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = *d_pos;
  const std::uint32_t lo =
      (window > 0 && cur_pos + 1U > window) ? (cur_pos + 1U - window) : 0U;

  const float* q_vec = q + static_cast<std::size_t>(qh) * 128U;
  const float4 q4 = *reinterpret_cast<const float4*>(q_vec + lane * 4U);
  const float* rel_vec =
      (rel != nullptr) ? (rel + static_cast<std::size_t>(qh) * 16U) : nullptr;
  const float rv = (rel_vec != nullptr && lane < 16U) ? rel_vec[lane] : 0.0F;
  const std::uint32_t kv_head_stride = k_cache.head_stride;
  const std::size_t kv_head_bytes =
      static_cast<std::size_t>(kvh) * kv_head_stride;
  const std::size_t v_kv_head_bytes =
      static_cast<std::size_t>(kvh) * v_cache.head_stride;

  float m = (wave == 0U && sinks != nullptr) ? sinks[qh] : -1e30F;
  float l = (wave == 0U && sinks != nullptr) ? 1.0F : 0.0F;
  float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

  for (std::uint32_t p = lo + wave; p <= cur_pos; p += 8U) {
    const std::uint8_t* k_row =
        k_cache.data + static_cast<std::size_t>(KvSlot(window, p)) * k_cache.row_stride + kv_head_bytes;
    const std::uint8_t* v_row =
        v_cache.data + static_cast<std::size_t>(KvSlot(window, p)) * v_cache.row_stride + v_kv_head_bytes;
    const float4 k4 = BlockedDequant4<KCodec>(k_row, lane);
    float dot = q4.x * k4.x + q4.y * k4.y + q4.z * k4.z + q4.w * k4.w;
    for (int off = 16; off > 0; off /= 2) dot += __shfl_xor(dot, off);
    float score = dot * scale;
    if (rel_vec != nullptr && rel_bank != nullptr) {
      const std::uint32_t dist = cur_pos - p;
      if (dist < rel_extent) {
        float rb = (lane < 16U) ? (rv * rel_bank[static_cast<std::size_t>(dist) * 16U + lane]) : 0.0F;
        for (int off = 8; off > 0; off /= 2) rb += __shfl_xor(rb, off);
        score += __shfl(rb, 0);
      }
    }
    const float m_new = fmaxf(m, score);
    const float alpha = __expf(m - m_new);
    const float w = __expf(score - m_new);
    const float4 v4 = BlockedDequant4<VCodec>(v_row, lane);
    acc.x = acc.x * alpha + w * v4.x;
    acc.y = acc.y * alpha + w * v4.y;
    acc.z = acc.z * alpha + w * v4.z;
    acc.w = acc.w * alpha + w * v4.w;
    l = l * alpha + w;
    m = m_new;
  }

  __shared__ float smem_m[8];
  __shared__ float smem_l[8];
  __shared__ float smem_acc[8][128];
  if (lane == 0U) {
    smem_m[wave] = m;
    smem_l[wave] = l;
  }
  *reinterpret_cast<float4*>(&smem_acc[wave][lane * 4U]) = acc;
  __syncthreads();

  if (wave == 0U) {
    float m_all = -1e30F;
    for (int w = 0; w < 8; ++w) {
      if (smem_l[w] > 0.0F) m_all = fmaxf(m_all, smem_m[w]);
    }
    float l_tot = 0.0F;
    float4 acc_tot = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    for (int w = 0; w < 8; ++w) {
      const float lw = smem_l[w];
      if (lw > 0.0F) {
        const float sw = __expf(smem_m[w] - m_all);
        l_tot += sw * lw;
        const float4 aw = *reinterpret_cast<const float4*>(&smem_acc[w][lane * 4U]);
        acc_tot.x += sw * aw.x;
        acc_tot.y += sw * aw.y;
        acc_tot.z += sw * aw.z;
        acc_tot.w += sw * aw.w;
      }
    }
    const float inv_l = (l_tot > 0.0F) ? (1.0F / l_tot) : 0.0F;
    float4 out4 = make_float4(acc_tot.x * inv_l, acc_tot.y * inv_l,
                              acc_tot.z * inv_l, acc_tot.w * inv_l);
    *reinterpret_cast<float4*>(out + static_cast<std::size_t>(qh) * 128U + lane * 4U) = out4;
  }
}

__global__ void CopyKvSlotQ8ByPosKernel(std::uint8_t* __restrict__ cache,
                                       std::uint8_t* __restrict__ backup,
                                       const std::uint32_t* __restrict__ d_pos,
                                       std::uint32_t row_bytes, bool to_backup,
                                       std::uint32_t wrap) {
  const std::size_t off =
      static_cast<std::size_t>(KvSlot(wrap, *d_pos)) * row_bytes;
  for (std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < row_bytes;
       i += gridDim.x * blockDim.x) {
    if (to_backup) {
      backup[i] = cache[off + i];
    } else {
      cache[off + i] = backup[i];
    }
  }
}

template <typename KCodec, typename VCodec>
static void StoreKvQ8ByPosImpl(const float* k_in, const float* v_in,
                               const bkv::BlockedKvView<KCodec>& k_cache,
                               const bkv::BlockedKvView<VCodec>& v_cache,
                               const std::uint32_t* d_pos,
                               std::uint32_t n_kv_heads, std::uint32_t head_dim,
                               hipStream_t stream, std::uint32_t wrap) {
  if (k_in == nullptr || v_in == nullptr) return;
  if (k_cache.data == nullptr || v_cache.data == nullptr) return;
  const std::uint32_t head_blocks = (head_dim + 31U) / 32U;
  hipLaunchKernelGGL((StoreKvQ8ByPosKernel<KCodec, VCodec>),
                     dim3(n_kv_heads, head_blocks), dim3(32), 0, stream, k_in,
                     v_in, k_cache, v_cache, d_pos, head_dim, wrap);
}

void StoreKvQ8ByPos(const float* k_in, const float* v_in,
                    const BlockedKvQ8View& k_cache,
                    const BlockedKvQ8View& v_cache,
                    const std::uint32_t* d_pos, std::uint32_t n_kv_heads,
                    std::uint32_t head_dim, hipStream_t stream,
                    std::uint32_t wrap) {
  StoreKvQ8ByPosImpl<bkv::KvCodecQ8, bkv::KvCodecQ8>(
      k_in, v_in, k_cache, v_cache, d_pos, n_kv_heads, head_dim, stream, wrap);
}

void StoreKvQ8ByPos(const float* k_in, const float* v_in,
                    const BlockedKvQ8View& k_cache,
                    const BlockedKvQ4View& v_cache,
                    const std::uint32_t* d_pos, std::uint32_t n_kv_heads,
                    std::uint32_t head_dim, hipStream_t stream,
                    std::uint32_t wrap) {
  StoreKvQ8ByPosImpl<bkv::KvCodecQ8, bkv::KvCodecQ4>(
      k_in, v_in, k_cache, v_cache, d_pos, n_kv_heads, head_dim, stream, wrap);
}

void StoreKvQ8ByPos(const float* k_in, const float* v_in,
                    const BlockedKvQ4View& k_cache,
                    const BlockedKvQ8View& v_cache,
                    const std::uint32_t* d_pos, std::uint32_t n_kv_heads,
                    std::uint32_t head_dim, hipStream_t stream,
                    std::uint32_t wrap) {
  StoreKvQ8ByPosImpl<bkv::KvCodecQ4, bkv::KvCodecQ8>(
      k_in, v_in, k_cache, v_cache, d_pos, n_kv_heads, head_dim, stream, wrap);
}

void StoreKvQ8ByPos(const float* k_in, const float* v_in,
                    const BlockedKvQ4View& k_cache,
                    const BlockedKvQ4View& v_cache,
                    const std::uint32_t* d_pos, std::uint32_t n_kv_heads,
                    std::uint32_t head_dim, hipStream_t stream,
                    std::uint32_t wrap) {
  StoreKvQ8ByPosImpl<bkv::KvCodecQ4, bkv::KvCodecQ4>(
      k_in, v_in, k_cache, v_cache, d_pos, n_kv_heads, head_dim, stream, wrap);
}

template <typename KCodec, typename VCodec>
static void AttentionDecodeQ8Impl(
    const float* q, const bkv::BlockedKvView<KCodec>& k_cache,
    const bkv::BlockedKvView<VCodec>& v_cache, const float* sinks,
    const float* rel, const float* rel_bank, float* out,
    std::uint32_t start_pos, std::uint32_t window, std::uint32_t n_heads,
    std::uint32_t n_kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_extent, float scale, hipStream_t stream,
    float* splitk_scratch) {
  if (head_dim != 128U || splitk_scratch == nullptr) return;
  if (n_heads != n_kv_heads * 3U) return;
  const std::uint32_t n_splits = (window > 0U && window <= 2048U) ? 8U : 32U;
  hipLaunchKernelGGL((InklingAttnSplitKGqaQ8Kernel<3U, KCodec, VCodec>),
                     dim3(1U, n_kv_heads, n_splits), dim3(256), 0, stream,
                     q, k_cache, v_cache, sinks, rel, rel_bank,
                     splitk_scratch, start_pos, nullptr, window, n_heads,
                     n_kv_heads, rel_extent, scale, n_splits);
  hipLaunchKernelGGL(InklingAttnSplitKMergeKernel, dim3(1U, n_heads),
                     dim3(32), 0, stream, splitk_scratch, out, n_heads,
                     n_splits);
}

void AttentionDecodeQ8(const float* q, const BlockedKvQ8View& k_cache,
                       const BlockedKvQ8View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_heads, std::uint32_t n_kv_heads,
                       std::uint32_t head_dim, std::uint32_t rel_extent,
                       float scale, hipStream_t stream,
                       float* splitk_scratch) {
  AttentionDecodeQ8Impl<bkv::KvCodecQ8, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_heads, n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

void AttentionDecodeQ8(const float* q, const BlockedKvQ8View& k_cache,
                       const BlockedKvQ4View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_heads, std::uint32_t n_kv_heads,
                       std::uint32_t head_dim, std::uint32_t rel_extent,
                       float scale, hipStream_t stream,
                       float* splitk_scratch) {
  AttentionDecodeQ8Impl<bkv::KvCodecQ8, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_heads, n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

void AttentionDecodeQ8(const float* q, const BlockedKvQ4View& k_cache,
                       const BlockedKvQ8View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_heads, std::uint32_t n_kv_heads,
                       std::uint32_t head_dim, std::uint32_t rel_extent,
                       float scale, hipStream_t stream,
                       float* splitk_scratch) {
  AttentionDecodeQ8Impl<bkv::KvCodecQ4, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_heads, n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

void AttentionDecodeQ8(const float* q, const BlockedKvQ4View& k_cache,
                       const BlockedKvQ4View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_heads, std::uint32_t n_kv_heads,
                       std::uint32_t head_dim, std::uint32_t rel_extent,
                       float scale, hipStream_t stream,
                       float* splitk_scratch) {
  AttentionDecodeQ8Impl<bkv::KvCodecQ4, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_heads, n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

// Forward: large-prefill fallback, defined with the other launchers below.
void AttentionWave32Q8(const float* q, const std::uint8_t* k_cache,
                       const std::uint8_t* v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_tokens, std::uint32_t n_q_heads,
                       std::uint32_t n_kv_heads, std::uint32_t rel_extent,
                       float scale, hipStream_t stream,
                       std::uint32_t row_stride);
template <typename KCodec, typename VCodec>
static void AttentionPrefillQ8Impl(
    const float* q, const bkv::BlockedKvView<KCodec>& k_cache,
    const bkv::BlockedKvView<VCodec>& v_cache, const float* sinks,
    const float* rel, const float* rel_bank, float* out,
    std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t window,
    std::uint32_t n_heads, std::uint32_t n_kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_extent, float scale, hipStream_t stream,
    float* splitk_scratch) {
  if (n_tokens == 0 || head_dim != 128U) return;
  if (n_heads != n_kv_heads * 3U) return;
  // Speculative-verify batches stay on split-K; everything wider rides the
  // shared WMMA prefill (scratch-free).
  if (n_tokens > 8U || splitk_scratch == nullptr) {
    (void)fwmma::FlashWmmaPrefillBias(
        {q, sinks, rel, rel_bank, out, n_tokens, start_pos, n_heads, n_kv_heads,
         head_dim, window, /*ring=*/0U, rel_extent, scale, stream},
        k_cache, v_cache);
    return;
  }
  const std::uint32_t n_splits = (window > 0U && window <= 2048U) ? 8U : 32U;
  hipLaunchKernelGGL((InklingAttnSplitKGqaQ8Kernel<3U, KCodec, VCodec>),
                     dim3(n_tokens, n_kv_heads, n_splits), dim3(256), 0,
                     stream, q, k_cache, v_cache, sinks, rel, rel_bank,
                     splitk_scratch, start_pos, nullptr, window, n_heads,
                     n_kv_heads, rel_extent, scale, n_splits);
  hipLaunchKernelGGL(InklingAttnSplitKMergeKernel, dim3(n_tokens, n_heads),
                     dim3(32), 0, stream, splitk_scratch, out, n_heads,
                     n_splits);
}

void AttentionPrefillQ8(const float* q, const BlockedKvQ8View& k_cache,
                        const BlockedKvQ8View& v_cache, const float* sinks,
                        const float* rel, const float* rel_bank, float* out,
                        std::uint32_t n_tokens, std::uint32_t start_pos,
                        std::uint32_t window, std::uint32_t n_heads,
                        std::uint32_t n_kv_heads, std::uint32_t head_dim,
                        std::uint32_t rel_extent, float scale,
                        hipStream_t stream, float* splitk_scratch) {
  AttentionPrefillQ8Impl<bkv::KvCodecQ8, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, n_tokens, start_pos,
      window, n_heads, n_kv_heads, head_dim, rel_extent, scale, stream,
      splitk_scratch);
}

void AttentionPrefillQ8(const float* q, const BlockedKvQ8View& k_cache,
                        const BlockedKvQ4View& v_cache, const float* sinks,
                        const float* rel, const float* rel_bank, float* out,
                        std::uint32_t n_tokens, std::uint32_t start_pos,
                        std::uint32_t window, std::uint32_t n_heads,
                        std::uint32_t n_kv_heads, std::uint32_t head_dim,
                        std::uint32_t rel_extent, float scale,
                        hipStream_t stream, float* splitk_scratch) {
  AttentionPrefillQ8Impl<bkv::KvCodecQ8, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, n_tokens, start_pos,
      window, n_heads, n_kv_heads, head_dim, rel_extent, scale, stream,
      splitk_scratch);
}

void AttentionPrefillQ8(const float* q, const BlockedKvQ4View& k_cache,
                        const BlockedKvQ8View& v_cache, const float* sinks,
                        const float* rel, const float* rel_bank, float* out,
                        std::uint32_t n_tokens, std::uint32_t start_pos,
                        std::uint32_t window, std::uint32_t n_heads,
                        std::uint32_t n_kv_heads, std::uint32_t head_dim,
                        std::uint32_t rel_extent, float scale,
                        hipStream_t stream, float* splitk_scratch) {
  AttentionPrefillQ8Impl<bkv::KvCodecQ4, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, n_tokens, start_pos,
      window, n_heads, n_kv_heads, head_dim, rel_extent, scale, stream,
      splitk_scratch);
}

void AttentionPrefillQ8(const float* q, const BlockedKvQ4View& k_cache,
                        const BlockedKvQ4View& v_cache, const float* sinks,
                        const float* rel, const float* rel_bank, float* out,
                        std::uint32_t n_tokens, std::uint32_t start_pos,
                        std::uint32_t window, std::uint32_t n_heads,
                        std::uint32_t n_kv_heads, std::uint32_t head_dim,
                        std::uint32_t rel_extent, float scale,
                        hipStream_t stream, float* splitk_scratch) {
  AttentionPrefillQ8Impl<bkv::KvCodecQ4, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, n_tokens, start_pos,
      window, n_heads, n_kv_heads, head_dim, rel_extent, scale, stream,
      splitk_scratch);
}

template <typename KCodec, typename VCodec>
static void AttentionDecodeQ8ByPosImpl(
    const float* q, const bkv::BlockedKvView<KCodec>& k_cache,
    const bkv::BlockedKvView<VCodec>& v_cache, const float* sinks,
    const float* rel, const float* rel_bank, float* out,
    const std::uint32_t* d_pos, std::uint32_t window, std::uint32_t n_heads,
    std::uint32_t n_kv_heads, std::uint32_t head_dim,
    std::uint32_t rel_extent, float scale, hipStream_t stream,
    float* splitk_scratch) {
  if (head_dim == 128U && splitk_scratch != nullptr &&
      n_heads == n_kv_heads * 3U && n_heads <= 32U) {
    const std::uint32_t n_splits = (window > 0U && window <= 2048U) ? 8U : 32U;
    hipLaunchKernelGGL((InklingAttnSplitKGqaQ8Kernel<3U, KCodec, VCodec>),
                       dim3(1U, n_kv_heads, n_splits), dim3(256), 0, stream,
                       q, k_cache, v_cache, sinks, rel, rel_bank,
                       splitk_scratch, 0U, d_pos, window, n_heads, n_kv_heads,
                       rel_extent, scale, n_splits);
    hipLaunchKernelGGL(InklingAttnSplitKMergeKernel, dim3(1U, n_heads),
                       dim3(32), 0, stream, splitk_scratch, out, n_heads,
                       n_splits);
    return;
  }
  hipLaunchKernelGGL((InklingAttnWave32Q8ByPosKernel<KCodec, VCodec>),
                     dim3(1, n_heads), dim3(256), 0, stream, q, k_cache,
                     v_cache, sinks, rel, rel_bank, out, d_pos, window,
                     n_heads, n_kv_heads, rel_extent, scale);
}

void AttentionDecodeQ8ByPos(const float* q, const BlockedKvQ8View& k_cache,
                            const BlockedKvQ8View& v_cache, const float* sinks,
                            const float* rel, const float* rel_bank,
                            float* out, const std::uint32_t* d_pos,
                            std::uint32_t window, std::uint32_t n_heads,
                            std::uint32_t n_kv_heads, std::uint32_t head_dim,
                            std::uint32_t rel_extent, float scale,
                            hipStream_t stream, float* splitk_scratch) {
  AttentionDecodeQ8ByPosImpl<bkv::KvCodecQ8, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, d_pos, window, n_heads,
      n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

void AttentionDecodeQ8ByPos(const float* q, const BlockedKvQ8View& k_cache,
                            const BlockedKvQ4View& v_cache, const float* sinks,
                            const float* rel, const float* rel_bank,
                            float* out, const std::uint32_t* d_pos,
                            std::uint32_t window, std::uint32_t n_heads,
                            std::uint32_t n_kv_heads, std::uint32_t head_dim,
                            std::uint32_t rel_extent, float scale,
                            hipStream_t stream, float* splitk_scratch) {
  AttentionDecodeQ8ByPosImpl<bkv::KvCodecQ8, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, d_pos, window, n_heads,
      n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

void AttentionDecodeQ8ByPos(const float* q, const BlockedKvQ4View& k_cache,
                            const BlockedKvQ8View& v_cache, const float* sinks,
                            const float* rel, const float* rel_bank,
                            float* out, const std::uint32_t* d_pos,
                            std::uint32_t window, std::uint32_t n_heads,
                            std::uint32_t n_kv_heads, std::uint32_t head_dim,
                            std::uint32_t rel_extent, float scale,
                            hipStream_t stream, float* splitk_scratch) {
  AttentionDecodeQ8ByPosImpl<bkv::KvCodecQ4, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, d_pos, window, n_heads,
      n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

void AttentionDecodeQ8ByPos(const float* q, const BlockedKvQ4View& k_cache,
                            const BlockedKvQ4View& v_cache, const float* sinks,
                            const float* rel, const float* rel_bank,
                            float* out, const std::uint32_t* d_pos,
                            std::uint32_t window, std::uint32_t n_heads,
                            std::uint32_t n_kv_heads, std::uint32_t head_dim,
                            std::uint32_t rel_extent, float scale,
                            hipStream_t stream, float* splitk_scratch) {
  AttentionDecodeQ8ByPosImpl<bkv::KvCodecQ4, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, d_pos, window, n_heads,
      n_kv_heads, head_dim, rel_extent, scale, stream, splitk_scratch);
}

template <typename KCodec, typename VCodec>
static void AttentionWave32Q8Impl(
    const float* q, const bkv::BlockedKvView<KCodec>& k_cache,
    const bkv::BlockedKvView<VCodec>& v_cache, const float* sinks,
    const float* rel, const float* rel_bank, float* out,
    std::uint32_t start_pos, std::uint32_t window, std::uint32_t n_tokens,
    std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
    std::uint32_t rel_extent, float scale, hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL((InklingAttnWave32Q8Kernel<KCodec, VCodec>),
                     dim3(n_tokens, n_q_heads), dim3(256), 0, stream, q,
                     k_cache, v_cache, sinks, rel, rel_bank, out, start_pos,
                     0, window, n_q_heads, n_kv_heads, rel_extent, scale);
}

void AttentionWave32Q8(const float* q, const BlockedKvQ8View& k_cache,
                       const BlockedKvQ8View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_tokens, std::uint32_t n_q_heads,
                       std::uint32_t n_kv_heads, std::uint32_t rel_extent,
                       float scale, hipStream_t stream) {
  AttentionWave32Q8Impl<bkv::KvCodecQ8, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_tokens, n_q_heads, n_kv_heads, rel_extent, scale, stream);
}

void AttentionWave32Q8(const float* q, const BlockedKvQ8View& k_cache,
                       const BlockedKvQ4View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_tokens, std::uint32_t n_q_heads,
                       std::uint32_t n_kv_heads, std::uint32_t rel_extent,
                       float scale, hipStream_t stream) {
  AttentionWave32Q8Impl<bkv::KvCodecQ8, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_tokens, n_q_heads, n_kv_heads, rel_extent, scale, stream);
}

void AttentionWave32Q8(const float* q, const BlockedKvQ4View& k_cache,
                       const BlockedKvQ8View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_tokens, std::uint32_t n_q_heads,
                       std::uint32_t n_kv_heads, std::uint32_t rel_extent,
                       float scale, hipStream_t stream) {
  AttentionWave32Q8Impl<bkv::KvCodecQ4, bkv::KvCodecQ8>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_tokens, n_q_heads, n_kv_heads, rel_extent, scale, stream);
}

void AttentionWave32Q8(const float* q, const BlockedKvQ4View& k_cache,
                       const BlockedKvQ4View& v_cache, const float* sinks,
                       const float* rel, const float* rel_bank, float* out,
                       std::uint32_t start_pos, std::uint32_t window,
                       std::uint32_t n_tokens, std::uint32_t n_q_heads,
                       std::uint32_t n_kv_heads, std::uint32_t rel_extent,
                       float scale, hipStream_t stream) {
  AttentionWave32Q8Impl<bkv::KvCodecQ4, bkv::KvCodecQ4>(
      q, k_cache, v_cache, sinks, rel, rel_bank, out, start_pos, window,
      n_tokens, n_q_heads, n_kv_heads, rel_extent, scale, stream);
}

template <typename Codec>
static void CopyKvSlotQ8ByPosImpl(const bkv::BlockedKvView<Codec>& cache,
                                  const bkv::BlockedKvView<Codec>& backup,
                                  const std::uint32_t* d_pos, bool to_backup,
                                  hipStream_t stream, std::uint32_t wrap) {
  hipLaunchKernelGGL(CopyKvSlotQ8ByPosKernel,
                     dim3((cache.row_stride + 255U) / 256U), dim3(256), 0,
                     stream, cache.data, backup.data, d_pos,
                     cache.row_stride, to_backup, wrap);
}

void CopyKvSlotQ8ByPos(const BlockedKvQ8View& cache,
                       const BlockedKvQ8View& backup,
                       const std::uint32_t* d_pos,
                       bool to_backup, hipStream_t stream,
                       std::uint32_t wrap) {
  CopyKvSlotQ8ByPosImpl<bkv::KvCodecQ8>(cache, backup, d_pos, to_backup,
                                        stream, wrap);
}

void CopyKvSlotQ8ByPos(const BlockedKvQ4View& cache,
                       const BlockedKvQ4View& backup,
                       const std::uint32_t* d_pos,
                       bool to_backup, hipStream_t stream,
                       std::uint32_t wrap) {
  CopyKvSlotQ8ByPosImpl<bkv::KvCodecQ4>(cache, backup, d_pos, to_backup,
                                        stream, wrap);
}

}  // namespace mbufo::models::inkling::kernels
