#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/inkling/dspark.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/models/inkling/kernels/kernels.hpp"
#include "src/models/inkling/stream_wait.hpp"

namespace mbufo::models::inkling {
namespace {

inline bool CheckHip(hipError_t err, std::string* msg, const char* what) {
  if (err == hipSuccess)
    return true;
  if (msg != nullptr) {
    *msg =
        std::string("inkling-dspark: ") + what + ": " + hipGetErrorString(err);
  }
  return false;
}

__global__ void Mix4CtxKernel(const float* __restrict__ h0,
                              const float* __restrict__ h1,
                              const float* __restrict__ h2,
                              const float* __restrict__ h3,
                              const float* __restrict__ mix,
                              float* __restrict__ out, std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    out[i] = mix[0] * h0[i] + mix[1] * h1[i] + mix[2] * h2[i] + mix[3] * h3[i];
  }
}

// Eagle3 fused step input: dst[i] = normed_embd[i] + step_bias[i] + rec[i].
__global__ void EagleStepAddKernel(const float* __restrict__ normed_embd,
                                   const float* __restrict__ step_bias,
                                   const float* __restrict__ rec,
                                   float* __restrict__ dst, std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    dst[i] = normed_embd[i] + step_bias[i] + rec[i];
  }
}

// Eagle3 fused 4-tap RMSNorm + per-channel mix + ctx_norm in one pass.
// Replaces 4x RmsNormNoGamma (which silently skipped hidden != 128) +
// 4x EagleMixAccKernel + RmsNormGamma, avoiding intermediate global traffic.
__global__ void EagleFuseMixNormKernel(
    const float* __restrict__ h0, const float* __restrict__ h1,
    const float* __restrict__ h2, const float* __restrict__ h3,
    const float* __restrict__ ctx_mix, const float* __restrict__ ctx_norm,
    float* __restrict__ out, std::uint32_t H, float eps) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;  // 0..255
  const std::uint32_t lane = tid & 31U;
  const std::uint32_t warp = tid >> 5;
  const std::uint32_t nq = H >> 2;
  const std::size_t row_off = static_cast<std::size_t>(tok) * H;
  const float4* t0 = reinterpret_cast<const float4*>(h0 + row_off);
  const float4* t1 = reinterpret_cast<const float4*>(h1 + row_off);
  const float4* t2 = reinterpret_cast<const float4*>(h2 + row_off);
  const float4* t3 = reinterpret_cast<const float4*>(h3 + row_off);
  const float4* m0 = reinterpret_cast<const float4*>(ctx_mix);
  const float4* m1 = reinterpret_cast<const float4*>(ctx_mix + H);
  const float4* m2 = reinterpret_cast<const float4*>(ctx_mix + 2U * H);
  const float4* m3 = reinterpret_cast<const float4*>(ctx_mix + 3U * H);
  const float4* gn = reinterpret_cast<const float4*>(ctx_norm);
  float4* dst = reinterpret_cast<float4*>(out + row_off);

  float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
  for (std::uint32_t i = tid; i < nq; i += 256U) {
    const float4 v0 = t0[i], v1 = t1[i], v2 = t2[i], v3 = t3[i];
    s0 += v0.x * v0.x + v0.y * v0.y + v0.z * v0.z + v0.w * v0.w;
    s1 += v1.x * v1.x + v1.y * v1.y + v1.z * v1.z + v1.w * v1.w;
    s2 += v2.x * v2.x + v2.y * v2.y + v2.z * v2.z + v2.w * v2.w;
    s3 += v3.x * v3.x + v3.y * v3.y + v3.z * v3.z + v3.w * v3.w;
  }
  for (int off = 16; off > 0; off >>= 1) {
    s0 += __shfl_xor(s0, off);
    s1 += __shfl_xor(s1, off);
    s2 += __shfl_xor(s2, off);
    s3 += __shfl_xor(s3, off);
  }
  __shared__ float sm[4][8];
  if (lane == 0U) {
    sm[0][warp] = s0;
    sm[1][warp] = s1;
    sm[2][warp] = s2;
    sm[3][warp] = s3;
  }
  __syncthreads();
  __shared__ float inv_tap[4];
  if (tid < 4U) {
    float tot = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) tot += sm[tid][w];
    inv_tap[tid] = rsqrtf(tot / static_cast<float>(H) + eps);
  }
  __syncthreads();
  const float r0 = inv_tap[0], r1 = inv_tap[1], r2 = inv_tap[2], r3 = inv_tap[3];

  constexpr std::uint32_t kMaxQuads = 4U;  // H <= 4096 (Neutrino-2 H=2304 -> 3)
  float4 acc[kMaxQuads];
  float smix = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < kMaxQuads; ++j) {
    const std::uint32_t i = tid + j * 256U;
    if (i < nq) {
      const float4 v0 = t0[i], v1 = t1[i], v2 = t2[i], v3 = t3[i];
      const float4 c0 = m0[i], c1 = m1[i], c2 = m2[i], c3 = m3[i];
      float4 a;
      a.x = v0.x * r0 * c0.x + v1.x * r1 * c1.x + v2.x * r2 * c2.x + v3.x * r3 * c3.x;
      a.y = v0.y * r0 * c0.y + v1.y * r1 * c1.y + v2.y * r2 * c2.y + v3.y * r3 * c3.y;
      a.z = v0.z * r0 * c0.z + v1.z * r1 * c1.z + v2.z * r2 * c2.z + v3.z * r3 * c3.z;
      a.w = v0.w * r0 * c0.w + v1.w * r1 * c1.w + v2.w * r2 * c2.w + v3.w * r3 * c3.w;
      acc[j] = a;
      smix += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
    }
  }
  for (int off = 16; off > 0; off >>= 1) smix += __shfl_xor(smix, off);
  if (lane == 0U) sm[0][warp] = smix;
  __syncthreads();
  float tot_mix = 0.0F;
#pragma unroll
  for (int w = 0; w < 8; ++w) tot_mix += sm[0][w];
  const float inv_mix = rsqrtf(tot_mix / static_cast<float>(H) + eps);
#pragma unroll
  for (std::uint32_t j = 0; j < kMaxQuads; ++j) {
    const std::uint32_t i = tid + j * 256U;
    if (i < nq) {
      const float4 g = gn[i];
      const float4 a = acc[j];
      dst[i] = make_float4(a.x * inv_mix * g.x, a.y * inv_mix * g.y,
                           a.z * inv_mix * g.z, a.w * inv_mix * g.w);
    }
  }
}

__global__ void HeadRmsNormRopeF16StoreKernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, const float* __restrict__ q_norm,
    const float* __restrict__ k_norm, __half* __restrict__ k_cache,
    __half* __restrict__ v_cache, float* __restrict__ q_out,
    std::uint32_t start_pos, std::uint32_t q_heads, std::uint32_t kv_heads,
    std::uint32_t head_dim, float eps, float rope_theta) {
  // grid = (n_tokens, q_heads + kv_heads), block = 64 (pairs of half_dim=64)
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t blk_h = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;  // 0..63
  const std::uint32_t pos = start_pos + tok;
  const std::uint32_t i0 = tid;
  const std::uint32_t i1 = tid + (head_dim >> 1);

  if (blk_h < q_heads) {
    const std::uint32_t h = blk_h;
    const float* src =
        q + (static_cast<std::size_t>(tok) * q_heads + h) * head_dim;
    float* dst =
        q_out + (static_cast<std::size_t>(tok) * q_heads + h) * head_dim;
    const float x0 = src[i0];
    const float x1 = src[i1];
    float ss = x0 * x0 + x1 * x1;
    for (int off = 16; off > 0; off /= 2)
      ss += __shfl_xor(ss, off);
    __shared__ float sm[2];
    if ((tid & 31U) == 0U)
      sm[tid >> 5] = ss;
    __syncthreads();
    const float inv =
        rsqrtf((sm[0] + sm[1]) / static_cast<float>(head_dim) + eps);
    const float y0 = x0 * inv * q_norm[i0];
    const float y1 = x1 * inv * q_norm[i1];
    const float freq = powf(rope_theta, -2.0F * static_cast<float>(tid) /
                                            static_cast<float>(head_dim));
    const float ang = static_cast<float>(pos) * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    dst[i0] = y0 * c - y1 * s;
    dst[i1] = y0 * s + y1 * c;
  } else {
    const std::uint32_t h = blk_h - q_heads;
    const float* ksrc =
        k + (static_cast<std::size_t>(tok) * kv_heads + h) * head_dim;
    const float* vsrc =
        v + (static_cast<std::size_t>(tok) * kv_heads + h) * head_dim;
    const std::size_t kv_off =
        (static_cast<std::size_t>(tok) * kv_heads + h) * head_dim;
    const float x0 = ksrc[i0];
    const float x1 = ksrc[i1];
    float ss = x0 * x0 + x1 * x1;
    for (int off = 16; off > 0; off /= 2)
      ss += __shfl_xor(ss, off);
    __shared__ float sm[2];
    if ((tid & 31U) == 0U)
      sm[tid >> 5] = ss;
    __syncthreads();
    const float inv =
        rsqrtf((sm[0] + sm[1]) / static_cast<float>(head_dim) + eps);
    const float y0 = x0 * inv * k_norm[i0];
    const float y1 = x1 * inv * k_norm[i1];
    const float freq = powf(rope_theta, -2.0F * static_cast<float>(tid) /
                                            static_cast<float>(head_dim));
    const float ang = static_cast<float>(pos) * freq;
    float s, c;
    __sincosf(ang, &s, &c);
    k_cache[kv_off + i0] = __float2half(y0 * c - y1 * s);
    k_cache[kv_off + i1] = __float2half(y0 * s + y1 * c);
    v_cache[kv_off + i0] = __float2half(vsrc[i0]);
    v_cache[kv_off + i1] = __float2half(vsrc[i1]);
  }
}

__global__ void StoreCtxKvF16Kernel(
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ k_norm, const float* __restrict__ v_norm,
    __half* __restrict__ k_cache, __half* __restrict__ v_cache,
    std::uint32_t start_pos, std::uint32_t ctx_rows, std::uint32_t kv_heads,
    std::uint32_t head_dim, float eps, float rope_theta) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t tid = threadIdx.x;  // 0..63
  const std::uint32_t pos = start_pos + tok;

  const float* ksrc =
      k + (static_cast<std::size_t>(tok) * kv_heads + h) * head_dim;
  const float* vsrc =
      v + (static_cast<std::size_t>(tok) * kv_heads + h) * head_dim;
  const std::size_t kv_off =
      (static_cast<std::size_t>(pos % ctx_rows) * kv_heads + h) * head_dim;

  // K norm + NeoX RoPE
  const std::uint32_t i0 = tid;
  const std::uint32_t i1 = tid + (head_dim >> 1);
  const float k0 = ksrc[i0];
  const float k1 = ksrc[i1];
  float sk = k0 * k0 + k1 * k1;
  for (int off = 16; off > 0; off /= 2)
    sk += __shfl_xor(sk, off);
  __shared__ float sm[2];
  if ((tid & 31U) == 0U)
    sm[tid >> 5] = sk;
  __syncthreads();
  const float invk =
      rsqrtf((sm[0] + sm[1]) / static_cast<float>(head_dim) + eps);
  const float ky0 = k0 * invk * k_norm[i0];
  const float ky1 = k1 * invk * k_norm[i1];
  const float freq = powf(rope_theta, -2.0F * static_cast<float>(tid) /
                                          static_cast<float>(head_dim));
  const float ang = static_cast<float>(pos) * freq;
  float s, c;
  __sincosf(ang, &s, &c);
  k_cache[kv_off + i0] = __float2half(ky0 * c - ky1 * s);
  k_cache[kv_off + i1] = __float2half(ky0 * s + ky1 * c);

  // V norm (if v_norm != nullptr)
  const float v0 = vsrc[i0];
  const float v1 = vsrc[i1];
  if (v_norm != nullptr) {
    float sv = v0 * v0 + v1 * v1;
    for (int off = 16; off > 0; off /= 2)
      sv += __shfl_xor(sv, off);
    if ((tid & 31U) == 0U)
      sm[tid >> 5] = sv;
    __syncthreads();
    const float invv =
        rsqrtf((sm[0] + sm[1]) / static_cast<float>(head_dim) + eps);
    v_cache[kv_off + i0] = __float2half(v0 * invv * v_norm[i0]);
    v_cache[kv_off + i1] = __float2half(v1 * invv * v_norm[i1]);
  } else {
    v_cache[kv_off + i0] = __float2half(v0);
    v_cache[kv_off + i1] = __float2half(v1);
  }
}

// ---- DFlash2 kernels (5 layers, block 8, heads 32/8, head_dim 128) ----
// Dynamic grouped convolution over the 8 block rows: two taps, 144 groups
// of 16 channels. coef layout: [row][side 2][tap 2][group 144].
__global__ void DflashDynConvKernel(const float* __restrict__ x,
                                    const float* __restrict__ coef,
                                    const float* __restrict__ base, int side,
                                    float* __restrict__ out,
                                    std::uint32_t n_rows,
                                    std::uint32_t hidden) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= static_cast<std::size_t>(n_rows) * hidden)
    return;
  const std::uint32_t t = static_cast<std::uint32_t>(i / hidden);
  const std::uint32_t c = static_cast<std::uint32_t>(i % hidden);
  const std::uint32_t g = c / 16U;
  const float* cf = coef + static_cast<std::size_t>(t) * 576U +
                    static_cast<std::size_t>(side) * 288U;
  const float* b = base + static_cast<std::size_t>(side) * 2U * hidden;
  float y = (b[c] + cf[g]) * x[i];
  if (t % 8U != 0U) {
    y += (b[hidden + c] + cf[144U + g]) * x[i - hidden];
  }
  out[i] = y;
}

// x += DynConv(y, side 1); h = rms_norm(x) * w. One block (768 threads,
// 3 channels each) per row.
__global__ void DflashConvAddNormKernel(const float* __restrict__ y,
                                        const float* __restrict__ coef,
                                        const float* __restrict__ base,
                                        float* __restrict__ x,
                                        const float* __restrict__ w,
                                        float* __restrict__ h, float eps,
                                        std::uint32_t hidden) {
  __shared__ float red[24];
  const std::uint32_t r = blockIdx.x;
  const float* cf = coef + static_cast<std::size_t>(r) * 576U + 288U;
  const float* b = base + 2U * hidden;
  float v[3], ss = 0.0F;
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const std::uint32_t c = threadIdx.x + 768U * static_cast<std::uint32_t>(t);
    const std::uint32_t g = c / 16U;
    const std::size_t o = static_cast<std::size_t>(r) * hidden + c;
    float yc = (b[c] + cf[g]) * y[o];
    if (r % 8U != 0U) {
      yc += (b[hidden + c] + cf[144U + g]) * y[o - hidden];
    }
    v[t] = x[o] + yc;
    x[o] = v[t];
    ss += v[t] * v[t];
  }
  for (int off = 16; off > 0; off >>= 1)
    ss += __shfl_xor(ss, off);
  if ((threadIdx.x & 31U) == 0U)
    red[threadIdx.x >> 5] = ss;
  __syncthreads();
  float tot = 0.0F;
#pragma unroll
  for (int i = 0; i < 24; ++i)
    tot += red[i];
  const float inv = rsqrtf(tot / static_cast<float>(hidden) + eps);
#pragma unroll
  for (int t = 0; t < 3; ++t) {
    const std::uint32_t c = threadIdx.x + 768U * static_cast<std::uint32_t>(t);
    const std::size_t o = static_cast<std::size_t>(r) * hidden + c;
    h[o] = v[t] * inv * w[c];
  }
}

// NeoX rope + per-head RMS norm, in place on q/k rows [8, heads, 128].
// Grid (8 rows, q_heads+kv_heads), block 64 (lane d holds dims d and d+64).
__global__ void DflashQkNormRopeKernel(
    float* __restrict__ q, float* __restrict__ k, const float* __restrict__ qn,
    const float* __restrict__ kn, const std::int32_t* __restrict__ pos,
    float theta, float eps, std::uint32_t q_heads, std::uint32_t kv_heads) {
  __shared__ float red[2];
  const std::uint32_t r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const bool isq = h < q_heads;
  float* x =
      isq ? q + (static_cast<std::size_t>(r) * q_heads + h) * 128U
          : k + (static_cast<std::size_t>(r) * kv_heads + (h - q_heads)) * 128U;
  const float* w = isq ? qn : kn;
  float x0 = x[d], x1 = x[d + 64U];
  float ss = x0 * x0 + x1 * x1;
  for (int off = 16; off > 0; off >>= 1)
    ss += __shfl_xor(ss, off);
  if ((d & 31U) == 0U)
    red[d >> 5] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / 128.0F + eps);
  x0 = x0 * inv * w[d];
  x1 = x1 * inv * w[d + 64U];
  const float freq = powf(theta, -2.0F * static_cast<float>(d) / 128.0F);
  const float ang =
      static_cast<float>(*pos + static_cast<std::int32_t>(r)) * freq;
  float sn, cs;
  __sincosf(ang, &sn, &cs);
  const float a = x0, b = x1;
  x[d] = a * cs - b * sn;
  x[d + 64U] = b * cs + a * sn;
}

// Selector: one block per session. score[c] = softcap30(val[c] +
// P[pred] . S[cand_c] . h), candidates walked in token order for sampled
// draws (target's linear draw); greedy in bench mode takes the argmax.
// seq fields are device pointers into the session scratch.
struct DflashSelectSeq {
  const float* vals;  // [7][16]
  const int* ids;     // [7][16]
  const float* hid;   // [7][256]
  const float* sf;    // [7][16][256]
  const float* pf;    // [7][16][256]
  const float* pa;    // [256]
  int* tokens;        // host-visible via d2_ids reuse? device [7]
  float* conf;        // device [7]
  int n;
  float temperature;
};
__global__ void __launch_bounds__(256)
    DflashSelectKernel(float cap, DflashSelectSeq q) {
  __shared__ float red[8][16];
  __shared__ float corr[16];
  __shared__ int pred;
  const int r = threadIdx.x, w = r / 32, l = r % 32;
  for (int j = 0; j < q.n; ++j) {
    const float* pr = j == 0 ? q.pa
                             : q.pf + ((static_cast<std::size_t>(j - 1) * 16U +
                                        static_cast<std::size_t>(pred)) *
                                       256U);
    const float a = pr[r] * q.hid[static_cast<std::size_t>(j) * 256U + r];
#pragma unroll
    for (int c = 0; c < 16; ++c) {
      float v = a * q.sf[(static_cast<std::size_t>(j) * 16U +
                          static_cast<std::size_t>(c)) *
                             256U +
                         r];
      for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor(v, off);
      if (l == 0)
        red[w][c] = v;
    }
    __syncthreads();
    if (r < 16) {
      float t = 0.0F;
      for (int x = 0; x < 8; ++x)
        t += red[x][r];
      corr[r] = t;
    }
    __syncthreads();
    if (r == 0) {
      float sc[16], mx = -1e30F;
      int best = 0;
      for (int c = 0; c < 16; ++c) {
        const float z = q.vals[static_cast<std::size_t>(j) * 16U + c] + corr[c];
        sc[c] = cap > 0.0F ? cap * tanhf(z / cap) : z;
        if (sc[c] > mx) {
          mx = sc[c];
          best = c;
        }
      }
      float zz = 0.0F;
      for (int c = 0; c < 16; ++c)
        zz += __expf(sc[c] - mx);
      q.tokens[j] = q.ids[static_cast<std::size_t>(j) * 16U + best];
      q.conf[j] = 1.0F / zz;
      pred = best;
    }
    __syncthreads();
  }
}

__global__ void DflashSelfStoreKernel(const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      __half* __restrict__ k_self,
                                      __half* __restrict__ v_self,
                                      std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    k_self[i] = __float2half(k[i]);
    v_self[i] = __float2half(v[i]);
  }
}

__global__ void DsparkBlockAttnKernel(
    const float* __restrict__ q, const __half* __restrict__ k_ctx,
    const __half* __restrict__ v_ctx, const __half* __restrict__ k_self,
    const __half* __restrict__ v_self, float* __restrict__ out,
    std::uint32_t anchor_pos, std::uint32_t n_block, std::uint32_t window,
    std::uint32_t ctx_rows, std::uint32_t q_heads, std::uint32_t kv_heads,
    float scale) {
  // Non-causal attention over [ctx(lo..anchor_pos-1), self(0..n_block-1)].
  // Context position p is stored in row p % ctx_rows.
  // grid = (n_block, q_heads), block = 32 (4 elems per lane, head_dim=128)
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t kvh = qh / (q_heads / kv_heads);
  const float4 q4 = *reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(tok) * q_heads + qh) * 128U + lane * 4U);
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * 128U;
  const std::size_t kv_off_h = static_cast<std::size_t>(kvh) * 128U + lane * 4U;

  const std::uint32_t ctx_end = anchor_pos;
  const std::uint32_t ctx_lo = (window > 0 && anchor_pos + tok + 1U > window)
                                   ? (anchor_pos + tok + 1U - window)
                                   : 0U;

  float m = -1e30F;
  float l = 0.0F;
  float4 acc = make_float4(0.0F, 0.0F, 0.0F, 0.0F);

  auto attend = [&](const __half* kc, const __half* vc, std::uint32_t p) {
    const std::size_t off = static_cast<std::size_t>(p) * kv_stride + kv_off_h;
    const uint2 kr = *reinterpret_cast<const uint2*>(kc + off);
    const __half2* kh = reinterpret_cast<const __half2*>(&kr);
    const float2 k0 = __half22float2(kh[0]);
    const float2 k1 = __half22float2(kh[1]);
    float dot = q4.x * k0.x + q4.y * k0.y + q4.z * k1.x + q4.w * k1.y;
    for (int o = 16; o > 0; o /= 2)
      dot += __shfl_xor(dot, o);
    const float sc = dot * scale;
    const float m_new = fmaxf(m, sc);
    const float alpha = __expf(m - m_new);
    const float w = __expf(sc - m_new);
    const uint2 vr = *reinterpret_cast<const uint2*>(vc + off);
    const __half2* vh = reinterpret_cast<const __half2*>(&vr);
    const float2 v0 = __half22float2(vh[0]);
    const float2 v1 = __half22float2(vh[1]);
    acc.x = acc.x * alpha + w * v0.x;
    acc.y = acc.y * alpha + w * v0.y;
    acc.z = acc.z * alpha + w * v1.x;
    acc.w = acc.w * alpha + w * v1.y;
    l = l * alpha + w;
    m = m_new;
  };

  std::uint32_t row = ctx_lo % ctx_rows;
  for (std::uint32_t p = ctx_lo; p < ctx_end; ++p) {
    attend(k_ctx, v_ctx, row);
    if (++row == ctx_rows)
      row = 0U;
  }
  for (std::uint32_t p = 0; p < n_block; ++p)
    attend(k_self, v_self, p);

  const float inv = (l > 0.0F) ? (1.0F / l) : 0.0F;
  *reinterpret_cast<float4*>(
      out + (static_cast<std::size_t>(tok) * q_heads + qh) * 128U + lane * 4U) =
      make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
}

__global__ void SwiGluMulKernel(const float* __restrict__ gate,
                                const float* __restrict__ up,
                                float* __restrict__ out, std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    const float g = gate[i];
    out[i] = (g / (1.0F + __expf(-g))) * up[i];
  }
}

__global__ void AddResidualKernel(float* __restrict__ x,
                                  const float* __restrict__ y,
                                  std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total)
    x[i] += y[i];
}

__global__ void CopyMaskEmbdKernel(const float* __restrict__ mask_embd,
                                   float* __restrict__ dst,
                                   std::uint32_t n_draft, std::uint32_t h) {
  const std::uint32_t r = blockIdx.x;  // 0..n_draft-1 -> row r+1 of dst
  const std::uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < n_draft && c < h) {
    dst[static_cast<std::size_t>(r + 1U) * h + c] =
        mask_embd[static_cast<std::size_t>(r) * h + c];
  }
}

__device__ __forceinline__ float Bf16ToF32(std::uint16_t u) {
  return __uint_as_float(static_cast<std::uint32_t>(u) << 16);
}

__global__ void MarkovBuildZKernel(const float* __restrict__ state,
                                   const std::uint16_t* __restrict__ w1,
                                   const std::int32_t* __restrict__ d_prev_tok,
                                   const float* __restrict__ h_k,
                                   const float* __restrict__ mk_ctx,
                                   float* __restrict__ z, std::uint32_t rank,
                                   std::uint32_t hidden, std::uint32_t vocab) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t total = 2U * rank + 2U * hidden;
  if (i >= total)
    return;
  if (i < rank) {
    z[i] = state[i];
  } else if (i < 2U * rank) {
    const std::int32_t raw = *d_prev_tok;
    const std::uint32_t tok =
        (raw >= 0 && static_cast<std::uint32_t>(raw) < vocab)
            ? static_cast<std::uint32_t>(raw)
            : 0U;
    z[i] =
        (raw >= 0 && static_cast<std::uint32_t>(raw) < vocab)
            ? Bf16ToF32(w1[static_cast<std::size_t>(tok) * rank + (i - rank)])
            : 0.0F;
  } else if (i < 2U * rank + hidden) {
    z[i] = h_k[i - 2U * rank];
  } else {
    z[i] = mk_ctx[i - 2U * rank - hidden];
  }
}

__global__ void JointProjBf16Kernel(const std::uint16_t* __restrict__ w,
                                    const float* __restrict__ bias,
                                    const float* __restrict__ z,
                                    float* __restrict__ out, std::uint32_t rows,
                                    std::uint32_t cols) {
  // grid = rows, block = 128 (4 wave32s)
  const std::uint32_t r = blockIdx.x;
  if (r >= rows)
    return;
  const std::uint32_t tid = threadIdx.x;
  const std::uint16_t* wrow = w + static_cast<std::size_t>(r) * cols;
  float sum = 0.0F;
  for (std::uint32_t c = tid; c < cols; c += 128U) {
    sum += Bf16ToF32(wrow[c]) * z[c];
  }
  for (int off = 16; off > 0; off /= 2)
    sum += __shfl_xor(sum, off);
  __shared__ float sm[4];
  if ((tid & 31U) == 0U)
    sm[tid >> 5] = sum;
  __syncthreads();
  if (tid == 0U) {
    out[r] = sm[0] + sm[1] + sm[2] + sm[3] + bias[r];
  }
}

__global__ void GruStepKernel(const float* __restrict__ proj,
                              float* __restrict__ state,
                              float* __restrict__ out, std::uint32_t rank) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rank)
    return;
  const float g = 1.0F / (1.0F + __expf(-proj[i]));
  const float c = tanhf(proj[rank + i]);
  state[i] = g * state[i] + (1.0F - g) * c;
  out[i] = tanhf(proj[2U * rank + i]);
}

__global__ void MarkovW2AddKernel(const std::uint16_t* __restrict__ w2,
                                  const float* __restrict__ bias,
                                  const float* __restrict__ out_vec,
                                  float* __restrict__ logits,
                                  std::uint32_t vocab, std::uint32_t rank) {
  // 8 threads per vocab row -> 32 rows per 256-thread block
  __shared__ float s_out[256];
  const std::uint32_t tid = threadIdx.x;
  if (tid < rank)
    s_out[tid] = out_vec[tid];
  __syncthreads();

  const std::uint32_t row_in_blk = tid >> 3;
  const std::uint32_t lane8 = tid & 7U;
  const std::uint32_t v = blockIdx.x * 32U + row_in_blk;
  if (v >= vocab)
    return;

  const std::uint16_t* wrow = w2 + static_cast<std::size_t>(v) * rank;
  const std::uint32_t k0 = lane8 * 32U;
  float sum = 0.0F;
#pragma unroll
  for (std::uint32_t j = 0; j < 32U; j += 4U) {
    const uint2 raw = *reinterpret_cast<const uint2*>(wrow + k0 + j);
    const std::uint16_t* u = reinterpret_cast<const std::uint16_t*>(&raw);
    sum += Bf16ToF32(u[0]) * s_out[k0 + j] +
           Bf16ToF32(u[1]) * s_out[k0 + j + 1U] +
           Bf16ToF32(u[2]) * s_out[k0 + j + 2U] +
           Bf16ToF32(u[3]) * s_out[k0 + j + 3U];
  }
  for (int off = 4; off > 0; off /= 2)
    sum += __shfl_xor(sum, off);
  if (lane8 == 0U) {
    logits[v] += sum + bias[v];
  }
}

}  // namespace

struct DsparkModel::Impl {
  struct Layer {
    const float* ctx_mix{nullptr};
    const float* ctx_norm{nullptr};
    const float* attn_norm{nullptr};
    const float* ffn_norm{nullptr};
    const float* attn_q_norm{nullptr};
    const float* attn_k_norm{nullptr};
    const float* attn_k_ctx_norm{nullptr};
    const float* attn_v_ctx_norm{nullptr};
    struct Mat {
      const void* ptr{nullptr};
      core::GgmlType type{core::GgmlType::kQ8_0};
    };
    Mat attn_q{};
    Mat attn_k{};
    Mat attn_v{};
    Mat attn_k_ctx{};
    Mat attn_v_ctx{};
    Mat attn_output{};
    // DFlash2 only: dynamic-conv bases/projections (unused by DSpark).
    const float* attn_conv_base{nullptr};
    const float* ffn_conv_base{nullptr};
    Mat attn_conv_proj{};
    Mat ffn_conv_proj{};
    Mat ffn_gate{};
    Mat ffn_up{};
    Mat ffn_down{};
    bool sliding{true};
  };

  std::unique_ptr<core::GgufReader> reader;
  std::vector<void*> device_allocs;

  std::uint32_t hidden{2304};
  std::uint32_t ff{9216};
  std::uint32_t q_heads{24};
  std::uint32_t kv_heads{8};
  std::uint32_t head_dim{128};
  std::uint32_t window{1025};
  float rope_theta{1000000.0F};
  float rms_eps{1e-6F};
  float softcap{30.0F};

  const float* mask_embd{nullptr};
  const float* token_embd_norm{nullptr};
  const float* output_norm{nullptr};
  bool has_markov{false};
  std::uint32_t markov_rank{256};
  std::uint32_t markov_vocab{0};
  const float* markov_ctx_mix{nullptr};
  const float* markov_ctx_norm{nullptr};
  const std::uint16_t* joint_proj_w{nullptr};
  const float* joint_proj_b{nullptr};
  const std::uint16_t* markov_w1{nullptr};
  const std::uint16_t* markov_w2{nullptr};
  const float* markov_w2_b{nullptr};
  // Eagle3 only (kind == kEagle3, Neutrino-2 draft): recurrent state norm,
  // restricted-vocab embedding/output tables, and the d2t token map.
  // ctx_mix tensors are per-channel [hidden, 4] (vs DSpark scalars) and
  // live in the shared Layer slots above when kind == kEagle3.
  const float* eagle_rec_norm{nullptr};
  const float* eagle_step_bias{nullptr};
  Layer::Mat eagle_draft_embd{};
  Layer::Mat eagle_output{};
  const std::int32_t* eagle_d2t{nullptr};
  std::vector<std::int32_t> eagle_d2t_host;
  std::uint32_t eagle_vocab_draft{0};
  std::array<Layer, kNumLayers> layers;
  // DFlash2 only (kind == kDflash2): 5 layers, fc mix of the concatenated
  // features, and the candidate selector's codebooks.
  std::array<Layer, 5> d2_layers{};
  Layer::Mat fc{};
  const float* enc_norm{nullptr};
  Layer::Mat sel_hidden{};
  Layer::Mat sel_pred{};
  Layer::Mat sel_succ{};
  std::uint32_t sel_vocab_rows{0};
  std::int32_t mask_id{200056};

  ~Impl() {
    for (void* p : device_allocs) {
      if (p != nullptr)
        (void)hipFree(p);
    }
  }
};

DsparkModel::~DsparkModel() = default;

std::unique_ptr<DsparkModel> DsparkModel::Load(const std::string& dspark_path,
                                               std::uint32_t hidden_size,
                                               std::uint32_t vocab_size,
                                               std::string* error_msg) {
  (void)vocab_size;
  auto reader = core::GgufReader::OpenFile(dspark_path, error_msg);
  if (!reader)
    return nullptr;
  if (reader->GetMetadataString("general.architecture") != "dflash") {
    if (error_msg != nullptr)
      *error_msg = "dspark: expected dflash gguf";
    return nullptr;
  }
  const std::uint32_t h =
      reader->GetMetadataUint32("dflash.embedding_length").value_or(0);
  if (h != hidden_size) {
    if (error_msg != nullptr)
      *error_msg = "dspark: hidden_size mismatch";
    return nullptr;
  }

  auto m = std::unique_ptr<DsparkModel>(new DsparkModel());
  m->impl_ = std::make_unique<Impl>();
  auto& im = *m->impl_;
  im.reader = std::move(reader);
  im.hidden = h;
  im.ff =
      im.reader->GetMetadataUint32("dflash.feed_forward_length").value_or(9216);
  im.q_heads =
      im.reader->GetMetadataUint32("dflash.attention.head_count").value_or(24);
  im.kv_heads = im.reader->GetMetadataUint32("dflash.attention.head_count_kv")
                    .value_or(8);
  im.head_dim =
      im.reader->GetMetadataUint32("dflash.attention.key_length").value_or(128);
  im.window = im.reader->GetMetadataUint32("dflash.attention.sliding_window")
                  .value_or(1025);
  im.rope_theta = im.reader->GetMetadataFloat32("dflash.rope.freq_base")
                      .value_or(1000000.0F);
  im.rms_eps =
      im.reader->GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
          .value_or(1e-6F);
  im.softcap = im.reader->GetMetadataFloat32("dflash.final_logit_softcapping")
                   .value_or(30.0F);

  auto alloc_upload = [&](const std::string& name, const void* host_ptr,
                          std::size_t bytes, const void** out_ptr) -> bool {
    void* dev = nullptr;
    if (!CheckHip(hipMalloc(&dev, bytes), error_msg, name.c_str()) ||
        !CheckHip(hipMemcpy(dev, host_ptr, bytes, hipMemcpyHostToDevice),
                  error_msg, name.c_str())) {
      if (dev != nullptr)
        (void)hipFree(dev);
      return false;
    }
    im.device_allocs.push_back(dev);
    m->resident_bytes_ += bytes;
    *out_ptr = dev;
    return true;
  };
  auto up_f32 = [&](const std::string& n, const float** p) -> bool {
    const auto* t = im.reader->FindTensor(n);
    if (t == nullptr) {
      if (error_msg != nullptr)
        *error_msg = "dspark: missing tensor " + n;
      return false;
    }
    const std::size_t cnt = t->ElementCount();
    if (t->type == core::GgmlType::kF32) {
      return alloc_upload(n, t->data, cnt * sizeof(float),
                          reinterpret_cast<const void**>(p));
    }
    if (t->type == core::GgmlType::kBF16) {
      std::vector<float> tmp(cnt);
      const auto* src = static_cast<const std::uint16_t*>(t->data);
      for (std::size_t i = 0; i < cnt; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        std::memcpy(&tmp[i], &bits, sizeof(float));
      }
      return alloc_upload(n, tmp.data(), cnt * sizeof(float),
                          reinterpret_cast<const void**>(p));
    }
    if (error_msg != nullptr)
      *error_msg = "dspark: bad f32/bf16 tensor " + n;
    return false;
  };
  auto up_mat = [&](const std::string& n, Impl::Layer::Mat* out) -> bool {
    const auto* t = im.reader->FindTensor(n);
    if (t == nullptr) {
      if (error_msg != nullptr)
        *error_msg = "dspark: missing tensor " + n;
      return false;
    }
    if (t->type == core::GgmlType::kQ8_0) {
      out->type = core::GgmlType::kQ8_0;
      return alloc_upload(n, t->data, (t->ElementCount() / 32ULL) * 34ULL,
                          &out->ptr);
    }
    if (t->type == core::GgmlType::kF16) {
      out->type = core::GgmlType::kF16;
      return alloc_upload(n, t->data, t->ElementCount() * sizeof(__half),
                          &out->ptr);
    }
    if (t->type == core::GgmlType::kBF16) {
      const std::size_t cnt = t->ElementCount();
      std::vector<std::uint16_t> tmp(cnt);
      const auto* src = static_cast<const std::uint16_t*>(t->data);
      for (std::size_t i = 0; i < cnt; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        float fv = 0.0F;
        std::memcpy(&fv, &bits, sizeof(float));
        const __half hv = __float2half(fv);
        std::memcpy(&tmp[i], &hv, sizeof(std::uint16_t));
      }
      out->type = core::GgmlType::kF16;
      return alloc_upload(n, tmp.data(), cnt * sizeof(std::uint16_t),
                          &out->ptr);
    }
    if (t->type == core::GgmlType::kQ4_K || t->type == core::GgmlType::kQ6_K ||
        t->type == core::GgmlType::kQ4_0 || t->type == core::GgmlType::kQ5_K ||
        t->type == core::GgmlType::kQ8_K) {
      // K-quant blocks are 256/32-element; upload raw bytes, RowBytes-sized.
      out->type = t->type;
      return alloc_upload(n, t->data, t->size_bytes, &out->ptr);
    }
    if (error_msg != nullptr)
      *error_msg = "dspark: bad mat tensor " + n;
    return false;
  };
  auto up_bf16 = [&](const std::string& n, const std::uint16_t** p) -> bool {
    const auto* t = im.reader->FindTensor(n);
    if (t == nullptr) {
      if (error_msg != nullptr)
        *error_msg = "dspark: missing tensor " + n;
      return false;
    }
    const std::size_t cnt = t->ElementCount();
    if (t->type == core::GgmlType::kBF16) {
      return alloc_upload(n, t->data, cnt * sizeof(std::uint16_t),
                          reinterpret_cast<const void**>(p));
    }
    if (t->type == core::GgmlType::kF32) {
      std::vector<std::uint16_t> tmp(cnt);
      const auto* src = static_cast<const float*>(t->data);
      for (std::size_t i = 0; i < cnt; ++i) {
        std::uint32_t bits = 0;
        std::memcpy(&bits, &src[i], sizeof(float));
        tmp[i] = static_cast<std::uint16_t>(bits >> 16);
      }
      return alloc_upload(n, tmp.data(), cnt * sizeof(std::uint16_t),
                          reinterpret_cast<const void**>(p));
    }
    if (error_msg != nullptr)
      *error_msg = "dspark: bad bf16 tensor " + n;
    return false;
  };

  const bool dflash2 = [&] {
    const auto nblk =
        im.reader->GetMetadataUint32("dflash.block_count").value_or(0);
    return nblk == 5U && im.reader->FindTensor("fc.weight") != nullptr &&
           im.reader->FindTensor("selector_hidden.weight") != nullptr;
  }();
  if (dflash2) {
    m->kind_ = DsparkModel::Kind::kDflash2;
    if (im.reader->GetMetadataUint32("dflash.embedding_length").value_or(0) !=
            2304U ||
        im.reader->GetMetadataUint32("dflash.feed_forward_length")
                .value_or(0) != 6912U ||
        im.reader->GetMetadataUint32("dflash.attention.head_count")
                .value_or(0) != 32U ||
        im.reader->GetMetadataUint32("dflash.attention.head_count_kv")
                .value_or(0) != 8U ||
        im.reader->GetMetadataUint32("dflash.block_size").value_or(0) != 8U ||
        im.reader->GetMetadataUint32("dflash.conv_kernel_size").value_or(0) !=
            2U ||
        im.reader->GetMetadataUint32("dflash.conv_group_size").value_or(0) !=
            16U ||
        im.reader->GetMetadataUint32("dflash.selector_rank").value_or(0) !=
            256U ||
        im.reader->GetMetadataUint32("dflash.selector_top_k").value_or(0) !=
            16U ||
        im.reader->GetMetadataUint32("dflash.attention.sliding_window")
                .value_or(0) != 2048U ||
        im.reader->GetMetadataString("dflash.selector_softcap_mode") !=
            "after_correction") {
      if (error_msg != nullptr) {
        *error_msg = "dspark: unsupported DFlash2 hyperparameters";
      }
      return nullptr;
    }
    im.mask_id = static_cast<std::int32_t>(
        im.reader->GetMetadataUint32("tokenizer.ggml.mask_token_id")
            .value_or(200056U));
    if (!up_mat("fc.weight", &im.fc) ||
        !up_f32("enc.output_norm.weight", &im.enc_norm) ||
        !up_f32("output_norm.weight", &im.output_norm) ||
        !up_mat("selector_hidden.weight", &im.sel_hidden) ||
        !up_mat("selector_predecessor.weight", &im.sel_pred) ||
        !up_mat("selector_successor.weight", &im.sel_succ)) {
      return nullptr;
    }
    const auto* pred = im.reader->FindTensor("selector_predecessor.weight");
    im.sel_vocab_rows =
        pred != nullptr
            ? static_cast<std::uint32_t>(pred->ElementCount() / 256U)
            : 0U;
    for (std::uint32_t i = 0; i < 5U; ++i) {
      const std::string pfx = "blk." + std::to_string(i) + ".";
      auto& l = im.d2_layers[i];
      if (!up_f32(pfx + "attn_norm.weight", &l.attn_norm) ||
          !up_f32(pfx + "ffn_norm.weight", &l.ffn_norm) ||
          !up_f32(pfx + "attn_q_norm.weight", &l.attn_q_norm) ||
          !up_f32(pfx + "attn_k_norm.weight", &l.attn_k_norm) ||
          !up_mat(pfx + "attn_q.weight", &l.attn_q) ||
          !up_mat(pfx + "attn_k.weight", &l.attn_k) ||
          !up_mat(pfx + "attn_v.weight", &l.attn_v) ||
          !up_mat(pfx + "attn_output.weight", &l.attn_output) ||
          !up_mat(pfx + "ffn_gate.weight", &l.ffn_gate) ||
          !up_mat(pfx + "ffn_up.weight", &l.ffn_up) ||
          !up_mat(pfx + "ffn_down.weight", &l.ffn_down) ||
          !up_f32(pfx + "attn_conv_base", &l.attn_conv_base) ||
          !up_f32(pfx + "ffn_conv_base", &l.ffn_conv_base) ||
          !up_mat(pfx + "attn_conv_proj.weight", &l.attn_conv_proj) ||
          !up_mat(pfx + "ffn_conv_proj.weight", &l.ffn_conv_proj)) {
        return nullptr;
      }
    }
    return m;
  }
  // Neutrino-2 eagle3 draft (declared by neutrino2.draft_kind): shares
  // the 3-layer ctx shape with DSpark (same tensor names for the layer
  // stack), but ctx_mix is per-channel [hidden, 4] and the step state
  // recurs through rec_norm over the restricted d2t vocabulary. Bind
  // everything now; CaptureContext/DraftBlock fail loudly for this kind
  // until the eagle taps (loop-pass outputs + final norm) are wired.
  if (im.reader->GetMetadataString("neutrino2.draft_kind").value_or("") ==
      "eagle3_v2_nf4_g128_v2") {
    m->kind_ = DsparkModel::Kind::kEagle3;
    if (!up_f32("token_embd_norm.weight", &im.token_embd_norm) ||
        !up_f32("token_embd_norm.bias", &im.eagle_step_bias) ||
        !up_f32("output_norm.weight", &im.output_norm) ||
        !up_f32("markov_ctx_mix.weight", &im.markov_ctx_mix) ||
        !up_f32("markov_ctx_norm.weight", &im.markov_ctx_norm) ||
        !up_f32("rec_norm.weight", &im.eagle_rec_norm) ||
        !up_mat("draft_embd.weight", &im.eagle_draft_embd) ||
        !up_mat("output.weight", &im.eagle_output)) {
      return nullptr;
    }
    const auto* d2t = im.reader->FindTensor("d2t");
    if (d2t == nullptr) {
      if (error_msg != nullptr)
        *error_msg = "eagle3: missing tensor d2t";
      return nullptr;
    }
    im.eagle_vocab_draft =
        static_cast<std::uint32_t>(d2t->ElementCount());
    im.eagle_d2t_host.assign(
        static_cast<const std::int32_t*>(d2t->data),
        static_cast<const std::int32_t*>(d2t->data) + im.eagle_vocab_draft);
    if (!alloc_upload("d2t", d2t->data,
                      static_cast<std::size_t>(im.eagle_vocab_draft) *
                          sizeof(std::int32_t),
                      reinterpret_cast<const void**>(&im.eagle_d2t))) {
      return nullptr;
    }
    for (std::uint32_t i = 0; i < kNumLayers; ++i) {
      const std::string p = "blk." + std::to_string(i) + ".";
      auto& l = im.layers[i];
      l.sliding = (i != 1U);  // [True, False, True] windows 1024/8192/1024
      if (!up_f32(p + "ctx_mix.weight", &l.ctx_mix) ||
          !up_f32(p + "ctx_norm.weight", &l.ctx_norm) ||
          !up_f32(p + "attn_norm.weight", &l.attn_norm) ||
          !up_f32(p + "ffn_norm.weight", &l.ffn_norm) ||
          !up_f32(p + "attn_q_norm.weight", &l.attn_q_norm) ||
          !up_f32(p + "attn_k_norm.weight", &l.attn_k_norm) ||
          !up_f32(p + "attn_k_ctx_norm.weight", &l.attn_k_ctx_norm) ||
          !up_mat(p + "attn_q.weight", &l.attn_q) ||
          !up_mat(p + "attn_k.weight", &l.attn_k) ||
          !up_mat(p + "attn_v.weight", &l.attn_v) ||
          !up_mat(p + "attn_k_ctx.weight", &l.attn_k_ctx) ||
          !up_mat(p + "attn_v_ctx.weight", &l.attn_v_ctx) ||
          !up_mat(p + "attn_output.weight", &l.attn_output) ||
          !up_mat(p + "ffn_gate.weight", &l.ffn_gate) ||
          !up_mat(p + "ffn_up.weight", &l.ffn_up) ||
          !up_mat(p + "ffn_down.weight", &l.ffn_down)) {
        return nullptr;
      }
      if (im.reader->FindTensor(p + "attn_v_ctx_norm.weight") != nullptr &&
          !up_f32(p + "attn_v_ctx_norm.weight", &l.attn_v_ctx_norm)) {
        return nullptr;
      }
    }
    return m;
  }
  if (!up_f32("mask_embd.weight", &im.mask_embd) ||
      !up_f32("token_embd_norm.weight", &im.token_embd_norm) ||
      !up_f32("output_norm.weight", &im.output_norm)) {
    return nullptr;
  }

  for (std::uint32_t i = 0; i < kNumLayers; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    auto& l = im.layers[i];
    l.sliding = (i != 1U);  // [True, False, True]
    if (!up_f32(p + "ctx_mix.weight", &l.ctx_mix) ||
        !up_f32(p + "ctx_norm.weight", &l.ctx_norm) ||
        !up_f32(p + "attn_norm.weight", &l.attn_norm) ||
        !up_f32(p + "ffn_norm.weight", &l.ffn_norm) ||
        !up_f32(p + "attn_q_norm.weight", &l.attn_q_norm) ||
        !up_f32(p + "attn_k_norm.weight", &l.attn_k_norm) ||
        !up_f32(p + "attn_k_ctx_norm.weight", &l.attn_k_ctx_norm) ||
        !up_mat(p + "attn_q.weight", &l.attn_q) ||
        !up_mat(p + "attn_k.weight", &l.attn_k) ||
        !up_mat(p + "attn_v.weight", &l.attn_v) ||
        !up_mat(p + "attn_k_ctx.weight", &l.attn_k_ctx) ||
        !up_mat(p + "attn_v_ctx.weight", &l.attn_v_ctx) ||
        !up_mat(p + "attn_output.weight", &l.attn_output) ||
        !up_mat(p + "ffn_gate.weight", &l.ffn_gate) ||
        !up_mat(p + "ffn_up.weight", &l.ffn_up) ||
        !up_mat(p + "ffn_down.weight", &l.ffn_down)) {
      return nullptr;
    }
    if (im.reader->FindTensor(p + "attn_v_ctx_norm.weight") != nullptr &&
        !up_f32(p + "attn_v_ctx_norm.weight", &l.attn_v_ctx_norm)) {
      return nullptr;
    }
  }
  if (const auto* w1t = im.reader->FindTensor("markov_w1.weight")) {
    im.has_markov = true;
    im.markov_rank = static_cast<std::uint32_t>(w1t->dimensions[0]);
    im.markov_vocab = static_cast<std::uint32_t>(w1t->dimensions[1]);
    if (!up_f32("markov_ctx_mix.weight", &im.markov_ctx_mix) ||
        !up_f32("markov_ctx_norm.weight", &im.markov_ctx_norm) ||
        !up_bf16("joint_proj.weight", &im.joint_proj_w) ||
        !up_f32("joint_proj.bias", &im.joint_proj_b) ||
        !up_bf16("markov_w1.weight", &im.markov_w1) ||
        !up_bf16("markov_w2.weight", &im.markov_w2) ||
        !up_f32("markov_w2.bias", &im.markov_w2_b)) {
      return nullptr;
    }
  }
  return m;
}

namespace {
// Eagle3's middle layer looks this far back, the outer ones `window` rows.
constexpr std::uint32_t kEagleGlobalWindow = 8192U;
// Rows past the window: a rejected block must not overwrite rows still in use.
constexpr std::uint32_t kEagleRingSlack = 64U;

std::uint32_t EagleWindow(const DsparkModel::Impl& mi, std::uint32_t layer) {
  return mi.layers[layer].sliding ? mi.window : kEagleGlobalWindow;
}
}  // namespace

struct DsparkSession::Impl {
  const DsparkModel* model{nullptr};
  hipStream_t stream{nullptr};
  std::uint32_t max_context{0};
  std::uint32_t vocab_rows{0};
  std::vector<void*> allocs;

  // Sized for the 5-layer DFlash2; DSpark uses the first 3.
  std::array<__half*, 5> k_ctx_cache{};
  std::array<__half*, 5> v_ctx_cache{};
  // Position p lives in row p % ctx_rows. Eagle3 keeps one window per layer;
  // the other drafters keep every position.
  std::array<std::uint32_t, 5> ctx_rows{};
  std::uint32_t ctx_valid{0};  // DFlash2: highest injected position + 1
  std::uint32_t ctx_first{0};  // DFlash2: first valid position (gaps reset)
  // DFlash2 block scratch: [8, dim] rows x/h/q/k/v/y/g/u + conv coefficients.
  float* d2_x{nullptr};
  float* d2_h{nullptr};
  float* d2_q{nullptr};
  float* d2_k{nullptr};
  float* d2_v{nullptr};
  float* d2_o{nullptr};
  float* d2_y{nullptr};
  float* d2_g{nullptr};
  float* d2_u{nullptr};
  float* d2_coef{nullptr};
  float* d2_pre{nullptr};  // [n_ctx_chunk, 1024] K/V GEMM output staging
  float* d2_vpre{nullptr};
  float* d2_hid{nullptr};   // [8, 256] selector hidden
  float* d2_succ{nullptr};  // gathered codebook rows (host-staged F32)
  float* d2_pred{nullptr};
  float* d2_panc{nullptr};
  float* d2_candv{nullptr};  // [8, 64] shortlist logits
  std::int32_t* d2_candi{nullptr};
  float* d2_vals{nullptr};  // [8, 16] top-16 values
  std::int32_t* d2_ids{nullptr};
  core::compute::gemm::TopKCandidate* d2_topk_scratch{nullptr};
  float* d2_h16f{nullptr};    // [8, hidden] F16-rounded normed rows
  float* d2_fcbuf{nullptr};   // [512, 4*hidden] staged features
  float* d2_enc{nullptr};     // [512, hidden] fc output / encoded rows
  std::vector<float> h_feats;  // host-staged [n, 4*hidden] features
  __half* k_self{nullptr};
  __half* v_self{nullptr};

  float* d_ctx_buf{nullptr};  // [max_ctx, hidden]
  float* d_x{nullptr};        // [8, hidden]
  float* d_xn{nullptr};       // [8, hidden]
  float* d_q{nullptr};        // [8, q_dim]
  float* d_k{nullptr};        // [8, kv_dim]
  float* d_v{nullptr};        // [8, kv_dim]
  float* d_attn{nullptr};     // [8, q_dim]
  float* d_gate{nullptr};     // [8, ff]
  float* d_up{nullptr};       // [8, ff]
  float* d_proj{nullptr};     // [8, hidden]
  float* d_logits{nullptr};   // [8, vocab_rows]
  std::int32_t* d_tok{nullptr};
  std::int32_t* d_arg{nullptr};
  void* d_arg_scratch{nullptr};
  void* d_preq{nullptr};
  __half* d_x16{nullptr};
  __half* d_x16_ctx{nullptr};
  float* d_k_ctx_tmp{nullptr};
  float* d_v_ctx_tmp{nullptr};
  __half* d_wdq{nullptr};
  float* d_markov_ctx{nullptr};
  float* d_mk_state{nullptr};
  float* d_mk_z{nullptr};
  float* d_mk_proj{nullptr};
  float* d_mk_out{nullptr};
  // Eagle3 only: per-tap normed staging ([512, hidden]), per-layer self KV
  // caches (3 layers x [8, kv_dim]), recurrent state scratch ([hidden]),
  // and a compact 8-row markov state slab (73 KB vs max_context * H) indexed
  // by [eagle_mk_base .. eagle_mk_base + eagle_mk_count).
  float* eagle_tmp{nullptr};
  float* eagle_first{nullptr};
  float* eagle_mk_slab{nullptr};
  std::uint32_t eagle_mk_base{0};
  std::uint32_t eagle_mk_count{0};
  // Copy of the wrapped context at the prompt frontier.
  std::array<__half*, DsparkModel::kNumLayers> fr_k_ctx{};
  std::array<__half*, DsparkModel::kNumLayers> fr_v_ctx{};
  float* fr_mk_slab{nullptr};
  std::uint32_t fr_mk_base{0};
  std::uint32_t fr_mk_count{0};
  std::uint32_t fr_ctx_valid{0};
  std::uint32_t fr_ctx_first{0};
  std::array<__half*, DsparkModel::kNumLayers> eagle_k_self{};
  std::array<__half*, DsparkModel::kNumLayers> eagle_v_self{};

  std::unique_ptr<mbufo::hip::PinnedCopier> snap_copier;

  ~Impl() {
    snap_copier.reset();
    for (void* p : allocs) {
      if (p != nullptr)
        (void)hipFree(p);
    }
  }
};

DsparkSession::~DsparkSession() = default;

std::unique_ptr<DsparkSession> DsparkSession::Create(const DsparkModel& model,
                                                     std::uint32_t max_context,
                                                     std::uint32_t vocab_rows,
                                                     hipStream_t stream,
                                                     std::string* error_msg) {
  auto s = std::unique_ptr<DsparkSession>(new DsparkSession());
  s->impl_ = std::make_unique<Impl>();
  auto& im = *s->impl_;
  im.model = &model;
  im.stream = stream;
  im.max_context = max_context;
  im.vocab_rows = vocab_rows;
  const auto& mi = model.impl();
  const std::uint32_t q_dim = mi.q_heads * mi.head_dim;
  const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;

  auto alloc = [&](auto** ptr, std::size_t bytes, const char* what) -> bool {
    void* dev = nullptr;
    if (!CheckHip(hipMalloc(&dev, bytes), error_msg, what))
      return false;
    im.allocs.push_back(dev);
    *ptr = reinterpret_cast<std::remove_reference_t<decltype(*ptr)>>(dev);
    return true;
  };

  const std::uint32_t n_draft_layers = model.NumLayers();
  for (std::uint32_t i = 0; i < n_draft_layers; ++i) {
    im.ctx_rows[i] =
        model.kind() == DsparkModel::Kind::kEagle3
            ? std::min(max_context, EagleWindow(mi, i) + kEagleRingSlack)
            : max_context;
    const std::size_t ctx_bytes =
        static_cast<std::size_t>(im.ctx_rows[i]) * kv_dim * sizeof(__half);
    if (!alloc(&im.k_ctx_cache[i], ctx_bytes,
               "k_ctx") ||
        !alloc(&im.v_ctx_cache[i], ctx_bytes, "v_ctx")) {
      return nullptr;
    }
  }
  if (model.kind() == DsparkModel::Kind::kDflash2) {
    const std::uint32_t H = mi.hidden;
    const std::uint32_t QD = 4096U, KVD = 1024U, FF = 6912U;
    if (!alloc(&im.d2_x, 8ULL * H * sizeof(float), "d2_x") ||
        !alloc(&im.d2_h, 8ULL * H * sizeof(float), "d2_h") ||
        !alloc(&im.d2_q, 8ULL * QD * sizeof(float), "d2_q") ||
        !alloc(&im.d2_k, 8ULL * KVD * sizeof(float), "d2_k") ||
        !alloc(&im.d2_v, 8ULL * KVD * sizeof(float), "d2_v") ||
        !alloc(&im.d2_o, 8ULL * QD * sizeof(float), "d2_o") ||
        !alloc(&im.d2_y, 8ULL * H * sizeof(float), "d2_y") ||
        !alloc(&im.d2_g, 8ULL * FF * sizeof(float), "d2_g") ||
        !alloc(&im.d2_u, 8ULL * FF * sizeof(float), "d2_u") ||
        !alloc(&im.d2_coef, 8ULL * 576ULL * sizeof(float), "d2_coef") ||
        !alloc(&im.d2_pre, 512ULL * KVD * sizeof(float), "d2_kpre") ||
        !alloc(&im.d2_vpre, 512ULL * KVD * sizeof(float), "d2_vpre") ||
        !alloc(&im.d2_hid, 8ULL * 256ULL * sizeof(float), "d2_hid") ||
        !alloc(&im.d2_succ, 8ULL * 64ULL * 256ULL * sizeof(float), "d2_succ") ||
        !alloc(&im.d2_pred, 8ULL * 64ULL * 256ULL * sizeof(float), "d2_pred") ||
        !alloc(&im.d2_panc, 256ULL * sizeof(float), "d2_panc") ||
        !alloc(&im.d2_candv, 8ULL * 64ULL * sizeof(float), "d2_candv") ||
        !alloc(&im.d2_candi, 8ULL * 64ULL * sizeof(std::int32_t), "d2_candi") ||
        !alloc(&im.d2_vals, 8ULL * 16ULL * sizeof(float), "d2_vals") ||
        !alloc(&im.d2_ids, 8ULL * 16ULL * sizeof(std::int32_t), "d2_ids") ||
        !alloc(&im.d2_topk_scratch,
               8ULL * static_cast<std::size_t>(core::compute::gemm::kTopKMaxParts) *
                   16ULL * sizeof(core::compute::gemm::TopKCandidate),
               "d2_topk_scratch") ||
        !alloc(&im.d2_h16f, 8ULL * H * sizeof(float), "d2_h16f") ||
        !alloc(&im.d2_fcbuf, 512ULL * 4ULL * H * sizeof(float), "d2_fcbuf") ||
        !alloc(&im.d2_enc, 512ULL * H * sizeof(float), "d2_enc")) {
      return nullptr;
    }
  }
  // Eagle3 processes context in 512-token chunks so d_ctx_buf only needs 512
  // rows (4.7 MiB instead of 1.2 GiB at 131k ctx).
  const std::size_t ctx_buf_rows =
      (model.kind() == DsparkModel::Kind::kEagle3)
          ? std::min<std::size_t>(max_context, 512ULL)
          : static_cast<std::size_t>(max_context);
  if (!alloc(&im.k_self, 8ULL * kv_dim * sizeof(__half), "k_self") ||
      !alloc(&im.v_self, 8ULL * kv_dim * sizeof(__half), "v_self") ||
      !alloc(&im.d_ctx_buf, ctx_buf_rows * mi.hidden * sizeof(float),
             "ctx_buf") ||
      !alloc(&im.d_x, 8ULL * mi.hidden * sizeof(float), "x") ||
      !alloc(&im.d_xn, 8ULL * mi.hidden * sizeof(float), "xn") ||
      !alloc(&im.d_q, 8ULL * q_dim * sizeof(float), "q") ||
      !alloc(&im.d_k, 8ULL * kv_dim * sizeof(float), "k") ||
      !alloc(&im.d_v, 8ULL * kv_dim * sizeof(float), "v") ||
      !alloc(&im.d_attn, 8ULL * q_dim * sizeof(float), "attn") ||
      !alloc(&im.d_gate, 8ULL * mi.ff * sizeof(float), "gate") ||
      !alloc(&im.d_up, 8ULL * mi.ff * sizeof(float), "up") ||
      !alloc(&im.d_proj, 8ULL * mi.hidden * sizeof(float), "proj") ||
      !alloc(&im.d_logits, 8ULL * vocab_rows * sizeof(float), "logits") ||
      !alloc(&im.d_tok, 8ULL * sizeof(std::int32_t), "tok") ||
      !alloc(&im.d_arg, 8ULL * sizeof(std::int32_t), "arg") ||
      !alloc(&im.d_arg_scratch,
             8ULL * 64ULL * sizeof(core::compute::gemm::ArgmaxCandidate),
             "arg_s") ||
      !alloc(&im.d_preq, 256ULL * 1024ULL, "preq") ||
      !alloc(&im.d_x16, 8ULL * mi.ff * sizeof(__half), "x16") ||
      !alloc(&im.d_x16_ctx, 512ULL * 4ULL * mi.hidden * sizeof(__half),
             "x16_ctx") ||
      !alloc(&im.d_k_ctx_tmp, 512ULL * kv_dim * sizeof(float), "k_ctx_tmp") ||
      !alloc(&im.d_v_ctx_tmp, 512ULL * kv_dim * sizeof(float), "v_ctx_tmp") ||
      !alloc(&im.d_wdq,
             static_cast<std::size_t>(std::max<std::uint32_t>(mi.ff, 9216U)) *
                 mi.hidden * sizeof(__half),
             "wdq")) {
    return nullptr;
  }
  if (mi.has_markov) {
    if (!alloc(
            &im.d_markov_ctx,
            static_cast<std::size_t>(max_context) * mi.hidden * sizeof(float),
            "mk_ctx") ||
        !alloc(&im.d_mk_state, mi.markov_rank * sizeof(float), "mk_state") ||
        !alloc(&im.d_mk_z,
               (2ULL * mi.markov_rank + 2ULL * mi.hidden) * sizeof(float),
               "mk_z") ||
        !alloc(&im.d_mk_proj, 3ULL * mi.markov_rank * sizeof(float),
               "mk_proj") ||
        !alloc(&im.d_mk_out, mi.markov_rank * sizeof(float), "mk_out")) {
      return nullptr;
    }
  }
  if (model.kind() == DsparkModel::Kind::kEagle3) {
    if (!alloc(&im.eagle_tmp,
               512ULL * mi.hidden * sizeof(float), "eagle_tmp") ||
        !alloc(&im.eagle_first, mi.hidden * sizeof(float), "eagle_first") ||
        !alloc(&im.eagle_mk_slab, 8ULL * mi.hidden * sizeof(float),
               "eagle_mk_slab")) {
      return nullptr;
    }
    for (std::uint32_t b = 0; b < DsparkModel::kNumLayers; ++b) {
      if (!alloc(&im.eagle_k_self[b], 8ULL * kv_dim * sizeof(__half),
                 "eagle_k_self") ||
          !alloc(&im.eagle_v_self[b], 8ULL * kv_dim * sizeof(__half),
                 "eagle_v_self")) {
        return nullptr;
      }
    }
  }
  return s;
}

namespace {
__device__ __forceinline__ void DecodeQ4KRow256(const std::uint8_t* blk,
                                                float* dst,
                                                std::uint32_t tid) {
  __half d, dmin;
  memcpy(&d, blk, 2);
  memcpy(&dmin, blk + 2, 2);
  const float df = __half2float(d);
  const float mf = __half2float(dmin);
  const std::uint8_t* scp = blk + 4;
  const std::uint8_t* qs = blk + 16;
  const std::uint32_t k = tid >> 5U;    // 0..3
  const std::uint32_t e = tid & 31U;    // 0..31
  const std::uint32_t s_lo = 2U * k;
  const std::uint32_t s_hi = s_lo + 1U;
  const auto load_sc = [&](std::uint32_t idx) -> std::uint8_t {
    if (idx < 4U) return static_cast<std::uint8_t>(scp[idx] & 63U);
    return static_cast<std::uint8_t>((scp[idx + 4U] & 0x0FU) |
                                     ((scp[idx - 4U] >> 6U) << 4U));
  };
  const auto load_mn = [&](std::uint32_t idx) -> std::uint8_t {
    if (idx < 4U) return static_cast<std::uint8_t>(scp[idx + 4U] & 63U);
    return static_cast<std::uint8_t>((scp[idx + 4U] >> 4U) |
                                     ((scp[idx] >> 6U) << 4U));
  };
  const float d1 = df * static_cast<float>(load_sc(s_lo));
  const float m1 = mf * static_cast<float>(load_mn(s_lo));
  const float d2 = df * static_cast<float>(load_sc(s_hi));
  const float m2 = mf * static_cast<float>(load_mn(s_hi));
  const std::uint8_t byte = qs[k * 32U + e];
  dst[k * 64U + e] = static_cast<float>(byte & 0x0FU) * d1 - m1;
  dst[k * 64U + 32U + e] = static_cast<float>(byte >> 4U) * d2 - m2;
}

__global__ void DflashGatherSelectSingleKernel(
    const std::int32_t* __restrict__ ids,
    const std::uint8_t* __restrict__ succ_table,
    const std::uint8_t* __restrict__ pred_table, std::int32_t anchor_token,
    std::uint32_t sel_vocab_rows, std::uint32_t n_cand,
    float* __restrict__ out_succ, float* __restrict__ out_pred,
    float* __restrict__ out_anchor) {
  const std::uint32_t item = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  if (item == n_cand) {
    if (anchor_token >= 0 &&
        static_cast<std::uint32_t>(anchor_token) < sel_vocab_rows) {
      DecodeQ4KRow256(
          pred_table + static_cast<std::size_t>(anchor_token) * 144ULL,
          out_anchor, tid);
    } else {
      out_anchor[tid] = 0.0F;
      out_anchor[tid + 128U] = 0.0F;
    }
    return;
  }
  const std::int32_t tok = ids[item];
  float* ds = out_succ + static_cast<std::size_t>(item) * 256ULL;
  float* dp = out_pred + static_cast<std::size_t>(item) * 256ULL;
  if (tok >= 0 && static_cast<std::uint32_t>(tok) < sel_vocab_rows) {
    const std::size_t off = static_cast<std::size_t>(tok) * 144ULL;
    DecodeQ4KRow256(succ_table + off, ds, tid);
    DecodeQ4KRow256(pred_table + off, dp, tid);
  } else {
    ds[tid] = 0.0F;
    ds[tid + 128U] = 0.0F;
    dp[tid] = 0.0F;
    dp[tid + 128U] = 0.0F;
  }
}

struct DflashBatchSelect {
  static constexpr std::uint32_t kDraft = DsparkModel::kMaxDraft;
  static constexpr std::uint32_t kRank = 256;
  static constexpr std::uint32_t kTop = 16;
  float vals[kDraft * kTop];
  std::int32_t ids[kDraft * kTop];
  float succ[kDraft * kTop * kRank];
  float pred[kDraft * kTop * kRank];
  float anchor[kRank];
};

struct DflashBatchAnchors {
  std::int32_t id[DsparkBatch::kMaxLanes];
};

__global__ void DflashGatherSelectBatchKernel(
    const float* __restrict__ topk_vals,
    const std::int32_t* __restrict__ topk_ids,
    const std::uint8_t* __restrict__ succ_table,
    const std::uint8_t* __restrict__ pred_table, DflashBatchAnchors anchors,
    std::uint32_t sel_vocab_rows, DflashBatchSelect* __restrict__ selects) {
  constexpr std::uint32_t kCand = DflashBatchSelect::kDraft * DflashBatchSelect::kTop;
  const std::uint32_t items_per_lane = kCand + 1U;
  const std::uint32_t lane = blockIdx.x / items_per_lane;
  const std::uint32_t item = blockIdx.x % items_per_lane;
  const std::uint32_t tid = threadIdx.x;
  DflashBatchSelect& sel = selects[lane];
  const std::size_t lane_base = static_cast<std::size_t>(lane) * kCand;
  if (item == kCand) {
    if (tid < kCand) {
      sel.vals[tid] = topk_vals[lane_base + tid];
      sel.ids[tid] = topk_ids[lane_base + tid];
    }
    const std::int32_t anchor_tok = anchors.id[lane];
    if (anchor_tok >= 0 &&
        static_cast<std::uint32_t>(anchor_tok) < sel_vocab_rows) {
      DecodeQ4KRow256(
          pred_table + static_cast<std::size_t>(anchor_tok) * 144ULL,
          sel.anchor, tid);
    } else {
      sel.anchor[tid] = 0.0F;
      sel.anchor[tid + 128U] = 0.0F;
    }
    return;
  }
  const std::int32_t tok = topk_ids[lane_base + item];
  float* ds = sel.succ + static_cast<std::size_t>(item) * 256ULL;
  float* dp = sel.pred + static_cast<std::size_t>(item) * 256ULL;
  if (tok >= 0 && static_cast<std::uint32_t>(tok) < sel_vocab_rows) {
    const std::size_t off = static_cast<std::size_t>(tok) * 144ULL;
    DecodeQ4KRow256(succ_table + off, ds, tid);
    DecodeQ4KRow256(pred_table + off, dp, tid);
  } else {
    ds[tid] = 0.0F;
    ds[tid + 128U] = 0.0F;
    dp[tid] = 0.0F;
    dp[tid + 128U] = 0.0F;
  }
}

template<typename MatT>
void DsparkGemm(const MatT& w, const float* x, __half* x16, __half* wdq,
                std::size_t wdq_bytes, void* preq, std::size_t preq_bytes,
                float* y, std::uint32_t n, std::uint32_t m, std::uint32_t k,
                hipStream_t stream) {
  namespace gemm = core::compute::gemm;
  if (w.type == core::GgmlType::kQ8_0 && n >= 1U && n <= 8U &&
      (k % 32U) == 0U && preq_bytes >= gemm::NarrowQ80PrequantBytes(n, k) &&
      gemm::PrequantizeQ8_1(x, preq, n, k, stream) == 0 &&
      gemm::LaunchNarrowQ80Decode(w.ptr, preq, y, k, m, n,
                                  gemm::NarrowQ80PrequantStrideBlocks(k),
                                  stream)) {
    return;
  }
  if ((n == 1 || (n <= 8U && w.type != core::GgmlType::kQ8_0)) &&
      gemm::GemvDecode(w.ptr, static_cast<int>(w.type), x, y, n, m, k,
                       preq, preq_bytes,
                       stream) == ::mbufo::core::quant::Status::kOk) {
    return;
  }
  gemm::ConvertF32ToF16(x, x16, static_cast<std::size_t>(n) * k, stream);
  (void)gemm::QuantGemmPrefill(w.ptr, static_cast<int>(w.type), x16, y, n, m, k,
                               wdq, wdq_bytes, stream);
}
}  // namespace

bool DsparkSession::CaptureContext(
    const std::array<const float*, DsparkModel::kNumTargetLayers>& target_h,
    std::uint32_t start_pos, std::uint32_t n_tokens, std::string* error_msg) {
  if (n_tokens == 0)
    return true;
  auto& im = *impl_;
  if (im.model->kind() == DsparkModel::Kind::kEagle3) {
    // Eagle taps: target_h = [pass1-out, pass2-out, pass3-out, final-norm]
    // per token (engine captures these; DSpark taps never reach here).
    // Per layer: RMS-norm each tap (no gamma), mix per-channel with
    // ctx_mix [4, hidden], RMS-norm with ctx_norm, project K/V ctx and
    // store F16 with RoPE — same store path as DSpark.
    const auto& mi = im.model->impl();
    const std::uint32_t H = mi.hidden;
    const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
    const std::size_t wdq_bytes =
        static_cast<std::size_t>(mi.ff) * mi.hidden * 2ULL;
    if (im.eagle_tmp == nullptr || im.eagle_first == nullptr) {
      if (error_msg != nullptr)
        *error_msg = "eagle3: session scratch not allocated";
      return false;
    }
    for (std::uint32_t off = 0; off < n_tokens; off += 512U) {
      const std::uint32_t cnt = std::min(512U, n_tokens - off);
      const std::size_t tok_off = static_cast<std::size_t>(off) * H;
      for (std::uint32_t b = 0; b < DsparkModel::kNumLayers; ++b) {
        const auto& l = mi.layers[b];
        hipLaunchKernelGGL(
            EagleFuseMixNormKernel, dim3(cnt), dim3(256), 0, im.stream,
            target_h[0] + tok_off, target_h[1] + tok_off,
            target_h[2] + tok_off, target_h[3] + tok_off,
            l.ctx_mix, l.ctx_norm, im.d_ctx_buf, H, mi.rms_eps);
        DsparkGemm(l.attn_k_ctx, im.d_ctx_buf, im.d_x16_ctx, im.d_wdq,
                   wdq_bytes, im.d_preq, 256ULL * 1024ULL, im.d_k_ctx_tmp, cnt,
                   kv_dim, H, im.stream);
        DsparkGemm(l.attn_v_ctx, im.d_ctx_buf, im.d_x16_ctx, im.d_wdq,
                   wdq_bytes, im.d_preq, 256ULL * 1024ULL, im.d_v_ctx_tmp, cnt,
                   kv_dim, H, im.stream);
        hipLaunchKernelGGL(StoreCtxKvF16Kernel, dim3(cnt, mi.kv_heads),
                           dim3(mi.head_dim >> 1), 0, im.stream,
                           im.d_k_ctx_tmp, im.d_v_ctx_tmp,
                           l.attn_k_ctx_norm, l.attn_v_ctx_norm,
                           im.k_ctx_cache[b], im.v_ctx_cache[b],
                           start_pos + off, im.ctx_rows[b], mi.kv_heads, mi.head_dim,
                           mi.rms_eps, mi.rope_theta);
      }
    }
    // Store first-step markov states for the tail <=8 tokens in the compact
    // 73 KB slab so partial rejections read exact (anchor_pos - 1) without a
    // max_context * H allocation.
    const std::uint32_t keep = std::min<std::uint32_t>(n_tokens, 8U);
    const std::uint32_t keep_off = n_tokens - keep;
    const std::size_t keep_tok_off = static_cast<std::size_t>(keep_off) * H;
    hipLaunchKernelGGL(
        EagleFuseMixNormKernel, dim3(keep), dim3(256), 0, im.stream,
        target_h[0] + keep_tok_off, target_h[1] + keep_tok_off,
        target_h[2] + keep_tok_off, target_h[3] + keep_tok_off,
        mi.markov_ctx_mix, mi.markov_ctx_norm, im.eagle_mk_slab, H,
        mi.rms_eps);
    im.eagle_mk_base = start_pos + keep_off;
    im.eagle_mk_count = keep;
    if (start_pos > im.ctx_valid || start_pos < im.ctx_first) {
      im.ctx_first = start_pos;
    }
    im.ctx_valid = start_pos + n_tokens;
    return true;
  }
  if (im.model->kind() == DsparkModel::Kind::kDflash2) {
    const auto& mi = im.model->impl();
    const std::uint32_t H = mi.hidden;
    const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
    const std::size_t wdq_bytes =
        static_cast<std::size_t>(mi.ff) * mi.hidden * 2ULL;
    if (start_pos > im.ctx_valid || start_pos < im.ctx_first) {
      im.ctx_first = start_pos;
    }
    // Stage concatenated features host-side (4 layers per token), then run
    // fc in <=512-row chunks through the shared prefill GEMM path.
    im.h_feats.resize(static_cast<std::size_t>(n_tokens) * 4ULL * H);
    // NOTE: the staging copies must wait for stream_ work: a hipMemcpy on
    // the legacy default stream only synchronizes with *blocking* streams,
    // and im.stream is created non-blocking — without this wait the reads
    // race the capture writes and stage zeros/stale rows.
    WaitStream(im.stream);
    hipError_t elem_err = hipSuccess;
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      for (std::uint32_t l = 0; l < DsparkModel::kNumTargetLayers; ++l) {
        elem_err = hipMemcpy(
            im.h_feats.data() + (static_cast<std::size_t>(t) * 4U + l) * H,
            target_h[l] + static_cast<std::size_t>(t) * H, H * sizeof(float),
            hipMemcpyDeviceToHost);
        if (elem_err != hipSuccess)
          break;
      }
      if (elem_err != hipSuccess)
        break;
    }
    if (elem_err != hipSuccess) {
      if (error_msg != nullptr)
        *error_msg = "dspark: feature staging failed";
      return false;
    }
    // Device feature buffer: reuse d_ctx_buf ([max_ctx, hidden] floats; the
    // chunked fc reads at most 512*4*H floats from its front).
    float* d_feats = im.d2_fcbuf;
    for (std::uint32_t off = 0; off < n_tokens; off += 512U) {
      const std::uint32_t cnt = std::min(512U, n_tokens - off);
      const std::size_t fbytes =
          static_cast<std::size_t>(cnt) * 4ULL * H * sizeof(float);
      if (hipMemcpyAsync(
              d_feats,
              im.h_feats.data() + static_cast<std::size_t>(off) * 4ULL * H,
              fbytes, hipMemcpyHostToDevice, im.stream) != hipSuccess) {
        if (error_msg != nullptr)
          *error_msg = "dspark: feature upload failed";
        return false;
      }
      DsparkGemm(mi.fc, d_feats, im.d_x16_ctx, im.d_wdq, wdq_bytes, im.d_preq,
                 256ULL * 1024ULL, im.d2_enc, cnt, H, 4U * H, im.stream);
      kernels::RmsNormGamma(im.d2_enc, mi.enc_norm, im.d2_enc, cnt, H,
                            mi.rms_eps, im.stream);
      for (std::uint32_t l = 0; l < 5U; ++l) {
        const auto& ly = mi.d2_layers[l];
        DsparkGemm(ly.attn_k, im.d2_enc, im.d_x16_ctx, im.d_wdq, wdq_bytes,
                   im.d_preq, 256ULL * 1024ULL, im.d2_pre, cnt, kv_dim, H,
                   im.stream);
        DsparkGemm(ly.attn_v, im.d2_enc, im.d_x16_ctx, im.d_wdq, wdq_bytes,
                   im.d_preq, 256ULL * 1024ULL, im.d2_vpre, cnt, kv_dim, H,
                   im.stream);
        hipLaunchKernelGGL(
            StoreCtxKvF16Kernel, dim3(cnt, mi.kv_heads), dim3(mi.head_dim >> 1),
            0, im.stream, im.d2_pre, im.d2_vpre, ly.attn_k_norm, nullptr,
            im.k_ctx_cache[l], im.v_ctx_cache[l], start_pos + off, im.ctx_rows[l], mi.kv_heads,
            mi.head_dim, mi.rms_eps, mi.rope_theta);
      }
    }
    im.ctx_valid = start_pos + n_tokens;
    return true;
  }
  const auto& mi = im.model->impl();
  const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
  const std::size_t elems = static_cast<std::size_t>(n_tokens) * mi.hidden;
  const std::size_t wdq_bytes =
      static_cast<std::size_t>(mi.ff) * mi.hidden * 2ULL;

  for (std::uint32_t b = 0; b < DsparkModel::kNumLayers; ++b) {
    const auto& l = mi.layers[b];
    hipLaunchKernelGGL(Mix4CtxKernel, dim3((elems + 255ULL) / 256ULL),
                       dim3(256), 0, im.stream, target_h[0], target_h[1],
                       target_h[2], target_h[3], l.ctx_mix, im.d_ctx_buf,
                       elems);
    kernels::RmsNormGamma(im.d_ctx_buf, l.ctx_norm, im.d_ctx_buf, n_tokens,
                          mi.hidden, mi.rms_eps, im.stream);
    // Process in chunks of 512 -> k_ctx, v_ctx (avoids 256x per-8-token Q8_0
    // dequant!)
    for (std::uint32_t off = 0; off < n_tokens; off += 512U) {
      const std::uint32_t cnt = std::min(512U, n_tokens - off);
      DsparkGemm(l.attn_k_ctx,
                 im.d_ctx_buf + static_cast<std::size_t>(off) * mi.hidden,
                 im.d_x16_ctx, im.d_wdq, wdq_bytes, im.d_preq, 256ULL * 1024ULL,
                 im.d_k_ctx_tmp, cnt, kv_dim, mi.hidden, im.stream);
      DsparkGemm(l.attn_v_ctx,
                 im.d_ctx_buf + static_cast<std::size_t>(off) * mi.hidden,
                 im.d_x16_ctx, im.d_wdq, wdq_bytes, im.d_preq, 256ULL * 1024ULL,
                 im.d_v_ctx_tmp, cnt, kv_dim, mi.hidden, im.stream);
      hipLaunchKernelGGL(StoreCtxKvF16Kernel, dim3(cnt, mi.kv_heads),
                         dim3(mi.head_dim >> 1), 0, im.stream, im.d_k_ctx_tmp,
                         im.d_v_ctx_tmp, l.attn_k_ctx_norm, l.attn_v_ctx_norm,
                         im.k_ctx_cache[b], im.v_ctx_cache[b], start_pos + off, im.ctx_rows[b],
                         mi.kv_heads, mi.head_dim, mi.rms_eps, mi.rope_theta);
    }
  }
  if (mi.has_markov) {
    float* mk_dst =
        im.d_markov_ctx + static_cast<std::size_t>(start_pos) * mi.hidden;
    hipLaunchKernelGGL(Mix4CtxKernel, dim3((elems + 255ULL) / 256ULL),
                       dim3(256), 0, im.stream, target_h[0], target_h[1],
                       target_h[2], target_h[3], mi.markov_ctx_mix, mk_dst,
                       elems);
    kernels::RmsNormGamma(mk_dst, mi.markov_ctx_norm, mk_dst, n_tokens,
                          mi.hidden, mi.rms_eps, im.stream);
  }
  (void)error_msg;
  return true;
}


bool DsparkSession::DraftBlock(std::int32_t anchor_token,
                               std::uint32_t anchor_pos, std::uint32_t n_draft,
                               const TensorRef& target_token_embd,
                               const TensorRef& target_output,
                               std::vector<std::int32_t>* out_drafts,
                               std::string* error_msg,
                               const TensorRef* target_token_embd_norm) {
  auto& im0 = *impl_;
  if (im0.model->kind() == DsparkModel::Kind::kEagle3) {
    // Recurrent eagle3 step (guarded by the declared draft_kind):
    // step input = norm(target/draft embd) + step_bias + rec state
    // (first step: the markov mix captured in CaptureContext; later
    // steps: RMSNorm(prev hidden, rec_norm)). Each step runs the 3
    // layers on one token, attending over the captured ctx cache plus
    // self K/V written so far, and argmaxes over the restricted d2t
    // vocabulary. Mirrors the reference graph; see DRAFT_CONSUMER.md.
    const auto& mi = im0.model->impl();
    const std::uint32_t H = mi.hidden;
    const std::uint32_t q_dim = mi.q_heads * mi.head_dim;
    const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
    const std::size_t wdq_bytes =
        static_cast<std::size_t>(mi.ff) * mi.hidden * 2ULL;
    if (n_draft == 0 || n_draft > DsparkModel::kMaxDraft) {
      if (error_msg != nullptr)
        *error_msg = "eagle3: invalid n_draft";
      return false;
    }
    if (im0.eagle_tmp == nullptr || im0.eagle_first == nullptr ||
        mi.eagle_d2t == nullptr || mi.eagle_vocab_draft == 0) {
      if (error_msg != nullptr)
        *error_msg = "eagle3: session/model state incomplete";
      return false;
    }
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(mi.head_dim));
    auto* arg_scratch =
        static_cast<core::compute::gemm::ArgmaxCandidate*>(im0.d_arg_scratch);
    // Step 0 embedding: draft embedding of the anchor token when it is in
    // the restricted vocabulary (mirrors the reference graph, whose input
    // embedding table is draft_embd for every step); anchors outside the
    // restricted vocab fall back to the target token embedding row.
    std::int32_t anchor_restricted = -1;
    for (std::uint32_t i = 0; i < mi.eagle_vocab_draft; ++i) {
      if (mi.eagle_d2t_host[i] == anchor_token) {
        anchor_restricted = static_cast<std::int32_t>(i);
        break;
      }
    }
    const bool use_draft_embd = anchor_restricted >= 0;
    const std::int32_t anchor_id =
        use_draft_embd ? anchor_restricted : anchor_token;
    if (!CheckHip(hipMemcpyAsync(im0.d_tok, &anchor_id,
                                  sizeof(std::int32_t),
                                  hipMemcpyHostToDevice, im0.stream),
                  error_msg, "eagle3 copy anchor")) {
      return false;
    }
    if (use_draft_embd) {
      if (!core::compute::gemm::EmbedGather(
              mi.eagle_draft_embd.ptr,
              static_cast<int>(mi.eagle_draft_embd.type), im0.d_tok, im0.d_x, 1,
              H, im0.stream)) {
        if (error_msg != nullptr)
          *error_msg = "eagle3: EmbedGather failed";
        return false;
      }
    } else {
      const void* emb_dev = target_token_embd.device != nullptr
                                ? target_token_embd.device
                                : target_token_embd.data;
      if (!core::compute::gemm::EmbedGather(
              emb_dev, static_cast<int>(target_token_embd.type), im0.d_tok,
              im0.d_x, 1, H, im0.stream)) {
        if (error_msg != nullptr)
          *error_msg = "eagle3: EmbedGather failed";
        return false;
      }
    }
    for (std::uint32_t step = 0; step < n_draft; ++step) {
      // inpL (in d_x) = RMSNorm(embd, token_embd_norm) + step_bias + rec.
      // Step 0 reads the exact accepted anchor_pos-1 state from eagle_mk_slab.
      const std::uint32_t want_pos = anchor_pos > 0 ? (anchor_pos - 1U) : 0U;
      const std::uint32_t slab_idx =
          (im0.eagle_mk_count > 0 && want_pos >= im0.eagle_mk_base &&
           want_pos < im0.eagle_mk_base + im0.eagle_mk_count)
              ? (want_pos - im0.eagle_mk_base)
              : (im0.eagle_mk_count > 0 ? im0.eagle_mk_count - 1U : 0U);
      const float* rec_ptr =
          (step == 0 && im0.eagle_mk_slab != nullptr)
              ? (im0.eagle_mk_slab + static_cast<std::size_t>(slab_idx) * H)
              : im0.eagle_first;
      kernels::RmsNormGamma(im0.d_x, mi.token_embd_norm, im0.d_xn, 1U, H,
                            mi.rms_eps, im0.stream);
      hipLaunchKernelGGL(EagleStepAddKernel, dim3((H + 255U) / 256U), dim3(256),
                         0, im0.stream, im0.d_xn, mi.eagle_step_bias, rec_ptr,
                         im0.d_x, static_cast<std::size_t>(H));
      for (std::uint32_t b = 0; b < DsparkModel::kNumLayers; ++b) {
        const auto& l = mi.layers[b];
        kernels::RmsNormGamma(im0.d_x, l.attn_norm, im0.d_xn, 1U, H,
                              mi.rms_eps, im0.stream);
        DsparkGemm(l.attn_q, im0.d_xn, im0.d_x16, im0.d_wdq, wdq_bytes,
                   im0.d_preq, 256ULL * 1024ULL, im0.d_q, 1U, q_dim, H,
                   im0.stream);
        DsparkGemm(l.attn_k, im0.d_xn, im0.d_x16, im0.d_wdq, wdq_bytes,
                   im0.d_preq, 256ULL * 1024ULL, im0.d_k, 1U, kv_dim, H,
                   im0.stream);
        DsparkGemm(l.attn_v, im0.d_xn, im0.d_x16, im0.d_wdq, wdq_bytes,
                   im0.d_preq, 256ULL * 1024ULL, im0.d_v, 1U, kv_dim, H,
                   im0.stream);
        // RoPE at absolute position; per-layer self KV row = step.
        hipLaunchKernelGGL(
            HeadRmsNormRopeF16StoreKernel,
            dim3(1U, mi.q_heads + mi.kv_heads), dim3(mi.head_dim >> 1), 0,
            im0.stream, im0.d_q, im0.d_k, im0.d_v, l.attn_q_norm, l.attn_k_norm,
            im0.eagle_k_self[b] + static_cast<std::size_t>(step) * kv_dim,
            im0.eagle_v_self[b] + static_cast<std::size_t>(step) * kv_dim,
            im0.d_q, anchor_pos + step, mi.q_heads, mi.kv_heads, mi.head_dim,
            mi.rms_eps, mi.rope_theta);
        hipLaunchKernelGGL(DsparkBlockAttnKernel, dim3(1U, mi.q_heads),
                           dim3(32), 0, im0.stream, im0.d_q,
                           im0.k_ctx_cache[b], im0.v_ctx_cache[b],
                           im0.eagle_k_self[b], im0.eagle_v_self[b], im0.d_attn,
                           anchor_pos, step + 1U,
                           l.sliding ? mi.window : kEagleGlobalWindow, im0.ctx_rows[b], mi.q_heads,
                           mi.kv_heads, attn_scale);
        DsparkGemm(l.attn_output, im0.d_attn, im0.d_x16, im0.d_wdq, wdq_bytes,
                   im0.d_preq, 256ULL * 1024ULL, im0.d_proj, 1U, H, q_dim,
                   im0.stream);
        hipLaunchKernelGGL(AddResidualKernel, dim3((H + 255U) / 256U),
                           dim3(256), 0, im0.stream, im0.d_x, im0.d_proj,
                           static_cast<std::size_t>(H));
        kernels::RmsNormGamma(im0.d_x, l.ffn_norm, im0.d_xn, 1U, H,
                              mi.rms_eps, im0.stream);
        DsparkGemm(l.ffn_gate, im0.d_xn, im0.d_x16, im0.d_wdq, wdq_bytes,
                   im0.d_preq, 256ULL * 1024ULL, im0.d_gate, 1U, mi.ff, H,
                   im0.stream);
        DsparkGemm(l.ffn_up, im0.d_xn, im0.d_x16, im0.d_wdq, wdq_bytes,
                   im0.d_preq, 256ULL * 1024ULL, im0.d_up, 1U, mi.ff, H,
                   im0.stream);
        hipLaunchKernelGGL(SwiGluMulKernel, dim3((mi.ff + 255U) / 256U),
                           dim3(256), 0, im0.stream, im0.d_gate, im0.d_up,
                           im0.d_gate, static_cast<std::size_t>(mi.ff));
        DsparkGemm(l.ffn_down, im0.d_gate, im0.d_x16, im0.d_wdq, wdq_bytes,
                   im0.d_preq, 256ULL * 1024ULL, im0.d_proj, 1U, H, mi.ff,
                   im0.stream);
        hipLaunchKernelGGL(AddResidualKernel, dim3((H + 255U) / 256U),
                           dim3(256), 0, im0.stream, im0.d_x, im0.d_proj,
                           static_cast<std::size_t>(H));
      }
      // Recurrent state for the next step from the post-layer hidden.
      kernels::RmsNormGamma(im0.d_x, mi.eagle_rec_norm, im0.eagle_first, 1U, H,
                            mi.rms_eps, im0.stream);
      kernels::RmsNormGamma(im0.d_x, mi.output_norm, im0.d_xn, 1U, H,
                            mi.rms_eps, im0.stream);
      DsparkGemm(mi.eagle_output, im0.d_xn, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d_logits, 1U,
                 mi.eagle_vocab_draft, H, im0.stream);
      // SoftCap is strictly monotonic, so Argmax(SoftCap(x)) == Argmax(x).
      core::compute::gemm::Argmax(im0.d_logits, arg_scratch, im0.d_arg + step,
                                  1, mi.eagle_vocab_draft, im0.stream);
      if (step + 1U < n_draft) {
        if (!core::compute::gemm::EmbedGather(
                mi.eagle_draft_embd.ptr,
                static_cast<int>(mi.eagle_draft_embd.type), im0.d_arg + step,
                im0.d_x, 1, H, im0.stream)) {
          if (error_msg != nullptr)
            *error_msg = "eagle3: draft EmbedGather failed";
          return false;
        }
      }
    }
    // Map restricted ids back to global tokens via host-cached d2t.
    std::vector<std::int32_t> restricted(n_draft);
    WaitStream(im0.stream);
    if (!CheckHip(hipMemcpyAsync(restricted.data(), im0.d_arg,
                                 n_draft * sizeof(std::int32_t),
                                 hipMemcpyDeviceToHost, im0.stream),
                  error_msg, "eagle3 copy drafts") ||
        !CheckHip(hipStreamSynchronize(im0.stream), error_msg,
                  "eagle3 sync drafts")) {
      return false;
    }
    out_drafts->resize(n_draft);
    for (std::uint32_t k = 0; k < n_draft; ++k) {
      const std::int32_t restricted_id = restricted[k];
      (*out_drafts)[k] =
          (restricted_id >= 0 &&
           static_cast<std::uint32_t>(restricted_id) < mi.eagle_vocab_draft)
              ? mi.eagle_d2t_host[static_cast<std::size_t>(restricted_id)]
              : 0;
    }
    return true;
  }
  if (im0.model->kind() == DsparkModel::Kind::kDflash2) {
    const auto& mi = im0.model->impl();
    const std::uint32_t H = mi.hidden;
    const std::uint32_t QD = mi.q_heads * mi.head_dim;
    const std::uint32_t KVD = mi.kv_heads * mi.head_dim;
    const std::uint32_t FF = mi.ff;
    const std::uint32_t n_blk = 1U + n_draft;
    const std::size_t wdq_bytes = static_cast<std::size_t>(FF) * H * 2ULL;
    if (n_draft == 0 || n_draft > DsparkModel::kMaxDraft) {
      if (error_msg != nullptr)
        *error_msg = "dspark: invalid n_draft";
      return false;
    }
    // Block rows: row 0 = anchor embedding (target token_embd gather +
    // token_embd norm), rows 1..7 = mask rows. Local token_embd_norm is the
    // target's; DFlash2 has no own embedding table.
    if (hipMemcpyAsync(im0.d_tok, &anchor_token, sizeof(std::int32_t),
                       hipMemcpyHostToDevice, im0.stream) != hipSuccess) {
      if (error_msg != nullptr)
        *error_msg = "dspark: copy anchor failed";
      return false;
    }
    const void* emb_dev = target_token_embd.device != nullptr
                              ? target_token_embd.device
                              : target_token_embd.data;
    if (!core::compute::gemm::EmbedGather(
            emb_dev, static_cast<int>(target_token_embd.type), im0.d_tok,
            im0.d2_x, 1, H, im0.stream)) {
      if (error_msg != nullptr)
        *error_msg = "dspark: EmbedGather failed";
      return false;
    }
    // Anchor row: target embedding scaled by its own token_embd_norm.
    // (The engine passes weights_->token_embd_norm; DSpark keeps its own
    // copy inside the draft GGUF and ignores this argument.)
    const float* tok_norm = target_token_embd_norm != nullptr
                                ? static_cast<const float*>(
                                      target_token_embd_norm->device != nullptr
                                          ? target_token_embd_norm->device
                                          : target_token_embd_norm->data)
                                : mi.token_embd_norm;
    if (tok_norm == nullptr) {
      if (error_msg != nullptr) {
        *error_msg = "dspark: DFlash2 requires the target token_embd_norm";
      }
      return false;
    }
    // Upstream Embed: x = rms(emb)*token_embd_norm (a second rms then
    // applies layer-0 attn_norm into h). A single norm here leaves the
    // residual stream at the wrong scale for every DFlash2 layer.
    kernels::RmsNormGamma(im0.d2_x, tok_norm, im0.d2_x, 1U, H, mi.rms_eps,
                          im0.stream);
    if (n_draft > 0) {
      // Mask rows: the target embedding of the mask token, normed the same
      // way (upstream Embed precomputes exactly this row once).
      if (hipMemcpyAsync(im0.d_tok, &mi.mask_id, sizeof(std::int32_t),
                         hipMemcpyHostToDevice, im0.stream) != hipSuccess ||
          !core::compute::gemm::EmbedGather(
              emb_dev, static_cast<int>(target_token_embd.type), im0.d_tok,
              im0.d2_h, 1, H, im0.stream)) {
        if (error_msg != nullptr) {
          *error_msg = "dspark: mask EmbedGather failed";
        }
        return false;
      }
      kernels::RmsNormGamma(im0.d2_h, tok_norm, im0.d2_h, 1U, H, mi.rms_eps,
                            im0.stream);
      // Row 0 back to the anchor: EmbedGather wrote row 0 earlier; the mask
      // gather above clobbered d2_h only. Broadcast mask row to rows 1..7.
      for (std::uint32_t r = 1; r <= n_draft; ++r) {
        hipMemcpyAsync(im0.d2_x + static_cast<std::size_t>(r) * H, im0.d2_h,
                       H * sizeof(float), hipMemcpyDeviceToDevice, im0.stream);
      }
    }
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(mi.head_dim));
    std::vector<float> h_out(static_cast<std::size_t>(n_blk) * H);
    for (std::uint32_t l = 0; l < 5U; ++l) {
      const auto& ly = mi.d2_layers[l];
      kernels::RmsNormGamma(im0.d2_x, ly.attn_norm, im0.d2_h, n_blk, H,
                            mi.rms_eps, im0.stream);
      DsparkGemm(ly.attn_conv_proj, im0.d2_h, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_coef, n_blk, 576U, H,
                 im0.stream);
      hipLaunchKernelGGL(
          DflashDynConvKernel,
          dim3(static_cast<unsigned>(
              (static_cast<std::size_t>(n_blk) * H + 255U) / 256U)),
          dim3(256), 0, im0.stream, im0.d2_h, im0.d2_coef, ly.attn_conv_base, 0,
          im0.d2_y, n_blk, H);
      hipMemcpyAsync(im0.d2_h, im0.d2_y,
                     static_cast<std::size_t>(n_blk) * H * sizeof(float),
                     hipMemcpyDeviceToDevice, im0.stream);
      DsparkGemm(ly.attn_q, im0.d2_h, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_q, n_blk, QD, H,
                 im0.stream);
      DsparkGemm(ly.attn_k, im0.d2_h, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_k, n_blk, KVD, H,
                 im0.stream);
      DsparkGemm(ly.attn_v, im0.d2_h, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_v, n_blk, KVD, H,
                 im0.stream);
      {
        std::int32_t pos_copy = static_cast<std::int32_t>(anchor_pos);
        (void)hipMemcpyAsync(im0.d_tok, &pos_copy, sizeof(std::int32_t),
                             hipMemcpyHostToDevice, im0.stream);
      }
      hipLaunchKernelGGL(DflashQkNormRopeKernel,
                         dim3(n_blk, mi.q_heads + mi.kv_heads), dim3(64), 0,
                         im0.stream, im0.d2_q, im0.d2_k, ly.attn_q_norm,
                         ly.attn_k_norm, im0.d_tok, mi.rope_theta, mi.rms_eps,
                         mi.q_heads, mi.kv_heads);
      // Block self K/V: the roped F32 block keys/values cast into the F16
      // self cache the attention kernel reads (rows 0..n_blk-1). No second
      // norm/rope: DflashQkNormRopeKernel already applied both in place.
      hipLaunchKernelGGL(
          DflashSelfStoreKernel,
          dim3(static_cast<unsigned>(
              (static_cast<std::size_t>(n_blk) * KVD + 255U) / 256U)),
          dim3(256), 0, im0.stream, im0.d2_k, im0.d2_v, im0.k_self, im0.v_self,
          static_cast<std::size_t>(n_blk) * KVD);
      hipLaunchKernelGGL(DsparkBlockAttnKernel, dim3(n_blk, mi.q_heads),
                         dim3(32), 0, im0.stream, im0.d2_q, im0.k_ctx_cache[l],
                         im0.v_ctx_cache[l], im0.k_self, im0.v_self, im0.d2_o,
                         anchor_pos, n_blk, mi.window, im0.ctx_rows[l], mi.q_heads, mi.kv_heads,
                         attn_scale);
      (void)0;
      DsparkGemm(ly.attn_output, im0.d2_o, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_y, n_blk, H, QD,
                 im0.stream);
      hipLaunchKernelGGL(DflashConvAddNormKernel, dim3(n_blk), dim3(768), 0,
                         im0.stream, im0.d2_y, im0.d2_coef, ly.attn_conv_base,
                         im0.d2_x, ly.ffn_norm, im0.d2_h, mi.rms_eps, H);
      DsparkGemm(ly.ffn_conv_proj, im0.d2_h, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_coef, n_blk, 576U, H,
                 im0.stream);
      hipLaunchKernelGGL(
          DflashDynConvKernel,
          dim3(static_cast<unsigned>(
              (static_cast<std::size_t>(n_blk) * H + 255U) / 256U)),
          dim3(256), 0, im0.stream, im0.d2_h, im0.d2_coef, ly.ffn_conv_base, 0,
          im0.d2_y, n_blk, H);
      hipMemcpyAsync(im0.d2_h, im0.d2_y,
                     static_cast<std::size_t>(n_blk) * H * sizeof(float),
                     hipMemcpyDeviceToDevice, im0.stream);
      DsparkGemm(ly.ffn_gate, im0.d2_h, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_g, n_blk, FF, H,
                 im0.stream);
      DsparkGemm(ly.ffn_up, im0.d2_h, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_u, n_blk, FF, H,
                 im0.stream);
      hipLaunchKernelGGL(
          SwiGluMulKernel,
          dim3(static_cast<unsigned>(
              (static_cast<std::size_t>(n_blk) * FF + 255U) / 256U)),
          dim3(256), 0, im0.stream, im0.d2_g, im0.d2_u, im0.d2_g,
          static_cast<std::size_t>(n_blk) * FF);
      DsparkGemm(ly.ffn_down, im0.d2_g, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_y, n_blk, H, FF,
                 im0.stream);
      hipLaunchKernelGGL(
          DflashConvAddNormKernel, dim3(n_blk), dim3(768), 0, im0.stream,
          im0.d2_y, im0.d2_coef, ly.ffn_conv_base, im0.d2_x,
          (l == 4U ? mi.output_norm : mi.d2_layers[l + 1U].attn_norm), im0.d2_h,
          mi.rms_eps, H);
    }
    // Last layer's ConvAddNorm already wrote rms_norm(x)*output_norm into
    // d2_h (upstream: the final head/selector rows are exactly those rows).
    // Do NOT norm again: a second rms_norm(output_norm-rows) destroys the
    // logits scale the head expects.
    const void* out_dev = target_output.device != nullptr ? target_output.device
                                                          : target_output.data;
    const std::uint32_t vocab = im0.vocab_rows;
    core::compute::gemm::ConvertF32ToF16(im0.d2_h + H, im0.d_x16,
                                         static_cast<std::size_t>(n_draft) * H,
                                         im0.stream);
    if (core::compute::gemm::QuantGemmPrefill(
            out_dev, static_cast<int>(target_output.type), im0.d_x16,
            im0.d_logits, n_draft, vocab, H, im0.d_wdq, wdq_bytes,
            im0.stream) != ::mbufo::core::quant::Status::kOk) {
      if (error_msg != nullptr)
        *error_msg = "dspark: lm_head failed";
      return false;
    }
    core::compute::gemm::SoftCap(im0.d_logits, mi.softcap,
                                 static_cast<std::size_t>(n_draft) * vocab,
                                 im0.stream);
    // Selector (greedy): head logits -> GPU top-16 -> codebook transition walk.
    // Only the 16 candidate IDs per draft row are copied back for codebook
    // row gathering; values and IDs stay on device in d2_vals/d2_ids.
    {
      const std::uint32_t vocab = im0.vocab_rows;
      core::compute::gemm::Top16(im0.d_logits, im0.d2_topk_scratch, im0.d2_vals,
                                 im0.d2_ids, n_draft, vocab, vocab,
                                 im0.stream);
      // hid = sel_hidden @ h16(rows 1..n_draft) on device (F32 GEMM path)
      DsparkGemm(mi.sel_hidden, im0.d2_h + H, im0.d_x16, im0.d_wdq, wdq_bytes,
                 im0.d_preq, 256ULL * 1024ULL, im0.d2_hid, n_draft, 256U, H,
                 im0.stream);
      // Gather and dequantize codebook rows directly on device (zero D2H/H2D
      // round-trip and zero mid-round sync).
      const std::uint32_t n_cand = n_draft * 16U;
      hipLaunchKernelGGL(
          DflashGatherSelectSingleKernel, dim3(n_cand + 1U), dim3(128), 0,
          im0.stream, im0.d2_ids,
          static_cast<const std::uint8_t*>(mi.sel_succ.ptr),
          static_cast<const std::uint8_t*>(mi.sel_pred.ptr), anchor_token,
          mi.sel_vocab_rows, n_cand, im0.d2_succ, im0.d2_pred, im0.d2_panc);
      if (hipGetLastError() != hipSuccess) {
        if (error_msg != nullptr)
          *error_msg = "dspark: selector gather launch failed";
        return false;
      }
      DflashSelectSeq seq{};
      seq.vals = im0.d2_vals;
      seq.ids = im0.d2_ids;
      seq.hid = im0.d2_hid;
      seq.sf = im0.d2_succ;
      seq.pf = im0.d2_pred;
      seq.pa = im0.d2_panc;
      seq.tokens = im0.d_arg;
      seq.conf = im0.d2_h16f;
      seq.n = static_cast<int>(n_draft);
      seq.temperature = 0.0F;
      hipLaunchKernelGGL(DflashSelectKernel, dim3(1), dim3(256), 0, im0.stream,
                         mi.softcap, seq);
      if (hipGetLastError() != hipSuccess) {
        if (error_msg != nullptr)
          *error_msg = "dspark: selector launch failed";
        return false;
      }
      out_drafts->resize(n_draft);
      WaitStream(im0.stream);
      if (hipMemcpy(out_drafts->data(), im0.d_arg,
                    n_draft * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        if (error_msg != nullptr)
          *error_msg = "dspark: copy drafts failed";
        return false;
      }
    }
    return true;
  }
  if (n_draft == 0 || n_draft > DsparkModel::kMaxDraft) {
    if (error_msg != nullptr)
      *error_msg = "dspark: invalid n_draft";
    return false;
  }
  auto& im = *impl_;
  const auto& mi = im.model->impl();
  const std::uint32_t n_blk = 1U + n_draft;
  const std::uint32_t q_dim = mi.q_heads * mi.head_dim;
  const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
  const std::size_t wdq_bytes =
      static_cast<std::size_t>(mi.ff) * mi.hidden * 2ULL;

  if (!CheckHip(hipMemcpyAsync(im.d_tok, &anchor_token, sizeof(std::int32_t),
                               hipMemcpyHostToDevice, im.stream),
                error_msg, "copy anchor")) {
    return false;
  }
  if (!core::compute::gemm::EmbedGather(
          target_token_embd.device, static_cast<int>(target_token_embd.type),
          im.d_tok, im.d_x, 1, mi.hidden, im.stream)) {
    if (error_msg != nullptr)
      *error_msg = "dspark: EmbedGather failed";
    return false;
  }
  kernels::RmsNormGamma(im.d_x, mi.token_embd_norm, im.d_x, 1, mi.hidden,
                        mi.rms_eps, im.stream);
  hipLaunchKernelGGL(CopyMaskEmbdKernel,
                     dim3(n_draft, (mi.hidden + 255U) / 256U), dim3(256), 0,
                     im.stream, mi.mask_embd, im.d_x, n_draft, mi.hidden);

  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(mi.head_dim));
  for (std::uint32_t b = 0; b < DsparkModel::kNumLayers; ++b) {
    const auto& l = mi.layers[b];
    kernels::RmsNormGamma(im.d_x, l.attn_norm, im.d_xn, n_blk, mi.hidden,
                          mi.rms_eps, im.stream);
    DsparkGemm(l.attn_q, im.d_xn, im.d_x16, im.d_wdq, wdq_bytes, im.d_preq,
               256ULL * 1024ULL, im.d_q, n_blk, q_dim, mi.hidden, im.stream);
    DsparkGemm(l.attn_k, im.d_xn, im.d_x16, im.d_wdq, wdq_bytes, im.d_preq,
               256ULL * 1024ULL, im.d_k, n_blk, kv_dim, mi.hidden, im.stream);
    DsparkGemm(l.attn_v, im.d_xn, im.d_x16, im.d_wdq, wdq_bytes, im.d_preq,
               256ULL * 1024ULL, im.d_v, n_blk, kv_dim, mi.hidden, im.stream);
    hipLaunchKernelGGL(
        HeadRmsNormRopeF16StoreKernel, dim3(n_blk, mi.q_heads + mi.kv_heads),
        dim3(mi.head_dim >> 1), 0, im.stream, im.d_q, im.d_k, im.d_v,
        l.attn_q_norm, l.attn_k_norm, im.k_self, im.v_self, im.d_q, anchor_pos,
        mi.q_heads, mi.kv_heads, mi.head_dim, mi.rms_eps, mi.rope_theta);
    // Note: HeadRmsNormRopeF16StoreKernel wrote k_self/v_self at offset
    // `anchor_pos`! Pass k_self/v_self shifted by `-anchor_pos`? Easier: pass
    // `0` as start_pos for k_self/v_self? Wait: RoPE needs `anchor_pos + tok`,
    // while k_self/v_self index is `tok`! Wait: in
    // HeadRmsNormRopeF16StoreKernel, kv_off used `pos = start_pos + tok`. For
    // k_self/v_self (sized 8), `kv_off` MUST be `(tok * kv_heads + h) *
    // head_dim`! Let's fix that by passing `k_self - anchor_pos * kv_dim`? No,
    // separate param or `0`! (We'll fix HeadRmsNormRopeF16StoreKernel to use
    // `tok` for k_cache/v_cache below.)
    hipLaunchKernelGGL(DsparkBlockAttnKernel, dim3(n_blk, mi.q_heads), dim3(32),
                       0, im.stream, im.d_q, im.k_ctx_cache[b],
                       im.v_ctx_cache[b], im.k_self, im.v_self, im.d_attn,
                       anchor_pos, n_blk, l.sliding ? mi.window : 0U, im.ctx_rows[b],
                       mi.q_heads, mi.kv_heads, attn_scale);
    DsparkGemm(l.attn_output, im.d_attn, im.d_x16, im.d_wdq, wdq_bytes,
               im.d_preq, 256ULL * 1024ULL, im.d_proj, n_blk, mi.hidden, q_dim,
               im.stream);
    hipLaunchKernelGGL(AddResidualKernel,
                       dim3((n_blk * mi.hidden + 255U) / 256U), dim3(256), 0,
                       im.stream, im.d_x, im.d_proj,
                       static_cast<std::size_t>(n_blk) * mi.hidden);

    kernels::RmsNormGamma(im.d_x, l.ffn_norm, im.d_xn, n_blk, mi.hidden,
                          mi.rms_eps, im.stream);
    DsparkGemm(l.ffn_gate, im.d_xn, im.d_x16, im.d_wdq, wdq_bytes, im.d_preq,
               256ULL * 1024ULL, im.d_gate, n_blk, mi.ff, mi.hidden, im.stream);
    DsparkGemm(l.ffn_up, im.d_xn, im.d_x16, im.d_wdq, wdq_bytes, im.d_preq,
               256ULL * 1024ULL, im.d_up, n_blk, mi.ff, mi.hidden, im.stream);
    hipLaunchKernelGGL(SwiGluMulKernel, dim3((n_blk * mi.ff + 255U) / 256U),
                       dim3(256), 0, im.stream, im.d_gate, im.d_up, im.d_gate,
                       static_cast<std::size_t>(n_blk) * mi.ff);
    DsparkGemm(l.ffn_down, im.d_gate, im.d_x16, im.d_wdq, wdq_bytes, im.d_preq,
               256ULL * 1024ULL, im.d_proj, n_blk, mi.hidden, mi.ff, im.stream);
    hipLaunchKernelGGL(AddResidualKernel,
                       dim3((n_blk * mi.hidden + 255U) / 256U), dim3(256), 0,
                       im.stream, im.d_x, im.d_proj,
                       static_cast<std::size_t>(n_blk) * mi.hidden);
  }

  kernels::RmsNormGamma(im.d_x, mi.output_norm, im.d_xn, n_blk, mi.hidden,
                        mi.rms_eps, im.stream);
  // Project positions 1..n_draft via target lm_head. Prefer GemvDecode
  // (covers Q4_K/Q5_K/Q6_K/Q8_0 without requiring a full vocab dequant
  // scratch buffer) and fall back to QuantGemmPrefill for other formats.
  const void* out_dev = target_output.device != nullptr ? target_output.device
                                                        : target_output.data;
  if (core::compute::gemm::GemvDecode(
          out_dev, static_cast<int>(target_output.type), im.d_xn + mi.hidden,
          im.d_logits, n_draft, im.vocab_rows, mi.hidden, nullptr, 0,
          im.stream) != ::mbufo::core::quant::Status::kOk) {
    core::compute::gemm::ConvertF32ToF16(
        im.d_xn + mi.hidden, im.d_x16,
        static_cast<std::size_t>(n_draft) * mi.hidden, im.stream);
    if (core::compute::gemm::QuantGemmPrefill(
            out_dev, static_cast<int>(target_output.type), im.d_x16,
            im.d_logits, n_draft, im.vocab_rows, mi.hidden, im.d_wdq, wdq_bytes,
            im.stream) != ::mbufo::core::quant::Status::kOk) {
      if (error_msg != nullptr)
        *error_msg = "dspark: lm_head QuantGemmPrefill failed";
      return false;
    }
  }
  if (mi.has_markov) {
    if (!CheckHip(hipMemsetAsync(im.d_mk_state, 0,
                                 mi.markov_rank * sizeof(float), im.stream),
                  error_msg, "zero mk_state")) {
      return false;
    }
    const float* mk_ctx =
        im.d_markov_ctx +
        static_cast<std::size_t>(anchor_pos > 0 ? anchor_pos - 1U : 0U) *
            mi.hidden;
    const std::uint32_t z_dim = 2U * mi.markov_rank + 2U * mi.hidden;
    const std::uint32_t proj_dim = 3U * mi.markov_rank;
    auto* scratch =
        static_cast<core::compute::gemm::ArgmaxCandidate*>(im.d_arg_scratch);
    for (std::uint32_t k = 0; k < n_draft; ++k) {
      const std::int32_t* d_prev = (k == 0) ? im.d_tok : (im.d_arg + k - 1U);
      const float* h_k = im.d_xn + static_cast<std::size_t>(1U + k) * mi.hidden;
      float* lg_k = im.d_logits + static_cast<std::size_t>(k) * im.vocab_rows;
      hipLaunchKernelGGL(MarkovBuildZKernel, dim3((z_dim + 255U) / 256U),
                         dim3(256), 0, im.stream, im.d_mk_state, mi.markov_w1,
                         d_prev, h_k, mk_ctx, im.d_mk_z, mi.markov_rank,
                         mi.hidden, mi.markov_vocab);
      hipLaunchKernelGGL(JointProjBf16Kernel, dim3(proj_dim), dim3(128), 0,
                         im.stream, mi.joint_proj_w, mi.joint_proj_b, im.d_mk_z,
                         im.d_mk_proj, proj_dim, z_dim);
      hipLaunchKernelGGL(GruStepKernel, dim3((mi.markov_rank + 255U) / 256U),
                         dim3(256), 0, im.stream, im.d_mk_proj, im.d_mk_state,
                         im.d_mk_out, mi.markov_rank);
      hipLaunchKernelGGL(MarkovW2AddKernel, dim3((mi.markov_vocab + 31U) / 32U),
                         dim3(256), 0, im.stream, mi.markov_w2, mi.markov_w2_b,
                         im.d_mk_out, lg_k, mi.markov_vocab, mi.markov_rank);
      core::compute::gemm::SoftCap(lg_k, mi.softcap, mi.markov_vocab,
                                   im.stream);
      core::compute::gemm::Argmax(lg_k, scratch, im.d_arg + k, 1,
                                  mi.markov_vocab, im.stream);
    }
  } else {
    core::compute::gemm::Argmax(
        im.d_logits,
        static_cast<core::compute::gemm::ArgmaxCandidate*>(im.d_arg_scratch),
        im.d_arg, n_draft, im.vocab_rows, im.stream);
  }
  out_drafts->resize(n_draft);
  WaitStream(im.stream);
  if (!CheckHip(hipMemcpyAsync(out_drafts->data(), im.d_arg,
                               n_draft * sizeof(std::int32_t),
                               hipMemcpyDeviceToHost, im.stream),
                error_msg, "copy drafts") ||
      !CheckHip(hipStreamSynchronize(im.stream), error_msg, "sync drafts")) {
    return false;
  }
  return true;
}

namespace {
// Splits positions [first, end) into contiguous runs of a ring of `rows`:
// fn(device row, offset from first, count).
template<typename Fn>
bool ForEachCtxSpan(std::size_t first, std::size_t end, std::size_t rows,
                    Fn&& fn) {
  for (std::size_t p = first; p < end;) {
    const std::size_t row = p % rows;
    const std::size_t n = std::min(end - p, rows - row);
    if (!fn(row, p - first, n))
      return false;
    p += n;
  }
  return true;
}
}  // namespace

std::uint32_t DsparkSession::FirstContextRow(std::uint32_t layer,
                                             std::uint32_t pos) const noexcept {
  // Drafting at `pos` or later reads one window back.
  if (impl_->model->kind() != DsparkModel::Kind::kEagle3)
    return 0U;
  const std::uint32_t window = EagleWindow(impl_->model->impl(), layer);
  return pos > window ? pos - window : 0U;
}

std::size_t DsparkSession::SnapshotBytes(std::uint32_t pos) const noexcept {
  if (!impl_ || !impl_->model || pos == 0)
    return 0;
  const auto& mi = impl_->model->impl();
  const std::uint32_t clamped = std::min(pos, impl_->max_context);
  const std::size_t kv_dim =
      static_cast<std::size_t>(mi.kv_heads) * mi.head_dim;
  std::size_t total = 0;
  for (std::uint32_t i = 0; i < impl_->model->NumLayers(); ++i)
    total += 2ULL * (clamped - FirstContextRow(i, clamped)) * kv_dim *
             sizeof(std::uint16_t);
  if (impl_->d_markov_ctx != nullptr) {
    total += static_cast<std::size_t>(clamped) * mi.hidden * sizeof(float);
  }
  if (impl_->eagle_mk_slab != nullptr)
    total += static_cast<std::size_t>(impl_->eagle_mk_count) * mi.hidden *
             sizeof(float);
  return total;
}

bool DsparkSession::CopyFrontier(bool save, std::string* error_msg) {
  auto& im = *impl_;
  if (im.model->kind() != DsparkModel::Kind::kEagle3)
    return true;  // every position is kept
  const auto& mi = im.model->impl();
  const std::size_t row_bytes =
      static_cast<std::size_t>(mi.kv_heads) * mi.head_dim * sizeof(__half);
  const std::size_t slab_bytes = 8ULL * mi.hidden * sizeof(float);
  const auto alloc = [&](auto*& ptr, std::size_t bytes) {
    if (ptr != nullptr)
      return true;
    void* dev = nullptr;
    if (!CheckHip(hipMalloc(&dev, bytes), error_msg, "draft frontier"))
      return false;
    im.allocs.push_back(dev);
    ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(dev);
    return true;
  };
  const auto copy = [&](void* live, void* kept, std::size_t bytes) {
    return CheckHip(hipMemcpyAsync(save ? kept : live, save ? live : kept,
                                   bytes, hipMemcpyDeviceToDevice, im.stream),
                    error_msg, "draft frontier copy");
  };
  for (std::uint32_t i = 0; i < DsparkModel::kNumLayers; ++i) {
    if (im.ctx_rows[i] == im.max_context)
      continue;  // never wraps
    const std::size_t bytes = im.ctx_rows[i] * row_bytes;
    if (save && (!alloc(im.fr_k_ctx[i], bytes) || !alloc(im.fr_v_ctx[i], bytes)))
      return false;
    if (!copy(im.k_ctx_cache[i], im.fr_k_ctx[i], bytes) ||
        !copy(im.v_ctx_cache[i], im.fr_v_ctx[i], bytes))
      return false;
  }
  if (save && !alloc(im.fr_mk_slab, slab_bytes))
    return false;
  if (!copy(im.eagle_mk_slab, im.fr_mk_slab, slab_bytes))
    return false;
  if (save) {
    im.fr_mk_base = im.eagle_mk_base;
    im.fr_mk_count = im.eagle_mk_count;
    im.fr_ctx_valid = im.ctx_valid;
    im.fr_ctx_first = im.ctx_first;
  } else {
    im.eagle_mk_base = im.fr_mk_base;
    im.eagle_mk_count = im.fr_mk_count;
    im.ctx_valid = im.fr_ctx_valid;
    im.ctx_first = im.fr_ctx_first;
  }
  return true;
}

bool DsparkSession::MarkFrontier(std::string* error_msg) {
  return CopyFrontier(true, error_msg);
}

bool DsparkSession::RewindToFrontier(std::string* error_msg) {
  return CopyFrontier(false, error_msg);
}

bool DsparkSession::SaveSnapshot(std::uint32_t pos, Snapshot* out,
                                 std::string* error_msg) const {
  if (!impl_ || !impl_->model || out == nullptr) {
    if (error_msg)
      *error_msg = "dspark: invalid snapshot target";
    return false;
  }
  auto& im = *impl_;
  const auto& mi = im.model->impl();
  if (pos > im.max_context) {
    if (error_msg)
      *error_msg = "dspark: snapshot pos exceeds max_context";
    return false;
  }
  out->pos = pos;
  out->kv_dim = mi.kv_heads * mi.head_dim;
  out->hidden = mi.hidden;
  const std::size_t kv_elems = static_cast<std::size_t>(pos) * out->kv_dim;
  const std::size_t kv_bytes = kv_elems * sizeof(__half);
  const std::size_t mk_elems = (im.d_markov_ctx != nullptr)
                                   ? static_cast<std::size_t>(pos) * mi.hidden
                                   : 0;
  const std::size_t mk_bytes = mk_elems * sizeof(float);
  const std::size_t max_bytes = std::max(kv_bytes, mk_bytes);
  if (max_bytes > 0 && im.snap_copier == nullptr) {
    im.snap_copier = std::make_unique<mbufo::hip::PinnedCopier>(
        im.stream, std::min(max_bytes, std::size_t{16} << 20));
  }
  auto copy_d2h = [&](void* dst_vec_data, const void* src_dev,
                      std::size_t bytes, const char* what) -> bool {
    if (bytes == 0)
      return true;
    return CheckHip(im.snap_copier->ToHost(dst_vec_data, src_dev, bytes),
                    error_msg, what);
  };
  for (std::uint32_t i = 0; i < impl_->model->NumLayers(); ++i) {
    const std::size_t skip =
        static_cast<std::size_t>(FirstContextRow(i, pos)) * out->kv_dim;
    out->k_ctx[i].resize(kv_elems - skip);
    out->v_ctx[i].resize(kv_elems - skip);
    if (!ForEachCtxSpan(
            FirstContextRow(i, pos), pos, im.ctx_rows[i],
            [&](std::size_t row, std::size_t at, std::size_t rows) {
              const std::size_t dev = row * out->kv_dim;
              const std::size_t host = at * out->kv_dim;
              const std::size_t span = rows * out->kv_dim * sizeof(__half);
              return copy_d2h(out->k_ctx[i].data() + host,
                              im.k_ctx_cache[i] + dev, span,
                              "dspark snap k_ctx") &&
                     copy_d2h(out->v_ctx[i].data() + host,
                              im.v_ctx_cache[i] + dev, span,
                              "dspark snap v_ctx");
            })) {
      return false;
    }
  }
  if (im.d_markov_ctx != nullptr) {
    out->markov_ctx.resize(mk_elems);
    if (!copy_d2h(out->markov_ctx.data(), im.d_markov_ctx, mk_bytes,
                  "dspark snap markov_ctx")) {
      return false;
    }
  } else {
    out->markov_ctx.clear();
  }
  out->ctx_first = std::min(im.ctx_first, pos);
  out->ctx_valid = std::min(im.ctx_valid, pos);
  out->eagle_base = im.eagle_mk_base;
  out->eagle_count = im.eagle_mk_slab != nullptr ? im.eagle_mk_count : 0U;
  out->eagle_states.resize(static_cast<std::size_t>(out->eagle_count) *
                           mi.hidden);
  if (out->eagle_count != 0) {
    const std::size_t bytes = out->eagle_states.size() * sizeof(float);
    if (im.snap_copier == nullptr)
      im.snap_copier =
          std::make_unique<mbufo::hip::PinnedCopier>(im.stream, bytes);
    if (!copy_d2h(out->eagle_states.data(), im.eagle_mk_slab, bytes,
                  "dspark snap eagle states"))
      return false;
  }
  return true;
}

bool DsparkSession::RestoreSnapshot(const Snapshot& snap,
                                    std::string* error_msg) {
  if (!impl_ || !impl_->model) {
    if (error_msg)
      *error_msg = "dspark: uninitialized session";
    return false;
  }
  auto& im = *impl_;
  const auto& mi = im.model->impl();
  if (snap.pos > im.max_context || snap.kv_dim != mi.kv_heads * mi.head_dim ||
      snap.hidden != mi.hidden) {
    if (error_msg)
      *error_msg = "dspark: snapshot shape mismatch";
    return false;
  }
  const std::size_t kv_elems = static_cast<std::size_t>(snap.pos) * snap.kv_dim;
  for (std::uint32_t i = 0; i < impl_->model->NumLayers(); ++i) {
    const std::size_t skip =
        static_cast<std::size_t>(FirstContextRow(i, snap.pos)) * snap.kv_dim;
    const std::size_t elems = kv_elems - skip;
    if (snap.k_ctx[i].size() != elems || snap.v_ctx[i].size() != elems) {
      if (error_msg)
        *error_msg = "dspark: snapshot buffer size mismatch";
      return false;
    }
    if (!ForEachCtxSpan(
            FirstContextRow(i, snap.pos), snap.pos, im.ctx_rows[i],
            [&](std::size_t row, std::size_t at, std::size_t rows) {
              const std::size_t dev = row * snap.kv_dim;
              const std::size_t host = at * snap.kv_dim;
              const std::size_t span = rows * snap.kv_dim * sizeof(__half);
              return CheckHip(
                         hipMemcpyAsync(im.k_ctx_cache[i] + dev,
                                        snap.k_ctx[i].data() + host, span,
                                        hipMemcpyHostToDevice, im.stream),
                         error_msg, "dspark restore k_ctx") &&
                     CheckHip(
                         hipMemcpyAsync(im.v_ctx_cache[i] + dev,
                                        snap.v_ctx[i].data() + host, span,
                                        hipMemcpyHostToDevice, im.stream),
                         error_msg, "dspark restore v_ctx");
            })) {
      return false;
    }
  }
  if (im.d_markov_ctx != nullptr) {
    const std::size_t mk_elems = static_cast<std::size_t>(snap.pos) * mi.hidden;
    if (snap.markov_ctx.size() != mk_elems) {
      if (error_msg)
        *error_msg = "dspark: markov snapshot size mismatch";
      return false;
    }
    if (mk_elems > 0 &&
        !CheckHip(hipMemcpyAsync(im.d_markov_ctx, snap.markov_ctx.data(),
                                 mk_elems * sizeof(float),
                                 hipMemcpyHostToDevice, im.stream),
                  error_msg, "dspark restore markov_ctx")) {
      return false;
    }
  }
  if (im.eagle_mk_slab != nullptr) {
    if (snap.eagle_count > 8U ||
        snap.eagle_states.size() !=
            static_cast<std::size_t>(snap.eagle_count) * mi.hidden) {
      if (error_msg)
        *error_msg = "dspark: eagle state snapshot size mismatch";
      return false;
    }
    if (snap.eagle_count != 0 &&
        !CheckHip(hipMemcpyAsync(im.eagle_mk_slab, snap.eagle_states.data(),
                                 snap.eagle_states.size() * sizeof(float),
                                 hipMemcpyHostToDevice, im.stream),
                  error_msg, "dspark restore eagle states"))
      return false;
    im.eagle_mk_base = snap.eagle_base;
    im.eagle_mk_count = snap.eagle_count;
  }
  im.ctx_first = snap.ctx_first;
  im.ctx_valid = snap.ctx_valid;
  if (snap.pos > 0 && !CheckHip(hipStreamSynchronize(im.stream), error_msg,
                                "dspark restore sync")) {
    return false;
  }
  return true;
}

namespace {
// Matrix product for up to DsparkBatch::kMaxRows rows.
template<typename MatT>
[[nodiscard]] bool BatchGemm(const MatT& w, const float* x, __half* x16,
                             __half* wdq, std::size_t wdq_bytes, float* y,
                             std::uint32_t n, std::uint32_t m, std::uint32_t k,
                             hipStream_t stream) {
  namespace gemm = core::compute::gemm;
  // Tiles of the row-parallel product stay cheaper than the prefill path.
  std::uint32_t done = 0;
  while (done < n) {
    const std::uint32_t rows = std::min<std::uint32_t>(
        n - done, static_cast<std::uint32_t>(gemm::kQuantGemvMultiMaxTokens));
    if (!gemm::QuantGemvMulti(
            w.ptr, static_cast<int>(w.type),
            x + static_cast<std::size_t>(done) * k,
            y + static_cast<std::size_t>(done) * m, rows, m, k, stream))
      break;
    done += rows;
  }
  if (done == n)
    return true;
  gemm::ConvertF32ToF16(x, x16, static_cast<std::size_t>(n) * k, stream);
  return gemm::QuantGemmPrefill(w.ptr, static_cast<int>(w.type), x16, y, n, m,
                                k, wdq, wdq_bytes,
                                stream) == ::mbufo::core::quant::Status::kOk;
}

}  // namespace

struct DsparkBatch::Impl {
  static constexpr std::uint32_t kBlock = DsparkModel::kBlockSize;
  static constexpr std::uint32_t kDraft = DsparkModel::kMaxDraft;
  static constexpr std::uint32_t kRank = 256;
  static constexpr std::uint32_t kTop = 16;

  using Select = DflashBatchSelect;

  const DsparkModel* model{nullptr};
  std::uint32_t vocab{0};
  std::uint32_t usable_vocab{0};  // rows past it are padding
  std::vector<void*> allocs;
  float *x{nullptr}, *h{nullptr}, *q{nullptr}, *k{nullptr}, *v{nullptr},
      *o{nullptr}, *y{nullptr}, *g{nullptr}, *u{nullptr}, *coef{nullptr},
      *hid{nullptr}, *feats{nullptr}, *conf{nullptr}, *logits{nullptr};
  __half *x16{nullptr}, *wdq{nullptr}, *k_self{nullptr}, *v_self{nullptr};
  // Eagle3 batch drafting scratch (recurrent state per lane, per-step argmax).
  float* e_rec{nullptr};
  std::uint8_t* e_preq{nullptr};
  std::int32_t* e_arg{nullptr};
  core::compute::gemm::ArgmaxCandidate* e_arg_scratch{nullptr};
  core::compute::gemm::TopKCandidate* topk_scratch{nullptr};
  float* topk_vals{nullptr};
  std::int32_t* topk_ids{nullptr};
  std::size_t wdq_bytes{0};
  std::int32_t *tok{nullptr}, *pos{nullptr}, *out{nullptr};
  Select* select{nullptr};
  std::int32_t* host_chosen{nullptr};
  float* host_conf{nullptr};

  ~Impl() {
    for (void* p : allocs)
      (void)hipFree(p);
    if (host_chosen != nullptr)
      (void)hipHostFree(host_chosen);
    if (host_conf != nullptr)
      (void)hipHostFree(host_conf);
  }
};

DsparkBatch::~DsparkBatch() = default;

std::unique_ptr<DsparkBatch> DsparkBatch::Create(const DsparkModel& model,
                                                 std::uint32_t vocab_rows,
                                                 std::uint32_t usable_vocab,
                                                 std::string* error_msg) {
  const bool eagle = model.kind() == DsparkModel::Kind::kEagle3;
  if (!eagle &&
      (model.kind() != DsparkModel::Kind::kDflash2 ||
       model.impl().sel_pred.type != core::GgmlType::kQ4_K ||
       model.impl().sel_succ.type != core::GgmlType::kQ4_K)) {
    return nullptr;
  }
  auto batch = std::unique_ptr<DsparkBatch>(new DsparkBatch());
  batch->impl_ = std::make_unique<Impl>();
  Impl& im = *batch->impl_;
  im.model = &model;
  im.vocab = vocab_rows;
  im.usable_vocab = usable_vocab;
  const auto& mi = model.impl();
  const std::size_t hidden = mi.hidden;
  const std::size_t q_dim = mi.q_heads * mi.head_dim;
  const std::size_t kv_dim = mi.kv_heads * mi.head_dim;
  const auto alloc = [&](auto*& ptr, std::size_t count) {
    void* dev = nullptr;
    if (!CheckHip(hipMalloc(&dev, count * sizeof(*ptr)), error_msg,
                  "batch scratch"))
      return false;
    im.allocs.push_back(dev);
    ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(dev);
    return true;
  };
  im.wdq_bytes = std::max<std::size_t>(mi.ff, 4U * hidden) * hidden * 2U;
  const std::size_t x16_cols =
      std::max({static_cast<std::size_t>(mi.ff), q_dim, 4U * hidden});
  bool ok = alloc(im.x, kMaxRows * hidden) &&
            alloc(im.h, kMaxRows * hidden) &&
            alloc(im.q, kMaxRows * q_dim) && alloc(im.k, kMaxRows * kv_dim) &&
            alloc(im.v, kMaxRows * kv_dim) && alloc(im.o, kMaxRows * q_dim) &&
            alloc(im.y, kMaxRows * hidden) &&
            alloc(im.g, kMaxRows * static_cast<std::size_t>(mi.ff)) &&
            alloc(im.u, kMaxRows * static_cast<std::size_t>(mi.ff)) &&
            alloc(im.feats, kMaxRows * 4U * hidden) &&
            alloc(im.logits, kMaxRows * static_cast<std::size_t>(vocab_rows)) &&
            alloc(im.x16, kMaxRows * x16_cols) &&
            alloc(im.wdq, im.wdq_bytes / sizeof(__half)) &&
            alloc(im.k_self, kMaxRows * kv_dim) &&
            alloc(im.v_self, kMaxRows * kv_dim) &&
            alloc(im.tok, std::size_t{kMaxRows}) &&
            alloc(im.pos, std::size_t{kMaxLanes}) &&
            alloc(im.out, std::size_t{kMaxRows});
  if (ok && eagle) {
    ok = alloc(im.e_rec, kMaxLanes * hidden) &&
         alloc(im.e_preq, std::size_t{256ULL * 1024ULL}) &&
         alloc(im.e_arg, kMaxLanes * std::size_t{Impl::kDraft}) &&
         alloc(im.e_arg_scratch, kMaxLanes * std::size_t{64});
  } else if (ok) {
    ok = alloc(im.coef, kMaxRows * std::size_t{576}) &&
         alloc(im.hid, kMaxRows * std::size_t{Impl::kRank}) &&
         alloc(im.conf, std::size_t{kMaxRows}) &&
         alloc(im.select, std::size_t{kMaxLanes}) &&
         alloc(im.topk_scratch,
               kMaxRows * std::size_t{core::compute::gemm::kTopKMaxParts} *
                   std::size_t{Impl::kTop}) &&
         alloc(im.topk_vals, kMaxRows * std::size_t{Impl::kTop}) &&
         alloc(im.topk_ids, kMaxRows * std::size_t{Impl::kTop}) &&
         CheckHip(hipHostMalloc(&im.host_chosen,
                                kMaxRows * sizeof(std::int32_t), 0),
                  error_msg, "batch host chosen") &&
         CheckHip(hipHostMalloc(&im.host_conf, kMaxRows * sizeof(float), 0),
                  error_msg, "batch host conf");
  }
  if (!ok)
    return nullptr;
  return batch;
}

bool DsparkBatch::CaptureContext(
    const std::array<const float*, DsparkModel::kNumTargetLayers>& target_h,
    std::span<const Capture> lanes, hipStream_t stream,
    std::string* error_msg) {
  Impl& im = *impl_;
  const auto& mi = im.model->impl();
  if (im.model->kind() == DsparkModel::Kind::kEagle3) {
    // Eagle3 merged capture: per-lane 4-tap fuse into the shared feature
    // rows, one batched K/V projection for every lane, then per-lane F16
    // stores into each session's ctx cache (plus the markov slab tail).
    const std::uint32_t H = mi.hidden;
    const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
    std::uint32_t rows = 0;
    std::array<std::uint32_t, kMaxLanes> row_off{};
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      const Capture& lane = lanes[i];
      if (lane.session == nullptr || lane.row > kMaxRows ||
          rows + lane.n > kMaxRows) {
        if (error_msg != nullptr)
          *error_msg = "eagle3 batch: invalid capture lane";
        return false;
      }
      auto& s = *lane.session->impl_;
      if (s.model->kind() != DsparkModel::Kind::kEagle3 ||
          s.eagle_mk_slab == nullptr) {
        if (error_msg != nullptr)
          *error_msg = "eagle3 batch: lane is not an eagle3 session";
        return false;
      }
      row_off[i] = rows;
      rows += lane.n;
    }
    if (rows == 0)
      return true;
    bool ok = true;
    for (std::uint32_t b = 0; b < DsparkModel::kNumLayers; ++b) {
      const auto& l = mi.layers[b];
      for (std::size_t i = 0; i < lanes.size(); ++i) {
        const Capture& lane = lanes[i];
        if (lane.n == 0)
          continue;
        const std::size_t tok_off =
            static_cast<std::size_t>(lane.row) * H;
        hipLaunchKernelGGL(
            EagleFuseMixNormKernel, dim3(lane.n), dim3(256), 0, stream,
            target_h[0] + tok_off, target_h[1] + tok_off,
            target_h[2] + tok_off, target_h[3] + tok_off, l.ctx_mix,
            l.ctx_norm, im.feats + static_cast<std::size_t>(row_off[i]) * H,
            H, mi.rms_eps);
      }
      DsparkGemm(l.attn_k_ctx, im.feats, im.x16, im.wdq, im.wdq_bytes,
                 im.e_preq, 256ULL * 1024ULL, im.k, rows, kv_dim, H, stream);
      ok = ok && hipGetLastError() == hipSuccess;
      DsparkGemm(l.attn_v_ctx, im.feats, im.x16, im.wdq, im.wdq_bytes,
                 im.e_preq, 256ULL * 1024ULL, im.v, rows, kv_dim, H, stream);
      ok = ok && hipGetLastError() == hipSuccess;
      for (std::size_t i = 0; i < lanes.size(); ++i) {
        const Capture& lane = lanes[i];
        if (lane.n == 0)
          continue;
        auto& s = *lane.session->impl_;
        hipLaunchKernelGGL(
            StoreCtxKvF16Kernel, dim3(lane.n, mi.kv_heads),
            dim3(mi.head_dim >> 1), 0, stream,
            im.k + static_cast<std::size_t>(row_off[i]) * kv_dim,
            im.v + static_cast<std::size_t>(row_off[i]) * kv_dim,
            l.attn_k_ctx_norm, l.attn_v_ctx_norm, s.k_ctx_cache[b],
            s.v_ctx_cache[b], lane.pos, s.ctx_rows[b], mi.kv_heads, mi.head_dim,
            mi.rms_eps, mi.rope_theta);
      }
    }
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      const Capture& lane = lanes[i];
      auto& s = *lane.session->impl_;
      if (lane.n != 0) {
        const std::uint32_t keep = std::min<std::uint32_t>(lane.n, 8U);
        const std::uint32_t keep_off = lane.n - keep;
        const std::size_t keep_tok_off =
            (static_cast<std::size_t>(lane.row) + keep_off) * H;
        hipLaunchKernelGGL(
            EagleFuseMixNormKernel, dim3(keep), dim3(256), 0, stream,
            target_h[0] + keep_tok_off, target_h[1] + keep_tok_off,
            target_h[2] + keep_tok_off, target_h[3] + keep_tok_off,
            mi.markov_ctx_mix, mi.markov_ctx_norm, s.eagle_mk_slab, H,
            mi.rms_eps);
        s.eagle_mk_base = lane.pos + keep_off;
        s.eagle_mk_count = keep;
        if (lane.pos > s.ctx_valid || lane.pos < s.ctx_first)
          s.ctx_first = lane.pos;
        s.ctx_valid = lane.pos + lane.n;
      }
    }
    if (!ok) {
      if (error_msg != nullptr)
        *error_msg = "eagle3 batch: context projection";
      return false;
    }
    return CheckHip(hipGetLastError(), error_msg, "eagle3 batch capture");
  }
  const std::size_t hidden = mi.hidden;
  const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
  std::uint32_t rows = 0;
  const std::size_t row_bytes = hidden * sizeof(float);
  for (const Capture& lane : lanes) {
    if (rows + lane.n > kMaxRows) {
      if (error_msg != nullptr)
        *error_msg = "inkling-dspark: too many context rows";
      return false;
    }
    for (std::size_t l = 0; l < DsparkModel::kNumTargetLayers; ++l) {
      if (!CheckHip(
              hipMemcpy2DAsync(im.feats + (rows * 4U + l) * hidden,
                               4U * row_bytes, target_h[l] + lane.row * hidden,
                               row_bytes, row_bytes, lane.n,
                               hipMemcpyDeviceToDevice, stream),
              error_msg, "gather target features")) {
        return false;
      }
    }
    rows += lane.n;
  }
  if (rows == 0)
    return true;
  bool ok = BatchGemm(mi.fc, im.feats, im.x16, im.wdq, im.wdq_bytes, im.h, rows,
                      mi.hidden, 4U * mi.hidden, stream);
  kernels::RmsNormGamma(im.h, mi.enc_norm, im.h, rows, mi.hidden, mi.rms_eps,
                        stream);
  for (std::uint32_t l = 0; l < 5U; ++l) {
    const auto& ly = mi.d2_layers[l];
    ok = ok &&
         BatchGemm(ly.attn_k, im.h, im.x16, im.wdq, im.wdq_bytes, im.k, rows,
                   kv_dim, mi.hidden, stream) &&
         BatchGemm(ly.attn_v, im.h, im.x16, im.wdq, im.wdq_bytes, im.v, rows,
                   kv_dim, mi.hidden, stream);
    std::size_t row = 0;
    for (const Capture& lane : lanes) {
      auto& s = *lane.session->impl_;
      hipLaunchKernelGGL(StoreCtxKvF16Kernel, dim3(lane.n, mi.kv_heads),
                         dim3(mi.head_dim >> 1), 0, stream, im.k + row * kv_dim,
                         im.v + row * kv_dim, ly.attn_k_norm, nullptr,
                         s.k_ctx_cache[l], s.v_ctx_cache[l], lane.pos, s.ctx_rows[l],
                         mi.kv_heads, mi.head_dim, mi.rms_eps, mi.rope_theta);
      row += lane.n;
    }
  }
  if (!ok) {
    if (error_msg != nullptr)
      *error_msg = "inkling-dspark: context projection";
    return false;
  }
  for (const Capture& lane : lanes) {
    auto& s = *lane.session->impl_;
    if (lane.pos > s.ctx_valid || lane.pos < s.ctx_first)
      s.ctx_first = lane.pos;
    s.ctx_valid = lane.pos + lane.n;
  }
  return CheckHip(hipGetLastError(), error_msg, "capture context");
}

bool DsparkBatch::DraftBlocks(std::span<Draft> lanes,
                              const TensorRef& target_token_embd,
                              const TensorRef& target_output,
                              const TensorRef& target_token_embd_norm,
                              hipStream_t stream, std::string* error_msg) {
  Impl& im = *impl_;
  const auto& mi = im.model->impl();
  const auto fail = [&](const char* what) {
    if (error_msg != nullptr)
      *error_msg = std::string("inkling-dspark: ") + what;
    return false;
  };
  constexpr std::uint32_t kBlock = Impl::kBlock;
  constexpr std::uint32_t kDraft = Impl::kDraft;
  constexpr std::uint32_t kTop = Impl::kTop;
  constexpr std::uint32_t kRank = Impl::kRank;
  const auto count = static_cast<std::uint32_t>(lanes.size());
  if (count == 0 || count > kMaxLanes)
    return fail("invalid draft lane count");
  if (im.model->kind() == DsparkModel::Kind::kEagle3) {
    // Eagle3 merged drafting: the recurrent step loop runs once for all
    // lanes (weights read once per step), with per-lane RoPE/self-KV
    // stores, per-lane ctx attention and per-lane recurrent state.
    // Every lane proposes the full kMaxDraft block; the caller truncates
    // to its planned lengths (confidence stays 1: eagle has no selector).
    constexpr std::uint32_t kEagleDraft = Impl::kDraft;
    const std::uint32_t H = mi.hidden;
    const std::uint32_t q_dim = mi.q_heads * mi.head_dim;
    const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
    if (mi.eagle_d2t == nullptr || mi.eagle_vocab_draft == 0 ||
        im.e_rec == nullptr || im.e_preq == nullptr ||
        im.e_arg == nullptr || im.e_arg_scratch == nullptr) {
      return fail("eagle3 batch: model/session state incomplete");
    }
    for (std::uint32_t i = 0; i < count; ++i) {
      if (lanes[i].session == nullptr ||
          lanes[i].session->impl_->model->kind() !=
              DsparkModel::Kind::kEagle3 ||
          lanes[i].session->impl_->eagle_mk_slab == nullptr) {
        return fail("eagle3 batch: lane is not an eagle3 session");
      }
      lanes[i].confidence.fill(1.0F);
    }
    std::array<std::int32_t, kMaxLanes> anchors{};
    for (std::uint32_t i = 0; i < count; ++i)
      anchors[i] = lanes[i].anchor_token;
    if (!CheckHip(hipMemcpyAsync(im.tok, anchors.data(),
                                 count * sizeof(std::int32_t),
                                 hipMemcpyHostToDevice, stream),
                  error_msg, "eagle3 batch copy anchors")) {
      return false;
    }
    const void* emb_dev = target_token_embd.device != nullptr
                              ? target_token_embd.device
                              : target_token_embd.data;
    if (!core::compute::gemm::EmbedGather(
            emb_dev, static_cast<int>(target_token_embd.type), im.tok, im.x,
            count, H, stream)) {
      return fail("eagle3 batch: anchor embedding");
    }
    // Step-0 recurrent states from each lane's markov slab tail row.
    for (std::uint32_t i = 0; i < count; ++i) {
      auto& s = *lanes[i].session->impl_;
      const std::uint32_t want_pos =
          lanes[i].anchor_pos > 0 ? (lanes[i].anchor_pos - 1U) : 0U;
      const std::uint32_t slab_idx =
          (s.eagle_mk_count > 0 && want_pos >= s.eagle_mk_base &&
           want_pos < s.eagle_mk_base + s.eagle_mk_count)
              ? (want_pos - s.eagle_mk_base)
              : (s.eagle_mk_count > 0 ? s.eagle_mk_count - 1U : 0U);
      if (!CheckHip(
              hipMemcpyAsync(im.e_rec + static_cast<std::size_t>(i) * H,
                             s.eagle_mk_slab +
                                 static_cast<std::size_t>(slab_idx) * H,
                             H * sizeof(float), hipMemcpyDeviceToDevice,
                             stream),
              error_msg, "eagle3 batch copy rec state")) {
        return false;
      }
    }
    const float attn_scale =
        1.0F / std::sqrt(static_cast<float>(mi.head_dim));
    bool ok = true;
    const auto project = [&](const auto& w, const float* in, float* out,
                             std::uint32_t m, std::uint32_t k) {
      // DsparkGemm (not BatchGemm): the eagle NF4 mats need its GemvDecode
      // multi-row path; BatchGemm's prefill fallback rejects them.
      DsparkGemm(w, in, im.x16, im.wdq, im.wdq_bytes, im.e_preq,
                 256ULL * 1024ULL, out, count, m, k, stream);
      ok = ok && hipGetLastError() == hipSuccess;
    };
    for (std::uint32_t step = 0; step < kEagleDraft; ++step) {
      kernels::RmsNormGamma(im.x, mi.token_embd_norm, im.h, count, H,
                            mi.rms_eps, stream);
      for (std::uint32_t i = 0; i < count; ++i) {
        hipLaunchKernelGGL(
            EagleStepAddKernel, dim3((H + 255U) / 256U), dim3(256), 0, stream,
            im.h + static_cast<std::size_t>(i) * H, mi.eagle_step_bias,
            im.e_rec + static_cast<std::size_t>(i) * H,
            im.x + static_cast<std::size_t>(i) * H, H);
      }
      for (std::uint32_t b = 0; b < DsparkModel::kNumLayers; ++b) {
        const auto& l = mi.layers[b];
        kernels::RmsNormGamma(im.x, l.attn_norm, im.h, count, H, mi.rms_eps,
                              stream);
        project(l.attn_q, im.h, im.q, q_dim, H);
        project(l.attn_k, im.h, im.k, kv_dim, H);
        project(l.attn_v, im.h, im.v, kv_dim, H);
        for (std::uint32_t i = 0; i < count; ++i) {
          auto& s = *lanes[i].session->impl_;
          hipLaunchKernelGGL(
              HeadRmsNormRopeF16StoreKernel,
              dim3(1U, mi.q_heads + mi.kv_heads), dim3(mi.head_dim >> 1), 0,
              stream, im.q + static_cast<std::size_t>(i) * q_dim,
              im.k + static_cast<std::size_t>(i) * kv_dim,
              im.v + static_cast<std::size_t>(i) * kv_dim, l.attn_q_norm,
              l.attn_k_norm,
              s.eagle_k_self[b] + static_cast<std::size_t>(step) * kv_dim,
              s.eagle_v_self[b] + static_cast<std::size_t>(step) * kv_dim,
              im.q + static_cast<std::size_t>(i) * q_dim,
              lanes[i].anchor_pos + step, mi.q_heads, mi.kv_heads,
              mi.head_dim, mi.rms_eps, mi.rope_theta);
          hipLaunchKernelGGL(
              DsparkBlockAttnKernel, dim3(1U, mi.q_heads), dim3(32), 0, stream,
              im.q + static_cast<std::size_t>(i) * q_dim, s.k_ctx_cache[b],
              s.v_ctx_cache[b], s.eagle_k_self[b], s.eagle_v_self[b],
              im.o + static_cast<std::size_t>(i) * q_dim, lanes[i].anchor_pos,
              step + 1U, l.sliding ? mi.window : kEagleGlobalWindow, s.ctx_rows[b], mi.q_heads,
              mi.kv_heads, attn_scale);
        }
        project(l.attn_output, im.o, im.feats, H, q_dim);
        hipLaunchKernelGGL(
            AddResidualKernel, dim3((static_cast<std::size_t>(count) * H + 255U) / 256U),
            dim3(256), 0, stream, im.x, im.feats,
            static_cast<std::size_t>(count) * H);
        kernels::RmsNormGamma(im.x, l.ffn_norm, im.h, count, H, mi.rms_eps,
                              stream);
        project(l.ffn_gate, im.h, im.g, mi.ff, H);
        project(l.ffn_up, im.h, im.u, mi.ff, H);
        hipLaunchKernelGGL(
            SwiGluMulKernel,
            dim3((static_cast<std::size_t>(count) * mi.ff + 255U) / 256U),
            dim3(256), 0, stream, im.g, im.u, im.g,
            static_cast<std::size_t>(count) * mi.ff);
        project(l.ffn_down, im.g, im.feats, H, mi.ff);
        hipLaunchKernelGGL(
            AddResidualKernel, dim3((static_cast<std::size_t>(count) * H + 255U) / 256U),
            dim3(256), 0, stream, im.x, im.feats,
            static_cast<std::size_t>(count) * H);
      }
      kernels::RmsNormGamma(im.x, mi.eagle_rec_norm, im.e_rec, count, H,
                            mi.rms_eps, stream);
      kernels::RmsNormGamma(im.x, mi.output_norm, im.h, count, H, mi.rms_eps,
                            stream);
      project(mi.eagle_output, im.h, im.logits, mi.eagle_vocab_draft, H);
      core::compute::gemm::SoftCap(im.logits, mi.softcap,
                                   static_cast<std::size_t>(count) *
                                       mi.eagle_vocab_draft,
                                   stream);
      core::compute::gemm::Argmax(
          im.logits, im.e_arg_scratch, im.e_arg + step * count, count,
          mi.eagle_vocab_draft, stream);
      if (step + 1U < kEagleDraft) {
        if (!core::compute::gemm::EmbedGather(
                mi.eagle_draft_embd.ptr,
                static_cast<int>(mi.eagle_draft_embd.type),
                im.e_arg + step * count, im.x, count, H, stream)) {
          return fail("eagle3 batch: draft embedding");
        }
      }
    }
    if (!ok)
      return fail("eagle3 batch: projection");
    std::vector<std::int32_t> host_arg(
        static_cast<std::size_t>(count) * kEagleDraft);
    if (!CheckHip(hipMemcpyAsync(host_arg.data(), im.e_arg,
                                 host_arg.size() * sizeof(std::int32_t),
                                 hipMemcpyDeviceToHost, stream),
                  error_msg, "eagle3 batch copy drafts") ||
        !CheckHip(hipStreamSynchronize(stream), error_msg,
                  "eagle3 batch sync drafts")) {
      return false;
    }
    for (std::uint32_t i = 0; i < count; ++i) {
      for (std::uint32_t step = 0; step < kEagleDraft; ++step) {
        const std::int32_t restricted_id =
            host_arg[static_cast<std::size_t>(step) * count + i];
        lanes[i].tokens[step] =
            (restricted_id >= 0 &&
             static_cast<std::uint32_t>(restricted_id) <
                 mi.eagle_vocab_draft)
                ? mi.eagle_d2t_host[static_cast<std::size_t>(restricted_id)]
                : 0;
      }
    }
    return true;
  }
  const std::uint32_t rows = count * kBlock;
  const std::uint32_t hidden = mi.hidden;
  const std::uint32_t q_dim = mi.q_heads * mi.head_dim;
  const std::uint32_t kv_dim = mi.kv_heads * mi.head_dim;
  const auto device = [](const TensorRef& t) {
    return t.device != nullptr ? t.device : t.data;
  };

  std::array<std::int32_t, kMaxRows> tokens;
  std::array<std::int32_t, kMaxLanes> positions{};
  tokens.fill(mi.mask_id);
  for (std::uint32_t i = 0; i < count; ++i) {
    tokens[i * kBlock] = lanes[i].anchor_token;
    positions[i] = static_cast<std::int32_t>(lanes[i].anchor_pos);
  }
  if (!CheckHip(
          hipMemcpyAsync(im.tok, tokens.data(), rows * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream),
          error_msg, "copy block tokens") ||
      !CheckHip(hipMemcpyAsync(im.pos, positions.data(),
                               count * sizeof(std::int32_t),
                               hipMemcpyHostToDevice, stream),
                error_msg, "copy block positions")) {
    return false;
  }
  if (!core::compute::gemm::EmbedGather(
          device(target_token_embd), static_cast<int>(target_token_embd.type),
          im.tok, im.x, rows, hidden, stream))
    return fail("block embedding");
  kernels::RmsNormGamma(
      im.x, static_cast<const float*>(device(target_token_embd_norm)), im.x,
      rows, hidden, mi.rms_eps, stream);

  bool ok = true;
  const auto project = [&](const auto& w, const float* in, float* out,
                           std::uint32_t m, std::uint32_t k) {
    ok = ok && BatchGemm(w, in, im.x16, im.wdq, im.wdq_bytes, out, rows, m, k,
                         stream);
  };
  const auto blocks = [](std::size_t total) {
    return dim3(static_cast<unsigned>((total + 255U) / 256U));
  };
  const auto conv = [&](const float* base) {
    hipLaunchKernelGGL(DflashDynConvKernel,
                       blocks(static_cast<std::size_t>(rows) * hidden),
                       dim3(256), 0, stream, im.h, im.coef, base, 0, im.y, rows,
                       hidden);
  };
  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(mi.head_dim));
  kernels::RmsNormGamma(im.x, mi.d2_layers[0].attn_norm, im.h, rows, hidden,
                        mi.rms_eps, stream);
  for (std::uint32_t l = 0; l < 5U; ++l) {
    const auto& ly = mi.d2_layers[l];
    project(ly.attn_conv_proj, im.h, im.coef, 576U, hidden);
    conv(ly.attn_conv_base);
    project(ly.attn_q, im.y, im.q, q_dim, hidden);
    project(ly.attn_k, im.y, im.k, kv_dim, hidden);
    project(ly.attn_v, im.y, im.v, kv_dim, hidden);
    for (std::uint32_t i = 0; i < count; ++i) {
      const std::size_t row = static_cast<std::size_t>(i) * kBlock;
      hipLaunchKernelGGL(DflashQkNormRopeKernel,
                         dim3(kBlock, mi.q_heads + mi.kv_heads), dim3(64), 0,
                         stream, im.q + row * q_dim, im.k + row * kv_dim,
                         ly.attn_q_norm, ly.attn_k_norm, im.pos + i,
                         mi.rope_theta, mi.rms_eps, mi.q_heads, mi.kv_heads);
    }
    hipLaunchKernelGGL(DflashSelfStoreKernel,
                       blocks(static_cast<std::size_t>(rows) * kv_dim),
                       dim3(256), 0, stream, im.k, im.v, im.k_self, im.v_self,
                       static_cast<std::size_t>(rows) * kv_dim);
    for (std::uint32_t i = 0; i < count; ++i) {
      const std::size_t row = static_cast<std::size_t>(i) * kBlock;
      const auto& s = *lanes[i].session->impl_;
      hipLaunchKernelGGL(DsparkBlockAttnKernel, dim3(kBlock, mi.q_heads),
                         dim3(32), 0, stream, im.q + row * q_dim,
                         s.k_ctx_cache[l], s.v_ctx_cache[l],
                         im.k_self + row * kv_dim, im.v_self + row * kv_dim,
                         im.o + row * q_dim, lanes[i].anchor_pos, kBlock,
                         mi.window, s.ctx_rows[l], mi.q_heads, mi.kv_heads, attn_scale);
    }
    project(ly.attn_output, im.o, im.y, hidden, q_dim);
    hipLaunchKernelGGL(DflashConvAddNormKernel, dim3(rows), dim3(768), 0,
                       stream, im.y, im.coef, ly.attn_conv_base, im.x,
                       ly.ffn_norm, im.h, mi.rms_eps, hidden);
    project(ly.ffn_conv_proj, im.h, im.coef, 576U, hidden);
    conv(ly.ffn_conv_base);
    project(ly.ffn_gate, im.y, im.g, mi.ff, hidden);
    project(ly.ffn_up, im.y, im.u, mi.ff, hidden);
    hipLaunchKernelGGL(SwiGluMulKernel,
                       blocks(static_cast<std::size_t>(rows) * mi.ff),
                       dim3(256), 0, stream, im.g, im.u, im.g,
                       static_cast<std::size_t>(rows) * mi.ff);
    project(ly.ffn_down, im.g, im.y, hidden, mi.ff);
    hipLaunchKernelGGL(
        DflashConvAddNormKernel, dim3(rows), dim3(768), 0, stream, im.y,
        im.coef, ly.ffn_conv_base, im.x,
        l == 4U ? mi.output_norm : mi.d2_layers[l + 1U].attn_norm, im.h,
        mi.rms_eps, hidden);
  }
  // Rows 1..7 of every block are proposals; the head runs on those only.
  for (std::uint32_t i = 0; i < count; ++i) {
    if (!CheckHip(
            hipMemcpyAsync(im.y + static_cast<std::size_t>(i) * kDraft * hidden,
                           im.h + (static_cast<std::size_t>(i) * kBlock + 1U) *
                                      hidden,
                           static_cast<std::size_t>(kDraft) * hidden *
                               sizeof(float),
                           hipMemcpyDeviceToDevice, stream),
            error_msg, "gather draft rows"))
      return false;
  }
  const std::uint32_t drafts = count * kDraft;
  struct {
    const void* ptr;
    core::GgmlType type;
  } const head{device(target_output), target_output.type};
  ok = ok &&
       BatchGemm(head, im.y, im.x16, im.wdq, im.wdq_bytes, im.logits, drafts,
                 im.vocab, hidden, stream) &&
       BatchGemm(mi.sel_hidden, im.y, im.x16, im.wdq, im.wdq_bytes, im.hid,
                 drafts, kRank, hidden, stream);
  if (!ok)
    return fail("block projection");
  core::compute::gemm::SoftCap(im.logits, mi.softcap,
                               static_cast<std::size_t>(drafts) * im.vocab,
                               stream);
  core::compute::gemm::Top16(im.logits, im.topk_scratch, im.topk_vals,
                             im.topk_ids, drafts, im.usable_vocab, im.vocab,
                             stream);
  DflashBatchAnchors anchors{};
  for (std::uint32_t i = 0; i < count; ++i)
    anchors.id[i] = lanes[i].anchor_token;
  hipLaunchKernelGGL(
      DflashGatherSelectBatchKernel,
      dim3(count * (kDraft * kTop + 1U)), dim3(128), 0, stream, im.topk_vals,
      im.topk_ids, static_cast<const std::uint8_t*>(mi.sel_succ.ptr),
      static_cast<const std::uint8_t*>(mi.sel_pred.ptr), anchors,
      mi.sel_vocab_rows, im.select);
  if (!CheckHip(hipGetLastError(), error_msg, "selector gather launch"))
    return false;
  for (std::uint32_t i = 0; i < count; ++i) {
    Impl::Select& sel = im.select[i];
    DflashSelectSeq seq{};
    seq.vals = sel.vals;
    seq.ids = sel.ids;
    seq.hid = im.hid + static_cast<std::size_t>(i) * kDraft * kRank;
    seq.sf = sel.succ;
    seq.pf = sel.pred;
    seq.pa = sel.anchor;
    seq.tokens = im.out + static_cast<std::size_t>(i) * kDraft;
    seq.conf = im.conf + static_cast<std::size_t>(i) * kDraft;
    seq.n = static_cast<int>(kDraft);
    hipLaunchKernelGGL(DflashSelectKernel, dim3(1), dim3(256), 0, stream,
                       mi.softcap, seq);
  }
  if (!CheckHip(hipMemcpyAsync(im.host_chosen, im.out,
                               drafts * sizeof(std::int32_t),
                               hipMemcpyDeviceToHost, stream),
                error_msg, "copy drafts") ||
      !CheckHip(hipMemcpyAsync(im.host_conf, im.conf,
                               drafts * sizeof(float), hipMemcpyDeviceToHost,
                               stream),
                error_msg, "copy draft confidence"))
    return false;
  WaitStream(stream);
  if (!CheckHip(hipStreamSynchronize(stream), error_msg, "sync drafts"))
    return false;
  for (std::uint32_t i = 0; i < count; ++i) {
    std::copy_n(im.host_chosen + i * kDraft, kDraft, lanes[i].tokens.begin());
    std::copy_n(im.host_conf + i * kDraft, kDraft,
                lanes[i].confidence.begin());
  }
  return true;
}

}  // namespace mbufo::models::inkling
