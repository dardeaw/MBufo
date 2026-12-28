#include "src/models/flint/kernels/kernels.hpp"

#include <cmath>
#include <cstring>

namespace mbufo::models::flint::kernels {
namespace {

struct Q80Blk {
  __half d;
  std::int8_t qs[32];
};
static_assert(sizeof(Q80Blk) == 34, "Q80Blk must be 34 bytes");

struct Q81Blk {
  __half2 ds;
  std::int8_t qs[32];
};
static_assert(sizeof(Q81Blk) == 36, "Q81Blk must be 36 bytes");

__device__ __forceinline__ int Dp4aS8(int a, int b, int c) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__) || \
    defined(__gfx1152__) || defined(__gfx1153__) || defined(__gfx1200__) || \
    defined(__gfx1201__)
  return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
  const std::int8_t* va = reinterpret_cast<const std::int8_t*>(&a);
  const std::int8_t* vb = reinterpret_cast<const std::int8_t*>(&b);
  return c + va[0] * vb[0] + va[1] * vb[1] + va[2] * vb[2] + va[3] * vb[3];
#endif
}

__device__ __forceinline__ float WarpSum32(float x) {
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    x += __shfl_xor(x, off, 32);
  }
  return x;
}

__device__ __forceinline__ float DotQ80Q81Row16B(const Q80Blk* wb,
                                                const Q81Blk* xb, int bpr,
                                                int half, int lane_blk) {
  float sum = 0.0F;
  for (int kbx = lane_blk; kbx < bpr; kbx += 16) {
    const Q80Blk* b = wb + kbx;
    const Q81Blk* u = xb + kbx;
    int4 v4, u4;
    __builtin_memcpy(&v4, b->qs + half * 16, sizeof(int4));
    __builtin_memcpy(&u4, u->qs + half * 16, sizeof(int4));
    int si = Dp4aS8(v4.x, u4.x, 0);
    si = Dp4aS8(v4.y, u4.y, si);
    si = Dp4aS8(v4.z, u4.z, si);
    si = Dp4aS8(v4.w, u4.w, si);
    sum += __half2float(b->d) * __half2float(__low2half(u->ds)) *
           static_cast<float>(si);
  }
  return WarpSum32(sum);
}

__global__ void __launch_bounds__(256) Q80DecodeTriple16BKernel(
    const void* __restrict__ w0, const void* __restrict__ w1,
    const void* __restrict__ w2, const Q81Blk* __restrict__ input,
    float* __restrict__ out0, float* __restrict__ out1,
    float* __restrict__ out2, std::uint32_t k, std::uint32_t r0,
    std::uint32_t r1, std::uint32_t r2) {
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t row = blockIdx.x * 8u + wave;
  if (row >= r0 + r1 + r2) return;
  const void* w = w0;
  float* out = out0;
  std::uint32_t rrow = row;
  if (row >= r0 + r1) {
    w = w2;
    out = out2;
    rrow = row - r0 - r1;
  } else if (row >= r0) {
    w = w1;
    out = out1;
    rrow = row - r0;
  }
  const int bpr = static_cast<int>(k >> 5);
  const Q80Blk* wb =
      static_cast<const Q80Blk*>(w) + static_cast<std::size_t>(rrow) * bpr;
  const float sum = DotQ80Q81Row16B(wb, input, bpr, lane & 1u, lane >> 1);
  if (lane == 0u) out[rrow] = sum;
}

__global__ void __launch_bounds__(256) Q80DecodeAdd16BKernel(
    const void* __restrict__ w, const Q81Blk* __restrict__ input,
    float* __restrict__ inout, std::uint32_t k, std::uint32_t rows) {
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t row = blockIdx.x * 8u + wave;
  if (row >= rows) return;
  const int bpr = static_cast<int>(k >> 5);
  const Q80Blk* wb =
      static_cast<const Q80Blk*>(w) + static_cast<std::size_t>(row) * bpr;
  const float sum = DotQ80Q81Row16B(wb, input, bpr, lane & 1u, lane >> 1);
  if (lane == 0u) inout[row] += sum;
}

__global__ void __launch_bounds__(128) Q80DecodeGated16BKernel(
    const void* __restrict__ up_w, const void* __restrict__ gate_w,
    const Q81Blk* __restrict__ input, float* __restrict__ out,
    std::uint32_t k, std::uint32_t rows) {
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t row = blockIdx.x * 4u + wave;
  if (row >= rows) return;
  const int bpr = static_cast<int>(k >> 5);
  const std::size_t row_off = static_cast<std::size_t>(row) * bpr;
  const Q80Blk* ub = static_cast<const Q80Blk*>(up_w) + row_off;
  const Q80Blk* gb = static_cast<const Q80Blk*>(gate_w) + row_off;
  const int half = static_cast<int>(lane & 1u);
  float sum_u = 0.0F;
  float sum_g = 0.0F;
  for (int kbx = static_cast<int>(lane >> 1); kbx < bpr; kbx += 16) {
    const Q80Blk* bu = ub + kbx;
    const Q80Blk* bg = gb + kbx;
    const Q81Blk* x = input + kbx;
    int4 uv, gv, xv;
    __builtin_memcpy(&uv, bu->qs + half * 16, sizeof(int4));
    __builtin_memcpy(&gv, bg->qs + half * 16, sizeof(int4));
    __builtin_memcpy(&xv, x->qs + half * 16, sizeof(int4));
    int su = Dp4aS8(uv.x, xv.x, 0);
    su = Dp4aS8(uv.y, xv.y, su);
    su = Dp4aS8(uv.z, xv.z, su);
    su = Dp4aS8(uv.w, xv.w, su);
    int sg = Dp4aS8(gv.x, xv.x, 0);
    sg = Dp4aS8(gv.y, xv.y, sg);
    sg = Dp4aS8(gv.z, xv.z, sg);
    sg = Dp4aS8(gv.w, xv.w, sg);
    const float dx = __half2float(__low2half(x->ds));
    sum_u += __half2float(bu->d) * dx * static_cast<float>(su);
    sum_g += __half2float(bg->d) * dx * static_cast<float>(sg);
  }
  sum_u = WarpSum32(sum_u);
  sum_g = WarpSum32(sum_g);
  if (lane == 0u) out[row] = sum_u * (sum_g / (1.0F + expf(-sum_g)));
}

// Single-launch F16 router GEMV + SigmoidTopK for n==1, m==256.
// 16 blocks x 256 threads (8 warps, 2 rows/warp = 16 rows/block).
// Last block resets *counter=0 and runs warp-parallel top-K over L2-fresh logits.
__global__ void __launch_bounds__(256) F16RouterFused256Kernel(
    const __half* __restrict__ w, const float* __restrict__ x,
    float* __restrict__ logits, std::int32_t* __restrict__ ids,
    float* __restrict__ weights, std::uint32_t* __restrict__ counter,
    std::uint32_t top_k, std::uint32_t k, bool norm_topk, float scale) {
  extern __shared__ float s_x[];
  const std::uint32_t k4 = k >> 2;
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  for (std::uint32_t i = threadIdx.x; i < k4; i += 256u) {
    sx4[i] = x4[i];
  }
  __syncthreads();

  const std::uint32_t warp = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t r0 = blockIdx.x * 16u + warp * 2u;
  const std::uint32_t k8 = k >> 3;
  const uint4* w0 = reinterpret_cast<const uint4*>(
      w + static_cast<std::size_t>(r0) * k);
  const uint4* w1 = reinterpret_cast<const uint4*>(
      w + static_cast<std::size_t>(r0 + 1u) * k);
  float acc0 = 0.0F;
  float acc1 = 0.0F;
  for (std::uint32_t c = lane; c < k8; c += 32u) {
    const uint4 u0 = w0[c];
    const uint4 u1 = w1[c];
    const __half2* h0 = reinterpret_cast<const __half2*>(&u0);
    const __half2* h1 = reinterpret_cast<const __half2*>(&u1);
    const float4 xa = sx4[c * 2u];
    const float4 xb = sx4[c * 2u + 1u];
    const float2 a0 = __half22float2(h0[0]);
    const float2 a1 = __half22float2(h0[1]);
    const float2 a2 = __half22float2(h0[2]);
    const float2 a3 = __half22float2(h0[3]);
    acc0 = fmaf(a0.x, xa.x, fmaf(a0.y, xa.y, acc0));
    acc0 = fmaf(a1.x, xa.z, fmaf(a1.y, xa.w, acc0));
    acc0 = fmaf(a2.x, xb.x, fmaf(a2.y, xb.y, acc0));
    acc0 = fmaf(a3.x, xb.z, fmaf(a3.y, xb.w, acc0));
    const float2 b0 = __half22float2(h1[0]);
    const float2 b1 = __half22float2(h1[1]);
    const float2 b2 = __half22float2(h1[2]);
    const float2 b3 = __half22float2(h1[3]);
    acc1 = fmaf(b0.x, xa.x, fmaf(b0.y, xa.y, acc1));
    acc1 = fmaf(b1.x, xa.z, fmaf(b1.y, xa.w, acc1));
    acc1 = fmaf(b2.x, xb.x, fmaf(b2.y, xb.y, acc1));
    acc1 = fmaf(b3.x, xb.z, fmaf(b3.y, xb.w, acc1));
  }
  acc0 = WarpSum32(acc0);
  acc1 = WarpSum32(acc1);
  if (lane == 0u) {
    logits[r0] = acc0;
    logits[r0 + 1u] = acc1;
  }
  __syncthreads();
  __shared__ bool s_last;
  if (threadIdx.x == 0u) {
    __threadfence();
    const std::uint32_t done = __hip_atomic_fetch_add(
        counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
    s_last = (done == gridDim.x - 1u);
    if (s_last) {
      __hip_atomic_store(counter, 0u, __ATOMIC_RELEASE,
                         __HIP_MEMORY_SCOPE_AGENT);
    }
  }
  __syncthreads();
  if (!s_last || warp != 0u) return;

  float probs[8];
  int idxs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t e = lane + static_cast<std::uint32_t>(i) * 32u;
    const unsigned bits = __hip_atomic_load(
        reinterpret_cast<const unsigned*>(&logits[e]), __ATOMIC_ACQUIRE,
        __HIP_MEMORY_SCOPE_AGENT);
    const float v = __builtin_bit_cast(float, bits);
    probs[i] = 1.0F / (1.0F + expf(-v));
    idxs[i] = static_cast<int>(e);
  }
  float sum = 0.0F;
  float top_p[16];
  int top_i[16];
  for (std::uint32_t t = 0; t < top_k; ++t) {
    float best_p = -1e30F;
    int best_e = 0x7fffffff;
    int best_slot = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      if (probs[i] > best_p || (probs[i] == best_p && idxs[i] < best_e)) {
        best_p = probs[i];
        best_e = idxs[i];
        best_slot = i;
      }
    }
    float wp = best_p;
    int we = best_e;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float op = __shfl_xor(wp, off, 32);
      const int oe = __shfl_xor(we, off, 32);
      if (op > wp || (op == wp && oe < we)) {
        wp = op;
        we = oe;
      }
    }
    if (best_slot >= 0 && idxs[best_slot] == we) probs[best_slot] = -1e30F;
    top_p[t] = wp;
    top_i[t] = we;
    sum += wp;
  }
  if (lane == 0u) {
    const float inv = (norm_topk && sum > 0.0F) ? (1.0F / sum) : 1.0F;
    for (std::uint32_t t = 0; t < top_k; ++t) {
      ids[t] = top_i[t];
      weights[t] = top_p[t] * inv * scale;
    }
  }
}

__device__ __forceinline__ void DecodeScaleMinK4(const unsigned (&sw)[3], int j,
                                                 float& sc, float& mn) {
  auto byte = [&](int i) -> unsigned {
    return (sw[i >> 2] >> (8 * (i & 3))) & 0xFFu;
  };
  if (j < 4) {
    sc = static_cast<float>(byte(j) & 63u);
    mn = static_cast<float>(byte(j + 4) & 63u);
  } else {
    sc = static_cast<float>((byte(j + 4) & 0xFu) | ((byte(j - 4) >> 6) << 4));
    mn = static_cast<float>((byte(j + 4) >> 4) | ((byte(j) >> 6) << 4));
  }
}

__device__ __forceinline__ float DotQ4KGroup64(const std::uint8_t* blk, int g,
                                               const float* xg) {
  const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
  const float d = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(hdr.x & 0xFFFFu)));
  const float dmin = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(hdr.x >> 16)));
  const unsigned sw[3] = {hdr.y, hdr.z, hdr.w};
  float sc0, mn0, sc1, mn1;
  DecodeScaleMinK4(sw, 2 * g, sc0, mn0);
  DecodeScaleMinK4(sw, 2 * g + 1, sc1, mn1);
  const float s0 = d * sc0, m0 = dmin * mn0;
  const float s1 = d * sc1, m1 = dmin * mn1;
  const uint4 q0 = *reinterpret_cast<const uint4*>(blk + 16 + g * 32);
  const uint4 q1 = *reinterpret_cast<const uint4*>(blk + 16 + g * 32 + 16);
  const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  float a0 = 0.0F, a1 = 0.0F;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const unsigned word = qw[w];
    const float4 xl = *reinterpret_cast<const float4*>(xg + w * 4);
    const float4 xh = *reinterpret_cast<const float4*>(xg + 32 + w * 4);
    a0 = fmaf(s0 * static_cast<float>(word & 0xFu) - m0, xl.x, a0);
    a1 = fmaf(s1 * static_cast<float>((word >> 4) & 0xFu) - m1, xh.x, a1);
    a0 = fmaf(s0 * static_cast<float>((word >> 8) & 0xFu) - m0, xl.y, a0);
    a1 = fmaf(s1 * static_cast<float>((word >> 12) & 0xFu) - m1, xh.y, a1);
    a0 = fmaf(s0 * static_cast<float>((word >> 16) & 0xFu) - m0, xl.z, a0);
    a1 = fmaf(s1 * static_cast<float>((word >> 20) & 0xFu) - m1, xh.z, a1);
    a0 = fmaf(s0 * static_cast<float>((word >> 24) & 0xFu) - m0, xl.w, a0);
    a1 = fmaf(s1 * static_cast<float>((word >> 28) & 0xFu) - m1, xh.w, a1);
  }
  return a0 + a1;
}

// Warp-per-row Q4_K Gate+Up+SwiGLU for hidden==2048 (8 superblocks x 4 groups = 32 lanes).
// 8 warps/block -> 8 rows/block -> grid (expert_ff/8, top_k) = (64, 6) = 384 blocks!
// Check: layer 14 fallback doesn't hit this kernel; only Q4_K gate/up + Q5_K down.
__global__ void __launch_bounds__(256) MoeDecodeGateUpQ4K2048Kernel(
    const std::uint8_t* __restrict__ gate_w,
    const std::uint8_t* __restrict__ up_w, const float* __restrict__ x,
    const std::int32_t* __restrict__ ids, float* __restrict__ act,
    std::uint32_t expert_ff) {
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t expert = ids[slot];
  if (expert < 0) return;

  __shared__ __attribute__((aligned(16))) float s_x[2048];
  const float4* x4 = reinterpret_cast<const float4*>(x);
  float4* sx4 = reinterpret_cast<float4*>(s_x);
  sx4[threadIdx.x] = x4[threadIdx.x];
  sx4[threadIdx.x + 256u] = x4[threadIdx.x + 256u];
  __syncthreads();

  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t row = blockIdx.x * 8u + wave;
  if (row >= expert_ff) return;

  const std::size_t rb = 8u * 144u;
  const std::size_t base =
      (static_cast<std::size_t>(expert) * expert_ff + row) * rb;
  const int sb = static_cast<int>(lane >> 2);
  const int g = static_cast<int>(lane & 3u);
  const float* xg = s_x + sb * 256 + g * 64;
  float gv = DotQ4KGroup64(gate_w + base + sb * 144, g, xg);
  float uv = DotQ4KGroup64(up_w + base + sb * 144, g, xg);
  gv = WarpSum32(gv);
  uv = WarpSum32(uv);
  if (lane == 0u) {
    act[static_cast<std::size_t>(slot) * expert_ff + row] =
        (gv / (1.0F + expf(-gv))) * uv;
  }
}

__device__ __forceinline__ float DotQ5KGroup64(const std::uint8_t* blk, int g,
                                               const float* xg) {
  const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
  const float d = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(hdr.x & 0xFFFFu)));
  const float dmin = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(hdr.x >> 16)));
  const unsigned sw[3] = {hdr.y, hdr.z, hdr.w};
  const int j0 = 2 * g, j1 = 2 * g + 1;
  float sc0, mn0, sc1, mn1;
  DecodeScaleMinK4(sw, j0, sc0, mn0);
  DecodeScaleMinK4(sw, j1, sc1, mn1);
  const float s0 = d * sc0, m0 = dmin * mn0;
  const float s1 = d * sc1, m1 = dmin * mn1;
  const uint4 h0 = *reinterpret_cast<const uint4*>(blk + 16);
  const uint4 h1 = *reinterpret_cast<const uint4*>(blk + 32);
  const uint4 q0 = *reinterpret_cast<const uint4*>(blk + 48 + g * 32);
  const uint4 q1 = *reinterpret_cast<const uint4*>(blk + 48 + g * 32 + 16);
  const unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
  const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
  float a0 = 0.0F, a1 = 0.0F;
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const unsigned qword = qw[w];
    const unsigned hword = hw[w];
    const float4 xl = *reinterpret_cast<const float4*>(xg + w * 4);
    const float4 xh = *reinterpret_cast<const float4*>(xg + 32 + w * 4);
    const unsigned lo0 = ((qword >> 0) & 0xFu) | (((hword >> (0 + j0)) & 1u) << 4);
    const unsigned hi0 = ((qword >> 4) & 0xFu) | (((hword >> (0 + j1)) & 1u) << 4);
    const unsigned lo1 = ((qword >> 8) & 0xFu) | (((hword >> (8 + j0)) & 1u) << 4);
    const unsigned hi1 = ((qword >> 12) & 0xFu) | (((hword >> (8 + j1)) & 1u) << 4);
    const unsigned lo2 = ((qword >> 16) & 0xFu) | (((hword >> (16 + j0)) & 1u) << 4);
    const unsigned hi2 = ((qword >> 20) & 0xFu) | (((hword >> (16 + j1)) & 1u) << 4);
    const unsigned lo3 = ((qword >> 24) & 0xFu) | (((hword >> (24 + j0)) & 1u) << 4);
    const unsigned hi3 = ((qword >> 28) & 0xFu) | (((hword >> (24 + j1)) & 1u) << 4);
    a0 = fmaf(s0 * static_cast<float>(lo0) - m0, xl.x, a0);
    a1 = fmaf(s1 * static_cast<float>(hi0) - m1, xh.x, a1);
    a0 = fmaf(s0 * static_cast<float>(lo1) - m0, xl.y, a0);
    a1 = fmaf(s1 * static_cast<float>(hi1) - m1, xh.y, a1);
    a0 = fmaf(s0 * static_cast<float>(lo2) - m0, xl.z, a0);
    a1 = fmaf(s1 * static_cast<float>(hi2) - m1, xh.z, a1);
    a0 = fmaf(s0 * static_cast<float>(lo3) - m0, xl.w, a0);
    a1 = fmaf(s1 * static_cast<float>(hi3) - m1, xh.w, a1);
  }
  return a0 + a1;
}

// 8-lanes-per-row Q5_K down projection for expert_ff==512 (2 superblocks x 4 groups = 8 lanes).
// 4 rows/warp x 8 warps = 32 rows/block -> grid (hidden/32, top_k) = (64, 6) = 384 blocks!
__global__ void __launch_bounds__(256) MoeDecodeDownQ5K512Kernel(
    const std::uint8_t* __restrict__ down_w, const float* __restrict__ act,
    const std::int32_t* __restrict__ ids, float* __restrict__ down_e,
    std::uint32_t hidden) {
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t expert = ids[slot];
  if (expert < 0) return;

  __shared__ __attribute__((aligned(16))) float s_a[512];
  const float4* a4 =
      reinterpret_cast<const float4*>(act + static_cast<std::size_t>(slot) * 512u);
  if (threadIdx.x < 128u) {
    reinterpret_cast<float4*>(s_a)[threadIdx.x] = a4[threadIdx.x];
  }
  __syncthreads();

  const std::uint32_t row = blockIdx.x * 32u + (threadIdx.x >> 3);
  if (row >= hidden) return;
  const int lane8 = static_cast<int>(threadIdx.x & 7u);
  const int sb = lane8 >> 2;
  const int g = lane8 & 3;
  const std::size_t rb = 2u * 176u;
  const std::uint8_t* blk =
      down_w + (static_cast<std::size_t>(expert) * hidden + row) * rb + sb * 176;
  float acc = DotQ5KGroup64(blk, g, s_a + sb * 256 + g * 64);
#pragma unroll
  for (int off = 4; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off, 32);
  }
  if (lane8 == 0) {
    down_e[static_cast<std::size_t>(slot) * hidden + row] = acc;
  }
}

struct UniqueExpertEntry {
  std::int32_t expert;
  std::uint32_t count;
  std::uint8_t tok[8];
  std::uint8_t slot[8];
};

__global__ void __launch_bounds__(256) BuildUniqueExpertsKernel(
    const std::int32_t* __restrict__ ids, std::uint32_t slots,
    std::uint32_t top_k, std::uint32_t n_experts,
    UniqueExpertEntry* __restrict__ out, std::uint32_t* __restrict__ d_n) {
  __shared__ std::int32_t s_ids[64];
  __shared__ std::uint32_t s_cnt;
  if (threadIdx.x == 0u) s_cnt = 0u;
  if (threadIdx.x < slots) s_ids[threadIdx.x] = ids[threadIdx.x];
  __syncthreads();
  if (threadIdx.x < n_experts) {
    const std::int32_t e = static_cast<std::int32_t>(threadIdx.x);
    std::uint32_t c = 0u;
    std::uint8_t toks[8] = {};
    std::uint8_t sls[8] = {};
    for (std::uint32_t s = 0u; s < slots; ++s) {
      if (s_ids[s] == e && c < 8u) {
        toks[c] = static_cast<std::uint8_t>(s / top_k);
        sls[c] = static_cast<std::uint8_t>(s);
        ++c;
      }
    }
    if (c > 0u) {
      const std::uint32_t idx = atomicAdd(&s_cnt, 1u);
      UniqueExpertEntry ue;
      ue.expert = e;
      ue.count = c;
      for (std::uint32_t i = 0u; i < 8u; ++i) {
        ue.tok[i] = toks[i];
        ue.slot[i] = sls[i];
      }
      out[idx] = ue;
    }
  }
  __syncthreads();
  if (threadIdx.x == 0u) *d_n = s_cnt;
}

__global__ void __launch_bounds__(256) MoeVerifyGateUpQ4KUniqueKernel(
    const std::uint8_t* __restrict__ gate_w,
    const std::uint8_t* __restrict__ up_w, const float* __restrict__ x,
    const UniqueExpertEntry* __restrict__ unique,
    const std::uint32_t* __restrict__ d_n_unique, float* __restrict__ act,
    std::uint32_t expert_ff) {
  const std::uint32_t u = blockIdx.y;
  if (u >= *d_n_unique) return;
  const UniqueExpertEntry ue = unique[u];
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t row = blockIdx.x * 8u + wave;
  if (row >= expert_ff) return;

  const int sb = static_cast<int>(lane >> 2);
  const int g = static_cast<int>(lane & 3u);
  const std::size_t rb = 8u * 144u;
  const std::size_t off =
      (static_cast<std::size_t>(ue.expert) * expert_ff + row) * rb + sb * 144;
  const std::uint8_t* gblk = gate_w + off;
  const std::uint8_t* ublk = up_w + off;

  // Load gate & up Q4_K weights ONCE into registers.
  const uint4 ghdr = *reinterpret_cast<const uint4*>(gblk);
  const uint4 gq0 = *reinterpret_cast<const uint4*>(gblk + 16 + g * 32);
  const uint4 gq1 = *reinterpret_cast<const uint4*>(gblk + 16 + g * 32 + 16);
  const uint4 uhdr = *reinterpret_cast<const uint4*>(ublk);
  const uint4 uq0 = *reinterpret_cast<const uint4*>(ublk + 16 + g * 32);
  const uint4 uq1 = *reinterpret_cast<const uint4*>(ublk + 16 + g * 32 + 16);

  const float gd = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(ghdr.x & 0xFFFFu)));
  const float gdm = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(ghdr.x >> 16)));
  const unsigned gsw[3] = {ghdr.y, ghdr.z, ghdr.w};
  float gsc0, gmn0, gsc1, gmn1;
  DecodeScaleMinK4(gsw, 2 * g, gsc0, gmn0);
  DecodeScaleMinK4(gsw, 2 * g + 1, gsc1, gmn1);
  const float gs0 = gd * gsc0, gm0 = gdm * gmn0;
  const float gs1 = gd * gsc1, gm1 = gdm * gmn1;

  const float ud = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(uhdr.x & 0xFFFFu)));
  const float udm = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(uhdr.x >> 16)));
  const unsigned usw[3] = {uhdr.y, uhdr.z, uhdr.w};
  float usc0, umn0, usc1, umn1;
  DecodeScaleMinK4(usw, 2 * g, usc0, umn0);
  DecodeScaleMinK4(usw, 2 * g + 1, usc1, umn1);
  const float us0 = ud * usc0, um0 = udm * umn0;
  const float us1 = ud * usc1, um1 = udm * umn1;

  const unsigned gqw[8] = {gq0.x, gq0.y, gq0.z, gq0.w,
                           gq1.x, gq1.y, gq1.z, gq1.w};
  const unsigned uqw[8] = {uq0.x, uq0.y, uq0.z, uq0.w,
                           uq1.x, uq1.y, uq1.z, uq1.w};

  const int x_off = sb * 256 + g * 64;
  float ga[8] = {};
  float ua[8] = {};
  if (ue.count == 1u) {
    const float* xbase = x + static_cast<std::size_t>(ue.tok[0]) * 2048u + x_off;
    float g0 = 0.0F, u0 = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const unsigned gw = gqw[w];
      const unsigned uw = uqw[w];
      const float4 xl = *reinterpret_cast<const float4*>(xbase + w * 4);
      const float4 xh = *reinterpret_cast<const float4*>(xbase + 32 + w * 4);
      g0 = fmaf(gs0 * static_cast<float>(gw & 0xFu) - gm0, xl.x, g0);
      g0 = fmaf(gs1 * static_cast<float>((gw >> 4) & 0xFu) - gm1, xh.x, g0);
      g0 = fmaf(gs0 * static_cast<float>((gw >> 8) & 0xFu) - gm0, xl.y, g0);
      g0 = fmaf(gs1 * static_cast<float>((gw >> 12) & 0xFu) - gm1, xh.y, g0);
      g0 = fmaf(gs0 * static_cast<float>((gw >> 16) & 0xFu) - gm0, xl.z, g0);
      g0 = fmaf(gs1 * static_cast<float>((gw >> 20) & 0xFu) - gm1, xh.z, g0);
      g0 = fmaf(gs0 * static_cast<float>((gw >> 24) & 0xFu) - gm0, xl.w, g0);
      g0 = fmaf(gs1 * static_cast<float>((gw >> 28) & 0xFu) - gm1, xh.w, g0);
      u0 = fmaf(us0 * static_cast<float>(uw & 0xFu) - um0, xl.x, u0);
      u0 = fmaf(us1 * static_cast<float>((uw >> 4) & 0xFu) - um1, xh.x, u0);
      u0 = fmaf(us0 * static_cast<float>((uw >> 8) & 0xFu) - um0, xl.y, u0);
      u0 = fmaf(us1 * static_cast<float>((uw >> 12) & 0xFu) - um1, xh.y, u0);
      u0 = fmaf(us0 * static_cast<float>((uw >> 16) & 0xFu) - um0, xl.z, u0);
      u0 = fmaf(us1 * static_cast<float>((uw >> 20) & 0xFu) - um1, xh.z, u0);
      u0 = fmaf(us0 * static_cast<float>((uw >> 24) & 0xFu) - um0, xl.w, u0);
      u0 = fmaf(us1 * static_cast<float>((uw >> 28) & 0xFu) - um1, xh.w, u0);
    }
    const float gv = WarpSum32(g0);
    const float uv = WarpSum32(u0);
    if (lane == 0u) {
      act[static_cast<std::size_t>(ue.slot[0]) * expert_ff + row] =
          (gv / (1.0F + __expf(-gv))) * uv;
    }
    return;
  }
  if (ue.count == 2u) {
    const float* x0b = x + static_cast<std::size_t>(ue.tok[0]) * 2048u + x_off;
    const float* x1b = x + static_cast<std::size_t>(ue.tok[1]) * 2048u + x_off;
    float g0 = 0.0F, u0 = 0.0F, g1 = 0.0F, u1 = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const unsigned gw = gqw[w];
      const unsigned uw = uqw[w];
      const float gl0 = gs0 * static_cast<float>(gw & 0xFu) - gm0;
      const float gh0 = gs1 * static_cast<float>((gw >> 4) & 0xFu) - gm1;
      const float gl1 = gs0 * static_cast<float>((gw >> 8) & 0xFu) - gm0;
      const float gh1 = gs1 * static_cast<float>((gw >> 12) & 0xFu) - gm1;
      const float gl2 = gs0 * static_cast<float>((gw >> 16) & 0xFu) - gm0;
      const float gh2 = gs1 * static_cast<float>((gw >> 20) & 0xFu) - gm1;
      const float gl3 = gs0 * static_cast<float>((gw >> 24) & 0xFu) - gm0;
      const float gh3 = gs1 * static_cast<float>((gw >> 28) & 0xFu) - gm1;
      const float ul0 = us0 * static_cast<float>(uw & 0xFu) - um0;
      const float uh0 = us1 * static_cast<float>((uw >> 4) & 0xFu) - um1;
      const float ul1 = us0 * static_cast<float>((uw >> 8) & 0xFu) - um0;
      const float uh1 = us1 * static_cast<float>((uw >> 12) & 0xFu) - um1;
      const float ul2 = us0 * static_cast<float>((uw >> 16) & 0xFu) - um0;
      const float uh2 = us1 * static_cast<float>((uw >> 20) & 0xFu) - um1;
      const float ul3 = us0 * static_cast<float>((uw >> 24) & 0xFu) - um0;
      const float uh3 = us1 * static_cast<float>((uw >> 28) & 0xFu) - um1;
      const float4 xl0 = *reinterpret_cast<const float4*>(x0b + w * 4);
      const float4 xh0 = *reinterpret_cast<const float4*>(x0b + 32 + w * 4);
      const float4 xl1 = *reinterpret_cast<const float4*>(x1b + w * 4);
      const float4 xh1 = *reinterpret_cast<const float4*>(x1b + 32 + w * 4);
      g0 = fmaf(gl0, xl0.x, fmaf(gl1, xl0.y, fmaf(gl2, xl0.z, fmaf(gl3, xl0.w, g0))));
      g0 = fmaf(gh0, xh0.x, fmaf(gh1, xh0.y, fmaf(gh2, xh0.z, fmaf(gh3, xh0.w, g0))));
      u0 = fmaf(ul0, xl0.x, fmaf(ul1, xl0.y, fmaf(ul2, xl0.z, fmaf(ul3, xl0.w, u0))));
      u0 = fmaf(uh0, xh0.x, fmaf(uh1, xh0.y, fmaf(uh2, xh0.z, fmaf(uh3, xh0.w, u0))));
      g1 = fmaf(gl0, xl1.x, fmaf(gl1, xl1.y, fmaf(gl2, xl1.z, fmaf(gl3, xl1.w, g1))));
      g1 = fmaf(gh0, xh1.x, fmaf(gh1, xh1.y, fmaf(gh2, xh1.z, fmaf(gh3, xh1.w, g1))));
      u1 = fmaf(ul0, xl1.x, fmaf(ul1, xl1.y, fmaf(ul2, xl1.z, fmaf(ul3, xl1.w, u1))));
      u1 = fmaf(uh0, xh1.x, fmaf(uh1, xh1.y, fmaf(uh2, xh1.z, fmaf(uh3, xh1.w, u1))));
    }
    g0 = WarpSum32(g0); u0 = WarpSum32(u0);
    g1 = WarpSum32(g1); u1 = WarpSum32(u1);
    if (lane == 0u) {
      act[static_cast<std::size_t>(ue.slot[0]) * expert_ff + row] =
          (g0 / (1.0F + __expf(-g0))) * u0;
      act[static_cast<std::size_t>(ue.slot[1]) * expert_ff + row] =
          (g1 / (1.0F + __expf(-g1))) * u1;
    }
    return;
  }
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const unsigned gw = gqw[w];
    const unsigned uw = uqw[w];
    const float gl0 = gs0 * static_cast<float>(gw & 0xFu) - gm0;
    const float gh0 = gs1 * static_cast<float>((gw >> 4) & 0xFu) - gm1;
    const float gl1 = gs0 * static_cast<float>((gw >> 8) & 0xFu) - gm0;
    const float gh1 = gs1 * static_cast<float>((gw >> 12) & 0xFu) - gm1;
    const float gl2 = gs0 * static_cast<float>((gw >> 16) & 0xFu) - gm0;
    const float gh2 = gs1 * static_cast<float>((gw >> 20) & 0xFu) - gm1;
    const float gl3 = gs0 * static_cast<float>((gw >> 24) & 0xFu) - gm0;
    const float gh3 = gs1 * static_cast<float>((gw >> 28) & 0xFu) - gm1;
    const float ul0 = us0 * static_cast<float>(uw & 0xFu) - um0;
    const float uh0 = us1 * static_cast<float>((uw >> 4) & 0xFu) - um1;
    const float ul1 = us0 * static_cast<float>((uw >> 8) & 0xFu) - um0;
    const float uh1 = us1 * static_cast<float>((uw >> 12) & 0xFu) - um1;
    const float ul2 = us0 * static_cast<float>((uw >> 16) & 0xFu) - um0;
    const float uh2 = us1 * static_cast<float>((uw >> 20) & 0xFu) - um1;
    const float ul3 = us0 * static_cast<float>((uw >> 24) & 0xFu) - um0;
    const float uh3 = us1 * static_cast<float>((uw >> 28) & 0xFu) - um1;
    for (std::uint32_t c = 0u; c < ue.count; ++c) {
      const float* xg =
          x + static_cast<std::size_t>(ue.tok[c]) * 2048u + x_off + w * 4;
      const float4 xl = *reinterpret_cast<const float4*>(xg);
      const float4 xh = *reinterpret_cast<const float4*>(xg + 32);
      ga[c] = fmaf(gl0, xl.x, fmaf(gl1, xl.y, fmaf(gl2, xl.z, fmaf(gl3, xl.w, ga[c]))));
      ga[c] = fmaf(gh0, xh.x, fmaf(gh1, xh.y, fmaf(gh2, xh.z, fmaf(gh3, xh.w, ga[c]))));
      ua[c] = fmaf(ul0, xl.x, fmaf(ul1, xl.y, fmaf(ul2, xl.z, fmaf(ul3, xl.w, ua[c]))));
      ua[c] = fmaf(uh0, xh.x, fmaf(uh1, xh.y, fmaf(uh2, xh.z, fmaf(uh3, xh.w, ua[c]))));
    }
  }
  for (std::uint32_t c = 0u; c < ue.count; ++c) {
    const float gv = WarpSum32(ga[c]);
    const float uv = WarpSum32(ua[c]);
    if (lane == 0u) {
      act[static_cast<std::size_t>(ue.slot[c]) * expert_ff + row] =
          (gv / (1.0F + __expf(-gv))) * uv;
    }
  }
}

__global__ void __launch_bounds__(256) MoeVerifyDownQ5KUniqueKernel(
    const std::uint8_t* __restrict__ down_w, const float* __restrict__ act,
    const UniqueExpertEntry* __restrict__ unique,
    const std::uint32_t* __restrict__ d_n_unique, float* __restrict__ down_e,
    std::uint32_t hidden) {
  const std::uint32_t u = blockIdx.y;
  if (u >= *d_n_unique) return;
  const UniqueExpertEntry ue = unique[u];
  const std::uint32_t row = blockIdx.x * 32u + (threadIdx.x >> 3);
  if (row >= hidden) return;

  const int lane8 = static_cast<int>(threadIdx.x & 7u);
  const int sb = lane8 >> 2;
  const int g = lane8 & 3;
  const std::size_t rb = 2u * 176u;
  const std::uint8_t* blk =
      down_w + (static_cast<std::size_t>(ue.expert) * hidden + row) * rb +
      sb * 176;

  const uint4 hdr = *reinterpret_cast<const uint4*>(blk);
  const float d = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(hdr.x & 0xFFFFu)));
  const float dmin = __half2float(
      __builtin_bit_cast(__half, static_cast<std::uint16_t>(hdr.x >> 16)));
  const unsigned sw[3] = {hdr.y, hdr.z, hdr.w};
  const int j0 = 2 * g, j1 = 2 * g + 1;
  float sc0, mn0, sc1, mn1;
  DecodeScaleMinK4(sw, j0, sc0, mn0);
  DecodeScaleMinK4(sw, j1, sc1, mn1);
  const float s0 = d * sc0, m0 = dmin * mn0;
  const float s1 = d * sc1, m1 = dmin * mn1;
  const uint4 h0 = *reinterpret_cast<const uint4*>(blk + 16);
  const uint4 h1 = *reinterpret_cast<const uint4*>(blk + 32);
  const uint4 q0 = *reinterpret_cast<const uint4*>(blk + 48 + g * 32);
  const uint4 q1 = *reinterpret_cast<const uint4*>(blk + 48 + g * 32 + 16);
  const unsigned hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
  const unsigned qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};

  const int a_off = sb * 256 + g * 64;
  if (ue.count == 1u) {
    const float* ab = act + static_cast<std::size_t>(ue.slot[0]) * 512u + a_off;
    float a0 = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const unsigned qword = qw[w];
      const unsigned hword = hw[w];
      const float4 xl = *reinterpret_cast<const float4*>(ab + w * 4);
      const float4 xh = *reinterpret_cast<const float4*>(ab + 32 + w * 4);
      a0 = fmaf(s0 * static_cast<float>(((qword >> 0) & 0xFu) | (((hword >> (0 + j0)) & 1u) << 4)) - m0, xl.x, a0);
      a0 = fmaf(s1 * static_cast<float>(((qword >> 4) & 0xFu) | (((hword >> (0 + j1)) & 1u) << 4)) - m1, xh.x, a0);
      a0 = fmaf(s0 * static_cast<float>(((qword >> 8) & 0xFu) | (((hword >> (8 + j0)) & 1u) << 4)) - m0, xl.y, a0);
      a0 = fmaf(s1 * static_cast<float>(((qword >> 12) & 0xFu) | (((hword >> (8 + j1)) & 1u) << 4)) - m1, xh.y, a0);
      a0 = fmaf(s0 * static_cast<float>(((qword >> 16) & 0xFu) | (((hword >> (16 + j0)) & 1u) << 4)) - m0, xl.z, a0);
      a0 = fmaf(s1 * static_cast<float>(((qword >> 20) & 0xFu) | (((hword >> (16 + j1)) & 1u) << 4)) - m1, xh.z, a0);
      a0 = fmaf(s0 * static_cast<float>(((qword >> 24) & 0xFu) | (((hword >> (24 + j0)) & 1u) << 4)) - m0, xl.w, a0);
      a0 = fmaf(s1 * static_cast<float>(((qword >> 28) & 0xFu) | (((hword >> (24 + j1)) & 1u) << 4)) - m1, xh.w, a0);
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) a0 += __shfl_xor(a0, off, 32);
    if (lane8 == 0) down_e[static_cast<std::size_t>(ue.slot[0]) * hidden + row] = a0;
    return;
  }
  if (ue.count == 2u) {
    const float* ab0 = act + static_cast<std::size_t>(ue.slot[0]) * 512u + a_off;
    const float* ab1 = act + static_cast<std::size_t>(ue.slot[1]) * 512u + a_off;
    float a0 = 0.0F, a1 = 0.0F;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
      const unsigned qword = qw[w];
      const unsigned hword = hw[w];
      const float w0 = s0 * static_cast<float>(((qword >> 0) & 0xFu) | (((hword >> (0 + j0)) & 1u) << 4)) - m0;
      const float w1 = s1 * static_cast<float>(((qword >> 4) & 0xFu) | (((hword >> (0 + j1)) & 1u) << 4)) - m1;
      const float w2 = s0 * static_cast<float>(((qword >> 8) & 0xFu) | (((hword >> (8 + j0)) & 1u) << 4)) - m0;
      const float w3 = s1 * static_cast<float>(((qword >> 12) & 0xFu) | (((hword >> (8 + j1)) & 1u) << 4)) - m1;
      const float w4 = s0 * static_cast<float>(((qword >> 16) & 0xFu) | (((hword >> (16 + j0)) & 1u) << 4)) - m0;
      const float w5 = s1 * static_cast<float>(((qword >> 20) & 0xFu) | (((hword >> (16 + j1)) & 1u) << 4)) - m1;
      const float w6 = s0 * static_cast<float>(((qword >> 24) & 0xFu) | (((hword >> (24 + j0)) & 1u) << 4)) - m0;
      const float w7 = s1 * static_cast<float>(((qword >> 28) & 0xFu) | (((hword >> (24 + j1)) & 1u) << 4)) - m1;
      const float4 xl0 = *reinterpret_cast<const float4*>(ab0 + w * 4);
      const float4 xh0 = *reinterpret_cast<const float4*>(ab0 + 32 + w * 4);
      const float4 xl1 = *reinterpret_cast<const float4*>(ab1 + w * 4);
      const float4 xh1 = *reinterpret_cast<const float4*>(ab1 + 32 + w * 4);
      a0 = fmaf(w0, xl0.x, fmaf(w2, xl0.y, fmaf(w4, xl0.z, fmaf(w6, xl0.w, a0))));
      a0 = fmaf(w1, xh0.x, fmaf(w3, xh0.y, fmaf(w5, xh0.z, fmaf(w7, xh0.w, a0))));
      a1 = fmaf(w0, xl1.x, fmaf(w2, xl1.y, fmaf(w4, xl1.z, fmaf(w6, xl1.w, a1))));
      a1 = fmaf(w1, xh1.x, fmaf(w3, xh1.y, fmaf(w5, xh1.z, fmaf(w7, xh1.w, a1))));
    }
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      a0 += __shfl_xor(a0, off, 32);
      a1 += __shfl_xor(a1, off, 32);
    }
    if (lane8 == 0) {
      down_e[static_cast<std::size_t>(ue.slot[0]) * hidden + row] = a0;
      down_e[static_cast<std::size_t>(ue.slot[1]) * hidden + row] = a1;
    }
    return;
  }
  float acc[8] = {};
#pragma unroll
  for (int w = 0; w < 8; ++w) {
    const unsigned qword = qw[w];
    const unsigned hword = hw[w];
    const float w0 = s0 * static_cast<float>(((qword >> 0) & 0xFu) | (((hword >> (0 + j0)) & 1u) << 4)) - m0;
    const float w1 = s1 * static_cast<float>(((qword >> 4) & 0xFu) | (((hword >> (0 + j1)) & 1u) << 4)) - m1;
    const float w2 = s0 * static_cast<float>(((qword >> 8) & 0xFu) | (((hword >> (8 + j0)) & 1u) << 4)) - m0;
    const float w3 = s1 * static_cast<float>(((qword >> 12) & 0xFu) | (((hword >> (8 + j1)) & 1u) << 4)) - m1;
    const float w4 = s0 * static_cast<float>(((qword >> 16) & 0xFu) | (((hword >> (16 + j0)) & 1u) << 4)) - m0;
    const float w5 = s1 * static_cast<float>(((qword >> 20) & 0xFu) | (((hword >> (16 + j1)) & 1u) << 4)) - m1;
    const float w6 = s0 * static_cast<float>(((qword >> 24) & 0xFu) | (((hword >> (24 + j0)) & 1u) << 4)) - m0;
    const float w7 = s1 * static_cast<float>(((qword >> 28) & 0xFu) | (((hword >> (24 + j1)) & 1u) << 4)) - m1;
    for (std::uint32_t c = 0u; c < ue.count; ++c) {
      const float* ag =
          act + static_cast<std::size_t>(ue.slot[c]) * 512u + a_off + w * 4;
      const float4 xl = *reinterpret_cast<const float4*>(ag);
      const float4 xh = *reinterpret_cast<const float4*>(ag + 32);
      acc[c] = fmaf(w0, xl.x, fmaf(w2, xl.y, fmaf(w4, xl.z, fmaf(w6, xl.w, acc[c]))));
      acc[c] = fmaf(w1, xh.x, fmaf(w3, xh.y, fmaf(w5, xh.z, fmaf(w7, xh.w, acc[c]))));
    }
  }
  for (std::uint32_t c = 0u; c < ue.count; ++c) {
    float v = acc[c];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
      v += __shfl_xor(v, off, 32);
    }
    if (lane8 == 0) {
      down_e[static_cast<std::size_t>(ue.slot[c]) * hidden + row] = v;
    }
  }
}

// Fast single-launch multi-token F16 sink attention for verify blocks (n <= 8, head_dim == 128).
// Zero LDS cross-wave barrier per key: one warp per (tok, qh), each lane owns 4 dims (float4).
__global__ void __launch_bounds__(128) F16AttentionSinkVerify128Kernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, const float* __restrict__ sinks,
    float* __restrict__ out, std::uint32_t n_tokens, std::uint32_t start_pos,
    std::uint32_t sliding_window, std::uint32_t n_q_heads,
    std::uint32_t n_kv_heads, float scale) {
  const std::uint32_t qh = blockIdx.x;
  const std::uint32_t tok = blockIdx.y * 4u + (threadIdx.x >> 5);
  if (tok >= n_tokens) return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = start_pos + tok;
  const std::uint32_t min_pos =
      (sliding_window > 0u && cur_pos >= sliding_window)
          ? (cur_pos - sliding_window + 1u)
          : 0u;
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * 128u;
  const float4 qv = *reinterpret_cast<const float4*>(
      q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128u + lane * 4u);
  float m = (sinks != nullptr) ? sinks[qh] : -1e30F;
  float l = (sinks != nullptr) ? 1.0F : 0.0F;
  float a0 = 0.0F, a1 = 0.0F, a2 = 0.0F, a3 = 0.0F;
  for (std::uint32_t p = min_pos; p <= cur_pos; ++p) {
    const std::size_t off =
        static_cast<std::size_t>(p) * kv_stride +
        static_cast<std::size_t>(kvh) * 128u + lane * 4u;
    const __half2* kh = reinterpret_cast<const __half2*>(k_cache + off);
    const float2 k0 = __half22float2(kh[0]);
    const float2 k1 = __half22float2(kh[1]);
    float dot = qv.x * k0.x + qv.y * k0.y + qv.z * k1.x + qv.w * k1.y;
    dot = WarpSum32(dot) * scale;
    const float m_new = fmaxf(m, dot);
    const float alpha = __expf(m - m_new);
    const float w = __expf(dot - m_new);
    const __half2* vh = reinterpret_cast<const __half2*>(v_cache + off);
    const float2 v0 = __half22float2(vh[0]);
    const float2 v1 = __half22float2(vh[1]);
    a0 = a0 * alpha + w * v0.x;
    a1 = a1 * alpha + w * v0.y;
    a2 = a2 * alpha + w * v1.x;
    a3 = a3 * alpha + w * v1.y;
    l = l * alpha + w;
    m = m_new;
  }
  const float inv = (l > 0.0F) ? (1.0F / l) : 0.0F;
  *reinterpret_cast<float4*>(
      out + (static_cast<std::size_t>(tok) * n_q_heads + qh) * 128u +
      lane * 4u) = make_float4(a0 * inv, a1 * inv, a2 * inv, a3 * inv);
}

__global__ void ConvertF32ToF16Kernel(const float* __restrict__ in,
                                      __half* __restrict__ out,
                                      std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = __float2half(in[idx]);
}

// Fast coalesced F16 GEMV for small-token router projection (e.g. m=256, k=2048).
// One warp per output row; uint4 (8 halfs) vectorized loads along k.
__global__ void F16GemvKernel(const __half* __restrict__ w,
                              const float* __restrict__ x,
                              float* __restrict__ y, std::uint32_t m,
                              std::uint32_t k) {
  const std::uint32_t tok = blockIdx.y;
  const std::uint32_t row = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (row >= m) return;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t k8 = k >> 3;
  const uint4* wrow = reinterpret_cast<const uint4*>(
      w + static_cast<std::size_t>(row) * k);
  const float* xrow = x + static_cast<std::size_t>(tok) * k;
  float acc = 0.0F;
  for (std::uint32_t c = lane; c < k8; c += 32u) {
    const uint4 u = wrow[c];
    const __half2* h2 = reinterpret_cast<const __half2*>(&u);
    const std::uint32_t xbase = c << 3;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 fv = __half22float2(h2[i]);
      acc = fmaf(fv.x, xrow[xbase + 2 * i], acc);
      acc = fmaf(fv.y, xrow[xbase + 2 * i + 1], acc);
    }
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    acc += __shfl_xor(acc, off, 32);
  }
  if (lane == 0) {
    y[static_cast<std::size_t>(tok) * m + row] = acc;
  }
}

__global__ void ConvertBf16ToF16Kernel(const std::uint16_t* in, __half* out,
                                       std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const std::uint32_t bits = static_cast<std::uint32_t>(in[idx]) << 16U;
  float f = 0.0F;
  memcpy(&f, &bits, sizeof(f));
  out[idx] = __float2half(f);
}

// Convert Q6_K super-blocks (256 elems, 210 B) to Q8_0 blocks (8 x 32 elems, 34 B each).
__global__ void ConvertQ6KToQ80Kernel(const std::uint8_t* __restrict__ src,
                                      std::uint8_t* __restrict__ dst,
                                      std::size_t n_blocks) {
  const std::size_t blk = blockIdx.x;
  if (blk >= n_blocks) return;
  const std::uint8_t* b = src + blk * 210;
  const std::uint8_t* ql = b;
  const std::uint8_t* qh = b + 128;
  const std::int8_t* sc = reinterpret_cast<const std::int8_t*>(b + 192);
  __half d_half{};
  memcpy(&d_half, b + 208, sizeof(d_half));
  const float d = __half2float(d_half);

  const std::uint32_t sub = threadIdx.x;  // 0..7 (each handles 32 elems)
  if (sub >= 8) return;
  const std::uint32_t n = sub >> 2;       // 0 or 1 (128-elem half)
  const std::uint32_t rem = sub & 3;      // 0..3 (quarter inside 128)
  const std::uint32_t is_off = n * 8;
  const std::uint8_t* ql_n = ql + n * 64;
  const std::uint8_t* qh_n = qh + n * 32;

  float vals[32];
  float amax = 0.0F;
  for (std::uint32_t l = 0; l < 32; ++l) {
    const std::uint32_t is = is_off + (l / 16) + rem * 2;
    int q = 0;
    if (rem == 0) {
      q = static_cast<int>((ql_n[l] & 0xF) | (((qh_n[l] >> 0) & 3) << 4)) - 32;
    } else if (rem == 1) {
      q = static_cast<int>((ql_n[l + 32] & 0xF) | (((qh_n[l] >> 2) & 3) << 4)) - 32;
    } else if (rem == 2) {
      q = static_cast<int>((ql_n[l] >> 4) | (((qh_n[l] >> 4) & 3) << 4)) - 32;
    } else {
      q = static_cast<int>((ql_n[l + 32] >> 4) | (((qh_n[l] >> 6) & 3) << 4)) - 32;
    }
    const float v = d * static_cast<float>(sc[is]) * static_cast<float>(q);
    vals[l] = v;
    amax = fmaxf(amax, fabsf(v));
  }

  const float scale = amax > 0.0F ? (amax / 127.0F) : 0.0F;
  const float inv = scale > 0.0F ? (1.0F / scale) : 0.0F;
  std::uint8_t* out = dst + (blk * 8 + sub) * 34;
  const __half sh = __float2half(scale);
  memcpy(out, &sh, sizeof(sh));
  std::int8_t* qs = reinterpret_cast<std::int8_t*>(out + 2);
  for (std::uint32_t l = 0; l < 32; ++l) {
    int qi = __float2int_rn(vals[l] * inv);
    if (qi > 127) qi = 127;
    if (qi < -127) qi = -127;
    qs[l] = static_cast<std::int8_t>(qi);
  }
}

__global__ void FillSlotTilesKernel(const std::int32_t* __restrict__ ids,
                                    std::int32_t* __restrict__ tiles,
                                    std::size_t slots) {
  const std::size_t s =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (s < slots) {
    tiles[2 * s] = ids[s];
    tiles[2 * s + 1] = ids[s] | (1 << 16);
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
  const std::uint32_t chunks = (c + tile_rows - 1) / tile_rows;
  for (std::uint32_t j = 0; j < chunks; ++j) {
    const std::uint32_t idx = atomicAdd(n_tiles, 1u);
    tiles[idx] = static_cast<std::int32_t>(e | (j << 16));
  }
}

// Fused RmsNorm (+ optional residual add) writing F16 (and optionally F32).
// Uses float4 vectorized loads and warp-shuffle reduction.
template <bool kAddResidual, bool kWriteF32>
__global__ void RmsNormFusedKernel(float* __restrict__ x_inout,
                                   const float* __restrict__ add,
                                   const float* __restrict__ w,
                                   float* __restrict__ out_f32,
                                   __half* __restrict__ out_f16,
                                   std::uint32_t hidden, float eps) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t hd4 = hidden >> 2;
  float4* x4 = reinterpret_cast<float4*>(x_inout) + static_cast<std::size_t>(tok) * hd4;
  const float4* a4 =
      kAddResidual ? (reinterpret_cast<const float4*>(add) + static_cast<std::size_t>(tok) * hd4)
                   : nullptr;
  const float4* w4 = reinterpret_cast<const float4*>(w);

  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < hd4; i += blockDim.x) {
    float4 v = x4[i];
    if constexpr (kAddResidual) {
      const float4 a = a4[i];
      v.x += a.x; v.y += a.y; v.z += a.z; v.w += a.w;
      x4[i] = v;
    }
    sum += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
  }

  __shared__ float s_sum[8];
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off, 32);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) s_sum[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float total = (lane < static_cast<int>(blockDim.x >> 5)) ? s_sum[lane] : 0.0F;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      total += __shfl_xor(total, off, 32);
    }
    if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float inv = s_sum[0];

  float4* d32 =
      kWriteF32 ? (reinterpret_cast<float4*>(out_f32) + static_cast<std::size_t>(tok) * hd4)
                : nullptr;
  __half2* d16 =
      reinterpret_cast<__half2*>(out_f16) + static_cast<std::size_t>(tok) * (hd4 * 2);
  for (std::uint32_t i = threadIdx.x; i < hd4; i += blockDim.x) {
    const float4 v = x4[i];
    const float4 wt = w4[i];
    const float yx = v.x * inv * wt.x;
    const float yy = v.y * inv * wt.y;
    const float yz = v.z * inv * wt.z;
    const float yw = v.w * inv * wt.w;
    if constexpr (kWriteF32) {
      d32[i] = make_float4(yx, yy, yz, yw);
    }
    d16[i * 2] = __floats2half2_rn(yx, yy);
    d16[i * 2 + 1] = __floats2half2_rn(yz, yw);
  }
}

__global__ void RmsNormKernel(const float* x, const float* w, float* out,
                              std::uint32_t hidden, float eps) {
  const std::uint32_t tok = blockIdx.x;
  const float* row = x + static_cast<std::size_t>(tok) * hidden;
  float* dst = out + static_cast<std::size_t>(tok) * hidden;

  __shared__ float s_sum[8];
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    const float v = row[i];
    sum += v * v;
  }
  for (int off = 16; off > 0; off /= 2) {
    sum += __shfl_down(sum, off);
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) s_sum[warp] = sum;
  __syncthreads();
  if (warp == 0) {
    float total = (lane < static_cast<int>(blockDim.x >> 5)) ? s_sum[lane] : 0.0F;
    for (int off = 16; off > 0; off /= 2) {
      total += __shfl_down(total, off);
    }
    if (lane == 0) s_sum[0] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  __syncthreads();
  const float inv = s_sum[0];
  for (std::uint32_t i = threadIdx.x; i < hidden; i += blockDim.x) {
    dst[i] = row[i] * inv * w[i];
  }
}

__global__ void HeadRmsNormKernel(float* x, const float* w,
                                  std::uint32_t head_dim, float eps) {
  const std::uint32_t row_idx = blockIdx.x;
  float* row = x + static_cast<std::size_t>(row_idx) * head_dim;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    const float v = row[i];
    sum += v * v;
  }
  for (int off = 16; off > 0; off /= 2) {
    sum += __shfl_down(sum, off);
  }
  __shared__ float s_inv;
  if (threadIdx.x == 0) {
    s_inv = rsqrtf(sum / static_cast<float>(head_dim) + eps);
  }
  __syncthreads();
  const float inv = s_inv;
  for (std::uint32_t i = threadIdx.x; i < head_dim; i += blockDim.x) {
    row[i] = row[i] * inv * w[i];
  }
}

// Zero-LDS, zero-barrier warp-per-head QK RMSNorm + NeoX split-half RoPE (d=128).
// Each lane loads one float4 (4 contiguous dims); lane l in [0..15] pairs directly
// with lane l+16 via __shfl_xor(v, 16, 32) for exact split-half rotation.
template <bool kApplyRope>
__global__ void HeadRmsNormRope128Kernel(float* __restrict__ q,
                                         const float* __restrict__ q_w,
                                         float* __restrict__ k,
                                         const float* __restrict__ k_w,
                                         std::uint32_t n_tokens,
                                         std::uint32_t start_pos,
                                         std::uint32_t n_q_heads,
                                         std::uint32_t n_kv_heads, float eps,
                                         float log2_inv_step) {
  const std::uint32_t total_heads = n_q_heads + n_kv_heads;
  const std::uint32_t warp_in_blk = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t h_idx = blockIdx.y * (blockDim.x >> 5) + warp_in_blk;
  const std::uint32_t tok = blockIdx.x;
  if (tok >= n_tokens || h_idx >= total_heads) return;

  const bool is_q = (h_idx < n_q_heads);
  const std::uint32_t head = is_q ? h_idx : (h_idx - n_q_heads);
  float4* row4 = reinterpret_cast<float4*>(
      is_q ? (q + (static_cast<std::size_t>(tok) * n_q_heads + head) * 128U)
           : (k + (static_cast<std::size_t>(tok) * n_kv_heads + head) * 128U));
  const float4* w4 = reinterpret_cast<const float4*>(is_q ? q_w : k_w);

  const float4 xv = row4[lane];
  const float4 wv = w4[lane];
  float sum = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off, 32);
  }
  const float inv = rsqrtf(sum * (1.0F / 128.0F) + eps);
  float yx = xv.x * inv * wv.x;
  float yy = xv.y * inv * wv.y;
  float yz = xv.z * inv * wv.z;
  float yw = xv.w * inv * wv.w;

  if constexpr (kApplyRope) {
    const float px = __shfl_xor(yx, 16, 32);
    const float py = __shfl_xor(yy, 16, 32);
    const float pz = __shfl_xor(yz, 16, 32);
    const float pw = __shfl_xor(yw, 16, 32);
    const float pos = static_cast<float>(start_pos + tok);
    const float sign = (lane < 16u) ? -1.0F : 1.0F;
    const std::uint32_t d0 = (lane & 15u) * 4U;
    float sx, cx, sy, cy, sz, cz, sw, cw;
    __sincosf(pos * exp2f(static_cast<float>(d0 + 0U) * log2_inv_step), &sx, &cx);
    __sincosf(pos * exp2f(static_cast<float>(d0 + 1U) * log2_inv_step), &sy, &cy);
    __sincosf(pos * exp2f(static_cast<float>(d0 + 2U) * log2_inv_step), &sz, &cz);
    __sincosf(pos * exp2f(static_cast<float>(d0 + 3U) * log2_inv_step), &sw, &cw);
    yx = yx * cx + sign * px * sx;
    yy = yy * cy + sign * py * sy;
    yz = yz * cz + sign * pz * sz;
    yw = yw * cw + sign * pw * sw;
  }
  row4[lane] = make_float4(yx, yy, yz, yw);
}

// Fused split of row-major [n, q_dim + 2*kv_dim] + QK HeadRmsNorm + RoPE (d=128).
// Warps 0..n_q_heads-1 handle Q, next n_kv_heads handle K, last n_kv_heads copy V.
template <bool kApplyRope>
__global__ void SplitQkvHeadRmsNormRope128Kernel(
    const float* __restrict__ qkv, float* __restrict__ q,
    const float* __restrict__ q_w, float* __restrict__ k,
    const float* __restrict__ k_w, float* __restrict__ v,
    std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t n_q_heads,
    std::uint32_t n_kv_heads, float eps, float log2_inv_step) {
  const std::uint32_t total_heads = n_q_heads + 2U * n_kv_heads;
  const std::uint32_t warp_in_blk = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t h_idx = blockIdx.y * (blockDim.x >> 5) + warp_in_blk;
  const std::uint32_t tok = blockIdx.x;
  if (tok >= n_tokens || h_idx >= total_heads) return;

  const std::size_t qkv_stride = static_cast<std::size_t>(total_heads) * 128U;
  const float4* src4 = reinterpret_cast<const float4*>(
      qkv + static_cast<std::size_t>(tok) * qkv_stride +
      static_cast<std::size_t>(h_idx) * 128U);
  const float4 xv = src4[lane];

  if (h_idx >= n_q_heads + n_kv_heads) {
    const std::uint32_t vh = h_idx - n_q_heads - n_kv_heads;
    float4* v4 = reinterpret_cast<float4*>(
        v + (static_cast<std::size_t>(tok) * n_kv_heads + vh) * 128U);
    v4[lane] = xv;
    return;
  }

  const bool is_q = (h_idx < n_q_heads);
  const std::uint32_t head = is_q ? h_idx : (h_idx - n_q_heads);
  float4* dst4 = reinterpret_cast<float4*>(
      is_q ? (q + (static_cast<std::size_t>(tok) * n_q_heads + head) * 128U)
           : (k + (static_cast<std::size_t>(tok) * n_kv_heads + head) * 128U));
  const float4* w4 = reinterpret_cast<const float4*>(is_q ? q_w : k_w);
  const float4 wv = w4[lane];
  float sum = xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off, 32);
  }
  const float inv = rsqrtf(sum * (1.0F / 128.0F) + eps);
  float yx = xv.x * inv * wv.x;
  float yy = xv.y * inv * wv.y;
  float yz = xv.z * inv * wv.z;
  float yw = xv.w * inv * wv.w;

  if constexpr (kApplyRope) {
    const float px = __shfl_xor(yx, 16, 32);
    const float py = __shfl_xor(yy, 16, 32);
    const float pz = __shfl_xor(yz, 16, 32);
    const float pw = __shfl_xor(yw, 16, 32);
    const float pos = static_cast<float>(start_pos + tok);
    const float sign = (lane < 16u) ? -1.0F : 1.0F;
    const std::uint32_t d0 = (lane & 15u) * 4U;
    float sx, cx, sy, cy, sz, cz, sw, cw;
    __sincosf(pos * exp2f(static_cast<float>(d0 + 0U) * log2_inv_step), &sx, &cx);
    __sincosf(pos * exp2f(static_cast<float>(d0 + 1U) * log2_inv_step), &sy, &cy);
    __sincosf(pos * exp2f(static_cast<float>(d0 + 2U) * log2_inv_step), &sz, &cz);
    __sincosf(pos * exp2f(static_cast<float>(d0 + 3U) * log2_inv_step), &sw, &cw);
    yx = yx * cx + sign * px * sx;
    yy = yy * cy + sign * py * sy;
    yz = yz * cz + sign * pz * sz;
    yw = yw * cw + sign * pw * sw;
  }
  dst4[lane] = make_float4(yx, yy, yz, yw);
}

// Generic fallback for head_dim != 128.
template <std::uint32_t kHalf>
__global__ void HeadRmsNormRopeKernel(float* __restrict__ q,
                                      const float* __restrict__ q_w,
                                      float* __restrict__ k,
                                      const float* __restrict__ k_w,
                                      std::uint32_t start_pos,
                                      std::uint32_t n_q_heads,
                                      std::uint32_t n_kv_heads, float eps,
                                      bool apply_rope, float log2_inv_step) {
  constexpr std::uint32_t kD = 2U * kHalf;
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t h_idx = blockIdx.y;
  const std::uint32_t d = threadIdx.x;  // 0..kHalf-1
  const bool is_q = (h_idx < n_q_heads);
  const std::uint32_t head = is_q ? h_idx : (h_idx - n_q_heads);
  float* row = is_q
                   ? (q + (static_cast<std::size_t>(tok) * n_q_heads + head) * kD)
                   : (k + (static_cast<std::size_t>(tok) * n_kv_heads + head) * kD);
  const float* w = is_q ? q_w : k_w;

  const float x0 = row[d];
  const float x1 = row[d + kHalf];
  float sum = x0 * x0 + x1 * x1;
  // Two waves if kHalf == 64: reduce across wave then shared mem.
  __shared__ float s_sum[2];
  const int lane = d & 31;
  const int wave = d >> 5;
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    sum += __shfl_xor(sum, off, 32);
  }
  if (lane == 0) s_sum[wave] = sum;
  __syncthreads();
  const float total = s_sum[0] + ((kHalf > 32U) ? s_sum[1] : 0.0F);
  const float inv = rsqrtf(total / static_cast<float>(kD) + eps);
  const float y0 = x0 * inv * w[d];
  const float y1 = x1 * inv * w[d + kHalf];

  if (apply_rope) {
    const float pos = static_cast<float>(start_pos + tok);
    const float inv_freq = exp2f(static_cast<float>(d) * log2_inv_step);
    const float angle = pos * inv_freq;
    float s = 0.0F, c = 0.0F;
    __sincosf(angle, &s, &c);
    row[d] = y0 * c - y1 * s;
    row[d + kHalf] = y1 * c + y0 * s;
  } else {
    row[d] = y0;
    row[d + kHalf] = y1;
  }
}

__global__ void SigmoidTopKRouterKernel(const float* __restrict__ logits,
                                        std::int32_t* __restrict__ ids,
                                        float* __restrict__ weights,
                                        std::uint32_t n_experts,
                                        std::uint32_t top_k, bool norm_topk,
                                        float scale) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t lane = threadIdx.x;  // 0..31

  const float* row = logits + static_cast<std::size_t>(tok) * n_experts;
  std::int32_t* out_ids = ids + static_cast<std::size_t>(tok) * top_k;
  float* out_w = weights + static_cast<std::size_t>(tok) * top_k;

  constexpr int kMaxPerLane = 16;  // covers up to 512 experts
  float probs[kMaxPerLane];
  int idxs[kMaxPerLane];
  int count = 0;
  for (std::uint32_t e = lane; e < n_experts && count < kMaxPerLane; e += 32u) {
    probs[count] = 1.0F / (1.0F + expf(-row[e]));
    idxs[count] = static_cast<int>(e);
    ++count;
  }

  float sum = 0.0F;
  float top_p[16];
  int top_i[16];
  for (std::uint32_t k = 0; k < top_k; ++k) {
    float best_p = -1e30F;
    int best_e = 0x7fffffff;
    int best_slot = -1;
    for (int i = 0; i < count; ++i) {
      if (probs[i] > best_p || (probs[i] == best_p && idxs[i] < best_e)) {
        best_p = probs[i];
        best_e = idxs[i];
        best_slot = i;
      }
    }
    float wp = best_p;
    int we = best_e;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      const float op = __shfl_xor(wp, off, 32);
      const int oe = __shfl_xor(we, off, 32);
      if (op > wp || (op == wp && oe < we)) {
        wp = op;
        we = oe;
      }
    }
    if (best_slot >= 0 && idxs[best_slot] == we) {
      probs[best_slot] = -1e30F;
    }
    top_p[k] = wp;
    top_i[k] = we;
    sum += wp;
  }

  if (lane == 0) {
    const float inv = (norm_topk && sum > 0.0F) ? (1.0F / sum) : 1.0F;
    for (std::uint32_t k = 0; k < top_k; ++k) {
      out_ids[k] = top_i[k];
      out_w[k] = top_p[k] * inv * scale;
    }
  }
}

__global__ void FlagNonFiniteTokensKernel(const float* __restrict__ data,
                                          std::size_t per_token,
                                          std::uint8_t* __restrict__ flags) {
  const float* row = data + static_cast<std::size_t>(blockIdx.x) * per_token;
  bool bad = false;
  for (std::size_t i = threadIdx.x; i < per_token; i += blockDim.x) {
    bad |= !isfinite(row[i]);
  }
  if (__syncthreads_or(bad) != 0 && threadIdx.x == 0) flags[blockIdx.x] = 1;
}

__global__ void SiluMulKernel(const float* gate, const float* up, float* out,
                              std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float g = gate[idx];
  out[idx] = (g / (1.0F + expf(-g))) * up[idx];
}

__global__ void AddResidualKernel(float* a, const float* b, std::size_t count) {
  const std::size_t idx =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  a[idx] += b[idx];
}

// Fused MoE combine + shared add + residual add:
// hidden[t, i] += shared[t, i] + sum_s weights[t, s] * expert_out[(t*k+s), i]
__global__ void MoeEpilogueAdd2F32Kernel(const float* __restrict__ expert_out,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ shared_out,
                                         float* __restrict__ hidden,
                                         std::uint32_t top_k,
                                         std::uint32_t hidden_dim) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t hd4 = hidden_dim >> 2;
  if (i4 >= hd4) return;
  const std::size_t base = static_cast<std::size_t>(t) * hd4 + i4;
  const float4 sh = reinterpret_cast<const float4*>(shared_out)[base];
  float4 h = reinterpret_cast<const float4*>(hidden)[base];
  const float* wrow = weights + static_cast<std::size_t>(t) * top_k;
  const std::size_t slot0 = static_cast<std::size_t>(t) * top_k;
  const auto* exp4 = reinterpret_cast<const float4*>(expert_out);
  float ax = sh.x, ay = sh.y, az = sh.z, aw = sh.w;
  for (std::uint32_t s = 0; s < top_k; ++s) {
    const float w = wrow[s];
    const float4 e = exp4[(slot0 + s) * hd4 + i4];
    ax = fmaf(w, e.x, ax);
    ay = fmaf(w, e.y, ay);
    az = fmaf(w, e.z, az);
    aw = fmaf(w, e.w, aw);
  }
  h.x += ax; h.y += ay; h.z += az; h.w += aw;
  reinterpret_cast<float4*>(hidden)[base] = h;
}

__global__ void MoeEpilogueAdd2F16Kernel(const __half* __restrict__ expert_out,
                                         const float* __restrict__ weights,
                                         const float* __restrict__ shared_out,
                                         float* __restrict__ hidden,
                                         std::uint32_t top_k,
                                         std::uint32_t hidden_dim) {
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t hd4 = hidden_dim >> 2;
  if (i4 >= hd4) return;
  const std::size_t base = static_cast<std::size_t>(t) * hd4 + i4;
  const float4 sh = reinterpret_cast<const float4*>(shared_out)[base];
  float4 h = reinterpret_cast<const float4*>(hidden)[base];
  const float* wrow = weights + static_cast<std::size_t>(t) * top_k;
  const std::size_t slot0 = static_cast<std::size_t>(t) * top_k;
  const auto* exp4 = reinterpret_cast<const __half2*>(expert_out);
  float ax = sh.x, ay = sh.y, az = sh.z, aw = sh.w;
  for (std::uint32_t s = 0; s < top_k; ++s) {
    const float w = wrow[s];
    const std::size_t off = ((slot0 + s) * hd4 + i4) * 2;
    const float2 e0 = __half22float2(exp4[off]);
    const float2 e1 = __half22float2(exp4[off + 1]);
    ax = fmaf(w, e0.x, ax);
    ay = fmaf(w, e0.y, ay);
    az = fmaf(w, e1.x, az);
    aw = fmaf(w, e1.y, aw);
  }
  h.x += ax; h.y += ay; h.z += az; h.w += aw;
  reinterpret_cast<float4*>(hidden)[base] = h;
}

__global__ void StoreKvF16Kernel(const float* k_in, const float* v_in,
                                 __half* k_cache, __half* v_cache,
                                 std::uint32_t start_pos,
                                 std::uint32_t n_kv_heads,
                                 std::uint32_t head_dim) {
  const std::uint32_t tok = blockIdx.x;
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * head_dim;
  const std::size_t src_off = static_cast<std::size_t>(tok) * kv_stride;
  const std::size_t dst_off =
      static_cast<std::size_t>(start_pos + tok) * kv_stride;
  for (std::size_t i = threadIdx.x; i < kv_stride; i += blockDim.x) {
    k_cache[dst_off + i] = __float2half(k_in[src_off + i]);
    v_cache[dst_off + i] = __float2half(v_in[src_off + i]);
  }
}

__global__ void F16AttentionSinkKernel(const float* q, const __half* k_cache,
                                       const __half* v_cache,
                                       const float* sinks, float* out,
                                       std::uint32_t start_pos,
                                       std::uint32_t sliding_window,
                                       std::uint32_t n_q_heads,
                                       std::uint32_t n_kv_heads,
                                       std::uint32_t head_dim, float scale) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t qh = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  if (d >= head_dim) return;

  const std::uint32_t kv_group = n_q_heads / n_kv_heads;
  const std::uint32_t kvh = qh / kv_group;
  const std::uint32_t cur_pos = start_pos + tok;
  const std::uint32_t min_pos =
      (sliding_window > 0 && cur_pos >= sliding_window)
          ? (cur_pos - sliding_window + 1)
          : 0U;

  const float* q_vec =
      q + (static_cast<std::size_t>(tok) * n_q_heads + qh) * head_dim;
  const float q_val = q_vec[d];
  const std::size_t kv_stride = static_cast<std::size_t>(n_kv_heads) * head_dim;

  // Learned per-head attention sink joins the softmax denominator with zero value.
  float m = (sinks != nullptr) ? sinks[qh] : -1e30F;
  float l = (sinks != nullptr) ? 1.0F : 0.0F;
  float acc = 0.0F;

  __shared__ float s_dot[4];
  const int lane = d & 31;
  const int warp = d >> 5;
  for (std::uint32_t p = min_pos; p <= cur_pos; ++p) {
    const std::size_t kv_off =
        static_cast<std::size_t>(p) * kv_stride +
        static_cast<std::size_t>(kvh) * head_dim;
    float dot = q_val * __half2float(k_cache[kv_off + d]);
    for (int off = 16; off > 0; off /= 2) dot += __shfl_down(dot, off);
    if (lane == 0) s_dot[warp] = dot;
    __syncthreads();
    if (warp == 0) {
      float t = (lane < 4) ? s_dot[lane] : 0.0F;
      for (int off = 16; off > 0; off /= 2) t += __shfl_down(t, off);
      if (lane == 0) s_dot[0] = t * scale;
    }
    __syncthreads();
    const float score = s_dot[0];
    __syncthreads();
    const float m_new = fmaxf(m, score);
    const float alpha = expf(m - m_new);
    const float w = expf(score - m_new);
    acc = acc * alpha + w * __half2float(v_cache[kv_off + d]);
    l = l * alpha + w;
    m = m_new;
  }

  out[(static_cast<std::size_t>(tok) * n_q_heads + qh) * head_dim + d] =
      (l > 0.0F) ? (acc / l) : 0.0F;
}

struct ArgmaxPair {
  float val;
  std::int32_t idx;
};

constexpr std::uint32_t kArgmaxSplits = 8u;

__global__ void ArgmaxBatchStage1Kernel(const float* __restrict__ logits,
                                        std::uint32_t vocab_size,
                                        ArgmaxPair* __restrict__ parts) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t sp = blockIdx.y;
  const float* row = logits + static_cast<std::size_t>(r) * vocab_size;
  const std::uint32_t chunk = (vocab_size + kArgmaxSplits - 1u) / kArgmaxSplits;
  const std::uint32_t beg = sp * chunk;
  const std::uint32_t end = min(beg + chunk, vocab_size);
  __shared__ float s_val[8];
  __shared__ std::int32_t s_idx[8];
  float best_v = -1e30F;
  std::int32_t best_i = 0;
  for (std::uint32_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
    const float v = row[i];
    if (v > best_v) {
      best_v = v;
      best_i = static_cast<std::int32_t>(i);
    }
  }
  for (int off = 16; off > 0; off /= 2) {
    const float ov = __shfl_down(best_v, off);
    const std::int32_t oi = __shfl_down(best_i, off);
    if (ov > best_v) {
      best_v = ov;
      best_i = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? s_val[lane] : -1e30F;
    std::int32_t bi = (lane < 8) ? s_idx[lane] : 0;
    for (int off = 4; off > 0; off /= 2) {
      const float ov = __shfl_down(bv, off);
      const std::int32_t oi = __shfl_down(bi, off);
      if (ov > bv) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) parts[r * kArgmaxSplits + sp] = {bv, bi};
  }
}

__global__ void ArgmaxBatchStage2Kernel(const ArgmaxPair* __restrict__ parts,
                                        std::int32_t* __restrict__ d_out) {
  const std::uint32_t r = blockIdx.x;
  float best_v = -1e30F;
  std::int32_t best_i = 0;
  for (std::uint32_t sp = 0; sp < kArgmaxSplits; ++sp) {
    const ArgmaxPair p = parts[r * kArgmaxSplits + sp];
    if (p.val > best_v || (p.val == best_v && p.idx < best_i)) {
      best_v = p.val;
      best_i = p.idx;
    }
  }
  d_out[r] = best_i;
}

__global__ void ArgmaxBatchKernel(const float* __restrict__ logits,
                                  std::uint32_t vocab_size,
                                  std::int32_t* __restrict__ d_out) {
  const float* row =
      logits + static_cast<std::size_t>(blockIdx.x) * vocab_size;
  __shared__ float s_val[8];
  __shared__ std::int32_t s_idx[8];
  float best_v = -1e30F;
  std::int32_t best_i = 0;
  for (std::uint32_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    const float v = row[i];
    if (v > best_v) {
      best_v = v;
      best_i = static_cast<std::int32_t>(i);
    }
  }
  for (int off = 16; off > 0; off /= 2) {
    const float ov = __shfl_down(best_v, off);
    const std::int32_t oi = __shfl_down(best_i, off);
    if (ov > best_v) {
      best_v = ov;
      best_i = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? s_val[lane] : -1e30F;
    std::int32_t bi = (lane < 8) ? s_idx[lane] : 0;
    for (int off = 4; off > 0; off /= 2) {
      const float ov = __shfl_down(bv, off);
      const std::int32_t oi = __shfl_down(bi, off);
      if (ov > bv) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) d_out[blockIdx.x] = bi;
  }
}

__global__ void ArgmaxKernel(const float* logits, std::uint32_t vocab_size,
                             std::int32_t* d_out) {
  __shared__ float s_val[8];
  __shared__ std::int32_t s_idx[8];
  float best_v = -1e30F;
  std::int32_t best_i = 0;
  for (std::uint32_t i = threadIdx.x; i < vocab_size; i += blockDim.x) {
    const float v = logits[i];
    if (v > best_v) {
      best_v = v;
      best_i = static_cast<std::int32_t>(i);
    }
  }
  for (int off = 16; off > 0; off /= 2) {
    const float ov = __shfl_down(best_v, off);
    const std::int32_t oi = __shfl_down(best_i, off);
    if (ov > best_v) {
      best_v = ov;
      best_i = oi;
    }
  }
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  if (lane == 0) {
    s_val[warp] = best_v;
    s_idx[warp] = best_i;
  }
  __syncthreads();
  if (warp == 0) {
    float bv = (lane < 8) ? s_val[lane] : -1e30F;
    std::int32_t bi = (lane < 8) ? s_idx[lane] : 0;
    for (int off = 4; off > 0; off /= 2) {
      const float ov = __shfl_down(bv, off);
      const std::int32_t oi = __shfl_down(bi, off);
      if (ov > bv) {
        bv = ov;
        bi = oi;
      }
    }
    if (lane == 0) *d_out = bi;
  }
}

}  // namespace

void ConvertF32ToF16(const float* in, __half* out, std::size_t count,
                     hipStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + 255) / 256;
  hipLaunchKernelGGL(ConvertF32ToF16Kernel, dim3(blocks), dim3(256), 0, stream,
                     in, out, count);
}

void F16Gemv(const __half* w, const float* x, float* y,
             std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
             hipStream_t stream) {
  if (n_tokens == 0 || m == 0 || k == 0) return;
  constexpr std::uint32_t kWarps = 4;
  const dim3 grid((m + kWarps - 1) / kWarps, n_tokens);
  hipLaunchKernelGGL(F16GemvKernel, grid, dim3(kWarps * 32), 0, stream, w, x, y,
                     m, k);
}

bool F16RouterFused(const __half* w, const float* x, float* logits,
                    std::int32_t* ids, float* weights, std::uint32_t* counter,
                    std::uint32_t n_experts, std::uint32_t top_k,
                    std::uint32_t k, bool norm_topk, float scale,
                    hipStream_t stream) {
  if (n_experts != 256u || top_k == 0u || top_k > 16u || k == 0u ||
      (k & 7u) != 0u || k > 4096u || counter == nullptr) {
    return false;
  }
  hipLaunchKernelGGL(F16RouterFused256Kernel, dim3(16), dim3(256),
                     k * sizeof(float), stream, w, x, logits, ids, weights,
                     counter, top_k, k, norm_topk, scale);
  return true;
}

bool Q80DecodeTriple16B(const void* w0, const void* w1, const void* w2,
                        const void* x_q8_1, float* out0, float* out1,
                        float* out2, std::uint32_t k, std::uint32_t r0,
                        std::uint32_t r1, std::uint32_t r2,
                        hipStream_t stream) {
  if (w0 == nullptr || w1 == nullptr || w2 == nullptr || x_q8_1 == nullptr ||
      k == 0u || (k & 31u) != 0u) {
    return false;
  }
  const std::uint32_t total = r0 + r1 + r2;
  if (total == 0u) return false;
  hipLaunchKernelGGL(Q80DecodeTriple16BKernel, dim3((total + 7u) / 8u),
                     dim3(256), 0, stream, w0, w1, w2,
                     static_cast<const Q81Blk*>(x_q8_1), out0, out1, out2, k,
                     r0, r1, r2);
  return true;
}

bool Q80DecodeAdd16B(const void* w, const void* x_q8_1, float* inout,
                     std::uint32_t k, std::uint32_t rows, hipStream_t stream) {
  if (w == nullptr || x_q8_1 == nullptr || inout == nullptr || k == 0u ||
      (k & 31u) != 0u || rows == 0u) {
    return false;
  }
  hipLaunchKernelGGL(Q80DecodeAdd16BKernel, dim3((rows + 7u) / 8u), dim3(256),
                     0, stream, w, static_cast<const Q81Blk*>(x_q8_1), inout, k,
                     rows);
  return true;
}

bool Q80DecodeGated16B(const void* up_w, const void* gate_w, const void* x_q8_1,
                       float* out, std::uint32_t k, std::uint32_t rows,
                       hipStream_t stream) {
  if (up_w == nullptr || gate_w == nullptr || x_q8_1 == nullptr ||
      out == nullptr || k == 0u || (k & 31u) != 0u || rows == 0u) {
    return false;
  }
  hipLaunchKernelGGL(Q80DecodeGated16BKernel, dim3((rows + 3u) / 4u), dim3(128),
                     0, stream, up_w, gate_w,
                     static_cast<const Q81Blk*>(x_q8_1), out, k, rows);
  return true;
}

bool MoeDecodeGateUpQ4KFast(const void* gate_w, const void* up_w,
                            const float* x, const std::int32_t* ids, float* act,
                            std::uint32_t top_k, std::uint32_t hidden,
                            std::uint32_t expert_ff, hipStream_t stream) {
  if (gate_w == nullptr || up_w == nullptr || x == nullptr || ids == nullptr ||
      act == nullptr || hidden != 2048u || expert_ff == 0u || top_k == 0u) {
    return false;
  }
  const dim3 grid((expert_ff + 7u) / 8u, top_k);
  hipLaunchKernelGGL(MoeDecodeGateUpQ4K2048Kernel, grid, dim3(256), 0, stream,
                     static_cast<const std::uint8_t*>(gate_w),
                     static_cast<const std::uint8_t*>(up_w), x, ids, act,
                     expert_ff);
  return true;
}

bool MoeDecodeDownQ5KFast(const void* down_w, const float* act,
                          const std::int32_t* ids, float* down_e,
                          std::uint32_t top_k, std::uint32_t hidden,
                          std::uint32_t expert_ff, hipStream_t stream) {
  if (down_w == nullptr || act == nullptr || ids == nullptr ||
      down_e == nullptr || expert_ff != 512u || hidden == 0u || top_k == 0u) {
    return false;
  }
  const dim3 grid((hidden + 31u) / 32u, top_k);
  hipLaunchKernelGGL(MoeDecodeDownQ5K512Kernel, grid, dim3(256), 0, stream,
                     static_cast<const std::uint8_t*>(down_w), act, ids, down_e,
                     hidden);
  return true;
}

bool MoeVerifyQ4KQ5KUnique(const void* gate_w, const void* up_w,
                           const void* down_w, const float* x,
                           const std::int32_t* ids, float* act_scratch,
                           float* down_e, void* unique_buf,
                           std::uint32_t* d_n_unique, std::uint32_t n_tokens,
                           std::uint32_t n_experts, std::uint32_t top_k,
                           std::uint32_t hidden, std::uint32_t expert_ff,
                           hipStream_t stream) {
  const std::uint32_t slots = n_tokens * top_k;
  if (gate_w == nullptr || up_w == nullptr || down_w == nullptr ||
      x == nullptr || ids == nullptr || act_scratch == nullptr ||
      down_e == nullptr || unique_buf == nullptr || d_n_unique == nullptr ||
      n_tokens < 2u || n_tokens > 8u || n_experts == 0u || n_experts > 256u ||
      top_k == 0u || slots > 64u || hidden != 2048u || expert_ff != 512u) {
    return false;
  }
  auto* uptr = static_cast<UniqueExpertEntry*>(unique_buf);
  hipLaunchKernelGGL(BuildUniqueExpertsKernel, dim3(1), dim3(256), 0, stream,
                     ids, slots, top_k, n_experts, uptr, d_n_unique);
  hipLaunchKernelGGL(MoeVerifyGateUpQ4KUniqueKernel,
                     dim3((expert_ff + 7u) / 8u, slots), dim3(256), 0, stream,
                     static_cast<const std::uint8_t*>(gate_w),
                     static_cast<const std::uint8_t*>(up_w), x, uptr,
                     d_n_unique, act_scratch, expert_ff);
  hipLaunchKernelGGL(MoeVerifyDownQ5KUniqueKernel,
                     dim3((hidden + 31u) / 32u, slots), dim3(256), 0, stream,
                     static_cast<const std::uint8_t*>(down_w), act_scratch,
                     uptr, d_n_unique, down_e, hidden);
  return true;
}

bool F16AttentionSinkVerify(const float* q, const __half* k_cache,
                            const __half* v_cache, const float* sinks,
                            float* out, std::uint32_t n_tokens,
                            std::uint32_t start_pos,
                            std::uint32_t sliding_window,
                            std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                            std::uint32_t head_dim, float scale,
                            hipStream_t stream) {
  if (n_tokens == 0u || n_tokens > 8u || head_dim != 128u || n_q_heads == 0u ||
      n_kv_heads == 0u) {
    return false;
  }
  const dim3 grid(n_q_heads, (n_tokens + 3u) / 4u);
  hipLaunchKernelGGL(F16AttentionSinkVerify128Kernel, grid, dim3(128), 0,
                     stream, q, k_cache, v_cache, sinks, out, n_tokens,
                     start_pos, sliding_window, n_q_heads, n_kv_heads, scale);
  return true;
}

void ConvertBf16ToF16(const std::uint16_t* in, __half* out, std::size_t count,
                      hipStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + 255) / 256;
  hipLaunchKernelGGL(ConvertBf16ToF16Kernel, dim3(blocks), dim3(256), 0,
                     stream, in, out, count);
}

void ConvertQ6KToQ80(const void* q6k_dev, void* q80_dev, std::size_t n_elems,
                     hipStream_t stream) {
  if (n_elems == 0) return;
  const std::size_t n_blocks = n_elems / 256;
  hipLaunchKernelGGL(ConvertQ6KToQ80Kernel, dim3(n_blocks), dim3(8), 0, stream,
                     static_cast<const std::uint8_t*>(q6k_dev),
                     static_cast<std::uint8_t*>(q80_dev), n_blocks);
}

void FillSlotTiles(const std::int32_t* ids, std::int32_t* tiles,
                   std::size_t slots, hipStream_t stream) {
  if (slots == 0) return;
  const std::size_t blocks = (slots + 255) / 256;
  hipLaunchKernelGGL(FillSlotTilesKernel, dim3(blocks), dim3(256), 0, stream,
                     ids, tiles, slots);
}

void BuildRoutedTiles(const std::uint32_t* counts, std::uint32_t n_experts,
                      std::uint32_t tile_rows, std::int32_t* tiles,
                      std::uint32_t* n_tiles, hipStream_t stream) {
  if (n_experts == 0) return;
  const unsigned blocks = static_cast<unsigned>((n_experts + 255) / 256);
  hipLaunchKernelGGL(BuildRoutedTilesKernel, dim3(blocks), dim3(256), 0, stream,
                     counts, n_experts, tile_rows, tiles, n_tiles);
}

void RmsNorm(const float* x, const float* weight, float* out,
             std::uint32_t n_tokens, std::uint32_t hidden, float eps,
             hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(RmsNormKernel, dim3(n_tokens), dim3(256), 0, stream, x,
                     weight, out, hidden, eps);
}

void RmsNormToF16(const float* x, const float* weight, float* out_f32,
                  __half* out_f16, std::uint32_t n_tokens,
                  std::uint32_t hidden, float eps, hipStream_t stream) {
  if (n_tokens == 0) return;
  if (out_f32 != nullptr) {
    hipLaunchKernelGGL((RmsNormFusedKernel<false, true>), dim3(n_tokens),
                       dim3(256), 0, stream, const_cast<float*>(x), nullptr,
                       weight, out_f32, out_f16, hidden, eps);
  } else {
    hipLaunchKernelGGL((RmsNormFusedKernel<false, false>), dim3(n_tokens),
                       dim3(256), 0, stream, const_cast<float*>(x), nullptr,
                       weight, nullptr, out_f16, hidden, eps);
  }
}

void AddResidualRmsNormToF16(float* hidden_inout, const float* add,
                             const float* weight, float* out_f32,
                             __half* out_f16, std::uint32_t n_tokens,
                             std::uint32_t hidden, float eps,
                             hipStream_t stream) {
  if (n_tokens == 0) return;
  if (out_f32 != nullptr) {
    hipLaunchKernelGGL((RmsNormFusedKernel<true, true>), dim3(n_tokens),
                       dim3(256), 0, stream, hidden_inout, add, weight, out_f32,
                       out_f16, hidden, eps);
  } else {
    hipLaunchKernelGGL((RmsNormFusedKernel<true, false>), dim3(n_tokens),
                       dim3(256), 0, stream, hidden_inout, add, weight, nullptr,
                       out_f16, hidden, eps);
  }
}

void HeadRmsNorm(float* x, const float* weight, std::uint32_t n_tokens,
                 std::uint32_t n_heads, std::uint32_t head_dim, float eps,
                 hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(HeadRmsNormKernel, dim3(n_tokens * n_heads), dim3(32), 0,
                     stream, x, weight, head_dim, eps);
}

void SplitQkvHeadRmsNormRope(const float* qkv, float* q, const float* q_weight,
                             float* k, const float* k_weight, float* v,
                             std::uint32_t n_tokens, std::uint32_t start_pos,
                             std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                             std::uint32_t head_dim, float eps, bool apply_rope,
                             float rope_theta, hipStream_t stream) {
  if (n_tokens == 0 || head_dim != 128) return;
  const float log2_inv_step =
      -2.0F * std::log2(rope_theta) / static_cast<float>(head_dim);
  constexpr std::uint32_t kWarpsPerBlock = 8;
  const std::uint32_t total_heads = n_q_heads + 2U * n_kv_heads;
  const dim3 grid(n_tokens, (total_heads + kWarpsPerBlock - 1) / kWarpsPerBlock);
  if (apply_rope) {
    hipLaunchKernelGGL((SplitQkvHeadRmsNormRope128Kernel<true>), grid,
                       dim3(kWarpsPerBlock * 32), 0, stream, qkv, q, q_weight,
                       k, k_weight, v, n_tokens, start_pos, n_q_heads,
                       n_kv_heads, eps, log2_inv_step);
  } else {
    hipLaunchKernelGGL((SplitQkvHeadRmsNormRope128Kernel<false>), grid,
                       dim3(kWarpsPerBlock * 32), 0, stream, qkv, q, q_weight,
                       k, k_weight, v, n_tokens, start_pos, n_q_heads,
                       n_kv_heads, eps, log2_inv_step);
  }
}

void HeadRmsNormRope(float* q, const float* q_weight, float* k,
                     const float* k_weight, std::uint32_t n_tokens,
                     std::uint32_t start_pos, std::uint32_t n_q_heads,
                     std::uint32_t n_kv_heads, std::uint32_t head_dim,
                     float eps, bool apply_rope, float rope_theta,
                     hipStream_t stream) {
  if (n_tokens == 0) return;
  const float log2_inv_step =
      -2.0F * std::log2(rope_theta) / static_cast<float>(head_dim);
  if (head_dim == 128) {
    constexpr std::uint32_t kWarpsPerBlock = 8;
    const std::uint32_t total_heads = n_q_heads + n_kv_heads;
    const dim3 grid(n_tokens, (total_heads + kWarpsPerBlock - 1) / kWarpsPerBlock);
    if (apply_rope) {
      hipLaunchKernelGGL((HeadRmsNormRope128Kernel<true>), grid,
                         dim3(kWarpsPerBlock * 32), 0, stream, q, q_weight, k,
                         k_weight, n_tokens, start_pos, n_q_heads, n_kv_heads,
                         eps, log2_inv_step);
    } else {
      hipLaunchKernelGGL((HeadRmsNormRope128Kernel<false>), grid,
                         dim3(kWarpsPerBlock * 32), 0, stream, q, q_weight, k,
                         k_weight, n_tokens, start_pos, n_q_heads, n_kv_heads,
                         eps, log2_inv_step);
    }
    return;
  }
  const dim3 grid(n_tokens, n_q_heads + n_kv_heads);
  hipLaunchKernelGGL((HeadRmsNormRopeKernel<32>), grid, dim3(32), 0, stream,
                     q, q_weight, k, k_weight, start_pos, n_q_heads,
                     n_kv_heads, eps, apply_rope, log2_inv_step);
}

void SigmoidTopKRouter(const float* logits, std::int32_t* ids, float* weights,
                       std::uint32_t n_tokens, std::uint32_t n_experts,
                       std::uint32_t top_k, bool norm_topk, float scale,
                       hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(SigmoidTopKRouterKernel, dim3(n_tokens), dim3(32), 0,
                     stream, logits, ids, weights, n_experts, top_k, norm_topk,
                     scale);
}

void FlagNonFiniteTokens(const float* data, std::uint32_t n_tokens,
                         std::size_t per_token, std::uint8_t* flags,
                         hipStream_t stream) {
  if (n_tokens == 0) return;
  (void)hipMemsetAsync(flags, 0, n_tokens, stream);
  hipLaunchKernelGGL(FlagNonFiniteTokensKernel, dim3(n_tokens), dim3(256), 0,
                     stream, data, per_token, flags);
}

void SiluMul(const float* gate, const float* up, float* out,
             std::size_t count, hipStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + 255) / 256;
  hipLaunchKernelGGL(SiluMulKernel, dim3(blocks), dim3(256), 0, stream, gate,
                     up, out, count);
}

void AddResidual(float* a, const float* b, std::size_t count,
                 hipStream_t stream) {
  if (count == 0) return;
  const std::size_t blocks = (count + 255) / 256;
  hipLaunchKernelGGL(AddResidualKernel, dim3(blocks), dim3(256), 0, stream, a,
                     b, count);
}

void MoeEpilogueAdd2F32(const float* expert_out, const float* weights,
                        const float* shared_out, float* hidden,
                        std::uint32_t n_tokens, std::uint32_t top_k,
                        std::uint32_t hidden_dim, hipStream_t stream) {
  if (n_tokens == 0) return;
  const std::uint32_t hd4 = hidden_dim >> 2;
  const dim3 grid((hd4 + 255) / 256, n_tokens);
  hipLaunchKernelGGL(MoeEpilogueAdd2F32Kernel, grid, dim3(256), 0, stream,
                     expert_out, weights, shared_out, hidden, top_k, hidden_dim);
}

void MoeEpilogueAdd2F16(const __half* expert_out, const float* weights,
                        const float* shared_out, float* hidden,
                        std::uint32_t n_tokens, std::uint32_t top_k,
                        std::uint32_t hidden_dim, hipStream_t stream) {
  if (n_tokens == 0) return;
  const std::uint32_t hd4 = hidden_dim >> 2;
  const dim3 grid((hd4 + 255) / 256, n_tokens);
  hipLaunchKernelGGL(MoeEpilogueAdd2F16Kernel, grid, dim3(256), 0, stream,
                     expert_out, weights, shared_out, hidden, top_k, hidden_dim);
}

void StoreKvF16(const float* k_in, const float* v_in, __half* k_cache,
                __half* v_cache, std::uint32_t n_tokens,
                std::uint32_t start_pos, std::uint32_t n_kv_heads,
                std::uint32_t head_dim, hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(StoreKvF16Kernel, dim3(n_tokens), dim3(256), 0, stream,
                     k_in, v_in, k_cache, v_cache, start_pos, n_kv_heads,
                     head_dim);
}

void F16AttentionSinkDecode(const float* q, const __half* k_cache,
                            const __half* v_cache, const float* sinks,
                            float* out, std::uint32_t seq_len,
                            std::uint32_t sliding_window,
                            std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                            std::uint32_t head_dim, float scale,
                            hipStream_t stream) {
  if (seq_len == 0) return;
  hipLaunchKernelGGL(F16AttentionSinkKernel, dim3(1, n_q_heads),
                     dim3(head_dim), 0, stream, q, k_cache, v_cache, sinks, out,
                     seq_len - 1, sliding_window, n_q_heads, n_kv_heads,
                     head_dim, scale);
}

void F16AttentionSinkPrefill(const float* q, const __half* k_cache,
                             const __half* v_cache, const float* sinks,
                             float* out, std::uint32_t n_tokens,
                             std::uint32_t start_pos,
                             std::uint32_t sliding_window,
                             std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                             std::uint32_t head_dim, float scale,
                             hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(F16AttentionSinkKernel, dim3(n_tokens, n_q_heads),
                     dim3(head_dim), 0, stream, q, k_cache, v_cache, sinks, out,
                     start_pos, sliding_window, n_q_heads, n_kv_heads,
                     head_dim, scale);
}

std::int32_t Argmax(const float* logits, std::uint32_t vocab_size,
                    std::int32_t* d_out, hipStream_t stream) {
  hipLaunchKernelGGL(ArgmaxKernel, dim3(1), dim3(256), 0, stream, logits,
                     vocab_size, d_out);
  std::int32_t host = 0;
  (void)hipMemcpyAsync(&host, d_out, sizeof(host), hipMemcpyDeviceToHost,
                       stream);
  (void)hipStreamSynchronize(stream);
  return host;
}

void ArgmaxBatch(const float* logits, std::uint32_t n_rows,
                 std::uint32_t vocab_size, std::int32_t* d_out,
                 std::int32_t* host_out, hipStream_t stream, void* scratch) {
  if (n_rows == 0) return;
  if (scratch != nullptr) {
    auto* parts = static_cast<ArgmaxPair*>(scratch);
    hipLaunchKernelGGL(ArgmaxBatchStage1Kernel, dim3(n_rows, kArgmaxSplits),
                       dim3(256), 0, stream, logits, vocab_size, parts);
    hipLaunchKernelGGL(ArgmaxBatchStage2Kernel, dim3(n_rows), dim3(1), 0,
                       stream, parts, d_out);
  } else {
    hipLaunchKernelGGL(ArgmaxBatchKernel, dim3(n_rows), dim3(256), 0, stream,
                       logits, vocab_size, d_out);
  }
  (void)hipMemcpyAsync(host_out, d_out, n_rows * sizeof(std::int32_t),
                       hipMemcpyDeviceToHost, stream);
  (void)hipStreamSynchronize(stream);
}

}  // namespace mbufo::models::flint::kernels
