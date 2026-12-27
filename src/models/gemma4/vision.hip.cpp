#include "src/models/gemma4/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/kernels/kernels.hpp"

namespace mbufo::models::gemma4 {
namespace {

// Patch geometry of the unified projector (llama.cpp PROJECTOR_TYPE_GEMMA4UV:
// base patch 16 pooled 3x3 into one 48px conv patch).
constexpr std::uint32_t kPatch = 48;
constexpr std::uint32_t kPatchDim = kPatch * kPatch * 3;  // 6912
constexpr std::uint32_t kMaxSoftTokens = 1120;
constexpr std::uint32_t kDefaultMaxTokens = 280;
constexpr std::uint32_t kMinSoftTokens = 70;
constexpr float kLnEps = 1e-5F;   // nn.LayerNorm default
constexpr float kRmsEps = 1e-6F;  // text model rms_eps

__global__ void LayerNormKernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b, float* __restrict__ out,
                                std::uint32_t cols, float eps) {
  const std::uint32_t row = blockIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * cols;
  float* yr = out + static_cast<std::size_t>(row) * cols;
  __shared__ float ssum[256];
  __shared__ float ssq[256];
  float s = 0.0F, sq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float v = xr[i];
    s += v;
    sq += v * v;
  }
  ssum[threadIdx.x] = s;
  ssq[threadIdx.x] = sq;
  __syncthreads();
#pragma unroll
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < static_cast<std::uint32_t>(stride)) {
      ssum[threadIdx.x] += ssum[threadIdx.x + stride];
      ssq[threadIdx.x] += ssq[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = ssum[0] / static_cast<float>(cols);
  float var = ssq[0] / static_cast<float>(cols) - mean * mean;
  var = var > 0.0F ? var : 0.0F;
  const float inv = 1.0F / std::sqrt(var + eps);
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
  }
}

__global__ void BiasAddKernel(float* __restrict__ x, const float* __restrict__ bias,
                              std::uint32_t cols, std::size_t total) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    x[i] += bias[i % cols];
  }
}

__global__ void AddPosKernel(float* __restrict__ x, const float* __restrict__ pos,
                             std::uint32_t cols, std::uint32_t grid_w,
                             std::uint32_t n_pos) {
  const std::uint32_t row = blockIdx.x;
  if (row >= grid_w * 65535u) return;
  const std::uint32_t px = row % grid_w;
  const std::uint32_t py = row / grid_w;
  const std::uint32_t cx = std::min(px, n_pos - 1);
  const std::uint32_t cy = std::min(py, n_pos - 1);
  float* yr = x + static_cast<std::size_t>(row) * cols;
  const float* tx = pos + static_cast<std::size_t>(cx) * cols;
  const float* ty = pos + (static_cast<std::size_t>(n_pos) + cy) * cols;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    yr[i] += tx[i] + ty[i];
  }
}

// --- SigLIP encoder kernels (gemma4v projector, e.g. Gemma4 26B) ---
// 2D NEOX RoPE over [tokens][heads][HD]: first half rotates by pos_x,
// second half by pos_y, theta=100, pairs (i, i+HD/4) within each half.
template <std::uint32_t HD>
__global__ void Rope2dKernel(float* __restrict__ x, const std::int32_t* __restrict__ pos_x,
                             const std::int32_t* __restrict__ pos_y,
                             std::uint32_t heads) {
  constexpr std::uint32_t kHalf = HD / 2;
  constexpr std::uint32_t kPair = HD / 4;
  __shared__ float sh[HD];
  const std::uint32_t tok = blockIdx.x / heads;
  const std::uint32_t head = blockIdx.x % heads;
  float* row = x + (static_cast<std::size_t>(tok) * heads + head) * HD;
  if (threadIdx.x < HD) sh[threadIdx.x] = row[threadIdx.x];
  __syncthreads();
  const std::uint32_t d = threadIdx.x;
  if (d >= HD) return;
  const std::uint32_t half = d / kHalf;
  const std::uint32_t dd = d % kHalf;
  const std::uint32_t pair = dd % kPair;
  const float ang = static_cast<float>(half == 0 ? pos_x[tok] : pos_y[tok]) *
                    std::pow(100.0F, -2.0F * static_cast<float>(pair) /
                                         static_cast<float>(kHalf));
  const float c = std::cos(ang), sn = std::sin(ang);
  const float x0 = sh[half * kHalf + pair];
  const float x1 = sh[half * kHalf + pair + kPair];
  row[d] = (dd < kPair) ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
}

// [tokens][heads][HD] F32 -> [heads][tokens][HD] F16 (block per head*token).
template <std::uint32_t HD>
__global__ void TransposeToHeadsKernel(const float* __restrict__ src, __half* __restrict__ dst,
                                       std::uint32_t heads) {
  const std::uint32_t tok = blockIdx.x / heads;
  const std::uint32_t head = blockIdx.x % heads;
  const std::uint32_t d = threadIdx.x;
  if (d >= HD) return;
  dst[(static_cast<std::size_t>(head) * gridDim.x / heads + tok) * HD + d] =
      __float2half(src[(static_cast<std::size_t>(tok) * heads + head) * HD + d]);
}

// [tokens][heads][HD] F32 -> [heads][HD][tokens] F16 (V transposed for PV GEMM).
template <std::uint32_t HD>
__global__ void TransposeVKernel(const float* __restrict__ src, __half* __restrict__ dst,
                                 std::uint32_t heads, std::uint32_t tokens) {
  const std::uint32_t head = blockIdx.x / tokens;
  const std::uint32_t tok = blockIdx.x % tokens;
  const std::uint32_t d = threadIdx.x;
  if (d >= HD) return;
  dst[(static_cast<std::size_t>(head) * HD + d) * tokens + tok] =
      __float2half(src[(static_cast<std::size_t>(tok) * heads + head) * HD + d]);
}

// [heads][tokens][HD] F32 -> [tokens][heads][HD] F32.
template <std::uint32_t HD>
__global__ void TransposeBackKernel(const float* __restrict__ src, float* __restrict__ dst,
                                    std::uint32_t heads) {
  const std::uint32_t tok = blockIdx.x / heads;
  const std::uint32_t head = blockIdx.x % heads;
  const std::uint32_t d = threadIdx.x;
  if (d >= HD) return;
  dst[(static_cast<std::size_t>(tok) * heads + head) * HD + d] =
      src[(static_cast<std::size_t>(head) * (gridDim.x / heads) + tok) * HD + d];
}

__global__ void SoftmaxRowsKernel(float* __restrict__ s, std::uint32_t cols) {
  __shared__ float red[256];
  const std::uint32_t row = blockIdx.x;
  float* r = s + static_cast<std::size_t>(row) * cols;
  float mx = -INFINITY;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) mx = fmaxf(mx, r[i]);
  red[threadIdx.x] = mx;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (threadIdx.x < static_cast<std::uint32_t>(st)) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + st]);
    __syncthreads();
  }
  mx = red[0];
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    r[i] = expf(r[i] - mx);
    sum += r[i];
  }
  red[threadIdx.x] = sum;
  __syncthreads();
  for (int st = 128; st > 0; st >>= 1) {
    if (threadIdx.x < static_cast<std::uint32_t>(st)) red[threadIdx.x] += red[threadIdx.x + st];
    __syncthreads();
  }
  const float inv = 1.0F / red[0];
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) r[i] *= inv;
}

// gate = gelu_quick(gate) * up  (ggml GELU_QUICK: tanh approximation)
__global__ void GeluQuickMulKernel(float* __restrict__ gate, const float* __restrict__ up,
                                   std::size_t total) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    const float x = gate[i];
    const float g = 0.5F * x *
                    (1.0F + tanhf(0.7978845608028654F * x * (1.0F + 0.044715F * x * x)));
    gate[i] = g * up[i];
  }
}

// 3x3 average pool over the patch grid, scaled by sqrt(dim).
__global__ void Pool3x3Kernel(const float* __restrict__ x, float* __restrict__ out,
                              std::uint32_t gw3, std::uint32_t dim, float scale) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t ty = tok / (gw3 / 3u);
  const std::uint32_t tx = tok % (gw3 / 3u);
  float* yr = out + static_cast<std::size_t>(tok) * dim;
  for (std::uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
    float acc = 0.0F;
#pragma unroll
    for (std::uint32_t ky = 0; ky < 3; ++ky)
#pragma unroll
      for (std::uint32_t kx = 0; kx < 3; ++kx) {
        const std::uint32_t src_tok = (ty * 3u + ky) * gw3 + (tx * 3u + kx);
        acc += x[static_cast<std::size_t>(src_tok) * dim + d];
      }
    yr[d] = acc * (scale / 9.0F);
  }
}

__global__ void StdScaleKernel(float* __restrict__ x, const float* __restrict__ bias,
                               const float* __restrict__ scale, std::uint32_t cols,
                               std::size_t total) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    const std::uint32_t c = static_cast<std::uint32_t>(i % cols);
    x[i] = (x[i] - bias[c]) * scale[c];
  }
}

__global__ void ClampKernel(float* __restrict__ x, std::size_t total, float lo,
                            float hi) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    x[i] = fminf(fmaxf(x[i], lo), hi);
  }
}

__global__ void CopyClampKernel(float* __restrict__ dst,
                                const float* __restrict__ src, std::size_t total,
                                float lo, float hi) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    dst[i] = fminf(fmaxf(src[i], lo), hi);
  }
}

__global__ void AddInPlaceKernel(float* __restrict__ dst, const float* __restrict__ src,
                                 std::size_t total) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    dst[i] += src[i];
  }
}

// --- Conformer audio kernels (gemma4a, E2B/E4B) ---
// Subsampling Conv2D: kernel 3x3, stride 2, pad 1. in [Cin][H][W],
// weight [Cout][Cin][3][3] (gguf storage kx + 3*ky + 9*cin + 9*Cin*oc).
__global__ void Conv2dS2Kernel(const float* __restrict__ in,
                               const float* __restrict__ w,
                               float* __restrict__ out, std::uint32_t cin,
                               std::uint32_t cout, std::uint32_t h,
                               std::uint32_t width, std::uint32_t hout,
                               std::uint32_t wout) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
  const std::size_t total =
      static_cast<std::size_t>(cout) * hout * wout;
  if (idx >= total) return;
  const std::uint32_t ox = static_cast<std::uint32_t>(idx % wout);
  const std::uint32_t oy = static_cast<std::uint32_t>((idx / wout) % hout);
  const std::uint32_t oc = static_cast<std::uint32_t>(idx / (wout * hout));
  float acc = 0.0F;
  for (std::uint32_t c = 0; c < cin; ++c) {
    for (std::uint32_t ky = 0; ky < 3; ++ky) {
      const std::int32_t iy = static_cast<std::int32_t>(oy * 2 + ky) - 1;
      if (iy < 0 || iy >= static_cast<std::int32_t>(h)) continue;
      for (std::uint32_t kx = 0; kx < 3; ++kx) {
        const std::int32_t ix = static_cast<std::int32_t>(ox * 2 + kx) - 1;
        if (ix < 0 || ix >= static_cast<std::int32_t>(width)) continue;
        // GGUF conv weight storage is [KW][KH][IC][OC] with KW over the
        // frequency axis (ggml ne0 after the input transpose): element
        // (ktime=kx, kfreq=ky) sits at ky + 3*kx within the 3x3 block.
        acc += w[((static_cast<std::size_t>(oc) * cin + c) * 9) + ky + 3 * kx] *
               in[(static_cast<std::size_t>(c) * h + iy) * width + ix];
      }
    }
  }
  out[idx] = acc;
}

// LayerNorm over channels per (freq,time) position + weight + ReLU.
template <std::uint32_t C>
__global__ void ChannelNormReluKernel(const float* __restrict__ in,
                                      const float* __restrict__ w,
                                      float* __restrict__ out,
                                      std::uint32_t positions) {
  __shared__ float sh[C];
  const float v = in[static_cast<std::size_t>(threadIdx.x) *
                         static_cast<std::size_t>(positions) +
                     blockIdx.x];
  sh[threadIdx.x] = v;
  __syncthreads();
  float mean = 0.0F, var = 0.0F;
  for (std::uint32_t c = 0; c < C; ++c) mean += sh[c];
  mean /= static_cast<float>(C);
  for (std::uint32_t c = 0; c < C; ++c) {
    const float d = sh[c] - mean;
    var += d * d;
  }
  var /= static_cast<float>(C);
  const float inv = rsqrtf(var + 1e-6F);
  float y = (v - mean) * inv * w[threadIdx.x];
  out[static_cast<std::size_t>(threadIdx.x) * positions + blockIdx.x] =
      y > 0.0F ? y : 0.0F;
}

// [Cout][F][T] -> [T][F*Cout] with index f + Fdim*c (ggml permute+reshape).
__global__ void FlattenConvKernel(const float* __restrict__ in,
                                  float* __restrict__ out, std::uint32_t cout,
                                  std::uint32_t fdim, std::uint32_t t) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(cout) * fdim * t;
  if (idx >= total) return;
  const std::uint32_t tt = static_cast<std::uint32_t>(idx % t);
  const std::uint32_t rem = static_cast<std::uint32_t>(idx / t);
  const std::uint32_t f = rem % fdim;
  const std::uint32_t c = rem / fdim;
  // ggml permute(1,2,0,3)+cont+reshape: j = c + cout*f (freq-major blocks).
  out[static_cast<std::size_t>(tt) * (fdim * cout) + f * cout + c] = in[idx];
}

__global__ void SiluInPlaceKernel(float* __restrict__ x, std::size_t total) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    x[i] = x[i] / (1.0F + expf(-x[i]));
  }
}

// GLU: in [T][2*D] -> out [T][D] = first * sigmoid(second).
__global__ void GluKernel(const float* __restrict__ in, float* __restrict__ out,
                          std::size_t total, std::uint32_t d) {
  for (std::size_t idx = blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += gridDim.x * blockDim.x) {
    const std::size_t t = idx / d;
    const std::uint32_t c = static_cast<std::uint32_t>(idx % d);
    const float g = in[t * 2 * d + d + c];
    out[idx] = in[t * 2 * d + c] / (1.0F + expf(-g));
  }
}

// Causal depthwise conv (kernel 5): out[t][c] = bias[c] +
// sum_k w[k][c] * in[t-4+k][c] (zero outside), w layout [5][C] (k fastest).
__global__ void DwConvKernel(const float* __restrict__ in,
                             const float* __restrict__ w,
                             const float* __restrict__ bias, float* __restrict__ out,
                             std::uint32_t t_count, std::uint32_t dim) {
  const std::size_t idx = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                          threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(t_count) * dim;
  if (idx >= total) return;
  const std::uint32_t t = static_cast<std::uint32_t>(idx / dim);
  const std::uint32_t c = static_cast<std::uint32_t>(idx % dim);
  float acc = bias != nullptr ? bias[c] : 0.0F;
#pragma unroll
  for (std::uint32_t k = 0; k < 5; ++k) {
    const std::int32_t src = static_cast<std::int32_t>(t) - 4 +
                             static_cast<std::int32_t>(k);
    if (src < 0) continue;
    acc += w[k + 5u * c] * in[static_cast<std::size_t>(src) * dim + c];
  }
  out[idx] = acc;
}

// Gemma4a chunked local attention: block = (chunk, head), 12 warps (one per
// query). Window S=24 keys (12 past + current chunk 12), RPE positions
// p=12-dist, softcap 50, additive causal mask replicated from the host
// mask generation (allowed iff 0<=gk<n_pos && gk<=gq && (gq-gk)<12).
__global__ void ChunkAttnKernel(const float* __restrict__ Q,
                                const float* __restrict__ K,
                                const float* __restrict__ V,
                                const float* __restrict__ RPE,
                                const float* __restrict__ per_dim,
                                const float* __restrict__ per_dim_k,
                                float* __restrict__ Out, std::uint32_t n_pos,
                                std::uint32_t heads, float q_scale,
                                float k_scale) {
  constexpr std::uint32_t kChunk = 12, kPast = 12, kWin = 24, kRpe = 13;
  constexpr std::uint32_t kDim = 128;  // conformer head dim (1024/8)
  __shared__ float wgt[kChunk * kWin];
  const std::uint32_t chunk = blockIdx.x / heads;
  const std::uint32_t head = blockIdx.x % heads;
  const std::uint32_t warp = threadIdx.x / 32;
  const std::uint32_t lane = threadIdx.x % 32;
  const std::int32_t gq = static_cast<std::int32_t>(chunk * kChunk + warp);
  float qv[4];
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i) {
    const std::uint32_t d = lane + 32u * i;
    float v = 0.0F;
    if (gq >= 0 && gq < static_cast<std::int32_t>(n_pos))
      v = Q[static_cast<std::size_t>(gq) * 1024 + head * kDim + d];
    v *= q_scale;
    if (per_dim != nullptr) v *= per_dim[d];
    qv[i] = v;
  }
  float partial[kWin];
#pragma unroll
  for (std::uint32_t kk = 0; kk < kWin; ++kk) {
    const std::int32_t gk = static_cast<std::int32_t>(chunk * kChunk) -
                            static_cast<std::int32_t>(kPast) +
                            static_cast<std::int32_t>(kk);
    float s = 0.0F;
    if (gk >= 0 && gk < static_cast<std::int32_t>(n_pos)) {
      const std::int32_t dist = gq - gk;
      const std::int32_t p = static_cast<std::int32_t>(kPast) - dist;
      const float* krow = K + static_cast<std::size_t>(gk) * 1024 + head * kDim;
      const float* rrow = (p >= 0 && p < static_cast<std::int32_t>(kRpe))
                              ? RPE + static_cast<std::size_t>(p) * 1024 +
                                    head * kDim
                              : nullptr;
#pragma unroll
      for (std::uint32_t i = 0; i < 4; ++i) {
        const std::uint32_t d = lane + 32u * i;
        float kv = krow[d] * k_scale;
        if (per_dim_k != nullptr) kv *= per_dim_k[d];
        s += qv[i] * kv;
        if (rrow != nullptr) s += qv[i] * rrow[d];
      }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      s += __shfl_xor_sync(0xffffffffffffffffull, s, off);
    partial[kk] = s;
  }
  if (lane == 0) {
    float mx = -INFINITY;
    float sc[kWin];
#pragma unroll
    for (std::uint32_t kk = 0; kk < kWin; ++kk) {
      const std::int32_t gk = static_cast<std::int32_t>(chunk * kChunk) -
                              static_cast<std::int32_t>(kPast) +
                              static_cast<std::int32_t>(kk);
      const std::int32_t dist = gq - gk;
      const bool allowed = gk >= 0 &&
                           gk < static_cast<std::int32_t>(n_pos) && gk <= gq &&
                           dist < static_cast<std::int32_t>(kPast);
      float v = 50.0F * tanhf(partial[kk] / 50.0F);
      if (!allowed) v -= 1e9F;
      sc[kk] = v;
      mx = fmaxf(mx, v);
    }
    float sum = 0.0F;
#pragma unroll
    for (std::uint32_t kk = 0; kk < kWin; ++kk) {
      sc[kk] = expf(sc[kk] - mx);
      sum += sc[kk];
    }
    const float inv = 1.0F / sum;
#pragma unroll
    for (std::uint32_t kk = 0; kk < kWin; ++kk)
      wgt[warp * kWin + kk] = sc[kk] * inv;
  }
  __syncthreads();
  if (gq < 0 || gq >= static_cast<std::int32_t>(n_pos)) return;
#pragma unroll
  for (std::uint32_t i = 0; i < 4; ++i) {
    const std::uint32_t d = lane + 32u * i;
    float acc = 0.0F;
#pragma unroll
    for (std::uint32_t kk = 0; kk < kWin; ++kk) {
      const std::int32_t gk = static_cast<std::int32_t>(chunk * kChunk) -
                              static_cast<std::int32_t>(kPast) +
                              static_cast<std::int32_t>(kk);
      if (gk < 0 || gk >= static_cast<std::int32_t>(n_pos)) continue;
      acc += wgt[warp * kWin + kk] *
             V[static_cast<std::size_t>(gk) * 1024 + head * kDim + d];
    }
    Out[static_cast<std::size_t>(gq) * 1024 + head * kDim + d] = acc;
  }
}

// Canvas sizing mirroring llama.cpp img_tool::calc_size_preserved_ratio
// with the GEMMA4UV limits (min 40 / max 280 soft tokens, align = patch).
struct CanvasLayout {
  std::uint32_t canvas_w{0}, canvas_h{0};
  std::uint32_t new_w{0}, new_h{0};
  std::uint32_t off_x{0}, off_y{0};
  std::uint32_t grid_w{0}, grid_h{0};
};

CanvasLayout LayoutForImage(std::uint32_t w, std::uint32_t h) {
  constexpr std::uint32_t kAlign = kPatch;
  constexpr double kMinPixels = static_cast<double>(40) * kPatch * kPatch;
  constexpr double kMaxPixels = static_cast<double>(280) * kPatch * kPatch;
  auto round_by = [](double x) {
    return static_cast<std::uint32_t>(std::lround(x / kAlign)) * kAlign;
  };
  auto ceil_by = [](double x) {
    return static_cast<std::uint32_t>(std::ceil(x / kAlign)) * kAlign;
  };
  auto floor_by = [](double x) {
    return static_cast<std::uint32_t>(std::floor(x / kAlign)) * kAlign;
  };
  std::uint32_t w_bar = std::max(kAlign, round_by(w));
  std::uint32_t h_bar = std::max(kAlign, round_by(h));
  const double area = static_cast<double>(w) * h;
  if (area > kMaxPixels) {
    const double beta = std::sqrt(area / kMaxPixels);
    h_bar = std::max(kAlign, floor_by(h / beta));
    w_bar = std::max(kAlign, floor_by(w / beta));
  } else if (area < kMinPixels) {
    const double beta = std::sqrt(kMinPixels / area);
    h_bar = ceil_by(h * beta);
    w_bar = ceil_by(w * beta);
  }
  CanvasLayout lay;
  lay.canvas_w = w_bar;
  lay.canvas_h = h_bar;
  const float scale = std::min(static_cast<float>(w_bar) / static_cast<float>(w),
                               static_cast<float>(h_bar) / static_cast<float>(h));
  lay.new_w = std::min(static_cast<std::uint32_t>(std::ceil(w * scale)), w_bar);
  lay.new_h = std::min(static_cast<std::uint32_t>(std::ceil(h * scale)), h_bar);
  lay.off_x = (w_bar - lay.new_w) / 2;
  lay.off_y = (h_bar - lay.new_h) / 2;
  lay.grid_w = w_bar / kPatch;
  lay.grid_h = h_bar / kPatch;
  return lay;
}

// Bilinear resize (llama.cpp resize_bilinear mapping: align-corners,
// u8 truncation) into the fitted rect, black padding outside, then
// patchify channel-major: [patch][c][ky][kx] = pixel/255.
std::vector<float> ResizeToPatches(const core::Image& image,
                                   const CanvasLayout& lay) {
  const std::uint32_t iw = image.width, ih = image.height;
  const auto& px = image.pixels;
  std::vector<float> out(static_cast<std::size_t>(lay.grid_w) * lay.grid_h *
                         kPatchDim);
  const float x_ratio = lay.new_w > 1
                            ? static_cast<float>(iw - 1) / (lay.new_w - 1)
                            : 0.0F;
  const float y_ratio = lay.new_h > 1
                            ? static_cast<float>(ih - 1) / (lay.new_h - 1)
                            : 0.0F;
  auto src_px = [&](std::uint32_t x, std::uint32_t y, int c) -> float {
    const float fx = x * x_ratio;
    const float fy = y * y_ratio;
    const std::uint32_t x0 = std::min(static_cast<std::uint32_t>(fx), iw - 1);
    const std::uint32_t y0 = std::min(static_cast<std::uint32_t>(fy), ih - 1);
    const std::uint32_t x1 = std::min(x0 + 1, iw - 1);
    const std::uint32_t y1 = std::min(y0 + 1, ih - 1);
    const float xf = fx - static_cast<float>(x0);
    const float yf = fy - static_cast<float>(y0);
    auto P = [&](std::uint32_t X, std::uint32_t Y) -> float {
      return static_cast<float>(px[(static_cast<std::size_t>(Y) * iw + X) * 3 + c]);
    };
    const float top = P(x0, y0) + (P(x1, y0) - P(x0, y0)) * xf;
    const float bot = P(x0, y1) + (P(x1, y1) - P(x0, y1)) * xf;
    const float v = top + (bot - top) * yf;
    return static_cast<float>(static_cast<std::uint8_t>(v)) / 255.0F;
  };
  for (std::uint32_t oy = 0; oy < lay.canvas_h; ++oy) {
    const bool in_y = oy >= lay.off_y && oy < lay.off_y + lay.new_h;
    const std::uint32_t gy = oy / kPatch, ky = oy % kPatch;
    for (std::uint32_t ox = 0; ox < lay.canvas_w; ++ox) {
      const bool in_x = ox >= lay.off_x && ox < lay.off_x + lay.new_w;
      if (!in_y || !in_x) continue;  // black padding (already zero)
      const std::uint32_t gx = ox / kPatch, kx = ox % kPatch;
      float* dst = out.data() +
                   (static_cast<std::size_t>(gy) * lay.grid_w + gx) * kPatchDim;
      for (int c = 0; c < 3; ++c) {
        dst[static_cast<std::size_t>(c) * kPatch * kPatch + ky * kPatch + kx] =
            src_px(ox - lay.off_x, oy - lay.off_y, c);
      }
    }
  }
  return out;
}

// 16px patchify for the SigLIP conv path: patches [n][768] with index
// kx + 16*ky + 256*c (ggml conv weight layout), values pixel/255*2-1 on the
// same canvas (black pad -> -1 after scaling, matching llama inp_raw).
std::vector<float> ResizeToPatches16(const core::Image& image,
                                     const CanvasLayout& lay) {
  const std::uint32_t iw = image.width, ih = image.height;
  const auto& px = image.pixels;
  std::vector<float> out(
      static_cast<std::size_t>(lay.grid_w * 3u) * (lay.grid_h * 3u) * 768u);
  const float x_ratio = lay.new_w > 1
                            ? static_cast<float>(iw - 1) / (lay.new_w - 1)
                            : 0.0F;
  const float y_ratio = lay.new_h > 1
                            ? static_cast<float>(ih - 1) / (lay.new_h - 1)
                            : 0.0F;
  auto src_px = [&](std::uint32_t x, std::uint32_t y, int c) -> float {
    const float fx = x * x_ratio;
    const float fy = y * y_ratio;
    const std::uint32_t x0 = std::min(static_cast<std::uint32_t>(fx), iw - 1);
    const std::uint32_t y0 = std::min(static_cast<std::uint32_t>(fy), ih - 1);
    const std::uint32_t x1 = std::min(x0 + 1, iw - 1);
    const std::uint32_t y1 = std::min(y0 + 1, ih - 1);
    const float xf = fx - static_cast<float>(x0);
    const float yf = fy - static_cast<float>(y0);
    auto P = [&](std::uint32_t X, std::uint32_t Y) -> float {
      return static_cast<float>(px[(static_cast<std::size_t>(Y) * iw + X) * 3 + c]);
    };
    const float top = P(x0, y0) + (P(x1, y0) - P(x0, y0)) * xf;
    const float bot = P(x0, y1) + (P(x1, y1) - P(x0, y1)) * xf;
    const float v = top + (bot - top) * yf;
    return static_cast<float>(static_cast<std::uint8_t>(v)) / 255.0F;
  };
  const std::uint32_t gw3 = lay.grid_w * 3u;
  for (std::uint32_t gy = 0; gy < lay.grid_h * 3u; ++gy) {
    for (std::uint32_t gx = 0; gx < gw3; ++gx) {
      float* dst = out.data() +
                   (static_cast<std::size_t>(gy) * gw3 + gx) * 768u;
      for (std::uint32_t i = 0; i < 768u; ++i) dst[i] = -1.0F;
      for (std::uint32_t ky = 0; ky < 16; ++ky) {
        const std::uint32_t oy = gy * 16u + ky;
        if (oy < lay.off_y || oy >= lay.off_y + lay.new_h) continue;
        for (std::uint32_t kx = 0; kx < 16; ++kx) {
          const std::uint32_t ox = gx * 16u + kx;
          if (ox < lay.off_x || ox >= lay.off_x + lay.new_w) continue;
          for (int c = 0; c < 3; ++c) {
            dst[kx + 16u * ky + 256u * static_cast<std::uint32_t>(c)] =
                src_px(ox - lay.off_x, oy - lay.off_y, c) * 2.0F - 1.0F;
          }
        }
      }
    }
  }
  return out;
}

std::uint16_t FloatToHalfBits(float f) {
  unsigned u;
  std::memcpy(&u, &f, sizeof u);
  const int sign = static_cast<int>((u >> 16) & 0x8000u);
  int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
  const unsigned mant = u & 0x7FFFFFu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  return static_cast<std::uint16_t>(sign | (exp << 10) | (mant >> 13));
}

}  // namespace

struct Gemma4Vision::Impl {
  // Device weights (F32 unless noted).
  float* patch_w_f16_as_half{nullptr};  // __half storage, patch GEMM
  __half* patch_w{nullptr};
  float* patch_bias{nullptr};
  float* norm1_w{nullptr};
  float* norm1_b{nullptr};
  float* norm2_w{nullptr};
  float* norm2_b{nullptr};
  float* norm3_w{nullptr};
  float* norm3_b{nullptr};
  float* pos{nullptr};       // [2][pos_n][hidden] (1120 on 12B, varies)
  std::uint32_t pos_n{1120};
  __half* mm_proj{nullptr};  // [hidden][hidden]
  __half* mm_a_proj{nullptr};  // [hidden][640] audio projection
  float* ones640{nullptr};
  float* ones{nullptr};      // RMSNorm gamma = 1
  // SigLIP encoder path (gemma4v, e.g. 26B): full ViT tower at sig_dim.
  bool siglip{false};
  std::uint32_t sig_dim{1152};
  std::uint32_t sig_heads{16};
  std::uint32_t sig_ff{4304};
  std::uint32_t sig_npos{10240};
  float sig_eps{1e-6F};
  __half* sig_patch_w{nullptr};   // [1152][768] conv flattened
  float* sig_pos{nullptr};        // [2][sig_npos][1152] as stored
  float* sig_std_bias{nullptr};
  float* sig_std_scale{nullptr};
  __half* sig_mm_proj{nullptr};   // [hidden][1152]
  // Gemma4ClippableLinear ranges (llama.cpp clamp_info_map): present on
  // E2B/E4B tower weights, absent (identity) on 26B.
  struct ClampInfo {
    bool has_in{false}, has_out{false};
    float in_min{-3.4028235e38F}, in_max{3.4028235e38F};
    float out_min{-3.4028235e38F}, out_max{3.4028235e38F};
  };
  struct SigLayer {
    float *ln1{nullptr}, *ln2{nullptr}, *attn_post{nullptr}, *ffn_post{nullptr};
    float *q_norm{nullptr}, *k_norm{nullptr};
    __half *wq{nullptr}, *wk{nullptr}, *wv{nullptr}, *wo{nullptr};
    __half *wgate{nullptr}, *wup{nullptr}, *wdown{nullptr};
    ClampInfo cq, ck, cv, co, cgate, cup, cdown;
  };
  ClampInfo sig_mm_clamp;
  // Conformer audio path (gemma4a, E2B/E4B): mel subsampling + 12 blocks.
  bool audio_conformer{false};
  std::uint32_t aud_dim{1024};
  std::uint32_t aud_heads{8};
  std::uint32_t aud_ff{4096};
  std::uint32_t aud_out_dim{1536};
  float* a_sscp_w0{nullptr};    // conv1d.0 [128][9] F32 (1 input channel)
  float* a_sscp_norm0{nullptr};
  float* a_sscp_w1{nullptr};    // conv1d.1 [32][128][9] F32
  float* a_sscp_norm1{nullptr};
  __half* a_inp_proj{nullptr};  // [1024][1024]
  __half* a_out_proj{nullptr};  // [1536][1024]
  float* a_out_bias{nullptr};
  struct AudioLayer {
    float *ff_norm{nullptr}, *ff_post{nullptr}, *ff_norm1{nullptr}, *ff_post1{nullptr};
    float *attn_pre{nullptr}, *attn_post{nullptr}, *conv_pre{nullptr}, *conv_post{nullptr};
    float *ln2{nullptr}, *per_dim_scale{nullptr}, *per_dim_k_scale{nullptr};
    float* conv_dw{nullptr};
    float* conv_dw_bias{nullptr};
    __half *ff_up{nullptr}, *ff_down{nullptr}, *ff_up1{nullptr}, *ff_down1{nullptr};
    __half *wq{nullptr}, *wk{nullptr}, *wv{nullptr}, *wo{nullptr}, *wk_rel{nullptr};
    __half *conv_pw1{nullptr}, *conv_pw2{nullptr};
    ClampInfo cff_up, cff_down, cff_up1, cff_down1, cq, ck, cv, co, ckrel, cpw1, cpw2;
  };
  std::vector<AudioLayer> a_layers;
  ClampInfo a_inp_clamp, a_out_clamp, a_mm_clamp;
  std::vector<SigLayer> sig_layers;
  // SigLIP scratch (F32 unless noted).
  float *s_x{nullptr}, *s_tmp{nullptr}, *s_q{nullptr}, *s_k{nullptr}, *s_v{nullptr};
  float *s_o{nullptr}, *s_gate{nullptr}, *s_up{nullptr}, *s_pool{nullptr};
  float *s_scores{nullptr};
  __half *s_tmp16{nullptr}, *s_q16{nullptr}, *s_k16{nullptr}, *s_vt{nullptr};
  __half *s_scores16{nullptr}, *s_attnh{nullptr};
  std::size_t s_x_cap{0}, s_tmp_cap{0}, s_qkv_cap{0}, s_ff_cap{0}, s_pool_cap{0};
  std::size_t s_scores_cap{0}, s_heads_cap{0};
  std::int32_t* s_pos_x{nullptr};
  std::int32_t* s_pos_y{nullptr};
  std::size_t s_pos_cap{0};
  // Scratch (grown on demand, guarded by mutex).
  float* patches{nullptr};
  std::size_t patches_cap{0};
  float* buf{nullptr};
  std::size_t buf_cap{0};
  __half* buf16{nullptr};
  std::size_t buf16_cap{0};
  mutable std::mutex mutex;

  ~Impl() {
    auto free_all = [](auto*& p) {
      if (p != nullptr) (void)hipFree(p);
      p = nullptr;
    };
    for (auto& l : sig_layers) {
      free_all(l.ln1); free_all(l.ln2); free_all(l.attn_post); free_all(l.ffn_post);
      free_all(l.q_norm); free_all(l.k_norm);
      free_all(l.wq); free_all(l.wk); free_all(l.wv); free_all(l.wo);
      free_all(l.wgate); free_all(l.wup); free_all(l.wdown);
    }
    for (auto& l : a_layers) {
      free_all(l.ff_norm); free_all(l.ff_post); free_all(l.ff_norm1); free_all(l.ff_post1);
      free_all(l.attn_pre); free_all(l.attn_post); free_all(l.conv_pre); free_all(l.conv_post);
      free_all(l.ln2); free_all(l.per_dim_scale); free_all(l.per_dim_k_scale);
      free_all(l.conv_dw); free_all(l.conv_dw_bias);
      free_all(l.ff_up); free_all(l.ff_down); free_all(l.ff_up1); free_all(l.ff_down1);
      free_all(l.wq); free_all(l.wk); free_all(l.wv); free_all(l.wo); free_all(l.wk_rel);
      free_all(l.conv_pw1); free_all(l.conv_pw2);
    }
    free_all(a_sscp_w0); free_all(a_sscp_norm0); free_all(a_sscp_w1); free_all(a_sscp_norm1);
    free_all(a_inp_proj); free_all(a_out_proj); free_all(a_out_bias);
    free_all(sig_patch_w); free_all(sig_pos); free_all(sig_std_bias);
    free_all(sig_std_scale); free_all(sig_mm_proj);
    free_all(s_x); free_all(s_tmp); free_all(s_q); free_all(s_k); free_all(s_v);
    free_all(s_o); free_all(s_gate); free_all(s_up); free_all(s_pool);
    free_all(s_scores); free_all(s_tmp16); free_all(s_q16); free_all(s_k16);
    free_all(s_vt); free_all(s_scores16); free_all(s_attnh);
    free_all(s_pos_x); free_all(s_pos_y);
    free_all(patch_w);
    free_all(patch_bias);
    free_all(norm1_w);
    free_all(norm1_b);
    free_all(norm2_w);
    free_all(norm2_b);
    free_all(norm3_w);
    free_all(norm3_b);
    free_all(pos);
    free_all(mm_proj);
    free_all(mm_a_proj);
    free_all(ones640);
    free_all(ones);
    free_all(patches);
    free_all(buf);
    free_all(buf16);
  }
};

namespace {

template <typename T>
bool UploadTensor(const core::GgufReader& reader, const char* name,
                  std::uint64_t expect_ne0, T*& out, std::size_t* count,
                  std::string* error) {
  const auto* info = reader.FindTensor(name);
  if (info == nullptr) {
    if (error) *error = std::string("mmproj tensor missing: ") + name;
    return false;
  }
  if (expect_ne0 != 0 &&
      (info->dimensions.empty() || info->dimensions[0] != expect_ne0)) {
    if (error) *error = std::string("mmproj tensor ") + name + " has unexpected shape";
    return false;
  }
  std::uint64_t elems = 1;
  for (const auto d : info->dimensions) elems *= d;
  std::vector<float> host(elems);
  if (info->type == core::GgmlType::kF32) {
    std::memcpy(host.data(), info->data, elems * sizeof(float));
  } else if (info->type == core::GgmlType::kF16) {
    const auto* h = static_cast<const __half*>(info->data);
    for (std::uint64_t i = 0; i < elems; ++i) host[i] = __half2float(h[i]);
  } else if (info->type == core::GgmlType::kBF16) {
    const auto* h = static_cast<const std::uint16_t*>(info->data);
    for (std::uint64_t i = 0; i < elems; ++i) {
      const std::uint32_t bits = static_cast<std::uint32_t>(h[i]) << 16;
      float f;
      std::memcpy(&f, &bits, sizeof f);
      host[i] = f;
    }
  } else if (info->type == core::GgmlType::kQ8_0) {
    const auto* b = static_cast<const std::uint8_t*>(info->data);
    for (std::uint64_t i = 0; i < elems; ++i) {
      const std::uint8_t* blk = b + (i / 32) * 34;
      __half h{};
      std::memcpy(&h, blk, sizeof(h));
      const float scale = __half2float(h);
      host[i] = scale * static_cast<float>(
                               static_cast<std::int8_t>(blk[2 + (i % 32)]));
    }
  } else {
    if (error) *error = std::string("mmproj tensor ") + name + " has unsupported type";
    return false;
  }
  T* dev = nullptr;
  if (hipMalloc(&dev, elems * sizeof(T)) != hipSuccess) {
    if (error) *error = std::string("mmproj alloc failed for ") + name;
    return false;
  }
  if constexpr (std::is_same_v<T, float>) {
    if (hipMemcpy(dev, host.data(), elems * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(dev);
      if (error) *error = std::string("mmproj upload failed for ") + name;
      return false;
    }
  } else {
    std::vector<__half> half(elems);
    for (std::uint64_t i = 0; i < elems; ++i) half[i] = __float2half(host[i]);
    if (hipMemcpy(dev, half.data(), elems * sizeof(__half), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(dev);
      if (error) *error = std::string("mmproj upload failed for ") + name;
      return false;
    }
  }
  out = dev;
  if (count) *count = elems;
  return true;
}

}  // namespace

namespace {

// Iterative radix-2 FFT, unnormalized forward transform (matches
// llama.cpp mtmd-audio fft_impl<false,true> convention).
void Fft512(const float* in, float* re, float* im) {
  constexpr int N = 512;
  static thread_local float wr[256], wi[256];
  static thread_local bool ready = false;
  if (!ready) {
    for (int i = 0; i < N / 2; ++i) {
      const float a = -2.0F * static_cast<float>(3.14159265358979323846) * i / N;
      wr[i] = std::cos(a);
      wi[i] = std::sin(a);
    }
    ready = true;
  }
  // bit-reversed input order (9-bit index reversal for N=512)
  for (int i = 0; i < N; ++i) {
    int r = 0, x = i;
    for (int b = 0; b < 9; ++b) { r = (r << 1) | (x & 1); x >>= 1; }
    re[r] = in[i];
    im[r] = 0.0F;
  }
  for (int len = 2; len <= N; len <<= 1) {
    const int half = len / 2;
    const int step = N / len;
    for (int i = 0; i < N; i += len) {
      for (int j = 0; j < half; ++j) {
        const float c = wr[j * step], s = wi[j * step];
        const int a = i + j, b = i + j + half;
        const float xr = re[b] * c - im[b] * s;
        const float xi = re[b] * s + im[b] * c;
        re[b] = re[a] - xr;
        im[b] = im[a] - xi;
        re[a] += xr;
        im[a] += xi;
      }
    }
  }
}

// Log-mel spectrogram for one <=30s chunk, mirroring
// mtmd_audio_preprocessor_gemma4a exactly: left pad 160 samples, frames of
// 320-sample periodic Hann placed at the frame start of a 512 FFT buffer,
// hop 160, HTK mel filterbank (128 bins, 0..8000 Hz, no area norm),
// magnitude spectra, natural log with floor 0.001. Output is
// [128][pt_frames] row-major (mel-major), llama frame count.
std::vector<float> LogMelGemma4a(const float* samples, std::size_t n_samples,
                                 std::size_t* n_frames_out) {
  constexpr int kWindow = 320, kFft = 512, kHop = 160, kMel = 128;
  constexpr float kRate = 16000.0F;
  const int pad_left = kWindow / 2;
  const int64_t pt_frames =
      (static_cast<int64_t>(n_samples) + pad_left - (kWindow + 1)) / kHop + 1;
  const int64_t n_padded_needed = (pt_frames - 1) * kHop + kFft;
  const int64_t total_pad =
      std::max<int64_t>(n_padded_needed - static_cast<int64_t>(n_samples),
                        pad_left);
  std::vector<float> padded(static_cast<std::size_t>(total_pad + n_samples), 0.0F);
  std::copy(samples, samples + n_samples, padded.begin() + pad_left);
  // HTK filterbank
  static thread_local std::vector<float> filters;
  if (filters.empty()) {
    const double mel_hi = 2595.0 * std::log10(1.0 + 8000.0 / 700.0);
    std::vector<double> hz(kMel + 2);
    for (int i = 0; i < kMel + 2; ++i) {
      const double m = mel_hi * i / (kMel + 1);
      hz[i] = 700.0 * (std::pow(10.0, m / 2595.0) - 1.0);
    }
    filters.assign(static_cast<std::size_t>(kMel) * (kFft / 2 + 1), 0.0F);
    const double step = kRate / kFft;
    for (int m = 0; m < kMel; ++m) {
      const double fl = hz[m], fc = hz[m + 1], fr = hz[m + 2];
      for (int k = 0; k < kFft / 2 + 1; ++k) {
        const double f = k * step;
        double w = 0.0;
        if (f >= fl && f <= fc)
          w = (f - fl) / std::max(1e-30, fc - fl);
        else if (f > fc && f <= fr)
          w = (fr - f) / std::max(1e-30, fr - fc);
        filters[static_cast<std::size_t>(m) * (kFft / 2 + 1) + k] =
            static_cast<float>(w);
      }
    }
  }
  float hann[kFft];
  for (int i = 0; i < kFft; ++i)
    hann[i] = i < kWindow ? 0.5F - 0.5F * std::cos(2.0F * static_cast<float>(3.14159265358979323846) * i / kWindow)
                          : 0.0F;
  const std::size_t T = static_cast<std::size_t>(std::max<int64_t>(pt_frames, 0));
  std::vector<float> out(static_cast<std::size_t>(kMel) * T, 0.0F);
  float frame[kFft], re[kFft], im[kFft];
  for (std::size_t t = 0; t < T; ++t) {
    const std::size_t offset = t * kHop;
    for (int j = 0; j < kFft; ++j) {
      const std::size_t idx = offset + j;
      frame[j] = idx < padded.size() ? hann[j] * padded[idx] : 0.0F;
    }
    Fft512(frame, re, im);
    float mag[kFft / 2 + 1];
    for (int k = 0; k <= kFft / 2; ++k)
      mag[k] = std::sqrt(re[k] * re[k] + im[k] * im[k]);
    for (int m = 0; m < kMel; ++m) {
      double sum = 0.0;
      const float* row = &filters[static_cast<std::size_t>(m) * (kFft / 2 + 1)];
      for (int k = 0; k <= kFft / 2; ++k) sum += row[k] * mag[k];
      out[static_cast<std::size_t>(m) * T + t] =
          static_cast<float>(std::log(std::max(sum, 0.001)));
    }
  }
  *n_frames_out = T;
  return out;
}

}  // namespace

std::unique_ptr<Gemma4Vision> Gemma4Vision::Load(
    const std::string& mmproj_path, std::uint32_t hidden_size,
    std::string* error) {
  auto reader = core::GgufReader::OpenFile(mmproj_path, error);
  if (!reader) return nullptr;
  auto self = std::unique_ptr<Gemma4Vision>(new Gemma4Vision());
  self->hidden_ = hidden_size;
  self->impl_ = std::make_unique<Impl>();
  auto& im = *self->impl_;
  const bool encoder_free =
      reader->FindTensor("v.patch_norm.1.weight") != nullptr;
  const bool siglip_tower =
      reader->FindTensor("v.blk.0.attn_q.weight") != nullptr;
  if (!encoder_free && !siglip_tower) {
    if (error)
      *error = "mmproj is neither an encoder-free (gemma4uv) nor an "
               "encoder (gemma4v SigLIP) Gemma4 projector";
    return nullptr;
  }
  if (siglip_tower && !encoder_free) {
    // SigLIP2 tower (Gemma4 26B gemma4v): conv patch embed (16px), learned
    // 2D positions, 27 pre-norm RMS transformer blocks at sig_dim with
    // per-head QK norm + 2D RoPE (theta=100) + V RMS norm, Gemma-style
    // post-norms, 3x3 average pooling, std bias/scale, RMS norm, then the
    // mm.input_projection linear into text hidden. Mirrors llama.cpp
    // clip_graph_gemma4v + build_vit.
    im.siglip = true;
    im.sig_eps = reader->GetMetadataFloat32(
                     "clip.vision.attention.layer_norm_epsilon")
                     .value_or(1e-6F);
    if (const auto hc = reader->GetMetadataUint32(
            "clip.vision.attention.head_count"))
      im.sig_heads = static_cast<std::uint32_t>(*hc);
    if (const auto* t0 = reader->FindTensor("v.blk.0.ln1.weight");
        t0 != nullptr && !t0->dimensions.empty())
      im.sig_dim = static_cast<std::uint32_t>(t0->dimensions[0]);
    if (const auto* t0 = reader->FindTensor("v.blk.0.ffn_gate.weight");
        t0 != nullptr && t0->dimensions.size() > 1)
      im.sig_ff = static_cast<std::uint32_t>(t0->dimensions[1]);
    const std::uint32_t D = im.sig_dim;
    const std::uint32_t HD = D / im.sig_heads;
    const std::uint32_t FF = im.sig_ff;
    bool ok = true;
    std::size_t cnt = 0;
    ok &= UploadTensor<__half>(*reader, "v.patch_embd.weight", 0,
                               im.sig_patch_w, &cnt, error);
    if (ok && cnt != static_cast<std::size_t>(D) * 768u) {
      if (error) *error = "mmproj patch embedding has unexpected size";
      return nullptr;
    }
    ok &= UploadTensor<float>(*reader, "v.position_embd.weight", D, im.sig_pos,
                              &cnt, error);
    if (ok) {
      if (cnt % (2ull * D) != 0) {
        if (error) *error = "mmproj position embedding has unexpected size";
        return nullptr;
      }
      im.sig_npos = static_cast<std::uint32_t>(cnt / (2ull * D));
    }
    ok &= UploadTensor<__half>(*reader, "mm.input_projection.weight", D,
                               im.sig_mm_proj, nullptr, error);
    const auto read_clamp = [&](const std::string& wname) {
      Impl::ClampInfo ci;
      auto scalar = [&](const char* suffix, float& out) {
        std::string n = wname;
        const std::size_t at = n.rfind(".weight");
        if (at != std::string::npos) n = n.substr(0, at);
        n += suffix;
        const auto* t = reader->FindTensor(n.c_str());
        if (t == nullptr || t->type != core::GgmlType::kF32 || t->data == nullptr)
          return false;
        std::memcpy(&out, t->data, sizeof(float));
        return true;
      };
      ci.has_in = scalar(".input_min", ci.in_min) &&
                  scalar(".input_max", ci.in_max);
      ci.has_out = scalar(".output_min", ci.out_min) &&
                   scalar(".output_max", ci.out_max);
      return ci;
    };
    im.sig_mm_clamp = read_clamp("mm.input_projection.weight");
    if (reader->FindTensor("v.std_bias") != nullptr)
      ok &= UploadTensor<float>(*reader, "v.std_bias", D, im.sig_std_bias,
                                nullptr, error);
    if (reader->FindTensor("v.std_scale") != nullptr)
      ok &= UploadTensor<float>(*reader, "v.std_scale", D, im.sig_std_scale,
                                nullptr, error);
    for (std::uint32_t il = 0; ok; ++il) {
      const std::string base = "v.blk." + std::to_string(il) + ".";
      if (reader->FindTensor((base + "attn_q.weight").c_str()) == nullptr)
        break;
      Impl::SigLayer layer;
      ok &= UploadTensor<float>(*reader, (base + "ln1.weight").c_str(), D,
                                layer.ln1, nullptr, error);
      ok &= UploadTensor<float>(*reader, (base + "ln2.weight").c_str(), D,
                                layer.ln2, nullptr, error);
      ok &= UploadTensor<float>(*reader,
                                (base + "attn_post_norm.weight").c_str(), D,
                                layer.attn_post, nullptr, error);
      ok &= UploadTensor<float>(*reader,
                                (base + "ffn_post_norm.weight").c_str(), D,
                                layer.ffn_post, nullptr, error);
      ok &= UploadTensor<float>(*reader, (base + "attn_q_norm.weight").c_str(),
                                HD, layer.q_norm, nullptr, error);
      ok &= UploadTensor<float>(*reader, (base + "attn_k_norm.weight").c_str(),
                                HD, layer.k_norm, nullptr, error);
      ok &= UploadTensor<__half>(*reader, (base + "attn_q.weight").c_str(), D,
                                 layer.wq, nullptr, error);
      ok &= UploadTensor<__half>(*reader, (base + "attn_k.weight").c_str(), D,
                                 layer.wk, nullptr, error);
      ok &= UploadTensor<__half>(*reader, (base + "attn_v.weight").c_str(), D,
                                 layer.wv, nullptr, error);
      ok &= UploadTensor<__half>(*reader, (base + "attn_out.weight").c_str(),
                                 D, layer.wo, nullptr, error);
      ok &= UploadTensor<__half>(*reader, (base + "ffn_gate.weight").c_str(),
                                 D, layer.wgate, nullptr, error);
      ok &= UploadTensor<__half>(*reader, (base + "ffn_up.weight").c_str(), D,
                                 layer.wup, nullptr, error);
      ok &= UploadTensor<__half>(*reader, (base + "ffn_down.weight").c_str(),
                                 FF, layer.wdown, nullptr, error);
      layer.cq = read_clamp(base + "attn_q.weight");
      layer.ck = read_clamp(base + "attn_k.weight");
      layer.cv = read_clamp(base + "attn_v.weight");
      layer.co = read_clamp(base + "attn_out.weight");
      layer.cgate = read_clamp(base + "ffn_gate.weight");
      layer.cup = read_clamp(base + "ffn_up.weight");
      layer.cdown = read_clamp(base + "ffn_down.weight");
      im.sig_layers.push_back(layer);
    }
    if (ok && im.sig_layers.empty()) {
      if (error) *error = "mmproj SigLIP tower has no layers";
      return nullptr;
    }
    if (!ok) return nullptr;
    // Gemma4a conformer audio (E2B/E4B): coexists with the SigLIP tower.
    if (reader->FindTensor("a.conv1d.0.weight") != nullptr) {
      im.audio_conformer = true;
      if (const auto* t = reader->FindTensor("a.input_projection.weight");
          t != nullptr && t->dimensions.size() > 1)
        im.aud_dim = static_cast<std::uint32_t>(t->dimensions[1]);
      if (const auto* t = reader->FindTensor("a.pre_encode.out.weight");
          t != nullptr && t->dimensions.size() > 1)
        im.aud_out_dim = static_cast<std::uint32_t>(t->dimensions[1]);
      if (const auto* t = reader->FindTensor("a.blk.0.ffn_up.weight");
          t != nullptr && t->dimensions.size() > 1)
        im.aud_ff = static_cast<std::uint32_t>(t->dimensions[1]);
      if (const auto hc =
              reader->GetMetadataUint32("clip.audio.attention.head_count"))
        im.aud_heads = static_cast<std::uint32_t>(*hc);
      const std::uint32_t AD = im.aud_dim, AFF = im.aud_ff, AOD = im.aud_out_dim;
      const std::uint32_t HDa = AD / im.aud_heads;
      ok &= UploadTensor<float>(*reader, "a.conv1d.0.weight", 0, im.a_sscp_w0,
                                nullptr, error);
      ok &= UploadTensor<float>(*reader, "a.conv1d.0.norm.weight", 128,
                                im.a_sscp_norm0, nullptr, error);
      ok &= UploadTensor<float>(*reader, "a.conv1d.1.weight", 0, im.a_sscp_w1,
                                nullptr, error);
      ok &= UploadTensor<float>(*reader, "a.conv1d.1.norm.weight", 32,
                                im.a_sscp_norm1, nullptr, error);
      ok &= UploadTensor<__half>(*reader, "a.input_projection.weight", AD,
                                 im.a_inp_proj, nullptr, error);
      im.a_inp_clamp = read_clamp("a.input_projection.weight");
      ok &= UploadTensor<__half>(*reader, "a.pre_encode.out.weight", AD,
                                 im.a_out_proj, nullptr, error);
      im.a_out_clamp = read_clamp("a.pre_encode.out.weight");
      if (reader->FindTensor("a.pre_encode.out.bias") != nullptr)
        ok &= UploadTensor<float>(*reader, "a.pre_encode.out.bias", AOD,
                                  im.a_out_bias, nullptr, error);
      ok &= UploadTensor<__half>(*reader, "mm.a.input_projection.weight", AOD,
                                 im.mm_a_proj, nullptr, error);
      im.a_mm_clamp = read_clamp("mm.a.input_projection.weight");
      for (std::uint32_t il = 0; ok; ++il) {
        const std::string base = "a.blk." + std::to_string(il) + ".";
        if (reader->FindTensor((base + "attn_q.weight").c_str()) == nullptr)
          break;
        Impl::AudioLayer layer;
        auto F = [&](const char* suffix, std::uint32_t expect, float*& out) {
          ok &= UploadTensor<float>(*reader, (base + suffix).c_str(), expect,
                                    out, nullptr, error);
        };
        auto H = [&](const char* suffix, std::uint32_t expect, __half*& out) {
          ok &= UploadTensor<__half>(*reader, (base + suffix).c_str(), expect,
                                     out, nullptr, error);
        };
        F("ffn_norm.weight", AD, layer.ff_norm);
        F("ffn_post_norm.weight", AD, layer.ff_post);
        F("ffn_norm_1.weight", AD, layer.ff_norm1);
        F("ffn_post_norm_1.weight", AD, layer.ff_post1);
        F("attn_pre_norm.weight", AD, layer.attn_pre);
        F("attn_post_norm.weight", AD, layer.attn_post);
        F("conv_norm.weight", AD, layer.conv_pre);
        F("norm_conv.weight", AD, layer.conv_post);
        F("ln2.weight", AD, layer.ln2);
        if (reader->FindTensor((base + "per_dim_scale.weight").c_str()) != nullptr)
          F("per_dim_scale.weight", HDa, layer.per_dim_scale);
        if (reader->FindTensor((base + "per_dim_k_scale.weight").c_str()) != nullptr)
          F("per_dim_k_scale.weight", HDa, layer.per_dim_k_scale);
        H("ffn_up.weight", AD, layer.ff_up);
        H("ffn_down.weight", AFF, layer.ff_down);
        H("ffn_up_1.weight", AD, layer.ff_up1);
        H("ffn_down_1.weight", AFF, layer.ff_down1);
        H("attn_q.weight", AD, layer.wq);
        H("attn_k.weight", AD, layer.wk);
        H("attn_v.weight", AD, layer.wv);
        H("attn_out.weight", AD, layer.wo);
        H("attn_k_rel.weight", AD, layer.wk_rel);
        H("conv_pw1.weight", AD, layer.conv_pw1);
        H("conv_pw2.weight", AD, layer.conv_pw2);
        ok &= UploadTensor<float>(*reader, (base + "conv_dw.weight").c_str(), 0,
                                  layer.conv_dw, nullptr, error);
        if (reader->FindTensor((base + "conv_dw.bias").c_str()) != nullptr)
          F("conv_dw.bias", AD, layer.conv_dw_bias);
        layer.cff_up = read_clamp(base + "ffn_up.weight");
        layer.cff_down = read_clamp(base + "ffn_down.weight");
        layer.cff_up1 = read_clamp(base + "ffn_up_1.weight");
        layer.cff_down1 = read_clamp(base + "ffn_down_1.weight");
        layer.cq = read_clamp(base + "attn_q.weight");
        layer.ck = read_clamp(base + "attn_k.weight");
        layer.cv = read_clamp(base + "attn_v.weight");
        layer.co = read_clamp(base + "attn_out.weight");
        layer.ckrel = read_clamp(base + "attn_k_rel.weight");
        layer.cpw1 = read_clamp(base + "conv_pw1.weight");
        layer.cpw2 = read_clamp(base + "conv_pw2.weight");
        im.a_layers.push_back(layer);
      }
      if (ok && im.a_layers.empty()) {
        if (error) *error = "mmproj conformer audio has no layers";
        return nullptr;
      }
      if (!ok) return nullptr;
    }
    if (hipMalloc(&im.ones, hidden_size * sizeof(float)) != hipSuccess) {
      if (error) *error = "mmproj ones alloc failed";
      return nullptr;
    }
    {
      std::vector<float> ones(hidden_size, 1.0F);
      if (hipMemcpy(im.ones, ones.data(), hidden_size * sizeof(float),
                    hipMemcpyHostToDevice) != hipSuccess) {
        if (error) *error = "mmproj ones upload failed";
        return nullptr;
      }
    }
    return self;
  }
  bool ok = true;
  ok &= UploadTensor<__half>(*reader, "v.patch_embd.weight", kPatchDim, im.patch_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_embd.bias", hidden_size, im.patch_bias, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.1.weight", kPatchDim, im.norm1_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.1.bias", kPatchDim, im.norm1_b, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.2.weight", hidden_size, im.norm2_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.2.bias", hidden_size, im.norm2_b, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.3.weight", hidden_size, im.norm3_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.3.bias", hidden_size, im.norm3_b, nullptr, error);
  std::size_t pos_count = 0;
  ok &= UploadTensor<float>(*reader, "v.position_embd.weight", hidden_size, im.pos, &pos_count, error);
  ok &= UploadTensor<__half>(*reader, "mm.input_projection.weight", hidden_size, im.mm_proj, nullptr, error);
  ok &= UploadTensor<__half>(*reader, "mm.a.input_projection.weight", 640, im.mm_a_proj, nullptr, error);
  if (!ok) return nullptr;
  if (pos_count == 0 || pos_count % (2ull * hidden_size) != 0) {
    if (error) *error = "mmproj position embedding has unexpected size";
    return nullptr;
  }
  im.pos_n = static_cast<std::uint32_t>(pos_count / (2ull * hidden_size));
  if (hipMalloc(&im.ones, hidden_size * sizeof(float)) != hipSuccess) {
    if (error) *error = "mmproj ones alloc failed";
    return nullptr;
  }
  if (hipMalloc(&im.ones640, 640 * sizeof(float)) != hipSuccess) {
    if (error) *error = "mmproj ones640 alloc failed";
    return nullptr;
  }
  {
    std::vector<float> ones640(640, 1.0F);
    if (hipMemcpy(im.ones640, ones640.data(), 640 * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      if (error) *error = "mmproj ones640 upload failed";
      return nullptr;
    }
  }
  std::vector<float> ones(hidden_size, 1.0F);
  if (hipMemcpy(im.ones, ones.data(), hidden_size * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    if (error) *error = "mmproj ones upload failed";
    return nullptr;
  }
  return self;
}

Gemma4Vision::~Gemma4Vision() = default;

EncodedVision Gemma4Vision::Encode(const core::Image& image,
                                   std::string* error) const {
  EncodedVision out;
  std::lock_guard lock(impl_->mutex);
  auto& im = *impl_;
  if (im.siglip) {
    // SigLIP tower path (gemma4v). Scratch is allocated per call (vision
    // encodes are per-image, not per-token) and freed on exit.
    const CanvasLayout lay = LayoutForImage(image.width, image.height);
    const std::uint32_t gw = lay.grid_w, gh = lay.grid_h;
    const std::uint32_t gw3 = gw * 3u, gh3 = gh * 3u;
    const std::size_t np = static_cast<std::size_t>(gw3) * gh3;
    const std::size_t ntok = static_cast<std::size_t>(gw) * gh;
    const std::uint32_t D = im.sig_dim, HDS = im.sig_heads;
    const std::uint32_t HD = D / HDS, FF = im.sig_ff;
    const std::uint32_t HID = hidden_;
    struct DevBuf {
      void* p{nullptr};
      ~DevBuf() { if (p != nullptr) (void)hipFree(p); }
      void* get(std::size_t bytes) {
        if (p != nullptr) (void)hipFree(p);
        p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        return p;
      }
    };
    DevBuf b_patch, b_x, b_tmp, b_q, b_k, b_v, b_o, b_gate, b_up, b_pool, b_clamp;
    DevBuf b_tmp16, b_q16, b_k16, b_vt, b_scores, b_scores16, b_attnh;
    DevBuf b_posx, b_posy, b_out;
    float* s_x = static_cast<float*>(b_x.get(np * D * sizeof(float)));
    float* s_tmp = static_cast<float*>(b_tmp.get(np * D * sizeof(float)));
    float* s_q = static_cast<float*>(b_q.get(np * D * sizeof(float)));
    float* s_k = static_cast<float*>(b_k.get(np * D * sizeof(float)));
    float* s_v = static_cast<float*>(b_v.get(np * D * sizeof(float)));
    float* s_o = static_cast<float*>(b_o.get(np * D * sizeof(float)));
    float* s_gate = static_cast<float*>(b_gate.get(np * FF * sizeof(float)));
    float* s_up = static_cast<float*>(b_up.get(np * FF * sizeof(float)));
    float* s_pool = static_cast<float*>(b_pool.get(ntok * std::max<std::uint32_t>(D, HID) * sizeof(float)));
    float* s_clamp = static_cast<float*>(b_clamp.get(np * FF * sizeof(float)));
    __half* s_tmp16 = static_cast<__half*>(b_tmp16.get(np * std::max(D, FF) * sizeof(__half)));
    __half* s_q16 = static_cast<__half*>(b_q16.get(np * D * sizeof(__half)));
    __half* s_k16 = static_cast<__half*>(b_k16.get(np * D * sizeof(__half)));
    __half* s_vt = static_cast<__half*>(b_vt.get(np * D * sizeof(__half)));
    float* s_scores = static_cast<float*>(b_scores.get(np * np * sizeof(float)));
    __half* s_scores16 = static_cast<__half*>(b_scores16.get(np * np * sizeof(__half)));
    float* s_attnh = static_cast<float*>(b_attnh.get(np * D * sizeof(float)));
    std::int32_t* pos_x = static_cast<std::int32_t*>(b_posx.get(np * sizeof(std::int32_t)));
    std::int32_t* pos_y = static_cast<std::int32_t*>(b_posy.get(np * sizeof(std::int32_t)));
    float* s_out = static_cast<float*>(b_out.get(ntok * HID * sizeof(float)));
    if (s_x == nullptr || s_tmp == nullptr || s_q == nullptr || s_k == nullptr ||
        s_v == nullptr || s_o == nullptr || s_gate == nullptr || s_up == nullptr ||
        s_pool == nullptr || s_tmp16 == nullptr || s_q16 == nullptr ||
        s_k16 == nullptr || s_vt == nullptr || s_scores == nullptr ||
        s_scores16 == nullptr || s_attnh == nullptr || pos_x == nullptr ||
        pos_y == nullptr || s_out == nullptr || s_clamp == nullptr) {
      if (error) *error = "gemma4 siglip scratch alloc failed";
      return out;
    }
    hipStream_t stream = 0;
    const auto n32 = static_cast<std::uint32_t>(np);
    {
      std::vector<std::int32_t> hx(np), hy(np);
      for (std::size_t i = 0; i < np; ++i) {
        hx[i] = static_cast<std::int32_t>(i % gw3);
        hy[i] = static_cast<std::int32_t>(i / gw3);
      }
      (void)hipMemcpyAsync(pos_x, hx.data(), np * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, stream);
      (void)hipMemcpyAsync(pos_y, hy.data(), np * sizeof(std::int32_t),
                           hipMemcpyHostToDevice, stream);
    }
    {
      std::vector<float> patches = ResizeToPatches16(image, lay);
      float* s_patch = nullptr;
      {
        static thread_local DevBuf tls_patch;
        s_patch = static_cast<float*>(tls_patch.get(patches.size() * sizeof(float)));
        if (s_patch == nullptr) {
          if (error) *error = "gemma4 siglip patch alloc failed";
          return out;
        }
        if (hipMemcpyAsync(s_patch, patches.data(),
                           patches.size() * sizeof(float),
                           hipMemcpyHostToDevice, stream) != hipSuccess) {
          if (error) *error = "gemma4 siglip patch upload failed";
          return out;
        }
      }
      kernels::F32ToF16(s_patch, s_tmp16, patches.size(), stream);
    }
    if (kernels::F16GemmStatus(im.sig_patch_w, s_tmp16, s_x, n32, D, 768,
                              stream) != HIPBLAS_STATUS_SUCCESS) {
      if (error) *error = "gemma4 siglip patch GEMM failed";
      return out;
    }
    hipLaunchKernelGGL(AddPosKernel, dim3(n32), dim3(256), 0, stream, s_x,
                       im.sig_pos, D, gw3, im.sig_npos);
    const auto fail = [&](const char* what) {
      if (error) *error = what;
      return out;
    };
    // build_mm with Gemma4ClippableLinear ranges: clamp F32 input copy,
    // GEMM, clamp F32 output. x_f32 is [n][k] row-major.
    const auto gemm_clamped = [&](const Impl::ClampInfo& ci, const __half* w,
                                  const float* x_f32, float* y, std::uint32_t n,
                                  std::uint32_t m, std::uint32_t k) -> bool {
      const float* src = x_f32;
      if (ci.has_in) {
        hipLaunchKernelGGL(CopyClampKernel, dim3(512), dim3(256), 0, stream,
                           s_clamp, x_f32, static_cast<std::size_t>(n) * k,
                           ci.in_min, ci.in_max);
        src = s_clamp;
      }
      kernels::F32ToF16(src, s_tmp16, static_cast<std::size_t>(n) * k, stream);
      if (kernels::F16GemmStatus(w, s_tmp16, y, n, m, k, stream) !=
          HIPBLAS_STATUS_SUCCESS)
        return false;
      if (ci.has_out)
        hipLaunchKernelGGL(ClampKernel, dim3(512), dim3(256), 0, stream, y,
                           static_cast<std::size_t>(n) * m, ci.out_min,
                           ci.out_max);
      return true;
    };
    for (const auto& layer : im.sig_layers) {
      kernels::RmsNorm(s_x, layer.ln1, s_tmp, n32, D, im.sig_eps, stream);
      if (!gemm_clamped(layer.cq, layer.wq, s_tmp, s_q, n32, D, D) ||
          !gemm_clamped(layer.ck, layer.wk, s_tmp, s_k, n32, D, D) ||
          !gemm_clamped(layer.cv, layer.wv, s_tmp, s_v, n32, D, D))
        return fail("gemma4 siglip QKV GEMM failed");
      kernels::RmsNorm(s_q, layer.q_norm, s_q, n32 * HDS, HD, im.sig_eps, stream);
      kernels::RmsNorm(s_k, layer.k_norm, s_k, n32 * HDS, HD, im.sig_eps, stream);
      kernels::RmsNorm(s_v, im.ones, s_v, n32 * HDS, HD, im.sig_eps, stream);
      if (HD == 64u) {
        hipLaunchKernelGGL((Rope2dKernel<64>), dim3(n32 * HDS), dim3(64), 0,
                           stream, s_q, pos_x, pos_y, HDS);
        hipLaunchKernelGGL((Rope2dKernel<64>), dim3(n32 * HDS), dim3(64), 0,
                           stream, s_k, pos_x, pos_y, HDS);
        hipLaunchKernelGGL((TransposeToHeadsKernel<64>), dim3(n32 * HDS),
                           dim3(64), 0, stream, s_q, s_q16, HDS);
        hipLaunchKernelGGL((TransposeToHeadsKernel<64>), dim3(n32 * HDS),
                           dim3(64), 0, stream, s_k, s_k16, HDS);
        hipLaunchKernelGGL((TransposeVKernel<64>), dim3(HDS * n32), dim3(64),
                           0, stream, s_v, s_vt, HDS, n32);
      } else {
        hipLaunchKernelGGL((Rope2dKernel<72>), dim3(n32 * HDS), dim3(72), 0,
                           stream, s_q, pos_x, pos_y, HDS);
        hipLaunchKernelGGL((Rope2dKernel<72>), dim3(n32 * HDS), dim3(72), 0,
                           stream, s_k, pos_x, pos_y, HDS);
        hipLaunchKernelGGL((TransposeToHeadsKernel<72>), dim3(n32 * HDS),
                           dim3(72), 0, stream, s_q, s_q16, HDS);
        hipLaunchKernelGGL((TransposeToHeadsKernel<72>), dim3(n32 * HDS),
                           dim3(72), 0, stream, s_k, s_k16, HDS);
        hipLaunchKernelGGL((TransposeVKernel<72>), dim3(HDS * n32), dim3(72),
                           0, stream, s_v, s_vt, HDS, n32);
      }
      for (std::uint32_t h = 0; h < HDS; ++h) {
        if (kernels::F16GemmStatus(s_k16 + static_cast<std::size_t>(h) * np * HD,
                                   s_q16 + static_cast<std::size_t>(h) * np * HD,
                                   s_scores, n32, n32, HD, stream) !=
            HIPBLAS_STATUS_SUCCESS)
          return fail("gemma4 siglip QK GEMM failed");
        hipLaunchKernelGGL(SoftmaxRowsKernel, dim3(n32), dim3(256), 0, stream,
                           s_scores, n32);
        kernels::F32ToF16(s_scores, s_scores16, np * np, stream);
        if (kernels::F16GemmStatus(
                s_vt + static_cast<std::size_t>(h) * HD * np, s_scores16,
                s_attnh + static_cast<std::size_t>(h) * np * HD, n32, HD,
                n32, stream) != HIPBLAS_STATUS_SUCCESS)
          return fail("gemma4 siglip PV GEMM failed");
      }
      if (HD == 64u) {
        hipLaunchKernelGGL((TransposeBackKernel<64>), dim3(n32 * HDS),
                           dim3(64), 0, stream, s_attnh, s_o, HDS);
      } else {
        hipLaunchKernelGGL((TransposeBackKernel<72>), dim3(n32 * HDS),
                           dim3(72), 0, stream, s_attnh, s_o, HDS);
      }
      if (!gemm_clamped(layer.co, layer.wo, s_o, s_tmp, n32, D, D))
        return fail("gemma4 siglip attn out GEMM failed");
      kernels::RmsNorm(s_tmp, layer.attn_post, s_tmp, n32, D, im.sig_eps, stream);
      hipLaunchKernelGGL(AddInPlaceKernel, dim3(512), dim3(256), 0, stream,
                         s_x, s_tmp, np * D);
      kernels::RmsNorm(s_x, layer.ln2, s_tmp, n32, D, im.sig_eps, stream);
      if (!gemm_clamped(layer.cgate, layer.wgate, s_tmp, s_gate, n32, FF, D) ||
          !gemm_clamped(layer.cup, layer.wup, s_tmp, s_up, n32, FF, D))
        return fail("gemma4 siglip FFN GEMM failed");
      hipLaunchKernelGGL(GeluQuickMulKernel, dim3(512), dim3(256), 0, stream,
                         s_gate, s_up, np * FF);
      if (!gemm_clamped(layer.cdown, layer.wdown, s_gate, s_tmp, n32, D, FF))
        return fail("gemma4 siglip down GEMM failed");
      kernels::RmsNorm(s_tmp, layer.ffn_post, s_tmp, n32, D, im.sig_eps, stream);
      hipLaunchKernelGGL(AddInPlaceKernel, dim3(512), dim3(256), 0, stream,
                         s_x, s_tmp, np * D);
    }
    hipLaunchKernelGGL(Pool3x3Kernel, dim3(static_cast<std::uint32_t>(ntok)),
                       dim3(256), 0, stream, s_x, s_pool, gw3, D,
                       std::sqrt(static_cast<float>(D)));
    if (im.sig_std_bias != nullptr && im.sig_std_scale != nullptr)
      hipLaunchKernelGGL(StdScaleKernel, dim3(512), dim3(256), 0, stream,
                         s_pool, im.sig_std_bias, im.sig_std_scale, D,
                         ntok * D);
    kernels::RmsNorm(s_pool, im.ones, s_pool,
                     static_cast<std::uint32_t>(ntok), D, im.sig_eps, stream);
    if (!gemm_clamped(im.sig_mm_clamp, im.sig_mm_proj, s_pool, s_out,
                      static_cast<std::uint32_t>(ntok), HID, D))
      return fail("gemma4 siglip projection GEMM failed");
    if (hipStreamSynchronize(stream) != hipSuccess)
      return fail("gemma4 siglip encode sync failed");
    out.embeds.resize(ntok * HID);
    if (hipMemcpy(out.embeds.data(), s_out, ntok * HID * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      if (error) *error = "gemma4 siglip embedding download failed";
      out.embeds.clear();
      return out;
    }
    out.grid_w = gw;
    out.grid_h = gh;
    return out;
  }
  const CanvasLayout lay = LayoutForImage(image.width, image.height);
  const std::uint32_t gw = lay.grid_w, gh = lay.grid_h;
  const std::size_t n = static_cast<std::size_t>(gw) * gh;
  const std::uint32_t hidden = hidden_;
  std::vector<float> patches = ResizeToPatches(image, lay);

  auto grow = [&](auto*& ptr, std::size_t& cap, std::size_t need) -> bool {
    if (cap >= need) return true;
    if (ptr) (void)hipFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (hipMalloc(&ptr, need * sizeof(*ptr)) != hipSuccess) return false;
    cap = need;
    return true;
  };
  if (!grow(im.patches, im.patches_cap, n * kPatchDim) ||
      !grow(im.buf, im.buf_cap, n * hidden) ||
      !grow(im.buf16, im.buf16_cap, n * std::max<std::uint32_t>(hidden, kPatchDim))) {
    if (error) *error = "gemma4 vision scratch alloc failed";
    return out;
  }
  hipStream_t stream = 0;
  if (hipMemcpyAsync(im.patches, patches.data(), n * kPatchDim * sizeof(float),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    if (error) *error = "gemma4 vision patch upload failed";
    return out;
  }

  const auto n32 = static_cast<std::uint32_t>(n);
  // LayerNorm1 over the flattened patch (6912), in place on im.patches.
  hipLaunchKernelGGL(LayerNormKernel, dim3(n32), dim3(256), 0, stream,
                     im.patches, im.norm1_w, im.norm1_b, im.patches, kPatchDim, kLnEps);
  kernels::F32ToF16(im.patches, im.buf16, n * kPatchDim, stream);
  if (kernels::F16GemmStatus(im.patch_w, im.buf16, im.buf, n32, hidden, kPatchDim, stream) !=
      HIPBLAS_STATUS_SUCCESS) {
    if (error) *error = "gemma4 vision patch GEMM failed";
    return out;
  }
  hipLaunchKernelGGL(BiasAddKernel, dim3(256), dim3(256), 0, stream, im.buf,
                     im.patch_bias, hidden, n * hidden);
  // LayerNorm2, position add, LayerNorm3 (all in place on im.buf).
  hipLaunchKernelGGL(LayerNormKernel, dim3(n32), dim3(256), 0, stream, im.buf,
                     im.norm2_w, im.norm2_b, im.buf, hidden, kLnEps);
  hipLaunchKernelGGL(AddPosKernel, dim3(n32), dim3(256), 0, stream, im.buf,
                     im.pos, hidden, gw, im.pos_n);
  hipLaunchKernelGGL(LayerNormKernel, dim3(n32), dim3(256), 0, stream, im.buf,
                     im.norm3_w, im.norm3_b, im.buf, hidden, kLnEps);
  // RMSNorm (pre-projection norm of the unified multimodal embedder).
  kernels::RmsNorm(im.buf, im.ones, im.buf, n32, hidden, kRmsEps, stream);
  kernels::F32ToF16(im.buf, im.buf16, n * hidden, stream);
  if (kernels::F16GemmStatus(im.mm_proj, im.buf16, im.buf, n32, hidden, hidden, stream) !=
      HIPBLAS_STATUS_SUCCESS) {
    if (error) *error = "gemma4 vision projection GEMM failed";
    return out;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    if (error) *error = "gemma4 vision encode sync failed";
    return out;
  }
  out.embeds.resize(n * hidden);
  if (hipMemcpy(out.embeds.data(), im.buf, n * hidden * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error) *error = "gemma4 vision embedding download failed";
    out.embeds.clear();
    return out;
  }
  out.grid_w = gw;
  out.grid_h = gh;
  return out;
}


EncodedVision Gemma4Vision::EncodeAudio(const std::vector<float>& samples16k,
                                        std::string* error) const {
  EncodedVision out;
  std::lock_guard lock(impl_->mutex);
  auto& im = *impl_;
  if (im.audio_conformer) {
    // Gemma4a conformer (E2B/E4B): per-30s-chunk log-mel -> subsampling
    // convs -> 12 conformer blocks -> out/mm projections. Mirrors
    // llama.cpp clip_graph_gemma4a + mtmd_audio_preprocessor_gemma4a.
    const std::uint32_t AD = im.aud_dim, AFF = im.aud_ff, AOD = im.aud_out_dim;
    const std::uint32_t HID = hidden_;
    constexpr float kEps = 1e-6F;
    struct DevBuf {
      void* p{nullptr};
      ~DevBuf() { if (p != nullptr) (void)hipFree(p); }
      void* get(std::size_t bytes) {
        if (p != nullptr) (void)hipFree(p);
        p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        return p;
      }
    };
    hipStream_t stream = 0;
    const auto fail = [&](const char* what) {
      if (error) *error = what;
      return EncodedVision{};
    };
    // Sinusoidal RPE positions [13][AD] (host) -> F16 device copy.
    DevBuf b_pos;
    __half* pos16 = nullptr;
    {
      std::vector<float> pos(13u * AD);
      const float inc = std::log(10000.0F) /
                        static_cast<float>(std::max<std::uint32_t>(AD / 2, 1) - 1);
      for (std::uint32_t pi = 0; pi < 13; ++pi) {
        const float position = static_cast<float>(12 - pi);
        for (std::uint32_t i = 0; i < AD / 2; ++i) {
          const float scaled = position * std::exp(-static_cast<float>(i) * inc);
          pos[pi * AD + i] = std::sin(scaled);
          pos[pi * AD + AD / 2 + i] = std::cos(scaled);
        }
      }
      pos16 = static_cast<__half*>(b_pos.get(13u * AD * sizeof(__half)));
      if (pos16 == nullptr) return fail("gemma4 audio RPE alloc failed");
      std::vector<__half> posh(pos.size());
      for (std::size_t i = 0; i < pos.size(); ++i) posh[i] = __float2half(pos[i]);
      if (hipMemcpyAsync(pos16, posh.data(), posh.size() * sizeof(__half),
                         hipMemcpyHostToDevice, stream) != hipSuccess)
        return fail("gemma4 audio RPE upload failed");
    }
    const float q_scale =
        (1.0F / std::sqrt(static_cast<float>(AD / im.aud_heads))) /
        std::log(2.0F);
    const float k_scale = std::log(1.0F + std::exp(1.0F)) / std::log(2.0F);
    std::uint32_t total_tokens = 0;
    constexpr std::size_t kChunkSamples = 30 * 16000;
    for (std::size_t off = 0; off < samples16k.size(); off += kChunkSamples) {
      const std::size_t clen =
          std::min(kChunkSamples, samples16k.size() - off);
      std::size_t T = 0;
      std::vector<float> mel = LogMelGemma4a(samples16k.data() + off, clen, &T);
      if (T == 0) continue;
      const std::uint32_t T1 = static_cast<std::uint32_t>((T - 1) / 2 + 1);
      const std::uint32_t T2 = (T1 - 1) / 2 + 1;
      DevBuf b_in, b_c1, b_c2, b_flat, b_x, b_tmp, b_q, b_k, b_v, b_ff, b_pw;
      DevBuf b_glu, b_dw, b_attn, b_rpe, b_tmp16, b_cmem, b_head;
      float* s_x = static_cast<float*>(b_x.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      float* s_tmp = static_cast<float*>(b_tmp.get(static_cast<std::size_t>(T2) * std::max(AD, AFF) * sizeof(float)));
      float* s_q = static_cast<float*>(b_q.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      float* s_k = static_cast<float*>(b_k.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      float* s_v = static_cast<float*>(b_v.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      float* s_ff = static_cast<float*>(b_ff.get(static_cast<std::size_t>(T2) * AFF * sizeof(float)));
      float* s_pw = static_cast<float*>(b_pw.get(static_cast<std::size_t>(T2) * 2 * AD * sizeof(float)));
      float* s_glu = static_cast<float*>(b_glu.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      float* s_dw = static_cast<float*>(b_dw.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      float* s_attn = static_cast<float*>(b_attn.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      float* s_rpe = static_cast<float*>(b_rpe.get(13u * AD * sizeof(float)));
      __half* s_tmp16 = static_cast<__half*>(b_tmp16.get(static_cast<std::size_t>(T2) * AFF * sizeof(__half)));
      float* s_cmem = static_cast<float*>(b_cmem.get(static_cast<std::size_t>(T2) * AFF * sizeof(float)));
      float* s_head = static_cast<float*>(b_head.get(static_cast<std::size_t>(T2) * AOD * sizeof(float)));
      float* s_in = static_cast<float*>(b_in.get(static_cast<std::size_t>(128) * T * sizeof(float)));
      float* s_c1 = static_cast<float*>(b_c1.get(static_cast<std::size_t>(128) * 64 * T1 * sizeof(float)));
      float* s_c2 = static_cast<float*>(b_c2.get(static_cast<std::size_t>(32) * 32 * T2 * sizeof(float)));
      float* s_flat = static_cast<float*>(b_flat.get(static_cast<std::size_t>(T2) * AD * sizeof(float)));
      if (s_x == nullptr || s_tmp == nullptr || s_q == nullptr || s_k == nullptr ||
          s_v == nullptr || s_ff == nullptr || s_pw == nullptr || s_glu == nullptr ||
          s_dw == nullptr || s_attn == nullptr || s_rpe == nullptr ||
          s_tmp16 == nullptr || s_cmem == nullptr || s_head == nullptr ||
          s_in == nullptr || s_c1 == nullptr || s_c2 == nullptr || s_flat == nullptr)
        return fail("gemma4 audio scratch alloc failed");
      const auto gemm_clamped = [&](const Impl::ClampInfo& ci, const __half* w,
                                    const float* x_f32, float* y,
                                    std::uint32_t n, std::uint32_t m,
                                    std::uint32_t k) -> bool {
        const float* src = x_f32;
        if (ci.has_in) {
          hipLaunchKernelGGL(CopyClampKernel, dim3(512), dim3(256), 0, stream,
                             s_cmem, x_f32, static_cast<std::size_t>(n) * k,
                             ci.in_min, ci.in_max);
          src = s_cmem;
        }
        kernels::F32ToF16(src, s_tmp16, static_cast<std::size_t>(n) * k, stream);
        if (kernels::F16GemmStatus(w, s_tmp16, y, n, m, k, stream) !=
            HIPBLAS_STATUS_SUCCESS)
          return false;
        if (ci.has_out)
          hipLaunchKernelGGL(ClampKernel, dim3(512), dim3(256), 0, stream, y,
                             static_cast<std::size_t>(n) * m, ci.out_min,
                             ci.out_max);
        return true;
      };
      if (hipMemcpyAsync(s_in, mel.data(), mel.size() * sizeof(float),
                         hipMemcpyHostToDevice, stream) != hipSuccess)
        return fail("gemma4 audio mel upload failed");
      {
        const std::size_t total1 = static_cast<std::size_t>(128) * 64 * T1;
        hipLaunchKernelGGL(Conv2dS2Kernel,
                           dim3(static_cast<unsigned>((total1 + 255) / 256)),
                           dim3(256), 0, stream, s_in, im.a_sscp_w0, s_c1, 1,
                           128, 128, static_cast<std::uint32_t>(T), 64, T1);
        hipLaunchKernelGGL((ChannelNormReluKernel<128>),
                           dim3(64u * T1), dim3(128), 0, stream, s_c1,
                           im.a_sscp_norm0, s_c1, 64u * T1);
        const std::size_t total2 = static_cast<std::size_t>(32) * 32 * T2;
        hipLaunchKernelGGL(Conv2dS2Kernel,
                           dim3(static_cast<unsigned>((total2 + 255) / 256)),
                           dim3(256), 0, stream, s_c1, im.a_sscp_w1, s_c2, 128,
                           32, 64, T1, 32, T2);
        hipLaunchKernelGGL((ChannelNormReluKernel<32>), dim3(32u * T2),
                           dim3(32), 0, stream, s_c2, im.a_sscp_norm1, s_c2,
                           32u * T2);
        const std::size_t totalf = static_cast<std::size_t>(32) * 32 * T2;
        hipLaunchKernelGGL(FlattenConvKernel,
                           dim3(static_cast<unsigned>((totalf + 255) / 256)),
                           dim3(256), 0, stream, s_c2, s_flat, 32, 32, T2);
      }
      if (!gemm_clamped(im.a_inp_clamp, im.a_inp_proj, s_flat, s_x, T2, AD, AD))
        return fail("gemma4 audio input projection GEMM failed");
      const auto ffn_half = [&](const float* norm_w, const __half* wup,
                                const Impl::ClampInfo& cup, const __half* wdown,
                                const Impl::ClampInfo& cdown,
                                const float* post_w) -> bool {
        kernels::RmsNorm(s_x, norm_w, s_tmp, T2, AD, kEps, stream);
        if (!gemm_clamped(cup, wup, s_tmp, s_ff, T2, AFF, AD)) return false;
        hipLaunchKernelGGL(SiluInPlaceKernel, dim3(512), dim3(256), 0, stream,
                           s_ff, static_cast<std::size_t>(T2) * AFF);
        if (!gemm_clamped(cdown, wdown, s_ff, s_tmp, T2, AD, AFF)) return false;
        kernels::RmsNorm(s_tmp, post_w, s_tmp, T2, AD, kEps, stream);
        kernels::ScaleInplace(s_tmp, 0.5F, static_cast<std::size_t>(T2) * AD,
                              stream);
        hipLaunchKernelGGL(AddInPlaceKernel, dim3(512), dim3(256), 0, stream,
                           s_x, s_tmp, static_cast<std::size_t>(T2) * AD);
        return true;
      };
      for (const auto& layer : im.a_layers) {
        if (!ffn_half(layer.ff_norm, layer.ff_up, layer.cff_up, layer.ff_down,
                      layer.cff_down, layer.ff_post))
          return fail("gemma4 audio FFN1 failed");
        // Chunked local attention with RPE.
        kernels::RmsNorm(s_x, layer.attn_pre, s_tmp, T2, AD, kEps, stream);
        if (!gemm_clamped(layer.cq, layer.wq, s_tmp, s_q, T2, AD, AD) ||
            !gemm_clamped(layer.ck, layer.wk, s_tmp, s_k, T2, AD, AD) ||
            !gemm_clamped(layer.cv, layer.wv, s_tmp, s_v, T2, AD, AD))
          return fail("gemma4 audio QKV GEMM failed");
        if (kernels::F16GemmStatus(layer.wk_rel, pos16, s_rpe, 13, AD, AD,
                                   stream) != HIPBLAS_STATUS_SUCCESS)
          return fail("gemma4 audio RPE GEMM failed");
        {
          const std::uint32_t chunks = (T2 + 11) / 12;
          hipLaunchKernelGGL(ChunkAttnKernel,
                             dim3(chunks * im.aud_heads), dim3(384), 0, stream,
                             s_q, s_k, s_v, s_rpe, layer.per_dim_scale,
                             layer.per_dim_k_scale, s_attn, T2, im.aud_heads,
                             q_scale, k_scale);
        }
        if (!gemm_clamped(layer.co, layer.wo, s_attn, s_tmp, T2, AD, AD))
          return fail("gemma4 audio attn out GEMM failed");
        kernels::RmsNorm(s_tmp, layer.attn_post, s_tmp, T2, AD, kEps, stream);
        hipLaunchKernelGGL(AddInPlaceKernel, dim3(512), dim3(256), 0, stream,
                           s_x, s_tmp, static_cast<std::size_t>(T2) * AD);
        // Light convolution module.
        kernels::RmsNorm(s_x, layer.conv_pre, s_tmp, T2, AD, kEps, stream);
        if (!gemm_clamped(layer.cpw1, layer.conv_pw1, s_tmp, s_pw, T2, 2 * AD,
                          AD))
          return fail("gemma4 audio conv pw1 GEMM failed");
        hipLaunchKernelGGL(GluKernel, dim3(512), dim3(256), 0, stream, s_pw,
                           s_glu, static_cast<std::size_t>(T2) * AD, AD);
        hipLaunchKernelGGL(DwConvKernel,
                           dim3(static_cast<unsigned>(
                               (static_cast<std::size_t>(T2) * AD + 255) / 256)),
                           dim3(256), 0, stream, s_glu, layer.conv_dw,
                           layer.conv_dw_bias, s_dw, T2, AD);
        kernels::RmsNorm(s_dw, layer.conv_post, s_dw, T2, AD, kEps, stream);
        hipLaunchKernelGGL(SiluInPlaceKernel, dim3(512), dim3(256), 0, stream,
                           s_dw, static_cast<std::size_t>(T2) * AD);
        if (!gemm_clamped(layer.cpw2, layer.conv_pw2, s_dw, s_attn, T2, AD, AD))
          return fail("gemma4 audio conv pw2 GEMM failed");
        hipLaunchKernelGGL(AddInPlaceKernel, dim3(512), dim3(256), 0, stream,
                           s_x, s_attn, static_cast<std::size_t>(T2) * AD);
        if (!ffn_half(layer.ff_norm1, layer.ff_up1, layer.cff_up1,
                      layer.ff_down1, layer.cff_down1, layer.ff_post1))
          return fail("gemma4 audio FFN2 failed");
        kernels::RmsNorm(s_x, layer.ln2, s_x, T2, AD, kEps, stream);
      }
      if (!gemm_clamped(im.a_out_clamp, im.a_out_proj, s_x, s_head, T2, AOD,
                        AD))
        return fail("gemma4 audio out projection GEMM failed");
      if (im.a_out_bias != nullptr)
        hipLaunchKernelGGL(BiasAddKernel, dim3(512), dim3(256), 0, stream,
                           s_head, im.a_out_bias, AOD,
                           static_cast<std::size_t>(T2) * AOD);
      kernels::RmsNorm(s_head, im.ones, s_head, T2, AOD, kEps, stream);
      if (!gemm_clamped(im.a_mm_clamp, im.mm_a_proj, s_head, s_tmp, T2, HID,
                        AOD))
        return fail("gemma4 audio mm projection GEMM failed");
      if (hipStreamSynchronize(stream) != hipSuccess)
        return fail("gemma4 audio encode sync failed");
      const std::size_t before = out.embeds.size();
      out.embeds.resize(before + static_cast<std::size_t>(T2) * HID);
      if (hipMemcpy(out.embeds.data() + before, s_tmp,
                    static_cast<std::size_t>(T2) * HID * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess) {
        if (error) *error = "gemma4 audio embedding download failed";
        out.embeds.clear();
        return out;
      }
      total_tokens += T2;
    }
    out.grid_w = total_tokens;
    out.grid_h = 1;
    return out;
  }
  if (im.siglip) {
    if (error)
      *error = "this mmproj has no audio projector (vision-only gemma4v)";
    return out;
  }
  constexpr std::uint32_t kFrame = 640;
  if (samples16k.empty()) {
    if (error) *error = "gemma4 audio has no samples";
    return out;
  }
  const std::size_t frames = (samples16k.size() + kFrame - 1) / kFrame;
  const std::uint32_t hidden = hidden_;
  std::vector<float> frames_buf(frames * kFrame, 0.0F);
  std::copy(samples16k.begin(), samples16k.end(), frames_buf.begin());
  auto grow = [&](auto*& ptr, std::size_t& cap, std::size_t need) -> bool {
    if (cap >= need) return true;
    if (ptr) (void)hipFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (hipMalloc(&ptr, need * sizeof(*ptr)) != hipSuccess) return false;
    cap = need;
    return true;
  };
  if (!grow(im.patches, im.patches_cap, frames * kFrame) ||
      !grow(im.buf, im.buf_cap, frames * hidden) ||
      !grow(im.buf16, im.buf16_cap, frames * std::max<std::uint32_t>(hidden, kFrame))) {
    if (error) *error = "gemma4 audio scratch alloc failed";
    return out;
  }
  hipStream_t stream = 0;
  if (hipMemcpyAsync(im.patches, frames_buf.data(),
                     frames * kFrame * sizeof(float), hipMemcpyHostToDevice,
                     stream) != hipSuccess) {
    if (error) *error = "gemma4 audio upload failed";
    return out;
  }
  const auto n32 = static_cast<std::uint32_t>(frames);
  kernels::RmsNorm(im.patches, im.ones640, im.patches, n32, kFrame, kRmsEps,
                   stream);
  kernels::F32ToF16(im.patches, im.buf16, frames * kFrame, stream);
  if (kernels::F16GemmStatus(im.mm_a_proj, im.buf16, im.buf, n32, hidden,
                             kFrame, stream) != HIPBLAS_STATUS_SUCCESS) {
    if (error) *error = "gemma4 audio projection GEMM failed";
    return out;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    if (error) *error = "gemma4 audio encode sync failed";
    return out;
  }
  out.embeds.resize(frames * hidden);
  if (hipMemcpy(out.embeds.data(), im.buf, frames * hidden * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error) *error = "gemma4 audio embedding download failed";
    out.embeds.clear();
    return out;
  }
  out.grid_w = static_cast<std::uint32_t>(frames);
  out.grid_h = 1;
  return out;
}

std::vector<float> DecodeWavToMono16k(std::span<const std::uint8_t> bytes,
                                      std::string* error) {
  auto rd16 = [&](std::size_t o) -> std::uint16_t {
    return static_cast<std::uint16_t>(bytes[o] | (bytes[o + 1] << 8));
  };
  auto rd32 = [&](std::size_t o) -> std::uint32_t {
    return static_cast<std::uint32_t>(bytes[o]) |
           (static_cast<std::uint32_t>(bytes[o + 1]) << 8) |
           (static_cast<std::uint32_t>(bytes[o + 2]) << 16) |
           (static_cast<std::uint32_t>(bytes[o + 3]) << 24);
  };
  auto fail = [&](const char* msg) {
    if (error) *error = msg;
    return std::vector<float>{};
  };
  if (bytes.size() < 44 || std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
      std::memcmp(bytes.data() + 8, "WAVE", 4) != 0)
    return fail("audio data is not a WAV file");
  std::uint16_t format = 0, channels = 0;
  std::uint32_t sample_rate = 0;
  std::uint16_t bits = 0;
  const std::uint8_t* data = nullptr;
  std::size_t data_len = 0;
  for (std::size_t o = 12; o + 8 <= bytes.size();) {
    const std::uint32_t chunk_len = rd32(o + 4);
    if (std::memcmp(bytes.data() + o, "fmt ", 4) == 0 && chunk_len >= 16 &&
        o + 8 + 16 <= bytes.size()) {
      format = rd16(o + 8);
      channels = rd16(o + 10);
      sample_rate = rd32(o + 12);
      bits = rd16(o + 22);
    } else if (std::memcmp(bytes.data() + o, "data", 4) == 0) {
      data = bytes.data() + o + 8;
      data_len = std::min<std::size_t>(chunk_len, bytes.size() - o - 8);
      break;
    }
    o += 8 + chunk_len + (chunk_len & 1u);
  }
  if (data == nullptr || channels == 0 || sample_rate == 0)
    return fail("audio WAV is missing fmt/data chunks");
  const std::size_t frame_bytes =
      static_cast<std::size_t>(channels) * (bits / 8);
  if (frame_bytes == 0 || data_len < frame_bytes)
    return fail("audio WAV has no samples");
  const std::size_t n_frames = data_len / frame_bytes;
  std::vector<float> mono;
  mono.reserve(n_frames);
  for (std::size_t i = 0; i < n_frames; ++i) {
    double acc = 0.0;
    for (std::uint16_t c = 0; c < channels; ++c) {
      const std::uint8_t* p = data + i * frame_bytes + c * (bits / 8);
      double v = 0.0;
      if (format == 1) {
        if (bits == 16) {
          v = static_cast<double>(static_cast<std::int16_t>(
                  static_cast<std::uint16_t>(p[0] | (p[1] << 8)))) / 32768.0;
        } else if (bits == 24) {
          std::int32_t s = static_cast<std::int32_t>(
              p[0] | (p[1] << 8) | (p[2] << 16));
          if (s & 0x800000) s -= 0x1000000;
          v = static_cast<double>(s) / 8388608.0;
        } else if (bits == 32) {
          v = static_cast<double>(static_cast<std::int32_t>(rd32(0) * 0 +
                      (static_cast<std::uint32_t>(p[0]) |
                       (static_cast<std::uint32_t>(p[1]) << 8) |
                       (static_cast<std::uint32_t>(p[2]) << 16) |
                       (static_cast<std::uint32_t>(p[3]) << 24)))) /
              2147483648.0;
        } else if (bits == 8) {
          v = (static_cast<double>(p[0]) - 128.0) / 128.0;
        } else {
          return fail("unsupported WAV bit depth");
        }
      } else if (format == 3 && bits == 32) {
        float f;
        const std::uint32_t u = static_cast<std::uint32_t>(p[0]) |
                                (static_cast<std::uint32_t>(p[1]) << 8) |
                                (static_cast<std::uint32_t>(p[2]) << 16) |
                                (static_cast<std::uint32_t>(p[3]) << 24);
        std::memcpy(&f, &u, sizeof f);
        v = f;
      } else {
        return fail("unsupported WAV format (want PCM16/24/32 or float32)");
      }
      acc += v;
    }
    mono.push_back(static_cast<float>(acc / channels));
  }
  if (sample_rate == 16000) return mono;
  std::vector<float> out;
  out.reserve(mono.size() * 16000 / sample_rate + 1);
  const double step = static_cast<double>(sample_rate) / 16000.0;
  for (double pos = 0.0; pos + 1 < static_cast<double>(mono.size());
       pos += step) {
    const std::size_t i = static_cast<std::size_t>(pos);
    const float frac = static_cast<float>(pos - static_cast<double>(i));
    out.push_back(mono[i] * (1.0F - frac) + mono[i + 1] * frac);
  }
  return out;
}

}  // namespace mbufo::models::gemma4
