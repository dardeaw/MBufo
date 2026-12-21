// LFM3-only kernels. Everything else shared rides llama::kernels / core.
#include "src/models/lfm3/kernels/kernels.hpp"

#include <cmath>

namespace mbufo::models::lfm3::kernels {
namespace {

// ---------------------------------------------------------------------------
// Per-head RMSNorm: one wavefront per (token, head); head_dim up to 256.
// ---------------------------------------------------------------------------
__global__ void HeadRmsNormKernel(const float* __restrict__ x,
                                  const float* __restrict__ gamma,
                                  float* __restrict__ out,
                                  std::uint32_t heads, std::uint32_t d,
                                  float eps) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const float* row = x + (static_cast<std::size_t>(t) * heads + h) * d;
  __shared__ float red[8];
  __shared__ float inv_s;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  float v = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
    const float x0 = row[i];
    v += x0 * x0;
  }
  v += __shfl_down_sync(0xffffffffull, v, 16);
  v += __shfl_down_sync(0xffffffffull, v, 8);
  v += __shfl_down_sync(0xffffffffull, v, 4);
  v += __shfl_down_sync(0xffffffffull, v, 2);
  v += __shfl_down_sync(0xffffffffull, v, 1);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (threadIdx.x < 8) total = red[threadIdx.x];
  total += __shfl_down_sync(0xffffffffull, total, 4);
  total += __shfl_down_sync(0xffffffffull, total, 2);
  total += __shfl_down_sync(0xffffffffull, total, 1);
  if (threadIdx.x == 0) inv_s = rsqrtf(total / static_cast<float>(d) + eps);
  __syncthreads();
  const float inv = inv_s;
  float* orow = out + (static_cast<std::size_t>(t) * heads + h) * d;
  for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
    orow[i] = row[i] * inv * gamma[i];
  }
}

// ---------------------------------------------------------------------------
// Zero-tail partial RoPE, rotate-half layout (HF apply_rotary_pos_emb):
// pairs are (i, i + rot_dim/2) for i < rot_dim/2; frequencies follow the
// FULL head_dim progression; dims >= rot_dim are untouched.
// ---------------------------------------------------------------------------
__global__ void RopeZeroTailKernel(float* __restrict__ x, std::uint32_t heads,
                                   std::uint32_t head_dim,
                                   std::uint32_t rot_dim,
                                   std::uint32_t start_pos, float theta) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::uint32_t i = threadIdx.x;  // 0 .. rot_dim/2
  if (i >= rot_dim / 2) return;
  float* row = x + (static_cast<std::size_t>(t) * heads + h) * head_dim;
  const float pos = static_cast<float>(start_pos + t);
  const float inv_freq =
      1.0f / powf(theta, (2.0f * static_cast<float>(i)) /
                             static_cast<float>(head_dim));
  const float ang = pos * inv_freq;
  const float c = cosf(ang);
  const float s = sinf(ang);
  const std::uint32_t half = rot_dim / 2;
  const float a = row[i];
  const float b = row[i + half];
  row[i] = a * c - b * s;
  row[i + half] = a * s + b * c;
}

// ---------------------------------------------------------------------------
// Fused per-head norm + zero-tail RoPE (+ KV store for K). Same reduction
// tree as HeadRmsNormKernel above (256 threads, warp sums in LDS): the
// ssq accumulation order, the (4,2,1) second-level reduce on lane 0 of
// each warp, and the rsqrtf broadcast are copied verbatim, and the RoPE
// pair math matches RopeZeroTailKernel. Fusing only removes launches
// and intermediate global round-trips; every value is bit-identical.
// The Q variant writes the rotated row back in place; the K variant
// additionally stores the rotated row (half-rounded) into the F16 cache
// plane at start_pos, matching RopeZeroTail followed by StoreKvF16.
// Guards: n_tokens == 1 (decode), d == 128 (production), rot_dim even.
// ---------------------------------------------------------------------------
__global__ void QNormRopeFusedKernel(float* __restrict__ x,
                                     const float* __restrict__ gamma,
                                     std::uint32_t heads,
                                     std::uint32_t d,
                                     std::uint32_t rot_dim,
                                     std::uint32_t start_pos, float theta,
                                     float eps) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  float* row = x + (static_cast<std::size_t>(t) * heads + h) * d;
  __shared__ float red[8];
  __shared__ float inv_s;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  float v = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
    const float x0 = row[i];
    v += x0 * x0;
  }
  v += __shfl_down_sync(0xffffffffull, v, 16);
  v += __shfl_down_sync(0xffffffffull, v, 8);
  v += __shfl_down_sync(0xffffffffull, v, 4);
  v += __shfl_down_sync(0xffffffffull, v, 2);
  v += __shfl_down_sync(0xffffffffull, v, 1);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (threadIdx.x < 8) total = red[threadIdx.x];
  total += __shfl_down_sync(0xffffffffull, total, 4);
  total += __shfl_down_sync(0xffffffffull, total, 2);
  total += __shfl_down_sync(0xffffffffull, total, 1);
  if (threadIdx.x == 0) inv_s = rsqrtf(total / static_cast<float>(d) + eps);
  __syncthreads();
  const float inv = inv_s;
  const std::uint32_t half = rot_dim / 2;
  const std::uint32_t i = threadIdx.x;
  // Stage this thread's normed pair in registers BEFORE any write:
  // thread i<half needs row[i+half] and thread i+half needs row[i];
  // writing in place races with the partner thread's read.
  float nv = 0.0f, nb = 0.0f;
  if (i < d) nv = row[i] * inv * gamma[i];
  if (i < half) nb = row[i + half] * inv * gamma[i + half];
  __syncthreads();
  if (i < half) {
    const float pos = static_cast<float>(start_pos + t);
    const float inv_freq =
        1.0f / powf(theta, (2.0f * static_cast<float>(i)) /
                               static_cast<float>(d));
    const float ang = pos * inv_freq;
    const float c = cosf(ang);
    const float sn = sinf(ang);
    row[i] = nv * c - nb * sn;
    row[i + half] = nb * c + nv * sn;
  } else if (i >= rot_dim && i < d) {
    row[i] = nv;
  }
}

__global__ void KNormRopeStoreFusedKernel(float* __restrict__ x,
                                          const float* __restrict__ gamma,
                                          __half* __restrict__ kv_cache,
                                          std::uint32_t heads,
                                          std::uint32_t kv_heads,
                                          std::uint32_t d,
                                          std::uint32_t rot_dim,
                                          std::uint32_t start_pos,
                                          float theta, float eps) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  float* row = x + (static_cast<std::size_t>(t) * heads + h) * d;
  __shared__ float red[8];
  __shared__ float inv_s;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t warp = threadIdx.x >> 5;
  float v = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
    const float x0 = row[i];
    v += x0 * x0;
  }
  v += __shfl_down_sync(0xffffffffull, v, 16);
  v += __shfl_down_sync(0xffffffffull, v, 8);
  v += __shfl_down_sync(0xffffffffull, v, 4);
  v += __shfl_down_sync(0xffffffffull, v, 2);
  v += __shfl_down_sync(0xffffffffull, v, 1);
  if (lane == 0) red[warp] = v;
  __syncthreads();
  float total = 0.0f;
  if (threadIdx.x < 8) total = red[threadIdx.x];
  total += __shfl_down_sync(0xffffffffull, total, 4);
  total += __shfl_down_sync(0xffffffffull, total, 2);
  total += __shfl_down_sync(0xffffffffull, total, 1);
  if (threadIdx.x == 0) inv_s = rsqrtf(total / static_cast<float>(d) + eps);
  __syncthreads();
  const float inv = inv_s;
  __half* dst = kv_cache + (static_cast<std::size_t>(start_pos + t) * kv_heads + h) * d;
  const std::uint32_t half = rot_dim / 2;
  const std::uint32_t i = threadIdx.x;
  // Register-stage before any write (partner-thread read race; see Q).
  float nv = 0.0f, nb = 0.0f;
  if (i < d) nv = row[i] * inv * gamma[i];
  if (i < half) nb = row[i + half] * inv * gamma[i + half];
  __syncthreads();
  if (i < half) {
    const float pos = static_cast<float>(start_pos + t);
    const float inv_freq =
        1.0f / powf(theta, (2.0f * static_cast<float>(i)) /
                               static_cast<float>(d));
    const float ang = pos * inv_freq;
    const float c = cosf(ang);
    const float sn = sinf(ang);
    const float oa = nv * c - nb * sn;
    const float ob = nb * c + nv * sn;
    row[i] = oa;
    row[i + half] = ob;
    dst[i] = __float2half(oa);
    dst[i + half] = __float2half(ob);
  } else if (i >= rot_dim && i < d) {
    row[i] = nv;
    dst[i] = __float2half(nv);
  }
}

// ---------------------------------------------------------------------------
// Gated depthwise causal conv.
// Layouts: bct[t] = [B(0..H), C(H..2H), x(2H..3H)]; conv_w is [H, K] F16
// (kernel taps in order: tap j multiplies position t-(K-1)+j); state is
// [K-1, H] F32 rolling x-history (oldest first), zeroed at sequence start.
// Prefill: one block per channel; threads stride over taps.
// ---------------------------------------------------------------------------
__global__ void GatedConvPrefillKernel(const float* __restrict__ bct,
                                       const __half* __restrict__ conv_w,
                                       float* __restrict__ gated,
                                       std::uint32_t n_tokens,
                                       std::uint32_t hidden,
                                       std::uint32_t kernel,
                                       const float* __restrict__ hist) {
  // One block per token; threads stride over channels (contiguous in all
  // three matrices). Per-element math and order are unchanged.
  const std::uint32_t t = blockIdx.x;
  const float* row = bct + static_cast<std::size_t>(t) * 3 * hidden;
  float* out = gated + static_cast<std::size_t>(t) * hidden;
  for (std::uint32_t c = threadIdx.x; c < hidden; c += blockDim.x) {
    // HF order: y = C * conv(B * x). The conv input at position s is
    // B[s] * x[s] (the state history stores the same product).
    float acc = 0.0f;
#pragma unroll
    for (std::uint32_t j = 0; j < kernel; ++j) {
      const std::int32_t src = static_cast<std::int32_t>(t) -
                               static_cast<std::int32_t>(kernel - 1) +
                               static_cast<std::int32_t>(j);
      float bx = 0.0f;
      if (src >= 0) {
        const float* srow = bct + static_cast<std::size_t>(src) * 3 * hidden;
        bx = srow[c] * srow[2 * hidden + c];
      } else if (hist != nullptr) {
        // Extension span: positions before the span come from the rolling
        // state (oldest first, kernel-1 rows).
        bx = hist[static_cast<std::size_t>(src + static_cast<std::int32_t>(kernel - 1)) * hidden + c];
      }
      acc +=
          bx * __half2float(conv_w[static_cast<std::size_t>(j) * hidden + c]);
    }
    out[c] = row[hidden + c] * acc;
  }
}

// Persists the last kernel-1 (B*x) rows of a prefill span into state
// (HF caches the post-multiplication hidden states).
__global__ void ConvStateSaveKernel(const float* __restrict__ bct,
                                    float* __restrict__ state,
                                    std::uint32_t n_tokens,
                                    std::uint32_t hidden,
                                    std::uint32_t kernel, bool has_history) {
  const std::uint32_t c = blockIdx.x;
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t keep = kernel - 1;
  if (i >= keep) return;
  const std::int32_t src = static_cast<std::int32_t>(n_tokens) -
                           static_cast<std::int32_t>(keep) +
                           static_cast<std::int32_t>(i);
  float v = 0.0f;
  if (src >= 0) {
    const float* srow = bct + static_cast<std::size_t>(src) * 3 * hidden;
    v = srow[c] * srow[2 * hidden + c];
  } else if (has_history) {
    // Span shorter than the history window: keep the tail of the old rows
    // (old row n_tokens+i). Read all before any thread writes.
    v = state[static_cast<std::size_t>(n_tokens + i) * hidden + c];
  }
  __syncthreads();
  state[static_cast<std::size_t>(i) * hidden + c] = v;
}

// Decode step: state holds the previous K-1 x values (oldest first). The
// new row's x enters at tap K-1; afterwards the state shifts left by one
// and stores the new x at the end. One block per channel.
__global__ void GatedConvDecodeKernel(const float* __restrict__ bct_row,
                                      const __half* __restrict__ conv_w,
                                      float* __restrict__ gated,
                                      float* __restrict__ state,
                                      std::uint32_t hidden,
                                      std::uint32_t kernel) {
  const std::uint32_t c = blockIdx.x;
  const float* st = state + c;
  const __half* wcol = conv_w + c;
  float acc = 0.0f;
  for (std::uint32_t j = 0; j + 1 < kernel; ++j) {
    acc += st[j * hidden] * __half2float(wcol[j * hidden]);
  }
  // State holds B*x history; the new row enters as B*x too.
  const float bx_new = bct_row[c] * bct_row[2 * hidden + c];
  acc += bx_new * __half2float(wcol[(kernel - 1) * hidden]);
  gated[c] = bct_row[hidden + c] * acc;
}

// Fused conv decode step: same per-channel math and tap order as
// GatedConvDecodeKernel + ConvStateShiftKernel, one launch with a real
// thread block. Taps are captured in scalars BEFORE any shift write,
// so the shift reads registers, never the state being overwritten.
__global__ void __launch_bounds__(256) GatedConvDecodeFusedKernel(
    const float* __restrict__ bct_row, const __half* __restrict__ conv_w,
    float* __restrict__ gated, float* __restrict__ state,
    std::uint32_t hidden, std::uint32_t kernel) {
  const std::uint32_t c0 = blockIdx.x * blockDim.x + threadIdx.x;
  if (c0 >= hidden) return;
  const float bx_new = bct_row[c0] * bct_row[2 * hidden + c0];
  float acc = 0.0f;
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f, t4 = 0.0f, t5 = 0.0f,
        t6 = 0.0f;
  // kernel <= 8 (launcher guard): taps 0..kernel-2 from state, in order.
  if (kernel > 1) { t0 = state[c0]; acc += t0 * __half2float(conv_w[c0]); }
  if (kernel > 2) { t1 = state[hidden + c0]; acc += t1 * __half2float(conv_w[hidden + c0]); }
  if (kernel > 3) { t2 = state[2 * hidden + c0]; acc += t2 * __half2float(conv_w[2 * hidden + c0]); }
  if (kernel > 4) { t3 = state[3 * hidden + c0]; acc += t3 * __half2float(conv_w[3 * hidden + c0]); }
  if (kernel > 5) { t4 = state[4 * hidden + c0]; acc += t4 * __half2float(conv_w[4 * hidden + c0]); }
  if (kernel > 6) { t5 = state[5 * hidden + c0]; acc += t5 * __half2float(conv_w[5 * hidden + c0]); }
  if (kernel > 7) { t6 = state[6 * hidden + c0]; acc += t6 * __half2float(conv_w[6 * hidden + c0]); }
  acc += bx_new * __half2float(conv_w[(kernel - 1) * hidden + c0]);
  gated[c0] = bct_row[hidden + c0] * acc;
  // shift from captured taps; last slot receives bx_new
  if (kernel > 1) state[c0] = (kernel > 2) ? t1 : bx_new;
  if (kernel > 2) state[hidden + c0] = (kernel > 3) ? t2 : bx_new;
  if (kernel > 3) state[2 * hidden + c0] = (kernel > 4) ? t3 : bx_new;
  if (kernel > 4) state[3 * hidden + c0] = (kernel > 5) ? t4 : bx_new;
  if (kernel > 5) state[4 * hidden + c0] = (kernel > 6) ? t5 : bx_new;
  if (kernel > 6) state[5 * hidden + c0] = (kernel > 7) ? t6 : bx_new;
  if (kernel > 7) state[6 * hidden + c0] = bx_new;
}

// Compact shift kernel: state[c + j*H] = (j+1 < K-1) ? old state[c+(j+1)*H]
// : B_new[c] * x_new[c]. Launched over (channel-blocks x (K-1) threads).
__global__ void ConvStateShiftKernel(float* __restrict__ state,
                                     const float* __restrict__ bct_row,
                                     std::uint32_t hidden,
                                     std::uint32_t kernel) {
  const std::uint32_t c = blockIdx.x;
  const std::uint32_t j = threadIdx.x;
  if (j + 1 >= kernel) return;
  float* dst = state + static_cast<std::size_t>(j) * hidden + c;
  *dst = (j + 2 < kernel) ? state[static_cast<std::size_t>(j + 1) * hidden + c]
                          : bct_row[c] * bct_row[2 * hidden + c];
}

// ---------------------------------------------------------------------------
// Per-head sigmoid gate.
// ---------------------------------------------------------------------------
__global__ void SigmoidGateKernel(const float* __restrict__ attn,
                                  const float* __restrict__ gate,
                                  float* __restrict__ out,
                                  std::uint32_t heads, std::uint32_t d) {
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t h = blockIdx.y;
  const std::size_t base =
      (static_cast<std::size_t>(t) * heads + h) * d;
  const float g = 1.0f / (1.0f + expf(-gate[static_cast<std::size_t>(t) * heads + h]));
  for (std::uint32_t i = threadIdx.x; i < d; i += blockDim.x) {
    out[base + i] = attn[base + i] * g;
  }
}

// ---------------------------------------------------------------------------
// Sliding-window F16 attention (llama AttentionF16 shape + window start).
// ---------------------------------------------------------------------------
__global__ void AttentionWindowKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ out,
    std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t window,
    float score_scale) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t kvh = h / (heads / kv_heads);
  const std::uint32_t pos = start_pos + t;
  const std::uint32_t kv_begin = (window == 0 || pos + 1 <= window)
                                     ? 0u
                                     : (pos + 1 - window);
  const std::uint32_t dpl = d <= 32u ? 1u : d / 32u;
  const bool active = (lane * dpl < d);
  const float* qrow = q + (static_cast<std::size_t>(t) * heads + h) * d;
  float m = -1e30f;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  for (std::uint32_t j = kv_begin; j <= pos; ++j) {
    const __half* krow =
        k_cache + (static_cast<std::size_t>(j) * kv_heads + kvh) * d;
    float dot = 0.0f;
    if (active) {
      for (std::uint32_t u = 0; u < dpl; ++u) {
        const std::uint32_t e = lane * dpl + u;
        dot += (e < d) ? qrow[e] * __half2float(krow[e]) : 0.0f;
      }
    }
    dot += __shfl_down_sync(0xffffffffull, dot, 16);
    dot += __shfl_down_sync(0xffffffffull, dot, 8);
    dot += __shfl_down_sync(0xffffffffull, dot, 4);
    dot += __shfl_down_sync(0xffffffffull, dot, 2);
    dot += __shfl_down_sync(0xffffffffull, dot, 1);
    const float full = __shfl_sync(0xffffffffull, dot, 0);
    const float score = full * score_scale;
    float m_new = m;
    if (lane == 0) {
      m_new = m > score ? m : score;
    }
    const float msh = __shfl_sync(0xffffffffull, m_new, 0);
    const float corr = (lane == 0 && m == -1e30f) ? 0.0f : expf(m - msh);
    const float wgt = expf(score - msh);
    if (active) {
      const __half* vrow =
          v_cache + (static_cast<std::size_t>(j) * kv_heads + kvh) * d;
      const std::uint32_t e0 = lane * dpl;
      const float vs0 =
          (dpl > 0 && e0 + 0 < d) ? __half2float(vrow[e0 + 0]) : 0.0f;
      const float vs1 =
          (dpl > 1 && e0 + 1 < d) ? __half2float(vrow[e0 + 1]) : 0.0f;
      const float vs2 =
          (dpl > 2 && e0 + 2 < d) ? __half2float(vrow[e0 + 2]) : 0.0f;
      const float vs3 =
          (dpl > 3 && e0 + 3 < d) ? __half2float(vrow[e0 + 3]) : 0.0f;
      acc0 = acc0 * corr + wgt * vs0;
      acc1 = acc1 * corr + wgt * vs1;
      acc2 = acc2 * corr + wgt * vs2;
      acc3 = acc3 * corr + wgt * vs3;
    }
    m = msh;
    if (lane == 0) {
      l = l * corr + wgt;
    }
  }
  const float mf = __shfl_sync(0xffffffffull, m, 0);
  const float lf = __shfl_sync(0xffffffffull, l, 0);
  if (active) {
    float* orow = out + (static_cast<std::size_t>(t) * heads + h) * d;
    const float inv = 1.0f / lf;
    const std::uint32_t e0 = lane * dpl;
    const float fix = expf(m - mf) * inv;
    if (dpl > 0 && e0 + 0 < d) orow[e0 + 0] = acc0 * fix;
    if (dpl > 1 && e0 + 1 < d) orow[e0 + 1] = acc1 * fix;
    if (dpl > 2 && e0 + 2 < d) orow[e0 + 2] = acc2 * fix;
    if (dpl > 3 && e0 + 3 < d) orow[e0 + 3] = acc3 * fix;
  }
}

// Grouped prefill attention: one block (4 waves) covers 4 consecutive
// query tokens of the SAME head; KV tiles of 32 rows are staged in LDS
// once per block instead of being re-read from global per token.
// Per-wave state stays scalar (m/l/acc[dpl]) exactly like
// AttentionWindowKernel; per-(token,head) math and j order identical.
__global__ void __launch_bounds__(128) AttentionWindowGroupedKernel(
    const float* __restrict__ q, const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache, float* __restrict__ out,
    std::uint32_t n_tokens, std::uint32_t start_pos, std::uint32_t heads,
    std::uint32_t kv_heads, std::uint32_t d, std::uint32_t window,
    float score_scale) {
  __shared__ __half s_k[32][128];
  __shared__ __half s_v[32][128];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t0 = blockIdx.y * 4u;
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t kvh = h / (heads / kv_heads);
  const std::uint32_t t = t0 + wave;
  const std::uint32_t dpl = d / 32u;
  const std::uint32_t pos = start_pos + t;
  const std::uint32_t kv_begin = (window == 0 || pos + 1 <= window)
                                     ? 0u : (pos + 1 - window);
  float qf[4];
  if (t < n_tokens) {
    const float* qrow = q + (static_cast<std::size_t>(t) * heads + h) * d;
#pragma unroll
    for (std::uint32_t u = 0; u < dpl; ++u) qf[u] = qrow[lane * dpl + u];
  } else {
#pragma unroll
    for (std::uint32_t u = 0; u < dpl; ++u) qf[u] = 0.0f;
  }
  float m = -1e30f;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  const std::uint32_t pos_max = start_pos + min(t0 + 4u, n_tokens) - 1u;
  const std::uint32_t tile_begin = (window == 0 || pos_max + 1 <= window)
                                       ? 0u : (pos_max + 1 - window);
  for (std::uint32_t tile = tile_begin; tile <= pos_max; tile += 32u) {
    const std::uint32_t tile_hi = min(tile + 32u, pos_max + 1u);
    for (std::uint32_t flat = tid; flat < 32u * d; flat += 128u) {
      const std::uint32_t jr = flat / d, e = flat % d;
      const std::uint32_t j = tile + jr;
      if (j < tile_hi) {
        s_k[jr][e] = k_cache[(static_cast<std::size_t>(j) * kv_heads + kvh) * d + e];
        s_v[jr][e] = v_cache[(static_cast<std::size_t>(j) * kv_heads + kvh) * d + e];
      }
    }
    __syncthreads();
    const std::uint32_t j0 = max(tile, kv_begin);
    const std::uint32_t j1 = min(tile_hi, pos + 1u);
    for (std::uint32_t j = j0; j < j1; ++j) {
      const std::uint32_t jr = j - tile;
      float dot = 0.0f;
#pragma unroll
      for (std::uint32_t u = 0; u < dpl; ++u)
        dot += qf[u] * __half2float(s_k[jr][lane * dpl + u]);
      dot += __shfl_down_sync(0xffffffffull, dot, 16);
      dot += __shfl_down_sync(0xffffffffull, dot, 8);
      dot += __shfl_down_sync(0xffffffffull, dot, 4);
      dot += __shfl_down_sync(0xffffffffull, dot, 2);
      dot += __shfl_down_sync(0xffffffffull, dot, 1);
      const float full = __shfl_sync(0xffffffffull, dot, 0);
      const float score = full * score_scale;
      float m_new = m;
      if (lane == 0) m_new = m > score ? m : score;
      const float msh = __shfl_sync(0xffffffffull, m_new, 0);
      const float corr = (lane == 0 && m == -1e30f) ? 0.0f : expf(m - msh);
      const float wgt = expf(score - msh);
#pragma unroll
      for (std::uint32_t u = 0; u < dpl; ++u) {
        const float vv = __half2float(s_v[jr][lane * dpl + u]);
        if (u == 0) acc0 = acc0 * corr + wgt * vv;
        else if (u == 1) acc1 = acc1 * corr + wgt * vv;
        else if (u == 2) acc2 = acc2 * corr + wgt * vv;
        else acc3 = acc3 * corr + wgt * vv;
      }
      m = msh;
      if (lane == 0) l = l * corr + wgt;
    }
    __syncthreads();
  }
  if (t < n_tokens) {
    float* orow = out + (static_cast<std::size_t>(t) * heads + h) * d;
    const float lf = __shfl_sync(0xffffffffull, l, 0);
    const float inv = 1.0f / lf;
    const std::uint32_t e0 = lane * dpl;
    if (dpl > 0) orow[e0 + 0] = acc0 * inv;
    if (dpl > 1) orow[e0 + 1] = acc1 * inv;
    if (dpl > 2) orow[e0 + 2] = acc2 * inv;
    if (dpl > 3) orow[e0 + 3] = acc3 * inv;
  }
}

}  // namespace

void HeadRmsNorm(const float* x, const float* gamma, float* out,
                 std::uint32_t n_tokens, std::uint32_t heads,
                 std::uint32_t head_dim, float eps, hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(HeadRmsNormKernel, dim3(n_tokens, heads), dim3(256), 0,
                     stream, x, gamma, out, heads, head_dim, eps);
}

void RopeZeroTail(float* x, std::uint32_t n_tokens, std::uint32_t heads,
                  std::uint32_t head_dim, std::uint32_t rot_dim,
                  std::uint32_t start_pos, float theta, hipStream_t stream) {
  if (n_tokens == 0 || rot_dim == 0) return;
  hipLaunchKernelGGL(RopeZeroTailKernel, dim3(n_tokens, heads),
                     dim3(rot_dim / 2), 0, stream, x, heads, head_dim, rot_dim,
                     start_pos, theta);
}

void QNormRopeFused(float* x, const float* gamma, std::uint32_t n_tokens,
                    std::uint32_t heads, std::uint32_t head_dim,
                    std::uint32_t rot_dim, std::uint32_t start_pos,
                    float theta, float eps, hipStream_t stream) {
  if (n_tokens == 0 || rot_dim == 0) return;
  hipLaunchKernelGGL(QNormRopeFusedKernel, dim3(n_tokens, heads),
                     dim3(256), 0, stream, x, gamma, heads, head_dim,
                     rot_dim, start_pos, theta, eps);
}

void KNormRopeStoreFused(float* x, const float* gamma, __half* kv_cache,
                         std::uint32_t n_tokens, std::uint32_t heads,
                         std::uint32_t head_dim, std::uint32_t rot_dim,
                         std::uint32_t start_pos, float theta, float eps,
                         hipStream_t stream) {
  if (n_tokens == 0 || rot_dim == 0) return;
  hipLaunchKernelGGL(KNormRopeStoreFusedKernel, dim3(n_tokens, heads),
                     dim3(256), 0, stream, x, gamma, kv_cache, heads,
                     heads, head_dim, rot_dim, start_pos, theta, eps);
}

void GatedConvPrefill(const float* bct, const __half* conv_w, float* gated,
                      float* state, std::uint32_t n_tokens,
                      std::uint32_t hidden, std::uint32_t kernel,
                      hipStream_t stream, bool has_history) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(GatedConvPrefillKernel, dim3(n_tokens), dim3(256),
                     0, stream, bct, conv_w, gated, n_tokens, hidden, kernel,
                     (has_history && state != nullptr)
                         ? static_cast<const float*>(state)
                         : static_cast<const float*>(nullptr));
  if (state != nullptr && kernel > 1) {
    hipLaunchKernelGGL(ConvStateSaveKernel, dim3(hidden), dim3(kernel - 1), 0,
                       stream, bct, state, n_tokens, hidden, kernel,
                       has_history);
  }
}

void GatedConvDecode(const float* bct_row, const __half* conv_w, float* gated,
                     float* state, std::uint32_t hidden, std::uint32_t kernel,
                     hipStream_t stream) {
  if (kernel <= 8u && state != nullptr) {
    hipLaunchKernelGGL(GatedConvDecodeFusedKernel,
                       dim3((hidden + 255u) / 256u), dim3(256), 0, stream,
                       bct_row, conv_w, gated, state, hidden, kernel);
    return;
  }
  hipLaunchKernelGGL(GatedConvDecodeKernel, dim3(hidden), dim3(1), 0, stream,
                     bct_row, conv_w, gated, state, hidden, kernel);
  if (kernel > 1) {
    hipLaunchKernelGGL(ConvStateShiftKernel, dim3(hidden),
                       dim3(kernel - 1), 0, stream, state, bct_row, hidden,
                       kernel);
  }
}

void SigmoidGate(const float* attn, const float* gate, float* out,
                 std::uint32_t n_tokens, std::uint32_t heads,
                 std::uint32_t head_dim, hipStream_t stream) {
  if (n_tokens == 0) return;
  hipLaunchKernelGGL(SigmoidGateKernel, dim3(n_tokens, heads), dim3(256), 0,
                     stream, attn, gate, out, heads, head_dim);
}

void AttentionF16Window(const float* q, const __half* k_cache,
                        const __half* v_cache, float* out,
                        std::uint32_t n_tokens, std::uint32_t start_pos,
                        std::uint32_t heads, std::uint32_t kv_heads,
                        std::uint32_t d, std::uint32_t window,
                        float score_scale, hipStream_t stream) {
  if (n_tokens == 0) return;
  if (d == 128u && n_tokens >= 4u) {
    hipLaunchKernelGGL(AttentionWindowGroupedKernel,
                       dim3(heads, (n_tokens + 3u) / 4u), dim3(128), 0,
                       stream, q, k_cache, v_cache, out, n_tokens, start_pos,
                       heads, kv_heads, d, window, score_scale);
    return;
  }
  hipLaunchKernelGGL(AttentionWindowKernel, dim3(heads, n_tokens), dim3(32), 0,
                     stream, q, k_cache, v_cache, out, n_tokens, start_pos,
                       heads, kv_heads, d, window, score_scale);
}

}  // namespace mbufo::models::lfm3::kernels
