#pragma once
// Shared DiT (diffusion transformer) NPU support: host-side math mirroring
// the parity shell bit-for-bit, plus streamed NPU GEMMs.
//
// The parity shells (RunFlux2KleinQuantE2E / RunZImageTurboQuantE2E) proved
// NPU-vs-FP32 equivalence per projection. The servable DiT ports in
// flux_dit_npu / zimage_dit_npu reuse these exact helpers so the only delta
// vs the shell is NPU-only GEMMs (no dual FP32 path at serve time).
// Convention: weights are [N, K] row-major f32 (streamed per projection);
// biases optional; all norms/activations/softmax stay host-FP32.

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <map>
#include <memory>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu::dit {

/// Optional timing of the DiT host/NPU split (NPU_DIT_PROF=1 prints it from the
/// tests). All timers are on the calling thread; ParFor regions are inside them.
struct DitProf {
  double attn_pre_ms{0}, flash_ms{0}, host_attn_ms{0}, lin_pack_ms{0}, lin_resize_ms{0};
  double lin_total_ms{0}, lin_gemm_ms{0};
  double h_norm_ms{0}, h_mod_ms{0}, h_qkcopy_ms{0}, h_gate_ms{0}, h_swiglu_ms{0};
  std::size_t lin_calls{0}, flash_calls{0};
  std::chrono::steady_clock::time_point t0{std::chrono::steady_clock::now()};
};
inline DitProf& Prof() {
  static DitProf p;
  return p;
}
inline double ProfMs(std::chrono::steady_clock::time_point a) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - a).count();
}
inline void DitProfReset() { Prof() = DitProf{}; }
inline void DitProfPrint(const char* tag) {
  const DitProf& p = Prof();
  const double total = ProfMs(p.t0);
  const double lin_other = p.lin_total_ms - p.lin_gemm_ms;
  const double other = total - p.lin_total_ms - p.attn_pre_ms - p.flash_ms -
                       p.host_attn_ms;
  std::printf(
      "[dit-prof %s] total %.0f ms | linear %.0f (gemm %.0f, read/pack/other %.0f, "
      "%zu calls) | attn: qknorm+rope+copy %.0f, npu flash %.0f (%zu calls), "
      "pack(first-use) %.0f resize %.0f | host attn %.0f | rest (modulation, norms, act, residual, text/VAE glue) %.0f | block host ops: norm %.0f mod %.0f qkcopy %.0f gate+res %.0f swiglu %.0f\n",
      tag, total, p.lin_total_ms, p.lin_gemm_ms, lin_other, p.lin_calls,
      p.attn_pre_ms, p.flash_ms, p.flash_calls, p.lin_pack_ms, p.lin_resize_ms, p.host_attn_ms, other, p.h_norm_ms, p.h_mod_ms, p.h_qkcopy_ms, p.h_gate_ms, p.h_swiglu_ms);
  std::fflush(stdout);
}

inline void RmsNormRows(const float* x, const float* w_or_null,
                        std::size_t rows, std::size_t cols, float eps,
                        std::vector<float>* out) {
  out->resize(rows * cols);
  PoolFor(rows, [&](std::size_t r0, std::size_t r1) {
    for (std::size_t r = r0; r < r1; ++r) {
      const float* xr = x + r * cols;
      float* yr = out->data() + r * cols;
      double ss = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
        ss += static_cast<double>(xr[c]) * static_cast<double>(xr[c]);
      }
      const float inv = static_cast<float>(
          1.0 / std::sqrt(ss / static_cast<double>(cols) + eps));
      for (std::size_t c = 0; c < cols; ++c) {
        yr[c] = xr[c] * inv * (w_or_null != nullptr ? w_or_null[c] : 1.0F);
      }
    }
  }, 16);
}

inline void SiluInPlace(std::vector<float>& v) {
  PoolFor(v.size(), [&](std::size_t b, std::size_t e) {
    for (std::size_t i = b; i < e; ++i)
      v[i] = v[i] / (1.0F + std::exp(-v[i]));
  }, 8192);
}

/// LayerNorm without affine (Flux/Z-Image blocks use elementwise_affine=False).
inline void LayerNormRows(const float* x, std::size_t rows, std::size_t cols,
                          float eps, std::vector<float>* out) {
  out->resize(rows * cols);
  PoolFor(rows, [&](std::size_t r0, std::size_t r1) {
    for (std::size_t r = r0; r < r1; ++r) {
      const float* xr = x + r * cols;
      float* yr = out->data() + r * cols;
      double sum = 0.0;
      for (std::size_t c = 0; c < cols; ++c)
        sum += (double)xr[c];
      const double mean = sum / (double)cols;
      double var = 0.0;
      for (std::size_t c = 0; c < cols; ++c) {
        const double d = (double)xr[c] - mean;
        var += d * d;
      }
      const float inv =
          static_cast<float>(1.0 / std::sqrt(var / (double)cols + eps));
      for (std::size_t c = 0; c < cols; ++c) {
        yr[c] = (float)((double)xr[c] - mean) * inv;
      }
    }
  }, 16);
}

/// 4-axis RoPE tables, exact port of Flux2PosEmbed + get_1d_rotary_pos_embed:
/// per-axis freqs in float64, adjacent-pair repeat_interleave, concatenated.
/// pos_ids rows are (t, h, w, l); axes_dims e.g. {32,32,32,32}, theta=2000.
inline void FluxRopeTables(std::span<const std::int32_t> pos_ids,
                           std::size_t rows, const std::size_t* axes_dims,
                           std::size_t n_axes, double theta,
                           std::vector<float>* cos_out,
                           std::vector<float>* sin_out) {
  std::size_t total_dim = 0;
  for (std::size_t a = 0; a < n_axes; ++a)
    total_dim += axes_dims[a];
  cos_out->assign(rows * total_dim, 0.0F);
  sin_out->assign(rows * total_dim, 0.0F);
  std::size_t dim_off = 0;
  for (std::size_t a = 0; a < n_axes; ++a) {
    const std::size_t dim = axes_dims[a];
    const std::size_t half = dim / 2u;
    for (std::size_t s = 0; s < rows; ++s) {
      const double pos = (double)pos_ids[s * 4u + a];
      float* co = cos_out->data() + s * total_dim + dim_off;
      float* so = sin_out->data() + s * total_dim + dim_off;
      for (std::size_t j = 0; j < half; ++j) {
        const double freq =
            1.0 / std::pow(theta, 2.0 * (double)j / (double)dim);
        const double ang = pos * freq;
        const float c = (float)std::cos(ang);
        const float si = (float)std::sin(ang);
        co[2u * j] = c;
        co[2u * j + 1u] = c;
        so[2u * j] = si;
        so[2u * j + 1u] = si;
      }
    }
    dim_off += dim;
  }
}

/// Apply precomputed adjacent-pair RoPE tables in place over [rows, dim].
/// The table row (total_dim, e.g. 128) repeats for each attention head chunk.
inline void RopeApplyTables(std::vector<float>* qkv, std::size_t rows,
                            std::size_t dim, std::span<const float> cos_t,
                            std::span<const float> sin_t,
                            std::size_t total_dim = 0) {
  if (total_dim == 0)
    total_dim = dim;
  const std::size_t heads = dim / total_dim;
  PoolFor(rows, [&](std::size_t r0, std::size_t r1) {
    for (std::size_t s = r0; s < r1; ++s) {
      float* v = qkv->data() + s * dim;
      const float* co = cos_t.data() + s * total_dim;
      const float* so = sin_t.data() + s * total_dim;
      for (std::size_t h = 0; h < heads; ++h) {
        for (std::size_t k = 0; k < total_dim; k += 2u) {
          float& x0 = v[h * total_dim + k];
          float& x1 = v[h * total_dim + k + 1u];
          const float c0 = co[k], s0 = so[k], c1 = co[k + 1u], s1 = so[k + 1u];
          const float y0 = x0 * c0 - x1 * s0;
          const float y1 = x0 * s1 + x1 * c1;
          x0 = y0;
          x1 = y1;
        }
      }
    }
  }, 16);
}

/// FLUX/Z-Image timestep sinusoid [256]: cos half then sin half,
/// freq = 10000^(-i/128) * sigma * 1000.
inline void TimestepSinusoid(float sigma, std::vector<float>* out) {
  out->assign(256, 0.0F);
  for (std::size_t i = 0; i < 128; ++i) {
    const float freq =
        std::pow(10000.0F, -static_cast<float>(i) / 128.0F) * sigma * 1000.0F;
    (*out)[i] = std::cos(freq);
    (*out)[128 + i] = std::sin(freq);
  }
}

/// Naive host [M,N]x[N,K] reference (test plumbing gate only).
inline void MatMulRefHost(const float* A, std::size_t M, const float* W_nk,
                          std::size_t N, std::size_t K, const float* bias,
                          std::vector<float>* C) {
  C->resize(M * N);
  for (std::size_t m = 0; m < M; ++m) {
    const float* a_row = A + m * K;
    float* c_row = C->data() + m * N;
    for (std::size_t n = 0; n < N; ++n) {
      const float* w_row = W_nk + n * K;
      double acc = (bias != nullptr) ? static_cast<double>(bias[n]) : 0.0;
      for (std::size_t k = 0; k < K; ++k) {
        acc += static_cast<double>(a_row[k]) * static_cast<double>(w_row[k]);
      }
      c_row[n] = static_cast<float>(acc);
    }
  }
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx512f"))) inline float DotAvx512(const float* a,
                                                          const float* b,
                                                          std::size_t n) {
  __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
  std::size_t k = 0;
  for (; k + 16 <= n; k += 16) {
    s0 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + k)),
                         _mm512_cvtps_pd(_mm256_loadu_ps(b + k)), s0);
    s1 = _mm512_fmadd_pd(_mm512_cvtps_pd(_mm256_loadu_ps(a + k + 8)),
                         _mm512_cvtps_pd(_mm256_loadu_ps(b + k + 8)), s1);
  }
  double acc = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
  for (; k < n; ++k)
    acc += static_cast<double>(a[k]) * static_cast<double>(b[k]);
  return static_cast<float>(acc);
}
#endif

/// MatMulRefHost on the host pool with double accumulation: the serving path
/// of the projections too narrow for the NPU tiles (embedders, output heads).
inline void MatMulHost(const float* A, std::size_t M, const float* W_nk,
                       std::size_t N, std::size_t K, const float* bias,
                       std::vector<float>* C) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  if (__builtin_cpu_supports("avx512f")) {
    C->resize(M * N);
    PoolFor(
        M,
        [&](std::size_t m0, std::size_t m1) {
          for (std::size_t m = m0; m < m1; ++m) {
            const float* a_row = A + m * K;
            float* c_row = C->data() + m * N;
            for (std::size_t n = 0; n < N; ++n) {
              const float d = DotAvx512(a_row, W_nk + n * K, K);
              c_row[n] = bias != nullptr ? d + bias[n] : d;
            }
          }
        },
        4);
    return;
  }
#endif
  MatMulRefHost(A, M, W_nk, N, K, bias, C);
}

inline float CosineSimHost(std::span<const float> a, std::span<const float> b) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
    na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
  }
  if (na <= 0.0 || nb <= 0.0)
    return 0.0F;
  return static_cast<float>(dot / (std::sqrt(na) * std::sqrt(nb)));
}

/// Exact port of the shell's ApplyGqaRopeAttn: per-head QK RMS-norm, 1D
/// interleaved RoPE at sequential positions, full (non-causal unless asked)
/// softmax at 1/sqrt(hd). Used by BOTH the NPU path and the test FP32 path.
inline void RopeAttn(const std::vector<float>& q_in,
                     const std::vector<float>& k_in,
                     const std::vector<float>& v_in,
                     std::span<const float> q_norm_w,
                     std::span<const float> k_norm_w, std::size_t seq_len,
                     std::size_t n_heads, std::size_t n_kv_heads,
                     std::size_t head_dim, float rope_theta, float rms_eps,
                     bool causal, std::vector<float>* ctx_out) {
  const std::size_t qd = n_heads * head_dim;
  const std::size_t kd = n_kv_heads * head_dim;
  const std::size_t half = head_dim / 2u;
  std::vector<float> q = q_in;
  std::vector<float> k = k_in;
  for (std::size_t t = 0; t < seq_len; ++t) {
    for (std::size_t h = 0; h < n_heads; ++h) {
      float* qh = q.data() + t * qd + h * head_dim;
      if (!q_norm_w.empty()) {
        double ss = 0.0;
        for (std::size_t i = 0; i < head_dim; ++i)
          ss += (double)qh[i] * qh[i];
        const float inv = static_cast<float>(
            1.0 / std::sqrt(ss / (double)head_dim + rms_eps));
        for (std::size_t i = 0; i < head_dim; ++i)
          qh[i] = qh[i] * inv * q_norm_w[i];
      }
      if (rope_theta > 0.0F) {
        for (std::size_t i = 0; i < half; ++i) {
          const double freq =
              std::pow((double)rope_theta, -2.0 * (double)i / (double)head_dim);
          const double ang = (double)t * freq;
          const float cs = (float)std::cos(ang), sn = (float)std::sin(ang);
          const float x0 = qh[i], x1 = qh[half + i];
          qh[i] = x0 * cs - x1 * sn;
          qh[half + i] = x1 * cs + x0 * sn;
        }
      }
    }
    for (std::size_t h = 0; h < n_kv_heads; ++h) {
      float* kh = k.data() + t * kd + h * head_dim;
      if (!k_norm_w.empty()) {
        double ss = 0.0;
        for (std::size_t i = 0; i < head_dim; ++i)
          ss += (double)kh[i] * kh[i];
        const float inv = static_cast<float>(
            1.0 / std::sqrt(ss / (double)head_dim + rms_eps));
        for (std::size_t i = 0; i < head_dim; ++i)
          kh[i] = kh[i] * inv * k_norm_w[i];
      }
      if (rope_theta > 0.0F) {
        for (std::size_t i = 0; i < half; ++i) {
          const double freq =
              std::pow((double)rope_theta, -2.0 * (double)i / (double)head_dim);
          const double ang = (double)t * freq;
          const float cs = (float)std::cos(ang), sn = (float)std::sin(ang);
          const float x0 = kh[i], x1 = kh[half + i];
          kh[i] = x0 * cs - x1 * sn;
          kh[half + i] = x1 * cs + x0 * sn;
        }
      }
    }
  }
  ctx_out->assign(seq_len * qd, 0.0F);
  const std::size_t group = n_heads / n_kv_heads;
  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(seq_len);
  for (std::size_t h = 0; h < n_heads; ++h) {
    const std::size_t kvh = h / group;
    for (std::size_t tq = 0; tq < seq_len; ++tq) {
      const float* qvec = q.data() + tq * qd + h * head_dim;
      const std::size_t tk_max = causal ? (tq + 1u) : seq_len;
      float max_s = -1.0e30F;
      for (std::size_t tk = 0; tk < tk_max; ++tk) {
        const float* kvec = k.data() + tk * kd + kvh * head_dim;
        double dot = 0.0;
        for (std::size_t i = 0; i < head_dim; ++i)
          dot += (double)qvec[i] * kvec[i];
        const float s = (float)dot * scale;
        scores[tk] = s;
        if (s > max_s)
          max_s = s;
      }
      double sum_exp = 0.0;
      for (std::size_t tk = 0; tk < tk_max; ++tk) {
        const float e = std::exp(scores[tk] - max_s);
        scores[tk] = e;
        sum_exp += (double)e;
      }
      const float inv_sum = (sum_exp > 0.0) ? (float)(1.0 / sum_exp) : 0.0F;
      float* cdst = ctx_out->data() + tq * qd + h * head_dim;
      for (std::size_t tk = 0; tk < tk_max; ++tk) {
        const float p = scores[tk] * inv_sum;
        const float* vvec = v_in.data() + tk * kd + kvh * head_dim;
        for (std::size_t i = 0; i < head_dim; ++i)
          cdst[i] += p * vvec[i];
      }
    }
  }
}

/// Shortest sequence the NPU attention takes. At 640 tokens and 24 heads the
/// NPU needs 7 ms and the host 33 ms (Krackan); 512 is the kernels' length
/// unit.
inline constexpr std::size_t kFlashMinTokens = 512;

/// Full softmax attention over [S, heads * hd] rows that are already normed and
/// rotated: the NPU flash kernel when a bundle covers the length and it is long
/// enough to pay for the transfers, otherwise the blocked host code.
inline void SquareAttention(const float* q, const float* k, const float* v,
                            std::size_t S, std::size_t heads, std::size_t hd,
                            std::vector<float>* ctx,
                            NpuQuantGemmEngine* engine) {
  ctx->resize(S * heads * hd);
  std::string flash_error;
  static const bool host_only = std::getenv("NPU_DIT_HOST_ATTN") != nullptr;
  const auto prof_flash = std::chrono::steady_clock::now();
  if (!host_only && engine != nullptr && hd == 128 && S >= kFlashMinTokens &&
      engine->FlashAttention(q, k, v, S, heads, ctx->data(), &flash_error)) {
    Prof().flash_ms += ProfMs(prof_flash);
    ++Prof().flash_calls;
    return;
  }
  const auto prof_host = std::chrono::steady_clock::now();
  if (std::getenv("NPU_DIT_PROF") != nullptr)
    std::fprintf(stderr, "[host-attn] n=%zu heads=%zu err=%s sup=%d\n", S,
                 heads, flash_error.c_str(),
                 engine ? int(engine->FlashAttentionSupports(S, heads)) : -1);
  HostAttentionParams hp;
  hp.n = S;
  hp.heads = heads;
  hp.kv_heads = heads;
  hp.head_dim = hd;
  hp.scale = 1.0F / std::sqrt(static_cast<float>(hd));
  HostAttention(q, k, v, hp, ctx->data());
  Prof().host_attn_ms += ProfMs(prof_host);
}

/// Joint attention with precomputed adjacent-pair RoPE tables and per-head
/// QK RMS-norm (weights per head dim). q [Sq,qd], k/v [Sk,kd]; rope tables
/// cover q rows (cos_q/sin_q) and k rows (cos_k/sin_k) separately. Full
/// (non-causal) softmax at 1/sqrt(hd). Used by the true-port FLUX blocks.
inline void JointAttnTables(
    const std::vector<float>& q_in, const std::vector<float>& k_in,
    const std::vector<float>& v_in, std::span<const float> q_norm_w,
    std::span<const float> k_norm_w, std::size_t Sq, std::size_t Sk,
    std::size_t n_heads, std::size_t n_kv_heads, std::size_t head_dim,
    std::span<const float> cos_q, std::span<const float> sin_q,
    std::span<const float> cos_k, std::span<const float> sin_k, float rms_eps,
    std::vector<float>* ctx_out, NpuQuantGemmEngine* engine = nullptr) {
  const auto prof_t0 = std::chrono::steady_clock::now();
  const std::size_t qd = n_heads * head_dim;
  const std::size_t kd = n_kv_heads * head_dim;
  std::vector<float> q = q_in;
  std::vector<float> k = k_in;
  PoolFor(Sq, [&](std::size_t t0, std::size_t t1) {
    for (std::size_t t = t0; t < t1; ++t) {
      for (std::size_t h = 0; h < n_heads; ++h) {
        float* qh = q.data() + t * qd + h * head_dim;
        if (!q_norm_w.empty()) {
          const float* nw = q_norm_w.data() + t * qd + h * head_dim;
          double ss = 0.0;
          for (std::size_t i = 0; i < head_dim; ++i)
            ss += (double)qh[i] * qh[i];
          const float inv = static_cast<float>(
              1.0 / std::sqrt(ss / (double)head_dim + rms_eps));
          for (std::size_t i = 0; i < head_dim; ++i)
            qh[i] = qh[i] * inv * nw[i];
        }
      }
    }
  }, 16);
  PoolFor(Sk, [&](std::size_t t0, std::size_t t1) {
    for (std::size_t t = t0; t < t1; ++t) {
      for (std::size_t h = 0; h < n_kv_heads; ++h) {
        float* kh = k.data() + t * kd + h * head_dim;
        if (!k_norm_w.empty()) {
          const float* nw = k_norm_w.data() + t * kd + h * head_dim;
          double ss = 0.0;
          for (std::size_t i = 0; i < head_dim; ++i)
            ss += (double)kh[i] * kh[i];
          const float inv = static_cast<float>(
              1.0 / std::sqrt(ss / (double)head_dim + rms_eps));
          for (std::size_t i = 0; i < head_dim; ++i)
            kh[i] = kh[i] * inv * nw[i];
        }
      }
    }
  }, 16);
  RopeApplyTables(&q, Sq, qd, cos_q, sin_q, head_dim);
  RopeApplyTables(&k, Sk, kd, cos_k, sin_k, head_dim);
  Prof().attn_pre_ms += ProfMs(prof_t0);
  if (Sq == Sk && n_kv_heads == n_heads) {
    SquareAttention(q.data(), k.data(), v_in.data(), Sq, n_heads, head_dim,
                    ctx_out, engine);
    return;
  }
  ctx_out->assign(Sq * qd, 0.0F);
  const std::size_t group = n_heads / n_kv_heads;
  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(Sk);
  for (std::size_t h = 0; h < n_heads; ++h) {
    const std::size_t kvh = h / group;
    for (std::size_t tq = 0; tq < Sq; ++tq) {
      const float* qvec = q.data() + tq * qd + h * head_dim;
      float max_s = -1.0e30F;
      for (std::size_t tk = 0; tk < Sk; ++tk) {
        const float* kvec = k.data() + tk * kd + kvh * head_dim;
        double dot = 0.0;
        for (std::size_t i = 0; i < head_dim; ++i)
          dot += (double)qvec[i] * kvec[i];
        const float s = (float)dot * scale;
        scores[tk] = s;
        if (s > max_s)
          max_s = s;
      }
      double sum_exp = 0.0;
      for (std::size_t tk = 0; tk < Sk; ++tk) {
        const float e = std::exp(scores[tk] - max_s);
        scores[tk] = e;
        sum_exp += (double)e;
      }
      const float inv_sum = (sum_exp > 0.0) ? (float)(1.0 / sum_exp) : 0.0F;
      float* cdst = ctx_out->data() + tq * qd + h * head_dim;
      for (std::size_t tk = 0; tk < Sk; ++tk) {
        const float p = scores[tk] * inv_sum;
        const float* vvec = v_in.data() + tk * kd + kvh * head_dim;
        for (std::size_t i = 0; i < head_dim; ++i)
          cdst[i] += p * vvec[i];
      }
    }
  }
}

/// Streamed NPU linear: read f32 [N,K] (+ optional [N] bias), pack, GEMM.
class DitNpuLinear {
public:
  DitNpuLinear() = default;
  void Bind(NpuShardReader* reader, NpuQuantGemmEngine* engine,
            NpuQuantMode mode) {
    reader_ = reader;
    engine_ = engine;
    mode_ = mode;
  }
  [[nodiscard]] bool Run(const std::string& weight_name,
                         const std::string& bias_name, std::span<const float> x,
                         std::size_t M, std::size_t N, std::size_t K,
                         std::vector<float>* y, double* npu_ms,
                         std::string* error) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = RunImpl(weight_name, bias_name, x, M, N, K, y, npu_ms, error);
    Prof().lin_total_ms += ProfMs(t0);
    ++Prof().lin_calls;
    return ok;
  }

private:
  template <typename... A>
  bool TimedGemm(A&&... a) {
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = engine_->Gemm(std::forward<A>(a)...);
    Prof().lin_gemm_ms += ProfMs(t0);
    return ok;
  }
  [[nodiscard]] bool RunImpl(const std::string& weight_name,
                             const std::string& bias_name,
                             std::span<const float> x, std::size_t M,
                             std::size_t N, std::size_t K, std::vector<float>* y,
                             double* npu_ms, std::string* error) {
    // Packed-weight cache (MBUFO_DIT_WEIGHT_CACHE_MIB, default 7000, 0 = off): a matrix
    // read, quantized and uploaded once is reused by every later call (the
    // denoising steps repeat the same ~200 Linears).
    static const std::size_t cache_budget =
        (std::getenv("MBUFO_DIT_WEIGHT_CACHE_MIB") != nullptr
             ? std::strtoull(std::getenv("MBUFO_DIT_WEIGHT_CACHE_MIB"), nullptr, 10)
             : 7000ULL) << 20U;
    if (cache_budget != 0 && N % 256u == 0u && K % 256u == 0u) {
      auto it = cache_.find(weight_name);
      const auto prof_pack = std::chrono::steady_clock::now();
      const bool was_miss = it == cache_.end();
      if (it == cache_.end() &&
          cache_bytes_ + N * K + N * K / 16 <= cache_budget) {
        auto e = std::make_unique<CacheEntry>();
        if (!bias_name.empty() && !reader_->ReadF32(bias_name, N, &e->bias, error))
          return false;
        const bool q8 = mode_ == NpuQuantMode::kQ8Bfp16;
        const bool round = q8 && std::getenv("NPU_DIT_FLOOR") == nullptr;
        const auto produce = [&](std::vector<float>* w) {
          if (!reader_->ReadF32(weight_name, N * K, w, error))
            return false;
          if (round)
            graph::RoundBfp16Ebs8NK(w->data(), N, K);
          return true;
        };
        const auto key = reader_->PackKey(std::span(&weight_name, 1),
                                          round ? "q8r" : (q8 ? "q8" : "q4"));
        if (!engine_->PackCachedNK(key, produce, N, K, mode_, &e->qm, error))
          return false;
        cache_bytes_ += N * K + N * K / 16;
        it = cache_.emplace(weight_name, std::move(e)).first;
      }
      if (was_miss) Prof().lin_pack_ms += ProfMs(prof_pack);
      if (it != cache_.end()) {
        std::vector<float> b0;
        const auto prof_rs = std::chrono::steady_clock::now();
        y->resize(M * N);
        Prof().lin_resize_ms += ProfMs(prof_rs);
        return TimedGemm(x.data(), M, it->second->qm, y->data(),
                             bias_name.empty() ? nullptr : it->second->bias.data(),
                             npu_ms, error);
      }
    }
    // Narrow projections (embedders, output heads) are small and run on the
    // host every step: keep their fp32 weights.
    static const bool ref_host = std::getenv("NPU_HOST_GEMM") != nullptr;
    if (!ref_host && (N % 256u != 0u || K % 256u != 0u) &&
        N * K <= (std::size_t{4} << 20U)) {
      auto it = host_cache_.find(weight_name);
      if (it == host_cache_.end()) {
        HostEntry e;
        if (!reader_->ReadF32(weight_name, N * K, &e.w, error))
          return false;
        if (!bias_name.empty() &&
            !reader_->ReadF32(bias_name, N, &e.bias, error))
          return false;
        it = host_cache_.emplace(weight_name, std::move(e)).first;
      }
      const HostEntry& e = it->second;
      MatMulHost(x.data(), M, e.w.data(), N, K,
                 e.bias.empty() ? nullptr : e.bias.data(), y);
      return true;
    }
    std::vector<float> w, b;
    if (!reader_->ReadF32(weight_name, N * K, &w, error))
      return false;
    const float* bp = nullptr;
    if (!bias_name.empty()) {
      if (!reader_->ReadF32(bias_name, N, &b, error))
        return false;
      bp = b.data();
    }
    // Diagnostic: NPU_HOST_GEMM=1 forces host FP32 (isolates math vs quant).
    static const bool host_only = std::getenv("NPU_HOST_GEMM") != nullptr;
    if (host_only) {
      MatMulRefHost(x.data(), M, w.data(), N, K, bp, y);
      return true;
    }
    // The NPU kernel packs in 256-wide tiles; narrow projections (DiT
    // embedders/heads) fall back to host FP32, exactly as the parity shell
    // does for x_embedder/proj_out.
    if (N % 256u != 0u || K % 256u != 0u) {
      MatMulHost(x.data(), M, w.data(), N, K, bp, y);
      return true;
    }
    QuantWeightMatrix qm;
    // Round to the packer's grid first (nearest) as the engine path does; the
    // packer alone floors, a -0.5 LSB bias on every weight.
    if (mode_ == NpuQuantMode::kQ8Bfp16 &&
        std::getenv("NPU_DIT_FLOOR") == nullptr)
      graph::RoundBfp16Ebs8NK(w.data(), N, K);
    if (!engine_->PackMatrixNK(w.data(), N, K, mode_, false, &qm, error)) {
      return false;
    }
    y->resize(M * N);
    return TimedGemm(x.data(), M, qm, y->data(), bp, npu_ms, error);
  }

  struct CacheEntry {
    QuantWeightMatrix qm;
    std::vector<float> bias;
  };
  struct HostEntry {
    std::vector<float> w, bias;
  };
  std::map<std::string, HostEntry> host_cache_;
  NpuShardReader* reader_ = nullptr;
  NpuQuantGemmEngine* engine_ = nullptr;
  NpuQuantMode mode_ = NpuQuantMode::kQ8Bfp16;
  std::map<std::string, std::unique_ptr<CacheEntry>> cache_;
  std::size_t cache_bytes_ = 0;
};

}  // namespace mbufo::core::npu::dit
