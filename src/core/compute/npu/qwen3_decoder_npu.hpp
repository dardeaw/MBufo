#pragma once
// Shared Qwen3-style decoder core for NPU-only prefill + KV-cache decode.
//
// Thinker (ASR), talker (TTS) and code predictor (TTS) are the same Qwen3
// block math with different shapes/prefixes, so they all run through this
// one class. Model adapters (thinker/talker/predictor headers) own their
// embed tables, LM heads, projections and sampling; this file owns layers,
// KV cache, attention, norms and the NPU GEMM calls.
//
// Numerics mirror the parity shell exactly: RMSNorm, per-head QK-norm,
// RoPE at absolute positions, causal softmax, SiLU MLP. The decode path is
// gated by prefill(T)+1step vs prefill(T+1) cosine (>= 0.998), same as P1.

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/core/compute/kv_cache/gqa_kv_cache.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_lm_head.hpp"
#include "src/core/compute/npu/npu_row_q8_head.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_decode_layer.hpp"
#include "src/core/compute/npu/npu_prefill_layer.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

struct Qwen3NpuDecoderConfig {
  std::string layers_prefix;  // e.g. "talker.model.layers"
  std::string norm_key;       // e.g. "talker.model.norm.weight"
  std::size_t layers = 28;
  std::size_t hidden = 2048;
  std::size_t inter = 6144;
  std::size_t n_heads = 16;
  std::size_t n_kv_heads = 8;
  std::size_t head_dim = 128;
  float rms_eps = 1.0e-6F;
  float rope_theta = 1000000.0F;
  std::size_t max_seq = 512;
  /// Keep every packed weight resident across calls (decode loops: talker,
  /// predictor). Off = read + pack per call (one-shot prefill users).
  bool cache_weights = false;
  /// LogitsTop1 fallback tier: use the shared RowQ8 CPU head when no device
  /// lm_head kernel exists. On by default (validated lossless-argmax for
  /// ASR/VLM; TTS measured greedy codec-token flips vs FP32 but keeps the
  /// default per product decision). MBUFO_NPU_Q8_HEAD=1 force-enables;
  /// MBUFO_NPU_FP32_HEAD=1 force-disables.
  bool q8_head_fallback = true;
  /// Qwen3 normalises q/k per head; Qwen2 (InternVL2.5-1B, GOT-OCR2) does not
  /// but has q/k/v biases.
  bool qk_norm = true;
  bool qkv_bias = false;
  /// Qwen3.5 hybrid layers: empty = every layer is full attention.
  /// Non-empty entries are "linear_attention" (Gated DeltaNet) or
  /// "full_attention", one per layer.
  std::vector<std::string> layer_types;
  std::size_t gdn_num_k_heads = 0;
  std::size_t gdn_num_v_heads = 0;
  std::size_t gdn_key_dim = 0;
  std::size_t gdn_val_dim = 0;
  std::size_t gdn_conv_kernel = 0;
  /// Fraction of head_dim the RoPE rotates (Qwen3.5: 0.25); 1 = full.
  float rotary_factor = 1.0F;
  /// q_proj emits [q|gate] concatenated (Qwen3.5 attention output gate).
  bool attn_output_gate = false;
  /// Qwen3.5 RMSNorm is zero-centered: x * rsqrt * (1 + weight).
  bool rms_zero_centered = false;
  /// LFM3 mode: sandwich norms (post_operator/post_ffn), "conv" layer types
  /// (gated depthwise short-conv), per-head sigmoid attention gate, sliding
  /// window layers. Norm/MLP weight names follow the LFM3 checkpoint layout.
  bool lfm3 = false;
  std::size_t lfm_conv_kernel = 0;     // depthwise conv width (7)
  std::size_t lfm_sliding_window = 0;  // sliding_attention window (256)
  /// LFM3 per-attention-type RoPE. layer_types entries may be
  /// "full_attention" (theta 1e6, partial 0.5) or "sliding_attention"
  /// (theta 1e4, partial 1.0); the main rope_* fields describe full_attention.
  float lfm_sliding_rope_theta = 10000.0F;
  float lfm_sliding_rotary_factor = 1.0F;
};

namespace qwen3_detail {

/// Debug accumulators (ms) for decode-loop profiling.
inline double g_prof[4] = {0, 0, 0, 0};  // run_layers, linear, head, reads
/// MBUFO_ASR_PROF: per-section laps, row 0 = decode steps, row 1 = prefill.
/// 0 reads+residual, 1 input norm, 2 qkv gemm, 3 qk-norm+rope, 4 attention, 5
/// o_proj gemm (+kv copy), 6 residual+post-norm, 7 gate/up gemm, 8 silu*up, 9
/// down gemm, 10 kv-cache commit, 11 calls
inline double g_prof2[2][12] = {};
inline double NowMs() {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

inline void RmsNormRow(const float* x, const float* w, std::size_t dim,
                       float eps, float* y) {
  double ss = 0.0;
  for (std::size_t i = 0; i < dim; ++i) {
    ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
  }
  const float inv =
      static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(dim) + eps));
  for (std::size_t i = 0; i < dim; ++i)
    y[i] = x[i] * inv * w[i];
}

inline float SiluLocal(float x) noexcept {
  return x / (1.0F + std::exp(-x));
}

/// Gated DeltaNet recurrent step over `T` rows (Qwen3.5 linear_attention).
/// `qkv` [T, qkv_dim] is post-conv mixed_qkv (SiLU applied by caller per
/// position as the rolling conv state advances); `z` [T, gate_dim] is the
/// output gate; `a`/`beta` [T, num_v_heads] are the per-step decay/beta
/// projections. `state` [num_v_heads, val_dim*key_dim] and `conv_state`
/// [qkv_dim, conv_kernel-1 past rows] carry across calls; the caller feeds
/// raw (pre-conv) qkv rows one position at a time through `conv_w` instead:
/// this function takes the already-convolved rows to keep the recurrence
/// loop here. Output RMSNorm (gated, silu(z)) then out_proj are the
/// caller's, on `out` [T, gate_dim] pre-projection.
#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f,fma"))) inline void GdnHeadStep128Avx512(
    const float* __restrict q_h, const float* __restrict k_h,
    const float* __restrict v_h, float decay, float beta, float q_scale,
    float inv_k, float* __restrict s_mat, float* __restrict o_h) {
  const __m512 v_decay = _mm512_set1_ps(decay);
  const __m512 v_invk = _mm512_set1_ps(inv_k);
  const __m512 v_qsc = _mm512_set1_ps(q_scale);
  __m512 kh[8], qh[8];
  for (int i = 0; i < 8; ++i) {
    kh[i] = _mm512_mul_ps(_mm512_loadu_ps(k_h + i * 16), v_invk);
    qh[i] = _mm512_mul_ps(_mm512_loadu_ps(q_h + i * 16), v_qsc);
  }
  for (int j = 0; j < 128; ++j) {
    float* __restrict sr = s_mat + j * 128;
    __m512 sv[8];
    __m512 acc_u = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) {
      sv[i] = _mm512_mul_ps(_mm512_loadu_ps(sr + i * 16), v_decay);
      acc_u = _mm512_fmadd_ps(sv[i], kh[i], acc_u);
    }
    const float u = _mm512_reduce_add_ps(acc_u);
    const float d = (v_h[j] - u) * beta;
    const __m512 vd = _mm512_set1_ps(d);
    __m512 acc_o = _mm512_setzero_ps();
    for (int i = 0; i < 8; ++i) {
      sv[i] = _mm512_fmadd_ps(vd, kh[i], sv[i]);
      _mm512_storeu_ps(sr + i * 16, sv[i]);
      acc_o = _mm512_fmadd_ps(sv[i], qh[i], acc_o);
    }
    o_h[j] = _mm512_reduce_add_ps(acc_o);
  }
}

// Register-resident multi-step GDN recurrence for Prefill (T > 1):
// Each 2 rows of s_mat (16 ZMM registers) stay in CPU registers across all T tokens!
__attribute__((target("avx512f,fma"))) inline void GdnHeadPrefill128Avx512(
    std::size_t T, const float* __restrict k_hat_all,
    const float* __restrict q_hat_all, const float* __restrict v_all,
    const float* __restrict decays, const float* __restrict betas,
    float* __restrict s_mat, float* __restrict out_h, std::size_t v_dim) {
  for (int j = 0; j < 128; j += 2) {
    float* __restrict sr0 = s_mat + j * 128;
    float* __restrict sr1 = s_mat + (j + 1) * 128;
    __m512 s0[8], s1[8];
    for (int i = 0; i < 8; ++i) {
      s0[i] = _mm512_loadu_ps(sr0 + i * 16);
      s1[i] = _mm512_loadu_ps(sr1 + i * 16);
    }
    for (std::size_t t = 0; t < T; ++t) {
      const float* __restrict kh = k_hat_all + t * 128;
      const float* __restrict qh = q_hat_all + t * 128;
      const __m512 vdec = _mm512_set1_ps(decays[t]);
      const float beta = betas[t];
      __m512 u0 = _mm512_setzero_ps(), u1 = _mm512_setzero_ps();
      for (int i = 0; i < 8; ++i) {
        const __m512 kv = _mm512_loadu_ps(kh + i * 16);
        s0[i] = _mm512_mul_ps(s0[i], vdec);
        s1[i] = _mm512_mul_ps(s1[i], vdec);
        u0 = _mm512_fmadd_ps(s0[i], kv, u0);
        u1 = _mm512_fmadd_ps(s1[i], kv, u1);
      }
      const float* __restrict vt = v_all + t * v_dim;
      const __m512 d0 = _mm512_set1_ps((vt[j] - _mm512_reduce_add_ps(u0)) * beta);
      const __m512 d1 = _mm512_set1_ps((vt[j + 1] - _mm512_reduce_add_ps(u1)) * beta);
      __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps();
      for (int i = 0; i < 8; ++i) {
        const __m512 kv = _mm512_loadu_ps(kh + i * 16);
        const __m512 qv = _mm512_loadu_ps(qh + i * 16);
        s0[i] = _mm512_fmadd_ps(d0, kv, s0[i]);
        s1[i] = _mm512_fmadd_ps(d1, kv, s1[i]);
        o0 = _mm512_fmadd_ps(s0[i], qv, o0);
        o1 = _mm512_fmadd_ps(s1[i], qv, o1);
      }
      float* __restrict ot = out_h + t * v_dim;
      ot[j] = _mm512_reduce_add_ps(o0);
      ot[j + 1] = _mm512_reduce_add_ps(o1);
    }
    for (int i = 0; i < 8; ++i) {
      _mm512_storeu_ps(sr0 + i * 16, s0[i]);
      _mm512_storeu_ps(sr1 + i * 16, s1[i]);
    }
  }
}
#endif

#if defined(__x86_64__) || defined(_M_X64)
// 128x128 Chunkwise Parallel GDN (C = 64) in L1/L2-resident AVX-512.
// Mathematically identical to GdnHeadPrefill128Avx512, with zero-reduce S^T
// matmuls and O(L) exp() calls.
__attribute__((target("avx512f,fma"))) inline void GdnHeadChunk64Avx512(
    std::size_t T, const float* __restrict k_hat_all,
    const float* __restrict q_hat_all, const float* __restrict v_all,
    const float* __restrict decays, const float* __restrict betas,
    float* __restrict s_mat, float* __restrict out_h, std::size_t v_dim) {
  constexpr std::size_t C = 64;
  alignas(64) float k_sc[C * 128], q_sc[C * 128], k_end[C * 128];
  alignas(64) float u_init[C * 128], d_mat[C * 128], o_mat[C * 128];
  alignas(64) float s_t[128 * 128];
  alignas(64) float kk[C * C], qk[C * C], exp_g[C], inv_exp_g[C];

  for (std::size_t t0 = 0; t0 < T; t0 += C) {
    const std::size_t L = std::min(C, T - t0);
    double g_prod = 1.0;
    for (std::size_t t = 0; t < L; ++t) {
      g_prod *= static_cast<double>(decays[t0 + t]);
      const float eg = static_cast<float>(g_prod);
      const float ieg = (eg > 1.0e-30F) ? (1.0F / eg) : 1.0e30F;
      exp_g[t] = eg;
      inv_exp_g[t] = ieg;
      const __m512 vg = _mm512_set1_ps(eg);
      const float* kh = k_hat_all + (t0 + t) * 128;
      const float* qh = q_hat_all + (t0 + t) * 128;
      for (int i = 0; i < 8; ++i) {
        _mm512_store_ps(k_sc + t * 128 + i * 16, _mm512_mul_ps(_mm512_loadu_ps(kh + i * 16), vg));
        _mm512_store_ps(q_sc + t * 128 + i * 16, _mm512_mul_ps(_mm512_loadu_ps(qh + i * 16), vg));
      }
    }
    const float g_end = exp_g[L - 1];
    for (std::size_t t = 0; t < L; ++t) {
      const __m512 vge = _mm512_set1_ps(g_end * inv_exp_g[t]);
      const float* kh = k_hat_all + (t0 + t) * 128;
      for (int i = 0; i < 8; ++i) {
        _mm512_store_ps(k_end + t * 128 + i * 16, _mm512_mul_ps(_mm512_loadu_ps(kh + i * 16), vge));
      }
    }

    // Transpose S[128, 128] -> s_t[128, 128] so S^T columns are contiguous
    for (int j = 0; j < 128; ++j) {
      const float* sr = s_mat + j * 128;
      for (int i = 0; i < 128; ++i) s_t[i * 128 + j] = sr[i];
    }

    // 1. U_init[L, 128] = K_sc @ S^T and O_init[L, 128] = Q_sc @ S^T (2 rows of t at once, zero reduces!)
    for (std::size_t t = 0; t + 1 < L; t += 2) {
      __m512 uk0[8], uk1[8], uq0[8], uq1[8];
      for (int b = 0; b < 8; ++b) {
        uk0[b] = _mm512_setzero_ps(); uk1[b] = _mm512_setzero_ps();
        uq0[b] = _mm512_setzero_ps(); uq1[b] = _mm512_setzero_ps();
      }
      const float* k0p = k_sc + t * 128;
      const float* k1p = k_sc + (t + 1) * 128;
      const float* q0p = q_sc + t * 128;
      const float* q1p = q_sc + (t + 1) * 128;
      for (int i = 0; i < 128; ++i) {
        const __m512 vk0 = _mm512_set1_ps(k0p[i]);
        const __m512 vk1 = _mm512_set1_ps(k1p[i]);
        const __m512 vq0 = _mm512_set1_ps(q0p[i]);
        const __m512 vq1 = _mm512_set1_ps(q1p[i]);
        const float* st_r = s_t + i * 128;
        for (int b = 0; b < 8; ++b) {
          const __m512 sv = _mm512_load_ps(st_r + b * 16);
          uk0[b] = _mm512_fmadd_ps(vk0, sv, uk0[b]);
          uk1[b] = _mm512_fmadd_ps(vk1, sv, uk1[b]);
          uq0[b] = _mm512_fmadd_ps(vq0, sv, uq0[b]);
          uq1[b] = _mm512_fmadd_ps(vq1, sv, uq1[b]);
        }
      }
      for (int b = 0; b < 8; ++b) {
        _mm512_store_ps(u_init + t * 128 + b * 16, uk0[b]);
        _mm512_store_ps(u_init + (t + 1) * 128 + b * 16, uk1[b]);
        _mm512_store_ps(o_mat + t * 128 + b * 16, uq0[b]);
        _mm512_store_ps(o_mat + (t + 1) * 128 + b * 16, uq1[b]);
      }
    }
    if (L & 1u) {
      const std::size_t t = L - 1;
      __m512 uk[8], uq[8];
      for (int b = 0; b < 8; ++b) { uk[b] = _mm512_setzero_ps(); uq[b] = _mm512_setzero_ps(); }
      const float* kp = k_sc + t * 128;
      const float* qp = q_sc + t * 128;
      for (int i = 0; i < 128; ++i) {
        const __m512 vk = _mm512_set1_ps(kp[i]);
        const __m512 vq = _mm512_set1_ps(qp[i]);
        const float* st_r = s_t + i * 128;
        for (int b = 0; b < 8; ++b) {
          const __m512 sv = _mm512_load_ps(st_r + b * 16);
          uk[b] = _mm512_fmadd_ps(vk, sv, uk[b]);
          uq[b] = _mm512_fmadd_ps(vq, sv, uq[b]);
        }
      }
      for (int b = 0; b < 8; ++b) {
        _mm512_store_ps(u_init + t * 128 + b * 16, uk[b]);
        _mm512_store_ps(o_mat + t * 128 + b * 16, uq[b]);
      }
    }

    // 2. Lower-triangular K_K and Q_K using O(1) exp_g[t] * inv_exp_g[i]
    for (std::size_t t = 0; t < L; ++t) {
      const float* kt = k_hat_all + (t0 + t) * 128;
      const float* qt = q_hat_all + (t0 + t) * 128;
      const float eg_t = exp_g[t];
      for (std::size_t i = 0; i <= t; ++i) {
        const float* ki = k_hat_all + (t0 + i) * 128;
        __m512 ak = _mm512_setzero_ps(), aq = _mm512_setzero_ps();
        for (int b = 0; b < 8; ++b) {
          const __m512 kiv = _mm512_loadu_ps(ki + b * 16);
          ak = _mm512_fmadd_ps(_mm512_loadu_ps(kt + b * 16), kiv, ak);
          aq = _mm512_fmadd_ps(_mm512_loadu_ps(qt + b * 16), kiv, aq);
        }
        const float dec = eg_t * inv_exp_g[i];
        kk[t * C + i] = _mm512_reduce_add_ps(ak) * dec;
        qk[t * C + i] = _mm512_reduce_add_ps(aq) * dec;
      }
    }

    // 3. Sequential D[t, :] kept in 8 ZMM registers
    for (std::size_t t = 0; t < L; ++t) {
      const float* vt = v_all + (t0 + t) * v_dim;
      const float* ut = u_init + t * 128;
      __m512 acc[8];
      for (int b = 0; b < 8; ++b) {
        acc[b] = _mm512_sub_ps(_mm512_loadu_ps(vt + b * 16), _mm512_load_ps(ut + b * 16));
      }
      for (std::size_t i = 0; i < t; ++i) {
        const __m512 a = _mm512_set1_ps(kk[t * C + i]);
        const float* di = d_mat + i * 128;
        for (int b = 0; b < 8; ++b) {
          acc[b] = _mm512_fnmadd_ps(a, _mm512_load_ps(di + b * 16), acc[b]);
        }
      }
      const __m512 vbeta = _mm512_set1_ps(betas[t0 + t]);
      float* dt = d_mat + t * 128;
      for (int b = 0; b < 8; ++b) {
        _mm512_store_ps(dt + b * 16, _mm512_mul_ps(acc[b], vbeta));
      }
    }

    // 4. O[t, :] += sum_{i<=t} qk[t, i] * D[i, :]
    for (std::size_t t = 0; t < L; ++t) {
      float* ot = o_mat + t * 128;
      __m512 acc[8];
      for (int b = 0; b < 8; ++b) acc[b] = _mm512_load_ps(ot + b * 16);
      for (std::size_t i = 0; i <= t; ++i) {
        const __m512 a = _mm512_set1_ps(qk[t * C + i]);
        const float* di = d_mat + i * 128;
        for (int b = 0; b < 8; ++b) {
          acc[b] = _mm512_fmadd_ps(a, _mm512_load_ps(di + b * 16), acc[b]);
        }
      }
      float* out_dst = out_h + (t0 + t) * v_dim;
      for (int b = 0; b < 8; ++b) _mm512_storeu_ps(out_dst + b * 16, acc[b]);
    }

    // 5. Update S = g_end * S + D^T @ K_end
    const __m512 vgend = _mm512_set1_ps(g_end);
    for (std::size_t j = 0; j < 128; ++j) {
      float* sr = s_mat + j * 128;
      __m512 sv[8];
      for (int b = 0; b < 8; ++b) sv[b] = _mm512_mul_ps(_mm512_loadu_ps(sr + b * 16), vgend);
      for (std::size_t i = 0; i < L; ++i) {
        const __m512 vd = _mm512_set1_ps(d_mat[i * 128 + j]);
        const float* ki = k_end + i * 128;
        for (int b = 0; b < 8; ++b) sv[b] = _mm512_fmadd_ps(vd, _mm512_load_ps(ki + b * 16), sv[b]);
      }
      for (int b = 0; b < 8; ++b) _mm512_storeu_ps(sr + b * 16, sv[b]);
    }
  }
}
#endif

template <class Fn>
inline void RunGdnHeadLoop(std::size_t n_heads, Fn&& fn, bool parallel = true) {
#ifdef _OPENMP
  if (parallel && n_heads >= 4) {
    #pragma omp parallel for schedule(static)
    for (std::ptrdiff_t h = 0; h < static_cast<std::ptrdiff_t>(n_heads); ++h) {
      fn(static_cast<std::size_t>(h));
    }
    return;
  }
#endif
  (void)parallel;
  for (std::size_t h = 0; h < n_heads; ++h) fn(h);
}

inline void GdnRecurrent(const float* qkv_conv, const std::size_t T,
                         const float* a_proj, const float* beta_proj,
                         const float* a_log, const float* dt_bias, float* state,
                         const std::size_t num_k_heads,
                         const std::size_t num_v_heads,
                         const std::size_t key_dim, const std::size_t val_dim,
                         float* out) {
  const std::size_t q_dim = num_k_heads * key_dim;
  const std::size_t v_dim = num_v_heads * val_dim;
  const std::size_t stride = 2 * q_dim + v_dim;
  RunGdnHeadLoop(num_v_heads, [&](std::size_t h) {
    const std::size_t kh_idx = h * num_k_heads / num_v_heads;
    float* s_mat = state + h * val_dim * key_dim;
    const float a_exp = std::exp(a_log[h]);
    const float dt_b = dt_bias[h];

#if defined(__x86_64__) || defined(_M_X64)
    if (false && T > 1 && key_dim == 128 && val_dim == 128) {
      std::vector<float> k_hat(T * 128), q_hat(T * 128), decays(T), betas(T);
      const float inv_sqrt_d = 1.0F / std::sqrt(128.0F);
      for (std::size_t t = 0; t < T; ++t) {
        const float* row = qkv_conv + t * stride;
        const float* q_h = row + kh_idx * 128;
        const float* k_h = row + q_dim + kh_idx * 128;
        const float biased = a_proj[t * num_v_heads + h] + dt_b;
        const float softplus = biased > 20.0F ? biased : std::log1p(std::exp(biased));
        decays[t] = std::exp(-a_exp * softplus);
        betas[t] = 1.0F / (1.0F + std::exp(-beta_proj[t * num_v_heads + h]));
        double q_ss = 0.0, k_ss = 0.0;
        for (int i = 0; i < 128; ++i) {
          q_ss += (double)q_h[i] * (double)q_h[i];
          k_ss += (double)k_h[i] * (double)k_h[i];
        }
        const float qs = inv_sqrt_d / (float)std::sqrt(q_ss + 1e-6);
        const float ik = 1.0F / (float)std::sqrt(k_ss + 1e-6);
        float* kh_dst = k_hat.data() + t * 128;
        float* qh_dst = q_hat.data() + t * 128;
        for (int i = 0; i < 128; ++i) {
          kh_dst[i] = k_h[i] * ik;
          qh_dst[i] = q_h[i] * qs;
        }
      }
      if (T >= 16) {
        GdnHeadChunk64Avx512(T, k_hat.data(), q_hat.data(),
                             qkv_conv + 2 * q_dim + h * 128,
                             decays.data(), betas.data(), s_mat,
                             out + h * 128, v_dim);
      } else {
        GdnHeadPrefill128Avx512(T, k_hat.data(), q_hat.data(),
                                qkv_conv + 2 * q_dim + h * 128,
                                decays.data(), betas.data(), s_mat,
                                out + h * 128, v_dim);
      }
      return;
    }
#endif

    for (std::size_t t = 0; t < T; ++t) {
      const float* row = qkv_conv + t * stride;
      const float* q_h = row + kh_idx * key_dim;
      const float* k_h = row + q_dim + kh_idx * key_dim;
      const float* v_h = row + 2 * q_dim + h * val_dim;
      const float biased = a_proj[t * num_v_heads + h] + dt_b;
      const float softplus =
          biased > 20.0F ? biased : std::log1p(std::exp(biased));
      const float decay = std::exp(-a_exp * softplus);
      const float beta =
          1.0F / (1.0F + std::exp(-beta_proj[t * num_v_heads + h]));
      double q_ss = 0.0, k_ss = 0.0;
      for (std::size_t i = 0; i < key_dim; ++i) {
        q_ss += (double)q_h[i] * (double)q_h[i];
        k_ss += (double)k_h[i] * (double)k_h[i];
      }
      const float q_scale =
          (1.0F / std::sqrt((float)key_dim)) / (float)std::sqrt(q_ss + 1e-6);
      const float inv_k = 1.0F / (float)std::sqrt(k_ss + 1e-6);
      float* o_h = out + t * v_dim + h * val_dim;
#if defined(__x86_64__) || defined(_M_X64)
      if (key_dim == 128 && val_dim == 128) {
        GdnHeadStep128Avx512(q_h, k_h, v_h, decay, beta, q_scale, inv_k, s_mat, o_h);
        continue;
      }
#endif
      for (std::size_t i = 0; i < val_dim * key_dim; ++i) s_mat[i] *= decay;
      for (std::size_t j = 0; j < val_dim; ++j) {
        const float* s_row = s_mat + j * key_dim;
        float u = 0.0F;
        for (std::size_t i = 0; i < key_dim; ++i) u += s_row[i] * (k_h[i] * inv_k);
        const float d = (v_h[j] - u) * beta;
        for (std::size_t i = 0; i < key_dim; ++i) s_mat[j * key_dim + i] += d * (k_h[i] * inv_k);
      }
      for (std::size_t j = 0; j < val_dim; ++j) {
        const float* s_row = s_mat + j * key_dim;
        float o = 0.0F;
        for (std::size_t i = 0; i < key_dim; ++i) o += s_row[i] * (q_h[i] * q_scale);
        o_h[j] = o;
      }
    }
  }, T > 1);
}
// Per-head QK-norm then RoPE at absolute position `pos`, in place over
// [n_vec, head_dim]. Mirrors the parity shell's per-position math.
inline void QkNormRope(float* t, const float* norm_w, std::size_t n_vec,
                       std::size_t head_dim, std::size_t pos, float rope_theta,
                       float rms_eps, std::size_t rot_dim = 0,
                       bool lfm3_zero_tail = false) {
  const std::size_t rdim = rot_dim ? rot_dim : head_dim;
  const std::size_t half = rdim / 2u;
  const double denom = static_cast<double>(lfm3_zero_tail ? head_dim : rdim);
  for (std::size_t h = 0; h < n_vec; ++h) {
    float* v = t + h * head_dim;
    if (norm_w != nullptr) {
      double ss = 0.0;
      for (std::size_t i = 0; i < head_dim; ++i) {
        ss += static_cast<double>(v[i]) * static_cast<double>(v[i]);
      }
      const float inv = static_cast<float>(
          1.0 / std::sqrt(ss / static_cast<double>(head_dim) + rms_eps));
      for (std::size_t i = 0; i < head_dim; ++i)
        v[i] = v[i] * inv * norm_w[i];
    }
    for (std::size_t i = 0; i < half; ++i) {
      const double freq = std::pow(static_cast<double>(rope_theta),
                                   -2.0 * static_cast<double>(i) / denom);
      const double ang = static_cast<double>(pos) * freq;
      const float cs = static_cast<float>(std::cos(ang));
      const float sn = static_cast<float>(std::sin(ang));
      const float x0 = v[i];
      const float x1 = v[half + i];
      v[i] = x0 * cs - x1 * sn;
      v[half + i] = x1 * cs + x0 * sn;
    }
  }
}

// Single query row q[hd] over K/V [kv_len, hd] (already sliced to one kv
// head). Softmax scale 1/sqrt(hd), matching the parity shell.
inline void AttnOneQuery(const float* q, const float* K, const float* V,
                         std::size_t kv_len, std::size_t head_dim, float* ctx) {
  const float scale = 1.0F / std::sqrt(static_cast<float>(head_dim));
  std::vector<float> scores(kv_len);
  float max_s = -1.0e30F;
  for (std::size_t k = 0; k < kv_len; ++k) {
    const float* kvec = K + k * head_dim;
    double dot = 0.0;
    for (std::size_t i = 0; i < head_dim; ++i) {
      dot += static_cast<double>(q[i]) * static_cast<double>(kvec[i]);
    }
    const float s = static_cast<float>(dot) * scale;
    scores[k] = s;
    if (s > max_s)
      max_s = s;
  }
  double sum = 0.0;
  for (std::size_t k = 0; k < kv_len; ++k) {
    const float e = std::exp(scores[k] - max_s);
    scores[k] = e;
    sum += static_cast<double>(e);
  }
  const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0F;
  for (std::size_t i = 0; i < head_dim; ++i)
    ctx[i] = 0.0F;
  for (std::size_t k = 0; k < kv_len; ++k) {
    const float p = scores[k] * inv;
    const float* vvec = V + k * head_dim;
    for (std::size_t i = 0; i < head_dim; ++i)
      ctx[i] += p * vvec[i];
  }
}

// ---- Stage 59: host AVX-512 attention / RoPE table / SiLU for the thinker
// (MBUFO_THINKER_HOST_SCALAR=1 keeps the old loops)
/// cos/sin table per absolute position, computed once with the same double math
/// as QkNormRope.
struct RopeTab {
  std::size_t hd = 0, n = 0;
  float theta = 0;
  std::vector<float> cs, sn;
  std::size_t rot_dim = 0;  // 0 = full head_dim
  bool lfm3_zero_tail_mode_ = false;
  void Ensure(std::size_t hd_, float th, std::size_t upto,
              std::size_t rot_dim_ = 0) {
    EnsureMode(hd_, th, upto, rot_dim_, false);
  }
  /// LFM3 zero-tail partial RoPE: inv_freq[i] uses the full head_dim as the
  /// progression denominator even when only a prefix is rotated.
  void EnsureLfm3(std::size_t hd_, float th, std::size_t upto,
                  std::size_t rot_dim_) {
    EnsureMode(hd_, th, upto, rot_dim_, true);
  }
  void EnsureMode(std::size_t hd_, float th, std::size_t upto,
                  std::size_t rot_dim_, bool lfm3_zero_tail) {
    if (hd != hd_ || theta != th || rot_dim != rot_dim_ ||
        lfm3_zero_tail_mode_ != lfm3_zero_tail) {
      hd = hd_;
      theta = th;
      rot_dim = rot_dim_;
      lfm3_zero_tail_mode_ = lfm3_zero_tail;
      n = 0;
      cs.clear();
      sn.clear();
    }
    if (upto <= n)
      return;
    const std::size_t half = (rot_dim ? rot_dim : hd) / 2u;
    cs.resize(upto * half);
    sn.resize(upto * half);
    const double denom =
        static_cast<double>(lfm3_zero_tail ? hd : (rot_dim ? rot_dim : hd));
    for (std::size_t pos = n; pos < upto; ++pos)
      for (std::size_t i = 0; i < half; ++i) {
        const double freq = std::pow(static_cast<double>(theta),
                                     -2.0 * static_cast<double>(i) / denom);
        const double ang = static_cast<double>(pos) * freq;
        cs[pos * half + i] = static_cast<float>(std::cos(ang));
        sn[pos * half + i] = static_cast<float>(std::sin(ang));
      }
    n = upto;
  }
};

inline void QkNormRopeTab(float* t, const float* norm_w, std::size_t n_vec,
                          std::size_t head_dim, const float* cs,
                          const float* sn, float rms_eps,
                          std::size_t rot_half = 0) {
  const std::size_t half = rot_half ? rot_half : head_dim / 2u;
  for (std::size_t h = 0; h < n_vec; ++h) {
    float* v = t + h * head_dim;
    if (norm_w != nullptr) {  // null = Qwen2: rotary only
      double ss = 0.0;
      for (std::size_t i = 0; i < head_dim; ++i)
        ss += static_cast<double>(v[i]) * static_cast<double>(v[i]);
      const float inv = static_cast<float>(
          1.0 / std::sqrt(ss / static_cast<double>(head_dim) + rms_eps));
      for (std::size_t i = 0; i < head_dim; ++i)
        v[i] = v[i] * inv * norm_w[i];
    }
    for (std::size_t i = 0; i < half; ++i) {
      const float x0 = v[i], x1 = v[half + i];
      v[i] = x0 * cs[i] - x1 * sn[i];
      v[half + i] = x1 * cs[i] + x0 * sn[i];
    }
  }
}

/// Causal prefill attention for 4 query rows of one head: keys [0, hi[i]) per
/// row (hi_all = max), optional keep mask (0 = padding key), scores scaled by
/// `scale`, softmax in P (4 x pstride scratch), ctx rows of stride ctx_stride.
__attribute__((target("avx512f"))) inline void CausalBlock4(
    const float* const qp[4], const std::size_t hi[4], std::size_t hi_all,
    std::size_t nq, const std::uint8_t* keep, const float* K, const float* V,
    std::size_t kd, std::size_t d, float scale, float* P, std::size_t pstride,
    float* ctx, std::size_t ctx_stride) {
  for (std::size_t tk = 0; tk < hi_all; tk += 4) {
    const float* kp[4];
    for (std::size_t j = 0; j < 4; ++j)
      kp[j] = K + std::min(tk + j, hi_all - 1) * kd;
    __m512 acc[4][4];
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        acc[i][j] = _mm512_setzero_ps();
    for (std::size_t c = 0; c < d; c += 16) {
      __m512 qv[4], kv[4];
      for (int i = 0; i < 4; ++i)
        qv[i] = _mm512_loadu_ps(qp[i] + c);
      for (int j = 0; j < 4; ++j)
        kv[j] = _mm512_loadu_ps(kp[j] + c);
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
          acc[i][j] = _mm512_fmadd_ps(qv[i], kv[j], acc[i][j]);
    }
    for (std::size_t i = 0; i < 4; ++i)
      for (std::size_t j = 0; j < 4 && tk + j < hi_all; ++j)
        P[i * pstride + tk + j] = _mm512_reduce_add_ps(acc[i][j]) * scale;
  }
  for (std::size_t i = 0; i < 4; ++i) {
    float* row = P + i * pstride;
    const std::size_t n = hi[i];
    if (keep != nullptr)
      for (std::size_t k = 0; k < n; ++k)
        if (keep[k] == 0)
          row[k] = -1.0e30F;
    const float sum = n > 0 ? SoftmaxExpRow(row, n) : 0.0F;
    const float inv = sum > 0.0F ? 1.0F / sum : 0.0F;
    for (std::size_t k = 0; k < n; ++k)
      row[k] = (keep != nullptr && keep[k] == 0) ? 0.0F : row[k] * inv;
    for (std::size_t k = n; k < hi_all; ++k)
      row[k] = 0.0F;
  }
  for (std::size_t c = 0; c < d; c += 64) {
    __m512 acc[4][4];
    for (int i = 0; i < 4; ++i)
      for (int j = 0; j < 4; ++j)
        acc[i][j] = _mm512_setzero_ps();
    for (std::size_t tk = 0; tk < hi_all; ++tk) {
      const float* vr = V + tk * kd + c;
      __m512 vv[4];
      for (int j = 0; j < 4; ++j)
        vv[j] = _mm512_loadu_ps(vr + 16 * j);
      for (int i = 0; i < 4; ++i) {
        const __m512 p = _mm512_set1_ps(P[i * pstride + tk]);
        for (int j = 0; j < 4; ++j)
          acc[i][j] = _mm512_fmadd_ps(p, vv[j], acc[i][j]);
      }
    }
    for (std::size_t i = 0; i < nq; ++i)
      for (int j = 0; j < 4; ++j)
        _mm512_storeu_ps(ctx + i * ctx_stride + c + 16 * j, acc[i][j]);
  }
}

/// One decode query (head_dim d, multiple of 64) over the KV cache [filled
/// rows, stride kd] plus the not-yet-committed key/value (kx, vx); reads the
/// cache in place. sc: scratch of filled + 1 floats.
__attribute__((target("avx512f"))) inline void DecodeHead(
    const float* q, const float* Kc, const float* Vc, std::size_t filled,
    std::size_t kd, const float* kx, const float* vx, std::size_t d,
    float scale, float* sc, float* ctx) {
  const std::size_t total = filled + 1;
  auto key = [&](std::size_t k) { return k < filled ? Kc + k * kd : kx; };
  for (std::size_t k = 0; k < total; k += 4) {
    const float* kp[4];
    for (std::size_t j = 0; j < 4; ++j)
      kp[j] = key(std::min(k + j, total - 1));
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    for (std::size_t c = 0; c < d; c += 16) {
      const __m512 qv = _mm512_loadu_ps(q + c);
      a0 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(kp[0] + c), a0);
      a1 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(kp[1] + c), a1);
      a2 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(kp[2] + c), a2);
      a3 = _mm512_fmadd_ps(qv, _mm512_loadu_ps(kp[3] + c), a3);
    }
    const float r[4] = {_mm512_reduce_add_ps(a0), _mm512_reduce_add_ps(a1),
                        _mm512_reduce_add_ps(a2), _mm512_reduce_add_ps(a3)};
    for (std::size_t j = 0; j < 4 && k + j < total; ++j)
      sc[k + j] = r[j] * scale;
  }
  const float inv = 1.0F / SoftmaxExpRow(sc, total);
  for (std::size_t c = 0; c < d; c += 64) {
    __m512 acc[4];
    for (int j = 0; j < 4; ++j)
      acc[j] = _mm512_setzero_ps();
    for (std::size_t k = 0; k < total; ++k) {
      const float* vr = (k < filled ? Vc + k * kd : vx) + c;
      const __m512 p = _mm512_set1_ps(sc[k]);
      for (int j = 0; j < 4; ++j)
        acc[j] = _mm512_fmadd_ps(p, _mm512_loadu_ps(vr + 16 * j), acc[j]);
    }
    const __m512 vi = _mm512_set1_ps(inv);
    for (int j = 0; j < 4; ++j)
      _mm512_storeu_ps(ctx + c + 16 * j, _mm512_mul_ps(acc[j], vi));
  }
}

__attribute__((target("avx512f"))) inline void SiluMulAvx512(float* gate,
                                                             const float* up,
                                                             std::size_t n) {
  std::size_t i = 0;
  const __m512 one = _mm512_set1_ps(1.0F);
  for (; i + 16 <= n; i += 16) {
    const __m512 g = _mm512_loadu_ps(gate + i);
    const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), g));
    _mm512_storeu_ps(gate + i,
                     _mm512_mul_ps(_mm512_div_ps(g, _mm512_add_ps(one, e)),
                                   _mm512_loadu_ps(up + i)));
  }
  for (; i < n; ++i)
    gate[i] = SiluLocal(gate[i]) * up[i];
}

}  // namespace qwen3_detail
}  // namespace mbufo::core::npu
#include "src/core/compute/npu/npu_gdn_decode_layer.hpp"
namespace mbufo::core::npu {

class Qwen3NpuDecoder {
public:
  Qwen3NpuDecoder() = default;

  [[nodiscard]] bool Open(const std::string& model_dir,
                          NpuQuantGemmEngine* engine, NpuQuantMode mode,
                          const Qwen3NpuDecoderConfig& config,
                          std::string* error = nullptr) {
    if (engine == nullptr || !engine->ready()) {
      if (error != nullptr)
        *error = "NPU engine not ready";
      return false;
    }
    if (!NpuShardReader::OpenDir(model_dir, &reader_, error))
      return false;
    engine_ = engine;
    host_ = CpuPackRequested();
    // Heterogeneous CPU-first placement for Q4NX: every cached matrix keeps
    // BOTH an exact fp32 host copy (for M=1 decode GEMV) and its NPU blocks
    // (for M>1 prefill). Q4NX has no M<=16 GEMV kernel (only Q8 ships
    // q8_gemv / gemv4_kv), so decode at M=1 on the 64-row stock kernel is
    // dispatch-bound (~2.4 tok/s measured); the host skinny GEMV wins there.
    // Gemm() routes M<=16 to the host copy when one exists (see
    // NpuQuantGemmEngine::Gemm). MBUFO_NPU_CPU_BASELINE=1 still forces
    // host-only packs (blocks dropped); MBUFO_NPU_Q4_DECODE_CPU=1 disables
    // the extra host copy and restores pure-NPU decode.
    hybrid_cpu_decode_ =
        (mode == NpuQuantMode::kQ4Q4nx) &&
        (std::getenv("MBUFO_NPU_Q4_DECODE_CPU") == nullptr) &&
        (std::getenv("MBUFO_NPU_DECODE_CPU_OFF") == nullptr);
    mode_ = mode;
    cfg_ = config;
    kv_ = kv::GqaKvCache(kv::GqaKvConfig{cfg_.layers, cfg_.n_kv_heads,
                                         cfg_.head_dim, cfg_.max_seq});
    if (!reader_.ReadF32(cfg_.norm_key, cfg_.hidden, &final_norm_w_, error)) {
      return false;
    }
    if (cfg_.rms_zero_centered) {
      for (float& v : final_norm_w_)
        v += 1.0F;
    }
    pos_ = 0;
    if (!PreloadSmallLayerWeights(error)) {
      return false;
    }
    if (!InitDecodeLayers(error)) {
      return false;
    }
    if (!InitPrefillLayers(error)) {
      return false;
    }
    return true;
  }

  [[nodiscard]] std::size_t FusedLayerCount() const noexcept {
    std::size_t n = 0;
    for (const auto& op : decode_layers_) {
      if (op && op->kind() != DecodeLayerKind::kFallback) ++n;
    }
    return n;
  }

  [[nodiscard]] std::string DecodePlacementSummary() const {
    const std::size_t fused = FusedLayerCount();
    return "fused=" + std::to_string(fused) + "/" +
           std::to_string(decode_layers_.size());
  }

  /// Prefill `T` hidden rows [T, hidden]; fills KV cache, sets pos=T,
  /// returns final-layer hidden of the last row.
  [[nodiscard]] bool Prefill(std::span<const float> hidden_rows, std::size_t T,
                             std::vector<float>* last_hidden,
                             double* npu_ms = nullptr,
                             std::string* error = nullptr) {
    if (T == 0 || hidden_rows.size() < T * cfg_.hidden) {
      if (error != nullptr)
        *error = "bad prefill input";
      return false;
    }
    if (T > cfg_.max_seq) {
      if (error != nullptr)
        *error = "prefill exceeds max_seq";
      return false;
    }
    std::vector<float> h(hidden_rows.begin(),
                         hidden_rows.begin() + T * cfg_.hidden);
    kv_.Clear();  // a prefill restarts the sequence at position 0
    std::fill(gdn_state_.begin(), gdn_state_.end(), 0.0F);
    std::fill(gdn_conv_.begin(), gdn_conv_.end(), 0.0F);
    std::fill(lfm_conv_state_.begin(), lfm_conv_state_.end(), 0.0F);
    if (!RunLayers(&h, T, 0, true, npu_ms, error))
      return false;
    for (auto& op : decode_layers_) {
      if (op && op->kind() != DecodeLayerKind::kFallback) {
        if (!op->SyncKvFromHost(kv_, kv_.filled(), error)) return false;
      }
    }
    pos_ = T;
    last_hidden->assign(h.end() - cfg_.hidden, h.end());
    return true;
  }

  /// Prefill variant returning the full final-layer sequence [T, hidden]
  /// (text-encoder serving needs every row, not just the last).
  [[nodiscard]] bool PrefillFull(std::span<const float> hidden_rows,
                                 std::size_t T, std::vector<float>* all_hidden,
                                 double* npu_ms = nullptr,
                                 std::string* error = nullptr) {
    if (T == 0 || hidden_rows.size() < T * cfg_.hidden) {
      if (error != nullptr)
        *error = "bad prefill input";
      return false;
    }
    if (T > cfg_.max_seq) {
      if (error != nullptr)
        *error = "prefill exceeds max_seq";
      return false;
    }
    all_hidden->assign(hidden_rows.begin(),
                       hidden_rows.begin() + T * cfg_.hidden);
    kv_.Clear();
    std::fill(gdn_state_.begin(), gdn_state_.end(), 0.0F);
    std::fill(gdn_conv_.begin(), gdn_conv_.end(), 0.0F);
    std::fill(lfm_conv_state_.begin(), lfm_conv_state_.end(), 0.0F);
    if (!RunLayers(all_hidden, T, 0, true, npu_ms, error))
      return false;
    pos_ = T;
    return true;
  }

  /// Prefill variant with intermediate layer snapshots (TE tap capture:
  /// snapshots are raw post-layer hidden rows, no final norm).
  [[nodiscard]] bool PrefillFullTaps(
      std::span<const float> hidden_rows, std::size_t T,
      std::span<const std::size_t> tap_layers,
      std::vector<std::vector<float>>* taps, std::vector<float>* all_last,
      double* npu_ms = nullptr, std::string* error = nullptr,
      const std::vector<std::uint8_t>* key_keep = nullptr) {
    if (T == 0 || hidden_rows.size() < T * cfg_.hidden) {
      if (error != nullptr)
        *error = "bad prefill input";
      return false;
    }
    if (T > cfg_.max_seq) {
      if (error != nullptr)
        *error = "prefill exceeds max_seq";
      return false;
    }
    std::vector<float> h(hidden_rows.begin(),
                         hidden_rows.begin() + T * cfg_.hidden);
    std::vector<std::size_t> layers(tap_layers.begin(), tap_layers.end());
    taps->clear();
    kv_.Clear();
    std::fill(gdn_state_.begin(), gdn_state_.end(), 0.0F);
    std::fill(gdn_conv_.begin(), gdn_conv_.end(), 0.0F);
    std::fill(lfm_conv_state_.begin(), lfm_conv_state_.end(), 0.0F);
    if (!RunLayers(&h, T, 0, true, npu_ms, error, &layers, taps, key_keep))
      return false;
    pos_ = T;
    *all_last = h;
    return true;
  }

  /// Single decode step at absolute position pos().
  [[nodiscard]] bool DecodeStep(std::span<const float> hidden_row,
                                std::vector<float>* next_hidden,
                                double* npu_ms = nullptr,
                                std::string* error = nullptr) {
    if (hidden_row.size() < cfg_.hidden) {
      if (error != nullptr)
        *error = "bad decode input";
      return false;
    }
    if (pos_ >= cfg_.max_seq) {
      if (error != nullptr)
        *error = "decode exceeds max_seq";
      return false;
    }
    std::vector<float> h(hidden_row.begin(), hidden_row.begin() + cfg_.hidden);
    if (!RunLayers(&h, 1, pos_, false, npu_ms, error))
      return false;
    ++pos_;
    *next_hidden = std::move(h);
    return true;
  }

  /// Final-norm of one hidden row.
  void NormLastHidden(std::span<const float> hidden,
                      std::vector<float>* normed) const {
    normed->resize(cfg_.hidden);
    qwen3_detail::RmsNormRow(hidden.data(), final_norm_w_.data(), cfg_.hidden,
                             cfg_.rms_eps, normed->data());
  }

  /// Full logit row over a caller-owned [vocab, hidden] f32 head table.
  [[nodiscard]] bool HeadLogits(std::span<const float> normed_hidden,
                                std::span<const float> head_table,
                                std::size_t vocab, std::vector<float>* logits,
                                double* npu_ms, std::string* error) {
    if (normed_hidden.size() < cfg_.hidden ||
        head_table.size() < vocab * cfg_.hidden) {
      if (error != nullptr)
        *error = "bad head input";
      return false;
    }
    QuantWeightMatrix local;
    const QuantWeightMatrix* qm = &local;
    if (cfg_.cache_weights) {
      const std::string key =
          "head@" +
          std::to_string(reinterpret_cast<std::uintptr_t>(head_table.data())) +
          ":" + std::to_string(vocab);
      auto it = wcache_.find(key);
      if (it == wcache_.end()) {
        auto m = std::make_unique<QuantWeightMatrix>();
        if (!PackNK(head_table.data(), vocab, cfg_.hidden, ModeFor("", true),
                    true, m.get(), error,
                    true /* force1024: decode-friendly 1024-block schedule */))
          return false;
        it = wcache_.emplace(key, std::move(m)).first;
      }
      qm = it->second.get();
    } else if (!PackNK(head_table.data(), vocab, cfg_.hidden, ModeFor("", true),
                       false, &local, error)) {
      return false;
    }
    logits->resize(vocab);
    if (!engine_->Gemm(normed_hidden.data(), 1, *qm, logits->data(), nullptr,
                       npu_ms, error)) {
      return false;
    }
    return true;
  }

  /// Greedy top-1 over a caller-owned head table.
  [[nodiscard]] bool LogitsTop1(std::span<const float> hidden,
                                std::span<const float> head_table,
                                std::size_t vocab, std::uint32_t* top1,
                                double* npu_ms = nullptr,
                                std::string* error = nullptr) {
    if (cfg_.cache_weights && !std::getenv("MBUFO_NPU_NO_LM_HEAD") &&
        hidden.size() >= cfg_.hidden && head_table.size() >= vocab * cfg_.hidden &&
        final_norm_w_.size() >= cfg_.hidden &&
        NpuLmHeadOp::HasCompiledKernel(cfg_.hidden, vocab,
                                       NpuLmHeadOp::DefaultKernelsDir())) {
      const std::string key =
          "lmhead@" +
          std::to_string(reinterpret_cast<std::uintptr_t>(head_table.data())) +
          ":" + std::to_string(vocab);
      auto it = lm_head_cache_.find(key);
      if (it == lm_head_cache_.end()) {
        auto op = std::make_unique<NpuLmHeadOp>();
        std::string lm_err;
        if (op->Prepare(engine_, head_table.data(), vocab, cfg_.hidden,
                        final_norm_w_.data(), &lm_err)) {
          it = lm_head_cache_.emplace(key, std::move(op)).first;
        }
      }
      if (it != lm_head_cache_.end()) {
        return it->second->Top1Raw(hidden.data(), top1, npu_ms, error);
      }
    }
    std::vector<float> normed;
    NormLastHidden(hidden, &normed);
    // No device lm_head kernel for this shape: portable CPU Q8 head
    // (per-row symmetric int8; 1/4 the FP32 traffic). Gated by
    // cfg_.q8_head_fallback (TTS wrappers disable it: measured greedy
    // codec-token flips); MBUFO_NPU_Q8_HEAD=1 force-enables,
    // MBUFO_NPU_FP32_HEAD=1 force-disables (A/B).
    const bool q8_head_ok =
        cfg_.q8_head_fallback &&
        std::getenv("MBUFO_NPU_FP32_HEAD") == nullptr;
    const bool q8_head_forced =
        std::getenv("MBUFO_NPU_Q8_HEAD") != nullptr &&
        std::getenv("MBUFO_NPU_FP32_HEAD") == nullptr;
    if (cfg_.cache_weights && (q8_head_ok || q8_head_forced)) {
      const std::string key =
          "rowq8@" +
          std::to_string(reinterpret_cast<std::uintptr_t>(head_table.data())) +
          ":" + std::to_string(vocab);
      auto it = rowq8_cache_.find(key);
      if (it == rowq8_cache_.end()) {
        RowQ8Head q8;
        if (q8.Build(head_table.data(), vocab, cfg_.hidden)) {
          it = rowq8_cache_.emplace(key, std::move(q8)).first;
        }
      }
      if (it != rowq8_cache_.end()) {
        *top1 = it->second.Argmax(normed.data());
        return true;
      }
    }
    std::vector<float> logits;
    if (!HeadLogits(normed, head_table, vocab, &logits, npu_ms, error)) {
      return false;
    }
    *top1 = static_cast<std::uint32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
    return true;
  }

  /// Raw weight read passthrough (embeds, heads, projections).
  [[nodiscard]] bool ReadF32(const std::string& name, std::size_t count,
                             std::vector<float>* out,
                             std::string* error = nullptr) {
    return reader_.ReadF32(name, count, out, error);
  }

  /// Row-slice read passthrough (embed head blocks, per-row gathers).
  [[nodiscard]] bool ReadRowSliceF32(const std::string& name,
                                     std::size_t start_row,
                                     std::size_t num_rows, std::size_t cols,
                                     std::vector<float>* out,
                                     std::string* error = nullptr) {
    return reader_.ReadRowSliceF32(name, start_row, num_rows, cols, out, error);
  }

  /// Caller-built cos/sin tables [rows, head_dim/2] indexed by cache position
  /// (M-RoPE: each row built from the token's 3-axis position). Empty tables
  /// restore the built-in 1-D rotary.
  void SetExternalRope(std::vector<float> cs, std::vector<float> sn,
                       std::size_t rows) {
    ext_cs_ = std::move(cs);
    ext_sn_ = std::move(sn);
    ext_rows_ = rows;
  }
  /// DeepStack injection: [T, hidden] rows added to the hidden state after
  /// layer `li` of the next prefill.
  void SetLayerInject(std::size_t li, std::vector<float> rows) {
    inject_[li] = std::move(rows);
  }
  void ClearLayerInjects() { inject_.clear(); }

  [[nodiscard]] std::size_t pos() const noexcept { return pos_; }
  [[nodiscard]] const Qwen3NpuDecoderConfig& config() const noexcept {
    return cfg_;
  }
  [[nodiscard]] std::size_t hidden_size() const noexcept { return cfg_.hidden; }

private:
  /// Stage 60: opt-in per-matrix precision.
  /// MBUFO_THINKER_Q4=qkv,o,gate,down,head (or all) packs those matrices as Q4
  /// when the decoder's base mode is Q8; MBUFO_THINKER_Q4_KEEP=n keeps the
  /// first and last n layers at the base mode.
  NpuQuantMode ModeFor(const std::string& name, bool is_head = false) const {
    if (mode_ != NpuQuantMode::kQ8Bfp16)
      return mode_;
    static const char* sel = std::getenv("MBUFO_THINKER_Q4");
    if (sel == nullptr)
      return mode_;
    static const std::string list = std::string(",") + sel + ",";
    static const int keep =
        std::getenv("MBUFO_THINKER_Q4_KEEP")
            ? std::atoi(std::getenv("MBUFO_THINKER_Q4_KEEP"))
            : 0;
    auto on = [&](const char* k) {
      return list.find(std::string(",") + k + ",") != std::string::npos;
    };
    bool q4 = false;
    if (is_head)
      q4 = on("head") || on("all");
    else {
      if (name.find("q_proj") != std::string::npos)
        q4 = on("qkv") || on("all");
      else if (name.find("o_proj") != std::string::npos)
        q4 = on("o") || on("all");
      else if (name.find("gate_proj") != std::string::npos)
        q4 = on("gate") || on("ffn") || on("all");
      else if (name.find("down_proj") != std::string::npos)
        q4 = on("down") || on("ffn") || on("all");
      const auto lp = name.find("layers.");
      if (q4 && keep > 0 && lp != std::string::npos) {
        const int li = std::atoi(name.c_str() + lp + 7);
        if (li < keep || li >= static_cast<int>(cfg_.layers) - keep)
          q4 = false;
      }
    }
    return q4 ? NpuQuantMode::kQ4Q4nx : mode_;
  }

  /// Several Linears sharing one input (QKV, gate+up) as ONE GEMM when weights
  /// are cached: fewer dispatches and fewer padded blocks (decode is
  /// block-bound).
  [[nodiscard]] bool LinearMulti(const std::vector<std::string>& names,
                                 const std::vector<std::size_t>& Ns,
                                 std::span<const float> x, std::size_t M,
                                 std::size_t K,
                                 const std::vector<std::vector<float>*>& outs,
                                 double* npu_ms, std::string* error) {
    if (!cfg_.cache_weights) {
      for (std::size_t i = 0; i < names.size(); ++i)
        if (!LinearNpu(names[i], x, M, Ns[i], K, outs[i], npu_ms, error))
          return false;
      return true;
    }
    const double tl0 = qwen3_detail::NowMs();
    struct LinTimer {
      double t0;
      ~LinTimer() { qwen3_detail::g_prof[1] += qwen3_detail::NowMs() - t0; }
    } lin_timer{tl0};
    std::size_t Nsum = 0;
    for (auto n : Ns)
      Nsum += n;
    const std::string key = names[0] + "+fused" + std::to_string(names.size());
    auto it = wcache_.find(key);
    if (it == wcache_.end()) {
      std::vector<float> all(Nsum * K), w;
      std::size_t row = 0;
      for (std::size_t i = 0; i < names.size(); ++i) {
        if (!reader_.ReadF32(names[i], Ns[i] * K, &w, error))
          return false;
        std::copy(w.begin(), w.end(), all.begin() + row * K);
        row += Ns[i];
      }
      auto m = std::make_unique<QuantWeightMatrix>();
      const auto mode = ModeFor(names[0]);
      const std::size_t n_pad =
          (mode == NpuQuantMode::kQ4Q4nx && Nsum >= 1024u)
              ? (((Nsum + 1023u) / 1024u) * 1024u)
              : Up256(Nsum);
      const std::size_t k_pad = Up256(K);
      std::vector<float> padded(n_pad * k_pad, 0.0F);
      for (std::size_t r = 0; r < Nsum; ++r) {
        std::copy_n(all.data() + r * K, K, padded.data() + r * k_pad);
      }
      if (!PackNK(padded.data(), n_pad, k_pad, mode, true, m.get(), error, true))
        return false;
      it = wcache_.emplace(key, std::move(m)).first;
    }
    std::vector<float> y(M * Nsum);
    if (!GemmPadded(x.data(), M, *it->second, Nsum, K, y.data(), npu_ms, error))
      return false;
    std::size_t col = 0;
    for (std::size_t i = 0; i < names.size(); ++i) {
      outs[i]->resize(M * Ns[i]);
      for (std::size_t r = 0; r < M; ++r)
        std::copy(y.begin() + r * Nsum + col,
                  y.begin() + r * Nsum + col + Ns[i],
                  outs[i]->begin() + r * Ns[i]);
      col += Ns[i];
    }
    return true;
  }

  [[nodiscard]] bool LinearNpu(const std::string& weight_name,
                               std::span<const float> x, std::size_t M,
                               std::size_t N, std::size_t K,
                               std::vector<float>* y, double* npu_ms,
                               std::string* error) {
    const double tl0 = qwen3_detail::NowMs();
    struct LinTimer {
      double t0;
      ~LinTimer() { qwen3_detail::g_prof[1] += qwen3_detail::NowMs() - t0; }
    } lin_timer{tl0};
    QuantWeightMatrix local;
    const QuantWeightMatrix* qm = &local;
    if (cfg_.cache_weights) {
      auto it = wcache_.find(weight_name);
      if (it == wcache_.end()) {
        std::vector<float> w;
        auto m = std::make_unique<QuantWeightMatrix>();
        if (!reader_.ReadF32(weight_name, N * K, &w, error))
          return false;
        const auto padded = PadNK(w.data(), N, K);
        if (!PackNK(padded.data(), Up256(N), Up256(K), ModeFor(weight_name),
                    true, m.get(), error,
                    true /* force1024: decode-friendly 1024-block schedule */))
          return false;
        it = wcache_.emplace(weight_name, std::move(m)).first;
      }
      qm = it->second.get();
    } else {
      std::vector<float> w;
      if (!reader_.ReadF32(weight_name, N * K, &w, error))
        return false;
      const auto padded = PadNK(w.data(), N, K);
      if (!PackNK(padded.data(), Up256(N), Up256(K), ModeFor(weight_name),
                  false, &local, error)) {
        return false;
      }
    }
    y->resize(M * N);
    return GemmPadded(x.data(), M, *qm, N, K, y->data(), npu_ms, error);
  }

  static std::size_t Up256(std::size_t v) { return (v + 255u) / 256u * 256u; }
  /// The device kernels need K and N in multiples of 256 (Qwen2.5-0.5B: hidden
  /// 896, kv width 128): zero-pad the weight.
  static std::vector<float> PadNK(const float* w, std::size_t N,
                                  std::size_t K) {
    const std::size_t Np = Up256(N), Kp = Up256(K);
    if (Np == N && Kp == K)
      return std::vector<float>(w, w + N * K);
    std::vector<float> p(Np * Kp, 0.0F);
    for (std::size_t n = 0; n < N; ++n)
      std::copy(w + n * K, w + (n + 1) * K, p.begin() + n * Kp);
    return p;
  }
  [[nodiscard]] bool GemmPadded(const float* x, std::size_t M,
                                const QuantWeightMatrix& qm, std::size_t N,
                                std::size_t K, float* y, double* npu_ms,
                                std::string* error) {
    const std::size_t Np = std::max(Up256(N), qm.N), Kp = Up256(K);
    if (Np == N && Kp == K)
      return engine_->Gemm(x, M, qm, y, nullptr, npu_ms, error);
    std::vector<float> xp(M * Kp, 0.0F), yp(M * Np);
    for (std::size_t r = 0; r < M; ++r)
      std::copy(x + r * K, x + (r + 1) * K, xp.begin() + r * Kp);
    if (!engine_->Gemm(xp.data(), M, qm, yp.data(), nullptr, npu_ms, error))
      return false;
    for (std::size_t r = 0; r < M; ++r)
      std::copy(yp.begin() + r * Np, yp.begin() + r * Np + N, y + r * N);
    return true;
  }

  [[nodiscard]] bool RunLayers(
      std::vector<float>* h, std::size_t T, std::size_t pos_base,
      bool append_kv, double* npu_ms, std::string* error,
      const std::vector<std::size_t>* tap_layers = nullptr,
      std::vector<std::vector<float>>* tap_snaps = nullptr,
      const std::vector<std::uint8_t>* key_keep = nullptr) {
    const double t0 = qwen3_detail::NowMs();
    const bool ok = RunLayersImpl(h, T, pos_base, append_kv, npu_ms, error,
                                  tap_layers, tap_snaps, key_keep);
    qwen3_detail::g_prof[0] += qwen3_detail::NowMs() - t0;
    return ok;
  }

  [[nodiscard]] bool RunLayersImpl(
      std::vector<float>* h, std::size_t T, std::size_t pos_base,
      bool append_kv, double* npu_ms, std::string* error,
      const std::vector<std::size_t>* tap_layers = nullptr,
      std::vector<std::vector<float>>* tap_snaps = nullptr,
      const std::vector<std::uint8_t>* key_keep = nullptr) {
    const std::size_t H = cfg_.hidden;
    const std::size_t F = cfg_.inter;
    const std::size_t nh = cfg_.n_heads;
    const std::size_t nkv = cfg_.n_kv_heads;
    const std::size_t hd = cfg_.head_dim;
    const std::size_t qd = nh * hd;
    const std::size_t kd = nkv * hd;
    const std::size_t group = nh / nkv;
    const std::size_t rot_dim =
        cfg_.rotary_factor >= 1.0F
            ? hd
            : std::max<std::size_t>(
                  2, (std::size_t)(hd * cfg_.rotary_factor) / 2u * 2u);
    const std::size_t rot_half = rot_dim / 2u;
    double* const lp = qwen3_detail::g_prof2[append_kv ? 1 : 0];
    double tp = qwen3_detail::NowMs();
    auto lap = [&](int k) {
      const double n = qwen3_detail::NowMs();
      lp[k] += n - tp;
      tp = n;
    };
    lp[11] += 1;
    static const bool host_scalar =
        std::getenv("MBUFO_THINKER_HOST_SCALAR") != nullptr;
    const bool fast_host =
        !host_scalar && hd % 64u == 0 && __builtin_cpu_supports("avx512f");
    const bool ext_rope =
        !cfg_.lfm3 && ext_rows_ >= pos_base + T && !ext_cs_.empty();
    const std::size_t sliding_rot_dim =
        !cfg_.lfm3 || cfg_.lfm_sliding_rotary_factor >= 1.0F
            ? hd
            : std::max<std::size_t>(
                  2,
                  (std::size_t)(hd * cfg_.lfm_sliding_rotary_factor) / 2u * 2u);
    qwen3_detail::RopeTab sliding_rope_;
    const bool use_sliding_rope =
        cfg_.lfm3 && !cfg_.layer_types.empty() &&
        std::find(cfg_.layer_types.begin(), cfg_.layer_types.end(),
                  "sliding_attention") != cfg_.layer_types.end();
    if ((fast_host || !decode_layers_.empty()) && !ext_rope) {
      if (cfg_.lfm3) {
        rope_.EnsureLfm3(hd, cfg_.rope_theta, pos_base + T, rot_dim);
        if (use_sliding_rope)
          sliding_rope_.EnsureLfm3(hd, cfg_.lfm_sliding_rope_theta,
                                   pos_base + T, sliding_rot_dim);
      } else {
        rope_.Ensure(hd, cfg_.rope_theta, pos_base + T, rot_dim);
      }
    }
    const float* rope_cs = ext_rope ? ext_cs_.data() : rope_.cs.data();
    const float* rope_sn = ext_rope ? ext_sn_.data() : rope_.sn.data();
    if (ext_rows_ != 0 && !ext_rope && !cfg_.lfm3) {
      if (error != nullptr)
        *error = "external rope table does not cover positions up to " +
                 std::to_string(pos_base + T);
      return false;
    }

    std::vector<float> x(T * H);
    std::vector<float> q_all(T * qd), k_all(T * kd), v_all(T * kd);
    std::vector<float> qn_w, kn_w, in_w, post_w, post_op_w, post_ffn_w;
    const std::string in_norm_name =
        cfg_.lfm3 ? ".operator_norm.weight" : ".input_layernorm.weight";
    const std::string post_norm_name =
        cfg_.lfm3 ? ".ffn_norm.weight" : ".post_attention_layernorm.weight";
    const std::string gate_name =
        cfg_.lfm3 ? ".feed_forward.w1.weight" : ".mlp.gate_proj.weight";
    const std::string up_name =
        cfg_.lfm3 ? ".feed_forward.w3.weight" : ".mlp.up_proj.weight";
    const std::string down_name =
        cfg_.lfm3 ? ".feed_forward.w2.weight" : ".mlp.down_proj.weight";
    std::vector<float> attn_out, gate, up, down, tmp;
    std::vector<float> kh_slice, vh_slice;
    // Per-layer rope'd K/V retained for cache commit after the layer loop.
    std::vector<std::vector<float>> pre_k(cfg_.layers), pre_v(cfg_.layers);
    if (cfg_.lfm3 && cfg_.lfm_conv_kernel > 1) {
      const std::size_t needed = cfg_.layers * (cfg_.lfm_conv_kernel - 1) * H;
      if (lfm_conv_state_.size() != needed) {
        lfm_conv_state_.assign(needed, 0.0F);
      } else if (pos_base == 0) {
        std::fill(lfm_conv_state_.begin(), lfm_conv_state_.end(), 0.0F);
      }
    }

    for (std::size_t li = 0; li < cfg_.layers; ++li) {
      if (!append_kv && T == 1 && tap_layers == nullptr &&
          li < decode_layers_.size() && decode_layers_[li] &&
          decode_layers_[li]->kind() != DecodeLayerKind::kFallback) {
        DecodeStepContext ctx;
        ctx.pos = pos_base;
        ctx.max_l = cfg_.max_seq;
        ctx.rope_cs = rope_cs + pos_base * rot_half;
        ctx.rope_sn = rope_sn + pos_base * rot_half;
        if (decode_layers_[li]->kind() == DecodeLayerKind::kFusedGdn) {
          const std::size_t nkh = cfg_.gdn_num_k_heads;
          const std::size_t nvh = cfg_.gdn_num_v_heads;
          const std::size_t kd_g = cfg_.gdn_key_dim;
          const std::size_t vd_g = cfg_.gdn_val_dim;
          const std::size_t qkv_dim = 2u * nkh * kd_g + nvh * vd_g;
          if (gdn_state_.size() != cfg_.layers * nvh * vd_g * kd_g) {
            gdn_state_.assign(cfg_.layers * nvh * vd_g * kd_g, 0.0F);
            gdn_conv_.assign(cfg_.layers * qkv_dim * (cfg_.gdn_conv_kernel - 1u), 0.0F);
          }
          ctx.gdn_state = gdn_state_.data() + li * nvh * vd_g * kd_g;
          ctx.gdn_conv_state =
              gdn_conv_.data() + li * qkv_dim * (cfg_.gdn_conv_kernel - 1u);
        }
        if (!shared_x_bo_ && engine_ && engine_->session()) {
          shared_x_bo_ = engine_->session()->AllocBo(H * sizeof(std::uint16_t), error);
          if (!shared_x_bo_) return false;
        }
        const bool prev_fused =
            (li > 0 && li - 1 < decode_layers_.size() && decode_layers_[li - 1] &&
             decode_layers_[li - 1]->kind() != DecodeLayerKind::kFallback);
        const bool next_fused =
            (li + 1 < decode_layers_.size() && decode_layers_[li + 1] &&
             decode_layers_[li + 1]->kind() != DecodeLayerKind::kFallback);
        ctx.shared_x_bo_mut = shared_x_bo_.get();
        ctx.skip_x_upload = prev_fused;
        ctx.skip_x_download = next_fused;
        ctx.npu_ms = npu_ms;
        if (!decode_layers_[li]->Step(std::span<float>(h->data(), H), ctx,
                                      error)) {
          return false;
        }
        continue;
      }
      const std::string p = cfg_.layers_prefix + "." + std::to_string(li);
      const bool layer_is_linear = !cfg_.layer_types.empty() &&
                                   cfg_.layer_types[li] == "linear_attention";
      const double tr0 = qwen3_detail::NowMs();
      tp = tr0;
      const bool layer_is_conv = cfg_.lfm3 && !cfg_.layer_types.empty() &&
                                 cfg_.layer_types[li] == "conv";
      const bool layer_is_sliding = cfg_.lfm3 && !cfg_.layer_types.empty() &&
                                    cfg_.layer_types[li] == "sliding_attention";
      const auto& sw = layer_small_w_[li];
      const std::vector<float>& in_w = sw.in_w;
      const std::vector<float>& post_w = sw.post_w;
      const std::vector<float>& post_op_w = sw.post_op_w;
      const std::vector<float>& post_ffn_w = sw.post_ffn_w;
      const std::vector<float>& qn_w = sw.qn_w;
      const std::vector<float>& kn_w = sw.kn_w;
      const float* qn_p = sw.qn_w.empty() ? nullptr : sw.qn_w.data();
      const float* kn_p = sw.kn_w.empty() ? nullptr : sw.kn_w.data();

      qwen3_detail::g_prof[3] += qwen3_detail::NowMs() - tr0;
      lap(0);
      for (std::size_t t = 0; t < T; ++t) {
        qwen3_detail::RmsNormRow(h->data() + t * H, in_w.data(), H,
                                 cfg_.rms_eps, x.data() + t * H);
      }
      lap(1);
      const bool is_linear = !cfg_.layer_types.empty() &&
                             cfg_.layer_types[li] == "linear_attention";
      const bool is_conv_layer = layer_is_conv;
      if (is_conv_layer) {
        const std::size_t kk = cfg_.lfm_conv_kernel;
        if (kk < 2 || lfm_conv_state_.size() != cfg_.layers * (kk - 1) * H) {
          if (error != nullptr)
            *error = "invalid LFM3 conv state";
          return false;
        }
        std::vector<float> bcx, conv_w;
        if (!LinearNpu(p + ".conv.in_proj.weight", x, T, 3 * H, H, &bcx, npu_ms,
                       error) ||
            !reader_.ReadF32(p + ".conv.conv.weight", H * kk, &conv_w, error)) {
          return false;
        }
        float* state = lfm_conv_state_.data() + li * (kk - 1) * H;
        std::vector<float> gated(T * H), conv_out(T * H);
        for (std::size_t t = 0; t < T; ++t) {
          const float* brow = bcx.data() + t * 3 * H;
          const float* crow = brow + H;
          const float* xrow = brow + 2 * H;
          for (std::size_t c = 0; c < H; ++c) {
            const float cur = brow[c] * xrow[c];
            float* cs = state + c * (kk - 1);
            float dot = cur * conv_w[c * kk + kk - 1];
            for (std::size_t j = 0; j + 1 < kk; ++j)
              dot += cs[j] * conv_w[c * kk + j];
            conv_out[t * H + c] = crow[c] * dot;
            for (std::size_t j = 0; j + 1 < kk; ++j)
              cs[j] = (j + 2 < kk) ? cs[j + 1] : cur;
          }
        }
        if (!LinearNpu(p + ".conv.out_proj.weight", conv_out, T, H, H, &tmp,
                       npu_ms, error)) {
          return false;
        }
        pre_k[li].assign(T * kd, 0.0F);
        pre_v[li].assign(T * kd, 0.0F);
        lap(5);
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::RmsNormRow(tmp.data() + t * H, post_op_w.data(), H,
                                   cfg_.rms_eps, tmp.data() + t * H);
          float* dst = h->data() + t * H;
          const float* src = tmp.data() + t * H;
          for (std::size_t c = 0; c < H; ++c)
            dst[c] += src[c];
          qwen3_detail::RmsNormRow(dst, post_w.data(), H, cfg_.rms_eps,
                                   x.data() + t * H);
        }
        lap(6);
        if (!LinearMulti({p + gate_name, p + up_name}, {F, F}, x, T, H,
                         {&gate, &up}, npu_ms, error)) {
          return false;
        }
        lap(7);
        for (std::size_t i = 0; i < T * F; ++i)
          gate[i] = qwen3_detail::SiluLocal(gate[i]) * up[i];
        if (!LinearNpu(p + down_name, gate, T, H, F, &down, npu_ms, error))
          return false;
        lap(8);
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::RmsNormRow(down.data() + t * H, post_ffn_w.data(), H,
                                   cfg_.rms_eps, down.data() + t * H);
          float* dst = h->data() + t * H;
          const float* src = down.data() + t * H;
          for (std::size_t c = 0; c < H; ++c)
            dst[c] += src[c];
        }
        lap(9);
        if (tap_layers != nullptr && tap_snaps != nullptr) {
          for (std::size_t tl : *tap_layers) {
            if (tl == li) {
              tap_snaps->push_back(*h);
              break;
            }
          }
        }
        continue;
      }
      if (is_linear) {
        // Gated DeltaNet: projections on the NPU, causal conv + recurrence
        // on the host (state persists across calls in gdn_state_).
        const std::size_t nkh = cfg_.gdn_num_k_heads;
        const std::size_t nvh = cfg_.gdn_num_v_heads;
        const std::size_t kd_g = cfg_.gdn_key_dim;
        const std::size_t vd_g = cfg_.gdn_val_dim;
        const std::size_t qkv_dim = 2 * nkh * kd_g + nvh * vd_g;
        const std::size_t gate_dim = nvh * vd_g;
        std::vector<float> qkv_all, z_all, a_all, beta_all;
        if (!LinearMulti({p + ".linear_attn.in_proj_qkv.weight",
                          p + ".linear_attn.in_proj_z.weight",
                          p + ".linear_attn.in_proj_a.weight",
                          p + ".linear_attn.in_proj_b.weight"},
                         {qkv_dim, gate_dim, nvh, nvh}, x, T, H,
                         {&qkv_all, &z_all, &a_all, &beta_all}, npu_ms,
                         error)) {
          return false;
        }
        const std::vector<float>& conv_w = sw.conv_w;
        const std::vector<float>& a_log = sw.a_log;
        const std::vector<float>& dt_bias = sw.dt_bias;
        const std::vector<float>& gdn_norm_w = sw.gdn_norm_w;
        // NOTE: the gated output norm (Qwen3_5RMSNormGated) multiplies by
        // the raw weight; only Qwen3_5RMSNorm sites are zero-centered.
        if (gdn_state_.size() != cfg_.layers * nvh * vd_g * kd_g) {
          gdn_state_.assign(cfg_.layers * nvh * vd_g * kd_g, 0.0F);
          gdn_conv_.assign(cfg_.layers * qkv_dim * (cfg_.gdn_conv_kernel - 1),
                           0.0F);
        }
        float* state = gdn_state_.data() + li * nvh * vd_g * kd_g;
        float* conv_state =
            gdn_conv_.data() + li * qkv_dim * (cfg_.gdn_conv_kernel - 1);
        std::vector<float> qkv_conv(qkv_all.size());
        const std::size_t kk = cfg_.gdn_conv_kernel;
        if (T >= 16 && kk == 4) {
#ifdef _OPENMP
          #pragma omp parallel for schedule(static)
#endif
          for (std::ptrdiff_t cb = 0; cb < static_cast<std::ptrdiff_t>(qkv_dim); cb += 64) {
            const std::size_t c0 = static_cast<std::size_t>(cb);
            const std::size_t c1 = std::min(c0 + 64u, qkv_dim);
            float s0[64], s1[64], s2[64], w0[64], w1[64], w2[64], w3[64];
            for (std::size_t k = 0; k < c1 - c0; ++k) {
              const float* cs = conv_state + (c0 + k) * 3u;
              const float* cw = conv_w.data() + (c0 + k) * 4u;
              s0[k] = cs[0]; s1[k] = cs[1]; s2[k] = cs[2];
              w0[k] = cw[0]; w1[k] = cw[1]; w2[k] = cw[2]; w3[k] = cw[3];
            }
            for (std::size_t t = 0; t < T; ++t) {
              const float* src = qkv_all.data() + t * qkv_dim + c0;
              float* dst = qkv_conv.data() + t * qkv_dim + c0;
              for (std::size_t k = 0; k < c1 - c0; ++k) {
                const float cur = src[k];
                const float dot = cur * w3[k] + s0[k] * w0[k] + s1[k] * w1[k] + s2[k] * w2[k];
                dst[k] = dot / (1.0F + std::exp(-dot));
                s0[k] = s1[k]; s1[k] = s2[k]; s2[k] = cur;
              }
            }
            for (std::size_t k = 0; k < c1 - c0; ++k) {
              float* cs = conv_state + (c0 + k) * 3u;
              cs[0] = s0[k]; cs[1] = s1[k]; cs[2] = s2[k];
            }
          }
        } else {
          for (std::size_t c = 0; c < qkv_dim; ++c) {
            float* cs = conv_state + c * (kk - 1);
            const float* cw = conv_w.data() + c * kk;
            for (std::size_t t = 0; t < T; ++t) {
              const float cur = qkv_all[t * qkv_dim + c];
              float dot = cur * cw[kk - 1];
              for (std::size_t j = 0; j + 1 < kk; ++j) dot += cs[j] * cw[j];
              qkv_conv[t * qkv_dim + c] = qwen3_detail::SiluLocal(dot);
              for (std::size_t j = 0; j + 1 < kk; ++j) {
                cs[j] = (j + 2 < kk) ? cs[j + 1] : cur;
              }
            }
          }
        }
        std::vector<float> gdn_out(T * gate_dim);
        qwen3_detail::GdnRecurrent(
            qkv_conv.data(), T, a_all.data(), beta_all.data(), a_log.data(),
            dt_bias.data(), state, nkh, nvh, kd_g, vd_g, gdn_out.data());
        // Gated RMSNorm per value head, then gate by silu(z).
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if (T >= 8)
#endif
        for (std::ptrdiff_t ti = 0; ti < static_cast<std::ptrdiff_t>(T); ++ti) {
          const std::size_t t = static_cast<std::size_t>(ti);
          for (std::size_t hh = 0; hh < nvh; ++hh) {
            float* row = gdn_out.data() + t * gate_dim + hh * vd_g;
            const float* zrow = z_all.data() + t * gate_dim + hh * vd_g;
            double ss = 0.0;
            for (std::size_t c = 0; c < vd_g; ++c)
              ss += (double)row[c] * row[c];
            const float inv =
                (float)(1.0 / std::sqrt(ss / vd_g + cfg_.rms_eps));
            for (std::size_t c = 0; c < vd_g; ++c) {
              row[c] = row[c] * inv * gdn_norm_w[c] *
                       qwen3_detail::SiluLocal(zrow[c]);
            }
          }
        }
        if (!LinearNpu(p + ".linear_attn.out_proj.weight", gdn_out, T, H,
                       gate_dim, &tmp, npu_ms, error)) {
          return false;
        }
        pre_k[li].assign(T * kd, 0.0F);
        pre_v[li].assign(T * kd, 0.0F);
        lap(5);
        for (std::size_t i = 0; i < T * H; ++i)
          (*h)[i] += tmp[i];
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::RmsNormRow(h->data() + t * H, post_w.data(), H,
                                   cfg_.rms_eps, x.data() + t * H);
        }
        lap(6);
        if (!LinearMulti({p + gate_name, p + up_name}, {F, F}, x, T, H,
                         {&gate, &up}, npu_ms, error)) {
          return false;
        }
        lap(7);
        if (fast_host) {
          PoolFor(
              T * F,
              [&](std::size_t i0, std::size_t i1) {
                qwen3_detail::SiluMulAvx512(gate.data() + i0, up.data() + i0,
                                            i1 - i0);
              },
              16384);
        } else
          for (std::size_t i = 0; i < T * F; ++i) {
            gate[i] = qwen3_detail::SiluLocal(gate[i]) * up[i];
          }
        lap(8);
        if (!LinearNpu(p + down_name, gate, T, H, F, &down, npu_ms, error)) {
          return false;
        }
        lap(9);
        for (std::size_t i = 0; i < T * H; ++i)
          (*h)[i] += down[i];
        if (tap_layers != nullptr && tap_snaps != nullptr) {
          for (std::size_t tl : *tap_layers) {
            if (tl == li) {
              tap_snaps->push_back(*h);
              break;
            }
          }
        }
        continue;
      }
      lap(1);
      std::vector<float> qg_all, gate_all;
      if (cfg_.attn_output_gate) {
        // q_proj emits [q | gate] (Qwen3.5): project to 2*qd, then split.
        if (!LinearMulti(
                {p + ".self_attn.q_proj.weight", p + ".self_attn.k_proj.weight",
                 p + ".self_attn.v_proj.weight"},
                {2 * qd, kd, kd}, x, T, H, {&qg_all, &k_all, &v_all}, npu_ms,
                error)) {
          return false;
        }
        // Per-head interleave: q_proj row is [head0(q|gate), head1(q|gate),
        // ...] (view(..., heads, 2*head_dim) then chunk), NOT one q block + one
        // gate block.
        q_all.assign(T * qd, 0.0F);
        gate_all.assign(T * qd, 0.0F);
        for (std::size_t t = 0; t < T; ++t) {
          for (std::size_t hh = 0; hh < nh; ++hh) {
            const float* src = qg_all.data() + t * 2 * qd + hh * 2 * hd;
            std::copy(src, src + hd, q_all.begin() + t * qd + hh * hd);
            std::copy(src + hd, src + 2 * hd,
                      gate_all.begin() + t * qd + hh * hd);
          }
        }
      } else if (!LinearMulti({p + ".self_attn.q_proj.weight",
                               p + ".self_attn.k_proj.weight",
                               p + ".self_attn.v_proj.weight"},
                              {qd, kd, kd}, x, T, H, {&q_all, &k_all, &v_all},
                              npu_ms, error)) {
        return false;
      }
      if (cfg_.qkv_bias) {
        std::vector<float> bq, bk, bv;
        if (!reader_.ReadF32(p + ".self_attn.q_proj.bias", qd, &bq, error) ||
            !reader_.ReadF32(p + ".self_attn.k_proj.bias", kd, &bk, error) ||
            !reader_.ReadF32(p + ".self_attn.v_proj.bias", kd, &bv, error))
          return false;
        for (std::size_t t = 0; t < T; ++t) {
          for (std::size_t i = 0; i < qd; ++i)
            q_all[t * qd + i] += bq[i];
          for (std::size_t i = 0; i < kd; ++i) {
            k_all[t * kd + i] += bk[i];
            v_all[t * kd + i] += bv[i];
          }
        }
      }
      lap(2);
      const std::size_t layer_rot_dim =
          layer_is_sliding ? sliding_rot_dim : rot_dim;
      const std::size_t layer_rot_half = layer_rot_dim / 2u;
      const float layer_rope_theta =
          layer_is_sliding ? cfg_.lfm_sliding_rope_theta : cfg_.rope_theta;
      const float* layer_rope_cs = rope_cs;
      const float* layer_rope_sn = rope_sn;
      if (layer_is_sliding && fast_host && !sliding_rope_.cs.empty()) {
        layer_rope_cs = sliding_rope_.cs.data();
        layer_rope_sn = sliding_rope_.sn.data();
      }
      if (fast_host) {
        const std::size_t half = layer_rot_half;
        PoolFor(
            T,
            [&](std::size_t t0, std::size_t t1) {
              for (std::size_t t = t0; t < t1; ++t) {
                const float* cs = layer_rope_cs + (pos_base + t) * half;
                const float* sn = layer_rope_sn + (pos_base + t) * half;
                qwen3_detail::QkNormRopeTab(q_all.data() + t * qd, qn_p, nh, hd,
                                            cs, sn, cfg_.rms_eps,
                                            layer_rot_half);
                qwen3_detail::QkNormRopeTab(k_all.data() + t * kd, kn_p, nkv,
                                            hd, cs, sn, cfg_.rms_eps,
                                            layer_rot_half);
              }
            },
            8);
      } else
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::QkNormRope(q_all.data() + t * qd, qn_p, nh, hd,
                                   pos_base + t, layer_rope_theta, cfg_.rms_eps,
                                   layer_rot_dim, cfg_.lfm3);
          qwen3_detail::QkNormRope(k_all.data() + t * kd, kn_p, nkv, hd,
                                   pos_base + t, layer_rope_theta, cfg_.rms_eps,
                                   layer_rot_dim, cfg_.lfm3);
        }
      lap(3);
      attn_out.assign(T * qd, 0.0F);
      const std::size_t attn_min_k =
          layer_is_sliding && cfg_.lfm_sliding_window > 0
              ? cfg_.lfm_sliding_window - 1
              : 0;
      if (cfg_.lfm3 && layer_is_sliding && cfg_.lfm_sliding_window == 0) {
        if (error != nullptr)
          *error = "invalid LFM3 sliding window";
        return false;
      }
      if (false && fast_host && append_kv) {
        // Prefill: 4-query tiles per head on the shared pool; K/V read in place
        // (no per-(query, head) slices).
        const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
        const std::size_t nqb = (T + 3u) / 4u;
        const std::uint8_t* keep =
            key_keep != nullptr ? key_keep->data() : nullptr;
        PoolFor(
            nh * nqb,
            [&](std::size_t w0, std::size_t w1) {
              std::vector<float> P(4 * T);
              for (std::size_t wi = w0; wi < w1; ++wi) {
                const std::size_t hh = wi / nqb, t0 = (wi % nqb) * 4u,
                                  kvh = hh / group;
                const std::size_t nq = std::min<std::size_t>(4u, T - t0);
                const float* qp[4];
                std::size_t hi[4];
                for (std::size_t i = 0; i < 4; ++i) {
                  const std::size_t tq = t0 + std::min(i, nq - 1);
                  qp[i] = q_all.data() + tq * qd + hh * hd;
                  hi[i] = tq + 1;
                }
                qwen3_detail::CausalBlock4(
                    qp, hi, t0 + nq, nq, keep, k_all.data() + kvh * hd,
                    v_all.data() + kvh * hd, kd, hd, scale, P.data(), T,
                    attn_out.data() + t0 * qd + hh * hd, qd);
              }
            },
            1);
      } else if (fast_host && !append_kv) {
        // Decode: one query per head straight over the KV cache.
        const float* Kc = kv_.K(li);
        const float* Vc = kv_.V(li);
        const std::size_t filled = kv_.filled();
        const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
        PoolFor(
            nh,
            [&](std::size_t h0, std::size_t h1) {
              std::vector<float> sc(filled + 1);
              for (std::size_t hh = h0; hh < h1; ++hh) {
                const std::size_t kvh = hh / group;
                qwen3_detail::DecodeHead(q_all.data() + hh * hd, Kc + kvh * hd,
                                         Vc + kvh * hd, filled, kd,
                                         k_all.data() + kvh * hd,
                                         v_all.data() + kvh * hd, hd, scale,
                                         sc.data(), attn_out.data() + hh * hd);
              }
            },
            4);
      } else if (append_kv) {
        // Prefill: causal attention over the prompt rows; key_keep masks
        // padding keys (pipeline causal+padding mask equivalent).
        for (std::size_t t = 0; t < T; ++t) {
          for (std::size_t hh = 0; hh < nh; ++hh) {
            const std::size_t kvh = hh / group;
            kh_slice.clear();
            vh_slice.clear();
            const std::size_t k_begin =
                layer_is_sliding && t >= attn_min_k ? t - attn_min_k : 0;
            for (std::size_t k = k_begin; k <= t; ++k) {
              if (key_keep != nullptr && (*key_keep)[k] == 0)
                continue;
              const float* ksrc = k_all.data() + k * kd + kvh * hd;
              const float* vsrc = v_all.data() + k * kd + kvh * hd;
              kh_slice.insert(kh_slice.end(), ksrc, ksrc + hd);
              vh_slice.insert(vh_slice.end(), vsrc, vsrc + hd);
            }
            const std::size_t n_keep = kh_slice.size() / hd;
            qwen3_detail::AttnOneQuery(q_all.data() + t * qd + hh * hd,
                                       kh_slice.data(), vh_slice.data(), n_keep,
                                       hd, attn_out.data() + t * qd + hh * hd);
          }
        }
      } else {
        // Decode: single query at absolute position pos_base over cache.
        const float* Kc = kv_.K(li);
        const float* Vc = kv_.V(li);
        const std::size_t filled = kv_.filled();
        const std::size_t cache_begin =
            layer_is_sliding && filled > attn_min_k ? filled - attn_min_k : 0;
        const std::size_t visible = filled - cache_begin + 1;
        for (std::size_t hh = 0; hh < nh; ++hh) {
          const std::size_t kvh = hh / group;
          kh_slice.resize(visible * hd);
          vh_slice.resize(visible * hd);
          for (std::size_t k = cache_begin; k < filled; ++k) {
            const std::size_t dst = k - cache_begin;
            const float* ksrc = Kc + k * kd + kvh * hd;
            const float* vsrc = Vc + k * kd + kvh * hd;
            std::copy(ksrc, ksrc + hd, kh_slice.data() + dst * hd);
            std::copy(vsrc, vsrc + hd, vh_slice.data() + dst * hd);
          }
          std::copy(k_all.data() + kvh * hd, k_all.data() + kvh * hd + hd,
                    kh_slice.data() + (visible - 1) * hd);
          std::copy(v_all.data() + kvh * hd, v_all.data() + kvh * hd + hd,
                    vh_slice.data() + (visible - 1) * hd);
          qwen3_detail::AttnOneQuery(q_all.data() + hh * hd, kh_slice.data(),
                                     vh_slice.data(), visible, hd,
                                     attn_out.data() + hh * hd);
        }
      }
      lap(4);
      pre_k[li] = k_all;
      pre_v[li] = v_all;
      if (cfg_.attn_output_gate) {
        for (std::size_t i = 0; i < T * qd; ++i) {
          attn_out[i] *= 1.0F / (1.0F + std::exp(-gate_all[i]));
        }
      }
      if (cfg_.lfm3) {
        std::vector<float> head_gate;
        if (!LinearNpu(p + ".self_attn.gate_proj.weight", x, T, nh, H,
                       &head_gate, npu_ms, error)) {
          return false;
        }
        for (std::size_t t = 0; t < T; ++t) {
          for (std::size_t hh = 0; hh < nh; ++hh) {
            const float g = 1.0F / (1.0F + std::exp(-head_gate[t * nh + hh]));
            float* row = attn_out.data() + t * qd + hh * hd;
            for (std::size_t c = 0; c < hd; ++c)
              row[c] *= g;
          }
        }
      }
      if (!LinearNpu(p + ".self_attn.o_proj.weight", attn_out, T, H, qd, &tmp,
                     npu_ms, error)) {
        return false;
      }
      lap(5);
      if (cfg_.lfm3) {
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::RmsNormRow(tmp.data() + t * H, post_op_w.data(), H,
                                   cfg_.rms_eps, tmp.data() + t * H);
          float* dst = h->data() + t * H;
          const float* src = tmp.data() + t * H;
          for (std::size_t c = 0; c < H; ++c)
            dst[c] += src[c];
          qwen3_detail::RmsNormRow(dst, post_w.data(), H, cfg_.rms_eps,
                                   x.data() + t * H);
        }
      } else {
        for (std::size_t i = 0; i < T * H; ++i)
          (*h)[i] += tmp[i];
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::RmsNormRow(h->data() + t * H, post_w.data(), H,
                                   cfg_.rms_eps, x.data() + t * H);
        }
      }
      lap(6);
      if (!LinearMulti({p + gate_name, p + up_name}, {F, F}, x, T, H,
                       {&gate, &up}, npu_ms, error)) {
        return false;
      }
      lap(7);
      if (fast_host) {
        PoolFor(
            T * F,
            [&](std::size_t i0, std::size_t i1) {
              qwen3_detail::SiluMulAvx512(gate.data() + i0, up.data() + i0,
                                          i1 - i0);
            },
            16384);
      } else
        for (std::size_t i = 0; i < T * F; ++i) {
          gate[i] = qwen3_detail::SiluLocal(gate[i]) * up[i];
        }
      lap(8);
      if (!LinearNpu(p + down_name, gate, T, H, F, &down, npu_ms, error)) {
        return false;
      }
      lap(9);
      if (cfg_.lfm3) {
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::RmsNormRow(down.data() + t * H, post_ffn_w.data(), H,
                                   cfg_.rms_eps, down.data() + t * H);
          float* dst = h->data() + t * H;
          const float* src = down.data() + t * H;
          for (std::size_t c = 0; c < H; ++c)
            dst[c] += src[c];
        }
      } else {
        for (std::size_t i = 0; i < T * H; ++i)
          (*h)[i] += down[i];
      }
      if (append_kv) {  // DeepStack: visual features added to the hidden rows
                        // after this layer
        const auto inj = inject_.find(li);
        if (inj != inject_.end() && inj->second.size() == T * H)
          for (std::size_t i = 0; i < T * H; ++i)
            (*h)[i] += inj->second[i];
      }
      if (tap_layers != nullptr && tap_snaps != nullptr) {
        for (std::size_t tl : *tap_layers) {
          if (tl == li) {
            tap_snaps->push_back(*h);
            break;
          }
        }
      }
    }

    // Commit K/V to the cache in position order (fixes cross-layer staging).
    std::vector<float> kl(cfg_.layers * kd), vl(cfg_.layers * kd);
    const std::size_t n_new = append_kv ? T : 1;
    for (std::size_t t = 0; t < n_new; ++t) {
      for (std::size_t li = 0; li < cfg_.layers; ++li) {
        if (pre_k[li].size() >= (t + 1) * kd) {
          std::copy(pre_k[li].data() + t * kd, pre_k[li].data() + (t + 1) * kd,
                    kl.data() + li * kd);
        }
        if (pre_v[li].size() >= (t + 1) * kd) {
          std::copy(pre_v[li].data() + t * kd, pre_v[li].data() + (t + 1) * kd,
                    vl.data() + li * kd);
        }
      }
      kv_.Append(kl, vl);
    }
    lap(10);
    return true;
  }

  NpuQuantGemmEngine* engine_ = nullptr;
  bool host_ = false;  // weights are packed lazily at first use: keep the
                       // CpuPackScope chosen at Open
  bool hybrid_cpu_decode_ = false;  // Q4NX: keep host fp32 copy beside NPU
                                    // blocks; Gemm routes M<=16 to the host
  template<class... A>
  bool PackNK(A&&... a) {
    CpuPackScope scope(host_, hybrid_cpu_decode_);
    return engine_->PackMatrixNK(std::forward<A>(a)...);
  }
  NpuQuantMode mode_ = NpuQuantMode::kQ8Bfp16;
  Qwen3NpuDecoderConfig cfg_;
  NpuShardReader reader_;
  kv::GqaKvCache kv_;
  std::unordered_map<std::string, std::unique_ptr<QuantWeightMatrix>> wcache_;
  std::unordered_map<std::string, std::unique_ptr<NpuLmHeadOp>> lm_head_cache_;
  std::unordered_map<std::string, RowQ8Head> rowq8_cache_;
  std::vector<float> final_norm_w_;
  std::size_t pos_ = 0;
  qwen3_detail::RopeTab rope_;
  std::vector<float> ext_cs_, ext_sn_;
  std::size_t ext_rows_ = 0;
  std::unordered_map<std::size_t, std::vector<float>> inject_;
  // Gated DeltaNet recurrent state (hybrid layers only), reset on prefill.
  std::vector<float> gdn_state_;
  // LFM3 short-conv rolling state [layers, kernel-1, hidden], reset on prefill.
  std::vector<float> lfm_conv_state_;
  [[nodiscard]] bool PreloadSmallLayerWeights(std::string* error) {
    layer_small_w_.assign(cfg_.layers, {});
    const std::string in_norm_name =
        cfg_.lfm3 ? ".operator_norm.weight" : ".input_layernorm.weight";
    const std::string post_norm_name =
        cfg_.lfm3 ? ".ffn_norm.weight" : ".post_attention_layernorm.weight";
    const std::size_t H = cfg_.hidden;
    const std::size_t hd = cfg_.head_dim;
    for (std::size_t li = 0; li < cfg_.layers; ++li) {
      auto& sw = layer_small_w_[li];
      const std::string p = cfg_.layers_prefix + "." + std::to_string(li);
      if (!reader_.ReadF32(p + in_norm_name, H, &sw.in_w, error) ||
          !reader_.ReadF32(p + post_norm_name, H, &sw.post_w, error)) {
        return false;
      }
      if (cfg_.rms_zero_centered) {
        for (float& v : sw.in_w) v += 1.0F;
        for (float& v : sw.post_w) v += 1.0F;
      }
      const bool is_linear = !cfg_.layer_types.empty() &&
                             cfg_.layer_types[li] == "linear_attention";
      if (!is_linear && cfg_.qk_norm && !cfg_.lfm3) {
        if (!reader_.ReadF32(p + ".self_attn.q_norm.weight", hd, &sw.qn_w, error) ||
            !reader_.ReadF32(p + ".self_attn.k_norm.weight", hd, &sw.kn_w, error)) {
          return false;
        }
        if (cfg_.rms_zero_centered) {
          for (float& v : sw.qn_w) v += 1.0F;
          for (float& v : sw.kn_w) v += 1.0F;
        }
      }
      if (cfg_.lfm3) {
        const bool layer_is_conv = !cfg_.layer_types.empty() &&
                                   cfg_.layer_types[li] == "conv";
        if (!reader_.ReadF32(p + ".post_operator_norm.weight", H, &sw.post_op_w, error) ||
            !reader_.ReadF32(p + ".post_ffn_norm.weight", H, &sw.post_ffn_w, error) ||
            (!layer_is_conv && (!reader_.ReadF32(p + ".self_attn.q_norm.weight", hd, &sw.qn_w, error) ||
                                !reader_.ReadF32(p + ".self_attn.k_norm.weight", hd, &sw.kn_w, error)))) {
          return false;
        }
      }
      if (is_linear && !cfg_.lfm3) {
        const std::size_t nkh = cfg_.gdn_num_k_heads;
        const std::size_t nvh = cfg_.gdn_num_v_heads;
        const std::size_t kd_g = cfg_.gdn_key_dim;
        const std::size_t vd_g = cfg_.gdn_val_dim;
        const std::size_t qkv_dim = 2 * nkh * kd_g + nvh * vd_g;
        if (!reader_.ReadF32(p + ".linear_attn.conv1d.weight",
                             qkv_dim * cfg_.gdn_conv_kernel, &sw.conv_w, error) ||
            !reader_.ReadF32(p + ".linear_attn.A_log", nvh, &sw.a_log, error) ||
            !reader_.ReadF32(p + ".linear_attn.dt_bias", nvh, &sw.dt_bias, error) ||
            !reader_.ReadF32(p + ".linear_attn.norm.weight", vd_g, &sw.gdn_norm_w, error)) {
          return false;
        }
      }
      sw.loaded = true;
    }
    return true;
  }

  [[nodiscard]] bool InitPrefillLayers(std::string* /*error*/) {
    prefill_layers_.clear();
    prefill_layers_.reserve(cfg_.layers);
    for (std::size_t li = 0; li < cfg_.layers; ++li) {
      prefill_layers_.push_back(std::make_unique<FallbackPrefillLayerOp>(
          li, [](std::size_t, std::span<float>, const PrefillStepContext&,
                 std::span<float>, std::span<float>, std::string*) { return true; }));
    }
    return true;
  }

  [[nodiscard]] bool InitDecodeLayers(std::string* error) {
    decode_layers_.clear();
    decode_layers_.reserve(cfg_.layers);
    const char* no_fused_env = std::getenv("MBUFO_NPU_NO_FUSED");
    const bool no_fused = (no_fused_env != nullptr && no_fused_env[0] == '1');
    const char* req_fused_env = std::getenv("MBUFO_NPU_REQUIRE_FUSED");
    const bool req_fused = (req_fused_env != nullptr && req_fused_env[0] == '1');
    const char* kdir_env = std::getenv("MBUFO_NPU_KERNELS_DIR");
#if defined(_WIN32)
    const std::string kdir = (kdir_env != nullptr && kdir_env[0] != '\0')
                                 ? std::string(kdir_env)
                                 : std::string("C:/mbufo-models/npu-kernels/quant_gemm");
#else
    const std::string kdir = (kdir_env != nullptr && kdir_env[0] != '\0')
                                 ? std::string(kdir_env)
                                 : std::string("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm");
#endif
    for (std::size_t li = 0; li < cfg_.layers; ++li) {
      DecodeLayerSpec spec;
      spec.layer_idx = li;
      spec.hidden = cfg_.hidden;
      spec.inter = cfg_.inter;
      spec.n_heads = cfg_.n_heads;
      spec.n_kv_heads = cfg_.n_kv_heads;
      spec.head_dim = cfg_.head_dim;
      spec.max_seq = cfg_.max_seq;
      spec.rms_eps = cfg_.rms_eps;
      spec.rope_theta = cfg_.rope_theta;
      spec.rotary_factor = cfg_.rotary_factor;
      spec.qk_norm = cfg_.qk_norm;
      spec.qkv_bias = cfg_.qkv_bias;
      spec.attn_output_gate = cfg_.attn_output_gate;
      spec.rms_zero_centered = cfg_.rms_zero_centered;
      spec.has_external_rope = !ext_cs_.empty();
      spec.layer_type = cfg_.layer_types.empty()
                            ? std::string("full_attention")
                            : cfg_.layer_types[li];
      spec.gdn_nkh = cfg_.gdn_num_k_heads;
      spec.gdn_nvh = cfg_.gdn_num_v_heads;
      spec.gdn_kd = cfg_.gdn_key_dim;
      spec.gdn_vd = cfg_.gdn_val_dim;
      spec.gdn_conv_kernel = cfg_.gdn_conv_kernel;
      spec.layers_prefix = cfg_.layers_prefix;

      bool used_fused = false;
      if (!no_fused && !cfg_.lfm3 &&
          FusedDecodeLayerOp::HasCompiledKernel(spec, kdir)) {
        auto fused = std::make_unique<FusedDecodeLayerOp>(spec, engine_, &reader_);
        std::string ferr;
        if (fused->Prepare(&ferr)) {
          decode_layers_.push_back(std::move(fused));
          used_fused = true;
        } else if (req_fused) {
          if (error != nullptr) *error = ferr;
          return false;
        }
      } else if (!no_fused && !cfg_.lfm3 &&
                 FusedGdnDecodeLayerOp::HasCompiledKernel(spec, kdir)) {
        auto fused_gdn =
            std::make_unique<FusedGdnDecodeLayerOp>(spec, engine_, &reader_);
        std::string ferr;
        if (fused_gdn->Prepare(&ferr)) {
          decode_layers_.push_back(std::move(fused_gdn));
          used_fused = true;
        }
      } else if (req_fused && !cfg_.lfm3 &&
                 spec.layer_type == "full_attention") {
        if (error != nullptr) {
          *error = "MBUFO_NPU_REQUIRE_FUSED=1: missing fused kernel for " +
                   FusedDecodeLayerOp::KernelStem(spec);
        }
        return false;
      }
      if (!used_fused) {
        auto fb = std::make_unique<FallbackDecodeLayerOp>(
            li, FallbackDecodeLayerOp::StepFn{});
        decode_layers_.push_back(std::move(fb));
      }
    }
    return true;
  }

  std::vector<float> gdn_conv_;
  struct LayerSmallWeights {
    std::vector<float> in_w, post_w, qn_w, kn_w;
    std::vector<float> post_op_w, post_ffn_w;
    std::vector<float> conv_w, a_log, dt_bias, gdn_norm_w;
    bool loaded = false;
  };
  std::vector<LayerSmallWeights> layer_small_w_;
  std::vector<std::unique_ptr<IDecodeLayerOp>> decode_layers_;
  std::unique_ptr<hrx::bo> shared_x_bo_;
  std::vector<std::unique_ptr<IPrefillLayerOp>> prefill_layers_;
};

}  // namespace mbufo::core::npu
