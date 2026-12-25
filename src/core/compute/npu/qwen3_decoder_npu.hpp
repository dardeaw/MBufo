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
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "src/core/compute/kv_cache/gqa_kv_cache.hpp"
#include "src/core/compute/npu/npu_blocked_kv_attn.hpp"
#include "src/core/compute/npu/npu_decode_layer.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_q8_rows.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_lm_head.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_row_q8_head.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"
#include "src/core/compute/npu/npu_snapshot.hpp"
#include "src/core/engine/continuation_contract.hpp"
#include "src/core/platform/os_info.hpp"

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
  bool fused_decode{true};  ///< use the fused NPU decode layers when compiled
  bool cache_weights = false;
  /// Off for a text encoder: it only reads prompts, so it needs neither decode
  /// layers nor the int8 host copy.
  bool decodes = true;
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

/// The Qwen3-4B text encoder of FLUX.2-klein and Z-Image-Turbo (the same
/// weights in both).
[[nodiscard]] inline Qwen3NpuDecoderConfig Qwen3TextEncoderConfig() {
  Qwen3NpuDecoderConfig c;
  c.layers_prefix = "model.layers";
  c.norm_key = "model.norm.weight";
  c.layers = 36;
  c.hidden = 2560;
  c.inter = 9728;
  c.n_heads = 32;
  c.n_kv_heads = 8;
  c.head_dim = 128;
  c.decodes = false;
  return c;
}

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

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f"))) inline void RmsNormRowAvx512(
    const float* x, const float* w, std::size_t dim, float eps, float* y) {
  __m512 a0 = _mm512_setzero_ps();
  __m512 a1 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 32u <= dim; i += 32u) {
    const __m512 v0 = _mm512_loadu_ps(x + i);
    const __m512 v1 = _mm512_loadu_ps(x + i + 16u);
    a0 = _mm512_fmadd_ps(v0, v0, a0);
    a1 = _mm512_fmadd_ps(v1, v1, a1);
  }
  float ss = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
  for (; i < dim; ++i) ss += x[i] * x[i];
  const float inv = 1.0F / std::sqrt(ss / static_cast<float>(dim) + eps);
  const __m512 vinv = _mm512_set1_ps(inv);
  i = 0;
  for (; i + 16u <= dim; i += 16u) {
    const __m512 vx = _mm512_loadu_ps(x + i);
    const __m512 vw = _mm512_loadu_ps(w + i);
    _mm512_storeu_ps(y + i, _mm512_mul_ps(_mm512_mul_ps(vx, vinv), vw));
  }
  for (; i < dim; ++i) y[i] = x[i] * inv * w[i];
}
#endif

inline void RmsNormRow(const float* x, const float* w, std::size_t dim,
                       float eps, float* y) {
#if defined(__x86_64__) || defined(_M_X64)
  if ((dim % 16u) == 0 && __builtin_cpu_supports("avx512f")) {
    RmsNormRowAvx512(x, w, dim, eps, y);
    return;
  }
#endif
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
__attribute__((target("avx512f,fma"))) inline void GdnQkScaleAvx512(
    const float* q_h, const float* k_h, float* q_scale_out, float* inv_k_out) {
  __m512 aq = _mm512_setzero_ps(), ak = _mm512_setzero_ps();
  for (int i = 0; i < 128; i += 16) {
    __m512 vq = _mm512_loadu_ps(q_h + i);
    __m512 vk = _mm512_loadu_ps(k_h + i);
    aq = _mm512_fmadd_ps(vq, vq, aq);
    ak = _mm512_fmadd_ps(vk, vk, ak);
  }
  const float q_ss = _mm512_reduce_add_ps(aq);
  const float k_ss = _mm512_reduce_add_ps(ak);
  *q_scale_out = (1.0F / std::sqrt(128.0F)) / std::sqrt(q_ss + 1.0e-6F);
  *inv_k_out = 1.0F / std::sqrt(k_ss + 1.0e-6F);
}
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
#endif


template <class Fn>
inline void RunGdnHeadLoop(std::size_t n_heads, Fn&& fn, bool parallel = true) {
  if (parallel && n_heads >= 4) {
    PoolFor(n_heads, [&](std::size_t h0, std::size_t h1) {
      for (std::size_t h = h0; h < h1; ++h) fn(h);
    }, 1);
    return;
  }
  for (std::size_t h = 0; h < n_heads; ++h) fn(h);
}

__attribute__((target("avx512f,fma"))) inline __m512 FastExpNegAvx512(__m512 x) {
  // Compute exp(-x) via range reduction: -x = k * ln2 + r, |r| <= ln2/2.
  const __m512 v_neg = _mm512_sub_ps(_mm512_setzero_ps(), x);
  const __m512 v_clamped = _mm512_min_ps(_mm512_max_ps(v_neg, _mm512_set1_ps(-88.0F)), _mm512_set1_ps(88.0F));
  const __m512 v_log2e = _mm512_set1_ps(1.4426950408889634F);
  const __m512 v_k = _mm512_roundscale_ps(_mm512_mul_ps(v_clamped, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125F);
  const __m512 v_ln2_lo = _mm512_set1_ps(1.4286068203094172e-6F);
  __m512 r = _mm512_fnmadd_ps(v_k, v_ln2_hi, v_clamped);
  r = _mm512_fnmadd_ps(v_k, v_ln2_lo, r);
  // Degree-5 minimax polynomial for exp(r) on [-ln2/2, ln2/2]
  __m512 p = _mm512_set1_ps(0.008333333767950535F);
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666679084301F));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.1666666716337204F));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5F));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0F));
  p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0F));
  const __m512i ki = _mm512_cvtps_epi32(v_k);
  const __m512i pow2k = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
  return _mm512_mul_ps(p, _mm512_castsi512_ps(pow2k));
}

__attribute__((target("avx512f,fma"))) inline __m512 FastSiluAvx512(__m512 x) {
  const __m512 en = FastExpNegAvx512(x);
  const __m512 denom = _mm512_add_ps(_mm512_set1_ps(1.0F), en);
  return _mm512_div_ps(x, denom);
}

__attribute__((target("avx512f,fma"))) inline void SiluMulOutAvx512(
    const float* __restrict gr, const float* __restrict ur,
    float* __restrict dst, std::size_t n) {
  for (std::size_t c = 0; c < n; c += 16u) {
    const __m512 vg = _mm512_loadu_ps(gr + c);
    const __m512 vu = _mm512_loadu_ps(ur + c);
    _mm512_storeu_ps(dst + c, _mm512_mul_ps(FastSiluAvx512(vg), vu));
  }
}

__attribute__((target("avx512f,fma"))) inline void GatedRmsNormRowAvx512(
    float* __restrict row, const float* __restrict zrow,
    const float* __restrict norm_w, std::size_t n, float eps) {
  __m512 acc = _mm512_setzero_ps();
  for (std::size_t c = 0; c < n; c += 16) {
    __m512 vr = _mm512_loadu_ps(row + c);
    acc = _mm512_fmadd_ps(vr, vr, acc);
  }
  const float inv = 1.0F / std::sqrt(_mm512_reduce_add_ps(acc) / static_cast<float>(n) + eps);
  const __m512 vinv = _mm512_set1_ps(inv);
  for (std::size_t c = 0; c < n; c += 16) {
    __m512 vr = _mm512_loadu_ps(row + c);
    __m512 vw = _mm512_loadu_ps(norm_w + c);
    __m512 vz = _mm512_loadu_ps(zrow + c);
    __m512 vs = FastSiluAvx512(vz);
    __m512 out = _mm512_mul_ps(_mm512_mul_ps(vr, vinv), _mm512_mul_ps(vw, vs));
    _mm512_storeu_ps(row + c, out);
  }
}

__attribute__((target("avx512f,fma"))) inline void CausalConv1dK4ChunkAvx512(
    const float* __restrict qkv_all, float* __restrict qkv_conv,
    const float* __restrict conv_w, float* __restrict conv_state,
    std::size_t T, std::size_t qkv_dim, std::size_t c0, std::size_t c1) {
  for (std::size_t c = c0; c < c1; c += 16) {
    if (c + 16 > c1) {
      for (std::size_t t = 0; t < T; ++t) {
        const float* qrow = qkv_all + t * qkv_dim;
        float* out_row = qkv_conv + t * qkv_dim;
        for (std::size_t cc = c; cc < c1; ++cc) {
          float* cs = conv_state + cc * 3u;
          const float x_c = qrow[cc];
          const float dot = cs[0] * conv_w[cc * 4u + 0u] +
                            cs[1] * conv_w[cc * 4u + 1u] +
                            cs[2] * conv_w[cc * 4u + 2u] +
                            x_c * conv_w[cc * 4u + 3u];
          out_row[cc] = dot / (1.0F + std::exp(-dot));
          cs[0] = cs[1];
          cs[1] = cs[2];
          cs[2] = x_c;
        }
      }
      break;
    }
    alignas(64) float w0[16], w1[16], w2[16], w3[16], s0[16], s1[16], s2[16];
    for (int k = 0; k < 16; ++k) {
      const std::size_t cc = c + static_cast<std::size_t>(k);
      w0[k] = conv_w[cc * 4u + 0u];
      w1[k] = conv_w[cc * 4u + 1u];
      w2[k] = conv_w[cc * 4u + 2u];
      w3[k] = conv_w[cc * 4u + 3u];
      s0[k] = conv_state[cc * 3u + 0u];
      s1[k] = conv_state[cc * 3u + 1u];
      s2[k] = conv_state[cc * 3u + 2u];
    }
    const __m512 vw0 = _mm512_load_ps(w0);
    const __m512 vw1 = _mm512_load_ps(w1);
    const __m512 vw2 = _mm512_load_ps(w2);
    const __m512 vw3 = _mm512_load_ps(w3);
    __m512 vs0 = _mm512_load_ps(s0);
    __m512 vs1 = _mm512_load_ps(s1);
    __m512 vs2 = _mm512_load_ps(s2);
    for (std::size_t t = 0; t < T; ++t) {
      const __m512 vx = _mm512_loadu_ps(qkv_all + t * qkv_dim + c);
      __m512 dot = _mm512_mul_ps(vs0, vw0);
      dot = _mm512_fmadd_ps(vs1, vw1, dot);
      dot = _mm512_fmadd_ps(vs2, vw2, dot);
      dot = _mm512_fmadd_ps(vx, vw3, dot);
      _mm512_storeu_ps(qkv_conv + t * qkv_dim + c, FastSiluAvx512(dot));
      vs0 = vs1;
      vs1 = vs2;
      vs2 = vx;
    }
    _mm512_store_ps(s0, vs0);
    _mm512_store_ps(s1, vs1);
    _mm512_store_ps(s2, vs2);
    for (int k = 0; k < 16; ++k) {
      const std::size_t cc = c + static_cast<std::size_t>(k);
      conv_state[cc * 3u + 0u] = s0[k];
      conv_state[cc * 3u + 1u] = s1[k];
      conv_state[cc * 3u + 2u] = s2[k];
    }
  }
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
  // Heads have independent states, so iterating heads outermost is
  // mathematically identical to the t-outer original. One token is worth
  // splitting too: its states are megabytes per layer.
  RunGdnHeadLoop(num_v_heads, [&](std::size_t h) {
    const std::size_t kh = h * num_k_heads / num_v_heads;
    float* s_mat = state + h * val_dim * key_dim;
    const float a_exp = std::exp(a_log[h]);
    const float dt_b = dt_bias[h];
    for (std::size_t t = 0; t < T; ++t) {
      const float* row = qkv_conv + t * stride;
      const float* q_h = row + kh * key_dim;
      const float* k_h = row + q_dim + kh * key_dim;
      const float* v_h = row + 2 * q_dim + h * val_dim;
      const float biased = a_proj[t * num_v_heads + h] + dt_b;
      const float softplus =
          biased > 20.0F ? biased : std::log1p(std::exp(biased));
      const float decay = std::exp(-a_exp * softplus);
      const float beta =
          1.0F / (1.0F + std::exp(-beta_proj[t * num_v_heads + h]));
      float* o_h = out + t * v_dim + h * val_dim;
#if defined(__x86_64__) || defined(_M_X64)
      if (key_dim == 128 && val_dim == 128) {
        float q_scale = 0.0F, inv_k = 0.0F;
        GdnQkScaleAvx512(q_h, k_h, &q_scale, &inv_k);
        GdnHeadStep128Avx512(q_h, k_h, v_h, decay, beta, q_scale, inv_k, s_mat, o_h);
        continue;
      }
#endif
      double q_ss = 0.0, k_ss = 0.0;
      for (std::size_t i = 0; i < key_dim; ++i) {
        q_ss += (double)q_h[i] * (double)q_h[i];
        k_ss += (double)k_h[i] * (double)k_h[i];
      }
      const float q_scale =
          (1.0F / std::sqrt((float)key_dim)) / (float)std::sqrt(q_ss + 1e-6);
      const float inv_k = 1.0F / (float)std::sqrt(k_ss + 1e-6);
      for (std::size_t i = 0; i < val_dim * key_dim; ++i) {
        s_mat[i] *= decay;
      }
      // u = S @ k_hat; delta = beta * (v - u); S += delta (x) k_hat; o = S @
      // q_hat
      for (std::size_t j = 0; j < val_dim; ++j) {
        const float* s_row = s_mat + j * key_dim;
        float u = 0.0F;
        for (std::size_t i = 0; i < key_dim; ++i) {
          u += s_row[i] * (k_h[i] * inv_k);
        }
        const float d = (v_h[j] - u) * beta;
        for (std::size_t i = 0; i < key_dim; ++i) {
          s_mat[j * key_dim + i] += d * (k_h[i] * inv_k);
        }
      }
      for (std::size_t j = 0; j < val_dim; ++j) {
        const float* s_row = s_mat + j * key_dim;
        float o = 0.0F;
        for (std::size_t i = 0; i < key_dim; ++i) {
          o += s_row[i] * (q_h[i] * q_scale);
        }
        o_h[j] = o;
      }
    }
  });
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

/// Everything the decoder remembers about one text. The decoder holds one of
/// these; others wait outside it (Detach / Attach) or advance together in
/// DecodeStepBatch.
struct Qwen3NpuDecoderState {
  kv::GqaKvCache kv_;
  blocked_attn::BlockedKvCache blocked_kv_;
  std::size_t pos_ = 0;
  // M-RoPE tables of this text, indexed by cache position.
  std::vector<float> ext_cs_, ext_sn_;
  std::size_t ext_rows_ = 0;
  // Gated DeltaNet recurrent state (hybrid layers only), reset on prefill.
  std::vector<float> gdn_state_, gdn_conv_;
  // LFM3 short-conv rolling state [layers, kernel-1, hidden], reset on prefill.
  std::vector<float> lfm_conv_state_;
};

class Qwen3NpuDecoder : private Qwen3NpuDecoderState {
public:
  /// Texts one DecodeStepBatch takes: they share each pass over the weights.
  static constexpr std::size_t kBatchRows = HostQ8Rows::kHostRows;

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
    mode_ = mode;
    cfg_ = config;
    static_cast<Qwen3NpuDecoderState&>(*this) = EmptyState();
    synced_pos_ = 0;
    if (!reader_.ReadF32(cfg_.norm_key, cfg_.hidden, &final_norm_w_, error)) {
      return false;
    }
    if (cfg_.rms_zero_centered) {
      for (float& v : final_norm_w_)
        v += 1.0F;
    }
    pos_ = 0;
    if (!InitDecodeLayers(error)) {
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

  /// Enables/disables the runtime compressed blocked-KV cache for non-fused
  /// CPU attention layers (`q8_blocked`, `q8_rot`, `k8v4`, `k8v4_rot`,
  /// `q4_blocked`, `q4_rot`). Fused `.xclbin` decode layers keep device KV BOs
  /// synced from FP32 `kv_`, so we skip maintaining a duplicate runtime
  /// blocked cache there (snapshots still compress with the requested format).
  void SetRuntimeKvFormat(SnapshotKvFormat fmt) {
    const SnapshotKvFormat eff =
        FusedLayerCount() > 0u ? SnapshotKvFormat::kF32 : fmt;
    if (blocked_kv_.format() == eff &&
        (eff == SnapshotKvFormat::kF32 || blocked_kv_.active())) {
      return;
    }
    blocked_kv_.Reset(eff, cfg_.layers, cfg_.n_kv_heads, cfg_.head_dim,
                      cfg_.max_seq);
    if (blocked_kv_.active() && kv_.filled() > 0u) {
      const std::size_t filled = kv_.filled();
      for (std::size_t li = 0u; li < cfg_.layers; ++li) {
        blocked_kv_.WriteRows(li, 0u, kv_.K(li), kv_.V(li), filled);
      }
      blocked_kv_.SetFilled(filled);
    }
  }

  [[nodiscard]] SnapshotKvFormat runtime_kv_format() const noexcept {
    return blocked_kv_.active() ? blocked_kv_.format() : SnapshotKvFormat::kF32;
  }

  /// Switches packed-weight retention for prefill-only use. Turning it off
  /// frees the retained matrices; later prefills stream them again.
  void SetCacheWeights(bool on) {
    cfg_.cache_weights = on;
    if (!on) {
      wcache_.clear();
      host_rows_.clear();
    }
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
    blocked_kv_.Clear();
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
    synced_pos_ = pos_ = T;
    last_hidden->assign(h.end() - cfg_.hidden, h.end());
    return true;
  }

  /// Incremental prefill appending `T_new` hidden rows at current `pos()`.
  /// Preserves existing KV cache rows `[0, pos_)`, GDN recurrent/conv states,
  /// and LFM3 short-conv rolling state. Syncs all fused decode layers' device
  /// KV BOs to `[0, pos_ + T_new)`.
  [[nodiscard]] bool PrefillAppend(std::span<const float> hidden_rows,
                                   std::size_t T_new,
                                   std::vector<float>* last_hidden,
                                   double* npu_ms = nullptr,
                                   std::string* error = nullptr) {
    if (T_new == 0 || hidden_rows.size() < T_new * cfg_.hidden) {
      if (error != nullptr) *error = "bad prefill append input";
      return false;
    }
    if (pos_ + T_new > cfg_.max_seq) {
      if (error != nullptr) *error = "prefill append exceeds max_seq";
      return false;
    }
    if (pos_ == 0) {
      return Prefill(hidden_rows, T_new, last_hidden, npu_ms, error);
    }
    std::vector<float> h(hidden_rows.begin(),
                         hidden_rows.begin() + T_new * cfg_.hidden);
    if (!RunLayers(&h, T_new, pos_, true, npu_ms, error)) return false;
    for (auto& op : decode_layers_) {
      if (op && op->kind() != DecodeLayerKind::kFallback) {
        if (!op->SyncKvFromHost(kv_, kv_.filled(), error)) return false;
      }
    }
    synced_pos_ = pos_ += T_new;
    last_hidden->assign(h.end() - cfg_.hidden, h.end());
    return true;
  }

  /// Captures a compact snapshot at the current exact token boundary `pos_`.
  /// Must be called right after Prefill() / PrefillAppend() (before fused
  /// decode overwrites device-only KV).
  [[nodiscard]] std::shared_ptr<Qwen3NpuSnapshot> CaptureSnapshot(
      const std::string& compat_id,
      SnapshotKvFormat kv_format = SnapshotKvFormat::kQ8Blocked,
      std::span<const float> last_hidden = {}) const {
    auto snap = std::make_shared<Qwen3NpuSnapshot>();
    snap->compat_id = compat_id;
    snap->pos = pos_;
    snap->layers = cfg_.layers;
    snap->kv_heads = cfg_.n_kv_heads;
    snap->head_dim = cfg_.head_dim;
    snap->kv_format = kv_format;
    if (blocked_kv_.active() && blocked_kv_.format() == kv_format &&
        blocked_kv_.filled() >= pos_ &&
        FusedLayerCount() == 0u &&
        blocked_kv_.ExportToSnapshot(snap.get())) {
      // Zero-copy snapshot export straight from the active blocked KV cache!
    } else {
      const std::size_t k_layer_bytes = pos_ * snap->kv_k_row_bytes();
      const std::size_t v_layer_bytes = pos_ * snap->kv_v_row_bytes();
      snap->kv_k.resize(cfg_.layers * k_layer_bytes);
      snap->kv_v.resize(cfg_.layers * v_layer_bytes);
      for (std::size_t li = 0; li < cfg_.layers; ++li) {
        snap->PackKvLayer(li, kv_.K(li), kv_.V(li));
      }
    }
    snap->gdn_state = gdn_state_;
    snap->gdn_conv = gdn_conv_;
    snap->lfm_conv_state = lfm_conv_state_;
    if (!last_hidden.empty()) {
      snap->last_hidden.assign(last_hidden.begin(), last_hidden.end());
    }
    return snap;
  }

  /// Restores decoder state from a validated snapshot and resyncs every fused
  /// decode layer's device KV BO and GDN upload position.
  [[nodiscard]] bool RestoreSnapshot(const Qwen3NpuSnapshot& snap,
                                     std::string* error = nullptr) {
    if (!snap.valid_layout() || snap.layers != cfg_.layers ||
        snap.kv_heads != cfg_.n_kv_heads || snap.head_dim != cfg_.head_dim) {
      if (error != nullptr) *error = "snapshot geometry mismatch";
      return false;
    }
    if (snap.pos > cfg_.max_seq) {
      if (error != nullptr) *error = "snapshot pos exceeds max_seq";
      return false;
    }
    kv_.Clear();
    kv_.Reserve(snap.pos, cfg_.max_seq);
    const bool zero_copy_blocked =
        blocked_kv_.active() && blocked_kv_.format() == snap.kv_format &&
        FusedLayerCount() == 0u && blocked_kv_.ImportFromSnapshot(snap);
    if (!zero_copy_blocked) {
      for (std::size_t li = 0; li < cfg_.layers; ++li) {
        snap.UnpackKvLayer(li, kv_.KMut(li), kv_.VMut(li));
      }
      if (blocked_kv_.active()) {
        if (!blocked_kv_.ImportFromSnapshot(snap)) {
          for (std::size_t li = 0; li < cfg_.layers; ++li) {
            blocked_kv_.WriteRows(li, 0u, kv_.K(li), kv_.V(li), snap.pos);
          }
          blocked_kv_.SetFilled(snap.pos);
        }
      }
    }
    kv_.SetFilled(snap.pos);
    gdn_state_ = snap.gdn_state;
    gdn_conv_ = snap.gdn_conv;
    lfm_conv_state_ = snap.lfm_conv_state;
    synced_pos_ = pos_ = snap.pos;
    for (auto& op : decode_layers_) {
      if (!op) continue;
      if (op->kind() == DecodeLayerKind::kFusedFullAttn) {
        if (!op->SyncKvFromHost(kv_, kv_.filled(), error)) return false;
      } else if (op->kind() == DecodeLayerKind::kFusedGdn) {
        static_cast<FusedGdnDecodeLayerOp*>(op.get())->InvalidateDeviceState();
      }
    }
    return true;
  }

  /// Continuation contract declaration matching `continuation_contract.hpp`.
  [[nodiscard]] static mbufo::core::engine::ContinuationDeclaration
  Continuation() {
    return {
        mbufo::core::engine::ContinuationFeature::Yes(),  // snapshot
        mbufo::core::engine::ContinuationFeature::Yes(),  // runner_prefix_reuse
        mbufo::core::engine::ContinuationFeature::Yes(),  // component_cache (via NpuPrefixCache + ResourceLedger + disk)
    };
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

  /// PrefillFull with the final norm applied to every row.
  [[nodiscard]] bool Encode(std::span<const float> hidden_rows, std::size_t T,
                            std::vector<float>* normed_rows,
                            double* npu_ms = nullptr,
                            std::string* error = nullptr) {
    std::vector<float> raw, row;
    if (!PrefillFull(hidden_rows, T, &raw, npu_ms, error))
      return false;
    const std::size_t H = cfg_.hidden;
    normed_rows->resize(T * H);
    for (std::size_t t = 0; t < T; ++t) {
      NormLastHidden({raw.data() + t * H, H}, &row);
      std::copy(row.begin(), row.end(), normed_rows->data() + t * H);
    }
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
    // Deferred window: only when ALL decode layers are fused (fallback layers
    // such as LFM3/InternVL/GOT-OCR2 call RunKernelSync and immediately read
    // output BOs on the host; deferring them reads stale memory / garbles).
    HrxSession* sess = (engine_ && engine_->ready()) ? engine_->session() : nullptr;
    bool all_fused = !decode_layers_.empty();
    for (const auto& dl : decode_layers_) {
      if (!dl || dl->kind() == DecodeLayerKind::kFallback) {
        all_fused = false;
        break;
      }
    }
    const bool defer_win = sess != nullptr &&
        std::getenv("MBUFO_NPU_NO_DEFER_SYNC") == nullptr && all_fused;
    if (defer_win) sess->SetDeferred(true);
    bool ok = RunLayers(&h, 1, pos_, false, npu_ms, error);
    if (defer_win) {
      sess->SetDeferred(false);
      if (ok && !sess->FlushPending(error)) ok = false;
    }
    if (!ok)
      return false;
    ++pos_;
    *next_hidden = std::move(h);
    return true;
  }

  /// Takes the current text out of the decoder, device copies included, and
  /// leaves it empty.
  [[nodiscard]] bool Detach(Qwen3NpuDecoderState* out, std::string* error) {
    if (pos_ > synced_pos_) {
      const std::size_t gdn = gdn_state_.size() / cfg_.layers;
      const std::size_t conv = gdn_conv_.size() / cfg_.layers;
      for (std::size_t li = 0; li < decode_layers_.size(); ++li)
        if (decode_layers_[li] &&
            !decode_layers_[li]->SyncToHost(
                &kv_, synced_pos_, pos_, gdn_state_.data() + li * gdn,
                gdn_conv_.data() + li * conv, error))
          return false;
    }
    *out = std::move(static_cast<Qwen3NpuDecoderState&>(*this));
    static_cast<Qwen3NpuDecoderState&>(*this) = EmptyState();
    synced_pos_ = 0;
    return true;
  }

  /// Continues a text taken out earlier; the decoder's own is dropped.
  [[nodiscard]] bool Attach(Qwen3NpuDecoderState&& in, std::string* error) {
    static_cast<Qwen3NpuDecoderState&>(*this) = std::move(in);
    synced_pos_ = pos_;
    for (auto& op : decode_layers_)
      if (op && !op->SyncKvFromHost(kv_, kv_.filled(), error))
        return false;
    return true;
  }

  /// One token for each of up to kBatchRows detached texts. `rows` holds their
  /// input embeddings [texts, hidden] and receives the final-layer rows. A
  /// text's result does not depend on the others.
  [[nodiscard]] bool DecodeStepBatch(
      std::span<Qwen3NpuDecoderState* const> texts, std::vector<float>* rows,
      double* npu_ms, std::string* error) {
    if (texts.empty() || texts.size() > kBatchRows ||
        rows->size() != texts.size() * cfg_.hidden) {
      if (error != nullptr)
        *error = "bad decode batch";
      return false;
    }
    for (const auto* t : texts)
      if (t->pos_ >= cfg_.max_seq) {
        if (error != nullptr)
          *error = "decode exceeds max_seq";
        return false;
      }
    // Models with fused single-token layers have no int8 host copy yet. It
    // makes a batch about twice as fast as the NPU matrices, if it fits.
    if (FusedLayerCount() > 0 && host_rows_.empty())
      host_batch_ = HostCopyFits();
    batch_ = texts;
    const bool ok = RunLayers(rows, texts.size(), 0, false, npu_ms, error);
    batch_ = {};
    if (ok)
      for (auto* t : texts)
        ++t->pos_;
    return ok;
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
                    std::getenv("NPU_DEC_FORCE1024") != nullptr))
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

  /// Greedy top-1 of several hidden rows [rows, hidden] in one pass over the
  /// host int8 head where that is the head in use.
  [[nodiscard]] bool LogitsTop1Rows(std::span<const float> hidden,
                                    std::size_t rows,
                                    std::span<const float> head_table,
                                    std::size_t vocab, std::uint32_t* top1,
                                    double* npu_ms, std::string* error) {
    const std::size_t H = cfg_.hidden;
    // The first row builds the head, and picks the tier.
    if (!LogitsTop1(hidden.first(H), head_table, vocab, top1, npu_ms, error))
      return false;
    if (rows == 1)
      return true;
    const auto it = rowq8_cache_.find(HeadKey("rowq8@", head_table, vocab));
    if (it == rowq8_cache_.end()) {
      for (std::size_t r = 1; r < rows; ++r)
        if (!LogitsTop1(hidden.subspan(r * H, H), head_table, vocab, top1 + r,
                        npu_ms, error))
          return false;
      return true;
    }
    std::vector<float> normed(rows * H);
    for (std::size_t r = 0; r < rows; ++r)
      qwen3_detail::RmsNormRow(hidden.data() + r * H, final_norm_w_.data(), H,
                               cfg_.rms_eps, normed.data() + r * H);
    it->second.ArgmaxRows(normed.data(), rows, top1);
    return true;
  }

  /// Greedy top-1 over a caller-owned head table.
  [[nodiscard]] bool LogitsTop1(std::span<const float> hidden,
                                std::span<const float> head_table,
                                std::size_t vocab, std::uint32_t* top1,
                                double* npu_ms = nullptr,
                                std::string* error = nullptr) {
    // Measured on Strix Halo (.55): CPU Q8 HostLmHead beats NpuLmHeadOp by
    // +5.0 tok/s on Qwen3.5-2B (34.8 vs 29.7 tok/s, zero xclbin switch) and
    // avoids the Qwen3.5-4B ERT_CMD_CHAIN error on request 2. Opt in to the
    // device lm_head kernel via MBUFO_NPU_USE_DEV_LM_HEAD=1 for A/B.
    static const bool use_dev_lm_head =
        std::getenv("MBUFO_NPU_USE_DEV_LM_HEAD") != nullptr &&
        std::getenv("MBUFO_NPU_NO_LM_HEAD") == nullptr;
    if (cfg_.cache_weights && use_dev_lm_head &&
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
    static const bool q4_head_env =
        std::getenv("MBUFO_NPU_Q4_HEAD") != nullptr &&
        std::getenv("MBUFO_NPU_Q4_HEAD")[0] != '0';
    if (cfg_.cache_weights && q4_head_env && (q8_head_ok || q8_head_forced) &&
        (cfg_.hidden % HostLmHeadQ4::kGroup) == 0) {
      const std::string key4 =
          "rowq4@" +
          std::to_string(reinterpret_cast<std::uintptr_t>(head_table.data())) +
          ":" + std::to_string(vocab);
      auto it4 = rowq4_cache_.find(key4);
      if (it4 == rowq4_cache_.end()) {
        HostLmHeadQ4 q4;
        if (q4.Build(head_table.data(), vocab, cfg_.hidden)) {
          it4 = rowq4_cache_.emplace(key4, std::move(q4)).first;
        }
      }
      if (it4 != rowq4_cache_.end()) {
        *top1 = it4->second.Argmax(normed.data());
        return true;
      }
    }
    if (cfg_.cache_weights && (q8_head_ok || q8_head_forced)) {
      const std::string key = HeadKey("rowq8@", head_table, vocab);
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

  /// Full [vocab] logits using the same tiered host LM-head cache as
  /// LogitsTop1 (Q4 G=64 when MBUFO_NPU_Q4_HEAD=1 -> Q8 HostLmHead -> FP32
  /// HeadLogits). Used by shared sampling / JSON schema constraints.
  [[nodiscard]] bool ComputeLogits(std::span<const float> hidden,
                                   std::span<const float> head_table,
                                   std::size_t vocab,
                                   std::vector<float>* logits,
                                   double* npu_ms = nullptr,
                                   std::string* error = nullptr) {
    if (hidden.size() < cfg_.hidden ||
        head_table.size() < vocab * cfg_.hidden || logits == nullptr) {
      if (error != nullptr) *error = "bad ComputeLogits input";
      return false;
    }
    std::vector<float> normed;
    NormLastHidden(hidden, &normed);
    const bool q8_head_ok =
        cfg_.q8_head_fallback &&
        std::getenv("MBUFO_NPU_FP32_HEAD") == nullptr;
    const bool q8_head_forced =
        std::getenv("MBUFO_NPU_Q8_HEAD") != nullptr &&
        std::getenv("MBUFO_NPU_FP32_HEAD") == nullptr;
    static const bool q4_head_env =
        std::getenv("MBUFO_NPU_Q4_HEAD") != nullptr &&
        std::getenv("MBUFO_NPU_Q4_HEAD")[0] != '0';
    logits->resize(vocab);
    if (cfg_.cache_weights && q4_head_env && (q8_head_ok || q8_head_forced) &&
        (cfg_.hidden % HostLmHeadQ4::kGroup) == 0) {
      const std::string key4 =
          "rowq4@" +
          std::to_string(reinterpret_cast<std::uintptr_t>(head_table.data())) +
          ":" + std::to_string(vocab);
      auto it4 = rowq4_cache_.find(key4);
      if (it4 == rowq4_cache_.end()) {
        HostLmHeadQ4 q4;
        if (q4.Build(head_table.data(), vocab, cfg_.hidden)) {
          it4 = rowq4_cache_.emplace(key4, std::move(q4)).first;
        }
      }
      if (it4 != rowq4_cache_.end()) {
        it4->second.Logits(normed.data(), logits->data());
        return true;
      }
    }
    if (cfg_.cache_weights && (q8_head_ok || q8_head_forced)) {
      const std::string key = HeadKey("rowq8@", head_table, vocab);
      auto it = rowq8_cache_.find(key);
      if (it == rowq8_cache_.end()) {
        RowQ8Head q8;
        if (q8.Build(head_table.data(), vocab, cfg_.hidden)) {
          it = rowq8_cache_.emplace(key, std::move(q8)).first;
        }
      }
      if (it != rowq8_cache_.end()) {
        it->second.Logits(normed.data(), logits->data());
        return true;
      }
    }
    return HeadLogits(normed, head_table, vocab, logits, npu_ms, error);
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
  static std::string HeadKey(const char* kind, std::span<const float> table,
                             std::size_t vocab) {
    return kind +
           std::to_string(reinterpret_cast<std::uintptr_t>(table.data())) +
           ":" + std::to_string(vocab);
  }
  [[nodiscard]] Qwen3NpuDecoderState EmptyState() const {
    Qwen3NpuDecoderState s;
    s.kv_ = kv::GqaKvCache(
        kv::GqaKvConfig{cfg_.layers, cfg_.n_kv_heads, cfg_.head_dim, 0});
    return s;
  }
  /// The text that row t of a decode step belongs to.
  Qwen3NpuDecoderState& TextOf(std::size_t t) {
    return batch_.empty() ? *this : *batch_[t];
  }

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
  [[nodiscard]] bool FfnGateUpSwiglu(const std::string& gate_w,
                                     const std::string& up_w,
                                     std::span<const float> x, std::size_t M,
                                     std::size_t F, std::size_t K,
                                     std::vector<float>* gate_out,
                                     bool fast_host, double* npu_ms,
                                     std::string* error) {
    const double tl0 = qwen3_detail::NowMs();
    struct LinTimer {
      double t0;
      ~LinTimer() { qwen3_detail::g_prof[1] += qwen3_detail::NowMs() - t0; }
    } lin_timer{tl0};
    if (UseHostRows(M)) {
      std::vector<float> up(M * F);
      gate_out->resize(M * F);
      if (!HostLinear(gate_w, x.data(), M, F, K, gate_out->data(), npu_ms,
                      error) ||
          !HostLinear(up_w, x.data(), M, F, K, up.data(), npu_ms, error))
        return false;
      for (std::size_t i = 0; i < M * F; ++i)
        (*gate_out)[i] = qwen3_detail::SiluLocal((*gate_out)[i]) * up[i];
      return true;
    }
    const std::size_t Nsum = 2u * F;
    const std::array<std::string, 2> names{gate_w, up_w};
    const std::array<std::size_t, 2> rows{F, F};
    QuantWeightMatrix local;
    const QuantWeightMatrix* qm =
        PackedRows(gate_w + "+fused2", names, rows, K, false, &local, error);
    if (qm == nullptr)
      return false;
    std::vector<float> y(M * Nsum);
    if (!GemmShared(names, rows, x.data(), M, *qm, Nsum, K, y.data(), npu_ms,
                    error))
      return false;
    gate_out->resize(M * F);
    PoolFor(
        M,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            const float* gr = y.data() + r * Nsum;
            const float* ur = gr + F;
            float* dst = gate_out->data() + r * F;
#if defined(__x86_64__) || defined(_M_X64)
            if (fast_host && (F % 16u) == 0u) {
              qwen3_detail::SiluMulOutAvx512(gr, ur, dst, F);
              continue;
            }
#endif
            for (std::size_t c = 0; c < F; ++c) {
              dst[c] = qwen3_detail::SiluLocal(gr[c]) * ur[c];
            }
          }
        },
        8);
    return true;
  }

  [[nodiscard]] bool LinearMulti(const std::vector<std::string>& names,
                                 const std::vector<std::size_t>& Ns,
                                 std::span<const float> x, std::size_t M,
                                 std::size_t K,
                                 const std::vector<std::vector<float>*>& outs,
                                 double* npu_ms, std::string* error) {
    const double tl0 = qwen3_detail::NowMs();
    struct LinTimer {
      double t0;
      ~LinTimer() { qwen3_detail::g_prof[1] += qwen3_detail::NowMs() - t0; }
    } lin_timer{tl0};
    if (UseHostRows(M)) {
      for (std::size_t i = 0; i < names.size(); ++i) {
        outs[i]->resize(M * Ns[i]);
        if (!HostLinear(names[i], x.data(), M, Ns[i], K, outs[i]->data(),
                        npu_ms, error))
          return false;
      }
      return true;
    }
    std::size_t Nsum = 0;
    for (auto n : Ns)
      Nsum += n;
    QuantWeightMatrix local;
    const QuantWeightMatrix* qm =
        PackedRows(names[0] + "+fused" + std::to_string(names.size()), names,
                   Ns, K, false, &local, error);
    if (qm == nullptr)
      return false;
    std::vector<float> y(M * Nsum);
    if (!GemmShared(names, Ns, x.data(), M, *qm, Nsum, K, y.data(), npu_ms,
                    error))
      return false;
    std::vector<std::size_t> cols(names.size());
    std::size_t col = 0;
    for (std::size_t i = 0; i < names.size(); ++i) {
      outs[i]->resize(M * Ns[i]);
      cols[i] = col;
      col += Ns[i];
    }
    PoolFor(
        M,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t i = 0; i < names.size(); ++i) {
            const std::size_t ci = cols[i];
            const std::size_t ni = Ns[i];
            float* dst = outs[i]->data();
            for (std::size_t r = r0; r < r1; ++r) {
              std::memcpy(dst + r * ni, y.data() + r * Nsum + ci,
                          ni * sizeof(float));
            }
          }
        },
        16);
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
    if (UseHostRows(M)) {
      y->resize(M * N);
      return HostLinear(weight_name, x.data(), M, N, K, y->data(), npu_ms,
                        error);
    }
    QuantWeightMatrix local;
    const QuantWeightMatrix* qm =
        PackedRows(weight_name, std::span(&weight_name, 1), std::span(&N, 1), K,
                   std::getenv("NPU_DEC_FORCE1024") != nullptr, &local, error);
    if (qm == nullptr)
      return false;
    y->resize(M * N);
    return GemmShared(std::span(&weight_name, 1), std::span(&N, 1), x.data(), M,
                      *qm, N, K, y->data(), npu_ms, error);
  }

  /// Token decode and very short prefills: a dispatch per small matrix costs
  /// more than the host multiply. Layers with a fused kernel do not get here.
  [[nodiscard]] bool UseHostRows(std::size_t M) const {
    return M <= HostQ8Rows::kHostRows && cfg_.cache_weights && !host_ &&
           (batch_.empty() || host_batch_) &&
           (mode_ == NpuQuantMode::kQ8Bfp16 ||
            mode_ == NpuQuantMode::kQ4Q4nx) &&
           HostQ8Rows::Supported();
  }

  [[nodiscard]] bool HostLinear(const std::string& name, const float* x,
                                std::size_t M, std::size_t N, std::size_t K,
                                float* y, double* ms, std::string* error) {
    const double t0 = qwen3_detail::NowMs();
    const HostQ8Rows* w = HostRowsOf(name, N, K, error);
    if (w == nullptr)
      return false;
    w->Multiply(x, M, y);
    if (ms != nullptr)
      *ms += qwen3_detail::NowMs() - t0;
    return true;
  }

  /// The int8 host copy of a tensor, made on first use.
  [[nodiscard]] const HostQ8Rows* HostRowsOf(const std::string& name,
                                             std::size_t N, std::size_t K,
                                             std::string* error) {
    auto it = host_rows_.find(name);
    if (it == host_rows_.end()) {
      std::vector<float> w;
      if (!reader_.ReadF32(name, N * K, &w, error))
        return nullptr;
      it = host_rows_.try_emplace(name).first;
      it->second.Set(w.data(), N, K);
    }
    return &it->second;
  }

  /// How many of the last rows of a prompt the host takes. An NPU kernel works
  /// on 64, 128 or 256 rows whether they are filled or not, so the host
  /// multiplies the rows that would start another chunk while the NPU does the
  /// rest. Worked out from fixed costs, so that a prompt gives the same result
  /// every time.
  [[nodiscard]] std::size_t HostTail(std::size_t M) const {
    if (!ManyCores() || !HostQ8Rows::FastManyRows() || !HostCopyInUse())
      return 0;
    // One row times a 1024 x 1024 block, on 16 cores.
    constexpr double kHostRowMicros = 0.65;
    std::size_t best_rows = 0;
    // Changing over has a price of its own: ask for a tenth.
    double best = engine_->BlockMicros(M, mode_) * 0.9;
    for (std::size_t npu = 0; npu < M; npu += 64) {
      const double us =
          std::max(npu != 0 ? engine_->BlockMicros(npu, mode_) : 0.0,
                   kHostRowMicros * static_cast<double>(M - npu));
      if (us < best || (us == best && best_rows != 0)) {
        best = us;
        best_rows = M - npu;
      }
    }
    return best_rows;
  }

  /// Memory for an int8 host copy of every layer.
  [[nodiscard]] bool HostCopyFits() const {
    const std::uint64_t per_layer =
        cfg_.hidden * (2 * cfg_.n_heads * cfg_.head_dim +
                       2 * cfg_.n_kv_heads * cfg_.head_dim + 3 * cfg_.inter);
    // Not AvailableMemoryBytes(): on Linux that leaves out the file cache,
    // which a model load has just filled.
    const auto memory = platform::QueryHostMemory();
    return memory && memory->available_bytes >
                         cfg_.layers * per_layer + (std::uint64_t{2} << 30);
  }

  /// More than 8 cores. Counted in threads, two for each Zen core;
  /// HostThreads() stops at 16 and cannot tell.
  [[nodiscard]] static bool ManyCores() {
    return std::thread::hardware_concurrency() > 16;
  }

  /// One token reads every weight once, so the side that reads faster should do
  /// it. The NPU is the same in all of these machines (its fused layers read
  /// 60 to 66 GB/s). 16 cores read about 100 GB/s, 8 cores about 50.
  [[nodiscard]] bool HostDecodeIsFaster() const {
    return ManyCores() && cfg_.decodes && cfg_.cache_weights && !host_ &&
           mode_ == NpuQuantMode::kQ8Bfp16 && HostQ8Rows::Supported() &&
           HostCopyFits();
  }

  /// Whether the int8 host copy exists anyway, for the decode.
  [[nodiscard]] bool HostCopyInUse() const {
    return cfg_.decodes && cfg_.cache_weights && !host_ &&
           mode_ == NpuQuantMode::kQ8Bfp16 && FusedLayerCount() == 0 &&
           HostQ8Rows::Supported();
  }

  /// y[M, N] = x * w for the tensors names[i] (Ns[i] rows each) below each
  /// other, which are packed in qm.
  [[nodiscard]] bool GemmShared(std::span<const std::string> names,
                                std::span<const std::size_t> Ns, const float* x,
                                std::size_t M, const QuantWeightMatrix& qm,
                                std::size_t N, std::size_t K, float* y,
                                double* npu_ms, std::string* error) {
    const std::size_t tail = HostTail(M);
    if (tail == 0)
      return GemmPadded(x, M, qm, N, K, y, npu_ms, error);
    std::vector<const HostQ8Rows*> parts;
    for (std::size_t i = 0; i < names.size(); ++i) {
      parts.push_back(HostRowsOf(names[i], Ns[i], K, error));
      if (parts.back() == nullptr)
        return false;
    }
    const std::size_t head = M - tail;
    const auto host_rows = [&] {
      std::size_t col = 0;
      for (std::size_t i = 0; i < parts.size(); ++i) {
        parts[i]->Multiply(x + head * K, tail, y + head * N + col, N);
        col += Ns[i];
      }
    };
    if (head == 0) {
      host_rows();
      return true;
    }
    // The pool takes one job at a time: while it works on the host's rows,
    // this thread converts for the NPU by itself instead of waiting.
    std::atomic<bool> busy{true};
    std::thread host([&] {
      host_rows();
      busy.store(false, std::memory_order_relaxed);
    });
    const HostYieldScope alone(&busy);
    const bool ok = GemmPadded(x, head, qm, N, K, y, npu_ms, error);
    host.join();
    return ok;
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
    const std::size_t Np = Up256(N), Kp = Up256(K);
    if (Np == N && Kp == K)
      return engine_->Gemm(x, M, qm, y, nullptr, npu_ms, error);
    if (Kp == K) {
      std::vector<float> yp(M * Np);
      if (!engine_->Gemm(x, M, qm, yp.data(), nullptr, npu_ms, error))
        return false;
      PoolFor(M, [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r)
          std::memcpy(y + r * N, yp.data() + r * Np, N * sizeof(float));
      }, 32);
      return true;
    }
    std::vector<float> xp(M * Kp, 0.0F), yp(M * Np);
    PoolFor(
        M,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r)
            std::memcpy(xp.data() + r * Kp, x + r * K, K * sizeof(float));
        },
        32);
    if (!engine_->Gemm(xp.data(), M, qm, yp.data(), nullptr, npu_ms, error))
      return false;
    PoolFor(
        M,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r)
            std::memcpy(y + r * N, yp.data() + r * Np, N * sizeof(float));
        },
        32);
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

  /// Norm weights of one layer, read once: a token step touches them all.
  struct LayerNorms {
    std::vector<float> in, post, q, k, post_op, post_ffn;
    std::vector<float> conv;                    // LFM3 short conv
    std::vector<float> q_bias, k_bias, v_bias;  // with qkv_bias
  };
  [[nodiscard]] bool ReadLayerNorms(const std::string& layer, bool conv,
                                    bool linear, LayerNorms* out,
                                    std::string* error) {
    LayerNorms n;
    const auto read = [&](const char* name, std::size_t size,
                          std::vector<float>* w) {
      return reader_.ReadF32(layer + name, size, w, error);
    };
    const std::size_t H = cfg_.hidden;
    if (cfg_.lfm3) {
      if (!read(".operator_norm.weight", H, &n.in) ||
          !read(".ffn_norm.weight", H, &n.post) ||
          !read(".post_operator_norm.weight", H, &n.post_op) ||
          !read(".post_ffn_norm.weight", H, &n.post_ffn))
        return false;
    } else if (!read(".input_layernorm.weight", H, &n.in) ||
               !read(".post_attention_layernorm.weight", H, &n.post)) {
      return false;
    }
    // LFM3 conv layers and Gated DeltaNet layers have no q/k norms.
    if ((cfg_.lfm3 ? !conv : cfg_.qk_norm && !linear) &&
        (!read(".self_attn.q_norm.weight", cfg_.head_dim, &n.q) ||
         !read(".self_attn.k_norm.weight", cfg_.head_dim, &n.k)))
      return false;
    if (conv && !read(".conv.conv.weight", H * cfg_.lfm_conv_kernel, &n.conv))
      return false;
    const std::size_t kd = cfg_.n_kv_heads * cfg_.head_dim;
    if (cfg_.qkv_bias && !conv && !linear &&
        (!read(".self_attn.q_proj.bias", cfg_.n_heads * cfg_.head_dim,
               &n.q_bias) ||
         !read(".self_attn.k_proj.bias", kd, &n.k_bias) ||
         !read(".self_attn.v_proj.bias", kd, &n.v_bias)))
      return false;
    if (cfg_.rms_zero_centered) {
      for (std::vector<float>* w : {&n.in, &n.post, &n.q, &n.k})
        for (float& v : *w)
          v += 1.0F;
    }
    *out = std::move(n);
    return true;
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
    // Rows are consecutive positions of one text, or one position of each text
    // of a batch.
    const auto pos_of = [&](std::size_t t) {
      return batch_.empty() ? pos_base + t : batch_[t]->pos_;
    };
    std::size_t pos_end = pos_base + T;
    bool ext_rope = !cfg_.lfm3, any_ext = false;
    for (std::size_t t = 0; t < T; ++t) {
      const auto& text = TextOf(t);
      pos_end = std::max(pos_end, pos_of(t) + 1);
      ext_rope =
          ext_rope && text.ext_rows_ > pos_of(t) && !text.ext_cs_.empty();
      any_ext = any_ext || text.ext_rows_ != 0;
    }
    if (batch_.empty())
      kv_.Reserve(pos_end, cfg_.max_seq);
    else
      for (auto* text : batch_)
        text->kv_.Reserve(text->pos_ + 1, cfg_.max_seq);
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
        rope_.EnsureLfm3(hd, cfg_.rope_theta, pos_end, rot_dim);
        if (use_sliding_rope)
          sliding_rope_.EnsureLfm3(hd, cfg_.lfm_sliding_rope_theta, pos_end,
                                   sliding_rot_dim);
      } else {
        rope_.Ensure(hd, cfg_.rope_theta, pos_end, rot_dim);
      }
    }
    const float* rope_cs = ext_rope ? ext_cs_.data() : rope_.cs.data();
    const float* rope_sn = ext_rope ? ext_sn_.data() : rope_.sn.data();
    if (any_ext && !ext_rope && !cfg_.lfm3) {
      if (error != nullptr)
        *error = "external rope table does not cover positions up to " +
                 std::to_string(pos_end);
      return false;
    }

    std::vector<float> x(T * H);
    std::vector<float> q_all(T * qd), k_all(T * kd), v_all(T * kd);
    layer_norms_.resize(cfg_.layers);
    const std::string gate_name =
        cfg_.lfm3 ? ".feed_forward.w1.weight" : ".mlp.gate_proj.weight";
    const std::string up_name =
        cfg_.lfm3 ? ".feed_forward.w3.weight" : ".mlp.up_proj.weight";
    const std::string down_name =
        cfg_.lfm3 ? ".feed_forward.w2.weight" : ".mlp.down_proj.weight";
    std::vector<float> attn_out, gate, up, down, tmp;
    const auto gate_by_up = [&] {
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
    };
    std::vector<float> kh_slice, vh_slice;
    // Per-layer rope'd K/V retained for cache commit after the layer loop.
    std::vector<std::vector<float>> pre_k(cfg_.layers), pre_v(cfg_.layers);
    if (cfg_.lfm3 && cfg_.lfm_conv_kernel > 1) {
      const std::size_t needed = cfg_.layers * (cfg_.lfm_conv_kernel - 1) * H;
      if (!batch_.empty()) {
        for (auto* text : batch_)
          text->lfm_conv_state_.resize(needed, 0.0F);
      } else if (lfm_conv_state_.size() != needed) {
        lfm_conv_state_.assign(needed, 0.0F);
      } else if (pos_base == 0) {
        std::fill(lfm_conv_state_.begin(), lfm_conv_state_.end(), 0.0F);
      }
    }

    for (std::size_t li = 0; li < cfg_.layers; ++li) {
      { // TEMP probe: layer input hidden (first decode, pos_base==8)
        static const bool probeI = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
        if (probeI && pos_base == 8 && T == 1) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/fused-probe-L%zu-in.bin", li);
          FILE* pf = std::fopen(path, "wb");
          if (pf) { std::fwrite(h->data(), sizeof(float), H, pf); std::fclose(pf); }
        }
      }
      if (!append_kv && batch_.empty() && tap_layers == nullptr &&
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
        { // TEMP probe: per-layer hidden after fused Step (first decode only via pos_base==T check in harness step0)
          static const bool probeL = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
          if (probeL && pos_base == 8) {
            char path[128];
            std::snprintf(path, sizeof(path), "/tmp/fused-probe-L%zu-after.bin", li);
            FILE* pf = std::fopen(path, "wb");
            if (pf) { std::fwrite(h->data(), sizeof(float), H, pf); std::fclose(pf); }
          }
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
      LayerNorms& norms = layer_norms_[li];
      if (norms.in.empty() &&
          !ReadLayerNorms(p, layer_is_conv, layer_is_linear, &norms, error))
        return false;
      const std::vector<float>& in_w = norms.in;
      const std::vector<float>& post_w = norms.post;
      const std::vector<float>& qn_w = norms.q;
      const std::vector<float>& kn_w = norms.k;
      const std::vector<float>& post_op_w = norms.post_op;
      const std::vector<float>& post_ffn_w = norms.post_ffn;
      const float* qn_p = cfg_.qk_norm ? qn_w.data() : nullptr;
      const float* kn_p = cfg_.qk_norm ? kn_w.data() : nullptr;
      qwen3_detail::g_prof[3] += qwen3_detail::NowMs() - tr0;
      lap(0);
      if (fast_host && T >= 16u) {
        PoolFor(T, [&](std::size_t t0, std::size_t t1) {
          for (std::size_t t = t0; t < t1; ++t) {
            qwen3_detail::RmsNormRow(h->data() + t * H, in_w.data(), H,
                                     cfg_.rms_eps, x.data() + t * H);
          }
        }, 16);
      } else {
        for (std::size_t t = 0; t < T; ++t) {
          qwen3_detail::RmsNormRow(h->data() + t * H, in_w.data(), H,
                                   cfg_.rms_eps, x.data() + t * H);
        }
      }
      lap(1);
      const bool is_linear = !cfg_.layer_types.empty() &&
                             cfg_.layer_types[li] == "linear_attention";
      const bool is_conv_layer = layer_is_conv;
      if (is_conv_layer) {
        const std::size_t kk = cfg_.lfm_conv_kernel;
        if (kk < 2) {
          if (error != nullptr)
            *error = "invalid LFM3 conv state";
          return false;
        }
        const std::vector<float>& conv_w = norms.conv;
        std::vector<float> bcx;
        if (!LinearNpu(p + ".conv.in_proj.weight", x, T, 3 * H, H, &bcx, npu_ms,
                       error)) {
          return false;
        }
        std::vector<float> gated(T * H), conv_out(T * H);
        for (std::size_t t = 0; t < T; ++t) {
          float* state = TextOf(t).lfm_conv_state_.data() + li * (kk - 1) * H;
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
        gate_by_up();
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
        lap(2);
        auto gc_it = gdn_const_cache_.find(li);
        if (gc_it == gdn_const_cache_.end()) {
          GdnConstEntry ent;
          if (!reader_.ReadF32(p + ".linear_attn.conv1d.weight",
                               qkv_dim * cfg_.gdn_conv_kernel, &ent.conv_w, error) ||
              !reader_.ReadF32(p + ".linear_attn.A_log", nvh, &ent.a_log, error) ||
              !reader_.ReadF32(p + ".linear_attn.dt_bias", nvh, &ent.dt_bias,
                               error) ||
              !reader_.ReadF32(p + ".linear_attn.norm.weight", vd_g,
                               &ent.gdn_norm_w, error)) {
            return false;
          }
          gc_it = gdn_const_cache_.emplace(li, std::move(ent)).first;
        }
        const std::vector<float>& conv_w = gc_it->second.conv_w;
        const std::vector<float>& a_log = gc_it->second.a_log;
        const std::vector<float>& dt_bias = gc_it->second.dt_bias;
        const std::vector<float>& gdn_norm_w = gc_it->second.gdn_norm_w;
        // NOTE: the gated output norm (Qwen3_5RMSNormGated) multiplies by
        // the raw weight; only Qwen3_5RMSNorm sites are zero-centered.
        for (std::size_t t = 0; t < (batch_.empty() ? 1 : T); ++t) {
          auto& text = TextOf(t);
          if (text.gdn_state_.size() != cfg_.layers * nvh * vd_g * kd_g) {
            text.gdn_state_.assign(cfg_.layers * nvh * vd_g * kd_g, 0.0F);
            text.gdn_conv_.assign(
                cfg_.layers * qkv_dim * (cfg_.gdn_conv_kernel - 1), 0.0F);
          }
        }
        float* state = TextOf(0).gdn_state_.data() + li * nvh * vd_g * kd_g;
        float* conv_state = TextOf(0).gdn_conv_.data() +
                            li * qkv_dim * (cfg_.gdn_conv_kernel - 1);
        std::vector<float> qkv_conv(qkv_all.size());
        const std::size_t kk = cfg_.gdn_conv_kernel;
        if (T > 1 && batch_.empty()) {
          PoolFor(
              qkv_dim,
              [&](std::size_t c0, std::size_t c1) {
#if defined(__x86_64__) || defined(_M_X64)
                if (kk == 4u && __builtin_cpu_supports("avx512f")) {
                  qwen3_detail::CausalConv1dK4ChunkAvx512(
                      qkv_all.data(), qkv_conv.data(), conv_w.data(),
                      conv_state, T, qkv_dim, c0, c1);
                  return;
                }
#endif
                for (std::size_t t = 0; t < T; ++t) {
                  const float* qrow = qkv_all.data() + t * qkv_dim;
                  float* out_row = qkv_conv.data() + t * qkv_dim;
                  for (std::size_t c = c0; c < c1; ++c) {
                    float* cs = conv_state + c * (kk - 1);
                    const float x_c = qrow[c];
                    float dot = x_c * conv_w[c * kk + kk - 1];
                    for (std::size_t j = 0; j + 1 < kk; ++j) {
                      dot += cs[j] * conv_w[c * kk + j];
                    }
                    out_row[c] = qwen3_detail::SiluLocal(dot);
                    for (std::size_t j = 0; j + 1 < kk; ++j) {
                      cs[j] = (j + 2 < kk) ? cs[j + 1] : x_c;
                    }
                  }
                }
              },
              256);
        } else {
          for (std::size_t t = 0; t < T; ++t) {
            const float* in = qkv_all.data() + t * qkv_dim;
            float* out = qkv_conv.data() + t * qkv_dim;
            float* rolling =
                TextOf(t).gdn_conv_.data() + li * qkv_dim * (kk - 1);
#if defined(__x86_64__) || defined(_M_X64)
            if (kk == 4u && __builtin_cpu_supports("avx512f")) {
              qwen3_detail::CausalConv1dK4ChunkAvx512(
                  in, out, conv_w.data(), rolling, 1, qkv_dim, 0, qkv_dim);
              continue;
            }
#endif
            for (std::size_t c = 0; c < qkv_dim; ++c) {
              float* cs = rolling + c * (kk - 1);
              const float x_c = in[c];
              float dot = x_c * conv_w[c * kk + kk - 1];
              for (std::size_t j = 0; j + 1 < kk; ++j) {
                dot += cs[j] * conv_w[c * kk + j];
              }
              out[c] = qwen3_detail::SiluLocal(dot);
              for (std::size_t j = 0; j + 1 < kk; ++j) {
                cs[j] = (j + 2 < kk) ? cs[j + 1] : x_c;
              }
            }
          }
        }
        { // TEMP probe (remove after fused numerics pass): fallback in-proj dump (T==1 only)
          static const bool probe = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
          if (probe && li == 0 && T == 1) {
            static int probe_n = 0;
            if (probe_n < 2) {
              char path[128];
              std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-fb-%d.bin", probe_n);
              FILE* pf = std::fopen(path, "wb");
              if (pf) {
                std::fwrite(qkv_all.data(), sizeof(float), qkv_all.size(), pf);
                std::fwrite(z_all.data(), sizeof(float), z_all.size(), pf);
                std::fwrite(a_all.data(), sizeof(float), a_all.size(), pf);
                std::fwrite(beta_all.data(), sizeof(float), beta_all.size(), pf);
                std::fclose(pf);
              }
              ++probe_n;
            }
          }
        }
        { // TEMP probe: fallback post-conv qkv (layer 0, T==1)
          static const bool probe5 = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
          if (probe5 && li == 0 && T == 1) {
            static int pn5 = 0;
            if (pn5 < 2) {
              char path[128];
              std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-fbconv-%d.bin", pn5);
              FILE* pf = std::fopen(path, "wb");
              if (pf) { std::fwrite(qkv_conv.data(), sizeof(float), qkv_conv.size(), pf); std::fclose(pf); }
              ++pn5;
            }
          }
        }
        lap(3);
        std::vector<float> gdn_out(T * gate_dim);
        { // TEMP probe: fallback incoming state L0 before recurrent (T==1)
          static const bool probeS2 = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
          if (probeS2 && li == 0 && T == 1) {
            static int ps2 = 0;
            if (ps2 < 2) {
              char path[128];
              std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-bstate-%d.bin", ps2);
              FILE* pf = std::fopen(path, "wb");
              if (pf) { std::fwrite(state, sizeof(float), nvh * vd_g * kd_g, pf); std::fclose(pf); }
              ++ps2;
            }
          }
        }
        bool gdn_npu_done = false;
        static const bool use_gdn_pp = std::getenv("MBUFO_NPU_NO_GDN_PP") == nullptr;
        if (use_gdn_pp && batch_.empty() && pos() == 0u && T >= 32u &&
            T <= 512u && kd_g == 128u && vd_g == 128u && (nvh % 8u) == 0u &&
            engine_ != nullptr && engine_->session() != nullptr) {
          HrxSession* sess = engine_->session();
          const std::string kname = "qwen3_gdn_rec_bf16_pp";
          if (!sess->HasIronKernel(kname)) {
            const char* kdir_env = std::getenv("MBUFO_NPU_KERNELS_DIR");
            const std::string kdir = (kdir_env && kdir_env[0]) ? kdir_env : "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
            const std::string xcl = kdir + "/fused_layer/qwen3_gdn_rec_bf16_pp.xclbin";
            const std::string ins = kdir + "/fused_layer/qwen3_gdn_rec_bf16_pp.insts.bin";
            std::string lerr;
            (void)sess->LoadIronKernel(kname, xcl, ins, &lerr);
          }
          if (sess->HasIronKernel(kname)) {
            if (!gdn_pp_in_bo_) {
              gdn_pp_in_bo_ = sess->AllocBo(8u * 512u * 400u * sizeof(std::uint16_t), error);
              gdn_pp_out_bo_ = sess->AllocBo(8u * 20u * 4u * 1024u * sizeof(std::uint16_t), error);
            }
            if (gdn_pp_in_bo_ && gdn_pp_out_bo_) {
              const std::size_t stride_qkv = 2u * nkh * kd_g + nvh * vd_g;
              const std::size_t q_dim = nkh * kd_g;
              const std::size_t v_dim = nvh * vd_g;
              auto* in_p = gdn_pp_in_bo_->map<std::uint16_t*>();
              auto* out_p = gdn_pp_out_bo_->map<const std::uint16_t*>();
              bool ok_pp = true;
              for (std::size_t hg = 0; hg < nvh / 8u; ++hg) {
                PoolFor(8u, [&](std::size_t c0, std::size_t c1) {
                  for (std::size_t c = c0; c < c1; ++c) {
                    const std::size_t h = hg * 8u + c;
                    const std::size_t kh = h * nkh / nvh;
                    const float a_exp = std::exp(a_log[h]);
                    const float dt_b = dt_bias[h];
                    std::uint16_t* base = in_p + c * 512u * 400u;
                    for (std::size_t t = 0; t < T; ++t) {
                      const float* row = qkv_conv.data() + t * stride_qkv;
                      const float* q_h = row + kh * 128u;
                      const float* k_h = row + q_dim + kh * 128u;
                      const float* v_h = row + 2u * q_dim + h * 128u;
                      float q_sc = 0.0F, k_sc = 0.0F;
                      qwen3_detail::GdnQkScaleAvx512(q_h, k_h, &q_sc, &k_sc);
                      std::uint16_t* tok = base + t * 400u;
                      for (std::size_t i = 0; i < 128u; ++i) {
                        tok[i] = fused_detail::F32ToBf16Rne(q_h[i] * q_sc);
                        tok[128u + i] = fused_detail::F32ToBf16Rne(k_h[i] * k_sc);
                        tok[256u + i] = fused_detail::F32ToBf16Rne(v_h[i]);
                      }
                      const float biased = a_all[t * nvh + h] + dt_b;
                      const float sp = biased > 20.0F ? biased : std::log1p(std::exp(biased));
                      auto* fdst = reinterpret_cast<float*>(tok + 384u);
                      fdst[0] = std::exp(-a_exp * sp);
                      fdst[1] = 1.0F / (1.0F + std::exp(-beta_all[t * nvh + h]));
                    }
                    for (std::size_t t = T; t < 512u; ++t) {
                      std::uint16_t* tok = base + t * 400u;
                      std::memset(tok, 0, 384u * sizeof(std::uint16_t));
                      auto* fdst = reinterpret_cast<float*>(tok + 384u);
                      fdst[0] = 1.0F;
                      fdst[1] = 0.0F;
                    }
                  }
                });
                gdn_pp_in_bo_->flush();
                if (!sess->RunKernelSync(kname, {gdn_pp_in_bo_.get(), gdn_pp_out_bo_.get()}, error)) {
                  ok_pp = false;
                  break;
                }
                if (sess->has_pending() && !sess->FlushPending(error)) {
                  ok_pp = false;
                  break;
                }
                gdn_pp_out_bo_->invalidate();
                PoolFor(8u, [&](std::size_t c0, std::size_t c1) {
                  for (std::size_t c = c0; c < c1; ++c) {
                    const std::size_t h = hg * 8u + c;
                    const std::uint16_t* oc = out_p + c * 20u * 4u * 1024u;
                    for (std::size_t t = 0; t < T; ++t) {
                      const std::size_t ch = t / 32u;
                      const std::size_t tc = t % 32u;
                      float* dst_o = gdn_out.data() + t * v_dim + h * 128u;
                      for (std::size_t r = 0; r < 4u; ++r) {
                        const std::uint16_t* src_o = oc + (ch * 4u + r) * 1024u + tc * 32u;
                        for (std::size_t j = 0; j < 32u; ++j) {
                          dst_o[r * 32u + j] = fused_detail::Bf16ToF32(src_o[j]);
                        }
                      }
                    }
                    float* s_dst = state + h * 128u * 128u;
                    for (std::size_t r = 0; r < 4u; ++r) {
                      for (std::size_t sch = 0; sch < 4u; ++sch) {
                        const std::uint16_t* src_s = oc + ((16u + sch) * 4u + r) * 1024u;
                        for (std::size_t idx = 0; idx < 1024u; ++idx) {
                          const std::size_t elem = sch * 1024u + idx;
                          const std::size_t i = elem / 32u;
                          const std::size_t js = elem % 32u;
                          const std::size_t j = r * 32u + js;
                          s_dst[j * 128u + i] = fused_detail::Bf16ToF32(src_s[idx]);
                        }
                      }
                    }
                  }
                });
              }
              if (ok_pp) gdn_npu_done = true;
            }
          }
        }
        for (std::size_t t = 0; !batch_.empty() && t < T; ++t)
          qwen3_detail::GdnRecurrent(
              qkv_conv.data() + t * qkv_dim, 1, a_all.data() + t * nvh,
              beta_all.data() + t * nvh, a_log.data(), dt_bias.data(),
              TextOf(t).gdn_state_.data() + li * nvh * vd_g * kd_g, nkh, nvh,
              kd_g, vd_g, gdn_out.data() + t * gate_dim);
        if (!gdn_npu_done && batch_.empty()) {
          qwen3_detail::GdnRecurrent(
              qkv_conv.data(), T, a_all.data(), beta_all.data(), a_log.data(),
              dt_bias.data(), state, nkh, nvh, kd_g, vd_g, gdn_out.data());
        }
        // Gated RMSNorm per value head, then gate by silu(z).
        PoolFor(
            T,
            [&](std::size_t t0, std::size_t t1) {
              for (std::size_t t = t0; t < t1; ++t) {
                for (std::size_t hh = 0; hh < nvh; ++hh) {
                  float* row = gdn_out.data() + t * gate_dim + hh * vd_g;
                  const float* zrow = z_all.data() + t * gate_dim + hh * vd_g;
#if defined(__x86_64__) || defined(_M_X64)
                  if ((vd_g % 16u) == 0 && __builtin_cpu_supports("avx512f")) {
                    qwen3_detail::GatedRmsNormRowAvx512(
                        row, zrow, gdn_norm_w.data(), vd_g, cfg_.rms_eps);
                  } else
#endif
                  {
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
              }
            },
            4);
        { // TEMP probe: fallback gated norms (layer 0, T==1)
          static const bool probe3 = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
          if (probe3 && li == 0 && T == 1) {
            static int pn3 = 0;
            if (pn3 < 2) {
              char path[128];
              std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-fbgated-%d.bin", pn3);
              FILE* pf = std::fopen(path, "wb");
              if (pf) { std::fwrite(gdn_out.data(), sizeof(float), gdn_out.size(), pf); std::fclose(pf); }
              ++pn3;
            }
          }
        }
        lap(4);
        if (!LinearNpu(p + ".linear_attn.out_proj.weight", gdn_out, T, H,
                       gate_dim, &tmp, npu_ms, error)) {
          return false;
        }
        pre_k[li].assign(T * kd, 0.0F);
        pre_v[li].assign(T * kd, 0.0F);
        lap(5);
        if (fast_host && T >= 16u) {
          PoolFor(T, [&](std::size_t t0, std::size_t t1) {
            for (std::size_t t = t0; t < t1; ++t) {
              float* hr = h->data() + t * H;
              const float* tr = tmp.data() + t * H;
              for (std::size_t c = 0; c < H; ++c) hr[c] += tr[c];
              qwen3_detail::RmsNormRow(hr, post_w.data(), H,
                                       cfg_.rms_eps, x.data() + t * H);
            }
          }, 16);
        } else {
          for (std::size_t i = 0; i < T * H; ++i)
            (*h)[i] += tmp[i];
          for (std::size_t t = 0; t < T; ++t) {
            qwen3_detail::RmsNormRow(h->data() + t * H, post_w.data(), H,
                                     cfg_.rms_eps, x.data() + t * H);
          }
        }
        lap(6);
        if (!FfnGateUpSwiglu(p + gate_name, p + up_name, x, T, F, H, &gate,
                             fast_host, npu_ms, error)) {
          return false;
        }
        lap(7);
        lap(8);
        if (!LinearNpu(p + down_name, gate, T, H, F, &down, npu_ms, error)) {
          return false;
        }
        lap(9);
        if (fast_host && T >= 16u) {
          PoolFor(T * H, [&](std::size_t i0, std::size_t i1) {
            float* hp = h->data();
            const float* dp = down.data();
            for (std::size_t i = i0; i < i1; ++i) hp[i] += dp[i];
          }, 16384);
        } else {
          for (std::size_t i = 0; i < T * H; ++i)
            (*h)[i] += down[i];
        }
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
        q_all.resize(T * qd);
        gate_all.resize(T * qd);
        PoolFor(T, [&](std::size_t t0, std::size_t t1) {
          for (std::size_t t = t0; t < t1; ++t) {
            for (std::size_t hh = 0; hh < nh; ++hh) {
              const float* src = qg_all.data() + t * 2 * qd + hh * 2 * hd;
              std::memcpy(q_all.data() + t * qd + hh * hd, src, hd * sizeof(float));
              std::memcpy(gate_all.data() + t * qd + hh * hd, src + hd, hd * sizeof(float));
            }
          }
        }, 16);
      } else if (!LinearMulti({p + ".self_attn.q_proj.weight",
                               p + ".self_attn.k_proj.weight",
                               p + ".self_attn.v_proj.weight"},
                              {qd, kd, kd}, x, T, H, {&q_all, &k_all, &v_all},
                              npu_ms, error)) {
        return false;
      }
      if (cfg_.qkv_bias) {
        const std::vector<float>&bq = norms.q_bias, &bk = norms.k_bias,
              &bv = norms.v_bias;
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
                const auto& text = TextOf(t);
                const float* cs =
                    (ext_rope ? text.ext_cs_.data() : layer_rope_cs) +
                    pos_of(t) * half;
                const float* sn =
                    (ext_rope ? text.ext_sn_.data() : layer_rope_sn) +
                    pos_of(t) * half;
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
                                   pos_of(t), layer_rope_theta, cfg_.rms_eps,
                                   layer_rot_dim, cfg_.lfm3);
          qwen3_detail::QkNormRope(k_all.data() + t * kd, kn_p, nkv, hd,
                                   pos_of(t), layer_rope_theta, cfg_.rms_eps,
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
      if (fast_host && append_kv && attn_min_k == 0 && pos_base == 0) {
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
      } else if (append_kv) {
        // Prefill (including incremental append when pos_base > 0):
        // zero-copy strided AVX-512 causal attention over cached
        // [k_begin, pos_base) + new [new_begin, t]. Uses blocked-KV directly
        // when active (zero FP32 unpack).
        const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
        const std::uint8_t* keep =
            key_keep != nullptr ? key_keep->data() : nullptr;
        if (blocked_kv_.active() && (hd % 32u) == 0u && pos_base > 0u) {
          const auto fmt = blocked_kv_.format();
          const std::uint8_t* Kb = blocked_kv_.KLayer(li);
          const std::uint8_t* Vb = blocked_kv_.VLayer(li);
          const std::size_t krb = blocked_kv_.k_row_bytes();
          const std::size_t vrb = blocked_kv_.v_row_bytes();
          const std::size_t khb = blocked_kv_.k_head_bytes();
          const std::size_t vhb = blocked_kv_.v_head_bytes();
          PoolFor(
              T * nh,
              [&](std::size_t w0, std::size_t w1) {
                std::vector<float> sc_buf;
                for (std::size_t wi = w0; wi < w1; ++wi) {
                  const std::size_t t = wi / nh;
                  const std::size_t hh = wi % nh;
                  const std::size_t kvh = hh / group;
                  const std::size_t abs_t = pos_base + t;
                  const std::size_t k_begin =
                      layer_is_sliding && abs_t >= attn_min_k
                          ? abs_t - attn_min_k
                          : 0;
                  const std::size_t new_begin =
                      k_begin > pos_base ? k_begin - pos_base : 0;
                  blocked_attn::PrefillAppendAttnBlocked(
                      fmt, q_all.data() + t * qd + hh * hd, Kb, krb, kvh * khb,
                      Vb, vrb, kvh * vhb, k_begin, pos_base,
                      k_all.data() + kvh * hd, v_all.data() + kvh * hd,
                      new_begin, t, keep, kd, hd, scale, &sc_buf,
                      attn_out.data() + t * qd + hh * hd);
                }
              },
              4);
        } else {
          const float* Kc = pos_base > 0 ? kv_.K(li) : nullptr;
          const float* Vc = pos_base > 0 ? kv_.V(li) : nullptr;
          PoolFor(
              T * nh,
              [&](std::size_t w0, std::size_t w1) {
                std::vector<float> sc_buf;
                for (std::size_t wi = w0; wi < w1; ++wi) {
                  const std::size_t t = wi / nh;
                  const std::size_t hh = wi % nh;
                  const std::size_t kvh = hh / group;
                  const std::size_t abs_t = pos_base + t;
                  const std::size_t k_begin =
                      layer_is_sliding && abs_t >= attn_min_k
                          ? abs_t - attn_min_k
                          : 0;
                  const std::size_t new_begin =
                      k_begin > pos_base ? k_begin - pos_base : 0;
                  blocked_attn::PrefillAppendAttnF32(
                      q_all.data() + t * qd + hh * hd,
                      Kc != nullptr ? Kc + kvh * hd : nullptr,
                      Vc != nullptr ? Vc + kvh * hd : nullptr, k_begin, pos_base,
                      k_all.data() + kvh * hd, v_all.data() + kvh * hd,
                      new_begin, t, keep, kd, hd, scale, &sc_buf,
                      attn_out.data() + t * qd + hh * hd);
                }
              },
              4);
        }
      } else {
        // Decode: one query per head and text straight over that text's cache
        // (blocked KV with pre-rotated Q when active), LFM3 sliding window
        // included.
        const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
        PoolFor(
            T * nh,
            [&](std::size_t w0, std::size_t w1) {
              std::vector<float> sc;
              for (std::size_t wi = w0; wi < w1; ++wi) {
                const std::size_t t = wi / nh, hh = wi % nh;
                const std::size_t kvh = hh / group;
                const Qwen3NpuDecoderState& text = TextOf(t);
                const float* q = q_all.data() + t * qd + hh * hd;
                const float* k_new = k_all.data() + t * kd + kvh * hd;
                const float* v_new = v_all.data() + t * kd + kvh * hd;
                float* out = attn_out.data() + t * qd + hh * hd;
                const auto& blocked = text.blocked_kv_;
                const bool use_blocked = blocked.active() && (hd % 32u) == 0u;
                const std::size_t filled =
                    use_blocked ? blocked.filled() : text.kv_.filled();
                const std::size_t begin =
                    layer_is_sliding && filled > attn_min_k
                        ? filled - attn_min_k
                        : 0;
                sc.resize(filled - begin + 1u);
                if (use_blocked) {
                  blocked_attn::DecodeHeadBlocked(
                      blocked.format(), q, blocked.KLayer(li),
                      blocked.k_row_bytes(), kvh * blocked.k_head_bytes(),
                      blocked.VLayer(li), blocked.v_row_bytes(),
                      kvh * blocked.v_head_bytes(), begin, filled, k_new, v_new,
                      hd, scale, sc.data(), out);
                } else if (fast_host && attn_min_k == 0) {
                  qwen3_detail::DecodeHead(
                      q, text.kv_.K(li) + kvh * hd, text.kv_.V(li) + kvh * hd,
                      filled, kd, k_new, v_new, hd, scale, sc.data(), out);
                } else {
                  blocked_attn::DecodeHeadWindowF32(
                      q, text.kv_.K(li) + kvh * hd, text.kv_.V(li) + kvh * hd,
                      begin, filled, kd, k_new, v_new, hd, scale, sc.data(),
                      out);
                }
              }
            },
            4);
      }
      lap(4);
      pre_k[li] = k_all;
      pre_v[li] = v_all;
      if (cfg_.attn_output_gate) {
        PoolFor(T * qd, [&](std::size_t i0, std::size_t i1) {
          for (std::size_t i = i0; i < i1; ++i) {
            attn_out[i] *= 1.0F / (1.0F + std::exp(-gate_all[i]));
          }
        }, 8192);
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
      } else if (fast_host && T >= 16u) {
        PoolFor(T, [&](std::size_t t0, std::size_t t1) {
          for (std::size_t t = t0; t < t1; ++t) {
            float* hr = h->data() + t * H;
            const float* tr = tmp.data() + t * H;
            for (std::size_t c = 0; c < H; ++c) hr[c] += tr[c];
            qwen3_detail::RmsNormRow(hr, post_w.data(), H,
                                     cfg_.rms_eps, x.data() + t * H);
          }
        }, 16);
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
      gate_by_up();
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
      } else if (fast_host && T >= 16u) {
        PoolFor(T * H, [&](std::size_t i0, std::size_t i1) {
          float* hp = h->data();
          const float* dp = down.data();
          for (std::size_t i = i0; i < i1; ++i) hp[i] += dp[i];
        }, 16384);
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
    // Fused decode layers (T==1 path) append K/V on-device inside their
    // kernel and never fill pre_k/pre_v; only commit rows that were staged.
    // Their host slots stay zeroed (kl/vl are zero-initialized), which is
    // correct because nothing reads host KV for a fused layer afterwards.
    // Direct per-layer KV commit (eliminates row-by-row kl/vl scratch copies
    // across all layers). When blocked_kv_ is active (non-fused blocked-KV
    // decode mode), write packed rows at the same boundary.
    const auto commit = [&](Qwen3NpuDecoderState& text, std::size_t row,
                            std::size_t n_new) {
      const std::size_t prev_filled = text.kv_.filled();
      const std::size_t commit_n =
          prev_filled < cfg_.max_seq
              ? std::min(n_new, cfg_.max_seq - prev_filled)
              : 0u;
      if (commit_n > 0u) {
        const bool write_f32_kv =
            !text.blocked_kv_.active() || FusedLayerCount() > 0u;
        for (std::size_t li = 0; li < cfg_.layers; ++li) {
          const bool has_rows = pre_k[li].size() >= (row + commit_n) * kd &&
                                pre_v[li].size() >= (row + commit_n) * kd;
          if (write_f32_kv) {
            float* kdst = text.kv_.KMut(li) + prev_filled * kd;
            float* vdst = text.kv_.VMut(li) + prev_filled * kd;
            if (has_rows) {
              std::memcpy(kdst, pre_k[li].data() + row * kd,
                          commit_n * kd * sizeof(float));
              std::memcpy(vdst, pre_v[li].data() + row * kd,
                          commit_n * kd * sizeof(float));
            } else {
              std::memset(kdst, 0, commit_n * kd * sizeof(float));
              std::memset(vdst, 0, commit_n * kd * sizeof(float));
            }
          }
          if (text.blocked_kv_.active()) {
            if (has_rows) {
              text.blocked_kv_.WriteRows(li, prev_filled,
                                         pre_k[li].data() + row * kd,
                                         pre_v[li].data() + row * kd, commit_n);
            }
          }
        }
        text.kv_.SetFilled(prev_filled + commit_n);
        if (text.blocked_kv_.active()) {
          text.blocked_kv_.SetFilled(prev_filled + commit_n);
        }
      }
    };
    if (batch_.empty())
      commit(*this, 0, append_kv ? T : 1);
    else
      for (std::size_t t = 0; t < T; ++t)
        commit(*batch_[t], t, 1);
    lap(10);
    return true;
  }

  NpuQuantGemmEngine* engine_ = nullptr;
  bool host_ = false;  // weights are packed lazily at first use: keep the
                       // CpuPackScope chosen at Open
  template<class... A>
  bool PackNK(A&&... a) {
    CpuPackScope scope(host_);
    return engine_->PackMatrixNK(std::forward<A>(a)...);
  }
  /// The packed matrix `key`: kept in memory with `cache_weights`, else read
  /// into `local` for this call. Both have the same block layout, so results do
  /// not depend on how much memory is free.
  const QuantWeightMatrix* PackedRows(const std::string& key,
                                      std::span<const std::string> names,
                                      std::span<const std::size_t> Ns,
                                      std::size_t K, bool force_1024,
                                      QuantWeightMatrix* local,
                                      std::string* error) {
    if (!cfg_.cache_weights)
      return PackRows(names, Ns, K, force_1024, local, error) ? local : nullptr;
    auto it = wcache_.find(key);
    if (it == wcache_.end()) {
      auto m = std::make_unique<QuantWeightMatrix>();
      if (!PackRows(names, Ns, K, force_1024, m.get(), error))
        return nullptr;
      it = wcache_.emplace(key, std::move(m)).first;
    }
    return it->second.get();
  }

  /// Device-resident matrix of the tensors `names` (Ns[i] rows each) below each
  /// other, zero-padded to the packer's 256 grid; kept packed on disk.
  bool PackRows(std::span<const std::string> names,
                std::span<const std::size_t> Ns, std::size_t K, bool force_1024,
                QuantWeightMatrix* m, std::string* error) {
    CpuPackScope scope(host_);
    std::size_t rows = 0;
    for (const std::size_t n : Ns)
      rows += n;
    const NpuQuantMode mode = ModeFor(names[0]);
    const auto produce = [&](std::vector<float>* padded) {
      std::vector<float> all(rows * K), w;
      std::size_t row = 0;
      for (std::size_t i = 0; i < names.size(); ++i) {
        if (!reader_.ReadF32(names[i], Ns[i] * K, &w, error))
          return false;
        std::copy(w.begin(), w.end(), all.begin() + row * K);
        row += Ns[i];
      }
      *padded = PadNK(all.data(), rows, K);
      return true;
    };
    const auto key =
        reader_.PackKey(names, mode == NpuQuantMode::kQ8Bfp16 ? "q8" : "q4");
    return engine_->PackCachedNK(key, produce, Up256(rows), Up256(K), mode, m,
                                 error, force_1024);
  }
  NpuQuantMode mode_ = NpuQuantMode::kQ8Bfp16;
  Qwen3NpuDecoderConfig cfg_;
  NpuShardReader reader_;
  std::span<Qwen3NpuDecoderState* const> batch_;  // during DecodeStepBatch
  bool host_batch_ = true;
  std::size_t synced_pos_ = 0;  // positions whose fused-layer rows the host has
  std::unordered_map<std::string, std::unique_ptr<QuantWeightMatrix>> wcache_;
  std::unordered_map<std::string, HostQ8Rows> host_rows_;
  std::unordered_map<std::string, RowQ8Head> rowq8_cache_;
  std::unordered_map<std::string, HostLmHeadQ4> rowq4_cache_;
  std::vector<float> final_norm_w_;
  std::vector<LayerNorms> layer_norms_;
  std::unordered_map<std::string, std::unique_ptr<NpuLmHeadOp>> lm_head_cache_;
  qwen3_detail::RopeTab rope_;
  std::unordered_map<std::size_t, std::vector<float>> inject_;
  [[nodiscard]] bool InitDecodeLayers(std::string* error) {
    decode_layers_.clear();
    decode_layers_.reserve(cfg_.layers);
    const char* no_fused_env = std::getenv("MBUFO_NPU_NO_FUSED");
    const bool no_fused = !cfg_.fused_decode || !cfg_.decodes ||
                          (no_fused_env != nullptr ? no_fused_env[0] == '1'
                                                   : HostDecodeIsFaster());
    // Bisect switches (temporary diagnostics, remove after fused numerics pass):
    // MBUFO_NPU_NO_FUSED_GDN=1 forces linear_attention layers to fallback;
    // MBUFO_NPU_NO_FUSED_ATTN=1 forces full_attention layers to fallback.
    const char* nfg = std::getenv("MBUFO_NPU_NO_FUSED_GDN");
    const char* nfa = std::getenv("MBUFO_NPU_NO_FUSED_ATTN");
    const bool no_fused_gdn = (nfg != nullptr && nfg[0] == '1');
    const bool no_fused_attn = (nfa != nullptr && nfa[0] == '1');
    const char* req_fused_env = std::getenv("MBUFO_NPU_REQUIRE_FUSED");
    const bool req_fused = (req_fused_env != nullptr && req_fused_env[0] == '1');
    const char* kdir_env = std::getenv("MBUFO_NPU_KERNELS_DIR");
#if defined(_WIN32)
    const std::string kdir = (kdir_env != nullptr && kdir_env[0] != '\0')
                                 ? std::string(kdir_env)
                                 : std::string("C:/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm");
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
      if (!no_fused && !no_fused_attn && !cfg_.lfm3 &&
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
      } else if (!no_fused && !no_fused_gdn && !cfg_.lfm3 &&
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

  struct GdnConstEntry {
    std::vector<float> conv_w, a_log, dt_bias, gdn_norm_w;
  };
  std::unordered_map<std::size_t, GdnConstEntry> gdn_const_cache_;
  std::vector<std::unique_ptr<IDecodeLayerOp>> decode_layers_;
  std::unique_ptr<hrx::bo> shared_x_bo_;
  std::unique_ptr<hrx::bo> gdn_pp_in_bo_, gdn_pp_out_bo_;
};

}  // namespace mbufo::core::npu
