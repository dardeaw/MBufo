#pragma once
// Shared host activations for the NPU code: GeGLU (EmbeddingGemma 2 FFN and per-layer-input gate)
// and Snake (TTS vocoder). Both are AVX-512 vectorised with a scalar fallback / tail.

#include <immintrin.h>

#include <cmath>
#include <cstddef>

#include "src/core/compute/npu/npu_host_math.hpp"

namespace mbufo::core::npu {

inline float GeluTanhScalar(float x) {
  const float u = 0.7978845608028654F * (x + 0.044715F * x * x * x);
  return 0.5F * x * (1.0F + std::tanh(u));
}

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
/// tanh via exp: 1 - 2 / (exp(2u) + 1), inputs clamped to +-15 (tanh is +-1 to float precision there).
__attribute__((target("avx512f"))) inline __m512 Tanh512(__m512 u) {
  u = _mm512_min_ps(_mm512_max_ps(u, _mm512_set1_ps(-15.0F)), _mm512_set1_ps(15.0F));
  const __m512 e = Exp512(_mm512_add_ps(u, u));
  return _mm512_sub_ps(_mm512_set1_ps(1.0F),
                       _mm512_div_ps(_mm512_set1_ps(2.0F), _mm512_add_ps(e, _mm512_set1_ps(1.0F))));
}

__attribute__((target("avx512f"))) inline void GeGluTanhAvx(const float* g, const float* u, float* out,
                                                             std::size_t n16) {
  const __m512 k0 = _mm512_set1_ps(0.7978845608028654F), k1 = _mm512_set1_ps(0.044715F),
               half = _mm512_set1_ps(0.5F), one = _mm512_set1_ps(1.0F);
  for (std::size_t i = 0; i < n16; i += 16) {
    const __m512 x = _mm512_loadu_ps(g + i);
    const __m512 x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
    const __m512 t = Tanh512(_mm512_mul_ps(k0, _mm512_fmadd_ps(k1, x3, x)));
    const __m512 ge = _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(one, t));
    _mm512_storeu_ps(out + i, _mm512_mul_ps(ge, _mm512_loadu_ps(u + i)));
  }
}

/// Tanh-form GELU over n16 floats, a multiple of 16; out may alias x.
__attribute__((target("avx512f"))) inline void GeluTanhAvx(const float* in,
                                                           float* out,
                                                           std::size_t n16) {
  const __m512 k0 = _mm512_set1_ps(0.7978845608028654F),
               k1 = _mm512_set1_ps(0.044715F), half = _mm512_set1_ps(0.5F),
               one = _mm512_set1_ps(1.0F);
  for (std::size_t i = 0; i < n16; i += 16) {
    const __m512 x = _mm512_loadu_ps(in + i);
    const __m512 x3 = _mm512_mul_ps(_mm512_mul_ps(x, x), x);
    const __m512 t = Tanh512(_mm512_mul_ps(k0, _mm512_fmadd_ps(k1, x3, x)));
    _mm512_storeu_ps(
        out + i, _mm512_mul_ps(_mm512_mul_ps(half, x), _mm512_add_ps(one, t)));
  }
}

/// sin(x)^2 for |x| up to a few thousand: Cody-Waite reduction by pi/2, Cephes sinf/cosf polynomials; the
/// quadrant only decides between sin(r)^2 and cos(r)^2.
__attribute__((target("avx512f"))) inline __m512 SinSq512(__m512 x) {
  const __m512 k = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(0.63661977236758F)), 0);
  __m512 r = _mm512_fnmadd_ps(k, _mm512_set1_ps(1.57079625129699707F), x);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(7.54978941586159635e-8F), r);
  r = _mm512_fnmadd_ps(k, _mm512_set1_ps(5.39030252995776476e-15F), r);
  const __m512 r2 = _mm512_mul_ps(r, r);
  __m512 sp = _mm512_set1_ps(-1.9515295891e-4F);
  sp = _mm512_fmadd_ps(sp, r2, _mm512_set1_ps(8.3321608736e-3F));
  sp = _mm512_fmadd_ps(sp, r2, _mm512_set1_ps(-1.6666654611e-1F));
  const __m512 s = _mm512_fmadd_ps(_mm512_mul_ps(sp, r2), r, r);
  __m512 cp = _mm512_set1_ps(2.443315711809948e-5F);
  cp = _mm512_fmadd_ps(cp, r2, _mm512_set1_ps(-1.388731625493765e-3F));
  cp = _mm512_fmadd_ps(cp, r2, _mm512_set1_ps(4.166664568298827e-2F));
  const __m512 c = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_mul_ps(cp, r2), r2), _mm512_set1_ps(1.0F),
                                   _mm512_fnmadd_ps(r2, _mm512_set1_ps(0.5F), _mm512_set1_ps(1.0F)));
  const __mmask16 odd = _mm512_test_epi32_mask(_mm512_cvtps_epi32(k), _mm512_set1_epi32(1));
  const __m512 v = _mm512_mask_blend_ps(odd, s, c);
  return _mm512_mul_ps(v, v);
}

__attribute__((target("avx512f"))) inline void SnakeRowAvx(const float* p, const float* ea, const float* ib,
                                                           float* o, std::size_t n16) {
  for (std::size_t c = 0; c < n16; c += 16) {
    const __m512 x = _mm512_loadu_ps(p + c);
    const __m512 s2 = SinSq512(_mm512_mul_ps(x, _mm512_loadu_ps(ea + c)));
    _mm512_storeu_ps(o + c, _mm512_fmadd_ps(s2, _mm512_loadu_ps(ib + c), x));
  }
}
#endif

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
/// u * sigmoid(g) over the leading n (a multiple of 16) floats.
__attribute__((target("avx512f"))) inline void SigmoidGateAvx(const float* u,
                                                              const float* g,
                                                              float* out,
                                                              std::size_t n) {
  const __m512 one = _mm512_set1_ps(1.0F);
  for (std::size_t i = 0; i < n; i += 16) {
    const __m512 e =
        Exp512(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(g + i)));
    _mm512_storeu_ps(
        out + i, _mm512_div_ps(_mm512_loadu_ps(u + i), _mm512_add_ps(one, e)));
  }
}

__attribute__((target("avx512f,fma"))) inline void AddProductAvx(
    const float* a, const float* b, float* y, std::size_t n) {
  for (std::size_t i = 0; i < n; i += 16)
    _mm512_storeu_ps(
        y + i, _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i),
                               _mm512_loadu_ps(y + i)));
}
#endif

/// out = u * sigmoid(g); out may alias either input.
inline void GluRow(const float* u, const float* g, float* out, std::size_t n) {
  std::size_t i = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    i = n / 16 * 16;
    SigmoidGateAvx(u, g, out, i);
  }
#endif
  for (; i < n; ++i)
    out[i] = u[i] / (1.0F + std::exp(-g[i]));
}

/// out = x * sigmoid(x); out may alias x.
inline void SiluRow(const float* x, float* out, std::size_t n) {
  GluRow(x, x, out, n);
}

/// y += a * b, element by element.
inline void AddProductRow(const float* a, const float* b, float* y,
                          std::size_t n) {
  std::size_t i = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    i = n / 16 * 16;
    AddProductAvx(a, b, y, i);
  }
#endif
  for (; i < n; ++i)
    y[i] += a[i] * b[i];
}

/// out[i] = gelu(gate[i]) * up[i]; tanh approximation (Gemma) or exact erf. out
/// may alias gate or up. GELU on n floats, tanh form or exact erf; out may
/// alias in.
inline void Gelu(const float* in, float* out, std::size_t n, bool tanh_form) {
  std::size_t i = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    i = n / 16 * 16;
    if (tanh_form)
      GeluTanhAvx(in, out, i);
    else
      GeluErf(in, out, i);
  }
#endif
  for (; i < n; ++i)
    out[i] = tanh_form
                 ? GeluTanhScalar(in[i])
                 : 0.5F * in[i] * (1.0F + std::erf(in[i] * 0.70710678118F));
}

inline void GeGlu(const float* gate, const float* up, float* out, std::size_t n, bool exact = false) {
  std::size_t i = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    if (exact) {
      GeluErf(gate, out, n / 16 * 16);
      for (std::size_t j = 0; j < n / 16 * 16; ++j) out[j] *= up[j];
    } else {
      GeGluTanhAvx(gate, up, out, n / 16 * 16);
    }
    i = n / 16 * 16;
  }
#endif
  for (; i < n; ++i) {
    const float g = gate[i];
    const float ge = exact ? 0.5F * g * (1.0F + std::erf(g * 0.70710678118F)) : GeluTanhScalar(g);
    out[i] = ge * up[i];
  }
}

/// Snake on token-major [T, C] rows: y = x + sin(x * ea[c])^2 * ib[c], where ea = exp(alpha) and
/// ib = 1 / (exp(beta) + 1e-9) (precomputed per channel). One row; callers parallelise over rows.
inline void SnakeRow(const float* p, const float* ea, const float* ib, float* o, std::size_t C) {
  std::size_t c = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    SnakeRowAvx(p, ea, ib, o, C / 16 * 16);
    c = C / 16 * 16;
  }
#endif
  for (; c < C; ++c) {
    const float sn = std::sin(p[c] * ea[c]);
    o[c] = p[c] + sn * sn * ib[c];
  }
}

}  // namespace mbufo::core::npu