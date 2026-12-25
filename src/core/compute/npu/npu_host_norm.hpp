#pragma once
// Shared host GroupNorm for the NPU code (VAE decoder, TTS vocoder, engine op library).
// Layout: channels-last [positions, channels] (NHWC / token-major), `groups` channel groups,
// statistics over (positions x channels-in-group) in double. Optional fused SiLU so the
// activation does not need a second pass; an NPU version keeps this exact signature.

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <mutex>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
/// Adds one row's per-group sums and sums of squares; cg is a multiple of 4.
__attribute__((target("avx512f,fma"))) inline void GroupSumsRowAvx(
    const float* row, std::size_t groups, std::size_t cg, double* s,
    double* s2) {
  for (std::size_t g = 0; g < groups; ++g, row += cg) {
    __m256d a = _mm256_setzero_pd(), b = _mm256_setzero_pd();
    for (std::size_t k = 0; k < cg; k += 4) {
      const __m256d v = _mm256_cvtps_pd(_mm_loadu_ps(row + k));
      a = _mm256_add_pd(a, v);
      b = _mm256_fmadd_pd(v, v, b);
    }
    s[g] += _mm512_reduce_add_pd(_mm512_zextpd256_pd512(a));
    s2[g] += _mm512_reduce_add_pd(_mm512_zextpd256_pd512(b));
  }
}

/// row = SiLU(row * sc + sh) over the leading n (a multiple of 16) channels.
__attribute__((target("avx512f"))) inline void ScaleSiluRowAvx(float* row,
                                                               const float* sc,
                                                               const float* sh,
                                                               std::size_t n) {
  const __m512 one = _mm512_set1_ps(1.0F);
  for (std::size_t c = 0; c < n; c += 16) {
    const __m512 v = _mm512_add_ps(
        _mm512_mul_ps(_mm512_loadu_ps(row + c), _mm512_loadu_ps(sc + c)),
        _mm512_loadu_ps(sh + c));
    const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), v));
    _mm512_storeu_ps(row + c, _mm512_div_ps(v, _mm512_add_ps(one, e)));
  }
}
#endif

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx512f,fma"))) inline double SquareSumAvx(
    const float* x, std::size_t n, double pre) {
  const __m512d p = _mm512_set1_pd(pre);
  __m512d a = _mm512_setzero_pd(), b = a;
  for (std::size_t i = 0; i < n; i += 16) {
    const __m512d u = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i)), p);
    const __m512d v =
        _mm512_mul_pd(_mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8)), p);
    a = _mm512_fmadd_pd(u, u, a);
    b = _mm512_fmadd_pd(v, v, b);
  }
  return _mm512_reduce_add_pd(_mm512_add_pd(a, b));
}
#endif

/// y = x * pre / sqrt(mean((x * pre)^2) + eps) * w, sum in double. w may be
/// null (all ones); y may be x.
inline void RmsNormRow(const float* x, const float* w, std::size_t n,
                       double eps, float pre, float* y) {
  double ss = 0.0;
  std::size_t i0 = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    i0 = n / 16 * 16;
    ss = SquareSumAvx(x, i0, pre);
  }
#endif
  for (std::size_t i = i0; i < n; ++i) {
    const double v = double(x[i]) * pre;
    ss += v * v;
  }
  const float inv =
      static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(n) + eps));
  if (w == nullptr) {
    for (std::size_t i = 0; i < n; ++i)
      y[i] = x[i] * pre * inv;
  } else {
    for (std::size_t i = 0; i < n; ++i)
      y[i] = x[i] * pre * inv * w[i];
  }
}

/// In place: x[i*c+ch] = (x - mean_g) * rsqrt(var_g + eps) * gamma[ch] + beta[ch], then SiLU
/// when `silu`. c must be a multiple of groups.
inline void GroupNormChannelsLast(float* x, std::size_t positions, std::size_t c,
                                  std::size_t groups, const float* gamma,
                                  const float* beta, double eps, bool silu) {
  const std::size_t cg = c / groups;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
#endif
  std::vector<float> sc(c), sh(c);
  std::vector<double> gs(groups, 0.0), gs2(groups, 0.0);
  std::mutex red_mu;
  // Single sequential streaming pass over positions: avoids reading large NHWC
  // tensors `groups` (32) separate times with strided access.
  PoolFor(positions, [&](std::size_t p0, std::size_t p1) {
    std::vector<double> ls(groups, 0.0), ls2(groups, 0.0);
    for (std::size_t i = p0; i < p1; ++i) {
      const float* row = x + i * c;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
      if (avx512 && cg % 4 == 0) {
        GroupSumsRowAvx(row, groups, cg, ls.data(), ls2.data());
        continue;
      }
#endif
      for (std::size_t gi = 0; gi < groups; ++gi) {
        const std::size_t ch0 = gi * cg;
        double s = 0.0, s2 = 0.0;
        for (std::size_t k = 0; k < cg; ++k) {
          const double v = row[ch0 + k];
          s += v;
          s2 += v * v;
        }
        ls[gi] += s;
        ls2[gi] += s2;
      }
    }
    std::lock_guard<std::mutex> lk(red_mu);
    for (std::size_t gi = 0; gi < groups; ++gi) {
      gs[gi] += ls[gi];
      gs2[gi] += ls2[gi];
    }
  }, 64);
  const double n = static_cast<double>(cg * positions);
  for (std::size_t gi = 0; gi < groups; ++gi) {
    const double mean = gs[gi] / n;
    const double inv = 1.0 / std::sqrt(gs2[gi] / n - mean * mean + eps);
    for (std::size_t ch = gi * cg; ch < (gi + 1) * cg; ++ch) {
      sc[ch] = static_cast<float>(inv * gamma[ch]);
      sh[ch] = static_cast<float>(beta[ch] - mean * inv * gamma[ch]);
    }
  }
  PoolFor(positions, [&](std::size_t p0, std::size_t p1) {
    for (std::size_t i = p0; i < p1; ++i) {
      float* row = x + i * c;
      std::size_t ch0 = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
      if (avx512 && silu) {
        ch0 = c / 16 * 16;
        ScaleSiluRowAvx(row, sc.data(), sh.data(), ch0);
      }
#endif
      for (std::size_t ch = ch0; ch < c; ++ch) {
        const float v = row[ch] * sc[ch] + sh[ch];
        row[ch] = silu ? v / (1.0F + std::exp(-v)) : v;
      }
    }
  }, 64);
}

}  // namespace mbufo::core::npu
namespace mbufo::core::npu {

/// Gated RMSNorm (Qwen3.5 / D3-Lite linear attention): for each token and each of `heads` groups of
/// width d: o = w[j] * (o * rsqrt(mean(o^2) + eps)) * silu(z). o is updated in place; token t's o row
/// starts at o + t*ldo, z row at z + t*ldz (z can be a column slice of a wider projection). Sum of
/// squares in double; AVX-512 for the scale-and-gate pass (scalar tail / fallback).
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx512f"))) inline void GatedRmsRowAvx(float* o, const float* z, const float* w,
                                                               std::size_t d, float inv) {
  const __m512 vi = _mm512_set1_ps(inv);
  for (std::size_t j = 0; j + 16 <= d; j += 16) {
    const __m512 zz = _mm512_loadu_ps(z + j);
    const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), zz));
    const __m512 sz = _mm512_div_ps(zz, _mm512_add_ps(_mm512_set1_ps(1.0F), e));
    const __m512 v = _mm512_mul_ps(_mm512_loadu_ps(w + j), _mm512_mul_ps(_mm512_loadu_ps(o + j), vi));
    _mm512_storeu_ps(o + j, _mm512_mul_ps(v, sz));
  }
}
#endif

inline void GatedRmsNorm(float* o, std::size_t ldo, const float* z, std::size_t ldz, std::size_t tokens,
                         std::size_t heads, std::size_t d, const float* w, float eps) {
  PoolFor(tokens, [&](std::size_t b, std::size_t e) {
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    static const bool avx512 = __builtin_cpu_supports("avx512f");
#endif
    for (std::size_t t = b; t < e; ++t)
      for (std::size_t h = 0; h < heads; ++h) {
        float* oo = o + t * ldo + h * d;
        const float* zz = z + t * ldz + h * d;
        double ss = 0;
        for (std::size_t j = 0; j < d; ++j) ss += double(oo[j]) * oo[j];
        const float inv = 1.0F / std::sqrt(float(ss / d) + eps);
        std::size_t j0 = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
        if (avx512) {
          GatedRmsRowAvx(oo, zz, w, d, inv);
          j0 = d / 16 * 16;
        }
#endif
        for (std::size_t j = j0; j < d; ++j) oo[j] = w[j] * (oo[j] * inv) * (zz[j] / (1.0F + std::exp(-zz[j])));
      }
  }, 4);
}

}  // namespace mbufo::core::npu