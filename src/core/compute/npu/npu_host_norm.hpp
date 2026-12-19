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

/// In place: x[i*c+ch] = (x - mean_g) * rsqrt(var_g + eps) * gamma[ch] + beta[ch], then SiLU
/// when `silu`. c must be a multiple of groups.
inline void GroupNormChannelsLast(float* x, std::size_t positions, std::size_t c,
                                  std::size_t groups, const float* gamma,
                                  const float* beta, double eps, bool silu) {
  const std::size_t cg = c / groups;
  std::vector<float> sc(c), sh(c);
  std::vector<double> gs(groups, 0.0), gs2(groups, 0.0);
  std::mutex red_mu;
  // Single sequential streaming pass over positions: avoids reading large NHWC
  // tensors `groups` (32) separate times with strided access.
  PoolFor(positions, [&](std::size_t p0, std::size_t p1) {
    std::vector<double> ls(groups, 0.0), ls2(groups, 0.0);
    for (std::size_t i = p0; i < p1; ++i) {
      const float* row = x + i * c;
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
      for (std::size_t ch = 0; ch < c; ++ch) {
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
#if defined(__GNUC__) && defined(__x86_64__)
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
#if defined(__GNUC__) && defined(__x86_64__)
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
#if defined(__GNUC__) && defined(__x86_64__)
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