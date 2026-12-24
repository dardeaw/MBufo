#pragma once
// Vectorized host work shared by the FLUX and Z-Image DiT blocks: QK norm with
// RoPE, SwiGLU, row copies and cached norm weights.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu::dit {

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#define MBUFO_DIT_AVX512 1
__attribute__((target("avx512f"))) inline std::size_t SwigluRowAvx512(
    const float* g, const float* u, float* dst, std::size_t n) {
  const __m512 one = _mm512_set1_ps(1.0F);
  std::size_t c = 0;
  for (; c + 16 <= n; c += 16) {
    const __m512 x = _mm512_loadu_ps(g + c);
    const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), x));
    _mm512_storeu_ps(dst + c,
                     _mm512_mul_ps(_mm512_div_ps(x, _mm512_add_ps(one, e)),
                                   _mm512_loadu_ps(u + c)));
  }
  return c;
}

__attribute__((target("avx512f"))) inline void HeadNormRopeAvx512(
    float* x, const float* w, const float* co, const float* so, std::size_t hd,
    float eps) {
  __m512d s0 = _mm512_setzero_pd(), s1 = _mm512_setzero_pd();
  for (std::size_t i = 0; i < hd; i += 16) {
    const __m512d a = _mm512_cvtps_pd(_mm256_loadu_ps(x + i));
    const __m512d b = _mm512_cvtps_pd(_mm256_loadu_ps(x + i + 8));
    s0 = _mm512_fmadd_pd(a, a, s0);
    s1 = _mm512_fmadd_pd(b, b, s1);
  }
  const double ss = _mm512_reduce_add_pd(_mm512_add_pd(s0, s1));
  const __m512 inv = _mm512_set1_ps(
      static_cast<float>(1.0 / std::sqrt(ss / static_cast<double>(hd) + eps)));
  for (std::size_t i = 0; i < hd; i += 16) {
    const __m512 v = _mm512_mul_ps(_mm512_mul_ps(_mm512_loadu_ps(x + i), inv),
                                   _mm512_loadu_ps(w + i));
    // (x0, x1) -> (x0 c - x1 s, x1 c + x0 s) on adjacent pairs.
    const __m512 swapped = _mm512_permute_ps(v, 0xB1);
    _mm512_storeu_ps(
        x + i,
        _mm512_fmaddsub_ps(v, _mm512_loadu_ps(co + i),
                           _mm512_mul_ps(swapped, _mm512_loadu_ps(so + i))));
  }
}
#endif

inline bool DitHasAvx512() {
#ifdef MBUFO_DIT_AVX512
  static const bool ok = __builtin_cpu_supports("avx512f");
  return ok;
#else
  return false;
#endif
}

/// dst = SiLU(g) * u over n channels; dst may alias g.
inline void SwigluRow(const float* g, const float* u, float* dst,
                      std::size_t n) {
  std::size_t c = 0;
#ifdef MBUFO_DIT_AVX512
  if (DitHasAvx512())
    c = SwigluRowAvx512(g, u, dst, n);
#endif
  for (; c < n; ++c)
    dst[c] = (g[c] / (1.0F + std::exp(-g[c]))) * u[c];
}

/// Per-head RMS norm with weight w[hd], then adjacent-pair RoPE with one
/// table row per token, in place over x [rows, heads * hd].
inline void HeadNormRope(float* x, std::size_t rows, std::size_t heads,
                         std::size_t hd, const float* w, const float* cos_t,
                         const float* sin_t, float eps) {
  PoolFor(
      rows,
      [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
          const float* co = cos_t + r * hd;
          const float* so = sin_t + r * hd;
          for (std::size_t h = 0; h < heads; ++h) {
            float* v = x + (r * heads + h) * hd;
#ifdef MBUFO_DIT_AVX512
            if (hd % 16 == 0 && DitHasAvx512()) {
              HeadNormRopeAvx512(v, w, co, so, hd, eps);
              continue;
            }
#endif
            double ss = 0.0;
            for (std::size_t i = 0; i < hd; ++i)
              ss += static_cast<double>(v[i]) * static_cast<double>(v[i]);
            const float inv = static_cast<float>(
                1.0 / std::sqrt(ss / static_cast<double>(hd) + eps));
            for (std::size_t i = 0; i < hd; i += 2) {
              const float x0 = v[i] * inv * w[i];
              const float x1 = v[i + 1] * inv * w[i + 1];
              v[i] = x0 * co[i] - x1 * so[i];
              v[i + 1] = x1 * co[i + 1] + x0 * so[i + 1];
            }
          }
        }
      },
      16);
}

/// Copies rows [T, n] between strided token-major buffers on the host pool.
inline void CopyRows(const float* src, std::size_t src_stride, float* dst,
                     std::size_t dst_stride, std::size_t T, std::size_t n) {
  PoolFor(
      T,
      [&](std::size_t t0, std::size_t t1) {
        for (std::size_t t = t0; t < t1; ++t)
          std::copy(src + t * src_stride, src + t * src_stride + n,
                    dst + t * dst_stride);
      },
      16);
}

/// Small fp32 weights (norm vectors) read once.
class SmallWeights {
public:
  /// Null with *error set when the tensor cannot be read.
  const float* Get(NpuShardReader& reader, const std::string& name,
                   std::size_t n, std::string* error) {
    auto it = cache_.find(name);
    if (it == cache_.end()) {
      std::vector<float> w;
      if (!reader.ReadF32(name, n, &w, error))
        return nullptr;
      it = cache_.emplace(name, std::move(w)).first;
    }
    return it->second.data();
  }

private:
  std::unordered_map<std::string, std::vector<float>> cache_;
};

}  // namespace mbufo::core::npu::dit
