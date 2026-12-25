#pragma once
// Host int8 matrix for one or a few activation rows (token decode).
//
// Sending a small matrix to the NPU costs a dispatch and a sync whatever its
// size, so a layer without a fused decode kernel spends most of a token
// waiting. For up to kHostRows rows the host multiply is limited by memory
// bandwidth only: one byte per weight.
//
// Weights are symmetric int8 with one scale per 64 columns; activations stay
// float, so large activations do not cost precision in the small ones.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "src/core/compute/npu/npu_host_threads.hpp"

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
#include <immintrin.h>
#define MBUFO_HOST_Q8_ROWS 1
#endif

namespace mbufo::core::npu {

class HostQ8Rows {
public:
  static constexpr std::size_t kHostRows = 4;
  static constexpr std::size_t kGroup = 64;

  [[nodiscard]] static bool Supported() noexcept {
#if defined(MBUFO_HOST_Q8_ROWS)
    static const bool ok = __builtin_cpu_supports("avx512f") != 0;
    return ok;
#else
    return false;
#endif
  }

  void Set(const float* f, std::size_t n, std::size_t k) {
    n_ = n;
    k_ = k;
    groups_ = (k + kGroup - 1) / kGroup;
    w_.assign(n * groups_ * kGroup, 0);
    scale_.resize(n * groups_);
    PoolFor(
        n,
        [&](std::size_t b, std::size_t e) {
          for (std::size_t r = b; r < e; ++r) {
            for (std::size_t g = 0; g < groups_; ++g) {
              const float* src = f + r * k + g * kGroup;
              const std::size_t len = std::min(kGroup, k - g * kGroup);
              float peak = 0.0F;
              for (std::size_t i = 0; i < len; ++i)
                peak = std::max(peak, std::fabs(src[i]));
              scale_[r * groups_ + g] = peak / 127.0F;
              const float inv = peak > 0.0F ? 127.0F / peak : 0.0F;
              std::int8_t* dst = w_.data() + (r * groups_ + g) * kGroup;
              for (std::size_t i = 0; i < len; ++i)
                dst[i] = static_cast<std::int8_t>(std::lrintf(src[i] * inv));
            }
          }
        },
        16);
  }

  /// y[m, n] = sum_k x[m, k] * w[n, k] for m < rows, rows <= kHostRows.
  void Multiply(const float* x, std::size_t rows, float* y) const {
#if defined(MBUFO_HOST_Q8_ROWS)
    const float* in = x;
    std::vector<float> padded;
    std::size_t stride = k_;
    if (k_ % kGroup != 0) {
      stride = groups_ * kGroup;
      padded.assign(rows * stride, 0.0F);
      for (std::size_t m = 0; m < rows; ++m)
        std::copy_n(x + m * k_, k_, padded.data() + m * stride);
      in = padded.data();
    }
    PoolFor(
        n_,
        [&](std::size_t b, std::size_t e) { Range(in, stride, rows, b, e, y); },
        32);
#else
    (void)x;
    (void)rows;
    (void)y;
#endif
  }

private:
#if defined(MBUFO_HOST_Q8_ROWS)
  __attribute__((target("avx512f"))) void Range(const float* x,
                                                std::size_t stride,
                                                std::size_t rows, std::size_t b,
                                                std::size_t e, float* y) const {
    for (std::size_t n = b; n < e; ++n) {
      std::size_t m = 0;
      for (; m + 4 <= rows; m += 4)
        Dot<4>(x + m * stride, stride, n, y + m * n_);
      for (; m + 2 <= rows; m += 2)
        Dot<2>(x + m * stride, stride, n, y + m * n_);
      if (m < rows)
        Dot<1>(x + m * stride, stride, n, y + m * n_);
    }
  }

  /// Weight row n against R activation rows: the weights are read and widened
  /// once. A row's result does not depend on R.
  template<int R>
  __attribute__((target("avx512f"), always_inline)) void Dot(const float* x,
                                                             std::size_t stride,
                                                             std::size_t n,
                                                             float* y) const {
    const std::int8_t* w = w_.data() + n * groups_ * kGroup;
    const float* s = scale_.data() + n * groups_;
    __m512 sum[R];
    for (__m512& v : sum)
      v = _mm512_setzero_ps();
    for (std::size_t g = 0; g < groups_; ++g) {
      const __m512i bytes = _mm512_loadu_si512(w + g * kGroup);
      const __m512 w0 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_castsi512_si128(bytes)));
      const __m512 w1 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(bytes, 1)));
      const __m512 w2 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(bytes, 2)));
      const __m512 w3 = _mm512_cvtepi32_ps(
          _mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(bytes, 3)));
      const __m512 scale = _mm512_set1_ps(s[g]);
      for (int m = 0; m < R; ++m) {
        const float* xg = x + static_cast<std::size_t>(m) * stride + g * kGroup;
        __m512 a = _mm512_mul_ps(w0, _mm512_loadu_ps(xg));
        __m512 c = _mm512_mul_ps(w1, _mm512_loadu_ps(xg + 16));
        a = _mm512_fmadd_ps(w2, _mm512_loadu_ps(xg + 32), a);
        c = _mm512_fmadd_ps(w3, _mm512_loadu_ps(xg + 48), c);
        sum[m] = _mm512_fmadd_ps(_mm512_add_ps(a, c), scale, sum[m]);
      }
    }
    for (int m = 0; m < R; ++m)
      y[static_cast<std::size_t>(m) * n_ + n] = _mm512_reduce_add_ps(sum[m]);
  }
#endif

  std::size_t n_ = 0, k_ = 0, groups_ = 0;
  std::vector<std::int8_t> w_;
  std::vector<float> scale_;
};

}  // namespace mbufo::core::npu
