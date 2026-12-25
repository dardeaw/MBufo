#pragma once
// Host int8 matrix for one or a few activation rows (token decode).
//
// Sending a small matrix to the NPU costs a dispatch and a sync whatever its
// size, so a layer without a fused decode kernel spends most of a token
// waiting. For up to kHostRows rows the host multiply is limited by memory
// bandwidth only: one byte per weight.
//
// Many rows (the host's share of a prompt, beside the NPU) are limited by
// arithmetic instead: there both sides become bf16, the activation format of
// the NPU, and the host multiplies pairs.
//
// Weights are symmetric int8 with one scale per 64 columns; the activations of
// a few rows stay float, so large ones do not cost precision in small ones.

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

  /// Whether many rows take the bf16 path, about three times as fast.
  [[nodiscard]] static bool FastManyRows() noexcept {
#if defined(MBUFO_HOST_Q8_ROWS)
    static const bool ok = __builtin_cpu_supports("avx512bf16") != 0;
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

  /// y[m * stride + n] = sum_k x[m, k] * w[n, k] for m < rows. stride 0 is
  /// the number of matrix rows.
  void Multiply(const float* x, std::size_t rows, float* y,
                std::size_t y_stride = 0) const {
    const std::size_t ys = y_stride != 0 ? y_stride : n_;
#if defined(MBUFO_HOST_Q8_ROWS)
    if (rows > kFewRows && FastManyRows()) {
      MultiplyMany(x, rows, y, ys);
      return;
    }
    const float* in = x;
    std::vector<float> padded;
    std::size_t xs = k_;
    if (k_ % kGroup != 0) {
      xs = groups_ * kGroup;
      padded.assign(rows * xs, 0.0F);
      for (std::size_t m = 0; m < rows; ++m)
        std::copy_n(x + m * k_, k_, padded.data() + m * xs);
      in = padded.data();
    }
    PoolFor(
        n_,
        [&](std::size_t b, std::size_t e) { Range(in, xs, rows, b, e, y, ys); },
        32);
#else
    (void)x;
    (void)rows;
    (void)y;
    (void)ys;
#endif
  }

private:
  static constexpr std::size_t kFewRows = 8;
#if defined(MBUFO_HOST_Q8_ROWS)
#define MBUFO_BF16_TARGET \
  __attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
  static constexpr std::size_t kBlockN = 32;    // weight rows widened at a time
  static constexpr std::size_t kBlockK = 2560;  // columns that fit the L1 cache

  void MultiplyMany(const float* x, std::size_t rows, float* y,
                    std::size_t ys) const {
    const std::size_t width = groups_ * kGroup;
    std::vector<std::uint16_t> xb(rows * width);
    PoolFor(
        rows,
        [&](std::size_t b, std::size_t e) {
          std::vector<float> row(width, 0.0F);
          for (std::size_t m = b; m < e; ++m) {
            std::copy_n(x + m * k_, k_, row.data());
            ToBf16(row.data(), width, xb.data() + m * width);
          }
        },
        8);
    PoolFor((n_ + kBlockN - 1) / kBlockN,
            [&](std::size_t b, std::size_t e) {
              std::vector<std::uint16_t> w(kBlockN * kBlockK);
              for (std::size_t n0 = b * kBlockN; n0 < std::min(n_, e * kBlockN);
                   n0 += kBlockN) {
                const std::size_t cols = std::min(kBlockN, n_ - n0);
                for (std::size_t k0 = 0; k0 < width; k0 += kBlockK) {
                  const std::size_t len = std::min(kBlockK, width - k0);
                  for (std::size_t i = 0; i < cols; ++i)
                    Widen(n0 + i, k0, len, w.data() + i * kBlockK);
                  std::size_t m = 0;
                  for (; m + 6 <= rows; m += 6)
                    Panel<6>(xb.data() + m * width + k0, width, w.data(), len,
                             cols, k0 == 0, y + m * ys + n0, ys);
                  for (; m + 2 <= rows; m += 2)
                    Panel<2>(xb.data() + m * width + k0, width, w.data(), len,
                             cols, k0 == 0, y + m * ys + n0, ys);
                  if (m < rows)
                    Panel<1>(xb.data() + m * width + k0, width, w.data(), len,
                             cols, k0 == 0, y + m * ys + n0, ys);
                }
              }
            },
            1);
  }

  MBUFO_BF16_TARGET static void ToBf16(const float* x, std::size_t n,
                                       std::uint16_t* out) {
    for (std::size_t i = 0; i < n; i += 32)
      _mm512_storeu_si512(
          out + i, (__m512i)_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16),
                                                _mm512_loadu_ps(x + i)));
  }

  /// Columns [k0, k0 + len) of weight row n, scaled, as bf16.
  MBUFO_BF16_TARGET void Widen(std::size_t n, std::size_t k0, std::size_t len,
                               std::uint16_t* out) const {
    const std::int8_t* w = w_.data() + n * groups_ * kGroup + k0;
    const float* s = scale_.data() + n * groups_ + k0 / kGroup;
    for (std::size_t k = 0; k < len; k += 32) {
      const __m512 scale = _mm512_set1_ps(s[k / kGroup]);
      const auto part = [&](std::size_t i) MBUFO_BF16_TARGET {
        const __m128i bytes =
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + k + i));
        return _mm512_mul_ps(scale,
                             _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(bytes)));
      };
      _mm512_storeu_si512(out + k,
                          (__m512i)_mm512_cvtne2ps_pbh(part(16), part(0)));
    }
  }

  /// R activation rows against `cols` widened weight rows.
  template<int R>
  MBUFO_BF16_TARGET static void Panel(const std::uint16_t* x,
                                      std::size_t x_stride,
                                      const std::uint16_t* w, std::size_t len,
                                      std::size_t cols, bool first, float* y,
                                      std::size_t ys) {
    std::size_t c = 0;
    for (; c + 4 <= cols; c += 4)
      Tile<R, 4>(x, x_stride, w + c * kBlockK, len, first, y + c, ys);
    for (; c < cols; ++c)
      Tile<R, 1>(x, x_stride, w + c * kBlockK, len, first, y + c, ys);
  }

  template<int R, int C>
  MBUFO_BF16_TARGET static void Tile(const std::uint16_t* x,
                                     std::size_t x_stride,
                                     const std::uint16_t* w, std::size_t len,
                                     bool first, float* y, std::size_t ys) {
    __m512 sum[R][C];
    // Unrolled by hand: at -O2 the sums would live in memory.
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r)
#pragma GCC unroll 8
      for (int c = 0; c < C; ++c)
        sum[r][c] = _mm512_setzero_ps();
    for (std::size_t k = 0; k < len; k += 32) {
      __m512bh wv[C];
#pragma GCC unroll 8
      for (int c = 0; c < C; ++c)
        wv[c] = (__m512bh)_mm512_loadu_si512(
            w + static_cast<std::size_t>(c) * kBlockK + k);
#pragma GCC unroll 8
      for (int r = 0; r < R; ++r) {
        const __m512bh xv = (__m512bh)_mm512_loadu_si512(
            x + static_cast<std::size_t>(r) * x_stride + k);
#pragma GCC unroll 8
        for (int c = 0; c < C; ++c)
          sum[r][c] = _mm512_dpbf16_ps(sum[r][c], xv, wv[c]);
      }
    }
#pragma GCC unroll 8
    for (int r = 0; r < R; ++r) {
      float* out = y + static_cast<std::size_t>(r) * ys;
#pragma GCC unroll 8
      for (int c = 0; c < C; ++c)
        out[c] = (first ? 0.0F : out[c]) + _mm512_reduce_add_ps(sum[r][c]);
    }
  }
#undef MBUFO_BF16_TARGET

  __attribute__((target("avx512f"))) void Range(const float* x,
                                                std::size_t stride,
                                                std::size_t rows, std::size_t b,
                                                std::size_t e, float* y,
                                                std::size_t ys) const {
    // A few rows of activations and a block of weights stay in the core's
    // cache together.
    constexpr std::size_t kBlock = 64;
    for (std::size_t n0 = b; n0 < e; n0 += kBlock) {
      const std::size_t n1 = std::min(e, n0 + kBlock);
      std::size_t m = 0;
      for (; m + 8 <= rows; m += 8)
        for (std::size_t n = n0; n < n1; ++n)
          Dot<8>(x + m * stride, stride, n, y + m * ys, ys);
      for (; m + 4 <= rows; m += 4)
        for (std::size_t n = n0; n < n1; ++n)
          Dot<4>(x + m * stride, stride, n, y + m * ys, ys);
      for (; m + 2 <= rows; m += 2)
        for (std::size_t n = n0; n < n1; ++n)
          Dot<2>(x + m * stride, stride, n, y + m * ys, ys);
      for (; m < rows; ++m)
        for (std::size_t n = n0; n < n1; ++n)
          Dot<1>(x + m * stride, stride, n, y + m * ys, ys);
    }
  }

  /// Weight row n against R activation rows: the weights are read and widened
  /// once. A row's result does not depend on R.
  template<int R>
  __attribute__((target("avx512f"), always_inline)) void Dot(
      const float* x, std::size_t stride, std::size_t n, float* y,
      std::size_t ys) const {
    const std::int8_t* w = w_.data() + n * groups_ * kGroup;
    const float* s = scale_.data() + n * groups_;
    __m512 sum[R];
#pragma GCC unroll 8
    for (int m = 0; m < R; ++m)
      sum[m] = _mm512_setzero_ps();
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
#pragma GCC unroll 8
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
      y[static_cast<std::size_t>(m) * ys + n] = _mm512_reduce_add_ps(sum[m]);
  }
#endif

  std::size_t n_ = 0, k_ = 0, groups_ = 0;
  std::vector<std::int8_t> w_;
  std::vector<float> scale_;
};

}  // namespace mbufo::core::npu
