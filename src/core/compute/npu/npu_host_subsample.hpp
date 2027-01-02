#pragma once
// The 8x convolutional subsampling in front of FastConformer encoders (Cohere
// Transcribe, Parakeet, Canary) on the host: a 3x3 stride-2 convolution, then
// twice a depthwise 3x3 stride-2 and a pointwise convolution, SiLU after the
// first and after every pointwise one. Time and frequency are zero-padded by
// one. Rows are time steps of [bin, channel].
//
// The first output is 16 times the mel in size, so it is never stored: each
// worker keeps the three rows that the next convolution reads.

#include <algorithm>
#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_bf16.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

#if defined(MBUFO_HOST_BF16_HAS_X86)
/// y = b + sum of v[k] * w[k] over whole vectors; returns the channels done.
__attribute__((target("avx512f"))) inline std::size_t ScaledSumRowAvx512(
    const float* v, const float* const* w, std::size_t taps, const float* b,
    float* y, std::size_t n) {
  std::size_t c = 0;
  for (; c + 16 <= n; c += 16) {
    __m512 s = _mm512_loadu_ps(b + c);
    for (std::size_t k = 0; k < taps; ++k)
      s = _mm512_fmadd_ps(_mm512_set1_ps(v[k]), _mm512_loadu_ps(w[k] + c), s);
    _mm512_storeu_ps(y + c, s);
  }
  return c;
}
/// y = b + sum of x[k] * w[k], element by element.
__attribute__((target("avx512f"))) inline std::size_t ProductSumRowAvx512(
    const float* const* x, const float* const* w, std::size_t taps,
    const float* b, float* y, std::size_t n) {
  std::size_t c = 0;
  for (; c + 16 <= n; c += 16) {
    __m512 s = _mm512_loadu_ps(b + c);
    for (std::size_t k = 0; k < taps; ++k)
      s = _mm512_fmadd_ps(_mm512_loadu_ps(x[k] + c), _mm512_loadu_ps(w[k] + c),
                          s);
    _mm512_storeu_ps(y + c, s);
  }
  return c;
}
#endif

class ConvSubsampler8x {
public:
  /// Weights [9, channels] (one tap of every channel is contiguous) for the
  /// convolutions, [channels, channels] for the pointwise ones.
  struct Conv {
    std::vector<float> w, b;
  };
  std::array<Conv, 3> conv;
  std::array<Conv, 2> point;

  /// `mel` [bins, frames] to `out` [*tokens, ceil(bins / 8) * channels].
  void Run(std::span<const float> mel, std::size_t frames, std::size_t bins,
           std::vector<float>* out, std::size_t* tokens) {
    const std::size_t C = conv[0].b.size();
    std::size_t T = (Half(frames) + 1) / 2, F = (Half(bins) + 1) / 2;
    between_.resize(T * F * C);
    FirstTwo(mel, frames, bins);
    for (std::size_t i = 0;; ++i) {
      std::vector<float>& x = i == 0 ? mixed_ : *out;
      const std::size_t rows = T * F;
      x.resize(rows * C);
      (void)NpuQuantGemmEngine::CpuGemmNK(between_.data(), rows,
                                          point[i].w.data(), C, C,
                                          point[i].b.data(), x.data());
      PoolFor(
          rows,
          [&](std::size_t r0, std::size_t r1) {
            SiluRow(x.data() + r0 * C, x.data() + r0 * C, (r1 - r0) * C);
          },
          64);
      if (i == 1)
        break;
      const std::size_t To = Half(T), Fo = Half(F), width = F * C;
      between_.resize(To * Fo * C);
      PoolFor(
          To,
          [&](std::size_t t0, std::size_t t1) {
            for (std::size_t t = t0; t < t1; ++t) {
              const float* rows3[3];
              for (std::size_t k = 0; k < 3; ++k)
                rows3[k] = Padded(t, k, T) ? nullptr
                                           : x.data() + (2 * t + k - 1) * width;
              DepthwiseRow(conv[2], rows3, F, between_.data() + t * Fo * C);
            }
          },
          2);
      T = To;
      F = Fo;
    }
    *tokens = T;
  }

private:
  static std::size_t Half(std::size_t n) { return (n + 1) / 2; }
  /// True when input row 2 * t + k - 1 is padding.
  static bool Padded(std::size_t t, std::size_t k, std::size_t n) {
    return 2 * t + k == 0 || 2 * t + k > n;
  }

  /// Time step `t` of the first convolution, after SiLU.
  void FirstRow(const float* mel, std::size_t T, std::size_t F, std::size_t t,
                float* y) const {
    const std::size_t C = conv[0].b.size();
    for (std::size_t q = 0; q < Half(F); ++q, y += C) {
      float v[9];
      const float* w[9];
      std::size_t n = 0;
      for (std::size_t k = 0; k < 9; ++k)
        if (!Padded(t, k / 3, T) && !Padded(q, k % 3, F)) {
          v[n] = mel[(2 * q + k % 3 - 1) * T + 2 * t + k / 3 - 1];
          w[n++] = conv[0].w.data() + k * C;
        }
      std::size_t c = 0;
#if defined(MBUFO_HOST_BF16_HAS_X86)
      if (HasAvx512FSimd())
        c = ScaledSumRowAvx512(v, w, n, conv[0].b.data(), y, C);
#endif
      for (; c < C; ++c) {
        y[c] = conv[0].b[c];
        for (std::size_t k = 0; k < n; ++k)
          y[c] += v[k] * w[k][c];
      }
      SiluRow(y, y, C);
    }
  }

  /// One time step of a depthwise convolution of three rows (null = padding).
  static void DepthwiseRow(const Conv& f, const float* const rows[3],
                           std::size_t F, float* y) {
    const std::size_t C = f.b.size();
    for (std::size_t q = 0; q < Half(F); ++q, y += C) {
      const float *x[9], *w[9];
      std::size_t n = 0;
      for (std::size_t k = 0; k < 9; ++k)
        if (rows[k / 3] != nullptr && !Padded(q, k % 3, F)) {
          x[n] = rows[k / 3] + (2 * q + k % 3 - 1) * C;
          w[n++] = f.w.data() + k * C;
        }
      std::size_t c = 0;
#if defined(MBUFO_HOST_BF16_HAS_X86)
      if (HasAvx512FSimd())
        c = ProductSumRowAvx512(x, w, n, f.b.data(), y, C);
#endif
      for (; c < C; ++c) {
        y[c] = f.b[c];
        for (std::size_t k = 0; k < n; ++k)
          y[c] += x[k][c] * w[k][c];
      }
    }
  }

  void FirstTwo(std::span<const float> mel, std::size_t T, std::size_t F) {
    const std::size_t C = conv[0].b.size(), T1 = Half(T), F1 = Half(F);
    const std::size_t width = F1 * C;
    PoolFor(
        Half(T1),
        [&](std::size_t t0, std::size_t t1) {
          constexpr std::size_t kNone = ~std::size_t{0};
          std::vector<float> ring(3 * width);
          std::size_t held[3] = {kNone, kNone, kNone};
          for (std::size_t t = t0; t < t1; ++t) {
            const float* rows[3];
            for (std::size_t k = 0; k < 3; ++k) {
              rows[k] = nullptr;
              if (Padded(t, k, T1))
                continue;
              const std::size_t at = 2 * t + k - 1;
              float* row = ring.data() + at % 3 * width;
              if (held[at % 3] != at)
                FirstRow(mel.data(), T, F, at, row);
              held[at % 3] = at;
              rows[k] = row;
            }
            DepthwiseRow(conv[1], rows, F1, between_.data() + t * Half(F1) * C);
          }
        },
        8);
  }

  std::vector<float> between_, mixed_;  // kept: fresh pages cost more than math
};

}  // namespace mbufo::core::npu