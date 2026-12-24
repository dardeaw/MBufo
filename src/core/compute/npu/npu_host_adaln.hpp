#pragma once
// Shared host adaLN pieces for the DiT models (Z-Image, FLUX): the scale/shift modulation applied
// after the (Layer/RMS)Norm and the gated residual add after attention / FFN, on token-major
// [T, D] tensors with per-channel vectors (one modulation vector per sample, not per token).

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx512f"))) inline void AdaLnRowAvx(float* row, const float* scale, const float* shift,
                                                           std::size_t n) {
  const __m512 one = _mm512_set1_ps(1.0F);
  for (std::size_t c = 0; c < n; c += 16) {
    __m512 v = _mm512_mul_ps(_mm512_loadu_ps(row + c), _mm512_add_ps(one, _mm512_loadu_ps(scale + c)));
    if (shift != nullptr) v = _mm512_add_ps(v, _mm512_loadu_ps(shift + c));
    _mm512_storeu_ps(row + c, v);
  }
}
#endif

/// x[t][c] = x[t][c] * (1 + scale[c]) (+ shift[c] when shift != null), in place. Separate multiply and
/// add (no FMA) so results match the scalar form bit for bit.
inline void AdaLnModulate(float* x, std::size_t T, std::size_t D, const float* scale, const float* shift) {
  PoolFor(T, [&](std::size_t t0, std::size_t t1) {
    for (std::size_t t = t0; t < t1; ++t) {
      float* row = x + t * D;
      std::size_t c = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
      if (__builtin_cpu_supports("avx512f")) {
        c = D / 16 * 16;
        AdaLnRowAvx(row, scale, shift, c);
      }
#endif
      for (; c < D; ++c) {
        row[c] = row[c] * (1.0F + scale[c]);
        if (shift != nullptr) row[c] += shift[c];
      }
    }
  }, 16);
}

/// h[t][c] += g[c] * y[t][c] with g = tanh(gate[c]) when tanh_gate (Z-Image) else gate[c] (FLUX);
/// gate == null means g = 1.
inline void GatedResidualAdd(float* h, const float* y, std::size_t T, std::size_t D, const float* gate,
                             bool tanh_gate) {
  std::vector<float> g(D, 1.0F);
  if (gate != nullptr)
    for (std::size_t c = 0; c < D; ++c) g[c] = tanh_gate ? std::tanh(gate[c]) : gate[c];
  PoolFor(T, [&](std::size_t t0, std::size_t t1) {
    for (std::size_t t = t0; t < t1; ++t) {
      float* hr = h + t * D;
      const float* yr = y + t * D;
      for (std::size_t c = 0; c < D; ++c) hr[c] += g[c] * yr[c];
    }
  }, 16);
}

}  // namespace mbufo::core::npu