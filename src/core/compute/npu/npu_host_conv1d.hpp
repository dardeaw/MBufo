#pragma once
// Shared host depthwise conv1d for the NPU code (D3-Lite linear-attention conv, TTS vocoder
// ConvNeXt stage, engine op library). Token-major layout: x is [T, C] (row stride ld_in),
// weights are tap-major wT[K][C] so one tap is a contiguous C-vector; the inner loop is
// AVX-512 FMA over 16 channels with an optional bias and fused SiLU (vector exp), with a
// scalar fallback (tail channels, or no AVX-512).

#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

struct DwConv1dSpec {
  std::size_t K{4};        ///< taps
  std::size_t stride{1};   ///< output position o reads input o*stride .. o*stride+K-1 (before padding)
  bool causal{true};       ///< left pad K-1 (causal) or (K-1)/2 on the left, rest on the right (centred)
  bool silu{false};        ///< fused SiLU on the output
};

/// out[o][c] = act(bias[c] + sum_j wT[j][c] * x[s_j][c]), s_j = o*stride + j - pad_left; taps outside [0, T)
/// (or before seq_start[o] when given: packed sequences) count as zero. Output length ceil(T/stride).
/// bias may be null. ld_in / ld_out are the row strides in floats (>= C).
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
__attribute__((target("avx512f"))) inline void DwConv1dRowAvx(float* out, const float* const* rows,
                                                               const float* wT, const float* bias,
                                                               std::size_t C, std::size_t K, bool silu) {
  for (std::size_t c = 0; c + 16 <= C; c += 16) {
    __m512 acc = bias != nullptr ? _mm512_loadu_ps(bias + c) : _mm512_setzero_ps();
    for (std::size_t j = 0; j < K; ++j)
      if (rows[j] != nullptr)
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(wT + j * C + c), _mm512_loadu_ps(rows[j] + c), acc);
    if (silu) {
      const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), acc));
      acc = _mm512_div_ps(acc, _mm512_add_ps(_mm512_set1_ps(1.0F), e));
    }
    _mm512_storeu_ps(out + c, acc);
  }
}
#endif

inline void DwConv1dRow(float* out, const float* const* rows, const float* wT, const float* bias,
                        std::size_t C, std::size_t K, bool silu) {
  std::size_t c0 = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) {
    DwConv1dRowAvx(out, rows, wT, bias, C, K, silu);
    c0 = C / 16 * 16;
  }
#endif
  for (std::size_t c = c0; c < C; ++c) {
    float sm = bias != nullptr ? bias[c] : 0.0F;
    for (std::size_t j = 0; j < K; ++j)
      if (rows[j] != nullptr) sm += wT[j * C + c] * rows[j][c];
    out[c] = silu ? sm / (1.0F + std::exp(-sm)) : sm;
  }
}

inline void DepthwiseConv1d(const float* x, std::size_t T, std::size_t C, std::size_t ld_in,
                            const float* wT, const float* bias, const DwConv1dSpec& sp, float* out,
                            std::size_t ld_out, const std::size_t* seq_start = nullptr,
                            std::size_t min_chunk = 4) {
  const std::size_t To = (T + sp.stride - 1) / sp.stride;
  const long pad = sp.causal ? long(sp.K) - 1 : long(sp.K - 1) / 2;
  PoolFor(To, [&](std::size_t b, std::size_t e) {
    std::vector<const float*> rows(sp.K);
    for (std::size_t o = b; o < e; ++o) {
      for (std::size_t j = 0; j < sp.K; ++j) {
        const long s = long(o * sp.stride) + long(j) - pad;
        const bool ok = s >= 0 && s < long(T) && (seq_start == nullptr || s >= long(seq_start[o]));
        rows[j] = ok ? x + std::size_t(s) * ld_in : nullptr;
      }
      DwConv1dRow(out + o * ld_out, rows.data(), wT, bias, C, sp.K, sp.silu);
    }
  }, min_chunk);
}

/// [C][K] (checkpoint order) -> tap-major [K][C].
inline std::vector<float> DwConvWeightsTapMajor(const float* w, std::size_t C, std::size_t K) {
  std::vector<float> wT(K * C);
  for (std::size_t c = 0; c < C; ++c)
    for (std::size_t j = 0; j < K; ++j) wT[j * C + c] = w[c * K + j];
  return wT;
}

}  // namespace mbufo::core::npu