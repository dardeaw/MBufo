#pragma once
// Shared host GroupNorm for the NPU code (VAE decoder, TTS vocoder, engine op library).
// Layout: channels-last [positions, channels] (NHWC / token-major), `groups` channel groups,
// statistics over (positions x channels-in-group) in double. Optional fused SiLU so the
// activation does not need a second pass; an NPU version keeps this exact signature.

#include <cmath>
#include <cstddef>
#include <vector>

#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

/// In place: x[i*c+ch] = (x - mean_g) * rsqrt(var_g + eps) * gamma[ch] + beta[ch], then SiLU
/// when `silu`. c must be a multiple of groups.
inline void GroupNormChannelsLast(float* x, std::size_t positions, std::size_t c,
                                  std::size_t groups, const float* gamma,
                                  const float* beta, double eps, bool silu) {
  const std::size_t cg = c / groups;
  std::vector<float> sc(c), sh(c);
  ParFor(groups, [&](std::size_t g0, std::size_t g1) {
    for (std::size_t gi = g0; gi < g1; ++gi) {
      double s = 0, s2 = 0;
      for (std::size_t i = 0; i < positions; ++i)
        for (std::size_t ch = gi * cg; ch < (gi + 1) * cg; ++ch) {
          const double v = x[i * c + ch];
          s += v;
          s2 += v * v;
        }
      const double n = double(cg * positions), mean = s / n;
      const double inv = 1.0 / std::sqrt(s2 / n - mean * mean + eps);
      for (std::size_t ch = gi * cg; ch < (gi + 1) * cg; ++ch) {
        sc[ch] = float(inv * gamma[ch]);
        sh[ch] = float(beta[ch] - mean * inv * gamma[ch]);
      }
    }
  }, 1);
  ParFor(positions, [&](std::size_t p0, std::size_t p1) {
    for (std::size_t i = p0; i < p1; ++i) {
      float* row = x + i * c;
      for (std::size_t ch = 0; ch < c; ++ch) {
        const float v = row[ch] * sc[ch] + sh[ch];
        row[ch] = silu ? v / (1.0F + std::exp(-v)) : v;
      }
    }
  });
}

}  // namespace mbufo::core::npu