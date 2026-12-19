#pragma once
// Host 2-D convolution kernels that have no im2col-GEMM form worth running on the NPU (NHWC activations,
// [H*W, C] row-major, one image): depthwise convolution (groups == channels) and the non-overlapping transposed
// convolution (kernel == stride, no padding: the DB-head / FPN up-sampling). Dense convolutions live in
// npu_conv2d.hpp (RunConv2dNhwcGeom, host fp32 or NPU).

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <vector>

#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

/// [C, 1, kh, kw] (Paddle/PyTorch depthwise weight) -> tap-major [kh*kw][C] so the channel loop is contiguous.
[[nodiscard]] inline std::vector<float> DepthwiseWeightsTapMajor2d(const float* w, std::size_t C, std::size_t kh,
                                                                   std::size_t kw) {
  std::vector<float> t(kh * kw * C);
  for (std::size_t c = 0; c < C; ++c)
    for (std::size_t tap = 0; tap < kh * kw; ++tap) t[tap * C + c] = w[c * kh * kw + tap];
  return t;
}

/// y[oy, ox, c] = bias[c] + sum_tap w[tap][c] * x[oy*sh + ky - pad_top, ox*sw + kx - pad_left, c]
inline void DepthwiseConv2dNhwc(const float* x, std::size_t H, std::size_t W, std::size_t C, const float* w_tap_major,
                                const float* bias, std::size_t kh, std::size_t kw, const Conv2dGeom& geo, float* y) {
  const std::size_t Ho = geo.Ho(H, kh), Wo = geo.Wo(W, kw);
  PoolFor(Ho, [&](std::size_t b, std::size_t e) {
    for (std::size_t oy = b; oy < e; ++oy)
      for (std::size_t ox = 0; ox < Wo; ++ox) {
        float* out = y + (oy * Wo + ox) * C;
        if (bias != nullptr) std::memcpy(out, bias, C * sizeof(float));
        else std::memset(out, 0, C * sizeof(float));
        for (std::size_t ky = 0; ky < kh; ++ky) {
          const std::ptrdiff_t yy = std::ptrdiff_t(oy * geo.stride_h + ky) - std::ptrdiff_t(geo.pad_top);
          if (yy < 0 || yy >= std::ptrdiff_t(H)) continue;
          for (std::size_t kx = 0; kx < kw; ++kx) {
            const std::ptrdiff_t xx = std::ptrdiff_t(ox * geo.stride_w + kx) - std::ptrdiff_t(geo.pad_left);
            if (xx < 0 || xx >= std::ptrdiff_t(W)) continue;
            const float* in = x + (std::size_t(yy) * W + std::size_t(xx)) * C;
            const float* wt = w_tap_major + (ky * kw + kx) * C;
            for (std::size_t c = 0; c < C; ++c) out[c] += wt[c] * in[c];
          }
        }
      }
  }, 4);
}

/// Transposed conv with kernel == stride and no padding: [Cin, Cout, kh, kw] -> GEMM weight [kh*kw*Cout, Cin] with
/// row n = (i*kw + j)*Cout + co, so one GEMM row yields the kh x kw output pixels of one input pixel.
[[nodiscard]] inline std::vector<float> ConvTransposeWeightsNK(const float* w, std::size_t cin, std::size_t cout,
                                                               std::size_t kh, std::size_t kw) {
  std::vector<float> nk(kh * kw * cout * cin);
  for (std::size_t ci = 0; ci < cin; ++ci)
    for (std::size_t co = 0; co < cout; ++co)
      for (std::size_t i = 0; i < kh; ++i)
        for (std::size_t j = 0; j < kw; ++j) nk[((i * kw + j) * cout + co) * cin + ci] = w[((ci * cout + co) * kh + i) * kw + j];
  return nk;
}

/// x [H*W, cin] -> y [(H*kh)*(W*kw), cout]; `nk` from ConvTransposeWeightsNK, `bias_n` = bias repeated per (i,j).
[[nodiscard]] inline bool ConvTransposeNhwc(const float* x, std::size_t H, std::size_t W, std::size_t cin, std::size_t cout,
                                            std::size_t kh, std::size_t kw, const float* nk, const float* bias_n, float* y) {
  const std::size_t P = H * W, N = kh * kw * cout;
  std::vector<float> c(P * N);
  if (!NpuQuantGemmEngine::CpuGemmNK(x, P, nk, N, cin, bias_n, c.data(), nullptr)) return false;
  const std::size_t OW = W * kw;
  PoolFor(P, [&](std::size_t b, std::size_t e) {
    for (std::size_t p = b; p < e; ++p) {
      const std::size_t py = p / W, px = p % W;
      for (std::size_t i = 0; i < kh; ++i)
        for (std::size_t j = 0; j < kw; ++j)
          std::memcpy(y + ((py * kh + i) * OW + px * kw + j) * cout, c.data() + p * N + (i * kw + j) * cout, cout * sizeof(float));
    }
  });
  return true;
}

}  // namespace mbufo::core::npu
