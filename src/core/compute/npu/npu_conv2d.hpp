#pragma once
// 2D convolution (stride 1, "same" padding, odd kernel) on the NPU as an
// im2col GEMM: the weights [Cout, Cin*k*k] are packed once like any Linear
// (Q8 bfp16 blocks), the activations of a tile of output pixels are gathered
// into [pixels, Cin*k*k] (data movement only) and run through the NPU Gemm.
// K and N are zero-padded to multiples of 256 (the packer's tile), so any
// channel count works (Cout = 3 of the VAE output conv, Cin = 16 of its input).
//
// Layout: NCHW float, one image. Used by the VAE decoders (Z-Image / FLUX) and
// the ASR / TTS codecs (1D convs are k x 1 / 1 x k special cases of the same
// gather).

#include <algorithm>
#include <cstddef>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

struct Conv2dWeights {
  QuantWeightMatrix qm;
  std::size_t cin{0}, cout{0}, k{0}, kp{0}, np{0};
  std::vector<float> bias;  // padded to np
};

/// w: [cout, cin, k, k] row-major; bias: [cout] or null.
[[nodiscard]] inline bool PackConv2d(NpuQuantGemmEngine* eng, const float* w,
                                     const float* bias, std::size_t cin,
                                     std::size_t cout, std::size_t k,
                                     Conv2dWeights* out, std::string* err) {
  const std::size_t K = cin * k * k;
  out->cin = cin;
  out->cout = cout;
  out->k = k;
  out->kp = (K + 255) / 256 * 256;
  out->np = (cout + 255) / 256 * 256;
  std::vector<float> wp(out->np * out->kp, 0.0F);
  for (std::size_t co = 0; co < cout; ++co)
    std::copy(w + co * K, w + (co + 1) * K, wp.begin() + co * out->kp);
  graph::RoundBfp16Ebs8NK(wp.data(), out->np, out->kp);
  out->bias.assign(out->np, 0.0F);
  if (bias != nullptr)
    std::copy(bias, bias + cout, out->bias.begin());
  return eng->PackMatrixNK(wp.data(), out->np, out->kp,
                           NpuQuantMode::kQ8Bfp16, true, &out->qm, err);
}

/// x: [cin, H, W] -> y: [cout, H, W].
[[nodiscard]] inline bool RunConv2d(NpuQuantGemmEngine* eng,
                                    const Conv2dWeights& cw, const float* x,
                                    std::size_t H, std::size_t W, float* y,
                                    double* npu_ms, std::string* err,
                                    std::size_t tile_px = 2048) {
  const std::size_t k = cw.k, pad = k / 2, K = cw.cin * k * k, HW = H * W;
  std::vector<float> a, c;
  for (std::size_t p0 = 0; p0 < HW; p0 += tile_px) {
    const std::size_t m = std::min(tile_px, HW - p0);
    a.assign(m * cw.kp, 0.0F);
    for (std::size_t i = 0; i < m; ++i) {
      const std::size_t py = (p0 + i) / W, px = (p0 + i) % W;
      float* row = a.data() + i * cw.kp;
      for (std::size_t ci = 0; ci < cw.cin; ++ci)
        for (std::size_t ky = 0; ky < k; ++ky) {
          const std::ptrdiff_t yy = std::ptrdiff_t(py + ky) - std::ptrdiff_t(pad);
          if (yy < 0 || yy >= std::ptrdiff_t(H))
            continue;
          for (std::size_t kx = 0; kx < k; ++kx) {
            const std::ptrdiff_t xx = std::ptrdiff_t(px + kx) - std::ptrdiff_t(pad);
            if (xx < 0 || xx >= std::ptrdiff_t(W))
              continue;
            row[(ci * k + ky) * k + kx] = x[(ci * H + yy) * W + xx];
          }
        }
    }
    (void)K;
    c.assign(m * cw.np, 0.0F);
    if (!eng->Gemm(a.data(), m, cw.qm, c.data(), cw.bias.data(), npu_ms, err))
      return false;
    for (std::size_t i = 0; i < m; ++i)
      for (std::size_t co = 0; co < cw.cout; ++co)
        y[co * HW + p0 + i] = c[i * cw.np + co];
  }
  return true;
}

}  // namespace mbufo::core::npu
