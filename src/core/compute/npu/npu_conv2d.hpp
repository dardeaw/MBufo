#pragma once
// 2D convolution (stride 1, "same" padding, odd kernel) on the NPU as an
// im2col GEMM: the weights [Cout, Cin*k*k] are packed once like any Linear
// (Q8 bfp16 blocks), the activations of a tile of output pixels are gathered
// into [pixels, Cin*k*k] (data movement only) and run through the NPU Gemm.
// K and N are zero-padded to multiples of 256 (the packer's tile), so any
// channel count works (Cout = 3 of the VAE output conv, Cin = 16 of its input).
//
// Layouts: the working layout is NHWC ([H*W, C] row-major, one image): a conv
// input pixel row is contiguous, so the im2col gather is one memcpy of Cin
// floats per tap and the GEMM output rows are the next layer's pixel rows. The
// weight K order is tap-major ((ky*k + kx)*cin + ci). `RunConv2d` is the NCHW
// convenience wrapper. Used by the VAE decoders (Z-Image / FLUX) and the
// ASR / TTS codecs (1D convs are k x 1 / 1 x k special cases of the same
// gather). The gather / scatter and the elementwise helpers run on all host
// threads (ParFor).

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

/// fn(begin, end) over [0, n) split across up to 16 threads (serial when small).
template <class F>
inline void ParFor(std::size_t n, F&& fn, std::size_t min_chunk = 64) {
  const std::size_t hw = std::max<std::size_t>(
      1, std::min<std::size_t>(16, std::thread::hardware_concurrency()));
  const std::size_t nt = std::min(hw, (n + min_chunk - 1) / min_chunk);
  if (nt <= 1) {
    fn(std::size_t{0}, n);
    return;
  }
  std::vector<std::thread> th;
  th.reserve(nt - 1);
  const std::size_t per = (n + nt - 1) / nt;
  for (std::size_t t = 1; t < nt; ++t) {
    const std::size_t b = t * per, e = std::min(n, b + per);
    if (b < e)
      th.emplace_back([&fn, b, e] { fn(b, e); });
  }
  fn(std::size_t{0}, std::min(n, per));
  for (auto& t : th)
    t.join();
}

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
    for (std::size_t ci = 0; ci < cin; ++ci)
      for (std::size_t t = 0; t < k * k; ++t)  // tap-major K order
        wp[co * out->kp + t * cin + ci] = w[(co * cin + ci) * k * k + t];
  graph::RoundBfp16Ebs8NK(wp.data(), out->np, out->kp);
  out->bias.assign(out->np, 0.0F);
  if (bias != nullptr)
    std::copy(bias, bias + cout, out->bias.begin());
  return eng->PackMatrixNK(wp.data(), out->np, out->kp,
                           NpuQuantMode::kQ8Bfp16, true, &out->qm, err);
}

/// x: [H*W, cin] -> y: [H*W, cout] (NHWC).
[[nodiscard]] inline bool RunConv2dNhwc(NpuQuantGemmEngine* eng,
                                        const Conv2dWeights& cw, const float* x,
                                        std::size_t H, std::size_t W, float* y,
                                        double* npu_ms, std::string* err,
                                        std::size_t tile_px = 4096) {
  const std::size_t k = cw.k, pad = k / 2, HW = H * W, cin = cw.cin;
  std::vector<float> a, c;
  for (std::size_t p0 = 0; p0 < HW; p0 += tile_px) {
    const std::size_t m = std::min(tile_px, HW - p0);
    a.resize(m * cw.kp);
    ParFor(m, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        float* row = a.data() + i * cw.kp;
        const std::size_t py = (p0 + i) / W, px = (p0 + i) % W;
        if (k == 1) {
          std::memcpy(row, x + (p0 + i) * cin, cin * sizeof(float));
          std::memset(row + cin, 0, (cw.kp - cin) * sizeof(float));
          continue;
        }
        std::memset(row, 0, cw.kp * sizeof(float));
        for (std::size_t ky = 0; ky < k; ++ky) {
          const std::ptrdiff_t yy = std::ptrdiff_t(py + ky) - std::ptrdiff_t(pad);
          if (yy < 0 || yy >= std::ptrdiff_t(H))
            continue;
          for (std::size_t kx = 0; kx < k; ++kx) {
            const std::ptrdiff_t xx = std::ptrdiff_t(px + kx) - std::ptrdiff_t(pad);
            if (xx < 0 || xx >= std::ptrdiff_t(W))
              continue;
            std::memcpy(row + (ky * k + kx) * cin,
                        x + (std::size_t(yy) * W + std::size_t(xx)) * cin,
                        cin * sizeof(float));
          }
        }
      }
    });
    c.resize(m * cw.np);
    if (!eng->Gemm(a.data(), m, cw.qm, c.data(), cw.bias.data(), npu_ms, err))
      return false;
    ParFor(m, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i)
        std::memcpy(y + (p0 + i) * cw.cout, c.data() + i * cw.np,
                    cw.cout * sizeof(float));
    });
  }
  return true;
}

/// x: [cin, H, W] -> y: [cout, H, W] (NCHW wrapper over the NHWC path).
[[nodiscard]] inline bool RunConv2d(NpuQuantGemmEngine* eng,
                                    const Conv2dWeights& cw, const float* x,
                                    std::size_t H, std::size_t W, float* y,
                                    double* npu_ms, std::string* err,
                                    std::size_t tile_px = 4096) {
  const std::size_t HW = H * W;
  std::vector<float> xn(HW * cw.cin), yn(HW * cw.cout);
  ParFor(HW, [&](std::size_t b, std::size_t e) {
    for (std::size_t p = b; p < e; ++p)
      for (std::size_t ci = 0; ci < cw.cin; ++ci)
        xn[p * cw.cin + ci] = x[ci * HW + p];
  });
  if (!RunConv2dNhwc(eng, cw, xn.data(), H, W, yn.data(), npu_ms, err, tile_px))
    return false;
  ParFor(HW, [&](std::size_t b, std::size_t e) {
    for (std::size_t p = b; p < e; ++p)
      for (std::size_t co = 0; co < cw.cout; ++co)
        y[co * HW + p] = yn[p * cw.cout + co];
  });
  return true;
}

}  // namespace mbufo::core::npu
