#pragma once
// 2D convolution (stride 1 or 2, "same" padding k/2, odd kernel) on the NPU as an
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
#include <cstdlib>
#include <cstddef>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include <chrono>
#include <map>
#include <string>

#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

/// Optional per-shape accounting of RunConv2dNhwc (enabled by MBUFO_CONV_PROF=1):
/// host im2col pack, Gemm wall (= NPU/CPU kernel + host convert/accumulate), unpack.
struct Conv2dProfRow {
  std::size_t cin{0}, cout{0}, k{0}, kp{0}, np{0}, H{0}, W{0}, calls{0};
  double im2col_ms{0}, gemm_wall_ms{0}, gemm_npu_ms{0}, unpack_ms{0};
};
inline std::map<std::string, Conv2dProfRow>& Conv2dProfTable() {
  static std::map<std::string, Conv2dProfRow> t;
  return t;
}
inline bool Conv2dProfEnabled() {
  static const bool on = std::getenv("MBUFO_CONV_PROF") != nullptr;
  return on;
}

struct Conv2dWeights {
  QuantWeightMatrix qm;
  std::size_t cin{0}, cout{0}, k{0}, kp{0}, np{0};
  std::vector<float> bias;  // padded to np
  std::vector<float> cpu_w;  // host-only weights [cout, K] (tap-major, unpadded, not rounded); kp = K, np = cout
};

/// w: [cout, cin, k, k] row-major; bias: [cout] or null.
[[nodiscard]] inline bool PackConv2d(NpuQuantGemmEngine* eng, const float* w,
                                     const float* bias, std::size_t cin,
                                     std::size_t cout, std::size_t k,
                                     Conv2dWeights* out, std::string* err,
                                     bool cpu_only = false) {
  const std::size_t K = cin * k * k;
  out->cin = cin;
  out->cout = cout;
  out->k = k;
  if (cpu_only) {  // fp32 host GEMM: no padding to 256, no NPU packing
    out->kp = K;
    out->np = cout;
    out->cpu_w.assign(cout * K, 0.0F);
    for (std::size_t co = 0; co < cout; ++co)
      for (std::size_t ci = 0; ci < cin; ++ci)
        for (std::size_t t = 0; t < k * k; ++t)
          out->cpu_w[co * K + t * cin + ci] = w[(co * cin + ci) * k * k + t];
    out->bias.assign(cout, 0.0F);
    if (bias != nullptr) std::copy(bias, bias + cout, out->bias.begin());
    return true;
  }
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
                           NpuQuantMode::kQ8Bfp16, true, &out->qm, err,
                           std::getenv("NPU_CONV_NO_FORCE1024") == nullptr);
}

/// x: [H*W, cin] -> y: [Ho*Wo, cout] (NHWC), Ho = (H + 2 pad - k) / stride + 1
/// (e.g. the Qwen3-ASR stem: k = 3, stride 2, 128x100 -> 64x50).
[[nodiscard]] inline bool RunConv2dNhwc(NpuQuantGemmEngine* eng,
                                        const Conv2dWeights& cw, const float* x,
                                        std::size_t H, std::size_t W, float* y,
                                        double* npu_ms, std::string* err,
                                        std::size_t tile_px = 16384,
                                        std::size_t stride = 1) {
  if (const char* tv = std::getenv("NPU_CONV_TILE"))
    tile_px = std::strtoull(tv, nullptr, 10);
  const std::size_t k = cw.k, pad = k / 2, cin = cw.cin;
  const std::size_t Wo = (W + 2 * pad - k) / stride + 1;
  const std::size_t Ho = (H + 2 * pad - k) / stride + 1;
  const std::size_t HW = Ho * Wo;   // output pixels
  std::vector<float> a, c;
  const bool prof = Conv2dProfEnabled();
  double t_im = 0, t_gm = 0, t_up = 0, n0 = npu_ms != nullptr ? *npu_ms : 0;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  for (std::size_t p0 = 0; p0 < HW; p0 += tile_px) {
    const std::size_t m = std::min(tile_px, HW - p0);
    const auto ta = now();
    a.resize(m * cw.kp);
    ParFor(m, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        float* row = a.data() + i * cw.kp;
        const std::size_t py = (p0 + i) / Wo * stride, px = (p0 + i) % Wo * stride;
        if (k == 1) {
          std::memcpy(row, x + (py * W + px) * cin, cin * sizeof(float));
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
    t_im += ms(ta);
    c.resize(m * cw.np);
    const auto tg = now();
    if (!cw.cpu_w.empty()) {
      if (!NpuQuantGemmEngine::CpuGemmNK(a.data(), m, cw.cpu_w.data(), cw.cout, cw.kp,
                                         cw.bias.data(), c.data(), npu_ms)) {
        if (err != nullptr) *err = "host conv GEMM unavailable (libopenblaso.so.0)";
        return false;
      }
    } else if (!eng->Gemm(a.data(), m, cw.qm, c.data(), cw.bias.data(), npu_ms, err))
      return false;
    t_gm += ms(tg);
    const auto tu = now();
    ParFor(m, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i)
        std::memcpy(y + (p0 + i) * cw.cout, c.data() + i * cw.np,
                    cw.cout * sizeof(float));
    });
    t_up += ms(tu);
  }
  if (prof) {
    auto& r = Conv2dProfTable()[std::to_string(cw.cin) + "->" + std::to_string(cw.cout) + " k" +
                                std::to_string(k) + " " + std::to_string(H) + "x" + std::to_string(W)];
    r.cin = cw.cin; r.cout = cw.cout; r.k = k; r.kp = cw.kp; r.np = cw.np; r.H = H; r.W = W;
    ++r.calls; r.im2col_ms += t_im; r.gemm_wall_ms += t_gm; r.unpack_ms += t_up;
    r.gemm_npu_ms += (npu_ms != nullptr ? *npu_ms : 0) - n0;
  }
  return true;
}

/// x: [cin, H, W] -> y: [cout, H, W] (NCHW wrapper over the NHWC path).
[[nodiscard]] inline bool RunConv2d(NpuQuantGemmEngine* eng,
                                    const Conv2dWeights& cw, const float* x,
                                    std::size_t H, std::size_t W, float* y,
                                    double* npu_ms, std::string* err,
                                    std::size_t tile_px = 16384) {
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
