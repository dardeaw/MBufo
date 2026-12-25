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
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include "src/core/compute/npu/npu_host_bf16.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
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
  std::size_t kh{0}, kw{0};  // kernel height / width (k == kh, kept for the square callers)
  std::size_t g{1};  // pixel-group packing: g consecutive output pixels per GEMM row (block-diagonal weights)
  std::vector<float> bias;  // padded to np
  std::vector<float> cpu_w;  // host-only weights [cout, K] (tap-major, unpadded, not rounded); kp = K, np = cout
};

/// w: [cout, cin, kh, kw] row-major; bias: [cout] or null. Any kernel size (non-square, even); `group` = pixel group.
[[nodiscard]] inline bool PackConv2dRect(NpuQuantGemmEngine* eng, const float* w, const float* bias, std::size_t cin,
                                         std::size_t cout, std::size_t kh, std::size_t kw, Conv2dWeights* out,
                                         std::string* err, bool cpu_only = false, std::size_t group = 1) {
  const std::size_t kk = kh * kw, K = cin * kk;
  out->cin = cin;
  out->cout = cout;
  out->k = kh;
  out->kh = kh;
  out->kw = kw;
  if (cpu_only) {  // fp32 host GEMM: no padding to 256, no NPU packing
    out->kp = K;
    out->np = cout;
    out->cpu_w.assign(cout * K, 0.0F);
    for (std::size_t co = 0; co < cout; ++co)
      for (std::size_t ci = 0; ci < cin; ++ci)
        for (std::size_t t = 0; t < kk; ++t)
          out->cpu_w[co * K + t * cin + ci] = w[(co * cin + ci) * kk + t];
    out->bias.assign(cout, 0.0F);
    if (bias != nullptr) std::copy(bias, bias + cout, out->bias.begin());
    return true;
  }
  // Pixel-group packing: a GEMM row carries `g` consecutive output pixels (K*g inputs, cout*g outputs) with a
  // block-diagonal weight. Narrow convs are padded to 256 in K and N anyway; the padding is free, the number of
  // rows (and with it the number of NPU dispatches) drops g-fold.
  const std::size_t g = group == 0 ? 1 : group;
  out->g = g;
  out->kp = (K * g + 255) / 256 * 256;
  out->np = (cout * g + 255) / 256 * 256;
  std::vector<float> wp(out->np * out->kp, 0.0F);
  for (std::size_t j = 0; j < g; ++j)
    for (std::size_t co = 0; co < cout; ++co)
      for (std::size_t ci = 0; ci < cin; ++ci)
        for (std::size_t t = 0; t < kk; ++t)  // tap-major K order
          wp[(j * cout + co) * out->kp + j * K + t * cin + ci] = w[(co * cin + ci) * kk + t];
  graph::RoundBfp16Ebs8NK(wp.data(), out->np, out->kp);
  out->bias.assign(out->np, 0.0F);
  if (bias != nullptr)
    for (std::size_t j = 0; j < g; ++j) std::copy(bias, bias + cout, out->bias.begin() + j * cout);
  return eng->PackMatrixNK(wp.data(), out->np, out->kp, NpuQuantMode::kQ8Bfp16, true, &out->qm, err,
                           std::getenv("NPU_CONV_NO_FORCE1024") == nullptr);
}

/// w: [cout, cin, k, k] row-major; bias: [cout] or null.
[[nodiscard]] inline bool PackConv2d(NpuQuantGemmEngine* eng, const float* w, const float* bias, std::size_t cin,
                                     std::size_t cout, std::size_t k, Conv2dWeights* out, std::string* err,
                                     bool cpu_only = false, std::size_t group = 1) {
  return PackConv2dRect(eng, w, bias, cin, cout, k, k, out, err, cpu_only, group);
}

/// Stride-1, "same"-padded convolution whose matrix rows each produce a
/// `gy` x `gx` patch of output pixels from the one input window they share.
/// One pixel per row leaves most of a 1024 x 1024 NPU block empty; a patch
/// fills it, so the same dispatch does several pixels.
struct WindowConv2d {
  QuantWeightMatrix qm;
  std::size_t cin{0}, cout{0}, k{0}, gy{1}, gx{1};
  std::vector<float> bias;  // gy * gx * cout values
};

/// w: [cout, cin, k, k] row-major, k odd; bias: [cout]. Chooses the patch.
[[nodiscard]] inline bool PackWindowConv2d(NpuQuantGemmEngine* eng,
                                           const float* w, const float* bias,
                                           std::size_t cin, std::size_t cout,
                                           std::size_t k, WindowConv2d* c,
                                           std::string* err) {
  // us per dispatch of 1..4 blocks in K (npu_quant_gemm.cpp)
  static constexpr double kUs[5] = {0, 111, 182, 259, 316};
  c->cin = cin;
  c->cout = cout;
  c->k = k;
  double best = 1e30;
  for (std::size_t gy = 1; gy <= 8; gy *= 2) {
    for (std::size_t gx = 1; gx <= 16; gx *= 2) {
      const std::size_t n = gy * gx * cout;
      const std::size_t in = (gy + k - 1) * (gx + k - 1) * cin;
      if ((gy * gx > 1 && n > 1024) ||
          in > 1024 * NpuQuantGemmEngine::kMaxK1024Slices)
        continue;
      const std::size_t blocks = (in + 1023) / 1024;
      const double us = (double(blocks / 4) * kUs[4] + kUs[blocks % 4]) *
                        double((n + 1023) / 1024) / double(gy * gx);
      if (us < best * 0.999) {
        best = us;
        c->gy = gy;
        c->gx = gx;
      }
    }
  }
  const std::size_t gy = c->gy, gx = c->gx, ww = gx + k - 1;
  const std::size_t K = (gy + k - 1) * ww * cin, N = gy * gx * cout;
  const std::size_t kp = (K + 255) / 256 * 256, np = (N + 255) / 256 * 256;
  std::vector<float> m(np * kp, 0.0F);
  c->bias.resize(N);
  PoolFor(
      N,
      [&](std::size_t b, std::size_t e) {
        for (std::size_t n = b; n < e; ++n) {
          const std::size_t co = n % cout, py = n / cout / gx,
                            px = n / cout % gx;
          c->bias[n] = bias[co];
          for (std::size_t ky = 0; ky < k; ++ky)
            for (std::size_t kx = 0; kx < k; ++kx)
              for (std::size_t ci = 0; ci < cin; ++ci)
                m[n * kp + ((py + ky) * ww + px + kx) * cin + ci] =
                    w[((co * cin + ci) * k + ky) * k + kx];
        }
      },
      16);
  graph::RoundBfp16Ebs8NK(m.data(), np, kp);
  if (!eng->PackMatrixNK(m.data(), np, kp, NpuQuantMode::kQ8Bfp16, true, &c->qm,
                         err, true))
    return false;
  // The engine pads activations and drops the padded outputs itself.
  c->qm.K = K;
  c->qm.N = N;
  return true;
}

/// x: [H * W, cin] -> y: [H * W, cout] (NHWC).
[[nodiscard]] inline bool RunWindowConv2dNhwc(NpuQuantGemmEngine* eng,
                                              const WindowConv2d& c,
                                              const float* x, std::size_t H,
                                              std::size_t W, float* y,
                                              std::string* err) {
  const std::size_t gy = c.gy, gx = c.gx, cin = c.cin, cout = c.cout;
  const std::size_t pad = c.k / 2, N = gy * gx * cout;
  const std::size_t rh = (H + gy - 1) / gy, rw = (W + gx - 1) / gx;
  const std::size_t wide = rw * gx + 2 * pad;  // padded input width
  const std::size_t span = (gx + c.k - 1) * cin;
  // Patch rows per Gemm: bounds the BF16 input and fp32 output copies.
  const std::size_t slab = std::max<std::size_t>(1, 8192 / rw);
  std::vector<std::uint16_t> in;
  std::vector<float> out;
  for (std::size_t s0 = 0; s0 < rh; s0 += slab) {
    const std::size_t sn = std::min(slab, rh - s0), top = s0 * gy;
    const std::size_t lines = sn * gy + 2 * pad;
    in.resize(lines * wide * cin);
    PoolFor(
        lines,
        [&](std::size_t b, std::size_t e) {
          for (std::size_t l = b; l < e; ++l) {
            std::uint16_t* d = &in[l * wide * cin];
            std::fill(d, d + wide * cin, std::uint16_t{0});
            const std::size_t r = top + l;  // image row + pad
            if (r >= pad && r - pad < H)
              PackBf16Row(x + (r - pad) * W * cin, d + pad * cin, W * cin);
          }
        },
        4);
    out.resize(sn * rw * N);
    const auto fill = [&](std::size_t row, std::size_t k0, std::size_t n,
                          std::uint16_t* d) {
      const std::size_t first = (row / rw * gy * wide + row % rw * gx) * cin;
      while (n > 0) {
        const std::size_t line = k0 / span, at = k0 % span;
        const std::size_t len = std::min(n, span - at);
        std::memcpy(d, &in[first + line * wide * cin + at],
                    len * sizeof(std::uint16_t));
        d += len;
        k0 += len;
        n -= len;
      }
    };
    if (!eng->Gemm(fill, sn * rw, c.qm, out.data(), c.bias.data(), err))
      return false;
    PoolFor(
        std::min(sn * gy, H - top),
        [&](std::size_t b, std::size_t e) {
          for (std::size_t l = b; l < e; ++l)
            for (std::size_t rx = 0; rx < rw; ++rx)
              std::memcpy(y + ((top + l) * W + rx * gx) * cout,
                          &out[(l / gy * rw + rx) * N + l % gy * gx * cout],
                          std::min(gx, W - rx * gx) * cout * sizeof(float));
        },
        4);
  }
  return true;
}

/// Output geometry of a convolution: per-axis stride and explicit zero padding (top/left/bottom/right).
struct Conv2dGeom {
  std::size_t stride_h{1}, stride_w{1}, pad_top{0}, pad_left{0}, pad_bottom{0}, pad_right{0};
  /// "same" padding of an odd kernel (k/2 each side), the original behaviour.
  [[nodiscard]] static Conv2dGeom Symmetric(std::size_t kh, std::size_t kw, std::size_t sh, std::size_t sw) {
    return {sh, sw, kh / 2, kw / 2, kh / 2, kw / 2};
  }
  [[nodiscard]] static Conv2dGeom Explicit(std::size_t ph, std::size_t pw, std::size_t sh, std::size_t sw) {
    return {sh, sw, ph, pw, ph, pw};
  }
  /// Paddle/TF "SAME": out = ceil(in / stride); the odd pixel of the total padding goes to the bottom / right.
  [[nodiscard]] static Conv2dGeom Same(std::size_t H, std::size_t W, std::size_t kh, std::size_t kw, std::size_t sh,
                                       std::size_t sw) {
    const std::size_t oh = (H + sh - 1) / sh, ow = (W + sw - 1) / sw;
    const std::size_t th = (oh - 1) * sh + kh > H ? (oh - 1) * sh + kh - H : 0;
    const std::size_t tw = (ow - 1) * sw + kw > W ? (ow - 1) * sw + kw - W : 0;
    return {sh, sw, th / 2, tw / 2, th - th / 2, tw - tw / 2};
  }
  [[nodiscard]] std::size_t Ho(std::size_t H, std::size_t kh) const { return (H + pad_top + pad_bottom - kh) / stride_h + 1; }
  [[nodiscard]] std::size_t Wo(std::size_t W, std::size_t kw) const { return (W + pad_left + pad_right - kw) / stride_w + 1; }
};

/// x: [H*W, cin] -> y: [Ho*Wo, cout] (NHWC) with explicit geometry (kernel kh x kw from the weights). Output pixels
/// [pix_begin, pix_end) of the Ho*Wo raster are computed (default all).
[[nodiscard]] inline bool RunConv2dNhwcGeom(NpuQuantGemmEngine* eng, const Conv2dWeights& cw, const Conv2dGeom& geo,
                                            const float* x, std::size_t H, std::size_t W, float* y, double* npu_ms,
                                            std::string* err, std::size_t tile_px = 16384, std::size_t pix_begin = 0,
                                            std::size_t pix_end = static_cast<std::size_t>(-1)) {
  if (const char* tv = std::getenv("NPU_CONV_TILE"))
    tile_px = std::strtoull(tv, nullptr, 10);
  const std::size_t kh = cw.kh != 0 ? cw.kh : cw.k, kw = cw.kw != 0 ? cw.kw : cw.k, cin = cw.cin;
  const std::size_t Wo = geo.Wo(W, kw), Ho = geo.Ho(H, kh);
  const std::size_t pe = std::min(pix_end, Ho * Wo), pb = std::min(pix_begin, pe);
  const std::size_t HW = pe - pb;
  std::vector<float> a, c;
  const bool prof = Conv2dProfEnabled();
  double t_im = 0, t_gm = 0, t_up = 0, n0 = npu_ms != nullptr ? *npu_ms : 0;
  auto now = [] { return std::chrono::steady_clock::now(); };
  auto ms = [](std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
  };
  const std::size_t g = cw.g == 0 ? 1 : cw.g, K = cin * kh * kw, G = (HW + g - 1) / g;  // G = GEMM rows
  const bool pointwise = kh == 1 && kw == 1 && geo.pad_top == 0 && geo.pad_left == 0;
  for (std::size_t p0 = 0; p0 < G; p0 += tile_px) {
    const std::size_t m = std::min(tile_px, G - p0);
    const auto ta = now();
    a.resize(m * cw.kp);
    PoolFor(m, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i) {
        float* row = a.data() + i * cw.kp;
        std::memset(row, 0, cw.kp * sizeof(float));
        for (std::size_t j = 0; j < g; ++j) {
          const std::size_t local = (p0 + i) * g + j;
          if (local >= HW) break;
          const std::size_t pix = pb + local;
          float* dst = row + j * K;
          const std::size_t oy = pix / Wo, ox = pix % Wo;
          if (pointwise) {
            std::memcpy(dst, x + ((oy * geo.stride_h) * W + ox * geo.stride_w) * cin, cin * sizeof(float));
            continue;
          }
          for (std::size_t ky = 0; ky < kh; ++ky) {
            const std::ptrdiff_t yy = std::ptrdiff_t(oy * geo.stride_h + ky) - std::ptrdiff_t(geo.pad_top);
            if (yy < 0 || yy >= std::ptrdiff_t(H))
              continue;
            for (std::size_t kx = 0; kx < kw; ++kx) {
              const std::ptrdiff_t xx = std::ptrdiff_t(ox * geo.stride_w + kx) - std::ptrdiff_t(geo.pad_left);
              if (xx < 0 || xx >= std::ptrdiff_t(W))
                continue;
              std::memcpy(dst + (ky * kw + kx) * cin, x + (std::size_t(yy) * W + std::size_t(xx)) * cin,
                          cin * sizeof(float));
            }
          }
        }
      }
    });
    t_im += ms(ta);
    c.resize(m * cw.np);
    const auto tg = now();
    if (!cw.cpu_w.empty()) {
      if (!NpuQuantGemmEngine::CpuGemmNK(a.data(), m, cw.cpu_w.data(), cw.cout, cw.kp, cw.bias.data(), c.data(), npu_ms)) {
        if (err != nullptr) *err = "host conv GEMM unavailable (libopenblaso.so.0)";
        return false;
      }
    } else if (!eng->Gemm(a.data(), m, cw.qm, c.data(), cw.bias.data(), npu_ms, err))
      return false;
    t_gm += ms(tg);
    const auto tu = now();
    PoolFor(m, [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i)
        for (std::size_t j = 0; j < g; ++j) {
          const std::size_t local = (p0 + i) * g + j;
          if (local >= HW) break;
          std::memcpy(y + (pb + local) * cw.cout, c.data() + i * cw.np + j * cw.cout, cw.cout * sizeof(float));
        }
    });
    t_up += ms(tu);
  }
  if (prof) {
    auto& r = Conv2dProfTable()[std::to_string(cw.cin) + "->" + std::to_string(cw.cout) + " k" + std::to_string(kh) + "x" +
                                std::to_string(kw) + " " + std::to_string(H) + "x" + std::to_string(W)];
    r.cin = cw.cin; r.cout = cw.cout; r.k = kh; r.kp = cw.kp; r.np = cw.np; r.H = H; r.W = W;
    ++r.calls; r.im2col_ms += t_im; r.gemm_wall_ms += t_gm; r.unpack_ms += t_up;
    r.gemm_npu_ms += (npu_ms != nullptr ? *npu_ms : 0) - n0;
  }
  return true;
}

/// Square-stride "same"-padded form (the original signature; k/2 padding of the kernel in `cw`).
[[nodiscard]] inline bool RunConv2dNhwc(NpuQuantGemmEngine* eng, const Conv2dWeights& cw, const float* x, std::size_t H,
                                        std::size_t W, float* y, double* npu_ms, std::string* err,
                                        std::size_t tile_px = 16384, std::size_t stride = 1, std::size_t pix_begin = 0,
                                        std::size_t pix_end = static_cast<std::size_t>(-1)) {
  const std::size_t kh = cw.kh != 0 ? cw.kh : cw.k, kw = cw.kw != 0 ? cw.kw : cw.k;
  return RunConv2dNhwcGeom(eng, cw, Conv2dGeom::Symmetric(kh, kw, stride, stride), x, H, W, y, npu_ms, err, tile_px,
                           pix_begin, pix_end);
}

/// Heterogeneous conv: the first `npu_share` of the output pixels go through the NPU weights (`npu_w`, packed with
/// any pixel group), the rest are computed at the same time by the host fp32 GEMM (`cpu_w`, packed cpu_only), on a
/// second thread. Both halves write disjoint rows of `y`, so the layer takes about 1 / (1/t_npu + 1/t_cpu) even
/// when either side alone is slower. The host share is bounded by HostThreads() (OMP_NUM_THREADS).
[[nodiscard]] inline bool RunConv2dNhwcHeteroGeom(NpuQuantGemmEngine* eng, const Conv2dWeights& npu_w,
                                                  const Conv2dWeights& cpu_w, const Conv2dGeom& geo, const float* x,
                                                  std::size_t H, std::size_t W, float* y, double npu_share,
                                                  double* npu_ms, std::string* err, std::size_t tile_px = 16384) {
  const std::size_t kh = npu_w.kh != 0 ? npu_w.kh : npu_w.k, kw = npu_w.kw != 0 ? npu_w.kw : npu_w.k;
  const std::size_t total = geo.Ho(H, kh) * geo.Wo(W, kw);
  const std::size_t unit = std::max<std::size_t>(64, npu_w.g * 64);  // keep the NPU part a whole number of row slabs
  std::size_t split = static_cast<std::size_t>(static_cast<double>(total) * std::clamp(npu_share, 0.0, 1.0));
  split = std::min(total, split / unit * unit);
  if (split == 0) return RunConv2dNhwcGeom(eng, cpu_w, geo, x, H, W, y, nullptr, err, tile_px);
  if (split == total) return RunConv2dNhwcGeom(eng, npu_w, geo, x, H, W, y, npu_ms, err, tile_px);
  std::string cpu_err;
  bool cpu_ok = true;
  std::thread cpu_thread([&] { cpu_ok = RunConv2dNhwcGeom(eng, cpu_w, geo, x, H, W, y, nullptr, &cpu_err, tile_px, split, total); });
  const bool npu_ok = RunConv2dNhwcGeom(eng, npu_w, geo, x, H, W, y, npu_ms, err, tile_px, 0, split);
  cpu_thread.join();
  if (!cpu_ok && err != nullptr && npu_ok) *err = cpu_err;
  return npu_ok && cpu_ok;
}

[[nodiscard]] inline bool RunConv2dNhwcHetero(NpuQuantGemmEngine* eng, const Conv2dWeights& npu_w,
                                              const Conv2dWeights& cpu_w, const float* x, std::size_t H, std::size_t W,
                                              float* y, double npu_share, double* npu_ms, std::string* err,
                                              std::size_t tile_px = 16384, std::size_t stride = 1) {
  const std::size_t kh = npu_w.kh != 0 ? npu_w.kh : npu_w.k, kw = npu_w.kw != 0 ? npu_w.kw : npu_w.k;
  return RunConv2dNhwcHeteroGeom(eng, npu_w, cpu_w, Conv2dGeom::Symmetric(kh, kw, stride, stride), x, H, W, y, npu_share,
                                 npu_ms, err, tile_px);
}

/// x: [cin, H, W] -> y: [cout, H, W] (NCHW wrapper over the NHWC path).
[[nodiscard]] inline bool RunConv2d(NpuQuantGemmEngine* eng,
                                    const Conv2dWeights& cw, const float* x,
                                    std::size_t H, std::size_t W, float* y,
                                    double* npu_ms, std::string* err,
                                    std::size_t tile_px = 16384) {
  const std::size_t HW = H * W;
  std::vector<float> xn(HW * cw.cin), yn(HW * cw.cout);
  PoolFor(HW, [&](std::size_t b, std::size_t e) {
    for (std::size_t p = b; p < e; ++p)
      for (std::size_t ci = 0; ci < cw.cin; ++ci)
        xn[p * cw.cin + ci] = x[ci * HW + p];
  });
  if (!RunConv2dNhwc(eng, cw, xn.data(), H, W, yn.data(), npu_ms, err, tile_px))
    return false;
  PoolFor(HW, [&](std::size_t b, std::size_t e) {
    for (std::size_t p = b; p < e; ++p)
      for (std::size_t co = 0; co < cw.cout; ++co)
        y[co * HW + p] = yn[p * cw.cout + co];
  });
  return true;
}

}  // namespace mbufo::core::npu
