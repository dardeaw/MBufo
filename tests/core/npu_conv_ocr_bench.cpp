// F0-4(c): NPU (im2col + Q8 bfp16 GEMM) vs host fp32 sgemm for the convolution shapes of PP-OCRv5 server
// (PPHGNetV2-B4 backbone, det 960x960 / rec 48x320). Random weights: timing and NPU-vs-host cosine only.
//   npu_conv_ocr_bench [reps]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_host_conv2d.hpp"

using namespace mbufo::core::npu;

namespace {
struct Case {
  const char* tag;
  std::size_t cin, cout, k, H, W, stride;
};
double Ms(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
}  // namespace

int main(int argc, char** argv) {
  const int reps = argc > 1 ? std::atoi(argv[1]) : 3;
  std::string err;
  NpuQuantGemmEngine eng;
  if (!eng.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  const Case cases[] = {
      {"det stem1 3->32 s2", 3, 32, 3, 960, 960, 2},
      {"det stem2 32->48 s1", 32, 48, 3, 480, 480, 1},
      {"det s1 48->48 k3 @240", 48, 48, 3, 240, 240, 1},
      {"det s1 128->48 k1 @240", 128, 48, 1, 240, 240, 1},
      {"det s2 96->96 k3 @120", 96, 96, 3, 120, 120, 1},
      {"det s2 512->128 k1 @120", 512, 128, 1, 120, 120, 1},
      {"det s3 192->192 k3 @60", 192, 192, 3, 60, 60, 1},
      {"det s3 1024->256 k1 @60", 1024, 256, 1, 60, 60, 1},
      {"det s4 384->384 k3 @30", 384, 384, 3, 30, 30, 1},
      {"det s4 2048->512 k1 @30", 2048, 512, 1, 30, 30, 1},
      {"rec stem 3->32 s2 48x320", 3, 32, 3, 48, 320, 2},
      {"rec s1 64->64 k3 24x160", 64, 64, 3, 24, 160, 1},
      {"rec s2 128->128 k3 12x80", 128, 128, 3, 12, 80, 1},
      {"rec s3 256->256 k3 6x40", 256, 256, 3, 6, 40, 1},
      {"rec 8 lines s1 64->64 24x1280", 64, 64, 3, 24, 1280, 1},  // 8 lines concatenated along W
      {"rec 8 lines s2 128->128 12x640", 128, 128, 3, 12, 640, 1},
  };
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.F, 1.F);
  std::printf("%-32s %9s %9s %7s %8s %s\n", "shape", "npu_ms", "cpu_ms", "cpu/npu", "GF(use)", "cos");
  double tot_npu = 0, tot_cpu = 0;
  for (const Case& c : cases) {
    const std::size_t K = c.cin * c.k * c.k;
    std::vector<float> w(c.cout * K), b(c.cout, 0.F);
    const float s = 1.0F / std::sqrt(float(K));
    for (auto& v : w) v = nd(rng) * s;
    std::vector<float> x(c.H * c.W * c.cin);
    for (auto& v : x) v = nd(rng);
    const std::size_t grp = std::getenv("CONV_GROUP") ? std::strtoul(std::getenv("CONV_GROUP"), nullptr, 10) : 1;
    Conv2dWeights wn, wc;
    if (!PackConv2d(&eng, w.data(), b.data(), c.cin, c.cout, c.k, &wn, &err, false, grp) ||
        !PackConv2d(&eng, w.data(), b.data(), c.cin, c.cout, c.k, &wc, &err, true)) {
      std::fprintf(stderr, "pack %s: %s\n", c.tag, err.c_str());
      return 1;
    }
    const std::size_t Ho = (c.H + 2 * (c.k / 2) - c.k) / c.stride + 1, Wo = (c.W + 2 * (c.k / 2) - c.k) / c.stride + 1;
    std::vector<float> yn(Ho * Wo * c.cout), yc(Ho * Wo * c.cout);
    double bn = 1e30, bc = 1e30, dummy = 0;
    Conv2dProfTable().clear();
    for (int r = 0; r <= reps; ++r) {
      const auto t = std::chrono::steady_clock::now();
      if (!RunConv2dNhwc(&eng, wn, x.data(), c.H, c.W, yn.data(), &dummy, &err, 16384, c.stride)) { std::fprintf(stderr, "npu %s: %s\n", c.tag, err.c_str()); return 1; }
      const double a = Ms(t);
      if (r > 0) bn = std::min(bn, a);  // run 0 = warm-up (kernel load, weight pack)
    }
    if (Conv2dProfEnabled())
      for (const auto& [name, r] : Conv2dProfTable()) {
        const double n = double(r.calls);
        std::printf("   prof %-24s im2col %7.1f  gemm_wall %7.1f (npu kernel %7.1f)  unpack %6.1f  [K %zu->%zu, N %zu->%zu]\n", c.tag, r.im2col_ms / n,
                    r.gemm_wall_ms / n, r.gemm_npu_ms / n, r.unpack_ms / n, c.cin * c.k * c.k, r.kp, c.cout, r.np);
      }
    Conv2dProfTable().clear();
    for (int r = 0; r <= reps; ++r) {
      const auto t = std::chrono::steady_clock::now();
      if (!RunConv2dNhwc(&eng, wc, x.data(), c.H, c.W, yc.data(), &dummy, &err, 16384, c.stride)) { std::fprintf(stderr, "cpu %s: %s\n", c.tag, err.c_str()); return 1; }
      if (r > 0) bc = std::min(bc, Ms(t));
    }
    double bh = -1;
    if (const char* sh = std::getenv("CONV_SHARE")) {
      bh = 1e30;
      std::vector<float> yh(Ho * Wo * c.cout);
      for (int r = 0; r <= reps; ++r) {
        const auto t = std::chrono::steady_clock::now();
        if (!RunConv2dNhwcHetero(&eng, wn, wc, x.data(), c.H, c.W, yh.data(), std::atof(sh), &dummy, &err, 16384, c.stride)) { std::fprintf(stderr, "het %s: %s\n", c.tag, err.c_str()); return 1; }
        if (r > 0) bh = std::min(bh, Ms(t));
      }
      double hb = 0, ha = 0, hh = 0;
      for (std::size_t i = 0; i < yh.size(); ++i) { hb += double(yh[i]) * yc[i]; ha += double(yh[i]) * yh[i]; hh += double(yc[i]) * yc[i]; }
      if (hb / std::sqrt(ha * hh) < 0.9999) std::printf("   HETERO MISMATCH cos %.5f\n", hb / std::sqrt(ha * hh));
    }
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < yn.size(); ++i) { ab += double(yn[i]) * yc[i]; aa += double(yn[i]) * yn[i]; bb += double(yc[i]) * yc[i]; }
    const double gf = 2.0 * Ho * Wo * c.cout * K / 1e9;
    std::printf("%-32s %9.1f %9.1f %7.2f %8.2f %.5f  hetero %.1f\n", c.tag, bn, bc, bc / bn, gf, ab / std::sqrt(aa * bb), bh);
    tot_npu += bn; tot_cpu += bc;
  }
  std::printf("sum: npu %.0f ms, cpu %.0f ms\n", tot_npu, tot_cpu);
  // host depthwise convolutions (no NPU form): PP-OCRv5 det/rec shapes
  struct Dw { const char* tag; std::size_t C, k, H, W, sh, sw; };
  for (const Dw d : {Dw{"dw 192 5x5 @120x120", 192, 5, 120, 120, 1, 1}, Dw{"dw 192 5x5 @60x60", 192, 5, 60, 60, 1, 1},
                     Dw{"dw 384 5x5 @30x30", 384, 5, 30, 30, 1, 1}, Dw{"dw 1024 3x3 s2 @60x60", 1024, 3, 60, 60, 2, 2},
                     Dw{"rec dw 192 5x5 @12x80", 192, 5, 12, 80, 1, 1}}) {
    std::vector<float> w(d.C * d.k * d.k), b(d.C, 0.1F), x(d.H * d.W * d.C);
    for (auto& v : w) v = nd(rng) * 0.2F;
    for (auto& v : x) v = nd(rng);
    const auto wt = DepthwiseWeightsTapMajor2d(w.data(), d.C, d.k, d.k);
    const Conv2dGeom geo = Conv2dGeom::Symmetric(d.k, d.k, d.sh, d.sw);
    std::vector<float> y(geo.Ho(d.H, d.k) * geo.Wo(d.W, d.k) * d.C);
    double best = 1e30;
    for (int r = 0; r <= reps; ++r) {
      const auto t = std::chrono::steady_clock::now();
      DepthwiseConv2dNhwc(x.data(), d.H, d.W, d.C, wt.data(), b.data(), d.k, d.k, geo, y.data());
      if (r > 0) best = std::min(best, Ms(t));
    }
    std::printf("%-32s host %9.2f ms\n", d.tag, best);
  }
  return 0;
}