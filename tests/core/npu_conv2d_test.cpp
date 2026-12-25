// NPU convolution via im2col GEMM, checked against a float32 reference with the
// real Z-Image VAE decoder weights (conv_in 16->512, a 512->512 resnet conv,
// conv_out 128->3). Skips (77) when the model is absent.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <random>
#include <vector>

#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

using namespace mbufo::core::npu;

static void RefConv(const std::vector<float>& x, const std::vector<float>& w,
                    const std::vector<float>& b, std::size_t cin,
                    std::size_t cout, std::size_t H, std::size_t W,
                    std::vector<float>* y) {
  y->assign(cout * H * W, 0.0F);
  for (std::size_t co = 0; co < cout; ++co)
    for (std::size_t py = 0; py < H; ++py)
      for (std::size_t px = 0; px < W; ++px) {
        double acc = b[co];
        for (std::size_t ci = 0; ci < cin; ++ci)
          for (int ky = 0; ky < 3; ++ky)
            for (int kx = 0; kx < 3; ++kx) {
              const int yy = int(py) + ky - 1, xx = int(px) + kx - 1;
              if (yy < 0 || yy >= int(H) || xx < 0 || xx >= int(W))
                continue;
              acc += double(x[(ci * H + yy) * W + xx]) *
                     w[((co * cin + ci) * 3 + ky) * 3 + kx];
            }
        (*y)[(co * H + py) * W + px] = float(acc);
      }
}

// Strided 3x3 reference (NCHW, pad 1): the Qwen3-ASR audio stem convolutions.
static void RefConvS2(const std::vector<float>& x, const std::vector<float>& w,
                      const std::vector<float>& b, std::size_t cin,
                      std::size_t cout, std::size_t H, std::size_t W,
                      std::vector<float>* y) {
  const std::size_t Ho = (H + 1) / 2, Wo = (W + 1) / 2;
  y->assign(cout * Ho * Wo, 0.0F);
  for (std::size_t co = 0; co < cout; ++co)
    for (std::size_t oy = 0; oy < Ho; ++oy)
      for (std::size_t ox = 0; ox < Wo; ++ox) {
        double acc = b[co];
        for (std::size_t ci = 0; ci < cin; ++ci)
          for (int ky = 0; ky < 3; ++ky)
            for (int kx = 0; kx < 3; ++kx) {
              const int yy = int(oy) * 2 + ky - 1, xx = int(ox) * 2 + kx - 1;
              if (yy < 0 || yy >= int(H) || xx < 0 || xx >= int(W))
                continue;
              acc += double(x[(ci * H + yy) * W + xx]) *
                     w[((co * cin + ci) * 3 + ky) * 3 + kx];
            }
        (*y)[(co * Ho + oy) * Wo + ox] = float(acc);
      }
}

// ASR stem shapes with random weights: 1->480 on 128x100, 480->480 on 64x50 and
// 32x25, all stride 2 (-> 64x50, 32x25, 16x13).
static int StemTest(NpuQuantGemmEngine* eng) {
  struct S {
    std::size_t cin, cout, H, W;
  };
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.F, 1.F);
  int failures = 0;
  for (const S c : {S{1, 480, 128, 100}, S{480, 480, 64, 50}, S{480, 480, 32, 25}}) {
    std::vector<float> w(c.cout * c.cin * 9), b(c.cout), x(c.cin * c.H * c.W);
    const float ws = 1.0F / std::sqrt(float(c.cin * 9));
    for (auto& v : w) v = nd(rng) * ws;
    for (auto& v : b) v = nd(rng) * 0.1F;
    for (auto& v : x) v = nd(rng);
    Conv2dWeights cw;
    std::string err;
    if (!PackConv2d(eng, w.data(), b.data(), c.cin, c.cout, 3, &cw, &err)) {
      std::fprintf(stderr, "stem pack: %s\n", err.c_str());
      return 1;
    }
    const std::size_t HW = c.H * c.W, Ho = (c.H + 1) / 2, Wo = (c.W + 1) / 2;
    std::vector<float> xn(HW * c.cin), yn(Ho * Wo * c.cout), ref;
    for (std::size_t p = 0; p < HW; ++p)
      for (std::size_t ci = 0; ci < c.cin; ++ci) xn[p * c.cin + ci] = x[ci * HW + p];
    double ms = 0;
    if (!RunConv2dNhwc(eng, cw, xn.data(), c.H, c.W, yn.data(), &ms, &err, 4096, 2)) {
      std::fprintf(stderr, "stem run: %s\n", err.c_str());
      return 1;
    }
    RefConvS2(x, w, b, c.cin, c.cout, c.H, c.W, &ref);
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t co = 0; co < c.cout; ++co)
      for (std::size_t p = 0; p < Ho * Wo; ++p) {
        const double g = yn[p * c.cout + co], r = ref[co * Ho * Wo + p];
        ab += g * r; aa += g * g; bb += r * r;
      }
    const double cs = ab / (std::sqrt(aa * bb) + 1e-30);
    std::printf("[stem s2] %zux%zu %zu->%zu -> %zux%zu cos %.5f npu %.1f ms\n", c.H, c.W,
                c.cin, c.cout, Ho, Wo, cs, ms);
    if (cs < 0.995) ++failures;
  }
  return failures;
}

// Window convolution against the reference: every patch shape, sizes that do
// not divide by it, 1x1 kernels, and an image cut into several slabs.
static int WindowTest(NpuQuantGemmEngine* eng) {
  struct S {
    std::size_t cin, cout, k, H, W;
  };
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.F, 1.F);
  int failures = 0;
  for (const S c :
       {S{16, 512, 3, 17, 15}, S{512, 512, 3, 9, 10}, S{256, 128, 3, 21, 13},
        S{128, 128, 3, 33, 31}, S{128, 3, 3, 35, 37}, S{512, 256, 1, 12, 11},
        S{8, 4, 3, 130, 1100}}) {
    std::vector<float> w3(c.cout * c.cin * 9, 0.0F), w, b(c.cout),
        x(c.cin * c.H * c.W);
    const float ws = 1.0F / std::sqrt(float(c.cin * c.k * c.k));
    for (std::size_t i = 0; i < c.cout * c.cin; ++i)
      for (std::size_t t = 0; t < 9; ++t)
        if (c.k == 3 || t == 4) {
          w3[i * 9 + t] = nd(rng) * ws;
          w.push_back(w3[i * 9 + t]);
        }
    for (auto& v : b)
      v = nd(rng) * 0.1F;
    for (auto& v : x)
      v = nd(rng);
    const std::size_t HW = c.H * c.W;
    std::vector<float> xn(HW * c.cin), yn(HW * c.cout), ref;
    for (std::size_t p = 0; p < HW; ++p)
      for (std::size_t ci = 0; ci < c.cin; ++ci)
        xn[p * c.cin + ci] = x[ci * HW + p];
    WindowConv2d wc;
    std::string err;
    if (!PackWindowConv2d(eng, w.data(), b.data(), c.cin, c.cout, c.k, &wc,
                          &err) ||
        !RunWindowConv2dNhwc(eng, wc, xn.data(), c.H, c.W, yn.data(), &err)) {
      std::fprintf(stderr, "window: %s\n", err.c_str());
      return 1;
    }
    RefConv(x, w3, b, c.cin, c.cout, c.H, c.W, &ref);
    double dd = 0, rr = 0, worst = 0;
    for (std::size_t co = 0; co < c.cout; ++co)
      for (std::size_t p = 0; p < HW; ++p) {
        const double r = ref[co * HW + p], d = yn[p * c.cout + co] - r;
        dd += d * d;
        rr += r * r;
        worst = std::max(worst, std::abs(d));
      }
    const double snr = 10.0 * std::log10(rr / (dd + 1e-30));
    std::printf(
        "[window] k%zu %zux%zu %zu->%zu patch %zux%zu snr %.1f dB "
        "worst %.3f\n",
        c.k, c.H, c.W, c.cin, c.cout, wc.gy, wc.gx, snr, worst);
    if (snr < 35.0 || worst > 0.25)
      ++failures;
  }
  return failures;
}

int main() {
  {
    NpuQuantGemmEngine se;
    std::string e;
    if (!se.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &e)) {
      std::fprintf(stderr, "init: %s\n", e.c_str());
      return 1;
    }
    if (StemTest(&se) != 0) {
      std::printf("NPU_CONV2D_FAIL (stem)\n");
      return 1;
    }
    if (WindowTest(&se) != 0) {
      std::printf("NPU_CONV2D_FAIL (window)\n");
      return 1;
    }
  }
  const std::string dir = "/mnt/nvme-data/mbufo-models/z-image-turbo/vae";
  if (!std::filesystem::exists(dir + "/diffusion_pytorch_model.safetensors")) {
    std::printf("SKIP: VAE weights not found\n");
    return 77;
  }
  std::string err;
  NpuShardReader rd;
  if (!NpuShardReader::OpenDir(dir, &rd, &err)) {
    std::fprintf(stderr, "%s\n", err.c_str());
    return 1;
  }
  NpuQuantGemmEngine eng;
  if (!eng.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  struct Case {
    const char* name;
    std::size_t cin, cout, H, W;
  };
  std::mt19937 rng(3);
  std::normal_distribution<float> nd(0.F, 1.F);
  int failures = 0;
  for (const Case c : {Case{"decoder.conv_in", 16, 512, 16, 16},
                       Case{"decoder.mid_block.resnets.0.conv1", 512, 512, 16, 16},
                       Case{"decoder.conv_out", 128, 3, 32, 32},
                       Case{"decoder.mid_block.resnets.0.conv1", 512, 512, 48, 48}}) {
    std::vector<float> w, b;
    if (!rd.ReadF32(std::string(c.name) + ".weight", c.cout * c.cin * 9, &w, &err) ||
        !rd.ReadF32(std::string(c.name) + ".bias", c.cout, &b, &err)) {
      std::fprintf(stderr, "%s: %s\n", c.name, err.c_str());
      return 1;
    }
    std::vector<float> x(c.cin * c.H * c.W);
    for (auto& v : x)
      v = nd(rng);
    Conv2dWeights cw;
    if (!PackConv2d(&eng, w.data(), b.data(), c.cin, c.cout, 3, &cw, &err)) {
      std::fprintf(stderr, "pack %s: %s\n", c.name, err.c_str());
      return 1;
    }
    std::vector<float> y(c.cout * c.H * c.W), ref;
    double ms = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!RunConv2d(&eng, cw, x.data(), c.H, c.W, y.data(), &ms, &err)) {
      std::fprintf(stderr, "run %s: %s\n", c.name, err.c_str());
      return 1;
    }
    const double wall = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
    RefConv(x, w, b, c.cin, c.cout, c.H, c.W, &ref);
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < y.size(); ++i) {
      ab += double(y[i]) * ref[i];
      aa += double(y[i]) * y[i];
      bb += double(ref[i]) * ref[i];
    }
    const double cs = ab / (std::sqrt(aa * bb) + 1e-30);
    const double gflop = 2.0 * c.cout * c.cin * 9 * c.H * c.W / 1e9;
    std::printf("[conv] %-36s %zux%zu %3zu->%-3zu cos %.5f  npu %.1f ms wall %.1f ms (%.2f GFLOP)\n",
                c.name, c.H, c.W, c.cin, c.cout, cs, ms, wall, gflop);
    if (cs < 0.995)
      ++failures;
  }
  std::printf("%s\n", failures == 0 ? "NPU_CONV2D_PASS" : "NPU_CONV2D_FAIL");
  return failures == 0 ? 0 : 1;
}
