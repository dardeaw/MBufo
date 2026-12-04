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

int main() {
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
