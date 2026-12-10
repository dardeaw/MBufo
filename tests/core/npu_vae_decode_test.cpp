// Full VAE decode on the NPU convolutions vs the diffusers float32 reference.
// usage: npu_vae_decode_test <z.f32 [16,H,W]> <ref.f32 [3,8H,8W]> <H> <W>
// (z and ref written by assets/vae_ref.py). Manual test: needs the reference files.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

#include "src/core/compute/npu/npu_vae_decoder.hpp"

using namespace mbufo::core::npu;

static std::vector<float> ReadF32(const char* p, std::size_t n) {
  std::vector<float> v(n);
  std::ifstream f(p, std::ios::binary);
  f.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(float)));
  if (!f.good())
    v.clear();
  return v;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::printf("usage: z.f32 ref.f32 H W\n");
    return 77;
  }
  const std::size_t H = std::strtoul(argv[3], nullptr, 10), W = std::strtoul(argv[4], nullptr, 10);
  const std::size_t LC = argc > 6 ? std::strtoul(argv[6], nullptr, 10) : 16;
  const auto z = ReadF32(argv[1], LC * H * W);
  const auto ref = ReadF32(argv[2], 3 * 64 * H * W);
  if (z.empty() || ref.empty()) {
    std::printf("reference files unreadable\n");
    return 1;
  }
  std::string err;
  NpuQuantGemmEngine eng;
  if (!eng.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  NpuVaeDecoder dec;
  if (!dec.Open(argc > 5 ? argv[5] : "/mnt/nvme-data/mbufo-models/z-image-turbo/vae", &eng, &err)) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  std::vector<float> img;
  for (int rep = 0; rep < 2; ++rep) {
    double ms = 0;
    const auto t0 = std::chrono::steady_clock::now();
    if (!dec.Decode(z, H, W, &img, &ms, &err)) {
      std::fprintf(stderr, "decode: %s\n", err.c_str());
      return 1;
    }
    const double wall = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0).count();
    std::printf("[vae] prof: conv(total) %.0f ms (npu %.0f) groupnorm+silu %.0f attention %.0f upsample %.0f\n",
                dec.prof.conv_ms, ms, dec.prof.gn_ms, dec.prof.att_ms, dec.prof.up_ms);
    double ab = 0, aa = 0, bb = 0, maxd = 0;
    for (std::size_t i = 0; i < img.size(); ++i) {
      ab += double(img[i]) * ref[i];
      aa += double(img[i]) * img[i];
      bb += double(ref[i]) * ref[i];
      maxd = std::max(maxd, std::abs(double(img[i]) - ref[i]));
    }
    std::printf("[vae] %zux%zu -> %zux%zu cos %.5f max|diff| %.4f npu %.0f ms wall %.0f ms\n", H, W,
                8 * H, 8 * W, ab / (std::sqrt(aa * bb) + 1e-30), maxd, ms, wall);
  }
  return 0;
}
