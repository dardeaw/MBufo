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
  if (Conv2dProfEnabled()) {
    // Table covers both reps (2 decodes); numbers below are per decode.
    std::printf("[vae-prof] per conv shape (per decode): calls im2col gemm_wall(npu+host) npu unpack | K-pad%% N-pad%% | useful GFLOP\n");
    double tot_im = 0, tot_g = 0, tot_n = 0, tot_u = 0, tot_pad = 0, tot_use = 0;
    for (const auto& [name, r] : Conv2dProfTable()) {
      const double calls = double(r.calls) / 2.0;
      const double K = double(r.cin * r.k * r.k), px = double(r.H * r.W);
      const double use = 2.0 * px * K * double(r.cout) / 1e9;
      const double pad = 2.0 * px * double(r.kp) * double(r.np) / 1e9;
      std::printf("[vae-prof] %-22s x%.0f im2col %7.0f gemm %7.0f npu %7.0f unpack %6.0f | K+%.0f%% N+%.0f%% | useful %.0f GF padded %.0f GF (x%.2f)\n",
                  name.c_str(), calls, r.im2col_ms / 2, r.gemm_wall_ms / 2, r.gemm_npu_ms / 2, r.unpack_ms / 2,
                  100.0 * (double(r.kp) / K - 1), 100.0 * (double(r.np) / double(r.cout) - 1), use * calls, pad * calls, pad / use);
      tot_im += r.im2col_ms / 2; tot_g += r.gemm_wall_ms / 2; tot_n += r.gemm_npu_ms / 2; tot_u += r.unpack_ms / 2;
      tot_use += use * calls; tot_pad += pad * calls;
    }
    std::printf("[vae-prof] TOTAL im2col %.0f gemm_wall %.0f (npu %.0f, gemm host %.0f) unpack %.0f ms | useful %.0f GF padded %.0f GF\n",
                tot_im, tot_g, tot_n, tot_g - tot_n, tot_u, tot_use, tot_pad);
  }
  return 0;
}
