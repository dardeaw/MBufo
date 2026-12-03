// Flash attention (head_dim 128, bidirectional) on the NPU against the blocked
// host reference. Needs a bundle in <kernel dir>/../flash_mha for (heads=8,
// pad=1024); reports speed and cosine.
#include "src/core/compute/npu/npu_flash_attention.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;

int main(int argc, char** argv) {
  if (argc > 2 &&
      std::string(argv[1]) ==
          "--bare") {  // flash only: a session with no GEMM kernels loaded
    std::string e;
    auto session = HrxSession::Open(0, &e);
    if (!session) {
      std::fprintf(stderr, "open failed: %s\n", e.c_str());
      return 1;
    }
    NpuFlashAttention fa(session.get(),
                         "/mnt/nvme-data/mbufo-models/npu-kernels/flash_mha");
    std::mt19937 prng(3);
    std::normal_distribution<float> pnd(0.F, 1.F);
    for (int i = 2; i < argc; ++i) {
      std::size_t H = 0, n = 0;
      if (std::sscanf(argv[i], "%zu:%zu", &H, &n) != 2)
        continue;
      std::vector<float> q(n * H * 128), k(q.size()), v(q.size()),
          out(q.size());
      for (auto* vec : {&q, &k, &v})
        for (auto& x : *vec)
          x = pnd(prng);
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok =
          fa.Run(q.data(), k.data(), v.data(), n, H, out.data(), &e);
      std::printf("[bare] %zu:%zu %s %.1fms\n", H, n, ok ? "ok" : "FAILED",
                  std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count());
      std::fflush(stdout);
    }
    return 0;
  }
  NpuQuantGemmEngine engine;
  std::string err;
  // MBUFO_NPU_QUANT_KERNELS points the test at a staged kernel directory (its
  // sibling flash_mha holds the bundles under test).
  const char* kdir = std::getenv("MBUFO_NPU_QUANT_KERNELS");
  if (!engine.Init(kdir != nullptr && kdir[0] != '\0'
                       ? kdir
                       : "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm",
                   &err)) {
    std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
    return 1;
  }
  if (argc > 1) {  // probe mode: `H:n H:n ...` runs the sequence once each, no
                   // reference, reports timing
    std::mt19937 prng(3);
    std::normal_distribution<float> pnd(0.F, 1.F);
    for (int i = 1; i < argc; ++i) {
      std::size_t H = 0, n = 0;
      if (std::sscanf(argv[i], "%zu:%zu", &H, &n) != 2)
        continue;
      std::vector<float> q(n * H * 128), k(q.size()), v(q.size()),
          out(q.size());
      for (auto* vec : {&q, &k, &v})
        for (auto& x : *vec)
          x = pnd(prng);
      const auto t0 = std::chrono::steady_clock::now();
      const bool ok = engine.FlashAttention(q.data(), k.data(), v.data(), n, H,
                                            out.data(), &err);
      std::printf("[probe] %zu:%zu %s %.1fms\n", H, n, ok ? "ok" : "FAILED",
                  std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count());
      std::fflush(stdout);
    }
    return 0;
  }
  // A GEMM between attention calls, as in a DiT layer: the kernels alternate on
  // the device.
  std::vector<float> gw(1024 * 1024, 0.01F), ga(64 * 1024, 0.1F), gc(64 * 1024);
  QuantWeightMatrix gm;
  if (!engine.PackMatrixKN(gw.data(), 1024, 1024, NpuQuantMode::kQ8Bfp16, true,
                           &gm, &err)) {
    std::fprintf(stderr, "pack failed: %s\n", err.c_str());
    return 1;
  }
  int failures = 0;
  // (heads, tokens): the 8-head test bundle, then the FLUX (24) and Z-Image
  // (30) sizes when present.
  const std::pair<std::size_t, std::size_t> cases[] = {
      {24, 4608}, {24, 4400}, {30, 4608}, {30, 4300}, {8, 1024},
      {8, 1000},  {8, 777},   {8, 600},   {8, 1024},  {8, 513}};
  for (const auto& [H, n] : cases) {
    if (!engine.FlashAttentionSupports(n, H)) {
      std::printf("[flash] heads=%zu n=%zu: no kernel bundle, skipped\n", H, n);
      continue;
    }
    const std::size_t qd = H * 128;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.F, 1.F);
    std::vector<float> q(n * qd), k(n * qd), v(n * qd), ref(n * qd),
        got(n * qd);
    for (auto* vec : {&q, &k, &v})
      for (auto& x : *vec)
        x = nd(rng);
    HostAttentionParams p;
    p.n = n;
    p.heads = H;
    p.kv_heads = H;
    p.head_dim = 128;
    p.scale = 1.0F / std::sqrt(128.0F);
    const auto h0 = std::chrono::steady_clock::now();
    HostAttention(q.data(), k.data(), v.data(), p, ref.data());
    const double host_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - h0)
                               .count();

    if (!engine.FlashAttention(q.data(), k.data(), v.data(), n, H, got.data(),
                               &err)) {
      std::printf("[flash] heads=%zu n=%zu not run: %s\n", H, n, err.c_str());
      ++failures;
      continue;
    }
    bool ok = true;
    const auto t0 = std::chrono::steady_clock::now();
    for (int layer = 0; layer < 3 && ok; ++layer) {
      ok = engine.Gemm(ga.data(), 64, gm, gc.data(), nullptr, nullptr, &err) &&
           engine.FlashAttention(q.data(), k.data(), v.data(), n, H, got.data(),
                                 &err);
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count() /
                      3.0;
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < ref.size(); ++i) {
      ab += double(ref[i]) * got[i];
      aa += double(ref[i]) * ref[i];
      bb += double(got[i]) * got[i];
    }
    const double cos = ab / std::sqrt(aa * bb);
    if (n % 512 != 0) {  // does the result look like "padded keys not masked"
                         // (stale length)?
      const std::size_t pad = NpuFlashAttention::PaddedLength(n);
      std::vector<float> q2(pad * H * 128, 0.F), k2(q2.size(), 0.F),
          v2(q2.size(), 0.F), r2(q2.size());
      std::copy(q.begin(), q.end(), q2.begin());
      std::copy(k.begin(), k.end(), k2.begin());
      std::copy(v.begin(), v.end(), v2.begin());
      HostAttentionParams p2 = p;
      p2.n = pad;
      HostAttention(q2.data(), k2.data(), v2.data(), p2, r2.data());
      double x = 0, y = 0, z = 0;
      for (std::size_t i = 0; i < n * H * 128; ++i) {
        x += double(r2[i]) * got[i];
        y += double(r2[i]) * r2[i];
        z += double(got[i]) * got[i];
      }
      std::printf("[flash]   cos vs unmasked-padding reference: %.6f\n",
                  x / std::sqrt(y * z));
    }
    if (cos < 0.9989) {  // where is it wrong: per (row, head) cosine
      std::size_t bad = 0, worst_t = 0, worst_h = 0;
      double worst = 1.0;
      for (std::size_t t = 0; t < n; ++t)
        for (std::size_t h = 0; h < H; ++h) {
          double x = 0, y = 0, z = 0;
          for (std::size_t i = 0; i < 128; ++i) {
            const double a = ref[t * H * 128 + h * 128 + i],
                         b = got[t * H * 128 + h * 128 + i];
            x += a * b;
            y += a * a;
            z += b * b;
          }
          const double c = x / std::sqrt(y * z + 1e-30);
          if (c < 0.99)
            ++bad;
          if (c < worst) {
            worst = c;
            worst_t = t;
            worst_h = h;
          }
        }
      std::printf(
          "[flash]   bad rows (cos<0.99): %zu of %zu; worst row %zu head %zu "
          "cos %.4f\n",
          bad, n * H, worst_t, worst_h, worst);
    }
    std::printf(
        "[flash] heads=%zu n=%zu npu_wall=%.2fms host=%.1fms cos=%.6f\n", H, n,
        ms, host_ms, cos);
    if (!ok || cos < 0.995)
      ++failures;
  }
  std::puts(failures == 0 ? "FLASH_ATTENTION_PASS" : "FLASH_ATTENTION_FAIL");
  return failures == 0 ? 0 : 1;
}