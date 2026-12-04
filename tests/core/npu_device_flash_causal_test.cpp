// Causal grouped-query flash attention (d=128) on device-resident activations
// vs a host fp32 reference. Bundles directory: MBUFO_NPU_FLASH_DIR (default:
// the data dir's flash_mha).
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "src/core/compute/npu/npu_device_flash.hpp"
#include "src/core/compute/npu/npu_device_gemm.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;

static double Cos(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return ab / (std::sqrt(aa * bb) + 1e-30);
}

int main() {
  const char* fd = std::getenv("MBUFO_NPU_FLASH_DIR");
  const std::string dir =
      fd != nullptr ? fd : "/mnt/nvme-data/mbufo-models/npu-kernels/flash_mha";
  NpuQuantGemmEngine eng;
  std::string err;
  if (!eng.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  NpuDeviceGemm dev(&eng);
  if (!dev.Init(&err)) {
    std::fprintf(stderr, "gemm: %s\n", err.c_str());
    return 1;
  }
  constexpr std::size_t D = 128;
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.f, 1.f);
  int failures = 0;
  struct Case {
    std::size_t H, KV, n;
  };
  NpuDeviceFlash flash(eng.session(), dir, D, true, 8);
  flash.set_evict([&](std::string* e) {
    NpuDeviceMatrix a, b;
    double ms = 0;
    return dev.Allocate(1, 1024, &a, e) && dev.Allocate(1, 1024, &b, e) &&
           dev.Gelu(a, &b, &ms, e);
  });
  for (const Case c : {Case{16, 8, 1000}, Case{16, 8, 600}, Case{16, 8, 300},
                       Case{16, 8, 1000}}) {
    if (!flash.Supports(c.n, c.H)) {
      std::printf("[flash] H=%zu n=%zu: no bundle, skipped\n", c.H, c.n);
      continue;
    }
    const std::size_t qc = c.H * D, kc = c.KV * D;
    std::vector<float> q(c.n * qc), k(c.n * kc), v(c.n * kc), got(c.n * qc),
        ref(c.n * qc, 0.f);
    for (auto& x : q)
      x = nd(rng);
    for (auto& x : k)
      x = nd(rng);
    for (auto& x : v)
      x = nd(rng);
    for (std::size_t h = 0; h < c.H; ++h) {
      const std::size_t g = h / (c.H / c.KV);
      for (std::size_t i = 0; i < c.n; ++i) {
        std::vector<double> s(i + 1);
        double mx = -1e30;
        for (std::size_t j = 0; j <= i; ++j) {
          double dot = 0;
          for (std::size_t t = 0; t < D; ++t)
            dot += double(q[i * qc + h * D + t]) * k[j * kc + g * D + t];
          s[j] = dot / std::sqrt(double(D));
          mx = std::max(mx, s[j]);
        }
        double sum = 0;
        for (auto& x : s) {
          x = std::exp(x - mx);
          sum += x;
        }
        for (std::size_t t = 0; t < D; ++t) {
          double o = 0;
          for (std::size_t j = 0; j <= i; ++j)
            o += s[j] * v[j * kc + g * D + t];
          ref[i * qc + h * D + t] = float(o / sum);
        }
      }
    }
    NpuDeviceMatrix dq, dk, dv, dc;
    double ms = 0;
    bool ok = dev.Upload(q.data(), c.n, qc, &dq, &err) &&
              dev.Upload(k.data(), c.n, kc, &dk, &err) &&
              dev.Upload(v.data(), c.n, kc, &dv, &err) &&
              dev.Allocate(c.n, qc, &dc, &err) &&
              flash.Run(dq, dk, dv, c.n, c.H, &dc, &ms, &err);
    double cs = 0;
    if (ok) {
      dev.Download(dc, got.data());
      cs = Cos(ref, got);
      std::size_t first = c.n, cnt = 0;
      for (std::size_t i = 0; i < c.n; ++i) {
        bool bad = false;
        for (std::size_t t = 0; t < qc; ++t)
          bad |= !std::isfinite(got[i * qc + t]);
        if (bad) {
          ++cnt;
          if (first == c.n)
            first = i;
        }
      }
      std::printf("  nan rows=%zu first=%zu\n", cnt, first);
    }
    std::printf(
        "[flash] causal GQA H=%zu KV=%zu n=%zu: ok=%d cos=%.5f npu=%.2fms %s\n",
        c.H, c.KV, c.n, ok ? 1 : 0, cs, ms, ok ? "" : err.c_str());
    if (!ok || !(cs >= 0.998))
      ++failures;
  }
  std::puts(failures == 0 ? "FLASH_CAUSAL_PASS" : "FLASH_CAUSAL_FAIL");
  return failures == 0 ? 0 : 1;
}