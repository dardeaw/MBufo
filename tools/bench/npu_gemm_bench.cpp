// NPU quantized-GEMM microbenchmark: measures NpuQuantGemmEngine on its own
// (no model), so kernel / packing / host-side changes can be compared on the
// same shapes before and after.
//
//   build/npu/npu_gemm_bench [--shapes KxN,KxN,...] [--m 64,512,...]
//                            [--mode q8|q4] [--streamed] [--iters N]
//                            [--check] [--csv]
//
// Run with `export LD_LIBRARY_PATH=/opt/rocm/lib`; the NPU serves one job at a
// time, so stop other NPU users first. Shapes are logical (K x N, both
// multiples of 256); the engine pads internally, so the reported TFLOPS use
// the logical 2*M*K*N flop count and padding overhead counts against it.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace {

using mbufo::core::npu::NpuQuantGemmEngine;
using mbufo::core::npu::NpuQuantMode;
using mbufo::core::npu::QuantWeightMatrix;

std::vector<std::size_t> ParseList(const std::string& s, char sep) {
  std::vector<std::size_t> out;
  std::size_t pos = 0;
  while (pos <= s.size()) {
    const std::size_t e = s.find(sep, pos);
    const std::string tok = s.substr(pos, e == std::string::npos ? e : e - pos);
    if (!tok.empty())
      out.push_back(std::strtoull(tok.c_str(), nullptr, 10));
    if (e == std::string::npos)
      break;
    pos = e + 1;
  }
  return out;
}

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return ab / (std::sqrt(aa * bb) + 1e-30);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::pair<std::size_t, std::size_t>> shapes = {
      {1024, 1024}, {2560, 2560}, {3840, 3840}, {5376, 5376}, {5376, 14336}};
  std::vector<std::size_t> ms = {64, 512, 2048};
  NpuQuantMode mode = NpuQuantMode::kQ8Bfp16;
  bool streamed = false, check = false, csv = false;
  int iters = 3;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--shapes") {
      shapes.clear();
      std::size_t pos = 0;
      const std::string v = next();
      while (pos < v.size()) {
        const std::size_t e = v.find(',', pos);
        const std::string t =
            v.substr(pos, e == std::string::npos ? e : e - pos);
        const std::size_t x = t.find('x');
        if (x != std::string::npos) {
          shapes.push_back({std::strtoull(t.c_str(), nullptr, 10),
                            std::strtoull(t.c_str() + x + 1, nullptr, 10)});
        }
        if (e == std::string::npos)
          break;
        pos = e + 1;
      }
    } else if (a == "--m") {
      ms = ParseList(next(), ',');
    } else if (a == "--mode") {
      mode = next() == "q4" ? NpuQuantMode::kQ4Q4nx : NpuQuantMode::kQ8Bfp16;
    } else if (a == "--iters") {
      iters = std::max(1, std::atoi(next().c_str()));
    } else if (a == "--streamed") {
      streamed = true;
    } else if (a == "--check") {
      check = true;
    } else if (a == "--csv") {
      csv = true;
    } else {
      std::fprintf(stderr, "unknown arg %s\n", a.c_str());
      return 2;
    }
  }

  NpuQuantGemmEngine eng;
  std::string err;
  if (!eng.Init("", &err)) {
    std::fprintf(stderr, "engine init failed: %s\n", err.c_str());
    return 1;
  }
  std::printf("%s,K,N,M,%s,ms,npu_ms,tflops,pack_s%s\n", csv ? "bench" : "#",
              streamed ? "streamed" : "resident", check ? ",cos" : "");

  std::mt19937 rng(1234);
  std::normal_distribution<float> nd(0.f, 0.05f);
  int failures = 0;
  for (const auto& [K, N] : shapes) {
    std::vector<float> w(K * N);
    for (auto& v : w)
      v = nd(rng);
    QuantWeightMatrix wm;
    const auto p0 = std::chrono::steady_clock::now();
    if (!eng.PackMatrixKN(w.data(), K, N, mode, !streamed, &wm, &err)) {
      std::fprintf(stderr, "pack %zux%zu failed: %s\n", K, N, err.c_str());
      ++failures;
      continue;
    }
    const double pack_s =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - p0)
            .count();
    for (std::size_t M : ms) {
      std::vector<float> a(M * K), c(M * N);
      for (auto& v : a)
        v = nd(rng) * 4.f;
      double best_ms = 1e30, best_npu = 0;
      bool ok = true;
      for (int it = 0; it < iters + 1; ++it) {  // first run is a warmup
        double npu = 0;
        const auto t0 = std::chrono::steady_clock::now();
        if (!eng.Gemm(a.data(), M, wm, c.data(), nullptr, &npu, &err)) {
          std::fprintf(stderr, "gemm failed: %s\n", err.c_str());
          ok = false;
          break;
        }
        const double ms_t = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
        if (it > 0 && ms_t < best_ms)
          best_ms = ms_t, best_npu = npu;
      }
      if (!ok) {
        ++failures;
        continue;
      }
      const double tflops = 2.0 * M * K * N / (best_ms * 1e-3) / 1e12;
      std::printf("%s,%zu,%zu,%zu,,%.2f,%.2f,%.3f,%.2f", csv ? "bench" : " ", K,
                  N, M, best_ms, best_npu, tflops, pack_s);
      if (check) {
        // fp32 host reference on the last (up to) 8 rows x all columns: the
        // last rows sit in the final, possibly partial, 64-row chunk.
        const std::size_t rows = std::min<std::size_t>(8, M);
        const std::size_t r0 = M - rows;
        std::vector<float> ref(rows * N, 0.f),
            got(c.begin() + r0 * N, c.begin() + (r0 + rows) * N);
        for (std::size_t r = 0; r < rows; ++r)
          for (std::size_t k = 0; k < K; ++k) {
            const float av = a[(r0 + r) * K + k];
            for (std::size_t n = 0; n < N; ++n)
              ref[r * N + n] += av * w[k * N + n];
          }
        std::printf(",%.6f", Cosine(ref, got));
      }
      std::printf("\n");
      std::fflush(stdout);
    }
  }
  return failures == 0 ? 0 : 1;
}