// Host attention microbenchmark (CPU only, no NPU needed). It is the baseline
// any NPU attention kernel has to beat, at the shapes of the models we run:
//
//   build/npu/npu_attn_bench [--n 512,1024,2048,4096] [--heads 56]
//                            [--kv-heads 56] [--head-dim 128]
//                            [--causal] [--window W] [--iters N] [--check]
//
// Reports ms per layer and GFLOPS (4 * n^2 * head_dim * heads, the QK^T and PV
// products; a causal or windowed mask still counts the full n^2).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_attention.hpp"

namespace {

using mbufo::core::npu::HostAttention;
using mbufo::core::npu::HostAttentionParams;

// Straightforward double-precision reference, one query at a time.
void Reference(const std::vector<float>& q, const std::vector<float>& k,
               const std::vector<float>& v, const HostAttentionParams& p,
               std::vector<float>* ctx) {
  const std::size_t H = p.heads, KVH = p.kv_heads, hd = p.head_dim, n = p.n;
  ctx->assign(n * H * hd, 0.0F);
  for (std::size_t h = 0; h < H; ++h) {
    const std::size_t kvh = h / (H / KVH);
    for (std::size_t i = 0; i < n; ++i) {
      std::size_t lo = 0, lim = p.causal ? i + 1 : n;
      if (p.window > 0) {
        lo = i > p.window ? i - p.window : 0;
        lim = std::min<std::size_t>(lim, i + p.window + 1);
      }
      std::vector<double> s(lim - lo);
      double mx = -1e300;
      for (std::size_t j = lo; j < lim; ++j) {
        double d = 0;
        for (std::size_t x = 0; x < hd; ++x)
          d += double(q[i * H * hd + h * hd + x]) *
               k[j * KVH * hd + kvh * hd + x];
        s[j - lo] = d * p.scale;
        mx = std::max(mx, s[j - lo]);
      }
      double sum = 0;
      for (auto& x : s)
        sum += (x = std::exp(x - mx));
      for (std::size_t j = lo; j < lim; ++j)
        for (std::size_t x = 0; x < hd; ++x)
          (*ctx)[i * H * hd + h * hd + x] +=
              float(s[j - lo] / sum * v[j * KVH * hd + kvh * hd + x]);
    }
  }
}

std::vector<std::size_t> ParseList(const std::string& s) {
  std::vector<std::size_t> out;
  std::size_t pos = 0;
  while (pos < s.size()) {
    const std::size_t e = s.find(',', pos);
    out.push_back(std::strtoull(s.substr(pos, e - pos).c_str(), nullptr, 10));
    if (e == std::string::npos)
      break;
    pos = e + 1;
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::size_t> ns = {512, 1024, 2048, 4096};
  HostAttentionParams p;
  p.heads = 56;
  p.kv_heads = 56;
  p.head_dim = 128;
  int iters = 2;
  bool check = false;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--n")
      ns = ParseList(next());
    else if (a == "--heads")
      p.heads = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--kv-heads")
      p.kv_heads = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--head-dim")
      p.head_dim = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--window")
      p.window = std::strtoull(next().c_str(), nullptr, 10);
    else if (a == "--iters")
      iters = std::max(1, std::atoi(next().c_str()));
    else if (a == "--causal")
      p.causal = true;
    else if (a == "--check")
      check = true;
    else {
      std::fprintf(stderr, "unknown arg %s\n", a.c_str());
      return 2;
    }
  }
  p.scale = 1.0F / std::sqrt(static_cast<float>(p.head_dim));

  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.F, 1.F);
  std::printf("# heads=%zu kv_heads=%zu head_dim=%zu causal=%d window=%zu\n",
              p.heads, p.kv_heads, p.head_dim, p.causal ? 1 : 0, p.window);
  std::printf("# n,ms,gflops%s\n", check ? ",max_abs_err" : "");
  int rc = 0;
  for (std::size_t n : ns) {
    p.n = n;
    std::vector<float> q(n * p.heads * p.head_dim),
        k(n * p.kv_heads * p.head_dim), v(n * p.kv_heads * p.head_dim),
        ctx(q.size());
    for (auto& x : q)
      x = nd(rng);
    for (auto& x : k)
      x = nd(rng);
    for (auto& x : v)
      x = nd(rng);
    double best = 1e30;
    for (int it = 0; it < iters + 1; ++it) {  // first run is a warmup
      const auto t0 = std::chrono::steady_clock::now();
      HostAttention(q.data(), k.data(), v.data(), p, ctx.data());
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      if (it > 0)
        best = std::min(best, ms);
    }
    const double gflops =
        4.0 * n * n * p.head_dim * p.heads / (best * 1e-3) / 1e9;
    std::printf("%zu,%.1f,%.1f", n, best, gflops);
    if (check && n <= 1024) {
      std::vector<float> ref;
      Reference(q, k, v, p, &ref);
      double err = 0;
      for (std::size_t x = 0; x < ref.size(); ++x)
        err = std::max(err, double(std::fabs(ref[x] - ctx[x])));
      std::printf(",%.3g", err);
      if (err > 1e-3)
        rc = 1;
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  return rc;
}