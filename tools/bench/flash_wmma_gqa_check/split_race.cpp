// split_race: the split-KV path under back-to-back layers, at the Muse Glimmer shape.  split_race [seconds]
// Part 1: rows outside the tiles a query needs hold NaN and must not reach the output.
// Part 2: unsynchronized layers must match a synchronized reference (scratch reuse).
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
using namespace mbufo::core::compute::flash_wmma_gqa;
#define CK(x) do { hipError_t e = (x); if (e != hipSuccess) { std::printf("HIP %s line %d\n", hipGetErrorString(e), __LINE__); std::exit(2); } } while (0)
constexpr unsigned D = 128, H = 32, KH = 2, L = 52, START = 16384, CAP = START + 1024 + 128;
static float Scale() { return 1.0f / std::sqrt(float(D)); }
struct Cmp { size_t nan = 0, diff = 0; long row = -1; };
static Cmp Compare(const std::vector<float>& a, const std::vector<float>& b) {
  Cmp c;
  for (size_t i = 0; i < a.size(); ++i) {
    const bool bad = !std::isfinite(a[i]), d = !bad && std::fabs(a[i] - b[i]) > 1e-3f;
    c.nan += bad; c.diff += d;
    if ((bad || d) && c.row < 0) c.row = long(i / (H * D));
  }
  return c;
}
int main(int argc, char** argv) {
  const double budget = argc > 1 ? std::atof(argv[1]) : 40;
  std::vector<__half> hk(size_t(CAP) * KH * D);
  for (auto& x : hk) x = __float2half((rand() / float(RAND_MAX) - 0.5f) * 2);
  std::vector<float> hq(size_t(1024) * H * D);
  for (auto& x : hq) x = (rand() / float(RAND_MAX) - 0.5f) * 2;
  __half *k, *v; float* q; std::vector<float*> out(L);
  CK(hipMalloc(&k, hk.size() * 2)); CK(hipMalloc(&v, hk.size() * 2)); CK(hipMalloc(&q, hq.size() * 4));
  for (auto& o : out) CK(hipMalloc(&o, hq.size() * 4));
  CK(hipMemcpy(k, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemcpy(v, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
  CK(hipMemcpy(q, hq.data(), hq.size() * 4, hipMemcpyHostToDevice));
  hipStream_t s; CK(hipStreamCreate(&s));

  size_t bad = 0;
  for (const unsigned start : {16384u, 16385u, 16390u, 16399u, 16420u, 16447u}) {
    for (const unsigned n : {31u, 300u, 677u}) {
      const unsigned window = 2048, lo = (start + 1 - window) & ~63u;
      auto run = [&](std::vector<float>& r) {
        CK(hipMemset(out[0], 0, size_t(n) * H * D * 4));
        if (!FlashWmmaPrefill(q, k, v, nullptr, out[0], n, start, H, KH, D, window, Scale(), s)) std::printf("refused\n");
        CK(hipStreamSynchronize(s)); r.resize(size_t(n) * H * D);
        CK(hipMemcpy(r.data(), out[0], r.size() * 4, hipMemcpyDeviceToHost));
      };
      std::vector<float> clean, dirty; run(clean);
      for (const char* where : {"below_lo", "past_end"}) {
        std::vector<__half> hv = hk;
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const size_t a = where[0] == 'b' ? 0 : size_t(start + n) * KH * D, b = where[0] == 'b' ? size_t(lo) * KH * D : hv.size();
        for (size_t i = a; i < b; ++i) hv[i] = __float2half(nan);
        CK(hipMemcpy(v, hv.data(), hv.size() * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(k, hv.data(), hv.size() * 2, hipMemcpyHostToDevice));
        run(dirty);
        const Cmp c = Compare(dirty, clean);
        if (c.nan || c.diff) ++bad, std::printf("STALE start=%u n=%u %s nan=%zu diff=%zu first_row=%ld\n", start, n, where, c.nan, c.diff, c.row);
        CK(hipMemcpy(v, hk.data(), hk.size() * 2, hipMemcpyHostToDevice)); CK(hipMemcpy(k, hk.data(), hk.size() * 2, hipMemcpyHostToDevice));
      }
    }
  }
  std::printf("stale check done\n"); std::fflush(stdout);

  const unsigned ns[] = {677, 672, 300, 668, 97, 512, 1000, 27};
  std::vector<std::vector<float>> ref;
  for (const unsigned n : ns)
    for (const unsigned w : {2048u, 0u}) {
      CK(hipStreamSynchronize(s));
      (void)FlashWmmaPrefill(q, k, v, nullptr, out[0], n, START, H, KH, D, w, Scale(), s);
      CK(hipStreamSynchronize(s)); std::vector<float> r(size_t(n) * H * D);
      CK(hipMemcpy(r.data(), out[0], r.size() * 4, hipMemcpyDeviceToHost)); ref.push_back(std::move(r));
    }
  const auto t0 = std::chrono::steady_clock::now();
  size_t passes = 0, layers = 0;
  std::vector<float> got;
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < budget) {
    const size_t c = passes % std::size(ns);
    const unsigned n = ns[c];
    for (unsigned l = 0; l < L; ++l) {
      (void)FlashWmmaPrefill(q, k, v, nullptr, out[l], n, START, H, KH, D, l % 4 == 3 ? 0 : 2048, Scale(), s);
    }
    CK(hipStreamSynchronize(s));
    for (unsigned l = 0; l < L; l += 1 + passes % 3) {
      got.resize(size_t(n) * H * D);
      CK(hipMemcpy(got.data(), out[l], got.size() * 4, hipMemcpyDeviceToHost));
      const Cmp r = Compare(got, ref[2 * c + (l % 4 == 3)]);
      ++layers;
      if (r.nan || r.diff) { if (++bad <= 12) std::printf("BAD pass=%zu layer=%u n=%u nan=%zu diff=%zu first_row=%ld\n", passes, l, n, r.nan, r.diff, r.row); }
    }
    ++passes;
  }
  std::printf("passes=%zu layers_checked=%zu bad=%zu\n", passes, layers, bad);
  return bad ? 1 : 0;
}