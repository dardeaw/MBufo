// P1 prototype: GEMM with bf16 activations resident on the device and the K
// blocks summed on the device. Compares NpuDeviceGemm with the
// host-accumulating NpuQuantGemmEngine::Gemm and with an fp32 reference, and
// chains two Linear layers on the device with no host step in between.
#include "src/core/compute/npu/npu_device_gemm.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "src/core/compute/npu/npu_pooling.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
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
  NpuQuantGemmEngine eng;
  std::string err;
  if (!eng.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  NpuDeviceGemm dev(&eng);
  if (!dev.Init(&err)) {
    std::fprintf(stderr, "device gemm: %s\n", err.c_str());
    return 1;
  }

  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0.f, 1.f);
  int failures = 0;
  struct Case {
    std::size_t M, K, N;
  };
  for (const Case cs : {Case{96, 1024, 1024}, Case{96, 2048, 2048},
                        Case{300, 4096, 2048}, Case{512, 3072, 1024}}) {
    std::vector<float> w(cs.K * cs.N), a(cs.M * cs.K);
    for (auto& v : w)
      v = nd(rng) * 0.03f;
    for (auto& v : a)
      v = nd(rng);
    QuantWeightMatrix wm;
    if (!eng.PackMatrixKN(w.data(), cs.K, cs.N, NpuQuantMode::kQ8Bfp16, true,
                          &wm, &err)) {
      std::fprintf(stderr, "pack: %s\n", err.c_str());
      return 1;
    }

    std::vector<float> host(cs.M * cs.N), ref(cs.M * cs.N, 0.f),
        got(cs.M * cs.N);
    double host_npu = 0;
    auto th = Clock::now();
    eng.Gemm(a.data(), cs.M, wm, host.data(), nullptr, &host_npu, &err);
    const double host_wall = Ms(th);
    for (std::size_t r = 0; r < std::min<std::size_t>(cs.M, 16); ++r)
      for (std::size_t k = 0; k < cs.K; ++k)
        for (std::size_t n = 0; n < cs.N; ++n)
          ref[r * cs.N + n] += a[r * cs.K + k] * w[k * cs.N + n];

    NpuDeviceMatrix da, dc;
    auto tu = Clock::now();
    if (!dev.Upload(a.data(), cs.M, cs.K, &da, &err)) {
      std::fprintf(stderr, "upload: %s\n", err.c_str());
      return 1;
    }
    const double up_ms = Ms(tu);
    double npu = 0;
    if (!dev.Run(da, wm, &dc, &npu, &err)) {
      std::printf("[device] %zux%zux%zu run failed: %s\n", cs.M, cs.K, cs.N,
                  err.c_str());
      ++failures;
      continue;
    }
    npu = 0;
    auto tr = Clock::now();
    dev.Run(da, wm, &dc, &npu, &err);
    const double run_wall = Ms(tr);
    auto td = Clock::now();
    dev.Download(dc, got.data());
    const double down_ms = Ms(td);

    const std::size_t rows = std::min<std::size_t>(cs.M, 16);
    std::vector<float> rr(ref.begin(), ref.begin() + rows * cs.N),
        gg(got.begin(), got.begin() + rows * cs.N),
        hh(host.begin(), host.begin() + rows * cs.N);
    const double c_dev = Cos(rr, gg), c_host = Cos(rr, hh);
    std::printf(
        "[device] M=%zu K=%zu N=%zu: device run %.2fms (npu chain %.2f) | host "
        "Gemm %.2fms (npu %.2f) | upload %.2fms download %.2fms | cos dev=%.6f "
        "host=%.6f\n",
        cs.M, cs.K, cs.N, run_wall, npu, host_wall, host_npu, up_ms, down_ms,
        c_dev, c_host);
    if (c_dev < 0.998)
      ++failures;
  }

  // Bias, and shapes that are not multiples of 1024 (packed with
  // force_1024_blocks so every block is 1024x1024).
  struct Odd {
    std::size_t M, K, N;
    bool bias;
  };
  for (const Odd o : {Odd{96, 1024, 1024, true}, Odd{96, 2048, 2048, true},
                      Odd{50, 256, 256, true}, Odd{70, 768, 3072, true},
                      Odd{300, 2560, 1024, false}, Odd{5, 1024, 4096, true}}) {
    std::vector<float> w(o.K * o.N), a(o.M * o.K), b(o.N);
    for (auto& v : w)
      v = nd(rng) * 0.03f;
    for (auto& v : a)
      v = nd(rng);
    for (auto& v : b)
      v = nd(rng) * 2.0f;
    QuantWeightMatrix wm;
    if (!eng.PackMatrixKN(w.data(), o.K, o.N, NpuQuantMode::kQ8Bfp16, true, &wm,
                          &err, true)) {
      std::fprintf(stderr, "pack: %s\n", err.c_str());
      return 1;
    }
    NpuDeviceBias db;
    if (o.bias && !dev.MakeBias(b.data(), o.N, &db, &err)) {
      std::fprintf(stderr, "bias: %s\n", err.c_str());
      return 1;
    }
    NpuDeviceMatrix da, dc;
    dev.Upload(a.data(), o.M, o.K, &da, &err);
    double npu = 0;
    const bool ok = dev.Run(da, wm, &dc, &npu, &err, o.bias ? &db : nullptr);
    std::vector<float> got(o.M * o.N), ref(o.M * o.N, 0.f);
    if (ok)
      dev.Download(dc, got.data());
    for (std::size_t r = 0; r < o.M; ++r)
      for (std::size_t n = 0; n < o.N; ++n)
        ref[r * o.N + n] = o.bias ? b[n] : 0.f;
    for (std::size_t r = 0; r < std::min<std::size_t>(o.M, 8); ++r)
      for (std::size_t k = 0; k < o.K; ++k)
        for (std::size_t n = 0; n < o.N; ++n)
          ref[r * o.N + n] += a[r * o.K + k] * w[k * o.N + n];
    const std::size_t rows = std::min<std::size_t>(o.M, 8);
    std::vector<float> rr(ref.begin(), ref.begin() + rows * o.N),
        gg(got.begin(), got.begin() + rows * o.N);
    const double c = Cos(rr, gg);
    std::printf(
        "[device] M=%zu K=%zu N=%zu bias=%d: ok=%d npu chain %.2fms cos=%.6f\n",
        o.M, o.K, o.N, o.bias ? 1 : 0, ok ? 1 : 0, npu, c);
    if (!ok || c < 0.998)
      ++failures;
  }

  // Many operands (two-level sums) and a comparison of the sum path with the
  // add-kernel path.
  struct Cmp {
    std::size_t M, K, N;
    bool bias;
  };
  for (const Cmp o : {Cmp{64, 4096, 1024, false}, Cmp{64, 5120, 1024, true},
                      Cmp{96, 14336, 1024, true}, Cmp{300, 3072, 2048, true},
                      Cmp{1, 1024, 1024, true}, Cmp{1, 2048, 2048, false}}) {
    std::vector<float> w(o.K * o.N), a(o.M * o.K), b(o.N);
    for (auto& v : w)
      v = nd(rng) * 0.02f;
    for (auto& v : a)
      v = nd(rng);
    for (auto& v : b)
      v = nd(rng) * 2.0f;
    QuantWeightMatrix wm;
    if (!eng.PackMatrixKN(w.data(), o.K, o.N, NpuQuantMode::kQ8Bfp16, true, &wm,
                          &err, true)) {
      std::fprintf(stderr, "pack: %s\n", err.c_str());
      return 1;
    }
    NpuDeviceBias db;
    if (o.bias && !dev.MakeBias(b.data(), o.N, &db, &err)) {
      std::fprintf(stderr, "bias: %s\n", err.c_str());
      return 1;
    }
    NpuDeviceMatrix da;
    dev.Upload(a.data(), o.M, o.K, &da, &err);
    std::vector<float> ref(o.M * o.N, 0.f);
    const std::size_t rows = std::min<std::size_t>(o.M, 4);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t n = 0; n < o.N; ++n)
        ref[r * o.N + n] = o.bias ? b[n] : 0.f;
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t k = 0; k < o.K; ++k)
        for (std::size_t n = 0; n < o.N; ++n)
          ref[r * o.N + n] += a[r * o.K + k] * w[k * o.N + n];
    std::vector<float> rr(ref.begin(), ref.begin() + rows * o.N);
    double ms[2] = {0, 0}, cs[2] = {0, 0};
    bool ok[2] = {false, false};
    for (int pass = 0; pass < 2; ++pass) {
      if (pass == 1) {
        dev.DisableSumPath();
      }
      NpuDeviceMatrix dc;
      double npu = 0;
      ok[pass] =
          dev.Run(da, wm, &dc, &npu, &err, o.bias ? &db : nullptr);  // warm
      if (!ok[pass]) {
        if (pass == 0)
          std::printf("[device] sum path failed: %s\n", err.c_str());
        continue;
      }
      npu = 0;
      for (int i = 0; i < 3; ++i)
        (void)dev.Run(da, wm, &dc, &npu, &err, o.bias ? &db : nullptr);
      ms[pass] = npu / 3.0;
      std::vector<float> got(o.M * o.N);
      dev.Download(dc, got.data());
      std::vector<float> gg(got.begin(), got.begin() + rows * o.N);
      cs[pass] = Cos(rr, gg);
    }
    std::printf(
        "[device] M=%zu K=%zu N=%zu bias=%d: sum path %.2fms cos=%.6f | "
        "add-kernel path %.2fms cos=%.6f\n",
        o.M, o.K, o.N, o.bias ? 1 : 0, ms[0], cs[0], ms[1], cs[1]);
    if (!ok[0] || cs[0] < 0.998)
      ++failures;
    // re-enable the sum path for the cases that follow
    NpuDeviceGemm fresh(&eng);
    (void)fresh;
    if (!dev.Init(&err)) {
      std::fprintf(stderr, "re-init: %s\n", err.c_str());
      return 1;
    }
  }

  // Residual as one more operand: C = A @ W + bias + R, also with enough K
  // blocks for a two-level sum.
  for (const Cmp o : {Cmp{96, 1024, 1024, true}, Cmp{64, 4096, 1024, true},
                      Cmp{70, 14336, 1024, true}, Cmp{1, 1024, 1024, false}}) {
    std::vector<float> w(o.K * o.N), a(o.M * o.K), b(o.N), rsd(o.M * o.N);
    for (auto& v : w)
      v = nd(rng) * 0.02f;
    for (auto& v : a)
      v = nd(rng);
    for (auto& v : b)
      v = nd(rng);
    for (auto& v : rsd)
      v = nd(rng) * 3.0f;
    QuantWeightMatrix wm;
    if (!eng.PackMatrixKN(w.data(), o.K, o.N, NpuQuantMode::kQ8Bfp16, true, &wm,
                          &err, true))
      return 1;
    NpuDeviceBias db;
    if (o.bias && !dev.MakeBias(b.data(), o.N, &db, &err))
      return 1;
    NpuDeviceMatrix da, dr, dc;
    dev.Upload(a.data(), o.M, o.K, &da, &err);
    dev.Upload(rsd.data(), o.M, o.N, &dr, &err);
    double npu = 0;
    const bool ok =
        dev.Run(da, wm, &dc, &npu, &err, o.bias ? &db : nullptr, &dr);
    std::vector<float> got(o.M * o.N), ref(o.M * o.N, 0.f);
    if (ok)
      dev.Download(dc, got.data());
    const std::size_t rows = std::min<std::size_t>(o.M, 4);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t n = 0; n < o.N; ++n)
        ref[r * o.N + n] = rsd[r * o.N + n] + (o.bias ? b[n] : 0.f);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t k = 0; k < o.K; ++k)
        for (std::size_t n = 0; n < o.N; ++n)
          ref[r * o.N + n] += a[r * o.K + k] * w[k * o.N + n];
    std::vector<float> rr(ref.begin(), ref.begin() + rows * o.N),
        gg(got.begin(), got.begin() + rows * o.N);
    const double c = Cos(rr, gg);
    std::printf(
        "[device] M=%zu K=%zu N=%zu bias=%d + residual: ok=%d npu chain %.2fms "
        "cos=%.6f\n",
        o.M, o.K, o.N, o.bias ? 1 : 0, ok ? 1 : 0, npu, c);
    if (!ok || c < 0.998)
      ++failures;
  }

  // Q4 (q4nx) weights through the same device paths: bias, residual, plain
  // GEMM, the three row families (M picks 64/128/256-row kernels) and a
  // two-level sum. Reference is the fp32 product, so the bound covers the 4-bit
  // quantisation error (cos about 0.997 per layer).
  for (const Cmp o : {Cmp{96, 1024, 1024, true}, Cmp{300, 2048, 1024, true},
                      Cmp{64, 4096, 1024, true}, Cmp{70, 14336, 1024, true},
                      Cmp{1, 1024, 1024, false}, Cmp{200, 1024, 2048, true}}) {
    std::vector<float> w(o.K * o.N), a(o.M * o.K), b(o.N), rsd(o.M * o.N);
    for (auto& v : w)
      v = nd(rng) * 0.02f;
    for (auto& v : a)
      v = nd(rng);
    for (auto& v : b)
      v = nd(rng);
    for (auto& v : rsd)
      v = nd(rng) * 3.0f;
    QuantWeightMatrix wm;
    if (!eng.PackMatrixKN(w.data(), o.K, o.N, NpuQuantMode::kQ4Q4nx, true, &wm,
                          &err, true))
      return 1;
    NpuDeviceBias db;
    if (o.bias && !dev.MakeBias(b.data(), o.N, &db, &err))
      return 1;
    NpuDeviceMatrix da, dr, dc;
    dev.Upload(a.data(), o.M, o.K, &da, &err);
    dev.Upload(rsd.data(), o.M, o.N, &dr, &err);
    double npu = 0;
    const bool ok =
        dev.Run(da, wm, &dc, &npu, &err, o.bias ? &db : nullptr, &dr);
    std::vector<float> got(o.M * o.N), ref(o.M * o.N, 0.f);
    if (ok)
      dev.Download(dc, got.data());
    const std::size_t rows = std::min<std::size_t>(o.M, 4);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t n = 0; n < o.N; ++n)
        ref[r * o.N + n] = rsd[r * o.N + n] + (o.bias ? b[n] : 0.f);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t k = 0; k < o.K; ++k)
        for (std::size_t n = 0; n < o.N; ++n)
          ref[r * o.N + n] += a[r * o.K + k] * w[k * o.N + n];
    std::vector<float> rr(ref.begin(), ref.begin() + rows * o.N),
        gg(got.begin(), got.begin() + rows * o.N);
    const double c = Cos(rr, gg);
    std::printf(
        "[device] Q4 M=%zu K=%zu N=%zu bias=%d + residual: ok=%d npu chain "
        "%.2fms cos=%.6f %s\n",
        o.M, o.K, o.N, o.bias ? 1 : 0, ok ? 1 : 0, npu, c,
        ok ? "" : err.c_str());
    if (!ok || c < 0.99)
      ++failures;
  }

  // Non-linear kernels: GELU (tanh form) and LayerNorm (no affine) on resident
  // activations.
  for (const std::size_t rows :
       {std::size_t{1}, std::size_t{70}, std::size_t{300}}) {
    for (const std::size_t cols : {std::size_t{1024}, std::size_t{4096}}) {
      std::vector<float> x(rows * cols);
      for (auto& v : x)
        v = nd(rng) * 2.0f;
      NpuDeviceMatrix dx, dy;
      if (!dev.Upload(x.data(), rows, cols, &dx, &err))
        return 1;
      std::vector<float> got(rows * cols), ref(rows * cols);
      double ms = 0;
      if (dev.HasGelu()) {
        const bool ok = dev.Gelu(dx, &dy, &ms, &err);
        if (ok)
          dev.Download(dy, got.data());
        for (std::size_t i = 0; i < ref.size(); ++i) {
          const double t = x[i];
          ref[i] =
              static_cast<float>(0.5 * t *
                                 (1.0 + std::tanh(0.7978845608028654 *
                                                  (t + 0.044715 * t * t * t))));
        }
        const double c = Cos(ref, got);
        std::printf("[device] gelu rows=%zu cols=%zu ok=%d %.2fms cos=%.6f\n",
                    rows, cols, ok ? 1 : 0, ms, c);
        if (!ok || c < 0.9995)
          ++failures;
      }
      if (dev.HasLayerNorm() && cols == 1024) {
        ms = 0;
        const bool ok = dev.LayerNorm(dx, &dy, &ms, &err);
        if (ok)
          dev.Download(dy, got.data());
        for (std::size_t r = 0; r < rows; ++r) {
          double m = 0, v = 0;
          for (std::size_t c = 0; c < cols; ++c)
            m += x[r * cols + c];
          m /= double(cols);
          for (std::size_t c = 0; c < cols; ++c)
            v += (x[r * cols + c] - m) * (x[r * cols + c] - m);
          v /= double(cols);
          for (std::size_t c = 0; c < cols; ++c)
            ref[r * cols + c] =
                float((x[r * cols + c] - m) / std::sqrt(v + 1e-5));
        }
        const double c = Cos(ref, got);
        std::printf("[device] layer_norm rows=%zu ok=%d %.2fms cos=%.6f\n",
                    rows, ok ? 1 : 0, ms, c);
        if (!ok || c < 0.9995)
          ++failures;
      }
    }
  }

  // Two Linear layers chained on the device: x -> W1 -> W2, no host step
  // between them.
  {
    const std::size_t M = 200, K = 1024, H = 2048, N = 1024;
    std::vector<float> w1(K * H), w2(H * N), x(M * K);
    for (auto& v : w1)
      v = nd(rng) * 0.03f;
    for (auto& v : w2)
      v = nd(rng) * 0.03f;
    for (auto& v : x)
      v = nd(rng);
    QuantWeightMatrix q1, q2;
    eng.PackMatrixKN(w1.data(), K, H, NpuQuantMode::kQ8Bfp16, true, &q1, &err);
    eng.PackMatrixKN(w2.data(), H, N, NpuQuantMode::kQ8Bfp16, true, &q2, &err);
    NpuDeviceMatrix dx, dh, dy;
    double npu = 0;
    dev.Upload(x.data(), M, K, &dx, &err);
    const bool ok =
        dev.Run(dx, q1, &dh, &npu, &err) && dev.Run(dh, q2, &dy, &npu, &err);
    std::vector<float> y(M * N), h(M * H), y_ref(M * N);
    if (ok)
      dev.Download(dy, y.data());
    // reference through the host engine, rounding the hidden layer to bf16 like
    // the device does
    eng.Gemm(x.data(), M, q1, h.data(), nullptr, nullptr, &err);
    for (auto& v : h)
      v = Bf16BitsToFloat(FloatToBf16Rne(v));
    eng.Gemm(h.data(), M, q2, y_ref.data(), nullptr, nullptr, &err);
    const double c = Cos(y_ref, y);
    std::printf(
        "[device] chained 2 layers on device (M=%zu %zu->%zu->%zu): ok=%d cos "
        "vs host chain=%.6f\n",
        M, K, H, N, ok ? 1 : 0, c);
    if (!ok || c < 0.998)
      ++failures;
  }
  // RMSNorm (weighted, eps 1e-6) and the element-wise product on the device.
  if (dev.HasRmsNorm() && dev.HasMul()) {
    const std::size_t M = 300, C = 1024;
    std::vector<float> x(M * C), y(M * C), wt(C), ref(M * C), prod(M * C),
        got(M * C);
    for (auto& v : x)
      v = nd(rng) * 2.f;
    for (auto& v : y)
      v = nd(rng);
    for (auto& v : wt)
      v = 1.f + 0.3f * nd(rng);
    for (std::size_t r = 0; r < M; ++r) {
      double ss = 0;
      for (std::size_t c = 0; c < C; ++c)
        ss += double(x[r * C + c]) * x[r * C + c];
      const double inv = 1.0 / std::sqrt(ss / C + 1e-6);
      for (std::size_t c = 0; c < C; ++c) {
        ref[r * C + c] = float(x[r * C + c] * inv * wt[c]);
        prod[r * C + c] = x[r * C + c] * y[r * C + c];
      }
    }
    NpuDeviceMatrix dx, dy, dn, dp;
    NpuDeviceAffine aw;
    double ms = 0;
    bool ok = dev.Upload(x.data(), M, C, &dx, &err) &&
              dev.Upload(y.data(), M, C, &dy, &err) &&
              dev.MakeRmsWeight(wt.data(), &aw, &err) &&
              dev.RmsNorm(dx, aw, &dn, &ms, &err);
    double c_rms = 0, c_mul = 0;
    if (ok) {
      dev.Download(dn, got.data());
      c_rms = Cos(ref, got);
      ok = dev.Mul(dx, dy, &dp, &ms, &err);
    }
    if (ok) {
      dev.Download(dp, got.data());
      c_mul = Cos(prod, got);
    }
    std::printf("[device] RMSNorm cos=%.6f, mul cos=%.6f ok=%d %s\n", c_rms,
                c_mul, ok ? 1 : 0, ok ? "" : err.c_str());
    if (!ok || c_rms < 0.9995 || c_mul < 0.9995)
      ++failures;
  }
  // Cross-slice RMSNorm: rows spanning 2 or 3 slices of the device layout.
  for (const std::size_t C :
       {std::size_t(2048), std::size_t(3072), std::size_t(4096)}) {
    if (!dev.HasRmsNorm(C))
      continue;
    const std::size_t M = 300;
    std::vector<float> x(M * C), wt(C), ref(M * C), got(M * C);
    for (auto& v : x)
      v = nd(rng) * 2.f;
    for (auto& v : wt)
      v = 1.f + 0.3f * nd(rng);
    for (std::size_t r = 0; r < M; ++r) {
      double ss = 0;
      for (std::size_t c = 0; c < C; ++c)
        ss += double(x[r * C + c]) * x[r * C + c];
      const double inv = 1.0 / std::sqrt(ss / C + 1e-6);
      for (std::size_t c = 0; c < C; ++c)
        ref[r * C + c] = float(x[r * C + c] * inv * wt[c]);
    }
    NpuDeviceMatrix dx, dn;
    NpuDeviceAffine aw;
    double ms = 0;
    bool ok = dev.Upload(x.data(), M, C, &dx, &err) &&
              dev.MakeRmsWeight(wt.data(), &aw, &err, C) &&
              dev.RmsNorm(dx, aw, &dn, &ms, &err, C);
    double c_rms = 0;
    if (ok) {
      dev.Download(dn, got.data());
      c_rms = Cos(ref, got);
    }
    std::printf("[device] cross-slice RMSNorm width=%zu cos=%.6f ok=%d %s\n", C,
                c_rms, ok ? 1 : 0, ok ? "" : err.c_str());
    if (!ok || c_rms < 0.9995)
      ++failures;
  }
  // RoPE on the device vs a host rotation (HF two-halves), both head sizes.
  for (const std::size_t hd : {std::size_t(128), std::size_t(64)}) {
    if (!dev.HasRope(hd))
      continue;
    const std::size_t M = 300, C = 2048, pos0 = 7;
    const double theta = 1e6;
    std::vector<float> x(M * C), ref(M * C), got(M * C);
    for (auto& v : x)
      v = nd(rng) * 2.f;
    for (std::size_t r = 0; r < M; ++r)
      for (std::size_t h = 0; h < C / hd; ++h)
        for (std::size_t i = 0; i < hd / 2; ++i) {
          const double a =
              double(pos0 + r) * std::pow(theta, -2.0 * double(i) / double(hd));
          const float x1 = x[r * C + h * hd + i],
                      x2 = x[r * C + h * hd + hd / 2 + i];
          ref[r * C + h * hd + i] = float(x1 * std::cos(a) - x2 * std::sin(a));
          ref[r * C + h * hd + hd / 2 + i] =
              float(x2 * std::cos(a) + x1 * std::sin(a));
        }
    NpuDeviceMatrix dx, dr;
    double ms = 0;
    bool ok = dev.Upload(x.data(), M, C, &dx, &err) &&
              dev.Rope(dx, hd, pos0, theta, &dr, &ms, &err);
    double c = 0;
    if (ok) {
      dev.Download(dr, got.data());
      c = Cos(ref, got);
    }
    std::printf("[device] RoPE hd=%zu cos=%.6f ok=%d %s\n", hd, c, ok ? 1 : 0,
                ok ? "" : err.c_str());
    if (!ok || c < 0.9995)
      ++failures;
  }
  // Mean pooling on the device vs host.
  if (dev.HasMeanRows()) {
    for (const std::size_t n : {std::size_t(5), std::size_t(300),
                                std::size_t(1000), std::size_t(2000)}) {
      std::vector<float> x(n * 1024), ref(1024, 0.f), got(1024);
      for (auto& v : x)
        v = 0.5f + nd(rng);
      for (std::size_t r = 0; r < n; ++r)
        for (std::size_t c = 0; c < 1024; ++c)
          ref[c] += x[r * 1024 + c] / float(n);
      NpuDeviceMatrix dx, dm;
      double ms = 0;
      bool ok = dev.Upload(x.data(), n, 1024, &dx, &err) &&
                dev.MeanRows(&dx, n, &dm, &ms, &err);
      double c = 0;
      if (ok) {
        dev.DownloadRows(dm, 0, 1, got.data());
        c = Cos(ref, got);
      }
      std::printf("[device] mean pool n=%zu cos=%.6f %.2fms ok=%d %s\n", n, c,
                  ms, ok ? 1 : 0, ok ? "" : err.c_str());
      if (!ok || c < 0.9995)
        ++failures;
    }
  }
  std::puts(failures == 0 ? "DEVICE_GEMM_PASS" : "DEVICE_GEMM_FAIL");
  return failures == 0 ? 0 : 1;
}