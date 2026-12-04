// Probe: GEMM + element-wise overlay (one image). npu_overlay2_probe <dir with ovl.xclbin, ovl_<variant>.insts.bin>
// 1. GEMM through the overlay image vs the stock q8_1024x1024 kernel on the same A and B (cos).
// 2. Element-wise ops through the overlay vs numpy.
// 3. Timing: gemm,silu,mul,gemm,add cycle on one image vs the same sequence on separate xclbins.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static constexpr std::size_t kN = 262144;
static std::uint16_t ToBf(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}
static float FromBf(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

int main(int argc, char** argv) {
  const std::string vdir = argc > 1 ? argv[1] : ".";
  const std::size_t rows = argc > 2 ? std::stoul(argv[2]) : 64;
  const std::string stock = rows == 64 ? "q8_1024x1024"
                                       : "q8_1024x1024_m" + std::to_string(rows);
  NpuQuantGemmEngine eng;
  std::string err;
  const std::string dir = "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
  if (!eng.Init(dir, &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  HrxSession* s = eng.session();
  const std::size_t bbytes = kQ8Block1024Bytes;
  auto ga = s->AllocBo(rows * 1024 * 2, &err);
  auto gb = s->AllocBo(bbytes, &err);
  auto gc1 = s->AllocBo(rows * 1024 * 2, &err);
  auto gc2 = s->AllocBo(rows * 1024 * 2, &err);
  auto a = s->AllocBo(kN * 2, &err);
  auto b = s->AllocBo(kN * 2, &err);
  auto c = s->AllocBo(kN * 2, &err);
  if (!ga || !gb || !gc1 || !gc2 || !a || !b || !c) {
    std::fprintf(stderr, "alloc: %s\n", err.c_str());
    return 1;
  }
  std::mt19937 rng(11);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::uniform_int_distribution<int> mant(-100, 100);
  auto* pga = ga->map<std::uint16_t*>();
  for (std::size_t i = 0; i < rows * 1024; ++i) pga[i] = ToBf(nd(rng));
  auto* pgb = gb->map<std::uint8_t*>();
  for (std::size_t i = 0; i < bbytes; ++i)
    pgb[i] = (i % 9 == 0) ? 118 : static_cast<std::uint8_t>(mant(rng));
  ga->flush();
  gb->flush();
  std::normal_distribution<float> nd2(0.0f, 1.2f);
  std::vector<float> fa(kN), fb(kN);
  auto* pa = a->map<std::uint16_t*>();
  auto* pb = b->map<std::uint16_t*>();
  for (std::size_t i = 0; i < kN; ++i) {
    pa[i] = ToBf(nd2(rng));
    pb[i] = ToBf(nd2(rng));
    fa[i] = FromBf(pa[i]);
    fb[i] = FromBf(pb[i]);
  }
  a->flush();
  b->flush();

  const std::string xcl = vdir + "/ovl.xclbin";
  const char* ops[6] = {"gemm", "add", "mul", "silu", "rms", "swiglu"};
  for (const char* op : ops)
    if (!s->LoadIronKernel(std::string("ovl_") + op, xcl,
                           vdir + "/ovl_" + op + ".insts.bin", &err)) {
      std::fprintf(stderr, "load %s: %s\n", op, err.c_str());
      return 1;
    }
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  const Step ovg{"ovl_gemm", {ga.get(), gb.get(), gc1.get()}};
  const Step stg{stock, {ga.get(), gb.get(), gc2.get()}};
  int bad = 0;
  if (!s->RunKernelChain({ovg}, &err) || !s->RunKernelChain({stg}, &err)) {
    std::fprintf(stderr, "gemm run: %s\n", err.c_str());
    return 1;
  }
  gc1->invalidate();
  gc2->invalidate();
  {
    const auto* p1 = gc1->map<const std::uint16_t*>();
    const auto* p2 = gc2->map<const std::uint16_t*>();
    double dot = 0, n1 = 0, n2 = 0;
    for (std::size_t i = 0; i < rows * 1024; ++i) {
      const double x = FromBf(p1[i]), y = FromBf(p2[i]);
      dot += x * y;
      n1 += x * x;
      n2 += y * y;
    }
    const double cos = dot / std::sqrt(n1 * n2);
    std::printf("gemm overlay vs stock %s: cos=%.6f (norms %.3g %.3g)\n",
                stock.c_str(), cos, std::sqrt(n1), std::sqrt(n2));
    if (!(cos > 0.9999)) ++bad;
  }
  auto step = [&](const char* op) {
    return Step{std::string("ovl_") + op, {a.get(), b.get(), c.get()}};
  };
  auto* pc = c->map<const std::uint16_t*>();
  for (int k = 1; k < 6; ++k) {
    std::memset(c->map<void*>(), 0, kN * 2);
    c->flush();
    if (!s->RunKernelChain({step(ops[k])}, &err)) {
      std::fprintf(stderr, "run %s: %s\n", ops[k], err.c_str());
      return 1;
    }
    c->invalidate();
    double dot = 0, nr = 0, ng = 0;
    for (std::size_t i = 0; i < kN; ++i) {
      const float x = fa[i], y = fb[i];
      float r;
      if (k == 1) r = x + y;
      else if (k == 2) r = x * y;
      else if (k == 3) r = x / (1.0f + std::exp(-x));
      else if (k == 5) r = x / (1.0f + std::exp(-x)) * y;
      else {
        const std::size_t row = i / 1024 * 1024;
        static std::size_t cached_row = ~std::size_t(0);
        static float inv = 0;
        if (cached_row != row) {
          double ss = 0;
          for (int j = 0; j < 1024; ++j) ss += double(fa[row + j]) * fa[row + j];
          inv = 1.0f / std::sqrt(float(ss / 1024) + 1e-6f);
          cached_row = row;
        }
        r = x * inv * fb[i % 1024];  // weighted: b carries the weight row
      }
      const float g = FromBf(pc[i]);
      dot += double(r) * g;
      nr += double(r) * r;
      ng += double(g) * g;
    }
    const double cos = dot / std::sqrt(nr * ng);
    std::printf("overlay %-7s cos=%.5f\n", ops[k], cos);
    if (!(cos > 0.999)) ++bad;
  }
  auto bench = [&](const char* label, const std::vector<Step>& cycle,
                   int iters) {
    for (int i = 0; i < 3; ++i)
      for (const auto& st : cycle)
        if (!s->RunKernelChain({st}, &err)) {
          std::fprintf(stderr, "%s: %s\n", label, err.c_str());
          return;
        }
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
      for (const auto& st : cycle)
        if (!s->RunKernelChain({st}, &err)) {
          std::fprintf(stderr, "%s: %s\n", label, err.c_str());
          return;
        }
    std::printf("%-52s %.3f ms per cycle\n", label, Ms(t0) / iters);
  };
  bench("overlay gemm only", {ovg}, 100);
  bench("stock gemm only", {stg}, 100);
  bench("overlay gemm,silu,mul,gemm,add (1 image)",
        {ovg, step("silu"), step("mul"), ovg, step("add")}, 100);

  // Chain length sweep: is the ~0.1 ms per dispatch host-side (one chain per dispatch) or hardware-side?
  auto chain_bench = [&](const char* label, const Step& st, std::size_t n) {
    std::vector<Step> chain(n, st);
    for (int i = 0; i < 3; ++i)
      if (!s->RunKernelChain(chain, &err)) return;
    const int iters = 50;
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i)
      if (!s->RunKernelChain(chain, &err)) return;
    const double ms = Ms(t0) / iters;
    std::printf("%-26s chain of %3zu: %.3f ms per chain, %.1f us per dispatch\n",
                label, n, ms, ms * 1000.0 / n);
  };
  for (std::size_t n : {1, 2, 4, 8, 16, 32, 64}) chain_bench("overlay gemm", ovg, n);
  for (std::size_t n : {1, 4, 16, 64}) chain_bench("overlay silu", step("silu"), n);
  for (std::size_t n : {1, 4, 16, 64}) chain_bench("overlay add", step("add"), n);
  {
    std::vector<Step> mix;
    for (int i = 0; i < 16; ++i) {
      mix.push_back(ovg);
      mix.push_back(step("silu"));
      mix.push_back(step("mul"));
      mix.push_back(step("rms"));
    }
    for (int i = 0; i < 3; ++i) (void)s->RunKernelChain(mix, &err);
    const auto t0 = Clock::now();
    for (int i = 0; i < 50; ++i) (void)s->RunKernelChain(mix, &err);
    const double ms = Ms(t0) / 50;
    std::printf("overlay mixed chain of %zu: %.3f ms, %.1f us per dispatch\n", mix.size(), ms, ms * 1000.0 / mix.size());
  }
  const char* sep[3] = {"gelu_bf16_262144", "mul_bf16_262144",
                        "add_bf16_262144"};
  for (const char* n : sep)
    if (!s->LoadIronKernel(n, dir + "/" + n + ".xclbin",
                           dir + "/" + n + ".insts.bin", &err)) {
      std::fprintf(stderr, "load %s: %s\n", n, err.c_str());
      return 1;
    }
  bench("separate gemm,gelu,mul,gemm,add (4 images)",
        {stg, Step{sep[0], {a.get(), c.get()}},
         Step{sep[1], {a.get(), b.get(), c.get()}}, stg,
         Step{sep[2], {a.get(), b.get(), c.get()}}},
        100);
  return bad == 0 ? 0 : 2;
}
