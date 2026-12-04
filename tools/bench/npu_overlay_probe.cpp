// Probe: element-wise overlay xclbin (one hardware image, op chosen by the instruction stream).
//   npu_overlay_probe <dir with ovl_elt.xclbin and ovl_elt_<op>.insts.bin>
// Checks every op against a float reference and times a mixed op cycle against the same number of ops that live in
// separate xclbins (add, mul, gelu, layer_norm from the quant_gemm data dir).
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
  NpuQuantGemmEngine eng;
  std::string err;
  const std::string dir = "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
  if (!eng.Init(dir, &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  HrxSession* s = eng.session();
  auto a = s->AllocBo(kN * 2, &err);
  auto b = s->AllocBo(kN * 2, &err);
  auto c = s->AllocBo(kN * 2, &err);
  if (!a || !b || !c) {
    std::fprintf(stderr, "alloc: %s\n", err.c_str());
    return 1;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.2f);
  std::vector<float> fa(kN), fb(kN);
  auto* pa = a->map<std::uint16_t*>();
  auto* pb = b->map<std::uint16_t*>();
  for (std::size_t i = 0; i < kN; ++i) {
    pa[i] = ToBf(nd(rng));
    pb[i] = ToBf(nd(rng));
    fa[i] = FromBf(pa[i]);
    fb[i] = FromBf(pb[i]);
  }
  a->flush();
  b->flush();
  const char* ops[5] = {"add", "mul", "silu", "rms", "swiglu"};
  const std::string xcl = vdir + "/ovl_elt.xclbin";
  for (const char* op : ops) {
    const std::string name = std::string("ovl_") + op;
    if (!s->LoadIronKernel(name, xcl,
                           vdir + "/ovl_elt_" + op + ".insts.bin", &err)) {
      std::fprintf(stderr, "load %s: %s\n", op, err.c_str());
      return 1;
    }
  }
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  auto step = [&](const char* op) {
    return Step{std::string("ovl_") + op, {a.get(), b.get(), c.get()}};
  };
  auto* pc = c->map<const std::uint16_t*>();
  int bad = 0;
  for (int k = 0; k < 5; ++k) {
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
      float r = 0;
      if (k == 0) r = x + y;
      else if (k == 1) r = x * y;
      else if (k == 2) r = x / (1.0f + std::exp(-x));
      else if (k == 4) r = x / (1.0f + std::exp(-x)) * y;
      else {
        const std::size_t row = i / 1024 * 1024;
        static std::size_t cached_row = ~std::size_t(0);
        static float cached_inv = 0;
        if (cached_row != row) {
          double ss = 0;
          for (int j = 0; j < 1024; ++j) ss += double(fa[row + j]) * fa[row + j];
          cached_inv = 1.0f / std::sqrt(float(ss / 1024) + 1e-6f);
          cached_row = row;
        }
        r = x * cached_inv;
      }
      const float g = FromBf(pc[i]);
      dot += double(r) * g;
      nr += double(r) * r;
      ng += double(g) * g;
    }
    std::printf("  %s first: got %g %g %g %g | a %g %g b %g %g\n", ops[k], FromBf(pc[0]), FromBf(pc[1]), FromBf(pc[2]), FromBf(pc[3]), fa[0], fa[1], fb[0], fb[1]);
    const double cos = dot / std::sqrt(nr * ng);
    std::printf("overlay %-7s cos=%.5f\n", ops[k], cos);
    if (cos < 0.999) ++bad;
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
    std::printf("%-44s %.3f ms per cycle\n", label, Ms(t0) / iters);
  };
  bench("overlay add,mul,silu,rms (4 ops, 1 image)",
        {step("add"), step("mul"), step("silu"), step("rms")}, 100);
  bench("overlay add only", {step("add")}, 100);
  const char* sep[4] = {"add_bf16_262144", "mul_bf16_262144",
                        "gelu_bf16_262144", "layer_norm_bf16_262144"};
  std::vector<Step> sepc;
  for (int i = 0; i < 4; ++i) {
    if (!s->LoadIronKernel(sep[i], dir + "/" + sep[i] + ".xclbin",
                           dir + "/" + sep[i] + ".insts.bin", &err)) {
      std::fprintf(stderr, "load %s: %s\n", sep[i], err.c_str());
      return 1;
    }
    sepc.push_back(i < 2 ? Step{sep[i], {a.get(), b.get(), c.get()}}
                         : Step{sep[i], {a.get(), c.get()}});
  }
  bench("separate add,mul,gelu,layer_norm (4 images)", sepc, 100);
  return bad == 0 ? 0 : 2;
}
