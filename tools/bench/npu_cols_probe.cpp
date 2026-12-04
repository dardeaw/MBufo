// Probe: does a 1/2/4/8-column element-wise xclbin alternate with the 4-column
// GEMM without a hardware-context switch?  npu_cols_probe <dir with
// silu_c{1,2,4,8}_bf16_262144.*>
#include <chrono>
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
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
  auto a = s->AllocBo(64 * 1024 * 2, &err);
  auto b = s->AllocBo(kQ8Block1024Bytes, &err);
  auto c = s->AllocBo(64 * 1024 * 2, &err);
  auto x = s->AllocBo(262144 * 2, &err);
  auto y = s->AllocBo(262144 * 2, &err);
  if (!a || !b || !c || !x || !y) {
    std::fprintf(stderr, "alloc: %s\n", err.c_str());
    return 1;
  }
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  const Step gemm{"q8_1024x1024", {a.get(), b.get(), c.get()}};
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
    std::printf("%-34s %.3f ms per cycle\n", label, Ms(t0) / iters);
  };
  bench("gemm only", {gemm}, 100);
  for (int cols : {1, 2, 4, 8}) {
    const std::string name = "silu_c" + std::to_string(cols);
    const std::string base =
        vdir + "/silu_c" + std::to_string(cols) + "_bf16_262144";
    if (!s->LoadIronKernel(name, base + ".xclbin", base + ".insts.bin", &err)) {
      std::fprintf(stderr, "load %s: %s\n", name.c_str(), err.c_str());
      continue;
    }
    const Step si{name, {x.get(), y.get()}};
    bench((name + " only").c_str(), {si}, 100);
    bench(("gemm <-> " + name).c_str(), {gemm, si}, 100);
  }
  return 0;
}