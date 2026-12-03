// Probe: what does switching between the GEMM and the add kernel cost on the
// device, and does the number of loaded kernels (the driver's context cache)
// matter?
//   npu_switch_probe          all engine kernels loaded
//   npu_switch_probe lean     unload the Q4 and 256x256 kernels first
#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

int main(int argc, char** argv) {
  NpuQuantGemmEngine eng;
  std::string err;
  const std::string dir = "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
  if (!eng.Init(dir, &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  HrxSession* s = eng.session();
  if (!s->HasIronKernel("add_bf16_262144") &&
      !s->LoadIronKernel("add_bf16_262144", dir + "/add_bf16_262144.xclbin",
                         dir + "/add_bf16_262144.insts.bin", &err)) {
    std::fprintf(stderr, "add: %s\n", err.c_str());
    return 1;
  }
  if (argc > 1 && std::string(argv[1]) == "lean") {
    for (const char* n : {"q4_256x256", "q4_1024x1024", "q8_256x256"})
      s->UnloadIronKernel(n);
    std::printf("[probe] lean: unloaded q4_256x256 q4_1024x1024 q8_256x256\n");
  }
  std::vector<float> w(1024 * 1024, 0.01f);
  QuantWeightMatrix wm;
  if (!eng.PackMatrixKN(w.data(), 1024, 1024, NpuQuantMode::kQ8Bfp16, true, &wm,
                        &err))
    return 1;
  auto a = s->AllocBo(64 * 1024 * 2, &err), c = s->AllocBo(64 * 1024 * 2, &err);
  auto x = s->AllocBo(262144 * 2, &err), y = s->AllocBo(262144 * 2, &err),
       z = s->AllocBo(262144 * 2, &err);
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  const Step g{"q8_1024x1024", {a.get(), wm.blocks[0].bo.get(), c.get()}};
  const Step d{"add_bf16_262144", {x.get(), y.get(), z.get()}};
  auto run = [&](const char* label, const std::vector<Step>& steps, int reps,
                 bool one_chain) {
    std::vector<Step> all;
    for (int i = 0; i < reps; ++i)
      all.insert(all.end(), steps.begin(), steps.end());
    (void)s->RunKernelChain(all, &err);  // warm
    const auto t0 = Clock::now();
    if (one_chain) {
      (void)s->RunKernelChain(all, &err);
    } else {
      for (int i = 0; i < reps; ++i)
        (void)s->RunKernelChain(steps, &err);
    }
    const double ms = Ms(t0);
    std::printf(
        "[probe] %-34s %2d x %zu steps: %7.2f ms total, %6.3f ms per "
        "repetition\n",
        label, reps, steps.size(), ms, ms / reps);
  };
  run("gemm only, one chain", {g}, 20, true);
  run("add only, one chain", {d}, 20, true);
  run("gemm+add alternating, one chain", {g, d}, 20, true);
  run("gemm+add, a chain per repetition", {g, d}, 20, false);
  run("gemm,gemm,gemm,add per repetition", {g, g, g, d}, 20, false);
  return 0;
}