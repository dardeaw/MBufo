// Probe: what does switching between the GEMM and the add kernel cost on the
// device, and does the number of loaded kernels (the driver's context cache)
// matter?
//   npu_switch_probe          all engine kernels loaded
//   npu_switch_probe lean     unload the Q4 and 256x256 kernels first
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_pooling.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// `npu_switch_probe --variants <dir>`: the GEMM cores used as an adder
// (e18_quant_gemm_variants_export.py). The sum instruction stream is run with
// the ordinary GEMM xclbin and with its own xclbin; both alternate with the
// GEMM.
static int VariantsProbe(const std::string& vdir) {
  NpuQuantGemmEngine eng;
  std::string err;
  const std::string dir = "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
  if (!eng.Init(dir, &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  HrxSession* s = eng.session();
  const std::string orig = dir + "/q8_1024x1024.xclbin";
  if (!s->LoadIronKernel("sum_orig", orig, vdir + "/q8_1024x1024_sum.insts.bin",
                         &err) ||
      !s->LoadIronKernel("sum_own", vdir + "/q8_1024x1024_sum.xclbin",
                         vdir + "/q8_1024x1024_sum.insts.bin", &err)) {
    std::fprintf(stderr, "load: %s\n", err.c_str());
    return 1;
  }
  // selector B: per column c, tile nt, kt: identity where kt % 4 == c, zero
  // elsewhere (packed like a weight tile)
  std::vector<float> eye(64 * 64, 0.f);
  for (int i = 0; i < 64; ++i)
    eye[i * 64 + i] = 1.f;
  std::vector<std::uint8_t> eye_tile(kQ8TileBytes),
      sel(4 * 4 * 16 * kQ8TileBytes, 0);
  PackTileQ8Bfp16KN(eye.data(), 64, eye_tile.data());
  for (int c = 0; c < 4; ++c)
    for (int nt = 0; nt < 4; ++nt)
      for (int kt = 0; kt < 16; ++kt)
        if (kt % 4 == c)
          std::memcpy(sel.data() + ((c * 4 + nt) * 16 + kt) * kQ8TileBytes,
                      eye_tile.data(), kQ8TileBytes);
  auto bsel = s->AllocBo(sel.size(), &err);
  std::memcpy(bsel->map<void*>(), sel.data(), sel.size());
  bsel->flush();
  auto a4 = s->AllocBo(64 * 4096 * 2, &err),
       c1 = s->AllocBo(64 * 1024 * 2, &err),
       ag = s->AllocBo(64 * 1024 * 2, &err),
       cg = s->AllocBo(64 * 1024 * 2, &err);
  std::vector<float> w(1024 * 1024, 0.01f);
  QuantWeightMatrix wm;
  if (!eng.PackMatrixKN(w.data(), 1024, 1024, NpuQuantMode::kQ8Bfp16, true, &wm,
                        &err))
    return 1;
  // slots 0..3 hold 1, 2, 3, 4 (+ the row index / 64): the sum must be 10 + 4 *
  // row / 64
  auto* d = a4->map<std::uint16_t*>();
  for (int r = 0; r < 64; ++r)
    for (int sl = 0; sl < 4; ++sl)
      for (int i = 0; i < 1024; ++i)
        d[r * 4096 + sl * 1024 + i] =
            FloatToBf16Rne(float(sl + 1) + float(r) / 64.f);
  a4->flush();
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  const Step g{"q8_1024x1024", {ag.get(), wm.blocks[0].bo.get(), cg.get()}};
  for (const char* name : {"sum_orig", "sum_own"}) {
    const Step sm{name, {a4.get(), bsel.get(), c1.get()}};
    (void)s->RunKernelChain({sm}, &err);
    c1->invalidate();
    const auto* o = c1->map<const std::uint16_t*>();
    double worst = 0;
    for (int r = 0; r < 64; ++r)
      for (int i = 0; i < 1024; i += 37)
        worst =
            std::max(worst, std::fabs(double(Bf16BitsToFloat(o[r * 1024 + i])) -
                                      (10.0 + 4.0 * r / 64.0)));
    std::printf("[variants] %-8s result max |error| = %.4f\n", name, worst);
    auto time = [&](const char* label, const std::vector<Step>& steps,
                    int reps) {
      std::vector<Step> all;
      for (int i = 0; i < reps; ++i)
        all.insert(all.end(), steps.begin(), steps.end());
      (void)s->RunKernelChain(all, &err);
      const auto t0 = Clock::now();
      (void)s->RunKernelChain(all, &err);
      std::printf("[variants] %-8s %-28s %7.3f ms per repetition\n", name,
                  label, Ms(t0) / reps);
    };
    time("sum alone", {sm}, 20);
    time("gemm + sum alternating", {g, sm}, 20);
  }
  return 0;
}

// `npu_switch_probe --alloc [mb_each]`: how many buffer objects of that size
// fit before the allocator refuses.
static int AllocProbe(std::size_t each_mb) {
  std::string err;
  auto s = HrxSession::Open(0, &err);
  if (!s) {
    std::fprintf(stderr, "open: %s\n", err.c_str());
    return 1;
  }
  std::vector<std::unique_ptr<hrx::ext::bo>> held;
  while (true) {
    auto b = s->AllocBo(each_mb * 1024 * 1024, &err);
    if (!b)
      break;
    held.push_back(std::move(b));
  }
  std::printf("[alloc] %zu buffers of %zu MB = %zu MB before: %s\n",
              held.size(), each_mb, held.size() * each_mb, err.c_str());
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "--alloc")
    return AllocProbe(argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 1);
  if (argc > 2 && std::string(argv[1]) == "--variants")
    return VariantsProbe(argv[2]);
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