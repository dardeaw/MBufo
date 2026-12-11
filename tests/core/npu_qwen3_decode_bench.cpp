// Qwen3-family decoder on the device-resident NPU engine (safetensors weights):
//   npu_qwen3_decode_bench <model_dir> <tensor_prefix> <hidden> <inter> <layers> [ctx] [steps]
// e.g. Qwen3-ASR thinker: <dir> thinker.model. 2048 6144 28
// Prefills a 32-token prompt, then greedy-decodes `steps` tokens, timing each step and
// checking it against a fresh prefill of the whole sequence (logits cosine, same token).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <map>
#include <vector>

#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/qwen3_embedding_engine.hpp"

namespace eng = mbufo::core::npu::engine;

int main(int argc, char** argv) {
  if (argc < 6) { std::printf("usage: dir prefix hidden inter layers [ctx] [steps]\n"); return 2; }
  const std::size_t ctx = argc > 6 ? std::strtoul(argv[6], nullptr, 10) : 512;
  const int steps = argc > 7 ? std::atoi(argv[7]) : 6;
  std::string err;
  eng::HrxNpuRuntime runtime;
  if (!runtime.Init(&err)) { std::cerr << "runtime: " << err << "\n"; return 2; }
  eng::NpuOpLibrary lib;
  eng::RegisterBuiltinOps(&lib);
  eng::Qwen3EmbeddingEngine::SafetensorsConfig cfg;
  cfg.dir = argv[1];
  cfg.prefix = argv[2];
  cfg.hidden = std::strtoul(argv[3], nullptr, 10);
  cfg.inter = std::strtoul(argv[4], nullptr, 10);
  cfg.layers = std::strtoul(argv[5], nullptr, 10);
  cfg.heads = 16; cfg.kv_heads = 8; cfg.head_dim = 128;
  cfg.rope_theta = 1e6; cfg.eps = 1e-6;
  cfg.decoder = true;
  auto t0 = std::chrono::steady_clock::now();
  eng::Qwen3EmbeddingEngine engine(&runtime, &lib, cfg, eng::PlacementPolicy::kNpuOnly);
  if (!engine.valid()) { std::cerr << "load: " << engine.load_error() << "\n"; return 2; }
  engine.EnableDecoder(ctx);
  mbufo::core::npu::NpuLoadArgs args;
  if (!engine.Load(args, &err)) { std::cerr << "engine load: " << (engine.valid() ? err : engine.load_error()) << "\n"; return 2; }
  std::printf("load %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::vector<std::uint32_t> ids;
  for (std::uint32_t i = 0; i < 32; ++i) ids.push_back(1000 + i * 131);
  auto argmax = [](const std::vector<float>& v) { return std::uint32_t(std::max_element(v.begin(), v.end()) - v.begin()); };
  std::vector<float> lg;
  t0 = std::chrono::steady_clock::now();
  if (!engine.Step(ids, 0, &lg, &err)) { std::cerr << "prefill: " << err << "\n"; return 2; }
  std::printf("prefill %zu tokens: %.0f ms\n", ids.size(),
              std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  double worst = 1; int bad = 0; double sum_ms = 0;
  for (int s = 0; s < steps; ++s) {
    const std::uint32_t next = argmax(lg);
    const std::uint32_t one[1] = {next};
    std::vector<float> dec; std::uint32_t tok = 0;
    runtime.quant()->session()->ResetChainStats();
    const auto before_ops = engine.placement().Entries();
    t0 = std::chrono::steady_clock::now();
    if (!engine.StepToken(one, ids.size(), &tok, &dec, &err)) { std::cerr << "decode: " << err << "\n"; return 2; }
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (std::getenv("MBUFO_NPU_DISPATCH_STATS") != nullptr && s == 1) {
      std::map<std::string, std::pair<double, std::uint64_t>> by_kind;
      const auto after_ops = engine.placement().Entries();
      for (std::size_t k = 0; k < after_ops.size() && k < before_ops.size(); ++k) {
        auto& e = by_kind[after_ops[k].kind];
        e.first += after_ops[k].ms - before_ops[k].ms;
        e.second += after_ops[k].calls - before_ops[k].calls;
      }
      for (const auto& [kind, v] : by_kind)
        std::printf("   op %-12s %8.2f ms %5llu calls\n", kind.c_str(), v.first, (unsigned long long)v.second);
      const auto& cs = runtime.quant()->session()->chain_stats();
      if (runtime.quant()->session()->macro_enabled())
        std::printf("   macro streams: %llu carrying %llu ops (cumulative)\n",
                    static_cast<unsigned long long>(runtime.quant()->session()->macro_streams()),
                    static_cast<unsigned long long>(runtime.quant()->session()->macro_ops()));
      std::printf("   %llu chains, %llu dispatches, %llu kernel switches, %.0f ms waiting\n",
                  (unsigned long long)cs.chains, (unsigned long long)cs.dispatches, (unsigned long long)cs.transitions, cs.wall_ms);
      for (const auto& [name, v] : cs.per_kernel)
        std::printf("     %-34s %5llu dispatches %5llu switches\n", name.c_str(), (unsigned long long)v.first, (unsigned long long)v.second);
    }
    ids.push_back(next);
    std::vector<float> full;
    if (!engine.Step(ids, 0, &full, &err)) { std::cerr << "ref prefill: " << err << "\n"; return 2; }
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < dec.size(); ++i) { ab += double(dec[i]) * full[i]; aa += double(dec[i]) * dec[i]; bb += double(full[i]) * full[i]; }
    const double cs = ab / std::sqrt(aa * bb);
    const bool same = argmax(dec) == argmax(full);
    std::printf("step %d pos %zu: decode %.1f ms, cos vs full prefill %.5f, token %s\n", s, ids.size() - 1, ms, cs, same ? "same" : "DIFFERENT");
    worst = std::min(worst, cs); bad += same ? 0 : 1; if (s > 0) sum_ms += ms;
    lg = full;
  }
  std::printf("avg decode (steps 1..): %.1f ms/token; worst cos %.5f; mismatches %d; all ops on NPU: %s\n",
              steps > 1 ? sum_ms / (steps - 1) : 0.0, worst, bad, engine.placement().AllOnNpu() ? "yes" : "no");
  return 0;
}