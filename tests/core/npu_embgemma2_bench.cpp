// EmbeddingGemma 2 on the NPU engine: accuracy vs the HIP engine and latency vs token count.
//   npu_embgemma2_bench <gguf> [q8|q4]      (MBUFO_NPU_CPU_BASELINE=1 -> CPU baseline)
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_embgemma2_runtime.hpp"
#include "src/core/compute/npu/npu_graph_models.hpp"
#include "src/core/compute/npu/npu_scheduler.hpp"
#include "src/models/embeddinggemma2/engine.hpp"

using namespace mbufo::core::npu;

static float Cos(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { ab += double(a[i]) * b[i]; aa += double(a[i]) * a[i]; bb += double(b[i]) * b[i]; }
  return float(ab / std::sqrt(aa * bb));
}

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  const bool q4 = argc > 2 && std::string(argv[2]) == "q4";
  const bool cpu = std::getenv("MBUFO_NPU_CPU_BASELINE") != nullptr;
  std::string err;
  auto model = mbufo::models::embeddinggemma2::EngineModel::Create(argv[1], &err);
  if (!model) { std::printf("load: %s\n", err.c_str()); return 1; }
  const std::string mode = argc > 2 ? argv[2] : "q8";
  const bool graph = mode == "graph" || mode == "graphcpu";
  if (mode == "engine") {
    mbufo::npu::NpuLaneConfig lc; lc.embedding = true;
    NpuScheduler sched(lc);
    if (!model->LoadNpuWeights(&err)) {
      std::printf("load npu: %s\n", err.c_str());
      return 1;
    }
    model->SetNpuLaneConfig(lc); model->SetNpuScheduler(&sched);
    const std::string b = "Paris is the capital and most populous city of France, situated on the Seine river. ";
    for (int reps : {1, 2, 4, 8, 16, 32}) {
      std::string t; for (int i = 0; i < reps; ++i) t += b;
      auto ids = model->Encode(t); if (ids.size() > 512) ids.resize(512);
      double best = 1e9; std::vector<float> v;
      for (int r = 0; r < 4; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        auto res = model->Embed(ids, &err);
        if (!res) { std::printf("embed: %s\n", err.c_str()); return 1; }
        best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        v = res->values;
      }
      std::printf("ENGINE tokens %4zu  best %.1f ms (wall incl. scheduler)  dim %zu\n", ids.size(), best, v.size());
    }
    return 0;
  }
  NpuEmbGemma2Runtime rt;
  NpuGraphEmbGemma2 gr;
  if (graph) {
    if (!gr.Init(model->GetReader(), model->GetConfig(),
                 mode == "graph" ? graph::LinearBackend::kNpuQ8 : graph::LinearBackend::kHostF32, &err)) { std::printf("ginit: %s\n", err.c_str()); return 1; }
  } else if (!rt.InitQuant(model->GetReader(), model->GetConfig(), q4 ? NpuQuantMode::kQ4Q4nx : NpuQuantMode::kQ8Bfp16,
                    "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) { std::printf("init: %s\n", err.c_str()); return 1; }
  const std::string base = "Paris is the capital and most populous city of France, situated on the Seine river. ";
  for (int reps : {1, 2, 4, 8, 16, 32}) {
    std::string text;
    for (int i = 0; i < reps; ++i) text += base;
    auto ids = model->Encode(text);
    if (ids.size() > 512) ids.resize(512);
    std::vector<float> e;
    double ms = 0, best = 1e9;
    for (int r = 0; r < 4; ++r) {
      if (!(graph ? gr.Forward(ids, &e, &ms, &err) : rt.Forward(ids, &e, &ms, &err))) { std::printf("fwd: %s\n", err.c_str()); return 1; }
      best = std::min(best, ms);
    }
    float cos = -1;
    if (!cpu) {
      auto ref = model->Embed(ids, &err);
      if (ref) cos = Cos(e, ref->values);
    }
    std::printf("%s%s tokens %4zu  best %.1f ms  cos_vs_hip %.5f\n", cpu ? "CPU " : "NPU ", mode.c_str(), ids.size(), best, cos);
    std::fflush(stdout);
  }
  return 0;
}