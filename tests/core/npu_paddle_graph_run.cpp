// Runs an exported Paddle graph (graph.json + model.safetensors) on one raw fp32 NCHW input and compares every
// output with a reference written by Paddle: npu_paddle_graph_run <dir> <in.bin> <C> <H> <W> <ref.bin> [reps]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>

#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/npu_paddle_graph.hpp"

using namespace mbufo::core::npu::engine;

static std::vector<float> ReadBin(const char* p) {
  std::ifstream f(p, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<float> v(b.size() / sizeof(float));
  std::memcpy(v.data(), b.data(), v.size() * sizeof(float));
  return v;
}

int main(int argc, char** argv) {
  if (argc < 7) { std::printf("usage: %s dir in.bin C H W ref.bin [reps]\n", argv[0]); return 2; }
  std::string err;
  const auto graph = PaddleGraph::Load(argv[1], &err);
  if (!graph) { std::printf("load: %s\n", err.c_str()); return 2; }
  NpuOpLibrary lib;
  RegisterBuiltinOps(&lib);
  PaddleRunOptions opt;
  opt.profile = true;
  HrxNpuRuntime rt;
  if (std::getenv("NPU_ON") != nullptr) {  // NPU_ON=1 [NPU_CONV_PIXELS=n] [NPU_CONV_MACS=n] [NPU_MM_MACS=n]
    if (!rt.Init(&err)) { std::printf("NPU init: %s\n", err.c_str()); return 2; }
    opt.runtime = &rt;
    if (const char* v = std::getenv("NPU_CONV_PIXELS")) opt.npu_conv_max_pixels = std::strtoull(v, nullptr, 10);
    if (const char* v = std::getenv("NPU_CONV_MACS")) opt.npu_conv_min_macs = std::strtoull(v, nullptr, 10);
    if (const char* v = std::getenv("NPU_MM_MACS")) opt.npu_matmul_min_macs = std::strtoull(v, nullptr, 10);
    if (const char* v = std::getenv("NPU_ATTN_TOKENS")) opt.npu_attention_min_tokens = std::strtoull(v, nullptr, 10);
  }
  PaddleGraphRunner runner(graph, &lib, opt);
  PaddleTensor in;
  in.shape = {1, std::atoll(argv[3]), std::atoll(argv[4]), std::atoll(argv[5])};
  if (std::atoll(argv[3]) == 0) in.shape = {1, std::atoll(argv[4]), std::atoll(argv[5])};  // C = 0: a [1, N, K] token matrix
  if (std::getenv("BATCH_STDIN") != nullptr) {  // stdin lines "in.bin out.bin": run each input, write all fetch outputs concatenated
    char a[1024], b[1024];
    while (std::scanf("%1023s %1023s", a, b) == 2) {
      in.data = ReadBin(a);
      std::vector<PaddleTensor> o;
      if (!runner.Run(in, &o, &err)) { std::printf("run: %s\n", err.c_str()); return 2; }
      std::FILE* fo = std::fopen(b, "wb");
      for (const auto& t : o) std::fwrite(t.data.data(), sizeof(float), t.data.size(), fo);
      std::fclose(fo);
      std::printf("done %s\n", b);
      std::fflush(stdout);
    }
    return 0;
  }
  in.data = ReadBin(argv[2]);
  const auto ref = ReadBin(argv[6]);
  const int reps = argc > 7 ? std::atoi(argv[7]) : 1;
  std::vector<PaddleTensor> out;
  double best = 1e30;
  for (int r = 0; r < reps; ++r) {
    if (r == reps - 1) runner.ResetProfile();
    const auto t0 = std::chrono::steady_clock::now();
    if (!runner.Run(in, &out, &err)) { std::printf("run: %s\n", err.c_str()); return 2; }
    best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  }
  std::size_t total_out = 0;
  for (const auto& o : out) total_out += o.data.size();
  if (out.empty() || total_out != ref.size()) {
    std::printf("outputs hold %zu values, reference %zu\n", total_out, ref.size());
    return 1;
  }
  std::size_t off = 0;
  for (std::size_t oi = 0; oi < out.size(); ++oi) {
    double dot = 0, na = 0, nb = 0, maxd = 0;
    for (std::size_t i = 0; i < out[oi].data.size(); ++i) {
      const double a = out[oi].data[i], b = ref[off + i];
      dot += a * b; na += a * a; nb += b * b;
      maxd = std::max(maxd, std::fabs(a - b));
    }
    off += out[oi].data.size();
    std::printf("output %zu shape [", oi);
    for (const auto d : out[oi].shape) std::printf(" %lld", static_cast<long long>(d));
    std::printf(" ] cos %.7f max abs diff %.3e\n", dot / std::sqrt(na * nb + 1e-30), maxd);
  }
  std::printf("time %.1f ms\n", best);  for (const auto& [k, v] : runner.profile_ms()) std::printf("  %-16s %9.1f ms (last run)\n", k.c_str(), v);
  return 0;
}