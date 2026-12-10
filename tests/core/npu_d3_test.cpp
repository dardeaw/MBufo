// D3 on the NPU engine.  npu_d3_test <d3_dir> <ids.bin> <last.bin> <logits.bin> [q8|q4]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_d3.hpp"

using namespace mbufo::core::npu;

static std::vector<float> ReadF(const char* p) {
  std::vector<float> v; std::FILE* f = std::fopen(p, "rb"); if (!f) return v;
  float x; while (std::fread(&x, 4, 1, f) == 1) v.push_back(x); std::fclose(f); return v;
}

int main(int argc, char** argv) {
  if (argc < 5) { std::printf("usage: dir ids last logits [q8|q4]\n"); return 2; }
  const bool q4 = argc > 5 && std::string(argv[5]) == "q4";
  std::vector<std::uint32_t> ids;
  { std::FILE* f = std::fopen(argv[2], "rb"); std::int32_t x; while (std::fread(&x, 4, 1, f) == 1) ids.push_back(std::uint32_t(x)); std::fclose(f); }
  const auto last_ref = ReadF(argv[3]), lg_ref = ReadF(argv[4]);
  std::string err;
  NpuQuantGemmEngine eng;
  if (!eng.Init("", &err)) { std::printf("engine: %s\n", err.c_str()); return 1; }
  NpuD3 m;
  auto t0 = std::chrono::steady_clock::now();
  if (!m.Open(argv[1], &eng, q4 ? NpuQuantMode::kQ4Q4nx : NpuQuantMode::kQ8Bfp16, &err)) { std::printf("open: %s\n", err.c_str()); return 1; }
  std::printf("load %.1f s (%s) tokens %zu\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), q4 ? "Q4" : "Q8", ids.size());
  std::vector<float> h, lg, pr;
  for (int rep = 0; rep < 3; ++rep) {
    if (!m.Forward(ids, &h)) { std::printf("fwd: %s\n", err.c_str()); return 1; }
    const auto& p = m.prof;
    std::printf("forward %.0f ms | lin %.0f scan %.0f attn %.0f other %.0f\n", p.total_ms, p.lin_ms, p.scan_ms, p.attn_ms, p.other_ms);
    std::printf("  linattn parts: conv+qkv-split %.1f beta/g %.1f scan %.1f gnorm %.1f\n", p.sub_conv_ms, p.sub_beta_ms, p.sub_scan_ms, p.sub_gn_ms);
  }
  const float* last = &h[(ids.size() - 1) * m.hidden_size()];
  m.Readout(last, &lg, &pr);
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < lg_ref.size(); ++i) { ab += double(lg[i]) * lg_ref[i]; aa += double(lg[i]) * lg[i]; bb += double(lg_ref[i]) * lg_ref[i]; }
  double hab = 0, haa = 0, hbb = 0;
  for (std::size_t i = 0; i < last_ref.size(); ++i) { hab += double(last[i]) * last_ref[i]; haa += double(last[i]) * last[i]; hbb += double(last_ref[i]) * last_ref[i]; }
  std::size_t am = 0, ar = 0;
  for (std::size_t i = 1; i < lg.size(); ++i) { if (lg[i] > lg[am]) am = i; if (lg_ref[i] > lg_ref[ar]) ar = i; }
  std::printf("hidden cos %.6f | logits cos %.6f | argmax %zu (ref %zu) | p[0..2] %.4f %.4f %.5f\n", hab / std::sqrt(haa * hbb), ab / std::sqrt(aa * bb), am, ar, pr[0], pr[1], pr[2]);
  return 0;
}