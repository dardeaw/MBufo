// Driver for VlmLanguageModel (engine/npu_vlm_lm.hpp): prefill an embedded prompt (text embeddings with the vision features
// already spliced in) and greedy-decode on the NPU decoder core.
//
//   npu_vlm_run dir=<model dir> embeds=<f32 [T,H] file> T=<rows> new=<max new tokens> out=<tokens.txt>
//       prefix=<layers prefix> norm=<final norm> embed=<embed table> [head=<lm head>] vocab= layers= hidden= inter= heads= kv= hd=
//       theta= eps= bias=0|1 qknorm=0|1 eos=<id,id> mode=bf16|q8|q4
//       [rope_cs= rope_sn= rope_rows=]  M-RoPE tables [rows, hd/2] built by the caller (rows cover prompt + new tokens)
//       [ds0= ds1= ds2= ...]            DeepStack [T,H] rows added after layer i
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/compute/npu/engine/npu_vlm_lm.hpp"

using namespace mbufo::core::npu;
using mbufo::core::npu::engine::VlmLanguageModel;
using mbufo::core::npu::engine::VlmLmConfig;
using mbufo::core::npu::engine::VlmLmStats;

static std::vector<float> ReadBin(const std::string& p) {
  std::ifstream f(p, std::ios::binary | std::ios::ate);
  std::vector<float> v(static_cast<std::size_t>(f.tellg()) / sizeof(float));
  f.seekg(0);
  f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(float)));
  return v;
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> kv;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    const auto eq = a.find('=');
    if (eq != std::string::npos) kv[a.substr(0, eq)] = a.substr(eq + 1);
  }
  auto S = [&](const char* k, const char* d = "") { auto it = kv.find(k); return it == kv.end() ? std::string(d) : it->second; };
  auto N = [&](const char* k, double d) { auto it = kv.find(k); return it == kv.end() ? d : std::atof(it->second.c_str()); };
  VlmLmConfig cfg;
  auto& c = cfg.core;
  c.layers_prefix = S("prefix");
  c.norm_key = S("norm");
  c.layers = static_cast<std::size_t>(N("layers", 28));
  c.hidden = static_cast<std::size_t>(N("hidden", 2048));
  c.inter = static_cast<std::size_t>(N("inter", 6144));
  c.n_heads = static_cast<std::size_t>(N("heads", 16));
  c.n_kv_heads = static_cast<std::size_t>(N("kv", 8));
  c.head_dim = static_cast<std::size_t>(N("hd", 128));
  c.rms_eps = static_cast<float>(N("eps", 1e-6));
  c.rope_theta = static_cast<float>(N("theta", 1e6));
  c.qkv_bias = N("bias", 0) != 0;
  c.qk_norm = N("qknorm", 1) != 0;
  const std::size_t T = static_cast<std::size_t>(N("T", 0)), max_new = static_cast<std::size_t>(N("new", 16));
  c.max_seq = T + max_new + 8;
  cfg.embed_name = S("embed");
  cfg.head_name = S("head");
  cfg.vocab = static_cast<std::size_t>(N("vocab", 151936));
  const std::string m = S("mode", "bf16");
  cfg.mode = m == "q8" ? NpuQuantMode::kQ8Bfp16 : m == "q4" ? NpuQuantMode::kQ4Q4nx : NpuQuantMode::kBf16;
  {
    std::stringstream ss(S("eos"));
    std::string t;
    while (std::getline(ss, t, ',')) if (!t.empty()) cfg.eos.push_back(static_cast<std::uint32_t>(std::atoi(t.c_str())));
  }
  std::string err;
  NpuQuantGemmEngine engine;
  if (!engine.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) { std::printf("engine: %s\n", err.c_str()); return 2; }
  VlmLanguageModel lm;
  if (!lm.Open(S("dir"), &engine, cfg, &err)) { std::printf("open: %s\n", err.c_str()); return 2; }
  if (kv.count("rope_cs")) lm.SetRope(ReadBin(S("rope_cs")), ReadBin(S("rope_sn")), static_cast<std::size_t>(N("rope_rows", 0)));
  for (int i = 0; i < 8; ++i) {
    const auto it = kv.find("ds" + std::to_string(i));
    if (it != kv.end()) lm.SetDeepstack(static_cast<std::size_t>(i), ReadBin(it->second));
  }
  const auto rows = ReadBin(S("embeds"));
  if (rows.size() < T * c.hidden) { std::printf("embeds hold %zu values, need %zu\n", rows.size(), T * c.hidden); return 2; }
  std::vector<std::uint32_t> out;
  VlmLmStats st;
  if (!lm.Generate(std::span<const float>(rows.data(), T * c.hidden), T, max_new, &out, &st, &err)) { std::printf("generate: %s\n", err.c_str()); return 2; }
  std::ofstream fo(S("out", "tokens.txt"));
  for (auto t : out) fo << t << "\n";
  std::printf("prefill T=%zu %.0f ms (npu %.0f), decode %zu tokens %.0f ms (%.1f ms/token)\n", st.prompt_tokens, st.prefill_ms, st.npu_ms,
              st.new_tokens, st.decode_ms, st.new_tokens > 1 ? st.decode_ms / static_cast<double>(st.new_tokens - 1) : 0.0);
  return 0;
}
