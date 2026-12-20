// Single-token layer compare: fused vs fallback hidden after each layer.
// Uses Prefill(T)+DecodeStep path equivalence: run full prefill of T=8 rows
// (fallback, append_kv=true), then one DecodeStep (fused when enabled) and
// compare last_hidden cosine between NO_FUSED and fused environments.
// Env is read at Open() time in each process? No: InitDecodeLayers reads env
// at Open, so this binary takes mode from argv: fused|nofused (setenv before Open).
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/qwen3_decoder_npu.hpp"

using namespace mbufo::core::npu;

int main(int argc, char** argv) {
  const char* mode = argc > 1 ? argv[1] : "nofused";
  const bool fused = std::string(mode) == "fused";
  if (!fused) setenv("MBUFO_NPU_NO_FUSED", "1", 1);
  else unsetenv("MBUFO_NPU_NO_FUSED");
  const char* out_path = argc > 2 ? argv[2] : "/tmp/fused_layer_out.bin";

  NpuQuantGemmEngine engine;
  std::string err;
  if (!engine.Init("", &err)) { std::printf("engine init fail: %s\n", err.c_str()); return 1; }

  Qwen3NpuDecoderConfig cfg;
  cfg.layers_prefix = "model.language_model.layers";
  cfg.norm_key = "model.language_model.norm.weight";
  cfg.layers = 24; cfg.hidden = 2048; cfg.inter = 6144;
  cfg.n_heads = 8; cfg.n_kv_heads = 2; cfg.head_dim = 256;
  cfg.rms_eps = 1e-6F; cfg.rope_theta = 10000000.0F;
  cfg.qkv_bias = false; cfg.qk_norm = true; cfg.max_seq = 4096;
  cfg.layer_types = {
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention",
      "linear_attention", "linear_attention", "linear_attention", "full_attention"};
  cfg.gdn_num_k_heads = 16; cfg.gdn_num_v_heads = 16;
  cfg.gdn_key_dim = 128; cfg.gdn_val_dim = 128; cfg.gdn_conv_kernel = 4;
  cfg.rotary_factor = 0.25F; cfg.attn_output_gate = true;
  cfg.rms_zero_centered = true; cfg.cache_weights = true;

  Qwen3NpuDecoder dec;
  if (!dec.Open("/mnt/nvme-data/vision-models/qwen3.5-2b", &engine,
                NpuQuantMode::kQ8Bfp16, cfg, &err)) {
    std::printf("open fail (%s): %s\n", mode, err.c_str()); return 1;
  }
  std::printf("%s fused_layers=%zu/%zu\n", mode, dec.FusedLayerCount(), cfg.layers);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-0.5F, 0.5F);
  const std::size_t T = (argc > 3 ? (std::size_t)std::atoi(argv[3]) : 8); const std::size_t H = 2048;
  std::vector<float> rows(T * H);
  for (auto& v : rows) v = dist(rng);

  std::vector<float> last;
  if (!dec.Prefill(rows, T, &last, nullptr, &err)) {
    std::printf("prefill fail (%s): %s\n", mode, err.c_str()); return 1;
  }
  { // dump prefill last_hidden for isolation (decode errors compound)
    std::string pp = std::string(out_path) + ".prefill";
    FILE* pf = std::fopen(pp.c_str(), "wb");
    std::fwrite(last.data(), sizeof(float), last.size(), pf);
    std::fclose(pf);
    double ss = 0; for (float v : last) ss += (double)v * v;
    std::printf("%s prefill norm=%.4f first=%.6f %.6f %.6f\n", mode,
                std::sqrt(ss), last[0], last[1], last[2]);
  }
  // 4 decode steps (fused path only active here; prefill is fallback)
  std::vector<float> nxt;
  std::vector<float> cur = last;
  for (int s = 0; s < 4; ++s) {
    if (!dec.DecodeStep(cur, &nxt, nullptr, &err)) {
      std::printf("decode %d fail (%s): %s\n", s, mode, err.c_str()); return 1;
    }
    cur = nxt;
    { std::string sp = std::string(out_path) + ".step" + std::to_string(s);
      FILE* sf = std::fopen(sp.c_str(), "wb");
      std::fwrite(cur.data(), sizeof(float), cur.size(), sf); std::fclose(sf); }
  }
  FILE* f = std::fopen(out_path, "wb");
  std::fwrite(cur.data(), sizeof(float), cur.size(), f);
  std::fclose(f);
  double ss = 0; for (float v : cur) ss += (double)v * v;
  std::printf("%s done norm=%.4f first=%.6f %.6f %.6f\n", mode,
              std::sqrt(ss), cur[0], cur[1], cur[2]);
  return 0;
}
