#pragma once
// Language model of a vision-language model on the shared NPU decoder core (Qwen2 / Qwen3 blocks).
//
// InternVL2.5-1B and GOT-OCR2 carry a Qwen2 LM (qkv bias, no q/k norm, hidden 896 / 1024, head_dim 64), Qwen3-VL-2B a Qwen3 LM
// (q/k norm, M-RoPE, DeepStack). All of them run through Qwen3NpuDecoder (NPU GEMM + host attention + KV cache); this class
// adds what a VLM needs on top: the embedding table, the (tied or separate) LM head, greedy generation from already-embedded
// prompt rows (the vision features are spliced in by the caller), caller-built M-RoPE tables and DeepStack injection.

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"
#include "src/core/compute/npu/qwen3_decoder_npu.hpp"

namespace mbufo::core::npu::engine {

struct VlmLmConfig {
  Qwen3NpuDecoderConfig core;       ///< layers prefix, shapes, qkv_bias / qk_norm, rope theta
  std::string embed_name;           ///< token embedding table
  std::string head_name;            ///< separate LM head; empty = tied to the embedding
  std::size_t vocab = 0;
  NpuQuantMode mode = NpuQuantMode::kQ8Bfp16;
  std::vector<std::uint32_t> eos;
};

struct VlmLmStats {
  double prefill_ms = 0, decode_ms = 0, npu_ms = 0;
  std::size_t prompt_tokens = 0, new_tokens = 0;
};

class VlmLanguageModel {
 public:
  /// `engine` must outlive the model. Reads the embedding (and head) table once; layer weights are packed lazily.
  [[nodiscard]] bool Open(const std::string& model_dir, NpuQuantGemmEngine* engine, VlmLmConfig cfg, std::string* error) {
    cfg_ = std::move(cfg);
    cfg_.core.cache_weights = true;
    if (!dec_.Open(model_dir, engine, cfg_.mode, cfg_.core, error)) return false;
    NpuShardReader reader;
    if (!NpuShardReader::OpenDir(model_dir, &reader, error)) return false;
    const std::size_t H = cfg_.core.hidden;
    if (!reader.ReadF32(cfg_.embed_name, cfg_.vocab * H, &embed_, error)) return false;
    if (!cfg_.head_name.empty() && !reader.ReadF32(cfg_.head_name, cfg_.vocab * H, &head_, error)) return false;
    return true;
  }

  /// M-RoPE: cos/sin tables [rows, head_dim/2] indexed by cache position (prompt + new tokens).
  void SetRope(std::vector<float> cs, std::vector<float> sn, std::size_t rows) { dec_.SetExternalRope(std::move(cs), std::move(sn), rows); }
  /// DeepStack: [T, hidden] rows added after layer `layer` during the next Generate().
  void SetDeepstack(std::size_t layer, std::vector<float> rows) { dec_.SetLayerInject(layer, std::move(rows)); }

  /// Embedding rows of token ids (for the text part of a prompt).
  [[nodiscard]] std::vector<float> Embed(std::span<const std::uint32_t> ids) const {
    const std::size_t H = cfg_.core.hidden;
    std::vector<float> rows(ids.size() * H);
    for (std::size_t i = 0; i < ids.size(); ++i) std::copy_n(embed_.data() + static_cast<std::size_t>(ids[i]) * H, H, rows.data() + i * H);
    return rows;
  }

  /// Greedy generation from T embedded prompt rows. The model must be freshly opened (one prompt per instance).
  [[nodiscard]] bool Generate(std::span<const float> prompt_rows, std::size_t T, std::size_t max_new, std::vector<std::uint32_t>* out,
                              VlmLmStats* stats, std::string* error) {
    using Clock = std::chrono::steady_clock;
    const std::size_t H = cfg_.core.hidden;
    double npu_ms = 0;
    std::vector<float> hidden;
    const auto t0 = Clock::now();
    if (!dec_.Prefill(prompt_rows, T, &hidden, &npu_ms, error)) return false;
    dec_.ClearLayerInjects();
    const auto t1 = Clock::now();
    out->clear();
    std::uint32_t tok = Top1(hidden);
    for (std::size_t i = 0; i < max_new; ++i) {
      out->push_back(tok);
      if (std::find(cfg_.eos.begin(), cfg_.eos.end(), tok) != cfg_.eos.end() || i + 1 == max_new) break;
      if (!dec_.DecodeStep(std::span<const float>(embed_.data() + static_cast<std::size_t>(tok) * H, H), &hidden, &npu_ms, error)) return false;
      tok = Top1(hidden);
    }
    if (stats != nullptr) {
      stats->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      stats->decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
      stats->npu_ms = npu_ms;
      stats->prompt_tokens = T;
      stats->new_tokens = out->size();
    }
    return true;
  }

 private:
  /// Final norm + LM head greedy top-1. Uses the decoder's NPU GEMV head
  /// (LogitsTop1: Q4NX host pack / Q8 gemv_kv) when available, else the
  /// host fp32 GEMV over the full vocabulary.
  [[nodiscard]] std::uint32_t Top1(const std::vector<float>& hidden) {
    const std::size_t H = cfg_.core.hidden, V = cfg_.vocab;
    const float* w = head_.empty() ? embed_.data() : head_.data();
    std::uint32_t top = 0;
    if (dec_.LogitsTop1(hidden, std::span<const float>(w, V * H), V, &top,
                         nullptr, nullptr)) {
      return top;
    }
    std::vector<float> normed, scores(V);
    dec_.NormLastHidden(hidden, &normed);
    const std::vector<float> zero(V, 0.0F);
    (void)NpuQuantGemmEngine::CpuGemmNK(normed.data(), 1, w, V, H, zero.data(), scores.data(), nullptr);
    return static_cast<std::uint32_t>(std::max_element(scores.begin(), scores.end()) - scores.begin());
  }

  VlmLmConfig cfg_;
  Qwen3NpuDecoder dec_;
  std::vector<float> embed_, head_;
};

}  // namespace mbufo::core::npu::engine
