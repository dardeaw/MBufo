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
#include <functional>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"
#include "src/core/compute/npu/qwen3_decoder_npu.hpp"
#include "src/core/sampling.hpp"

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

/// Per-token sink for streaming generation (id level, tokenizer-free).
/// DecodeFromHidden invokes it for every generated token; returning
/// false stops generation gracefully with the partial result kept.
class INpuTokenSink {
 public:
  virtual ~INpuTokenSink() = default;
  virtual bool OnToken(std::uint32_t token_id) = 0;
};

struct VlmGenerateOptions {
  /// Optional request-owned sampler (temperature / top_k / top_p / min_p /
  /// penalties / JsonConstraint / ReasoningBudget). When null or unmodified
  /// greedy, uses the fast LogitsTop1 Argmax() path.
  mbufo::sampling::SamplerState* sampler = nullptr;
  /// Optional streaming sink; invoked once per generated token.
  INpuTokenSink* token_sink = nullptr;
  /// Polled once per token; true stops and keeps the partial result.
  std::function<bool()> is_cancelled{};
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

  /// Greedy generation from T embedded prompt rows. Backwards-compatible wrapper
  /// around GenerateWithOptions.
  [[nodiscard]] bool Generate(std::span<const float> prompt_rows, std::size_t T,
                              std::size_t max_new,
                              std::vector<std::uint32_t>* out,
                              VlmLmStats* stats, std::string* error) {
    return GenerateWithOptions(prompt_rows, T, max_new, {}, out, stats, error);
  }

  /// Generation with optional shared SamplerState (sampling, penalties,
  /// JSON schema constraints, reasoning budgets). Greedy requests stay on the
  /// fast Argmax() path.
  [[nodiscard]] bool GenerateWithOptions(std::span<const float> prompt_rows,
                                         std::size_t T, std::size_t max_new,
                                         const VlmGenerateOptions& opt,
                                         std::vector<std::uint32_t>* out,
                                         VlmLmStats* stats,
                                         std::string* error) {
    using Clock = std::chrono::steady_clock;
    double npu_ms = 0;
    std::vector<float> hidden;
    const auto t0 = Clock::now();
    if (!dec_.Prefill(prompt_rows, T, &hidden, &npu_ms, error)) return false;
    dec_.ClearLayerInjects();
    const auto t1 = Clock::now();
    if (!DecodeFromHidden(hidden, max_new, opt, out, &npu_ms, error)) {
      return false;
    }
    if (stats != nullptr) {
      stats->prefill_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      stats->decode_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
      stats->npu_ms = npu_ms;
      stats->prompt_tokens = T;
      stats->new_tokens = out->size();
    }
    return true;
  }

  /// Prefills a prefix `[0, T)` and returns the final-layer hidden row.
  [[nodiscard]] bool PrefillPrefix(std::span<const float> rows, std::size_t T,
                                   std::vector<float>* last_hidden,
                                   double* npu_ms, std::string* error) {
    const bool ok = dec_.Prefill(rows, T, last_hidden, npu_ms, error);
    dec_.ClearLayerInjects();
    return ok;
  }

  /// Appends `[pos, pos + T_new)` on top of an already-prefilled / restored
  /// prefix and returns the final-layer hidden row.
  [[nodiscard]] bool PrefillAppend(std::span<const float> rows,
                                   std::size_t T_new,
                                   std::vector<float>* last_hidden,
                                   double* npu_ms, std::string* error) {
    const bool ok = dec_.PrefillAppend(rows, T_new, last_hidden, npu_ms, error);
    dec_.ClearLayerInjects();
    return ok;
  }

  /// Continues autoregressive decoding from a prefill boundary `last_hidden`.
  [[nodiscard]] bool DecodeFromHidden(std::span<const float> last_hidden,
                                      std::size_t max_new,
                                      const VlmGenerateOptions& opt,
                                      std::vector<std::uint32_t>* out,
                                      double* npu_ms, std::string* error) {
    const std::size_t H = cfg_.core.hidden;
    std::vector<float> hidden(last_hidden.begin(),
                              last_hidden.begin() + std::min(H, last_hidden.size()));
    out->clear();
    if (max_new == 0) return true;
    std::uint32_t tok = 0;
    if (!SelectToken(hidden, opt.sampler, &tok, npu_ms, error)) return false;
    for (std::size_t i = 0; i < max_new; ++i) {
      out->push_back(tok);
      if (opt.sampler != nullptr) opt.sampler->Accept(tok);
      if (opt.token_sink != nullptr && !opt.token_sink->OnToken(tok))
        break;
      if (opt.is_cancelled && opt.is_cancelled())
        break;
      if (std::find(cfg_.eos.begin(), cfg_.eos.end(), tok) != cfg_.eos.end() ||
          i + 1 == max_new) {
        break;
      }
      if (!dec_.DecodeStep(
              std::span<const float>(
                  embed_.data() + static_cast<std::size_t>(tok) * H, H),
              &hidden, npu_ms, error)) {
        return false;
      }
      if (!SelectToken(hidden, opt.sampler, &tok, npu_ms, error)) return false;
    }
    return true;
  }

  [[nodiscard]] std::shared_ptr<Qwen3NpuSnapshot> CaptureSnapshot(
      const std::string& compat_id,
      SnapshotKvFormat kv_format = SnapshotKvFormat::kQ8Blocked,
      std::span<const float> last_hidden = {}) const {
    return dec_.CaptureSnapshot(compat_id, kv_format, last_hidden);
  }

  [[nodiscard]] bool RestoreSnapshot(const Qwen3NpuSnapshot& snap,
                                     std::string* error) {
    return dec_.RestoreSnapshot(snap, error);
  }

  void SetRuntimeKvFormat(SnapshotKvFormat fmt) { dec_.SetRuntimeKvFormat(fmt); }
  [[nodiscard]] SnapshotKvFormat runtime_kv_format() const noexcept {
    return dec_.runtime_kv_format();
  }
  [[nodiscard]] std::size_t vocab() const noexcept { return cfg_.vocab; }
  [[nodiscard]] const Qwen3NpuDecoderConfig& decoder_config() const noexcept {
    return dec_.config();
  }
  [[nodiscard]] NpuQuantMode quant_mode() const noexcept { return cfg_.mode; }
  [[nodiscard]] static mbufo::core::engine::ContinuationDeclaration
  Continuation() {
    return Qwen3NpuDecoder::Continuation();
  }

 private:
  [[nodiscard]] bool SelectToken(const std::vector<float>& hidden,
                                 mbufo::sampling::SamplerState* sampler,
                                 std::uint32_t* tok, double* npu_ms,
                                 std::string* error) {
    if (sampler != nullptr) {
      if (auto forced = sampler->ForcedToken()) {
        *tok = *forced;
        return true;
      }
      const bool unmodified_greedy =
          sampler->config().can_use_unmodified_argmax();
      if (unmodified_greedy) {
        const std::uint32_t cand = Top1(hidden);
        if (sampler->CanSelectArgmax(cand, false)) {
          *tok = cand;
          return true;
        }
      }
      const std::size_t H = cfg_.core.hidden, V = cfg_.vocab;
      const float* w = head_.empty() ? embed_.data() : head_.data();
      std::vector<float> logits;
      if (!dec_.ComputeLogits(hidden, std::span<const float>(w, V * H), V,
                              &logits, npu_ms, error)) {
        return false;
      }
      *tok = sampler->Sample(logits);
      return true;
    }
    *tok = Top1(hidden);
    return true;
  }

  /// Final norm + LM head greedy top-1. Uses the decoder's tiered LM-head cache
  /// (HostLmHeadQ4 / RowQ8Head / NpuLmHeadOp / FP32 fallback).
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
