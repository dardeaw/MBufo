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
#include <optional>
#include <span>
#include <string>
#include <utility>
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

/// One reply being written. Its decoder state is inside the decoder while it
/// is the only one, and here while several advance together.
struct VlmGeneration {
  VlmGenerateOptions opt;
  std::size_t max_new = 0;
  std::vector<std::uint32_t> out;
  double npu_ms = 0;
  bool done = false;
  std::string error;  ///< why it ended early; empty if it did not

private:
  friend class VlmLanguageModel;
  Qwen3NpuDecoderState state;
  std::uint32_t tok = 0;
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
    VlmGeneration g;
    g.opt = opt;
    g.max_new = max_new;
    Start(last_hidden, &g);
    VlmGeneration* one[] = {&g};
    while (!g.done)
      Step(one);
    *out = std::move(g.out);
    if (npu_ms != nullptr)
      *npu_ms += g.npu_ms;
    if (error != nullptr)
      *error = g.error;
    return g.error.empty();
  }

  /// Must precede the prefill or restore of a new text: puts aside the reply
  /// that is using the decoder.
  [[nodiscard]] bool BeginText(std::string* error) {
    if (resident_ == nullptr)
      return true;
    VlmGeneration* g = std::exchange(resident_, nullptr);
    return dec_.Detach(&g->state, error);
  }

  /// First token of the text just prefilled. Until `g` is done it belongs in
  /// every Step(), and must stay where it is.
  void Start(std::span<const float> last_hidden, VlmGeneration* g) {
    const std::size_t H = cfg_.core.hidden;
    g->done = g->max_new == 0;
    if (g->done)
      return;
    resident_ = g;
    const std::vector<float> hidden(
        last_hidden.begin(),
        last_hidden.begin() + std::min(H, last_hidden.size()));
    VlmGeneration* one[] = {g};
    Select(one, hidden);
  }

  /// One token for every reply, up to Qwen3NpuDecoder::kBatchRows of them per
  /// pass over the weights.
  void Step(std::span<VlmGeneration* const> all) {
    const std::size_t H = cfg_.core.hidden;
    std::vector<VlmGeneration*> todo;
    for (VlmGeneration* g : all)
      if (!g->done)
        todo.push_back(g);
    for (std::size_t first = 0; first < todo.size();
         first += Qwen3NpuDecoder::kBatchRows) {
      const auto group = std::span(todo).subspan(
          first, std::min(Qwen3NpuDecoder::kBatchRows, todo.size() - first));
      std::vector<float> rows(group.size() * H);
      for (std::size_t i = 0; i < group.size(); ++i)
        std::copy_n(embed_.data() + static_cast<std::size_t>(group[i]->tok) * H,
                    H, rows.data() + i * H);
      double ms = 0;
      std::string error;
      bool ok = false;
      try {
        ok = Advance(group, todo.size() == 1, &rows, &ms, &error);
      } catch (const std::exception& e) {
        error = e.what();
      }
      if (!ok) {
        for (VlmGeneration* g : group)
          Finish(g, error.empty() ? "decode failed" : error);
        continue;
      }
      for (VlmGeneration* g : group)
        g->npu_ms += ms / static_cast<double>(group.size());
      Select(group, rows);
    }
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
   /// Next hidden row of every reply in `group`, in place.
   [[nodiscard]] bool Advance(std::span<VlmGeneration* const> group, bool alone,
                              std::vector<float>* rows, double* ms,
                              std::string* error) {
     if (alone) {
       VlmGeneration* g = group[0];
       if (resident_ != g) {
         if (!BeginText(error) || !dec_.Attach(std::move(g->state), error))
           return false;
         resident_ = g;
       }
       std::vector<float> next;
       if (!dec_.DecodeStep(*rows, &next, ms, error))
         return false;
       *rows = std::move(next);
       return true;
     }
     if (!BeginText(error))
       return false;
     std::vector<Qwen3NpuDecoderState*> states;
     for (VlmGeneration* g : group)
       states.push_back(&g->state);
     return dec_.DecodeStepBatch(states, rows, ms, error);
   }

   void Finish(VlmGeneration* g, std::string error) {
     g->done = true;
     g->error = std::move(error);
     g->state = Qwen3NpuDecoderState();
     if (resident_ == g)
       resident_ = nullptr;
   }

   /// Chooses the next token of each reply from its hidden row, hands it out
   /// and ends the replies that are complete. Greedy ones share the head's
   /// pass.
   void Select(std::span<VlmGeneration* const> group,
               const std::vector<float>& hidden) {
     const std::size_t H = cfg_.core.hidden, V = cfg_.vocab;
     const std::span<const float> table(
         head_.empty() ? embed_.data() : head_.data(), V * H);
     std::vector<std::optional<std::uint32_t>> forced(group.size());
     std::vector<std::size_t> greedy;
     std::vector<float> rows;
     for (std::size_t i = 0; i < group.size(); ++i) {
       auto* sampler = group[i]->opt.sampler;
       if (sampler != nullptr)
         forced[i] = sampler->ForcedToken();
       if (forced[i] || (sampler != nullptr &&
                         !sampler->config().can_use_unmodified_argmax()))
         continue;
       greedy.push_back(i);
       rows.insert(rows.end(),
                   hidden.begin() + static_cast<std::ptrdiff_t>(i * H),
                   hidden.begin() + static_cast<std::ptrdiff_t>((i + 1) * H));
     }
     std::vector<std::uint32_t> top(greedy.size());
     std::string error;
     const bool ranked =
         greedy.empty() || dec_.LogitsTop1Rows(rows, greedy.size(), table, V,
                                               top.data(), nullptr, &error);
     for (std::size_t i = 0, n = 0; i < group.size(); ++i) {
       VlmGeneration* g = group[i];
       const bool has_top = n < greedy.size() && greedy[n] == i;
       const std::uint32_t cand = has_top ? top[n++] : 0;
       if (has_top && !ranked) {
         Finish(g, error.empty() ? "output head failed" : error);
         continue;
       }
       try {
         if (forced[i]) {
           g->tok = *forced[i];
         } else if (has_top && (g->opt.sampler == nullptr ||
                                g->opt.sampler->CanSelectArgmax(cand, false))) {
           g->tok = cand;
         } else {
           std::vector<float> logits;
           std::string why;
           if (!dec_.ComputeLogits(std::span(hidden).subspan(i * H, H), table,
                                   V, &logits, &g->npu_ms, &why)) {
             Finish(g, why.empty() ? "output head failed" : why);
             continue;
           }
           g->tok = g->opt.sampler->Sample(logits);
         }
         if (!Emit(g))
           Finish(g, {});
       } catch (const std::exception& e) {
         Finish(g, e.what());
       }
     }
   }

   /// False when the reply is complete with this token.
   bool Emit(VlmGeneration* g) {
     g->out.push_back(g->tok);
     if (g->opt.sampler != nullptr)
       g->opt.sampler->Accept(g->tok);
     if (g->opt.token_sink != nullptr && !g->opt.token_sink->OnToken(g->tok))
       return false;
     if (g->opt.is_cancelled && g->opt.is_cancelled())
       return false;
     return std::find(cfg_.eos.begin(), cfg_.eos.end(), g->tok) ==
                cfg_.eos.end() &&
            g->out.size() < g->max_new;
   }

   VlmGeneration* resident_ = nullptr;  ///< the reply whose state is in dec_
   VlmLmConfig cfg_;
   Qwen3NpuDecoder dec_;
   std::vector<float> embed_, head_;
};

}  // namespace mbufo::core::npu::engine
