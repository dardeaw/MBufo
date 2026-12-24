#include "src/cli/serve/qwen_asr_npu_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#include "src/cli/serve/qwen_asr_pipeline.hpp"
#include "src/core/compute/npu/npu_host_lm_head.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/qwen3_decoder_npu.hpp"

namespace mbufo::server {
namespace {

using core::npu::NpuQuantMode;
using core::npu::Qwen3NpuDecoder;
using core::npu::Qwen3NpuDecoderConfig;

// Shared per-row Q8 head lives in core/compute/npu/npu_row_q8_head.hpp
// (HostLmHead in npu_host_lm_head.hpp); the FP32 argmax below remains as
// the A/B fallback. Greedy ASR keeps the verified per-row mode; see the
// group-wise wiring rule in docs/WINDOWS_NPU_PORT.md.

std::uint32_t ArgmaxEmbedFp32(const float* x, const float* embed,
                              std::size_t vocab, std::size_t hidden) {
  std::mutex mu;
  float best_val = -INFINITY;
  std::uint32_t best_idx = 0;
  core::npu::PoolFor(
      vocab,
      [&](std::size_t r0, std::size_t r1) {
        float lb = -INFINITY;
        std::uint32_t li = 0;
        for (std::size_t r = r0; r < r1; ++r) {
          const float* w = embed + r * hidden;
          float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
          for (std::size_t d = 0; d < hidden; d += 4) {
            s0 += x[d] * w[d];
            s1 += x[d + 1] * w[d + 1];
            s2 += x[d + 2] * w[d + 2];
            s3 += x[d + 3] * w[d + 3];
          }
          const float val = (s0 + s1) + (s2 + s3);
          if (val > lb) {
            lb = val;
            li = std::uint32_t(r);
          }
        }
        std::lock_guard<std::mutex> lk(mu);
        if (lb > best_val || (lb == best_val && li < best_idx)) {
          best_val = lb;
          best_idx = li;
        }
      },
      512);
  return best_idx;
}

// Thinker = host-chained Qwen3 decoder with a host LM head.
class QwenAsrNpu final : public QwenAsrPipeline {
public:
  bool Open(const std::string& root, std::string* error) {
    if (!OpenShared(root, error))
      return false;
    Qwen3NpuDecoderConfig dc;
    dc.layers_prefix = "thinker.model.layers";
    dc.norm_key = "thinker.model.norm.weight";
    dc.max_seq = kMaxCtx;
    dc.cache_weights = true;
    if (!thinker_.Open(root, engine_.get(), NpuQuantMode::kQ8Bfp16, dc, error))
      return false;
    {
      std::vector<float> table;
      if (!thinker_.ReadF32("thinker.model.embed_tokens.weight",
                            kVocab * kHidden, &table, error))
        return false;
      embed_.assign(kVocabPad * kHidden, 0.0F);
      std::copy(table.begin(), table.end(), embed_.begin());
    }
    // Head mode is decided once at load (envs are process-level). Default:
    // build the shared host Q8 head now (no first-request jitter) and drop
    // the FP32 table -- tied lookups dequantize single rows via EmbedRow.
    use_old_head_ = std::getenv("MBUFO_ASR_OLD_HEAD") != nullptr;
    use_fp32_head_ = std::getenv("MBUFO_ASR_FP32_HEAD") != nullptr;
    if (use_old_head_ || use_fp32_head_)
      return true;
    if (!embed_head_.Build(embed_.data(), kVocab, kHidden)) {
      if (error != nullptr)
        *error = "failed to build Q8 ASR embed head";
      return false;
    }
    std::vector<float>().swap(embed_);
    std::fprintf(stderr,
                 "[asr-head] vocab %zu x hidden %zu: fp32 %.1f MB released, "
                 "q8 resident %.1f MB (tied rows dequantized on lookup)\n",
                 kVocab, kHidden,
                 double(kVocabPad * kHidden * sizeof(float)) / 1048576.0,
                 double(embed_head_.BytesResident()) / 1048576.0);
    return true;
  }

protected:
  bool Begin(const Request& request, std::span<const float> wave,
             std::string* error) override {
    prof_ = {};
    std::memset(core::npu::qwen3_detail::g_prof2, 0,
                sizeof(core::npu::qwen3_detail::g_prof2));
    return QwenAsrPipeline::Begin(request, wave, error);
  }
  bool TokenRow(std::uint32_t id, float* row) override {
    if (id >= kVocab)
      return false;
    if (embed_.empty())
      embed_head_.EmbedRow(id, row);
    else
      std::memcpy(row, &embed_[std::size_t(id) * kHidden],
                  kHidden * sizeof(float));
    return true;
  }
  bool Prefill(std::span<const float> rows, std::size_t tokens,
               std::uint32_t* top, std::string* error) override {
    const auto start = std::chrono::steady_clock::now();
    if (!thinker_.Prefill(rows, tokens, &hidden_, nullptr, error))
      return false;
    prof_.prefill_ms += Ms(start);
    return Top(top, error);
  }
  bool Step(std::uint32_t id, std::size_t, std::uint32_t* top,
            std::string* error) override {
    row_.resize(kHidden);
    if (!TokenRow(id, row_.data())) {
      *error = "generated token outside the vocabulary";
      return false;
    }
    const auto start = std::chrono::steady_clock::now();
    if (!thinker_.DecodeStep(row_, &hidden_, nullptr, error))
      return false;
    prof_.step_ms += Ms(start);
    ++prof_.steps;
    return Top(top, error);
  }
  void Report(const Result& result) const override {
    if (std::getenv("MBUFO_ASR_PROF") == nullptr)
      return;
    namespace qd = core::npu::qwen3_detail;
    const auto& t = result.timings;
    std::fprintf(
        stderr,
        "[asr-prof] total %.0f ms | audio %.0f mel %.0f | encoder %.0f "
        "(frontend %.0f layers %.0f of which npu-gemm %.0f) | "
        "prefill %.0f (%zu prompt tokens) | decode %zu steps: step %.0f "
        "head %.0f other %.0f\n",
        t.total_ms, t.decode_audio_ms, t.feature_extraction_ms,
        t.audio_encoder_ms, encoder_stats_.frontend_ms,
        encoder_stats_.layers_ms, encoder_stats_.npu_ms, prof_.prefill_ms,
        result.prompt_tokens, prof_.steps, prof_.step_ms, prof_.head_ms,
        t.text_decoder_ms - prof_.prefill_ms - prof_.step_ms - prof_.head_ms);
    const char* names[11] = {"reads+resid",     "in-norm",     "qkv-gemm",
                             "qknorm+rope",     "attention",   "o-gemm+kvcopy",
                             "resid+post-norm", "gateup-gemm", "silu*up",
                             "down-gemm",       "kv-commit"};
    for (int row = 1; row >= 0; --row) {
      std::fprintf(stderr, "[asr-prof] thinker %s (%0.f calls):",
                   row == 1 ? "prefill" : "decode", qd::g_prof2[row][11]);
      for (int k = 0; k < 11; ++k)
        std::fprintf(stderr, " %s %.0f", names[k], qd::g_prof2[row][k]);
      std::fprintf(stderr, "\n");
    }
  }

private:
  static constexpr std::size_t kVocabPad = 152064;  // packer: N % 256 == 0

  bool Top(std::uint32_t* top, std::string* error) {
    thinker_.NormLastHidden(hidden_, &normed_);
    const auto start = std::chrono::steady_clock::now();
    if (use_old_head_) {
      if (!thinker_.HeadLogits(normed_, embed_, kVocabPad, &logits_, nullptr,
                               error))
        return false;
      *top = std::uint32_t(
          std::max_element(logits_.begin(), logits_.begin() + kVocab) -
          logits_.begin());
    } else if (use_fp32_head_) {
      *top = ArgmaxEmbedFp32(normed_.data(), embed_.data(), kVocab, kHidden);
    } else {
      *top = embed_head_.Argmax(normed_.data());
    }
    prof_.head_ms += Ms(start);
    return true;
  }

  struct Profile {
    double prefill_ms{0}, step_ms{0}, head_ms{0};
    std::size_t steps{0};
  };
  Qwen3NpuDecoder thinker_;
  // Tied embed/head table [kVocabPad, hidden]; empty in the default Q8 mode,
  // where rows are dequantized on lookup.
  std::vector<float> embed_;
  core::npu::HostLmHead embed_head_;  // per-row Q8 head+embed, built at load
  bool use_old_head_{false};
  bool use_fp32_head_{false};
  std::vector<float> hidden_, normed_, logits_, row_;
  Profile prof_;
};

}  // namespace

AsrServiceOptions::Runner MakeQwenAsrNpuRunner(const std::string& root,
                                               std::string* error) {
  if (const char* t = std::getenv("MBUFO_ASR_THINKER");
      t != nullptr && std::string(t) == "resident")
    return MakeQwenAsrNpuResidentRunner(root, error);
  auto engine = std::make_shared<QwenAsrNpu>();
  if (!engine->Open(root, error))
    return {};
  return AsrPipeline::AsRunner(std::move(engine), error);
}

}  // namespace mbufo::server
