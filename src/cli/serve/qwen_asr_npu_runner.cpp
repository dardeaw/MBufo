#include "src/cli/serve/qwen_asr_npu_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#include "src/core/utf8.hpp"
#include "src/core/compute/npu/npu_asr_encoder.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/qwen3_decoder_npu.hpp"
#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/prompt.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace mbufo::server {
namespace {

namespace q = models::qwen3_asr;
using core::npu::NpuAsrEncoder;
using core::npu::NpuQuantMode;
using core::npu::Qwen3NpuDecoder;
using core::npu::Qwen3NpuDecoderConfig;

constexpr std::size_t kHidden = 2048, kVocab = 151936, kVocabPad = 152064, kMaxCtx = 1024;  // pad: packer needs N % 256 == 0
constexpr std::uint32_t kAudioPad = 151676, kEndOfText = 151643, kImEnd = 151645;

struct EmbedQ8 {
  std::vector<std::int8_t> data;  // [vocab, hidden]
  std::vector<float> scale;       // [vocab]
  const float* src_ptr{nullptr};
  bool ready{false};
};

void BuildEmbedQ8(const float* embed, std::size_t vocab, std::size_t hidden, EmbedQ8* q) {
  q->data.resize(vocab * hidden);
  q->scale.resize(vocab);
  core::npu::PoolFor(vocab, [&](std::size_t r0, std::size_t r1) {
    for (std::size_t r = r0; r < r1; ++r) {
      const float* src = embed + r * hidden;
      float amax = 0.0F;
      for (std::size_t d = 0; d < hidden; ++d) {
        const float a = std::fabs(src[d]);
        if (a > amax) amax = a;
      }
      const float sc = amax > 0.0F ? (amax / 127.0F) : 0.0F;
      const float inv = amax > 0.0F ? (127.0F / amax) : 0.0F;
      q->scale[r] = sc;
      std::int8_t* dst = q->data.data() + r * hidden;
      for (std::size_t d = 0; d < hidden; ++d) {
        int v = static_cast<int>(std::lrintf(src[d] * inv));
        dst[d] = static_cast<std::int8_t>(std::clamp(v, -127, 127));
      }
    }
  }, 512);
  q->ready = true;
}

std::uint32_t ArgmaxEmbedQ8(const float* x, const EmbedQ8& q, std::size_t vocab, std::size_t hidden) {
  std::mutex mu;
  float best_val = -INFINITY;
  std::uint32_t best_idx = 0;
  core::npu::PoolFor(vocab, [&](std::size_t r0, std::size_t r1) {
    float lb = -INFINITY;
    std::uint32_t li = 0;
    for (std::size_t r = r0; r < r1; ++r) {
      const std::int8_t* w = q.data.data() + r * hidden;
      float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
      for (std::size_t d = 0; d < hidden; d += 4) {
        s0 += x[d] * static_cast<float>(w[d]);
        s1 += x[d + 1] * static_cast<float>(w[d + 1]);
        s2 += x[d + 2] * static_cast<float>(w[d + 2]);
        s3 += x[d + 3] * static_cast<float>(w[d + 3]);
      }
      const float val = ((s0 + s1) + (s2 + s3)) * q.scale[r];
      if (val > lb) { lb = val; li = std::uint32_t(r); }
    }
    std::lock_guard<std::mutex> lk(mu);
    if (lb > best_val || (lb == best_val && li < best_idx)) {
      best_val = lb;
      best_idx = li;
    }
  }, 512);
  return best_idx;
}

std::uint32_t ArgmaxEmbedFp32(const float* x, const float* embed, std::size_t vocab, std::size_t hidden) {
  std::mutex mu;
  float best_val = -INFINITY;
  std::uint32_t best_idx = 0;
  core::npu::PoolFor(vocab, [&](std::size_t r0, std::size_t r1) {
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
      if (val > lb) { lb = val; li = std::uint32_t(r); }
    }
    std::lock_guard<std::mutex> lk(mu);
    if (lb > best_val || (lb == best_val && li < best_idx)) {
      best_val = lb;
      best_idx = li;
    }
  }, 512);
  return best_idx;
}

double Ms(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

std::optional<std::string> Language(const std::optional<std::string>& in) {
  if (!in || in->empty()) return std::nullopt;
  std::string l = *in;
  std::transform(l.begin(), l.end(), l.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  if (l == "auto") return std::nullopt;
  static constexpr std::pair<const char*, const char*> kIso[] = {
      {"zh", "Chinese"}, {"en", "English"}, {"yue", "Cantonese"}, {"ar", "Arabic"}, {"de", "German"},
      {"fr", "French"}, {"es", "Spanish"}, {"pt", "Portuguese"}, {"id", "Indonesian"}, {"it", "Italian"},
      {"ko", "Korean"}, {"ru", "Russian"}, {"th", "Thai"}, {"vi", "Vietnamese"}, {"ja", "Japanese"},
      {"tr", "Turkish"}, {"hi", "Hindi"}, {"ms", "Malay"}, {"nl", "Dutch"}, {"sv", "Swedish"},
      {"da", "Danish"}, {"fi", "Finnish"}, {"pl", "Polish"}, {"cs", "Czech"}, {"fil", "Filipino"},
      {"fa", "Persian"}, {"el", "Greek"}, {"ro", "Romanian"}, {"hu", "Hungarian"}, {"mk", "Macedonian"}};
  for (const auto& [code, name] : kIso)
    if (l == code) return std::string(name);
  return *in;
}

struct State {
  std::shared_ptr<core::npu::NpuQuantGemmEngine> engine;
  NpuAsrEncoder encoder;
  Qwen3NpuDecoder thinker;
  q::Tokenizer tokenizer;
  std::vector<float> embed;  // [vocab, hidden] fp32 (tied LM head)
  std::mutex mu;
};

}  // namespace

AsrServiceOptions::Runner MakeQwenAsrNpuRunner(const std::string& root, std::string* error) {
  if (const char* t = std::getenv("MBUFO_ASR_THINKER"); t != nullptr && std::string(t) == "resident")
    return MakeQwenAsrNpuResidentRunner(root, error);
  auto st = std::make_shared<State>();
  st->engine = core::npu::graph::SharedQuantEngine(error);
  if (st->engine == nullptr) return {};
  NpuAsrEncoder::Config ec;
  ec.model_dir = root;
  ec.device_linear = false;
  if (!st->encoder.Init(ec, st->engine, error)) return {};
  Qwen3NpuDecoderConfig dc;
  dc.layers_prefix = "thinker.model.layers";
  dc.norm_key = "thinker.model.norm.weight";
  dc.max_seq = kMaxCtx;
  dc.cache_weights = true;
  if (!st->thinker.Open(root, st->engine.get(), NpuQuantMode::kQ8Bfp16, dc, error)) return {};
  {
    std::vector<float> tmp;
    if (!st->thinker.ReadF32("thinker.model.embed_tokens.weight", kVocab * kHidden, &tmp, error)) return {};
    st->embed.assign(kVocabPad * kHidden, 0.0F);
    std::copy(tmp.begin(), tmp.end(), st->embed.begin());
  }
  if (!q::Tokenizer::Load(root, &st->tokenizer, error)) return {};

  return [st](const q::TranscriptionRequest& req, const q::CancellationCheck& cancelled, q::TranscriptionResult* res,
              std::string* err) -> bool {
    const auto t_all = std::chrono::steady_clock::now();
    *res = {};
    auto fail = [&](const std::string& m) {
      if (err != nullptr) *err = m;
      return false;
    };
    if (req.wav.empty() == req.pcm16k.empty()) return fail("exactly one audio source is required");
    if (req.max_new_tokens == 0) return fail("max_new_tokens must be positive");
    std::vector<float> decoded;
    std::span<const float> wave = req.pcm16k;
    auto t0 = std::chrono::steady_clock::now();
    if (!req.wav.empty()) {
      q::AudioBuffer ab;
      std::string e;
      if (!q::DecodeWav(req.wav, &ab, &e)) return fail(e);
      decoded = q::ResampleMono16k(ab);
      wave = decoded;
    }
    res->timings.decode_audio_ms = Ms(t0);
    res->audio_samples = wave.size();
    const auto language = Language(req.language);
    std::lock_guard<std::mutex> lk(st->mu);
    const auto prompt_for = [&](std::size_t n) {
      return q::BuildPrompt(st->tokenizer, q::PromptOptions{.context = req.context, .language = language,
                                                           .audio_embedding_tokens = n});
    };
    const std::size_t overhead = prompt_for(1).size() - 1;
    const std::size_t max_new = req.max_new_tokens;
    if (overhead + max_new >= kMaxCtx) return fail("context and output exceed capacity");
    static const bool prof_on = std::getenv("MBUFO_ASR_PROF") != nullptr;
    double p_head = 0, p_step = 0, p_prefill = 0, p_misc = 0, p_enc_front = 0, p_enc_layers = 0, p_enc_npu = 0;
    std::size_t p_steps = 0;
    std::memset(core::npu::qwen3_detail::g_prof2, 0, sizeof(core::npu::qwen3_detail::g_prof2));
    const auto chunks = q::SplitAudio(wave, q::AudioSamplesForTokenBudget(kMaxCtx - overhead - max_new));
    res->chunks = chunks.size();
    std::string prev_lang, published;
    for (const auto& ch : chunks) {
      if (cancelled && cancelled()) return fail("cancelled");
      std::span<const float> cw = wave.subspan(ch.offset, ch.samples);
      std::vector<float> padded;
      if (chunks.size() > 1 && ch.samples < q::kAudioSampleRate / 2) {
        padded.assign(cw.begin(), cw.end());
        padded.resize(q::kAudioSampleRate / 2, 0.0F);
        cw = padded;
      }
      t0 = std::chrono::steady_clock::now();
      const auto feat = q::ComputeLogMelFeatures(cw);
      res->timings.feature_extraction_ms += Ms(t0);
      res->mel_frames += feat.frames;
      const std::size_t expected = q::AudioEmbeddingTokenCount(feat.frames);
      t0 = std::chrono::steady_clock::now();
      std::vector<float> aud;
      std::size_t ntok = 0;
      std::string e;
      core::npu::NpuAsrEncoder::Stats enc_stats;
      if (!st->encoder.Encode(feat.values, feat.frames, &aud, &ntok, &enc_stats, &e)) return fail(e);
      p_enc_front += enc_stats.frontend_ms; p_enc_layers += enc_stats.layers_ms; p_enc_npu += enc_stats.npu_ms;
      if (ntok != expected) return fail("audio token count mismatch");
      res->timings.audio_encoder_ms += Ms(t0);
      res->audio_tokens += ntok;
      const auto prompt = prompt_for(ntok);
      res->prompt_tokens += prompt.size();
      if (prompt.size() + max_new > kMaxCtx) return fail("audio chunk exceeds context capacity");
      t0 = std::chrono::steady_clock::now();
      std::vector<float> rows(prompt.size() * kHidden);
      std::size_t a = 0;
      for (std::size_t i = 0; i < prompt.size(); ++i) {
        const float* src = prompt[i] == kAudioPad ? &aud[(a++) * kHidden] : &st->embed[std::size_t(prompt[i]) * kHidden];
        std::memcpy(&rows[i * kHidden], src, kHidden * sizeof(float));
      }
      std::vector<float> h;
      p_misc += Ms(t0);
      const auto t_pf = std::chrono::steady_clock::now();
      if (!st->thinker.Prefill(rows, prompt.size(), &h, nullptr, &e)) return fail(e);
      p_prefill += Ms(t_pf);
      std::vector<std::uint32_t> gen;
      std::vector<float> normed, logits;
      static const bool use_old_head = std::getenv("MBUFO_ASR_OLD_HEAD") != nullptr;
      static const bool use_fp32_head = std::getenv("MBUFO_ASR_FP32_HEAD") != nullptr;
      static std::mutex q8_mu;
      static EmbedQ8 embed_q8;
      if (!use_old_head && !use_fp32_head) {
        std::lock_guard<std::mutex> lk(q8_mu);
        if (!embed_q8.ready || embed_q8.src_ptr != st->embed.data()) {
          BuildEmbedQ8(st->embed.data(), kVocab, kHidden, &embed_q8);
          embed_q8.src_ptr = st->embed.data();
        }
      }
      while (gen.size() < max_new) {
        if (cancelled && cancelled()) return fail("cancelled");
        std::uint32_t top = 0;
        st->thinker.NormLastHidden(h, &normed);
        const auto t_hd = std::chrono::steady_clock::now();
        if (use_old_head) {
          if (!st->thinker.HeadLogits(normed, st->embed, kVocabPad, &logits, nullptr, &e)) return fail(e);
          top = std::uint32_t(std::max_element(logits.begin(), logits.begin() + kVocab) - logits.begin());
        } else if (use_fp32_head) {
          top = ArgmaxEmbedFp32(normed.data(), st->embed.data(), kVocab, kHidden);
        } else {
          top = ArgmaxEmbedQ8(normed.data(), embed_q8, kVocab, kHidden);
        }
        p_head += Ms(t_hd);
        gen.push_back(top);
        if (top == kEndOfText || top == kImEnd) break;
        if (req.on_text) {
          const auto raw = st->tokenizer.Decode(gen, true);
          if (language || raw.find("<asr_text>") != std::string::npos) {
            const auto pt = q::ParseTranscription(raw, language);
            const std::string cur = core::Utf8Decoder{}.Push(res->text + pt.text);
            if (cur != published) {
              published = cur;
              if (!req.on_text(published)) return fail("cancelled");
            }
          }
        }
        if (gen.size() >= max_new) break;
        const auto t_ds = std::chrono::steady_clock::now();
        if (!st->thinker.DecodeStep(std::span<const float>(&st->embed[std::size_t(top) * kHidden], kHidden), &h, nullptr, &e))
          return fail(e);
        p_step += Ms(t_ds);
        ++p_steps;
      }
      res->timings.text_decoder_ms += Ms(t0);
      const std::string raw = st->tokenizer.Decode(gen, true);
      const auto parsed = q::ParseTranscription(raw, language);
      res->text += parsed.text;
      res->decoded += raw;
      res->generated_ids.insert(res->generated_ids.end(), gen.begin(), gen.end());
      if (!parsed.language.empty() && parsed.language != prev_lang) {
        if (!res->language.empty()) res->language += ",";
        res->language += parsed.language;
        prev_lang = parsed.language;
      }
    }
    res->text = core::Utf8Decoder{}.Push(res->text, true);
    if (req.on_text && res->text != published && !req.on_text(res->text)) return fail("cancelled");
    res->sample_rate = q::kAudioSampleRate;
    res->timings.total_ms = Ms(t_all);
    if (prof_on) {
      namespace qd = core::npu::qwen3_detail;
      std::fprintf(stderr,
                   "[asr-prof] total %.0f ms | audio %.0f mel %.0f | encoder %.0f (frontend %.0f layers %.0f of which npu-gemm %.0f) | "
                   "prefill %.0f (%zu prompt tokens) | decode %zu steps: step %.0f head %.0f other %.0f\n",
                   res->timings.total_ms, res->timings.decode_audio_ms, res->timings.feature_extraction_ms,
                   res->timings.audio_encoder_ms, p_enc_front, p_enc_layers, p_enc_npu, p_prefill, res->prompt_tokens, p_steps,
                   p_step, p_head, res->timings.text_decoder_ms - p_prefill - p_step - p_head - p_misc);
      const char* names[11] = {"reads+resid", "in-norm", "qkv-gemm", "qknorm+rope", "attention", "o-gemm+kvcopy",
                               "resid+post-norm", "gateup-gemm", "silu*up", "down-gemm", "kv-commit"};
      for (int row = 1; row >= 0; --row) {
        std::fprintf(stderr, "[asr-prof] thinker %s (%0.f calls):", row == 1 ? "prefill" : "decode", qd::g_prof2[row][11]);
        for (int k = 0; k < 11; ++k) std::fprintf(stderr, " %s %.0f", names[k], qd::g_prof2[row][k]);
        std::fprintf(stderr, "\n");
      }
    }
    return true;
  };
}

}  // namespace mbufo::server
