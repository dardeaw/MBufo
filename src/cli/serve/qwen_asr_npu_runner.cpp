#include "src/cli/serve/qwen_asr_npu_runner.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#include "src/core/utf8.hpp"
#include "src/core/compute/npu/npu_asr_encoder.hpp"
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
      if (!st->encoder.Encode(feat.values, feat.frames, &aud, &ntok, nullptr, &e)) return fail(e);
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
      if (!st->thinker.Prefill(rows, prompt.size(), &h, nullptr, &e)) return fail(e);
      std::vector<std::uint32_t> gen;
      while (gen.size() < max_new) {
        if (cancelled && cancelled()) return fail("cancelled");
        std::uint32_t top = 0;
        std::vector<float> normed, logits;
        st->thinker.NormLastHidden(h, &normed);
        if (!st->thinker.HeadLogits(normed, st->embed, kVocabPad, &logits, nullptr, &e)) return fail(e);
        top = std::uint32_t(std::max_element(logits.begin(), logits.begin() + kVocab) - logits.begin());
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
        if (!st->thinker.DecodeStep(std::span<const float>(&st->embed[std::size_t(top) * kHidden], kHidden), &h, nullptr, &e))
          return fail(e);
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
    return true;
  };
}

}  // namespace mbufo::server
