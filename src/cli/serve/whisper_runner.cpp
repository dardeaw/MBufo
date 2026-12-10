#include "src/cli/serve/whisper_runner.hpp"

#include <algorithm>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_whisper_decoder.hpp"
#include "src/core/compute/npu/npu_whisper_encoder.hpp"
#include "src/models/qwen3_asr/audio.hpp"

namespace mbufo::server {
namespace {

namespace q = models::qwen3_asr;
using core::npu::NpuWhisperEncoder;
using core::npu::WhisperDecoderCpu;

constexpr std::size_t kWindow = 480000;  // 30 s at 16 kHz
constexpr int kSot = 50258, kEot = 50257, kTranscribe = 50360, kNoTimestamps = 50364, kLangBase = 50259;

// Whisper large-v3 language order: token = kLangBase + index.
constexpr const char* kLangs[] = {
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi",
    "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml",
    "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs",
    "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am",
    "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue"};
constexpr int kNumLangs = int(sizeof(kLangs) / sizeof(kLangs[0]));

int LanguageToken(const std::string& code) {
  std::string c = code;
  std::transform(c.begin(), c.end(), c.begin(), [](unsigned char ch) { return char(std::tolower(ch)); });
  for (int i = 0; i < kNumLangs; ++i)
    if (c == kLangs[i]) return kLangBase + i;
  return -1;
}

struct State {
  std::shared_ptr<core::npu::NpuQuantGemmEngine> engine;
  NpuWhisperEncoder encoder;
  WhisperDecoderCpu decoder;
  std::mutex mu;
};

double Ms(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

}  // namespace

AsrServiceOptions::Runner MakeWhisperNpuRunner(const std::string& ggml_path, std::string* error) {
  auto st = std::make_shared<State>();
  st->engine = core::npu::graph::SharedQuantEngine(error);
  if (st->engine == nullptr) return {};
  if (!st->encoder.Init(st->engine.get(), ggml_path, error)) return {};
  // the decoder runs on the NPU too; MBUFO_WHISPER_DECODER=cpu is a measuring-stick switch only (CPU is 4x faster per
  // token here, see docs Stage 26)
  const char* dec_env = std::getenv("MBUFO_WHISPER_DECODER");
  const bool dec_cpu = dec_env != nullptr && std::string(dec_env) == "cpu";
  if (!st->decoder.Init(st->encoder.file(), error, dec_cpu ? nullptr : st->engine.get())) return {};
  return [st](const q::TranscriptionRequest& req, const q::CancellationCheck& cancelled, q::TranscriptionResult* res,
              std::string* err) -> bool {
    const auto t_all = std::chrono::steady_clock::now();
    *res = {};
    std::vector<float> samples;
    auto t0 = std::chrono::steady_clock::now();
    if (!req.pcm16k.empty()) {
      samples.assign(req.pcm16k.begin(), req.pcm16k.end());
    } else {
      q::AudioBuffer ab;
      if (!q::DecodeWav(req.wav, &ab, err)) return false;
      samples = q::ResampleMono16k(ab);
    }
    if (samples.empty()) {
      if (err != nullptr) *err = "audio is empty";
      return false;
    }
    res->timings.decode_audio_ms = Ms(t0);
    int lang_tok = -1;
    if (req.language && !req.language->empty()) {
      lang_tok = LanguageToken(*req.language);
      if (lang_tok < 0) {
        if (err != nullptr) *err = "unsupported language: " + *req.language;
        return false;
      }
    }
    const std::size_t max_new = std::clamp<std::size_t>(req.max_new_tokens, 1, 200);
    std::lock_guard<std::mutex> lk(st->mu);
    std::string text;
    for (std::size_t off = 0; off < samples.size(); off += kWindow) {
      if (cancelled && cancelled()) {
        if (err != nullptr) *err = "cancelled";
        return false;
      }
      const std::size_t n = std::min(kWindow, samples.size() - off);
      std::vector<float> win(kWindow, 0.0F);
      std::copy(samples.begin() + std::ptrdiff_t(off), samples.begin() + std::ptrdiff_t(off + n), win.begin());
      t0 = std::chrono::steady_clock::now();
      const auto mel = q::ComputeLogMelFeatures(win);
      res->timings.feature_extraction_ms += Ms(t0);
      t0 = std::chrono::steady_clock::now();
      std::vector<float> enc;
      if (!st->encoder.Encode(mel.values, &enc, err)) return false;
      res->timings.audio_encoder_ms += Ms(t0);
      t0 = std::chrono::steady_clock::now();
      st->decoder.SetEncoder(enc);
      if (st->decoder.failed()) { if (err != nullptr) *err = st->decoder.error(); return false; }
      if (lang_tok < 0) lang_tok = st->decoder.DetectLanguage();
      const auto toks = st->decoder.Decode({kSot, lang_tok, kTranscribe, kNoTimestamps}, max_new, kEot);
      if (st->decoder.failed()) { if (err != nullptr) *err = st->decoder.error(); return false; }
      if (std::getenv("MBUFO_WHISPER_DEBUG") != nullptr) {
        std::string dbg;
        for (int t : toks) dbg += std::to_string(t) + "[" + st->encoder.file()->vocab[std::size_t(t)] + "] ";
        std::fprintf(stderr, "[whisper] tokens: %s\n", dbg.c_str());
      }
      std::string piece;
      for (int t : toks) {
        piece += st->encoder.file()->vocab[std::size_t(t)];
        res->generated_ids.push_back(std::uint32_t(t));
      }
      res->timings.text_decoder_ms += Ms(t0);
      if (!piece.empty() && piece.front() == ' ') piece.erase(0, 1);
      if (!piece.empty()) {
        if (!text.empty()) text += ' ';
        text += piece;
      }
      ++res->chunks;
      if (req.on_text && !req.on_text(text)) {
        if (err != nullptr) *err = "cancelled";
        return false;
      }
    }
    res->text = text;
    res->decoded = text;
    res->language = lang_tok >= kLangBase && lang_tok < kLangBase + kNumLangs ? kLangs[lang_tok - kLangBase] : "";
    res->audio_samples = samples.size();
    res->mel_frames = 3000 * res->chunks;
    res->timings.total_ms = Ms(t_all);
    return true;
  };
}

}  // namespace mbufo::server
