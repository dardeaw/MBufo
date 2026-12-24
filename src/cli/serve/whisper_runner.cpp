#include "src/cli/serve/whisper_runner.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <memory>

#include "src/cli/serve/asr_pipeline.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_whisper_decoder.hpp"
#include "src/core/compute/npu/npu_whisper_encoder.hpp"

namespace mbufo::server {
namespace {

using core::npu::NpuWhisperEncoder;
using core::npu::WhisperDecoderCpu;

constexpr std::size_t kWindow = 480000;  // 30 s at 16 kHz
constexpr int kSot = 50258, kEot = 50257, kTranscribe = 50360,
              kNoTimestamps = 50364, kLangBase = 50259;

// Whisper large-v3 language order: token = kLangBase + index.
constexpr const char* kLangs[] = {
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr",  "pl", "ca",
    "nl", "ar", "sv", "it", "id", "hi", "fi", "vi", "he", "uk",  "el", "ms",
    "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg",  "lt", "la",
    "mi", "ml", "cy", "sk", "te", "fa", "lv", "bn", "sr", "az",  "sl", "kn",
    "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs", "kk",  "sq", "sw",
    "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc",  "ka", "be",
    "tg", "sd", "gu", "am", "yi", "lo", "uz", "fo", "ht", "ps",  "tk", "nn",
    "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln", "ha",
    "ba", "jw", "su", "yue"};
constexpr int kNumLangs = int(sizeof(kLangs) / sizeof(kLangs[0]));

int LanguageToken(const std::string& code) {
  std::string c = code;
  std::transform(c.begin(), c.end(), c.begin(),
                 [](unsigned char ch) { return char(std::tolower(ch)); });
  for (int i = 0; i < kNumLangs; ++i)
    if (c == kLangs[i])
      return kLangBase + i;
  return -1;
}

class WhisperNpu final : public AsrPipeline {
public:
  bool Open(const std::string& ggml_path, std::string* error) {
    engine_ = core::npu::graph::SharedQuantEngine(error);
    if (engine_ == nullptr || !encoder_.Init(engine_.get(), ggml_path, error))
      return false;
    // Stage 66: heterogeneous by default. The encoder runs on the NPU (1.5x
    // whisper.cpp), the decoder on the CPU: M=1 per-token GEMMs are
    // dispatch-bound on the NPU (jfk: 128 ms on the CPU vs 301 ms on the NPU,
    // request 1.71 s vs 1.91 s). MBUFO_WHISPER_DECODER=npu puts the decoder
    // back on the NPU.
    const char* where = std::getenv("MBUFO_WHISPER_DECODER");
    const bool on_npu = where != nullptr && std::string(where) == "npu";
    return decoder_.Init(encoder_.file(), error,
                         on_npu ? engine_.get() : nullptr);
  }

protected:
  bool Begin(const Request& request, std::span<const float> wave,
             std::string* error) override {
    if (wave.empty()) {
      *error = "audio is empty";
      return false;
    }
    language_ = -1;  // detected on the first window
    if (request.language && !request.language->empty()) {
      language_ = LanguageToken(*request.language);
      if (language_ < 0) {
        *error = "unsupported language: " + *request.language;
        return false;
      }
    }
    prof_ = {};
    decoder_.prof_lin_ms = decoder_.prof_head_ms = decoder_.prof_att_self_ms =
        decoder_.prof_att_cross_ms = decoder_.prof_step_ms = 0;
    decoder_.prof_steps = 0;
    return true;
  }
  std::vector<Chunk> Split(std::span<const float> wave) const override {
    std::vector<Chunk> chunks;
    for (std::size_t off = 0; off < wave.size(); off += kWindow)
      chunks.push_back({off, std::min(kWindow, wave.size() - off)});
    return chunks;
  }
  std::size_t MinimumSamples(std::size_t) const override { return kWindow; }
  std::string_view Separator() const override { return " "; }

  bool EncodeAudio(const Features& features, Embeddings* audio,
                   std::string* error) override {
    if (!encoder_.Encode(features.values, &audio->values, error))
      return false;
    const auto& e = encoder_.prof;
    prof_.conv += e.conv_ms;
    prof_.gemm += e.gemm_ms;
    prof_.flash += e.flash_ms;
    prof_.ln += e.ln_ms;
    prof_.act += e.act_ms;
    prof_.prep += e.att_prep_ms;
    prof_.call += e.att_call_ms;
    prof_.post += e.att_post_ms;
    return true;
  }
  bool DecodeText(const Request& request, const Embeddings& audio,
                  const CancellationCheck&, const Publish&, ChunkText* out,
                  std::string* error) override {
    const auto failed = [&] {
      if (decoder_.failed())
        *error = decoder_.error();
      return decoder_.failed();
    };
    auto stage = std::chrono::steady_clock::now();
    decoder_.SetEncoder(audio.values);
    prof_.cross += Ms(stage);
    if (failed())
      return false;
    stage = std::chrono::steady_clock::now();
    if (language_ < 0)
      language_ = decoder_.DetectLanguage();
    prof_.language += Ms(stage);
    stage = std::chrono::steady_clock::now();
    const auto tokens = decoder_.Decode(
        {kSot, language_, kTranscribe, kNoTimestamps},
        std::clamp<std::size_t>(request.max_new_tokens, 1, 200), kEot);
    if (failed())
      return false;
    prof_.decode += Ms(stage);
    const auto& vocab = encoder_.file()->vocab;
    const bool debug = std::getenv("MBUFO_WHISPER_DEBUG") != nullptr;
    if (debug)
      std::fprintf(stderr, "[whisper] tokens:");
    for (const int token : tokens) {
      const auto& piece = vocab[std::size_t(token)];
      if (debug)
        std::fprintf(stderr, " %d[%s]", token, piece.c_str());
      out->text += piece;
      out->ids.push_back(std::uint32_t(token));
    }
    if (debug)
      std::fprintf(stderr, "\n");
    if (!out->text.empty() && out->text.front() == ' ')
      out->text.erase(0, 1);
    out->raw = out->text;
    if (language_ >= kLangBase && language_ < kLangBase + kNumLangs)
      out->language = kLangs[language_ - kLangBase];
    return true;
  }
  void Report(const Result& result) const override {
    if (std::getenv("MBUFO_WHISPER_PROF") == nullptr)
      return;
    const auto& t = result.timings;
    const auto& d = decoder_;
    const auto& p = prof_;
    std::fprintf(
        stderr,
        "[whisper-prof] chunks=%zu total %.0f ms | audio %.0f mel %.0f | "
        "encoder %.0f (conv %.0f gemm %.0f attention %.0f [prep %.0f call %.0f "
        "post %.0f] ln %.0f gelu %.0f) | cross-kv setup %.0f | lang %.0f | "
        "decode %.0f for %zu tokens (%zu steps): lin %.0f head %.0f attn-self "
        "%.0f attn-cross %.0f other %.0f\n",
        result.chunks, t.total_ms, t.decode_audio_ms, t.feature_extraction_ms,
        t.audio_encoder_ms, p.conv, p.gemm, p.flash, p.prep, p.call, p.post,
        p.ln, p.act, p.cross, p.language, p.decode, result.generated_ids.size(),
        std::size_t(d.prof_steps), d.prof_lin_ms, d.prof_head_ms,
        d.prof_att_self_ms, d.prof_att_cross_ms,
        d.prof_step_ms - d.prof_lin_ms - d.prof_head_ms - d.prof_att_self_ms -
            d.prof_att_cross_ms);
  }

private:
  struct Profile {
    double conv{0}, gemm{0}, flash{0}, ln{0}, act{0}, prep{0}, call{0}, post{0};
    double cross{0}, language{0}, decode{0};
  };
  std::shared_ptr<core::npu::NpuQuantGemmEngine> engine_;
  NpuWhisperEncoder encoder_;
  WhisperDecoderCpu decoder_;
  int language_{-1};  // token of the current request
  Profile prof_;
};

}  // namespace

AsrServiceOptions::Runner MakeWhisperNpuRunner(const std::string& ggml_path,
                                               std::string* error) {
  auto engine = std::make_shared<WhisperNpu>();
  if (!engine->Open(ggml_path, error))
    return {};
  return AsrPipeline::AsRunner(std::move(engine), error);
}

}  // namespace mbufo::server
