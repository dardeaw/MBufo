#include "src/cli/serve/qwen_asr_pipeline.hpp"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <utility>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/models/qwen3_asr/prompt.hpp"

namespace mbufo::server {
namespace {

namespace q = models::qwen3_asr;

constexpr std::uint32_t kAudioPad = 151676;
constexpr std::uint32_t kEndOfText = 151643;
constexpr std::uint32_t kImEnd = 151645;

/// ISO code -> the language name the prompt uses; other input passes through.
std::optional<std::string> LanguageName(const std::optional<std::string>& in) {
  if (!in || in->empty())
    return std::nullopt;
  std::string code = *in;
  std::transform(code.begin(), code.end(), code.begin(),
                 [](unsigned char c) { return char(std::tolower(c)); });
  if (code == "auto")
    return std::nullopt;
  static constexpr std::pair<const char*, const char*> kIso[] = {
      {"zh", "Chinese"},   {"en", "English"},    {"yue", "Cantonese"},
      {"ar", "Arabic"},    {"de", "German"},     {"fr", "French"},
      {"es", "Spanish"},   {"pt", "Portuguese"}, {"id", "Indonesian"},
      {"it", "Italian"},   {"ko", "Korean"},     {"ru", "Russian"},
      {"th", "Thai"},      {"vi", "Vietnamese"}, {"ja", "Japanese"},
      {"tr", "Turkish"},   {"hi", "Hindi"},      {"ms", "Malay"},
      {"nl", "Dutch"},     {"sv", "Swedish"},    {"da", "Danish"},
      {"fi", "Finnish"},   {"pl", "Polish"},     {"cs", "Czech"},
      {"fil", "Filipino"}, {"fa", "Persian"},    {"el", "Greek"},
      {"ro", "Romanian"},  {"hu", "Hungarian"},  {"mk", "Macedonian"}};
  for (const auto& [iso, name] : kIso)
    if (code == iso)
      return std::string(name);
  return *in;
}

bool Fail(std::string* error, const char* message) {
  *error = message;
  return false;
}

}  // namespace

bool QwenAsrPipeline::OpenShared(const std::string& root, std::string* error) {
  engine_ = core::npu::graph::SharedQuantEngine(error);
  if (engine_ == nullptr)
    return false;
  core::npu::NpuAsrEncoder::Config config;
  config.model_dir = root;
  config.device_linear = false;
  return encoder_.Init(config, engine_, error) &&
         q::Tokenizer::Load(root, &tokenizer_, error);
}

std::vector<std::uint32_t> QwenAsrPipeline::Prompt(
    const Request& request, std::size_t audio_tokens) const {
  return q::BuildPrompt(
      tokenizer_, q::PromptOptions{.context = request.context,
                                   .language = language_,
                                   .audio_embedding_tokens = audio_tokens});
}

bool QwenAsrPipeline::Begin(const Request& request, std::span<const float>,
                            std::string* error) {
  if (request.max_new_tokens == 0)
    return Fail(error, "max_new_tokens must be positive");
  encoder_stats_ = {};
  language_ = LanguageName(request.language);
  const std::size_t used =
      Prompt(request, 1).size() - 1 + request.max_new_tokens;
  if (used >= kMaxCtx)
    return Fail(error, "context and output exceed capacity");
  chunk_token_budget_ = kMaxCtx - used;
  return true;
}

std::vector<AsrPipeline::Chunk> QwenAsrPipeline::Split(
    std::span<const float> wave) const {
  return q::SplitAudio(wave,
                       q::AudioSamplesForTokenBudget(chunk_token_budget_));
}

std::size_t QwenAsrPipeline::MinimumSamples(std::size_t chunks) const {
  return chunks > 1 ? q::kAudioSampleRate / 2 : 0;
}

bool QwenAsrPipeline::EncodeAudio(const Features& features, Embeddings* audio,
                                  std::string* error) {
  core::npu::NpuAsrEncoder::Stats stats;
  if (!encoder_.Encode(features.values, features.frames, &audio->values,
                       &audio->tokens, &stats, error))
    return false;
  encoder_stats_.frontend_ms += stats.frontend_ms;
  encoder_stats_.layers_ms += stats.layers_ms;
  encoder_stats_.npu_ms += stats.npu_ms;
  if (audio->tokens != q::AudioEmbeddingTokenCount(features.frames))
    return Fail(error, "audio token count mismatch");
  return true;
}

bool QwenAsrPipeline::DecodeText(const Request& request,
                                 const Embeddings& audio,
                                 const CancellationCheck& cancelled,
                                 const Publish& publish, ChunkText* out,
                                 std::string* error) {
  const std::vector<std::uint32_t> prompt = Prompt(request, audio.tokens);
  const std::size_t max_new = request.max_new_tokens;
  out->audio_tokens = audio.tokens;
  out->prompt_tokens = prompt.size();
  if (prompt.size() + max_new > kMaxCtx)
    return Fail(error, "audio chunk exceeds context capacity");

  std::vector<float> rows(prompt.size() * kHidden);
  std::size_t next_audio = 0;
  for (std::size_t i = 0; i < prompt.size(); ++i) {
    float* row = &rows[i * kHidden];
    if (prompt[i] == kAudioPad)
      std::memcpy(row, &audio.values[next_audio++ * kHidden],
                  kHidden * sizeof(float));
    else if (!TokenRow(prompt[i], row))
      return Fail(error, "prompt token outside the vocabulary");
  }

  std::uint32_t top = 0;
  if (!Prefill(rows, prompt.size(), &top, error))
    return false;
  while (true) {
    if (cancelled && cancelled())
      return Fail(error, "cancelled");
    out->ids.push_back(top);
    if (top == kEndOfText || top == kImEnd)
      break;
    if (request.on_text) {
      const std::string raw = tokenizer_.Decode(out->ids, true);
      if ((language_ || raw.find("<asr_text>") != std::string::npos) &&
          !publish(q::ParseTranscription(raw, language_).text))
        return Fail(error, "cancelled");
    }
    if (out->ids.size() >= max_new)
      break;
    if (!Step(top, prompt.size() + out->ids.size() - 1, &top, error))
      return false;
  }
  out->raw = tokenizer_.Decode(out->ids, true);
  const auto parsed = q::ParseTranscription(out->raw, language_);
  out->text = parsed.text;
  out->language = parsed.language;
  return true;
}

}  // namespace mbufo::server
