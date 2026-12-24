#include "src/cli/serve/asr_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <utility>

#include "src/core/utf8.hpp"

namespace mbufo::server {
namespace {

using Clock = std::chrono::steady_clock;
namespace q = models::qwen3_asr;

void Join(std::string* all, const std::string& part,
          std::string_view separator) {
  if (!all->empty() && !part.empty())
    all->append(separator);
  all->append(part);
}

}  // namespace

double AsrPipeline::Ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

AsrServiceOptions::Runner AsrPipeline::AsRunner(
    std::shared_ptr<AsrPipeline> engine, std::string* error) {
  if (!engine->Warmup(error))
    return {};
  return [engine = std::move(engine)](const Request& request,
                                      const CancellationCheck& cancelled,
                                      Result* result, std::string* message) {
    return engine->Transcribe(request, cancelled, result, message);
  };
}

bool AsrPipeline::Warmup(std::string* error) {
  const std::vector<float> silence(q::kAudioSampleRate, 0.0F);
  Request request;
  request.pcm16k = silence;
  request.max_new_tokens = 4;
  Result result;
  std::string message;
  if (Transcribe(request, {}, &result, &message))
    return true;
  if (error != nullptr)
    *error = "warm-up failed: " + message;
  return false;
}

bool AsrPipeline::Transcribe(const Request& request,
                             const CancellationCheck& cancelled, Result* result,
                             std::string* error) {
  const auto start = Clock::now();
  *result = {};
  const auto fail = [&](const std::string& message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  const auto stopped = [&] { return cancelled && cancelled(); };
  if (request.wav.empty() == request.pcm16k.empty())
    return fail("exactly one audio source is required");

  std::string message;
  std::vector<float> decoded;
  std::span<const float> wave = request.pcm16k;
  auto stage = Clock::now();
  if (!request.wav.empty()) {
    q::AudioBuffer audio;
    if (!q::DecodeWav(request.wav, &audio, &message)) {
      result->invalid_audio = true;
      return fail(message);
    }
    decoded = q::ResampleMono16k(audio);
    wave = decoded;
  }
  result->timings.decode_audio_ms = Ms(stage);
  result->audio_samples = wave.size();
  result->sample_rate = q::kAudioSampleRate;

  const std::lock_guard<std::mutex> lock(mutex_);
  if (!Begin(request, wave, &message))
    return fail(message);
  const std::vector<Chunk> chunks = Split(wave);
  result->chunks = chunks.size();
  const std::size_t minimum = MinimumSamples(chunks.size());

  // The callback gets the whole transcript so far, only when it changed.
  std::string published;
  const Publish publish = [&](std::string_view part) {
    if (!request.on_text)
      return true;
    std::string text = result->text;
    Join(&text, std::string(part), Separator());
    text = core::Utf8Decoder{}.Push(text);
    if (text == published)
      return true;
    published = std::move(text);
    return request.on_text(published);
  };

  std::string last_language;
  for (const Chunk& chunk : chunks) {
    if (stopped())
      return fail("cancelled");
    std::span<const float> samples = wave.subspan(chunk.offset, chunk.samples);
    std::vector<float> padded;
    if (samples.size() < minimum) {
      padded.assign(samples.begin(), samples.end());
      padded.resize(minimum, 0.0F);
      samples = padded;
    }
    stage = Clock::now();
    const Features features = q::ComputeLogMelFeatures(samples);
    result->timings.feature_extraction_ms += Ms(stage);
    result->mel_frames += features.frames;

    stage = Clock::now();
    Embeddings audio;
    if (!EncodeAudio(features, &audio, &message))
      return fail(message);
    result->timings.audio_encoder_ms += Ms(stage);

    stage = Clock::now();
    ChunkText part;
    if (!DecodeText(request, audio, cancelled, publish, &part, &message))
      return fail(message);
    result->timings.text_decoder_ms += Ms(stage);
    Join(&result->text, part.text, Separator());
    Join(&result->decoded, part.raw, Separator());
    result->generated_ids.insert(result->generated_ids.end(), part.ids.begin(),
                                 part.ids.end());
    result->prompt_tokens += part.prompt_tokens;
    result->audio_tokens += part.audio_tokens;
    if (!part.language.empty() && part.language != last_language) {
      Join(&result->language, part.language, ",");
      last_language = part.language;
    }
    if (!publish({}))
      return fail("cancelled");
  }

  result->text = core::Utf8Decoder{}.Push(result->text, true);
  if (request.on_text && result->text != published &&
      !request.on_text(result->text))
    return fail("cancelled");
  result->timings.total_ms = Ms(start);
  Report(*result);
  return true;
}

}  // namespace mbufo::server
