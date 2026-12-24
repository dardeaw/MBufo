#include "src/cli/serve/tts_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <utility>

namespace mbufo::server {
namespace {

using Clock = std::chrono::steady_clock;
namespace q = models::qwen3_tts;

double Ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

std::uint64_t Hash(const q::AudioBuffer& audio) {
  std::uint64_t hash = 14695981039346656037ULL;
  const auto mix = [&](std::span<const std::byte> bytes) {
    for (const std::byte b : bytes) {
      hash ^= std::to_integer<std::uint64_t>(b);
      hash *= 1099511628211ULL;
    }
  };
  mix(std::as_bytes(std::span(&audio.sample_rate, 1)));
  mix(std::as_bytes(std::span(audio.samples)));
  return hash;
}

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr)
    *error = message;
  return false;
}

}  // namespace

TtsServiceOptions::Runner TtsPipeline::AsRunner(
    std::shared_ptr<TtsPipeline> engine, std::string* error) {
  if (!engine->Warmup(error))
    return {};
  return [engine = std::move(engine)](const Request& request,
                                      const CancellationCheck& cancelled,
                                      Result* result, std::string* message) {
    return engine->Synthesize(request, cancelled, result, message);
  };
}

bool TtsPipeline::Warmup(std::string* error) {
  Request request;
  request.text = "Hello.";
  request.reference_text = "Hello.";
  request.max_new_tokens = 4;
  request.reference_audio.sample_rate = SampleRate();
  request.reference_audio.channels = 1;
  // One second of a quiet tone: silence has no speaker statistics.
  request.reference_audio.samples.resize(SampleRate());
  for (std::size_t i = 0; i < request.reference_audio.samples.size(); ++i)
    request.reference_audio.samples[i] =
        0.1F * std::sin(static_cast<float>(i) * 0.05F);
  Result result;
  const std::lock_guard<std::mutex> lock(mutex_);
  std::string message;
  const bool ok = Run(request, {}, &result, &message);
  voices_.clear();
  return ok || Fail(error, "warm-up failed: " + message);
}

bool TtsPipeline::Synthesize(const Request& request,
                             const CancellationCheck& cancelled, Result* result,
                             std::string* error) {
  const std::lock_guard<std::mutex> lock(mutex_);
  return Run(request, cancelled, result, error);
}

bool TtsPipeline::FindVoice(const Request& request, const CachedVoice** voice,
                            std::string* error) {
  const q::AudioBuffer& audio = request.reference_audio;
  const std::uint64_t hash = Hash(audio);
  std::vector<float> wave;
  const auto resampled = [&]() -> const std::vector<float>& {
    if (wave.empty())
      wave = q::ResampleMono(audio, SampleRate());
    return wave;
  };
  auto found = std::ranges::find_if(voices_, [&](const CachedVoice& entry) {
    return entry.hash == hash && entry.samples == audio.samples.size() &&
           entry.sample_rate == audio.sample_rate;
  });
  // An entry is stored only after its stage succeeded.
  if (found == voices_.end()) {
    CachedVoice entry{.hash = hash,
                      .samples = audio.samples.size(),
                      .sample_rate = audio.sample_rate};
    if (!EncodeSpeaker(resampled(), &entry.speaker, error))
      return false;
    if (voices_.size() >= kMaxCachedVoices)
      voices_.erase(voices_.begin());
    voices_.push_back(std::move(entry));
    found = voices_.end() - 1;
  }
  if (!request.speaker_embedding_only && !found->has_speech) {
    Speech speech;
    if (!EncodeSpeech(resampled(), &speech, error))
      return false;
    found->speech = std::move(speech);
    found->has_speech = true;
  }
  *voice = &*found;
  return true;
}

bool TtsPipeline::Run(const Request& request,
                      const CancellationCheck& cancelled, Result* result,
                      std::string* error) {
  *result = {};
  std::string message;
  const auto stopped = [&] { return cancelled && cancelled(); };
  if (request.reference_audio.samples.empty())
    return Fail(error, "Base voice cloning requires reference audio");
  const bool with_speech = !request.speaker_embedding_only;
  if (with_speech && request.reference_text.empty())
    return Fail(error, "Base ICL voice cloning requires reference text");

  Timings timings;
  auto stage = Clock::now();
  if (!Begin(request, &message))
    return Fail(error, message);
  const CachedVoice* cached = nullptr;
  if (!FindVoice(request, &cached, &message))
    return Fail(error, message);
  if (stopped())
    return Fail(error, "cancelled");
  const Voice voice{.speaker = cached->speaker,
                    .speech = with_speech ? &cached->speech : nullptr};
  if (!BuildPrompt(request, voice, &message))
    return Fail(error, message);
  if (stopped())
    return Fail(error, "cancelled");
  timings.prompt_ms = Ms(stage);

  stage = Clock::now();
  Codes codes;
  if (!GenerateCodes(request, cancelled, &codes, &message))
    return Fail(error, message);
  if (stopped())
    return Fail(error, "cancelled");
  timings.generate_ms = Ms(stage);
  result->sample_rate = SampleRate();
  result->code_groups = CodeGroups();
  result->codes.assign(codes.ids.begin(), codes.ids.end());

  // The reference codes are context for the generated ones; their audio is not
  // needed.
  stage = Clock::now();
  std::size_t skip = 0;
  if (voice.speech != nullptr) {
    const Codes& context = voice.speech->codes;
    skip = context.frames;
    codes.ids.insert(codes.ids.begin(), context.ids.begin(), context.ids.end());
    codes.frames += skip;
  }
  std::vector<float> wave;
  if (!DecodeAudio(codes, skip, &wave, &message))
    return Fail(error, message);
  timings.vocoder_ms = Ms(stage);
  Report(*result, timings);

  result->sample_count = wave.size();
  if (!request.on_audio)
    result->samples = std::move(wave);
  else if (!request.on_audio(wave))
    return Fail(error, "cancelled");
  return true;
}

}  // namespace mbufo::server
