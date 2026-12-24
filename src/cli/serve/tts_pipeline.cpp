#include "src/cli/serve/tts_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <thread>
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

/// Decodes frames on its own thread while more are being generated. Audio is
/// handed out on the caller's thread.
class TtsPipeline::Vocoder {
public:
  Vocoder(TtsPipeline* engine, const Codes* context, bool streaming)
      : engine_(engine), first_chunk_(streaming ? 4 : kChunk) {
    if (context != nullptr) {
      codes_ = *context;
      decoded_ = context->frames;
    }
    worker_ = std::thread([this] { Loop(); });
  }
  ~Vocoder() {
    Stop(true);
    if (worker_.joinable())
      worker_.join();
  }
  Vocoder(const Vocoder&) = delete;
  Vocoder& operator=(const Vocoder&) = delete;

  /// False once decoding has failed.
  bool Push(std::span<const std::uint32_t> frame) {
    const std::lock_guard<std::mutex> lock(mutex_);
    codes_.ids.insert(codes_.ids.end(), frame.begin(), frame.end());
    ++codes_.frames;
    wake_.notify_one();
    return error_.empty();
  }
  /// Audio finished since the last call.
  std::vector<float> Take() {
    const std::lock_guard<std::mutex> lock(mutex_);
    return std::exchange(ready_, {});
  }
  /// Waits for the remaining frames; the error message or empty.
  std::string Finish() {
    Stop(false);
    worker_.join();
    return error_;
  }
  [[nodiscard]] double decode_ms() const { return decode_ms_; }

private:
  static constexpr std::size_t kChunk = 16;

  void Stop(bool abandon) {
    const std::lock_guard<std::mutex> lock(mutex_);
    finished_ = true;
    abandoned_ = abandoned_ || abandon;
    wake_.notify_one();
  }
  void Loop() {
    std::size_t chunk = first_chunk_;
    bool first = true;
    const std::size_t groups = engine_->CodeGroups();
    std::unique_lock<std::mutex> lock(mutex_);
    for (;;) {
      wake_.wait(
          lock, [&] { return finished_ || codes_.frames >= decoded_ + chunk; });
      if (abandoned_ || codes_.frames == decoded_)
        return;
      // Pieces of a fixed size: the result does not depend on timing. The
      // first one starts with the context.
      const std::size_t begin = first ? 0 : decoded_;
      const std::size_t skip = decoded_ - begin;
      const std::size_t end = std::min(codes_.frames, decoded_ + chunk);
      Codes part;
      part.frames = end - begin;
      part.ids.assign(
          codes_.ids.begin() + static_cast<std::ptrdiff_t>(begin * groups),
          codes_.ids.begin() + static_cast<std::ptrdiff_t>(end * groups));
      decoded_ = end;
      lock.unlock();
      const auto start = Clock::now();
      std::vector<float> wave;
      std::string message;
      const bool ok = engine_->DecodeAudio(part, skip, first, &wave, &message);
      lock.lock();
      decode_ms_ += Ms(start);
      if (!ok) {
        error_ = message.empty() ? "audio decoding failed" : message;
        return;
      }
      ready_.insert(ready_.end(), wave.begin(), wave.end());
      chunk = kChunk;
      first = false;
    }
  }

  TtsPipeline* engine_;
  std::size_t first_chunk_;
  std::mutex mutex_;
  std::condition_variable wake_;
  Codes codes_;             // context, then everything generated
  std::size_t decoded_{0};  // frames of codes_ already decoded or context
  std::vector<float> ready_;
  std::string error_;
  double decode_ms_{0};
  bool finished_{false};
  bool abandoned_{false};
  std::thread worker_;
};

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
    CachedVoice entry;
    entry.hash = hash;
    entry.samples = audio.samples.size();
    entry.sample_rate = audio.sample_rate;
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

  // Hands finished audio to the caller; false = the caller stopped.
  const auto deliver = [&](std::vector<float> wave) {
    if (wave.empty())
      return true;
    result->sample_count += wave.size();
    if (request.on_audio)
      return request.on_audio(wave);
    result->samples.insert(result->samples.end(), wave.begin(), wave.end());
    return true;
  };
  stage = Clock::now();
  result->sample_rate = SampleRate();
  result->code_groups = CodeGroups();
  bool listening = true;
  Vocoder vocoder(this,
                  voice.speech != nullptr ? &voice.speech->codes : nullptr,
                  static_cast<bool>(request.on_audio));
  const EmitFrame emit = [&](std::span<const std::uint32_t> frame) {
    result->codes.insert(result->codes.end(), frame.begin(), frame.end());
    const bool decoding = vocoder.Push(frame);
    listening = deliver(vocoder.Take());
    return decoding && listening;
  };
  const bool generated = GenerateCodes(request, cancelled, emit, &message);
  timings.generate_ms = Ms(stage);
  if (!listening || stopped())
    return Fail(error, "cancelled");
  stage = Clock::now();
  // A failed vocoder also ends the generation: report the cause.
  if (generated || message.empty()) {
    if (const std::string failure = vocoder.Finish(); !failure.empty())
      return Fail(error, failure);
  }
  if (!generated)
    return Fail(error, message.empty() ? "generation stopped" : message);
  timings.tail_ms = Ms(stage);
  timings.vocoder_ms = vocoder.decode_ms();
  if (!deliver(vocoder.Take()))
    return Fail(error, "cancelled");
  Report(*result, timings);
  return true;
}

}  // namespace mbufo::server
