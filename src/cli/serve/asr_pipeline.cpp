#include "src/cli/serve/asr_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <thread>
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

AsrPipeline::Features AsrPipeline::ExtractFeatures(
    std::span<const float> samples) const {
  return q::ComputeLogMelFeatures(samples);
}

bool AsrPipeline::EncodeGroup(std::size_t, std::span<const Features>,
                              std::vector<Embeddings>*, std::string* error) {
  *error = "this engine has no encoder lanes";
  return false;
}

bool AsrPipeline::DecodeStream(const Request&, const Source&,
                               const CancellationCheck&, const PublishChunk&,
                               std::vector<ChunkText>*, std::string* error) {
  *error = "this engine has no encoder lanes";
  return false;
}

AsrPipeline::Features AsrPipeline::ChunkFeatures(std::span<const float> wave,
                                                 const Chunk& chunk,
                                                 std::size_t minimum) const {
  const std::span<const float> samples =
      wave.subspan(chunk.offset, chunk.samples);
  if (samples.size() >= minimum)
    return ExtractFeatures(samples);
  std::vector<float> padded(samples.begin(), samples.end());
  padded.resize(minimum, 0.0F);
  return ExtractFeatures(padded);
}

bool AsrPipeline::RunLanes(const Request& request, std::span<const float> wave,
                           std::span<const Chunk> chunks, std::size_t minimum,
                           const CancellationCheck& cancelled,
                           const Publish& publish,
                           std::vector<ChunkText>* parts, Result* result,
                           std::string* error) {
  struct Shared {
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<Encoded> ready;
    std::size_t next{0}, running{0};
    bool stop{false};
    std::string error;
    double feature_ms{0}, encoder_ms{0};
    std::size_t mel_frames{0};
  } shared;
  const std::size_t count = std::max<std::size_t>(1, EncoderLanes());
  const std::size_t most = std::max<std::size_t>(1, LaneChunks());
  const auto encode = [&](std::size_t lane) {
    std::unique_lock<std::mutex> lock(shared.mutex);
    while (!shared.stop && shared.error.empty() &&
           shared.next < chunks.size()) {
      const std::size_t first = shared.next;
      // Large runs fill the NPU; small ones at the end let the lanes finish
      // together.
      const std::size_t left = chunks.size() - first;
      const std::size_t n = std::clamp<std::size_t>(
          (left + 2 * count - 1) / (2 * count), 1, most);
      shared.next += n;
      lock.unlock();
      auto stage = Clock::now();
      std::vector<Features> features;
      std::size_t frames = 0;
      for (std::size_t i = first; i < first + n; ++i) {
        features.push_back(ChunkFeatures(wave, chunks[i], minimum));
        frames += features.back().frames;
      }
      const double feature_ms = Ms(stage);
      stage = Clock::now();
      std::vector<Embeddings> audio;
      std::string message;
      const bool ok = EncodeGroup(lane, features, &audio, &message);
      const double encoder_ms = Ms(stage);
      lock.lock();
      if (!ok)
        shared.error = message.empty() ? "the audio encoder failed" : message;
      for (std::size_t i = 0; ok && i < n; ++i)
        shared.ready.push_back({first + i, std::move(audio[i])});
      shared.feature_ms += feature_ms;
      shared.encoder_ms += encoder_ms;
      shared.mel_frames += frames;
      shared.changed.notify_all();
    }
    --shared.running;
    shared.changed.notify_all();
  };
  shared.running = std::min(count, chunks.size());
  struct Lanes {
    Shared* shared;
    std::vector<std::thread> threads;
    ~Lanes() {
      {
        const std::lock_guard<std::mutex> lock(shared->mutex);
        shared->stop = true;
      }
      for (std::thread& t : threads)
        t.join();
    }
  } lanes{&shared, {}};
  for (std::size_t l = 0, n = shared.running; l < n; ++l)
    lanes.threads.emplace_back(encode, l);

  const Source next = [&](bool wait) -> std::optional<Encoded> {
    std::unique_lock<std::mutex> lock(shared.mutex);
    if (wait)
      shared.changed.wait(lock, [&] {
        return !shared.ready.empty() || shared.running == 0 ||
               !shared.error.empty();
      });
    if (!shared.error.empty() || shared.ready.empty())
      return std::nullopt;
    Encoded e = std::move(shared.ready.front());
    shared.ready.pop_front();
    return e;
  };
  // Live text never shows a chunk before the ones in front of it have begun.
  std::vector<std::string> live(chunks.size());
  const PublishChunk publish_chunk = [&](std::size_t chunk,
                                         std::string_view text) {
    live[chunk] = text;
    std::string all;
    for (const std::string& part : live) {
      if (part.empty())
        break;
      Join(&all, part, Separator());
    }
    return publish(all);
  };
  parts->assign(chunks.size(), {});
  const auto stage = Clock::now();
  const bool ok =
      DecodeStream(request, next, cancelled, publish_chunk, parts, error);
  const std::lock_guard<std::mutex> lock(shared.mutex);
  if (!shared.error.empty()) {
    *error = shared.error;
    return false;
  }
  result->timings.feature_extraction_ms = shared.feature_ms;
  result->timings.audio_encoder_ms = shared.encoder_ms;
  result->timings.text_decoder_ms = Ms(stage);
  result->mel_frames = shared.mel_frames;
  return ok;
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
  const auto append = [&](const ChunkText& part) {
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
  };
  if (EncoderLanes() > 0) {
    std::vector<ChunkText> parts;
    if (!RunLanes(request, wave, chunks, minimum, cancelled, publish, &parts,
                  result, &message))
      return fail(message);
    for (const ChunkText& part : parts)
      append(part);
  } else {
    for (const Chunk& chunk : chunks) {
      if (stopped())
        return fail("cancelled");
      stage = Clock::now();
      const Features features = ChunkFeatures(wave, chunk, minimum);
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
      append(part);
      if (!publish({}))
        return fail("cancelled");
    }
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
