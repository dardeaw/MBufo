#pragma once
// The one transcription flow of every in-process ASR engine:
//
//   decode audio -> split into chunks -> join and publish
//   per chunk: log-mel -> audio encoder -> text decoder
//
// Transcribe() is not virtual. An engine supplies only what depends on its
// model through the pure virtual stages below, so audio decoding, locking,
// cancellation, live text, timing and the joined result behave the same
// everywhere.
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/asr_service.hpp"
#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/transcription.hpp"

namespace mbufo::server {

class AsrPipeline {
public:
  using Request = models::qwen3_asr::TranscriptionRequest;
  using Result = models::qwen3_asr::TranscriptionResult;
  using CancellationCheck = models::qwen3_asr::CancellationCheck;

  virtual ~AsrPipeline() = default;

  [[nodiscard]] bool Transcribe(const Request& request,
                                const CancellationCheck& cancelled,
                                Result* result, std::string* error);

  /// Runs every stage once on a second of silence, so the first real request
  /// finds all kernels, buffers and weights ready.
  [[nodiscard]] bool Warmup(std::string* error);

  /// Adapts an opened engine to AsrServiceOptions::runner. The engine is
  /// warmed up first; an engine that cannot warm up yields no runner.
  [[nodiscard]] static AsrServiceOptions::Runner AsRunner(
      std::shared_ptr<AsrPipeline> engine, std::string* error);

protected:
  using Chunk = models::qwen3_asr::AudioChunk;
  using Features = models::qwen3_asr::LogMelFeatures;
  struct Embeddings {
    std::vector<float> values;
    std::size_t tokens{0};
  };
  /// What the text decoder made of one chunk.
  struct ChunkText {
    std::vector<std::uint32_t> ids;
    std::string raw;       ///< everything decoded, markers included
    std::string text;      ///< the transcript alone
    std::string language;  ///< empty when not reported
    std::size_t prompt_tokens{0};
    std::size_t audio_tokens{0};
  };
  /// Live text of the current chunk so far; false = stop.
  using Publish = std::function<bool(std::string_view)>;

  // --- Stages every engine must implement. A failing stage returns false and
  // sets `error`. All run under the engine lock.
  /// Checks the options and prepares the state of this request.
  virtual bool Begin(const Request& request, std::span<const float> wave,
                     std::string* error) = 0;
  /// Partition of the 16 kHz waveform.
  [[nodiscard]] virtual std::vector<Chunk> Split(
      std::span<const float> wave) const = 0;
  /// Shortest chunk the encoder accepts when the audio is split into `chunks`;
  /// shorter ones are padded with silence.
  [[nodiscard]] virtual std::size_t MinimumSamples(
      std::size_t chunks) const = 0;
  /// Text put between two non-empty chunks.
  [[nodiscard]] virtual std::string_view Separator() const = 0;
  virtual bool EncodeAudio(const Features& features, Embeddings* audio,
                           std::string* error) = 0;
  virtual bool DecodeText(const Request& request, const Embeddings& audio,
                          const CancellationCheck& cancelled,
                          const Publish& publish, ChunkText* out,
                          std::string* error) = 0;

  // --- Optional profiling hook after a finished request.
  virtual void Report(const Result&) const {}

  /// Milliseconds since `start`.
  [[nodiscard]] static double Ms(std::chrono::steady_clock::time_point start);

private:
  std::mutex mutex_;
};

}  // namespace mbufo::server
