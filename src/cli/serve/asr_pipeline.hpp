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
#include <optional>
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
  /// Encoder input of one chunk; the Whisper log-mel unless overridden.
  [[nodiscard]] virtual Features ExtractFeatures(
      std::span<const float> samples) const;
  virtual bool EncodeAudio(const Features& features, Embeddings* audio,
                           std::string* error) = 0;
  virtual bool DecodeText(const Request& request, const Embeddings& audio,
                          const CancellationCheck& cancelled,
                          const Publish& publish, ChunkText* out,
                          std::string* error) = 0;

  // --- Optional: chunks in flight. With EncoderLanes() > 0 that many threads
  // take the next LaneChunks() chunks each, compute their features and encode
  // them, while DecodeStream turns finished ones into text. EncodeAudio and
  // DecodeText are then unused.
  [[nodiscard]] virtual std::size_t EncoderLanes() const { return 0; }
  [[nodiscard]] virtual std::size_t LaneChunks() const { return 1; }
  virtual bool EncodeGroup(std::size_t lane, std::span<const Features> features,
                           std::vector<Embeddings>* audio, std::string* error);
  /// An encoded chunk and its place in the audio.
  struct Encoded {
    std::size_t chunk{0};
    Embeddings audio;
  };
  /// The next encoded chunk, in any order. With `wait`, blocks until there is
  /// one; nothing then means that none is left.
  using Source = std::function<std::optional<Encoded>(bool wait)>;
  /// Live text of chunk `chunk` so far; false = stop.
  using PublishChunk = std::function<bool(std::size_t, std::string_view)>;
  /// Decodes every chunk of `next` into `(*out)[chunk]`.
  virtual bool DecodeStream(const Request& request, const Source& next,
                            const CancellationCheck& cancelled,
                            const PublishChunk& publish,
                            std::vector<ChunkText>* out, std::string* error);

  // --- Optional profiling hook after a finished request.
  virtual void Report(const Result&) const {}

  /// Milliseconds since `start`.
  [[nodiscard]] static double Ms(std::chrono::steady_clock::time_point start);

private:
  /// Encoder input of chunk [offset, offset + samples), padded to `minimum`.
  [[nodiscard]] Features ChunkFeatures(std::span<const float> wave,
                                       const Chunk& chunk,
                                       std::size_t minimum) const;
  /// The stages of Transcribe for an engine with encoder lanes.
  bool RunLanes(const Request& request, std::span<const float> wave,
                std::span<const Chunk> chunks, std::size_t minimum,
                const CancellationCheck& cancelled, const Publish& publish,
                std::vector<ChunkText>* parts, Result* result,
                std::string* error);

  std::mutex mutex_;
};

}  // namespace mbufo::server
