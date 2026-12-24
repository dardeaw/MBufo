#pragma once
// The one synthesis flow of every in-process TTS engine:
//
//   reference voice (cached) -> prompt -> codec frames -> waveform
//
// Synthesize() is not virtual. An engine supplies only what depends on its
// model through the pure virtual stages below, so locking, the voice cache,
// cancellation, audio delivery, timing and the warm-up behave the same
// everywhere.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/cli/serve/tts_service.hpp"
#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/synthesis.hpp"

namespace mbufo::server {

class TtsPipeline {
public:
  using Request = models::qwen3_tts::SynthesisRequest;
  using Result = models::qwen3_tts::SynthesisResult;
  using CancellationCheck = models::qwen3_tts::CancellationCheck;

  virtual ~TtsPipeline() = default;

  [[nodiscard]] bool Synthesize(const Request& request,
                                const CancellationCheck& cancelled,
                                Result* result, std::string* error);

  /// Runs every stage once on a synthetic voice, so the first real request
  /// finds all kernels, buffers and weights ready.
  [[nodiscard]] bool Warmup(std::string* error);

  /// Adapts an opened engine to TtsServiceOptions::runner. The engine is
  /// warmed up first; an engine that cannot warm up yields no runner.
  [[nodiscard]] static TtsServiceOptions::Runner AsRunner(
      std::shared_ptr<TtsPipeline> engine, std::string* error);

protected:
  /// Codec frames, frame-major [frames, CodeGroups()].
  struct Codes {
    std::vector<std::uint32_t> ids;
    std::size_t frames{0};
  };
  /// The reference speech as the text model sees it.
  struct Speech {
    Codes codes;
    std::vector<float> embeddings;
  };
  /// The voice to speak with. `speech` is null when only the speaker embedding
  /// was asked for.
  struct Voice {
    std::span<const float> speaker;
    const Speech* speech{nullptr};
  };
  struct Timings {
    double prompt_ms{0};
    double generate_ms{0};
    double vocoder_ms{0};
  };

  // --- Stages every engine must implement. A failing stage returns false and
  // sets `error`. All run under the engine lock.
  [[nodiscard]] virtual std::uint32_t SampleRate() const = 0;
  [[nodiscard]] virtual std::uint32_t CodeGroups() const = 0;
  /// Checks text and language and prepares the state of this request, before
  /// any expensive stage.
  virtual bool Begin(const Request& request, std::string* error) = 0;
  /// Speaker embedding of mono audio at SampleRate().
  virtual bool EncodeSpeaker(const std::vector<float>& wave,
                             std::vector<float>* embedding,
                             std::string* error) = 0;
  /// Codec codes and embeddings of mono audio at SampleRate().
  virtual bool EncodeSpeech(const std::vector<float>& wave, Speech* speech,
                            std::string* error) = 0;
  virtual bool BuildPrompt(const Request& request, const Voice& voice,
                           std::string* error) = 0;
  virtual bool GenerateCodes(const Request& request,
                             const CancellationCheck& cancelled, Codes* codes,
                             std::string* error) = 0;
  /// Waveform of `codes` without its first `skip` frames, which are context.
  virtual bool DecodeAudio(const Codes& codes, std::size_t skip,
                           std::vector<float>* wave, std::string* error) = 0;

  // --- Optional profiling hook after a finished request.
  virtual void Report(const Result&, const Timings&) const {}

private:
  /// Encodings of one reference recording; a repeated voice skips the encoders.
  struct CachedVoice {
    std::uint64_t hash{0};
    std::size_t samples{0};
    std::uint32_t sample_rate{0};
    std::vector<float> speaker;
    bool has_speech{false};
    Speech speech;
  };
  static constexpr std::size_t kMaxCachedVoices = 8;

  bool Run(const Request& request, const CancellationCheck& cancelled,
           Result* result, std::string* error);
  bool FindVoice(const Request& request, const CachedVoice** voice,
                 std::string* error);

  std::vector<CachedVoice> voices_;
  std::mutex mutex_;
};

}  // namespace mbufo::server
