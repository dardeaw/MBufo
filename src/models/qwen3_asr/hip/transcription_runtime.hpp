#ifndef MBUFO_MODELS_QWEN3_ASR_HIP_TRANSCRIPTION_RUNTIME_HPP_
#define MBUFO_MODELS_QWEN3_ASR_HIP_TRANSCRIPTION_RUNTIME_HPP_

#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/models/qwen3_asr/transcription.hpp"

namespace mbufo::models::qwen3_asr::hip {

/// An audio encoder that runs somewhere other than the HIP runtime (the NPU).
/// Input: log-mel [128, frames] row-major. Output: embeddings [tokens, 2048]
/// row-major float32 on the host. Returns false on failure; the runtime then
/// falls back to the HIP encoder for that request.
using ExternalAudioEncoder = std::function<bool(
    std::span<const float> log_mel, std::size_t frames,
    std::vector<float>* embeddings, std::size_t* tokens, std::string* error)>;
/// Builds the external encoder for a model root (called once per runtime). An
/// empty result (with `error` set) means "not available": the HIP encoder is used.
using ExternalAudioEncoderFactory = std::function<ExternalAudioEncoder(
    const std::string& model_root, std::string* error)>;
/// Process-wide registration, consulted by TranscriptionHipRuntime::Create.
void SetExternalAudioEncoderFactory(ExternalAudioEncoderFactory factory);

/// End-to-end native HIP transcription for Qwen3-ASR-1.7B.
class TranscriptionHipRuntime {
public:
  ~TranscriptionHipRuntime();

  TranscriptionHipRuntime(const TranscriptionHipRuntime&) = delete;
  TranscriptionHipRuntime& operator=(const TranscriptionHipRuntime&) = delete;
  TranscriptionHipRuntime(TranscriptionHipRuntime&&) = delete;
  TranscriptionHipRuntime& operator=(TranscriptionHipRuntime&&) = delete;

  [[nodiscard]] static std::unique_ptr<TranscriptionHipRuntime> Create(
      const std::string& model_root, std::size_t maximum_context_tokens = 1024,
      std::string* error = nullptr, bool use_npu = false);

  /// Largest decode batch size executed by the GPU worker on this runtime.
  [[nodiscard]] std::size_t PeakDecodeBatchSize() const noexcept;

  [[nodiscard]] bool Transcribe(const TranscriptionRequest& request,
                                const CancellationCheck& is_cancelled,
                                TranscriptionResult* result,
                                std::string* error = nullptr);

private:
  struct Impl;
  explicit TranscriptionHipRuntime(std::shared_ptr<Impl> impl);
  std::shared_ptr<Impl> impl_;
};

}  // namespace mbufo::models::qwen3_asr::hip

#endif  // MBUFO_MODELS_QWEN3_ASR_HIP_TRANSCRIPTION_RUNTIME_HPP_
