#pragma once
// Everything the Qwen3-ASR engines share: audio tower, prompt, chunking and
// the greedy decoding loop. A thinker engine only adds token embeddings,
// prefill and single steps.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/cli/serve/asr_pipeline.hpp"
#include "src/core/compute/npu/npu_asr_encoder.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace mbufo::server {

class QwenAsrPipeline : public AsrPipeline {
protected:
  static constexpr std::size_t kHidden = 2048;
  static constexpr std::size_t kVocab = 151936;
  static constexpr std::size_t kMaxCtx = 1024;

  /// Opens the engine, the audio tower and the tokenizer.
  [[nodiscard]] bool OpenShared(const std::string& root, std::string* error);

  // --- What every thinker must implement.
  /// Writes the [kHidden] embedding of `id`; false when out of the vocabulary.
  virtual bool TokenRow(std::uint32_t id, float* row) = 0;
  /// Starts a sequence of `tokens` embedded rows; `top` = most likely next id.
  virtual bool Prefill(std::span<const float> rows, std::size_t tokens,
                       std::uint32_t* top, std::string* error) = 0;
  /// Feeds `id` at `position`; `top` = most likely next id.
  virtual bool Step(std::uint32_t id, std::size_t position, std::uint32_t* top,
                    std::string* error) = 0;

  bool Begin(const Request& request, std::span<const float> wave,
             std::string* error) override;
  [[nodiscard]] std::vector<Chunk> Split(
      std::span<const float> wave) const final;
  [[nodiscard]] std::size_t MinimumSamples(std::size_t chunks) const final;
  [[nodiscard]] std::string_view Separator() const final { return {}; }
  bool EncodeAudio(const Features& features, Embeddings* audio,
                   std::string* error) final;
  bool DecodeText(const Request& request, const Embeddings& audio,
                  const CancellationCheck& cancelled, const Publish& publish,
                  ChunkText* out, std::string* error) final;

  std::shared_ptr<core::npu::NpuQuantGemmEngine> engine_;
  /// Audio tower timings of the current request.
  core::npu::NpuAsrEncoder::Stats encoder_stats_;

private:
  [[nodiscard]] std::vector<std::uint32_t> Prompt(
      const Request& request, std::size_t audio_tokens) const;

  core::npu::NpuAsrEncoder encoder_;
  models::qwen3_asr::Tokenizer tokenizer_;
  std::optional<std::string> language_;  // of the current request
  std::size_t chunk_token_budget_{0};
};

}  // namespace mbufo::server
