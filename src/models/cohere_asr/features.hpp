#ifndef MBUFO_MODELS_COHERE_ASR_FEATURES_HPP_
#define MBUFO_MODELS_COHERE_ASR_FEATURES_HPP_

// Audio front end of Cohere Transcribe 2: dither, pre-emphasis, 512-point STFT
// of 400-sample Hann windows, 128 Slaney mel bins, log, per-bin normalization.

#include <span>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"

namespace mbufo::models::cohere_asr {

/// Mel-major [128, samples / 160]. Needs at least 320 samples.
[[nodiscard]] qwen3_asr::LogMelFeatures ComputeFeatures(
    std::span<const float> wave);

/// Chunks of at most 35 s, cut at the quietest 100 ms of their last 5 s.
[[nodiscard]] std::vector<qwen3_asr::AudioChunk> SplitAudio(
    std::span<const float> wave);

/// `torch.randn(n)` of a CPU generator seeded with `seed`, n >= 16. The model's
/// dither is this noise, seeded with the number of samples.
[[nodiscard]] std::vector<float> TorchRandn(std::size_t n, std::uint32_t seed);

}  // namespace mbufo::models::cohere_asr

#endif  // MBUFO_MODELS_COHERE_ASR_FEATURES_HPP_