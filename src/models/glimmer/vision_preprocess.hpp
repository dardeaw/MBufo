#ifndef MBUFO_MODELS_GLIMMER_VISION_PREPROCESS_HPP_
#define MBUFO_MODELS_GLIMMER_VISION_PREPROCESS_HPP_

#include <cstdint>
#include <vector>

#include "src/core/image.hpp"

namespace mbufo::models::glimmer::vision {

inline constexpr std::uint32_t kPatch = 14;
inline constexpr std::uint32_t kMerge = 2;
/// One merged token covers 28 x 28 pixels.
inline constexpr std::uint32_t kAlign = kPatch * kMerge;
/// Cap on merged tokens per image (llama.cpp: 32 * 32).
inline constexpr std::uint32_t kMaxMergedTokens = 32 * 32;

struct Size {
  std::uint32_t width{0};
  std::uint32_t height{0};
};

/// Aspect-preserving grid (llama.cpp muse_glimmer_grid_size): both sides are
/// multiples of 28 and the merged-token count stays within kMaxMergedTokens.
[[nodiscard]] Size TargetSize(std::uint32_t width, std::uint32_t height);

struct Preprocessed {
  std::uint32_t width{0};   ///< pixels, multiple of 28
  std::uint32_t height{0};
  std::uint32_t cols{0};    ///< merged tokens per row
  std::uint32_t rows{0};
  std::vector<float> chw;   ///< planar RGB, (v / 255 - 0.5) / 0.5
};

/// Lanczos resize straight to the target grid (stretch, no padding) and
/// normalise.
[[nodiscard]] Preprocessed Preprocess(const core::Image& image);

}  // namespace mbufo::models::glimmer::vision

#endif  // MBUFO_MODELS_GLIMMER_VISION_PREPROCESS_HPP_
