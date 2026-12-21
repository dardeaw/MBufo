#ifndef MBUFO_MODELS_NEMOCHONK_VISION_PREPROCESS_HPP_
#define MBUFO_MODELS_NEMOCHONK_VISION_PREPROCESS_HPP_

// Image preprocessing for the NemoChonk (Pixtral) vision tower. Mirrors the
// llama.cpp mtmd "longest edge" Pixtral path so features line up with it:
//   1. longer side above 1540 px: both sides scaled down (floor) to fit;
//   2. each side rounded UP to a multiple of 28 (patch 14 x merge 2), then the
//      area capped at 2116 merged tokens (46 x 46);
//   3. direct bicubic resize (Pillow filter, a = -0.5, fixed point);
//   4. (v / 255 - mean) / std with the CLIP statistics, planar CHW.
#include <cstdint>
#include <vector>

#include "src/core/image.hpp"

namespace mbufo::models::nemochonk::vision {

inline constexpr std::uint32_t kPatch = 14;
inline constexpr std::uint32_t kMerge = 2;
inline constexpr std::uint32_t kAlign = kPatch * kMerge;
inline constexpr std::uint32_t kLongestEdge = 1540;
inline constexpr std::uint32_t kMaxMergedTokens = 46 * 46;

struct Size {
  std::uint32_t width{0};
  std::uint32_t height{0};
};

struct Preprocessed {
  std::uint32_t width{0};   ///< Pixels, a multiple of 28.
  std::uint32_t height{0};  ///< Pixels, a multiple of 28.
  std::uint32_t cols{0};    ///< Merged token columns (width / 28).
  std::uint32_t rows{0};    ///< Merged token rows (height / 28).
  std::vector<float> chw;   ///< Normalised planar [3][height][width].
};

/// The resized size for an input of `width` x `height` pixels (both > 0).
[[nodiscard]] Size TargetSize(std::uint32_t width, std::uint32_t height);

/// Pillow-compatible bicubic resize of an RGB8 image.
[[nodiscard]] core::Image ResizeBicubic(const core::Image& image,
                                        std::uint32_t width,
                                        std::uint32_t height);

[[nodiscard]] Preprocessed Preprocess(const core::Image& image);

}  // namespace mbufo::models::nemochonk::vision

#endif  // MBUFO_MODELS_NEMOCHONK_VISION_PREPROCESS_HPP_
