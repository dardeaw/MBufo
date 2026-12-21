#ifndef MBUFO_CORE_IMAGE_RESIZE_HPP_
#define MBUFO_CORE_IMAGE_RESIZE_HPP_

#include <cstdint>

#include "src/core/image.hpp"

namespace mbufo::core {

enum class ResizeFilter { kBilinear, kBicubic, kLanczos };

/// Pillow-compatible resize of an RGB8 image (Resample.c: separable passes,
/// 22-bit fixed-point weights, bicubic a = -0.5, an unchanged axis is not
/// resampled). Same arithmetic as llama.cpp's mtmd resize_pillow, so vision
/// features line up with it.
[[nodiscard]] Image ResizeRgb8(const Image& image, std::uint32_t width,
                               std::uint32_t height, ResizeFilter filter);

}  // namespace mbufo::core

#endif  // MBUFO_CORE_IMAGE_RESIZE_HPP_
