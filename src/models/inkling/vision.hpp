#ifndef MBUFO_MODELS_INKLING_VISION_HPP_
#define MBUFO_MODELS_INKLING_VISION_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/core/image.hpp"

namespace mbufo::models::inkling {

/// Vision encoder for Inkling-2-Mini (mmproj-BF16.gguf,
/// projector_type=inkling2v). Encodes an RGB8 image at its own size, padded to
/// 40-pixel cells, into one [proj_dim] F32 embedding per cell.
class VisionEncoder {
 public:
  static constexpr std::uint32_t kPatchSize = 20;
  static constexpr std::uint32_t kCell = 2 * kPatchSize;  // one image token
  static constexpr std::uint32_t kPosGrid = 32;  // learned position table side
  static constexpr std::uint32_t kMaxTokens = 4096;
  static constexpr std::uint32_t kHidden = 1024;
  static constexpr std::uint32_t kFfn = 4096;
  static constexpr std::uint32_t kHeads = 16;
  static constexpr std::uint32_t kHeadDim = 64;
  static constexpr std::uint32_t kBlocks = 23;
  static constexpr std::uint32_t kMergeDim = kHidden * 4;              // 4096

  /// Token grid of an image. `width` x `height` is the picture inside the
  /// padded grid: the image itself unless it needs more than kMaxTokens.
  struct Grid {
    std::uint32_t cols{0}, rows{0};
    std::uint32_t width{0}, height{0};
    [[nodiscard]] std::uint32_t Tokens() const noexcept { return cols * rows; }
  };
  [[nodiscard]] static Grid GridFor(std::uint32_t width, std::uint32_t height) {
    const auto cells = [](std::uint32_t v) { return (v + kCell - 1) / kCell; };
    Grid g{cells(width), cells(height), width, height};
    if (static_cast<std::uint64_t>(g.cols) * g.rows <= kMaxTokens)
      return g;
    const double s = std::sqrt(static_cast<double>(kMaxTokens) * kCell * kCell /
                               (static_cast<double>(width) * height));
    const auto fit = [&](std::uint32_t v) {
      return std::clamp(static_cast<std::uint32_t>(v * s / kCell), 1U,
                        kMaxTokens);
    };
    g.cols = fit(width);
    g.rows = fit(height);
    if (g.cols * g.rows > kMaxTokens)
      (g.cols > g.rows ? g.cols : g.rows) =
          kMaxTokens / std::min(g.cols, g.rows);
    g.width = g.cols * kCell;
    g.height = g.rows * kCell;
    return g;
  }

  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  [[nodiscard]] static std::unique_ptr<VisionEncoder> Load(
      const std::string& mmproj_path, std::uint32_t proj_dim,
      hipStream_t stream, std::string* error_msg);

  /// Encodes `image` into `out_host` ([GridFor(image).Tokens() * proj_dim]
  /// floats).
  [[nodiscard]] bool Encode(const core::Image& image,
                            std::vector<float>* out_host,
                            std::string* error_msg);

  [[nodiscard]] std::uint32_t ProjDim() const noexcept { return proj_dim_; }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept {
    return resident_bytes_;
  }

 private:
  VisionEncoder() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::uint32_t proj_dim_{0};
  std::size_t resident_bytes_{0};
};

}  // namespace mbufo::models::inkling

#endif  // MBUFO_MODELS_INKLING_VISION_HPP_
