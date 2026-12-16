#ifndef MBUFO_MODELS_LFM3_VISION_HPP_
#define MBUFO_MODELS_LFM3_VISION_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/image.hpp"

namespace mbufo::models::lfm3 {

/// Vision encoder for LFM3-VL-2B (mmproj GGUF, projector_type=lfm3_merger).
/// Official processor: smart_resize (factor 32, min 65536 / max 16777216
/// px, round-half-even), merge-block patchify (temporal patch duplicated),
/// 14 mixed conv/attention layers with axial RoPE and gated spatial convs,
/// projector LayerNorm -> merge 2x2 -> GELU(4096) -> 2048. Output rows are
/// image tokens in merged-grid (raster) order at text hidden width.
class VisionEncoder {
 public:
  struct Result {
    std::vector<float> features;  ///< [tokens * proj_dim] host F32.
    std::uint32_t grid_h{0};      ///< Merged token grid height.
    std::uint32_t grid_w{0};      ///< Merged token grid width.
    [[nodiscard]] std::uint32_t Tokens() const noexcept {
      return grid_h * grid_w;
    }
  };

  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  /// Loads and validates the mmproj artifact; `proj_dim` must equal the
  /// text hidden size (2048).
  [[nodiscard]] static std::unique_ptr<VisionEncoder> Load(
      const std::string& mmproj_path, std::uint32_t proj_dim,
      hipStream_t stream, std::string* error_msg);

  /// Encodes an already-resized RGB8 image (dimensions are multiples of 32,
  /// produced by qwen::vision::ResizeImage) into merged-grid features.
  [[nodiscard]] bool Encode(const core::Image& image, Result* out,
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

}  // namespace mbufo::models::lfm3

#endif  // MBUFO_MODELS_LFM3_VISION_HPP_
