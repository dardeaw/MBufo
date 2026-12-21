#ifndef MBUFO_MODELS_NEMOCHONK_VISION_HPP_
#define MBUFO_MODELS_NEMOCHONK_VISION_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/models/nemochonk/vision_preprocess.hpp"

namespace mbufo::models::nemochonk::vision {

/// Pixtral vision tower of NemoChonk-Nano (mmproj GGUF, projector_type
/// pixtral): 30 pre-norm ViT layers (RMSNorm, 2-D RoPE over the patch grid,
/// SwiGLU), then the Mistral-3 patch merger (RMSNorm, 2x2 merge, linear),
/// and a 2-layer GELU projector to the text width (3072). Output rows follow
/// the prompt layout: every merged row of `cols` image tokens is followed by
/// the [IMG_BREAK] embedding, except the last row.
class Encoder {
 public:
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  [[nodiscard]] static std::unique_ptr<Encoder> Load(
      const std::string& mmproj_path, std::string* error);

  /// features: [(cols + 1) * rows - 1][3072] F32, host.
  [[nodiscard]] bool Encode(const Preprocessed& image,
                            std::vector<float>* features, std::string* error);

  /// Stable text identifying the weights, for cache keys.
  [[nodiscard]] const std::string& identity() const noexcept {
    return identity_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept {
    return resident_bytes_;
  }
  static constexpr std::uint32_t kProjDim = 3072;

 private:
  Encoder() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string identity_;
  std::size_t resident_bytes_{0};
};

}  // namespace mbufo::models::nemochonk::vision

#endif  // MBUFO_MODELS_NEMOCHONK_VISION_HPP_
