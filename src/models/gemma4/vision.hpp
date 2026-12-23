#ifndef MBUFO_MODELS_GEMMA4_VISION_HPP_
#define MBUFO_MODELS_GEMMA4_VISION_HPP_

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/core/image.hpp"

namespace mbufo::models::gemma4 {

struct EncodedVision {
  std::vector<float> embeds;  // [tokens][hidden], soft-token embeddings
  std::uint32_t grid_w{0};
  std::uint32_t grid_h{0};
  [[nodiscard]] std::size_t Tokens() const noexcept {
    return static_cast<std::size_t>(grid_w) * grid_h;
  }
};

// Encoder-free Gemma4 unified vision projector (mmproj gemma4uv): each
// 48x48 RGB patch is LayerNormed, linearly projected (6912 -> hidden),
// given learned 2D position embeddings, normed again, RMSNormed and
// projected once more into the decoder embedding space. No vision tower.
class Gemma4Vision {
 public:
  ~Gemma4Vision();
  Gemma4Vision(const Gemma4Vision&) = delete;
  Gemma4Vision& operator=(const Gemma4Vision&) = delete;

  [[nodiscard]] static std::unique_ptr<Gemma4Vision> Load(
      const std::string& mmproj_path, std::uint32_t hidden_size,
      std::string* error);

  // Bicubic resize (aspect preserved, patch-aligned grid, token count
  // clamped to the processor limits) + projector. Thread-safe.
  [[nodiscard]] EncodedVision Encode(const core::Image& image,
                                     std::string* error) const;

  [[nodiscard]] std::uint32_t HiddenSize() const noexcept { return hidden_; }

 private:
  Gemma4Vision() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::uint32_t hidden_{0};
};

}  // namespace mbufo::models::gemma4

#endif  // MBUFO_MODELS_GEMMA4_VISION_HPP_
