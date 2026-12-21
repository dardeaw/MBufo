#ifndef MBUFO_MODELS_GLIMMER_VISION_HPP_
#define MBUFO_MODELS_GLIMMER_VISION_HPP_

// Muse Glimmer 1.5 vision tower (mmproj `muse-glimmer-1.5`), GPU.

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include "src/models/glimmer/vision_preprocess.hpp"

namespace mbufo::models::glimmer::vision {

class Encoder {
 public:
  /// Width of one feature row = the text model's hidden size.
  static constexpr std::uint32_t kProjDim = 6656;

  [[nodiscard]] static std::unique_ptr<Encoder> Load(const std::string& mmproj_path,
                                                     std::string* error);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  /// features: [cols * rows][kProjDim] F32, row-major raster of merged tokens.
  [[nodiscard]] bool Encode(const Preprocessed& image,
                            std::vector<float>* features, std::string* error);

  [[nodiscard]] const std::string& identity() const noexcept { return identity_; }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept { return resident_bytes_; }

 private:
  Encoder() = default;
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string identity_;
  std::size_t resident_bytes_{0};
};

}  // namespace mbufo::models::glimmer::vision

#endif  // MBUFO_MODELS_GLIMMER_VISION_HPP_
