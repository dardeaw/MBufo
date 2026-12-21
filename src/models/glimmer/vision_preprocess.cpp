#include "src/models/glimmer/vision_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "src/core/image_resize.hpp"

namespace mbufo::models::glimmer::vision {

Size TargetSize(std::uint32_t img_w, std::uint32_t img_h) {
  if (img_w == 0 || img_h == 0) throw std::invalid_argument("empty image");
  const int max_tokens = static_cast<int>(kMaxMergedTokens);
  double i_nph = static_cast<double>(img_h) / kAlign;
  double i_npw = static_cast<double>(img_w) / kAlign;
  const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;
  if (i_nph * i_npw > static_cast<double>(max_tokens)) {
    i_nph = std::sqrt(static_cast<double>(max_tokens) / ratio);
    i_npw = i_nph * ratio;
  }
  const int hs[2] = {static_cast<int>(std::floor(i_nph)),
                     static_cast<int>(std::ceil(i_nph))};
  const int ws[2] = {static_cast<int>(std::floor(i_npw)),
                     static_cast<int>(std::ceil(i_npw))};
  const double target_ar = static_cast<double>(img_h) / static_cast<double>(img_w);
  int best_nph = -1, best_npw = -1;
  double best_d = 0.0;
  for (int a = 0; a < 2; ++a)
    for (int b = 0; b < 2; ++b) {
      const int nph = hs[a], npw = ws[b];
      if (nph < 1 || npw < 1 || nph * npw > max_tokens) continue;
      const double d = std::fabs(static_cast<double>(nph) / npw - target_ar);
      const int n_tokens = nph * npw;
      const int best_n_tokens = best_nph * best_npw;
      if (best_nph < 0 || d < best_d || (d == best_d && n_tokens > best_n_tokens)) {
        best_nph = nph;
        best_npw = npw;
        best_d = d;
      }
    }
  if (best_nph < 0) {
    best_nph = std::max(1, static_cast<int>(std::lround(i_nph)));
    best_npw = std::max(1, static_cast<int>(std::lround(i_npw)));
  }
  return {static_cast<std::uint32_t>(best_npw) * kAlign,
          static_cast<std::uint32_t>(best_nph) * kAlign};
}

Preprocessed Preprocess(const core::Image& image) {
  const Size target = TargetSize(image.width, image.height);
  const core::Image resized =
      core::ResizeRgb8(image, target.width, target.height, core::ResizeFilter::kLanczos);
  Preprocessed out;
  out.width = target.width;
  out.height = target.height;
  out.cols = target.width / kAlign;
  out.rows = target.height / kAlign;
  const std::size_t plane = static_cast<std::size_t>(target.width) * target.height;
  out.chw.resize(plane * 3);
  for (std::size_t i = 0; i < plane; ++i)
    for (int c = 0; c < 3; ++c)
      out.chw[c * plane + i] =
          (static_cast<float>(resized.pixels[i * 3 + c]) / 255.0F - 0.5F) / 0.5F;
  return out;
}

}  // namespace mbufo::models::glimmer::vision
