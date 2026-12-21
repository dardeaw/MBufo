#include "src/models/nemochonk/vision_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace mbufo::models::nemochonk::vision {
namespace {

constexpr int kPrecisionBits = 32 - 8 - 2;
constexpr float kMean[3] = {0.48145467042922974F, 0.45782750844955444F,
                            0.40821072459220886F};
constexpr float kStd[3] = {0.2686295509338379F, 0.2613025903701782F,
                           0.27577710151672363F};

double BicubicFilter(double x) {
  if (x < 0.0) x = -x;
  constexpr double a = -0.5;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

std::uint8_t Clip8(int v) {
  return v < 0 ? 0 : (v > 255 ? 255 : static_cast<std::uint8_t>(v));
}

// Pillow Resample.c coefficients for one axis (fixed point, 22 fractional
// bits): bounds[2*i] = first input pixel, bounds[2*i+1] = count.
int Weights(int in_size, int out_size, std::vector<int>* bounds,
            std::vector<std::int32_t>* weights) {
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = std::max(scale, 1.0);
  const double support = 2.0 * filterscale;
  const int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
  std::vector<double> pre(static_cast<std::size_t>(out_size) * ksize);
  bounds->resize(static_cast<std::size_t>(out_size) * 2);
  for (int xx = 0; xx < out_size; ++xx) {
    const double center = (xx + 0.5) * scale;
    const double ss = 1.0 / filterscale;
    int xmin = static_cast<int>(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = static_cast<int>(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double ww = 0.0;
    int x = 0;
    for (; x < xmax; ++x) {
      const double w = BicubicFilter((x + xmin - center + 0.5) * ss);
      pre[static_cast<std::size_t>(xx) * ksize + x] = w;
      ww += w;
    }
    for (x = 0; x < xmax; ++x)
      if (ww != 0.0) pre[static_cast<std::size_t>(xx) * ksize + x] /= ww;
    for (; x < ksize; ++x) pre[static_cast<std::size_t>(xx) * ksize + x] = 0;
    (*bounds)[static_cast<std::size_t>(xx) * 2] = xmin;
    (*bounds)[static_cast<std::size_t>(xx) * 2 + 1] = xmax;
  }
  weights->resize(pre.size());
  const double fxp = std::ldexp(1.0, kPrecisionBits);
  for (std::size_t i = 0; i < pre.size(); ++i) {
    const double rounded = pre[i] * fxp + (pre[i] < 0 ? -0.5 : 0.5);
    (*weights)[i] = static_cast<std::int32_t>(rounded);
  }
  return ksize;
}

std::vector<std::uint8_t> Horizontal(const std::uint8_t* src, int in_nx,
                                     int in_ny, int out_nx, int ksize,
                                     const std::vector<int>& bounds,
                                     const std::vector<std::int32_t>& w) {
  std::vector<std::uint8_t> out(static_cast<std::size_t>(out_nx) * in_ny * 3);
  for (int yy = 0; yy < in_ny; ++yy) {
    const std::uint8_t* row = src + static_cast<std::size_t>(yy) * in_nx * 3;
    std::uint8_t* dst = out.data() + static_cast<std::size_t>(yy) * out_nx * 3;
    for (int xx = 0; xx < out_nx; ++xx) {
      const int xmin = bounds[static_cast<std::size_t>(xx) * 2];
      const int xcnt = bounds[static_cast<std::size_t>(xx) * 2 + 1];
      const std::int32_t* k = &w[static_cast<std::size_t>(xx) * ksize];
      const std::uint8_t* p = row + static_cast<std::size_t>(xmin) * 3;
      std::int32_t s0 = 1 << (kPrecisionBits - 1), s1 = s0, s2 = s0;
      for (int x = 0; x < xcnt; ++x) {
        s0 += p[0] * k[x];
        s1 += p[1] * k[x];
        s2 += p[2] * k[x];
        p += 3;
      }
      dst[xx * 3 + 0] = Clip8(s0 >> kPrecisionBits);
      dst[xx * 3 + 1] = Clip8(s1 >> kPrecisionBits);
      dst[xx * 3 + 2] = Clip8(s2 >> kPrecisionBits);
    }
  }
  return out;
}

std::vector<std::uint8_t> Vertical(const std::uint8_t* src, int in_nx,
                                   int out_ny, int ksize,
                                   const std::vector<int>& bounds,
                                   const std::vector<std::int32_t>& w) {
  const std::size_t row_elems = static_cast<std::size_t>(in_nx) * 3;
  std::vector<std::uint8_t> out(row_elems * out_ny);
  std::vector<std::int32_t> acc(row_elems);
  for (int yy = 0; yy < out_ny; ++yy) {
    const int ymin = bounds[static_cast<std::size_t>(yy) * 2];
    const int ycnt = bounds[static_cast<std::size_t>(yy) * 2 + 1];
    const std::int32_t* k = &w[static_cast<std::size_t>(yy) * ksize];
    std::fill(acc.begin(), acc.end(), 1 << (kPrecisionBits - 1));
    for (int y = 0; y < ycnt; ++y) {
      const std::uint8_t* row = src + (static_cast<std::size_t>(ymin) + y) * row_elems;
      const std::int32_t kw = k[y];
      for (std::size_t i = 0; i < row_elems; ++i) acc[i] += row[i] * kw;
    }
    std::uint8_t* dst = out.data() + static_cast<std::size_t>(yy) * row_elems;
    for (std::size_t i = 0; i < row_elems; ++i)
      dst[i] = Clip8(acc[i] >> kPrecisionBits);
  }
  return out;
}

}  // namespace

Size TargetSize(std::uint32_t width, std::uint32_t height) {
  if (width == 0 || height == 0)
    throw std::invalid_argument("image has no pixels");
  int w = static_cast<int>(width);
  int h = static_cast<int>(height);
  const double ratio = static_cast<double>(std::max(w, h)) / kLongestEdge;
  if (ratio > 1.0) {
    w = static_cast<int>(std::floor(w / ratio));
    h = static_cast<int>(std::floor(h / ratio));
    if (w <= 0 || h <= 0)
      throw std::invalid_argument("image dimensions must be positive after resizing");
  }
  const int align = static_cast<int>(kAlign);
  const int longest = std::min(static_cast<int>(kLongestEdge), std::max(w, h));
  const float scale = std::min(static_cast<float>(longest) / w,
                               static_cast<float>(longest) / h);
  auto ceil_by = [align](float x) {
    return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align;
  };
  auto floor_by = [align](float x) {
    return static_cast<int>(std::floor(x / static_cast<float>(align))) * align;
  };
  int w_bar = ceil_by(w * scale);
  int h_bar = ceil_by(h * scale);
  const int max_pixels = static_cast<int>(kMaxMergedTokens * kAlign * kAlign);
  if (h_bar * w_bar > max_pixels) {
    const float beta = std::sqrt(static_cast<float>(h) * w / max_pixels);
    h_bar = std::max(align, floor_by(h / beta));
    w_bar = std::max(align, floor_by(w / beta));
  }
  return {static_cast<std::uint32_t>(w_bar), static_cast<std::uint32_t>(h_bar)};
}

core::Image ResizeBicubic(const core::Image& image, std::uint32_t width,
                          std::uint32_t height) {
  if (image.pixels.size() !=
      static_cast<std::size_t>(image.width) * image.height * 3)
    throw std::invalid_argument("image is not RGB8");
  core::Image out;
  out.width = width;
  out.height = height;
  const bool horiz = width != image.width;
  const bool vert = height != image.height;
  const int sw = static_cast<int>(image.width), sh = static_cast<int>(image.height);
  const int tw = static_cast<int>(width), th = static_cast<int>(height);
  std::vector<int> bh, bv;
  std::vector<std::int32_t> wh, wv;
  int kh = 0, kv = 0;
  if (horiz) kh = Weights(sw, tw, &bh, &wh);
  if (vert) kv = Weights(sh, th, &bv, &wv);
  if (horiz && vert) {
    auto tmp = Horizontal(image.pixels.data(), sw, sh, tw, kh, bh, wh);
    out.pixels = Vertical(tmp.data(), tw, th, kv, bv, wv);
  } else if (horiz) {
    out.pixels = Horizontal(image.pixels.data(), sw, sh, tw, kh, bh, wh);
  } else if (vert) {
    out.pixels = Vertical(image.pixels.data(), sw, th, kv, bv, wv);
  } else {
    out.pixels = image.pixels;
  }
  return out;
}

Preprocessed Preprocess(const core::Image& image) {
  const Size size = TargetSize(image.width, image.height);
  const core::Image resized = ResizeBicubic(image, size.width, size.height);
  Preprocessed out;
  out.width = size.width;
  out.height = size.height;
  out.cols = size.width / kAlign;
  out.rows = size.height / kAlign;
  const std::size_t plane = static_cast<std::size_t>(size.width) * size.height;
  out.chw.resize(plane * 3);
  for (std::size_t i = 0; i < plane; ++i)
    for (int c = 0; c < 3; ++c)
      out.chw[c * plane + i] =
          (static_cast<float>(resized.pixels[i * 3 + c]) / 255.0F - kMean[c]) /
          kStd[c];
  return out;
}

}  // namespace mbufo::models::nemochonk::vision
