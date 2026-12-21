#include "src/core/image_resize.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace mbufo::core {
namespace {

constexpr int kPrecisionBits = 32 - 8 - 2;

double Sinc(double v) {
  if (v == 0.0) return 1.0;
  const double pv = v * 3.141592653589793238462643383279502884;
  return std::sin(pv) / pv;
}

double Filter(ResizeFilter f, double x) {
  if (f == ResizeFilter::kLanczos) {
    if (-3.0 <= x && x < 3.0) return Sinc(x) * Sinc(x / 3.0);
    return 0.0;
  }
  if (x < 0.0) x = -x;
  if (f == ResizeFilter::kBilinear) return x < 1.0 ? 1.0 - x : 0.0;
  constexpr double a = -0.5;
  if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
  if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
  return 0.0;
}

double Support(ResizeFilter f) {
  switch (f) {
    case ResizeFilter::kBilinear: return 1.0;
    case ResizeFilter::kBicubic: return 2.0;
    case ResizeFilter::kLanczos: return 3.0;
  }
  return 2.0;
}

std::uint8_t Clip8(int v) {
  return v < 0 ? 0 : (v > 255 ? 255 : static_cast<std::uint8_t>(v));
}

// bounds[2*i] = first input pixel, bounds[2*i+1] = count.
int Weights(ResizeFilter f, int in_size, int out_size, std::vector<int>* bounds,
            std::vector<std::int32_t>* weights) {
  const double scale = static_cast<double>(in_size) / out_size;
  const double filterscale = std::max(scale, 1.0);
  const double support = Support(f) * filterscale;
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
      const double w = Filter(f, (x + xmin - center + 0.5) * ss);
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

Image ResizeRgb8(const Image& image, std::uint32_t width, std::uint32_t height,
                 ResizeFilter filter) {
  if (image.pixels.size() !=
      static_cast<std::size_t>(image.width) * image.height * 3)
    throw std::invalid_argument("image is not RGB8");
  if (width == 0 || height == 0 || width > 65536 || height > 65536)
    throw std::invalid_argument("resize target is out of range");
  Image out;
  out.width = width;
  out.height = height;
  const bool horiz = width != image.width;
  const bool vert = height != image.height;
  const int sw = static_cast<int>(image.width), sh = static_cast<int>(image.height);
  const int tw = static_cast<int>(width), th = static_cast<int>(height);
  std::vector<int> bh, bv;
  std::vector<std::int32_t> wh, wv;
  int kh = 0, kv = 0;
  if (horiz) kh = Weights(filter, sw, tw, &bh, &wh);
  if (vert) kv = Weights(filter, sh, th, &bv, &wv);
  if (horiz && vert) {
    const auto tmp = Horizontal(image.pixels.data(), sw, sh, tw, kh, bh, wh);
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

}  // namespace mbufo::core
