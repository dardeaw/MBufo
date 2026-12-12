#include "src/core/compute/npu/engine/npu_ppocr.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>

namespace mbufo::core::npu::engine {
namespace {

bool Fail(std::string* e, const std::string& m) {
  if (e != nullptr) *e = m;
  return false;
}

double NowMs() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

/// cv2.resize INTER_LINEAR (half-pixel centres, no anti-aliasing) of a sub-rectangle of an RGB8 image, written as
/// BGR planes (NCHW, 3 x h x w) normalised as (v/255 - mean[c]) / std[c] per BGR channel.
void ResizeNormalize(const Image& img, std::size_t x0, std::size_t y0, std::size_t cw, std::size_t ch, std::size_t w,
                     std::size_t h, const float mean[3], const float stdv[3], std::vector<float>* out) {
  out->assign(3 * h * w, 0.0F);
  const float sx = static_cast<float>(cw) / static_cast<float>(w), sy = static_cast<float>(ch) / static_cast<float>(h);
  for (std::size_t y = 0; y < h; ++y) {
    float fy = (static_cast<float>(y) + 0.5F) * sy - 0.5F;
    fy = std::max(fy, 0.0F);
    std::size_t iy = std::min<std::size_t>(static_cast<std::size_t>(fy), ch - 1);
    const std::size_t iy1 = std::min(iy + 1, ch - 1);
    const float wy = fy - static_cast<float>(iy);
    for (std::size_t x = 0; x < w; ++x) {
      float fx = (static_cast<float>(x) + 0.5F) * sx - 0.5F;
      fx = std::max(fx, 0.0F);
      std::size_t ix = std::min<std::size_t>(static_cast<std::size_t>(fx), cw - 1);
      const std::size_t ix1 = std::min(ix + 1, cw - 1);
      const float wx = fx - static_cast<float>(ix);
      for (int c = 0; c < 3; ++c) {
        auto px = [&](std::size_t yy, std::size_t xx) {
          return static_cast<float>(img.pixels[((y0 + yy) * img.width + (x0 + xx)) * 3 + static_cast<std::size_t>(2 - c)]);  // RGB -> BGR
        };
        const float v = (px(iy, ix) * (1 - wx) + px(iy, ix1) * wx) * (1 - wy) + (px(iy1, ix) * (1 - wx) + px(iy1, ix1) * wx) * wy;
        (*out)[(static_cast<std::size_t>(c) * h + y) * w + x] = (v / 255.0F - mean[c]) / stdv[c];
      }
    }
  }
}

}  // namespace

std::unique_ptr<PpOcrEngine> PpOcrEngine::Load(const std::string& det_dir, const std::string& rec_dir, const NpuOpLibrary* lib,
                                               PpOcrOptions opt, std::string* error) {
  auto det = PaddleGraph::Load(det_dir, error);
  if (!det) return nullptr;
  auto rec = PaddleGraph::Load(rec_dir, error);
  if (!rec) return nullptr;
  std::ifstream dict(rec_dir + "/dict.txt");
  if (!dict) { Fail(error, "missing " + rec_dir + "/dict.txt (recogniser character list)"); return nullptr; }
  auto e = std::unique_ptr<PpOcrEngine>(new PpOcrEngine());
  e->opt_ = opt;
  e->chars_.push_back("");  // CTC blank
  for (std::string line; std::getline(dict, line);) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    e->chars_.push_back(line);
  }
  e->chars_.push_back(" ");
  e->det_ = std::make_unique<PaddleGraphRunner>(det, lib, opt.det_run);
  e->rec_ = std::make_unique<PaddleGraphRunner>(rec, lib, opt.rec_run);
  return e;
}

bool PpOcrEngine::Detect(const Image& img, std::vector<Line>* boxes, std::string* error) {
  boxes->clear();
  if (img.width == 0 || img.height == 0) return Fail(error, "empty image");
  const float ratio = std::min(1.0F, static_cast<float>(opt_.det_max_side) / static_cast<float>(std::max(img.width, img.height)));
  const std::size_t w = std::max<std::size_t>(32, static_cast<std::size_t>(std::lround(img.width * ratio / 32.0)) * 32);
  const std::size_t h = std::max<std::size_t>(32, static_cast<std::size_t>(std::lround(img.height * ratio / 32.0)) * 32);
  static const float kMean[3] = {0.485F, 0.456F, 0.406F}, kStd[3] = {0.229F, 0.224F, 0.225F};
  PaddleTensor in;
  in.shape = {1, 3, static_cast<std::int64_t>(h), static_cast<std::int64_t>(w)};
  ResizeNormalize(img, 0, 0, img.width, img.height, w, h, kMean, kStd, &in.data);
  std::vector<PaddleTensor> out;
  if (!det_->Run(in, &out, error)) return false;
  if (out.empty() || out[0].data.size() != h * w) return Fail(error, "detector output is not [1,1,H,W]");
  const std::vector<float>& prob = out[0].data;

  // binarise + 8-connected components -> axis-aligned boxes
  std::vector<std::uint8_t> seen(h * w, 0);
  std::vector<std::size_t> stack;
  const float sx = static_cast<float>(img.width) / static_cast<float>(w), sy = static_cast<float>(img.height) / static_cast<float>(h);
  for (std::size_t start = 0; start < h * w; ++start) {
    if (seen[start] != 0 || prob[start] <= opt_.det_thresh) continue;
    std::size_t minx = w, miny = h, maxx = 0, maxy = 0, count = 0;
    double sum = 0;
    stack.assign(1, start);
    seen[start] = 1;
    while (!stack.empty()) {
      const std::size_t p = stack.back();
      stack.pop_back();
      const std::size_t py = p / w, px = p % w;
      minx = std::min(minx, px); maxx = std::max(maxx, px);
      miny = std::min(miny, py); maxy = std::max(maxy, py);
      sum += prob[p];
      ++count;
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          const long ny = static_cast<long>(py) + dy, nx = static_cast<long>(px) + dx;
          if (ny < 0 || nx < 0 || ny >= static_cast<long>(h) || nx >= static_cast<long>(w)) continue;
          const std::size_t q = static_cast<std::size_t>(ny) * w + static_cast<std::size_t>(nx);
          if (seen[q] == 0 && prob[q] > opt_.det_thresh) { seen[q] = 1; stack.push_back(q); }
        }
    }
    const float score = static_cast<float>(sum / static_cast<double>(count));
    const float bw = static_cast<float>(maxx - minx + 1), bh = static_cast<float>(maxy - miny + 1);
    if (score < opt_.box_thresh || std::min(bw, bh) < static_cast<float>(opt_.min_box_side)) continue;
    const float d = bw * bh * opt_.unclip_ratio / (2.0F * (bw + bh));  // DB un-clip distance
    Line l;
    l.x0 = std::max(0.0F, (static_cast<float>(minx) - d) * sx);
    l.y0 = std::max(0.0F, (static_cast<float>(miny) - d) * sy);
    l.x1 = std::min(static_cast<float>(img.width), (static_cast<float>(maxx + 1) + d) * sx);
    l.y1 = std::min(static_cast<float>(img.height), (static_cast<float>(maxy + 1) + d) * sy);
    l.det_score = score;
    if (l.x1 - l.x0 >= 2 && l.y1 - l.y0 >= 2) boxes->push_back(l);
  }
  std::sort(boxes->begin(), boxes->end(), [](const Line& a, const Line& b) {
    const float ha = a.y1 - a.y0;
    return std::fabs(a.y0 - b.y0) < ha * 0.5F ? a.x0 < b.x0 : a.y0 < b.y0;
  });
  return true;
}

bool PpOcrEngine::RecognizeLine(const Image& line, std::string* text, std::string* error) {
  text->clear();
  if (line.width == 0 || line.height == 0) return Fail(error, "empty line image");
  const std::size_t w = std::clamp<std::size_t>(static_cast<std::size_t>(std::ceil(48.0 * line.width / line.height)), 16, 3200);
  static const float kMean[3] = {0.5F, 0.5F, 0.5F}, kStd[3] = {0.5F, 0.5F, 0.5F};
  PaddleTensor in;
  in.shape = {1, 3, 48, static_cast<std::int64_t>(w)};
  ResizeNormalize(line, 0, 0, line.width, line.height, w, 48, kMean, kStd, &in.data);
  std::vector<PaddleTensor> out;
  if (!rec_->Run(in, &out, error)) return false;
  if (out.empty() || out[0].shape.size() != 3) return Fail(error, "recogniser output is not [1,T,classes]");
  const std::size_t T = static_cast<std::size_t>(out[0].shape[1]), C = static_cast<std::size_t>(out[0].shape[2]);
  if (C != chars_.size()) return Fail(error, "dictionary size " + std::to_string(chars_.size()) + " does not match " + std::to_string(C) + " classes");
  std::size_t last = 0;
  for (std::size_t t = 0; t < T; ++t) {
    const float* p = out[0].data.data() + t * C;
    const std::size_t idx = static_cast<std::size_t>(std::max_element(p, p + C) - p);
    if (idx != 0 && idx != last) *text += chars_[idx];
    last = idx;
  }
  return true;
}

bool PpOcrEngine::RecognizePage(const Image& img, PageResult* out, std::string* error) {
  out->lines.clear();
  const double t0 = NowMs();
  if (!Detect(img, &out->lines, error)) return false;
  const double t1 = NowMs();
  for (auto& l : out->lines) {
    const std::size_t x0 = static_cast<std::size_t>(l.x0), y0 = static_cast<std::size_t>(l.y0);
    const std::size_t x1 = std::min<std::size_t>(img.width, static_cast<std::size_t>(std::ceil(l.x1))), y1 = std::min<std::size_t>(img.height, static_cast<std::size_t>(std::ceil(l.y1)));
    Image crop;
    crop.width = static_cast<std::uint32_t>(x1 - x0);
    crop.height = static_cast<std::uint32_t>(y1 - y0);
    crop.pixels.resize(static_cast<std::size_t>(crop.width) * crop.height * 3);
    for (std::size_t y = 0; y < crop.height; ++y)
      std::copy_n(&img.pixels[((y0 + y) * img.width + x0) * 3], static_cast<std::size_t>(crop.width) * 3, &crop.pixels[y * crop.width * 3]);
    if (!RecognizeLine(crop, &l.text, error)) return false;
  }
  out->det_ms = t1 - t0;
  out->rec_ms = NowMs() - t1;
  return true;
}

}  // namespace mbufo::core::npu::engine
