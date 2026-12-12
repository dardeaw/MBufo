// PP-OCRv5 on the frozen npu_vision_v1 set: npu_ppocr_eval <rec|pages> <testset> <det_dir> <rec_dir> [limit]
// rec   : the 300 line crops, CER and exact-line count (FP32 Paddle reference: CER 1.49 %, exact 262/300)
// pages : the OCR pages, detection recall / precision (IoU >= 0.5) and page CER in reading order, times
// Env: NPU_ON=1 [NPU_CONV_PIXELS NPU_CONV_MACS NPU_MM_MACS] places layers on the NPU (see npu_paddle_graph_run).
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>

#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/npu_ppocr.hpp"
#include "src/core/json.hpp"

using namespace mbufo::core;
using namespace mbufo::core::npu::engine;

static std::vector<std::uint32_t> Utf8(const std::string& s, bool drop_space) {
  std::vector<std::uint32_t> out;
  for (std::size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    std::uint32_t cp;
    std::size_t n;
    if (c < 0x80) { cp = c; n = 1; } else if (c < 0xE0) { cp = c & 0x1F; n = 2; } else if (c < 0xF0) { cp = c & 0x0F; n = 3; } else { cp = c & 0x07; n = 4; }
    for (std::size_t k = 1; k < n && i + k < s.size(); ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    i += n;
    if (drop_space && (cp == ' ' || cp == 0x3000)) continue;
    out.push_back(cp);
  }
  return out;
}

static std::size_t Lev(const std::vector<std::uint32_t>& a, const std::vector<std::uint32_t>& b) {
  std::vector<std::size_t> d(b.size() + 1);
  for (std::size_t j = 0; j <= b.size(); ++j) d[j] = j;
  for (std::size_t i = 1; i <= a.size(); ++i) {
    std::size_t prev = d[0];
    d[0] = i;
    for (std::size_t j = 1; j <= b.size(); ++j) {
      const std::size_t cur = d[j];
      d[j] = std::min({d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1] ? 1U : 0U)});
      prev = cur;
    }
  }
  return d[b.size()];
}

static std::string Slurp(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

static Image Load(const std::string& p) { return DecodeImage(ReadImageFile(p)); }

int main(int argc, char** argv) {
  if (argc < 5) { std::printf("usage: %s rec|pages testset det_dir rec_dir [limit]\n", argv[0]); return 2; }
  const std::string mode = argv[1], ts = argv[2];
  const std::size_t limit = argc > 5 ? std::strtoull(argv[5], nullptr, 10) : 1000000;
  std::string err;
  NpuOpLibrary lib;
  RegisterBuiltinOps(&lib);
  HrxNpuRuntime rt;
  PpOcrOptions opt;
  if (std::getenv("NPU_ON") != nullptr) {
    if (!rt.Init(&err)) { std::printf("NPU init: %s\n", err.c_str()); return 2; }
    for (PaddleRunOptions* r : {&opt.det_run, &opt.rec_run}) {
      r->runtime = &rt;
      if (const char* v = std::getenv("NPU_CONV_PIXELS")) r->npu_conv_max_pixels = std::strtoull(v, nullptr, 10);
      if (const char* v = std::getenv("NPU_CONV_MACS")) r->npu_conv_min_macs = std::strtoull(v, nullptr, 10);
      if (const char* v = std::getenv("NPU_MM_MACS")) r->npu_matmul_min_macs = std::strtoull(v, nullptr, 10);
    }
  }
  auto eng = PpOcrEngine::Load(argv[3], argv[4], &lib, opt, &err);
  if (!eng) { std::printf("load: %s\n", err.c_str()); return 2; }

  if (mode == "rec") {
    const auto labels = mbufo::json::parse(Slurp(ts + "/rec_lines/labels.json"));
    std::size_t errs = 0, total = 0, exact = 0, n = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (const auto& it : labels.items()) {
      if (n++ >= limit) break;
      std::string text;
      if (!eng->RecognizeLine(Load(ts + "/" + it.find("file")->str()), &text, &err)) { std::printf("rec: %s\n", err.c_str()); return 2; }
      const std::string gt = it.find("text")->str();
      const std::size_t e = Lev(Utf8(text, false), Utf8(gt, false));
      errs += e; total += Utf8(gt, false).size(); exact += text == gt;
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("rec_lines %zu: CER %.2f%% (%zu/%zu), exact %zu/%zu, %.1f s (%.1f ms/line)\n", n - (n > limit ? 1 : 0), 100.0 * errs / total, errs, total, exact, std::min(n, limit), s, 1000 * s / double(std::min(n, limit)));
    return 0;
  }
  const auto labels = mbufo::json::parse(Slurp(ts + "/ocr/labels.json"));
  std::size_t pages = 0, gt_boxes = 0, hit = 0, pred_boxes = 0, pred_ok = 0, errs = 0, total = 0;
  double det_ms = 0, rec_ms = 0;
  for (const auto& pg : labels.items()) {
    if (pages >= limit) break;
    const Image img = Load(ts + "/" + pg.find("file")->str());
    PpOcrEngine::PageResult res;
    if (!eng->RecognizePage(img, &res, &err)) { std::printf("page: %s\n", err.c_str()); return 2; }
    ++pages;
    det_ms += res.det_ms; rec_ms += res.rec_ms;
    std::string gt_text, pred_text;
    std::vector<std::array<float, 4>> g;
    std::vector<std::string> gt_lines;
    for (const auto& l : pg.find("lines")->items()) {
      gt_text += l.find("text")->str();
      gt_lines.push_back(l.find("text")->str());
      const auto& poly = l.find("poly")->items();
      float x0 = 1e9F, y0 = 1e9F, x1 = -1e9F, y1 = -1e9F;
      for (const auto& p : poly) { x0 = std::min(x0, float(p.items()[0].as_double())); x1 = std::max(x1, float(p.items()[0].as_double())); y0 = std::min(y0, float(p.items()[1].as_double())); y1 = std::max(y1, float(p.items()[1].as_double())); }
      g.push_back({x0, y0, x1, y1});
    }
    for (const auto& l : res.lines) pred_text += l.text;
    if (std::getenv("DUMP") != nullptr && pages <= 2) { std::printf("-- page %zu (%s): GT --\n%s\n-- PRED --\n", pages, pg.find("kind")->str().c_str(), gt_text.c_str()); for (const auto& l : res.lines) std::printf("[%.0f,%.0f,%.0f,%.0f] %s\n", l.x0, l.y0, l.x1, l.y1, l.text.c_str()); }
    auto iou = [](const std::array<float, 4>& a, const PpOcrEngine::Line& b) {
      const float iw = std::max(0.0F, std::min(a[2], b.x1) - std::max(a[0], b.x0)), ih = std::max(0.0F, std::min(a[3], b.y1) - std::max(a[1], b.y0));
      const float inter = iw * ih, uni = (a[2] - a[0]) * (a[3] - a[1]) + (b.x1 - b.x0) * (b.y1 - b.y0) - inter;
      return uni > 0 ? inter / uni : 0.0F;
    };
    gt_boxes += g.size();
    pred_boxes += res.lines.size();
    for (const auto& a : g) { bool ok = false; for (const auto& b : res.lines) ok = ok || iou(a, b) >= 0.5F; hit += ok; }
    for (const auto& b : res.lines) { bool ok = false; for (const auto& a : g) ok = ok || iou(a, b) >= 0.5F; pred_ok += ok; }
    std::size_t pe = 0, pt = 0;
    for (std::size_t gi = 0; gi < g.size(); ++gi) {
      float best = 0; const PpOcrEngine::Line* bl = nullptr;
      for (const auto& b : res.lines) { const float v = iou(g[gi], b); if (v > best) { best = v; bl = &b; } }
      const auto gu1 = Utf8(gt_lines[gi], true);
      pe += bl != nullptr && best >= 0.5F ? Lev(Utf8(bl->text, true), gu1) : gu1.size();
      pt += gu1.size();
    }
    const auto gu = Utf8(gt_text, true);
    errs += pe;
    total += pt;
    std::printf("  page %zu %-10s degrade %-10s gt %zu pred %zu boxes, CER %.1f%%\n", pages, pg.find("kind")->str().c_str(), pg.find("degrade") != nullptr && pg.find("degrade")->is_string() ? pg.find("degrade")->str().c_str() : "-", g.size(), res.lines.size(), 100.0 * pe / double(std::max<std::size_t>(1, pt)));
  }
  std::printf("pages %zu: det recall %.1f%% (%zu/%zu) precision %.1f%% (%zu/%zu); page CER %.2f%% (%zu/%zu); det %.0f ms rec %.0f ms per page\n", pages,
              100.0 * hit / double(gt_boxes), hit, gt_boxes, 100.0 * pred_ok / double(std::max<std::size_t>(1, pred_boxes)), pred_ok, pred_boxes,
              100.0 * errs / double(total), errs, total, det_ms / double(pages), rec_ms / double(pages));
  return 0;
}
