#pragma once
// PP-OCRv5 (server) text detection + recognition on the NPU engine layer: two PaddleGraphRunner instances (DB
// detector, SVTR/CTC recogniser) plus the model-specific glue the graphs do not contain: image pre-processing,
// DB post-processing (binarise, connected components, box un-clip), line crops, CTC greedy decoding.
// Weights/graphs: assets/e35_paddle_pir_export.py output directories (+ dict.txt from the recogniser config).
//
// Limits (documented, not hidden): boxes are axis-aligned rectangles (no rotated text / perspective crop), the
// recogniser sees one line at a time.

#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/engine/npu_op_library.hpp"
#include "src/core/compute/npu/engine/npu_paddle_graph.hpp"
#include "src/core/image.hpp"

namespace mbufo::core::npu::engine {

struct PpOcrOptions {
  PaddleRunOptions det_run;
  PaddleRunOptions rec_run;
  int det_max_side{960};       ///< longer side limit of the detector input (multiples of 32)
  float det_thresh{0.3F};      ///< probability map binarisation
  float box_thresh{0.6F};      ///< minimum mean probability of a box
  float unclip_ratio{1.5F};    ///< DB box expansion
  std::size_t min_box_side{3};
};

class PpOcrEngine {
public:
  struct Line {
    float x0{0}, y0{0}, x1{0}, y1{0};  ///< box in source-image pixels
    float det_score{0};
    std::string text;
  };
  struct PageResult {
    std::vector<Line> lines;  ///< reading order: top to bottom, then left to right
    double det_ms{0}, rec_ms{0};
  };

  [[nodiscard]] static std::unique_ptr<PpOcrEngine> Load(const std::string& det_dir, const std::string& rec_dir,
                                                         const NpuOpLibrary* lib, PpOcrOptions opt, std::string* error);

  [[nodiscard]] bool Detect(const Image& img, std::vector<Line>* boxes, std::string* error);
  /// Recognises one text-line image (any size; scaled to height 48).
  [[nodiscard]] bool RecognizeLine(const Image& line, std::string* text, std::string* error);
  [[nodiscard]] bool RecognizePage(const Image& img, PageResult* out, std::string* error);

  [[nodiscard]] PaddleGraphRunner& detector() { return *det_; }
  [[nodiscard]] PaddleGraphRunner& recogniser() { return *rec_; }

private:
  PpOcrOptions opt_;
  std::unique_ptr<PaddleGraphRunner> det_, rec_;
  std::vector<std::string> chars_;  ///< CTC classes: blank, dictionary, space
};

}  // namespace mbufo::core::npu::engine
