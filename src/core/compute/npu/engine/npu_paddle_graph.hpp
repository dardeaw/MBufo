#pragma once
// A Paddle PIR inference graph (graph.json + model.safetensors written by assets/e35_paddle_pir_export.py) run
// through the NPU engine's op library. The graph is the model's program: the runner walks its nodes, keeps every
// 4-D activation in the NHWC working layout of the shared conv kernels ([H*W, C] rows, npu_conv2d.hpp) and hands
// each node to an INpuOp from NpuOpLibrary (conv on the host or the NPU, depthwise and transposed conv, pooling,
// element-wise, concat, layer norm ...). Shape plumbing (reshape / transpose / slice / flatten / squeeze / stack)
// is metadata + one re-layout on the logical tensor. Used by PP-OCRv5 detection and recognition (and any other
// exported Paddle graph); a model class wraps one runner and adds its own pre/post-processing.

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "src/core/compute/npu/engine/npu_op.hpp"
#include "src/core/compute/npu/engine/npu_op_library.hpp"
#include "src/core/json.hpp"

namespace mbufo::core::npu::engine {

struct PaddleRef {
  enum class Kind : std::uint8_t { kVar, kParam, kConst };
  Kind kind{Kind::kVar};
  std::string name;         ///< variable or parameter name
  std::vector<double> num;  ///< constant payload
  bool scalar{false};       ///< constant was a bare number
};

struct PaddleNode {
  std::string op;
  std::vector<PaddleRef> in;
  std::vector<std::string> out;
  json::Value attrs;
  [[nodiscard]] double AttrNum(const char* k, double def = 0.0) const;
  [[nodiscard]] std::vector<double> AttrList(const char* k) const;
  [[nodiscard]] std::string AttrStr(const char* k) const;
  [[nodiscard]] bool AttrBool(const char* k, bool def = false) const;
};

struct PaddleParam {
  std::vector<std::int64_t> shape;
  std::vector<float> data;
};

/// The immutable model: nodes in execution order and the fp32 parameters.
class PaddleGraph {
public:
  [[nodiscard]] static std::shared_ptr<const PaddleGraph> Load(const std::string& dir, std::string* error);
  std::vector<PaddleNode> nodes;
  std::map<std::string, PaddleParam> params;
};

/// A logical tensor: row-major, NCHW for 4-D.
struct PaddleTensor {
  std::vector<std::int64_t> shape;
  std::vector<float> data;
};

struct PaddleRunOptions {
  INpuRuntime* runtime{nullptr};          ///< null = host only
  std::size_t npu_conv_max_pixels{0};     ///< dense conv layers with at most this many output pixels go to the NPU (0 = none)
  std::size_t npu_conv_min_macs{1u << 22};///< ... and at least this many multiply-adds per output pixel * pixels
  std::size_t npu_matmul_min_macs{0};     ///< weight matmuls (M*K*N multiply-adds) at least this big run on the NPU (0 = host)
  std::size_t npu_attention_min_tokens{0};///< sdpa nodes with at least this many tokens use the device flash kernel (0 = host)
  bool profile{false};
};

class PaddleGraphRunner final : public IWeightSource, public ITensorStore {
public:
  PaddleGraphRunner(std::shared_ptr<const PaddleGraph> graph, const NpuOpLibrary* lib, PaddleRunOptions opt = {});

  /// Runs the graph on one image batch of 1 (input NCHW, fp32).
  [[nodiscard]] bool Run(const PaddleTensor& input, std::vector<PaddleTensor>* outputs, std::string* error);

  /// Wall time per op name (and device) of all runs since construction (needs opt.profile).
  [[nodiscard]] const std::map<std::string, double>& profile_ms() const { return profile_ms_; }
  void ResetProfile() { profile_ms_.clear(); }

  [[nodiscard]] bool Find(std::string_view name, WeightView* out) const override;
  [[nodiscard]] NpuTensor* Get(const std::string& name) override;
  NpuTensor* Put(const std::string& name) override;

private:
  struct Val {
    NpuTensor t;
    std::vector<std::int64_t> shape;  ///< logical shape
    bool nhwc{false};                 ///< 4-D tensor stored as [H*W, C]
    bool ints{false};                 ///< a small integer vector (shape / stack results), in t.host
    std::vector<std::string> list;    ///< a `combine` of variables
  };
  struct Prepared {
    std::unique_ptr<INpuOp> op;
    OpSpec spec;
  };

  bool Exec(std::size_t index, std::string* error);
  Val* Var(const PaddleRef& r, std::string* error);
  Val* NewVar(const std::string& name);
  bool CallOp(std::size_t index, OpSpec spec, Device dev, std::size_t h, std::size_t w, std::string* error);
  static void Fix2d(Val* v);
  static void ToLogical(Val* v);
  static bool ToNhwc(Val* v);
  static std::vector<std::int64_t> ResolveShape(const std::vector<std::int64_t>& from, std::vector<double> to);

  std::shared_ptr<const PaddleGraph> graph_;
  const NpuOpLibrary* lib_;
  PaddleRunOptions opt_;
  std::unordered_map<std::string, Val> vals_;
  std::unordered_map<std::string, Val> param_vals_;
  std::unordered_map<std::string, std::vector<float>> transposed_;  ///< matmul weights as [N, K]
  std::unordered_map<std::string, std::pair<std::size_t, std::size_t>> synth_;  ///< "<param>#nk" -> (N, K) in transposed_
  std::map<std::tuple<std::size_t, std::size_t, std::size_t, int>, Prepared> cache_;
  std::unordered_map<std::string, std::size_t> last_use_;
  std::map<std::string, double> profile_ms_;
  std::vector<PaddleTensor> fetched_;
  const PaddleTensor* input_{nullptr};
  std::string prof_tag_;  ///< device suffix of the node being run (/npu), for the profile key
  std::unordered_map<std::string, std::vector<std::string>> combine_members_;
};

}  // namespace mbufo::core::npu::engine
