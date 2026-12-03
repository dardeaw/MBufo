#pragma once
// bge-m3 / bge-reranker encoder on the NPU engine base: the first model written
// against npu/engine/. It declares a program (post-norm XLM-R, CLS output) and
// hands over its weights; everything else (placement, transfers, warm-up,
// lifecycle) is the base's.

#include <map>
#include <string>
#include <vector>

#include "src/core/compute/npu/engine/npu_engine.hpp"
#include "src/models/bge_m3/forward.hpp"
#include "src/models/bge_reranker/weights.hpp"

namespace mbufo::core::npu::engine {

class BgeM3Engine final : public NpuEncoderEngine {
public:
  /// `weights` must outlive the engine (zero-copy views).
  /// With `head` (bge-reranker) the program ends in dense + tanh + the output
  /// projection + sigmoid on the device: the pooled row's element 0 is the
  /// relevance score.
  BgeM3Engine(INpuRuntime* runtime, const NpuOpLibrary* library,
              const models::bge_m3::BgeM3F32Weights* weights,
              PlacementPolicy policy = PlacementPolicy::kNpuOnly,
              const models::bge_reranker::BgeRerankerHeadF32* head = nullptr);

  // NpuEngine
  [[nodiscard]] ModelSpec Describe() const override;
  [[nodiscard]] bool BuildProgram(ProgramBuilder& builder,
                                  std::string* error) override;
  [[nodiscard]] const IWeightSource* Weights() const override {
    return &source_;
  }
  [[nodiscard]] bool WarmupInputs(WarmupRequest* out) const override;

  // NpuEncoderEngine
  [[nodiscard]] Pooling PoolingMode() const override { return Pooling::kCls; }
  [[nodiscard]] std::string InputBuffer() const override { return "tokens"; }
  [[nodiscard]] std::string OutputBuffer() const override { return "cls"; }

private:
  class Source final : public IWeightSource {
  public:
    bool Find(std::string_view name, WeightView* out) const override;
    std::map<std::string, WeightView, std::less<>> table;
  };
  const models::bge_m3::BgeM3F32Weights* w_;
  const models::bge_reranker::BgeRerankerHeadF32* head_;
  std::vector<float> out_w_pad_,
      out_b_pad_;  ///< the 1-wide projection as 1024 wide
  Source source_;
};

}  // namespace mbufo::core::npu::engine
