#pragma once
// Qwen3-Embedding (decoder-only, causal, last-token pooled) on the NPU engine
// base. Program per layer: RMSNorm -> q/k/v Linear -> per-head QK RMSNorm ->
// RoPE -> causal GQA flash attention -> o Linear (+residual)
// -> RMSNorm -> gate/up Linear -> SwiGLU -> down Linear (+residual); then the
// final RMSNorm and a last-row pool. The returned vector is not L2-normalized
// (the caller does that on the 1024-vector). Supported geometry: hidden 1024
// (Qwen3-Embedding-0.6B), head_dim 128, heads 16 or 32, kv_heads 8.

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "src/core/compute/npu/engine/npu_engine.hpp"
#include "src/core/gguf_reader.hpp"

namespace mbufo::core::npu::engine {

class Qwen3EmbeddingEngine final : public NpuEncoderEngine {
public:
  /// Reads (and dequantizes to fp32) every tensor from the GGUF; `reader` need
  /// not outlive the constructor.
  Qwen3EmbeddingEngine(INpuRuntime* runtime, const NpuOpLibrary* library,
                       const core::GgufReader& reader,
                       PlacementPolicy policy = PlacementPolicy::kNpuOnly,
                       std::optional<std::pair<std::uint32_t, std::uint32_t>>
                           no_yes_ids = std::nullopt);

  [[nodiscard]] bool valid() const noexcept { return error_.empty(); }
  [[nodiscard]] const std::string& load_error() const noexcept {
    return error_;
  }

  [[nodiscard]] ModelSpec Describe() const override;
  [[nodiscard]] bool BuildProgram(ProgramBuilder& builder,
                                  std::string* error) override;
  [[nodiscard]] const IWeightSource* Weights() const override {
    return &source_;
  }
  [[nodiscard]] bool WarmupInputs(WarmupRequest* out) const override;

  [[nodiscard]] Pooling PoolingMode() const override { return Pooling::kLast; }
  [[nodiscard]] std::string InputBuffer() const override { return "tokens"; }
  [[nodiscard]] std::string OutputBuffer() const override { return "emb"; }
  [[nodiscard]] bool is_reranker() const noexcept { return reranker_; }

private:
  class Source final : public IWeightSource {
  public:
    bool Find(std::string_view name, WeightView* out) const override;
    std::map<std::string, std::vector<float>, std::less<>> data;
    std::map<std::string, WeightView, std::less<>> table;
  };
  bool Bind(const core::GgufReader& r, const std::string& name,
            const std::string& gguf);

  std::size_t layers_{0}, hidden_{0}, heads_{0}, kv_heads_{0}, head_dim_{0},
      inter_{0};
  double eps_{1e-6}, rope_theta_{1e6};
  bool reranker_{false};
  std::string error_;
  Source source_;
};

}  // namespace mbufo::core::npu::engine