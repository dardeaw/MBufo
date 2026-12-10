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
#include <span>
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

  /// Text-encoder construction from a (sharded) safetensors directory
  /// (Qwen3-4B of Z-Image / FLUX.2: hidden 2560, inter 9728, 32/8 heads of 128).
  /// Widths that are not multiples of 1024 are zero-padded (hidden 2560 -> 3072,
  /// inter 9728 -> 10240); the norm weights carry sqrt(hidden / hidden_pad) so
  /// the padded RMSNorm equals the true one. The program runs the first `layers`
  /// layers and returns every row of the raw hidden state (T x hidden_pad; the
  /// caller keeps the first `hidden` columns): `Encode` output is T * hidden_pad.
  struct SafetensorsConfig {
    std::string dir;
    std::size_t layers{36}, hidden{2560}, inter{9728}, heads{32}, kv_heads{8},
        head_dim{128};
    double eps{1e-6}, rope_theta{1e6};
    /// Post-layer snapshots (0-based layer indices, raw hidden state) returned
    /// by `EncodeTaps`; when set, `layers` is raised to max(taps) + 1.
    std::vector<std::size_t> taps;
    /// Tensor-name prefix of the transformer ("model." for a plain Qwen3 checkpoint,
    /// "thinker.model." for Qwen3-ASR, "talker.model." for the TTS talker).
    std::string prefix{"model."};
    /// Decoder construction: keep the final norm (`out_norm.w`) and leave the
    /// snapshot/row-output mode off; then EnableDecoder() + Load() as for the GGUF path.
    bool decoder{false};
  };
  /// Runs the program once and returns the requested snapshots, each
  /// T x hidden (the zero padding columns dropped), in `taps` order.
  [[nodiscard]] bool EncodeTaps(std::span<const std::uint32_t> ids,
                                std::vector<std::vector<float>>* out,
                                std::string* error);
  Qwen3EmbeddingEngine(INpuRuntime* runtime, const NpuOpLibrary* library,
                       const SafetensorsConfig& config,
                       PlacementPolicy policy = PlacementPolicy::kNpuOnly);
  [[nodiscard]] std::size_t hidden_pad() const noexcept { return hidden_pad_; }

  /// Decoder mode (call before Load): the program keeps a device KV cache of
  /// `max_context` rows per layer and ends in the (tied or separate) LM head;
  /// `Step` then prefills (pos0 == 0) or decodes one token (pos0 = tokens so
  /// far). The LM head rows are padded to a multiple of 256 with zeros.
  /// `layers` > 0 keeps only the first layers (a mechanism test or a
  /// memory-bounded run: the device allows about 700 MiB of buffers per
  /// process, which the 28 layers of the 0.6B model plus the LM head exceed).
  void EnableDecoder(std::size_t max_context, std::size_t layers = 0);
  [[nodiscard]] bool Step(std::span<const std::uint32_t> ids, std::size_t pos0,
                          std::vector<float>* logits, std::string* error);
  /// The same step, with the next token chosen by the device argmax kernel
  /// (greedy sampling).
  [[nodiscard]] bool StepToken(std::span<const std::uint32_t> ids,
                               std::size_t pos0, std::uint32_t* token,
                               std::vector<float>* logits, std::string* error);
  /// One decoder step whose next token is drawn on the device-side top-64:
  /// the vocabulary scan (the O(vocab) part) runs on the NPU, the temperature /
  /// top-p / draw over the 64 candidates is the caller-side scheduling step.
  /// Requires `EnableTopK()` before Load.
  void EnableTopK() noexcept { topk_ = true; }
  struct SampleParams {
    float temperature{0.8f};
    std::size_t top_k{40};  ///< <= 64
    float top_p{0.95f};
    double uniform{0.5};  ///< a draw in [0, 1)
  };
  [[nodiscard]] bool StepSample(std::span<const std::uint32_t> ids,
                                std::size_t pos0, const SampleParams& p,
                                std::uint32_t* token, std::string* error);
  /// The pure selection over device top-64 candidates (descending values).
  [[nodiscard]] static std::uint32_t PickFromTopK(const std::uint32_t* idx,
                                                  const float* val,
                                                  std::size_t n,
                                                  const SampleParams& p);
  /// A step whose input rows are given directly (`n` x hidden_pad floats: audio
  /// or prompt embeddings) instead of token ids; same outputs as StepToken.
  [[nodiscard]] bool StepEmbeds(std::span<const float> rows, std::size_t n,
                                std::size_t pos0, std::uint32_t* token,
                                std::vector<float>* logits, std::string* error);
  /// After Load(): drops every host fp32 weight copy except the token embedding
  /// table (layer weights are packed into device buffers, the LM head too). Needs
  /// an all-NPU placement without weight streaming; the engine cannot be opened
  /// again afterwards. Returns the bytes freed (0 when refused).
  std::size_t ReleaseHostWeights();
  /// The embedding-table row of a token (hidden_pad floats).
  [[nodiscard]] bool TokenEmbedding(std::uint32_t id, float* out) const;
  [[nodiscard]] std::size_t vocab() const noexcept { return vocab_; }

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
      inter_{0}, hidden_pad_{0}, inter_pad_{0};
  bool tap_rows_{false};
  std::vector<std::size_t> taps_;
  double eps_{1e-6}, rope_theta_{1e6};
  bool reranker_{false};
  bool topk_{false};
  std::size_t max_context_{0}, vocab_{0};
  std::string error_;
  Source source_;
};

}  // namespace mbufo::core::npu::engine