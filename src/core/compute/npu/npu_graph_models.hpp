#pragma once
// Model bindings for the NPU op-graph executor (npu_op_graph.hpp):
//   * NpuGraphBgeRuntime  - bge-m3 / bge-reranker-v2-m3 encoder (24L XLM-R)
//   * NpuQwen3Encoder     - Qwen3-Embedding-0.6B / Qwen3-Reranker-0.6B (28L)
//   * NpuGraphEmbGemma2   - EmbeddingGemma 2 (24L Gemma-style, sliding/full,
//   PLE)
// Compiled only when MBUFO_ENABLE_NPU=ON.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/compute/npu/npu_text_encoder.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/bge_m3/forward.hpp"
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::core::npu {

/// bge-m3 / bge-reranker encoder: one CLS row per text.
class NpuGraphBgeRuntime final : public NpuTextEncoder {
public:
  /// `weights` must outlive the runtime (zero-copy views into its F32 table).
  [[nodiscard]] bool Init(const models::bge_m3::BgeM3F32Weights& weights,
                          graph::LinearBackend backend, std::string* error);
  [[nodiscard]] std::size_t MaxTokens() const noexcept override {
    return models::bge_m3::kBgeM3HipMaxTokens;
  }

protected:
  [[nodiscard]] graph::Graph BuildGraph() const override {
    return graph::BuildBertClsGraph(cfg_);
  }
  [[nodiscard]] std::size_t HostCrossover() const noexcept override {
    return 12;
  }
  [[nodiscard]] bool ResidentWeights() const noexcept override { return true; }

private:
  graph::BertGraphConfig cfg_;
};

/// EmbeddingGemma 2 as a declarative graph (npu_op_graph.hpp
/// BuildEmbGemma2Graph) on the shared Q8 engine: one L2-normalized `out_dim`
/// embedding per text.
class NpuGraphEmbGemma2 final : public NpuTextEncoder {
public:
  /// `reader` (GGUF mmap) must outlive the runtime: weights are zero-copy
  /// views.
  [[nodiscard]] bool Init(const core::GgufReader& reader,
                          const models::embeddinggemma2::Config& cfg,
                          graph::LinearBackend backend, std::string* error);
  [[nodiscard]] std::size_t MaxTokens() const noexcept override {
    return models::embeddinggemma2::kMaxTokens;
  }

protected:
  [[nodiscard]] graph::Graph BuildGraph() const override {
    return graph::BuildEmbGemma2Graph(cfg_);
  }
  [[nodiscard]] std::size_t HostCrossover() const noexcept override {
    return 128;
  }
  /// ~1 GB of Q8 weights exhausts the NPU buffer pool (hrx_buffer_allocate).
  [[nodiscard]] bool ResidentWeights() const noexcept override { return false; }

private:
  graph::EmbGemma2GraphConfig cfg_;
};

/// Qwen3 dense encoder (causal GQA, QK-norm, RoPE, SwiGLU) from a Q8_0/F16/
/// BF16/F32 GGUF, in embedding (last-token pool + L2) or reranker (yes/no
/// logit) role.
class NpuQwen3Encoder final : public NpuTextEncoder {
public:
  enum class Role : std::uint8_t { kEmbedding, kReranker };

  [[nodiscard]] static std::unique_ptr<NpuQwen3Encoder> Load(
      const std::string& gguf_path, Role role, graph::LinearBackend backend,
      std::string* error);

  /// Token ids of `text` with the EOS the model was trained with.
  [[nodiscard]] bool EncodeText(std::string_view text, Ids* ids,
                                std::string* error) const;
  /// P(yes) that each document answers `query` (softmax over the yes/no logits
  /// at the last token of the Qwen3-Reranker prompt). Through `scheduler` when
  /// given.
  [[nodiscard]] bool Score(std::string_view query,
                           std::span<const std::string> documents,
                           std::string_view instruction,
                           std::vector<float>* scores, std::size_t* tokens,
                           double* ms, std::string* error,
                           NpuScheduler* scheduler = nullptr);
  /// The Qwen3-Reranker prompt for (query, document) as token ids.
  [[nodiscard]] Ids RenderPairIds(std::string_view query,
                                  std::string_view document,
                                  std::string_view instruction = {}) const;
  [[nodiscard]] std::pair<std::uint32_t, std::uint32_t> no_yes_ids() const noexcept {
    return {no_id_, yes_id_};
  }

  [[nodiscard]] Role role() const noexcept { return role_; }
  [[nodiscard]] std::size_t hidden() const noexcept { return cfg_.hidden; }
  [[nodiscard]] std::size_t MaxTokens() const noexcept override { return 4096; }
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }

protected:
  [[nodiscard]] graph::Graph BuildGraph() const override {
    return role_ == Role::kEmbedding
               ? graph::BuildQwen3EmbeddingGraph(cfg_)
               : graph::BuildQwen3RerankGraph(cfg_, {no_id_, yes_id_});
  }
  [[nodiscard]] std::size_t HostCrossover() const noexcept override {
    return role_ == Role::kEmbedding ? 24 : 0;
  }
  [[nodiscard]] bool ResidentWeights() const noexcept override { return true; }

private:
  NpuQwen3Encoder() = default;
  Role role_{Role::kEmbedding};
  graph::Qwen3GraphConfig cfg_;
  std::unique_ptr<core::GgufReader> reader_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::uint32_t yes_id_{0};
  std::uint32_t no_id_{0};
};

}  // namespace mbufo::core::npu
