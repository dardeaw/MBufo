// Encoder-side runner interfaces: the embedding and reranking counterparts of
// TextModelRunner. A model kind that serves /v1/embeddings or /v1/reranking
// implements one of these. The batch entry point is the only one and is pure
// virtual: there is no per-text call and no ready-made loop to fall back on.
// Both calls may come from several threads at once, so that
// core::npu::NpuScheduler can put waiting requests into one batch; a runner
// that cannot do that locks inside. The owner waits for running calls before
// ReleaseAllDeviceMemory.
#ifndef MBUFO_CLI_SERVE_ENCODER_RUNNER_HPP_
#define MBUFO_CLI_SERVE_ENCODER_RUNNER_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/core/engine/device_memory_owner.hpp"

namespace mbufo::models::bge_m3 {
class EngineModel;
class EngineSession;
}  // namespace mbufo::models::bge_m3
namespace mbufo::models::bge_reranker {
class EngineModel;
class EngineSession;
}  // namespace mbufo::models::bge_reranker
namespace mbufo::models::embeddinggemma2 {
class EngineModel;
}
#ifdef MBUFO_ENABLE_NPU
namespace mbufo::core::npu {
class NpuQwen3Encoder;
}
#endif
namespace mbufo::hip {
class QwenGpuModel;
struct QwenExecutionPolicy;
}  // namespace mbufo::hip

namespace mbufo::server {

class EmbeddingRunner {
 public:
  virtual ~EmbeddingRunner() = default;
  /// Eject contract: default forwards to OwnedModel(). Pure-virtual hook
  /// keeps "cannot compile until compliant release is implemented".
  virtual const core::engine::DeviceMemoryOwner* OwnedModel() const = 0;
  virtual void ReleaseAllDeviceMemory() const {
    if (const auto* model = OwnedModel(); model != nullptr) {
      model->ReleaseAllDeviceMemory();
    }
  }
  [[nodiscard]] virtual std::string_view Kind() const noexcept = 0;
  /// One L2-normalized vector per text, in input order. All-or-nothing:
  /// nullopt always carries a human-readable reason in `error`.
  [[nodiscard]] virtual std::optional<std::vector<EmbeddingResult>> EmbedBatch(
      const std::vector<std::string>& texts, std::string* error) = 0;
};

class RerankRunner {
 public:
  virtual ~RerankRunner() = default;
  /// Eject contract: default forwards to OwnedModel() (see EmbeddingRunner).
  virtual const core::engine::DeviceMemoryOwner* OwnedModel() const = 0;
  virtual void ReleaseAllDeviceMemory() const {
    if (const auto* model = OwnedModel(); model != nullptr) {
      model->ReleaseAllDeviceMemory();
    }
  }
  [[nodiscard]] virtual std::string_view Kind() const noexcept = 0;
  /// One score per document, in input order (one query against N documents is
  /// the batch). nullopt carries a reason in `error`.
  [[nodiscard]] virtual std::optional<RerankResult> RerankBatch(
      const std::string& query, const std::vector<std::string>& documents,
      std::string* error) = 0;
};

#if defined(ENGINE_ENABLE_HIP)
using TokenizeFn = std::function<std::vector<std::uint32_t>(const std::string&)>;

/// EmbeddingGemma 2: one fused device forward over all texts.
[[nodiscard]] std::unique_ptr<EmbeddingRunner> MakeEmbeddingGemma2Runner(
    std::unique_ptr<models::embeddinggemma2::EngineModel> model);

/// bge-m3: one batched forward over all texts, padded on the GPU or stacked on
/// the NPU (`on_npu`). `configure` runs on the lazily created session.
[[nodiscard]] std::unique_ptr<EmbeddingRunner> MakeBgeM3EmbeddingRunner(
    std::unique_ptr<models::bge_m3::EngineModel> model, bool on_npu,
    std::function<void(models::bge_m3::EngineSession&)> configure);

/// Qwen3-Embedding on the shared Qwen weights (GPU).
[[nodiscard]] std::unique_ptr<EmbeddingRunner> MakeQwenEmbeddingRunner(
    std::shared_ptr<const hip::QwenGpuModel> model,
    hip::QwenExecutionPolicy policy, std::uint32_t embed_context,
    std::string model_id, TokenizeFn tokenize);

[[nodiscard]] std::unique_ptr<RerankRunner> MakeBgeRerankRunner(
    std::unique_ptr<models::bge_reranker::EngineModel> model,
    std::function<void(models::bge_reranker::EngineSession&)> configure);

[[nodiscard]] std::unique_ptr<RerankRunner> MakeQwenRerankRunner(
    std::shared_ptr<const hip::QwenGpuModel> model,
    hip::QwenExecutionPolicy policy, std::string* error);
#ifdef MBUFO_ENABLE_NPU
/// Qwen3-Embedding / Qwen3-Reranker on the NPU.
[[nodiscard]] std::unique_ptr<EmbeddingRunner> MakeNpuQwenEmbeddingRunner(
    std::unique_ptr<mbufo::core::npu::NpuQwen3Encoder> encoder);
[[nodiscard]] std::unique_ptr<RerankRunner> MakeNpuQwenRerankRunner(
    std::unique_ptr<mbufo::core::npu::NpuQwen3Encoder> encoder);
#endif
#endif

}  // namespace mbufo::server

#endif  // MBUFO_CLI_SERVE_ENCODER_RUNNER_HPP_
