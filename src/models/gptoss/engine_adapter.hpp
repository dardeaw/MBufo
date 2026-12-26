#ifndef MBUFO_MODELS_GPTOSS_ENGINE_ADAPTER_HPP_
#define MBUFO_MODELS_GPTOSS_ENGINE_ADAPTER_HPP_

// GPT-OSS adapter: exposes the gptoss::Model/Session through the L0/L1
// engine abstraction (EngineModel / SpeculativeSession).
//
// The adapter only forwards; gptoss::Model/Session semantics are unchanged
// (no gptoss engine-body edits). GPT-OSS has no speculative machinery, so
// SupportsSpeculative() is false and DecodeStep is the plain greedy
// single-token fallback (sample current logits, Evaluate it).

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/engine_batch.hpp"
#include "src/models/gptoss/engine.hpp"

namespace mbufo::models::gptoss {

class GptossEngineSession final : public core::engine::SpeculativeSession,
                                  public core::engine::SnapshotCapable {
 public:
  GptossEngineSession(std::shared_ptr<Model> model,
                      std::unique_ptr<Session> inner);

  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr) override;
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr) override;
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos,
                             std::string* error_msg = nullptr) override;
  [[nodiscard]] std::span<const float> Logits() const noexcept override;
  [[nodiscard]] std::uint32_t Length() const noexcept override;
  [[nodiscard]] std::int32_t SampleGreedy() override;

  // SnapshotCapable: forwards Session::{SnapshotPayloadBytes, WriteSnapshot, RestoreFromPayload}.
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const override;
  [[nodiscard]] bool Snapshot(std::span<std::uint8_t> destination, std::string* error_msg = nullptr) const override;
  [[nodiscard]] bool RestoreSnapshot(std::span<const std::uint8_t> payload, std::string* error_msg = nullptr) override;

  [[nodiscard]] bool SupportsSpeculative() const noexcept override {
    return false;
  }
  [[nodiscard]] bool DecodeStep(std::uint32_t max_draft_tokens,
                                core::engine::DecodeOutcome* outcome,
                                std::string* error_msg = nullptr) override;

  // L0-external gptoss pass-throughs (unchanged gptoss semantics).
  [[nodiscard]] std::string Decode(
      std::span<const std::int32_t> tokens) const;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;

 private:
  std::shared_ptr<Model> model_;
  std::unique_ptr<Session> inner_;
};

class GptossEngineModel final : public core::engine::EngineModel, public core::engine::MoeCapable, public core::engine::AttentionCapable {
 public:
  [[nodiscard]] static std::shared_ptr<GptossEngineModel> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);
  [[nodiscard]] static std::shared_ptr<GptossEngineModel> Load(
      const std::string& model_path, std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<core::engine::EngineSession> CreateSession(
      std::string* error_msg = nullptr) override;

  [[nodiscard]] std::vector<std::int32_t> Tokenize(
      std::string_view text, bool add_bos) const override;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept override;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept override;
  [[nodiscard]] std::size_t ResidentBytes() const noexcept override;
  [[nodiscard]] std::string ModelName() const override;
  [[nodiscard]] core::engine::AttentionGeometry AttentionGeometryInfo() const override;
  [[nodiscard]] core::engine::AttentionKernelInfo AttentionKernelsInfo() const override;
  [[nodiscard]] core::engine::ContinuationDeclaration Continuation() const override;
  [[nodiscard]] core::engine::MoeGeometry MoeGeometryInfo() const override;
  [[nodiscard]] core::engine::MoeKernelInfo MoeKernelsInfo() const override;

  // L0-external gptoss pass-throughs (unchanged gptoss semantics).
  [[nodiscard]] std::string Decode(
      std::span<const std::int32_t> tokens) const;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] const std::shared_ptr<Model>& inner() const noexcept {
    return model_;
  }

 private:
  explicit GptossEngineModel(std::shared_ptr<Model> model);

  std::shared_ptr<Model> model_;
};

/// The MoE and Attention contract declarations of a loaded model (also what mbufo serve checks when it loads one).
[[nodiscard]] core::engine::MoeGeometry DescribeMoeGeometry(const Model& model);
[[nodiscard]] core::engine::MoeKernelInfo DescribeMoeKernels();
[[nodiscard]] core::engine::AttentionGeometry DescribeAttentionGeometry(const Model& model);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeKvSupport();

}  // namespace mbufo::models::gptoss

#endif  // MBUFO_MODELS_GPTOSS_ENGINE_ADAPTER_HPP_
