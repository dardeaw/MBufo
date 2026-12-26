#ifndef MBUFO_MODELS_HY4_FLASH_ENGINE_HPP_
#define MBUFO_MODELS_HY4_FLASH_ENGINE_HPP_

// OOP Hy4-Flash / Hy4.1-Flash engine implementing MBufo L0/L1 contracts:
//   - EngineModel + AttentionCapable + MoeCapable + VisionCapable
//   - EngineModel::Continuation() (mandatory continuation_contract)
//   - SpeculativeSession (Sync via ClassifySyncPrefix, DecodeStep)
//   - Hybrid KV scheme (MLA/indexer + SWA ring + DFly2 KV/Index share)
//   - Mixed-batch AdvanceJoint & PrefillJointBatch
//   - Vocab padding guard (MaskPadding)

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/continuation_contract.hpp"
#include "src/core/engine/engine_backend.hpp"
#include "src/core/engine/engine_batch.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/models/hy4_flash/batch.hpp"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/dfly_drafter.hpp"
#include "src/models/hy4_flash/dialect.hpp"
#include "src/models/hy4_flash/engram.hpp"
#include "src/models/hy4_flash/kv_scheme.hpp"

namespace mbufo::models::hy4_flash {

class Session;

class Model final : public mbufo::core::engine::EngineModel,
                    public mbufo::core::engine::AttentionCapable,
                    public mbufo::core::engine::MoeCapable,
                    public mbufo::core::engine::VisionCapable {
 public:
  explicit Model(Hy4Config cfg) : cfg_(std::move(cfg)) {}
  ~Model() override = default;

  [[nodiscard]] std::unique_ptr<mbufo::core::engine::EngineSession> CreateSession(
      std::string* error_msg = nullptr) override;

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text,
                                                   bool add_bos) const override;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept override {
    return cfg_.vocab_size;
  }
  [[nodiscard]] std::uint32_t MaxContext() const noexcept override {
    return cfg_.default_context;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept override {
    return resident_bytes_;
  }
  [[nodiscard]] std::string ModelName() const override { return "Hy4-Flash"; }

  // Mandatory contracts (checked by EngineRegistry::Create)
  [[nodiscard]] mbufo::core::engine::ContinuationDeclaration Continuation()
      const override;
  [[nodiscard]] mbufo::core::engine::AttentionGeometry AttentionGeometryInfo()
      const override;
  [[nodiscard]] mbufo::core::engine::AttentionKernelInfo AttentionKernelsInfo()
      const override;
  [[nodiscard]] mbufo::core::engine::MoeGeometry MoeGeometryInfo() const override;
  [[nodiscard]] mbufo::core::engine::MoeKernelInfo MoeKernelsInfo() const override;

  // Optional vision capability (mmproj-Hy4-flash-bf16.gguf)
  [[nodiscard]] bool SupportsVision() const noexcept override { return true; }
  [[nodiscard]] bool AttachImage(std::span<const std::uint8_t> encoded_image,
                                 std::string* error_msg = nullptr) override;

  [[nodiscard]] const Hy4Config& Config() const noexcept { return cfg_; }
  [[nodiscard]] Hy4KvBudget KvBudget() const noexcept {
    return EstimateHy4KvBudget(cfg_);
  }

 private:
  friend class Session;
  Hy4Config cfg_{};
  std::size_t resident_bytes_{0};
  EngramTable engram_;
};

class Session final : public mbufo::core::engine::SpeculativeSession {
 public:
  explicit Session(const Model& model);
  ~Session() override = default;

  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr) override;
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr) override;
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos,
                             std::string* error_msg = nullptr) override;
  [[nodiscard]] std::span<const float> Logits() const noexcept override {
    return logits_;
  }
  [[nodiscard]] std::uint32_t Length() const noexcept override {
    return static_cast<std::uint32_t>(history_.size());
  }
  [[nodiscard]] std::int32_t SampleGreedy() override;

  // L1 SpeculativeSession
  [[nodiscard]] bool SupportsSpeculative() const noexcept override {
    return true;
  }
  [[nodiscard]] bool DecodeStep(std::uint32_t max_draft_tokens,
                                mbufo::core::engine::DecodeOutcome* outcome,
                                std::string* error_msg = nullptr) override;

  [[nodiscard]] DflyDraftBackend& Drafter() noexcept { return drafter_; }
  [[nodiscard]] Hy4SharedKvView SharedKvView() const noexcept {
    return kv_view_;
  }

  // Mixed-batch & joint prefill
  [[nodiscard]] static bool AdvanceJoint(
      std::span<Session* const> lanes, std::span<const std::int32_t> tokens,
      Session* chunk, std::span<const std::int32_t> chunk_tokens,
      std::string* error_msg = nullptr);
  [[nodiscard]] static bool PrefillJointBatch(
      std::span<const Hy4PrefillRequest> requests,
      std::string* error_msg = nullptr);
  [[nodiscard]] static bool ForwardJoint(const Hy4JointBatchPlan& plan,
                                         std::string* error_msg = nullptr);

  // Masks unused vocabulary padding rows [vocab_unpadded, vocab_size) to -inf.
  void MaskPadding(std::span<float> row_logits) const noexcept;

 private:
  [[nodiscard]] bool AttendSegment(const Hy4Segment& seg, std::uint32_t layer,
                                   std::string* error_msg);
  const Model& model_;
  std::vector<std::int32_t> history_;
  std::vector<float> logits_;
  Hy4SharedKvView kv_view_{};
  DflyDraftBackend drafter_{};
};

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_ENGINE_HPP_
