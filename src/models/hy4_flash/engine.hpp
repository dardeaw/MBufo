#ifndef MBUFO_MODELS_HY4_FLASH_ENGINE_HPP_
#define MBUFO_MODELS_HY4_FLASH_ENGINE_HPP_

// OOP Hy4-Flash / Hy4.1-Flash engine implementing MBufo L0 contracts:
//   - EngineModel + AttentionCapable + MoeCapable
//   - EngineSession (Sync built on ClassifySyncPrefix)
//   - Hybrid KV scheme (MLA/indexer + SWA ring + DFly2 KV/Index share)
//
// Kernel/runtime port source: ref-hy4-gufo-extension/{runtime,kernels/rocm}.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/engine_backend.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/models/hy4_flash/config.hpp"
#include "src/models/hy4_flash/dfly_drafter.hpp"
#include "src/models/hy4_flash/engram.hpp"
#include "src/models/hy4_flash/kv_scheme.hpp"

namespace mbufo::models::hy4_flash {

class Session;

class Model final : public mbufo::core::engine::EngineModel,
                    public mbufo::core::engine::AttentionCapable,
                    public mbufo::core::engine::MoeCapable {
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

  // Contracts
  [[nodiscard]] mbufo::core::engine::AttentionGeometry AttentionGeometryInfo()
      const override;
  [[nodiscard]] mbufo::core::engine::AttentionKernelInfo AttentionKernelsInfo()
      const override;
  [[nodiscard]] mbufo::core::engine::MoeGeometry MoeGeometryInfo() const override;
  [[nodiscard]] mbufo::core::engine::MoeKernelInfo MoeKernelsInfo() const override;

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

class Session final : public mbufo::core::engine::EngineSession {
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

  [[nodiscard]] DflyDraftBackend& Drafter() noexcept { return drafter_; }
  [[nodiscard]] Hy4SharedKvView SharedKvView() const noexcept {
    return kv_view_;
  }

 private:
  const Model& model_;
  std::vector<std::int32_t> history_;
  std::vector<float> logits_;
  Hy4SharedKvView kv_view_{};
  DflyDraftBackend drafter_{};
};

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_ENGINE_HPP_
