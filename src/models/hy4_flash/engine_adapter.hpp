#ifndef MBUFO_MODELS_HY4_FLASH_ENGINE_ADAPTER_HPP_
#define MBUFO_MODELS_HY4_FLASH_ENGINE_ADAPTER_HPP_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/continuation_contract.hpp"
#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/core/gguf_reader.hpp"

namespace mbufo::models::hy4_flash {

class Model;
class Drafter;
class Tokenizer;
class VisionEncoder;

struct ServingOptions {
  std::uint32_t max_context{0};
  int kv_mode{0};
  std::string dfly_model_path;
  std::string vision_model_path;
  std::uint32_t max_draft_tokens{0};
};

/// Owns a loaded Hy4-Flash runtime (target model, optional DFly2 drafter,
/// tokenizer, and optional vision encoder) with zero header ABI #ifdefs.
class ServingModel final : public core::engine::DeviceMemoryOwner {
 public:
  ~ServingModel() override;
  ServingModel(const ServingModel&) = delete;
  ServingModel& operator=(const ServingModel&) = delete;

  [[nodiscard]] static std::shared_ptr<ServingModel> Load(
      const std::string& model_path, const ServingOptions& options,
      std::string* error);

  [[nodiscard]] Model& Target() const noexcept;
  [[nodiscard]] std::shared_ptr<Model> TargetShared() const noexcept;
  [[nodiscard]] Drafter* Draft() const noexcept;
  [[nodiscard]] Tokenizer& Tok() const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t MaxDraftTokens() const noexcept;
  [[nodiscard]] bool HasDrafter() const noexcept;
  [[nodiscard]] VisionEncoder* Vision() const noexcept;
  [[nodiscard]] bool HasVision() const noexcept;
  [[nodiscard]] bool DrafterHasConfidence() const noexcept;
  [[nodiscard]] std::uint64_t ResidentBytes() const noexcept;
  [[nodiscard]] const std::string& ModelDisplayName() const noexcept;

  // DeviceMemoryOwner
  void ReleaseAllDeviceMemory() const override;

 private:
  struct Impl;
  explicit ServingModel(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

// Shared contract descriptors (single source of truth for runner & backend).
[[nodiscard]] core::engine::AttentionGeometry DescribeHy4FlashAttentionGeometry(
    const core::GgufReader& reader);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeHy4FlashAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeHy4FlashKvSupport();
[[nodiscard]] core::engine::MoeGeometry DescribeHy4FlashMoeGeometry(
    const core::GgufReader& reader);
[[nodiscard]] core::engine::MoeKernelInfo DescribeHy4FlashMoeKernels();
[[nodiscard]] core::engine::ContinuationDeclaration
DescribeHy4FlashContinuation();

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_ENGINE_ADAPTER_HPP_
