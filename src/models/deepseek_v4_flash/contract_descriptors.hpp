#ifndef MBUFO_MODELS_DEEPSEEK_V4_FLASH_CONTRACT_DESCRIPTORS_HPP_
#define MBUFO_MODELS_DEEPSEEK_V4_FLASH_CONTRACT_DESCRIPTORS_HPP_

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/moe_contract.hpp"

namespace mbufo::core {
class GgufReader;
}

namespace mbufo::models::deepseek_v4_flash {

[[nodiscard]] core::engine::MoeGeometry DescribeMoeGeometry(
    const core::GgufReader& reader);
[[nodiscard]] core::engine::AttentionGeometry DescribeAttentionGeometry(
    const core::GgufReader& reader);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeKvSupport();
[[nodiscard]] core::engine::MoeKernelInfo DescribeMoeKernels();

}  // namespace mbufo::models::deepseek_v4_flash

#endif  // MBUFO_MODELS_DEEPSEEK_V4_FLASH_CONTRACT_DESCRIPTORS_HPP_
