#ifndef MBUFO_MODELS_GPTOSS_CONTRACT_DESCRIPTORS_HPP_
#define MBUFO_MODELS_GPTOSS_CONTRACT_DESCRIPTORS_HPP_

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/moe_contract.hpp"

namespace mbufo::models::gptoss {

class Model;

[[nodiscard]] core::engine::MoeGeometry DescribeMoeGeometry(const Model& model);
[[nodiscard]] core::engine::MoeKernelInfo DescribeMoeKernels();
[[nodiscard]] core::engine::AttentionGeometry DescribeAttentionGeometry(
    const Model& model);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeKvSupport();

}  // namespace mbufo::models::gptoss

#endif  // MBUFO_MODELS_GPTOSS_CONTRACT_DESCRIPTORS_HPP_
