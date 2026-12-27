#ifndef MBUFO_MODELS_LAGUNA_CONTRACT_DESCRIPTORS_HPP_
#define MBUFO_MODELS_LAGUNA_CONTRACT_DESCRIPTORS_HPP_

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/moe_contract.hpp"

namespace mbufo::models::laguna {

class Model;

[[nodiscard]] core::engine::AttentionGeometry DescribeAttentionGeometry(
    const Model& model);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeKvSupport();
[[nodiscard]] core::engine::MoeGeometry DescribeMoeGeometry(const Model& model);
[[nodiscard]] core::engine::MoeKernelInfo DescribeMoeKernels();

}  // namespace mbufo::models::laguna

#endif  // MBUFO_MODELS_LAGUNA_CONTRACT_DESCRIPTORS_HPP_
