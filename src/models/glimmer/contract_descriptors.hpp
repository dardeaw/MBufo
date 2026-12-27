#ifndef MBUFO_MODELS_GLIMMER_CONTRACT_DESCRIPTORS_HPP_
#define MBUFO_MODELS_GLIMMER_CONTRACT_DESCRIPTORS_HPP_

#include "src/core/engine/attention_contract.hpp"

namespace mbufo::models::glimmer {

class Model;

[[nodiscard]] core::engine::AttentionGeometry DescribeAttentionGeometry(
    const Model& model);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeKvSupport();

}  // namespace mbufo::models::glimmer

#endif  // MBUFO_MODELS_GLIMMER_CONTRACT_DESCRIPTORS_HPP_
