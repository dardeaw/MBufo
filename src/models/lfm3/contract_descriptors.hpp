#ifndef MBUFO_MODELS_LFM3_CONTRACT_DESCRIPTORS_HPP_
#define MBUFO_MODELS_LFM3_CONTRACT_DESCRIPTORS_HPP_

#include "src/core/engine/attention_contract.hpp"

namespace mbufo::models::lfm3 {

class Model;

[[nodiscard]] core::engine::AttentionGeometry DescribeAttentionGeometry(
    const Model& model);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeKvSupport();

}  // namespace mbufo::models::lfm3

#endif  // MBUFO_MODELS_LFM3_CONTRACT_DESCRIPTORS_HPP_
