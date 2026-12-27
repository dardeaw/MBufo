#ifndef MBUFO_MODELS_QWEN_CONTRACT_DESCRIPTORS_HPP_
#define MBUFO_MODELS_QWEN_CONTRACT_DESCRIPTORS_HPP_

#include <cstdint>

#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/moe_contract.hpp"

namespace mbufo::core::compute::flash_sink {
class IFlashDecodeKernel;
}

namespace mbufo::hip {
class QwenGpuModel;
}

namespace mbufo::models::qwen {

[[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
DecodeKernel();

[[nodiscard]] core::engine::MoeGeometry DescribeQwenMoeGeometry(
    const mbufo::hip::QwenGpuModel& model);
[[nodiscard]] core::engine::MoeKernelInfo DescribeQwenMoeKernels();
[[nodiscard]] core::engine::AttentionGeometry DescribeQwenAttentionGeometry(
    const mbufo::hip::QwenGpuModel& model);
[[nodiscard]] core::engine::AttentionKernelInfo DescribeQwenAttentionKernels();
[[nodiscard]] core::engine::KvSupport DescribeQwenKvSupport(
    std::uint32_t head_dim = 256);

}  // namespace mbufo::models::qwen

#endif  // MBUFO_MODELS_QWEN_CONTRACT_DESCRIPTORS_HPP_
