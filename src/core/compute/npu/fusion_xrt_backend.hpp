#ifndef MBUFO_CORE_COMPUTE_NPU_FUSION_XRT_BACKEND_HPP_
#define MBUFO_CORE_COMPUTE_NPU_FUSION_XRT_BACKEND_HPP_

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/engine/fusion_contract.hpp"
#include "src/core/gguf_reader.hpp"

namespace mbufo::core::npu {

/// Description of one member projection inside a packed FusionGroup.
struct FusionMemberDesc {
  std::uint32_t out_cols{0};
  GgmlType type{GgmlType::kF16};
};

/// Description of one FusionGroup registered with Xrt3BoFusionBackend.
struct FusionGroupDesc {
  core::engine::FusionGroupShape shape;
  std::vector<FusionMemberDesc> members;
  /// True when the caller passes FP16 activations to SubmitGroupAsync;
  /// false when the caller passes FP32 activations.
  bool input_is_f16{false};
};

/// Create a Model-owned XRT 3-BO Fusion prefill backend (zero process-global
/// state). Fails loudly if XRT device, `.xclbin`, or required `.bin`
/// instruction files are missing.
[[nodiscard]] std::unique_ptr<core::engine::IFusionPrefillBackend>
CreateXrt3BoFusionBackend(const std::string& kernel_family,
                          std::span<const FusionGroupDesc> groups,
                          std::string* error_msg);

/// Directory of the Fusion XRT assets: `fusion_i8_bf16` under
/// MBUFO_NPU_KERNELS_DIR when it is there, else the installed default.
[[nodiscard]] std::string DefaultFusionKernelsDir();

}  // namespace mbufo::core::npu

#endif  // MBUFO_CORE_COMPUTE_NPU_FUSION_XRT_BACKEND_HPP_
