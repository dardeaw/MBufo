#ifndef MBUFO_CORE_NPU_ENGINE_NPU_BUILTIN_OPS_INTERNAL_HPP_
#define MBUFO_CORE_NPU_ENGINE_NPU_BUILTIN_OPS_INTERNAL_HPP_

// Private factory surface of the built-in NPU ops. Each op class stays
// in its own translation unit's anonymous namespace; RegisterBuiltinOps
// reaches them only through these factories.

#include <memory>
#include <string>

#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/npu_op.hpp"
#include "src/core/compute/npu/npu_device_gemm.hpp"

namespace mbufo::core::npu::engine {

inline bool Fail(std::string* e, std::string m) {
  if (e != nullptr)
    *e = std::move(m);
  return false;
}

[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuLinearOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuGeluOp(OpKind kind,
                                                    NpuDeviceGemm::Act act);
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuLayerNormOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuRowPoolBoundary(bool last,
                                                             bool all = false);
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuAttentionOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuCachedAttentionOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuMeanPoolBoundary();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuArgMaxOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuLastRowOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuEmbedBoundary();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuConv2dOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuRmsNormOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuQkNormOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuSwiGluOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeNpuRopeOp();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostEmbed();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostLayerNorm();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostGelu();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostResidual();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostL2Norm();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostGroupNorm();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostDepthwiseConv1d();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostGatedRmsNorm();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostAdaLnModulate();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostGeGlu();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostSnake();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostConv2d();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostConvTranspose2d();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostActivation(OpKind kind);
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostScale();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostAffine();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostMaxPool2d();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostUpsample();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostConcat();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostAttention();
[[nodiscard]] std::unique_ptr<INpuOp> MakeHostPool();

}  // namespace mbufo::core::npu::engine

#endif  // MBUFO_CORE_NPU_ENGINE_NPU_BUILTIN_OPS_INTERNAL_HPP_
