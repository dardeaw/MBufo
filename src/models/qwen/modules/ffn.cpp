#include "src/models/qwen/modules/ffn.hpp"

#include <cmath>

#include "src/models/qwen/forward.hpp"  // TensorGEMV

#if defined(ENGINE_ENABLE_HIP)
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/models/qwen/hip/ops/swiglu.hpp"
#endif

namespace mbufo::models::qwen {

void FfnForward(const CpuModuleContext&, const FfnLayerView& view,
                std::span<const float> x, std::span<float> gate_scratch,
                std::span<float> up_scratch, std::span<float> act_scratch,
                std::span<float> out) noexcept {
  if (!view.gate.empty()) {
    TensorGEMV(view.gate, x, view.intermediate_size, view.hidden_size,
               gate_scratch);
  }
  if (!view.up.empty()) {
    TensorGEMV(view.up, x, view.intermediate_size, view.hidden_size,
               up_scratch);
  }

  for (std::size_t i = 0; i < view.intermediate_size; ++i) {
    const float g = gate_scratch[i];
    const float silu_g = g / (1.0F + std::exp(-g));
    act_scratch[i] = silu_g * up_scratch[i];
  }

  if (!view.down.empty()) {
    TensorGEMV(view.down, act_scratch, view.hidden_size, view.intermediate_size,
               out);
  }
}

#if defined(ENGINE_ENABLE_HIP)
void FfnForward(const HipModuleContext& ctx, const FfnLayerView& view,
                std::span<const float> x, std::span<float> gate_scratch,
                std::span<float> up_scratch, std::span<float> act_scratch,
                std::span<float> out) noexcept {
  const auto stream = static_cast<hipStream_t>(ctx.Stream());
  if ((view.gate.type == core::GgmlType::kF16 ||
       view.up.type == core::GgmlType::kF16) &&
      gate_scratch.size() >= view.intermediate_size &&
      up_scratch.size() >= view.intermediate_size) {
    // The fused SwiGLU kernel has no F16 specialization; run the two
    // projections through the (F16-aware) dense GEMV, then the device-side
    // batched SwiGLU activation (x/gate/up are device pointers here).
    ::mbufo::hip::LaunchGEMV(view.gate.data, view.gate.type, x.data(),
                             gate_scratch.data(), view.intermediate_size,
                             view.hidden_size, stream, ctx.PreqScratch(),
                             ctx.PreqBytes());
    ::mbufo::hip::LaunchGEMV(view.up.data, view.up.type, x.data(),
                             up_scratch.data(), view.intermediate_size,
                             view.hidden_size, stream, ctx.PreqScratch(),
                             ctx.PreqBytes());
    ::mbufo::hip::LaunchBatchedSwiGLUActivation(
        gate_scratch.data(), up_scratch.data(), act_scratch.data(), nullptr,
        view.intermediate_size, stream);
    ::mbufo::hip::LaunchGEMV(view.down.data, view.down.type, act_scratch.data(),
                             out.data(), view.hidden_size,
                             view.intermediate_size, stream, ctx.PreqScratch(),
                             ctx.PreqBytes());
    return;
  }
  (void)gate_scratch;
  (void)up_scratch;
  ::mbufo::core::compute::gemm::LaunchFusedSwiGLUGEMV(
      view.gate.data, view.gate.type, view.up.data, view.up.type, x.data(),
      act_scratch.data(), view.intermediate_size, view.hidden_size, stream);
  ::mbufo::hip::LaunchGEMV(view.down.data, view.down.type, act_scratch.data(),
                          out.data(), view.hidden_size, view.intermediate_size,
                          stream, ctx.PreqScratch(), ctx.PreqBytes());
}
#endif

}  // namespace mbufo::models::qwen
