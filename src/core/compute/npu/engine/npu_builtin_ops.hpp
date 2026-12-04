#pragma once
// The hardware runtime and the built-in op implementations of the NPU engine
// layer (npu/engine/). One HrxNpuRuntime owns the shared quant GEMM engine and
// the device-resident GEMM; the ops below are the implementations a model's
// program can resolve to.
//
//   NPU:  linear (Q8 weights, activations resident, bias and an optional fused
//         residual summed on the device)
//   host: embed, layer_norm, gelu, residual, attention, pool, l2_norm
//         (legal only under PlacementPolicy::kAllowHost; each one is a line in
//         the placement report until it has a device kernel)

#include <list>
#include <map>
#include <memory>
#include <string>
#include <tuple>

#include "src/core/compute/npu/engine/npu_op.hpp"
#include "src/core/compute/npu/engine/npu_op_library.hpp"
#include "src/core/compute/npu/npu_device_flash.hpp"
#include "src/core/compute/npu/npu_device_gemm.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu::engine {

class HrxNpuRuntime final : public INpuRuntime {
public:
  /// Takes the process-wide shared GEMM engine (one HRX session per process).
  [[nodiscard]] bool Init(std::string* error);
  void Shutdown();

  [[nodiscard]] bool ready() const override { return gemm_ != nullptr; }
  [[nodiscard]] std::string_view name() const override { return "hrx-xdna2"; }
  [[nodiscard]] std::uint64_t bytes_allocated() const override;
  [[nodiscard]] bool ToDevice(NpuTensor* t, std::string* error) override;
  [[nodiscard]] bool ToHost(NpuTensor* t, std::string* error) override;
  void SetDeferred(bool on) override;
  [[nodiscard]] bool Flush(std::string* error) override;

  [[nodiscard]] NpuQuantGemmEngine* quant() const noexcept {
    return quant_.get();
  }
  [[nodiscard]] NpuDeviceGemm* gemm() const noexcept { return gemm_.get(); }

  /// Device flash attention for a head size (bundles in the `flash_mha`
  /// directory beside the GEMM kernels); null when none exists.
  [[nodiscard]] NpuDeviceFlash* Flash(std::size_t head_dim, bool causal = false,
                                      std::size_t kv_heads = 0);

  /// A device matrix of the shape, from the pool (returned to it when the last
  /// holder lets go).
  [[nodiscard]] std::shared_ptr<NpuDeviceMatrix> Acquire(std::size_t rows,
                                                         std::size_t cols,
                                                         std::string* error);

  /// Weight streaming. With a budget (bytes; env MBUFO_NPU_WEIGHT_BUDGET_MIB at
  /// Init, or `SetWeightBudget`) linear weights stay on the host and are
  /// uploaded on first use, least-recently-used ones dropped to stay within it.
  void SetWeightBudget(std::uint64_t bytes) noexcept { weight_budget_ = bytes; }
  [[nodiscard]] std::uint64_t weight_budget() const noexcept {
    return weight_budget_;
  }
  /// Linear weights as q4nx (half the bytes) instead of Q8; env
  /// MBUFO_NPU_WEIGHT_Q4=1 at Init.
  void SetQ4Weights(bool on) noexcept { q4_weights_ = on; }
  [[nodiscard]] bool q4_weights() const noexcept { return q4_weights_; }
  [[nodiscard]] bool EnsureWeight(QuantWeightMatrix* w, std::string* error);
  void ForgetWeight(QuantWeightMatrix* w) noexcept;
  [[nodiscard]] std::uint64_t weight_uploads() const noexcept {
    return weight_uploads_;
  }

private:
  struct Pool;
  bool q4_weights_{false};
  std::uint64_t weight_budget_{0}, weight_used_{0}, weight_uploads_{0};
  std::list<std::pair<QuantWeightMatrix*, std::uint64_t>> weight_lru_;
  std::shared_ptr<NpuQuantGemmEngine> quant_;
  std::unique_ptr<NpuDeviceGemm> gemm_;
  std::shared_ptr<Pool> pool_;
  std::map<std::tuple<std::size_t, bool, std::size_t>,
           std::unique_ptr<NpuDeviceFlash>>
      flash_;
  std::unique_ptr<NpuDeviceMatrix> evict_in_, evict_out_;
};

/// Fills `lib` with the built-in implementations. Throws std::logic_error if
/// called twice on one library (registration of a pair is unique).
void RegisterBuiltinOps(NpuOpLibrary* lib);

}  // namespace mbufo::core::npu::engine
