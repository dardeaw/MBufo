#pragma once
// Per-layer OOP abstraction for NPU LLM Prefill (`IPrefillLayerOp`), mirroring
// `IDecodeLayerOp` in npu_decode_layer.hpp.
//
// Enforces a unified contract across all models sharing Qwen3NpuDecoder:
//   - Prefill (T > 1) shares the same 4-bit Q4NX resident weight BOs where
//     available, eliminating duplicate Q8/Q4 memory footprint.
//   - Supports progressive migration from host+GEMM split execution
//     (`FallbackPrefillLayerOp`) to device-resident Prefill ops
//     (`NpuPrefillLayerOp`: 1024-block aligned Q4NX GEMM + flash_mha +
//     rms_xslice + silu) while keeping <= 6 BO bindings per submission for
//     Windows HRX compatibility.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <utility>

#include "src/core/compute/npu/npu_decode_layer.hpp"

namespace mbufo::core::npu {

enum class PrefillLayerKind : std::uint8_t {
  kFallback = 0,
  kNpuDevice = 1,
};

struct PrefillStepContext {
  std::size_t T = 0;           ///< number of prompt tokens in this prefill chunk
  std::size_t pos_base = 0;    ///< starting KV position
  const float* rope_cs = nullptr;
  const float* rope_sn = nullptr;
  double* npu_ms = nullptr;
};

/// Single-layer Prefill contract for NPU LLM models.
class IPrefillLayerOp {
 public:
  virtual ~IPrefillLayerOp() = default;

  [[nodiscard]] virtual PrefillLayerKind kind() const noexcept = 0;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;
  [[nodiscard]] virtual std::size_t bo_bindings_per_dispatch() const noexcept = 0;

  [[nodiscard]] virtual bool Prepare(std::string* error) = 0;

  /// Runs one layer over [T, hidden] in-place on `hidden_io` and emits
  /// [T, n_kv_heads * head_dim] RoPE'd K and V for KV-cache commit.
  [[nodiscard]] virtual bool Run(std::span<float> hidden_io,
                                   const PrefillStepContext& ctx,
                                   std::span<float> k_out,
                                   std::span<float> v_out,
                                   std::string* error) = 0;
};

/// Fallback prefill layer wrapping the existing host+GEMM split path.
class FallbackPrefillLayerOp final : public IPrefillLayerOp {
 public:
  using RunFn = std::function<bool(std::size_t layer_idx,
                                   std::span<float> hidden_io,
                                   const PrefillStepContext& ctx,
                                   std::span<float> k_out,
                                   std::span<float> v_out,
                                   std::string* error)>;

  FallbackPrefillLayerOp(std::size_t layer_idx, RunFn fn)
      : layer_idx_(layer_idx), fn_(std::move(fn)) {}

  [[nodiscard]] PrefillLayerKind kind() const noexcept override {
    return PrefillLayerKind::kFallback;
  }
  [[nodiscard]] std::string_view name() const noexcept override {
    return "fallback_prefill_split";
  }
  [[nodiscard]] std::size_t bo_bindings_per_dispatch() const noexcept override {
    return 0;
  }
  [[nodiscard]] bool Prepare(std::string* /*error*/) override {
    return static_cast<bool>(fn_);
  }
  [[nodiscard]] bool Run(std::span<float> hidden_io,
                         const PrefillStepContext& ctx,
                         std::span<float> k_out,
                         std::span<float> v_out,
                         std::string* error) override {
    if (!fn_) {
      if (error != nullptr) *error = "FallbackPrefillLayerOp missing callback";
      return false;
    }
    return fn_(layer_idx_, hidden_io, ctx, k_out, v_out, error);
  }

 private:
  std::size_t layer_idx_ = 0;
  RunFn fn_;
};

}  // namespace mbufo::core::npu
