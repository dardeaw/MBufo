#pragma once
// GEMM with the activations resident on the device (P1 of
// docs/NPU_ALL_NPU_HANDOFF.md).
//
// A matrix lives in a bf16 buffer object, laid out as row chunks of 256 rows;
// inside a chunk, column slices of 1024; each slice is one contiguous [256 x
// 1024] block. That is exactly the block a GEMM kernel reads as its A operand
// (a 64- or 128-row kernel reads a sub-range of it) and exactly the block it
// writes as its output, so the output of one Linear is the input of the next
// with no host step. The only CPU work is the fp32 <-> bf16 copy at the model
// boundary (Upload / Download).
//
// Run() multiplies by an already packed Q8 weight matrix (resident BOs, every
// block 1024x1024). The K blocks' partial outputs go to separate buffers and
// are summed on the device with the bf16 add kernel `add_bf16_262144` (one
// 256x1024 block per dispatch), so nothing is accumulated on the host. Rows at
// or beyond `rows` of a matrix are undefined (they may hold stale data): every
// operation here is row-independent and Download ignores them.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_device_hrx.hpp"

namespace mbufo::core::npu {

class NpuQuantGemmEngine;
struct QuantWeightMatrix;

struct NpuDeviceMatrix {
  static constexpr std::size_t kRowChunk = 256;
  static constexpr std::size_t kColSlice = 1024;
  static constexpr std::size_t kBlockBytes =
      kRowChunk * kColSlice * sizeof(std::uint16_t);

  std::size_t rows{0};  ///< logical
  std::size_t cols{0};
  std::size_t rows_pad{0};  ///< multiples of 256 and 1024
  std::size_t cols_pad{0};
  std::unique_ptr<hrx::ext::bo> bo;

  [[nodiscard]] std::size_t BlockOffset(std::size_t chunk,
                                        std::size_t slice) const noexcept {
    return (chunk * (cols_pad / kColSlice) + slice) * kBlockBytes;
  }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return rows_pad * cols_pad * sizeof(std::uint16_t);
  }
};

/// Bias for a Linear, resident on the device: for each 1024-column slice one
/// [256 x 1024] bf16 block whose rows all hold that slice of the bias (zero
/// past N). It is added as one more operand of the K-block sum, so it costs one
/// more device add and no extra kernel switch.
struct NpuDeviceBias {
  std::size_t n{0};
  std::size_t slices{0};
  std::unique_ptr<hrx::ext::bo> bo;
};

class NpuDeviceGemm {
public:
  explicit NpuDeviceGemm(NpuQuantGemmEngine* engine) : engine_(engine) {}

  /// Loads the add kernel from the engine's kernel directory. False (and
  /// Ready() false) if it is missing.
  [[nodiscard]] bool Init(std::string* error);
  [[nodiscard]] bool Ready() const noexcept { return ready_; }

  /// fp32 [rows, cols] row-major -> device matrix (CPU: conversion and
  /// re-layout only).
  [[nodiscard]] bool Upload(const float* x, std::size_t rows, std::size_t cols,
                            NpuDeviceMatrix* out, std::string* error);
  /// Device matrix -> fp32 [rows, cols] row-major.
  void Download(const NpuDeviceMatrix& m, float* out) const;

  /// Builds the device-side bias (fp32 [n] -> bf16 blocks). CPU work, once per
  /// weight.
  [[nodiscard]] bool MakeBias(const float* bias, std::size_t n,
                              NpuDeviceBias* out, std::string* error);

  /// C[rows, W.N] = A[rows, W.K] @ W (+ bias). W: Q8, resident, every block
  /// 1024x1024 (pack with force_1024_blocks). `npu_ms` accumulates the chain
  /// time.
  [[nodiscard]] bool Run(const NpuDeviceMatrix& a, const QuantWeightMatrix& w,
                         NpuDeviceMatrix* c, double* npu_ms, std::string* error,
                         const NpuDeviceBias* bias = nullptr);

private:
  bool EnsureMatrix(std::size_t rows, std::size_t cols, NpuDeviceMatrix* m,
                    std::string* error);
  bool EnsureBuffer(std::unique_ptr<hrx::ext::bo>* bo, std::size_t bytes,
                    std::string* error);

  NpuQuantGemmEngine* engine_;
  bool ready_{false};
  std::vector<std::unique_ptr<hrx::ext::bo>>
      partials_;  ///< one per K block when there are several
  std::unique_ptr<hrx::ext::bo>
      scratch_[2];  ///< one 256x1024 block each, for chained adds
};

}  // namespace mbufo::core::npu