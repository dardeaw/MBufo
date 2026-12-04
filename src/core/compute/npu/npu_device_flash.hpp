#pragma once
// Flash attention on device-resident activations (P2 of
// docs/NPU_ALL_NPU_HANDOFF.md).
//
// The kernel is the bidirectional flash MHA of assets/flash_mha built with
// `FLASH_LAYOUT=device`: its shim DMA reads Q, K and V and writes the context
// directly in the device activation layout (npu_device_gemm.hpp), head h being
// columns [h*d, (h+1)*d) of the matrix. So q/k/v/ctx are the matrices the
// Linear ops produce and consume; no re-layout pass, no host copy. A matrix
// handed in must have its buffer sized for the padded length (the device GEMM
// allocates rows rounded up to 512).
//
// Bundles: flash_dev_d<d>_h<heads>_p<pad>.{xclbin,insts.bin,patch}, written by
// assets/e16_flash_mha_export.py; the sequence length is patched into the
// instruction stream like NpuFlashAttention does.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "src/core/compute/npu/npu_device_gemm.hpp"
#include "src/core/compute/npu/npu_device_hrx.hpp"

namespace mbufo::core::npu {

class NpuDeviceFlash {
public:
  static constexpr std::size_t kPadUnit = 512;

  /// `causal` selects the lower-triangular bundles (flash_devc_*), `kv_heads`
  /// the grouped-query ones (flash_dev[c]_d<d>_h<H>_k<kv>_p<pad>; 0 = one K/V
  /// per head).
  NpuDeviceFlash(HrxSession* session, std::string dir, std::size_t head_dim,
                 bool causal = false, std::size_t kv_heads = 0);

  /// Dispatches some other xclbin (any one); see EnsureKernel for why a length
  /// change needs it.
  using EvictFn = std::function<bool(std::string*)>;
  void set_evict(EvictFn fn) { evict_ = std::move(fn); }

  [[nodiscard]] static std::size_t PaddedLength(std::size_t n) noexcept {
    return (n + kPadUnit - 1) / kPadUnit * kPadUnit;
  }
  [[nodiscard]] bool Supports(std::size_t n, std::size_t heads) const;
  [[nodiscard]] std::size_t bundle_count() const noexcept {
    return bundles_.size();
  }

  /// ctx = softmax(Q K^T / sqrt(d)) V per head, bidirectional, over the first
  /// `n` rows. Rows at or beyond `n` of K and V are zeroed here (a stale row
  /// would poison the product with the masked probabilities).
  [[nodiscard]] bool Run(const NpuDeviceMatrix& q, const NpuDeviceMatrix& k,
                         const NpuDeviceMatrix& v, std::size_t n,
                         std::size_t heads, NpuDeviceMatrix* ctx,
                         double* npu_ms, std::string* error,
                         std::size_t q_rows = 0);

private:
  struct Bundle {
    std::string stem;
    std::vector<std::uint32_t> patch;
  };
  bool EnsureKernel(const Bundle& b, std::size_t n, const NpuDeviceMatrix& q,
                    const NpuDeviceMatrix& k, const NpuDeviceMatrix& v,
                    NpuDeviceMatrix* o, std::string* error);

  HrxSession* session_;
  std::string dir_;
  std::size_t d_;
  bool causal_;
  std::size_t kv_heads_;
  std::map<std::pair<std::size_t, std::size_t>, Bundle>
      bundles_;  ///< (heads, pad)
  std::string loaded_stem_;
  std::size_t loaded_n_{0};
  EvictFn evict_;
};

}  // namespace mbufo::core::npu