#pragma once
// d=128 bidirectional flash attention on the NPU (see
// docs/NPU_ATTENTION_AND_H3.md).
//
// Kernels come from a bundle directory written by
// assets/e16_flash_mha_export.py:
// flash_d128_h<heads>_p<pad>.{xclbin,insts.bin,patch}, one per (heads, padded
// length), pad a multiple of 512. The instruction stream carries the real
// sequence length as immediate writes at the word offsets listed in `.patch`;
// they are overwritten with the actual length, so one kernel serves every
// length in (pad - 512, pad]. A length with no bundle is not supported and the
// caller falls back to the host.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "src/core/compute/npu/npu_device_hrx.hpp"

namespace mbufo::core::npu {

class NpuFlashAttention {
public:
  static constexpr std::size_t kHeadDim = 128;
  static constexpr std::size_t kPadUnit = 512;  ///< 64-row blocks x 8 pipelines

  /// Scans `dir` for bundles. `session` must outlive this object.
  NpuFlashAttention(HrxSession* session, std::string dir,
                    std::size_t head_dim = kHeadDim);

  [[nodiscard]] static std::size_t PaddedLength(std::size_t n) noexcept {
    return (n + kPadUnit - 1) / kPadUnit * kPadUnit;
  }
  [[nodiscard]] bool Supports(std::size_t n, std::size_t heads) const;

  /// Dispatches some other xclbin on the same session. Needed when the length
  /// changes on a resident kernel (see EnsureKernel).
  using EvictFn = std::function<bool(std::string*)>;
  void set_evict(EvictFn fn) { evict_ = std::move(fn); }
  [[nodiscard]] std::size_t bundle_count() const noexcept {
    return bundles_.size();
  }

  /// ctx = softmax(Q K^T / sqrt(128)) V over `heads` heads, bidirectional. q,
  /// k, v and ctx are row-major [n, heads * 128] fp32 (multi-head attention:
  /// every head has its own K and V). Q, K and V are rounded to bf16 for the
  /// NPU, the result comes back as bf16 widened to fp32.
  [[nodiscard]] bool Run(const float* q, const float* k, const float* v,
                         std::size_t n, std::size_t heads, float* ctx,
                         std::string* error, std::size_t src_row_stride = 0);

private:
  struct Bundle {
    std::string stem;  ///< path without extension
    std::vector<std::uint32_t> patch;
  };

  /// One dispatch over heads [first, first + slots) of the caller's rows;
  /// slots past the last head run on zeros.
  bool RunHeads(const Bundle& bundle, std::size_t slots, std::size_t pad,
                const float* q, const float* k, const float* v, std::size_t n,
                std::size_t heads, std::size_t first, float* ctx,
                std::string* error, std::size_t src_row_stride);
  bool EnsureKernel(const Bundle& b, std::size_t n, std::string* error);
  bool EnsureBuffers(std::size_t bytes, std::string* error);

  HrxSession* session_;
  std::string dir_;
  std::size_t head_dim_{kHeadDim};
  std::map<std::pair<std::size_t, std::size_t>, Bundle>
      bundles_;  ///< (heads, pad)
  EvictFn evict_;
  std::string loaded_stem_;
  std::size_t loaded_n_{0};
  std::size_t bo_bytes_{0};
  std::unique_ptr<hrx::ext::bo> q_, k_, v_, o_;
};

}  // namespace mbufo::core::npu