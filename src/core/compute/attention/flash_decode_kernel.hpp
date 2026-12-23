#ifndef MBUFO_CORE_COMPUTE_ATTENTION_FLASH_DECODE_KERNEL_HPP_
#define MBUFO_CORE_COMPUTE_ATTENTION_FLASH_DECODE_KERNEL_HPP_

// Shared F16 flash-decode kernel contract (host-safe: no HIP/hip_half
// types cross this boundary; implementations cast the opaque pointers).
// Engines reach decode attention ONLY through IFlashDecodeKernel — the
// concrete FlashSinkDecode free function is intentionally not declared
// in flash_sink.hpp anymore. Every TextModelRunner must declare its
// kernel via the pure-virtual FlashDecodeKernel().
#include <cstddef>
#include <cstdint>
#include <string_view>

namespace mbufo::core::compute::flash_sink {

struct FlashDecodeArgs {
  const float* q;
  const void* k_cache;  // const __half*
  const void* v_cache;  // const __half*
  const float* sinks;
  float* out;
  std::uint32_t n_tokens;
  std::uint32_t start_pos;
  std::uint32_t kv_len;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t d;
  std::uint32_t window;
  float score_scale;
  void* stream;  // hipStream_t
  float* partials;
  std::size_t partials_bytes;
  /// Engine-specific context for non-F16 layouts (blocked KV views,
  /// selection tables, executor state). Kernel implementations cast it
  /// to their own aux struct; the shared layer never interprets it.
  const void* aux{nullptr};
  std::uint32_t key_block_bytes{0};
  std::uint32_t value_block_bytes{0};
  const std::uint32_t* start_pos_ptr{nullptr};
  std::uint32_t chunk_base{0};
};

class IFlashDecodeKernel {
 public:
  virtual ~IFlashDecodeKernel() = default;
  [[nodiscard]] virtual bool Decode(const FlashDecodeArgs& args) const = 0;
  [[nodiscard]] virtual std::string_view Name() const = 0;
};

/// The shared F16 split-K decode kernel (wraps the internal
/// FlashSinkDecode implementation in flash_sink.hip.cpp).
[[nodiscard]] const IFlashDecodeKernel& FlashSinkDecodeKernelSingleton();

/// Named no-op kernel for runners whose decode attention does not ride
/// the F16 flash path (blocked/legacy routes stay in their engines).
class LegacyFlashDecodeKernel final : public IFlashDecodeKernel {
 public:
  explicit LegacyFlashDecodeKernel(std::string_view name) : name_(name) {}
  [[nodiscard]] bool Decode(const FlashDecodeArgs&) const override {
    return false;
  }
  [[nodiscard]] std::string_view Name() const override { return name_; }

 private:
  std::string_view name_;
};

}  // namespace mbufo::core::compute::flash_sink

#endif  // MBUFO_CORE_COMPUTE_ATTENTION_FLASH_DECODE_KERNEL_HPP_
