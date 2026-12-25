#ifndef MBUFO_CORE_COMPUTE_NPU_NPU_PACKED_WEIGHTS_HPP_
#define MBUFO_CORE_COMPUTE_NPU_NPU_PACKED_WEIGHTS_HPP_

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace mbufo::core::npu {

/// Names one packed matrix on disk and everything its bytes depend on.
struct PackedWeightKey {
  std::string file;      ///< full path; empty turns the disk copy off
  std::string identity;  ///< source tensors (shard size, time, range) and prep
};

/// Bump when the packed bytes of the same input change (tile format, block
/// schedule, rounding).
inline constexpr std::uint32_t kPackedWeightVersion = 1;

/// Fills `out` from the disk copy. `shape` is compared byte for byte with what
/// was stored. False when the copy is missing, stale or cut short; `out` is
/// then undefined.
[[nodiscard]] bool ReadPackedWeight(const PackedWeightKey& key,
                                    std::span<const std::uint64_t> shape,
                                    std::span<std::uint8_t> out);

/// Best effort: a full disk or a read-only model directory only costs the next
/// load its speed. Readers never see a partial file.
void WritePackedWeight(const PackedWeightKey& key,
                       std::span<const std::uint64_t> shape,
                       std::span<const std::uint8_t> bytes);

}  // namespace mbufo::core::npu

#endif  // MBUFO_CORE_COMPUTE_NPU_NPU_PACKED_WEIGHTS_HPP_
