#ifndef MBUFO_CORE_PLATFORM_DEVICE_MEMORY_HPP_
#define MBUFO_CORE_PLATFORM_DEVICE_MEMORY_HPP_

#include <cstdint>
#include <optional>

namespace mbufo::platform {

struct DeviceMemoryInfo {
  /// Most GPU memory the OS lets this process commit.
  std::uint64_t budget_bytes{0};
  /// GPU memory this process has committed now.
  std::uint64_t usage_bytes{0};
};

/// GPU memory of the current process, summed over its memory segments.
/// Windows asks DXGI for the first hardware adapter's budget and the GPU
/// performance counters for the committed memory; elsewhere nullopt, and
/// callers use the device runtime's own free-memory query.
[[nodiscard]] std::optional<DeviceMemoryInfo> QueryDeviceMemory() noexcept;

}  // namespace mbufo::platform

#endif  // MBUFO_CORE_PLATFORM_DEVICE_MEMORY_HPP_
