#pragma once
#include <cstdint>
#include "src/core/platform/os_info.hpp"
namespace mbufo::ext {
[[nodiscard]] inline std::uint64_t HostAvailableBytes() {
  return mbufo::platform::AvailableMemoryBytes();
}
}  // namespace mbufo::ext
