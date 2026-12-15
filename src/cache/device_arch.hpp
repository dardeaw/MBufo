#ifndef MBUFO_CACHE_DEVICE_ARCH_HPP_
#define MBUFO_CACHE_DEVICE_ARCH_HPP_

#include <string_view>

#include "src/cache/identity.hpp"

namespace mbufo::cache {

// The architecture as the cache records it: a HIP gcnArchName without its
// feature suffixes ("gfx1151:xnack-" -> "gfx1151"), or "unknown" when there
// is no device (CPU build, failed query).
[[nodiscard]] inline std::string_view DeviceArchLabel(
    std::string_view device_arch) {
  const std::string_view arch = device_arch.substr(0, device_arch.find(':'));
  return arch.empty() ? std::string_view{"unknown"} : arch;
}

// The adapter identity with the GPU architecture appended as a final
// `device_arch=<arch>` line. Adapters describe the model and its state
// layout but not the device. gfx1151 keeps the bare adapter identity:
// builds before this line existed targeted only gfx1151, so their
// checkpoints keep restoring there. Any other architecture gets the line,
// so its snapshots can never restore on gfx1151 (or vice versa).
[[nodiscard]] inline Identity WithDeviceArch(Identity identity,
                                             std::string_view device_arch) {
  const std::string_view arch = DeviceArchLabel(device_arch);
  if (arch == "gfx1151")
    return identity;
  constexpr std::string_view kKey = "device_arch=";
  identity.reserve(identity.size() + kKey.size() + arch.size() + 1);
  identity.insert(identity.end(), kKey.begin(), kKey.end());
  identity.insert(identity.end(), arch.begin(), arch.end());
  identity.push_back('\n');
  return identity;
}

}  // namespace mbufo::cache

#endif
