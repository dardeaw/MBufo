#include "src/cli/serve/device_identity.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif

#include <mutex>
#include <string>

#include "src/cache/device_arch.hpp"
#include "src/cli/serve/logging.hpp"

namespace mbufo::server {
namespace {

std::string ThisDeviceArch() {
#if defined(ENGINE_ENABLE_HIP)
  int device = 0;
  if (hipGetDevice(&device) != hipSuccess)
    return "unknown";
  hipDeviceProp_t properties{};
  if (hipGetDeviceProperties(&properties, device) != hipSuccess)
    return "unknown";
  return properties.gcnArchName;
#else
  return "unknown";
#endif
}

}  // namespace

cache::Identity OnThisDevice(const cache::Adapter& adapter) {
  static const std::string arch = ThisDeviceArch();
  static const bool logged = [&arch] {
    Logger::Info("cache", "schema=component-cache-v1 event=device_identity "
                          "device_arch=" +
                              std::string(cache::DeviceArchLabel(arch)));
    return true;
  }();
  (void)logged;
  return cache::WithDeviceArch(adapter.CompatibilityIdentity(), arch);
}

}  // namespace mbufo::server
