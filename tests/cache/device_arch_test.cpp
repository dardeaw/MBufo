#include <cassert>
#include <cstring>
#include <string_view>

#include "src/cache/device_arch.hpp"

int main() {
  using namespace mbufo::cache;
  const Identity base{'m', 'o', 'd', 'e', 'l', '\n'};

  // gfx1151 keeps the bare identity: checkpoints written before the
  // device_arch line existed must keep restoring there.
  assert(WithDeviceArch(base, "gfx1151") == base);
  assert(WithDeviceArch(base, "gfx1151:xnack-") == base);

  // Any other architecture gets the keyed line appended.
  const Identity other = WithDeviceArch(base, "gfx1150:xnack-");
  assert(other.size() == base.size() + std::string_view("device_arch=gfx1150\n").size());
  assert(std::memcmp(other.data() + base.size(), "device_arch=gfx1150\n",
                     other.size() - base.size()) == 0);

  // No device (CPU build / failed query) records "unknown", also keyed.
  const Identity unknown = WithDeviceArch(base, "");
  assert(unknown.size() == base.size() + std::string_view("device_arch=unknown\n").size());
  assert(unknown != other);

  // Label strips the feature suffix.
  assert(DeviceArchLabel("gfx1151:xnack+") == "gfx1151");
  assert(DeviceArchLabel("") == "unknown");
  return 0;
}
