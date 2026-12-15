#ifndef MBUFO_SERVE_DEVICE_IDENTITY_HPP_
#define MBUFO_SERVE_DEVICE_IDENTITY_HPP_

#include <string_view>

#include "src/cache/adapter.hpp"
#include "src/cache/identity.hpp"

namespace mbufo::server {

// The adapter's compatibility identity as the text cache keys it on the
// device this process serves on: cache::WithDeviceArch() over the driver's
// architecture string, read from the device rather than the build, since the
// binary may carry code objects for more than one target. Logs the
// architecture once as event=device_identity.
[[nodiscard]] cache::Identity OnThisDevice(const cache::Adapter& adapter);

}  // namespace mbufo::server

#endif
