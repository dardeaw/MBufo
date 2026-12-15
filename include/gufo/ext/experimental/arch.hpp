#pragma once
#include <string_view>
namespace mbufo::hip {
[[nodiscard]] inline bool IsRdna35(std::string_view arch) {
  return arch == "gfx1151" || arch == "gfx1150";
}
}  // namespace mbufo::hip
