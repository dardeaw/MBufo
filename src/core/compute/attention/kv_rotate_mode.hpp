#ifndef MBUFO_CORE_COMPUTE_ATTENTION_KV_ROTATE_MODE_HPP_
#define MBUFO_CORE_COMPUTE_ATTENTION_KV_ROTATE_MODE_HPP_

// Pure parser for the K4 key-rotation env switch. Kept free of HIP
// includes so CPU golden tests can lock the frozen mapping directly.

#include <cstddef>
#include <string_view>

namespace mbufo::core::compute::blocked_kv {

/// Frozen default K4 key-rotation mode parsed from `MBUFO_KV_Q4_ROT`:
/// unset/empty -> 2 (adaptive, shipped default, 2026-12-13);
/// "0"/"off"/"false" -> 0; "1"/"on"/"true"/"always" -> 1 (rotate every
/// block); anything starting with 'a' -> 2 (adaptive, peak/RMS > 3.5).
/// Rotation is only consulted on the 4-bit key path (MBUFO_KV_Q4).
[[nodiscard]] constexpr int KvKeyRotateModeFor(
    std::string_view value) noexcept {
  if (value.empty())
    return 2;
  char c0 = value[0];
  if (c0 >= 'A' && c0 <= 'Z')
    c0 = static_cast<char>(c0 - 'A' + 'a');
  const auto iequals = [](std::string_view a, std::string_view b) noexcept {
    if (a.size() != b.size())
      return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
      char x = a[i], y = b[i];
      if (x >= 'A' && x <= 'Z')
        x = static_cast<char>(x - 'A' + 'a');
      if (y >= 'A' && y <= 'Z')
        y = static_cast<char>(y - 'A' + 'a');
      if (x != y)
        return false;
    }
    return true;
  };
  if (iequals(value, "0") || iequals(value, "off") || iequals(value, "false"))
    return 0;
  if (c0 == 'a')
    return 2;
  if (iequals(value, "1") || iequals(value, "on") || iequals(value, "true") ||
      iequals(value, "always"))
    return 1;
  return 1;
}

}  // namespace mbufo::core::compute::blocked_kv

#endif  // MBUFO_CORE_COMPUTE_ATTENTION_KV_ROTATE_MODE_HPP_
