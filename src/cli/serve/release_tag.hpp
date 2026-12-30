#pragma once

#include <string_view>
#include <tuple>

namespace mbufo::server {

/// A release tag: vX.Y.Z, or mbufo-vX.Y.Z as used up to v0.51.0. Both share
/// one version sequence. A -suffix on the patch is ignored.
struct SemverTag {
  int major{0};
  int minor{0};
  int patch{0};
  bool valid{false};
};

[[nodiscard]] inline SemverTag ParseSemverTag(std::string_view tag) {
  if (tag.starts_with("mbufo-"))
    tag.remove_prefix(6);
  if (!tag.starts_with('v'))
    return {};
  tag.remove_prefix(1);
  const auto parse_num = [](std::string_view sv, int* out) {
    if (sv.empty())
      return false;
    int v = 0;
    for (const char c : sv) {
      if (c < '0' || c > '9')
        return false;
      v = v * 10 + (c - '0');
      if (v > 999999)
        return false;
    }
    *out = v;
    return true;
  };
  const std::size_t d1 = tag.find('.');
  if (d1 == std::string_view::npos)
    return {};
  const std::size_t d2 = tag.find('.', d1 + 1);
  if (d2 == std::string_view::npos)
    return {};
  std::string_view patch = tag.substr(d2 + 1);
  patch = patch.substr(0, patch.find('-'));
  SemverTag res;
  res.valid = parse_num(tag.substr(0, d1), &res.major) &&
              parse_num(tag.substr(d1 + 1, d2 - d1 - 1), &res.minor) &&
              parse_num(patch, &res.patch);
  return res.valid ? res : SemverTag{};
}

[[nodiscard]] inline bool SemverGreater(const SemverTag& a,
                                        const SemverTag& b) {
  return std::tie(a.major, a.minor, a.patch) >
         std::tie(b.major, b.minor, b.patch);
}

}  // namespace mbufo::server
