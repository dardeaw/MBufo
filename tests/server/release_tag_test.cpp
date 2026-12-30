// Release tag ordering used by GET /admin/update/check.

#include "src/cli/serve/release_tag.hpp"

#include <iostream>
#include <string_view>

namespace {

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

bool Newer(std::string_view a, std::string_view b) {
  using namespace mbufo::server;
  return SemverGreater(ParseSemverTag(a), ParseSemverTag(b));
}

}  // namespace

int main() {
  using mbufo::server::ParseSemverTag;
  Expect(Newer("v1.9.6", "mbufo-v0.51.0"), "retired prefix must not win");
  Expect(!Newer("mbufo-v0.51.0", "v1.9.6"), "old release is not an update");
  Expect(Newer("v1.10.0", "v1.9.6"), "minor compares as a number");
  Expect(!Newer("v1.9.6", "v1.9.6"), "same release is not an update");
  Expect(ParseSemverTag("v1.9.6-rc1").patch == 6, "suffix is ignored");
  for (const std::string_view bad :
       {"", "v", "1.9.6", "v1.9", "v1.x.0", "windows-2026-11-02", "mbufo-1.2.3",
        "v1.9.", "v9999999.0.0"}) {
    Expect(!ParseSemverTag(bad).valid, bad);
  }
  return failures == 0 ? 0 : 1;
}
