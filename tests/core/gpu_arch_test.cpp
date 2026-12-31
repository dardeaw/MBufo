#include "src/core/hip/gpu_arch.hpp"

#include <cstdio>

using mbufo::hip::IsGfx1151;
using mbufo::hip::IsSupportedGpuArch;

int main() {
  int failures = 0;
  const auto expect = [&failures](bool ok, const char* what) {
    if (!ok) {
      std::fprintf(stderr, "FAIL: %s\n", what);
      ++failures;
    }
  };
  for (const char* arch : {"gfx1150", "gfx1151", "gfx1152", "gfx1153"})
    expect(IsSupportedGpuArch(arch), arch);
  expect(IsSupportedGpuArch("gfx1152:sramecc-:xnack-"), "feature suffixes");
  for (const char* arch : {"", "gfx115", "gfx1154", "gfx11510", "gfx1100"})
    expect(!IsSupportedGpuArch(arch), "another GPU must be refused");
  expect(IsGfx1151("gfx1151:xnack-") && !IsGfx1151("gfx1152"), "gfx1151 only");
  expect(!MBUFO_GFX115X(), "host code is not device code");
  return failures == 0 ? 0 : 1;
}
