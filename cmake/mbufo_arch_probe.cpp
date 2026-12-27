// Configure-time arch probe (Windows HIP): prints the driver-reported
// gcnArchName of device 0 (e.g. "gfx1152") on stdout. CMakeLists uses
// it to pick CMAKE_HIP_ARCHITECTURES when MBUFO_HIP_ARCH is unset,
// because the driver-reported arch can differ from the CPU-name
// mapping (e.g. Radeon 860M "Strix Point" reports gfx1152).
#include <cstdio>

#include <hip/hip_runtime.h>

int main() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n <= 0) {
    return 1;
  }
  hipDeviceProp_t prop{};
  if (hipGetDeviceProperties(&prop, 0) != hipSuccess) {
    return 1;
  }
  std::printf("%s\n", prop.gcnArchName);
  return 0;
}
