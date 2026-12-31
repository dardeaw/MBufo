#ifndef MBUFO_CORE_HIP_GPU_ARCH_HPP_
#define MBUFO_CORE_HIP_GPU_ARCH_HPP_

// The GPUs MBufo runs on: the RDNA 3.5 family gfx1150 (Strix Point), gfx1151
// (Strix Halo), gfx1152 (Krackan Point) and gfx1153. They share one instruction
// set. Kernels and host checks use these helpers and never name one chip,
// except where the hardware really differs (tools/ci/contract_audit.py enforces
// this).

#include <string_view>

// Device code: `#if MBUFO_GFX115X()`. Function-like on purpose: a file that
// forgets this header fails to compile instead of taking the generic path.
#if defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__) || \
    defined(__gfx1153__)
#define MBUFO_GFX115X() 1
#else
#define MBUFO_GFX115X() 0
#endif

namespace mbufo::hip {

inline constexpr std::string_view kSupportedGpuArchs =
    "gfx1150, gfx1151, gfx1152 or gfx1153";

/// Whether `arch` (a HIP gcnArchName, with or without feature suffixes) is one
/// of the supported GPUs.
[[nodiscard]] constexpr bool IsSupportedGpuArch(std::string_view arch) {
  arch = arch.substr(0, arch.find(':'));
  return arch == "gfx1150" || arch == "gfx1151" || arch == "gfx1152" ||
         arch == "gfx1153";
}

/// gfx1151 has 1.5 times the vector registers of its siblings, and rocBLAS
/// solution numbers recorded on it are valid there only.
[[nodiscard]] constexpr bool IsGfx1151(std::string_view arch) {
  return arch.substr(0, arch.find(':')) == "gfx1151";
}

}  // namespace mbufo::hip

#endif  // MBUFO_CORE_HIP_GPU_ARCH_HPP_
