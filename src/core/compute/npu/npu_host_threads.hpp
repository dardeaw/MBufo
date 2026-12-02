#pragma once
// Thread count for the host-side loops that surround NPU work (bf16
// conversion, fp32 accumulation, attention, norms).
//
// The physical cores, not every hardware thread: with the OpenMP default (all
// SMT siblings) these loops ran about 10x slower on the shared host because
// the extra threads spin-wait against the serving process.

#include <algorithm>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace mbufo::core::npu {

[[nodiscard]] inline int HostThreads() noexcept {
  static const int n = [] {
#ifdef _OPENMP
    return std::max(1, std::min(16, omp_get_max_threads()));
#else
    return 1;
#endif
  }();
  return n;
}

}  // namespace mbufo::core::npu