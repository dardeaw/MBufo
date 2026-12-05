#pragma once
// Thread count for the host-side loops that surround NPU work (bf16
// conversion, fp32 accumulation, attention, norms).
//
// The physical cores, not every hardware thread: with the OpenMP default (all
// SMT siblings) these loops ran about 10x slower on the shared host because
// the extra threads spin-wait against the serving process.

#include <algorithm>
#include <cstddef>
#include <thread>
#include <vector>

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

/// fn(begin, end) over [0, n) split across up to HostThreads() threads
/// (serial when small). Independent iterations only.
template <class F>
inline void ParFor(std::size_t n, F&& fn, std::size_t min_chunk = 64) {
  const std::size_t hw = static_cast<std::size_t>(HostThreads());
  const std::size_t nt = std::min(hw, (n + min_chunk - 1) / min_chunk);
  if (nt <= 1) {
    fn(std::size_t{0}, n);
    return;
  }
  std::vector<std::thread> th;
  th.reserve(nt - 1);
  const std::size_t per = (n + nt - 1) / nt;
  for (std::size_t t = 1; t < nt; ++t) {
    const std::size_t b = t * per, e = std::min(n, b + per);
    if (b < e)
      th.emplace_back([&fn, b, e] { fn(b, e); });
  }
  fn(std::size_t{0}, std::min(n, per));
  for (auto& t : th)
    t.join();
}

}  // namespace mbufo::core::npu