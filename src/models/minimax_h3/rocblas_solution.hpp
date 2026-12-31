#ifndef MBUFO_MODELS_MINIMAX_H3_ROCBLAS_SOLUTION_HPP_
#define MBUFO_MODELS_MINIMAX_H3_ROCBLAS_SOLUTION_HPP_

#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>

#include "src/core/hip/gpu_arch.hpp"

namespace mbufo::models::minimax_h3 {

struct RocblasSolution {
  rocblas_gemm_algo algo{rocblas_gemm_algo_standard};
  rocblas_int index{0};
};

/// The solution recorded on gfx1151, or rocBLAS's own choice on the other GPUs,
/// where the number names nothing. Callers still check that repeats match.
[[nodiscard]] inline RocblasSolution PinnedOnGfx1151(rocblas_int index) {
  static const bool pinned = [] {
    int device = 0;
    hipDeviceProp_t properties{};
    return hipGetDevice(&device) == hipSuccess &&
           hipGetDeviceProperties(&properties, device) == hipSuccess &&
           mbufo::hip::IsGfx1151(properties.gcnArchName);
  }();
  return pinned ? RocblasSolution{rocblas_gemm_algo_solution_index, index}
                : RocblasSolution{};
}

}  // namespace mbufo::models::minimax_h3

#endif  // MBUFO_MODELS_MINIMAX_H3_ROCBLAS_SOLUTION_HPP_
