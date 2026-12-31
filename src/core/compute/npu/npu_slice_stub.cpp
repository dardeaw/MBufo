// SPDX-License-Identifier: MIT
// Builds without the NPU backend: engines still call the deferred-slice hooks,
// so define them as "slicing off" (npu_slice_prefill.cpp has the real ones).

#include "src/core/compute/gemm/gemm.hpp"

namespace mbufo::core::compute::gemm {

bool NpuSlicesDeferred() {
  return false;
}

void NpuSliceSetBankCtx(SliceBankCtx* /*ctx*/) {}

bool NpuSliceDrainBankCtx(SliceBankCtx* /*ctx*/) {
  return true;  // nothing was submitted
}

}  // namespace mbufo::core::compute::gemm
