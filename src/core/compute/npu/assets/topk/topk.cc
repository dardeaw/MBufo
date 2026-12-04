//===- topk.cc --------------------------------------------------*- C++ -*-===//
// Running top-K (K = TOPK_K, default 64) over a bf16 vector streamed in tiles, AIE2P, one core.
//
// state (int32[2K + 4]): [0, K) indices, [K, 2K) the values as float bits, both sorted by value descending;
// [2K] number of elements seen. A call with first != 0 starts a new scan. Equal values keep the lower index first.
//===----------------------------------------------------------------------===//

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>
#include <string.h>

#ifndef TOPK_K
#define TOPK_K 64
#endif

extern "C" {

void topk_step(const bfloat16 *restrict x, int32_t *restrict state, int32_t n,
               int32_t first) {
  event0();
  int32_t *idx = state;
  float *val = (float *)(state + TOPK_K);
  int32_t seen;
  if (first != 0) {
    for (int32_t j = 0; j < TOPK_K; j++) {
      idx[j] = 0;
      val[j] = -3.0e38f;
    }
    seen = 0;
  } else {
    seen = state[2 * TOPK_K];
  }
  float floor_v = val[TOPK_K - 1];
  for (int32_t i = 0; i < n; i++) {
    const float v = (float)x[i];
    if (v > floor_v) {
      int32_t j = TOPK_K - 1;
      while (j > 0 && val[j - 1] < v) {
        val[j] = val[j - 1];
        idx[j] = idx[j - 1];
        j--;
      }
      val[j] = v;
      idx[j] = seen + i;
      floor_v = val[TOPK_K - 1];
    }
  }
  state[2 * TOPK_K] = seen + n;
  event1();
}

} // extern "C"