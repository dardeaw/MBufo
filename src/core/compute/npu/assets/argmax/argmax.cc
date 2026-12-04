//===- argmax.cc ------------------------------------------------*- C++ -*-===//
// Running arg-max over a bf16 vector streamed in tiles, AIE2P, one core.
//
// state[4] (int32): [0] index of the maximum so far, [1] bits of the maximum (float), [2] number of elements seen.
// A call with first != 0 starts a new scan. Ties keep the lower index (the first maximum), as numpy's argmax does.
//===----------------------------------------------------------------------===//

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>
#include <string.h>


// maximum of n bf16 values (n % 32 == 0): lets a tile that cannot contain a new
// maximum / top-K entry be skipped without the scalar scan
static inline float tile_max_bf16(const bfloat16 *restrict x, int32_t n) {
  aie::vector<bfloat16, 32> m = aie::load_v<32>(x);
  for (int32_t i = 32; i < n; i += 32)
    m = aie::max(m, aie::load_v<32>(x + i));
  return (float)aie::reduce_max(m);
}

extern "C" {

void argmax_step(const bfloat16 *restrict x, int32_t *restrict state,
                 int32_t n, int32_t first) {
  event0();
  float best;
  int32_t idx, seen;
  if (first != 0) {
    best = -3.0e38f;
    idx = 0;
    seen = 0;
  } else {
    memcpy(&best, &state[1], sizeof(float));
    idx = state[0];
    seen = state[2];
  }
  if ((n & 31) == 0 && tile_max_bf16(x, n) <= best) {
    state[0] = idx;
    memcpy(&state[1], &best, sizeof(float));
    state[2] = seen + n;
    event1();
    return;
  }
  for (int32_t i = 0; i < n; i++) {
    const float v = (float)x[i];
    if (v > best) {
      best = v;
      idx = seen + i;
    }
  }
  state[0] = idx;
  memcpy(&state[1], &best, sizeof(float));
  state[2] = seen + n;
  event1();
}

} // extern "C"