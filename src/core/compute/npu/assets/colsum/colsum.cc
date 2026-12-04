//===- colsum.cc ------------------------------------------------*- C++ -*-===//
// Scaled column sum over a stream of bf16 rows (mean pooling), AIE2P, one core.
//
//   out[c] = bf16( sum_rows x[row][c] * scale[c] )   with scale = 1/n (bf16) in every lane, supplied by the host and
// applied per row; the sum is fp32.
//
// Rows arrive one 1024-wide tile per call; fp32 accumulation across the whole stream. first != 0 starts a sum, last != 0
// writes the result.
//===----------------------------------------------------------------------===//

#include "aie_kernel_utils.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

constexpr unsigned kLanes = 64;
static float acc_buf[1024];

extern "C" {

void colsum_step(const bfloat16 *restrict x, const bfloat16 *restrict scale,
                 bfloat16 *restrict out, int32_t first, int32_t last) {
  event0();
  using f32_acc = ::aie::accum<accfloat, kLanes>;
  for (unsigned i = 0; i < 1024; i += kLanes) {
    f32_acc a;
    if (first != 0) {
      a = ::aie::zeros<accfloat, kLanes>();
    } else {
      a.from_vector(::aie::load_v<kLanes>(acc_buf + i));
    }
    // the scale (1/n, bf16) is applied per row so the accumulator ends as the mean
    a = ::aie::mac(a, ::aie::load_v<kLanes>(x + i), ::aie::load_v<kLanes>(scale + i));
    if (last != 0) {
      ::aie::store_v(out + i, a.to_vector<bfloat16>());
    } else {
      ::aie::store_v(acc_buf + i, a.to_vector<float>());
    }
  }
  event1();
}

} // extern "C"