// Two-slice RMSNorm for the element-wise overlay: a row of 2048 elements spans two 1024-element tiles (the same row of two
// consecutive device blocks). y = rms_norm(x) * w, rounded to bf16 after the normalisation and again after the weight
// (as the 1024-wide `rms` op followed by `mul` does).
#include "aie_arch.h"
#include "aie_kernel_utils.h"
#include "common/scalar_f32.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

constexpr unsigned kL2 = 64;
using bf16x = ::aie::vector<bfloat16, kL2>;
using facc = ::aie::accum<accfloat, kL2>;

__attribute__((noinline)) static void rms2_apply(const bfloat16 *restrict x, const bfloat16 *restrict w, bfloat16 *restrict o, const bf16x s_hi, const bf16x s_lo) {
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (unsigned i = 0; i < 1024 / kL2; i++) {
    bf16x v = ::aie::load_v<kL2>(x);
    bf16x t = ::aie::mac(::aie::mul(v, s_lo), v, s_hi).to_vector<bfloat16>();
    ::aie::store_v(o, ::aie::mul(t, ::aie::load_v<kL2>(w)).to_vector<bfloat16>());
    x += kL2; w += kL2; o += kL2;
  }
}

extern "C" {
void ovl_rms2(bfloat16 *a0, bfloat16 *a1, bfloat16 *w0, bfloat16 *w1, bfloat16 *o0, bfloat16 *o1, float eps) {
  ::aie::rounding_mode saved = ::aie::swap_rounding(aie::rounding_mode::conv_even);
  facc acc = ::aie::zeros<accfloat, kL2>();
  {
    const bfloat16 *restrict p = a0;
    const bfloat16 *restrict q = a1;
    AIE_LOOP_MIN_ITERATION_COUNT(1)
    for (unsigned i = 0; i < 1024 / kL2; i++) {
      acc = ::aie::mac_square(acc, ::aie::load_v<kL2>(p));
      acc = ::aie::mac_square(acc, ::aie::load_v<kL2>(q));
      p += kL2; q += kL2;
    }
  }
  const float inv = scalar_invsqrt(scalar_mul(::aie::reduce_add(acc.to_vector<float>()), ::aie::inv(2048.0f)) + eps);
  facc a;
  a.from_vector(::aie::broadcast<float, kL2>(inv));
  const bf16x s_hi = a.to_vector<bfloat16>();
  const bf16x s_lo = ::aie::msc(a, s_hi, ::aie::broadcast<bfloat16, kL2>(1.0f)).to_vector<bfloat16>();
  rms2_apply(a0, w0, o0, s_hi, s_lo);
  rms2_apply(a1, w1, o1, s_hi, s_lo);
  ::aie::set_rounding(saved);
}
}