//===- layer_norm_affine.cc -------------------------------------*- C++ -*-===//
// LayerNorm with gamma and beta for AIE2P (bf16 rows, fp32 statistics).
//
//   y = ((x - mean) * inv_std) * gamma + beta
//
// The vendor kernel (norm/layer_norm.cc) has gamma = 1, beta = 0. Here the
// normalised value is formed as in the vendor kernel (x*s + c in fp32, s and c
// from two bf16 limbs of inv_std and mean), split into two bf16 limbs again
// (t = t_hi + t_lo), and then the affine pair is applied in the fp32
// accumulator: acc = beta + t_hi*gamma + t_lo*gamma. The row is rounded to bf16
// once, at the end, so the only extra error over the vendor kernel is gamma and
// beta being bf16.
//
// gb points at 2*cols bf16: gamma[cols] then beta[cols]. cols % 64 == 0.
//===----------------------------------------------------------------------===//

#include "aie_arch.h"
#include "aie_kernel_utils.h"
#include "common/scalar_f32.h"
#include <aie_api/aie.hpp>
#include <stdint.h>

constexpr unsigned kLanes = 64;
using bf16xN = ::aie::vector<bfloat16, kLanes>;
using f32_acc = ::aie::accum<accfloat, kLanes>;

// Two bf16 limbs of v in every lane, high first.
static inline void split2(float v, bf16xN &hi, bf16xN &lo) {
  f32_acc a;
  a.from_vector(::aie::broadcast<float, kLanes>(v));
  hi = a.to_vector<bfloat16>();
  lo = ::aie::msc(a, hi, ::aie::broadcast<bfloat16, kLanes>(1.0f))
           .to_vector<bfloat16>();
}

static void layer_norm_affine_aie2p(const bfloat16 *restrict input,
                                    const bfloat16 *restrict gb,
                                    bfloat16 *restrict output, int32_t cols) {
  event0();
  constexpr float epsilon = 1e-5f;
  const unsigned chunks = (uint32_t)cols / kLanes;
  const bfloat16 *restrict gamma = gb;
  const bfloat16 *restrict beta = gb + cols;

  const bf16xN one = ::aie::broadcast<bfloat16, kLanes>(1.0f);
  f32_acc sum = ::aie::zeros<accfloat, kLanes>();
  f32_acc sum_sq = ::aie::zeros<accfloat, kLanes>();
  {
    const bfloat16 *restrict p = input;
    AIE_LOOP_UNROLL(4)
    AIE_PREPARE_FOR_PIPELINING
    AIE_LOOP_MIN_ITERATION_COUNT(1)
    for (unsigned i = 0; i < chunks; i++) {
      bf16xN x = ::aie::load_v<kLanes>(p);
      sum = ::aie::mac(sum, x, one);
      sum_sq = ::aie::mac_square(sum_sq, x);
      p += kLanes;
    }
  }
  const float inv_cols = ::aie::inv(::aie::to_float<float>(cols));
  float mean = scalar_mul(::aie::reduce_add(sum.to_vector<float>()), inv_cols);
  float variance = scalar_mul_sub(
      scalar_mul(::aie::reduce_add(sum_sq.to_vector<float>()), inv_cols), mean,
      mean);
  bf16xN s_hi, s_lo, m_hi, m_lo;
  split2(scalar_invsqrt(variance + epsilon), s_hi, s_lo);
  split2(mean, m_hi, m_lo);
  f32_acc c = ::aie::negmul(m_lo, s_lo);
  c = ::aie::msc(c, m_lo, s_hi);
  c = ::aie::msc(c, m_hi, s_lo);
  c = ::aie::msc(c, m_hi, s_hi);

  const bfloat16 *restrict pi = input;
  const bfloat16 *restrict pg = gamma;
  const bfloat16 *restrict pb = beta;
  bfloat16 *restrict po = output;
  AIE_LOOP_UNROLL(2)
  AIE_PREPARE_FOR_PIPELINING
  AIE_LOOP_MIN_ITERATION_COUNT(1)
  for (unsigned i = 0; i < chunks; i++) {
    bf16xN x = ::aie::load_v<kLanes>(pi);
    f32_acc t = ::aie::mac(::aie::mac(c, x, s_lo), x, s_hi);
    bf16xN t_hi = t.to_vector<bfloat16>();
    bf16xN t_lo = ::aie::msc(t, t_hi, one).to_vector<bfloat16>();
    bf16xN g = ::aie::load_v<kLanes>(pg);
    bf16xN b = ::aie::load_v<kLanes>(pb);
    f32_acc y = ::aie::mac(::aie::zeros<accfloat, kLanes>(), b, one);
    y = ::aie::mac(y, t_hi, g);
    y = ::aie::mac(y, t_lo, g);
    ::aie::store_v(po, y.to_vector<bfloat16>());
    pi += kLanes;
    pg += kLanes;
    pb += kLanes;
    po += kLanes;
  }
  event1();
}

extern "C" {
void layer_norm_affine(bfloat16 *input, bfloat16 *gb, bfloat16 *output,
                       int32_t cols) {
  ::aie::rounding_mode saved_rounding =
      ::aie::swap_rounding(aie::rounding_mode::conv_even);
  layer_norm_affine_aie2p(input, gb, output, cols);
  ::aie::set_rounding(saved_rounding);
}
}