#include "aie_kernel_utils.h"
#include "zero.h"
#include "q4nx.h"
#include "rms_norm.h"
#include "utils.h"

#include <aie_api/aie.hpp>
#include <stdint.h>

#if !defined(Q4NX_M_TILE) || !defined(Q4NX_K_TILE) || !defined(Q4NX_GROUP) ||  \
    !defined(FLM_GEMMA4_LM_HEAD_DIM)
#error "qwen3_lm_head.cc needs its geometry -D defined"
#endif

using q4nx_block_t = q4nx_block<Q4NX_M_TILE, Q4NX_K_TILE>;

namespace {
constexpr int M_TILE = Q4NX_M_TILE;
constexpr int K_TILE = Q4NX_K_TILE;
constexpr int GROUP = Q4NX_GROUP;
constexpr int DIM = FLM_GEMMA4_LM_HEAD_DIM;
constexpr int K_BLOCKS = DIM / K_TILE;
} // namespace

extern "C" {

void q4nx_lm_head_rms(bfloat16 *x, bfloat16 *b_group_sums) {
  event0();
  rms_norm<DIM>(x, x, x + DIM);
  for (int k = 0; k < K_BLOCKS; k++) {
    group_sums_32<K_TILE>(b_group_sums + k * (K_TILE / 32), x + k * K_TILE);
  }
  event1();
}

void q4nx_lm_head_zero(float *y_acc) {
  event0();
  zero_vectorized<float, M_TILE, 1, false>(y_acc);
  event1();
}

void q4nx_lm_head_block(const q4nx_block_t *w, const bfloat16 *x, float *y_acc,
                        const bfloat16 *b_group_sums, int k) {
  event0();
  q4nx_accumulate<M_TILE, K_TILE>(w, x + k * K_TILE, y_acc,
                                  b_group_sums + k * (K_TILE / 32));
  event1();
}

void q4nx_lm_head_epilogue(bfloat16 *y, const float *y_acc,
                           const float *softcap) {
  event0();
  narrow_to_bf16<M_TILE>(y, y_acc);
  if (*softcap > 0.0f) {
    aie::vector<bfloat16, M_TILE> y_vec = aie::load_v<M_TILE>(y);
    bfloat16 cap = (bfloat16)(*softcap);
    aie::accum<accfloat, M_TILE> scaled = aie::mul(y_vec, aie::inv(cap));
    y_vec = aie::tanh(scaled.template to_vector<float>());
    aie::store_v(y, aie::mul(y_vec, cap).template to_vector<bfloat16>());
  }
  event1();
}
}
