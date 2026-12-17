#include "qwen3_geometry.h"
#include "qwen3_layout.h"
#include "decode_attn_qk_common.h"
#include "decode_lut_exp.h"
#include "utils.h"

constexpr int NUM_KV_PAIRS = NUM_KV_HEADS / 2;
constexpr int k_prod_lock = QWEN3_ATTN_QK_K_PROD_LOCK;
constexpr int k_cons_lock = QWEN3_ATTN_QK_K_CONS_LOCK;
constexpr int l_prod_lock = QWEN3_ATTN_QK_L_PROD_LOCK;

template <unsigned colQ, unsigned r, unsigned s, unsigned t>
void qwen3_qk_step(bf16 *__restrict pQ, bf16 *__restrict pK,
                   bf16 *__restrict pY, bf16 *__restrict m, float *__restrict c,
                   aie::mask<16> &mask, bool is_first, bool is_up, int j) {
  using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;
  bfloat16 *__restrict pY1 = pY;
  bf16 *__restrict pK1 = pK;
  bf16 *__restrict pK2 = pK + 1 * MMUL::size_B;
  bf16 *__restrict pQ1 = pQ;

  MMUL C00(aie::zeros<bf16, MMUL::size_C>());
  MMUL C01(aie::zeros<bf16, MMUL::size_C>());

  for (unsigned i = 0; i < colQ; ++i) {
    aie::vector<bf16, MMUL::size_A> A0 = aie::load_v<MMUL::size_A>(pQ1);
    pQ1 += NUM_ATTN_HEADS * 8;
    aie::vector<bf16, MMUL::size_B> B0 =
        aie::transpose(aie::load_v<MMUL::size_B>(pK1), 8, 8);
    pK1 += MMUL::size_B * 2;
    aie::vector<bf16, MMUL::size_B> B1 =
        aie::transpose(aie::load_v<MMUL::size_B>(pK2), 8, 8);
    pK2 += MMUL::size_B * 2;
    C00.mac(A0, B0);
    C01.mac(A0, B1);
  }
  auto c0f = aie::mul(C00.template to_vector<float>(), (float)(ATTN_SCALE));
  auto c1f = aie::mul(C01.template to_vector<float>(), (float)(ATTN_SCALE));
  auto mout0 = aie::interleave_zip(c0f.template to_vector<bf16>(),
                                   c1f.template to_vector<bf16>(), 8);
  aie::vector<bf16, 32> mout2, mout3;
  if (is_up) {
    mout2 = aie::filter_even(mout0.first, 32);
    mout3 = aie::filter_odd(mout0.first, 32);
  } else {
    mout2 = aie::filter_even(mout0.second, 32);
    mout3 = aie::filter_odd(mout0.second, 32);
  }
  aie::vector<bf16, 16> out[4];
  out[0] = aie::filter_even(mout2, 16);
  out[1] = aie::filter_odd(mout2, 16);
  out[2] = aie::filter_even(mout3, 16);
  out[3] = aie::filter_odd(mout3, 16);

  AIE_LOOP_UNROLL_FULL
  for (int h = 0; h < Q_HEADS_PER_GROUP; h++) {
    int oi = (Q_HEADS_PER_GROUP <= 2) ? (j * Q_HEADS_PER_GROUP + h) : h;
    aie::vector<bf16, 16> vec = update(m + h, c + h, out[oi], mask, is_first);
    aie::store_v(pY1, vec);
    pY1 += 16;
  }
  pY1 += 16 * ATTN_GROUPS_PADDING;
}

static PingPong k_pingpong;

extern "C" {

void qwen3_attn_qk_begin(bf16 *m) {
  static const aie::vector<bf16, 16> neg_inf =
      aie::broadcast<bf16, 16>(-0x1.FEp127f);
  for (int p = 0; p < NUM_KV_PAIRS; p++) {
    aie::store_v(m + p * 16, neg_inf);
  }
  _lock_release(l_prod_lock);
}

#if ATTN_OUTPUT_GATE
void qwen3_attn_qk_prep_gate(bf16 *q_in, bf16 *q_tr, bf16 *gate_out) {
  copy_vectorized<bf16, NUM_ATTN_HEADS * DH>(gate_out, q_in + NUM_ATTN_HEADS * DH);
  for (int b = 0; b < DH / 8; b++) {
    for (int h = 0; h < NUM_ATTN_HEADS; h++) {
      bf16 *src = q_in + h * DH + b * 8;
      bf16 *dst = q_tr + (b * NUM_ATTN_HEADS + h) * 8;
      for (int k = 0; k < 8; k++) {
        dst[k] = src[k];
      }
    }
  }
}

#endif

void qwen3_attn_qk_half(bf16 *q, bf16 *k_ping, bf16 *k_pong, bf16 *s, bf16 *m,
                        float *c_local, int pair, int j, int iter, int L0) {
  static const aie::vector<int, 16> idx = aie::vector<int, 16>(
      1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
  _lock_acquire(k_cons_lock);
  bf16 *k = k_pingpong.next(k_ping, k_pong);

  int i = L0 - 16 * iter;
  bool is_first = (iter == 0);
  aie::mask<16> mask = aie::le(idx, (i < 16) ? i : 16);
  bool is_up = (Q_HEADS_PER_GROUP <= 2) ? ((pair & 1) == 0) : (j == 0);
  int q_off = (Q_HEADS_PER_GROUP <= 2) ? ((pair / 2) * 64) : (pair * 64);
  qwen3_qk_step<DH / 8, GQA_R, GQA_S, GQA_T>(
      q + q_off, k, s + j * 4 * 16,
      m + pair * 16 + j * 4, c_local + pair * 8 + j * 4, mask, is_first, is_up, j);

  _lock_release(k_prod_lock);
}

void qwen3_attn_qk_store_c(bf16 *s, float *c_local, int pair) {
  float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);
  aie::vector<float, 8> c_vec = aie::load_v<8>(c_local + pair * 8);
  aie::store_v(c, c_vec);
}

}
