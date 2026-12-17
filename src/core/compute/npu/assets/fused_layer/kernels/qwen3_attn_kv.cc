#include "qwen3_geometry.h"
#include "qwen3_layout.h"
#include "lut_based_ops.h"
#include "utils.h"

constexpr int NUM_KV_PAIRS = NUM_KV_HEADS / 2;
constexpr int v_prod_lock = QWEN3_ATTN_KV_V_PROD_LOCK;
constexpr int v_cons_lock = QWEN3_ATTN_KV_V_CONS_LOCK;
constexpr int o_prod_lock = QWEN3_ATTN_KV_O_PROD_LOCK;
constexpr int o_cons_lock = QWEN3_ATTN_KV_O_CONS_LOCK;
constexpr int l_cons_lock = QWEN3_ATTN_KV_L_CONS_LOCK;

inline void load_split_s(bf16 *__restrict pS, aie::vector<bf16, 64> &S0,
                         aie::vector<bf16, 64> &S1) {
  aie::vector<bf16, 64> S_up = aie::load_v<64>(pS);
  aie::vector<bf16, 64> S_down = aie::load_v<64>(pS + 64);
  aie::vector<bf16, 32> S10 = aie::filter_even(S_up, 8);
  aie::vector<bf16, 32> S11 = aie::filter_odd(S_up, 8);
  aie::vector<bf16, 32> S20 = aie::filter_even(S_down, 8);
  aie::vector<bf16, 32> S21 = aie::filter_odd(S_down, 8);
  S0 = aie::concat(S10, S20);
  S1 = aie::concat(S11, S21);
}

inline aie::vector<float, 64> broadcast_c(const float *c) {
  return aie::concat(
      aie::broadcast<float, 8>(c[0]), aie::broadcast<float, 8>(c[1]),
      aie::broadcast<float, 8>(c[2]), aie::broadcast<float, 8>(c[3]),
      aie::broadcast<float, 8>(c[4]), aie::broadcast<float, 8>(c[5]),
      aie::broadcast<float, 8>(c[6]), aie::broadcast<float, 8>(c[7]));
}

template <int N, int LANES>
void calculate_y(float *__restrict y, float *__restrict c) {
  const aie::vector<float, 64> C8 = broadcast_c(c);
  aie::vector<float, LANES> CORRECT;
  if constexpr (LANES == 128)
    CORRECT = aie::concat(C8, C8);
  else
    CORRECT = C8;
  for (int i = 0; i < N / LANES; i++) {
    aie::vector<float, LANES> y_vec = aie::load_v<LANES>(y);
    aie::accum<accfloat, LANES> y_acc = aie::mul(y_vec, CORRECT);
    aie::store_v(y, y_acc.template to_vector<float>());
    y += LANES;
  }
}

static void calculate_l(bf16 *__restrict pS, float *__restrict c,
                        float *__restrict l) {
  aie::vector<float, 8> sums;
  for (int i = 0; i < 8; i++) {
    aie::vector<bf16, 16> s_vec = aie::load_v<16>(pS);
    sums.set(aie::reduce_add(s_vec), i);
    pS += 16;
  }
  aie::vector<float, 8> l_v = aie::load_v<8>(l);
  aie::vector<float, 8> c_v = aie::load_v<8>(c);
  aie::accum<accfloat, 8> prod = aie::mul(l_v, c_v);
  aie::store_v(l, aie::add(prod.to_vector<float>(), sums));
}

template <unsigned colQ, unsigned r, unsigned s, unsigned t, bool IS_UP>
void attn_fv_impl(bf16 *__restrict pS, bf16 *__restrict pV,
                  float *__restrict pY) {
  using MMUL = aie::mmul<r, s, t, bf16, bf16, accfloat>;
  float *__restrict pY1 = pY;
  aie::vector<bf16, MMUL::size_A> S0, S1;
  load_split_s(pS, S0, S1);
  bf16 *__restrict pV1 = pV;

  for (unsigned j = 0; j < colQ; ++j) {
    bf16 *__restrict pV0 = pV1 + j * MMUL::size_B * 2;
    aie::vector<bf16, MMUL::size_B> V0 = aie::load_v<MMUL::size_B>(pV0);
    aie::vector<float, MMUL::size_C> acc_Y0 = aie::load_v<MMUL::size_C>(pY1);
    MMUL Y0(acc_Y0);
    Y0.mac(S0, V0);
    V0 = aie::load_v<MMUL::size_B>(pV0 + MMUL::size_B);
    Y0.mac(S1, V0);
    if constexpr (IS_UP) {
      aie::store_v(pY1, Y0.template to_vector<float>().template extract<32>(0));
    } else {
      aie::store_v(pY1 + 32, Y0.template to_vector<float>().template extract<32>(1));
    }
    pY1 += MMUL::size_C;
  }
}

static PingPong v_pingpong;

extern "C" {

void qwen3_attn_kv_begin(float *y, float *l) {
  zero_256<float, NUM_KV_PAIRS * 8 * DH>(y);
  const aie::vector<float, 8> zero = aie::broadcast<float, 8>(0);
  for (int p = 0; p < NUM_KV_PAIRS; p++) {
    aie::store_v(l + p * 16, zero);
    aie::store_v(l + p * 16 + 8, zero);
  }
  _down_lock_acquire(l_cons_lock);
}

void qwen3_attn_kv_s_begin(bf16 *s, float *y, float *l, int pair) {
  float *c = (float *)(s + Q_HEADS_PADDED_PER_CU * 16);
  calculate_l(s, c, l + pair * 16);
  calculate_y<8 * DH, 128>(y + pair * 8 * DH, c);
}

void qwen3_attn_kv_v_half(bf16 *s, bf16 *v_ping, bf16 *v_pong, float *y,
                          int pair, int j) {
  _lock_acquire(v_cons_lock);
  bf16 *v = v_pingpong.next(v_ping, v_pong);
  if (j == 0) {
    attn_fv_impl<DH / 8, GQA_R, GQA_S, GQA_T, true>(s, v, y + pair * 8 * DH);
  } else {
    attn_fv_impl<DH / 8, GQA_R, GQA_S, GQA_T, false>(s, v, y + pair * 8 * DH);
  }
  _lock_release(v_prod_lock);
}

void qwen3_attn_kv_finish(float *y, bf16 *o, float *l
#if ATTN_OUTPUT_GATE
                          , bf16 *gate
#endif
) {
  _lock_acquire_p(o, o_prod_lock, O_DOWN_REPEATS);
  for (int pair = 0; pair < NUM_KV_PAIRS; pair++) {
    float *yp = y + pair * 8 * DH;
    float *lp = l + pair * 16;
    for (int kv_h = 0; kv_h < 2; kv_h++) {
      for (int h = 0; h < Q_HEADS_PER_GROUP; h++) {
        const int slot = kv_h * 4 + h;
        bf16 inv_l = (bf16)(1.0f / lp[slot]);
        const int out_head = (pair * 2 + kv_h) * Q_HEADS_PER_GROUP + h;
        bf16 *dst = o + out_head * DH;
        for (int b = 0; b < DH / 8; b++) {
          float *src = yp + b * 64 + slot * 8;
          for (int k = 0; k < 8; k++) {
            float val = src[k] * (float)inv_l;
#if ATTN_OUTPUT_GATE
            val *= (float)gate[out_head * DH + b * 8 + k];
#endif
            dst[b * 8 + k] = (bf16)val;
          }
        }
      }
    }
  }
  _lock_release_p(o, o_cons_lock, O_DOWN_REPEATS);
}

}
