#include "qwen3_geometry.h"
#include "qwen3_layout.h"
#include "rms_norm.h"
#include "utils.h"
#if ATTN_OUTPUT_GATE
#include "../common/activations.h"
#include "lut_based_ops.h"
#endif

template <int Dh, int RotDim>
void apply_rope_t(bf16 *restrict y, bf16 *restrict x, bf16 *restrict cos_val,
                  bf16 *restrict sin_val) {
  constexpr int vector_size = 16;
  constexpr int Rot_2 = RotDim / 2;
  constexpr int F = Rot_2 / vector_size;
  bf16 *it_y_p1 = y;
  bf16 *it_y_p2 = y + Rot_2;
  bf16 *it_x_p1 = x;
  bf16 *it_x_p2 = x + Rot_2;
  bf16 *it_cos = cos_val;
  bf16 *it_sin = sin_val;

  for (int i = 0; i < F; i++) {
    aie::vector<bf16, vector_size> x1_vec = aie::load_v<vector_size>(it_x_p1);
    aie::vector<bf16, vector_size> x2_vec = aie::load_v<vector_size>(it_x_p2);
    aie::vector<bf16, vector_size> cos_vec = aie::load_v<vector_size>(it_cos);
    aie::vector<bf16, vector_size> sin_vec = aie::load_v<vector_size>(it_sin);
    aie::vector<bf16, vector_size> neg_sin_vec = aie::neg(sin_vec);
    aie::accum<accfloat, vector_size> C = aie::mul(x1_vec, cos_vec);
    C = aie::mac(C, x2_vec, neg_sin_vec);
    aie::accum<accfloat, vector_size> D = aie::mul(x1_vec, sin_vec);
    D = aie::mac(D, x2_vec, cos_vec);
    aie::store_v(it_y_p1, C.template to_vector<bf16>());
    aie::store_v(it_y_p2, D.template to_vector<bf16>());
    it_y_p1 += vector_size;
    it_y_p2 += vector_size;
    it_x_p1 += vector_size;
    it_x_p2 += vector_size;
    it_cos += vector_size;
    it_sin += vector_size;
  }
  if constexpr (RotDim < Dh) {
    copy_vectorized<bf16, Dh - RotDim>(y + RotDim, x + RotDim);
  }
}

template <int Dh, int RotDim>
void rotate_head(bf16 *restrict dst, bf16 *restrict src, bf16 *restrict rope_w,
                 bf16 *restrict norm_weight) {
  bf16 *cos_val = rope_w;
  bf16 *sin_val = rope_w + RotDim / 2;
#if QWEN3_DECODE_QK_NORM
  rms_norm<Dh>(src, src, norm_weight);
#endif
  apply_rope_t<Dh, RotDim>(dst, src, cos_val, sin_val);
}

#if ATTN_OUTPUT_GATE
template <int Dh>
void sigmoid_vec(bf16 *restrict dst, const bf16 *restrict src) {
  const aie::vector<bf16, 16> half_vec = aie::broadcast<bf16, 16>(0.5f);
  aie::accum<accfloat, 16> half_acc;
  half_acc.from_vector(half_vec);
  for (int i = 0; i < Dh; i += 16) {
    aie::vector<bf16, 16> g = aie::load_v<16>(src + i);
    aie::vector<bf16, 16> th = tanh_bf16_v16(aie::mul(g, half_vec));
    aie::vector<bf16, 16> sig = aie::mac(half_acc, th, half_vec).template to_vector<bf16>();
    aie::store_v(dst + i, sig);
  }
}

#endif

extern "C" {

// rope_w layout: [cos (RotDim/2), sin (RotDim/2), ..., q_norm_w (Dh), k_norm_w (Dh)]
// Note: q_norm_w starts at rope_w + Dh, k_norm_w at rope_w + 2*Dh.
void qwen3_rope(bf16 *restrict q, bf16 *restrict k, bf16 *restrict v,
                bf16 *restrict qkv_ping, bf16 *restrict qkv_pong,
                bf16 *restrict rope_w

) {
  constexpr int qkv_prod_lock = QWEN3_ROPE_QKV_PROD_LOCK;
  constexpr int qkv_cons_lock = QWEN3_ROPE_QKV_CONS_LOCK;
  constexpr int k_prod_lock = QWEN3_ROPE_K_PROD_LOCK;
  constexpr int k_cons_lock = QWEN3_ROPE_K_CONS_LOCK;
  constexpr int v_prod_lock = QWEN3_ROPE_V_PROD_LOCK;
  constexpr int v_cons_lock = QWEN3_ROPE_V_CONS_LOCK;
  constexpr int rope_prod_lock = QWEN3_ROPE_ROPE_PROD_LOCK;
  constexpr int rope_cons_lock = QWEN3_ROPE_ROPE_CONS_LOCK;
  static PingPong qkv_pingpong;

  _lock_acquire_p(rope_w, rope_cons_lock);

  for (int i = 0; i < NUM_ATTN_HEADS; i++) {
    bf16 *qkv_using = qkv_pingpong.acquire(qkv_ping, qkv_pong, qkv_cons_lock);
    rotate_head<DH, ROTARY_DIM>(q + i * DH, qkv_using, rope_w, rope_w + DH);
    _lock_release_p(qkv_using, qkv_prod_lock);
#if ATTN_OUTPUT_GATE
    bf16 *gate_using = qkv_pingpong.acquire(qkv_ping, qkv_pong, qkv_cons_lock);
    sigmoid_vec<DH>(q + NUM_ATTN_HEADS * DH + i * DH, gate_using);
    _lock_release_p(gate_using, qkv_prod_lock);
#endif
  }

  _lock_acquire_p(k, k_prod_lock, 1);
  for (int i = 0; i < NUM_KV_HEADS; i++) {
    bf16 *qkv_using = qkv_pingpong.acquire(qkv_ping, qkv_pong, qkv_cons_lock);
    rotate_head<DH, ROTARY_DIM>(k + i * DH, qkv_using, rope_w, rope_w + DH + DH);
    _lock_release_p(qkv_using, qkv_prod_lock);
  }
  _lock_release_p(k, k_cons_lock, 1);

  _lock_acquire_p(v, v_prod_lock, 1);
  for (int i = 0; i < NUM_KV_HEADS; i++) {
    bf16 *qkv_using = qkv_pingpong.acquire(qkv_ping, qkv_pong, qkv_cons_lock);
    copy_vectorized<bf16, DH>(v + i * DH, qkv_using);
    _lock_release_p(qkv_using, qkv_prod_lock);
  }
  _lock_release_p(v, v_cons_lock, 1);
  _lock_release_p(rope_w, rope_prod_lock);
}

}
