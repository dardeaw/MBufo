#include "qwen3_geometry.h"
#include "qwen3_layout.h"
#include "rms_norm.h"
#include "utils.h"

extern "C" {

// Standard Qwen3 2-norm + 2-residual stage (no Gemma4 PLE).
// w holds [input_layernorm (MODEL_DIM), post_attention_layernorm (MODEL_DIM)].
void qwen3_rms_residual(bf16 *restrict y, bf16 *restrict x_ping,
                        bf16 *restrict x_pong, bf16 *restrict y_final,
                        bf16 *restrict w, bf16 *restrict x_temp_buf) {
  constexpr int w_prod_lock = QWEN3_RMS_W_PROD_LOCK;
  constexpr int w_cons_lock = QWEN3_RMS_W_CONS_LOCK;
  constexpr int y_prod_lock = QWEN3_RMS_Y_PROD_LOCK;
  constexpr int y_cons_lock = QWEN3_RMS_Y_CONS_LOCK;
  constexpr int x_prod_lock = QWEN3_RMS_X_PROD_LOCK;
  constexpr int x_cons_lock = QWEN3_RMS_X_CONS_LOCK;
  constexpr int out_prod_lock = QWEN3_RMS_OUT_PROD_LOCK;
  constexpr int out_cons_lock = QWEN3_RMS_OUT_CONS_LOCK;

  uint32_t *pkt_id_ptr = reinterpret_cast<uint32_t *>(y + 14);
  bf16 *w_input_ln = w;
  bf16 *w_post_attn_ln = w + MODEL_DIM;
  bf16 *x_buf = x_temp_buf;
  bf16 *temp_buf = x_temp_buf + MODEL_DIM;

  static PingPong x_pingpong;

  // 1. Input RMSNorm -> broadcast to proj_main for QKV
  bf16 *x = x_pingpong.next(x_ping, x_pong);
  _lock_acquire_p(x, x_cons_lock);
  _lock_acquire_p(w, w_cons_lock);
  *pkt_id_ptr = 0;
  copy_vectorized<bf16, MODEL_DIM>(x_buf, x);
  rms_norm<MODEL_DIM>(y + 16, x_buf, w_input_ln);
  _lock_release_p(x, x_prod_lock);
  _lock_release_p(y, y_cons_lock, QKV_REPEATS);

  // 2. Receive O_proj output -> residual add -> Post-attention RMSNorm -> Gate+Up
  _lock_acquire_p(x, x_cons_lock);
  _lock_acquire_p(y, y_prod_lock, QKV_REPEATS);
  *pkt_id_ptr = 0;
  x = x_pingpong.next(x_ping, x_pong);
  residual_add<MODEL_DIM>(temp_buf, x_buf, x);
  _lock_release_p(x, x_prod_lock);
  copy_vectorized<bf16, MODEL_DIM>(x_buf, temp_buf);
  rms_norm<MODEL_DIM>(y + 16, x_buf, w_post_attn_ln);
  _lock_release_p(y, y_cons_lock, UP_GATE_REPEATS);

  // 3. Receive Down_proj output -> final residual add -> output to x_shim
  _lock_acquire_p(x, x_cons_lock);
  _lock_acquire_p(y, y_prod_lock, UP_GATE_REPEATS);
  x = x_pingpong.next(x_ping, x_pong);
  _lock_acquire_p(y_final, out_prod_lock, 1);
  residual_add<MODEL_DIM>(y_final, x_buf, x);
  _lock_release_p(w, w_prod_lock);
  _lock_release_p(x, x_prod_lock);
  _lock_release_p(y_final, out_cons_lock, 1);
}

}
