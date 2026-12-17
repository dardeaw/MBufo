#include "qwen3_geometry.h"
#include "qwen3_layout.h"
#include "q4nx.h"
#include "utils.h"

#if !defined(QWEN3_GDN_IN_PROJ) || !defined(QWEN3_GDN_GATE_DIM)
#error "qwen3_hybrid_proj.cc needs -DQWEN3_GDN_IN_PROJ and -DQWEN3_GDN_GATE_DIM"
#endif

constexpr int pkt_id_to_gdn = 2;

using q4k_block_t = q4nx_block<Q4NX_ROW_BLOCK_SIZE, Q4NX_COL_BLOCK_SIZE>;

constexpr int x_prod_lock = QWEN3_PROJ_X_PROD_LOCK;
constexpr int x_cons_lock = QWEN3_PROJ_X_CONS_LOCK;
constexpr int w_prod_lock = QWEN3_PROJ_W_PROD_LOCK;
constexpr int w_cons_lock = QWEN3_PROJ_W_CONS_LOCK;
constexpr int y_prod_ping_lock = QWEN3_PROJ_Y_PROD_PING_LOCK;
constexpr int y_prod_pong_lock = QWEN3_PROJ_Y_PROD_PONG_LOCK;
constexpr int y_cons_ping_lock = QWEN3_PROJ_Y_CONS_PING_LOCK;
constexpr int y_cons_pong_lock = QWEN3_PROJ_Y_CONS_PONG_LOCK;

PingPong y_pingpong;
PingPong w_pingpong;
PingPong x_pingpong;

void linear_proj_q4nx(int M, int K, bf16 *x_ping, bf16 *x_pong,
                      q4k_block_t *w_ping, q4k_block_t *w_pong, bf16 *y_ping,
                      bf16 *y_pong, float *y_acc, bf16 *b_col_reduce_add,
                      const int32_t send_x_output, const uint32 pkt_id) {
  constexpr int m = Q4NX_ROW_BLOCK_SIZE;
  constexpr int k = Q4NX_COL_BLOCK_SIZE;

  uint32 *pkt_id_ping = reinterpret_cast<uint32 *>(y_ping + 14);
  uint32 *pkt_id_pong = reinterpret_cast<uint32 *>(y_pong + 14);

  for (int i = 0; i < M / m; i++) {
    zero_256<float, m>(y_acc);
    for (int j = 0; j < K / k; j++) {
      q4k_block_t *w_using = w_pingpong.next(w_ping, w_pong);
      bf16 *x_using = x_pingpong.next(x_ping, x_pong);
      _lock_acquire_p(w_using, w_cons_lock);
      _lock_acquire_p(x_using, x_cons_lock);
      bf16 *b_col_reduce_add_ptr = b_col_reduce_add + j * (k / 32);
      if (i == 0) {
        group_sums_32<k>(b_col_reduce_add_ptr, x_using);
      }
      q4nx_accumulate<m, k>(w_using, x_using, y_acc, b_col_reduce_add_ptr);
      _lock_release_p(w_using, w_prod_lock);
      _lock_release_p(x_using, x_prod_lock);
    }
    bf16 *y_using = y_pingpong.next(y_ping, y_pong);

    if (send_x_output != 0) {
      uint32 *pkt_id_using = y_pingpong.is_ping ? pkt_id_ping : pkt_id_pong;
      *pkt_id_using = pkt_id;
      if (y_pingpong.is_ping) {
        _lock_acquire_p(y_using, y_prod_ping_lock);
      } else {
        _lock_acquire_p(y_using, y_prod_pong_lock);
      }
      narrow_to_bf16<m>(y_using + 16, y_acc);
      if (y_pingpong.is_ping) {
        _lock_release_p(y_using, y_cons_ping_lock);
      } else {
        _lock_release_p(y_using, y_cons_pong_lock);
      }
    } else {
      if (y_pingpong.is_ping) {
        _down_lock_acquire_p(y_using, y_prod_ping_lock);
      } else {
        _down_lock_acquire_p(y_using, y_prod_pong_lock);
      }
      narrow_to_bf16<m>(y_using + 16 + m, y_acc);
      if (y_pingpong.is_ping) {
        _down_lock_release_p(y_using, y_cons_ping_lock);
      } else {
        _down_lock_release_p(y_using, y_cons_pong_lock);
      }
    }
  }
}

extern "C" {

void qwen3_hybrid_proj(bf16 *x_ping, bf16 *x_pong, q4k_block_t *w_ping,
                       q4k_block_t *w_pong, bf16 *y_ping, bf16 *y_pong,
                       float *y_acc, bf16 *b_col_reduce_add,
                       int32_t send_x_output) {
  // 3 GDN layers
  for (int g = 0; g < 3; ++g) {
    linear_proj_q4nx(QWEN3_GDN_IN_PROJ / MVM_CORES, MODEL_DIM, x_ping, x_pong,
                     w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add,
                     send_x_output, pkt_id_to_gdn);
    linear_proj_q4nx(MODEL_DIM / MVM_CORES, QWEN3_GDN_GATE_DIM, x_ping, x_pong,
                     w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add,
                     send_x_output, pkt_id_to_rms);
    linear_proj_q4nx((2 * INTERMEDIATE_SIZE) / MVM_CORES, MODEL_DIM, x_ping,
                     x_pong, w_ping, w_pong, y_ping, y_pong, y_acc,
                     b_col_reduce_add, send_x_output, pkt_id_to_glu);
    linear_proj_q4nx(MODEL_DIM / MVM_CORES, INTERMEDIATE_SIZE, x_ping, x_pong,
                     w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add,
                     send_x_output, pkt_id_to_rms);
  }
  // 1 Full-Attention layer
  {
    linear_proj_q4nx((DQ_PROJ + DK + DV) / MVM_CORES, MODEL_DIM, x_ping, x_pong,
                     w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add,
                     send_x_output, pkt_id_to_rope);
    linear_proj_q4nx(MODEL_DIM / MVM_CORES, DQ, x_ping, x_pong, w_ping, w_pong,
                     y_ping, y_pong, y_acc, b_col_reduce_add, send_x_output,
                     pkt_id_to_rms);
    linear_proj_q4nx((2 * INTERMEDIATE_SIZE) / MVM_CORES, MODEL_DIM, x_ping,
                     x_pong, w_ping, w_pong, y_ping, y_pong, y_acc,
                     b_col_reduce_add, send_x_output, pkt_id_to_glu);
    linear_proj_q4nx(MODEL_DIM / MVM_CORES, INTERMEDIATE_SIZE, x_ping, x_pong,
                     w_ping, w_pong, y_ping, y_pong, y_acc, b_col_reduce_add,
                     send_x_output, pkt_id_to_rms);
  }
}

}
