#include "qwen3_geometry.h"
#include "qwen3_layout.h"
#include "utils.h"
#include "../common/activations.h"
#include "lut_based_ops.h"

template <int L>
void qwen3_glu_vec(bf16 *y, const bf16 *x) {
  const bf16 *gate_ptr = x + (L / 2);
  const bf16 *hid_ptr = x;
  bf16 *y_ptr = y;
  const aie::vector<bf16, 16> half_vec = aie::broadcast<bf16, 16>(0.5f);
  aie::accum<accfloat, 16> half_acc;
  half_acc.from_vector(half_vec);

  for (int i = 0; i < L / 2; i += 16) {
    aie::vector<bf16, 16> gate_vec = aie::load_v<16>(gate_ptr + i);
    aie::vector<bf16, 16> hid_vec = aie::load_v<16>(hid_ptr + i);
#if A_FUNC == A_GELU
    aie::vector<bf16, 16> act_vec = getGeluBf16(gate_vec);
#else
    aie::vector<bf16, 16> tanh_half = tanh_bf16_v16(aie::mul(gate_vec, half_vec));
    aie::vector<bf16, 16> sig = aie::mac(half_acc, tanh_half, half_vec).template to_vector<bf16>();
    aie::vector<bf16, 16> act_vec = aie::mul(gate_vec, sig);
#endif
    aie::vector<bf16, 16> y_vec = aie::mul(act_vec, hid_vec);
    aie::store_v(y_ptr + i, y_vec);
  }
}

extern "C" {
static bool is_x_ping = false;
static bool is_y_ping = false;

void qwen3_glu(bf16 *y, const bf16 *x_ping, const bf16 *x_pong,
               bf16 *y_ping, bf16 *y_pong) {
  constexpr int x_prod_lock = QWEN3_GLU_X_PROD_LOCK;
  constexpr int x_cons_lock = QWEN3_GLU_X_CONS_LOCK;
  constexpr int y_prod_lock = QWEN3_GLU_Y_PROD_LOCK;
  constexpr int y_cons_lock = QWEN3_GLU_Y_CONS_LOCK;
  static_assert((2 * INTERMEDIATE_SIZE) % GLU_SLICE == 0,
                "GLU_SLICE must divide 2 * INTERMEDIATE_SIZE");
  constexpr int chunks = (2 * INTERMEDIATE_SIZE) / GLU_SLICE;

  bf16 *y_it = y;
  for (int i = 0; i < chunks; i++) {
    is_x_ping = !is_x_ping;
    const bf16 *x_using = is_x_ping ? x_ping : x_pong;
    _lock_acquire_p(x_using, x_cons_lock);
    qwen3_glu_vec<GLU_SLICE>(y_it, x_using);
    y_it += GLU_SLICE / 2;
    _lock_release_p((void *)x_using, x_prod_lock);
  }

  for (int i = 0; i < O_DOWN_REPEATS; i++) {
    for (int j = 0; j < (INTERMEDIATE_SIZE / GLU_SLICE) * 2; j++) {
      is_y_ping = !is_y_ping;
      bf16 *y_using = is_y_ping ? y_ping : y_pong;
      _lock_acquire_p(y_using, y_prod_lock);
      copy_vectorized<bf16, GLU_SLICE / 2>(y_using, y + j * (GLU_SLICE / 2));
      _lock_release_p(y_using, y_cons_lock);
    }
  }
}
}
