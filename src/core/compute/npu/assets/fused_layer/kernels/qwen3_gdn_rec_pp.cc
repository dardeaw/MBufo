#include <aie_api/aie.hpp>
#include <stdint.h>

extern "C" {

void qwen3_gdn_rec_bf16_chunk(
    bfloat16 *restrict qkv_in,   // [T_CHUNK * 400]
    bfloat16 *restrict s_mat,    // [128 * 32] bf16 state
    bfloat16 *restrict o_out,    // [T_CHUNK * 32] = 1024 bf16
    int32_t t_chunk,
    int32_t reset_state,
    int32_t row_idx)
{
  if (reset_state) {
    aie::vector<bfloat16, 16> vz = aie::zeros<bfloat16, 16>();
    for (int i = 0; i < 128 * 32; i += 16) {
      aie::store_v(s_mat + i, vz);
    }
  }

  for (int t = 0; t < t_chunk; ++t) {
    bfloat16 *restrict tok = qkv_in + t * 400;
    bfloat16 *restrict q_p = tok;
    bfloat16 *restrict k_p = tok + 128;
    bfloat16 *restrict v_p = tok + 256 + row_idx * 32;
    float decay = *reinterpret_cast<float *>(tok + 384);
    float beta  = *reinterpret_cast<float *>(tok + 386);

    aie::vector<bfloat16, 16> v_decay_bf = aie::broadcast<bfloat16, 16>(static_cast<bfloat16>(decay));
    aie::vector<float, 16> v_decay = aie::broadcast<float, 16>(decay);
    aie::vector<float, 16> v_beta  = aie::broadcast<float, 16>(beta);

    aie::accum<accfloat, 16> acc_u0 = aie::zeros<accfloat, 16>();
    aie::accum<accfloat, 16> acc_u1 = aie::zeros<accfloat, 16>();

    for (int i = 0; i < 128; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(128, 128)
    {
      aie::vector<bfloat16, 16> vki = aie::broadcast<bfloat16, 16>(k_p[i]);
      aie::vector<bfloat16, 16> s0 = aie::load_v<16>(s_mat + i * 32);
      aie::vector<bfloat16, 16> s1 = aie::load_v<16>(s_mat + i * 32 + 16);
      acc_u0 = aie::mac(acc_u0, s0, vki);
      acc_u1 = aie::mac(acc_u1, s1, vki);
    }

    aie::vector<float, 16> u0 = aie::mul(acc_u0.to_vector<float>(), v_decay).to_vector<float>();
    aie::vector<float, 16> u1 = aie::mul(acc_u1.to_vector<float>(), v_decay).to_vector<float>();
    aie::accum<accfloat, 16> av0, av1;
    av0.from_vector(aie::load_v<16>(v_p));
    av1.from_vector(aie::load_v<16>(v_p + 16));
    aie::vector<bfloat16, 16> d0 = aie::mul(aie::sub(av0.to_vector<float>(), u0), v_beta).to_vector<bfloat16>();
    aie::vector<bfloat16, 16> d1 = aie::mul(aie::sub(av1.to_vector<float>(), u1), v_beta).to_vector<bfloat16>();

    aie::accum<accfloat, 16> acc_o0 = aie::zeros<accfloat, 16>();
    aie::accum<accfloat, 16> acc_o1 = aie::zeros<accfloat, 16>();

    for (int i = 0; i < 128; ++i)
    chess_prepare_for_pipelining
    chess_loop_range(128, 128)
    {
      aie::vector<bfloat16, 16> vki = aie::broadcast<bfloat16, 16>(k_p[i]);
      aie::vector<bfloat16, 16> vqi = aie::broadcast<bfloat16, 16>(q_p[i]);
      aie::vector<bfloat16, 16> s0 = aie::load_v<16>(s_mat + i * 32);
      aie::vector<bfloat16, 16> s1 = aie::load_v<16>(s_mat + i * 32 + 16);
      aie::vector<bfloat16, 16> sn0 = aie::mac(aie::mul(s0, v_decay_bf), d0, vki).to_vector<bfloat16>();
      aie::vector<bfloat16, 16> sn1 = aie::mac(aie::mul(s1, v_decay_bf), d1, vki).to_vector<bfloat16>();
      aie::store_v(s_mat + i * 32, sn0);
      aie::store_v(s_mat + i * 32 + 16, sn1);
      acc_o0 = aie::mac(acc_o0, sn0, vqi);
      acc_o1 = aie::mac(acc_o1, sn1, vqi);
    }

    bfloat16 *restrict o_p = o_out + t * 32;
    aie::store_v(o_p,      acc_o0.to_vector<bfloat16>());
    aie::store_v(o_p + 16, acc_o1.to_vector<bfloat16>());
  }
}

void qwen3_gdn_drain_s_slice(bfloat16 *restrict s_mat, int32_t s_off, bfloat16 *restrict dst_1k) {
  bfloat16 *restrict src = s_mat + s_off;
  for (int i = 0; i < 1024; i += 16) {
    aie::store_v(dst_1k + i, aie::load_v<16>(src + i));
  }
}

}
