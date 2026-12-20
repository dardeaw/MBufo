#include <aie_api/aie.hpp>
#include <stdint.h>
#include "common/activations.h"
#include "lut_based_ops.h"
#include "rms_norm.h"

extern "C" {

static inline aie::vector<float, 16> v_exp_f32(aie::vector<float, 16> x) {
  x = aie::min(aie::max(x, aie::broadcast<float, 16>(-80.0f)), aie::broadcast<float, 16>(80.0f));
  aie::vector<float, 16> log2e = aie::broadcast<float, 16>(1.4426950408889634f);
  aie::vector<float, 16> ln2   = aie::broadcast<float, 16>(0.6931471805599453f);
  aie::vector<float, 16> kf_v  = aie::mul(x, log2e).to_vector<float>();
  aie::vector<int32_t, 16> ki  = aie::to_fixed<int32_t>(kf_v, 0);
  aie::vector<float, 16> k_f   = aie::to_float(ki, 0);
  aie::vector<float, 16> r     = aie::sub(x, aie::mul(k_f, ln2).to_vector<float>());
  aie::vector<float, 16> p     = aie::broadcast<float, 16>(0.04166667f);
  p = aie::mac(aie::mul(p, r), aie::broadcast<float, 16>(1.0f), aie::broadcast<float, 16>(0.16666667f)).to_vector<float>();
  p = aie::mac(aie::mul(p, r), aie::broadcast<float, 16>(1.0f), aie::broadcast<float, 16>(0.5f)).to_vector<float>();
  p = aie::mac(aie::mul(p, r), aie::broadcast<float, 16>(1.0f), aie::broadcast<float, 16>(1.0f)).to_vector<float>();
  p = aie::mac(aie::mul(p, r), aie::broadcast<float, 16>(1.0f), aie::broadcast<float, 16>(1.0f)).to_vector<float>();
  aie::vector<int32_t, 16> exp_bits = aie::upshift(aie::add(ki, aie::broadcast<int32_t, 16>(127)), 23);
  aie::vector<float, 16> pow2k = aie::vector_cast<float>(exp_bits);
  return aie::mul(p, pow2k).to_vector<float>();
}

void qwen3_gdn_conv1d_1024(
    bfloat16 *restrict x_cur,
    bfloat16 *restrict cs_in,
    bfloat16 *restrict cw,
    bfloat16 *restrict y_out,
    bfloat16 *restrict cs_out)
{
  const aie::vector<bfloat16, 16> half_vec = aie::broadcast<bfloat16, 16>(0.5f);
  aie::accum<accfloat, 16> half_acc;
  half_acc.from_vector(half_vec);

  bfloat16 *restrict cs0 = cs_in;
  bfloat16 *restrict cs1 = cs_in + 1024;
  bfloat16 *restrict cs2 = cs_in + 2048;
  bfloat16 *restrict cw0 = cw;
  bfloat16 *restrict cw1 = cw + 1024;
  bfloat16 *restrict cw2 = cw + 2048;
  bfloat16 *restrict cw3 = cw + 3072;
  bfloat16 *restrict co0 = cs_out;
  bfloat16 *restrict co1 = cs_out + 1024;
  bfloat16 *restrict co2 = cs_out + 2048;

  for (int i = 0; i < 1024; i += 16)
  chess_prepare_for_pipelining
  chess_loop_range(64, 64)
  {
    aie::vector<bfloat16, 16> v0 = aie::load_v<16>(cs0 + i);
    aie::vector<bfloat16, 16> v1 = aie::load_v<16>(cs1 + i);
    aie::vector<bfloat16, 16> v2 = aie::load_v<16>(cs2 + i);
    aie::vector<bfloat16, 16> vx = aie::load_v<16>(x_cur + i);

    aie::store_v(co0 + i, v1);
    aie::store_v(co1 + i, v2);
    aie::store_v(co2 + i, vx);

    aie::accum<accfloat, 16> acc = aie::mul(v0, aie::load_v<16>(cw0 + i));
    acc = aie::mac(acc, v1, aie::load_v<16>(cw1 + i));
    acc = aie::mac(acc, v2, aie::load_v<16>(cw2 + i));
    acc = aie::mac(acc, vx, aie::load_v<16>(cw3 + i));
    aie::vector<bfloat16, 16> dot = acc.to_vector<bfloat16>();

    aie::vector<bfloat16, 16> tanh_half = tanh_bf16_v16(aie::mul(dot, half_vec));
    aie::vector<bfloat16, 16> sig = aie::mac(half_acc, tanh_half, half_vec).to_vector<bfloat16>();
    aie::store_v(y_out + i, aie::mul(dot, sig).to_vector<bfloat16>());
  }
}

void qwen3_gdn_copy_1024(bfloat16 *restrict src, bfloat16 *restrict dst) {
  for (int i = 0; i < 1024; i += 16) {
    aie::store_v(dst + i, aie::load_v<16>(src + i));
  }
}

void qwen3_gdn_copy_off(bfloat16 *restrict src, bfloat16 *restrict dst_base, int32_t dst_off) {
  bfloat16 *restrict dst = dst_base + dst_off;
  for (int i = 0; i < 1024; i += 16) {
    aie::store_v(dst + i, aie::load_v<16>(src + i));
  }
}

void qwen3_gdn_copy_off_z(bfloat16 *restrict src, bfloat16 *restrict dst_base, int32_t dst_off) {
  bfloat16 *restrict dst = dst_base + dst_off;
  for (int i = 0; i < 1024; i += 16) { aie::store_v(dst + i, aie::load_v<16>(src + i)); }
}

void qwen3_gdn_copy_off8(bfloat16 *restrict src, bfloat16 *restrict dst_base, int32_t dst_off) {
  bfloat16 *restrict dst = dst_base + dst_off;
  for (int i = 0; i < 1024; i += 16) {
    aie::store_v(dst + i, aie::load_v<16>(src + i));
  }
}

void qwen3_gdn_decay_beta_16(
    bfloat16 *restrict a_bf,
    bfloat16 *restrict b_bf,
    float *restrict dt_bias,
    float *restrict neg_exp_a_log,
    float *restrict decay_out,
    float *restrict beta_out)
{
  const aie::vector<bfloat16, 16> half_vec = aie::broadcast<bfloat16, 16>(0.5f);
  aie::accum<accfloat, 16> half_acc;
  half_acc.from_vector(half_vec);
  aie::vector<bfloat16, 16> bv = aie::load_v<16>(b_bf);
  aie::vector<bfloat16, 16> th = tanh_bf16_v16(aie::mul(bv, half_vec));
  aie::vector<float, 16> beta_v = aie::mac(half_acc, th, half_vec).to_vector<float>();
  aie::store_v(beta_out, beta_v);

  aie::accum<accfloat, 16> aa;
  aa.from_vector(aie::load_v<16>(a_bf));
  aie::vector<float, 16> x = aie::add(aa.to_vector<float>(), aie::load_v<16>(dt_bias));
  aie::vector<float, 16> abs_x = aie::abs(x);
  aie::vector<float, 16> emx = v_exp_f32(aie::mul(abs_x, aie::broadcast<float, 16>(-1.0f)).to_vector<float>());
  aie::vector<float, 16> lp = aie::sub(aie::broadcast<float, 16>(0.3333333f), aie::mul(emx, aie::broadcast<float, 16>(0.25f)).to_vector<float>());
  lp = aie::sub(aie::broadcast<float, 16>(0.5f), aie::mul(emx, lp).to_vector<float>());
  lp = aie::sub(aie::broadcast<float, 16>(1.0f), aie::mul(emx, lp).to_vector<float>());
  aie::vector<float, 16> log1p = aie::mul(emx, lp).to_vector<float>();
  aie::vector<float, 16> sp = aie::add(aie::max(x, aie::zeros<float, 16>()), log1p);
  aie::vector<float, 16> decay_v = v_exp_f32(aie::mul(aie::load_v<16>(neg_exp_a_log), sp).to_vector<float>());
  aie::store_v(decay_out, decay_v);
}

[[gnu::noinline]] static void norm_vec_128(bfloat16 *restrict dst, const bfloat16 *restrict src, float extra_scale) {
  const float inv = scalar_mul(rms_scale<128>(src), extra_scale);
  for (int i = 0; i < 128; i += 16) {
    aie::accum<accfloat, 16> acc;
    acc.from_vector(aie::load_v<16>(src + i));
    aie::vector<bfloat16, 16> out = aie::mul(acc.to_vector<float>(), inv);
    aie::store_v(dst + i, out);
  }
}

void qwen3_gdn_prep_head(
    bfloat16 *restrict qkv_all,
    bfloat16 *restrict ab_l1,
    bfloat16 *restrict par_l1,
    float *restrict decay_p,
    float *restrict beta_p,
    int32_t h,
    int32_t kh,
    int32_t n_vh,
    bfloat16 *restrict tok_out)
{
  if (h == 0) {
    const int n_blk = n_vh >> 4;
    for (int blk = 0; blk < n_blk; ++blk) {
      qwen3_gdn_decay_beta_16(
          ab_l1 + blk * 16,
          ab_l1 + n_vh + blk * 16,
          reinterpret_cast<float *>(par_l1) + blk * 16,
          reinterpret_cast<float *>(par_l1 + n_vh * 2) + blk * 16,
          decay_p + blk * 16,
          beta_p + blk * 16);
    }
  }
  bfloat16 *restrict q_h = qkv_all + kh * 128;
  bfloat16 *restrict k_h = qkv_all + 2048 + kh * 128;
  bfloat16 *restrict v_h = qkv_all + 4096 + h * 128;
  norm_vec_128(tok_out, q_h, 0.0078125f);
  norm_vec_128(tok_out + 128, k_h, 0.08838834764831845f);
  for (int i = 0; i < 128; i += 16) {
    aie::store_v(tok_out + 256 + i, aie::load_v<16>(v_h + i));
  }
  *reinterpret_cast<float *>(tok_out + 384) = decay_p[h];
  *reinterpret_cast<float *>(tok_out + 386) = beta_p[h];
}

void qwen3_gdn_rec4_step_bf16(
    bfloat16 *restrict tok,
    bfloat16 *restrict s_in,
    bfloat16 *restrict s_out,
    bfloat16 *restrict o_out,
    int32_t row_idx)
{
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
    aie::vector<bfloat16, 16> s0 = aie::load_v<16>(s_in + i * 32);
    aie::vector<bfloat16, 16> s1 = aie::load_v<16>(s_in + i * 32 + 16);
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
    aie::vector<bfloat16, 16> s0 = aie::load_v<16>(s_in + i * 32);
    aie::vector<bfloat16, 16> s1 = aie::load_v<16>(s_in + i * 32 + 16);
    aie::vector<bfloat16, 16> sn0 = aie::mac(aie::mul(s0, v_decay_bf), d0, vki).to_vector<bfloat16>();
    aie::vector<bfloat16, 16> sn1 = aie::mac(aie::mul(s1, v_decay_bf), d1, vki).to_vector<bfloat16>();
    aie::store_v(s_out + i * 32, sn0);
    aie::store_v(s_out + i * 32 + 16, sn1);
    acc_o0 = aie::mac(acc_o0, sn0, vqi);
    acc_o1 = aie::mac(acc_o1, sn1, vqi);
  }

  aie::store_v(o_out,      acc_o0.to_vector<bfloat16>());
  aie::store_v(o_out + 16, acc_o1.to_vector<bfloat16>());
}

void qwen3_gdn_gated_norm_128(
    bfloat16 *restrict o_in,
    bfloat16 *restrict z_all,
    bfloat16 *restrict par_l1,
    int32_t h,
    int32_t norm_w_off,
    bfloat16 *restrict go_base,
    int32_t go_off)
{
  bfloat16 *restrict z_in = z_all + h * 128;
  bfloat16 *restrict w_in = par_l1 + norm_w_off;
  bfloat16 *restrict y_out = go_base + go_off;
  const float divrms = rms_scale<128>(o_in);
  const aie::vector<bfloat16, 16> half_vec = aie::broadcast<bfloat16, 16>(0.5f);
  aie::accum<accfloat, 16> half_acc;
  half_acc.from_vector(half_vec);
  for (int i = 0; i < 128; i += 16) {
    aie::vector<bfloat16, 16> ov = aie::load_v<16>(o_in + i);
    aie::vector<bfloat16, 16> wv = aie::load_v<16>(w_in + i);
    aie::vector<bfloat16, 16> zv = aie::load_v<16>(z_in + i);
    aie::vector<float, 16> ow = aie::mul(ov, wv);
    aie::vector<bfloat16, 16> normed = aie::mul(ow, divrms);
    aie::vector<bfloat16, 16> th = tanh_bf16_v16(aie::mul(zv, half_vec));
    aie::vector<bfloat16, 16> sig = aie::mac(half_acc, th, half_vec).to_vector<bfloat16>();
    aie::store_v(y_out + i, aie::mul(normed, aie::mul(zv, sig).to_vector<bfloat16>()).to_vector<bfloat16>());
  }
}

}
