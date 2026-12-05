// Decode attention (one query row) for the overlay's element-wise cores: one core handles 2 KV heads = 4 query heads
// (GQA group 2, head_dim 128) over a stream of 4-token objects, with an online softmax.
//   mode 0 (init):  a = q object (1024 bf16: [0,512) = the 4 query heads, then int32 n_valid at element 512)
//   mode 1 (block): a = K object, b = V object (each 4 tokens x 256 = 2 KV heads x 128)
//   mode 2 (fin):   o = output object (1024 bf16, first 512 = the 4 heads' context, the rest zero)
#include "activation/bf16_exp_aie2p.h"

static bfloat16 g_q[512] __attribute__((aligned(64)));
static bfloat16 g_hi[512] __attribute__((aligned(64)));
static bfloat16 g_lo[512] __attribute__((aligned(64)));
static float g_m[4];
static float g_l[4];
static int32_t g_tok;
static int32_t g_n;

extern "C" {
void ovl_attn_step(bfloat16 *a, bfloat16 *b, bfloat16 *o, int32_t mode) {
  using bf32 = aie::vector<bfloat16, 32>;
  using acc32 = aie::accum<accfloat, 32>;
  const bf32 one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  if (mode == 0) {
    g_n = *reinterpret_cast<const int32_t *>(a + 512) & 0x3FFF;  // bit 14 may be set: a bf16 add must see a normal number
    const bfloat16 scale = (bfloat16)0.08838834764831845f;  // 1/sqrt(128)
    for (int i = 0; i < 512; i += 32) {
      bf32 v = aie::load_v<32>(a + i);
      aie::store_v(g_q + i, aie::mul(v, scale).to_vector<bfloat16>());
      aie::store_v(g_hi + i, aie::zeros<bfloat16, 32>());
      aie::store_v(g_lo + i, aie::zeros<bfloat16, 32>());
    }
    for (int h = 0; h < 4; ++h) {
      g_m[h] = -30000.0f;
      g_l[h] = 0.0f;
    }
    g_tok = 0;
    return;
  }
  if (mode == 1) {
    alignas(64) float s[16];
    for (int h = 0; h < 4; ++h) {
      const int kvh = h >> 1;
      for (int t = 0; t < 4; ++t) {
        const bfloat16 *kp = a + t * 256 + kvh * 128;
        const bfloat16 *qp = g_q + h * 128;
        acc32 acc = aie::mul(aie::load_v<32>(qp), aie::load_v<32>(kp));
        acc = aie::mac(acc, aie::load_v<32>(qp + 32), aie::load_v<32>(kp + 32));
        acc = aie::mac(acc, aie::load_v<32>(qp + 64), aie::load_v<32>(kp + 64));
        acc = aie::mac(acc, aie::load_v<32>(qp + 96), aie::load_v<32>(kp + 96));
        const float sc = aie::reduce_add(acc.to_vector<float>());
        s[h * 4 + t] = (g_tok + t < g_n) ? sc : -30000.0f;
      }
    }
    alignas(64) bfloat16 x[32];
    float mnew[4];
    for (int h = 0; h < 4; ++h) {
      float m = g_m[h];
      for (int t = 0; t < 4; ++t)
        m = s[h * 4 + t] > m ? s[h * 4 + t] : m;
      mnew[h] = m;
      for (int t = 0; t < 4; ++t)
        x[h * 4 + t] = (bfloat16)(s[h * 4 + t] - m);
      x[16 + h] = (bfloat16)(g_m[h] - m);
    }
    for (int i = 20; i < 32; ++i)
      x[i] = (bfloat16)0.0f;
    for (int i = 16; i < 20; ++i)
      ;
    alignas(64) bfloat16 e[32];
    aie::store_v(e, exp_bf16_vec(aie::load_v<32>(x)));
    for (int h = 0; h < 4; ++h) {
      const bfloat16 corr = e[16 + h];
      float psum = 0.0f;
      for (int t = 0; t < 4; ++t)
        psum += (float)e[h * 4 + t];
      g_l[h] = g_l[h] * (float)corr + psum;
      g_m[h] = mnew[h];
      const bfloat16 *vp = b + (h >> 1) * 128;
      for (int c = 0; c < 4; ++c) {
        acc32 acc = aie::mul(aie::load_v<32>(g_hi + h * 128 + c * 32), corr);
        acc = aie::mac(acc, aie::load_v<32>(g_lo + h * 128 + c * 32), corr);
        for (int t = 0; t < 4; ++t)
          acc = aie::mac(acc, aie::load_v<32>(vp + t * 256 + c * 32),
                         e[h * 4 + t]);
        const bf32 hi = acc.to_vector<bfloat16>();
        aie::store_v(g_hi + h * 128 + c * 32, hi);
        aie::store_v(g_lo + h * 128 + c * 32,
                     aie::msc(acc, hi, one).to_vector<bfloat16>());
      }
    }
    g_tok += 4;
    return;
  }
  // mode 2: context = acc / l
  for (int h = 0; h < 4; ++h) {
    const float inv = g_l[h] > 0.0f ? 1.0f / g_l[h] : 0.0f;
    const bfloat16 ih = (bfloat16)inv;
    const bfloat16 il = (bfloat16)(inv - (float)ih);
    for (int c = 0; c < 4; ++c) {
      const bf32 hi = aie::load_v<32>(g_hi + h * 128 + c * 32);
      const bf32 lo = aie::load_v<32>(g_lo + h * 128 + c * 32);
      acc32 acc = aie::mul(hi, ih);
      acc = aie::mac(acc, hi, il);
      acc = aie::mac(acc, lo, ih);
      aie::store_v(o + h * 128 + c * 32, acc.to_vector<bfloat16>());
    }
  }
  for (int i = 512; i < 1024; i += 32)
    aie::store_v(o + i, aie::zeros<bfloat16, 32>());
}
}
