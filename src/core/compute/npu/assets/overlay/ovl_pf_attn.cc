// Prefill attention for the GEMM cores of the overlay image: head_dim 64 (W = 64, 32 keys per K/V object) or 128 (W = 128,
// 16 keys per object), bidirectional or causal. One core (column c, row r) handles 4 query heads for the 16-row slice r of
// every 64-row query block. Objects: Q tile (A fifo, 16 rows x 64 cols, mmul layout [half][colblock8][row8][8]), K / V
// objects (B fifo, 4608 B = 36 rows x 64 (W = 64) or 18 rows x 128 (W = 128) row-major, the extra rows are ignored),
// O tile (C fifo, same layout as the Q tile).
//   mode 0:  k = header object: int32 {n_valid, query blocks per dispatch, nd (W / 64), causal, query offset}
//   mode 4:  start of a head (reset counters)
//   mode 1:  a = next Q tile, in the order [dh][query block]; stored scaled by 1/sqrt(W)
//   mode 2:  k / v = K / V objects of the next kn keys; updates the online softmax of every slot
//   mode 3:  o = next O tile, in the order [dh][query block]
//   row = core row r (low 2 bits) + 4 * first query block of the dispatch (query row of slot s, row i: (row>>2)*64 + s*64 + r*16 + i)
#include "activation/bf16_exp_aie2p.h"

#define PF_ELEMS 4096
static bfloat16 g_q[PF_ELEMS] __attribute__((aligned(64)));
static bfloat16 g_hi[PF_ELEMS] __attribute__((aligned(64)));
static bfloat16 g_lo[PF_ELEMS] __attribute__((aligned(64)));
static float g_m[64];
static float g_l[64];
static int32_t g_n, g_nqb, g_nd, g_causal, g_qoff, g_cq, g_kb, g_co;
static const float g_iota[32] __attribute__((aligned(64))) = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                                                                16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

extern "C" {
void ovl_pf_step(bfloat16 *a, uint8_t *kb8, uint8_t *vb8, bfloat16 *o, int32_t mode, int32_t row) {
  using bf32 = aie::vector<bfloat16, 32>;
  using acc32 = aie::accum<accfloat, 32>;
  if (mode == 0) {
    const int32_t *h = reinterpret_cast<const int32_t *>(kb8);
    g_n = h[0];
    g_nqb = h[1];
    g_nd = h[2];
    g_causal = h[3];
    g_qoff = h[4];
    return;
  }
  if (mode == 4) {
    g_cq = 0;
    g_kb = 0;
    g_co = 0;
    return;
  }
  const int nd = g_nd;
  const int W = nd * 64;
  if (mode == 1) {
    const int c = g_cq++;
    const int dh = c / g_nqb;
    const int slot = c - dh * g_nqb;
    const float scale = nd == 2 ? 0.08838834764831845f : 0.125f;  // 1/sqrt(head_dim)
    bfloat16 *q = g_q + slot * 16 * W + dh * 64;
    for (int half = 0; half < 2; ++half)
      for (int cb = 0; cb < 8; ++cb)
        for (int r8 = 0; r8 < 8; ++r8)
          for (int l = 0; l < 8; ++l)
            q[(half * 8 + r8) * W + cb * 8 + l] = (bfloat16)((float)a[half * 512 + cb * 64 + r8 * 8 + l] * scale);
    for (int i = 0; i < 16; ++i)
      for (int cc = 0; cc < 2; ++cc) {
        aie::store_v(g_hi + slot * 16 * W + i * W + dh * 64 + cc * 32, aie::zeros<bfloat16, 32>());
        aie::store_v(g_lo + slot * 16 * W + i * W + dh * 64 + cc * 32, aie::zeros<bfloat16, 32>());
      }
    if (dh == 0)
      for (int i = 0; i < 16; ++i) {
        g_m[slot * 16 + i] = -30000.0f;
        g_l[slot * 16 + i] = 0.0f;
      }
    return;
  }
  if (mode == 2) {
    const bfloat16 *kk = reinterpret_cast<const bfloat16 *>(kb8);
    const bfloat16 *vv = reinterpret_cast<const bfloat16 *>(vb8);
    const int kn = 2048 / W;   // keys per object: 32 (W = 64) or 16 (W = 128)
    const int base = g_kb * kn;
    const int nw = nd * 2;
    g_kb++;
    for (int slot = 0; slot < g_nqb; ++slot) {
      for (int i = 0; i < 16; ++i) {
        const bfloat16 *qp = g_q + slot * 16 * W + i * W;
        alignas(64) float s[32];
        for (int t = 0; t < 32; ++t) s[t] = 0.0f;
        for (int t = 0; t < kn; ++t) {
          const bfloat16 *kp = kk + t * W;
          acc32 acc = aie::mul(aie::load_v<32>(qp), aie::load_v<32>(kp));
          for (int w = 1; w < nw; ++w) acc = aie::mac(acc, aie::load_v<32>(qp + w * 32), aie::load_v<32>(kp + w * 32));
          s[t] = aie::reduce_add(acc.to_vector<float>());
        }
        using f16 = aie::vector<float, 16>;
        using bf16v = aie::vector<bfloat16, 16>;
        using a16 = aie::accum<accfloat, 16>;
        const int si = slot * 16 + i;
        const float mo = g_m[si];
        // keys past the context (and, when causal, past the query row) get a very negative score
        int lim = g_n - base;
        if (g_causal) {
          const int cl = (row >> 2) * 64 + slot * 64 + (row & 3) * 16 + i + 1 - base;
          lim = cl < lim ? cl : lim;
        }
        lim = lim < kn ? lim : kn;
        const float rem = (float)lim;
        f16 s0 = aie::load_v<16>(s), s1 = aie::load_v<16>(s + 16);
        const f16 neg = aie::broadcast<float, 16>(-30000.0f);
        s0 = aie::select(neg, s0, aie::lt(aie::load_v<16>(g_iota), aie::broadcast<float, 16>(rem)));
        s1 = aie::select(neg, s1, aie::lt(aie::load_v<16>(g_iota + 16), aie::broadcast<float, 16>(rem)));
        float m = aie::reduce_max(aie::max(s0, s1));
        m = m > mo ? m : mo;
        const f16 mv = aie::broadcast<float, 16>(m);
        const f16 d0 = aie::sub(s0, mv), d1 = aie::sub(s1, mv);
        a16 ad0, ad1;
        ad0.from_vector(d0);
        ad1.from_vector(d1);
        const bf16v xh0 = ad0.to_vector<bfloat16>(), xh1 = ad1.to_vector<bfloat16>();
        const bfloat16 one_b = (bfloat16)1.0f;
        const f16 xf0 = aie::mul(xh0, one_b).to_vector<float>();
        const f16 xf1 = aie::mul(xh1, one_b).to_vector<float>();
        a16 al0, al1;
        al0.from_vector(aie::sub(d0, xf0));
        al1.from_vector(aie::sub(d1, xf1));
        const bf32 xh = aie::concat(xh0, xh1);
        const bf32 xl = aie::concat(al0.to_vector<bfloat16>(), al1.to_vector<bfloat16>());
        const bf32 eh = exp_bf16_vec(xh);
        acc32 ea = aie::mul(eh, one_b);
        ea = aie::mac(ea, eh, xl);
        const float psum = aie::reduce_add(ea.to_vector<float>());
        alignas(64) bfloat16 e[32];
        aie::store_v(e, ea.to_vector<bfloat16>());
        const float d = mo - m;
        const bfloat16 dh = (bfloat16)d;
        alignas(64) bfloat16 ec[32];
        aie::store_v(ec, exp_bf16_vec(aie::broadcast<bfloat16, 32>(dh)));
        const float corr = (float)ec[0] * (1.0f + (d - (float)dh));
        const bfloat16 corr_b = (bfloat16)corr;
        g_l[si] = g_l[si] * corr + psum;
        g_m[si] = m;
        const bf32 one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
        for (int c = 0; c < nw; ++c) {
          bfloat16 *hp = g_hi + slot * 16 * W + i * W + c * 32;
          bfloat16 *lp = g_lo + slot * 16 * W + i * W + c * 32;
          acc32 acc = aie::mul(aie::load_v<32>(hp), corr_b);
          acc = aie::mac(acc, aie::load_v<32>(lp), corr_b);
          for (int t = 0; t < kn; ++t)
            acc = aie::mac(acc, aie::load_v<32>(vv + t * W + c * 32), e[t]);
          const bf32 hi = acc.to_vector<bfloat16>();
          aie::store_v(hp, hi);
          aie::store_v(lp, aie::msc(acc, hi, one).to_vector<bfloat16>());
        }
      }
    }
    return;
  }
  // mode 3: context = acc / l, written in the mmul layout
  const int c = g_co++;
  const int dh = c / g_nqb;
  const int slot = c - dh * g_nqb;
  for (int i = 0; i < 16; ++i) {
    const float l = g_l[slot * 16 + i];
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const bfloat16 ih = (bfloat16)inv;
    const bfloat16 il = (bfloat16)(inv - (float)ih);
    alignas(64) bfloat16 rowv[64];
    for (int cc = 0; cc < 2; ++cc) {
      const bf32 hi = aie::load_v<32>(g_hi + slot * 16 * W + i * W + dh * 64 + cc * 32);
      const bf32 lo = aie::load_v<32>(g_lo + slot * 16 * W + i * W + dh * 64 + cc * 32);
      acc32 acc = aie::mul(hi, ih);
      acc = aie::mac(acc, hi, il);
      acc = aie::mac(acc, lo, ih);
      aie::store_v(rowv + cc * 32, acc.to_vector<bfloat16>());
    }
    const int half = i >> 3, r8 = i & 7;
    for (int cb = 0; cb < 8; ++cb)
      for (int l8 = 0; l8 < 8; ++l8)
        o[half * 512 + cb * 64 + r8 * 8 + l8] = rowv[cb * 8 + l8];
  }
}
}
