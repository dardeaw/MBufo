// Bidirectional prefill attention (head_dim 64) for the GEMM cores of the overlay image.
// One core (column c, row r) handles heads {c, c+4, c+8, c+12} for the 16-row slices r of every 64-row query block.
// Objects: Q tile (A fifo, 16 rows x 64, in the mmul layout [half][colblock][row8][8]), K / V objects (B fifo, 36 rows x 64
// row-major, the last 4 rows are ignored), O tile (C fifo, same mmul layout as the Q tile).
//   mode 0: b = header object, n_valid (int32) in its first 4 bytes
//   mode 4: start of a head (reset counters)
//   mode 1: a = Q tile of the next query slot (scaled by 1/8 = 1/sqrt(64) and stored row-major, state reset)
//   mode 2: k, v = K / V object of the next 32 keys; updates the online softmax state of every slot
//   mode 3: o = O tile of the next slot
#include "activation/bf16_exp_aie2p.h"

#define PF_SLOTS 4
static bfloat16 g_q[PF_SLOTS * 1024] __attribute__((aligned(64)));
static bfloat16 g_hi[PF_SLOTS * 1024] __attribute__((aligned(64)));
static bfloat16 g_lo[PF_SLOTS * 1024] __attribute__((aligned(64)));
static float g_m[PF_SLOTS * 16];
static float g_l[PF_SLOTS * 16];
static int32_t g_n, g_nq, g_kb, g_so;
static const float g_iota[32] __attribute__((aligned(64))) = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31};

extern "C" {
void ovl_pf_step(bfloat16 *a, uint8_t *kb8, uint8_t *vb8, bfloat16 *o, int32_t mode) {
  using bf32 = aie::vector<bfloat16, 32>;
  using acc32 = aie::accum<accfloat, 32>;
  const bf32 one = aie::broadcast<bfloat16, 32>((bfloat16)1.0f);
  if (mode == 0) {
    g_n = *reinterpret_cast<const int32_t *>(kb8);
    return;
  }
  if (mode == 4) {
    g_nq = 0;
    g_kb = 0;
    g_so = 0;
    return;
  }
  if (mode == 1) {
    const int slot = g_nq++;
    bfloat16 *q = g_q + slot * 1024;
    for (int half = 0; half < 2; ++half)
      for (int cb = 0; cb < 8; ++cb)
        for (int r8 = 0; r8 < 8; ++r8)
          for (int l = 0; l < 8; ++l)
            q[(half * 8 + r8) * 64 + cb * 8 + l] =
                (bfloat16)((float)a[half * 512 + cb * 64 + r8 * 8 + l] * 0.125f);
    for (int i = 0; i < 1024; i += 32) {
      aie::store_v(g_hi + slot * 1024 + i, aie::zeros<bfloat16, 32>());
      aie::store_v(g_lo + slot * 1024 + i, aie::zeros<bfloat16, 32>());
    }
    for (int i = 0; i < 16; ++i) {
      g_m[slot * 16 + i] = -30000.0f;
      g_l[slot * 16 + i] = 0.0f;
    }
    return;
  }
  if (mode == 2) {
    const bfloat16 *k = reinterpret_cast<const bfloat16 *>(kb8);
    const bfloat16 *v = reinterpret_cast<const bfloat16 *>(vb8);
    const int base = g_kb * 32;
    g_kb++;
    for (int slot = 0; slot < g_nq; ++slot) {
      for (int i = 0; i < 16; ++i) {
        const bfloat16 *qp = g_q + slot * 1024 + i * 64;
        const bf32 q0 = aie::load_v<32>(qp);
        const bf32 q1 = aie::load_v<32>(qp + 32);
        alignas(64) float s[32];
        for (int t = 0; t < 32; ++t) {
          const bfloat16 *kp = k + t * 64;
          acc32 acc = aie::mul(q0, aie::load_v<32>(kp));
          acc = aie::mac(acc, q1, aie::load_v<32>(kp + 32));
          const float sc = aie::reduce_add(acc.to_vector<float>());
          s[t] = (base + t < g_n) ? sc : -30000.0f;
        }
        const int si = slot * 16 + i;
        using f16 = aie::vector<float, 16>;
        using bf16v = aie::vector<bfloat16, 16>;
        using a16 = aie::accum<accfloat, 16>;
        const float mo = g_m[si];
        // keys past the context get a very negative score
        const float rem = (float)(g_n - base);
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
        for (int c = 0; c < 2; ++c) {
          bfloat16 *hp = g_hi + slot * 1024 + i * 64 + c * 32;
          bfloat16 *lp = g_lo + slot * 1024 + i * 64 + c * 32;
          acc32 acc = aie::mul(aie::load_v<32>(hp), corr_b);
          acc = aie::mac(acc, aie::load_v<32>(lp), corr_b);
          for (int t = 0; t < 32; ++t)
            acc = aie::mac(acc, aie::load_v<32>(v + t * 64 + c * 32), e[t]);
          const bf32 hi = acc.to_vector<bfloat16>();
          aie::store_v(hp, hi);
          aie::store_v(lp, aie::msc(acc, hi, one).to_vector<bfloat16>());
        }
      }
    }
    return;
  }
  // mode 3: context = acc / l, written in the mmul layout
  const int slot = g_so++;
  for (int i = 0; i < 16; ++i) {
    const float l = g_l[slot * 16 + i];
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    const bfloat16 ih = (bfloat16)inv;
    const bfloat16 il = (bfloat16)(inv - (float)ih);
    alignas(64) bfloat16 row[64];
    for (int c = 0; c < 2; ++c) {
      const bf32 hi = aie::load_v<32>(g_hi + slot * 1024 + i * 64 + c * 32);
      const bf32 lo = aie::load_v<32>(g_lo + slot * 1024 + i * 64 + c * 32);
      acc32 acc = aie::mul(hi, ih);
      acc = aie::mac(acc, hi, il);
      acc = aie::mac(acc, lo, ih);
      aie::store_v(row + c * 32, acc.to_vector<bfloat16>());
    }
    const int half = i >> 3, r8 = i & 7;
    for (int cb = 0; cb < 8; ++cb)
      for (int l8 = 0; l8 < 8; ++l8)
        o[half * 512 + cb * 64 + r8 * 8 + l8] = row[cb * 8 + l8];
  }
}
}
