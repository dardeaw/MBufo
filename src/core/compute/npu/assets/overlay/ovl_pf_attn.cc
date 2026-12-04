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
        const float mo = g_m[si];
        float m = mo;
        for (int t = 0; t < 32; ++t)
          m = s[t] > m ? s[t] : m;
        alignas(64) bfloat16 xh[32];
        alignas(64) bfloat16 xl[32];
        for (int t = 0; t < 32; ++t) {
          const float x = s[t] - m;
          const bfloat16 h = (bfloat16)x;
          xh[t] = h;
          xl[t] = (bfloat16)(x - (float)h);
        }
        alignas(64) bfloat16 eh[32];
        aie::store_v(eh, exp_bf16_vec(aie::load_v<32>(xh)));
        const float d = mo - m;
        const bfloat16 dh = (bfloat16)d;
        alignas(64) bfloat16 ec[32];
        aie::store_v(ec, exp_bf16_vec(aie::broadcast<bfloat16, 32>(dh)));
        const float corr = (float)ec[0] * (1.0f + (d - (float)dh));
        const bfloat16 corr_b = (bfloat16)corr;
        float psum = 0.0f;
        alignas(64) bfloat16 e[32];
        for (int t = 0; t < 32; ++t) {
          const float ev = (float)eh[t] * (1.0f + (float)xl[t]);
          e[t] = (bfloat16)ev;
          psum += ev;
        }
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
