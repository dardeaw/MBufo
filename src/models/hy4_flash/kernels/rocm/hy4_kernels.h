/* Hy4 Flash kernels outside the vendored llama.cpp matvecs.
 *
 * Every entry mirrors one operation of the llama.cpp hy_v4_flash graph
 * (src/models/hy-v4-flash.cpp of ggml-org/llama.cpp#32517) on FP32 device
 * buffers, for `n` tokens stored one row per token. All launches go to the
 * given stream. Functions return 0 on success. */
#pragma once

#include <stdint.h>

#include <hip/hip_runtime_api.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ggml type codes used here. */
enum {
  HY4_TYPE_F32 = 0,
  HY4_TYPE_F16 = 1,
  HY4_TYPE_Q5_0 = 6,
  HY4_TYPE_Q8_0 = 8,
  HY4_TYPE_Q4_K = 12,
  HY4_TYPE_Q5_K = 13,
  HY4_TYPE_Q6_K = 14,
  HY4_TYPE_BF16 = 30,
  HY4_TYPE_F8_E4M3 = 43,
};

/* dst[i] = src[ids[i]] for n rows of row_bytes bytes (a multiple of 4). */
int hy4_gather_rows(const void* src, uint64_t row_bytes, const int32_t* ids,
                    uint32_t n, void* dst, hipStream_t stream);

/* out[t, 0:dim] = row tokens[t] of a Q8_0 table [rows][dim]. */
int hy4_embed_q8_0(const void* table, const int32_t* tokens, uint32_t n, uint32_t dim, float* out,
                   hipStream_t stream);

/* out[r] = x[r] / rms(x[r]) * weight (weight may be NULL), for `rows` rows of
 * `dim` floats at stride `stride` (in and out). */
int hy4_rms_norm(const float* x, const float* weight, float* out, uint32_t rows, uint32_t dim,
                 uint32_t stride, float eps, hipStream_t stream);
/* hy4_rms_norm that also writes each output rounded to binary16 (FP16 bits,
 * the same layout) into out_half. */
int hy4_rms_norm_half(const float* x, const float* weight, float* out,
                      uint16_t* out_half, uint32_t rows, uint32_t dim,
                      uint32_t stride, float eps, hipStream_t stream);
/* Fused residual RMS norm: x[r] += rms_norm(y[r], weight, eps) for rows of
 * width dim (contiguous stride == dim). */
int hy4_rms_norm_add(const float* y, const float* weight, float* x,
                     uint32_t rows, uint32_t dim, float eps,
                     hipStream_t stream);
/* Fused pair RMS norm + concat: out[r, 0:dim] = rms_norm(x1[r], w1),
 * out[r, dim:2*dim] = rms_norm(x2[r], w2) (contiguous inputs of width dim). */
int hy4_rms_norm_pair_cat(const float* x1, const float* w1, const float* x2,
                          const float* w2, float* out, uint32_t rows,
                          uint32_t dim, float eps, hipStream_t stream);

/* iHC pre-mix of one layer half (llama.cpp build_hc_pre) for n tokens of
 * `hc` streams h[t, hc, dim]: mixes = fn [2 hc][hc dim] . rms_norm(flat h)
 * (eps), pre = sigmoid(mix * scale[0] + base[0:hc]) + hc_eps, post =
 * sigmoid(mix * scale[1] + base[hc:2hc]) * magnitude + hc_eps; out[t] =
 * sum_i pre_i h[t, i]. post[t, hc] is written for hy4_hc_post. With
 * post == NULL this is the head reduce (fn [hc][hc dim], scale[0], base[hc]). */
int hy4_hc_pre(const float* h, const float* fn, const float* scale, const float* base, float* out,
               float* post, uint32_t n, uint32_t hc, uint32_t dim, float eps, float hc_eps,
               float magnitude, hipStream_t stream);

/* h[t, i] = residual[t, i] + y[t] * post[t, i] for each stream i (iHC: the
 * comb is the identity). h may alias residual. */
int hy4_hc_post(const float* y, const float* residual, const float* post, float* h, uint32_t n,
                uint32_t hc, uint32_t dim, hipStream_t stream);

/* hy4_hc_post(y, h, post_prev, h) followed by hy4_hc_pre(h, ...), with the
 * same results; batched passes update h inside the pre-mix's pass over it.
 * post_prev may be the same buffer as post. */
int hy4_hc_post_pre(const float* y, const float* post_prev, float* h,
                    const float* fn, const float* scale, const float* base,
                    float* out, float* post, uint32_t n, uint32_t hc,
                    uint32_t dim, float eps, float hc_eps, float magnitude,
                    hipStream_t stream);

/* Batched half-layer boundary: optional hy4_hc_post(y, h, post_prev, h)
 * folded into HcMixTokens (when y != NULL), followed by fused HcApply +
 * RmsNorm writing FP32 `out` (optional) and/or binary16 `out_half` (optional)
 * directly from registers for hc == 4 && dim <= 3072 (avoiding the DRAM
 * round-trip through x_scratch). Bit-identical to hy4_hc_post_pre /
 * hy4_hc_pre followed by hy4_rms_norm_half. */
int hy4_hc_init_bf16(const float* x, uint16_t* h, uint32_t n, uint32_t hc,
                     uint32_t dim, hipStream_t stream);
int hy4_hc_post_bf16(const float* y, const uint16_t* residual, const float* post,
                     uint16_t* h, uint32_t n, uint32_t hc, uint32_t dim,
                     hipStream_t stream);
int hy4_hc_post_pre_norm_bf16_yh(const uint16_t* y_h, const float* post_prev,
                                 uint16_t* h, const float* fn, const float* scale,
                                 const float* base, float* out, uint16_t* out_half,
                                 const float* out_norm, float* post, uint32_t n,
                                 uint32_t hc, uint32_t dim, float eps,
                                 float hc_eps, float magnitude,
                                 hipStream_t stream);
int hy4_hc_post_pre_norm_bf16(const float* y, const float* post_prev,
                              uint16_t* h, const float* fn, const float* scale,
                              const float* base, float* out, uint16_t* out_half,
                              const float* out_norm, float* post, uint32_t n,
                              uint32_t hc, uint32_t dim, float eps,
                              float hc_eps, float magnitude,
                              hipStream_t stream);
int hy4_engram_apply_bf16(uint16_t* h, const float* kv, const float* gate_w,
                          const float* hc_scale, const float* gamma,
                          const float* any, uint32_t n, uint32_t hc,
                          uint32_t dim, float eps, hipStream_t stream);
int hy4_hc_post_pre_norm(const float* y, const float* post_prev, float* h,
                         const float* fn, const float* scale, const float* base,
                         float* x_scratch, float* out, uint16_t* out_half,
                         const float* out_norm, float* post, uint32_t n,
                         uint32_t hc, uint32_t dim, float eps, float hc_eps,
                         float magnitude, hipStream_t stream);

/* A decode pass's half-layer boundary in two launches, with the results of
 * hy4_rms_norm(y, y_norm) (in place), hy4_hc_post_pre(y, post_prev, h, fn,
 * scale, base, x, post) and hy4_rms_norm(x, out_norm, out), all with eps, bit
 * for bit. y == NULL skips the post (hy4_hc_pre); post == NULL is the head
 * reduce. y itself is left as it was. Each token runs alone, so a token's
 * results do not depend on n. */
int hy4_hc_decode(const float* y, const float* y_norm, const float* post_prev,
                  float* h, const float* fn, const float* scale,
                  const float* base, float* x, float* out,
                  const float* out_norm, float* post, uint32_t n, uint32_t hc,
                  uint32_t dim, float eps, float hc_eps, float magnitude,
                  hipStream_t stream);

/* h[t, i] = x[t] for every stream i. */
int hy4_hc_init(const float* x, float* h, uint32_t n, uint32_t hc, uint32_t dim, hipStream_t stream);

/* y[t, r] = W[r] . x[t] for F32, F16 or BF16 W [m][k] (row-major), n
 * tokens. BF16 splits each row's k over four waves (k a multiple of 32), each
 * summing its quarter in order before the quarters add in order: a token's
 * result does not depend on n. */
int hy4_gemv_float(int type, const void* w, const float* x, float* y, uint32_t m, uint32_t k,
                   uint32_t n, hipStream_t stream);

/* Decode projections with FP32 activations (hy4_gemv.hip.cpp): y[t, r] =
 * W[r] . x[t] for Q8_0, Q4_K or Q6_K W [m][k] (k a multiple of 256)
 * and n <= HY4_GEMV_MAX_TOKENS tokens (x rows k floats, y rows m floats).
 * Each lane decodes its weights once for all tokens, and every token sees
 * the FMA order of a one-token call, so a token's result does not depend on
 * n. scratch (hy4_gemv_scratch_bytes, zeroed once before first use; NULL
 * allowed) holds the split launches' partial sums; calls sharing it must run
 * on one stream. Returns 1 for other types or shapes. */
#define HY4_GEMV_MAX_TOKENS 16
uint64_t hy4_gemv_scratch_bytes(void);
int hy4_gemv(int type, const void* w, const float* x, float* y, uint32_t m,
             uint32_t k, uint32_t n, void* scratch, hipStream_t stream);
/* hy4_gemv with add [n][m] added to each output as it is stored (the sum
 * hy4_add of the two would compute); add must not overlap y. */
int hy4_gemv_add(int type, const void* w, const float* x, const float* add,
                 float* y, uint32_t m, uint32_t k, uint32_t n, void* scratch,
                 hipStream_t stream);
/* hy4_gemv whose outputs scale y instead of replacing it: y[t, r] *=
 * sigmoid(W[r] . x[t]), as hy4_sigmoid_mul(y, hy4_gemv's output) would. */
int hy4_gemv_gate(int type, const void* w, const float* x, float* y, uint32_t m,
                  uint32_t k, uint32_t n, void* scratch, hipStream_t stream);
/* On-device grouping of routed expert slots for hy4_gemv_experts (max_cols >
 * 1): one launch per layer, reused by gate/up and down. */
#define HY4_EXPERT_PLAN_SLOTS 256
uint64_t hy4_expert_plan_ints(void);
int hy4_expert_plan(const int32_t* ids, uint32_t n_slots, int32_t* plan,
                    hipStream_t stream);

/* Routed experts with FP32 activations: for slot j < n_slots, expert
 * ids[j] (matrices expert_bytes apart in w), input row x + (j / slots_per_x)
 * * k, output row y + j * m. With w_up the output is the SwiGLU of the two
 * (clamped by limit > 0) times route_w[j] when route_w is not NULL. max_cols
 * bounds the slots that share an expert (1 when none do, at most
 * HY4_GEMV_MAX_TOKENS; above 1, n_slots <= HY4_EXPERT_PLAN_SLOTS and `plan`
 * must come from hy4_expert_plan): such slots read the expert's rows once,
 * and every slot gets the bits of a one-slot launch. */
int hy4_gemv_experts(int type, const void* w, const void* w_up,
                     uint64_t expert_bytes, const float* x,
                     uint32_t slots_per_x, const int32_t* ids,
                     const int32_t* plan, const float* route_w, float limit,
                     float* y, uint32_t m, uint32_t k, uint32_t n_slots,
                     uint32_t max_cols, hipStream_t stream);
/* Same as hy4_gemv_experts with distinct gate/up quant types and expert
 * strides (e.g. Q4_K gate fused with Q6_K up). */
int hy4_gemv_experts_mixed(int type, const void* w, uint64_t expert_bytes,
                           int up_type, const void* w_up,
                           uint64_t up_expert_bytes, const float* x,
                           uint32_t slots_per_x, const int32_t* ids,
                           const int32_t* plan, const float* route_w,
                           float limit, float* y, uint32_t m, uint32_t k,
                           uint32_t n_slots, uint32_t max_cols,
                           hipStream_t stream);

/* Two matrices of one type and width k over the same x in one launch:
 * y1 = W1 x (m1 rows), y2 = W2 x (m2 rows), each as hy4_gemv computes it. */
int hy4_gemv_pair(int type, const void* w1, float* y1, uint32_t m1,
                  const void* w2, float* y2, uint32_t m2, const float* x,
                  uint32_t k, uint32_t n, void* scratch, hipStream_t stream);
/* Gate and up matrices of one type and shape over one x, fused with the
 * SwiGLU: y = silu(min(gate x, limit)) * clamp(up x, +-limit) (no clamp for
 * limit <= 0), each product as hy4_gemv computes it. */
int hy4_gemv_swiglu(int type, const void* gate, const void* up, const float* x,
                    float* y, uint32_t m, uint32_t k, float limit, uint32_t n,
                    void* scratch, hipStream_t stream);

/* Q8_0 matvecs for any k (a multiple of 32), grouped: for group g < groups,
 * y[t, g, 0:m] = W_g . x[t, g, 0:k] with W_g the g-th [m][k] block of w.
 * x of token t, group g starts at x + t * x_tok + g * x_grp; y likewise. */
int hy4_gemv_q8_0_grouped(const void* w, const float* x, float* y, uint32_t m, uint32_t k,
                          uint32_t groups, uint32_t n, uint64_t x_tok, uint64_t x_grp, uint64_t y_tok,
                          uint64_t y_grp, hipStream_t stream);
/* Two Q8_0 [m][k] projections of the same x [n][k] stored side-by-side into
 * y [n][2 * m]: y[t, 0:m] = w1 x[t], y[t, m:2*m] = w2 x[t]. */
int hy4_gemv_q8_0_pair_strided(const void* w1, const void* w2, const float* x,
                               float* y, uint32_t m, uint32_t k, uint32_t n,
                               hipStream_t stream);
/* Q5_0 equivalents of hy4_gemv_q8_0_grouped and hy4_gemv_q8_0_pair_strided. */
int hy4_gemv_q5_0_grouped(const void* w, const float* x, float* y, uint32_t m,
                          uint32_t k, uint32_t groups, uint32_t n,
                          uint64_t x_tok, uint64_t x_grp, uint64_t y_tok,
                          uint64_t y_grp, hipStream_t stream);
int hy4_gemv_q5_0_pair_strided(const void* w1, const void* w2, const float* x,
                               float* y, uint32_t m, uint32_t k, uint32_t n,
                               hipStream_t stream);

/* Splits Q8_0 blocks into their values as binary16 bits (q, 32 per block)
 * and their scales (d, one per block), for hy4_mla_absorb. */
int hy4_q8_0_split(const void* src, uint64_t blocks, uint16_t* q, float* d,
                   hipStream_t stream);

/* MLA query absorption for prefill passes, on the matrix cores: out[t, h] =
 * [wk_b[h] . q[t, h, 0:nope], q[t, h, nope:nope + n_rot]] as binary16 bits,
 * [n][heads][kv_lora + n_rot], with wk_b [heads][kv_lora][nope] split by
 * hy4_q8_0_split and q [n][heads][nope + n_rot]. q is rounded to binary16,
 * the weights are exact, and each output sums in an order independent of n.
 * kv_lora must be 512, nope a multiple of 32 up to 256, n_rot a multiple of 8
 * up to 128. */
int hy4_mla_absorb(const uint16_t* wq, const float* wd, const float* q,
                   uint16_t* out, uint32_t n, uint32_t heads, uint32_t nope,
                   uint32_t n_rot, uint32_t kv_lora, hipStream_t stream);
int hy4_mla_absorb_rope(const uint16_t* wq, const float* wd, const float* q,
                        uint16_t* out, uint32_t n, uint32_t heads,
                        uint32_t nope, uint32_t n_rot, uint32_t kv_lora,
                        const int32_t* pos, const int32_t* pos_hw,
                        float rope_base, hipStream_t stream);
int hy4_mla_absorb_rope_f16(const uint16_t* wq, const float* wd,
                            const uint16_t* q, uint16_t* out, uint32_t n,
                            uint32_t heads, uint32_t nope, uint32_t n_rot,
                            uint32_t kv_lora, const int32_t* pos,
                            const int32_t* pos_hw, float rope_base,
                            hipStream_t stream);

/* Rotates consecutive pairs (rope type NORM) of the last n_rot values of
 * each of `heads` rows per token: row (t, h) starts at x + t * tok_stride +
 * h * head_stride + offset; pair i at position pos[t] turns by pos *
 * base^(-2i / n_rot). */
int hy4_rope(float* x, const int32_t* pos, uint32_t n, uint32_t heads, uint64_t tok_stride,
             uint64_t head_stride, uint32_t offset, uint32_t n_rot, float base, hipStream_t stream);
/* hy4_rope at 3D positions: `pos` is the temporal one and `pos_hw` [n][2]
 * the height and width ones (interleaved M-RoPE, sections [12, 10, 10]; n_rot
 * must be 64). A null `pos_hw` is hy4_rope. */
int hy4_rope_3d(float* x, const int32_t* pos, const int32_t* pos_hw, uint32_t n,
                uint32_t heads, uint64_t tok_stride, uint64_t head_stride,
                uint32_t offset, uint32_t n_rot, float base,
                hipStream_t stream);
/* hy4_rope_3d that also stores each rotated row (t, h) at dst + t * dst_tok
 * + h * dst_head. */
int hy4_rope_3d_copy(float* x, const int32_t* pos, const int32_t* pos_hw,
                     uint32_t n, uint32_t heads, uint64_t tok_stride,
                     uint64_t head_stride, uint32_t offset, uint32_t n_rot,
                     float base, float* dst, uint64_t dst_tok,
                     uint64_t dst_head, hipStream_t stream);
/* The decode MLA's latent norms in one launch, bit for bit as
 * hy4_rms_norm(qr, q_norm, qr, n, q_lora, q_lora, eps),
 * hy4_rms_norm(kva, kv_norm, kva, n, kv_lora, dk, eps) and hy4_rope_3d(kva,
 * pos, pos_hw, n, 1, dk, 0, kv_lora, n_rot, base) compute them. */
int hy4_mla_prep(float* qr, const float* q_norm, uint32_t q_lora, float* kva,
                 const float* kv_norm, uint32_t kv_lora, uint32_t dk,
                 const int32_t* pos, const int32_t* pos_hw, uint32_t n_rot,
                 float base, float eps, uint32_t n, hipStream_t stream);
/* KV cache storage modes for hy4_flash (shared 576-dim compressed latent).
 * Split K/V modes store K[0..dk) followed by V[0..dv) so K and V use exact
 * independent bit-widths (reusing blocked_kv_codec.hpp codecs). */
enum {
  HY4_KV_F16  = 0,  /* [dk] fp16 (1152 B/row) */
  HY4_KV_Q8   = 1,  /* [dk/32] Q8 (612 B/row) */
  HY4_KV_K8V4 = 2,  /* [dk/32] K Q8 + [dv/32] V Q4 (900 B/row) */
  HY4_KV_K4V8 = 3,  /* [dk/32] K Q4 + [dv/32] V Q8 (868 B/row) */
  HY4_KV_Q4   = 4,  /* [dk/32] Q4 (324 B/row) */
};

static inline uint32_t hy4_kv_row_bytes(uint32_t dk, uint32_t dv, int kv_mode) {
  switch (kv_mode) {
    case HY4_KV_Q8:   return (dk / 32u) * 34u;
    case HY4_KV_K8V4: return (dk / 32u) * 34u + (dv / 32u) * 18u;
    case HY4_KV_K4V8: return (dk / 32u) * 18u + (dv / 32u) * 34u;
    case HY4_KV_Q4:   return (dk / 32u) * 18u;
    case HY4_KV_F16:
    default:          return dk * 2u;
  }
}

/* As hy4_mla_prep, and also stores each token's normalized/roped kva row as
 * binary16 into kv_cache[(kv_pos[t] % kv_ring) * dk]. */
int hy4_mla_prep_store(float* qr, const float* q_norm, uint32_t q_lora,
                       float* kva, const float* kv_norm, uint32_t kv_lora,
                       uint32_t dk, const int32_t* pos, const int32_t* pos_hw,
                       uint32_t n_rot, float base, float eps,
                       uint16_t* kv_cache, uint32_t kv_ring,
                       const int32_t* kv_pos, uint32_t n, hipStream_t stream);
int hy4_mla_prep_store_kv(float* qr, const float* q_norm, uint32_t q_lora,
                          float* kva, const float* kv_norm, uint32_t kv_lora,
                          uint32_t dk, const int32_t* pos,
                          const int32_t* pos_hw, uint32_t n_rot, float base,
                          float eps, void* kv_cache, uint32_t kv_ring,
                          const int32_t* kv_pos, int kv_mode, uint32_t n,
                          hipStream_t stream);

/* MLA attention with learnable sinks over latent rows (llama.cpp
 * build_attn_mha with wv_b applied by the caller). q[t, h, 0:dk] holds the
 * absorbed nope part (dv = kv_lora floats) and the roped tail; cache rows
 * are [dk] binary16 values (the normed latent, then the roped key tail),
 * stored at row pos % ring (hy4_store_rows_half); the arithmetic is FP32.
 * Token t at position pos[t] attends to positions
 * max(0, pos[t] - window + 1) .. pos[t] (window 0: no lower bound), or to
 * sel[t, 0:n_sel] (positions, -1 for an empty slot) when sel is not NULL.
 * out[t, h, 0:dv] = softmax(scale * q.k, sink[h]) . latent. Positions
 * above pos[t] and repeated selections are skipped. Each token's result
 * depends only on its own query and keys, so a verify pass computes what
 * one-token passes would. Hy4's shape only: dk 576, dv 512, heads a multiple
 * of 4. `work` holds hy4_mla_attention_work(n, heads, n_sel)
 * floats (n_sel 0 without a selection). */
uint64_t hy4_mla_attention_work(uint32_t n, uint32_t heads, uint32_t n_sel);
int hy4_mla_attention(const float* q, const uint16_t* cache, uint32_t ring,
                      const int32_t* pos, uint32_t window, const int32_t* sel,
                      uint32_t n_sel, const float* sinks, float scale,
                      float* out, uint32_t n, uint32_t heads, uint32_t dk,
                      uint32_t dv, float* work, uint64_t work_floats,
                      hipStream_t stream);
int hy4_mla_attention_kv(const float* q, const void* cache, uint32_t ring,
                         int kv_mode, const int32_t* pos, uint32_t window,
                         const int32_t* sel, uint32_t n_sel,
                         const float* sinks, float scale, float* out,
                         uint32_t n, uint32_t heads, uint32_t dk, uint32_t dv,
                         float* work, uint64_t work_floats, hipStream_t stream);

/* DFly2 block MLA attention: n queries q [n][heads][dk] attend to every valid
 * indexed binary16 cache row sel[j] (0 <= sel[j] <= limit, row sel[j] % ring)
 * for j < sel_count and, for query t, to rows 0..t of the FP32 block latent
 * rows kva [n][dk] (kva NULL: to none), with
 * learnable sinks [heads]. Same dk = 576, dv = 512, heads % 4 == 0 contract
 * as hy4_mla_attention; `work` holds hy4_dfly_attention_work(n, heads) floats.
 */
uint64_t hy4_dfly_attention_work(uint32_t n, uint32_t heads);
int hy4_dfly_attention(const float* q, const uint16_t* cache, uint32_t ring,
                       const int32_t* sel, uint32_t sel_count, int32_t limit,
                       const float* kva, const float* sinks, float scale,
                       float* out, uint32_t n, uint32_t heads, uint32_t dk,
                       uint32_t dv, float* work, uint64_t work_floats,
                       hipStream_t stream);
int hy4_dfly_attention_kv(const float* q, const void* cache, uint32_t ring,
                          int kv_mode, const int32_t* sel, uint32_t sel_count,
                          int32_t limit, const float* kva, const float* sinks,
                          float scale, float* out, uint32_t n, uint32_t heads,
                          uint32_t dk, uint32_t dv, float* work,
                          uint64_t work_floats, hipStream_t stream);

/* AttentiveCorrection gated block-prefix read: for a single slot `slot` (0..15)
 * of a draft block, attends q [heads][dk] over block_kv [slot + 1][dk] with
 * rel_bias [heads][16], block_sink [heads], and per-head gate
 * tanh(gate_raw[h] + gate_bias[h][slot]), adding the result into att
 * [heads][dv].
 */
int hy4_dfly_block_gated_attn(const float* q, const float* block_kv,
                              const float* rel_bias, const float* block_sink,
                              const float* gate_raw, const float* gate_bias,
                              float scale, uint32_t slot, uint32_t heads,
                              uint32_t dk, uint32_t dv, float* att,
                              hipStream_t stream);

/* hy4_mla_attention for prefill on the matrix cores (binary16 operands, FP32
 * softmax and accumulation; q as binary16 bits from hy4_mla_absorb), each
 * token over exactly its own keys, so a token's result does not depend on the
 * pass it is in. Key position k is row k % ring of `keys` [ring][dk] (the
 * binary16 cache rows); token t sees max(lo, pos[t] - window + 1)
 * .. pos[t] (lo without a window), or the positions of sel[t, 0:n_sel] in that
 * range. out [n][heads][dv] is binary16 bits (the rounding the wv_b
 * projection applies to its input). dk must be 576, dv 512 and heads a
 * multiple of 32. */
int hy4_mla_prefill(const uint16_t* q, const uint16_t* keys, uint32_t ring,
                    int32_t lo, const int32_t* pos, uint32_t window,
                    const int32_t* sel, uint32_t n_sel, const float* sinks,
                    float scale, uint16_t* out, uint32_t n, uint32_t heads,
                    uint32_t dk, uint32_t dv, hipStream_t stream);
int hy4_mla_prefill_kv(const uint16_t* q, const void* keys, uint32_t ring,
                       int kv_mode, int32_t lo, const int32_t* pos,
                       uint32_t window, const int32_t* sel, uint32_t n_sel,
                       const float* sinks, float scale, uint16_t* out,
                       uint32_t n, uint32_t heads, uint32_t dk, uint32_t dv,
                       hipStream_t stream);

/* hy4_store_rows into binary16: dst row pos[t] % ring = src row t rounded
 * to binary16 (round to nearest even). */
int hy4_store_rows_half(const float* src, uint64_t src_stride, uint16_t* dst,
                        uint32_t ring, const int32_t* pos, uint32_t n,
                        uint32_t dim, hipStream_t stream);
int hy4_store_rows_kv(const float* src, uint64_t src_stride, void* dst,
                      uint32_t ring, int kv_mode, const int32_t* pos,
                      uint32_t n, uint32_t dk, uint32_t dv,
                      hipStream_t stream);
/* Copies n rows of `dim` floats into a ring: dst row pos[t] % ring. */
int hy4_store_rows(const float* src, uint64_t src_stride, float* dst, uint32_t ring, const int32_t* pos,
                   uint32_t n, uint32_t dim, hipStream_t stream);

/* x[i] *= sigmoid(gate[i]) for n * dim values. */
int hy4_sigmoid_mul(float* x, const float* gate, uint64_t count, hipStream_t stream);

/* y[t] = silu(gate[t]) * up[t] (limit <= 0) or silu(min(gate, limit)) *
 * clamp(up, +-limit), times route_w[t] when route_w is not NULL, for rows
 * of dim floats. */
int hy4_swiglu(const float* gate, const float* up, const float* route_w, float* y, uint32_t rows,
               uint32_t dim, float limit, hipStream_t stream);
/* hy4_swiglu rounded to binary16 after the FP32 product (matches feeding
 * hy4_swiglu's output into hy4_f16_dense). */
int hy4_swiglu_half_from_half(const uint16_t* gate_h, const uint16_t* up_h,
                              uint16_t* y_half, uint32_t n, uint32_t dim,
                              hipStream_t stream);
int hy4_swiglu_half(const float* gate, const float* up, const float* route_w,
                    uint16_t* y_half, uint32_t rows, uint32_t dim, float limit,
                    hipStream_t stream);

/* Sigmoid routing (llama.cpp gating 2 with expert bias): probs =
 * sigmoid(logits), pick the k largest probs + bias, weights = probs of the
 * picks normalized to sum 1 (norm) and times `scale`. ids/weights [n][k]. */
int hy4_route(const float* logits, const float* bias, int32_t* ids, float* weights, uint32_t n,
              uint32_t n_experts, uint32_t k, int norm, float scale, hipStream_t stream);

/* out[t] = sum_s y[t, s] over k slots of dim floats. */
int hy4_sum_slots(const float* y, float* out, uint32_t n, uint32_t k, uint32_t dim, hipStream_t stream);
/* hy4_sum_slots rounded to binary16 after the FP32 sum (matches feeding
 * hy4_sum_slots's output into hy4_f16_dense). */
int hy4_sum_slots_half_from_half(const uint16_t* y, uint16_t* out_half,
                                 uint32_t n, uint32_t k, uint32_t dim,
                                 hipStream_t stream);
int hy4_sum_slots_half(const float* y, uint16_t* out_half, uint32_t n,
                       uint32_t k, uint32_t dim, hipStream_t stream);

/* out = a + b (count floats); out may alias either. */
int hy4_add(const float* a, const float* b, float* out, uint64_t count, hipStream_t stream);
/* out[r] = rms_norm(a[r] + b[r], weight, eps) for rows of dim floats (out may
 * alias a or b). Bit-identical to hy4_add + hy4_rms_norm. */
int hy4_add_rms_norm_half(const uint16_t* a_h, const uint16_t* b_h,
                          const float* weight, uint16_t* out_h, uint32_t n,
                          uint32_t dim, float eps, hipStream_t stream);
int hy4_rms_norm_f16_inplace(uint16_t* x_h, const float* weight, uint32_t n,
                             uint32_t dim, float eps, hipStream_t stream);
int hy4_add_rms_norm(const float* a, const float* b, const float* weight,
                     float* out, uint32_t rows, uint32_t dim, float eps,
                     hipStream_t stream);

/* Engram rows: out[t, c, 0:d] = rms_norm(fp8 rows[t, c]) * norm_w[c] *
 * valid[t, c], rows given as FP8 E4M3 bytes [n][cols][d]. */
int hy4_engram_rows(const uint8_t* rows, const float* valid, const float* norm_w, float* out, uint32_t n,
                    uint32_t cols, uint32_t d, float eps, hipStream_t stream);

/* Same as hy4_engram_rows for Q5_0-quantized rows (d a multiple of 32,
 * row_bytes = (d / 32) * 22). */
int hy4_engram_rows_q5_0(const uint8_t* rows, const float* valid,
                         const float* norm_w, float* out, uint32_t n,
                         uint32_t cols, uint32_t d, float eps,
                         hipStream_t stream);

/// Same as hy4_engram_rows for pre-decoded FP32 rows (EXL3 n-gram tables).
int hy4_engram_rows_f32(const float* rows, const float* valid,
                        const float* norm_w, float* out, uint32_t n,
                        uint32_t cols, uint32_t d, float eps,
                        hipStream_t stream);

/* Engram gate and update of the hc streams h[t, hc, dim] from kv[t, hc + 1,
 * dim] (bias added already): for stream i, dot = sum_c rms(h_i)[c] *
 * rms(key_i)[c] * gate_w[i, c] / sqrt(dim), g = sigmoid(sign(dot) *
 * sqrt(max(|dot|, 1e-6))); h_i += any[t] * rms(value) * gamma * (g +
 * hc_scale[i]). */
int hy4_engram_apply(float* h, const float* kv, const float* gate_w, const float* hc_scale,
                     const float* gamma, const float* any, uint32_t n, uint32_t hc, uint32_t dim,
                     float eps, hipStream_t stream);

/* x[t, r, 0:dim] += bias[r, 0:dim] for rows_per_token rows per token (bias
 * [rows_per_token][dim]). */
int hy4_add_bias_rows(float* x, const float* bias, uint32_t n, uint32_t rows_per_token, uint32_t dim,
                      hipStream_t stream);

/* kpool pooling of complete groups: for each group g in groups[0:n_groups],
 * pooled[g, c] = sum_j softmax_j(gate[g*kpool + j, c] + ape[j, c]) *
 * value[g*kpool + j, c], from rows[.., 2 dim] = value | gate stored at row
 * (g*kpool + j) % ring; then rms-normed with norm_w (eps). Output
 * pooled_out[g % pool_ring, dim]. */
int hy4_kpool_pool(const float* rows, uint32_t ring, const int32_t* groups, uint32_t n_groups,
                   uint32_t kpool, const float* ape, const float* norm_w, float eps, float* pooled_out,
                   uint32_t pool_ring, uint32_t dim, hipStream_t stream);
/* As hy4_kpool_pool, fused with 3D RoPE on the last n_rot elements of each
 * pooled group row using group_pos[n_groups] and optional
 * group_hw[n_groups][2]. */
int hy4_kpool_pool_rope(const float* rows, uint32_t ring, const int32_t* groups,
                        const int32_t* group_pos, const int32_t* group_hw,
                        uint32_t n_groups, uint32_t kpool, const float* ape,
                        const float* norm_w, float eps, uint32_t n_rot,
                        float rope_base, float* pooled_out, uint32_t pool_ring,
                        uint32_t dim, hipStream_t stream);

/* Indexer scores: score[t, g] = sum_h relu(q[t, h] . pooled[g]) * w[t, h]
 * for g < n_pool[t] (others -inf), heads of dim floats, pooled rows dim
 * floats, n_pool_max columns per token. */
int hy4_indexer_score(const float* q, const float* w, const float* pooled, const int32_t* n_pool,
                      uint32_t n_pool_max, float* score, uint32_t n, uint32_t heads, uint32_t dim,
                      hipStream_t stream);

/* Converts logits rows to the top-k selection of positions: for token t the
 * k highest finite scores' groups g expand to positions g*kpool + j, then
 * the token's own group positions (pos[t] - pos[t] % kpool .. pos[t]); the
 * rest of sel[t, 0:n_sel] is -1. n_sel = (k + 1) * kpool. Groups are listed
 * by descending score, the lower group first among equal scores. For
 * k > 512 the picked scores are overwritten with -inf. */
int hy4_kpool_select(const float* score, const int32_t* n_pool, uint32_t n_pool_max, const int32_t* pos,
                     uint32_t k, uint32_t kpool, int32_t* sel, uint32_t n, hipStream_t stream);

/* Argmax over n rows of `dim` floats. */
/* Batched attention support (the scores come from a GEMM over every key).
 * Rows r = t * heads + h of `scores` [rows][n_keys] hold scaled q.k for the
 * keys at positions key_pos0 + j. In place: row softmax over the keys token t
 * sees (key position <= pos[t], within `window` when non-zero, and, with a
 * mask [n][n_keys], where it is 0), with the head's sink in the denominator.
 * Masked keys get probability 0. */
int hy4_attn_softmax(float* scores, uint32_t n, uint32_t heads, uint32_t n_keys,
                     int32_t key_pos0, const int32_t* pos, uint32_t window,
                     const float* mask, const float* sinks, hipStream_t stream);
/* dst [count][dim] = binary16 rows of the positions idx[j] of a ring, as
 * floats; a position < 0 or > limit is missing (a zero row). mask
 * [rows][n_keys] = -inf at the missing j, 0 at the other j < count and at every
 * j >= count. */
int hy4_gather_indexed(const uint16_t* src, uint32_t ring, const int32_t* idx,
                       uint32_t count, int32_t limit, uint32_t dim, float* dst,
                       float* mask, uint32_t rows, uint32_t n_keys,
                       hipStream_t stream);
/* dst[r * dst_pitch + i] = src[r * src_pitch + i] for i < width, r < rows
 * (floats). hipMemcpy2DAsync rejects demand-mapped (VMM) memory. */
int hy4_copy_2d(float* dst, uint64_t dst_pitch, const float* src,
                uint64_t src_pitch, uint32_t width, uint64_t rows,
                hipStream_t stream);
/* x += a * b, elementwise over `count` floats; b repeats every `period` floats. */
int hy4_mul_add(float* x, const float* a, const float* b, uint64_t count, uint64_t period, hipStream_t stream);
/* out [blocks * 32] = dequantized Q8_0 blocks. */
int hy4_dequant_q8_0(const void* src, uint64_t blocks, float* out, hipStream_t stream);
/* *out = the index of the largest of x [dim] (dim > 0); ties go to the lower
 * index and NaN counts as -inf. work holds hy4_argmax_work_floats() floats. */
uint64_t hy4_argmax_work_floats(void);
int hy4_argmax(const float* x, uint32_t dim, float* work, int32_t* out,
               hipStream_t stream);
/* Batched finite argmax over `rows` rows of [dim] floats: writes the index of
 * each row's largest finite value (lowest index on ties, -1 if none) to
 * out[rows]. `work` holds at least hy4_argmax_work_floats_batch(rows) floats.
 */
uint64_t hy4_argmax_work_floats_batch(uint32_t rows);
int hy4_argmax_rows(const float* x, uint32_t rows, uint32_t dim, float* work,
                    int32_t* out, hipStream_t stream);

/* Exact device sampling on one resident logit row [dim], adapted from
 * ds41-gufo-extension (ds41_v41_sample_row). `mask` (nullable) is a device
 * packed bitmask of (dim + 31) / 32 words where bit (i & 31) of mask[i >> 5]
 * admits token i. With temperature <= 0, selects the masked finite argmax;
 * with temperature > 0, draws from FP64 softmax(logits / temperature) with
 * uniform u in [0, 1). `scratch` holds HY4_SAMPLE_SCRATCH_BYTES device bytes;
 * writes *out (host) and synchronizes stream. */
#define HY4_SAMPLE_SCRATCH_BYTES 4096u
struct hy4_sample_result {
  int32_t token;
  int32_t degenerate;
  int32_t argmax;
};
int hy4_sample_row(const float* logits, uint32_t dim, const uint32_t* mask,
                   float temperature, double u, void* scratch,
                   struct hy4_sample_result* out, hipStream_t stream);
/* dst [blocks] = Q8_0 blocks of src [blocks * 32] binary16 values:
 * d = max |v| / 127 (binary16), q = v / d rounded to nearest even. */
int hy4_quantize_q8_0_half(const uint16_t* src, uint64_t blocks, void* dst,
                           hipStream_t stream);
/* The same over bfloat16 src, which widens to FP32 exactly: a trunk whose LM
 * head is BF16 quantizes to the same blocks a binary16 one of the same values
 * would. */
int hy4_quantize_q8_0_bf16(const uint16_t* src, uint64_t blocks, void* dst,
                           hipStream_t stream);
/* dst [superblocks] = Q4_K blocks (144 bytes / 256 values, ggml
 * quantize_row_q4_K_ref) from binary16, bfloat16, or Q8_0 rows. */
int hy4_quantize_q4_k_half(const uint16_t* src, uint64_t superblocks, void* dst,
                           hipStream_t stream);
int hy4_quantize_q4_k_bf16(const uint16_t* src, uint64_t superblocks, void* dst,
                           hipStream_t stream);
int hy4_quantize_q4_k_q8_0(const void* src, uint64_t superblocks, void* dst,
                           hipStream_t stream);
/* y [n][m] = x [n][k] w^T for w [m][k], all FP32; each output sums its k
 * products in order, so a token's row does not depend on n. k must be a
 * multiple of 32. */
int hy4_sgemm_nt(const float* x, const float* w, float* y, uint32_t n,
                 uint32_t m, uint32_t k, hipStream_t stream);
/* hy4_sgemm_nt for BF16 w: each weight widens exactly to FP32, so the result
 * equals hy4_sgemm_nt on the widened weights. */
int hy4_bf16_to_f16(const uint16_t* src, uint16_t* dst, uint64_t count,
                    hipStream_t stream);
int hy4_sgemm_nt_f16_f16x(const uint16_t* x_half, const uint16_t* w_half,
                          float* y, uint32_t n, uint32_t m, uint32_t k,
                          hipStream_t stream);
int hy4_sgemm_nt_bf16_f16x(const uint16_t* x_half, const uint16_t* w,
                           float* y, uint32_t n, uint32_t m, uint32_t k,
                           hipStream_t stream);
int hy4_sgemm_nt_bf16(const float* x, const uint16_t* w, float* y, uint32_t n,
                      uint32_t m, uint32_t k, hipStream_t stream);
/* hy4_sgemm_nt for binary16 w, which also widens exactly to FP32. */
int hy4_sgemm_nt_f16(const float* x, const uint16_t* w, float* y, uint32_t n,
                     uint32_t m, uint32_t k, hipStream_t stream);
/* dst [count] = src as BF16 bits, rounded to nearest even. *inexact (device)
 * is set to 1 when some value is not exactly a BF16 value; the caller zeroes
 * it first. dst must not overlap src. */
int hy4_f32_to_bf16(const float* src, uint64_t count, uint16_t* dst,
                    int32_t* inexact, hipStream_t stream);

/* Batched Q8_0, Q4_K and Q6_K projections on the FP16 matrix cores
 * (hy4_f16_mm.hip.cpp). For each group z < groups, out[t, z m + r] =
 * W_z[r] . x[t, z k : z k + k] over n tokens, W_z the z-th [m][k] matrix
 * stored back to back; x rows hold groups * k floats, rounded to FP16 as they
 * are staged, and out rows groups * m floats; non-finite outputs read as 0.
 * With HY4_F16_X_HALF the x rows are FP16 bits, with HY4_F16_OUT_HALF the out
 * rows are FP16 (rounded from the FP32 sums). m must be a multiple of 16 and
 * k of 256; returns 1 otherwise or for other types. */
#define HY4_F16_X_HALF 1u
#define HY4_F16_OUT_HALF 2u
#define HY4_F16_GATE_HALF 4u
int hy4_f16_dense(int type, const void* w, const void* x, void* out, uint32_t m,
                  uint32_t n, uint32_t k, uint32_t groups, uint32_t io,
                  hipStream_t stream);
/* hy4_f16_dense with each output multiplied by sigmoid(gate) before it is
 * stored (and rounded, with HY4_F16_OUT_HALF); gate is FP32 in out's layout,
 * [n][groups * m]. */
int hy4_f16_dense_gated(int type, const void* w, const void* x, void* out,
                        uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                        uint32_t io, const float* gate, hipStream_t stream);
/* out1 = W1 x and out2 = W2 x in one launch, the same results as two
 * hy4_f16_dense calls of one group: W1 [m1][k] and W2 [m2][k] of one type. */
int hy4_f16_dense_pair(int type, const void* w1, void* out1, uint32_t m1,
                       const void* w2, void* out2, uint32_t m2, const void* x,
                       uint32_t n, uint32_t k, uint32_t io, hipStream_t stream);
/* Batched routed experts on the FP16 matrix cores. rows lists the slots
 * grouped by expert, expert e owning rows[bounds[e] .. bounds[e + 1]), and
 * tiles[0:n_tiles] names 128 of them each as expert | index << 16 (see
 * hy4_f16_routed_plan); entries < 0 are skipped. A slot s reads x row
 * s / x_div (FP16 bits); expert e's matrices start e * expert_bytes into w
 * (and w_up). With w_up, y (FP16 bits) [s, r] = route_w[s] *
 * silu(min(gate, limit)) * clamp(up, +-limit) (no clamp for limit <= 0);
 * without it, y (FP32) [s, r] = (W x)[r]. Non-finite products read as 0. */
int hy4_f16_routed_half(int type, const void* w, uint64_t expert_bytes,
                        const void* x, uint32_t x_div, const int32_t* rows,
                        const int32_t* bounds, const int32_t* tiles,
                        uint32_t n_tiles, void* y_half, uint32_t m, uint32_t k,
                        hipStream_t stream);
int hy4_f16_routed(int type, const void* w, const void* w_up,
                   uint64_t expert_bytes, const void* x, uint32_t x_div,
                   const int32_t* rows, const int32_t* bounds,
                   const int32_t* tiles, uint32_t n_tiles, const float* route_w,
                   float limit, void* y, uint32_t m, uint32_t k,
                   hipStream_t stream);
/* Same as hy4_f16_routed with distinct gate/up quant types and expert
 * strides (e.g. Q4_K gate fused with Q6_K up). */
int hy4_f16_routed_mixed(int type, const void* w, uint64_t expert_bytes,
                         int up_type, const void* w_up,
                         uint64_t up_expert_bytes, const void* x,
                         uint32_t x_div, const int32_t* rows,
                         const int32_t* bounds, const int32_t* tiles,
                         uint32_t n_tiles, const float* route_w, float limit,
                         void* y, uint32_t m, uint32_t k, hipStream_t stream);
/* Host side: rows[slots], bounds[n_experts + 1] and tiles (at most
 * slots / 128 + n_experts entries) from the slot experts ids[slots]; ids
 * outside 0 .. n_experts - 1 are skipped. Returns the tile count. */
uint32_t hy4_f16_routed_plan(const int32_t* ids, uint32_t slots,
                             uint32_t n_experts, int32_t* rows, int32_t* bounds,
                             int32_t* tiles);
/* Upper bound on tiles produced by hy4_f16_routed_plan_gpu. */
uint32_t hy4_f16_routed_max_tiles(uint32_t slots, uint32_t n_experts);
/* On-device equivalent of hy4_f16_routed_plan: builds rows[slots],
 * bounds[n_experts + 1], and tiles[max_tiles] (unused entries set to -1)
 * directly on GPU without host synchronization (n_experts <= 1024). */
int hy4_f16_routed_plan_gpu(const int32_t* ids, uint32_t slots,
                            uint32_t n_experts, int32_t* rows, int32_t* bounds,
                            int32_t* tiles, uint32_t max_tiles,
                            hipStream_t stream);
/* A screened LM head over a BF16 matrix [rows][HY4_HEAD_SCREEN_COLS] (rows a
 * multiple of 64): the largest logit, or a sample, of a row of logits without
 * reading most of the head. hy4_head_sketch writes hy4_head_sketch_bytes and
 * synchronizes; it fails for weights that are not finite or reach 256.
 * hy4_head_screen bounds every logit of n inputs x [n][cols] in `scratch`
 * (hy4_head_screen_scratch_bytes). hy4_head_select then writes, for inputs
 * first .. first + n - 1 of the same x, the row in out[0 .. n - 1] with the
 * largest finite logit hy4_gemv_float gives (the lowest on ties), or with
 * temperature > 0 the row with the largest logit + temperature * Gumbel noise:
 * a draw from softmax(logits / temperature), fixed by `seed`. `mask`
 * (nullable) admits rows as in hy4_sample_row; -1 when no row qualifies. */
#define HY4_HEAD_SCREEN_COLS 3072
#define HY4_HEAD_SCREEN_TOKENS 16
#define HY4_HEAD_SCREEN_MAX_ROWS 262144
uint64_t hy4_head_sketch_bytes(uint32_t rows);
uint64_t hy4_head_screen_scratch_bytes(uint32_t rows);
int hy4_head_sketch(const uint16_t* w, uint32_t rows, void* sketch,
                    hipStream_t stream);
int hy4_head_screen(const void* sketch, uint32_t rows, const float* x,
                    uint32_t n, void* scratch, hipStream_t stream);
int hy4_head_select(const uint16_t* w, uint32_t rows, const float* x,
                    uint32_t first, uint32_t n, const uint32_t* mask,
                    float temperature, uint64_t seed, void* scratch,
                    int32_t* out, hipStream_t stream);
/* Filtered draw from screened input `row_idx` using uniform `u` in [0, 1).
 * Supports top_k (1..256, with optional top_p and min_p) and min_p alone
 * (top_k == 0, top_p >= 1, min_keep <= 1). Writes the chosen row to `*out`,
 * or -1 when no row qualifies or too many rows survive the bound. */
int hy4_head_sample_filtered(const uint16_t* w, uint32_t rows, const float* x,
                             uint32_t row_idx, const uint32_t* mask,
                             float temperature, int32_t top_k, float top_p,
                             float min_p, int32_t min_keep, double u,
                             void* scratch, int32_t* out, hipStream_t stream);
/* Reads `a_bytes` at a, then `b_bytes` at b (16-byte aligned; b may be NULL
 * with 0 bytes) and discards them, so that they are in the last-level cache
 * when a later kernel needs them. */
int hy4_read_ahead(const void* a, uint64_t a_bytes, const void* b,
                   uint64_t b_bytes, hipStream_t stream);

#ifdef __cplusplus
}
#endif
