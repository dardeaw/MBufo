#ifndef MBUFO_MODELS_LFM3_KERNELS_KERNELS_HPP_
#define MBUFO_MODELS_LFM3_KERNELS_KERNELS_HPP_

// LFM3-specific HIP kernels (gfx1151). Shared elementwise work (embed
// gather, row RMSNorm, SiLU-mul, BF16->F16 narrowing, F16 KV store) rides
// llama::kernels / core launchers; this header adds only what llama lacks:
// per-head RMSNorm for Q/K, zero-tail partial RoPE (rotate-half), the gated
// depthwise short-conv (prefill + rolling decode), the per-head sigmoid
// attention gate, and sliding-window F16 attention.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

namespace mbufo::models::lfm3::kernels {

/// Per-head RMSNorm over the last dimension of [tokens, heads, head_dim]
/// (the HF q_norm/k_norm layout: one gain vector shared by all heads).
void HeadRmsNorm(const float* x, const float* gamma, float* out,
                 std::uint32_t n_tokens, std::uint32_t heads,
                 std::uint32_t head_dim, float eps, hipStream_t stream);

/// Zero-tail partial RoPE (HF compute_default_rope_parameters): the first
/// `rot_dim` dims rotate by the full-dim frequency progression in
/// rotate-half layout; the remaining tail dims are left untouched.
/// `rot_dim` must be even and <= head_dim.
void RopeZeroTail(float* x, std::uint32_t n_tokens, std::uint32_t heads,
                  std::uint32_t head_dim, std::uint32_t rot_dim,
                  std::uint32_t start_pos, float theta, hipStream_t stream);

/// Fused per-head norm + zero-tail RoPE for Q (decode, bit-identical to
/// HeadRmsNorm followed by RopeZeroTail; see kernel notes).
void QNormRopeFused(float* x, const float* gamma, std::uint32_t n_tokens,
                    std::uint32_t heads, std::uint32_t head_dim,
                    std::uint32_t rot_dim, std::uint32_t start_pos,
                    float theta, float eps, hipStream_t stream);

/// Fused per-head norm + zero-tail RoPE + F16 KV store for K (decode,
/// bit-identical to HeadRmsNorm + RopeZeroTail + StoreKvF16).
void KNormRopeStoreFused(float* x, const float* gamma, __half* kv_cache,
                         std::uint32_t n_tokens, std::uint32_t heads,
                         std::uint32_t head_dim, std::uint32_t rot_dim,
                         std::uint32_t start_pos, float theta, float eps,
                         hipStream_t stream);

/// Prefill gated depthwise causal conv for one layer over a token span.
/// `bct` is [tokens, 3*hidden] (B|C|x chunks); writes gated [tokens, hidden]
/// and the last kernel-1 inputs into `state` ([kernel-1, hidden] F32).
/// `state` must be zeroed by the caller at sequence start. With
/// `has_history` the span continues an earlier one: positions before it are
/// read from `state` (the same rows the decode kernel uses).
void GatedConvPrefill(const float* bct, const __half* conv_w, float* gated,
                      float* state, std::uint32_t n_tokens,
                      std::uint32_t hidden, std::uint32_t kernel,
                      hipStream_t stream, bool has_history = false);

/// Single-token decode step of the gated depthwise conv: reads the rolling
/// state ([kernel-1, hidden]), shifts it by the new `bct` row, writes the
/// gated output row. Equivalent to GatedConvPrefill with n_tokens == 1 and
/// the state carried across calls.
void GatedConvDecode(const float* bct_row, const __half* conv_w, float* gated,
                     float* state, std::uint32_t hidden,
                     std::uint32_t kernel, hipStream_t stream);

/// Per-head sigmoid gate: out[t, h, :] = sigmoid(gate[t, h]) * attn[t, h, :]
/// where gate is [tokens, heads] and attn is [tokens, heads, head_dim].
void SigmoidGate(const float* attn, const float* gate, float* out,
                 std::uint32_t n_tokens, std::uint32_t heads,
                 std::uint32_t head_dim, hipStream_t stream);

/// Dense causal attention over F16 KV with an optional trailing sliding
/// window (window == 0 means unbounded). q is F32 [tokens, heads, d];
/// caches are [kv_len][kv_heads][d] F16 planes. One wavefront per
/// (head, query token), same discipline as llama's AttentionF16.
void AttentionF16Window(const float* q, const __half* k_cache,
                        const __half* v_cache, float* out,
                        std::uint32_t n_tokens, std::uint32_t start_pos,
                        std::uint32_t heads, std::uint32_t kv_heads,
                        std::uint32_t d, std::uint32_t window,
                        float score_scale, hipStream_t stream);

}  // namespace mbufo::models::lfm3::kernels

#endif  // MBUFO_MODELS_LFM3_KERNELS_KERNELS_HPP_
