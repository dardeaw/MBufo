#ifndef MBUFO_MODELS_GLIMMER_KERNELS_KERNELS_HPP_
#define MBUFO_MODELS_GLIMMER_KERNELS_KERNELS_HPP_

// Llama dense-decoder kernels (gfx1151): embedding gather, RMSNorm,
// standard NeoX RoPE, SiLU-gated MLP activation, dense F16 KV store,
// dense F16 causal attention, and F32->F16 conversion for the shared
// DenseF16Gemm prefill path. The blocked-Q8 KV write/read ride the shared
// core (blocked_kv::QuantizeKvRows / dispatcher), not these kernels.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "src/core/gguf_reader.hpp"

namespace mbufo::models::glimmer::kernels {

/// Embedding lookup from a device-mirrored table (Q8_0 / F32 / F16).
/// `ids` are device token ids; one gathered row per id.
void Embed(const void* table, core::GgmlType type, const std::int32_t* ids,
           float* out, std::uint32_t n_tokens, std::uint32_t hidden,
           hipStream_t stream);

/// RMSNorm over rows: out[t] = rms(x[t]) * gamma.
void RmsNorm(const float* x, const float* gamma, float* out,
             std::uint32_t n_tokens, std::uint32_t dim, float eps,
             hipStream_t stream);

/// RMSNorm over rows without gamma: out[t] = rms(x[t]).
void RmsNormPlain(const float* x, float* out, std::uint32_t n_tokens,
                  std::uint32_t dim, float eps, hipStream_t stream);

/// Fused post norm + residual: residual[t] += rms(x[t]) * gamma.
void RmsNormAdd(const float* x, const float* gamma, float* residual,
                std::uint32_t n_tokens, std::uint32_t dim, float eps,
                hipStream_t stream);

/// Prefill norms with one read per row. With `x`, residual += rms(x) *
/// post_gamma first (RmsNormAdd); with `out16`, out16 = F16(rms(residual) *
/// pre_gamma), the next projection's input. Either may be null, not both.
/// Returns false, launching nothing, unless dim is a multiple of 512 up to
/// 8192.
bool ResidualNorm(const float* x, const float* post_gamma, float* residual,
                  const float* pre_gamma, __half* out16, std::uint32_t n_tokens,
                  std::uint32_t dim, float post_eps, float pre_eps,
                  hipStream_t stream);

/// In-place per-head RMSNorm of [n_tokens][heads][128] rows followed by Rope
/// (theta 0 = no rotation).
void HeadNormRope(float* x, const float* gamma, std::uint32_t n_tokens,
                  std::uint32_t heads, std::uint32_t start_pos, float eps,
                  float theta, hipStream_t stream);

/// Plain residual add (llama has no post-attention/post-FFN norms):
/// residual[i] += x[i] over `count` elements.
void ResidualAdd(const float* x, float* residual, std::size_t count,
                 hipStream_t stream);

/// Consecutive-pair RoPE over the full head dim (muse-glimmer maps to
/// LLAMA_ROPE_TYPE_NORM): pair (x[2i], x[2i+1]) rotates by position *
/// theta^(-2i/d), i in [0, d/2).
void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t head_dim, std::uint32_t start_pos, float theta,
          hipStream_t stream);

/// NeoX-style RoPE over the full head dim (dflash draft maps to
/// LLAMA_ROPE_TYPE_NEOX): pair (x[i], x[i+d/2]) rotates by position *
/// theta^(-2i/d), i in [0, d/2). Same frequencies as Rope, split-half
/// pairing. The target keeps consecutive-pair Rope above.
void RopeNeox(float* x, std::uint32_t n_tokens, std::uint32_t heads,
              std::uint32_t head_dim, std::uint32_t start_pos, float theta,
              hipStream_t stream);

/// out[i] = silu(gate[i]) * up[i] over `count` elements.
void SiluMul(const float* gate, const float* up, float* out,
             std::size_t count, hipStream_t stream);

/// out[i] = sigmoid(gate[i]) * x[i] (attention output gate).
void SigmoidMul(const float* gate, const float* x, float* out,
                std::size_t count, hipStream_t stream);

/// out[i] = tanh(x[i] / cap) * cap (final-logit softcapping; cap <= 0 skips).
void SoftCap(float* x, float cap, std::size_t count, hipStream_t stream);

/// out[i] = x[i] * s (scalar multiply for the output gain).
void ScaleInplace(float* x, float s, std::size_t count, hipStream_t stream);

/// F16 = round_to_f16(silu(gate) * up) / round_to_f16(sigmoid(gate) * x): the GEMM input produced without an F32 round trip
/// (bit-identical to SiluMul / SigmoidMul followed by F32ToF16). count must be a multiple of 4, pointers 16-byte aligned.
void SiluMulToF16(const float* gate, const float* up, __half* out16, std::size_t count, hipStream_t stream);
void SigmoidMulToF16(const float* gate, const float* x, __half* out16, std::size_t count, hipStream_t stream);

/// F32 -> F16 elementwise (activation staging for DenseF16Gemm).
void F32ToF16(const float* in, __half* out, std::size_t count,
              hipStream_t stream);

/// F32 rows -> F16 KV planes at [pos, pos+n).
void StoreKvF16(const float* src, __half* cache, std::uint32_t n_tokens,
                std::uint32_t dim, std::uint32_t start_pos,
                hipStream_t stream);

/// Dense causal attention over F16 KV (the f16 default path): q is F32,
/// caches are [kv_len][kv_heads][d] F16 planes. `score_scale` multiplies
/// the QK scores; `window` is the SWA window (0 = dense causal: query t
/// sees keys [0, t+start]; nonzero: keys older than start+t+1-window are
/// masked out, mirroring llama.cpp SWA semantics).
void AttentionF16(const float* q, const __half* k_cache,
                  const __half* v_cache, float* out, std::uint32_t n_tokens,
                  std::uint32_t start_pos, std::uint32_t heads,
                  std::uint32_t kv_heads, std::uint32_t d, hipStream_t stream,
                  float score_scale, std::uint32_t window = 0);

/// Multi-query blocking F16 causal attention (d == 128 only): one 128-thread
/// block serves a tile of 4 query rows of a single head (one wavefront per
/// query, same lane decomposition and online-softmax order as AttentionF16,
/// hence bit-identical outputs); K/V rows are staged once per block in LDS
/// and shared by the 4 queries. Returns true when the call ran; returns
/// false -- launching nothing -- for unsupported shapes (non-d128,
/// degenerate geometry, tiny calls). `window` follows AttentionF16.
bool AttentionF16MQB(const float* q, const __half* k_cache,
                     const __half* v_cache, float* out,
                     std::uint32_t n_tokens, std::uint32_t start_pos,
                     std::uint32_t heads, std::uint32_t kv_heads,
                     std::uint32_t d, hipStream_t stream, float score_scale,
                     std::uint32_t window = 0);

/// DFlash2 dynamic short convolution (see dflash2.hip.cpp). `x` and `out`
/// are [n_tokens][hidden] and must not alias; `dyn` is the per-token
/// [side][tap][group] projection, `base` the F32 [side][tap][hidden] table.
void Dflash2Conv(const float* x, const float* dyn, const float* base, float* out,
                 std::uint32_t n_tokens, std::uint32_t hidden,
                 std::uint32_t kernel, std::uint32_t group_size,
                 std::uint32_t side, hipStream_t stream);
/// Per-row top-k (k <= 32) of [rows][vocab] logits: ids and values.
/// tmp_ids/tmp_vals: scratch of rows * 64 * k entries (64 = max vocab splits of 8192).
void Dflash2TopK(const float* logits, std::int32_t* out_ids, float* out_vals, std::int32_t* tmp_ids,
                 float* tmp_vals, std::uint32_t rows, std::uint32_t vocab, std::uint32_t k, hipStream_t stream);
/// Selector lattice rows [k candidate ids][k*k transition scores].
void Dflash2Lattice(const std::int32_t* cand, const float* unary,
                    const float* gate, const void* sel_prev,
                    const void* sel_next, std::int32_t anchor, float* out,
                    std::uint32_t rows, std::uint32_t top_k, std::uint32_t rank,
                    float softcap, hipStream_t stream);

}  // namespace mbufo::models::glimmer::kernels

#endif  // MBUFO_MODELS_GLIMMER_KERNELS_KERNELS_HPP_
