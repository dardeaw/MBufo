#ifndef MBUFO_MODELS_FLINT_KERNELS_KERNELS_HPP_
#define MBUFO_MODELS_FLINT_KERNELS_KERNELS_HPP_

#include <cstddef>
#include <cstdint>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace mbufo::models::flint::kernels {

void ConvertBf16ToF16(const std::uint16_t* in, __half* out, std::size_t count,
                      hipStream_t stream);

void ConvertF32ToF16(const float* in, __half* out, std::size_t count,
                     hipStream_t stream);

void F16Gemv(const __half* w, const float* x, float* y,
             std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
             hipStream_t stream);

bool F16RouterFused(const __half* w, const float* x, float* logits,
                    std::int32_t* ids, float* weights, std::uint32_t* counter,
                    std::uint32_t n_experts, std::uint32_t top_k,
                    std::uint32_t k, bool norm_topk, float scale,
                    hipStream_t stream);

bool Q80DecodeTriple16B(const void* w0, const void* w1, const void* w2,
                        const void* x_q8_1, float* out0, float* out1,
                        float* out2, std::uint32_t k, std::uint32_t r0,
                        std::uint32_t r1, std::uint32_t r2,
                        hipStream_t stream);

bool Q80DecodeAdd16B(const void* w, const void* x_q8_1, float* inout,
                     std::uint32_t k, std::uint32_t rows, hipStream_t stream);

bool Q80DecodeGated16B(const void* up_w, const void* gate_w, const void* x_q8_1,
                       float* out, std::uint32_t k, std::uint32_t rows,
                       hipStream_t stream);

bool MoeDecodeGateUpQ4KFast(const void* gate_w, const void* up_w,
                            const float* x, const std::int32_t* ids, float* act,
                            std::uint32_t top_k, std::uint32_t hidden,
                            std::uint32_t expert_ff, hipStream_t stream);

bool MoeDecodeDownQ5KFast(const void* down_w, const float* act,
                          const std::int32_t* ids, float* down_e,
                          std::uint32_t top_k, std::uint32_t hidden,
                          std::uint32_t expert_ff, hipStream_t stream);

bool MoeVerifyQ4KQ5KUnique(const void* gate_w, const void* up_w,
                           const void* down_w, const float* x,
                           const std::int32_t* ids, float* act_scratch,
                           float* down_e, void* unique_buf,
                           std::uint32_t* d_n_unique, std::uint32_t n_tokens,
                           std::uint32_t n_experts, std::uint32_t top_k,
                           std::uint32_t hidden, std::uint32_t expert_ff,
                           hipStream_t stream);

bool F16AttentionSinkVerify(const float* q, const __half* k_cache,
                            const __half* v_cache, const float* sinks,
                            float* out, std::uint32_t n_tokens,
                            std::uint32_t start_pos,
                            std::uint32_t sliding_window,
                            std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                            std::uint32_t head_dim, float scale,
                            hipStream_t stream);

void ConvertQ6KToQ80(const void* q6k_dev, void* q80_dev, std::size_t n_elems,
                     hipStream_t stream);

void FillSlotTiles(const std::int32_t* ids, std::int32_t* tiles,
                   std::size_t slots, hipStream_t stream);

void BuildRoutedTiles(const std::uint32_t* counts, std::uint32_t n_experts,
                      std::uint32_t tile_rows, std::int32_t* tiles,
                      std::uint32_t* n_tiles, hipStream_t stream);

void RmsNorm(const float* x, const float* weight, float* out,
             std::uint32_t n_tokens, std::uint32_t hidden, float eps,
             hipStream_t stream);

void RmsNormToF16(const float* x, const float* weight, float* out_f32,
                  __half* out_f16, std::uint32_t n_tokens,
                  std::uint32_t hidden, float eps, hipStream_t stream);

void AddResidualRmsNormToF16(float* hidden_inout, const float* add,
                             const float* weight, float* out_f32,
                             __half* out_f16, std::uint32_t n_tokens,
                             std::uint32_t hidden, float eps,
                             hipStream_t stream);

void HeadRmsNorm(float* x, const float* weight, std::uint32_t n_tokens,
                 std::uint32_t n_heads, std::uint32_t head_dim, float eps,
                 hipStream_t stream);

void HeadRmsNormRope(float* q, const float* q_weight, float* k,
                     const float* k_weight, std::uint32_t n_tokens,
                     std::uint32_t start_pos, std::uint32_t n_q_heads,
                     std::uint32_t n_kv_heads, std::uint32_t head_dim,
                     float eps, bool apply_rope, float rope_theta,
                     hipStream_t stream);

void SplitQkvHeadRmsNormRope(const float* qkv, float* q, const float* q_weight,
                             float* k, const float* k_weight, float* v,
                             std::uint32_t n_tokens, std::uint32_t start_pos,
                             std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                             std::uint32_t head_dim, float eps, bool apply_rope,
                             float rope_theta, hipStream_t stream);

void SigmoidTopKRouter(const float* logits, std::int32_t* ids, float* weights,
                       std::uint32_t n_tokens, std::uint32_t n_experts,
                       std::uint32_t top_k, bool norm_topk, float scale,
                       hipStream_t stream);

void SiluMul(const float* gate, const float* up, float* out,
             std::size_t count, hipStream_t stream);

void AddResidual(float* a, const float* b, std::size_t count,
                 hipStream_t stream);

void MoeEpilogueAdd2F32(const float* expert_out, const float* weights,
                        const float* shared_out, float* hidden,
                        std::uint32_t n_tokens, std::uint32_t top_k,
                        std::uint32_t hidden_dim, hipStream_t stream);

void MoeEpilogueAdd2F16(const __half* expert_out, const float* weights,
                        const float* shared_out, float* hidden,
                        std::uint32_t n_tokens, std::uint32_t top_k,
                        std::uint32_t hidden_dim, hipStream_t stream);

void StoreKvF16(const float* k_in, const float* v_in, __half* k_cache,
                __half* v_cache, std::uint32_t n_tokens,
                std::uint32_t start_pos, std::uint32_t n_kv_heads,
                std::uint32_t head_dim, hipStream_t stream);

void F16AttentionSinkDecode(const float* q, const __half* k_cache,
                            const __half* v_cache, const float* sinks,
                            float* out, std::uint32_t seq_len,
                            std::uint32_t sliding_window,
                            std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                            std::uint32_t head_dim, float scale,
                            hipStream_t stream);

void F16AttentionSinkPrefill(const float* q, const __half* k_cache,
                             const __half* v_cache, const float* sinks,
                             float* out, std::uint32_t n_tokens,
                             std::uint32_t start_pos,
                             std::uint32_t sliding_window,
                             std::uint32_t n_q_heads, std::uint32_t n_kv_heads,
                             std::uint32_t head_dim, float scale,
                             hipStream_t stream);

void FlagNonFiniteTokens(const float* data, std::uint32_t n_tokens,
                         std::size_t per_token, std::uint8_t* flags,
                         hipStream_t stream);

std::int32_t Argmax(const float* logits, std::uint32_t vocab_size,
                    std::int32_t* d_out, hipStream_t stream);

void ArgmaxBatch(const float* logits, std::uint32_t n_rows,
                 std::uint32_t vocab_size, std::int32_t* d_out,
                 std::int32_t* host_out, hipStream_t stream,
                 void* scratch = nullptr);

}  // namespace mbufo::models::flint::kernels

#endif  // MBUFO_MODELS_FLINT_KERNELS_KERNELS_HPP_
