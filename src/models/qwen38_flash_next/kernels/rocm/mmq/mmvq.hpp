#pragma once
#include "common.hpp"

constexpr int MMVQ_MAX_BATCH_SIZE = 8;
constexpr int MMVQ_MAX_ROUTED_BATCH = 64;

// Resolve the first dense decode function before serving; launches no work.
int prepare_q8_decode();

// One expert's independent inputs, in groups of eight. The anchor also
// identifies an inactive slot that must be zeroed.
struct MoeBatchGroup {
  int expert;
  int anchor;
  int token[MMVQ_MAX_BATCH_SIZE];
  uint32_t slots[MMVQ_MAX_BATCH_SIZE];
};

// Q8_0 projections whose integer matrix kernel reads each weight once for up
// to 48 inputs: the hidden-width and hyper-connection matrices.
constexpr bool mmvq_q8_matrix_shape(int k, int rows) {
  return ((k == 2560 || k == 2048 || k == 4096) && rows >= 1024) ||
         (k == 320 && rows == 10240) || (k == 256 && rows == 8192);
}

// Formats whose gated expert projection joins more than eight inputs.
constexpr bool mmvq_moe_joins_batch(ggml_type type) {
  return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ||
         type == GGML_TYPE_Q8_0;
}

// Tuned routed-vector batch limits for gfx1151.
constexpr __host__ __device__ int mmvq_moe_max_batch(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? 4 : 8;
}

void mul_mat_vec_q8_dispatch(const void* weights, const void* gate,
                            const block_q8_1* input, float* output,
                            int k, int rows, int tokens, int input_stride,
                            hipStream_t stream);
// Generic dense decode GEMV for a low-bit (Q4_1/Q5_1) copy of a large Q8_0
// matrix: one wave per weight row, up to eight tokens.
void mul_mat_vec_dense_dispatch(const void* weights, ggml_type type,
                                const block_q8_1* input, float* output, int k,
                                int rows, int tokens, int input_stride,
                                hipStream_t stream);
void mul_mat_vec_moe_dispatch(const void* weights, ggml_type type,
                             const block_q8_1* input, const int32_t* ids, float* output,
                             int k, int rows, int tokens, int experts_used,
                             int input_stride, hipStream_t stream,
                             const int32_t* dst_slots = nullptr);
// Scratch ints mul_mat_vec_moe_gated needs for 2..MMVQ_MAX_BATCH_SIZE tokens:
// a group per slot and two anchor lists.
constexpr int mmvq_moe_group_ints(int tokens, int experts_used) {
  return tokens * experts_used * (tokens + 1) + 2 * (tokens * experts_used + 1);
}

void mul_mat_vec_moe_gated(const void* gate, const void* up, ggml_type type,
                           const block_q8_1* input, const int32_t* ids,
                           int32_t* groups, float* output, int k, int rows,
                           int tokens, int experts_used, int input_stride,
                           hipStream_t stream);

void mul_mat_vec_moe_batch_wave64(const void* gate, const void* up,
                                  ggml_type type, const block_q8_1* input,
                                  const int32_t* groups, float* output, int k,
                                  int rows, int experts_used, int input_stride,
                                  hipStream_t stream);
