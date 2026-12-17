#ifndef MBUFO_FUSED_QWEN3_GEOMETRY_H
#define MBUFO_FUSED_QWEN3_GEOMETRY_H

#include <aie_api/aie.hpp>

using bf16 = bfloat16;

#if !defined(QWEN3_DECODE_MODEL_DIM) || \
    !defined(QWEN3_DECODE_NUM_ATTN_HEADS) || \
    !defined(QWEN3_DECODE_NUM_KV_HEADS) || \
    !defined(QWEN3_DECODE_INTERMEDIATE_SIZE) || \
    !defined(QWEN3_DECODE_GLU_SLICE) || \
    !defined(QWEN3_DECODE_DH) || \
    !defined(QWEN3_DECODE_ATTN_SCALE)
#error "qwen3_geometry.h needs QWEN3_DECODE_* geometry -D flags"
#endif

#ifndef QWEN3_DECODE_GELU
#define QWEN3_DECODE_GELU 0
#endif
#ifndef QWEN3_DECODE_QK_NORM
#define QWEN3_DECODE_QK_NORM 1
#endif
#ifndef QWEN3_DECODE_ROTARY_DIM
#define QWEN3_DECODE_ROTARY_DIM QWEN3_DECODE_DH
#endif
#ifndef QWEN3_DECODE_ATTN_OUTPUT_GATE
#define QWEN3_DECODE_ATTN_OUTPUT_GATE 0
#endif

#define A_SILU 0
#define A_GELU 1
#define A_FUNC (QWEN3_DECODE_GELU ? A_GELU : A_SILU)
#define ATTN_OUTPUT_GATE QWEN3_DECODE_ATTN_OUTPUT_GATE

constexpr int MODEL_DIM = QWEN3_DECODE_MODEL_DIM;
constexpr int NUM_ATTN_HEADS = QWEN3_DECODE_NUM_ATTN_HEADS;
constexpr int NUM_KV_HEADS = QWEN3_DECODE_NUM_KV_HEADS;
constexpr int INTERMEDIATE_SIZE = QWEN3_DECODE_INTERMEDIATE_SIZE;
constexpr int GLU_SLICE = QWEN3_DECODE_GLU_SLICE;
constexpr int DH = QWEN3_DECODE_DH;
constexpr int ROTARY_DIM = QWEN3_DECODE_ROTARY_DIM;
constexpr float ATTN_SCALE = QWEN3_DECODE_ATTN_SCALE;

constexpr int Q4NX_ROW_STRIDE = 16;
constexpr int Q4NX_ROW_STRIDE_SIZE = Q4NX_ROW_STRIDE;
constexpr int Q4NX_ROW_BLOCK_SIZE = 32;
constexpr int Q4NX_COL_BLOCK_SIZE = 256;
constexpr int Q4NX_GROUP_SIZE = 32;

constexpr int Q_HEADS_PER_GROUP = NUM_ATTN_HEADS / NUM_KV_HEADS;
constexpr int DQ = NUM_ATTN_HEADS * DH;
constexpr int DQ_PROJ = ATTN_OUTPUT_GATE ? (2 * DQ) : DQ;
constexpr int DK = NUM_KV_HEADS * DH;
constexpr int DV = DK;

constexpr int GQA_R = 8;
constexpr int GQA_S = 8;
constexpr int GQA_T = 8;
constexpr int KV_HEADS_PER_CU = (NUM_KV_HEADS >= 2) ? 2 : 1;
constexpr int GQA_SEGMENT_SIZE = (KV_HEADS_PER_CU == 2) ? 4 : 8;
constexpr int ATTN_GROUPS_PADDING =
    ((Q_HEADS_PER_GROUP + GQA_SEGMENT_SIZE - 1) / GQA_SEGMENT_SIZE) *
        GQA_SEGMENT_SIZE -
    Q_HEADS_PER_GROUP;
constexpr int Q_HEADS_PER_GROUP_PADDED = Q_HEADS_PER_GROUP + ATTN_GROUPS_PADDING;
constexpr int Q_HEADS_PADDED_PER_CU = KV_HEADS_PER_CU * Q_HEADS_PER_GROUP_PADDED;

#endif
