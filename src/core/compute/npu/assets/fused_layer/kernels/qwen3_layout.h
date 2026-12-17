#ifndef MBUFO_FUSED_QWEN3_LAYOUT_H
#define MBUFO_FUSED_QWEN3_LAYOUT_H

#include "qwen3_geometry.h"

constexpr int MVM_CORES = 16;
constexpr int QKV_REPEATS = (DQ_PROJ + DK + DV) / MVM_CORES / Q4NX_ROW_BLOCK_SIZE;
constexpr int O_DOWN_REPEATS = MODEL_DIM / MVM_CORES / Q4NX_ROW_BLOCK_SIZE;
constexpr int UP_GATE_REPEATS =
    (2 * INTERMEDIATE_SIZE) / MVM_CORES / Q4NX_ROW_BLOCK_SIZE;
constexpr int M_PER_ROUND = Q4NX_ROW_BLOCK_SIZE * MVM_CORES;

constexpr int pkt_id_rms_to_proj = 0;
constexpr int pkt_id_to_rope = 1;
constexpr int pkt_id_to_rms = 4;
constexpr int pkt_id_to_glu = 8;

constexpr bfloat16 exp_scale = 1.44269504089;

#endif
