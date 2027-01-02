// GEMM tile step with a float32 accumulator (AIE2P), used by
// e40_gemm_c8_longk_export.py.
//
// The SDK's mm_bfp_mixed.cc keeps C as BF16 between calls, so every 64 K values
// add one BF16 rounding. That is fine for 16 calls, but the error grows with
// the 64 calls of a 4096-wide K. Here the sum stays float32 until the last
// call. Layouts as in the SDK kernel: A bf16 [M/8][K/8][8][8], B bfp16ebs8 of
// B^T [N/8][K/8], C [M/8][N/8][8][8].

#include <aie_api/aie.hpp>

namespace {
constexpr unsigned kRows = DIM_M / 8, kInner = DIM_K / 8, kCols = DIM_N / 8;
constexpr unsigned kBlock = 64;
static_assert(kRows % 2 == 0 && kCols % 2 == 0);
}  // namespace

extern "C" {

void gemm_f32_zero(float* __restrict acc) {
  const auto zero = aie::zeros<float, 16>();
  for (unsigned i = 0; i < kRows * kCols * kBlock / 16; ++i)
    aie::store_v(acc + i * 16, zero);
}

void gemm_f32_step(const bfloat16* __restrict a, const bfp16ebs8* __restrict b,
                   float* __restrict acc) {
  const bfloat16* __restrict a_row = a;
  float* __restrict c1 = acc;
  unsigned j = 0;
  for (unsigned tile = 0; tile < kRows * kCols / 4; ++tile) {
    float* __restrict c2 = c1 + kCols * kBlock;
    const bfloat16* __restrict a1 = a_row;
    const bfloat16* __restrict a2 = a_row + kInner * kBlock;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> b1(b);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> b2(b);
    b1.seek(j * kInner);
    b2.seek((j + 1) * kInner);

    aie::accum<accfloat, kBlock> c00(aie::load_v<kBlock>(c1));
    aie::accum<accfloat, kBlock> c01(aie::load_v<kBlock>(c1 + kBlock));
    aie::accum<accfloat, kBlock> c10(aie::load_v<kBlock>(c2));
    aie::accum<accfloat, kBlock> c11(aie::load_v<kBlock>(c2 + kBlock));
    for (unsigned i = 0; i < kInner; ++i) {
      const aie::vector<bfloat16, kBlock> v0 = aie::load_v<kBlock>(a1);
      a1 += kBlock;
      const aie::vector<bfloat16, kBlock> v1 = aie::load_v<kBlock>(a2);
      a2 += kBlock;
      aie::accum<accfloat, kBlock> x0;
      x0 = v0;
      // the second conversion takes the multiplier path so both fit a cycle
      aie::accum<accfloat, kBlock> x1 =
          mul_elem_64(v1, concat(broadcast_one_to_v32bfloat16(),
                                 broadcast_one_to_v32bfloat16()));
      const auto w0 = b1.pop();
      const auto w1 = b2.pop();
      c00 = mac_8x8_8x8T(x0.to_vector<bfp16ebs8>(), w0, c00);
      c01 = mac_8x8_8x8T(x0.to_vector<bfp16ebs8>(), w1, c01);
      c10 = mac_8x8_8x8T(x1.to_vector<bfp16ebs8>(), w0, c10);
      c11 = mac_8x8_8x8T(x1.to_vector<bfp16ebs8>(), w1, c11);
    }
    aie::store_v(c1, c00.template to_vector<float>());
    aie::store_v(c1 + kBlock, c01.template to_vector<float>());
    aie::store_v(c2, c10.template to_vector<float>());
    aie::store_v(c2 + kBlock, c11.template to_vector<float>());

    j += 2;
    const bool wrap = j == kCols;
    j = wrap ? 0 : j;
    c1 += wrap ? (kCols + 2) * kBlock : 2 * kBlock;
    a_row += wrap ? 2 * kInner * kBlock : 0;
  }
}

/// The only rounding to BF16, in the caller's rounding mode.
void gemm_f32_finish(const float* __restrict acc, bfloat16* __restrict out) {
  for (unsigned i = 0; i < kRows * kCols; ++i) {
    aie::accum<accfloat, kBlock> v(aie::load_v<kBlock>(acc + i * kBlock));
    aie::store_v(out + i * kBlock, v.template to_vector<bfloat16>());
  }
}

/// For e41_gemm_wide_export.py: block `m` of an accumulator that holds several
/// row blocks, and A already in bfp16ebs8, so it takes half the stream and no
/// conversion here. Both operands come as pairs, A [M/16][K/8][2] and B^T
/// [N/16][K/8][2] of 8 x 8 blocks: the core has two load FIFOs, one for each.
void gemm_f32_zero_at(float* __restrict acc, int m) {
  gemm_f32_zero(acc + m * int(kRows * kCols * kBlock));
}
void gemm_f32_step_bfp_at(const bfp16ebs8* __restrict a,
                          const bfp16ebs8* __restrict b, float* __restrict acc,
                          int m) {
  float* __restrict c1 = acc + m * int(kRows * kCols * kBlock);
  unsigned i = 0, j = 0;
  for (unsigned tile = 0; tile < kRows * kCols / 4; ++tile) {
    float* __restrict c2 = c1 + kCols * kBlock;
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> as(a);
    aie::block_vector_input_buffer_stream<bfp16ebs8, 64> bs(b);
    as.seek(i * kInner);
    bs.seek(j * kInner);
    aie::accum<accfloat, kBlock> c00(aie::load_v<kBlock>(c1));
    aie::accum<accfloat, kBlock> c01(aie::load_v<kBlock>(c1 + kBlock));
    aie::accum<accfloat, kBlock> c10(aie::load_v<kBlock>(c2));
    aie::accum<accfloat, kBlock> c11(aie::load_v<kBlock>(c2 + kBlock));
    // Unrolled, the loads and stores of C overlap with the products: 67 cycles
    // for 32 products, against about 124 with the loop.
#pragma clang loop unroll(full)
    for (unsigned k = 0; k < kInner; ++k) {
      const auto v0 = as.pop();
      const auto v1 = as.pop();
      const auto w0 = bs.pop();
      const auto w1 = bs.pop();
      c00 = mac_8x8_8x8T(v0, w0, c00);
      c01 = mac_8x8_8x8T(v0, w1, c01);
      c10 = mac_8x8_8x8T(v1, w0, c10);
      c11 = mac_8x8_8x8T(v1, w1, c11);
    }
    aie::store_v(c1, c00.template to_vector<float>());
    aie::store_v(c1 + kBlock, c01.template to_vector<float>());
    aie::store_v(c2, c10.template to_vector<float>());
    aie::store_v(c2 + kBlock, c11.template to_vector<float>());

    j += 2;
    const bool wrap = j == kCols;
    j = wrap ? 0 : j;
    i += wrap ? 2 : 0;
    c1 += wrap ? (kCols + 2) * kBlock : 2 * kBlock;
  }
}
void gemm_f32_finish_at(const float* __restrict acc, bfloat16* __restrict out,
                        int m) {
  gemm_f32_finish(acc + m * int(kRows * kCols * kBlock), out);
}

}  // extern "C"
