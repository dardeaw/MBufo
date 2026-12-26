// Trellis-coded expert matvecs (Neutrino-2 packed experts). The codec
// geometry lives in core/quant/trellis_codec.hpp; this file only turns
// tiles into dots. Three shapes share one RDNA3.5-tuned decode core
// (alignbit funnel/rotate, 24-bit scramble mul, LDS codebook + q staging,
// hardware v_dot4_i32_i8 / sudot4):
//  - Slots (decode n=1): one (slot,row) thread; fused Gate+Up+Situ and
//    non-split Down eliminate partials + extra epilogue launches.
//  - Routed (verify n=2..8 & prefill n>8): 100% GPU-driven tiled matmul
//    over compacted expert buckets (TILE_N=8 or 16), zero CPU sync.
//  - Grouped (legacy single-expert fallback).
// Activation side: LaunchTrellisRotateQuantize{,F16} and fused
// LaunchTrellisSituRotateQuantizeHalf apply R^T=(Q (x) H)(sign * .) per
// vector (wave32 warp-shuffle for Hadamard len=1..16) and int8-quantize
// per 576-weight tile, matching the stored W*R layout so W x = W_stored (R^T x).
#if defined(ENGINE_ENABLE_HIP)

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

#include "src/core/compute/gemm/gemm.hpp"

namespace mbufo::core::compute::gemm {
namespace {

constexpr std::uint32_t kMaxCols = 2304;
constexpr std::uint32_t kGroupVecs = 8;

// Single-cycle funnel shift on AMDGCN (valid for sh in 0..31).
__device__ __forceinline__ std::uint32_t TrellisAlignBit(
    std::uint32_t hi, std::uint32_t lo, std::uint32_t sh) {
#if defined(__AMDGCN__)
  return __builtin_amdgcn_alignbit(hi, lo, sh);
#else
  const std::uint32_t s = sh & 31u;
  return s == 0 ? lo : ((hi << (32 - s)) | (lo >> s));
#endif
}

// 16-bit state scramble using full-rate 24-bit multiply (bit-identical to
// ScrambleState16 because both operands are <= 0xFFFF < 2^24).
__device__ __forceinline__ std::uint32_t ScrambleState16Fast(std::uint32_t m) {
  m &= 0xFFFFu;
  m ^= m >> 8;
  m = __umul24(m, 0x88B5u) & 0xFFFFu;
  m ^= m >> 7;
  m = __umul24(m, 0xDB2Du) & 0xFFFFu;
  m ^= m >> 9;
  return m;
}

// Expand 4-bit sign mask `sm` (bits 0..3) to 4 full bytes (0xFF or 0x00) in
// 3 full-rate VALU ops with zero memory traffic.
__device__ __forceinline__ std::uint32_t SignMask32(std::uint32_t sm) {
  const std::uint32_t t = __umul24(sm, 0x00204081u) & 0x01010101u;
  return (t << 8) - t;
}

// Zero-safe SWAR byte-wise negate for signed int8 bytes in [-127, 127].
// Bytes with `xor_m == 0xFF` and value != 0 are two's-complement negated with
// zero cross-byte carry; zero bytes stay 0.
__device__ __forceinline__ std::uint32_t NegateMaskedBytes(
    std::uint32_t w, std::uint32_t xor_m) {
  const std::uint32_t nz =
      (((w & 0x7F7F7F7Fu) + 0x7F7F7F7Fu) | w) & 0x80808080u;
  const std::uint32_t add1 = (nz >> 7) & xor_m;
  const std::uint32_t eff_xor = (add1 << 8) - add1;
  return (w ^ eff_xor) + add1;
}

__device__ __forceinline__ std::int32_t Dot4S8(std::uint32_t a,
                                               std::uint32_t b,
                                               std::int32_t acc) {
#if defined(__GFX11__) || defined(__GFX12__)
  return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true,
                                 static_cast<int>(b), acc, false);
#elif defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx942__) || defined(__gfx1030__)
  return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), acc,
                                false);
#else
  const auto* pa = reinterpret_cast<const signed char*>(&a);
  const auto* pb = reinterpret_cast<const signed char*>(&b);
  return acc + pa[0] * pb[0] + pa[1] * pb[1] + pa[2] * pb[2] + pa[3] * pb[3];
#endif
}

__device__ __forceinline__ float SituActivate(float g, float u) {
  const float gs = 4.0F * tanhf(g * 0.25F);
  const float us = 25.0F * tanhf(u * 0.04F);
  return gs * (1.0F / (1.0F + __expf(-g))) * us;
}

using TrellisU16x2 = __attribute__((__vector_size__(4))) std::uint16_t;

// Two-state packed 16-bit scramble (bit-identical to ScrambleState16Fast).
__device__ __forceinline__ TrellisU16x2 ScrambleState16Pair(
    std::uint16_t a, std::uint16_t b) {
  TrellisU16x2 m = {a, b};
  const TrellisU16x2 s8 = {8, 8};
  const TrellisU16x2 s7 = {7, 7};
  const TrellisU16x2 s9 = {9, 9};
  const TrellisU16x2 c1 = {0x88B5u, 0x88B5u};
  const TrellisU16x2 c2 = {0xDB2Du, 0xDB2Du};
  m ^= (m >> s8);
  m *= c1;
  m ^= (m >> s7);
  m *= c2;
  m ^= (m >> s9);
  return m;
}

// Pre-expand 1024-entry codebook into 4 byte rotations (16 KB LDS) plus the
// 16-entry sign-mask table (64 B LDS), eliminating per-step rotate + mask ALU.
__device__ __forceinline__ void LoadPreRotatedCodebook(
    std::uint32_t* s_rot, std::uint32_t* s_sm,
    const std::int32_t* __restrict__ codebook, std::uint32_t tid,
    std::uint32_t block_threads) {
  for (std::uint32_t i = tid; i < 1024u; i += block_threads) {
    const std::uint32_t cw = static_cast<std::uint32_t>(codebook[i]);
    s_rot[i] = cw;
    s_rot[1024u + i] = TrellisAlignBit(cw, cw, 8u);
    s_rot[2048u + i] = TrellisAlignBit(cw, cw, 16u);
    s_rot[3072u + i] = TrellisAlignBit(cw, cw, 24u);
  }
  if (tid < 16u) s_sm[tid] = SignMask32(tid);
}

// Compile-time bit-extraction schedule for RATE in {4..8}. Eliminates the
// per-iteration reload branch and folds all shift amounts into immediates.
template <std::uint32_t RATE, std::uint32_t ITER, std::uint32_t K,
          std::uint32_t END, typename Emit4>
__device__ __forceinline__ void TrellisUnrollIter(
    const std::uint32_t* tile_words, std::uint32_t w2, std::uint32_t w1,
    std::uint32_t w0, Emit4&& emit4) {
  constexpr std::uint32_t kNextEnd = END + 4u * RATE;
  constexpr bool kReload = (kNextEnd > 32u * (K + 1u));
  constexpr std::uint32_t kNextK = K + (kReload ? 1u : 0u);
  constexpr std::uint32_t kShift = 32u * (kNextK + 1u) - kNextEnd;
  if constexpr (kReload) {
    w2 = w1;
    w1 = w0;
    w0 = tile_words[kNextK * 32u];
  }
  const std::uint32_t lo = TrellisAlignBit(w1, w0, kShift);
  const std::uint32_t hi = TrellisAlignBit(w2, w1, kShift);
  const TrellisU16x2 p0 = ScrambleState16Pair(
      static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 3u * RATE)),
      static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 2u * RATE)));
  const TrellisU16x2 p1 = ScrambleState16Pair(
      static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 1u * RATE)),
      static_cast<std::uint16_t>(lo));
  emit4(ITER * 4u, p0[0], p0[1], p1[0], p1[1]);
  if constexpr (ITER + 1u < 36u) {
    TrellisUnrollIter<RATE, ITER + 1u, kNextK, kNextEnd>(tile_words, w2, w1,
                                                         w0, emit4);
  }
}

template <std::uint32_t RATE, typename Emit4>
__device__ __forceinline__ void TrellisDecodeRate4Const(
    const std::uint32_t* tile_words, Emit4&& emit4) {
  constexpr std::uint32_t kNw = (144u * RATE + 31u) / 32u;
  constexpr std::uint32_t kLead = (RATE & 1u) ? 16u : 0u;
  const std::uint32_t w2 = tile_words[(kNw - 2u) * 32u];
  const std::uint32_t w1 = tile_words[(kNw - 1u) * 32u];
  const std::uint32_t w0 = tile_words[0];
  TrellisUnrollIter<RATE, 0u, 0u, kLead>(tile_words, w2, w1, w0, emit4);
}

// Non-unrolled compile-time-rate loop with 4-word lookahead prefetch (hides
// DRAM latency behind scramble + LDS + sudot4 while keeping VGPR count low).
template <std::uint32_t RATE, typename Emit4>
__device__ __forceinline__ void TrellisDecodeRateLoop(
    const std::uint32_t* tile_words, Emit4&& emit4) {
  constexpr std::uint32_t kNw = (144u * RATE + 31u) / 32u;
  constexpr std::uint32_t kLead = (RATE & 1u) ? 16u : 0u;
  std::uint32_t w2 = tile_words[(kNw - 2u) * 32u];
  std::uint32_t w1 = tile_words[(kNw - 1u) * 32u];
  std::uint32_t w0 = tile_words[0];
  std::uint32_t pf0 = tile_words[32u];
  std::uint32_t pf1 = tile_words[64u];
  std::uint32_t pf2 = tile_words[96u];
  std::uint32_t pf3 = tile_words[128u];
  std::uint32_t k = 0;
  std::uint32_t end = kLead;
  for (std::uint32_t t = 0; t < 144u; t += 4u) {
    end += 4u * RATE;
    if (end > 32u * (k + 1u)) {
      ++k;
      w2 = w1;
      w1 = w0;
      w0 = pf0;
      pf0 = pf1;
      pf1 = pf2;
      pf2 = pf3;
      const std::uint32_t fk = k + 4u;
      pf3 = (fk < kNw) ? tile_words[fk * 32u] : 0u;
    }
    const std::uint32_t shift = 32u * (k + 1u) - end;
    const std::uint32_t lo = TrellisAlignBit(w1, w0, shift);
    const std::uint32_t hi = TrellisAlignBit(w2, w1, shift);
    const TrellisU16x2 p0 = ScrambleState16Pair(
        static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 3u * RATE)),
        static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 2u * RATE)));
    const TrellisU16x2 p1 = ScrambleState16Pair(
        static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 1u * RATE)),
        static_cast<std::uint16_t>(lo));
    emit4(t, p0[0], p0[1], p1[0], p1[1]);
  }
}

// Fast single-vector dot using pre-rotated 16 KB LDS + s_sm[16] + branchless
// compile-time RATE bit extraction (4..8).
template <std::uint32_t RATE>
__device__ __forceinline__ std::int32_t TrellisDotTileSingleConst(
    const std::uint32_t* tile_words, const std::uint32_t* s_rot,
    const std::uint32_t* s_sm, const std::uint32_t* s_q) {
  std::int32_t isum_pos = 0;
  std::int32_t isum_neg = 0;
  TrellisDecodeRate4Const<RATE>(
      tile_words, [&](std::uint32_t t, std::uint32_t m0, std::uint32_t m1,
                      std::uint32_t m2, std::uint32_t m3) {
        const uint4 q4 = *reinterpret_cast<const uint4*>(s_q + t);
        const std::uint32_t ms[4] = {m0, m1, m2, m3};
        const std::uint32_t qs[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t m = ms[i];
          const std::uint32_t wr =
              s_rot[(m & 1023u) | ((m >> 4) & 3072u)];
          const std::uint32_t xm = s_sm[(m >> 10) & 0xFu];
          isum_pos = Dot4S8(wr & ~xm, qs[i], isum_pos);
          isum_neg = Dot4S8(wr & xm, qs[i], isum_neg);
        }
      });
  return isum_pos - isum_neg;
}

template <std::uint32_t RATE>
__device__ __forceinline__ std::int32_t TrellisDotTileSingleLoop(
    const std::uint32_t* tile_words, const std::uint32_t* s_rot,
    const std::uint32_t* s_sm, const std::uint32_t* s_q) {
  std::int32_t isum_pos = 0;
  std::int32_t isum_neg = 0;
  TrellisDecodeRateLoop<RATE>(
      tile_words, [&](std::uint32_t t, std::uint32_t m0, std::uint32_t m1,
                      std::uint32_t m2, std::uint32_t m3) {
        const uint4 q4 = *reinterpret_cast<const uint4*>(s_q + t);
        const std::uint32_t ms[4] = {m0, m1, m2, m3};
        const std::uint32_t qs[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t m = ms[i];
          const std::uint32_t wr =
              s_rot[(m & 1023u) | ((m >> 4) & 3072u)];
          const std::uint32_t xm = s_sm[(m >> 10) & 0xFu];
          isum_pos = Dot4S8(wr & ~xm, qs[i], isum_pos);
          isum_neg = Dot4S8(wr & xm, qs[i], isum_neg);
        }
      });
  return isum_pos - isum_neg;
}

// Single-vector decode core fallback for arbitrary runtime rates outside 4..8.
__device__ __forceinline__ std::int32_t TrellisDotTileSingle(
    const std::uint32_t* tile_words, std::uint32_t n_words, std::uint32_t rate,
    const std::int32_t* s_codebook, const std::uint32_t* s_q) {
  const std::uint32_t lead = (rate & 1u) ? 16u : 0u;
  std::uint32_t w2 = tile_words[(n_words - 2) * 32];
  std::uint32_t w1 = tile_words[(n_words - 1) * 32];
  std::uint32_t w0 = tile_words[0];
  std::uint32_t k = 0;
  std::uint32_t end = lead;
  std::int32_t isum_pos = 0;
  std::int32_t isum_neg = 0;
  for (std::uint32_t t = 0; t < 144; t += 4) {
    end += 4 * rate;
    if (end > 32 * (k + 1)) {
      ++k;
      w2 = w1;
      w1 = w0;
      w0 = tile_words[k * 32];
    }
    const std::uint32_t shift = 32 * (k + 1) - end;
    const std::uint32_t lo = TrellisAlignBit(w1, w0, shift);
    const std::uint32_t hi = TrellisAlignBit(w2, w1, shift);
    const uint4 q4 = *reinterpret_cast<const uint4*>(s_q + t);
    const std::uint32_t qs[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
    for (std::uint32_t i = 0; i < 4; ++i) {
      std::uint32_t m = TrellisAlignBit(hi, lo, (3 - i) * rate);
      m = ScrambleState16Fast(m);
      const std::uint32_t cw = static_cast<std::uint32_t>(s_codebook[m & 1023]);
      const std::uint32_t w_rot = TrellisAlignBit(cw, cw, (m >> 11) & 24u);
      const std::uint32_t xor_m = SignMask32((m >> 10) & 0xFu);
      isum_pos = Dot4S8(w_rot & ~xor_m, qs[i], isum_pos);
      isum_neg = Dot4S8(w_rot & xor_m, qs[i], isum_neg);
    }
  }
  return isum_pos - isum_neg;
}

// Multi-vector decode core: emits one packed signed 4xint8 word per step so
// callers run a single sudot4 per vector in the tile.
template <typename EmitWord>
__device__ __forceinline__ void TrellisDecodeTilePacked(
    const std::uint32_t* tile_words, std::uint32_t n_words, std::uint32_t rate,
    const std::int32_t* s_codebook, EmitWord&& emit) {
  const std::uint32_t lead = (rate & 1u) ? 16u : 0u;
  std::uint32_t w2 = tile_words[(n_words - 2) * 32];
  std::uint32_t w1 = tile_words[(n_words - 1) * 32];
  std::uint32_t w0 = tile_words[0];
  std::uint32_t k = 0;
  std::uint32_t end = lead;
  for (std::uint32_t t = 0; t < 144; t += 4) {
    end += 4 * rate;
    if (end > 32 * (k + 1)) {
      ++k;
      w2 = w1;
      w1 = w0;
      w0 = tile_words[k * 32];
    }
    const std::uint32_t shift = 32 * (k + 1) - end;
    const std::uint32_t lo = TrellisAlignBit(w1, w0, shift);
    const std::uint32_t hi = TrellisAlignBit(w2, w1, shift);
#pragma unroll
    for (std::uint32_t i = 0; i < 4; ++i) {
      std::uint32_t m = TrellisAlignBit(hi, lo, (3 - i) * rate);
      m = ScrambleState16Fast(m);
      const std::uint32_t cw = static_cast<std::uint32_t>(s_codebook[m & 1023]);
      const std::uint32_t w_rot = TrellisAlignBit(cw, cw, (m >> 11) & 24u);
      const std::uint32_t xor_m = SignMask32((m >> 10) & 0xFu);
      const std::uint32_t w_signed = NegateMaskedBytes(w_rot, xor_m);
      emit(t + i, w_signed);
    }
  }
}

// Dispatches runtime rate (uniform across every thread in a slot/tile) to
// compile-time RATE in {4..8} using pre-rotated 16 KB LDS + s_sm[16].
__device__ __forceinline__ std::int32_t TrellisDotTileSingleFast(
    const std::uint32_t* tile_words, std::uint32_t n_words, std::uint32_t rate,
    const std::uint32_t* s_rot, const std::uint32_t* s_sm,
    const std::uint32_t* s_q) {
  switch (rate) {
    case 4u: return TrellisDotTileSingleLoop<4u>(tile_words, s_rot, s_sm, s_q);
    case 5u: return TrellisDotTileSingleLoop<5u>(tile_words, s_rot, s_sm, s_q);
    case 6u: return TrellisDotTileSingleLoop<6u>(tile_words, s_rot, s_sm, s_q);
    case 7u: return TrellisDotTileSingleLoop<7u>(tile_words, s_rot, s_sm, s_q);
    case 8u: return TrellisDotTileSingleLoop<8u>(tile_words, s_rot, s_sm, s_q);
    default:
      return TrellisDotTileSingle(tile_words, n_words, rate,
                                  reinterpret_cast<const std::int32_t*>(s_rot),
                                  s_q);
  }
}

__global__ void __launch_bounds__(256) TrellisMatvecSlotsKernel(
    const std::uint32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ index,
    const float* __restrict__ scale, const std::int32_t* __restrict__ codebook,
    const std::int8_t* __restrict__ q, const float* __restrict__ q_scales,
    const std::int32_t* __restrict__ ids, float* __restrict__ out,
    std::uint32_t rows, std::uint32_t cols, std::uint32_t top_k,
    bool q_per_slot) {
  __shared__ std::uint32_t s_rot[4096];
  __shared__ std::uint32_t s_sm[16];
  __shared__ alignas(16) std::uint32_t s_q[144];
  const std::uint32_t tid = threadIdx.x;
  LoadPreRotatedCodebook(s_rot, s_sm, codebook, tid, blockDim.x);
  const std::uint32_t row = blockIdx.x * blockDim.x + tid;
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t expert = ids[slot];
  if (expert < 0) {
    if (row < rows) out[static_cast<std::size_t>(slot) * rows + row] = 0.0F;
    return;
  }
  const std::uint32_t vec = q_per_slot ? slot : slot / top_k;
  const std::uint32_t first = static_cast<std::uint32_t>(index[2 * expert]);
  const std::uint32_t rate = static_cast<std::uint32_t>(index[2 * expert + 1]);
  const std::uint32_t n_words = ::mbufo::core::quant::trellis::TileWords(rate);
  const std::uint32_t n_tiles =
      cols / ::mbufo::core::quant::trellis::kTileWeights;
  const std::uint32_t* qrow32 = reinterpret_cast<const std::uint32_t*>(
      q + static_cast<std::size_t>(vec) * cols);
  const float* qscale = q_scales + static_cast<std::size_t>(vec) * n_tiles;
  float sum = 0.0F;
  for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
    if (tid < 144) s_q[tid] = qrow32[tile * 144 + tid];
    __syncthreads();
    if (row < rows) {
      const std::uint32_t* tile_words =
          tiles + first + ((row / 32) * n_tiles + tile) * n_words * 32 +
          (row % 32);
      const std::int32_t isum =
          TrellisDotTileSingleFast(tile_words, n_words, rate, s_rot, s_sm, s_q);
      sum += static_cast<float>(isum) * qscale[tile];
    }
    __syncthreads();
  }
  if (row < rows) {
    out[static_cast<std::size_t>(slot) * rows + row] =
        sum * scale[static_cast<std::size_t>(expert) * rows + row];
  }
}

// Fused gate + up + situ decode kernel for single-token / small-slot decode:
// uses 256 threads/block (beats 128 threads by ~25% on gfx1152), pre-rotated
// 16 KB LDS codebook, and compile-time RATE fast paths.
__global__ void __launch_bounds__(256) TrellisMatvecSlotsGateUpSituKernel(
    const std::uint32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ index,
    const float* __restrict__ scale, const std::int32_t* __restrict__ codebook,
    const std::int8_t* __restrict__ q, const float* __restrict__ q_scales,
    const std::int32_t* __restrict__ ids, float* __restrict__ act_out,
    std::uint32_t ff, std::uint32_t cols, std::uint32_t top_k) {
  __shared__ std::uint32_t s_rot[4096];
  __shared__ std::uint32_t s_sm[16];
  __shared__ alignas(16) std::uint32_t s_q[144];
  const std::uint32_t tid = threadIdx.x;
  LoadPreRotatedCodebook(s_rot, s_sm, codebook, tid, blockDim.x);
  const std::uint32_t row = blockIdx.x * blockDim.x + tid;
  const std::uint32_t slot = blockIdx.y;
  const std::int32_t expert = ids[slot];
  if (expert < 0) {
    if (row < ff) act_out[static_cast<std::size_t>(slot) * ff + row] = 0.0F;
    return;
  }
  const std::uint32_t vec = slot / top_k;
  const std::uint32_t first = static_cast<std::uint32_t>(index[2 * expert]);
  const std::uint32_t rate = static_cast<std::uint32_t>(index[2 * expert + 1]);
  const std::uint32_t n_words = ::mbufo::core::quant::trellis::TileWords(rate);
  const std::uint32_t n_tiles =
      cols / ::mbufo::core::quant::trellis::kTileWeights;
  const std::uint32_t* qrow32 = reinterpret_cast<const std::uint32_t*>(
      q + static_cast<std::size_t>(vec) * cols);
  const float* qscale = q_scales + static_cast<std::size_t>(vec) * n_tiles;
  const std::uint32_t row_blk_g = row / 32;
  const std::uint32_t row_blk_u = (row + ff) / 32;
  const std::uint32_t lane32 = row % 32;
  float sum_g = 0.0F;
  float sum_u = 0.0F;
  for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
    if (tid < 144u) s_q[tid] = qrow32[tile * 144u + tid];
    __syncthreads();
    if (row < ff) {
      const float qs = qscale[tile];
      const std::uint32_t* tw_g =
          tiles + first + (row_blk_g * n_tiles + tile) * n_words * 32 + lane32;
      const std::uint32_t* tw_u =
          tiles + first + (row_blk_u * n_tiles + tile) * n_words * 32 + lane32;
      const std::int32_t ig =
          TrellisDotTileSingleFast(tw_g, n_words, rate, s_rot, s_sm, s_q);
      const std::int32_t iu =
          TrellisDotTileSingleFast(tw_u, n_words, rate, s_rot, s_sm, s_q);
      sum_g += static_cast<float>(ig) * qs;
      sum_u += static_cast<float>(iu) * qs;
    }
    __syncthreads();
  }
  if (row < ff) {
    const std::size_t sc_base = static_cast<std::size_t>(expert) * (2ULL * ff);
    const float g = sum_g * scale[sc_base + row];
    const float u = sum_u * scale[sc_base + ff + row];
    act_out[static_cast<std::size_t>(slot) * ff + row] = SituActivate(g, u);
  }
}

// GPU-routed tiled trellis matmul (zero CPU sync): each block processes 256
// output rows for one (expert, token-chunk) tile of up to TILE_N vectors.
// For TILE_N==4 (speculative verify n=2..8), splits cleanly between active_n==1
// (dominant ~90% case: single-vector decode, 144B q staging) and 2..4 vectors
// while staying under 56 VGPRs for full 16-wave/SIMD occupancy.
template <std::uint32_t TILE_N>
__global__ void __launch_bounds__(256) TrellisRoutedMatmulKernel(
    const std::uint32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ index,
    const float* __restrict__ scale, const std::int32_t* __restrict__ codebook,
    const std::int8_t* __restrict__ q, const float* __restrict__ q_scales,
    const std::int32_t* __restrict__ routed_tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out, __half* __restrict__ out_half,
    float* __restrict__ out_f32, std::uint32_t rows, std::uint32_t cols,
    const std::uint32_t* __restrict__ d_n_tiles) {
  static_assert(TILE_N % 4 == 0, "TILE_N must be a multiple of 4");
  const std::uint32_t tile_idx = blockIdx.y;
  if (d_n_tiles != nullptr && tile_idx >= *d_n_tiles) return;

  __shared__ std::uint32_t s_rot[4096];
  __shared__ std::uint32_t s_sm[16];
  __shared__ alignas(16) std::uint32_t s_q[144][TILE_N];
  __shared__ std::int32_t s_in[TILE_N];
  __shared__ std::int32_t s_out[TILE_N];
  __shared__ float s_qscale[TILE_N];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t desc = static_cast<std::uint32_t>(routed_tiles[tile_idx]);
  const std::uint32_t expert = desc & 0xFFFFu;
  const std::uint32_t chunk = desc >> 16;
  const std::int32_t bucket_start = pad_bounds[expert];
  const std::int32_t bucket_end = pad_bounds[expert + 1];
  const std::int32_t base =
      bucket_start + static_cast<std::int32_t>(chunk * TILE_N);
  const std::uint32_t active_n =
      (base < bucket_end)
          ? ((static_cast<std::uint32_t>(bucket_end - base) < TILE_N)
                 ? static_cast<std::uint32_t>(bucket_end - base)
                 : TILE_N)
          : 0u;
  if (active_n == 0u) return;

  LoadPreRotatedCodebook(s_rot, s_sm, codebook, tid, blockDim.x);
  if (tid < TILE_N) {
    const std::int32_t p = base + static_cast<std::int32_t>(tid);
    const bool ok = p < bucket_end;
    s_in[tid] = ok ? rows_in[p] : -1;
    s_out[tid] = ok ? rows_out[p] : -1;
  }
  __syncthreads();

  const std::uint32_t row = blockIdx.x * blockDim.x + tid;
  const std::uint32_t first = static_cast<std::uint32_t>(index[2 * expert]);
  const std::uint32_t rate = static_cast<std::uint32_t>(index[2 * expert + 1]);
  const std::uint32_t n_words = ::mbufo::core::quant::trellis::TileWords(rate);
  const std::uint32_t n_tiles =
      cols / ::mbufo::core::quant::trellis::kTileWeights;
  const std::uint32_t cols32 = cols / 4;
  const std::uint32_t* q32 = reinterpret_cast<const std::uint32_t*>(q);

  if constexpr (TILE_N == 4u) {
    if (active_n == 1u) {
      const std::int32_t src_row = s_in[0];
      const std::int32_t dst_row = s_out[0];
      const std::uint32_t* qrow32 =
          q32 + static_cast<std::size_t>(src_row) * cols32;
      const float* qsc = q_scales + static_cast<std::size_t>(src_row) * n_tiles;
      std::uint32_t* s_q1 = &s_q[0][0];
      float acc0 = 0.0F;
      for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
        if (tid < 144u) s_q1[tid] = qrow32[tile * 144u + tid];
        __syncthreads();
        if (row < rows) {
          const std::uint32_t* tile_words =
              tiles + first + ((row / 32) * n_tiles + tile) * n_words * 32 +
              (row % 32);
          const std::int32_t isum =
              TrellisDotTileSingleFast(tile_words, n_words, rate, s_rot, s_sm,
                                       s_q1);
          acc0 += static_cast<float>(isum) * qsc[tile];
        }
        __syncthreads();
      }
      if (row < rows && dst_row >= 0) {
        const float val =
            acc0 * scale[static_cast<std::size_t>(expert) * rows + row];
        if (out_half != nullptr) {
          out_half[static_cast<std::size_t>(dst_row) * rows + row] =
              __float2half(val);
        } else {
          out_f32[static_cast<std::size_t>(dst_row) * rows + row] = val;
        }
      }
      return;
    }
  }

  float acc[TILE_N];
#pragma unroll
  for (std::uint32_t v = 0; v < TILE_N; ++v) acc[v] = 0.0F;

  for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
    // Coalesced load of q[s_in[v], tile*576 .. +576] into s_q[step][v].
    for (std::uint32_t idx = tid; idx < TILE_N * 144u; idx += blockDim.x) {
      const std::uint32_t v = idx / 144u;
      const std::uint32_t step = idx - v * 144u;
      const std::int32_t src_row = s_in[v];
      s_q[step][v] =
          (src_row >= 0)
              ? q32[static_cast<std::size_t>(src_row) * cols32 + tile * 144u +
                    step]
              : 0u;
    }
    if (tid < TILE_N) {
      const std::int32_t src_row = s_in[tid];
      s_qscale[tid] =
          (src_row >= 0)
              ? q_scales[static_cast<std::size_t>(src_row) * n_tiles + tile]
              : 0.0F;
    }
    __syncthreads();

    if (row < rows) {
      const std::uint32_t* tile_words =
          tiles + first + ((row / 32) * n_tiles + tile) * n_words * 32 +
          (row % 32);
      std::int32_t isum[TILE_N];
#pragma unroll
      for (std::uint32_t v = 0; v < TILE_N; ++v) isum[v] = 0;

      auto emit_packed4 = [&](std::uint32_t t, std::uint32_t m0, std::uint32_t m1,
                              std::uint32_t m2, std::uint32_t m3) {
        const std::uint32_t ms[4] = {m0, m1, m2, m3};
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t m = ms[i];
          const std::uint32_t w_rot = s_rot[(m & 1023u) | ((m >> 4) & 3072u)];
          const std::uint32_t xor_m = s_sm[(m >> 10) & 0xFu];
          const std::uint32_t w_signed = NegateMaskedBytes(w_rot, xor_m);
#pragma unroll
          for (std::uint32_t v = 0; v < TILE_N; v += 4) {
            const uint4 qv = *reinterpret_cast<const uint4*>(&s_q[t + i][v]);
            isum[v + 0] = Dot4S8(w_signed, qv.x, isum[v + 0]);
            isum[v + 1] = Dot4S8(w_signed, qv.y, isum[v + 1]);
            isum[v + 2] = Dot4S8(w_signed, qv.z, isum[v + 2]);
            isum[v + 3] = Dot4S8(w_signed, qv.w, isum[v + 3]);
          }
        }
      };
      switch (rate) {
        case 4u: TrellisDecodeRateLoop<4u>(tile_words, emit_packed4); break;
        case 5u: TrellisDecodeRateLoop<5u>(tile_words, emit_packed4); break;
        case 6u: TrellisDecodeRateLoop<6u>(tile_words, emit_packed4); break;
        case 7u: TrellisDecodeRateLoop<7u>(tile_words, emit_packed4); break;
        case 8u: TrellisDecodeRateLoop<8u>(tile_words, emit_packed4); break;
        default:
          TrellisDecodeTilePacked(
              tile_words, n_words, rate,
              reinterpret_cast<const std::int32_t*>(s_rot),
              [&](std::uint32_t step, std::uint32_t w_signed) {
#pragma unroll
                for (std::uint32_t v = 0; v < TILE_N; v += 4) {
                  const uint4 qv =
                      *reinterpret_cast<const uint4*>(&s_q[step][v]);
                  isum[v + 0] = Dot4S8(w_signed, qv.x, isum[v + 0]);
                  isum[v + 1] = Dot4S8(w_signed, qv.y, isum[v + 1]);
                  isum[v + 2] = Dot4S8(w_signed, qv.z, isum[v + 2]);
                  isum[v + 3] = Dot4S8(w_signed, qv.w, isum[v + 3]);
                }
              });
          break;
      }
#pragma unroll
      for (std::uint32_t v = 0; v < TILE_N; ++v) {
        acc[v] += static_cast<float>(isum[v]) * s_qscale[v];
      }
    }
    __syncthreads();
  }

  if (row < rows) {
    const float row_scale = scale[static_cast<std::size_t>(expert) * rows + row];
    if (out_half != nullptr) {
#pragma unroll
      for (std::uint32_t v = 0; v < TILE_N; ++v) {
        const std::int32_t dst_row = s_out[v];
        if (dst_row >= 0) {
          out_half[static_cast<std::size_t>(dst_row) * rows + row] =
              __float2half(acc[v] * row_scale);
        }
      }
    } else {
#pragma unroll
      for (std::uint32_t v = 0; v < TILE_N; ++v) {
        const std::int32_t dst_row = s_out[v];
        if (dst_row >= 0) {
          out_f32[static_cast<std::size_t>(dst_row) * rows + row] =
              acc[v] * row_scale;
        }
      }
    }
  }
}

using TrellisInt32x4 = __attribute__((__vector_size__(4 * sizeof(int)))) int;
using TrellisInt32x8 = __attribute__((__vector_size__(8 * sizeof(int)))) int;

__device__ __forceinline__ int TrellisPermLaneX16(int v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false,
                                      false);
#else
  return __shfl_xor(v, 16);
#endif
}

__device__ __forceinline__ TrellisInt32x8 TrellisWmmaI8(TrellisInt32x4 a,
                                                        TrellisInt32x4 b,
                                                        TrellisInt32x8 c) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
  return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, true);
#else
  (void)a;
  (void)b;
  return c;
#endif
}

bool DeviceSupportsGfx11Wmma() {
  static const bool supported = [] {
    int dev = 0;
    hipDeviceProp_t prop{};
    if (hipGetDevice(&dev) != hipSuccess ||
        hipGetDeviceProperties(&prop, dev) != hipSuccess) {
      return false;
    }
    return prop.gcnArchName[0] == 'g' && prop.gcnArchName[1] == 'f' &&
           prop.gcnArchName[2] == 'x' && prop.gcnArchName[3] == '1' &&
           prop.gcnArchName[4] == '1';
  }();
  return supported;
}

// RDNA3 / RDNA3.5 INT8 WMMA trellis routed prefill kernel (TILE_N = 16 or 32):
// each wave32 decodes 32 consecutive rows (4 trellis steps = 16 int8 weights
// per lane), swaps half-waves via single-cycle v_permlanex16 (zero weight LDS),
// and executes hardware v_wmma_i32_16x16x16_iu8_w32 against LDS-staged 16B
// activation fragments. Epilogue transposes through aliased LDS for 64B
// coalesced __half stores.
template <std::uint32_t TILE_N>
__global__ void __launch_bounds__(256) TrellisRoutedWmmaKernel(
    const std::uint32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ index,
    const float* __restrict__ scale, const std::int32_t* __restrict__ codebook,
    const std::int8_t* __restrict__ q, const float* __restrict__ q_scales,
    const std::int32_t* __restrict__ routed_tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out, __half* __restrict__ out_half,
    float* __restrict__ out_f32, std::uint32_t rows, std::uint32_t cols,
    const std::uint32_t* __restrict__ d_n_tiles) {
  static_assert(TILE_N == 16u || TILE_N == 32u || TILE_N == 64u,
                "WMMA TILE_N must be 16, 32, or 64");
  const std::uint32_t tile_idx = blockIdx.y;
  if (d_n_tiles != nullptr && tile_idx >= *d_n_tiles) return;

  union SharedBuf {
    alignas(16) TrellisInt32x4 q[36][TILE_N];  // 9 KB (16), 18 KB (32), 36 KB (64)
    alignas(16) __half h_out[8][16][34];       // 8.7 KB epilogue transpose
  };
  __shared__ std::uint32_t s_rot[4096];
  __shared__ std::uint32_t s_sm[16];
  __shared__ SharedBuf s_buf;
  __shared__ float s_scale[8][32];
  __shared__ std::int32_t s_in[TILE_N];
  __shared__ std::int32_t s_out[TILE_N];
  __shared__ float s_qscale[TILE_N];

  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave_id = tid >> 5;
  const std::uint32_t lane_id = tid & 31u;
  const std::uint32_t sub_lane = lane_id & 15u;
  const std::uint32_t half_id = lane_id >> 4;

  const std::uint32_t desc = static_cast<std::uint32_t>(routed_tiles[tile_idx]);
  const std::uint32_t expert = desc & 0xFFFFu;
  const std::uint32_t chunk = desc >> 16;
  const std::int32_t bucket_start = pad_bounds[expert];
  const std::int32_t bucket_end = pad_bounds[expert + 1];
  const std::int32_t base =
      bucket_start + static_cast<std::int32_t>(chunk * TILE_N);
  const std::uint32_t active_n =
      (base < bucket_end)
          ? ((static_cast<std::uint32_t>(bucket_end - base) < TILE_N)
                 ? static_cast<std::uint32_t>(bucket_end - base)
                 : TILE_N)
          : 0u;
  if (active_n == 0u) return;

  LoadPreRotatedCodebook(s_rot, s_sm, codebook, tid, blockDim.x);
  if (tid < TILE_N) {
    const std::int32_t p = base + static_cast<std::int32_t>(tid);
    const bool ok = p < bucket_end;
    s_in[tid] = ok ? rows_in[p] : -1;
    s_out[tid] = ok ? rows_out[p] : -1;
  }
  const std::uint32_t wave_row0 = blockIdx.x * 256u + wave_id * 32u;
  const bool row_valid = (wave_row0 + 32u <= rows);
  if (row_valid) {
    s_scale[wave_id][lane_id] =
        scale[static_cast<std::size_t>(expert) * rows + wave_row0 + lane_id];
  }
  __syncthreads();

  const std::uint32_t first = static_cast<std::uint32_t>(index[2 * expert]);
  const std::uint32_t rate = static_cast<std::uint32_t>(index[2 * expert + 1]);
  const std::uint32_t n_words = ::mbufo::core::quant::trellis::TileWords(rate);
  const std::uint32_t n_tiles =
      cols / ::mbufo::core::quant::trellis::kTileWeights;
  const std::uint32_t cols16 = cols >> 4;
  const auto* q16 = reinterpret_cast<const TrellisInt32x4*>(q);
  const std::uint32_t load_vecs =
      (active_n <= 16u) ? 16u
                        : ((TILE_N >= 32u && active_n <= 32u)
                               ? 32u
                               : ((TILE_N == 64u && active_n <= 48u) ? 48u
                                                                     : TILE_N));
  const bool use_t1 = (TILE_N >= 32u) && (active_n > 16u);
  const bool use_t2 = (TILE_N == 64u) && (active_n > 32u);
  const bool use_t3 = (TILE_N == 64u) && (active_n > 48u);

  float acc_lo0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_hi0[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_lo1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_hi1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_lo2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_hi2[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_lo3[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float acc_hi3[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const TrellisInt32x4 zero4 = {0, 0, 0, 0};

  for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
    for (std::uint32_t idx = tid; idx < load_vecs * 36u; idx += blockDim.x) {
      const std::uint32_t v = idx / 36u;
      const std::uint32_t k16 = idx - v * 36u;
      const std::int32_t src_row = s_in[v];
      s_buf.q[k16][v] =
          (src_row >= 0)
              ? q16[static_cast<std::size_t>(src_row) * cols16 + tile * 36u +
                    k16]
              : zero4;
    }
    if (tid < TILE_N) {
      const std::int32_t src_row = s_in[tid];
      s_qscale[tid] =
          (src_row >= 0)
              ? q_scales[static_cast<std::size_t>(src_row) * n_tiles + tile]
              : 0.0F;
    }
    __syncthreads();

    if (row_valid) {
      const std::uint32_t* tile_words =
          tiles + first + ((wave_row0 / 32u) * n_tiles + tile) * n_words * 32u +
          lane_id;
      TrellisInt32x8 c_lo0 = {0, 0, 0, 0, 0, 0, 0, 0};
      TrellisInt32x8 c_hi0 = {0, 0, 0, 0, 0, 0, 0, 0};
      TrellisInt32x8 c_lo1 = {0, 0, 0, 0, 0, 0, 0, 0};
      TrellisInt32x8 c_hi1 = {0, 0, 0, 0, 0, 0, 0, 0};
      TrellisInt32x8 c_lo2 = {0, 0, 0, 0, 0, 0, 0, 0};
      TrellisInt32x8 c_hi2 = {0, 0, 0, 0, 0, 0, 0, 0};
      TrellisInt32x8 c_lo3 = {0, 0, 0, 0, 0, 0, 0, 0};
      TrellisInt32x8 c_hi3 = {0, 0, 0, 0, 0, 0, 0, 0};
      auto run_step4 = [&](std::uint32_t t, std::uint32_t m0, std::uint32_t m1,
                           std::uint32_t m2, std::uint32_t m3) {
        const std::uint32_t ms[4] = {m0, m1, m2, m3};
        TrellisInt32x4 vm;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const std::uint32_t m = ms[i];
          const std::uint32_t w_rot = s_rot[(m & 1023u) | ((m >> 4) & 3072u)];
          const std::uint32_t xor_m = s_sm[(m >> 10) & 0xFu];
          vm[i] = static_cast<int>(NegateMaskedBytes(w_rot, xor_m));
        }
        TrellisInt32x4 vo;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          vo[i] = TrellisPermLaneX16(vm[i]);
        }
        const TrellisInt32x4 a_lo = (half_id == 0u) ? vm : vo;
        const TrellisInt32x4 a_hi = (half_id == 0u) ? vo : vm;
        const std::uint32_t k16 = t >> 2;
        const TrellisInt32x4 b0 = s_buf.q[k16][sub_lane];
        c_lo0 = TrellisWmmaI8(a_lo, b0, c_lo0);
        c_hi0 = TrellisWmmaI8(a_hi, b0, c_hi0);
        if constexpr (TILE_N >= 32u) {
          if (use_t1) {
            const TrellisInt32x4 b1 = s_buf.q[k16][16u + sub_lane];
            c_lo1 = TrellisWmmaI8(a_lo, b1, c_lo1);
            c_hi1 = TrellisWmmaI8(a_hi, b1, c_hi1);
          }
        }
        if constexpr (TILE_N == 64u) {
          if (use_t2) {
            const TrellisInt32x4 b2 = s_buf.q[k16][32u + sub_lane];
            c_lo2 = TrellisWmmaI8(a_lo, b2, c_lo2);
            c_hi2 = TrellisWmmaI8(a_hi, b2, c_hi2);
          }
          if (use_t3) {
            const TrellisInt32x4 b3 = s_buf.q[k16][48u + sub_lane];
            c_lo3 = TrellisWmmaI8(a_lo, b3, c_lo3);
            c_hi3 = TrellisWmmaI8(a_hi, b3, c_hi3);
          }
        }
      };

      switch (rate) {
        case 4u: TrellisDecodeRateLoop<4u>(tile_words, run_step4); break;
        case 5u: TrellisDecodeRateLoop<5u>(tile_words, run_step4); break;
        case 6u: TrellisDecodeRateLoop<6u>(tile_words, run_step4); break;
        case 7u: TrellisDecodeRateLoop<7u>(tile_words, run_step4); break;
        case 8u: TrellisDecodeRateLoop<8u>(tile_words, run_step4); break;
        default: {
          const std::uint32_t lead = (rate & 1u) ? 16u : 0u;
          std::uint32_t w2 = tile_words[(n_words - 2u) * 32u];
          std::uint32_t w1 = tile_words[(n_words - 1u) * 32u];
          std::uint32_t w0 = tile_words[0];
          std::uint32_t k = 0;
          std::uint32_t end = lead;
          for (std::uint32_t t = 0; t < 144u; t += 4u) {
            end += 4u * rate;
            if (end > 32u * (k + 1u)) {
              ++k;
              w2 = w1;
              w1 = w0;
              w0 = tile_words[k * 32u];
            }
            const std::uint32_t shift = 32u * (k + 1u) - end;
            const std::uint32_t lo = TrellisAlignBit(w1, w0, shift);
            const std::uint32_t hi = TrellisAlignBit(w2, w1, shift);
            const TrellisU16x2 p0 = ScrambleState16Pair(
                static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 3u * rate)),
                static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 2u * rate)));
            const TrellisU16x2 p1 = ScrambleState16Pair(
                static_cast<std::uint16_t>(TrellisAlignBit(hi, lo, 1u * rate)),
                static_cast<std::uint16_t>(lo));
            run_step4(t, p0[0], p0[1], p1[0], p1[1]);
          }
          break;
        }
      }

      const float qs0 = s_qscale[sub_lane];
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc_lo0[l] += static_cast<float>(c_lo0[l]) * qs0;
        acc_hi0[l] += static_cast<float>(c_hi0[l]) * qs0;
      }
      if constexpr (TILE_N >= 32u) {
        if (use_t1) {
          const float qs1 = s_qscale[16u + sub_lane];
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc_lo1[l] += static_cast<float>(c_lo1[l]) * qs1;
            acc_hi1[l] += static_cast<float>(c_hi1[l]) * qs1;
          }
        }
      }
      if constexpr (TILE_N == 64u) {
        if (use_t2) {
          const float qs2 = s_qscale[32u + sub_lane];
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc_lo2[l] += static_cast<float>(c_lo2[l]) * qs2;
            acc_hi2[l] += static_cast<float>(c_hi2[l]) * qs2;
          }
        }
        if (use_t3) {
          const float qs3 = s_qscale[48u + sub_lane];
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc_lo3[l] += static_cast<float>(c_lo3[l]) * qs3;
            acc_hi3[l] += static_cast<float>(c_hi3[l]) * qs3;
          }
        }
      }
    }
    __syncthreads();
  }

  auto emit_chunk = [&](std::uint32_t base_v, const float* alo,
                        const float* ahi) {
    if (out_half != nullptr) {
      if (row_valid) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const std::uint32_t r0 = static_cast<std::uint32_t>(2 * l) + half_id;
          const std::uint32_t r1 = 16u + r0;
          s_buf.h_out[wave_id][sub_lane][r0] =
              __float2half(alo[l] * s_scale[wave_id][r0]);
          s_buf.h_out[wave_id][sub_lane][r1] =
              __float2half(ahi[l] * s_scale[wave_id][r1]);
        }
      }
      __syncthreads();
      if (row_valid) {
        const std::uint32_t rem =
            (active_n > base_v) ? (active_n - base_v) : 0u;
        const std::uint32_t cnt = (rem < 16u) ? rem : 16u;
        for (std::uint32_t t = 0; t < cnt; ++t) {
          const std::int32_t dst_row = s_out[base_v + t];
          if (dst_row >= 0) {
            out_half[static_cast<std::size_t>(dst_row) * rows + wave_row0 +
                     lane_id] = s_buf.h_out[wave_id][t][lane_id];
          }
        }
      }
    } else if (row_valid) {
      const std::int32_t dst_row = s_out[base_v + sub_lane];
      if (dst_row >= 0) {
#pragma unroll
        for (int l = 0; l < 8; ++l) {
          const std::uint32_t r0 = static_cast<std::uint32_t>(2 * l) + half_id;
          const std::uint32_t r1 = 16u + r0;
          out_f32[static_cast<std::size_t>(dst_row) * rows + wave_row0 + r0] =
              alo[l] * s_scale[wave_id][r0];
          out_f32[static_cast<std::size_t>(dst_row) * rows + wave_row0 + r1] =
              ahi[l] * s_scale[wave_id][r1];
        }
      }
    }
  };

  emit_chunk(0u, acc_lo0, acc_hi0);
  if constexpr (TILE_N >= 32u) {
    if (use_t1) {
      __syncthreads();
      emit_chunk(16u, acc_lo1, acc_hi1);
    }
  }
  if constexpr (TILE_N == 64u) {
    if (use_t2) {
      __syncthreads();
      emit_chunk(32u, acc_lo2, acc_hi2);
    }
    if (use_t3) {
      __syncthreads();
      emit_chunk(48u, acc_lo3, acc_hi3);
    }
  }
}

__global__ void __launch_bounds__(256) TrellisExpertMatvecGroupedKernel(
    const std::uint32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ index,
    const float* __restrict__ scale, const std::int32_t* __restrict__ codebook,
    const std::int32_t* __restrict__ expert_id,
    const std::int8_t* __restrict__ q, const float* __restrict__ q_scales,
    float* __restrict__ out, std::uint32_t rows, std::uint32_t cols,
    std::uint32_t tokens) {
  __shared__ std::int32_t s_codebook[1024];
  __shared__ alignas(16) std::uint32_t s_q[144][kGroupVecs];
  __shared__ float s_qscale[kGroupVecs];
  const std::uint32_t tid = threadIdx.x;
  for (std::uint32_t i = tid; i < 1024; i += blockDim.x) {
    s_codebook[i] = codebook[i];
  }
  const std::int32_t expert = *expert_id;
  if (expert < 0) return;
  const std::uint32_t row = blockIdx.x * blockDim.x + tid;
  const std::uint32_t token0 = blockIdx.y * kGroupVecs;
  const std::uint32_t first = static_cast<std::uint32_t>(index[2 * expert]);
  const std::uint32_t rate = static_cast<std::uint32_t>(index[2 * expert + 1]);
  const std::uint32_t n_words = ::mbufo::core::quant::trellis::TileWords(rate);
  const std::uint32_t n_tiles =
      cols / ::mbufo::core::quant::trellis::kTileWeights;
  const std::uint32_t cols32 = cols / 4;
  const std::uint32_t* q32 = reinterpret_cast<const std::uint32_t*>(q);
  float acc[kGroupVecs];
#pragma unroll
  for (std::uint32_t v = 0; v < kGroupVecs; ++v) acc[v] = 0.0F;
  for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
    for (std::uint32_t idx = tid; idx < kGroupVecs * 144u; idx += blockDim.x) {
      const std::uint32_t v = idx / 144u;
      const std::uint32_t step = idx - v * 144u;
      const std::uint32_t token = token0 + v;
      s_q[step][v] =
          (token < tokens)
              ? q32[static_cast<std::size_t>(token) * cols32 + tile * 144u +
                    step]
              : 0u;
    }
    if (tid < kGroupVecs) {
      const std::uint32_t token = token0 + tid;
      s_qscale[tid] =
          (token < tokens)
              ? q_scales[static_cast<std::size_t>(token) * n_tiles + tile]
              : 0.0F;
    }
    __syncthreads();
    if (row < rows) {
      const std::uint32_t* tile_words =
          tiles + first + ((row / 32) * n_tiles + tile) * n_words * 32 +
          (row % 32);
      std::int32_t isum[kGroupVecs];
#pragma unroll
      for (std::uint32_t v = 0; v < kGroupVecs; ++v) isum[v] = 0;
      TrellisDecodeTilePacked(
          tile_words, n_words, rate, s_codebook,
          [&](std::uint32_t step, std::uint32_t w_signed) {
#pragma unroll
            for (std::uint32_t v = 0; v < kGroupVecs; v += 4) {
              const uint4 qv = *reinterpret_cast<const uint4*>(&s_q[step][v]);
              isum[v + 0] = Dot4S8(w_signed, qv.x, isum[v + 0]);
              isum[v + 1] = Dot4S8(w_signed, qv.y, isum[v + 1]);
              isum[v + 2] = Dot4S8(w_signed, qv.z, isum[v + 2]);
              isum[v + 3] = Dot4S8(w_signed, qv.w, isum[v + 3]);
            }
          });
#pragma unroll
      for (std::uint32_t v = 0; v < kGroupVecs; ++v) {
        acc[v] += static_cast<float>(isum[v]) * s_qscale[v];
      }
    }
    __syncthreads();
  }
  if (row < rows) {
    const float row_scale = scale[static_cast<std::size_t>(expert) * rows + row];
#pragma unroll
    for (std::uint32_t v = 0; v < kGroupVecs; ++v) {
      const std::uint32_t token = token0 + v;
      if (token < tokens) {
        out[static_cast<std::size_t>(token) * rows + row] = acc[v] * row_scale;
      }
    }
  }
}

// Shared rotate + per-tile int8 quantize body: wave32 shuffles handle the
// first 5 Hadamard stages (len=1..16) in registers with zero barriers, then
// LDS handles len >= 32, Q-mix reads cached rot_q from LDS, and tile stores
// pack 4 int8s per uint32 store.
template <typename LoadVal>
__device__ __forceinline__ void TrellisRotateQuantizeImpl(
    LoadVal&& load_val, const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q, std::int8_t* __restrict__ q_out,
    float* __restrict__ scales_out, std::uint32_t n_q, std::uint32_t n_h,
    std::uint32_t cols) {
  __shared__ float s[kMaxCols];
  __shared__ float t[kMaxCols];
  __shared__ float s_rot_q[256];
  __shared__ float red[8];
  const std::uint32_t vec = blockIdx.x;
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t wave = tid >> 5;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t nq2 = n_q * n_q;
  if (nq2 <= 256u && tid < nq2) s_rot_q[tid] = rot_q[tid];

  if (n_h >= 32u && (cols & 31u) == 0u) {
    const std::uint32_t n_chunks = cols >> 5;
    for (std::uint32_t ch = wave; ch < n_chunks; ch += 8u) {
      const std::uint32_t i = (ch << 5) + lane;
      float v = load_val(vec, i) * rot_sign[i];
#pragma unroll
      for (std::uint32_t d = 1u; d < 32u; d <<= 1) {
        const float partner = __shfl_xor(v, static_cast<int>(d), 32);
        v = (lane & d) ? (partner - v) : (v + partner);
      }
      s[i] = v;
    }
    __syncthreads();
    for (std::uint32_t len = 32u; len < n_h; len *= 2u) {
      for (std::uint32_t i = tid; i < cols / 2u; i += blockDim.x) {
        const std::uint32_t block = (i / len) * (2u * len) + (i % len);
        const float a = s[block];
        const float b = s[block + len];
        s[block] = a + b;
        s[block + len] = a - b;
      }
      __syncthreads();
    }
  } else {
    for (std::uint32_t i = tid; i < cols; i += blockDim.x) {
      s[i] = load_val(vec, i) * rot_sign[i];
    }
    __syncthreads();
    for (std::uint32_t len = 1u; len < n_h; len *= 2u) {
      for (std::uint32_t i = tid; i < cols / 2u; i += blockDim.x) {
        const std::uint32_t block = (i / len) * (2u * len) + (i % len);
        const float a = s[block];
        const float b = s[block + len];
        s[block] = a + b;
        s[block + len] = a - b;
      }
      __syncthreads();
    }
  }

  const float norm = rsqrtf(static_cast<float>(n_h));
  const float* rq = (nq2 <= 256u) ? s_rot_q : rot_q;
  for (std::uint32_t idx = tid; idx < cols; idx += blockDim.x) {
    const std::uint32_t qi = idx / n_h;
    const std::uint32_t j = idx - qi * n_h;
    float acc = 0.0F;
    const float* rq_row = rq + qi * n_q;
    for (std::uint32_t k = 0; k < n_q; ++k) {
      acc = fmaf(rq_row[k], s[k * n_h + j], acc);
    }
    t[idx] = acc * norm;
  }
  __syncthreads();

  const std::uint32_t n_tiles = cols / 576u;
  std::uint32_t* qrow32 = reinterpret_cast<std::uint32_t*>(
      q_out + static_cast<std::size_t>(vec) * cols);
  float* srow = scales_out + static_cast<std::size_t>(vec) * n_tiles;
  for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
    const std::uint32_t tbase = tile * 576u;
    float amax = 0.0F;
    for (std::uint32_t i = tid; i < 576u; i += blockDim.x) {
      amax = fmaxf(amax, fabsf(t[tbase + i]));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
      amax = fmaxf(amax, __shfl_xor(amax, off, 32));
    }
    if (lane == 0u) red[wave] = amax;
    __syncthreads();
    float tile_max = 0.0F;
    if (tid < 8u) tile_max = red[tid];
    if (wave == 0u) {
#pragma unroll
      for (int off = 4; off > 0; off >>= 1) {
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, off, 32));
      }
      if (tid == 0u) {
        red[0] = tile_max;
        srow[tile] = tile_max * (1.0F / 127.0F);
      }
    }
    __syncthreads();
    const float tmax = red[0];
    const float inv = (tmax > 0.0F) ? (127.0F / tmax) : 0.0F;
    if (tid < 144u) {
      const std::uint32_t base = tbase + tid * 4u;
      std::uint32_t packed = 0u;
#pragma unroll
      for (std::uint32_t j = 0; j < 4u; ++j) {
        std::int32_t v = __float2int_rn(t[base + j] * inv);
        v = v < -127 ? -127 : (v > 127 ? 127 : v);
        packed |= static_cast<std::uint32_t>(static_cast<std::uint8_t>(v))
                  << (8u * j);
      }
      qrow32[tile * 144u + tid] = packed;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(256) TrellisRotateQuantizeKernel(
    const float* __restrict__ x, const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q, std::int8_t* __restrict__ q_out,
    float* __restrict__ scales_out, std::uint32_t n_q, std::uint32_t n_h,
    std::uint32_t cols) {
  TrellisRotateQuantizeImpl(
      [x, cols](std::uint32_t vec, std::uint32_t i) {
        return x[static_cast<std::size_t>(vec) * cols + i];
      },
      rot_sign, rot_q, q_out, scales_out, n_q, n_h, cols);
}

__global__ void __launch_bounds__(256) TrellisRotateQuantizeF16Kernel(
    const __half* __restrict__ x, const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q, std::int8_t* __restrict__ q_out,
    float* __restrict__ scales_out, std::uint32_t n_q, std::uint32_t n_h,
    std::uint32_t cols) {
  TrellisRotateQuantizeImpl(
      [x, cols](std::uint32_t vec, std::uint32_t i) {
        return __half2float(x[static_cast<std::size_t>(vec) * cols + i]);
      },
      rot_sign, rot_q, q_out, scales_out, n_q, n_h, cols);
}

__global__ void __launch_bounds__(256) TrellisSituRotateQuantizeKernel(
    const float* __restrict__ gateup, const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q, std::int8_t* __restrict__ q_out,
    float* __restrict__ scales_out, std::uint32_t n_q, std::uint32_t n_h,
    std::uint32_t ff) {
  TrellisRotateQuantizeImpl(
      [gateup, ff](std::uint32_t vec, std::uint32_t i) {
        const float* row = gateup + static_cast<std::size_t>(vec) * (2ULL * ff);
        return SituActivate(row[i], row[ff + i]);
      },
      rot_sign, rot_q, q_out, scales_out, n_q, n_h, ff);
}

__global__ void __launch_bounds__(256) TrellisSituRotateQuantizeHalfKernel(
    const __half* __restrict__ gateup, const float* __restrict__ rot_sign,
    const float* __restrict__ rot_q, std::int8_t* __restrict__ q_out,
    float* __restrict__ scales_out, std::uint32_t n_q, std::uint32_t n_h,
    std::uint32_t ff) {
  TrellisRotateQuantizeImpl(
      [gateup, ff](std::uint32_t vec, std::uint32_t i) {
        const __half* row = gateup + static_cast<std::size_t>(vec) * (2ULL * ff);
        return SituActivate(__half2float(row[i]), __half2float(row[ff + i]));
      },
      rot_sign, rot_q, q_out, scales_out, n_q, n_h, ff);
}

bool TrellisViewOk(const TrellisExpertView& v) {
  return !v.empty() && v.rows > 0 && (v.rows % 32) == 0;
}

}  // namespace

bool LaunchTrellisRotateQuantize(const float* x, const float* rot_sign,
                                 const float* rot_q, std::uint32_t n_q,
                                 std::uint32_t n_h, std::int8_t* q_out,
                                 float* scales_out, std::uint32_t n_vecs,
                                 std::uint32_t cols, hipStream_t stream) {
  if (x == nullptr || rot_sign == nullptr || rot_q == nullptr ||
      q_out == nullptr || scales_out == nullptr || n_vecs == 0 ||
      n_q == 0 || n_h == 0 || cols == 0 || cols > kMaxCols ||
      cols != n_q * n_h || (cols % 576) != 0) {
    return false;
  }
  hipLaunchKernelGGL(TrellisRotateQuantizeKernel, dim3(n_vecs), dim3(256), 0,
                     stream, x, rot_sign, rot_q, q_out, scales_out, n_q, n_h,
                     cols);
  return true;
}

bool LaunchTrellisRotateQuantizeF16(const __half* x, const float* rot_sign,
                                    const float* rot_q, std::uint32_t n_q,
                                    std::uint32_t n_h, std::int8_t* q_out,
                                    float* scales_out, std::uint32_t n_vecs,
                                    std::uint32_t cols, hipStream_t stream) {
  if (x == nullptr || rot_sign == nullptr || rot_q == nullptr ||
      q_out == nullptr || scales_out == nullptr || n_vecs == 0 ||
      n_q == 0 || n_h == 0 || cols == 0 || cols > kMaxCols ||
      cols != n_q * n_h || (cols % 576) != 0) {
    return false;
  }
  hipLaunchKernelGGL(TrellisRotateQuantizeF16Kernel, dim3(n_vecs), dim3(256), 0,
                     stream, x, rot_sign, rot_q, q_out, scales_out, n_q, n_h,
                     cols);
  return true;
}

bool LaunchTrellisSituRotateQuantize(const float* gateup,
                                     const float* rot_sign,
                                     const float* rot_q, std::uint32_t n_q,
                                     std::uint32_t n_h, std::int8_t* q_out,
                                     float* scales_out, std::uint32_t n_vecs,
                                     std::uint32_t ff, hipStream_t stream) {
  if (gateup == nullptr || rot_sign == nullptr || rot_q == nullptr ||
      q_out == nullptr || scales_out == nullptr || n_vecs == 0 ||
      n_q == 0 || n_h == 0 || ff == 0 || ff > kMaxCols ||
      ff != n_q * n_h || (ff % 576) != 0) {
    return false;
  }
  hipLaunchKernelGGL(TrellisSituRotateQuantizeKernel, dim3(n_vecs),
                     dim3(256), 0, stream, gateup, rot_sign, rot_q, q_out,
                     scales_out, n_q, n_h, ff);
  return true;
}

bool LaunchTrellisSituRotateQuantizeHalf(const __half* gateup,
                                         const float* rot_sign,
                                         const float* rot_q, std::uint32_t n_q,
                                         std::uint32_t n_h, std::int8_t* q_out,
                                         float* scales_out,
                                         std::uint32_t n_vecs,
                                         std::uint32_t ff, hipStream_t stream) {
  if (gateup == nullptr || rot_sign == nullptr || rot_q == nullptr ||
      q_out == nullptr || scales_out == nullptr || n_vecs == 0 ||
      n_q == 0 || n_h == 0 || ff == 0 || ff > kMaxCols ||
      ff != n_q * n_h || (ff % 576) != 0) {
    return false;
  }
  hipLaunchKernelGGL(TrellisSituRotateQuantizeHalfKernel, dim3(n_vecs),
                     dim3(256), 0, stream, gateup, rot_sign, rot_q, q_out,
                     scales_out, n_q, n_h, ff);
  return true;
}

bool LaunchTrellisMoeMatvecSlots(const TrellisExpertView& view,
                                 const std::int8_t* q,
                                 const float* q_scales,
                                 const std::int32_t* ids, float* out,
                                 std::uint32_t slots, std::uint32_t top_k,
                                 bool q_per_slot, hipStream_t stream) {
  if (!TrellisViewOk(view) || q == nullptr || q_scales == nullptr ||
      ids == nullptr || out == nullptr || slots == 0 || top_k == 0) {
    return false;
  }
  const dim3 grid((view.rows + 255) / 256, slots);
  hipLaunchKernelGGL(TrellisMatvecSlotsKernel, grid, dim3(256), 0, stream,
                     view.tiles, view.index, view.scale, view.codebook, q,
                     q_scales, ids, out, view.rows, view.cols, top_k,
                     q_per_slot);
  return true;
}

bool LaunchTrellisMoeGateUpSituSlots(const TrellisExpertView& view,
                                     const std::int8_t* q,
                                     const float* q_scales,
                                     const std::int32_t* ids, float* act_out,
                                     std::uint32_t slots, std::uint32_t top_k,
                                     hipStream_t stream) {
  if (!TrellisViewOk(view) || (view.rows % 64) != 0 || q == nullptr ||
      q_scales == nullptr || ids == nullptr || act_out == nullptr ||
      slots == 0 || top_k == 0) {
    return false;
  }
  const std::uint32_t ff = view.rows / 2;
  const dim3 grid((ff + 255) / 256, slots);
  hipLaunchKernelGGL(TrellisMatvecSlotsGateUpSituKernel, grid, dim3(256), 0,
                     stream, view.tiles, view.index, view.scale, view.codebook,
                     q, q_scales, ids, act_out, ff, view.cols, top_k);
  return true;
}

bool LaunchTrellisRoutedMatmul(const TrellisExpertView& view,
                               const std::int8_t* q, const float* q_scales,
                               const std::int32_t* routed_tiles,
                               std::uint32_t max_tiles, std::uint32_t tile_rows,
                               const std::int32_t* pad_bounds,
                               const std::int32_t* rows_in,
                               const std::int32_t* rows_out, __half* out_half,
                               float* out_f32, hipStream_t stream,
                               const std::uint32_t* d_n_tiles) {
  if (!TrellisViewOk(view) || q == nullptr || q_scales == nullptr ||
      routed_tiles == nullptr || pad_bounds == nullptr || rows_in == nullptr ||
      rows_out == nullptr || max_tiles == 0 ||
      (out_half == nullptr) == (out_f32 == nullptr)) {
    return false;
  }
  const dim3 grid((view.rows + 255) / 256, max_tiles);
  if (tile_rows == 4u) {
    hipLaunchKernelGGL((TrellisRoutedMatmulKernel<4u>), grid, dim3(256), 0,
                       stream, view.tiles, view.index, view.scale,
                       view.codebook, q, q_scales, routed_tiles, pad_bounds,
                       rows_in, rows_out, out_half, out_f32, view.rows,
                       view.cols, d_n_tiles);
    return true;
  }
  if (tile_rows == 8u) {
    hipLaunchKernelGGL((TrellisRoutedMatmulKernel<8u>), grid, dim3(256), 0,
                       stream, view.tiles, view.index, view.scale,
                       view.codebook, q, q_scales, routed_tiles, pad_bounds,
                       rows_in, rows_out, out_half, out_f32, view.rows,
                       view.cols, d_n_tiles);
    return true;
  }
  if (tile_rows == 16u) {
    if ((view.rows % 32u) == 0u && DeviceSupportsGfx11Wmma()) {
      hipLaunchKernelGGL((TrellisRoutedWmmaKernel<16u>), grid, dim3(256), 0,
                         stream, view.tiles, view.index, view.scale,
                         view.codebook, q, q_scales, routed_tiles, pad_bounds,
                         rows_in, rows_out, out_half, out_f32, view.rows,
                         view.cols, d_n_tiles);
      return true;
    }
    hipLaunchKernelGGL((TrellisRoutedMatmulKernel<16u>), grid, dim3(256), 0,
                       stream, view.tiles, view.index, view.scale,
                       view.codebook, q, q_scales, routed_tiles, pad_bounds,
                       rows_in, rows_out, out_half, out_f32, view.rows,
                       view.cols, d_n_tiles);
    return true;
  }
  if (tile_rows == 32u) {
    if ((view.rows % 32u) == 0u && DeviceSupportsGfx11Wmma()) {
      hipLaunchKernelGGL((TrellisRoutedWmmaKernel<32u>), grid, dim3(256), 0,
                         stream, view.tiles, view.index, view.scale,
                         view.codebook, q, q_scales, routed_tiles, pad_bounds,
                         rows_in, rows_out, out_half, out_f32, view.rows,
                         view.cols, d_n_tiles);
      return true;
    }
    return false;
  }
  if (tile_rows == 64u) {
    if ((view.rows % 32u) == 0u && DeviceSupportsGfx11Wmma()) {
      hipLaunchKernelGGL((TrellisRoutedWmmaKernel<64u>), grid, dim3(256), 0,
                         stream, view.tiles, view.index, view.scale,
                         view.codebook, q, q_scales, routed_tiles, pad_bounds,
                         rows_in, rows_out, out_half, out_f32, view.rows,
                         view.cols, d_n_tiles);
      return true;
    }
    return false;
  }
  return false;
}

__global__ void __launch_bounds__(256) TrellisMatvecSlotsSplitKernel(
    const std::uint32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ index,
    const std::int32_t* __restrict__ codebook,
    const std::int8_t* __restrict__ q, const std::int32_t* __restrict__ ids,
    float* __restrict__ partials, std::uint32_t rows, std::uint32_t cols,
    std::uint32_t top_k, bool q_per_slot, std::uint32_t n_tiles) {
  __shared__ std::int32_t s_codebook[1024];
  __shared__ alignas(16) std::uint32_t s_q[144];
  const std::uint32_t tid = threadIdx.x;
  for (std::uint32_t i = tid; i < 1024; i += blockDim.x) {
    s_codebook[i] = codebook[i];
  }
  const std::uint32_t row = blockIdx.x * blockDim.x + tid;
  const std::uint32_t slot = blockIdx.y / n_tiles;
  const std::uint32_t tile = blockIdx.y % n_tiles;
  const std::int32_t expert = ids[slot];
  if (expert < 0) {
    if (row < rows) {
      partials[(static_cast<std::size_t>(slot) * n_tiles + tile) * rows + row] =
          0.0F;
    }
    return;
  }
  const std::uint32_t vec = q_per_slot ? slot : slot / top_k;
  const std::uint32_t* qrow32 = reinterpret_cast<const std::uint32_t*>(
      q + static_cast<std::size_t>(vec) * cols);
  if (tid < 144) s_q[tid] = qrow32[tile * 144 + tid];
  __syncthreads();
  if (row >= rows) return;
  const std::uint32_t first = static_cast<std::uint32_t>(index[2 * expert]);
  const std::uint32_t rate = static_cast<std::uint32_t>(index[2 * expert + 1]);
  const std::uint32_t n_words = ::mbufo::core::quant::trellis::TileWords(rate);
  const std::uint32_t* tile_words =
      tiles + first + ((row / 32) * n_tiles + tile) * n_words * 32 + (row % 32);
  const std::int32_t isum =
      TrellisDotTileSingle(tile_words, n_words, rate, s_codebook, s_q);
  partials[(static_cast<std::size_t>(slot) * n_tiles + tile) * rows + row] =
      static_cast<float>(isum);
}

__global__ void TrellisSlotsEpilogueKernel(
    const float* __restrict__ partials, const float* __restrict__ q_scales,
    const float* __restrict__ scale, const std::int32_t* __restrict__ ids,
    float* __restrict__ out, std::uint32_t rows, std::uint32_t slots,
    std::uint32_t top_k, bool q_per_slot, std::uint32_t n_tiles) {
  (void)slots;
  const std::uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t slot = blockIdx.y;
  if (row >= rows) return;
  const std::int32_t expert = ids[slot];
  float* dst = out + static_cast<std::size_t>(slot) * rows + row;
  if (expert < 0) {
    *dst = 0.0F;
    return;
  }
  const std::uint32_t vec = q_per_slot ? slot : slot / top_k;
  const float* qscale = q_scales + static_cast<std::size_t>(vec) * n_tiles;
  float sum = 0.0F;
  for (std::uint32_t tile = 0; tile < n_tiles; ++tile) {
    sum += partials[(static_cast<std::size_t>(slot) * n_tiles + tile) * rows +
                    row] *
           qscale[tile];
  }
  *dst = sum * scale[static_cast<std::size_t>(expert) * rows + row];
}

bool LaunchTrellisMoeMatvecSlotsSplit(const TrellisExpertView& view,
                                      const std::int8_t* q,
                                      const float* q_scales,
                                      const std::int32_t* ids, float* partials,
                                      float* out, std::uint32_t slots,
                                      std::uint32_t top_k, bool q_per_slot,
                                      hipStream_t stream) {
  if (!TrellisViewOk(view) || q == nullptr || q_scales == nullptr ||
      ids == nullptr || partials == nullptr || out == nullptr ||
      slots == 0 || top_k == 0) {
    return false;
  }
  const std::uint32_t n_tiles = view.tiles_per_row();
  const dim3 grid_split((view.rows + 255) / 256, slots * n_tiles);
  hipLaunchKernelGGL(TrellisMatvecSlotsSplitKernel, grid_split, dim3(256), 0,
                     stream, view.tiles, view.index, view.codebook, q, ids,
                     partials, view.rows, view.cols, top_k, q_per_slot,
                     n_tiles);
  const dim3 grid_epi((view.rows + 255) / 256, slots);
  hipLaunchKernelGGL(TrellisSlotsEpilogueKernel, grid_epi, dim3(256), 0,
                     stream, partials, q_scales, view.scale, ids, out,
                     view.rows, slots, top_k, q_per_slot, n_tiles);
  return true;
}

bool LaunchTrellisExpertMatvecGrouped(const TrellisExpertView& view,
                                      const std::int32_t* expert_id,
                                      const std::int8_t* q,
                                      const float* q_scales, float* out,
                                      std::uint32_t tokens,
                                      hipStream_t stream) {
  if (!TrellisViewOk(view) || expert_id == nullptr || q == nullptr ||
      q_scales == nullptr || out == nullptr || tokens == 0) {
    return false;
  }
  const dim3 grid((view.rows + 255) / 256,
                  (tokens + kGroupVecs - 1) / kGroupVecs);
  hipLaunchKernelGGL(TrellisExpertMatvecGroupedKernel, grid, dim3(256), 0,
                     stream, view.tiles, view.index, view.scale,
                     view.codebook, expert_id, q, q_scales, out, view.rows,
                     view.cols, tokens);
  return true;
}

}  // namespace mbufo::core::compute::gemm

#endif  // ENGINE_ENABLE_HIP
