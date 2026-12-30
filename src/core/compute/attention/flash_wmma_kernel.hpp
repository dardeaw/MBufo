#ifndef MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_KERNEL_HPP_
#define MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_KERNEL_HPP_

// Device-only body of the shared WMMA flash-attention prefill. Include from HIP
// translation units.
//
// WMMA flash-attention prefill for head_dim 64 or 128, causal with an optional
// sliding window and optional attention sinks. The KV reader and the
// relative-position bias are template parameters: flash_wmma_gqa.hip.cpp
// instantiates dense F16 planes, flash_wmma_bias.hip.cpp ring-buffered F16 or
// blocked KV with the bias.
//
// v2 data flow ("S transposed", the register-resident FlashAttention-2 form for
// the RDNA WMMA layout):
//   S^T[key][query] = K Q^T   (A operand = K tile fragments, B operand = Q
//   fragments)
// puts each lane in charge of ONE query column (two lanes per query, holding
// complementary keys), so
//   * the online-softmax state (max m, denominator l) is one scalar per lane
//   and the row max needs a single
//     cross-half exchange instead of four shuffles per row;
//   * the probabilities are already in registers in (nearly) the layout the PV
//   product wants as its B operand: one
//     16-lane-half swap turns "keys of my parity" into all 16 keys of a block,
//     so P never goes through LDS (the old version round-tripped P through LDS
//     with two extra barriers per tile);
//   O^T[dim][query] = V^T P^T   (A operand = V^T tile fragments, B operand =
//   the P registers).
// Key order inside a 16-key WMMA block is a free permutation as long as both
// operands use it: B holds the block's even keys first, then the odd keys, and
// V^T is stored in LDS with the same column permutation. Block = kWaves waves =
// kWaves query heads of one KV group sharing the K/V tile; 16 queries per wave.
// Math contract: QK scale folded into the F16 Q fragments; F32 accumulate in
// both WMMA passes; online softmax identical to a full-row pass up to summation
// order; P rounded to F16 for the PV product.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace mbufo::core::compute::flash_wmma_gqa {
namespace {

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;
using v8u = __attribute__((__vector_size__(8 * sizeof(unsigned)))) unsigned;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

// A fragment is 16 contiguous halves = 32 bytes (two 16-byte loads); every
// fragment base here is 16-byte aligned.
__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

__device__ __forceinline__ unsigned PackHalves(float a, float b) {
  return __builtin_bit_cast(unsigned, __floats2half2_rn(a, b));
}

constexpr std::uint32_t kRows = 16;  // queries per wave (one WMMA column block)
constexpr std::uint32_t kKeys = 64;  // keys per K/V tile
constexpr std::uint32_t kKeyBlocks = kKeys / 16;  // 4 key blocks per tile
constexpr std::uint32_t kVtStride = kKeys + 8;  // V^T tile row stride (halves)
constexpr std::uint32_t QB = 2;  // 16-query blocks per block (small-batch
                                 // default; launchers widen it to 4)

/// Dense F16 planes holding every key from position 0.
struct F16DenseKv {
  using Raw = uint4;
  __device__ __forceinline__ uint4 RawK(std::uint32_t slot, std::uint32_t h,
                                        std::uint32_t c8) const {
    return K(slot, h, c8);
  }
  __device__ __forceinline__ uint4 RawV(std::uint32_t slot, std::uint32_t h,
                                        std::uint32_t c8) const {
    return V(slot, h, c8);
  }
  static __device__ __forceinline__ uint4 UnpackK(uint4 raw) { return raw; }
  static __device__ __forceinline__ uint4 UnpackV(uint4 raw) { return raw; }
  const __half* k;
  const __half* v;
  std::size_t row;   ///< halves per key row
  std::size_t head;  ///< halves per KV head
  __device__ __forceinline__ std::uint32_t Base(std::uint32_t key) const {
    return key;
  }
  __device__ __forceinline__ uint4 K(std::uint32_t slot, std::uint32_t h,
                                     std::uint32_t c8) const {
    return *reinterpret_cast<const uint4*>(
        k + static_cast<std::size_t>(slot) * row + h * head + c8);
  }
  __device__ __forceinline__ uint4 V(std::uint32_t slot, std::uint32_t h,
                                     std::uint32_t c8) const {
    return *reinterpret_cast<const uint4*>(
        v + static_cast<std::size_t>(slot) * row + h * head + c8);
  }
};

/// Learned relative-position bias: score += <rel[t][h][:], bank[qpos - key][:]>
/// while qpos - key < extent.
struct RelBias {
  static constexpr std::uint32_t kRank = 16;
  const float* rel;
  const float* bank;
  std::uint32_t extent;
};

/// `Kv` reads eight halves of one key row; `kBias` adds RelBias and makes
/// `sinks` per query ([n_tokens][heads]).
template<std::uint32_t kHeadDim, std::uint32_t kHeadWaves,
         std::uint32_t kQBlocks, typename Kv, bool kBias>
__global__ __launch_bounds__(32 * kHeadWaves * kQBlocks) void FlashWmmaKernel(
    const float* __restrict__ q, Kv kv_rows, const float* __restrict__ sinks,
    float* __restrict__ out, std::uint32_t start_pos, std::uint32_t n_tokens,
    std::uint32_t heads, std::uint32_t kv_heads, std::uint32_t window,
    float scale, RelBias bias) {
  constexpr std::uint32_t kWaves =
      kHeadWaves * kQBlocks;  // waves: kHeadWaves heads x kQBlocks query blocks
  constexpr std::uint32_t kThreads = 32 * kWaves;
  constexpr std::uint32_t kKSteps = kHeadDim / 16;    // WMMA k-steps for QK^T
  constexpr std::uint32_t kDimTiles = kHeadDim / 16;  // output dim tiles for PV
  constexpr std::uint32_t kKStride =
      kHeadDim + 8;  // K tile row stride (halves): 16B-aligned fragment reads
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t head = blockIdx.y * kHeadWaves + (wave % kHeadWaves);
  const std::uint32_t qblk = wave / kHeadWaves;
  const std::uint32_t qpg = heads / kv_heads;
  const std::uint32_t kv_head = (blockIdx.y * kHeadWaves) /
                                qpg;  // all kHeadWaves heads share one KV head
  const std::uint32_t block_q0 =
      blockIdx.x * kQBlocks * kRows;  // first query of the block
  const std::uint32_t query_start =
      block_q0 + qblk * kRows;  // first query of this wave

  __shared__ __half k_lds[kKeys][kKStride];
  __shared__ __half vt_lds[kHeadDim][kVtStride];

  // This lane's query column.
  const std::uint32_t qrel = query_start + sub;
  const bool row_live = qrel < n_tokens;
  const std::uint32_t qpos = start_pos + qrel;

  // Q fragments (B operand of S^T = K Q^T): lane owns query `sub`; F32 -> F16
  // with the score scale folded in.
  v16h q_frag[kKSteps];
  {
    const float* qrow =
        q + (static_cast<std::size_t>(row_live ? qrel : 0) * heads + head) *
                kHeadDim;
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
#pragma unroll
      for (std::uint32_t e = 0; e < 16; ++e) {
        q_frag[ks][e] =
            static_cast<_Float16>(row_live ? qrow[ks * 16u + e] * scale : 0.0F);
      }
    }
  }

  // This query's bias coefficients, the B operand of the bias product. Both
  // operands carry their F16 rounding remainder in a second fragment, which
  // keeps the bias at F32 accuracy.
  v16h rel_frag = {};
  v16h rel_rest = {};
  if constexpr (kBias) {
    const float* rel =
        bias.rel +
        (static_cast<std::size_t>(row_live ? qrel : 0) * heads + head) *
            RelBias::kRank;
#pragma unroll
    for (std::uint32_t e = 0; e < RelBias::kRank; ++e) {
      const float w = row_live ? rel[e] : 0.0F;
      rel_frag[e] = static_cast<_Float16>(w);
      rel_rest[e] = static_cast<_Float16>(w - static_cast<float>(rel_frag[e]));
    }
  }

  v8f o_acc[kDimTiles] = {};  // O^T[dim = 2i + half within tile][query = sub]
  // The sink is one extra softmax term (value zero): max starts at its raw
  // logit, the denominator at 1 (held by one lane of the pair; the two partial
  // sums are added in the epilogue).
  float m_run = -INFINITY;
  if (sinks != nullptr) {
    if constexpr (kBias)
      m_run = row_live ? sinks[static_cast<std::size_t>(qrel) * heads + head]
                       : 0.0F;
    else
      m_run = sinks[head];
  }
  float l_run = (sinks != nullptr && half_id == 0) ? 1.0F : 0.0F;

  // Key range this block can see: keys <= its last query (causal), and with a
  // window only from the first key its first query still reaches.
  const std::uint32_t n_keys_all = start_pos + n_tokens;
  std::uint32_t key_hi = start_pos + block_q0 + kQBlocks * kRows;
  if (key_hi > n_keys_all)
    key_hi = n_keys_all;
  const std::uint32_t first_q_pos = start_pos + block_q0;
  const std::uint32_t key_lo =
      (window != 0 && first_q_pos + 1 > window) ? first_q_pos + 1 - window : 0;
  const std::uint32_t kb_begin = key_lo / kKeys;
  const std::uint32_t kb_end = (key_hi + kKeys - 1u) / kKeys;

  // Wide blocks fetch each tile while the previous one is computed. A thread
  // carries either K or V rows, still encoded.
  constexpr bool kFetchAhead = kBias && kThreads >= 384u;
  constexpr std::uint32_t kVThreads = 256u;
  constexpr std::uint32_t kKThreads = kFetchAhead ? kThreads - kVThreads : 1u;
  constexpr std::uint32_t kKPieces =
      kFetchAhead ? (kKeys * (kHeadDim / 8) + kKThreads - 1u) / kKThreads : 1u;
  constexpr std::uint32_t kHeld = kKPieces > 4u ? kKPieces : 4u;
  typename Kv::Raw held[kHeld] = {};
  auto fetch = [&](std::uint32_t kb) __attribute__((always_inline)) {
    const std::uint32_t key_start = kb * kKeys;
    const std::uint32_t slot = kv_rows.Base(key_start);
    if (tid >= kVThreads) {
#pragma unroll
      for (std::uint32_t p = 0; p < kKPieces; ++p) {
        const std::uint32_t i = tid - kVThreads + p * kKThreads;
        const std::uint32_t r = i / (kHeadDim / 8);
        held[p] = {};
        if (r < kKeys && key_start + r < key_hi)
          held[p] = kv_rows.RawK(slot + r, kv_head, (i % (kHeadDim / 8)) * 8u);
      }
    } else {
      const std::uint32_t kg = tid % (kKeys / 4);
      const std::uint32_t c8 = (tid / (kKeys / 4)) * 8u;
#pragma unroll
      for (std::uint32_t j = 0; j < 4; ++j) {
        held[j] = {};
        if (key_start + kg * 4u + j < key_hi)
          held[j] = kv_rows.RawV(slot + kg * 4u + j, kv_head, c8);
      }
    }
  };

  // One K/V tile. `near` tiles hold keys within the bias extent of some query
  // of the block; it is a compile-time flag so that the loop over the older
  // tiles carries none of the bias code or its register pressure.
  auto tile = [&](std::uint32_t kb, auto near) __attribute__((always_inline)) {
    const std::uint32_t key_start = kb * kKeys;
    const std::uint32_t slot = kv_rows.Base(
        key_start);   // a ring holds a multiple of kKeys rows: tiles never wrap
    __syncthreads();  // previous tile's K/V^T reads are done
    // Cooperative tile load. K: 16 B per thread per step, row-major. V: each
    // thread owns 8 consecutive keys of one 8-dim chunk, transposes the 8x8
    // half block in registers and writes vt_lds[dim][pos(key)] with 8-byte
    // stores (pos = (r & 1) * 8 + ((r & 15) >> 1) inside each 16-key group:
    // even keys first, then odd keys).
    if constexpr (kFetchAhead) {
      // Wide blocks split the work: 256 threads hold V as 4x8 pieces, the
      // others hold K, so that no wave waits long at the barrier.
      if (tid >= kVThreads) {
#pragma unroll
        for (std::uint32_t p = 0; p < kKPieces; ++p) {
          const std::uint32_t i = tid - kVThreads + p * kKThreads;
          if (i < kKeys * (kHeadDim / 8))
            *reinterpret_cast<uint4*>(
                &k_lds[i / (kHeadDim / 8)][(i % (kHeadDim / 8)) * 8u]) =
                Kv::UnpackK(held[p]);
        }
      } else {
        {
          const std::uint32_t kg = tid % (kKeys / 4);
          const std::uint32_t c8 = (tid / (kKeys / 4)) * 8u;
          unsigned w[4][4];
#pragma unroll
          for (std::uint32_t j = 0; j < 4; ++j) {
            const uint4 vv = Kv::UnpackV(held[j]);
            w[j][0] = vv.x;
            w[j][1] = vv.y;
            w[j][2] = vv.z;
            w[j][3] = vv.w;
          }
          const std::uint32_t col = (kg >> 2) * 16u + (kg & 3u) * 2u;
#pragma unroll
          for (std::uint32_t e = 0; e < 8; ++e) {
            const std::uint32_t sh = (e & 1u) * 16u;
            const std::uint32_t wi = e >> 1;
            auto H = [&](std::uint32_t j) {
              return (w[j][wi] >> sh) & 0xffffu;
            };
            *reinterpret_cast<unsigned*>(&vt_lds[c8 + e][col]) =
                H(0) | (H(2) << 16);
            *reinterpret_cast<unsigned*>(&vt_lds[c8 + e][col + 8u]) =
                H(1) | (H(3) << 16);
          }
        }
      }
      fetch(kb + 1u);
    } else {
      for (std::uint32_t i = tid; i < kKeys * (kHeadDim / 8); i += kThreads) {
        const std::uint32_t r = i / (kHeadDim / 8);
        const std::uint32_t c8 = (i % (kHeadDim / 8)) * 8u;
        const std::uint32_t kr = key_start + r;
        uint4 kv = make_uint4(0, 0, 0, 0);
        if (kr < key_hi)
          kv = kv_rows.K(slot + r, kv_head, c8);
        *reinterpret_cast<uint4*>(&k_lds[r][c8]) = kv;
      }
      for (std::uint32_t u = tid; u < (kKeys / 8) * (kHeadDim / 8);
           u += kThreads) {
        const std::uint32_t kg =
            u % (kKeys /
                 8);  // key group of 8 (fastest: lanes read 8 rows x 4 chunks)
        const std::uint32_t c8 = (u / (kKeys / 8)) * 8u;
        unsigned w[8][4];
#pragma unroll
        for (std::uint32_t j = 0; j < 8; ++j) {
          const std::uint32_t kr = key_start + kg * 8u + j;
          uint4 vv = make_uint4(0, 0, 0, 0);
          if (kr < key_hi)
            vv = kv_rows.V(slot + kg * 8u + j, kv_head, c8);
          w[j][0] = vv.x;
          w[j][1] = vv.y;
          w[j][2] = vv.z;
          w[j][3] = vv.w;
        }
        const std::uint32_t col = (kg >> 1) * 16u + (kg & 1u) * 4u;
#pragma unroll
        for (std::uint32_t e = 0; e < 8; ++e) {
          const std::uint32_t sh = (e & 1u) * 16u;
          const std::uint32_t wi = e >> 1;
          auto H = [&](std::uint32_t j) { return (w[j][wi] >> sh) & 0xffffu; };
          const uint2 ev = make_uint2(H(0) | (H(2) << 16), H(4) | (H(6) << 16));
          const uint2 od = make_uint2(H(1) | (H(3) << 16), H(5) | (H(7) << 16));
          *reinterpret_cast<uint2*>(&vt_lds[c8 + e][col]) = ev;
          *reinterpret_cast<uint2*>(&vt_lds[c8 + e][col + 8u]) = od;
        }
      }
    }
    __syncthreads();

    // S^T = K Q^T for 4 key blocks (16 keys each): C[key = 2i + half][query =
    // sub].
    v8f s_acc[kKeyBlocks] = {};
    if constexpr (decltype(near)::value) {
      // The bias depends only on the distance, so it is a product too:
      // R[distance][query] = bank rel^T, 80 distances covering 64 keys x 16
      // queries. It becomes the start value of the scores.
      const std::uint32_t wave_q0 = start_pos + query_start;
      if (key_start + kKeys - 1u + bias.extent > wave_q0) {
        constexpr std::uint32_t kDistBlocks = kKeyBlocks + 1u;
        const std::uint32_t dist0 = wave_q0 - key_start - (kKeys - 1u);
        float x[kDistBlocks * 8u];
#pragma unroll
        for (std::uint32_t b = 0; b < kDistBlocks; ++b) {
          // Wraps to a huge value for future keys, which the mask removes.
          const std::uint32_t dist = dist0 + b * 16u + sub;
          const bool in_range = dist < bias.extent;
          const float4* bank = reinterpret_cast<const float4*>(bias.bank) +
                               (in_range ? dist : 0u) * RelBias::kRank / 4u;
          v16h row, rest;
#pragma unroll
          for (std::uint32_t e = 0; e < 4; ++e) {
            const float4 w4 = bank[e];
            const float w[4] = {w4.x, w4.y, w4.z, w4.w};
#pragma unroll
            for (std::uint32_t c = 0; c < 4; ++c) {
              const float value = in_range ? w[c] : 0.0F;
              const auto head16 = static_cast<_Float16>(value);
              row[4 * e + c] = head16;
              rest[4 * e + c] =
                  static_cast<_Float16>(value - static_cast<float>(head16));
            }
          }
          v8f r = Wmma(row, rel_rest, v8f{});
          r = Wmma(rest, rel_frag, r);
          r = Wmma(row, rel_frag, r);
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            x[b * 8u + i] = r[i];
        }
        // This lane holds the distances 2m + half_id of its query and needs
        // sub + 63 - half_id - 2j for its keys j: the partner's parity on even
        // queries, then a shift by 0..8 entries.
        const bool swap = (sub & 1u) == 0u;
        const std::uint32_t parity = (sub + 1u + half_id) & 1u;
        const std::uint32_t shift =
            ((sub + kKeys - 1u - half_id - parity) >> 1u) - (kKeys / 2u - 1u);
#pragma unroll
        for (std::uint32_t m = 0; m < kDistBlocks * 8u; ++m) {
          const float other = __shfl_xor(x[m], 16);
          x[m] = swap ? other : x[m];
        }
#pragma unroll
        for (std::uint32_t m = 0; m < 32u; ++m)
          x[m] = (shift & 8u) != 0u ? x[m + 8u] : x[m];
#pragma unroll
        for (std::uint32_t m = 0; m < 35u; ++m)
          x[m] = (shift & 4u) != 0u ? x[m + 4u] : x[m];
#pragma unroll
        for (std::uint32_t m = 0; m < 33u; ++m)
          x[m] = (shift & 2u) != 0u ? x[m + 2u] : x[m];
#pragma unroll
        for (std::uint32_t m = 0; m < 32u; ++m)
          x[m] = (shift & 1u) != 0u ? x[m + 1u] : x[m];
#pragma unroll
        for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk)
#pragma unroll
          for (std::uint32_t i = 0; i < 8; ++i)
            s_acc[kbk][i] = x[31u - (kbk * 8u + i)];
      }
    }
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
#pragma unroll
      for (std::uint32_t ks = 0; ks < kKSteps; ++ks) {
        const v16h kf = LoadFrag(&k_lds[kbk * 16u + sub][ks * 16u]);
        s_acc[kbk] = Wmma(kf, q_frag[ks], s_acc[kbk]);
      }
    }

    // Mask + online softmax: this lane's 32 scores belong to ONE query; its
    // partner lane (lane ^ 16) holds the other keys of the same query.
    const std::uint32_t wave_qpos_min = start_pos + query_start;
    const bool full =
        key_start + kKeys <= key_hi &&
        key_start + kKeys - 1u <= wave_qpos_min &&
        (window == 0 || key_start + window > wave_qpos_min + kRows - 1u);
    float part_max = -INFINITY;
    if (!full) {
#pragma unroll
      for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk)
#pragma unroll
        for (std::uint32_t i = 0; i < 8; ++i) {
          const std::uint32_t kc = key_start + kbk * 16u + 2u * i + half_id;
          const bool valid = row_live && kc < key_hi && kc <= qpos &&
                             (window == 0 || kc + window > qpos);
          s_acc[kbk][i] = valid ? s_acc[kbk][i] : -INFINITY;
        }
    }
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk)
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i)
        part_max = fmaxf(part_max, s_acc[kbk][i]);
    part_max = fmaxf(part_max, __shfl_xor(part_max, 16));
    const float m_new = fmaxf(m_run, part_max);
    float alpha = 0.0F;
    if (isfinite(m_run)) {
      alpha = __expf(m_run - m_new);
    }
    m_run = m_new;
    float psum = 0.0F;
    unsigned own[kKeyBlocks][4];
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
      float pw[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i) {
        pw[i] = isfinite(s_acc[kbk][i]) ? __expf(s_acc[kbk][i] - m_new) : 0.0F;
        psum += pw[i];
      }
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t)
        own[kbk][t] = PackHalves(pw[2 * t], pw[2 * t + 1]);
    }
    l_run = l_run * alpha + psum;
    if (alpha != 1.0F) {
#pragma unroll
      for (std::uint32_t dt = 0; dt < kDimTiles; ++dt)
        o_acc[dt] *= alpha;
    }

    // O^T += V^T P^T: B operand per key block = [even keys 0..14 | odd
    // keys 1..15] of this lane's query.
#pragma unroll
    for (std::uint32_t kbk = 0; kbk < kKeyBlocks; ++kbk) {
      v8u bu;
#pragma unroll
      for (std::uint32_t t = 0; t < 4; ++t) {
        unsigned other;
        other = static_cast<unsigned>(
            __shfl_xor(static_cast<int>(own[kbk][t]), 16));
        bu[t] = half_id == 0 ? own[kbk][t] : other;      // even keys
        bu[4 + t] = half_id == 0 ? other : own[kbk][t];  // odd keys
      }
      const v16h pb = __builtin_bit_cast(v16h, bu);
#pragma unroll
      for (std::uint32_t dt = 0; dt < kDimTiles; ++dt) {
        const v16h vf = LoadFrag(&vt_lds[dt * 16u + sub][kbk * 16u]);
        o_acc[dt] = Wmma(vf, pb, o_acc[dt]);
      }
    }
  };
  std::uint32_t kb = kb_begin;
  if constexpr (kFetchAhead)
    fetch(kb);
  if constexpr (kBias) {
    const std::uint32_t reach =
        first_q_pos +
        1u;  // the first query sees a bias on keys > first_q_pos - extent
    const std::uint32_t far_end =
        reach > bias.extent ? (reach - bias.extent) / kKeys : 0u;
    for (; kb < far_end; ++kb)
      tile(kb, std::false_type{});
  }
  for (; kb < kb_end; ++kb)
    tile(kb, std::bool_constant<kBias>{});

  // Epilogue: add the partner lane's partial denominator, normalize, write
  // O[query][head][dim].
  const float l_tot = l_run + __shfl_xor(l_run, 16);
  const float inv = l_tot > 0.0F ? 1.0F / l_tot : 0.0F;
  if (row_live) {
    float* orow =
        out + (static_cast<std::size_t>(qrel) * heads + head) * kHeadDim;
#pragma unroll
    for (std::uint32_t dt = 0; dt < kDimTiles; ++dt)
#pragma unroll
      for (std::uint32_t i = 0; i < 8; ++i)
        orow[dt * 16u + 2u * i + half_id] = o_acc[dt][i] * inv;
  }
}

}  // namespace
}  // namespace mbufo::core::compute::flash_wmma_gqa

#endif  // MBUFO_CORE_COMPUTE_ATTENTION_FLASH_WMMA_KERNEL_HPP_
