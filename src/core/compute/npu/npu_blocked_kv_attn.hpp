#pragma once
// Fused AVX-512 CPU dequantization + inverse-rotation attention kernels for
// blocked KV caches (`blocked_kv_codec.hpp`: Q8 / Q4, with or without adaptive
// Hadamard+sign rotation flagged by negative f16 block scale).
//
// Mathematical speedup (ZERO per-token inverse FWHT!):
//   Forward rotation stores y = H32 * D * x with scale = -sc.
//   Since D is diagonal (+/-1) and H32 is symmetric:
//     q^T * ((1/32) * D * H32 * y) == ((1/32) * H32 * D * q)^T * y
//   So we compute q_rot = (1/32) * KvForwardRotate32(q) ONCE per head and dot
//   it straight against rotated K blocks without ever transforming K back.
//   For V, because InvRot is linear, we accumulate unrotated and rotated
//   weighted values into two head-dim accumulators (acc_u, acc_r) and call
//   KvInverseRotate32(acc_r) ONCE per 32-element block at the very end.
//
// Also provides zero-copy strided FP32 sliding-window decode and incremental
// prefill-append attention helpers so Qwen3NpuDecoder avoids per-head heap
// copies (`kh_slice`/`kh_local`).

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "src/core/compute/attention/blocked_kv_codec.hpp"
#include "src/core/compute/npu/npu_snapshot.hpp"

namespace mbufo::core::npu::blocked_attn {

namespace bkv = mbufo::core::compute::blocked_kv;

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f"))) static inline float DotQ8BlockAvx512(
    const float* __restrict q, const std::uint8_t* __restrict codes) noexcept {
  const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
  const __m128i raw1 =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16u));
  const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw0));
  const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw1));
  const __m512 q0 = _mm512_loadu_ps(q);
  const __m512 q1 = _mm512_loadu_ps(q + 16u);
  return _mm512_reduce_add_ps(_mm512_fmadd_ps(q1, f1, _mm512_mul_ps(q0, f0)));
}

__attribute__((target("avx512f"))) static inline void AxpyQ8BlockAvx512(
    float* __restrict acc, float w,
    const std::uint8_t* __restrict codes) noexcept {
  const __m128i raw0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes));
  const __m128i raw1 =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + 16u));
  const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw0));
  const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(raw1));
  const __m512 vw = _mm512_set1_ps(w);
  _mm512_storeu_ps(acc, _mm512_fmadd_ps(vw, f0, _mm512_loadu_ps(acc)));
  _mm512_storeu_ps(acc + 16u,
                   _mm512_fmadd_ps(vw, f1, _mm512_loadu_ps(acc + 16u)));
}

/// Decodes 32 packed two's-complement 4-bit nibbles from 16 bytes
/// (element 2e in low nibble, 2e+1 in high nibble) into two 16-wide float
/// vectors entirely in SIMD registers, matching KvCodecQ4::DecodeNibble.
__attribute__((target("avx512f"))) static inline void LoadQ4BlockFloatsAvx512(
    const std::uint8_t* __restrict packed, __m512* f_lo16,
    __m512* f_hi16) noexcept {
  const __m128i bytes =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m128i eight = _mm_set1_epi8(0x08);
  const __m128i lo_u = _mm_and_si128(bytes, mask);
  const __m128i hi_u = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
  // Two's complement 4-bit sign extension: (n ^ 8) - 8 maps [0..15] ->
  // [0..7, -8..-1].
  const __m128i lo_s = _mm_sub_epi8(_mm_xor_si128(lo_u, eight), eight);
  const __m128i hi_s = _mm_sub_epi8(_mm_xor_si128(hi_u, eight), eight);
  const __m128i seq0 = _mm_unpacklo_epi8(lo_s, hi_s);
  const __m128i seq1 = _mm_unpackhi_epi8(lo_s, hi_s);
  *f_lo16 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(seq0));
  *f_hi16 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(seq1));
}

__attribute__((target("avx512f"))) static inline float DotQ4BlockAvx512(
    const float* __restrict q, const std::uint8_t* __restrict packed) noexcept {
  __m512 f0, f1;
  LoadQ4BlockFloatsAvx512(packed, &f0, &f1);
  const __m512 q0 = _mm512_loadu_ps(q);
  const __m512 q1 = _mm512_loadu_ps(q + 16u);
  return _mm512_reduce_add_ps(_mm512_fmadd_ps(q1, f1, _mm512_mul_ps(q0, f0)));
}

__attribute__((target("avx512f"))) static inline void AxpyQ4BlockAvx512(
    float* __restrict acc, float w,
    const std::uint8_t* __restrict packed) noexcept {
  __m512 f0, f1;
  LoadQ4BlockFloatsAvx512(packed, &f0, &f1);
  const __m512 vw = _mm512_set1_ps(w);
  _mm512_storeu_ps(acc, _mm512_fmadd_ps(vw, f0, _mm512_loadu_ps(acc)));
  _mm512_storeu_ps(acc + 16u,
                   _mm512_fmadd_ps(vw, f1, _mm512_loadu_ps(acc + 16u)));
}

__attribute__((target("avx512f"))) static inline float DotF32Avx512(
    const float* __restrict a, const float* __restrict b,
    std::size_t d) noexcept {
  __m512 acc = _mm512_setzero_ps();
  std::size_t c = 0u;
  for (; c + 16u <= d; c += 16u) {
    acc = _mm512_fmadd_ps(_mm512_loadu_ps(a + c), _mm512_loadu_ps(b + c), acc);
  }
  float s = _mm512_reduce_add_ps(acc);
  for (; c < d; ++c) s += a[c] * b[c];
  return s;
}

__attribute__((target("avx512f"))) static inline void AxpyF32Avx512(
    float* __restrict acc, float w, const float* __restrict v,
    std::size_t d) noexcept {
  const __m512 vw = _mm512_set1_ps(w);
  std::size_t c = 0u;
  for (; c + 16u <= d; c += 16u) {
    _mm512_storeu_ps(
        acc + c,
        _mm512_fmadd_ps(vw, _mm512_loadu_ps(v + c), _mm512_loadu_ps(acc + c)));
  }
  for (; c < d; ++c) acc[c] += w * v[c];
}
#endif

static inline float DotQ8BlockScalar(
    const float* __restrict q, const std::uint8_t* __restrict codes) noexcept {
  float s = 0.0F;
  for (std::size_t i = 0; i < 32u; ++i) {
    s += q[i] * bkv::KvCodecQ8::Decode(codes[i]);
  }
  return s;
}

static inline void AxpyQ8BlockScalar(
    float* __restrict acc, float w,
    const std::uint8_t* __restrict codes) noexcept {
  for (std::size_t i = 0; i < 32u; ++i) {
    acc[i] += w * bkv::KvCodecQ8::Decode(codes[i]);
  }
}

static inline float DotQ4BlockScalar(
    const float* __restrict q, const std::uint8_t* __restrict packed) noexcept {
  float s = 0.0F;
  for (std::size_t e = 0; e < 16u; ++e) {
    const std::uint8_t b = packed[e];
    s += q[e * 2u] * static_cast<float>(bkv::KvCodecQ4::DecodeNibble(b & 0xFu));
    s += q[e * 2u + 1u] *
         static_cast<float>(bkv::KvCodecQ4::DecodeNibble(b >> 4u));
  }
  return s;
}

static inline void AxpyQ4BlockScalar(
    float* __restrict acc, float w,
    const std::uint8_t* __restrict packed) noexcept {
  for (std::size_t e = 0; e < 16u; ++e) {
    const std::uint8_t b = packed[e];
    acc[e * 2u] +=
        w * static_cast<float>(bkv::KvCodecQ4::DecodeNibble(b & 0xFu));
    acc[e * 2u + 1u] +=
        w * static_cast<float>(bkv::KvCodecQ4::DecodeNibble(b >> 4u));
  }
}

static inline void PreRotateQuery(const float* q, std::size_t head_dim,
                                  float* q_rot) noexcept {
  const std::size_t nblk = head_dim / 32u;
  for (std::size_t b = 0; b < nblk; ++b) {
    float* dst = q_rot + b * 32u;
    std::memcpy(dst, q + b * 32u, 32u * sizeof(float));
    bkv::KvForwardRotate32(dst);
    for (std::size_t i = 0; i < 32u; ++i) dst[i] *= (1.0F / 32.0F);
  }
}

static inline float SoftmaxInPlace(float* sc, std::size_t n) noexcept {
  if (n == 0u) return 1.0F;
  float mx = sc[0];
  for (std::size_t i = 1u; i < n; ++i) {
    if (sc[i] > mx) mx = sc[i];
  }
  float sum = 0.0F;
  for (std::size_t i = 0u; i < n; ++i) {
    const float e = std::exp(sc[i] - mx);
    sc[i] = e;
    sum += e;
  }
  return sum > 0.0F ? (1.0F / sum) : 0.0F;
}

#if defined(__x86_64__) || defined(_M_X64)
/// Fast branch-hoisted AVX-512 inner loop for Q8/Q4 blocked K/V decode when
/// `head_dim == 128` (4 blocks of 32). Keeps ALL Q, acc_u, and acc_r vectors
/// resident in ZMM registers across the entire KV scan — zero per-block
/// horizontal reductions and zero stack load/store inside the loop!
template <bool kKQ4, bool kVQ4, bool kMayRot>
__attribute__((target("avx512f"))) static inline void
DecodeHeadBlocked128Avx512(const float* __restrict q,
                           const float* __restrict q_rot,
                           const std::uint8_t* __restrict k_base,
                           std::size_t k_row_stride, std::size_t k_head_offset,
                           const std::uint8_t* __restrict v_base,
                           std::size_t v_row_stride, std::size_t v_head_offset,
                           std::size_t cache_begin, std::size_t n_cached,
                           const float* __restrict kx,
                           const float* __restrict vx, float scale,
                           float* __restrict sc_buf,
                           float* __restrict out) noexcept {
  constexpr std::size_t kKBb = kKQ4 ? 18u : 34u;
  constexpr std::size_t kVBb = kVQ4 ? 18u : 34u;
  constexpr std::size_t kKSc = kKQ4 ? 16u : 32u;
  constexpr std::size_t kVSc = kVQ4 ? 16u : 32u;

  const __m512 q0 = _mm512_loadu_ps(q + 0u);
  const __m512 q1 = _mm512_loadu_ps(q + 16u);
  const __m512 q2 = _mm512_loadu_ps(q + 32u);
  const __m512 q3 = _mm512_loadu_ps(q + 48u);
  const __m512 q4 = _mm512_loadu_ps(q + 64u);
  const __m512 q5 = _mm512_loadu_ps(q + 80u);
  const __m512 q6 = _mm512_loadu_ps(q + 96u);
  const __m512 q7 = _mm512_loadu_ps(q + 112u);

  const __m512 qr0 = kMayRot ? _mm512_loadu_ps(q_rot + 0u) : q0;
  const __m512 qr1 = kMayRot ? _mm512_loadu_ps(q_rot + 16u) : q1;
  const __m512 qr2 = kMayRot ? _mm512_loadu_ps(q_rot + 32u) : q2;
  const __m512 qr3 = kMayRot ? _mm512_loadu_ps(q_rot + 48u) : q3;
  const __m512 qr4 = kMayRot ? _mm512_loadu_ps(q_rot + 64u) : q4;
  const __m512 qr5 = kMayRot ? _mm512_loadu_ps(q_rot + 80u) : q5;
  const __m512 qr6 = kMayRot ? _mm512_loadu_ps(q_rot + 96u) : q6;
  const __m512 qr7 = kMayRot ? _mm512_loadu_ps(q_rot + 112u) : q7;

  const std::uint8_t* kptr = k_base + cache_begin * k_row_stride + k_head_offset;
  for (std::size_t i = 0u; i < n_cached; ++i, kptr += k_row_stride) {
    __m512 f0, f1, dsum = _mm512_setzero_ps();
    // Block 0
    {
      const std::uint8_t* blk = kptr + 0u * kKBb;
      const float rsc = bkv::LoadScaleF16(blk + kKSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vs = _mm512_set1_ps(rot ? -rsc : rsc);
      if constexpr (kKQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      const __m512 dot =
          _mm512_fmadd_ps(rot ? qr1 : q1, f1, _mm512_mul_ps(rot ? qr0 : q0, f0));
      dsum = _mm512_fmadd_ps(vs, dot, dsum);
    }
    // Block 1
    {
      const std::uint8_t* blk = kptr + 1u * kKBb;
      const float rsc = bkv::LoadScaleF16(blk + kKSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vs = _mm512_set1_ps(rot ? -rsc : rsc);
      if constexpr (kKQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      const __m512 dot =
          _mm512_fmadd_ps(rot ? qr3 : q3, f1, _mm512_mul_ps(rot ? qr2 : q2, f0));
      dsum = _mm512_fmadd_ps(vs, dot, dsum);
    }
    // Block 2
    {
      const std::uint8_t* blk = kptr + 2u * kKBb;
      const float rsc = bkv::LoadScaleF16(blk + kKSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vs = _mm512_set1_ps(rot ? -rsc : rsc);
      if constexpr (kKQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      const __m512 dot =
          _mm512_fmadd_ps(rot ? qr5 : q5, f1, _mm512_mul_ps(rot ? qr4 : q4, f0));
      dsum = _mm512_fmadd_ps(vs, dot, dsum);
    }
    // Block 3
    {
      const std::uint8_t* blk = kptr + 3u * kKBb;
      const float rsc = bkv::LoadScaleF16(blk + kKSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vs = _mm512_set1_ps(rot ? -rsc : rsc);
      if constexpr (kKQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      const __m512 dot =
          _mm512_fmadd_ps(rot ? qr7 : q7, f1, _mm512_mul_ps(rot ? qr6 : q6, f0));
      dsum = _mm512_fmadd_ps(vs, dot, dsum);
    }
    sc_buf[i] = _mm512_reduce_add_ps(dsum) * scale;
  }

  // Current token K (FP32)
  {
    __m512 d = _mm512_mul_ps(q0, _mm512_loadu_ps(kx + 0u));
    d = _mm512_fmadd_ps(q1, _mm512_loadu_ps(kx + 16u), d);
    d = _mm512_fmadd_ps(q2, _mm512_loadu_ps(kx + 32u), d);
    d = _mm512_fmadd_ps(q3, _mm512_loadu_ps(kx + 48u), d);
    d = _mm512_fmadd_ps(q4, _mm512_loadu_ps(kx + 64u), d);
    d = _mm512_fmadd_ps(q5, _mm512_loadu_ps(kx + 80u), d);
    d = _mm512_fmadd_ps(q6, _mm512_loadu_ps(kx + 96u), d);
    d = _mm512_fmadd_ps(q7, _mm512_loadu_ps(kx + 112u), d);
    sc_buf[n_cached] = _mm512_reduce_add_ps(d) * scale;
  }

  const float inv = SoftmaxInPlace(sc_buf, n_cached + 1u);

  __m512 u0 = _mm512_setzero_ps(), u1 = u0, u2 = u0, u3 = u0;
  __m512 u4 = u0, u5 = u0, u6 = u0, u7 = u0;
  __m512 r0 = u0, r1 = u0, r2 = u0, r3 = u0;
  __m512 r4 = u0, r5 = u0, r6 = u0, r7 = u0;
  bool any_rot = false;

  const std::uint8_t* vptr = v_base + cache_begin * v_row_stride + v_head_offset;
  for (std::size_t i = 0u; i < n_cached; ++i, vptr += v_row_stride) {
    const float p = sc_buf[i];
    __m512 f0, f1;
    // Block 0
    {
      const std::uint8_t* blk = vptr + 0u * kVBb;
      const float rsc = bkv::LoadScaleF16(blk + kVSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vw = _mm512_set1_ps(p * (rot ? -rsc : rsc));
      if constexpr (kVQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      if (rot) {
        any_rot = true;
        r0 = _mm512_fmadd_ps(vw, f0, r0);
        r1 = _mm512_fmadd_ps(vw, f1, r1);
      } else {
        u0 = _mm512_fmadd_ps(vw, f0, u0);
        u1 = _mm512_fmadd_ps(vw, f1, u1);
      }
    }
    // Block 1
    {
      const std::uint8_t* blk = vptr + 1u * kVBb;
      const float rsc = bkv::LoadScaleF16(blk + kVSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vw = _mm512_set1_ps(p * (rot ? -rsc : rsc));
      if constexpr (kVQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      if (rot) {
        any_rot = true;
        r2 = _mm512_fmadd_ps(vw, f0, r2);
        r3 = _mm512_fmadd_ps(vw, f1, r3);
      } else {
        u2 = _mm512_fmadd_ps(vw, f0, u2);
        u3 = _mm512_fmadd_ps(vw, f1, u3);
      }
    }
    // Block 2
    {
      const std::uint8_t* blk = vptr + 2u * kVBb;
      const float rsc = bkv::LoadScaleF16(blk + kVSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vw = _mm512_set1_ps(p * (rot ? -rsc : rsc));
      if constexpr (kVQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      if (rot) {
        any_rot = true;
        r4 = _mm512_fmadd_ps(vw, f0, r4);
        r5 = _mm512_fmadd_ps(vw, f1, r5);
      } else {
        u4 = _mm512_fmadd_ps(vw, f0, u4);
        u5 = _mm512_fmadd_ps(vw, f1, u5);
      }
    }
    // Block 3
    {
      const std::uint8_t* blk = vptr + 3u * kVBb;
      const float rsc = bkv::LoadScaleF16(blk + kVSc);
      const bool rot = kMayRot && (rsc < 0.0F);
      const __m512 vw = _mm512_set1_ps(p * (rot ? -rsc : rsc));
      if constexpr (kVQ4) {
        LoadQ4BlockFloatsAvx512(blk, &f0, &f1);
      } else {
        f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk))));
        f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16u))));
      }
      if (rot) {
        any_rot = true;
        r6 = _mm512_fmadd_ps(vw, f0, r6);
        r7 = _mm512_fmadd_ps(vw, f1, r7);
      } else {
        u6 = _mm512_fmadd_ps(vw, f0, u6);
        u7 = _mm512_fmadd_ps(vw, f1, u7);
      }
    }
  }

  // Current token V (FP32)
  {
    const __m512 vp = _mm512_set1_ps(sc_buf[n_cached]);
    u0 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 0u), u0);
    u1 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 16u), u1);
    u2 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 32u), u2);
    u3 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 48u), u3);
    u4 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 64u), u4);
    u5 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 80u), u5);
    u6 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 96u), u6);
    u7 = _mm512_fmadd_ps(vp, _mm512_loadu_ps(vx + 112u), u7);
  }

  const __m512 vi = _mm512_set1_ps(inv);
  if constexpr (kMayRot) {
    if (any_rot) {
      alignas(64) float acc_r[128], acc_u[128];
      _mm512_store_ps(acc_u + 0u, u0);
      _mm512_store_ps(acc_u + 16u, u1);
      _mm512_store_ps(acc_u + 32u, u2);
      _mm512_store_ps(acc_u + 48u, u3);
      _mm512_store_ps(acc_u + 64u, u4);
      _mm512_store_ps(acc_u + 80u, u5);
      _mm512_store_ps(acc_u + 96u, u6);
      _mm512_store_ps(acc_u + 112u, u7);
      _mm512_store_ps(acc_r + 0u, r0);
      _mm512_store_ps(acc_r + 16u, r1);
      _mm512_store_ps(acc_r + 32u, r2);
      _mm512_store_ps(acc_r + 48u, r3);
      _mm512_store_ps(acc_r + 64u, r4);
      _mm512_store_ps(acc_r + 80u, r5);
      _mm512_store_ps(acc_r + 96u, r6);
      _mm512_store_ps(acc_r + 112u, r7);
      for (std::size_t b = 0u; b < 4u; ++b) {
        bkv::KvInverseRotate32(acc_r + b * 32u);
        for (std::size_t i = 0u; i < 32u; ++i) {
          out[b * 32u + i] = (acc_u[b * 32u + i] + acc_r[b * 32u + i]) * inv;
        }
      }
      return;
    }
  }
  _mm512_storeu_ps(out + 0u, _mm512_mul_ps(u0, vi));
  _mm512_storeu_ps(out + 16u, _mm512_mul_ps(u1, vi));
  _mm512_storeu_ps(out + 32u, _mm512_mul_ps(u2, vi));
  _mm512_storeu_ps(out + 48u, _mm512_mul_ps(u3, vi));
  _mm512_storeu_ps(out + 64u, _mm512_mul_ps(u4, vi));
  _mm512_storeu_ps(out + 80u, _mm512_mul_ps(u5, vi));
  _mm512_storeu_ps(out + 96u, _mm512_mul_ps(u6, vi));
  _mm512_storeu_ps(out + 112u, _mm512_mul_ps(u7, vi));
}
#endif

/// Fused decode attention for one query head over blocked K/V rows
/// [cache_begin, filled) plus the current FP32 (kx, vx).
/// `head_dim` must be a multiple of 32 (64/128/256 supported).
/// `sc_buf` must hold at least `(filled - cache_begin) + 1` floats.
inline void DecodeHeadBlocked(SnapshotKvFormat fmt, const float* q,
                              const std::uint8_t* k_base,
                              std::size_t k_row_stride,
                              std::size_t k_head_offset,
                              const std::uint8_t* v_base,
                              std::size_t v_row_stride,
                              std::size_t v_head_offset,
                              std::size_t cache_begin, std::size_t filled,
                              const float* kx, const float* vx,
                              std::size_t head_dim, float scale, float* sc_buf,
                              float* out) noexcept {
  const std::size_t n_cached = filled > cache_begin ? (filled - cache_begin) : 0u;
  const std::size_t nblk = head_dim / 32u;
  const bool k_q4 = SnapshotKvIsQ4K(fmt);
  const bool v_q4 = SnapshotKvIsQ4V(fmt);
  const std::size_t k_bb = SnapshotKvKBlockBytes(fmt);
  const std::size_t v_bb = SnapshotKvVBlockBytes(fmt);
  const std::size_t k_sc_off = k_q4 ? 16u : 32u;
  const std::size_t v_sc_off = v_q4 ? 16u : 32u;
  const bool may_rot = SnapshotKvRotMode(fmt) > 0;

#if defined(__x86_64__) || defined(_M_X64)
  const bool use_avx512 = __builtin_cpu_supports("avx512f");
#else
  const bool use_avx512 = false;
#endif

  // Pre-rotate Q once per head (max supported head_dim without heap = 512).
  alignas(64) float q_rot_stack[512];
  std::vector<float> q_rot_heap;
  float* q_rot = q_rot_stack;
  if (may_rot) {
    if (head_dim > 512u) {
      q_rot_heap.resize(head_dim);
      q_rot = q_rot_heap.data();
    }
    PreRotateQuery(q, head_dim, q_rot);
  }

#if defined(__x86_64__) || defined(_M_X64)
  if (use_avx512 && head_dim == 128u) {
    if (!k_q4 && !v_q4 && !may_rot) {
      DecodeHeadBlocked128Avx512<false, false, false>(
          q, q_rot, k_base, k_row_stride, k_head_offset, v_base, v_row_stride,
          v_head_offset, cache_begin, n_cached, kx, vx, scale, sc_buf, out);
      return;
    }
    if (!k_q4 && !v_q4 && may_rot) {
      DecodeHeadBlocked128Avx512<false, false, true>(
          q, q_rot, k_base, k_row_stride, k_head_offset, v_base, v_row_stride,
          v_head_offset, cache_begin, n_cached, kx, vx, scale, sc_buf, out);
      return;
    }
    if (!k_q4 && v_q4 && !may_rot) {
      DecodeHeadBlocked128Avx512<false, true, false>(
          q, q_rot, k_base, k_row_stride, k_head_offset, v_base, v_row_stride,
          v_head_offset, cache_begin, n_cached, kx, vx, scale, sc_buf, out);
      return;
    }
    if (!k_q4 && v_q4 && may_rot) {
      DecodeHeadBlocked128Avx512<false, true, true>(
          q, q_rot, k_base, k_row_stride, k_head_offset, v_base, v_row_stride,
          v_head_offset, cache_begin, n_cached, kx, vx, scale, sc_buf, out);
      return;
    }
    if (k_q4 && v_q4 && !may_rot) {
      DecodeHeadBlocked128Avx512<true, true, false>(
          q, q_rot, k_base, k_row_stride, k_head_offset, v_base, v_row_stride,
          v_head_offset, cache_begin, n_cached, kx, vx, scale, sc_buf, out);
      return;
    }
    if (k_q4 && v_q4 && may_rot) {
      DecodeHeadBlocked128Avx512<true, true, true>(
          q, q_rot, k_base, k_row_stride, k_head_offset, v_base, v_row_stride,
          v_head_offset, cache_begin, n_cached, kx, vx, scale, sc_buf, out);
      return;
    }
  }
#endif

  for (std::size_t i = 0u; i < n_cached; ++i) {
    const std::uint8_t* krow =
        k_base + (cache_begin + i) * k_row_stride + k_head_offset;
    float dot = 0.0F;
    for (std::size_t b = 0u; b < nblk; ++b) {
      const std::uint8_t* blk = krow + b * k_bb;
      const float raw_sc = bkv::LoadScaleF16(blk + k_sc_off);
      const bool rot = raw_sc < 0.0F;
      const float sc = rot ? -raw_sc : raw_sc;
      const float* qb = (rot && may_rot) ? (q_rot + b * 32u) : (q + b * 32u);
      float bdot = 0.0F;
      if (k_q4) {
#if defined(__x86_64__) || defined(_M_X64)
        bdot = use_avx512 ? DotQ4BlockAvx512(qb, blk) : DotQ4BlockScalar(qb, blk);
#else
        bdot = DotQ4BlockScalar(qb, blk);
#endif
      } else {
#if defined(__x86_64__) || defined(_M_X64)
        bdot = use_avx512 ? DotQ8BlockAvx512(qb, blk) : DotQ8BlockScalar(qb, blk);
#else
        bdot = DotQ8BlockScalar(qb, blk);
#endif
      }
      dot += bdot * sc;
    }
    sc_buf[i] = dot * scale;
  }

  // Current token (FP32, not yet quantized).
  {
    float dot = 0.0F;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      dot = DotF32Avx512(q, kx, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) dot += q[c] * kx[c];
    }
    sc_buf[n_cached] = dot * scale;
  }

  const float inv = SoftmaxInPlace(sc_buf, n_cached + 1u);

  alignas(64) float acc_u_stack[512];
  alignas(64) float acc_r_stack[512];
  std::vector<float> acc_u_heap, acc_r_heap;
  float* acc_u = acc_u_stack;
  float* acc_r = acc_r_stack;
  if (head_dim > 512u) {
    acc_u_heap.assign(head_dim, 0.0F);
    acc_r_heap.assign(head_dim, 0.0F);
    acc_u = acc_u_heap.data();
    acc_r = acc_r_heap.data();
  } else {
    std::memset(acc_u, 0, head_dim * sizeof(float));
    if (may_rot) std::memset(acc_r, 0, head_dim * sizeof(float));
  }

  bool any_rot_v = false;
  for (std::size_t i = 0u; i < n_cached; ++i) {
    const float p = sc_buf[i];
    const std::uint8_t* vrow =
        v_base + (cache_begin + i) * v_row_stride + v_head_offset;
    for (std::size_t b = 0u; b < nblk; ++b) {
      const std::uint8_t* blk = vrow + b * v_bb;
      const float raw_sc = bkv::LoadScaleF16(blk + v_sc_off);
      const bool rot = raw_sc < 0.0F;
      const float w = p * (rot ? -raw_sc : raw_sc);
      float* dst = (rot && may_rot) ? (acc_r + b * 32u) : (acc_u + b * 32u);
      if (rot && may_rot) any_rot_v = true;
      if (v_q4) {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx512) {
          AxpyQ4BlockAvx512(dst, w, blk);
        } else {
          AxpyQ4BlockScalar(dst, w, blk);
        }
#else
        AxpyQ4BlockScalar(dst, w, blk);
#endif
      } else {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx512) {
          AxpyQ8BlockAvx512(dst, w, blk);
        } else {
          AxpyQ8BlockScalar(dst, w, blk);
        }
#else
        AxpyQ8BlockScalar(dst, w, blk);
#endif
      }
    }
  }

  // Current token V (unrotated FP32).
  {
    const float p = sc_buf[n_cached];
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      AxpyF32Avx512(acc_u, p, vx, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) acc_u[c] += p * vx[c];
    }
  }

  // Run inverse Hadamard rotation ONCE per 32-element block at the very end!
  if (any_rot_v) {
    for (std::size_t b = 0u; b < nblk; ++b) {
      bkv::KvInverseRotate32(acc_r + b * 32u);
      for (std::size_t i = 0u; i < 32u; ++i) {
        out[b * 32u + i] = (acc_u[b * 32u + i] + acc_r[b * 32u + i]) * inv;
      }
    }
  } else {
    for (std::size_t c = 0u; c < head_dim; ++c) out[c] = acc_u[c] * inv;
  }
}

/// Zero-copy strided FP32 decode attention over [cache_begin, filled) + (kx, vx).
/// Replaces per-head kh_slice/vh_slice allocations on sliding-window models.
inline void DecodeHeadWindowF32(const float* q, const float* Kc,
                                const float* Vc, std::size_t cache_begin,
                                std::size_t filled, std::size_t kd,
                                const float* kx, const float* vx,
                                std::size_t head_dim, float scale,
                                float* sc_buf, float* out) noexcept {
  const std::size_t n_cached = filled > cache_begin ? (filled - cache_begin) : 0u;
#if defined(__x86_64__) || defined(_M_X64)
  const bool use_avx512 = __builtin_cpu_supports("avx512f");
#else
  const bool use_avx512 = false;
#endif
  for (std::size_t i = 0u; i < n_cached; ++i) {
    const float* kr = Kc + (cache_begin + i) * kd;
    float dot = 0.0F;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      dot = DotF32Avx512(q, kr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) dot += q[c] * kr[c];
    }
    sc_buf[i] = dot * scale;
  }
  {
    float dot = 0.0F;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      dot = DotF32Avx512(q, kx, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) dot += q[c] * kx[c];
    }
    sc_buf[n_cached] = dot * scale;
  }
  const float inv = SoftmaxInPlace(sc_buf, n_cached + 1u);
  std::memset(out, 0, head_dim * sizeof(float));
  for (std::size_t i = 0u; i < n_cached; ++i) {
    const float p = sc_buf[i];
    const float* vr = Vc + (cache_begin + i) * kd;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      AxpyF32Avx512(out, p, vr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) out[c] += p * vr[c];
    }
  }
  {
    const float p = sc_buf[n_cached];
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      AxpyF32Avx512(out, p, vx, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) out[c] += p * vx[c];
    }
  }
  for (std::size_t c = 0u; c < head_dim; ++c) out[c] *= inv;
}

/// Zero-copy strided FP32 causal attention for incremental prefill-append:
/// attends over cached [k_begin, pos_base) + new [new_begin, t] respecting
/// optional `key_keep` mask.
inline void PrefillAppendAttnF32(const float* q, const float* Kc,
                                 const float* Vc, std::size_t k_begin,
                                 std::size_t pos_base, const float* k_new,
                                 const float* v_new, std::size_t new_begin,
                                 std::size_t t_incl,
                                 const std::uint8_t* key_keep, std::size_t kd,
                                 std::size_t head_dim, float scale,
                                 std::vector<float>* sc_buf,
                                 float* out) noexcept {
  const std::size_t n_cached =
      (Kc != nullptr && k_begin < pos_base) ? (pos_base - k_begin) : 0u;
  const std::size_t max_new = t_incl >= new_begin ? (t_incl - new_begin + 1u) : 0u;
  sc_buf->resize(n_cached + max_new);
  float* sc = sc_buf->data();
#if defined(__x86_64__) || defined(_M_X64)
  const bool use_avx512 = __builtin_cpu_supports("avx512f");
#else
  const bool use_avx512 = false;
#endif

  std::size_t n_tot = 0u;
  for (std::size_t k = k_begin; k < pos_base && Kc != nullptr; ++k) {
    const float* kr = Kc + k * kd;
    float dot = 0.0F;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      dot = DotF32Avx512(q, kr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) dot += q[c] * kr[c];
    }
    sc[n_tot++] = dot * scale;
  }
  for (std::size_t k = new_begin; k <= t_incl; ++k) {
    if (key_keep != nullptr && key_keep[k] == 0u) continue;
    const float* kr = k_new + k * kd;
    float dot = 0.0F;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      dot = DotF32Avx512(q, kr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) dot += q[c] * kr[c];
    }
    sc[n_tot++] = dot * scale;
  }
  const float inv = SoftmaxInPlace(sc, n_tot);
  std::memset(out, 0, head_dim * sizeof(float));
  std::size_t idx = 0u;
  for (std::size_t k = k_begin; k < pos_base && Vc != nullptr; ++k) {
    const float p = sc[idx++];
    const float* vr = Vc + k * kd;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      AxpyF32Avx512(out, p, vr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) out[c] += p * vr[c];
    }
  }
  for (std::size_t k = new_begin; k <= t_incl; ++k) {
    if (key_keep != nullptr && key_keep[k] == 0u) continue;
    const float p = sc[idx++];
    const float* vr = v_new + k * kd;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      AxpyF32Avx512(out, p, vr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) out[c] += p * vr[c];
    }
  }
  for (std::size_t c = 0u; c < head_dim; ++c) out[c] *= inv;
}

/// Zero-copy blocked-KV causal attention for incremental prefill-append:
/// attends over compressed cached [k_begin, pos_base) + FP32 new
/// [new_begin, t_incl] respecting optional `key_keep` mask. Uses the exact
/// same pre-rotated Q and dual-accumulator V optimization as
/// `DecodeHeadBlocked` (zero per-token inverse FWHT).
inline void PrefillAppendAttnBlocked(
    SnapshotKvFormat fmt, const float* q, const std::uint8_t* k_base,
    std::size_t k_row_stride, std::size_t k_head_offset,
    const std::uint8_t* v_base, std::size_t v_row_stride,
    std::size_t v_head_offset, std::size_t k_begin, std::size_t pos_base,
    const float* k_new, const float* v_new, std::size_t new_begin,
    std::size_t t_incl, const std::uint8_t* key_keep, std::size_t kd,
    std::size_t head_dim, float scale, std::vector<float>* sc_buf,
    float* out) noexcept {
  const std::size_t n_cached =
      (k_base != nullptr && k_begin < pos_base) ? (pos_base - k_begin) : 0u;
  const std::size_t max_new =
      t_incl >= new_begin ? (t_incl - new_begin + 1u) : 0u;
  sc_buf->resize(n_cached + max_new);
  float* sc = sc_buf->data();

  const std::size_t nblk = head_dim / 32u;
  const bool k_q4 = SnapshotKvIsQ4K(fmt);
  const bool v_q4 = SnapshotKvIsQ4V(fmt);
  const std::size_t k_bb = SnapshotKvKBlockBytes(fmt);
  const std::size_t v_bb = SnapshotKvVBlockBytes(fmt);
  const std::size_t k_sc_off = k_q4 ? 16u : 32u;
  const std::size_t v_sc_off = v_q4 ? 16u : 32u;
  const bool may_rot = SnapshotKvRotMode(fmt) > 0;
#if defined(__x86_64__) || defined(_M_X64)
  const bool use_avx512 = __builtin_cpu_supports("avx512f");
#else
  const bool use_avx512 = false;
#endif

  alignas(64) float q_rot_stack[512];
  std::vector<float> q_rot_heap;
  float* q_rot = q_rot_stack;
  if (may_rot && n_cached > 0u) {
    if (head_dim > 512u) {
      q_rot_heap.resize(head_dim);
      q_rot = q_rot_heap.data();
    }
    PreRotateQuery(q, head_dim, q_rot);
  }

  std::size_t n_tot = 0u;
  for (std::size_t k = k_begin; k < pos_base && k_base != nullptr; ++k) {
    const std::uint8_t* krow = k_base + k * k_row_stride + k_head_offset;
    float dot = 0.0F;
    for (std::size_t b = 0u; b < nblk; ++b) {
      const std::uint8_t* blk = krow + b * k_bb;
      const float raw_sc = bkv::LoadScaleF16(blk + k_sc_off);
      const bool rot = raw_sc < 0.0F;
      const float s = rot ? -raw_sc : raw_sc;
      const float* qb = (rot && may_rot) ? (q_rot + b * 32u) : (q + b * 32u);
      float bdot = 0.0F;
      if (k_q4) {
#if defined(__x86_64__) || defined(_M_X64)
        bdot = use_avx512 ? DotQ4BlockAvx512(qb, blk) : DotQ4BlockScalar(qb, blk);
#else
        bdot = DotQ4BlockScalar(qb, blk);
#endif
      } else {
#if defined(__x86_64__) || defined(_M_X64)
        bdot = use_avx512 ? DotQ8BlockAvx512(qb, blk) : DotQ8BlockScalar(qb, blk);
#else
        bdot = DotQ8BlockScalar(qb, blk);
#endif
      }
      dot += bdot * s;
    }
    sc[n_tot++] = dot * scale;
  }
  for (std::size_t k = new_begin; k <= t_incl; ++k) {
    if (key_keep != nullptr && key_keep[k] == 0u) continue;
    const float* kr = k_new + k * kd;
    float dot = 0.0F;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      dot = DotF32Avx512(q, kr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) dot += q[c] * kr[c];
    }
    sc[n_tot++] = dot * scale;
  }

  const float inv = SoftmaxInPlace(sc, n_tot);

  alignas(64) float acc_u_stack[512];
  alignas(64) float acc_r_stack[512];
  std::vector<float> acc_u_heap, acc_r_heap;
  float* acc_u = acc_u_stack;
  float* acc_r = acc_r_stack;
  if (head_dim > 512u) {
    acc_u_heap.assign(head_dim, 0.0F);
    acc_r_heap.assign(head_dim, 0.0F);
    acc_u = acc_u_heap.data();
    acc_r = acc_r_heap.data();
  } else {
    std::memset(acc_u, 0, head_dim * sizeof(float));
    if (may_rot) std::memset(acc_r, 0, head_dim * sizeof(float));
  }

  std::size_t idx = 0u;
  bool any_rot_v = false;
  for (std::size_t k = k_begin; k < pos_base && v_base != nullptr; ++k) {
    const float p = sc[idx++];
    const std::uint8_t* vrow = v_base + k * v_row_stride + v_head_offset;
    for (std::size_t b = 0u; b < nblk; ++b) {
      const std::uint8_t* blk = vrow + b * v_bb;
      const float raw_sc = bkv::LoadScaleF16(blk + v_sc_off);
      const bool rot = raw_sc < 0.0F;
      const float w = p * (rot ? -raw_sc : raw_sc);
      float* dst = (rot && may_rot) ? (acc_r + b * 32u) : (acc_u + b * 32u);
      if (rot && may_rot) any_rot_v = true;
      if (v_q4) {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx512) {
          AxpyQ4BlockAvx512(dst, w, blk);
        } else {
          AxpyQ4BlockScalar(dst, w, blk);
        }
#else
        AxpyQ4BlockScalar(dst, w, blk);
#endif
      } else {
#if defined(__x86_64__) || defined(_M_X64)
        if (use_avx512) {
          AxpyQ8BlockAvx512(dst, w, blk);
        } else {
          AxpyQ8BlockScalar(dst, w, blk);
        }
#else
        AxpyQ8BlockScalar(dst, w, blk);
#endif
      }
    }
  }
  for (std::size_t k = new_begin; k <= t_incl; ++k) {
    if (key_keep != nullptr && key_keep[k] == 0u) continue;
    const float p = sc[idx++];
    const float* vr = v_new + k * kd;
#if defined(__x86_64__) || defined(_M_X64)
    if (use_avx512) {
      AxpyF32Avx512(acc_u, p, vr, head_dim);
    } else
#endif
    {
      for (std::size_t c = 0u; c < head_dim; ++c) acc_u[c] += p * vr[c];
    }
  }

  if (any_rot_v) {
    for (std::size_t b = 0u; b < nblk; ++b) {
      bkv::KvInverseRotate32(acc_r + b * 32u);
      for (std::size_t i = 0u; i < 32u; ++i) {
        out[b * 32u + i] = (acc_u[b * 32u + i] + acc_r[b * 32u + i]) * inv;
      }
    }
  } else {
    for (std::size_t c = 0u; c < head_dim; ++c) out[c] = acc_u[c] * inv;
  }
}

/// Optional compressed host KV cache storing every layer in canonical
/// `BlockedKvView` format (`q8_blocked`, `q8_rot`, `k8v4`, `k8v4_rot`,
/// `q4_blocked`, `q4_rot`). Used by Qwen3NpuDecoder when
/// `MBUFO_NPU_KV_CACHE_FORMAT` selects a blocked format on non-fused CPU
/// attention layers — cuts host decode KV bandwidth 3.76x–7.11x with ZERO
/// full-cache FP32 expansion!
class BlockedKvCache {
 public:
  void Reset(SnapshotKvFormat fmt, std::size_t layers, std::size_t kv_heads,
             std::size_t head_dim, std::size_t max_seq) {
    fmt_ = fmt;
    layers_ = layers;
    kv_heads_ = kv_heads;
    head_dim_ = head_dim;
    max_seq_ = max_seq;
    filled_ = 0u;
    if (fmt_ == SnapshotKvFormat::kF32 || layers_ == 0u || max_seq_ == 0u ||
        (head_dim_ % 32u) != 0u) {
      k_.clear();
      v_.clear();
      k_row_bytes_ = 0u;
      v_row_bytes_ = 0u;
      k_head_bytes_ = 0u;
      v_head_bytes_ = 0u;
      return;
    }
    const std::uint32_t kv_dim = static_cast<std::uint32_t>(kv_heads_ * head_dim_);
    const std::uint32_t hd32 = static_cast<std::uint32_t>(head_dim_);
    const std::uint32_t kbb = SnapshotKvKBlockBytes(fmt_);
    const std::uint32_t vbb = SnapshotKvVBlockBytes(fmt_);
    k_row_bytes_ = bkv::BlockedRowBytes(kv_dim, kbb);
    v_row_bytes_ = bkv::BlockedRowBytes(kv_dim, vbb);
    k_head_bytes_ = bkv::BlockedHeadStrideBytes(hd32, kbb);
    v_head_bytes_ = bkv::BlockedHeadStrideBytes(hd32, vbb);
    k_.assign(layers_ * max_seq_ * k_row_bytes_, 0u);
    v_.assign(layers_ * max_seq_ * v_row_bytes_, 0u);
  }

  [[nodiscard]] bool active() const noexcept {
    return fmt_ != SnapshotKvFormat::kF32 && !k_.empty() && !v_.empty();
  }
  [[nodiscard]] SnapshotKvFormat format() const noexcept { return fmt_; }
  [[nodiscard]] std::size_t filled() const noexcept { return filled_; }
  void Clear() noexcept { filled_ = 0u; }
  void SetFilled(std::size_t n) noexcept {
    filled_ = std::min(n, max_seq_);
  }

  [[nodiscard]] std::size_t k_row_bytes() const noexcept { return k_row_bytes_; }
  [[nodiscard]] std::size_t v_row_bytes() const noexcept { return v_row_bytes_; }
  [[nodiscard]] std::size_t k_head_bytes() const noexcept {
    return k_head_bytes_;
  }
  [[nodiscard]] std::size_t v_head_bytes() const noexcept {
    return v_head_bytes_;
  }

  [[nodiscard]] const std::uint8_t* KLayer(std::size_t li) const noexcept {
    return k_.data() + li * max_seq_ * k_row_bytes_;
  }
  [[nodiscard]] const std::uint8_t* VLayer(std::size_t li) const noexcept {
    return v_.data() + li * max_seq_ * v_row_bytes_;
  }
  [[nodiscard]] std::uint8_t* KLayerMut(std::size_t li) noexcept {
    return k_.data() + li * max_seq_ * k_row_bytes_;
  }
  [[nodiscard]] std::uint8_t* VLayerMut(std::size_t li) noexcept {
    return v_.data() + li * max_seq_ * v_row_bytes_;
  }

  void WriteRows(std::size_t li, std::size_t pos_base, const float* k_src,
                 const float* v_src, std::size_t n_rows) noexcept {
    if (!active() || pos_base >= max_seq_) return;
    const std::size_t count = std::min(n_rows, max_seq_ - pos_base);
    const std::size_t kv_dim = kv_heads_ * head_dim_;
    const int rot = SnapshotKvRotMode(fmt_);
    const bool k_q4 = SnapshotKvIsQ4K(fmt_);
    const bool v_q4 = SnapshotKvIsQ4V(fmt_);
    std::uint8_t* kd = KLayerMut(li) + pos_base * k_row_bytes_;
    std::uint8_t* vd = VLayerMut(li) + pos_base * v_row_bytes_;
    for (std::size_t t = 0u; t < count; ++t) {
      if (k_q4) {
        EncodeKvRowQ4(k_src + t * kv_dim, kv_dim, kd + t * k_row_bytes_, rot);
      } else {
        EncodeKvRowQ8(k_src + t * kv_dim, kv_dim, kd + t * k_row_bytes_, rot);
      }
      if (v_q4) {
        EncodeKvRowQ4(v_src + t * kv_dim, kv_dim, vd + t * v_row_bytes_, rot);
      } else {
        EncodeKvRowQ8(v_src + t * kv_dim, kv_dim, vd + t * v_row_bytes_, rot);
      }
    }
  }

  /// Copies packed rows [0, pos) directly from a matching snapshot — ZERO
  /// quantize/dequantize round-trip!
  bool ImportFromSnapshot(const Qwen3NpuSnapshot& snap) noexcept {
    if (!active() || snap.kv_format != fmt_ || snap.layers != layers_ ||
        snap.kv_heads != kv_heads_ || snap.head_dim != head_dim_ ||
        snap.pos > max_seq_ || !snap.valid_layout()) {
      return false;
    }
    const std::size_t k_layer_bytes = snap.pos * k_row_bytes_;
    const std::size_t v_layer_bytes = snap.pos * v_row_bytes_;
    for (std::size_t li = 0u; li < layers_; ++li) {
      std::memcpy(KLayerMut(li), snap.kv_k.data() + li * k_layer_bytes,
                  k_layer_bytes);
      std::memcpy(VLayerMut(li), snap.kv_v.data() + li * v_layer_bytes,
                  v_layer_bytes);
    }
    filled_ = snap.pos;
    return true;
  }

  /// Exports packed rows [0, pos) directly into a snapshot — ZERO re-encode!
  bool ExportToSnapshot(Qwen3NpuSnapshot* snap) const noexcept {
    if (!active() || snap == nullptr || snap->kv_format != fmt_ ||
        snap->layers != layers_ || snap->kv_heads != kv_heads_ ||
        snap->head_dim != head_dim_ || snap->pos > filled_) {
      return false;
    }
    const std::size_t k_layer_bytes = snap->pos * k_row_bytes_;
    const std::size_t v_layer_bytes = snap->pos * v_row_bytes_;
    snap->kv_k.resize(layers_ * k_layer_bytes);
    snap->kv_v.resize(layers_ * v_layer_bytes);
    for (std::size_t li = 0u; li < layers_; ++li) {
      std::memcpy(snap->kv_k.data() + li * k_layer_bytes, KLayer(li),
                  k_layer_bytes);
      std::memcpy(snap->kv_v.data() + li * v_layer_bytes, VLayer(li),
                  v_layer_bytes);
    }
    return true;
  }

 private:
  SnapshotKvFormat fmt_{SnapshotKvFormat::kF32};
  std::size_t layers_{0u};
  std::size_t kv_heads_{0u};
  std::size_t head_dim_{0u};
  std::size_t max_seq_{0u};
  std::size_t filled_{0u};
  std::size_t k_row_bytes_{0u};
  std::size_t v_row_bytes_{0u};
  std::size_t k_head_bytes_{0u};
  std::size_t v_head_bytes_{0u};
  std::vector<std::uint8_t> k_;
  std::vector<std::uint8_t> v_;
};

}  // namespace mbufo::core::npu::blocked_attn
