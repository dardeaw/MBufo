#pragma once
// Shared runtime-dispatched AVX-512 BF16 <-> FP32 row conversion and
// accumulation helpers for NPU host pack/unpack paths.
// Uses Zen 5 / AVX-512 BF16 (_mm512_cvtne2ps_pbh) when available, with a
// portable scalar fallback using FloatToBf16Rne / Bf16BitsToFloat.

#include <cstddef>
#include <cstdint>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define MBUFO_HOST_BF16_HAS_X86 1
#endif

#include "src/core/compute/npu/npu_pooling.hpp"

namespace mbufo::core::npu {

inline bool HasAvx512Bf16Simd() {
#if defined(MBUFO_HOST_BF16_HAS_X86)
  static const bool ok = __builtin_cpu_supports("avx512f") &&
                         __builtin_cpu_supports("avx512bw") &&
                         __builtin_cpu_supports("avx512bf16");
  return ok;
#else
  return false;
#endif
}

inline bool HasAvx512FSimd() {
#if defined(MBUFO_HOST_BF16_HAS_X86)
  static const bool ok = __builtin_cpu_supports("avx512f") &&
                         __builtin_cpu_supports("avx512bw");
  return ok;
#else
  return false;
#endif
}

#if defined(MBUFO_HOST_BF16_HAS_X86)
__attribute__((target("avx512f,avx512bw,avx512bf16")))
inline void PackBf16RowAvx512(const float* src, std::uint16_t* dst,
                              std::size_t n) {
  std::size_t i = 0;
  for (; i + 32 <= n; i += 32) {
    const __m512 lo = _mm512_loadu_ps(src + i);
    const __m512 hi = _mm512_loadu_ps(src + i + 16);
    const __m512bh bh = _mm512_cvtne2ps_pbh(hi, lo);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i),
                        reinterpret_cast<__m512i>(bh));
  }
  for (; i < n; ++i) dst[i] = FloatToBf16Rne(src[i]);
}

__attribute__((target("avx512f,avx512bw")))
inline void UnpackBf16RowAvx512(const std::uint16_t* src, float* dst,
                                std::size_t n) {
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i u16 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m512i u32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16);
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u32));
  }
  for (; i < n; ++i) dst[i] = Bf16BitsToFloat(src[i]);
}

__attribute__((target("avx512f,avx512bw")))
inline void UnpackBf16AddBiasRowAvx512(const std::uint16_t* src,
                                       const float* bias, float* dst,
                                       std::size_t n) {
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i u16 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m512 f =
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
    _mm512_storeu_ps(dst + i, _mm512_add_ps(f, _mm512_loadu_ps(bias + i)));
  }
  for (; i < n; ++i) dst[i] = Bf16BitsToFloat(src[i]) + bias[i];
}

__attribute__((target("avx512f,avx512bw")))
inline void AccumBf16RowAvx512(const std::uint16_t* src, float* dst,
                               std::size_t n) {
  std::size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i u16 =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m512 f =
        _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
    _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), f));
  }
  for (; i < n; ++i) dst[i] += Bf16BitsToFloat(src[i]);
}
#endif

inline void PackBf16Row(const float* src, std::uint16_t* dst, std::size_t n) {
#if defined(MBUFO_HOST_BF16_HAS_X86)
  if (HasAvx512Bf16Simd()) {
    PackBf16RowAvx512(src, dst, n);
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) dst[i] = FloatToBf16Rne(src[i]);
}

inline void UnpackBf16Row(const std::uint16_t* src, float* dst, std::size_t n) {
#if defined(MBUFO_HOST_BF16_HAS_X86)
  if (HasAvx512FSimd()) {
    UnpackBf16RowAvx512(src, dst, n);
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) dst[i] = Bf16BitsToFloat(src[i]);
}

inline void UnpackBf16AddBiasRow(const std::uint16_t* src, const float* bias,
                                 float* dst, std::size_t n) {
  if (bias == nullptr) {
    UnpackBf16Row(src, dst, n);
    return;
  }
#if defined(MBUFO_HOST_BF16_HAS_X86)
  if (HasAvx512FSimd()) {
    UnpackBf16AddBiasRowAvx512(src, bias, dst, n);
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) dst[i] = Bf16BitsToFloat(src[i]) + bias[i];
}

inline void AccumBf16Row(const std::uint16_t* src, float* dst, std::size_t n) {
#if defined(MBUFO_HOST_BF16_HAS_X86)
  if (HasAvx512FSimd()) {
    AccumBf16RowAvx512(src, dst, n);
    return;
  }
#endif
  for (std::size_t i = 0; i < n; ++i) dst[i] += Bf16BitsToFloat(src[i]);
}

}  // namespace mbufo::core::npu
