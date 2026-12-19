#pragma once
// Portable CPU head GEMV: per-row symmetric int8 quantization of an FP32
// [vocab, hidden] head table. The GEMV is memory-bound (the whole table is
// streamed per token), so int8 cuts traffic 4x vs FP32 (1.24 GB -> 312 MB
// for a 151936x2048 head) with negligible argmax error. This is the portable
// fallback tier below the device fused lm_head kernel (NpuLmHeadOp): when no
// compiled kernel exists for a shape, or dispatch is unavailable (e.g.
// Windows MCDM), callers get the same speed class without touching the NPU.
//
// Build once (cached by callers), then Argmax (greedy) or Logits (sampling)
// per token. Thread-safe for concurrent reads after Build.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <mutex>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define MBUFO_ROWQ8_HAS_AVX2_RUNTIME 1
#endif

#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

struct RowQ8Head {
  std::vector<std::int8_t> data;  // [vocab, hidden]
  std::vector<float> scale;       // [vocab]
  std::size_t vocab{0};
  std::size_t hidden{0};
  const float* src_ptr{nullptr};
  bool ready{false};

  bool Build(const float* table, std::size_t vocab_, std::size_t hidden_) {
    if (table == nullptr || vocab_ == 0 || hidden_ == 0) return false;
    vocab = vocab_;
    hidden = hidden_;
    data.resize(vocab * hidden);
    scale.resize(vocab);
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = r0; r < r1; ++r) {
                const float* src = table + r * hidden;
                float amax = 0.0F;
                for (std::size_t d = 0; d < hidden; ++d) {
                  const float a = std::fabs(src[d]);
                  if (a > amax) amax = a;
                }
                const float sc = amax > 0.0F ? (amax / 127.0F) : 0.0F;
                const float inv = amax > 0.0F ? (127.0F / amax) : 0.0F;
                scale[r] = sc;
                std::int8_t* dst = data.data() + r * hidden;
                for (std::size_t d = 0; d < hidden; ++d) {
                  int v = static_cast<int>(std::lrintf(src[d] * inv));
                  dst[d] = static_cast<std::int8_t>(std::clamp(v, -127, 127));
                }
              }
            },
            512);
    src_ptr = table;
    ready = true;
    return true;
  }

  // Greedy argmax over all rows. Accumulation order matches the original
  // 4-way unrolled loop for hidden % 4 == 0 (the common case).
  [[nodiscard]] std::uint32_t Argmax(const float* x) const {
    if (!ready || x == nullptr) return 0;
    std::mutex mu;
    float best_val = -INFINITY;
    std::uint32_t best_idx = 0;
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              float lb = -INFINITY;
              std::uint32_t li = 0;
              for (std::size_t r = r0; r < r1; ++r) {
                const float val = DotRow(x, r);
                if (val > lb) {
                  lb = val;
                  li = std::uint32_t(r);
                }
              }
              std::lock_guard<std::mutex> lk(mu);
              if (lb > best_val || (lb == best_val && li < best_idx)) {
                best_val = lb;
                best_idx = li;
              }
            },
            512);
    return best_idx;
  }

  // Full logits row (sampling callers). out must hold `vocab` floats.
  void Logits(const float* x, float* out) const {
    if (!ready || x == nullptr || out == nullptr) return;
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = r0; r < r1; ++r) out[r] = DotRow(x, r);
            },
            512);
  }

 private:
#if defined(MBUFO_ROWQ8_HAS_AVX2_RUNTIME)
  __attribute__((target("avx512f,avx512bw,fma"))) static float DotRowAvx512(
      const float* x, const std::int8_t* w, std::size_t n) {
    // 32 elems/iter: int8 -> epi32 (zmm) -> ps -> FMA. The loop is
    // conversion-bound (Calibrated: ~312 MB/token traffic is not the limit
    // at ~57 GB/s; per-element cvt throughput is), so wider conversions win.
    __m512 acc = _mm512_setzero_ps();
    std::size_t d = 0;
    for (; d + 32 <= n; d += 32) {
      const __m512i lo =
          _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d)));
      const __m512i hi =
          _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d + 16)));
      acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + d), _mm512_cvtepi32_ps(lo), acc);
      acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + d + 16), _mm512_cvtepi32_ps(hi), acc);
    }
    for (; d + 16 <= n; d += 16) {
      const __m512i v =
          _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d)));
      acc = _mm512_fmadd_ps(_mm512_loadu_ps(x + d), _mm512_cvtepi32_ps(v), acc);
    }
    float val = _mm512_reduce_add_ps(acc);
    for (; d < n; ++d) val += x[d] * static_cast<float>(w[d]);
    return val;
  }
  static bool HasAvx512() {
    static const bool ok = __builtin_cpu_supports("avx512f") &&
                           __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("fma");
    return ok;
  }
  __attribute__((target("avx2,fma"))) static float DotRowAvx2(const float* x,
                                                              const std::int8_t* w,
                                                              std::size_t n) {
    __m256 acc = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 16 <= n; d += 16) {
      const __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d));
      const __m256i lo = _mm256_cvtepi8_epi32(wi);
      const __m256i hi = _mm256_cvtepi8_epi32(_mm_srli_si128(wi, 8));
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + d), _mm256_cvtepi32_ps(lo), acc);
      acc = _mm256_fmadd_ps(_mm256_loadu_ps(x + d + 8), _mm256_cvtepi32_ps(hi), acc);
    }
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float val = _mm_cvtss_f32(s);
    for (; d < n; ++d) val += x[d] * static_cast<float>(w[d]);
    return val;
  }
  static bool HasAvx2() {
    static const bool ok = __builtin_cpu_supports("avx2") &&
                           __builtin_cpu_supports("fma");
    return ok;
  }
#endif

  [[nodiscard]] float DotRow(const float* x, std::size_t r) const {
    const std::int8_t* w = data.data() + r * hidden;
#if defined(MBUFO_ROWQ8_HAS_AVX2_RUNTIME)
    if (HasAvx512()) return DotRowAvx512(x, w, hidden) * scale[r];
    if (HasAvx2()) return DotRowAvx2(x, w, hidden) * scale[r];
#endif
    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
    std::size_t d = 0;
    for (; d + 4 <= hidden; d += 4) {
      s0 += x[d] * static_cast<float>(w[d]);
      s1 += x[d + 1] * static_cast<float>(w[d + 1]);
      s2 += x[d + 2] * static_cast<float>(w[d + 2]);
      s3 += x[d + 3] * static_cast<float>(w[d + 3]);
    }
    float val = (s0 + s1) + (s2 + s3);
    for (; d < hidden; ++d) val += x[d] * static_cast<float>(w[d]);
    return val * scale[r];
  }
};

}  // namespace mbufo::core::npu
