#pragma once
// Shared host (CPU) LM-head quantization helper for the NPU servables.
//
// Positioning (tier order, fastest available device path always wins):
//   1. device fused lm_head kernel (NpuLmHeadOp, when a compiled xclbin
//      exists for the shape -- .55/Linux production path), else
//   2. this host int8 head (Windows default; also the portable fallback
//      everywhere), else
//   3. FP32 HeadLogits (A/B escape hatch).
// Never force this tier over an available device kernel; the decoder's
// LogitsTop1 already enforces that order, and runner-level users should
// keep the same discipline when a device tier appears for their shape.
//
// Interface contract (the head is consumed three ways):
//   - Argmax(x)          greedy decode (ASR / Whisper): top-1 token id.
//   - Logits(x, out)     full [vocab] logits (TTS sampling, D3 readout
//                        probabilities, logprobs): caller applies
//                        temperature / top_k / top_p / repetition penalty.
//   - TopK(x, k, ...)    top-k ids+values (beam / sampling shortcuts).
// `x` is the final-normed hidden row; the caller applies the final RMSNorm
// (all current callers do), matching the FP32 HeadLogits path exactly.
//
// Quantization modes:
//   - group_size == 0 (per-row, one scale per row): verified lossless-argmax
//     for greedy ASR/Whisper; cheapest scale traffic.
//   - group_size == 64/128 (one scale per row-segment): for paths sensitive
//     to the logit distribution (TTS sampling, D3 decision readout), where a
//     per-row outlier can crush small coordinates. Wiring a sensitive path
//     to a mode requires the logit-cosine / top-1-agreement check in
//     docs/WINDOWS_NPU_PORT.md (Backend policy) plus an end-to-end A/B.
//
// Memory policy: Build() quantizes a caller-owned FP32 table. For tied
// embeddings the caller may drop the FP32 table afterwards and serve token
// lookups via EmbedRow() (dequantizes a single row, ~free), leaving only
// the int8 copy resident. Instances are owned by the model State and built
// at model load -- no function-local statics -- so ejecting a model frees
// the copy with the instance.
//
// The GEMV is memory-bound (whole table streamed per token), so int8 cuts
// traffic 4x vs FP32 (1.24 GB -> 312 MB for a 151936x2048 head). Thread-safe
// for concurrent reads after Build.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <numeric>
#include <utility>
#include <vector>

#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#define MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME 1
#endif

#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::core::npu {

#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
/// Symmetric 8-bit codes of x[n] plus 128, for the unsigned side of VNNI.
/// Returns the largest magnitude, which is code 127.
__attribute__((target("avx512f,avx512bw"))) inline float QuantizeU8Row(
    const float* x, std::size_t n, std::uint8_t* out) {
  const auto mask = [n](std::size_t i) {
    return n - i >= 16 ? __mmask16(0xFFFF) : __mmask16((1U << (n - i)) - 1U);
  };
  __m512 top = _mm512_setzero_ps();
  for (std::size_t i = 0; i < n; i += 16)
    top = _mm512_max_ps(top,
                        _mm512_abs_ps(_mm512_maskz_loadu_ps(mask(i), x + i)));
  const float amax = _mm512_reduce_max_ps(top);
  const __m512 inv = _mm512_set1_ps(amax > 0.0F ? 127.0F / amax : 0.0F);
  const __m512i low = _mm512_set1_epi32(-127), high = _mm512_set1_epi32(127),
                zero = _mm512_set1_epi32(128);
  for (std::size_t i = 0; i < n; i += 16) {
    const __m512i v = _mm512_cvtps_epi32(
        _mm512_mul_ps(_mm512_maskz_loadu_ps(mask(i), x + i), inv));
    _mm512_mask_cvtepi32_storeu_epi8(
        out + i, mask(i),
        _mm512_add_epi32(_mm512_min_epi32(_mm512_max_epi32(v, low), high),
                         zero));
  }
  return amax;
}

/// Dot products of one row of codes with four weight rows [4, n] that follow
/// each other. The codes are read once and the sums are added up together.
__attribute__((target("avx512f,avx512bw,avx512vnni"))) inline void Dot4Vnni(
    const std::uint8_t* x, const std::int8_t* w, std::size_t n,
    std::int32_t out[4]) {
  __m512i a[4], b[4];
  for (int r = 0; r < 4; ++r)
    a[r] = b[r] = _mm512_setzero_si512();
  std::size_t i = 0;
  for (; i + 128 <= n; i += 128) {
    const __m512i x0 = _mm512_loadu_si512(x + i);
    const __m512i x1 = _mm512_loadu_si512(x + i + 64);
    for (int r = 0; r < 4; ++r) {
      const std::int8_t* row = w + std::size_t(r) * n + i;
      a[r] = _mm512_dpbusd_epi32(a[r], x0, _mm512_loadu_si512(row));
      b[r] = _mm512_dpbusd_epi32(b[r], x1, _mm512_loadu_si512(row + 64));
    }
  }
  __m128i q[4];
  for (int r = 0; r < 4; ++r) {
    const __m512i s = _mm512_add_epi32(a[r], b[r]);
    const __m256i h = _mm256_add_epi32(_mm512_castsi512_si256(s),
                                       _mm512_extracti64x4_epi64(s, 1));
    q[r] = _mm_add_epi32(_mm256_castsi256_si128(h),
                         _mm256_extracti128_si256(h, 1));
  }
  _mm_storeu_si128(
      reinterpret_cast<__m128i*>(out),
      _mm_hadd_epi32(_mm_hadd_epi32(q[0], q[1]), _mm_hadd_epi32(q[2], q[3])));
  for (; i < n; ++i)
    for (int r = 0; r < 4; ++r)
      out[r] += std::int32_t(x[i]) * w[std::size_t(r) * n + i];
}
#endif

struct HostLmHead {
  std::vector<std::int8_t> data;  // [vocab, hidden]
  std::vector<float> scale;       // [vocab, ngroups]; ngroups==1 in row mode
  std::vector<std::int32_t> row_sum;  // [vocab] in per-row mode for AVX-512 VNNI
  std::size_t vocab{0};
  std::size_t hidden{0};
  std::size_t group_size{0};  // 0 = per-row; else dims per scale
  std::size_t ngroups{1};
  const float* src_ptr{nullptr};
  bool ready{false};

  // group_size: 0 = per-row scale; >0 = one scale per group_size dims.
  bool Build(const float* table, std::size_t vocab_, std::size_t hidden_,
             std::size_t group_size_ = 0) {
    if (table == nullptr || vocab_ == 0 || hidden_ == 0) return false;
    vocab = vocab_;
    hidden = hidden_;
    group_size = group_size_;
    ngroups = group_size_ == 0 ? 1 : (hidden_ + group_size_ - 1) / group_size_;
    data.resize(vocab * hidden);
    scale.assign(vocab * ngroups, 0.0F);
    if (ngroups == 1) row_sum.assign(vocab, 0);
    else row_sum.clear();
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = r0; r < r1; ++r) {
                const float* src = table + r * hidden;
                std::int8_t* dst = data.data() + r * hidden;
                for (std::size_t g = 0; g < ngroups; ++g) {
                  const std::size_t d0 = g * group_size_;
                  const std::size_t d1 =
                      group_size_ == 0 ? hidden
                                       : std::min(hidden, d0 + group_size_);
                  float amax = 0.0F;
                  for (std::size_t d = d0; d < d1; ++d) {
                    const float a = std::fabs(src[d]);
                    if (a > amax) amax = a;
                  }
                  scale[r * ngroups + g] = amax > 0.0F ? (amax / 127.0F) : 0.0F;
                  const float inv = amax > 0.0F ? (127.0F / amax) : 0.0F;
                  std::int32_t rsum = 0;
                  for (std::size_t d = d0; d < d1; ++d) {
                    int v = static_cast<int>(std::lrintf(src[d] * inv));
                    const std::int8_t qv = static_cast<std::int8_t>(std::clamp(v, -127, 127));
                    dst[d] = qv;
                    rsum += qv;
                  }
                  if (ngroups == 1) row_sum[r] = rsum;
                }
              }
            },
            512);
    src_ptr = table;
    ready = true;
    return true;
  }

  // Greedy argmax over all rows.
  [[nodiscard]] std::uint32_t Argmax(const float* x, std::size_t limit = 0) const {
    std::uint32_t best = 0;
    ArgmaxRows(x, 1, &best, limit);
    return best;
  }

  // The same for `rows` hidden rows [rows, hidden], reading the table once.
  void ArgmaxRows(const float* x, std::size_t rows, std::uint32_t* out,
                  std::size_t limit = 0) const {
    std::fill_n(out, rows, 0U);
    if (!ready || x == nullptr)
      return;
    const std::size_t V = (limit > 0 && limit < vocab) ? limit : vocab;
    std::vector<std::uint8_t> xu;
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
    if (ngroups == 1 && hidden >= 64 && row_sum.size() == vocab && HasAvx512Vnni()) {
      xu.resize(rows * hidden);
      for (std::size_t m = 0; m < rows; ++m)
        (void)QuantizeU8Row(x + m * hidden, hidden, xu.data() + m * hidden);
    }
#endif
    std::mutex mu;
    std::vector<float> best(rows, -INFINITY);
    PoolFor(
        V,
        [&](std::size_t r0, std::size_t r1) {
          std::vector<float> lb(rows, -INFINITY);
          std::vector<std::uint32_t> li(rows, 0U);
          std::size_t r = r0;
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
          for (; !xu.empty() && r + 4 <= r1; r += 4)
            for (std::size_t m = 0; m < rows; ++m) {
              std::int32_t dot[4];
              Dot4Vnni(xu.data() + m * hidden, data.data() + r * hidden, hidden,
                       dot);
              for (std::size_t i = 0; i < 4; ++i) {
                const float val =
                    float(dot[i] - 128 * row_sum[r + i]) * scale[r + i];
                if (val > lb[m]) {
                  lb[m] = val;
                  li[m] = std::uint32_t(r + i);
                }
              }
            }
#endif
          for (; r < r1; ++r) {
            for (std::size_t m = 0; m < rows; ++m) {
              float val = 0.0F;
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
              if (!xu.empty())
                val = static_cast<float>(DotVnniAvx512(
                          xu.data() + m * hidden, data.data() + r * hidden,
                          128 * row_sum[r], hidden)) *
                      scale[r];
              else
#endif
                val = DotRow(x + m * hidden, r);
              if (val > lb[m]) {
                lb[m] = val;
                li[m] = std::uint32_t(r);
              }
            }
          }
          std::lock_guard<std::mutex> lk(mu);
          for (std::size_t m = 0; m < rows; ++m)
            if (lb[m] > best[m] || (lb[m] == best[m] && li[m] < out[m])) {
              best[m] = lb[m];
              out[m] = li[m];
            }
        },
        512);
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

  // Top-k ids + logit values, descending (ties: lower id first).
  void TopK(const float* x, std::size_t k,
            std::vector<std::uint32_t>* ids, std::vector<float>* vals) const {
    ids->clear();
    vals->clear();
    if (!ready || x == nullptr || k == 0) return;
    k = std::min(k, vocab);
    std::vector<float> logits(vocab);
    Logits(x, logits.data());
    std::vector<std::uint32_t> idx(vocab);
    std::iota(idx.begin(), idx.end(), 0U);
    const auto better = [&](std::uint32_t a, std::uint32_t b) {
      return logits[a] > logits[b] || (logits[a] == logits[b] && a < b);
    };
    if (k < vocab) {
      std::nth_element(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k),
                       idx.end(), better);
    }
    std::sort(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k), better);
    ids->assign(idx.begin(), idx.begin() + static_cast<std::ptrdiff_t>(k));
    vals->resize(k);
    for (std::size_t i = 0; i < k; ++i) (*vals)[i] = logits[(*ids)[i]];
  }

  // Dequantized tied-embedding row lookup (single row, ~free). out holds
  // `hidden` floats. Lets tied callers drop the FP32 table after Build.
  void EmbedRow(std::size_t id, float* out) const {
    if (!ready || id >= vocab || out == nullptr) return;
    const std::int8_t* w = data.data() + id * hidden;
    if (ngroups == 1) {
      const float sc = scale[id];
      for (std::size_t d = 0; d < hidden; ++d) out[d] = static_cast<float>(w[d]) * sc;
      return;
    }
    for (std::size_t d = 0; d < hidden; ++d) {
      out[d] = static_cast<float>(w[d]) * scale[id * ngroups + d / group_size];
    }
  }

  [[nodiscard]] std::size_t BytesResident() const {
    return data.size() + scale.size() * sizeof(float);
  }

 private:
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
  __attribute__((target("avx512f,avx512bw,fma"))) static float DotSegAvx512(
      const float* x, const std::int8_t* w, std::size_t n) {
    // 32 elems/iter: int8 -> epi32 (zmm) -> ps -> FMA. The loop is
    // conversion-bound (Calibrated: ~312 MB/token traffic is not the limit
    // at ~57 GB/s; per-element cvt throughput is), so wider conversions win.
    __m512 acc0 = _mm512_setzero_ps();
    __m512 acc1 = _mm512_setzero_ps();
    __m512 acc2 = _mm512_setzero_ps();
    __m512 acc3 = _mm512_setzero_ps();
    std::size_t d = 0;
    for (; d + 64 <= n; d += 64) {
      const __m512i i0 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d)));
      const __m512i i1 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d + 16)));
      const __m512i i2 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d + 32)));
      const __m512i i3 = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d + 48)));
      acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + d), _mm512_cvtepi32_ps(i0), acc0);
      acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x + d + 16), _mm512_cvtepi32_ps(i1), acc1);
      acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(x + d + 32), _mm512_cvtepi32_ps(i2), acc2);
      acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(x + d + 48), _mm512_cvtepi32_ps(i3), acc3);
    }
    for (; d + 32 <= n; d += 32) {
      const __m512i lo = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d)));
      const __m512i hi = _mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d + 16)));
      acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(x + d), _mm512_cvtepi32_ps(lo), acc0);
      acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(x + d + 16), _mm512_cvtepi32_ps(hi), acc1);
    }
    __m512 acc = _mm512_add_ps(_mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3));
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
  static bool HasAvx512Vnni() {
    static const bool ok = __builtin_cpu_supports("avx512f") &&
                           __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vnni") &&
                           std::getenv("MBUFO_HOSTLMHEAD_NO_VNNI") == nullptr;
    return ok;
  }
  __attribute__((target("avx512f,avx512bw,avx512vnni"))) static std::int32_t DotVnniAvx512(
      const std::uint8_t* xu, const std::int8_t* w, std::int32_t zero_corr, std::size_t n) {
    __m512i a0 = _mm512_setzero_si512();
    __m512i a1 = _mm512_setzero_si512();
    std::size_t d = 0;
    for (; d + 128 <= n; d += 128) {
      a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(xu + d), _mm512_loadu_si512(w + d));
      a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(xu + d + 64), _mm512_loadu_si512(w + d + 64));
    }
    for (; d + 64 <= n; d += 64) {
      a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(xu + d), _mm512_loadu_si512(w + d));
    }
    std::int32_t acc = _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
    for (; d < n; ++d) {
      acc += static_cast<std::int32_t>(xu[d]) * static_cast<std::int32_t>(w[d]);
    }
    return acc - zero_corr;
  }
  __attribute__((target("avx2,fma"))) static float DotSegAvx2(const float* x,
                                                              const std::int8_t* w,
                                                              std::size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    std::size_t d = 0;
    for (; d + 16 <= n; d += 16) {
      const __m128i wi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w + d));
      const __m256i lo = _mm256_cvtepi8_epi32(wi);
      const __m256i hi = _mm256_cvtepi8_epi32(_mm_srli_si128(wi, 8));
      acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(x + d), _mm256_cvtepi32_ps(lo), acc0);
      acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(x + d + 8), _mm256_cvtepi32_ps(hi), acc1);
    }
    __m256 acc = _mm256_add_ps(acc0, acc1);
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

  [[nodiscard]] static float DotSeg(const float* x, const std::int8_t* w,
                                    std::size_t n) {
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
    if (HasAvx512()) return DotSegAvx512(x, w, n);
    if (HasAvx2()) return DotSegAvx2(x, w, n);
#endif
    float s0 = 0.0F, s1 = 0.0F, s2 = 0.0F, s3 = 0.0F;
    std::size_t d = 0;
    for (; d + 4 <= n; d += 4) {
      s0 += x[d] * static_cast<float>(w[d]);
      s1 += x[d + 1] * static_cast<float>(w[d + 1]);
      s2 += x[d + 2] * static_cast<float>(w[d + 2]);
      s3 += x[d + 3] * static_cast<float>(w[d + 3]);
    }
    float val = (s0 + s1) + (s2 + s3);
    for (; d < n; ++d) val += x[d] * static_cast<float>(w[d]);
    return val;
  }

  [[nodiscard]] float DotRow(const float* x, std::size_t r) const {
    const std::int8_t* w = data.data() + r * hidden;
    if (ngroups == 1) return DotSeg(x, w, hidden) * scale[r];
    float val = 0.0F;
    for (std::size_t g = 0; g < ngroups; ++g) {
      const std::size_t d0 = g * group_size;
      const std::size_t len = std::min(group_size, hidden - d0);
      val += DotSeg(x + d0, w + d0, len) * scale[r * ngroups + g];
    }
    return val;
  }
};


// Group-wise (G=64) symmetric 4-bit host LM head using unsigned nibble + 8
// packing and AVX-512 VNNI dpbusd (129+ GB/s on Strix Halo Zen 5).
// Layout per 64-element group (32 bytes): low nibble = w[0..31]+8, high nibble = w[32..63]+8.
struct HostLmHeadQ4 {
  static constexpr std::size_t kGroup = 64;
  std::vector<std::uint8_t> data;   // [vocab, hidden/2]
  std::vector<std::uint16_t> scale; // [vocab, hidden/64] bf16
  std::size_t vocab{0};
  std::size_t hidden{0};
  std::size_t ngroups{0};
  bool ready{false};

  static inline float Bf16ToF32(std::uint16_t b) {
    const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
  }
  static inline std::uint16_t F32ToBf16(float f) {
    std::uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16U) & 1U)) >> 16U);
  }

  bool Build(const float* table, std::size_t vocab_, std::size_t hidden_) {
    if (table == nullptr || vocab_ == 0 || hidden_ == 0 || (hidden_ % kGroup) != 0) {
      return false;
    }
    vocab = vocab_;
    hidden = hidden_;
    ngroups = hidden_ / kGroup;
    data.resize(vocab * (hidden / 2));
    scale.resize(vocab * ngroups);
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = r0; r < r1; ++r) {
                const float* src = table + r * hidden;
                std::uint8_t* dst = data.data() + r * (hidden / 2);
                std::uint16_t* sc = scale.data() + r * ngroups;
                for (std::size_t g = 0; g < ngroups; ++g) {
                  const float* wg = src + g * kGroup;
                  float amax = 0.0F;
                  for (std::size_t d = 0; d < kGroup; ++d) {
                    const float a = std::fabs(wg[d]);
                    if (a > amax) amax = a;
                  }
                  const float sf = amax > 0.0F ? (amax / 7.0F) : 0.0F;
                  sc[g] = F32ToBf16(sf);
                  const float inv = amax > 0.0F ? (7.0F / amax) : 0.0F;
                  std::uint8_t* dg = dst + g * 32;
                  for (std::size_t d = 0; d < 32; ++d) {
                    const int q0 = std::clamp(static_cast<int>(std::lrintf(wg[d] * inv)), -7, 7) + 8;
                    const int q1 = std::clamp(static_cast<int>(std::lrintf(wg[d + 32] * inv)), -7, 7) + 8;
                    dg[d] = static_cast<std::uint8_t>(q0 | (q1 << 4));
                  }
                }
              }
            },
            512);
    ready = true;
    return true;
  }

#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
  static bool HasAvx512Vnni() {
    static const bool ok = __builtin_cpu_supports("avx512f") &&
                           __builtin_cpu_supports("avx512bw") &&
                           __builtin_cpu_supports("avx512vnni") &&
                           std::getenv("MBUFO_HOSTLMHEAD_NO_VNNI") == nullptr;
    return ok;
  }
  __attribute__((target("avx512f,avx512bw,avx512vnni,fma")))
  static float RowDotQ4VnniAvx512(const std::uint8_t* pw,
                                  const std::uint16_t* sc,
                                  const std::int8_t* xs,
                                  const float* xsum8,
                                  std::size_t ngroups) {
    const __m256i mask0f = _mm256_set1_epi8(0x0F);
    __m512 acc = _mm512_setzero_ps();
    float corr = 0.0F;
    for (std::size_t g = 0; g < ngroups; ++g) {
      const float sg = Bf16ToF32(sc[g]);
      const __m256i raw = _mm256_loadu_si256(
          reinterpret_cast<const __m256i*>(pw + g * 32));
      const __m512i w64 = _mm512_inserti64x4(
          _mm512_castsi256_si512(_mm256_and_si256(raw, mask0f)),
          _mm256_and_si256(_mm256_srli_epi16(raw, 4), mask0f), 1);
      const __m512i xv = _mm512_loadu_si512(xs + g * kGroup);
      const __m512i dot =
          _mm512_dpbusd_epi32(_mm512_setzero_si512(), w64, xv);
      acc = _mm512_fmadd_ps(_mm512_cvtepi32_ps(dot), _mm512_set1_ps(sg), acc);
      corr += xsum8[g] * sg;
    }
    return _mm512_reduce_add_ps(acc) - corr;
  }
  std::uint32_t ArgmaxVnniAvx512(const std::int8_t* xs, const float* xsum8) const {
    std::mutex mu;
    float best_val = -INFINITY;
    std::uint32_t best_idx = 0;
    const std::size_t row_bytes = hidden / 2;
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              float lb = -INFINITY;
              std::uint32_t li = 0;
              for (std::size_t r = r0; r < r1; ++r) {
                const float val = RowDotQ4VnniAvx512(
                    data.data() + r * row_bytes,
                    scale.data() + r * ngroups, xs, xsum8, ngroups);
                if (val > lb) {
                  lb = val;
                  li = static_cast<std::uint32_t>(r);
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
#endif

  [[nodiscard]] std::uint32_t Argmax(const float* x) const {
    if (!ready || x == nullptr) return 0;
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
    if (HasAvx512Vnni()) {
      float amax = 0.0F;
      for (std::size_t d = 0; d < hidden; ++d) {
        const float a = std::fabs(x[d]);
        if (a > amax) amax = a;
      }
      if (amax > 0.0F) {
        const float x_inv = 127.0F / amax;
        alignas(64) std::int8_t xs_buf[8192];
        std::vector<std::int8_t> xs_vec;
        std::int8_t* xs = xs_buf;
        if (hidden > sizeof(xs_buf)) {
          xs_vec.resize(hidden);
          xs = xs_vec.data();
        }
        float xsum8_buf[128];
        std::vector<float> xsum8_vec;
        float* xsum8 = xsum8_buf;
        if (ngroups > 128) {
          xsum8_vec.resize(ngroups);
          xsum8 = xsum8_vec.data();
        }
        for (std::size_t g = 0; g < ngroups; ++g) {
          std::int32_t sum = 0;
          for (std::size_t d = 0; d < kGroup; ++d) {
            const std::size_t idx = g * kGroup + d;
            const std::int8_t q = static_cast<std::int8_t>(
                std::clamp(static_cast<int>(std::lrintf(x[idx] * x_inv)), -127, 127));
            xs[idx] = q;
            sum += q;
          }
          xsum8[g] = static_cast<float>(8 * sum);
        }
        return ArgmaxVnniAvx512(xs, xsum8);
      }
    }
#endif
    std::mutex mu;
    float best_val = -INFINITY;
    std::uint32_t best_idx = 0;
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              float lb = -INFINITY;
              std::uint32_t li = 0;
              const std::size_t row_bytes = hidden / 2;
              for (std::size_t r = r0; r < r1; ++r) {
                const std::uint8_t* pw = data.data() + r * row_bytes;
                const std::uint16_t* sc = scale.data() + r * ngroups;
                float val = 0.0F;
                for (std::size_t g = 0; g < ngroups; ++g) {
                  const float s = Bf16ToF32(sc[g]);
                  const std::uint8_t* pg = pw + g * 32;
                  const float* xg = x + g * kGroup;
                  float gs = 0.0F;
                  for (std::size_t d = 0; d < 32; ++d) {
                    gs += static_cast<float>(int(pg[d] & 0x0FU) - 8) * xg[d];
                    gs += static_cast<float>(int(pg[d] >> 4U) - 8) * xg[d + 32];
                  }
                  val += gs * s;
                }
                if (val > lb) {
                  lb = val;
                  li = static_cast<std::uint32_t>(r);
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

  [[nodiscard]] std::size_t BytesResident() const {
    return data.size() + scale.size() * sizeof(std::uint16_t);
  }

  /// Writes full [vocab] unscaled logits for sampling / JSON constraints.
  /// Reuses the exact AVX-512 VNNI path when available and rescales by
  /// `amax / 127.0F` so temperature / softmax match the FP32 scale.
  void Logits(const float* x, float* out) const {
    if (!ready || x == nullptr || out == nullptr) return;
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
    if (HasAvx512Vnni()) {
      float amax = 0.0F;
      for (std::size_t d = 0; d < hidden; ++d) {
        const float a = std::fabs(x[d]);
        if (a > amax) amax = a;
      }
      if (amax == 0.0F) {
        std::fill_n(out, vocab, 0.0F);
        return;
      }
      const float x_scale = amax / 127.0F;
      const float x_inv = 127.0F / amax;
      alignas(64) std::int8_t xs_buf[8192];
      std::vector<std::int8_t> xs_vec;
      std::int8_t* xs = xs_buf;
      if (hidden > sizeof(xs_buf)) {
        xs_vec.resize(hidden);
        xs = xs_vec.data();
      }
      float xsum8_buf[128];
      std::vector<float> xsum8_vec;
      float* xsum8 = xsum8_buf;
      if (ngroups > 128) {
        xsum8_vec.resize(ngroups);
        xsum8 = xsum8_vec.data();
      }
      for (std::size_t g = 0; g < ngroups; ++g) {
        std::int32_t sum = 0;
        for (std::size_t d = 0; d < kGroup; ++d) {
          const std::size_t idx = g * kGroup + d;
          const std::int8_t q = static_cast<std::int8_t>(
              std::clamp(static_cast<int>(std::lrintf(x[idx] * x_inv)), -127, 127));
          xs[idx] = q;
          sum += q;
        }
        xsum8[g] = static_cast<float>(8 * sum);
      }
      const std::size_t row_bytes = hidden / 2;
      PoolFor(vocab,
              [&](std::size_t r0, std::size_t r1) {
                for (std::size_t r = r0; r < r1; ++r) {
                  out[r] = RowDotQ4VnniAvx512(
                               data.data() + r * row_bytes,
                               scale.data() + r * ngroups, xs, xsum8, ngroups) *
                           x_scale;
                }
              },
              512);
      return;
    }
#endif
    const std::size_t row_bytes = hidden / 2;
    PoolFor(vocab,
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = r0; r < r1; ++r) {
                const std::uint8_t* pw = data.data() + r * row_bytes;
                const std::uint16_t* sc = scale.data() + r * ngroups;
                float val = 0.0F;
                for (std::size_t g = 0; g < ngroups; ++g) {
                  const float s = Bf16ToF32(sc[g]);
                  const std::uint8_t* pg = pw + g * 32;
                  const float* xg = x + g * kGroup;
                  float gs = 0.0F;
                  for (std::size_t d = 0; d < 32; ++d) {
                    gs += static_cast<float>(int(pg[d] & 0x0FU) - 8) * xg[d];
                    gs += static_cast<float>(int(pg[d] >> 4U) - 8) * xg[d + 32];
                  }
                  val += gs * s;
                }
                out[r] = val;
              }
            },
            512);
  }
};


// Shared per-row symmetric int8 matrix + AVX-512 VNNI dpbusd MatVec helper
// for small memory-bound CPU decode layers (e.g. Whisper 4L decoder).
struct HostQ8Mat {
  std::vector<std::int8_t> w;
  std::vector<float> scale;
  std::vector<std::int32_t> row_sum;
  std::size_t N{0}, K{0};
  bool ready{false};
  void Set(const std::vector<float>& f, std::size_t n, std::size_t k) {
    N = n;
    K = k;
    w.resize(n * k);
    scale.resize(n);
    row_sum.resize(n);
    PoolFor(n, [&](std::size_t r0, std::size_t r1) {
      for (std::size_t r = r0; r < r1; ++r) {
        const float* sr = f.data() + r * k;
        std::int8_t* dr = w.data() + r * k;
        float am = 0.0F;
        for (std::size_t i = 0; i < k; ++i) am = std::max(am, std::fabs(sr[i]));
        scale[r] = am > 0.0F ? (am / 127.0F) : 0.0F;
        const float inv = am > 0.0F ? (127.0F / am) : 0.0F;
        std::int32_t rsum = 0;
        for (std::size_t i = 0; i < k; ++i) {
          const auto q = static_cast<std::int8_t>(
              std::clamp(static_cast<int>(std::lrintf(sr[i] * inv)), -127, 127));
          dr[i] = q;
          rsum += q;
        }
        row_sum[r] = rsum;
      }
    }, 64);
    ready = true;
  }
};

#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
__attribute__((target("avx512f,avx512bw,avx512vnni")))
inline std::int32_t HostQ8DotVnni(const std::uint8_t* xu, const std::int8_t* w,
                                  std::int32_t zero_corr, std::size_t K) {
  __m512i a0 = _mm512_setzero_si512(), a1 = _mm512_setzero_si512();
  std::size_t k = 0;
  for (; k + 128 <= K; k += 128) {
    a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(xu + k),
                             _mm512_loadu_si512(w + k));
    a1 = _mm512_dpbusd_epi32(a1, _mm512_loadu_si512(xu + k + 64),
                             _mm512_loadu_si512(w + k + 64));
  }
  for (; k + 64 <= K; k += 64) {
    a0 = _mm512_dpbusd_epi32(a0, _mm512_loadu_si512(xu + k),
                             _mm512_loadu_si512(w + k));
  }
  std::int32_t acc = _mm512_reduce_add_epi32(_mm512_add_epi32(a0, a1));
  for (; k < K; ++k) acc += static_cast<std::int32_t>(xu[k]) * static_cast<std::int32_t>(w[k]);
  return acc - zero_corr;
}
#endif

inline void MatVecQ8(const HostQ8Mat& M, const float* x, const float* bias, float* y) {
  float am = 0.0F;
  for (std::size_t i = 0; i < M.K; ++i) am = std::max(am, std::fabs(x[i]));
  if (am == 0.0F) {
    for (std::size_t n = 0; n < M.N; ++n) y[n] = bias != nullptr ? bias[n] : 0.0F;
    return;
  }
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
  static const bool has_vnni = __builtin_cpu_supports("avx512f") &&
                               __builtin_cpu_supports("avx512bw") &&
                               __builtin_cpu_supports("avx512vnni") &&
                               std::getenv("MBUFO_HOSTLMHEAD_NO_VNNI") == nullptr;
  if (has_vnni) {
    const float xinv = 127.0F / am;
    const float unscale = 1.0F / xinv;
    alignas(64) std::uint8_t xu_buf[8192];
    std::vector<std::uint8_t> xu_vec;
    std::uint8_t* xu = xu_buf;
    if (M.K > sizeof(xu_buf)) {
      xu_vec.resize(M.K);
      xu = xu_vec.data();
    }
    (void)QuantizeU8Row(x, M.K, xu);
    PoolFor(
        M.N,
        [&](std::size_t n0, std::size_t n1) {
          const auto put = [&](std::size_t n, std::int32_t dot) {
            y[n] = static_cast<float>(dot) * M.scale[n] * unscale +
                   (bias != nullptr ? bias[n] : 0.0F);
          };
          std::size_t n = n0;
          for (; n + 4 <= n1; n += 4) {
            std::int32_t dot[4];
            Dot4Vnni(xu, M.w.data() + n * M.K, M.K, dot);
            for (std::size_t i = 0; i < 4; ++i)
              put(n + i, dot[i] - 128 * M.row_sum[n + i]);
          }
          for (; n < n1; ++n)
            put(n, HostQ8DotVnni(xu, M.w.data() + n * M.K, 128 * M.row_sum[n],
                                 M.K));
        },
        128);
    return;
  }
#endif
  PoolFor(M.N, [&](std::size_t n0, std::size_t n1) {
    for (std::size_t n = n0; n < n1; ++n) {
      const std::int8_t* wr = M.w.data() + n * M.K;
      float s = 0.0F;
      for (std::size_t i = 0; i < M.K; ++i) s += x[i] * static_cast<float>(wr[i]);
      y[n] = s * M.scale[n] + (bias != nullptr ? bias[n] : 0.0F);
    }
  }, 128);
}

/// y[m, N] = x[m, K] @ M^T for a few rows, reading the weights once.
inline void MatMulQ8(const HostQ8Mat& M, const float* x, std::size_t m,
                     float* y) {
#if defined(MBUFO_HOSTLMHEAD_HAS_AVX2_RUNTIME)
  static const bool has_vnni =
      __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
      __builtin_cpu_supports("avx512vnni") &&
      std::getenv("MBUFO_HOSTLMHEAD_NO_VNNI") == nullptr;
  if (has_vnni) {
    std::vector<std::uint8_t> xu(m * M.K);
    std::vector<float> unscale(m);
    for (std::size_t r = 0; r < m; ++r)
      unscale[r] =
          QuantizeU8Row(x + r * M.K, M.K, xu.data() + r * M.K) / 127.0F;
    PoolFor(
        M.N,
        [&](std::size_t n0, std::size_t n1) {
          std::size_t n = n0;
          for (; n + 4 <= n1; n += 4)
            for (std::size_t r = 0; r < m; ++r) {
              std::int32_t dot[4];
              Dot4Vnni(xu.data() + r * M.K, M.w.data() + n * M.K, M.K, dot);
              for (std::size_t i = 0; i < 4; ++i)
                y[r * M.N + n + i] =
                    static_cast<float>(dot[i] - 128 * M.row_sum[n + i]) *
                    M.scale[n + i] * unscale[r];
            }
          for (; n < n1; ++n)
            for (std::size_t r = 0; r < m; ++r)
              y[r * M.N + n] = static_cast<float>(HostQ8DotVnni(
                                   xu.data() + r * M.K, M.w.data() + n * M.K,
                                   128 * M.row_sum[n], M.K)) *
                               M.scale[n] * unscale[r];
        },
        64);
    return;
  }
#endif
  for (std::size_t r = 0; r < m; ++r)
    MatVecQ8(M, x + r * M.K, nullptr, y + r * M.N);
}

// Debug-only: append a normed hidden row to the MBUFO_HEAD_DUMP binary
// file (records: uint32 tag, uint32 hidden, float[hidden]). No-op unless
// the env var names a path. Feeds the offline logit cosine / top-1
// agreement checks that gate group-wise wiring (docs/WINDOWS_NPU_PORT.md).
// Tags: 0x2000 talker codec head, 0x1000+head predictor heads.
inline void HostLmHeadDumpHidden(std::uint32_t tag, const float* x,
                                 std::size_t hidden) {
  static const char* path = std::getenv("MBUFO_HEAD_DUMP");
  if (path == nullptr || path[0] == '\0' || x == nullptr) return;
  static std::mutex mu;
  static FILE* f = nullptr;
  static std::size_t rows = 0;
  std::lock_guard<std::mutex> lk(mu);
  if (rows >= 200000) return;
  if (f == nullptr) f = std::fopen(path, "ab");
  if (f == nullptr) return;
  const std::uint32_t h = static_cast<std::uint32_t>(hidden);
  std::fwrite(&tag, sizeof(tag), 1, f);
  std::fwrite(&h, sizeof(h), 1, f);
  std::fwrite(x, sizeof(float), hidden, f);
  if (++rows % 64 == 0) std::fflush(f);
}

}  // namespace mbufo::core::npu
