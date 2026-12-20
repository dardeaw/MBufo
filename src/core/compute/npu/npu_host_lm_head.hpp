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

struct HostLmHead {
  std::vector<std::int8_t> data;  // [vocab, hidden]
  std::vector<float> scale;       // [vocab, ngroups]; ngroups==1 in row mode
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
                  for (std::size_t d = d0; d < d1; ++d) {
                    int v = static_cast<int>(std::lrintf(src[d] * inv));
                    dst[d] = static_cast<std::int8_t>(std::clamp(v, -127, 127));
                  }
                }
              }
            },
            512);
    src_ptr = table;
    ready = true;
    return true;
  }

  // Greedy argmax over all rows.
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
  __attribute__((target("avx2,fma"))) static float DotSegAvx2(const float* x,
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
