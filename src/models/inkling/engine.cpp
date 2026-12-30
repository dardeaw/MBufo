#include "src/models/inkling/engine.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#endif
#include <optional>
#include <thread>
#include <utility>
#include <vector>

#include "src/core/compute/gemm/gemm.hpp"
#if defined(MBUFO_ENABLE_NPU)
#if defined(MBUFO_NPU_MIKE_XRT)
#include "src/core/compute/npu/fusion_expert_offload.hpp"
#include "src/core/compute/npu/fusion_xrt_backend.hpp"
#endif
#include <mutex>
#include <span>
#include <unordered_map>
#endif
#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/engine/attention_contract.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/core/platform/prefault.hpp"
#include "src/core/quant/ggml_dequant.hpp"
#include "src/core/quant/parallel.hpp"
#include "src/models/inkling/kernels/kernels.hpp"
#include "src/models/inkling/stream_wait.hpp"

namespace blocked_kv = ::mbufo::core::compute::blocked_kv;

namespace mbufo::models::inkling {

struct LayerWeights;
bool UsesF16Stream(const LayerWeights& lw, bool is_global, std::uint32_t n);
namespace {
// Anonymous RW host copy backing (mmap on POSIX, VirtualAlloc on Windows).
// Returns nullptr on failure; AnonFree releases either allocation kind.
#if defined(_WIN32)
inline void* AnonAlloc(std::size_t bytes) {
  return VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
}
inline void AnonFree(void* pointer, std::size_t) noexcept {
  if (pointer != nullptr) (void)VirtualFree(pointer, 0, MEM_RELEASE);
}
#else
inline void* AnonAlloc(std::size_t bytes) {
  void* pointer = mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  return pointer == MAP_FAILED ? nullptr : pointer;
}
inline void AnonFree(void* pointer, std::size_t bytes) noexcept {
  if (pointer != nullptr) (void)munmap(pointer, bytes);
}
#endif

constexpr std::uint32_t kChunk = 2048;              // mirrors Session::kChunk

// Splits what is left of a prompt into equal chunks. A short tail would fall
// below the batch sizes the NPU matmuls need.
inline std::uint32_t PrefillChunkSize(std::uint32_t remaining) {
  const std::uint32_t count = (remaining + kChunk - 1U) / kChunk;
  return count <= 1U ? remaining : (remaining + count - 1U) / count;
}
constexpr float kAttnScale = 0.08838834764831845F;  // 1/sqrt(128)
constexpr float kResAttnScale = 0.02083333333333333F;  // 1/sqrt(2304), documented choice
constexpr float kQkClip = 22.627416610717773F;
constexpr float kRelClip = 8.0F;
constexpr float kInvSqrt5 = 0.4472135954999579F;
constexpr float kInvSqrt9 = 0.3333333333333333F;

bool Check(hipError_t err, std::string* error_msg, const char* what) {
  if (err == hipSuccess) return true;
  if (error_msg != nullptr && error_msg->empty()) {
    *error_msg = std::string("inkling HIP failure in ") + what + ": " +
                 hipGetErrorString(err);
  }
  return false;
}


inline bool InklingDebugEnabled() {
  static int cached = -1;
  if (cached < 0) {
    const char* e = std::getenv("MBUFO_INKLING_DEBUG");
    cached = (e != nullptr && e[0] == '1') ? 1 : 0;
  }
  return cached == 1;
}

inline void CheckFinite(const char* name, const float* dev_ptr,
                        std::size_t n_elems, hipStream_t stream) {
  if (!InklingDebugEnabled()) return;
  if (dev_ptr == nullptr || n_elems == 0) {
    fprintf(stderr, "[inkling-dbg] %s: null/empty\n", name);
    fflush(stderr);
    return;
  }
  (void)hipStreamSynchronize(stream);
  const std::size_t m = n_elems < 512 ? n_elems : 512;
  std::vector<float> h(m);
  if (hipMemcpy(h.data(), dev_ptr, m * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    fprintf(stderr, "[inkling-dbg] %s: copy fail\n", name);
    fflush(stderr);
    return;
  }
  std::size_t nan = 0, inf = 0;
  float mn = h[0], mx = h[0];
  for (std::size_t i = 0; i < m; ++i) {
    const float v = h[i];
    if (std::isnan(v))
      ++nan;
    else if (std::isinf(v))
      ++inf;
    if (!(v >= mn)) {
      if (v == v) mn = v;
    }
    if (v > mx || std::isnan(mx)) mx = v;
    if (std::isnan(v)) { mn = v; mx = v; }
  }
  // recompute min/max over finite only for readability
  float fmn = 0, fmx = 0; bool have = false;
  for (std::size_t i = 0; i < m; ++i) {
    const float v = h[i];
    if (std::isnan(v) || std::isinf(v)) continue;
    if (!have) { fmn = v; fmx = v; have = true; }
    else { if (v < fmn) fmn = v; if (v > fmx) fmx = v; }
  }
  fprintf(stderr,
          "[inkling-dbg] %s: n=%zu min=%g max=%g fmin=%g fmax=%g nan=%zu inf=%zu "
          "h0=%g h1=%g h2=%g h3=%g\n",
          name, n_elems, (double)mn, (double)mx,
          have ? (double)fmn : 0.0, have ? (double)fmx : 0.0, nan, inf,
          (double)h[0], m > 1 ? (double)h[1] : 0.0,
          m > 2 ? (double)h[2] : 0.0, m > 3 ? (double)h[3] : 0.0);
  fflush(stderr);
}

inline void CheckFiniteHost(const char* name, const float* h, std::size_t n) {
  if (!InklingDebugEnabled()) return;
  if (h == nullptr || n == 0) {
    fprintf(stderr, "[inkling-dbg] %s(HOST): null/empty\n", name);
    fflush(stderr);
    return;
  }
  const std::size_t m = n < 512 ? n : 512;
  std::size_t nan = 0, inf = 0;
  float mn = h[0], mx = h[0];
  for (std::size_t i = 0; i < m; ++i) {
    const float v = h[i];
    if (std::isnan(v)) ++nan;
    else if (std::isinf(v)) ++inf;
    if (v < mn) mn = v;
    if (v > mx) mx = v;
    if (std::isnan(v)) { mn = v; mx = v; }
  }
  float fmn = 0, fmx = 0; bool have = false;
  for (std::size_t i = 0; i < m; ++i) {
    const float v = h[i];
    if (std::isnan(v) || std::isinf(v)) continue;
    if (!have) { fmn = v; fmx = v; have = true; }
    else { if (v < fmn) fmn = v; if (v > fmx) fmx = v; }
  }
  fprintf(stderr,
          "[inkling-dbg] %s(HOST): n=%zu min=%g max=%g fmin=%g fmax=%g nan=%zu "
          "inf=%zu h0=%g h1=%g\n",
          name, n, (double)mn, (double)mx,
          have ? (double)fmn : 0.0, have ? (double)fmx : 0.0, nan, inf,
          (double)h[0], m > 1 ? (double)h[1] : 0.0);
  fflush(stderr);
}

inline bool ParityEnabled() {
  static int cached = -1;
  if (cached < 0) {
    const char* e = std::getenv("MBUFO_INKLING_PARITY");
    cached = (e != nullptr && e[0] == '1') ? 1 : 0;
  }
  return cached == 1;
}

inline bool ProfileEnabled() {
  static int cached = -1;
  if (cached < 0) {
    const char* e = std::getenv("MBUFO_INKLING_PROFILE");
    cached = (e != nullptr && e[0] == '1') ? 1 : 0;
  }
  return cached == 1;
}

struct ProfStats {
  double res_qkv_ms = 0;
  double attn_ms = 0;
  double post_attn_ms = 0;
  double moe_router_ms = 0;
  double moe_exps_ms = 0;
  double post_moe_ms = 0;
  double lm_head_ms = 0;
  double fuse_hidden_ms = 0;
  double total_ms = 0;
  std::uint32_t last_n = 0;
  void Reset(std::uint32_t n) {
    res_qkv_ms = attn_ms = post_attn_ms = moe_router_ms = moe_exps_ms =
        post_moe_ms = lm_head_ms = fuse_hidden_ms = total_ms = 0;
    last_n = n;
  }
  void Dump() const {
    fprintf(stderr,
            "[inkling-prof] n=%u total=%.2fms | res_qkv=%.2f attn=%.2f "
            "post_attn=%.2f moe_router=%.2f moe_exps=%.2f post_moe=%.2f "
            "lm_head=%.2f (fuse_hidden=%.2f)\n",
            last_n, total_ms, res_qkv_ms, attn_ms, post_attn_ms, moe_router_ms,
            moe_exps_ms, post_moe_ms, lm_head_ms, fuse_hidden_ms);
    fflush(stderr);
  }
};
inline thread_local ProfStats g_prof;

inline double ProfTick(hipStream_t stream,
                       std::chrono::steady_clock::time_point* prev) {
  if (!ProfileEnabled()) return 0.0;
  (void)hipStreamSynchronize(stream);
  auto now = std::chrono::steady_clock::now();
  double ms = std::chrono::duration<double, std::milli>(now - *prev).count();
  *prev = now;
  return ms;
}

inline void ParityDump(const char* name, const float* dev_ptr,
                       std::size_t n_tokens, std::size_t h,
                       hipStream_t stream) {
  if (!ParityEnabled()) return;
  if (dev_ptr == nullptr || n_tokens == 0 || h == 0) return;
  (void)hipStreamSynchronize(stream);
  const float* last = dev_ptr + (n_tokens - 1) * h;
  std::vector<float> row(h);
  if (hipMemcpy(row.data(), last, h * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    fprintf(stderr, "[inkling-parity] %s: copy fail\n", name);
    fflush(stderr);
    return;
  }
  double sum = 0.0;
  float absmax = 0.0F;
  for (std::size_t i = 0; i < h; ++i) {
    sum += static_cast<double>(row[i]);
    const float a = std::fabs(row[i]);
    if (a > absmax) absmax = a;
  }
  const double mean = sum / static_cast<double>(h);
  fprintf(stderr, "[inkling-parity] %s: n=%zu h=%zu mean=%.6g absmax=%.6g first8=%.6g %.6g %.6g %.6g %.6g %.6g %.6g %.6g\n",
          name, n_tokens, h, mean, static_cast<double>(absmax),
           static_cast<double>(row[0]), static_cast<double>(row[1]),
           static_cast<double>(row[2]), static_cast<double>(row[3]),
           static_cast<double>(row[4]), static_cast<double>(row[5]),
           static_cast<double>(row[6]), static_cast<double>(row[7]));
  fflush(stderr);
}

// Full last-token row (space-separated) for pattern analysis across channels.
inline void ParityDumpFull(const char* name, const float* dev_ptr,
                           std::size_t n_tokens, std::uint32_t h,
                           hipStream_t stream) {
  if (!ParityEnabled()) return;
  if (dev_ptr == nullptr || n_tokens == 0 || h == 0) return;
  (void)hipStreamSynchronize(stream);
  const float* last = dev_ptr + (n_tokens - 1) * h;
  std::vector<float> row(h);
  if (hipMemcpy(row.data(), last, h * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return;
  }
  fprintf(stderr, "[inkling-parity-full] %s: n=%zu h=%u", name, n_tokens, h);
  for (std::uint32_t i = 0; i < h; ++i) {
    fprintf(stderr, " %.6g", static_cast<double>(row[i]));
  }
  fprintf(stderr, "\n");
  fflush(stderr);
}

// Component parity for layers 4/5 (L0 keeps its legacy dbg-L0-* names).
inline void DbgDump(std::uint32_t layer, const char* tag, const float* dev_ptr,
                    std::size_t n_tokens, std::uint32_t h,
                    hipStream_t stream) {
  if (layer == 0 || layer > 23) return;
  char nm[64];
  snprintf(nm, sizeof(nm), "dbg-L%u-%s", layer, tag);
  ParityDump(nm, dev_ptr, n_tokens, h, stream);
}

// Full [n, h] matrix dump (token-major) for forensic least-squares.
inline void ParityDumpFullM(const char* name, const float* dev_ptr,
                            std::size_t n_tokens, std::uint32_t h,
                            hipStream_t stream) {
  if (!ParityEnabled()) return;
  if (dev_ptr == nullptr || n_tokens == 0 || h == 0) return;
  (void)hipStreamSynchronize(stream);
  const std::size_t count = n_tokens * h;
  std::vector<float> buf(count);
  if (hipMemcpy(buf.data(), dev_ptr, count * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    return;
  }
  fprintf(stderr, "[inkling-parity-fullm] %s: n=%zu h=%u", name, n_tokens, h);
  for (std::size_t i = 0; i < count; ++i) {
    fprintf(stderr, " %.6g", static_cast<double>(buf[i]));
  }
  fprintf(stderr, "\n");
  fflush(stderr);
}
inline void DbgDumpFullM(std::uint32_t layer, const char* tag,
                         const float* dev_ptr, std::size_t n_tokens,
                         std::uint32_t h, hipStream_t stream) {
  if (layer == 0 || layer > 23) return;
  char nm[64];
  snprintf(nm, sizeof(nm), "dbg-L%u-%s", layer, tag);
  ParityDumpFullM(nm, dev_ptr, n_tokens, h, stream);
}
// Full last-row variant of DbgDump for pattern analysis (L4/L5 only).
inline void DbgDumpFull(std::uint32_t layer, const char* tag,
                        const float* dev_ptr, std::size_t n_tokens,
                        std::uint32_t h, hipStream_t stream) {
  if (layer == 0 || layer > 23) return;
  char nm[64];
  snprintf(nm, sizeof(nm), "dbg-L%u-%s", layer, tag);
  ParityDumpFull(nm, dev_ptr, n_tokens, h, stream);
}

// Router decision for the last token (L4/L5): top-8 ids + weights + logits.
inline void DbgRouterDump(std::uint32_t layer, const std::int32_t* dev_ids,
                          const float* dev_w, std::uint32_t n_tokens,
                          std::uint32_t top_k, const float* dev_logits,
                          std::uint32_t n_experts, const float* dev_bias,
                          hipStream_t stream) {
  if (!ParityEnabled()) return;
  if (layer == 0 || layer > 23) return;
  if (n_tokens == 0) return;
  (void)hipStreamSynchronize(stream);
  const std::size_t last = static_cast<std::size_t>(n_tokens) - 1;
  std::vector<std::int32_t> ids(top_k, -1);
  std::vector<float> w(top_k, 0.0F);
  std::vector<float> logits(n_experts, 0.0F);
  if (hipMemcpy(ids.data(), dev_ids + last * top_k, top_k * sizeof(std::int32_t),
                hipMemcpyDeviceToHost) != hipSuccess) return;
  if (hipMemcpy(w.data(), dev_w + last * top_k, top_k * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) return;
  if (hipMemcpy(logits.data(), dev_logits + last * n_experts,
                n_experts * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) return;
  DbgDumpFull(layer, "rlogits", dev_logits, n_tokens, n_experts, stream);
  if (dev_bias != nullptr) {
    DbgDumpFullM(layer, "m-expb", dev_bias, 1, n_experts, stream);
  }
  double lsum = 0.0;
  float labsmax = 0.0F;
  for (std::uint32_t e = 0; e < n_experts; ++e) {
    lsum += static_cast<double>(logits[e]);
    const float a = std::fabs(logits[e]);
    if (a > labsmax) labsmax = a;
  }
  fprintf(stderr,
          "[inkling-parity] dbg-L%u-router: n=%u k=%u logitmean=%.6g logitabsmax=%.6g ids=%d %d %d %d %d %d %d %d w=%.5g %.5g %.5g %.5g %.5g %.5g %.5g %.5g\n",
          layer, n_tokens, top_k, lsum / static_cast<double>(n_experts),
          static_cast<double>(labsmax), ids[0], ids[1], ids[2], ids[3],
          ids[4], ids[5], ids[6], ids[7], static_cast<double>(w[0]),
          static_cast<double>(w[1]), static_cast<double>(w[2]),
          static_cast<double>(w[3]), static_cast<double>(w[4]),
          static_cast<double>(w[5]), static_cast<double>(w[6]),
          static_cast<double>(w[7]));
  fflush(stderr);
}

std::uint16_t F32ToF16Bits(float value) noexcept {
  std::uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const std::uint32_t sign = (bits >> 16U) & 0x8000U;
  const std::int32_t exp =
      static_cast<std::int32_t>((bits >> 23U) & 0xFFU) - 112;
  const std::uint32_t mantissa = bits & 0x7FFFFFU;
  if ((bits & 0x7FFFFFFFU) == 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7BFFU);
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  const std::uint32_t half =
      sign | (static_cast<std::uint32_t>(exp) << 10U) | (mantissa >> 13U);
  const std::uint32_t round_bit = (mantissa >> 12U) & 1U;
  const std::uint32_t sticky = mantissa & 0xFFFU;
  if (round_bit != 0 && (sticky != 0 || (half & 1U) != 0)) {
    return static_cast<std::uint16_t>(half + 1U);
  }
  return static_cast<std::uint16_t>(half);
}

std::uint16_t Bf16ToF16Bits(std::uint16_t b) noexcept {
  std::uint32_t f32 = static_cast<std::uint32_t>(b) << 16U;
  float f = 0.0F;
  std::memcpy(&f, &f32, sizeof(f));
  return F32ToF16Bits(f);
}

void DropMappedPages(const void* data, std::size_t bytes) noexcept {
  if (bytes < 4096)
    return;
  ::mbufo::platform::ReleaseMappedPages(data, bytes);
}

bool CopyMappedRegion(const core::GgufMappedRegion& source, void* copy,
                      std::string* error_msg) {
  constexpr std::size_t kChunkBytes = 64ULL << 20;
  const std::size_t chunks = (source.size + kChunkBytes - 1) / kChunkBytes;
  try {
    ::mbufo::quant::ParallelForTasks(
        chunks,
        [&](std::size_t idx) {
          const std::size_t offset = idx * kChunkBytes;
          const std::size_t bytes = std::min(kChunkBytes, source.size - offset);
          auto* input = const_cast<std::uint8_t*>(
                            static_cast<const std::uint8_t*>(source.data)) +
                        offset;
#ifdef MADV_POPULATE_READ
          if (madvise(input, bytes, MADV_POPULATE_READ) != 0) {
            throw std::runtime_error("inkling: failed to read mapped GGUF weights");
          }
#endif
          std::memcpy(static_cast<std::uint8_t*>(copy) + offset, input, bytes);
#if !defined(_WIN32)
          (void)madvise(input, bytes, MADV_DONTNEED);
#endif
        },
        16);
  } catch (const std::exception&) {
    if (error_msg != nullptr) {
      *error_msg = "inkling: failed to read mapped GGUF weights";
    }
    return false;
  }
  return true;
}

void* ResolveRegisteredDevice(
    const void* host_ptr,
    const std::vector<Model::RegisteredRegion>& regions) noexcept {
  const auto p = reinterpret_cast<std::uintptr_t>(host_ptr);
  for (const auto& r : regions) {
    const auto base = reinterpret_cast<std::uintptr_t>(r.host_data);
    if (p >= base && p < base + r.size) {
      return static_cast<std::uint8_t*>(r.device_data) + (p - base);
    }
  }
  return nullptr;
}

// Load-time CPU casts for formats core GEMM does not consume directly:
// NVFP4 experts (blk.0-19) -> Q8_0 (see ConvertNvfp4ToQ80), BF16
// projections and Q8_0 dense tensors -> F16. Converted buffers are appended
// to `owned` (caller keeps them alive in the Model) and the TensorRef is
// repointed at the converted copy.
bool ConvertTensorToF16(TensorRef& t, const TensorRef* scale_or_null,
                        std::vector<std::vector<std::uint16_t>>* owned,
                        std::string* error_msg) {
  if (t.empty()) return true;
  const std::size_t elems =
      static_cast<std::size_t>(t.cols) * t.rows * t.depth;
  if (elems == 0) {
    if (error_msg != nullptr) *error_msg = "inkling: empty tensor convert";
    return false;
  }
  std::vector<std::uint16_t> buf(elems);
  if (IsNvfp4(t.type)) {
    const float* scales = nullptr;
    if (scale_or_null != nullptr && !scale_or_null->empty()) {
      if (scale_or_null->type != core::GgmlType::kF32 ||
          scale_or_null->rows * scale_or_null->cols != t.depth) {
        if (error_msg != nullptr) {
          *error_msg = "inkling: bad NVFP4 per-expert scale";
        }
        return false;
      }
      scales = static_cast<const float*>(scale_or_null->data);
    }
    if (!::mbufo::quant::DequantizeNvfp4ToF16(
            t.data, scales, buf.data(), elems,
            static_cast<std::uint32_t>(t.depth))) {
      if (error_msg != nullptr) *error_msg = "inkling: NVFP4 convert failed";
      return false;
    }
  } else if (t.type == core::GgmlType::kF32) {
    const auto* src = static_cast<const float*>(t.data);
    for (std::size_t i = 0; i < elems; ++i) buf[i] = F32ToF16Bits(src[i]);
  } else if (t.type == core::GgmlType::kBF16) {
    const auto* src = static_cast<const std::uint16_t*>(t.data);
    for (std::size_t i = 0; i < elems; ++i) buf[i] = Bf16ToF16Bits(src[i]);
  } else if (t.type == core::GgmlType::kF16) {
    return true;  // already converted
  } else if (t.type == core::GgmlType::kQ8_0) {
    // Inkling Q8_0 (token_embd, output, Q/K/V/G/O, rel) decodes on the host
    // to F16 once at load: host DequantizeQ8_0 (FP16 scale, verified against
    // python GGUF Q8_0 hand-dequant: token100 first8 small, max scale 0.09)
    // is the reference; the GPU Q8_0 narrow/prefill path misreads these
    // tensors on this model (embed-norm -4854/16425, L0-attn-out-raw 0,
    // gate/wo NaN), so bypass it entirely and run dense F16.
    // Streaming decode in 1 Mi-elem blocks with a reused scratch buffer: a
    // full-elems float tmp costs 4x transient host memory (a 648 MiB F16
    // tensor needs a 1.3 GiB tmp), a major peak contributor in the 2026-11-23
    // load wedge. DequantizeQ8_0 is block-local (32 elems/block), so chunking
    // on 32-elem boundaries is bit-identical. Elems past the last full block
    // keep the old value-init (zero) behavior.
    constexpr std::size_t kDeqChunkElems = 1ULL << 20;
    static_assert((kDeqChunkElems % 32) == 0, "Q8_0 block is 32 elems");
    const std::size_t kQ8BlockBytes = sizeof(::mbufo::quant::block_q8_0);
    std::vector<float> tmp(std::min(kDeqChunkElems, elems));
    std::size_t done = 0;
    const std::size_t full = (elems / 32) * 32;
    while (done < full) {
      const std::size_t n = std::min(kDeqChunkElems, full - done);
      const auto* blk = static_cast<const std::uint8_t*>(t.data) +
                        (done / 32) * kQ8BlockBytes;
      ::mbufo::quant::DequantizeQ8_0(blk, tmp.data(), n);
      for (std::size_t i = 0; i < n; ++i) buf[done + i] = F32ToF16Bits(tmp[i]);
      done += n;
    }
    for (; done < elems; ++done) buf[done] = F32ToF16Bits(0.0F);
  } else if (t.type == core::GgmlType::kQ4_K ||
             t.type == core::GgmlType::kQ5_K ||
             t.type == core::GgmlType::kQ6_K) {
    const auto kind =
        (t.type == core::GgmlType::kQ4_K)
            ? ::mbufo::quant::KQuantKind::kQ4_K
            : ((t.type == core::GgmlType::kQ5_K)
                   ? ::mbufo::quant::KQuantKind::kQ5_K
                   : ::mbufo::quant::KQuantKind::kQ6_K);
    if (!::mbufo::quant::ConvertKQuantToF16(kind, t.data, buf.data(), elems)) {
      if (error_msg != nullptr) *error_msg = "inkling: K-quant F16 convert failed";
      return false;
    }
  } else {
    if (error_msg != nullptr) {
      *error_msg = "inkling: unexpected type in load conversion";
    }
    return false;
  }
  owned->push_back(std::move(buf));
  t.data = owned->back().data();
  t.type = core::GgmlType::kF16;
  t.size_bytes = elems * 2;
  return true;
}

// NVFP4 experts (blk.0-19) -> Q8_0. Host dequant NVFP4->F32 applies the
// per-expert F32 scale (outer scale per expert, inner UE4M3 per 16-elem
// sub-block), then core stock QuantizeQ8_0 (symmetric per-32 amax/127; the
// Q8 step is ~64x finer than the 4-bit source step, so the round-trip error
// is negligible). Decoding runs expert-by-expert into a transient F32
// scratch (one expert slab at a time, freed per tensor): the NVFP4 layout
// is expert-major, so slicing on expert boundaries is exact, and expert
// slabs (hidden*ffn_size elems) keep the transient peak in the tens of MiB
// instead of a full-tensor 4x float copy. Converted bytes are appended to
// `owned_q80`; the TensorRef is repointed at the Q8_0 copy with matching
// size_bytes so RowBytes()/ExpertStrideBytes() stay exact and the MoE
// consume side rides its existing type-driven Q8 path untouched.

bool ConvertNvfp4ToQ40(TensorRef& t, const TensorRef* scale_or_null,
                       std::vector<std::vector<std::uint8_t>>* owned_q40,
                       std::string* error_msg) {
  if (t.empty()) return true;
  if (!IsNvfp4(t.type)) {
    if (error_msg != nullptr) *error_msg = "inkling: ConvertNvfp4ToQ40 got non-NVFP4 tensor";
    return false;
  }
  const std::size_t elems = static_cast<std::size_t>(t.cols) * t.rows * t.depth;
  const float* scales = (scale_or_null != nullptr && !scale_or_null->empty()) ? static_cast<const float*>(scale_or_null->data) : nullptr;
  std::vector<std::uint8_t> out((elems / 32) * 18ULL);
  if (!::mbufo::quant::ConvertNvfp4ToQ4_0(t.data, scales, out.data(), elems, static_cast<std::uint32_t>(t.depth))) {
    if (error_msg != nullptr) *error_msg = "inkling: NVFP4->Q4_0 decode failed";
    return false;
  }
  owned_q40->push_back(std::move(out));
  t.data = owned_q40->back().data();
  t.type = core::GgmlType::kQ4_0;
  t.size_bytes = owned_q40->back().size();
  return true;
}

bool ConvertNvfp4ToQ80(TensorRef& t, const TensorRef* scale_or_null,
                       std::vector<std::vector<std::uint8_t>>* owned_q80,
                       std::string* error_msg) {
  if (t.empty()) return true;
  if (!IsNvfp4(t.type)) {
    if (error_msg != nullptr) *error_msg = "inkling: ConvertNvfp4ToQ80 got non-NVFP4 tensor";
    return false;
  }
  const std::size_t elems = static_cast<std::size_t>(t.cols) * t.rows * t.depth;
  const float* scales = (scale_or_null != nullptr && !scale_or_null->empty()) ? static_cast<const float*>(scale_or_null->data) : nullptr;
  std::vector<std::uint8_t> buf((elems / 32) * sizeof(::mbufo::quant::block_q8_0));
  if (!::mbufo::quant::ConvertNvfp4ToQ8_0(t.data, scales, buf.data(), elems, static_cast<std::uint32_t>(t.depth))) {
    if (error_msg != nullptr) *error_msg = "inkling: NVFP4->Q8_0 decode failed";
    return false;
  }
  owned_q80->push_back(std::move(buf));
  t.data = owned_q80->back().data();
  t.type = core::GgmlType::kQ8_0;
  t.size_bytes = owned_q80->back().size();
  return true;
}

// GGUF attn_rel_bias is stored [1024,16]-major (bit-exact vs the HF
// [16,1024] transpose, verified against safetensors); the attention kernel
// reads reference [16,1024] layout, so transpose once at load into an owned
// heap buffer and repoint the TensorRef (mirrored to device by the standard
// heap-region path, like converted_f16_).
bool ConvertKQuantToQ80(TensorRef& t,
                        std::vector<std::vector<std::uint8_t>>* owned_q80,
                        std::string* error_msg) {
  if (t.empty()) return true;
  ::mbufo::quant::KQuantKind kind = (t.type == core::GgmlType::kQ4_K) ? ::mbufo::quant::KQuantKind::kQ4_K
      : ((t.type == core::GgmlType::kQ5_K) ? ::mbufo::quant::KQuantKind::kQ5_K : ::mbufo::quant::KQuantKind::kQ6_K);
  const std::size_t total_rows = static_cast<std::size_t>(t.rows) * t.depth;
  std::vector<std::uint8_t> buf(total_rows * (t.cols / 32) * sizeof(::mbufo::quant::block_q8_0));
  if (!::mbufo::quant::ConvertKQuantToQ8_0(kind, t.data, t.RowBytes(), buf.data(), total_rows, t.cols)) {
    if (error_msg != nullptr) *error_msg = "inkling: K-quant->Q8_0 failed";
    return false;
  }
  owned_q80->push_back(std::move(buf));
  t.data = owned_q80->back().data();
  t.type = core::GgmlType::kQ8_0;
  t.size_bytes = owned_q80->back().size();
  return true;
}

bool TransposeRelBias(ModelWeights& w,
                      std::vector<std::vector<float>>* owned,
                      std::string* error_msg) {
  for (auto& l : w.layers) {
    auto& t = l.attn_rel_bias;
    if (t.empty()) continue;
    if (t.type != core::GgmlType::kF32 || t.cols != 16 || t.rows != 1024 ||
        t.size_bytes != 16 * 1024 * sizeof(float)) {
      if (error_msg != nullptr) {
        *error_msg = "inkling: unexpected attn_rel_bias layout";
      }
      return false;
    }
    // Kernel now reads native GGUF [1024, 16] layout directly (dist * 16 + e).
    (void)owned;
  }
  return true;
}

bool ConvertLoadTimeFormats(ModelWeights& w,
                            std::vector<std::vector<std::uint16_t>>* owned,
                            std::vector<std::vector<std::uint8_t>>* owned_q80,
                            std::string* error_msg) {
  struct Task {
    enum class Mode : std::uint8_t { kF16, kExpert, kKeepQ8OrF16 };
    TensorRef* t;
    const TensorRef* scale;
    Mode mode;
  };
  std::vector<Task> tasks;
  tasks.reserve(2 + w.layers.size() * 23);
  tasks.push_back({&w.token_embd, nullptr, Task::Mode::kKeepQ8OrF16});
  // Output stays in its GGUF precision (Q8_0): the lm_head GEMV then
  // rides the narrow Q8_0 decode path instead of a scalar F16 GEMV
  // (measured ~55ms/token for the F16 path on integrated GPUs).
  tasks.push_back({&w.output, nullptr, Task::Mode::kKeepQ8OrF16});
  for (auto& l : w.layers) {
    for (auto* tp : {&l.wq, &l.wk, &l.wv, &l.wo, &l.attn_gate, &l.attn_rel,
                     &l.attn_sink_proj, &l.attn_k_conv_proj,
                     &l.attn_v_conv_proj, &l.ffn_gate_inp}) {
      tasks.push_back({tp, nullptr, Task::Mode::kKeepQ8OrF16});
    }
    // Trellis experts stay packed (decoded on the fly by the core
    // kernel); only dense expert tensors go through load conversion.
    if (!l.has_trellis) {
      tasks.push_back(
          {&l.ffn_gate_up_exps, &l.ffn_gate_up_scale, Task::Mode::kExpert});
      tasks.push_back(
          {&l.ffn_down_exps, &l.ffn_down_scale, Task::Mode::kExpert});
    }
    for (auto* lt : {&l.loop_attn, &l.loop_k, &l.loop_mlp, &l.loop_v}) {
      tasks.push_back({&lt->down, nullptr, Task::Mode::kF16});
      tasks.push_back({&lt->forget, nullptr, Task::Mode::kF16});
      tasks.push_back({&lt->gain, nullptr, Task::Mode::kF16});
    }
  }

  std::vector<std::vector<std::vector<std::uint16_t>>> task_f16(tasks.size());
  std::vector<std::vector<std::vector<std::uint8_t>>> task_q80(tasks.size());
  std::vector<std::string> task_err(tasks.size());
  std::atomic<bool> failed{false};

  ::mbufo::quant::ParallelForTasks(
      tasks.size(),
      [&](std::size_t idx) {
        if (failed.load(std::memory_order_relaxed)) return;
        const Task& task = tasks[idx];
        TensorRef& t = *task.t;
        auto& lf16 = task_f16[idx];
        auto& lq80 = task_q80[idx];
        auto& lerr = task_err[idx];
        bool ok = true;
        if (task.mode == Task::Mode::kF16) {
          ok = ConvertTensorToF16(t, nullptr, &lf16, &lerr);
        } else if (task.mode == Task::Mode::kKeepQ8OrF16) {
          if (t.type != core::GgmlType::kQ8_0 &&
              t.type != core::GgmlType::kQ6_K &&
              t.type != core::GgmlType::kQ5_K &&
              t.type != core::GgmlType::kQ4_K) {
            ok = ConvertTensorToF16(t, nullptr, &lf16, &lerr);
          }
        } else {
          if (IsNvfp4(t.type)) {
            ok = ConvertNvfp4ToQ40(t, task.scale, &lq80, &lerr);
          } else if (t.type != core::GgmlType::kQ8_0 &&
                     t.type != core::GgmlType::kQ4_0) {
            if (t.type == core::GgmlType::kQ4_K ||
                t.type == core::GgmlType::kQ5_K ||
                t.type == core::GgmlType::kQ6_K) {
              ok = ConvertKQuantToQ80(t, &lq80, &lerr);
            } else {
              ok = ConvertTensorToF16(t, task.scale, &lf16, &lerr);
            }
          }
        }
        if (!ok) failed.store(true, std::memory_order_relaxed);
      },
      16);

  if (failed.load(std::memory_order_relaxed)) {
    for (const auto& e : task_err) {
      if (!e.empty()) {
        if (error_msg != nullptr) *error_msg = e;
        break;
      }
    }
    return false;
  }
  for (auto& lf16 : task_f16) {
    for (auto& buf : lf16) owned->push_back(std::move(buf));
  }
  for (auto& lq80 : task_q80) {
    for (auto& buf : lq80) owned_q80->push_back(std::move(buf));
  }
  return true;
}

// Converted F16/Q8_0 buffers live on the heap, so the reader-region zero-copy
// lookup cannot see them. Register each buffer host-pinned + mapped (the
// qwen model_loader recipe) and publish a heap-backed region, keeping the
// large expert slabs off device-local hipMalloc: this box carries only a
// 512 MiB VRAM carveout and the ROCm runtime segfaults inside
// deviceLocalAlloc on GB-scale hipMalloc.
template <typename Elem>
bool RegisterConvertedBuffers(
    std::vector<std::vector<Elem>>* owned,
    std::vector<Model::RegisteredRegion>* regions, std::string* error_msg) {
  for (auto& buf : *owned) {
    if (buf.empty()) continue;
    void* host = static_cast<void*>(buf.data());
    const std::size_t bytes = buf.size() * sizeof(Elem);
    if (!Check(hipHostRegister(host, bytes,
                               hipHostRegisterMapped | hipHostRegisterReadOnly),
               error_msg, "converted weight register")) {
      return false;
    }
    void* dev = nullptr;
    if (!Check(hipHostGetDevicePointer(&dev, host, 0), error_msg,
               "converted weight device pointer")) {
      (void)hipHostUnregister(host);
      return false;
    }
    Model::RegisteredRegion reg;
    reg.host_data = host;
    reg.device_data = dev;
    reg.host_copy = host;
    reg.size = bytes;
    reg.heap_backed = true;
    regions->push_back(reg);
  }
  return true;
}

bool MirrorDeviceCopy(TensorRef& t, std::vector<void*>& owned,
                        bool keep_host_pages, std::string* error_msg) {
  // Serial index across all mirror calls in this load. The 2026-11-23 wedge
  // hung inside a single 648 MiB hipMemcpy H2D with no progress marker, so
  // every tensor and every 64 MiB slice is logged to stderr (unbuffered).
  // Copy semantics are unchanged: one hipMalloc + sequential H2D slices.
  static std::atomic<std::size_t> g_mirror_idx{0};
  const std::size_t idx = g_mirror_idx.fetch_add(1, std::memory_order_relaxed);
  constexpr std::size_t kCopyChunk = 64ULL << 20;
  const double mib = static_cast<double>(t.size_bytes) / (1 << 20);
  fprintf(stderr, "[inkling-load] mirror #%zu size=%.1fMiB keep_host=%d\n",
          idx, mib, keep_host_pages ? 1 : 0);
  fflush(stderr);
  void* dev = nullptr;
  if (!Check(hipMalloc(&dev, t.size_bytes), error_msg, "weight mirror alloc")) {
    return false;
  }
  const auto* src = static_cast<const std::uint8_t*>(t.data);
  auto* dst = static_cast<std::uint8_t*>(dev);
  const std::size_t n_chunks = (t.size_bytes + kCopyChunk - 1) / kCopyChunk;
  std::size_t off = 0;
  std::size_t chunk_no = 0;
  while (off < t.size_bytes) {
    const std::size_t bytes = std::min(kCopyChunk, t.size_bytes - off);
    if (!Check(hipMemcpy(dst + off, src + off, bytes, hipMemcpyHostToDevice),
               error_msg, "weight mirror copy")) {
      fprintf(stderr, "[inkling-load] mirror #%zu FAILED chunk %zu/%zu off=%zu\n",
              idx, chunk_no, n_chunks, off);
      fflush(stderr);
      (void)hipFree(dev);
      return false;
    }
    off += bytes;
    ++chunk_no;
    if (n_chunks > 1) {
      fprintf(stderr, "[inkling-load] mirror #%zu chunk %zu/%zu done\n", idx,
              chunk_no, n_chunks);
      fflush(stderr);
    }
  }
  if (!keep_host_pages) DropMappedPages(t.data, t.size_bytes);
  t.device = dev;
  owned.push_back(dev);
  fprintf(stderr, "[inkling-load] mirror #%zu complete\n", idx);
  fflush(stderr);
  return true;
}

bool MirrorTensor(TensorRef& t,
                  const std::vector<Model::RegisteredRegion>& regions,
                  std::vector<void*>& owned, std::string* error_msg) {
  if (t.empty()) return true;
  // Load-converted F16 tensors live in heap buffers whose device mapping is
  // a host identity pointer. Core GEMM (hipBLASLt F16 dense) fails
  // shape-dependently on such pointers (e.g. wo/wv NaN while wq is fine), so
  // converted tensors are mirrored to device-local memory. They match their
  // heap region by exact base address only: heap ranges can numerically
  // shadow reader ranges in a range scan, and converted tensors always point
  // at their buffer start.
  for (const auto& r : regions) {
    if (r.heap_backed && r.host_data == t.data) {
      return MirrorDeviceCopy(t, owned, /*keep_host_pages=*/true, error_msg);
    }
  }
  // Reader-backed tensors: range-scan reader regions only (heap regions never
  // participate, so no shadowing either way).
  for (const auto& r : regions) {
    if (r.heap_backed) continue;
    const auto p = reinterpret_cast<std::uintptr_t>(t.data);
    const auto base = reinterpret_cast<std::uintptr_t>(r.host_data);
    if (p >= base && p < base + r.size) {
      if (t.type == core::GgmlType::kBF16 || IsNvfp4(t.type)) {
        if (error_msg != nullptr) {
          *error_msg = "inkling: unconverted tensor reached GPU mirror";
        }
        return false;
      }
      t.device = static_cast<std::uint8_t*>(r.device_data) + (p - base);
      return true;
    }
  }

  return MirrorDeviceCopy(t, owned, /*keep_host_pages=*/false, error_msg);
}

bool UploadWeights(ModelWeights& w,
                   const std::vector<Model::RegisteredRegion>& regions,
                   std::vector<void*>& owned, std::string* error_msg) {
  auto mirror_loops = [&](LoopTensors& lt) -> bool {
    return MirrorTensor(lt.down, regions, owned, error_msg) &&
           MirrorTensor(lt.forget, regions, owned, error_msg) &&
           MirrorTensor(lt.gain, regions, owned, error_msg);
  };
  if (!MirrorTensor(w.token_embd, regions, owned, error_msg) ||
      !MirrorTensor(w.token_embd_norm, regions, owned, error_msg) ||
      !MirrorTensor(w.output, regions, owned, error_msg) ||
      !MirrorTensor(w.output_norm, regions, owned, error_msg) ||
      !MirrorTensor(w.loop_kv_res_query, regions, owned, error_msg) ||
      !MirrorTensor(w.loop_res_query, regions, owned, error_msg) ||
      !MirrorTensor(w.output_res_query, regions, owned, error_msg) ||
      !MirrorTensor(w.trellis_codebook, regions, owned, error_msg)) {
    return false;
  }
  for (auto& l : w.layers) {
    if (!MirrorTensor(l.attn_norm, regions, owned, error_msg) ||
        !MirrorTensor(l.wq, regions, owned, error_msg) ||
        !MirrorTensor(l.wk, regions, owned, error_msg) ||
        !MirrorTensor(l.wv, regions, owned, error_msg) ||
        !MirrorTensor(l.wo, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_gate, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_rel, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_rel_bias, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_rel_clip, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_q_clip, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_sink_proj, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_k_conv, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_v_conv, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_post_conv, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_q_inp_norm, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_k_inp_norm, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_v_inp_norm, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_k_conv_proj, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_v_conv_proj, regions, owned, error_msg) ||
        !MirrorTensor(l.attn_res_query, regions, owned, error_msg) ||
        !MirrorTensor(l.ffn_norm, regions, owned, error_msg) ||
        !MirrorTensor(l.ffn_post_conv, regions, owned, error_msg) ||
        !MirrorTensor(l.ffn_res_query, regions, owned, error_msg) ||
        !MirrorTensor(l.ffn_gate_inp, regions, owned, error_msg) ||
        !MirrorTensor(l.exp_probs_b, regions, owned, error_msg) ||
        !MirrorTensor(l.ffn_gate_up_exps, regions, owned, error_msg) ||
        !MirrorTensor(l.ffn_down_exps, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_gu.data, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_gu.index, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_gu.scale, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_gu.rot_sign, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_gu.rot_q, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_dn.data, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_dn.index, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_dn.scale, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_dn.rot_sign, regions, owned, error_msg) ||
        !MirrorTensor(l.trellis_dn.rot_q, regions, owned, error_msg) ||
        !mirror_loops(l.loop_attn) || !mirror_loops(l.loop_k) ||
        !mirror_loops(l.loop_mlp) || !mirror_loops(l.loop_v)) {
      return false;
    }
  }
  return true;
}

// Dense GEMM through shared core launchers (laguna recipe verbatim):
// narrow decode -> prefill -> batched fallback. All inkling projections
// (Q/K/V/O, gate, rel, sink, router, loop gates, expert slabs, lm head)
// run through this helper; no model-local GEMM exists.
void InklingGemm(const TensorRef& w, const float* x, __half* x16,
                 __half* wdq_scratch, std::size_t wdq_bytes,
                 void* preq_scratch, std::size_t preq_bytes, float* y,
                 std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                 hipStream_t stream) {
  namespace gemm = core::compute::gemm;
  const void* dev = w.device != nullptr ? w.device : w.data;
  if (n_tokens >= 1U && n_tokens <= 8U && w.type == core::GgmlType::kQ8_0 &&
      (k % 32U) == 0U && preq_bytes >= gemm::NarrowQ80PrequantBytes(n_tokens, k) &&
      gemm::PrequantizeQ8_1(x, preq_scratch, n_tokens, k, stream) == 0 &&
      gemm::LaunchNarrowQ80Decode(dev, preq_scratch, y, k, m, n_tokens,
                                  gemm::NarrowQ80PrequantStrideBlocks(k),
                                  stream)) {
    return;
  }
  if (n_tokens == 1 &&
      gemm::GemvDecode(dev, static_cast<int>(w.type), x, y, n_tokens, m, k,
                       preq_scratch, preq_bytes, stream) ==
          ::mbufo::core::quant::Status::kOk) {
    return;
  }
  if (n_tokens > 1 && n_tokens <= gemm::kQuantGemvMultiMaxTokens &&
      gemm::QuantGemvMulti(dev, static_cast<int>(w.type), x, y, n_tokens, m, k,
                           stream)) {
    return;
  }
  gemm::ConvertF32ToF16(x, x16, static_cast<std::size_t>(n_tokens) * k, stream);
  const auto pst = gemm::QuantGemmPrefill(dev, static_cast<int>(w.type), x16, y, n_tokens,
                             m, k, wdq_scratch, wdq_bytes,
                             stream);
  if (pst == ::mbufo::core::quant::Status::kOk) {
    return;
  }
  if (w.type == core::GgmlType::kQ4_K || w.type == core::GgmlType::kQ5_K ||
      w.type == core::GgmlType::kQ6_K) {
    for (std::uint32_t off = 0; off < n_tokens; ++off) {
      (void)gemm::GemvDecode(dev, static_cast<int>(w.type),
                       x + static_cast<std::size_t>(off) * k,
                       y + static_cast<std::size_t>(off) * m, 1, m, k,
                       preq_scratch, preq_bytes, stream);
    }
    return;
  }
  for (std::uint32_t off = 0; off < n_tokens; off += 8) {
    const std::uint32_t chunk = std::min(8U, n_tokens - off);
    gemm::GemvBatched(dev, static_cast<int>(w.type), w.RowBytes(), k,
                      x + static_cast<std::size_t>(off) * k,
                      y + static_cast<std::size_t>(off) * m,
                      chunk, m, 0.0F, stream);
  }
}

// Scalar tensors (norms, clips, biases, res queries) must be F32; anything
// else is a loud load/forward error, never a silent reinterpretation.
bool F32Check(const TensorRef& t, const char* what, std::string* error_msg) {
  if (t.empty()) return true;
  if (t.type != core::GgmlType::kF32) {
    if (error_msg != nullptr) {
      *error_msg = std::string("inkling: expected F32 for ") + what;
    }
    return false;
  }
  return true;
}

}  // namespace

void Model::ReleaseAllDeviceMemory() const {
  for (void* dev : device_allocations_) {
    if (dev != nullptr) (void)hipFree(dev);
  }
  device_allocations_.clear();
  for (auto& r : registered_regions_) {
    if (r.host_copy == nullptr) continue;
    (void)hipHostUnregister(r.host_copy);
    // Converted F16/Q8_0 buffers are heap vectors owned by converted_f16_ /
    // converted_q80_, not anonymous mmaps: unregister only, never munmap.
    if (!r.heap_backed) {
      AnonFree(r.host_copy, r.size);
    }
    r.host_copy = nullptr;
  }
  registered_regions_.clear();
}

Model::~Model() { ReleaseAllDeviceMemory(); }

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  auto reader = core::GgufReader::OpenFile(model_path, error_msg);
  if (reader == nullptr) return nullptr;

  auto weights = ModelWeights::LoadFromGguf(*reader, error_msg);
  if (!weights) return nullptr;

  auto tokenizer = tokenization::QwenTokenizer::CreateFromGguf(*reader, error_msg);
  if (tokenizer == nullptr) return nullptr;

  auto m = std::shared_ptr<Model>(new Model());
  m->options_ = options;
  m->model_path_ = model_path;
  if (m->options_.max_context == 0 ||
      m->options_.max_context > weights->config.context_length) {
    m->options_.max_context = weights->config.context_length;
  }
  m->reader_ = std::move(reader);
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  m->tokenizer_ = std::move(tokenizer);

  // NVFP4 experts (blk.0-19) become owned Q8_0 buffers, BF16 projections
  // and Q8_0 dense tensors become owned F16 buffers, before any GPU upload,
  // so core GEMM only sees F16/Q8_0/F32.
  if (!ConvertLoadTimeFormats(*m->weights_, &m->converted_f16_,
                              &m->converted_q80_, error_msg)) {
    return nullptr;
  }
  if (!TransposeRelBias(*m->weights_, &m->converted_f32_, error_msg)) {
    return nullptr;
  }
  // Heap F16/Q8_0 buffers must be visible to MirrorTensor without hipMalloc.
  if (!RegisterConvertedBuffers(&m->converted_f16_, &m->registered_regions_,
                                error_msg)) {
    return nullptr;
  }
  if (!RegisterConvertedBuffers(&m->converted_q80_, &m->registered_regions_,
                                error_msg)) {
    return nullptr;
  }
  if (!RegisterConvertedBuffers(&m->converted_f32_, &m->registered_regions_,
                                error_msg)) {
    return nullptr;
  }

  // Default: no anonymous host copy. Weights mirror straight from the
  // file mapping to device (host file pages stay evictable); every heap
  // tensor is device-mirrored by UploadWeights, so nothing needs a host
  // copy afterwards. Opt back into the legacy pinned host copy with
  // MBUFO_INKLING_KEEP_HOST_MAP=1 (e.g. if a future path needs host reads).
  if (std::getenv("MBUFO_INKLING_KEEP_HOST_MAP") != nullptr)
  for (const auto& reg : m->reader_->GetMappedRegions()) {
    void* host_copy = AnonAlloc(reg.size);
    if (host_copy == nullptr) {
      if (error_msg != nullptr) *error_msg = "inkling: host_copy allocation failed";
      return nullptr;
    }
#if !defined(_WIN32)
    (void)madvise(host_copy, reg.size, MADV_HUGEPAGE);
#endif
    if (!CopyMappedRegion(reg, host_copy, error_msg)) {
      AnonFree(host_copy, reg.size);
      return nullptr;
    }
    if (!Check(hipHostRegister(host_copy, reg.size,
                               hipHostRegisterMapped | hipHostRegisterReadOnly),
               error_msg, "hipHostRegister")) {
      AnonFree(host_copy, reg.size);
      return nullptr;
    }
    void* device_data = nullptr;
    if (!Check(hipHostGetDevicePointer(&device_data, host_copy, 0), error_msg,
               "hipHostGetDevicePointer")) {
      (void)hipHostUnregister(host_copy);
      AnonFree(host_copy, reg.size);
      return nullptr;
    }
    m->registered_regions_.push_back(
        {reg.data, device_data, host_copy, reg.size});
  }
  if (!UploadWeights(*m->weights_, m->registered_regions_,
                     m->device_allocations_, error_msg)) {
    return nullptr;
  }
  // Host memory trim: every heap-backed converted buffer was device-mirrored
  // by UploadWeights (MirrorTensor always mirrors heap tensors, never
  // zero-copies them), so the heap copies are dead weight. Unregister and
  // release them; the destructor skips nulled entries. Reader-backed tensors
  // keep their mappings (zero-copy source or evictable file pages).
  // Opt out with MBUFO_INKLING_KEEP_HOST=1.
  if (std::getenv("MBUFO_INKLING_KEEP_HOST") == nullptr) {
    for (auto& reg : m->registered_regions_) {
      if (reg.heap_backed && reg.host_copy != nullptr) {
        (void)hipHostUnregister(reg.host_copy);
        reg.host_copy = nullptr;
        reg.device_data = nullptr;
      }
    }
    m->converted_f16_.clear();
    m->converted_f16_.shrink_to_fit();
    m->converted_q80_.clear();
    m->converted_q80_.shrink_to_fit();
    m->converted_f32_.clear();
    m->converted_f32_.shrink_to_fit();
  }
  if (!options.vision_model_path.empty()) {
    m->vision_ = VisionEncoder::Load(
        options.vision_model_path,
        static_cast<std::uint32_t>(m->weights_->config.hidden_size), nullptr,
        error_msg);
    if (!m->vision_) return nullptr;
  }
  if (!options.dspark_model_path.empty()) {
    m->dspark_ = DsparkModel::Load(
        options.dspark_model_path,
        static_cast<std::uint32_t>(m->weights_->config.hidden_size),
        m->weights_->config.vocab_size, error_msg);
    if (!m->dspark_) return nullptr;
  }
  if (options.device_target == "fusion") {
#if defined(MBUFO_ENABLE_NPU) && defined(MBUFO_NPU_MIKE_XRT)
    const auto& cfg = m->weights_->config;
    const std::uint32_t h = cfg.hidden_size;
    const std::uint32_t q_dim = cfg.num_q_heads * cfg.head_dim;
    const std::uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const std::uint32_t qkvg_n = q_dim + kv_dim + kv_dim + q_dim;
    const auto& l0 = m->weights_->layers[0];
    core::npu::FusionGroupDesc g_qkvg;
    g_qkvg.shape = {
        .name = "qkv_gate",
        .tokens = 2048,
        .k = h,
        .n_tile = 1024,
        .total_n = qkvg_n,
        .member_count = 4,
        .layers = cfg.num_layers,
        .packed_3bo = true,
    };
    g_qkvg.input_is_f16 = true;
    g_qkvg.members = {
        {kv_dim, l0.wk.type},
        {kv_dim, l0.wv.type},
        {q_dim, l0.wq.type},  // q and gate adjacent, as in the q_gate group
        {q_dim, l0.attn_gate.type},
    };
    core::npu::FusionGroupDesc g_o;
    g_o.shape = {
        .name = "attn_o",
        .tokens = 2048,
        .k = q_dim,
        .n_tile = 1024,
        .total_n = h,
        .member_count = 1,
        .layers = cfg.num_layers,
        .packed_3bo = true,
    };
    g_o.input_is_f16 = true;
    g_o.members = {{h, l0.wo.type}};
    core::npu::FusionGroupDesc g_qg;
    g_qg.shape = {
        .name = "q_gate",
        .tokens = 2048,
        .k = h,
        .n_tile = 1024,
        .total_n = q_dim + q_dim,
        .member_count = 2,
        .layers = cfg.num_layers,
        .packed_3bo = true,
    };
    g_qg.input_is_f16 = true;
    g_qg.members = {
        {q_dim, l0.wq.type},
        {q_dim, l0.attn_gate.type},
    };
    const core::npu::FusionGroupDesc descs[3] = {g_qkvg, g_o, g_qg};
    m->fusion_ = core::npu::CreateXrt3BoFusionBackend("inkling_proj_group_xrt",
                                                      descs, error_msg);
    if (!m->fusion_)
      return nullptr;
    for (std::uint32_t li = 0; li < cfg.num_layers; ++li) {
      const auto& lw = m->weights_->layers[li];
      // Global layers and the later loop passes feed K and V separately, so
      // only q and gate run there; the other passes run all four.
      const bool all_four = !lw.is_swa;
      if (all_four) {
        const void* qkvg_ptrs[4] = {lw.wk.data, lw.wv.data, lw.wq.data,
                                    lw.attn_gate.data};
        if (!m->fusion_->PackGroup(0, li, qkvg_ptrs, error_msg))
          return nullptr;
      }
      const void* o_ptrs[1] = {lw.wo.data};
      if (!m->fusion_->PackGroup(1, li, o_ptrs, error_msg))
        return nullptr;
      if (all_four) {
        if (li >= cfg.loop_core_start && li < cfg.loop_core_end &&
            !m->fusion_->ShareGroup(2, li, 0, 2, error_msg))
          return nullptr;
      } else {
        const void* qg_ptrs[2] = {lw.wq.data, lw.attn_gate.data};
        if (!m->fusion_->PackGroup(2, li, qg_ptrs, error_msg))
          return nullptr;
      }
    }
    if (std::ranges::all_of(m->weights_->layers,
                            [](const auto& l) { return l.has_trellis; })) {
      core::npu::ExpertOffloadDesc experts;
      experts.hidden = h;
      experts.ff = cfg.expert_ffn_size;
      experts.experts = cfg.expert_count;
      experts.top_k = 8U;
      experts.max_tokens = kChunk;
      experts.lanes = Model::kGroupChunks;
      for (std::uint32_t li = 0; li < cfg.num_layers; ++li) {
        const auto& lw = m->weights_->layers[li];
        const auto view = [&](const TrellisExpertWeights& w, std::uint32_t rows,
                              std::uint32_t cols) {
          return core::quant::trellis::TrellisExpertView{
              static_cast<const std::uint32_t*>(w.data.device),
              static_cast<const std::int32_t*>(w.index.device),
              static_cast<const float*>(w.scale.device),
              static_cast<const std::int32_t*>(
                  m->weights_->trellis_codebook.device),
              rows,
              cols};
        };
        const auto index = [&](const TrellisExpertWeights& w) {
          const auto* p = static_cast<const std::int32_t*>(w.index.data);
          return std::vector<std::int32_t>(p, p + 2U * cfg.expert_count);
        };
        experts.layers.push_back({view(lw.trellis_gu, 2U * experts.ff, h),
                                  view(lw.trellis_dn, h, experts.ff),
                                  index(lw.trellis_gu), index(lw.trellis_dn)});
      }
      if (!core::npu::EnableExpertOffload(m->fusion_.get(), std::move(experts),
                                          error_msg)) {
        return nullptr;
      }
    }
    // Groups hand F16 rows to one expert batch that the NPU shares.
    // Only the Eagle drafter can follow a group (see GroupsChunks).
    if (m->fusion_->ExpertOffload() != nullptr &&
        (m->dspark_ == nullptr ||
         m->dspark_->kind() == DsparkModel::Kind::kEagle3) &&
        std::ranges::all_of(m->weights_->layers, [](const auto& l) {
          return UsesF16Stream(l, l.is_swa, kChunk);
        })) {
      for (std::uint32_t i = 1; i < Model::kGroupChunks; ++i) {
        m->prefill_lanes_.push_back(std::unique_ptr<Session>(new Session(
            // The model owns the lane, so the lane must not keep it alive.
            std::shared_ptr<Model>(std::shared_ptr<Model>(), m.get()))));
        if (!m->prefill_lanes_.back()->InitScratch(Session::ScratchRole::kLane,
                                                   error_msg))
          return nullptr;
      }
    }
    std::fprintf(
        stderr,
        "[fusion] inkling fusion ready (min_tokens=%u, expert_offload=%d, "
        "resident=%.1f MiB)\n",
        m->fusion_min_tokens_, m->fusion_->ExpertOffload() != nullptr ? 1 : 0,
        static_cast<double>(m->fusion_->ResidentBytes()) / (1024.0 * 1024.0));
#else
    if (error_msg != nullptr) {
      *error_msg =
          "inkling: device='fusion' requires MBUFO_ENABLE_NPU and "
          "MBUFO_NPU_MIKE_XRT";
    }
    return nullptr;
#endif
  }
  return m;
}

std::unique_ptr<Session> Model::CreateSession(std::string* error_msg) {
  auto s = std::unique_ptr<Session>(new Session(shared_from_this()));
  if (!s->Init(error_msg)) return nullptr;
  return s;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text,
                                           bool add_bos) const {
  const auto raw = tokenizer_->Encode(text);
  std::vector<std::int32_t> out;
  out.reserve(raw.size() + (add_bos ? 1 : 0));
  if (add_bos && tokenizer_->GetBosTokenId() != tokenization::kInvalidTokenId) {
    out.push_back(static_cast<std::int32_t>(tokenizer_->GetBosTokenId()));
  }
  for (const auto id : raw) out.push_back(static_cast<std::int32_t>(id));
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids;
  ids.reserve(tokens.size());
  for (const auto t : tokens) ids.push_back(static_cast<tokenization::TokenId>(t));
  return tokenizer_->Decode(ids);
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  const auto id = static_cast<tokenization::TokenId>(token);
  return id == tokenizer_->GetEosTokenId() ||
         id == tokenizer_->GetEosTokenId();
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::string Model::ModelName() const {
  return weights_->config.model_name;
}

std::size_t Model::ResidentBytes() const noexcept {
  std::size_t total = 0;
  auto acc = [&](const TensorRef& t) { total += t.size_bytes; };
  for (const auto& l : weights_->layers) {
    acc(l.attn_norm);
    acc(l.wq);
    acc(l.wk);
    acc(l.wv);
    acc(l.wo);
    acc(l.attn_gate);
    acc(l.attn_rel);
    acc(l.attn_rel_bias);
    acc(l.attn_rel_clip);
    acc(l.attn_q_clip);
    acc(l.attn_sink_proj);
    acc(l.attn_k_conv);
    acc(l.attn_v_conv);
    acc(l.attn_post_conv);
    acc(l.attn_q_inp_norm);
    acc(l.attn_k_inp_norm);
    acc(l.attn_v_inp_norm);
    acc(l.attn_k_conv_proj);
    acc(l.attn_v_conv_proj);
    acc(l.attn_res_query);
    acc(l.ffn_norm);
    acc(l.ffn_post_conv);
    acc(l.ffn_res_query);
    acc(l.ffn_gate_inp);
    acc(l.exp_probs_b);
    acc(l.ffn_gate_up_exps);
    acc(l.ffn_down_exps);
    acc(l.trellis_gu.data);
    acc(l.trellis_gu.index);
    acc(l.trellis_gu.scale);
    acc(l.trellis_gu.rot_sign);
    acc(l.trellis_gu.rot_q);
    acc(l.trellis_dn.data);
    acc(l.trellis_dn.index);
    acc(l.trellis_dn.scale);
    acc(l.trellis_dn.rot_sign);
    acc(l.trellis_dn.rot_q);
    for (const auto* lt :
         {&l.loop_attn, &l.loop_k, &l.loop_mlp, &l.loop_v}) {
      acc(lt->down);
      acc(lt->forget);
      acc(lt->gain);
    }
  }
  acc(weights_->token_embd);
  acc(weights_->token_embd_norm);
  acc(weights_->output);
  acc(weights_->output_norm);
  acc(weights_->loop_kv_res_query);
  acc(weights_->loop_res_query);
  acc(weights_->output_res_query);
  acc(weights_->trellis_codebook);
  if (vision_ != nullptr) total += vision_->ResidentBytes();
  if (dspark_ != nullptr) total += dspark_->ResidentBytes();
  if (fusion_ != nullptr)
    total += fusion_->ResidentBytes();
  for (const auto& lane : prefill_lanes_)
    total += lane->ScratchBytes();
  return total;
}

std::uint32_t Model::MaxPrefillStep() const noexcept {
  return prefill_lanes_.empty() ? kChunk : kGroupChunks * kChunk;
}

Session::Session(std::shared_ptr<Model> model) : model_(std::move(model)) {}

Session::~Session() {
  if (stream_ != nullptr) (void)hipStreamSynchronize(stream_);
  snap_copier_.reset();
  if (decode_graph_exec_ != nullptr) (void)hipGraphExecDestroy(decode_graph_exec_);
  if (decode_graph_ != nullptr) (void)hipGraphDestroy(decode_graph_);
  for (void* p : k_cache_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : v_cache_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : arena_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_k_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_v_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_pa_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_pm_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : kv_backup_k_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : kv_backup_v_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_bk_k_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_bk_v_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_bk_pa_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : sconv_bk_pm_) {
    if (p != nullptr) (void)hipFree(p);
  }
  for (void* p : frontier_allocs_) {
    if (p != nullptr) (void)hipFree(p);
  }
  if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
}

bool Session::InitScratch(ScratchRole role, std::string* error_msg) {
  if (!Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
             error_msg, "stream create")) {
    return false;
  }
  const auto& cfg = model_->weights_->config;
  const std::size_t h = cfg.hidden_size;
  const std::size_t q_dim =
      static_cast<std::size_t>(cfg.num_q_heads) * cfg.head_dim;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  const std::size_t rel_dim =
      static_cast<std::size_t>(cfg.num_q_heads) * cfg.rel_dim;
  const std::size_t fused = static_cast<std::size_t>(cfg.expert_ffn_size) * 2;
  const std::size_t ff = cfg.expert_ffn_size;
  const std::size_t moe_rows = kChunk;
  const std::size_t slots = moe_rows * kTopK;
  const std::size_t x16_cols =
      std::max(std::max(h, q_dim), static_cast<std::size_t>(2) * h);
  // Block boundaries push their input to the bank; mixing needs a free slot.
  if (cfg.attn_res_block != 0) {
    max_snaps_ = std::max(
        5U,
        (cfg.num_layers + cfg.attn_res_block - 1U) / cfg.attn_res_block + 1U);
  }
  // Trellis experts activate straight into the quantized rows.
  const bool trellis = std::ranges::all_of(
      model_->weights_->layers, [](const auto& l) { return l.has_trellis; });
  const std::size_t dense_slots = trellis ? 2U : slots;
  // Batches the NPU shares keep their outputs in its staging.
  const std::size_t gu_slots =
      model_->fusion_ != nullptr && model_->fusion_->ExpertOffload() != nullptr
          ? kExpertOffloadMinTokens * kTopK
          : slots;
  moe_tile_cap_ = (slots + cfg.expert_count * 15) / 16 + cfg.expert_count + 1;
  // Blocked KV modes (shared blocked_kv layout, see blocked_kv_codec.hpp):
  //   kF16   all-half planes (baseline)
  //   kQ8    keys+values 34B blocks (32 int8 codes + f16 scale)
  //   kK8V4  keys 34B Q8, values 18B packed-nibble blocks
  //   kK4V8  keys 18B packed-nibble blocks, values 34B Q8
  //   kQ4    keys+values 18B packed-nibble blocks
  {
    const std::string& kvq = model_->KvCacheQuant();
    const bool kvq_f16 = (kvq == "f16" || kvq == "F16" || kvq == "fp16" || kvq == "FP16");
    const bool kvq_q8 = (kvq == "q8" || kvq == "Q8");
    const bool kvq_k8v4 = (kvq == "k8v4" || kvq == "K8V4");
    const bool kvq_k4v8 = (kvq == "k4v8" || kvq == "K4V8");
    const bool kvq_q4 = (kvq == "q4" || kvq == "Q4");
    const bool kvq_fp8 = (kvq == "fp8" || kvq == "FP8");
    bool blocked = kvq_q8 || kvq_k8v4 || kvq_k4v8 || kvq_q4;
    bool k4 = kvq_k4v8 || kvq_q4;
    bool v4 = kvq_k8v4 || kvq_q4;
    if (const char* e = std::getenv("MBUFO_INKLING_KV_Q8")) {
      blocked = (e[0] == '1');
    }
    if (model_->KvKey4Bit().has_value()) {
      k4 = *model_->KvKey4Bit();
      if (k4) blocked = true;
    }
    if (model_->KvValue4Bit().has_value()) {
      v4 = *model_->KvValue4Bit();
      if (v4) blocked = true;
    } else if (!kvq_k8v4 && !kvq_q4 && !kvq_f16 && !kvq_q8 && !kvq_k4v8) {
      if (const char* e = std::getenv("MBUFO_KV_V4")) {
        v4 = (e[0] == '1');
      }
    }
    if (const char* e = std::getenv("MBUFO_INKLING_KV_V4")) {
      v4 = (e[0] == '1');
    }
    if (const char* e = std::getenv("MBUFO_INKLING_KV_Q4")) {
      if (e[0] == '1') {
        blocked = true;
        v4 = true;
      }
    }
    if (kvq_fp8) {
      blocked = false;
      k4 = false;
      v4 = false;
    }
    if (!blocked) {
      kv_mode_ = KvMode::kF16;
    } else if (k4 && v4) {
      kv_mode_ = KvMode::kQ4;
    } else if (k4) {
      kv_mode_ = KvMode::kK4V8;
    } else if (v4) {
      kv_mode_ = KvMode::kK8V4;
    } else {
      kv_mode_ = KvMode::kQ8;
    }
    if (cfg.num_q_heads != cfg.num_kv_heads * 3U || cfg.head_dim != 128U ||
        cfg.sliding_window % 64U != 0U) {
      if (error_msg != nullptr) {
        *error_msg =
            "inkling: attention needs qpg==3, head_dim==128, window%64==0";
      }
      return false;
    }
    const std::uint32_t kv_dim_u32 = static_cast<std::uint32_t>(kv_dim);
    if (kv_mode_ == KvMode::kF16) {
      kv_row_stride_k_ = kv_row_stride_v_ =
          static_cast<std::uint32_t>(kv_dim * sizeof(__half));
    } else {
      const bool k_is_q4 =
          (kv_mode_ == KvMode::kK4V8 || kv_mode_ == KvMode::kQ4);
      const bool v_is_q4 =
          (kv_mode_ == KvMode::kK8V4 || kv_mode_ == KvMode::kQ4);
      kv_row_stride_k_ = static_cast<std::uint32_t>(
          blocked_kv::KvBlockedRowBytes(
              kv_dim_u32, k_is_q4 ? blocked_kv::KvCodecQ4::kBlockBytes
                                  : blocked_kv::KvCodecQ8::kBlockBytes));
      kv_row_stride_v_ = static_cast<std::uint32_t>(
          blocked_kv::KvBlockedRowBytes(
              kv_dim_u32, v_is_q4 ? blocked_kv::KvCodecQ4::kBlockBytes
                                  : blocked_kv::KvCodecQ8::kBlockBytes));
    }
    const char* kv_label = "f16";
    switch (kv_mode_) {
      case KvMode::kF16: kv_label = "f16"; break;
      case KvMode::kQ8: kv_label = "q8-blocked"; break;
      case KvMode::kK8V4: kv_label = "k8v4-blocked"; break;
      case KvMode::kK4V8: kv_label = "k4v8-blocked"; break;
      case KvMode::kQ4: kv_label = "q4-blocked"; break;
    }
    fprintf(stderr, "[inkling] kv_cache=%s row_stride_k=%u row_stride_v=%u\n",
            kv_label, kv_row_stride_k_, kv_row_stride_v_);
  }
  vocab_rows_ = static_cast<std::uint32_t>(model_->weights_->output.rows);

  auto alloc = [&](auto** ptr, std::size_t count,
                   const char* what) -> bool {
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, count * sizeof(**ptr)), error_msg, what)) {
      return false;
    }
    *ptr = static_cast<std::decay_t<decltype(**ptr)>*>(dev);
    arena_.push_back(dev);
    return true;
  };

  // What a chunk carries from layer to layer.
  if (!alloc(&d_tokens_, kChunk, "d_tokens") || !alloc(&d_pos_, 1, "d_pos") ||
      !alloc(&d_store_pos_, 1, "d_store_pos") ||
      !alloc(&d_hidden_, kChunk * h, "d_hidden") ||
      !alloc(&d_prevbank_, kChunk * static_cast<std::size_t>(2) * h,
             "d_prevbank") ||
      !alloc(&d_snaps_, kChunk * static_cast<std::size_t>(max_snaps_ - 1U) * h,
             "d_snaps")) {
    return false;
  }
  wdq_elems_ = std::max(q_dim * h, static_cast<std::size_t>(fused) * h);
  preq_bytes_ = 256ULL * 1024ULL;
  // Rank-64 F16 gates are applied without materializing their logits.
  const auto half = [](const TensorRef& t) {
    return t.device == nullptr || t.type == core::GgmlType::kF16;
  };
  const bool fused_gates =
      cfg.loop_gate_rank == 64U &&
      std::ranges::all_of(model_->weights_->layers, [&](const auto& l) {
        return std::ranges::all_of(
            std::array{&l.loop_attn, &l.loop_k, &l.loop_v, &l.loop_mlp},
            [&](const LoopTensors* t) {
              return half(t->forget) && half(t->gain);
            });
      });
  const std::size_t gate_rows = fused_gates ? 1U : kChunk;
  // Wide batches mix and fuse in F16 rows; F32 rows are left to batches that
  // fit in half the elements.
  bool half_mixes = true;
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l)
    half_mixes = half_mixes && HalfMixes(l, kChunk / 2U + 1U);
  const std::size_t mix_elems = kChunk * h / (half_mixes ? 2U : 1U);
  if (!alloc(&d_linear_k_,
             (static_cast<std::size_t>(cfg.sliding_window) + kChunk) *
                 kv_row_stride_k_,
             "d_linear_k") ||
      !alloc(&d_linear_v_,
             (static_cast<std::size_t>(cfg.sliding_window) + kChunk) *
                 kv_row_stride_v_,
             "d_linear_v") ||
      !alloc(&d_normed_, kChunk * h, "d_normed") ||
      !alloc(&d_fuse_a_, mix_elems, "d_fuse_a") ||
      !alloc(&d_fuse_b_, mix_elems, "d_fuse_b") ||
      !alloc(&d_fuse_c_, mix_elems, "d_fuse_c") ||
      !alloc(&d_q_, kChunk * q_dim, "d_q") ||
      !alloc(&d_k_, kChunk * kv_dim, "d_k") ||
      !alloc(&d_v_, kChunk * kv_dim, "d_v") ||
      !alloc(&d_rel_, kChunk * rel_dim, "d_rel") ||
      !alloc(&d_sink_, kChunk * cfg.num_q_heads, "d_sink") ||
      !alloc(&d_gate_, kChunk * q_dim, "d_gate") ||
      !alloc(&d_attn_out_, kChunk * q_dim, "d_attn_out") ||
      !alloc(&d_attn_splitk_, 32ULL * cfg.num_q_heads * 32ULL * 130ULL,
             "d_attn_splitk") ||
      !alloc(&d_proj_out_, kChunk * h, "d_proj_out") ||
      !alloc(&d_conv_delta_, kChunk * 32, "d_conv_delta") ||
      !alloc(&d_tau_, kChunk, "d_tau") ||
      !alloc(&d_x16_, kChunk * x16_cols, "d_x16") ||
      !alloc(&d_moe_out_, moe_rows * h, "d_moe_out") ||
      !alloc(&d_pair_, mix_elems + kChunk * h, "d_pair") ||
      !alloc(&d_g64_, kChunk * cfg.loop_gate_rank, "d_g64") ||
      !alloc(&d_fg_, gate_rows * h, "d_fg") ||
      !alloc(&d_mg_, gate_rows * h, "d_mg") ||
      !alloc(&d_msg_, mix_elems, "d_msg") ||
      !alloc(&d_kvmsg_, mix_elems, "d_kvmsg") ||
      !alloc(&d_msgv_, mix_elems, "d_msgv") ||
      !alloc(&d_msgm_, mix_elems, "d_msgm")) {
    return false;
  }
  void* wdq = nullptr;
  void* preq = nullptr;
  if (!Check(hipMalloc(&wdq, wdq_elems_ * sizeof(__half)), error_msg,
             "d_wdq")) {
    return false;
  }
  d_wdq_ = static_cast<__half*>(wdq);
  arena_.push_back(wdq);
  if (!Check(hipMalloc(&preq, preq_bytes_), error_msg, "d_preq"))
    return false;
  d_preq_ = preq;
  arena_.push_back(preq);
  // Per-slot expert rows are F16 on wide batches; the F32 paths fill at most n
  // rows (or 8 * kTopK slots), so half the slots cover both.
  if (!alloc(&d_router_logits_, moe_rows * cfg.expert_count, "d_router") ||
      !alloc(&d_exp_ids_, slots, "d_exp_ids") ||
      !alloc(&d_exp_weights_, slots, "d_exp_weights") ||
      !alloc(&d_expert_in16_, moe_rows * h, "d_expert_in16") ||
      !alloc(&d_expert_gu_, gu_slots * fused / 2, "d_expert_gu") ||
      !alloc(&d_expert_act_, dense_slots * ff / 2, "d_expert_act") ||
      !alloc(&d_expert_act16_, dense_slots * ff, "d_expert_act16") ||
      !alloc(&d_expert_down_, trellis && h <= fused ? 0U : slots * h / 2,
             "d_expert_down") ||
      !alloc(&d_trellis_q_, slots * ff, "d_trellis_q") ||
      !alloc(&d_trellis_scale_, slots * 4, "d_trellis_scale") ||
      !alloc(&d_trellis_part_, 64ULL * 4ULL * h * sizeof(float),
             "d_trellis_part") ||
      !alloc(&d_moe_counts_, cfg.expert_count, "d_moe_counts") ||
      !alloc(&d_moe_pad_bounds_, cfg.expert_count + 1, "d_moe_pad_bounds") ||
      !alloc(&d_moe_cursors_, cfg.expert_count, "d_moe_cursors") ||
      !alloc(&d_moe_rows_token_,
             core::compute::gemm::RoutedCompactRows(slots, cfg.expert_count),
             "d_moe_rows_token") ||
      !alloc(&d_moe_rows_slot_,
             core::compute::gemm::RoutedCompactRows(slots, cfg.expert_count),
             "d_moe_rows_slot") ||
      !alloc(&d_moe_tiles_,
             (slots + cfg.expert_count * 15) / 16 + cfg.expert_count + 1,
             "d_moe_tiles") ||
      !alloc(&d_moe_n_tiles_, 1, "d_moe_n_tiles")) {
    return false;
  }
  // The trellis paths turn the gate/up rows into quantized rows before the
  // down matmul writes, so both outputs use one buffer.
  if (trellis && h <= fused)
    d_expert_down_ = d_expert_gu_;
  if (role != ScratchRole::kSession)
    return model_->dspark_ == nullptr || AllocDraftTaps(error_msg);
  if (!alloc(&d_logits_, vocab_rows_, "d_logits") ||
      !alloc(&d_all_logits_,
             static_cast<std::size_t>(kMaxSegments) * vocab_rows_,
             "d_all_logits") ||
      !alloc(&d_argmax_, 1, "d_argmax")) {
    return false;
  }
  {
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, 8 * 64 *
                                   sizeof(core::compute::gemm::ArgmaxCandidate)),
               error_msg, "d_argmax_scratch")) {
      return false;
    }
    d_argmax_scratch_ = dev;
    arena_.push_back(dev);
  }

  return model_->dspark_ == nullptr || AllocDraftTaps(error_msg);
}

std::size_t Session::ScratchBytes() const noexcept {
  std::size_t total = 0;
  for (void* p : arena_) {
    std::size_t bytes = 0;
    if (hipMemPtrGetInfo(p, &bytes) == hipSuccess)
      total += bytes;
  }
  return total;
}

bool Session::AllocDraftTaps(std::string* error_msg) {
  const std::size_t bytes =
      kChunk * model_->weights_->config.hidden_size * sizeof(float);
  const auto alloc = [&](float** ptr, const char* what) {
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, bytes), error_msg, what))
      return false;
    *ptr = static_cast<float*>(dev);
    arena_.push_back(dev);
    return true;
  };
  // A drafter reads one set of taps, so only that set is captured. Its last
  // tap is d_hidden_ itself.
  eagle_taps_ = model_->dspark_->kind() == DsparkModel::Kind::kEagle3;
  if (eagle_taps_)
    return alloc(&d_eagle1_, "d_eagle1") && alloc(&d_eagle2_, "d_eagle2") &&
           alloc(&d_eagle3_, "d_eagle3");
  return alloc(&d_dspark_h5_, "d_dspark_h5") &&
         alloc(&d_dspark_h23_, "d_dspark_h23") &&
         alloc(&d_dspark_h41_, "d_dspark_h41");
}

bool Session::Init(std::string* error_msg) {
  if (!InitScratch(ScratchRole::kSession, error_msg))
    return false;
  const auto& cfg = model_->weights_->config;
  const std::size_t ctx = model_->MaxContext();
  const std::size_t h = cfg.hidden_size;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;

  const std::uint32_t num_loop_layers =
      (cfg.loop_core_end > cfg.loop_core_start)
          ? (cfg.loop_core_end - cfg.loop_core_start)
          : 0U;
  k_cache_.assign(static_cast<std::size_t>(cfg.num_layers) + 2U * num_loop_layers,
                  nullptr);
  v_cache_.assign(static_cast<std::size_t>(cfg.num_layers) + 2U * num_loop_layers,
                  nullptr);
  sconv_k_.assign(cfg.num_layers, nullptr);
  sconv_v_.assign(cfg.num_layers, nullptr);
  sconv_pa_.assign(cfg.num_layers, nullptr);
  sconv_pm_.assign(cfg.num_layers, nullptr);
  kv_backup_k_.clear();
  kv_backup_v_.clear();
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const bool is_loop =
        (l >= cfg.loop_core_start && l < cfg.loop_core_end);
    const std::uint32_t pass_slots = is_loop ? 3 : 1;
    // Ring-windowed KV: SWA layers keep only the last sliding_window rows
    // (all reads stay within [cur - window + 1, cur]); global layers
    // (blk.5/11/17/23, is_swa_layer) keep the full context.
    const bool is_global_layer =
        l < cfg.is_swa_layer.size() && cfg.is_swa_layer[l];
    const std::size_t kv_rows =
        is_global_layer ? ctx : static_cast<std::size_t>(cfg.sliding_window);
    const std::size_t kv_bytes_k = kv_rows * kv_row_stride_k_;
    const std::size_t kv_bytes_v = kv_rows * kv_row_stride_v_;
    auto alloc_kv_plane = [&](std::size_t plane_idx) -> bool {
      void *k = nullptr, *v = nullptr;
      if (!Check(hipMalloc(&k, kv_bytes_k), error_msg, "k_cache alloc") ||
          !Check(hipMalloc(&v, kv_bytes_v), error_msg, "v_cache alloc")) {
        if (k != nullptr) (void)hipFree(k);
        return false;
      }
      k_cache_[plane_idx] = k;
      v_cache_[plane_idx] = v;
      return true;
    };
    if (!alloc_kv_plane(l)) return false;
    if (is_loop) {
      const std::size_t li = l - cfg.loop_core_start;
      if (!alloc_kv_plane(static_cast<std::size_t>(cfg.num_layers) + li) ||
          !alloc_kv_plane(static_cast<std::size_t>(cfg.num_layers) +
                          num_loop_layers + li)) {
        return false;
      }
    }
    auto alloc_state = [&](std::vector<void*>& vec, std::size_t dim) -> bool {
      void* s = nullptr;
      if (!Check(hipMalloc(&s, pass_slots * dim * 3 * sizeof(float)), error_msg,
                 "sconv state alloc")) {
        return false;
      }
      if (!Check(hipMemset(s, 0, pass_slots * dim * 3 * sizeof(float)),
                 error_msg, "sconv state zero")) {
        (void)hipFree(s);
        return false;
      }
      vec[l] = s;
      return true;
    };
    if (!alloc_state(sconv_k_, kv_dim) || !alloc_state(sconv_v_, kv_dim) ||
        !alloc_state(sconv_pa_, h) || !alloc_state(sconv_pm_, h)) {
      return false;
    }

  }

  // Scalar-tensor type contracts (loud failures, never silent casts).
  const auto& w = *model_->weights_;
  for (const auto& l : w.layers) {
    if (!F32Check(l.attn_norm, "attn_norm", error_msg) ||
        !F32Check(l.attn_q_inp_norm, "attn_q_inp_norm", error_msg) ||
        !F32Check(l.attn_k_inp_norm, "attn_k_inp_norm", error_msg) ||
        !F32Check(l.attn_v_inp_norm, "attn_v_inp_norm", error_msg) ||
        !F32Check(l.attn_rel_clip, "attn_rel_clip", error_msg) ||
        !F32Check(l.attn_q_clip, "attn_q_clip", error_msg) ||
        !F32Check(l.attn_rel_bias, "attn_rel_bias", error_msg) ||
        !F32Check(l.ffn_norm, "ffn_norm", error_msg) ||
        !F32Check(l.exp_probs_b, "exp_probs_b", error_msg) ||
        !F32Check(l.attn_res_query, "attn_res_query", error_msg) ||
        !F32Check(l.ffn_res_query, "ffn_res_query", error_msg)) {
      return false;
    }
  }
  if (!F32Check(w.token_embd_norm, "token_embd_norm", error_msg) ||
      !F32Check(w.output_norm, "output_norm", error_msg) ||
      !F32Check(w.loop_kv_res_query, "loop_kv_res_query", error_msg) ||
      !F32Check(w.loop_res_query, "loop_res_query", error_msg) ||
      !F32Check(w.output_res_query, "output_res_query", error_msg)) {
    return false;
  }

  if (model_->dspark_ != nullptr) {
    dspark_ = DsparkSession::Create(*model_->dspark_,
                                    static_cast<std::uint32_t>(ctx),
                                    vocab_rows_, stream_, error_msg);
    if (!dspark_) return false;
    auto alloc_arena = [&](auto*& ptr, std::size_t bytes, const char* what) {
      void* dev = nullptr;
      if (!Check(hipMalloc(&dev, bytes), error_msg, what)) return false;
      ptr = reinterpret_cast<std::remove_reference_t<decltype(ptr)>>(dev);
      arena_.push_back(dev);
      return true;
    };
    if (!alloc_arena(d_all_argmax_,
                     DsparkModel::kBlockSize * sizeof(std::int32_t),
                     "d_all_argmax") ||
        !alloc_arena(
            d_ring_rows_,
            k_cache_.size() * DsparkModel::kBlockSize *
                (static_cast<std::size_t>(kv_row_stride_k_) + kv_row_stride_v_),
            "d_ring_rows")) {
      return false;
    }
    sconv_bk_k_.assign(cfg.num_layers, nullptr);
    sconv_bk_v_.assign(cfg.num_layers, nullptr);
    sconv_bk_pa_.assign(cfg.num_layers, nullptr);
    sconv_bk_pm_.assign(cfg.num_layers, nullptr);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
      const bool is_loop =
          (l >= cfg.loop_core_start && l < cfg.loop_core_end);
      const std::uint32_t pass_slots = is_loop ? 3 : 1;
      auto alloc_bk = [&](std::vector<void*>& vec, std::size_t dim) -> bool {
        void* s = nullptr;
        if (!Check(hipMalloc(&s, static_cast<std::size_t>(DsparkModel::kBlockSize) *
                                     pass_slots * dim * 3 * sizeof(float)),
                   error_msg, "sconv backup alloc")) {
          return false;
        }
        vec[l] = s;
        return true;
      };
      if (!alloc_bk(sconv_bk_k_, kv_dim) || !alloc_bk(sconv_bk_v_, kv_dim) ||
          !alloc_bk(sconv_bk_pa_, h) || !alloc_bk(sconv_bk_pm_, h)) {
        return false;
      }
    }
  }

  host_logits_.assign(vocab_rows_, 0.0F);
  return true;
}

void Session::ResetStreamState() {
  const auto& cfg = model_->weights_->config;
  const std::size_t h = cfg.hidden_size;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const bool is_loop =
        (l >= cfg.loop_core_start && l < cfg.loop_core_end);
    const std::size_t rep = is_loop ? 3 : 1;
    (void)hipMemsetAsync(sconv_k_[l], 0, rep * kv_dim * 3 * sizeof(float),
                         stream_);
    (void)hipMemsetAsync(sconv_v_[l], 0, rep * kv_dim * 3 * sizeof(float),
                         stream_);
    (void)hipMemsetAsync(sconv_pa_[l], 0, rep * h * 3 * sizeof(float),
                         stream_);
    (void)hipMemsetAsync(sconv_pm_[l], 0, rep * h * 3 * sizeof(float),
                         stream_);
  }
}
bool LoopTensorsEmpty(const LoopTensors& lt) {
  return lt.down.empty() && lt.forget.empty() && lt.gain.empty();
}

bool Session::FuseHidden(const float* h, const float* msg,
                         const LoopTensors& lt, float* out, std::uint32_t n,
                         bool half, std::string* error_msg) {
  auto prof_fh = std::chrono::steady_clock::now();
  (void)ProfTick(stream_, &prof_fh);
  const auto& cfg = model_->weights_->config;
  const std::size_t hs = cfg.hidden_size;
  const std::uint32_t rank = cfg.loop_gate_rank;
  if (n <= 8U && lt.down.type == core::GgmlType::kF16 &&
      lt.forget.type == core::GgmlType::kF16 &&
      lt.gain.type == core::GgmlType::kF16 && rank <= 64U && (hs % 8U) == 0U) {
    kernels::FusedPairNormDown(
        h, msg, static_cast<const __half*>(lt.down.device), d_g64_, n,
        static_cast<std::uint32_t>(hs), rank, cfg.rms_norm_eps, stream_);
    kernels::FuseGateProjApply(
        h, msg, d_g64_, static_cast<const __half*>(lt.forget.device),
        static_cast<const __half*>(lt.gain.device), out, n,
        static_cast<std::uint32_t>(hs), rank, stream_);
    g_prof.fuse_hidden_ms += ProfTick(stream_, &prof_fh);
    (void)error_msg;
    return true;
  }
  const bool wide = n > core::compute::gemm::kQuantGemvMultiMaxTokens &&
                    lt.down.type == core::GgmlType::kF16;
  const auto as_half = [](const float* p) {
    return reinterpret_cast<const __half*>(p);
  };
  if (half)
    kernels::PairNormConcat(as_half(h), as_half(msg), d_x16_, n,
                            static_cast<std::uint32_t>(hs), cfg.rms_norm_eps,
                            stream_);
  else
    kernels::PairNormConcat(h, msg, d_pair_, wide ? d_x16_ : nullptr, n,
                            static_cast<std::uint32_t>(hs), cfg.rms_norm_eps,
                            stream_);
  if (wide) {
    if (core::compute::gemm::QuantGemmPrefill(
            lt.down.device, static_cast<int>(lt.down.type), d_x16_, d_g64_, n,
            rank, hs * 2, d_wdq_, wdq_elems_ * 2,
            stream_) != ::mbufo::core::quant::Status::kOk) {
      if (error_msg != nullptr)
        *error_msg = "inkling: loop down projection";
      return false;
    }
  } else {
    InklingGemm(lt.down, d_pair_, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_,
                preq_bytes_, d_g64_, n, rank,
                static_cast<std::uint32_t>(hs) * 2, stream_);
  }
  if (half) {
    kernels::FuseGateProjApply(as_half(h), as_half(msg), d_g64_,
                               static_cast<const __half*>(lt.forget.device),
                               static_cast<const __half*>(lt.gain.device),
                               reinterpret_cast<__half*>(out), n,
                               static_cast<std::uint32_t>(hs), stream_);
  } else if (lt.forget.type == core::GgmlType::kF16 &&
             lt.gain.type == core::GgmlType::kF16 &&
             ((n <= 8U && rank <= 64U) || (n > 8U && rank == 64U))) {
    kernels::FuseGateProjApply(
        h, msg, d_g64_, static_cast<const __half*>(lt.forget.device),
        static_cast<const __half*>(lt.gain.device), out, n,
        static_cast<std::uint32_t>(hs), rank, stream_);
  } else {
    InklingGemm(lt.forget, d_g64_, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_,
                preq_bytes_, d_fg_, n, static_cast<std::uint32_t>(hs), rank,
                stream_);
    InklingGemm(lt.gain, d_g64_, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_,
                preq_bytes_, d_mg_, n, static_cast<std::uint32_t>(hs), rank,
                stream_);
    kernels::GateFuseApply(h, msg, d_fg_, d_mg_, out, n,
                           static_cast<std::uint32_t>(hs), stream_);
  }
  g_prof.fuse_hidden_ms += ProfTick(stream_, &prof_fh);
  (void)error_msg;
  return true;
}

// True when every projection of the layer has an F16-activation GEMM and no
// diagnostic needs the F32 rows.
bool UsesF16Stream(const LayerWeights& lw, bool is_global, std::uint32_t n) {
  namespace gemm = core::compute::gemm;
  if (n <= gemm::kQuantGemvMultiMaxTokens || InklingDebugEnabled() ||
      ParityEnabled()) {
    return false;
  }
  const auto routed = [](const TensorRef& w) {
    return w.type == core::GgmlType::kQ8_0 || w.type == core::GgmlType::kQ4_0;
  };
  const auto dense = [](const TensorRef& w) {
    return w.device != nullptr &&
           gemm::DequantRowBytes(static_cast<int>(w.type), w.cols) != 0;
  };
  const bool moe_ok =
      lw.has_trellis ||
      (routed(lw.ffn_gate_up_exps) && routed(lw.ffn_down_exps));
  return moe_ok &&
         dense(lw.wq) && dense(lw.wk) && dense(lw.wv) && dense(lw.wo) &&
         dense(lw.attn_gate) && dense(lw.attn_rel) &&
         dense(lw.attn_sink_proj) && dense(lw.ffn_gate_inp) &&
         (!is_global ||
          (dense(lw.attn_k_conv_proj) && dense(lw.attn_v_conv_proj)));
}

bool Session::HalfMixes(std::uint32_t layer, std::uint32_t n) const {
  const auto& cfg = model_->weights_->config;
  const auto& lw = model_->weights_->layers[layer];
  if (!UsesF16Stream(lw, lw.is_swa, n) || lw.attn_res_query.empty() ||
      lw.ffn_res_query.empty() || (lw.is_swa && lw.attn_res_query.rows != 3U) ||
      !kernels::HalfRowsSupported(cfg.hidden_size))
    return false;
  if (layer < cfg.loop_core_start || layer >= cfg.loop_core_end)
    return true;
  const auto fused = [](const LoopTensors& t) {
    return !LoopTensorsEmpty(t) && t.down.type == core::GgmlType::kF16 &&
           t.forget.type == core::GgmlType::kF16 &&
           t.gain.type == core::GgmlType::kF16;
  };
  return cfg.loop_gate_rank == 64U && fused(lw.loop_attn) && fused(lw.loop_k) &&
         fused(lw.loop_v) && fused(lw.loop_mlp);
}

bool Session::ForwardMoeTrellis(const LayerWeights& lw, const float* ffn_in,
                                const __half* ffn_in16, float* moe_out,
                                std::uint32_t n, std::uint32_t layer,
                                std::string* error_msg) {
  auto prof_t = std::chrono::steady_clock::now();
  namespace gemm = core::compute::gemm;
  const auto& cfg = model_->weights_->config;
  const std::size_t h = cfg.hidden_size;
  const std::size_t fused = static_cast<std::size_t>(cfg.expert_ffn_size) * 2;
  const std::size_t ff = cfg.expert_ffn_size;
  const std::size_t experts = cfg.expert_count;
  const std::size_t slots = static_cast<std::size_t>(n) * kTopK;

  auto make_view = [&](const TrellisExpertWeights& tw, std::uint32_t rows,
                       std::uint32_t cols) {
    gemm::TrellisExpertView v;
    v.tiles = static_cast<const std::uint32_t*>(tw.data.device);
    v.index = static_cast<const std::int32_t*>(tw.index.device);
    v.scale = static_cast<const float*>(tw.scale.device);
    v.codebook = static_cast<const std::int32_t*>(
        model_->weights_->trellis_codebook.device);
    v.rows = rows;
    v.cols = cols;
    return v;
  };
  const auto gu_view = make_view(lw.trellis_gu, static_cast<std::uint32_t>(fused),
                                 static_cast<std::uint32_t>(h));
  const auto dn_view = make_view(lw.trellis_dn, static_cast<std::uint32_t>(h),
                                 static_cast<std::uint32_t>(ff));
  const float* gu_sign = static_cast<const float*>(lw.trellis_gu.rot_sign.device);
  const float* gu_q = static_cast<const float*>(lw.trellis_gu.rot_q.device);
  const float* dn_sign = static_cast<const float*>(lw.trellis_dn.rot_sign.device);
  const float* dn_q = static_cast<const float*>(lw.trellis_dn.rot_q.device);
  const std::uint32_t gu_nq = static_cast<std::uint32_t>(lw.trellis_gu.rot_q.rows);
  const std::uint32_t dn_nq = static_cast<std::uint32_t>(lw.trellis_dn.rot_q.rows);
  auto fail = [&](const char* what) {
    if (error_msg != nullptr) *error_msg = what;
    return false;
  };

  // Rotate + int8-quantize input tokens ONCE (shared by all top-k experts).
  const bool rot_gu_ok =
      (ffn_in16 != nullptr)
          ? gemm::LaunchTrellisRotateQuantizeF16(
                ffn_in16, gu_sign, gu_q, gu_nq,
                static_cast<std::uint32_t>(h) / gu_nq, d_trellis_q_,
                d_trellis_scale_, n, static_cast<std::uint32_t>(h), stream_)
          : gemm::LaunchTrellisRotateQuantize(
                ffn_in, gu_sign, gu_q, gu_nq,
                static_cast<std::uint32_t>(h) / gu_nq, d_trellis_q_,
                d_trellis_scale_, n, static_cast<std::uint32_t>(h), stream_);
  if (!rot_gu_ok) {
    return fail("inkling: trellis gate/up rotate");
  }

  if (n == 1) {
    // Single-token decode (hipGraph-capturable): separate 9-block gate/up
    // (100% full-block utilization vs 5-block GateUpSitu with 50% idle tail
    // block) followed by fused situ+rotate+quantize directly into d_trellis_q_.
    if (!gemm::LaunchTrellisMoeMatvecSlots(
            gu_view, d_trellis_q_, d_trellis_scale_, d_exp_ids_, d_expert_gu_,
            static_cast<std::uint32_t>(slots), kTopK, false, stream_)) {
      return fail("inkling: trellis gate/up matvec");
    }
    if (!gemm::LaunchTrellisSituRotateQuantize(
            d_expert_gu_, dn_sign, dn_q, dn_nq,
            static_cast<std::uint32_t>(ff) / dn_nq, d_trellis_q_,
            d_trellis_scale_, static_cast<std::uint32_t>(slots),
            static_cast<std::uint32_t>(ff), stream_)) {
      return fail("inkling: trellis situ+rotate");
    }
    if (!gemm::LaunchTrellisMoeMatvecSlots(
            dn_view, d_trellis_q_, d_trellis_scale_, d_exp_ids_,
            d_expert_down_, static_cast<std::uint32_t>(slots), kTopK, true,
            stream_)) {
      return fail("inkling: trellis down matvec");
    }
    gemm::MoeEpilogue(d_expert_down_, d_exp_weights_, moe_out, n, kTopK,
                      static_cast<std::uint32_t>(h), stream_);
    g_prof.moe_exps_ms += ProfTick(stream_, &prof_t);
    return true;
  }

  // Multi-token (speculative verify n=2..8 and prefill n>8): 100% GPU-routed
  // tiled matmul over compacted expert buckets, zero CPU sync.
  gemm::ExpertCounts(d_exp_ids_, d_moe_counts_, n,
                     static_cast<std::uint32_t>(experts), kTopK, stream_);
  gemm::RoutedCompact(d_exp_ids_, d_moe_counts_, d_moe_pad_bounds_,
                      d_moe_cursors_, d_moe_rows_token_, d_moe_rows_slot_,
                      n, kTopK, static_cast<std::uint32_t>(experts), stream_);
  const std::uint32_t tile_rows =
      n <= 8U ? 4U : (n >= 512U ? 64U : (n >= 128U ? 32U : 16U));
  auto* const offload =
      n >= kExpertOffloadMinTokens && model_->fusion_ != nullptr
          ? model_->fusion_->ExpertOffload()
          : nullptr;
  if (offload != nullptr) {
    // Hot experts run on the NPU, the long tail on the routed GPU kernels.
    core::quant::trellis::TrellisHotRows hot;
    // GPU milliseconds per visit that the other chunk's attention adds beside
    // this one; most of it reads the whole context.
    constexpr double kBesideMs = 8.0;
    constexpr double kBesideMsPerKey = 0.0008;
    const std::uint32_t lane = order_ != nullptr ? order_->index : 0U;
    const double gpu_ms =
        order_ != nullptr ? kBesideMs + kBesideMsPerKey * segs_[0].pos : 0.0;
    if (!offload->Plan(lane, gpu_ms, layer, d_moe_counts_, d_moe_pad_bounds_, n,
                       stream_, &hot, error_msg)) {
      return false;
    }
    const auto submit = [&](core::engine::FusionExpertPhase phase,
                            core::engine::FusionTicket* ticket) {
      return offload->SubmitAsync(lane, phase, stream_, ticket, error_msg);
    };
    const auto max_tiles = static_cast<std::uint32_t>(
        std::min<std::size_t>(moe_tile_cap_, (slots + 63U) / 64U + experts));
    auto* cold_out = reinterpret_cast<__half*>(hot.cold_out);
    core::engine::FusionTicket ticket{};
    gemm::LaunchTrellisGatherHotRows(d_trellis_q_, d_trellis_scale_,
                                     d_moe_rows_token_, d_moe_rows_slot_, hot,
                                     static_cast<std::uint32_t>(h), stream_);
    if (!submit(core::engine::FusionExpertPhase::kGateUp, &ticket))
      return false;
    kernels::BuildRoutedTiles(hot.gpu_counts,
                              static_cast<std::uint32_t>(experts), 64U,
                              d_moe_tiles_, d_moe_n_tiles_, stream_);
    if (hot.cold_rows != 0 &&
        !gemm::LaunchTrellisRoutedMatmul(
            gu_view, d_trellis_q_, d_trellis_scale_, d_moe_tiles_, max_tiles,
            64U, d_moe_pad_bounds_, d_moe_rows_token_, hot.cold_row, cold_out,
            nullptr, stream_, d_moe_n_tiles_)) {
      return fail("inkling: trellis routed gate/up");
    }
    if (!model_->fusion_->DrainGroup(ticket, error_msg))
      return false;
    if (!gemm::LaunchTrellisSituRotateHotRows(
            hot, gu_view.scale, dn_sign, dn_q, dn_nq,
            static_cast<std::uint32_t>(ff), stream_)) {
      return fail("inkling: trellis hot situ+rotate");
    }
    if (!submit(core::engine::FusionExpertPhase::kDown, &ticket))
      return false;
    if (!gemm::LaunchTrellisSituRotateColdRows(
            hot, d_moe_rows_slot_, dn_sign, dn_q, dn_nq, d_trellis_q_,
            d_trellis_scale_, static_cast<std::uint32_t>(ff), stream_)) {
      return fail("inkling: trellis cold situ+rotate");
    }
    if (hot.cold_rows != 0 &&
        !gemm::LaunchTrellisRoutedMatmul(
            dn_view, d_trellis_q_, d_trellis_scale_, d_moe_tiles_, max_tiles,
            64U, d_moe_pad_bounds_, d_moe_rows_slot_, hot.cold_row, cold_out,
            nullptr, stream_, d_moe_n_tiles_)) {
      return fail("inkling: trellis routed down");
    }
    if (!model_->fusion_->DrainGroup(ticket, error_msg))
      return false;
    gemm::LaunchTrellisMixedEpilogue(hot, dn_view.scale, d_exp_weights_,
                                     moe_out, n, kTopK,
                                     static_cast<std::uint32_t>(h), stream_);
    g_prof.moe_exps_ms += ProfTick(stream_, &prof_t);
    return true;
  }
  auto* dn_half = reinterpret_cast<__half*>(d_expert_down_);
  kernels::BuildRoutedTiles(d_moe_counts_, static_cast<std::uint32_t>(experts),
                            tile_rows, d_moe_tiles_, d_moe_n_tiles_, stream_);
  const std::uint32_t max_tiles = static_cast<std::uint32_t>(
      std::min<std::size_t>(
          moe_tile_cap_,
          (n <= 8U) ? slots : ((slots + tile_rows - 1) / tile_rows + experts)));
  if (max_tiles == 0 || max_tiles > moe_tile_cap_) {
    return fail("inkling: trellis routed tile cap exceeded");
  }
  auto* gu_half = reinterpret_cast<__half*>(d_expert_gu_);
  if (!gemm::LaunchTrellisRoutedMatmul(
          gu_view, d_trellis_q_, d_trellis_scale_, d_moe_tiles_, max_tiles,
          tile_rows, d_moe_pad_bounds_, d_moe_rows_token_, d_moe_rows_slot_,
          gu_half, nullptr, stream_, d_moe_n_tiles_)) {
    return fail("inkling: trellis routed gate/up");
  }
  if (!gemm::LaunchTrellisSituRotateQuantizeHalf(
          gu_half, dn_sign, dn_q, dn_nq,
          static_cast<std::uint32_t>(ff) / dn_nq, d_trellis_q_,
          d_trellis_scale_, static_cast<std::uint32_t>(slots),
          static_cast<std::uint32_t>(ff), stream_)) {
    return fail("inkling: trellis situ+rotate");
  }
  if (!gemm::LaunchTrellisRoutedMatmul(
          dn_view, d_trellis_q_, d_trellis_scale_, d_moe_tiles_, max_tiles,
          tile_rows, d_moe_pad_bounds_, d_moe_rows_slot_, d_moe_rows_slot_,
          dn_half, nullptr, stream_, d_moe_n_tiles_)) {
    return fail("inkling: trellis routed down");
  }
  kernels::MoeEpilogueHalf(dn_half, d_exp_weights_, moe_out, n, kTopK,
                           static_cast<std::uint32_t>(h), stream_);
  g_prof.moe_exps_ms += ProfTick(stream_, &prof_t);
  return true;
}

bool Session::ForwardMoe(const LayerWeights& lw, const float* ffn_in,
                         const __half* ffn_in16, float* moe_out,
                         std::uint32_t n, std::uint32_t layer,
                         std::string* error_msg) {
  namespace gemm = core::compute::gemm;
  const auto& cfg = model_->weights_->config;
  const std::size_t h = cfg.hidden_size;
  const std::size_t fused = static_cast<std::size_t>(cfg.expert_ffn_size) * 2;
  const std::size_t ff = cfg.expert_ffn_size;
  const std::size_t experts = cfg.expert_count;
  const std::size_t slots = static_cast<std::size_t>(n) * kTopK;

  auto prof_t = std::chrono::steady_clock::now();
  if (ffn_in16 == nullptr) {
    InklingGemm(lw.ffn_gate_inp, ffn_in, d_x16_, d_wdq_, wdq_elems_ * 2,
                d_preq_, preq_bytes_, d_router_logits_, n,
                static_cast<std::uint32_t>(experts),
                static_cast<std::uint32_t>(h), stream_);
  } else if (gemm::QuantGemmPrefill(lw.ffn_gate_inp.device,
                                    static_cast<int>(lw.ffn_gate_inp.type),
                                    ffn_in16, d_router_logits_, n, experts, h,
                                    d_wdq_, wdq_elems_ * 2, stream_) !=
             ::mbufo::core::quant::Status::kOk) {
    if (error_msg != nullptr)
      *error_msg = "inkling: router projection";
    return false;
  }
    kernels::SigmoidRouterTop8(
        d_router_logits_, static_cast<const float*>(lw.exp_probs_b.device),
        d_exp_ids_, d_exp_weights_, n, static_cast<std::uint32_t>(experts),
        cfg.expert_weights_scale, stream_);
    DbgRouterDump(layer, d_exp_ids_, d_exp_weights_, n, kTopK,
                  d_router_logits_, static_cast<std::uint32_t>(experts),
                  static_cast<const float*>(lw.exp_probs_b.device), stream_);

  // Trellis-packed experts (Neutrino-2): format selected by tensor
  // presence at load, dispatched here by weight descriptor, not by flag.
  if (lw.has_trellis) {
    return ForwardMoeTrellis(lw, ffn_in, ffn_in16, moe_out, n, layer,
                             error_msg);
  }

  auto map_moe_wt = [](core::GgmlType tp, gemm::WeightType* out) -> bool {
    if (tp == core::GgmlType::kQ8_0) { *out = gemm::WeightType::kQ8_0; return true; }
    if (tp == core::GgmlType::kQ4_0) { *out = gemm::WeightType::kQ4_0; return true; }
    return false;
  };
  gemm::WeightType gu_wt = gemm::WeightType::kQ8_0;
  gemm::WeightType down_wt = gemm::WeightType::kQ8_0;
  const bool moe_wt_ok =
      map_moe_wt(lw.ffn_gate_up_exps.type, &gu_wt) &&
      map_moe_wt(lw.ffn_down_exps.type, &down_wt);

  if (n <= 8 && !InklingDebugEnabled() && moe_wt_ok) {
    const bool q8_gu_ok =
        preq_bytes_ >= gemm::NarrowQ80PrequantBytes(n, h) &&
        gemm::PrequantizeQ8_1(ffn_in, d_preq_, n, h, stream_) == 0 &&
        gemm::LaunchMoeWaveGateUpQ8(
            lw.ffn_gate_up_exps.device, gu_wt,
            lw.ffn_gate_up_exps.RowBytes(),
            lw.ffn_gate_up_exps.ExpertStrideBytes(), d_preq_,
            gemm::NarrowQ80PrequantStrideBlocks(h), d_exp_ids_, d_expert_act_,
            static_cast<std::uint32_t>(slots), kTopK,
            static_cast<std::uint32_t>(ff), static_cast<std::uint32_t>(h),
            gemm::MoeGateAct::kSituSoftcap, stream_);
    const bool gu_ok =
        q8_gu_ok ||
        gemm::LaunchMoeWaveGateUp(
            lw.ffn_gate_up_exps.device, gu_wt,
            lw.ffn_gate_up_exps.RowBytes(),
            lw.ffn_gate_up_exps.ExpertStrideBytes(), ffn_in, d_exp_ids_,
            d_expert_act_, static_cast<std::uint32_t>(slots), kTopK,
            static_cast<std::uint32_t>(ff), static_cast<std::uint32_t>(h),
            gemm::MoeGateAct::kSituSoftcap, stream_);
    const bool q8_dn_ok =
        gu_ok &&
        preq_bytes_ >= gemm::NarrowQ80PrequantBytes(slots, ff) &&
        gemm::PrequantizeQ8_1(d_expert_act_, d_preq_, slots, ff, stream_) == 0 &&
        gemm::LaunchMoeWaveDownQ8(
            lw.ffn_down_exps.device, down_wt,
            lw.ffn_down_exps.RowBytes(), lw.ffn_down_exps.ExpertStrideBytes(),
            d_preq_, gemm::NarrowQ80PrequantStrideBlocks(ff), d_exp_ids_,
            d_expert_down_, static_cast<std::uint32_t>(slots),
            static_cast<std::uint32_t>(h), static_cast<std::uint32_t>(ff),
            stream_);
    if (gu_ok &&
        (q8_dn_ok ||
         gemm::LaunchMoeWaveDown(
             lw.ffn_down_exps.device, down_wt,
             lw.ffn_down_exps.RowBytes(), lw.ffn_down_exps.ExpertStrideBytes(),
             d_expert_act_, d_exp_ids_, d_expert_down_,
             static_cast<std::uint32_t>(slots), static_cast<std::uint32_t>(h),
             static_cast<std::uint32_t>(ff), stream_))) {
      gemm::MoeEpilogue(d_expert_down_, d_exp_weights_, moe_out, n, kTopK,
                        static_cast<std::uint32_t>(h), stream_);
      g_prof.moe_exps_ms += ProfTick(stream_, &prof_t);
      return true;
    }
  }

  if (n > 8 && !InklingDebugEnabled() && moe_wt_ok) {
    gemm::ExpertCounts(d_exp_ids_, d_moe_counts_, n,
                       static_cast<std::uint32_t>(experts), kTopK, stream_);
    gemm::RoutedCompact(d_exp_ids_, d_moe_counts_, d_moe_pad_bounds_,
                        d_moe_cursors_, d_moe_rows_token_, d_moe_rows_slot_,
                        n, kTopK, static_cast<std::uint32_t>(experts), stream_);
    const std::uint32_t tile_rows =
        slots >= static_cast<std::size_t>(64) * experts ? 128U
        : (slots >= static_cast<std::size_t>(32) * experts)
            ? 64U
            : ((slots >= static_cast<std::size_t>(16) * experts) ? 48U : 16U);
    kernels::BuildRoutedTiles(d_moe_counts_,
                              static_cast<std::uint32_t>(experts), tile_rows,
                              d_moe_tiles_, d_moe_n_tiles_, stream_);
    const std::uint32_t max_tiles = static_cast<std::uint32_t>(
        std::min<std::size_t>(moe_tile_cap_, (slots + tile_rows - 1) / tile_rows + experts));
    if (max_tiles > 0 && max_tiles <= moe_tile_cap_ &&
        (ffn_in16 != nullptr ||
         gemm::ConvertF32ToF16(ffn_in, d_expert_in16_,
                               static_cast<std::size_t>(n) * h, stream_)) &&
        gemm::RoutedF16Gemm(lw.ffn_gate_up_exps.device, gu_wt,
                            ffn_in16 != nullptr ? ffn_in16 : d_expert_in16_,
                            d_moe_tiles_, max_tiles, tile_rows,
                            d_moe_pad_bounds_, d_moe_rows_token_,
                            d_moe_rows_slot_, nullptr, nullptr,
                            reinterpret_cast<__half*>(d_expert_gu_), fused, h,
                            stream_, d_moe_n_tiles_)) {
      kernels::SituFuseHalfToF16(reinterpret_cast<const __half*>(d_expert_gu_),
                                 d_expert_act16_,
                                 static_cast<std::uint32_t>(slots),
                                 static_cast<std::uint32_t>(ff), stream_);
      if (gemm::RoutedF16Gemm(
              lw.ffn_down_exps.device, down_wt,
              d_expert_act16_, d_moe_tiles_, max_tiles, tile_rows,
              d_moe_pad_bounds_, d_moe_rows_slot_, d_moe_rows_slot_, nullptr,
              nullptr, reinterpret_cast<__half*>(d_expert_down_), h, ff,
              stream_, d_moe_n_tiles_)) {
        kernels::MoeEpilogueHalf(
            reinterpret_cast<const __half*>(d_expert_down_), d_exp_weights_,
            moe_out, n, kTopK, static_cast<std::uint32_t>(h), stream_);
        g_prof.moe_exps_ms += ProfTick(stream_, &prof_t);
        return true;
      }
    }
  }

  if (ffn_in16 != nullptr) {
    if (error_msg != nullptr)
      *error_msg = "inkling: routed expert launch";
    return false;
  }
  std::vector<std::int32_t> host_ids(slots);
  std::vector<float> host_w(slots);
  if (!Check(hipMemcpyAsync(host_ids.data(), d_exp_ids_,
                            slots * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost, stream_),
             error_msg, "copy router ids") ||
      !Check(hipMemcpyAsync(host_w.data(), d_exp_weights_,
                            slots * sizeof(float), hipMemcpyDeviceToHost,
                            stream_),
             error_msg, "copy router weights") ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync router")) {
    return false;
  }

    if (InklingDebugEnabled()) {
    CheckFiniteHost("moe-router-w", host_w.data(), host_w.size());
    CheckFinite("moe-router-logits", d_router_logits_,
                static_cast<std::size_t>(n) * experts, stream_);
  }
  if (!Check(hipMemsetAsync(moe_out, 0, static_cast<std::size_t>(n) * h *
                                            sizeof(float),
                            stream_),
             error_msg, "zero moe_out")) {
    return false;
  }

  g_prof.moe_router_ms += ProfTick(stream_, &prof_t);
  const void* gu_dev = lw.ffn_gate_up_exps.device;
  const void* down_dev = lw.ffn_down_exps.device;
  const std::uint64_t gu_stride = lw.ffn_gate_up_exps.ExpertStrideBytes();
  const std::uint64_t down_stride = lw.ffn_down_exps.ExpertStrideBytes();
  std::vector<std::int32_t> row_list;
  row_list.reserve(n);
  std::vector<float> w_list;
  w_list.reserve(n);

  for (std::uint32_t e = 0; e < experts; ++e) {
    row_list.clear();
    w_list.clear();
    for (std::size_t s = 0; s < slots; ++s) {
      if (host_ids[s] == static_cast<std::int32_t>(e)) {
        row_list.push_back(static_cast<std::int32_t>(s / kTopK));
        w_list.push_back(host_w[s]);
      }
    }
    if (row_list.empty()) continue;
    const std::uint32_t b = static_cast<std::uint32_t>(row_list.size());
    if (!Check(hipMemcpyAsync(d_exp_ids_, row_list.data(),
                              static_cast<std::size_t>(b) * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error_msg, "upload expert rows") ||
        !Check(hipMemcpyAsync(d_exp_weights_, w_list.data(),
                              static_cast<std::size_t>(b) * sizeof(float),
                              hipMemcpyHostToDevice, stream_),
               error_msg, "upload expert weights")) {
      return false;
    }
    kernels::GatherRows(ffn_in, d_exp_ids_, d_expert_down_, b,
                        static_cast<std::uint32_t>(h), stream_);
    if (!gemm::ConvertF32ToF16(d_expert_down_, d_expert_in16_,
                               static_cast<std::size_t>(b) * h, stream_)) {
      if (error_msg != nullptr) *error_msg = "inkling: expert gather convert";
      return false;
    }
    const auto* gu_ptr = static_cast<const std::uint8_t*>(gu_dev) +
                         static_cast<std::size_t>(e) * gu_stride;
    const auto* down_ptr = static_cast<const std::uint8_t*>(down_dev) +
                           static_cast<std::size_t>(e) * down_stride;
    const std::uint64_t gu_row = lw.ffn_gate_up_exps.RowBytes();
    const std::uint64_t down_row = lw.ffn_down_exps.RowBytes();
    bool ok =
        gemm::QuantGemmPrefill(gu_ptr, static_cast<int>(lw.ffn_gate_up_exps.type),
                               d_expert_in16_, d_expert_gu_, b,
                               static_cast<std::size_t>(fused),
                               h, d_wdq_, wdq_elems_ * 2, stream_) ==
        ::mbufo::core::quant::Status::kOk;
    if (!ok) {
      for (std::uint32_t r = 0; r < b; ++r) {
        gemm::GemvBatched(gu_ptr, static_cast<int>(lw.ffn_gate_up_exps.type),
                          gu_row, h,
                          d_expert_down_ + static_cast<std::size_t>(r) * h,
                          d_expert_gu_ + static_cast<std::size_t>(r) * fused, 1,
                          static_cast<std::uint32_t>(fused), 0.0F, stream_);
      }
    }
    kernels::SituFuse(d_expert_gu_, d_expert_act_, b,
                      static_cast<std::uint32_t>(ff), stream_);
    if (!gemm::ConvertF32ToF16(d_expert_act_, d_expert_act16_,
                               static_cast<std::size_t>(b) * ff, stream_)) {
      if (error_msg != nullptr) *error_msg = "inkling: expert act convert";
      return false;
    }
    ok = gemm::QuantGemmPrefill(down_ptr,
                                static_cast<int>(lw.ffn_down_exps.type),
                                d_expert_act16_, d_expert_down_, b, h, ff,
                                d_wdq_, wdq_elems_ * 2, stream_) ==
         ::mbufo::core::quant::Status::kOk;
    if (!ok) {
      for (std::uint32_t r = 0; r < b; ++r) {
        gemm::GemvBatched(down_ptr, static_cast<int>(lw.ffn_down_exps.type),
                          down_row, ff,
                          d_expert_act_ + static_cast<std::size_t>(r) * ff,
                          d_expert_down_ + static_cast<std::size_t>(r) * h, 1,
                          static_cast<std::uint32_t>(h), 0.0F, stream_);
      }
    }
    kernels::ScatterAddWeighted(d_expert_down_, d_exp_weights_, d_exp_ids_,
                                moe_out, b, static_cast<std::uint32_t>(h),
                                stream_);
  }
  g_prof.moe_exps_ms += ProfTick(stream_, &prof_t);
  return true;
}

namespace {
struct InklingDecodeAux {
  const float* rel;
  const float* rel_bank;
  std::uint32_t rel_extent;
  int variant;  // 0=f16, 1=f16bypos, 2=q8, 3=k8v4, 4=q8bypos, 5=k8v4bypos, 6=k4v8, 7=q4, 8=k4v8bypos, 9=q4bypos
  const void* kview;
  const void* vview;
};
class InklingFlashDecodeKernel final
    : public core::compute::flash_sink::IFlashDecodeKernel {
 public:
  [[nodiscard]] bool Decode(
      const core::compute::flash_sink::FlashDecodeArgs& a) const override {
    const auto* aux = static_cast<const InklingDecodeAux*>(a.aux);
    auto* stream = static_cast<hipStream_t>(a.stream);
    const float* rel_bank = aux->rel_bank;
    switch (aux->variant) {
      case 0:
        kernels::AttentionDecode(
            a.q, static_cast<const __half*>(a.k_cache),
            static_cast<const __half*>(a.v_cache), a.sinks, aux->rel,
            rel_bank, a.out, a.start_pos, a.kv_len, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 1:
        kernels::AttentionDecodeByPos(
            a.q, static_cast<const __half*>(a.k_cache),
            static_cast<const __half*>(a.v_cache), a.sinks, aux->rel,
            rel_bank, a.out, a.start_pos_ptr, a.window, a.heads, a.kv_heads,
            a.d, aux->rel_extent, a.score_scale, stream, a.partials);
        break;
      case 2:
        kernels::AttentionDecodeQ8(
            a.q, *static_cast<const kernels::BlockedKvQ8View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ8View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 3:
        kernels::AttentionDecodeQ8(
            a.q, *static_cast<const kernels::BlockedKvQ8View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ4View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 4:
        kernels::AttentionDecodeQ8ByPos(
            a.q, *static_cast<const kernels::BlockedKvQ8View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ8View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos_ptr, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 5:
        kernels::AttentionDecodeQ8ByPos(
            a.q, *static_cast<const kernels::BlockedKvQ8View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ4View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos_ptr, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 6:
        kernels::AttentionDecodeQ8(
            a.q, *static_cast<const kernels::BlockedKvQ4View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ8View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 7:
        kernels::AttentionDecodeQ8(
            a.q, *static_cast<const kernels::BlockedKvQ4View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ4View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 8:
        kernels::AttentionDecodeQ8ByPos(
            a.q, *static_cast<const kernels::BlockedKvQ4View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ8View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos_ptr, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      case 9:
        kernels::AttentionDecodeQ8ByPos(
            a.q, *static_cast<const kernels::BlockedKvQ4View*>(aux->kview),
            *static_cast<const kernels::BlockedKvQ4View*>(aux->vview), a.sinks,
            aux->rel, rel_bank, a.out, a.start_pos_ptr, a.window, a.heads,
            a.kv_heads, a.d, aux->rel_extent, a.score_scale, stream,
            a.partials);
        break;
      default:
        return false;
    }
    return true;
  }
  [[nodiscard]] std::string_view Name() const override {
    return "inkling_f16_q8_splitk";
  }
};
}  // namespace

const core::compute::flash_sink::IFlashDecodeKernel& DecodeKernel() {
  static const InklingFlashDecodeKernel kInstance;
  return kInstance;
}

bool Session::AttendSegment(const Segment& seg, const LayerWeights& lw,
                            std::uint32_t kv_plane, std::uint32_t window,
                            std::chrono::steady_clock::time_point& prof_lt,
                            std::string* error_msg) {
  const auto& cfg = model_->weights_->config;
  const std::uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
  const std::size_t q_dim = static_cast<std::size_t>(lw.q_heads) * cfg.head_dim;
  Session& s = *seg.session;
  const std::uint32_t n = seg.n;
  const std::uint32_t start_pos = seg.pos;
  const std::size_t row = seg.row;
  float* const q = d_q_ + row * q_dim;
  float* const k = d_k_ + row * kv_dim;
  float* const v = d_v_ + row * kv_dim;
  float* const sink = d_sink_ + row * lw.q_heads;
  float* const rel = d_rel_ + row * lw.q_heads * cfg.rel_dim;
  float* const out = d_attn_out_ + row * q_dim;
  // Wide windowed chunks attend over linear rows (last window + chunk) and
  // commit the newest window back to the ring afterwards.
  // So do short batches on a full ring: their later rows replace the oldest
  // rows, which the earlier ones still read.
  const bool linear =
      window != 0U && (n > kernels::kMaxRingBatch ||
                       (n > 1U && !capture_by_pos_ && start_pos + n > window));
  const std::uint32_t held = linear ? std::min(start_pos, window) : 0U;
  const std::uint32_t kv_start = linear ? held : start_pos;
  const std::uint32_t kv_ring = linear ? 0U : window;
  void* const kv_k = linear ? d_linear_k_ : s.k_cache_[kv_plane];
  void* const kv_v = linear ? d_linear_v_ : s.v_cache_[kv_plane];
  // Copies rows [pos, pos + rows) between the ring and linear row `at`.
  const auto kv_move = [&](std::uint32_t pos, std::uint32_t at,
                           std::uint32_t rows, bool to_ring) -> bool {
    const std::uint32_t slot = pos % window;
    const std::uint32_t first = std::min(rows, window - slot);
    for (int side = 0; side < 2; ++side) {
      auto* ring = static_cast<std::uint8_t*>(side == 0 ? s.k_cache_[kv_plane]
                                                        : s.v_cache_[kv_plane]);
      std::uint8_t* flat = side == 0 ? d_linear_k_ : d_linear_v_;
      const std::size_t stride =
          side == 0 ? kv_row_stride_k_ : kv_row_stride_v_;
      for (int part = 0; part < 2; ++part) {
        const std::uint32_t count = part == 0 ? first : rows - first;
        if (count == 0U)
          continue;
        std::uint8_t* r = ring + (part == 0 ? slot * stride : 0U);
        std::uint8_t* f = flat + (at + (part == 0 ? 0U : first)) * stride;
        if (!Check(
                hipMemcpyAsync(to_ring ? r : f, to_ring ? f : r, count * stride,
                               hipMemcpyDeviceToDevice, stream_),
                error_msg, "window kv copy")) {
          return false;
        }
      }
    }
    return true;
  };
  const auto kv_commit = [&]() -> bool {
    const std::uint32_t rows = std::min(n, window);
    return kv_move(start_pos + n - rows, held + n - rows, rows, true);
  };
  if (held != 0U && !kv_move(start_pos - held, 0U, held, false))
    return false;

  if (capture_by_pos_) {
    if (kv_mode_ != KvMode::kF16) {
      auto run_blocked_by_pos = [&](auto ktag, auto vtag) {
        using KCodec = decltype(ktag);
        using VCodec = decltype(vtag);
        const blocked_kv::BlockedKvView<KCodec> kview =
            blocked_kv::MakeBlockedKvView<KCodec>(
                static_cast<std::uint8_t*>(s.k_cache_[kv_plane]),
                static_cast<std::uint32_t>(kv_dim), cfg.head_dim);
        const blocked_kv::BlockedKvView<VCodec> vview =
            blocked_kv::MakeBlockedKvView<VCodec>(
                static_cast<std::uint8_t*>(s.v_cache_[kv_plane]),
                static_cast<std::uint32_t>(kv_dim), cfg.head_dim);
        kernels::StoreKvQ8ByPos(k, v, kview, vview, d_pos_, cfg.num_kv_heads,
                                cfg.head_dim, stream_, window);
        constexpr bool kQ4 =
            std::is_same_v<KCodec, ::mbufo::core::compute::blocked_kv::KvCodecQ4>;
        constexpr bool vQ4 =
            std::is_same_v<VCodec, ::mbufo::core::compute::blocked_kv::KvCodecQ4>;
        constexpr int kVariant = kQ4 ? (vQ4 ? 9 : 8) : (vQ4 ? 5 : 4);
        {
          const InklingDecodeAux aux{
              rel,
              static_cast<const float*>(lw.attn_rel_bias.device),
              cfg.rel_extent,
              kVariant,
              &kview,
              &vview};
          (void)DecodeKernel().Decode({q,
                                       nullptr,
                                       nullptr,
                                       sink,
                                       out,
                                       1,
                                       0,
                                       0,
                                       lw.q_heads,
                                       cfg.num_kv_heads,
                                       cfg.head_dim,
                                       window,
                                       kAttnScale,
                                       stream_,
                                       d_attn_splitk_,
                                       0,
                                       &aux,
                                       0,
                                       0,
                                       d_pos_,
                                       0});
        }
      };
      switch (kv_mode_) {
        case KvMode::kQ4:
          run_blocked_by_pos(blocked_kv::KvCodecQ4{}, blocked_kv::KvCodecQ4{});
          break;
        case KvMode::kK4V8:
          run_blocked_by_pos(blocked_kv::KvCodecQ4{}, blocked_kv::KvCodecQ8{});
          break;
        case KvMode::kK8V4:
          run_blocked_by_pos(blocked_kv::KvCodecQ8{}, blocked_kv::KvCodecQ4{});
          break;
        default:
          run_blocked_by_pos(blocked_kv::KvCodecQ8{}, blocked_kv::KvCodecQ8{});
          break;
      }
    } else {
      kernels::StoreKvF16ByPos(k, v, static_cast<__half*>(s.k_cache_[kv_plane]),
                               static_cast<__half*>(s.v_cache_[kv_plane]),
                               d_pos_, cfg.num_kv_heads, cfg.head_dim, stream_,
                               window);
      {
        const InklingDecodeAux aux{
            rel,
            static_cast<const float*>(lw.attn_rel_bias.device),
            cfg.rel_extent,
            1,
            nullptr,
            nullptr};
        (void)DecodeKernel().Decode(
            {q,
             static_cast<const __half*>(s.k_cache_[kv_plane]),
             static_cast<const __half*>(s.v_cache_[kv_plane]),
             sink,
             out,
             1,
             0,
             0,
             lw.q_heads,
             cfg.num_kv_heads,
             cfg.head_dim,
             window,
             kAttnScale,
             stream_,
             d_attn_splitk_,
             0,
             &aux,
             0,
             0,
             d_pos_,
             0});
      }
    }
  } else if (kv_mode_ != KvMode::kF16) {
    // Shared blocked store: QuantizeKvRows writes dense [pos, pos+n) rows,
    // so a ring-straddling chunk goes out as up to two segment launches.
    {
      namespace blocked_kv = ::mbufo::core::compute::blocked_kv;
      const std::uint32_t kv_dim_u32 = static_cast<std::uint32_t>(kv_dim);
      const std::uint32_t hd = cfg.head_dim;
      auto store_blocked = [&](const float* src, void* dst, float range,
                               std::uint32_t block_bytes) -> bool {
        if (kv_ring == 0U) {
          if (!Check(
                  hipMemcpyAsync(d_store_pos_, &kv_start, sizeof(std::uint32_t),
                                 hipMemcpyHostToDevice, stream_),
                  error_msg, "blocked kv store pos")) {
            return false;
          }
          blocked_kv::QuantizeKvRows(
              src, kv_dim_u32, hd, static_cast<std::uint8_t*>(dst), kv_dim_u32,
              cfg.num_kv_heads, hd, n, blocked_kv::KvCodec::kQ8, range,
              block_bytes, d_store_pos_, stream_);
          return true;
        }
        const std::uint32_t slot0 = kv_start % kv_ring;
        const std::uint32_t first = std::min<std::uint32_t>(n, kv_ring - slot0);
        if (!Check(hipMemcpyAsync(d_store_pos_, &slot0, sizeof(std::uint32_t),
                                  hipMemcpyHostToDevice, stream_),
                   error_msg, "blocked kv store slot")) {
          return false;
        }
        blocked_kv::QuantizeKvRows(
            src, kv_dim_u32, hd, static_cast<std::uint8_t*>(dst), kv_dim_u32,
            cfg.num_kv_heads, hd, first, blocked_kv::KvCodec::kQ8, range,
            block_bytes, d_store_pos_, stream_);
        const std::uint32_t rest = n - first;
        if (rest > 0U) {
          const std::uint32_t zero = 0U;
          if (!Check(hipMemcpyAsync(d_store_pos_, &zero, sizeof(std::uint32_t),
                                    hipMemcpyHostToDevice, stream_),
                     error_msg, "blocked kv store slot wrap")) {
            return false;
          }
          blocked_kv::QuantizeKvRows(
              src + static_cast<std::size_t>(first) * kv_dim, kv_dim_u32, hd,
              static_cast<std::uint8_t*>(dst), kv_dim_u32, cfg.num_kv_heads, hd,
              rest, blocked_kv::KvCodec::kQ8, range, block_bytes, d_store_pos_,
              stream_);
        }
        return true;
      };
      const bool k_is_q4 =
          (kv_mode_ == KvMode::kK4V8 || kv_mode_ == KvMode::kQ4);
      const bool v_is_q4 =
          (kv_mode_ == KvMode::kK8V4 || kv_mode_ == KvMode::kQ4);
      if (!store_blocked(k, kv_k,
                         k_is_q4 ? blocked_kv::KvCodecQ4::kRange
                                 : blocked_kv::KvCodecQ8::kRange,
                         k_is_q4 ? blocked_kv::KvCodecQ4::kBlockBytes
                                 : blocked_kv::KvCodecQ8::kBlockBytes))
        return false;
      if (!store_blocked(v, kv_v,
                         v_is_q4 ? blocked_kv::KvCodecQ4::kRange
                                 : blocked_kv::KvCodecQ8::kRange,
                         v_is_q4 ? blocked_kv::KvCodecQ4::kBlockBytes
                                 : blocked_kv::KvCodecQ8::kBlockBytes))
        return false;
    }
    g_prof.res_qkv_ms += ProfTick(stream_, &prof_lt);
    auto run_blocked_attn = [&](auto ktag, auto vtag) {
      using KCodec = decltype(ktag);
      using VCodec = decltype(vtag);
      const blocked_kv::BlockedKvView<KCodec> kview =
          blocked_kv::MakeBlockedKvView<KCodec>(
              static_cast<std::uint8_t*>(kv_k),
              static_cast<std::uint32_t>(kv_dim), cfg.head_dim);
      const blocked_kv::BlockedKvView<VCodec> vview =
          blocked_kv::MakeBlockedKvView<VCodec>(
              static_cast<std::uint8_t*>(kv_v),
              static_cast<std::uint32_t>(kv_dim), cfg.head_dim);
      if (n == 1) {
        constexpr bool kQ4 =
            std::is_same_v<KCodec, ::mbufo::core::compute::blocked_kv::KvCodecQ4>;
        constexpr bool vQ4 =
            std::is_same_v<VCodec, ::mbufo::core::compute::blocked_kv::KvCodecQ4>;
        constexpr int kVariant = kQ4 ? (vQ4 ? 7 : 6) : (vQ4 ? 3 : 2);
        {
          const InklingDecodeAux aux{
              rel,
              static_cast<const float*>(lw.attn_rel_bias.device),
              cfg.rel_extent,
              kVariant,
              &kview,
              &vview};
          (void)DecodeKernel().Decode(
              {q, nullptr, nullptr, sink, out, 1, start_pos, start_pos + 1,
               lw.q_heads, cfg.num_kv_heads, cfg.head_dim, window, kAttnScale,
               stream_, d_attn_splitk_, 0, &aux});
        }
      } else {
        kernels::AttentionPrefillQ8(
            q, kview, vview, sink, rel,
            static_cast<const float*>(lw.attn_rel_bias.device), out, n,
            kv_start, window, lw.q_heads, cfg.num_kv_heads, cfg.head_dim,
            cfg.rel_extent, kAttnScale, stream_,
            linear ? nullptr : d_attn_splitk_);
      }
    };
    switch (kv_mode_) {
      case KvMode::kQ4:
        run_blocked_attn(blocked_kv::KvCodecQ4{}, blocked_kv::KvCodecQ4{});
        break;
      case KvMode::kK4V8:
        run_blocked_attn(blocked_kv::KvCodecQ4{}, blocked_kv::KvCodecQ8{});
        break;
      case KvMode::kK8V4:
        run_blocked_attn(blocked_kv::KvCodecQ8{}, blocked_kv::KvCodecQ4{});
        break;
      default:
        run_blocked_attn(blocked_kv::KvCodecQ8{}, blocked_kv::KvCodecQ8{});
        break;
    }
  } else {
    kernels::StoreKvF16(k, v, static_cast<__half*>(kv_k),
                        static_cast<__half*>(kv_v), n, kv_start,
                        cfg.num_kv_heads, cfg.head_dim, stream_, kv_ring);
    g_prof.res_qkv_ms += ProfTick(stream_, &prof_lt);
    if (n == 1) {
      {
        const InklingDecodeAux aux{
            rel,
            static_cast<const float*>(lw.attn_rel_bias.device),
            cfg.rel_extent,
            0,
            nullptr,
            nullptr};
        (void)DecodeKernel().Decode(
            {q, static_cast<const __half*>(kv_k),
             static_cast<const __half*>(kv_v), sink, out, 1, start_pos,
             start_pos + n, lw.q_heads, cfg.num_kv_heads, cfg.head_dim, window,
             kAttnScale, stream_, d_attn_splitk_, 0, &aux});
      }
    } else {
      kernels::AttentionPrefill(
          q, static_cast<const __half*>(kv_k), static_cast<const __half*>(kv_v),
          sink, rel, static_cast<const float*>(lw.attn_rel_bias.device), out, n,
          kv_start, kv_start + n, window, lw.q_heads, cfg.num_kv_heads,
          cfg.head_dim, cfg.rel_extent, kAttnScale, stream_,
          linear ? nullptr : d_attn_splitk_);
    }
  }

  if (linear && !kv_commit())
    return false;
  return true;
}

// LayerSplitCtx is defined in engine.hpp (Session member type).

bool Session::ForwardLayerFront(std::uint32_t layer, float* hidden,
                                std::uint32_t n, std::uint32_t start_pos,
                                const float* msg_q, const float* msg_k,
                                const float* msg_v, const float* msg_m,
                                float* snap_bank, std::uint32_t snap_stride,
                                std::uint32_t* snap_count,
                                Session::LayerSplitCtx& ctx,
                                std::string* error_msg) {
  const bool bank_mode = core::compute::gemm::NpuSlicesDeferred();
  if (bank_mode)
    core::compute::gemm::NpuSliceSetBankCtx(&ctx.bank);
  const auto& cfg = model_->weights_->config;
  const auto& lw = model_->weights_->layers[layer];
  const std::size_t h = cfg.hidden_size;
  const std::uint32_t q_dim =
      lw.q_heads * cfg.head_dim;
  const std::uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
  auto prof_lt = std::chrono::steady_clock::now();
  const bool is_global = lw.is_swa;  // metadata flag names the 5/11/17/23
                                     // global layers; see resolution note.
  const bool is_loop =
      (layer >= cfg.loop_core_start && layer < cfg.loop_core_end);
  const std::uint32_t window = is_global ? 0 : cfg.sliding_window;
  // Wide batches keep every GEMM input in F16 from the norm that produces it.
  const bool wide = UsesF16Stream(lw, is_global, n);

  // Reference boundary/bank rule (SlidingDecoderLayer / FullDecoderLayer /
  // loop variants, TextModel bank pushes): block_residual = hidden (layer
  // input). On block boundaries (layer % attn_res_block == 0) the input is
  // pushed to the snapshot bank and the attention residual carries the attn
  // branch only; otherwise residual = input + attn branch. The attention
  // input and the MLP input are REPLACED by BlockAttentionResidual mixes
  // over bank + current partial (never added). attn_res_query is absent on
  // blk.0, whose attention input is therefore used raw (reference: layer 0
  // has no attention_input); its MLP mix still runs over [embed].
  const bool is_boundary =
      (cfg.attn_res_block != 0 && (layer % cfg.attn_res_block) == 0);
  const std::uint32_t n_bank = (snap_count != nullptr) ? *snap_count : 0;
  bool split_qkv_mix = false;
  // Mixes, messages and fused streams in F16 rows (see HalfMixes).
  const bool half = HalfMixes(layer, n);
  // attn_base: bank-mixed stream feeding attention (== raw hidden when no
  // mix ran). `hidden` itself keeps the raw layer input for the residual.
  const float* attn_base = hidden;
  if (snap_bank != nullptr && snap_count != nullptr &&
      (!lw.attn_res_query.empty() || is_boundary) && n_bank < max_snaps_) {
    if (!lw.attn_res_query.empty()) {
      const std::uint32_t nq =
          static_cast<std::uint32_t>(lw.attn_res_query.rows);
      const float* qptr =
          static_cast<const float*>(lw.attn_res_query.device);
      if (half) {
        split_qkv_mix = is_global;
        const auto out = [&](float* p) {
          return is_global ? reinterpret_cast<__half*>(p) : nullptr;
        };
        kernels::MultiQueryResAttnDirect(
            snap_bank, n_bank, snap_stride, hidden, is_boundary, qptr,
            reinterpret_cast<__half*>(d_attn_out_), out(d_proj_out_),
            out(d_moe_out_), n, static_cast<std::uint32_t>(h), kResAttnScale,
            stream_);
        attn_base = d_attn_out_;
      } else if (!is_global || nq <= 1) {
        kernels::MultiQueryResAttnDirect(
            snap_bank, n_bank, snap_stride, hidden, is_boundary, qptr, nq,
            d_attn_out_, nullptr, nullptr, n, static_cast<std::uint32_t>(h),
            kResAttnScale, stream_);
        attn_base = d_attn_out_;
      } else {
        kernels::MultiQueryResAttnDirect(
            snap_bank, n_bank, snap_stride, hidden, is_boundary, qptr, 3U,
            d_attn_out_, d_proj_out_, d_moe_out_, n,
            static_cast<std::uint32_t>(h), kResAttnScale, stream_);
        attn_base = d_attn_out_;
        split_qkv_mix = true;
      }
    } else if (is_boundary) {
      kernels::SnapPush(hidden, snap_bank, n, static_cast<std::uint32_t>(h),
                        snap_stride, n_bank, stream_);
    }
    if (is_boundary) {
      *snap_count = n_bank + 1;
    }
  }
  if (split_qkv_mix) {
    DbgDump(layer, "mixq", attn_base, n, h, stream_);
    DbgDump(layer, "mixk", d_proj_out_, n, h, stream_);
    DbgDump(layer, "mixv", d_moe_out_, n, h, stream_);
  } else {
    DbgDump(layer, "mix", attn_base, n, h, stream_);
  }
  // Rolling conv state of one segment's session for this layer and pass.
  const auto conv_state = [&](const std::vector<void*>& states,
                              std::size_t dim) {
    return static_cast<float*>(states[layer]) + sconv_slot_ * dim * 3;
  };
  const bool is_loop_l = (layer >= cfg.loop_core_start && layer < cfg.loop_core_end);
  const std::size_t pfx_slots = is_loop_l ? 3 : 1;
  const std::size_t pfx_stride_kv = pfx_slots * kv_dim * 3;
  const std::size_t pfx_stride_h = pfx_slots * h * 3;
  // Where a verify segment saves its conv state after every row, so that a
  // rejected tail can be rolled back.
  const auto conv_backup = [&](const Segment& seg,
                               std::vector<void*> Session::* states,
                               std::size_t dim) -> float* {
    if (!save_sconv_prefixes_ || seg.n > DsparkModel::kBlockSize)
      return nullptr;
    return static_cast<float*>((seg.session->*states)[layer]) +
           sconv_slot_ * dim * 3;
  };

  float* hn = d_normed_;
  const auto norm = [&](const float* x, const TensorRef& gamma, float* out) {
    const auto* g = static_cast<const float*>(gamma.device);
    if (half)
      kernels::RmsNormGamma(
          reinterpret_cast<const __half*>(x), g, reinterpret_cast<__half*>(out),
          n, static_cast<std::uint32_t>(h), cfg.rms_norm_eps, stream_);
    else if (wide)
      kernels::RmsNormGamma(x, g, reinterpret_cast<__half*>(out), n,
                            static_cast<std::uint32_t>(h), cfg.rms_norm_eps,
                            stream_);
    else
      kernels::RmsNormGamma(x, g, out, n, static_cast<std::uint32_t>(h),
                            cfg.rms_norm_eps, stream_);
  };
  // Norms a fused stream. F16 rows are half as wide as the F32 rows they come
  // from, so writing them in place would overwrite rows other blocks still
  // read; wide batches use the pair scratch, idle once the gates are applied.
  const auto norm_fused = [&](const float* x, const TensorRef& gamma,
                              float* flat, std::size_t slot) -> float* {
    float* out = wide ? reinterpret_cast<float*>(
                            reinterpret_cast<__half*>(d_pair_) + slot * n * h)
                      : flat;
    norm(x, gamma, out);
    return out;
  };
  // y = w * in, `in` being a stream written by `norm`.
  bool projected = true;
  const auto project = [&](const TensorRef& w, const float* in, float* y,
                           std::uint32_t m) {
    if (wide)
      projected &=
          core::compute::gemm::QuantGemmPrefill(
              w.device, static_cast<int>(w.type),
              reinterpret_cast<const __half*>(in), y, n, m, h, d_wdq_,
              wdq_elems_ * 2, stream_) == ::mbufo::core::quant::Status::kOk;
    else
      InklingGemm(w, in, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_, preq_bytes_,
                  y, n, m, static_cast<std::uint32_t>(h), stream_);
  };
  // Short convolutions roll along one stream, so each segment runs its own.
  const auto static_conv = [&](const float* x, const TensorRef& taps,
                               std::vector<void*> Session::* states, float* y,
                               std::uint32_t dim,
                               std::vector<void*> Session::* backup) {
    for (const Segment& seg : segs_) {
      const std::size_t at = static_cast<std::size_t>(seg.row) * dim;
      kernels::StaticSconvForward(
          x + at, conv_state(seg.session->*states, dim),
          static_cast<const float*>(taps.device), y + at, seg.n, dim, kInvSqrt5,
          stream_, reinterpret_cast<float*>(d_x16_),
          conv_backup(seg, backup, dim), pfx_slots * dim * 3);
    }
  };
  const auto dynamic_conv = [&](const float* x, const TensorRef& taps,
                                std::vector<void*> Session::* states, float* y,
                                std::vector<void*> Session::* backup) {
    for (const Segment& seg : segs_) {
      const std::size_t at = static_cast<std::size_t>(seg.row) * kv_dim;
      kernels::DynamicSconvForward(
          x + at, conv_state(seg.session->*states, kv_dim),
          static_cast<const float*>(taps.device),
          d_conv_delta_ + static_cast<std::size_t>(seg.row) * 32, y + at, seg.n,
          kv_dim, cfg.num_kv_heads, kInvSqrt9, stream_,
          reinterpret_cast<float*>(d_x16_), conv_backup(seg, backup, kv_dim),
          pfx_stride_kv);
    }
  };
  // Post convolution of a wide batch into the residual stream. The kernel for
  // up to 8 rows cannot accumulate, so short segments add in a second step.
  const auto residual_conv = [&](float* x, const TensorRef& taps,
                                 std::vector<void*> Session::* states,
                                 std::vector<void*> Session::* backup,
                                 bool accumulate) {
    for (const Segment& seg : segs_) {
      const std::size_t at = static_cast<std::size_t>(seg.row) * h;
      const std::size_t count = static_cast<std::size_t>(seg.n) * h;
      const bool split = accumulate && seg.n <= 8U;
      kernels::StaticSconvForward(
          x + at, conv_state(seg.session->*states, h),
          static_cast<const float*>(taps.device), split ? x + at : hidden + at,
          seg.n, static_cast<std::uint32_t>(h), kInvSqrt5, stream_, nullptr,
          conv_backup(seg, backup, h), pfx_stride_h, accumulate && !split);
      if (split)
        kernels::AddResidual(hidden + at, x + at, count, stream_);
    }
  };
  float* q_in = nullptr;
  float* k = nullptr;
  float* v = nullptr;

  if (!is_global) {
    if (msg_q != nullptr && is_loop) {
      // Message gates before the input norm: fuse the bank-mixed stream
      // with the per-stream loop messages, then norm each stream into its
      // fixed buffer. (Reference: q/k/v_message_gate on the mix, then
      // input_layernorm per stream.)
      const float* attn_in = attn_base;
      const float* k_in = attn_base;
      const float* v_in = attn_base;
      if (!LoopTensorsEmpty(lw.loop_attn)) {
        if (!FuseHidden(attn_base, msg_q, lw.loop_attn, d_fuse_a_, n, half,
                        error_msg)) {
          return false;
        }
        attn_in = d_fuse_a_;
      }
      if (!LoopTensorsEmpty(lw.loop_k)) {
        if (!FuseHidden(attn_base, msg_k, lw.loop_k, d_fuse_b_, n, half,
                        error_msg)) {
          return false;
        }
        k_in = d_fuse_b_;
      }
      if (!LoopTensorsEmpty(lw.loop_v)) {
        if (!FuseHidden(attn_base, msg_v, lw.loop_v, d_fuse_c_, n, half,
                        error_msg)) {
          return false;
        }
        v_in = d_fuse_c_;
      }
      q_in = norm_fused(attn_in, lw.attn_norm, d_fuse_a_, 0);
      k = norm_fused(k_in, lw.attn_norm, d_fuse_b_, 1);
      v = norm_fused(v_in, lw.attn_norm, d_fuse_c_, 2);
    } else {
      norm(attn_base, lw.attn_norm, hn);
      q_in = hn;
      k = hn;
      v = hn;
    }
  } else {
    // With F16 mixes every loop message is present and replaces these rows.
    if (!(half && msg_q != nullptr && is_loop)) {
      norm(attn_base, lw.attn_q_inp_norm, d_fuse_a_);
      norm(split_qkv_mix ? d_proj_out_ : attn_base, lw.attn_k_inp_norm,
           d_fuse_b_);
      norm(split_qkv_mix ? d_moe_out_ : attn_base, lw.attn_v_inp_norm,
           d_fuse_c_);
    }
    q_in = d_fuse_a_;
    k = d_fuse_b_;
    v = d_fuse_c_;
    if (msg_q != nullptr && is_loop) {
      // Reference FullLoopDecoderLayer: message gates fuse the q/k/v mixes
      // first, then q/k/v_input_layernorm. Fuse the RAW mixes (d_attn_out_ /
      // d_proj_out_ / d_moe_out_, still intact here) into the norm buffers,
      // then norm (same pattern as the sliding path above).
      if (!LoopTensorsEmpty(lw.loop_attn)) {
        if (!FuseHidden(d_attn_out_, msg_q, lw.loop_attn, d_fuse_a_, n, half,
                        error_msg)) {
          return false;
        }
      }
      if (!LoopTensorsEmpty(lw.loop_k)) {
        if (!FuseHidden(d_proj_out_, msg_k, lw.loop_k, d_fuse_b_, n, half,
                        error_msg)) {
          return false;
        }
      }
      if (!LoopTensorsEmpty(lw.loop_v)) {
        if (!FuseHidden(d_moe_out_, msg_v, lw.loop_v, d_fuse_c_, n, half,
                        error_msg)) {
          return false;
        }
      }
      q_in = norm_fused(d_fuse_a_, lw.attn_q_inp_norm, d_fuse_a_, 0);
      k = norm_fused(d_fuse_b_, lw.attn_k_inp_norm, d_fuse_b_, 1);
      v = norm_fused(d_fuse_c_, lw.attn_v_inp_norm, d_fuse_c_, 2);
    }
    // Reference (Inkling2KeyValueProjection): dynamic taps are projected
    // from the post-norm K/V streams (same tensors feeding wk/wv below).
    {
      const std::uint64_t proj_dim =
          static_cast<std::uint64_t>(cfg.num_kv_heads) * cfg.sconv_width;
      const bool proj_ok =
          (lw.attn_k_conv_proj.cols == cfg.hidden_size &&
           lw.attn_k_conv_proj.rows == proj_dim &&
           lw.attn_v_conv_proj.cols == cfg.hidden_size &&
           lw.attn_v_conv_proj.rows == proj_dim);
      if (!proj_ok) {
        if (error_msg != nullptr) {
          *error_msg =
              "inkling: k/v_conv_proj is not [hidden,kv_heads*sconv_width]; "
              "dynamic-tap layout unconfirmed, refusing to guess";
        }
        return false;
      }
      project(lw.attn_k_conv_proj, k, d_conv_delta_, 32);
      DbgDump(layer, "delta-k", d_conv_delta_, n, 32, stream_);
    }
  }
  DbgDump(layer, "qnorm", q_in, n, h, stream_);
  DbgDump(layer, "knorm", k, n, h, stream_);
  DbgDump(layer, "vnorm", v, n, h, stream_);

  auto dev_ptr = [](const TensorRef& t) -> const void* {
    return t.device != nullptr ? t.device : t.data;
  };
  bool qin_prequantized = false;
  bool qin_f16_ready = false; qin_prequantized = false;
  auto inkling_gemm_qin = [&](const TensorRef& w, float* y, std::uint32_t m) {
    if (wide)
      return project(w, q_in, y, m);
    if (n >= 1 && n <= 8 &&
        preq_bytes_ >= core::compute::gemm::NarrowQ80PrequantBytes(n, h)) {
      if (!qin_prequantized && w.type == core::GgmlType::kQ8_0 &&
          core::compute::gemm::PrequantizeQ8_1(q_in, d_preq_, n, h, stream_) ==
              0) {
        qin_prequantized = true;
      }
      if (qin_prequantized && w.type == core::GgmlType::kQ8_0 &&
          core::compute::gemm::LaunchNarrowQ80Decode(
              dev_ptr(w), d_preq_, y, h, m, n,
              core::compute::gemm::NarrowQ80PrequantStrideBlocks(h), stream_)) {
        return;
      }
      InklingGemm(w, q_in, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_, preq_bytes_,
                  y, n, m, static_cast<std::uint32_t>(h), stream_);
      return;
    }
    if (n <= core::compute::gemm::kQuantGemvMultiMaxTokens &&
        core::compute::gemm::QuantGemvMulti(
            dev_ptr(w), static_cast<int>(w.type), q_in, y, n, m, h, stream_)) {
      return;
    }
    if (!qin_f16_ready) {
      core::compute::gemm::ConvertF32ToF16(
          q_in, d_x16_, static_cast<std::size_t>(n) * h, stream_);
      qin_f16_ready = true;
    }
    if (core::compute::gemm::QuantGemmPrefill(
            dev_ptr(w), static_cast<int>(w.type), d_x16_, y, n, m, h, d_wdq_,
            wdq_elems_ * 2, stream_) != ::mbufo::core::quant::Status::kOk) {
      InklingGemm(w, q_in, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_, preq_bytes_,
                  y, n, m, static_cast<std::uint32_t>(h), stream_);
    }
  };
  bool multi_gate_rel_done = false;
  bool fusion_qkvg_done = false;
  bool fusion_rel_sink_done = false;
  core::engine::FusionTicket qg_ticket{};
  const bool use_fusion_wide = wide && model_->fusion_ != nullptr &&
                               n >= model_->fusion_min_tokens_ && n <= 2048u;
  // Wide batches project K and V into the idle GEMM input scratch, so the
  // short convolutions run out of place.
  float* const k_raw = wide ? reinterpret_cast<float*>(d_x16_) : d_k_;
  float* const v_raw =
      wide ? k_raw + static_cast<std::size_t>(n) * kv_dim : d_v_;
  if (!is_global) {
    if (use_fusion_wide && q_in == k && q_in == v) {
      core::engine::FusionTicket ticket{};
      float* const outs[4] = {k_raw, v_raw, d_q_, d_gate_};
      if (!model_->fusion_->SubmitGroupAsync(0, layer, q_in, outs, n, stream_,
                                             &ticket, error_msg)) {
        return false;
      }
      // Overlap independent GPU projections (rel + sink) with NPU qkv_gate.
      inkling_gemm_qin(lw.attn_rel, d_rel_, cfg.num_q_heads * cfg.rel_dim);
      inkling_gemm_qin(lw.attn_sink_proj, d_sink_, lw.q_heads);
      fusion_rel_sink_done = true;
      if (!model_->fusion_->DrainGroup(ticket, error_msg)) {
        return false;
      }
      fusion_qkvg_done = true;
    } else if (use_fusion_wide) {
      // Looped sliding layer: q_in != k != v, so run 2-in-1 q_gate on NPU
      // overlapped with GPU wk, wv, rel, sink, and static_conv!
      float* const outs[2] = {d_q_, d_gate_};
      if (!model_->fusion_->SubmitGroupAsync(2, layer, q_in, outs, n, stream_,
                                             &qg_ticket, error_msg)) {
        return false;
      }
      project(lw.wk, k, k_raw, kv_dim);
      project(lw.wv, v, v_raw, kv_dim);
      inkling_gemm_qin(lw.attn_rel, d_rel_, cfg.num_q_heads * cfg.rel_dim);
      inkling_gemm_qin(lw.attn_sink_proj, d_sink_, lw.q_heads);
      qin_f16_ready = false;
      qin_prequantized = false;
      fusion_rel_sink_done = true;
      fusion_qkvg_done = true;
    }
    if (!fusion_qkvg_done && !multi_gate_rel_done && n >= 1 && n <= 8 &&
        q_in == k && q_in == v &&
        preq_bytes_ >= core::compute::gemm::NarrowQ80PrequantBytes(n, h) &&
        lw.wq.type == core::GgmlType::kQ8_0 &&
        lw.wk.type == core::GgmlType::kQ8_0 &&
        lw.wv.type == core::GgmlType::kQ8_0 &&
        lw.attn_gate.type == core::GgmlType::kQ8_0 &&
        lw.attn_rel.type == core::GgmlType::kQ8_0 &&
        core::compute::gemm::PrequantizeQ8_1(q_in, d_preq_, n, h, stream_) ==
            0) {
      const core::compute::gemm::NarrowQ80Target targets[5] = {
          {dev_ptr(lw.wq), d_q_, q_dim},
          {dev_ptr(lw.wk), d_k_, kv_dim},
          {dev_ptr(lw.wv), d_v_, kv_dim},
          {dev_ptr(lw.attn_gate), d_gate_, q_dim},
          {dev_ptr(lw.attn_rel), d_rel_,
           static_cast<std::uint32_t>(cfg.num_q_heads * cfg.rel_dim)},
      };
      if (core::compute::gemm::LaunchNarrowQ80MultiDecode(
              targets, 5, d_preq_, h, n,
              core::compute::gemm::NarrowQ80PrequantStrideBlocks(h), stream_)) {
        qin_prequantized = true;
        multi_gate_rel_done = true;
      }
    }
    if (!fusion_qkvg_done && !multi_gate_rel_done && n >= 1 && n <= 8 &&
        q_in == k && q_in == v &&
        preq_bytes_ >= core::compute::gemm::NarrowQ80PrequantBytes(n, h) &&
        lw.wq.type == core::GgmlType::kQ8_0 &&
        lw.wk.type == core::GgmlType::kQ8_0 &&
        lw.wv.type == core::GgmlType::kQ8_0 &&
        core::compute::gemm::PrequantizeQ8_1(q_in, d_preq_, n, h, stream_) ==
            0 &&
        core::compute::gemm::LaunchNarrowQ80QkvDecode(
            dev_ptr(lw.wq), dev_ptr(lw.wk), dev_ptr(lw.wv), d_preq_, d_q_, d_k_,
            d_v_, h, q_dim, kv_dim, n,
            core::compute::gemm::NarrowQ80PrequantStrideBlocks(h), stream_)) {
      qin_prequantized = true;
    } else if (!fusion_qkvg_done && !multi_gate_rel_done) {
      inkling_gemm_qin(lw.wq, d_q_, q_dim);
      if (q_in == k && q_in == v) {
        inkling_gemm_qin(lw.wk, k_raw, kv_dim);
        inkling_gemm_qin(lw.wv, v_raw, kv_dim);
      } else {
        project(lw.wk, k, k_raw, kv_dim);
        project(lw.wv, v, v_raw, kv_dim);
        qin_f16_ready = false;
        qin_prequantized = false;
      }
    }
    if (!AwaitEarlier(ChunkGroup::kKvStored, 1U))
      return false;
    static_conv(k_raw, lw.attn_k_conv, &Session::sconv_k_, d_k_, kv_dim,
                &Session::sconv_bk_k_);
    static_conv(v_raw, lw.attn_v_conv, &Session::sconv_v_, d_v_, kv_dim,
                &Session::sconv_bk_v_);
  } else {
    // SWA/global layers only (blk.5/11/17/23): dynamic taps use the
    // precomputed d_conv_delta_ (k) above; v taps are projected here from
    // the post-norm V stream (reference KeyValueProjection input).
    if (use_fusion_wide) {
      float* const outs[2] = {d_q_, d_gate_};
      if (!model_->fusion_->SubmitGroupAsync(2, layer, q_in, outs, n, stream_,
                                             &qg_ticket, error_msg)) {
        return false;
      }
      inkling_gemm_qin(lw.attn_rel, d_rel_, cfg.num_q_heads * cfg.rel_dim);
      inkling_gemm_qin(lw.attn_sink_proj, d_sink_, lw.q_heads);
      fusion_rel_sink_done = true;
      fusion_qkvg_done = true;
    } else {
      inkling_gemm_qin(lw.wq, d_q_, q_dim);
    }
    project(lw.wk, k, k_raw, kv_dim);
    project(lw.wv, v, v_raw, kv_dim);
    qin_f16_ready = false;
    qin_prequantized = false;
    DbgDump(layer, "klin", d_k_, n, kv_dim, stream_);
    DbgDump(layer, "vlin", d_v_, n, kv_dim, stream_);
    DbgDumpFull(layer, "klin", d_k_, n, kv_dim, stream_);
    DbgDumpFull(layer, "vlin", d_v_, n, kv_dim, stream_);
    DbgDumpFullM(layer, "m-klin", d_k_, n, kv_dim, stream_);
    DbgDumpFullM(layer, "m-vlin", d_v_, n, kv_dim, stream_);
    if (!AwaitEarlier(ChunkGroup::kKvStored, 1U))
      return false;
    dynamic_conv(k_raw, lw.attn_k_conv, &Session::sconv_k_, d_k_,
                 &Session::sconv_bk_k_);
    project(lw.attn_v_conv_proj, v, d_conv_delta_, 32);
    qin_f16_ready = false;
    qin_prequantized = false;
    DbgDump(layer, "delta-v", d_conv_delta_, n, 32, stream_);
    dynamic_conv(v_raw, lw.attn_v_conv, &Session::sconv_v_, d_v_,
                 &Session::sconv_bk_v_);
  }

  if (layer == 0) {
    ParityDump("dbg-L0-kpre", d_k_, n, kv_dim, stream_);
    ParityDump("dbg-L0-vpre", d_v_, n, kv_dim, stream_);
  }
  DbgDump(layer, "kpre", d_k_, n, kv_dim, stream_);
  DbgDump(layer, "vpre", d_v_, n, kv_dim, stream_);
  DbgDumpFull(layer, "kpre", d_k_, n, kv_dim, stream_);
  DbgDumpFull(layer, "vpre", d_v_, n, kv_dim, stream_);
  DbgDumpFullM(layer, "m-kpre", d_k_, n, kv_dim, stream_);
  DbgDumpFullM(layer, "m-vpre", d_v_, n, kv_dim, stream_);
  if (qg_ticket.valid() && !model_->fusion_->DrainGroup(qg_ticket, error_msg)) {
    return false;
  }
  if (bank_mode && !core::compute::gemm::NpuSliceDrainBankCtx(&ctx.bank)) {
    if (error_msg != nullptr)
      *error_msg = "inkling: npu slice drain (front) failed";
    return false;
  }
  kernels::QScaleClip(d_q_, static_cast<const float*>(lw.attn_q_clip.device), n,
                      lw.q_heads, cfg.head_dim, kQkClip, stream_);
  kernels::L2Clip(d_k_, n, cfg.num_kv_heads, cfg.head_dim, kQkClip, stream_);
  kernels::RmsNormNoGamma(d_v_, d_v_, n * cfg.num_kv_heads, cfg.head_dim,
                          cfg.rms_norm_eps, stream_);
  if (layer == 0) {
    ParityDump("dbg-L0-q", d_q_, n, q_dim, stream_);
    ParityDump("dbg-L0-k", d_k_, n, kv_dim, stream_);
    ParityDump("dbg-L0-v", d_v_, n, kv_dim, stream_);
  }
  if (bank_mode && wide && !fusion_qkvg_done) {
    // Bank mode: submit the gate projection's slices now (deferred);
    // ForwardLayerBack drains before SigmoidGateMul consumes d_gate_.
    inkling_gemm_qin(lw.attn_gate, d_gate_, q_dim);
    ctx.gate_projected = true;
  }
  DbgDump(layer, "q", d_q_, n, q_dim, stream_);
  DbgDump(layer, "k", d_k_, n, kv_dim, stream_);
  DbgDump(layer, "v", d_v_, n, kv_dim, stream_);

  if (bank_mode)
    core::compute::gemm::NpuSliceSetBankCtx(nullptr);
  ctx.split_qkv_mix = split_qkv_mix;
  ctx.wide = wide;
  ctx.projected = projected;
  ctx.qin_prequantized = qin_prequantized;
  ctx.qin_f16_ready = qin_f16_ready;
  ctx.multi_gate_rel_done = multi_gate_rel_done;
  ctx.fusion_qkvg_done = fusion_qkvg_done;
  ctx.fusion_rel_sink_done = fusion_rel_sink_done;
  ctx.q_in = q_in;
  ctx.prof_lt = prof_lt;
  return true;
}

bool Session::ForwardLayerBack(std::uint32_t layer, float* hidden,
                               std::uint32_t n, std::uint32_t start_pos,
                               const float* msg_q, const float* msg_k,
                               const float* msg_v, const float* msg_m,
                               float* snap_bank, std::uint32_t snap_stride,
                               std::uint32_t* snap_count, LayerSplitCtx& ctx,
                               std::string* error_msg) {
  (void)msg_q;
  (void)msg_k;
  (void)msg_v;
  (void)start_pos;
  const auto& cfg = model_->weights_->config;
  const auto& lw = model_->weights_->layers[layer];
  const std::size_t h = cfg.hidden_size;
  const std::uint32_t q_dim = lw.q_heads * cfg.head_dim;
  const std::uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
  auto prof_lt = ctx.prof_lt;
  const bool is_global = lw.is_swa;
  const bool is_loop =
      (layer >= cfg.loop_core_start && layer < cfg.loop_core_end);
  const std::uint32_t window = is_global ? 0 : cfg.sliding_window;
  const bool wide = ctx.wide;
  const bool half = HalfMixes(layer, n);
  const bool is_boundary =
      (cfg.attn_res_block != 0 && (layer % cfg.attn_res_block) == 0);
  const bool split_qkv_mix = ctx.split_qkv_mix;
  (void)split_qkv_mix;
  bool projected = ctx.projected;
  bool& qin_prequantized = ctx.qin_prequantized;
  bool& qin_f16_ready = ctx.qin_f16_ready;
  const float* q_in = ctx.q_in;
  const bool multi_gate_rel_done = ctx.multi_gate_rel_done;
  const float* attn_base = nullptr;
  (void)attn_base;
  const auto conv_state = [&](const std::vector<void*>& states,
                              std::size_t dim) {
    return static_cast<float*>(states[layer]) + sconv_slot_ * dim * 3;
  };
  const bool is_loop_l = is_loop;
  const std::size_t pfx_slots = is_loop_l ? 3 : 1;
  const std::size_t pfx_stride_kv = pfx_slots * kv_dim * 3;
  const std::size_t pfx_stride_h = pfx_slots * h * 3;
  const auto conv_backup = [&](const Segment& seg,
                               std::vector<void*> Session::* states,
                               std::size_t dim) -> float* {
    if (!save_sconv_prefixes_ || seg.n > DsparkModel::kBlockSize)
      return nullptr;
    return static_cast<float*>((seg.session->*states)[layer]) +
           sconv_slot_ * dim * 3;
  };
  const auto norm = [&](const float* x, const TensorRef& gamma, float* out) {
    const auto* g = static_cast<const float*>(gamma.device);
    if (half)
      kernels::RmsNormGamma(
          reinterpret_cast<const __half*>(x), g, reinterpret_cast<__half*>(out),
          n, static_cast<std::uint32_t>(h), cfg.rms_norm_eps, stream_);
    else if (wide)
      kernels::RmsNormGamma(x, g, reinterpret_cast<__half*>(out), n,
                            static_cast<std::uint32_t>(h), cfg.rms_norm_eps,
                            stream_);
    else
      kernels::RmsNormGamma(x, g, out, n, static_cast<std::uint32_t>(h),
                            cfg.rms_norm_eps, stream_);
  };
  const auto static_conv = [&](const float* x, const TensorRef& taps,
                               std::vector<void*> Session::* states, float* y,
                               std::uint32_t dim,
                               std::vector<void*> Session::* backup) {
    for (const Segment& seg : segs_) {
      const std::size_t at = static_cast<std::size_t>(seg.row) * dim;
      kernels::StaticSconvForward(
          x + at, conv_state(seg.session->*states, dim),
          static_cast<const float*>(taps.device), y + at, seg.n, dim, kInvSqrt5,
          stream_, reinterpret_cast<float*>(d_x16_),
          conv_backup(seg, backup, dim), pfx_slots * dim * 3);
    }
  };
  const auto residual_conv = [&](float* x, const TensorRef& taps,
                                 std::vector<void*> Session::* states,
                                 std::vector<void*> Session::* backup,
                                 bool accumulate) {
    for (const Segment& seg : segs_) {
      const std::size_t at = static_cast<std::size_t>(seg.row) * h;
      const std::size_t count = static_cast<std::size_t>(seg.n) * h;
      const bool split = accumulate && seg.n <= 8U;
      kernels::StaticSconvForward(
          x + at, conv_state(seg.session->*states, h),
          static_cast<const float*>(taps.device), split ? x + at : hidden + at,
          seg.n, static_cast<std::uint32_t>(h), kInvSqrt5, stream_, nullptr,
          conv_backup(seg, backup, h), pfx_stride_h, accumulate && !split);
      if (split)
        kernels::AddResidual(hidden + at, x + at, count, stream_);
    }
  };
  auto dev_ptr = [](const TensorRef& t) -> const void* {
    return t.device != nullptr ? t.device : t.data;
  };
  auto inkling_gemm_qin = [&](const TensorRef& w, float* y, std::uint32_t m) {
    if (wide) {
      projected &=
          core::compute::gemm::QuantGemmPrefill(
              w.device, static_cast<int>(w.type),
              reinterpret_cast<const __half*>(q_in), y, n, m, h, d_wdq_,
              wdq_elems_ * 2, stream_) == ::mbufo::core::quant::Status::kOk;
      return;
    }
    if (n >= 1 && n <= 8 &&
        preq_bytes_ >= core::compute::gemm::NarrowQ80PrequantBytes(n, h)) {
      if (!qin_prequantized && w.type == core::GgmlType::kQ8_0 &&
          core::compute::gemm::PrequantizeQ8_1(q_in, d_preq_, n, h, stream_) ==
              0) {
        qin_prequantized = true;
      }
      if (qin_prequantized && w.type == core::GgmlType::kQ8_0 &&
          core::compute::gemm::LaunchNarrowQ80Decode(
              dev_ptr(w), d_preq_, y, h, m, n,
              core::compute::gemm::NarrowQ80PrequantStrideBlocks(h), stream_)) {
        return;
      }
      InklingGemm(w, q_in, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_, preq_bytes_,
                  y, n, m, static_cast<std::uint32_t>(h), stream_);
      return;
    }
    if (n <= core::compute::gemm::kQuantGemvMultiMaxTokens &&
        core::compute::gemm::QuantGemvMulti(
            dev_ptr(w), static_cast<int>(w.type), q_in, y, n, m, h, stream_)) {
      return;
    }
    if (!qin_f16_ready) {
      core::compute::gemm::ConvertF32ToF16(
          q_in, d_x16_, static_cast<std::size_t>(n) * h, stream_);
      qin_f16_ready = true;
    }
    if (core::compute::gemm::QuantGemmPrefill(
            dev_ptr(w), static_cast<int>(w.type), d_x16_, y, n, m, h, d_wdq_,
            wdq_elems_ * 2, stream_) != ::mbufo::core::quant::Status::kOk) {
      InklingGemm(w, q_in, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_, preq_bytes_,
                  y, n, m, static_cast<std::uint32_t>(h), stream_);
    }
  };
  // StaticSconvForward/DynamicSconvForward above used d_x16_ as scratch
  // (d_preq_ stays intact across conv kernels).
  qin_f16_ready = false;
  bool gate_done = multi_gate_rel_done;
  bool sink_done = false;
  if (!gate_done && n == 1 && lw.attn_rel.type == core::GgmlType::kQ8_0 &&
      lw.attn_sink_proj.type == core::GgmlType::kQ8_0 &&
      lw.attn_gate.type == core::GgmlType::kQ8_0) {
    if (!qin_prequantized && core::compute::gemm::PrequantizeQ8_1(
                                 q_in, d_preq_, n, h, stream_) == 0) {
      qin_prequantized = true;
    }
    if (qin_prequantized &&
        core::compute::gemm::LaunchNarrowQ80TripleDecode(
            dev_ptr(lw.attn_rel), dev_ptr(lw.attn_sink_proj),
            dev_ptr(lw.attn_gate), d_preq_, d_rel_, d_sink_, d_gate_, h,
            cfg.num_q_heads * cfg.rel_dim, lw.q_heads, q_dim, n, h / 32,
            stream_)) {
      gate_done = true;
      sink_done = true;
    }
  }
  if (!gate_done && n >= 1 && n <= 8 &&
      preq_bytes_ >= core::compute::gemm::NarrowQ80PrequantBytes(n, h) &&
      lw.attn_rel.type == core::GgmlType::kQ8_0 &&
      lw.attn_gate.type == core::GgmlType::kQ8_0) {
    if (!qin_prequantized && core::compute::gemm::PrequantizeQ8_1(
                                 q_in, d_preq_, n, h, stream_) == 0) {
      qin_prequantized = true;
    }
    const core::compute::gemm::NarrowQ80Target targets[2] = {
        {dev_ptr(lw.attn_rel), d_rel_,
         static_cast<std::uint32_t>(cfg.num_q_heads * cfg.rel_dim)},
        {dev_ptr(lw.attn_gate), d_gate_, q_dim},
    };
    if (qin_prequantized &&
        core::compute::gemm::LaunchNarrowQ80MultiDecode(
            targets, 2, d_preq_, h, n,
            core::compute::gemm::NarrowQ80PrequantStrideBlocks(h), stream_)) {
      gate_done = true;
    }
  }
  if (!gate_done && !ctx.fusion_rel_sink_done) {
    inkling_gemm_qin(lw.attn_rel, d_rel_, cfg.num_q_heads * cfg.rel_dim);
  }
  const std::uint32_t kv_plane =
      (sconv_slot_ == 0 || layer < cfg.loop_core_start ||
       layer >= cfg.loop_core_end)
          ? layer
          : (cfg.num_layers +
             static_cast<std::uint32_t>(sconv_slot_ - 1U) *
                 (cfg.loop_core_end - cfg.loop_core_start) +
             (layer - cfg.loop_core_start));
  if (capture_by_pos_) {
    kernels::FillLogScaleTauByPos(d_tau_, d_pos_, cfg.log_scale_floor,
                                  cfg.log_scale_alpha, is_global, stream_);
  } else {
    for (const Segment& seg : segs_)
      kernels::FillLogScaleTau(d_tau_ + seg.row, seg.n, seg.pos,
                               cfg.log_scale_floor, cfg.log_scale_alpha,
                               is_global, stream_);
  }
  kernels::RelClipTau(d_rel_,
                      static_cast<const float*>(lw.attn_rel_clip.device),
                      d_tau_, n, lw.q_heads, kRelClip, stream_);
  if (layer == 0)
    ParityDump("dbg-L0-rel", d_rel_, n, lw.q_heads * cfg.rel_dim, stream_);
  DbgDump(layer, "rel", d_rel_, n, lw.q_heads * cfg.rel_dim, stream_);
  if (is_global) {
    // LogScale on Q (transformers v1 applies tau to query and position bias;
    // v2 keeps the query term; the rel term rides RelClipTau above).
    kernels::ScaleRows(d_q_, d_tau_, n, q_dim, stream_);
  }

  if (!sink_done && !ctx.fusion_rel_sink_done)
    inkling_gemm_qin(lw.attn_sink_proj, d_sink_, lw.q_heads);
  if (layer == 0)
    ParityDump("dbg-L0-sink", d_sink_, n, lw.q_heads, stream_);
  DbgDump(layer, "sink", d_sink_, n, lw.q_heads, stream_);

  for (const Segment& seg : segs_) {
    if (!AttendSegment(seg, lw, kv_plane, window, prof_lt, error_msg))
      return false;
  }
  MarkStage(ChunkGroup::kKvStored);

  if (layer == 0) ParityDump("dbg-L0-attn", d_attn_out_, n, q_dim, stream_);
  DbgDump(layer, "attn", d_attn_out_, n, q_dim, stream_);
  g_prof.attn_ms += ProfTick(stream_, &prof_lt);
  if (!gate_done && !ctx.gate_projected && !ctx.fusion_qkvg_done)
    inkling_gemm_qin(lw.attn_gate, d_gate_, q_dim);
  { char nm[64]; snprintf(nm, sizeof(nm), "L%u-attn-out-raw", layer);
    CheckFinite(nm, d_attn_out_, static_cast<std::size_t>(n) * q_dim, stream_); }
  if (layer == 0) ParityDump("dbg-L0-gate", d_gate_, n, q_dim, stream_);
  DbgDump(layer, "gate", d_gate_, n, q_dim, stream_);
  if (!core::compute::gemm::NpuSliceDrainBankCtx(&ctx.bank)) {
    if (error_msg != nullptr)
      *error_msg = "inkling: npu slice drain failed";
    return false;
  }
  kernels::SigmoidGateMul(d_attn_out_, d_gate_, wide ? d_x16_ : nullptr, n,
                          lw.q_heads, cfg.head_dim, stream_);
  if (wide && model_->fusion_ != nullptr && n >= model_->fusion_min_tokens_ &&
      n <= 2048u) {
    core::engine::FusionTicket o_ticket{};
    float* const o_outs[1] = {d_proj_out_};
    if (!model_->fusion_->SubmitGroupAsync(1, layer, d_x16_, o_outs, n, stream_,
                                           &o_ticket, error_msg) ||
        !model_->fusion_->DrainGroup(o_ticket, error_msg)) {
      return false;
    }
  } else if (wide)
    projected &= core::compute::gemm::QuantGemmPrefill(
                     lw.wo.device, static_cast<int>(lw.wo.type), d_x16_,
                     d_proj_out_, n, h, q_dim, d_wdq_, wdq_elems_ * 2,
                     stream_) == ::mbufo::core::quant::Status::kOk;
  else
    InklingGemm(lw.wo, d_attn_out_, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_,
                preq_bytes_, d_proj_out_, n, static_cast<std::uint32_t>(h),
                q_dim, stream_);
  if (!projected) {
    if (error_msg != nullptr)
      *error_msg = "inkling: attention projection";
    return false;
  }
  if (layer == 0) ParityDump("dbg-L0-wo", d_proj_out_, n, static_cast<std::uint32_t>(h), stream_);
  DbgDump(layer, "wo", d_proj_out_, n, static_cast<std::uint32_t>(h), stream_);
  if (wide) {
    // The post-conv writes the residual stream directly; a block boundary
    // replaces the layer input (already in the snapshot bank).
    if (!AwaitEarlier(ChunkGroup::kAttnAdded, 1U))
      return false;
    residual_conv(d_proj_out_, lw.attn_post_conv, &Session::sconv_pa_,
                  &Session::sconv_bk_pa_, !is_boundary);
    MarkStage(ChunkGroup::kAttnAdded);
  } else if (n == 1U && !is_boundary && segs_.size() == 1U &&
             conv_backup(segs_[0], &Session::sconv_bk_pa_,
                         static_cast<std::uint32_t>(h)) == nullptr) {
    kernels::StaticSconvForward(
        d_proj_out_,
        conv_state(segs_[0].session->sconv_pa_, static_cast<std::uint32_t>(h)),
        static_cast<const float*>(lw.attn_post_conv.device), hidden, 1U,
        static_cast<std::uint32_t>(h), kInvSqrt5, stream_, nullptr, nullptr, 0,
        true);
  } else {
    static_conv(d_proj_out_, lw.attn_post_conv, &Session::sconv_pa_,
                d_proj_out_, static_cast<std::uint32_t>(h),
                &Session::sconv_bk_pa_);
    DbgDumpFullM(layer, "m-postattn", d_proj_out_, n,
                 static_cast<std::uint32_t>(h), stream_);
    if (is_boundary) {
      // Block-boundary residual: attention branch only, no skip of the layer
      // input (the input already went to the snapshot bank above).
      if (!Check(hipMemcpyAsync(hidden, d_proj_out_,
                                static_cast<std::size_t>(n) * h * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 error_msg, "boundary residual copy")) {
        return false;
      }
    } else {
      kernels::AddResidual(hidden, d_proj_out_, static_cast<std::size_t>(n) * h,
                           stream_);
    }
  }
  { char nm1[64], nm2[64];
    snprintf(nm1, sizeof(nm1), "L%u-attn-proj", layer);
    snprintf(nm2, sizeof(nm2), "L%u-hidden-after-attn", layer);
    CheckFinite(nm1, d_proj_out_, static_cast<std::size_t>(n) * h, stream_);
    CheckFinite(nm2, hidden, static_cast<std::size_t>(n) * h, stream_); }
  if (layer == 0) ParityDump("parity-L0-after-attn", hidden, n, h, stream_);
  DbgDump(layer, "after-attn", hidden, n, h, stream_);
  DbgDumpFullM(layer, "m-afattn", hidden, n, h, stream_);

  // MLP-side bank mix writes to d_attn_out_ (free since the o_proj
  // consumed the attention output) so the residual base in `hidden` survives
  // for the final add below (reference adds residual R, never the mixed T).
  float* mix_out = hidden;
  if (half) {
    kernels::MultiQueryResAttnDirect(
        snap_bank, *snap_count, snap_stride, hidden, false,
        static_cast<const float*>(lw.ffn_res_query.device),
        reinterpret_cast<__half*>(d_attn_out_), nullptr, nullptr, n,
        static_cast<std::uint32_t>(h), kResAttnScale, stream_);
    mix_out = d_attn_out_;
  } else if (snap_bank != nullptr && snap_count != nullptr &&
             !lw.ffn_res_query.empty() && *snap_count < max_snaps_) {
    kernels::MultiQueryResAttnDirect(
        snap_bank, *snap_count, snap_stride, hidden, false,
        static_cast<const float*>(lw.ffn_res_query.device), 1, d_attn_out_,
        nullptr, nullptr, n, static_cast<std::uint32_t>(h), kResAttnScale,
        stream_);
    mix_out = d_attn_out_;
  }

  if (layer == 0) ParityDump("dbg-L0-mlpmix", mix_out, n, h, stream_);
  DbgDump(layer, "mlpmix", mix_out, n, h, stream_);

  // Loop layers: message fusion on the mlp-mixed stream with the per-layer
  // mlp message (reference: mlp_message_gate before post_attention_layernorm).
  float* ffn_in = mix_out;
  if (msg_m != nullptr && is_loop && !LoopTensorsEmpty(lw.loop_mlp)) {
    if (!FuseHidden(mix_out, msg_m, lw.loop_mlp, d_fuse_b_, n, half,
                    error_msg)) {
      return false;
    }
    ffn_in = d_fuse_b_;
  }

  __half* moe_in = wide ? reinterpret_cast<__half*>(d_normed_) : nullptr;
  norm(ffn_in, lw.ffn_norm,
       wide ? reinterpret_cast<float*>(moe_in) : d_normed_);
  if (layer == 0) ParityDump("dbg-L0-moeln", d_normed_, n, h, stream_);
  DbgDump(layer, "moeln", d_normed_, n, h, stream_);
  g_prof.post_attn_ms += ProfTick(stream_, &prof_lt);
  if (!ForwardMoe(lw, d_normed_, moe_in, d_moe_out_, n, layer, error_msg))
    return false;
  (void)ProfTick(stream_, &prof_lt);
  { char nm[64]; snprintf(nm, sizeof(nm), "L%u-moe-out", layer);
    CheckFinite(nm, d_moe_out_, static_cast<std::size_t>(n) * h, stream_); }
  if (layer == 0) ParityDump("parity-L0-moe-raw", d_moe_out_, n, h, stream_);
  DbgDump(layer, "moe-raw", d_moe_out_, n, h, stream_);
  DbgDumpFullM(layer, "m-moeraw", d_moe_out_, n, h, stream_);
  if (wide) {
    if (!AwaitEarlier(ChunkGroup::kMoeAdded, 1U))
      return false;
    residual_conv(d_moe_out_, lw.ffn_post_conv, &Session::sconv_pm_,
                  &Session::sconv_bk_pm_, true);
    MarkStage(ChunkGroup::kMoeAdded);
  } else if (n == 1U && segs_.size() == 1U &&
             conv_backup(segs_[0], &Session::sconv_bk_pm_,
                         static_cast<std::uint32_t>(h)) == nullptr) {
    kernels::StaticSconvForward(
        d_moe_out_,
        conv_state(segs_[0].session->sconv_pm_, static_cast<std::uint32_t>(h)),
        static_cast<const float*>(lw.ffn_post_conv.device), hidden, 1U,
        static_cast<std::uint32_t>(h), kInvSqrt5, stream_, nullptr, nullptr, 0,
        true);
  } else {
    static_conv(d_moe_out_, lw.ffn_post_conv, &Session::sconv_pm_, d_moe_out_,
                static_cast<std::uint32_t>(h), &Session::sconv_bk_pm_);
    DbgDump(layer, "postmoe", d_moe_out_, n, h, stream_);
    DbgDumpFullM(layer, "m-postmoe", d_moe_out_, n, h, stream_);
    kernels::AddResidual(hidden, d_moe_out_, static_cast<std::size_t>(n) * h,
                         stream_);
  }
  if (layer == 0) ParityDump("parity-L0-after-moe", hidden, n, h, stream_);
  DbgDump(layer, "after-moe", hidden, n, h, stream_);
  DbgDumpFullM(layer, "m-afmoe", hidden, n, h, stream_);
  g_prof.post_moe_ms += ProfTick(stream_, &prof_lt);
  return true;
}

bool Session::ForwardLayer(std::uint32_t layer, float* hidden, std::uint32_t n,
                           std::uint32_t start_pos, const float* msg_q,
                           const float* msg_k, const float* msg_v,
                           const float* msg_m, float* snap_bank,
                           std::uint32_t snap_stride, std::uint32_t* snap_count,
                           std::string* error_msg) {
  LayerSplitCtx ctx;
  if (!ForwardLayerFront(layer, hidden, n, start_pos, msg_q, msg_k, msg_v,
                         msg_m, snap_bank, snap_stride, snap_count, ctx,
                         error_msg)) {
    return false;
  }
  if (!ForwardLayerBack(layer, hidden, n, start_pos, msg_q, msg_k, msg_v, msg_m,
                        snap_bank, snap_stride, snap_count, ctx, error_msg)) {
    return false;
  }
  if (order_ != nullptr)
    ++order_->visit;
  return true;
}
bool Session::ForwardChunk(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos,
                              std::string* error_msg, bool all_logits) {
  auto prof_ct = std::chrono::steady_clock::now();
  if (ProfileEnabled()) g_prof.Reset(static_cast<std::uint32_t>(tokens.size()));
  const auto& cfg = model_->weights_->config;
  const auto& w = *model_->weights_;
  const std::size_t h = cfg.hidden_size;
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0) return true;
  if (!joint_)
    segs_.assign(1, Segment{order_ != nullptr ? order_->group->owner : this, 0,
                            n, start_pos});
  if (InklingDebugEnabled()) {
    fprintf(stderr, "[inkling-dbg] tokens: n=%u vocab=%u h=%zu type=%d rows=%llu cols=%llu",
            n, cfg.vocab_size, h, static_cast<int>(w.token_embd.type),
            (unsigned long long)w.token_embd.rows,
            (unsigned long long)w.token_embd.cols);
    for (std::uint32_t i = 0; i < n; ++i) fprintf(stderr, " %d", tokens[i]);
    fprintf(stderr, "\n");
    fflush(stderr);
  }

  const std::uint32_t snap_stride =
      static_cast<std::uint32_t>((max_snaps_ - 1U) * h);
  sconv_slot_ = 0;

  if (!Check(hipMemcpyAsync(d_tokens_, tokens.data(),
                            static_cast<std::size_t>(n) * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream_),
             error_msg, "copy tokens")) {
    return false;
  }
  const bool can_graph =
      (n == 1 && !joint_ && !all_logits && !InklingDebugEnabled() &&
       !ParityEnabled() && !ProfileEnabled());
  auto prof_lmt = std::chrono::steady_clock::now();
  auto run_forward_body = [&]() -> bool {
  if (!core::compute::gemm::EmbedGather(
          w.token_embd.device, static_cast<int>(w.token_embd.type), d_tokens_,
          d_hidden_, n, static_cast<std::uint32_t>(h), stream_)) {
    if (error_msg != nullptr) *error_msg = "inkling: EmbedGather failed";
    return false;
  }
  kernels::RmsNormGamma(d_hidden_,
                        static_cast<const float*>(w.token_embd_norm.device),
                        d_hidden_, n, static_cast<std::uint32_t>(h),
                        cfg.rms_norm_eps, stream_);
  for (const Segment& seg : segs_) {
    if (seg.session != this && order_ == nullptr)
      continue;
    const std::uint32_t seg_end = seg.pos + seg.n;
    for (const auto& img : seg.session->image_injections_) {
      const std::uint32_t img_len =
          static_cast<std::uint32_t>(img.embeds.size() / h);
      const std::uint32_t img_end = img.offset + img_len;
      const std::uint32_t ov_start = std::max(seg.pos, img.offset);
      const std::uint32_t ov_end = std::min(seg_end, img_end);
      if (ov_start < ov_end) {
        const std::uint32_t cnt = ov_end - ov_start;
        if (!Check(hipMemcpyAsync(
                       d_hidden_ + static_cast<std::size_t>(seg.row + ov_start -
                                                            seg.pos) *
                                       h,
                       img.embeds.data() +
                           static_cast<std::size_t>(ov_start - img.offset) * h,
                       static_cast<std::size_t>(cnt) * h * sizeof(float),
                       hipMemcpyHostToDevice, stream_),
                   error_msg, "inject vision embeds")) {
          return false;
        }
      }
    }
  }
  CheckFinite("embed-norm", d_hidden_, static_cast<std::size_t>(n) * h, stream_);
  ParityDump("parity-embed", d_hidden_, n, h, stream_);

  std::uint32_t snap_count = 0;
  // Snapshot pushes happen inside ForwardLayer on block boundaries
  // (layers 0, 6, 12, 18 push their inputs); see the bank rule there.

  // Layers 0-5 (once per chunk; non-loop, no fusion).
  for (std::uint32_t l = 0; l <= 5; ++l) {
    if (!ForwardLayer(l, d_hidden_, n, start_pos, nullptr, nullptr, nullptr,
                        nullptr, d_snaps_,
                      snap_stride, &snap_count, error_msg)) {
      return false;
    }
    if (d_dspark_h5_ != nullptr && l == 4) {
      if (!Check(hipMemcpyAsync(d_dspark_h5_, d_hidden_,
                                static_cast<std::size_t>(n) * h * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 error_msg, "save dspark h5")) {
        return false;
      }
    }
    { char nm[64]; snprintf(nm, sizeof(nm), "chunk-layer%u-exit-hidden", l);
      if (l == 5) CheckFinite(nm, d_hidden_, static_cast<std::size_t>(n) * h, stream_); }
    if (l == 5) ParityDump("parity-layer05", d_hidden_, n, h, stream_);
    if (l <= 4) { char pnm[64]; snprintf(pnm, sizeof(pnm), "parity-layer%02u", l); ParityDump(pnm, d_hidden_, n, h, stream_); }
  }

  const std::uint32_t loop_start = cfg.loop_core_start;  // 6
  const std::uint32_t loop_end = cfg.loop_core_end;      // 18
  const std::size_t kv_row = static_cast<std::size_t>(cfg.num_kv_heads) *
                             cfg.head_dim;
  // Per-row bytes on the cache plane: F16 half rows, or each side's blocked
  // row stride (keys 34B blocks; values 34B blocks or 18B packed nibbles).
  const std::size_t kv_row_b_k =
      kv_mode_ == KvMode::kF16 ? kv_row * 2 : kv_row_stride_k_;
  const std::size_t kv_row_b_v =
      kv_mode_ == KvMode::kF16 ? kv_row * 2 : kv_row_stride_v_;

  // Pass 1: loop core without fusion; snapshots to slots 1..3.
  for (std::uint32_t l = loop_start; l < loop_end; ++l) {
    if (!ForwardLayer(l, d_hidden_, n, start_pos, nullptr, nullptr, nullptr,
                        nullptr, d_snaps_,
                      snap_stride, &snap_count, error_msg)) {
      return false;
    }
    { if (l == 11 || l == 17) { char nm[64]; snprintf(nm, sizeof(nm), "chunk-layer%u-exit-hidden", l);
    if (l == 11) ParityDump("parity-p1-layer11", d_hidden_, n, h, stream_);
    if (l == 17) ParityDump("parity-p1-layer17", d_hidden_, n, h, stream_);
      CheckFinite(nm, d_hidden_, static_cast<std::size_t>(n) * h, stream_); } }
  }
  CheckFinite("pass1-out-hidden", d_hidden_, static_cast<std::size_t>(n) * h, stream_);
  ParityDump("parity-pass1-out", d_hidden_, n, h, stream_);
  if (eagle_taps_ &&
      !Check(hipMemcpyAsync(d_eagle1_, d_hidden_,
                            static_cast<std::size_t>(n) * h * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             error_msg, "eagle tap1 capture")) {
    return false;
  }

  sconv_slot_ = 0;

  // Passes 2/3: reset to layer-5 exit, fuse with previous-pass products.
  // Sconv states are per-pass slots, so no backup is needed there; the KV
  // planes are positional (restored below).
  for (std::uint32_t pass = 2; pass <= 3; ++pass) {
    sconv_slot_ = pass - 1;
    // Stage the previous-pass hidden into slot 3; messages attend over the
    // frozen slots {2, 3} (slot 2 = prev-pass layer-12 input). Slot 1 holds the
    // layer-6 input of every pass, the layer-5 exit.
    kernels::SnapPush(d_hidden_, d_snaps_, n, static_cast<std::uint32_t>(h),
                      snap_stride, 3, stream_);
    kernels::SnapSlice(d_snaps_, snap_stride, 1U, d_hidden_,
                       static_cast<std::uint32_t>(h), n,
                       static_cast<std::uint32_t>(h), stream_);
    CheckFinite("pass-in-hidden-reset", d_hidden_, static_cast<std::size_t>(n) * h, stream_);
    { char pnm[64]; snprintf(pnm, sizeof(pnm), "parity-pass%d-in-reset", pass); ParityDump(pnm, d_hidden_, n, h, stream_); }
    // Per-layer loop messages (reference Inkling2LoopMessageAttentionResidual:
    // messages = attention over previous-pass bank + hidden with the layer's
    // own 4 query vectors, one stream per message).
    // Query mapping A: loop_res_query holds interleaved (q, mlp) pairs per
    // loop layer, loop_kv_res_query holds (k, v) pairs: loop layer l
    // (li = l - loop_start) uses res vectors 2*li (q), 2*li+1 (mlp) and
    // kv vectors 2*li (k), 2*li+1 (v).
    const float* res_qbase =
        static_cast<const float*>(w.loop_res_query.device);
    const float* kv_qbase =
        static_cast<const float*>(w.loop_kv_res_query.device);
    // Freeze the message bank: the layer loop below rebuilds slots 1..2
    // progressively, so per-layer messages must read from this copy.
    for (std::uint32_t slot = 0; slot < 2U; ++slot)
      kernels::SnapSlice(d_snaps_, snap_stride, 2U + slot,
                         d_prevbank_ + static_cast<std::size_t>(slot) * h,
                         static_cast<std::uint32_t>(2 * h), n,
                         static_cast<std::uint32_t>(h), stream_);
    // Rewind the bank to the pre-loop prefix ([embed]); layer 6/12
    // pushes rebuild slots 1..2 progressively, overwriting the prev pass.
    snap_count = 1;
    for (std::uint32_t l = loop_start; l < loop_end; ++l) {
      const std::uint32_t li = l - loop_start;
      const float* qptr_q = res_qbase + static_cast<std::size_t>(2) * li * h;
      const float* qptr_m = qptr_q + h;
      const float* qptr_k = kv_qbase + static_cast<std::size_t>(2) * li * h;
      const float* qptr_v = qptr_k + h;
      if (HalfMixes(l, n))
        kernels::MultiQueryResAttn4(
            d_prevbank_, static_cast<std::uint32_t>(2 * h), qptr_q, qptr_k,
            qptr_v, qptr_m, reinterpret_cast<__half*>(d_msg_),
            reinterpret_cast<__half*>(d_kvmsg_),
            reinterpret_cast<__half*>(d_msgv_),
            reinterpret_cast<__half*>(d_msgm_), n,
            static_cast<std::uint32_t>(h), kResAttnScale, stream_);
      else
        kernels::MultiQueryResAttn4(
            d_prevbank_, 2, static_cast<std::uint32_t>(2 * h), qptr_q, qptr_k,
            qptr_v, qptr_m, d_msg_, d_kvmsg_, d_msgv_, d_msgm_, n,
            static_cast<std::uint32_t>(h), kResAttnScale, stream_);
      { char qnm[64];
        snprintf(qnm, sizeof(qnm), "parity-pass%d-L%02u-msgq", pass, l);
        ParityDump(qnm, d_msg_, n, h, stream_);
        snprintf(qnm, sizeof(qnm), "parity-pass%d-L%02u-msgk", pass, l);
        ParityDump(qnm, d_kvmsg_, n, h, stream_);
        snprintf(qnm, sizeof(qnm), "parity-pass%d-L%02u-msgv", pass, l);
        ParityDump(qnm, d_msgv_, n, h, stream_);
        snprintf(qnm, sizeof(qnm), "parity-pass%d-L%02u-msgm", pass, l);
        ParityDump(qnm, d_msgm_, n, h, stream_); }
      if (!ForwardLayer(l, d_hidden_, n, start_pos, d_msg_, d_kvmsg_, d_msgv_,
                        d_msgm_, d_snaps_, snap_stride, &snap_count,
                        error_msg)) {
        return false;
      }
      if (d_dspark_h23_ != nullptr && pass == 2 && l == 10) {
        if (!Check(hipMemcpyAsync(d_dspark_h23_, d_hidden_,
                                  static_cast<std::size_t>(n) * h * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   error_msg, "save dspark h23")) {
          return false;
        }
      }
      if (d_dspark_h41_ != nullptr && pass == 3 && l == 16) {
        if (!Check(hipMemcpyAsync(d_dspark_h41_, d_hidden_,
                                  static_cast<std::size_t>(n) * h * sizeof(float),
                                  hipMemcpyDeviceToDevice, stream_),
                   error_msg, "save dspark h41")) {
          return false;
        }
      }
      if (l == 11 || l == 17) { char pnm[64]; snprintf(pnm, sizeof(pnm), "parity-pass%d-layer%u", pass, l); ParityDump(pnm, d_hidden_, n, h, stream_); }
      { char pnm2[64]; snprintf(pnm2, sizeof(pnm2), "parity-pass%d-L%02u-out", pass, l); ParityDump(pnm2, d_hidden_, n, h, stream_); }
    }
    CheckFinite(pass == 2 ? "pass2-out-hidden" : "pass3-out-hidden", d_hidden_,
                static_cast<std::size_t>(n) * h, stream_);
    { char pnm[64]; snprintf(pnm, sizeof(pnm), "parity-pass%d-out", pass); ParityDump(pnm, d_hidden_, n, h, stream_); }
    if (pass == 2) {
      if (eagle_taps_ &&
          !Check(hipMemcpyAsync(d_eagle2_, d_hidden_,
                                static_cast<std::size_t>(n) * h * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 error_msg, "eagle tap2 capture")) {
        return false;
      }
    }
  }

  if (eagle_taps_ &&
      !Check(hipMemcpyAsync(d_eagle3_, d_hidden_,
                            static_cast<std::size_t>(n) * h * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             error_msg, "eagle tap3 capture")) {
    return false;
  }
  // Layers 18-23 (once; pass-3 hidden). Non-loop layers use slot 0.
  sconv_slot_ = 0;
  for (std::uint32_t l = loop_end; l < cfg.num_layers; ++l) {
    if (!ForwardLayer(l, d_hidden_, n, start_pos, nullptr, nullptr, nullptr,
                        nullptr, d_snaps_,
                      snap_stride, &snap_count, error_msg)) {
      return false;
    }
    { if (l == 23) { char nm[64]; snprintf(nm, sizeof(nm), "chunk-layer%u-exit-hidden", l);
    if (l == 23) ParityDump("parity-layer23", d_hidden_, n, h, stream_);
      CheckFinite(nm, d_hidden_, static_cast<std::size_t>(n) * h, stream_); }
      { char lnm[64]; snprintf(lnm, sizeof(lnm), "parity-layer%02u", l); ParityDump(lnm, d_hidden_, n, h, stream_); } }
  }

  prof_lmt = std::chrono::steady_clock::now();
  if (ProfileEnabled()) (void)hipStreamSynchronize(stream_);
  const bool needs_logits = order_ == nullptr || order_->Last();
  if (!needs_logits && !eagle_taps_)
    return true;
  // Output: res-attention mix over the final bank + last hidden, then
  // norm (reference: final_input mix first, norm after), lm head, softcap.
  if (!w.output_res_query.empty() && snap_count > 0 &&
      snap_count < max_snaps_) {
    kernels::MultiQueryResAttnDirect(
        d_snaps_, snap_count, snap_stride, d_hidden_, false,
        static_cast<const float*>(w.output_res_query.device), 1, d_hidden_,
        nullptr, nullptr, n, static_cast<std::uint32_t>(h), kResAttnScale,
        stream_);
  }
  kernels::RmsNormGamma(d_hidden_,
                        static_cast<const float*>(w.output_norm.device),
                        d_hidden_, n, static_cast<std::uint32_t>(h),
                        cfg.rms_norm_eps, stream_);
  if (!needs_logits)
    return true;
  if (joint_)
    return JointLogits(error_msg);
  if (all_logits && d_all_logits_ != nullptr &&
      n <= DsparkModel::kBlockSize) {
    InklingGemm(w.output, d_hidden_, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_,
                preq_bytes_, d_all_logits_, n, vocab_rows_,
                static_cast<std::uint32_t>(h), stream_);
    core::compute::gemm::SoftCap(
        d_all_logits_, cfg.final_logit_softcap,
        static_cast<std::size_t>(n) * vocab_rows_, stream_);
    if (!MaskPadding(d_all_logits_, n, error_msg))
      return false;
    if (!Check(hipMemcpyAsync(
                   d_logits_,
                   d_all_logits_ +
                       static_cast<std::size_t>(n - 1) * vocab_rows_,
                   static_cast<std::size_t>(vocab_rows_) * sizeof(float),
                   hipMemcpyDeviceToDevice, stream_),
               error_msg, "copy last all_logits")) {
      return false;
    }
  } else {
    const float* last = d_hidden_ + static_cast<std::size_t>(n - 1) * h;
  ParityDump("parity-final-hidden", d_hidden_, n, h, stream_);
    InklingGemm(w.output, last, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_,
                preq_bytes_, d_logits_, 1, vocab_rows_,
                static_cast<std::uint32_t>(h), stream_);
    core::compute::gemm::SoftCap(d_logits_, cfg.final_logit_softcap,
                                 vocab_rows_, stream_);
    if (!MaskPadding(d_logits_, 1, error_msg))
      return false;
  }
  CheckFinite("final-logits-precopy", d_logits_, vocab_rows_, stream_);
  return true;
  };
  if (can_graph) {
    if (!Check(hipMemcpyAsync(d_pos_, &start_pos, sizeof(std::uint32_t),
                              hipMemcpyHostToDevice, stream_),
               error_msg, "copy pos")) {
      return false;
    }
    if (decode_graph_exec_ != nullptr) {
      if (!Check(hipGraphLaunch(decode_graph_exec_, stream_), error_msg,
                 "launch decode graph")) {
        return false;
      }
    } else {
      if (!Check(hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal),
                 error_msg, "begin decode graph")) {
        return false;
      }
      capture_by_pos_ = true;
      const bool ok = run_forward_body();
      capture_by_pos_ = false;
      if (!ok) {
        hipGraph_t tmp = nullptr;
        (void)hipStreamEndCapture(stream_, &tmp);
        if (tmp != nullptr) (void)hipGraphDestroy(tmp);
        return false;
      }
      if (!Check(hipStreamEndCapture(stream_, &decode_graph_), error_msg,
                 "end decode graph") ||
          !Check(hipGraphInstantiate(&decode_graph_exec_, decode_graph_,
                                     nullptr, nullptr, 0),
                 error_msg, "instantiate decode graph") ||
          !Check(hipGraphLaunch(decode_graph_exec_, stream_), error_msg,
                 "launch captured decode graph")) {
        return false;
      }
    }
  } else {
    if (!run_forward_body()) return false;
  }
  if (joint_)
    return FinishJoint(error_msg);

  if (order_ == nullptr && dspark_ != nullptr &&
      !CaptureDraftContext(*this, start_pos, n, error_msg)) {
    return false;
  }
  if (order_ != nullptr && !order_->Last()) {
    WaitStream(stream_);
    return Check(hipStreamSynchronize(stream_), error_msg, "sync chunk");
  }

  WaitStream(stream_);
  if (!Check(hipMemcpyAsync(host_logits_.data(), d_logits_,
                            static_cast<std::size_t>(vocab_rows_) *
                                sizeof(float),
                            hipMemcpyDeviceToHost, stream_),
             error_msg, "copy logits") ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync forward")) {
    return false;
  }
  if (ProfileEnabled()) {
    g_prof.lm_head_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_lmt).count();
    g_prof.total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - prof_ct).count();
    g_prof.Dump();
  }
    CheckFinite("final-logits", d_logits_, vocab_rows_, stream_);
  CheckFiniteHost("final-logits-host", host_logits_.data(), host_logits_.size());
  if (ParityEnabled() && !host_logits_.empty()) {
    std::size_t amx = 0;
    for (std::size_t i = 1; i < host_logits_.size(); ++i) if (host_logits_[i] > host_logits_[amx]) amx = i;
    fprintf(stderr, "[inkling-parity] final-argmax: id=%zu logit=%.6g\n", amx, (double)host_logits_[amx]);
    fflush(stderr);
  }
  return true;
}

bool Session::CaptureDraftContext(const Session& from, std::uint32_t start_pos,
                                  std::uint32_t n, std::string* error_msg) {
  const std::array<const float*, DsparkModel::kNumTargetLayers> th =
      from.eagle_taps_
          ? std::array<const float*,
                       DsparkModel::kNumTargetLayers>{from.d_eagle1_,
                                                      from.d_eagle2_,
                                                      from.d_eagle3_,
                                                      from.d_hidden_}
          : std::array<const float*, DsparkModel::kNumTargetLayers>{
                from.d_dspark_h5_, from.d_dspark_h23_, from.d_dspark_h41_,
                from.d_hidden_};
  return dspark_->CaptureContext(th, start_pos, n, error_msg);
}

void Session::ChunkGroup::Fail() {
  const std::lock_guard lock(mu);
  failed = true;
  changed.notify_all();
}

void Session::MarkStage(ChunkGroup::Stage stage) {
  if (order_ == nullptr)
    return;
  ChunkGroup& group = *order_->group;
  const std::lock_guard lock(group.mu);
  group.marks[(order_->visit * group.count + order_->index) *
                  ChunkGroup::kStages +
              stage] = 1;
  group.changed.notify_all();
}

bool Session::AwaitStage(ChunkGroup::Stage stage, std::uint32_t chunk) {
  ChunkGroup& group = *order_->group;
  std::unique_lock lock(group.mu);
  const char& mark =
      group.marks[(order_->visit * group.count + chunk) * ChunkGroup::kStages +
                  stage];
  group.changed.wait(lock, [&] { return group.failed || mark != 0; });
  return !group.failed;  // the chunk that failed has the message
}

bool Session::AwaitEarlier(ChunkGroup::Stage stage, std::uint32_t back) {
  return order_ == nullptr || order_->index < back ||
         AwaitStage(stage, order_->index - back);
}

bool Session::GroupsChunks(std::uint32_t tokens) const noexcept {
  // Without NPU work there is nothing to group; diagnostics read one chunk.
  // The non-Eagle drafter reads the final hidden rows, which only the last
  // chunk computes.
  return !model_->prefill_lanes_.empty() && tokens > kChunk &&
         tokens <= model_->MaxPrefillStep() &&
         (dspark_ == nullptr || eagle_taps_) && !InklingDebugEnabled() &&
         !ParityEnabled() && !ProfileEnabled();
}

std::uint32_t Session::PrefillStep(std::uint32_t remaining) const {
  // Equal steps: a short tail would leave the NPU and the experts idle.
  const std::uint32_t most = model_->MaxPrefillStep();
  const std::uint32_t steps = (remaining + most - 1U) / most;
  const std::uint32_t step = (remaining + steps - 1U) / std::max(steps, 1U);
  return GroupsChunks(step) ? step : PrefillChunkSize(remaining);
}

bool Session::ForwardGroup(std::span<const std::int32_t> tokens,
                           std::uint32_t start_pos, std::string* error_msg) {
  const auto& cfg = model_->weights_->config;
  const auto total = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t count = (total + kChunk - 1U) / kChunk;
  const std::uint32_t rows = (total + count - 1U) / count;
  ChunkGroup group(
      this, count, rows,
      cfg.num_layers + 2U * (cfg.loop_core_end - cfg.loop_core_start));
  const auto run = [&](Session& lane, std::uint32_t index, std::string* error) {
    const std::uint32_t at = index * rows;
    const auto part = tokens.subspan(at, std::min(rows, total - at));
    ChunkOrder order{&group, index, 0U};
    const hipStream_t own = std::exchange(lane.stream_, stream_);
    lane.order_ = &order;
    bool ok = lane.ForwardChunk(part, start_pos + at, error);
    lane.order_ = nullptr;
    lane.stream_ = own;
    if (ok && dspark_ != nullptr) {
      // The drafter takes the chunks in order.
      {
        std::unique_lock lock(group.mu);
        group.changed.wait(
            lock, [&] { return group.failed || group.captured == index; });
        ok = !group.failed;
      }
      ok =
          ok &&
          CaptureDraftContext(lane, start_pos + at,
                              static_cast<std::uint32_t>(part.size()), error) &&
          Check(hipStreamSynchronize(stream_), error, "sync draft context");
    }
    if (!ok) {
      group.Fail();
      return false;
    }
    const std::lock_guard lock(group.mu);
    group.captured = index + 1U;
    group.changed.notify_all();
    return true;
  };
  int device = 0;
  (void)hipGetDevice(&device);
  std::vector<std::string> errors(count - 1U);
  std::vector<std::thread> lanes;
  lanes.reserve(errors.size());
  for (std::uint32_t i = 0; i + 1U < count; ++i) {
    lanes.emplace_back([&, i] {
      if (!Check(hipSetDevice(device), &errors[i], "lane device") ||
          !run(*model_->prefill_lanes_[i], i, &errors[i])) {
        group.Fail();
      }
    });
  }
  // The last chunk runs here because the session keeps its logits.
  const bool ok = run(*this, count - 1U, error_msg);
  for (auto& lane : lanes)
    lane.join();
  if (error_msg != nullptr) {
    for (const auto& error : errors) {
      if (error_msg->empty())
        *error_msg = error;
    }
  }
  return ok && !group.failed;
}

bool Session::Forward(std::span<const std::int32_t> tokens,
                      std::uint32_t start_pos, std::string* error_msg) {
  if (tokens.empty()) return true;
  if (start_pos > history_.size()) {
    if (error_msg != nullptr) {
      *error_msg = "inkling Forward: start_pos out of range";
    }
    return false;
  }
  if (start_pos + tokens.size() > model_->MaxContext()) {
    if (error_msg != nullptr) *error_msg = "inkling Forward: context overflow";
    return false;
  }
  if (start_pos == 0) ResetStreamState();
  history_.resize(start_pos);
  std::size_t off = 0;
  while (off < tokens.size()) {
    const auto left = static_cast<std::uint32_t>(tokens.size() - off);
    const std::uint32_t step = PrefillStep(left);
    const auto part = tokens.subspan(off, step);
    const std::uint32_t pos = start_pos + static_cast<std::uint32_t>(off);
    if (!(step > kChunk ? ForwardGroup(part, pos, error_msg)
                        : ForwardChunk(part, pos, error_msg))) {
      return false;
    }
    history_.insert(history_.end(), part.begin(), part.end());
    off += step;
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt,
                   std::string* error_msg) {
  if (prompt.empty()) {
    if (error_msg != nullptr) *error_msg = "inkling Sync: empty prompt";
    return false;
  }
  if (prompt.size() > model_->MaxContext()) {
    if (error_msg != nullptr) *error_msg = "inkling Sync: prompt exceeds context";
    return false;
  }
  std::size_t common = 0;
  while (common < history_.size() && common < prompt.size() &&
         history_[common] == prompt[common]) {
    ++common;
  }
  // Placeholder tokens are the same for every image: history is shared only
  // up to the first image that differs.
  std::vector<ImageMark> images;
  for (const auto& img : image_injections_) {
    if (img.offset < prompt.size())
      images.push_back({img.offset, img.identity});
  }
  const auto stop_at_other = [&common](const std::vector<ImageMark>& a,
                                       const std::vector<ImageMark>& b) {
    for (const auto& mark : a) {
      if (mark.offset < common && std::ranges::find(b, mark) == b.end())
        common = mark.offset;
    }
  };
  stop_at_other(history_images_, images);
  stop_at_other(images, history_images_);
  if (common == prompt.size() && history_.size() == prompt.size()) {
    return true;
  }
  if (common != 0) {
    // Pure extension (a chunked prefill, or a continuation of the same
    // stream): run only the new suffix. The old code restarted from 0 here,
    // which made every prefill chunk re-prefill the whole prefix.
    if (common == history_.size()) {
      frontier_active_ = false;
      const bool was_rewound = rewound_;
      rewound_ = false;
      history_images_ = std::move(images);
      if (!Forward(prompt.subspan(common), static_cast<std::uint32_t>(common),
                   error_msg)) {
        return false;
      }
      static const bool check = std::getenv("MBUFO_INKLING_REUSE_CHECK") != nullptr;
      if (check && was_rewound) {
        // Diagnostic: recompute the whole prompt and compare the logits.
        const std::vector<float> reused = host_logits_;
        const std::vector<std::int32_t> keep(prompt.begin(), prompt.end());
        history_.clear();
        if (!Forward(keep, 0, error_msg)) return false;
        double max_diff = 0.0, max_abs = 0.0;
        std::size_t arg_a = 0, arg_b = 0;
        for (std::size_t i = 0; i < reused.size(); ++i) {
          max_diff = std::max(max_diff, std::fabs(static_cast<double>(reused[i]) - host_logits_[i]));
          max_abs = std::max(max_abs, std::fabs(static_cast<double>(host_logits_[i])));
          if (reused[i] > reused[arg_a]) arg_a = i;
          if (host_logits_[i] > host_logits_[arg_b]) arg_b = i;
        }
        std::fprintf(stderr,
                     "[inkling-reuse-check] prompt=%zu max_abs_logit_diff=%.5f "
                     "max_abs_logit=%.3f argmax_same=%d\n",
                     prompt.size(), max_diff, max_abs, arg_a == arg_b ? 1 : 0);
        // Baseline without any rewind: the same two-step prefill split at the
        // frontier. reused == split means the rewind restored the state exactly.
        const std::vector<float> fresh = host_logits_;
        history_.clear();
        if (!Forward(std::span<const std::int32_t>(keep).first(rewound_len_), 0, error_msg) ||
            !Forward(std::span<const std::int32_t>(keep).subspan(rewound_len_), rewound_len_, error_msg)) {
          return false;
        }
        double d_rs = 0.0, d_fs = 0.0;
        for (std::size_t i = 0; i < reused.size(); ++i) {
          d_rs = std::max(d_rs, std::fabs(static_cast<double>(reused[i]) - host_logits_[i]));
          d_fs = std::max(d_fs, std::fabs(static_cast<double>(fresh[i]) - host_logits_[i]));
        }
        std::fprintf(stderr,
                     "[inkling-reuse-check] split_at=%u max_diff reused_vs_split=%.5f "
                     "fresh_vs_split=%.5f\n", rewound_len_, d_rs, d_fs);
      }
      return true;
    }
    // The prompt shares the whole prompt frontier of an earlier request but
    // generation moved past it: rewind the non-positional state to the
    // frontier (ring planes, rolling conv state) and prefill only the rest.
    if (frontier_active_ && common >= frontier_len_) {
      if (!RewindToFrontier(error_msg)) return false;
      if (prompt.size() == frontier_len_) return true;
      frontier_active_ = false;
      history_images_ = std::move(images);
      const std::size_t resumed_at = frontier_len_;
      if (!Forward(prompt.subspan(frontier_len_), frontier_len_, error_msg)) {
        return false;
      }
      return true;
    }
  }
  // Rolling sconv state cannot rewind to an arbitrary prefix: restart the
  // stream from position 0 whenever the prompt diverges before the frontier.
  history_.clear();
  frontier_active_ = false;
  history_images_ = std::move(images);
  return Forward(prompt, 0, error_msg);
}

namespace {
struct FrontierPlane {
  std::size_t plane;
  std::size_t layer;
};
}  // namespace

bool Session::MarkFrontier(std::string* error_msg) {
  (void)error_msg;
  frontier_active_ = false;
  frontier_len_ = 0;
  if (history_.empty() || host_logits_.empty()) {
    return true;
  }
  const auto& cfg = model_->weights_->config;
  const std::size_t h = cfg.hidden_size;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  const std::size_t n_layers = cfg.num_layers;
  const std::size_t n_loop = cfg.loop_core_end - cfg.loop_core_start;
  std::vector<FrontierPlane> planes;
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    const bool is_global = l < cfg.is_swa_layer.size() && cfg.is_swa_layer[l];
    if (is_global) continue;
    planes.push_back({l, l});
    if (l >= cfg.loop_core_start && l < cfg.loop_core_end) {
      const std::size_t li = l - cfg.loop_core_start;
      planes.push_back({n_layers + li, l});
      planes.push_back({n_layers + n_loop + li, l});
    }
  }
  if (frontier_allocs_.empty()) {
    auto alloc = [&](std::size_t bytes) -> void* {
      void* p = nullptr;
      if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
      frontier_allocs_.push_back(p);
      return p;
    };
    fr_plane_k_.assign(k_cache_.size(), nullptr);
    fr_plane_v_.assign(v_cache_.size(), nullptr);
    fr_sc_k_.assign(n_layers, nullptr);
    fr_sc_v_.assign(n_layers, nullptr);
    fr_sc_pa_.assign(n_layers, nullptr);
    fr_sc_pm_.assign(n_layers, nullptr);
    bool ok = true;
    for (const auto& pl : planes) {
      fr_plane_k_[pl.plane] =
          alloc(static_cast<std::size_t>(cfg.sliding_window) * kv_row_stride_k_);
      fr_plane_v_[pl.plane] =
          alloc(static_cast<std::size_t>(cfg.sliding_window) * kv_row_stride_v_);
      ok = ok && fr_plane_k_[pl.plane] != nullptr && fr_plane_v_[pl.plane] != nullptr;
    }
    for (std::uint32_t l = 0; l < n_layers; ++l) {
      const std::size_t rep =
          (l >= cfg.loop_core_start && l < cfg.loop_core_end) ? 3 : 1;
      fr_sc_k_[l] = alloc(rep * kv_dim * 3 * sizeof(float));
      fr_sc_v_[l] = alloc(rep * kv_dim * 3 * sizeof(float));
      fr_sc_pa_[l] = alloc(rep * h * 3 * sizeof(float));
      fr_sc_pm_[l] = alloc(rep * h * 3 * sizeof(float));
      ok = ok && fr_sc_k_[l] && fr_sc_v_[l] && fr_sc_pa_[l] && fr_sc_pm_[l];
    }
    if (!ok) {
      // Not enough device memory: run without the optimization.
      for (void* p : frontier_allocs_) (void)hipFree(p);
      frontier_allocs_.clear();
      fr_plane_k_.clear();
      return true;
    }
  }
  if (fr_plane_k_.empty()) return true;
  for (const auto& pl : planes) {
    (void)hipMemcpyAsync(fr_plane_k_[pl.plane], k_cache_[pl.plane],
                         static_cast<std::size_t>(cfg.sliding_window) * kv_row_stride_k_,
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(fr_plane_v_[pl.plane], v_cache_[pl.plane],
                         static_cast<std::size_t>(cfg.sliding_window) * kv_row_stride_v_,
                         hipMemcpyDeviceToDevice, stream_);
  }
  for (std::uint32_t l = 0; l < n_layers; ++l) {
    const std::size_t rep =
        (l >= cfg.loop_core_start && l < cfg.loop_core_end) ? 3 : 1;
    (void)hipMemcpyAsync(fr_sc_k_[l], sconv_k_[l], rep * kv_dim * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(fr_sc_v_[l], sconv_v_[l], rep * kv_dim * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(fr_sc_pa_[l], sconv_pa_[l], rep * h * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(fr_sc_pm_[l], sconv_pm_[l], rep * h * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
  }
  // Without room for the draft context, run without the frontier.
  if (dspark_ != nullptr && !dspark_->MarkFrontier(nullptr)) return true;
  fr_logits_ = host_logits_;
  frontier_len_ = static_cast<std::uint32_t>(history_.size());
  frontier_active_ = true;
  return true;
}

bool Session::RewindToFrontier(std::string* error_msg) {
  if (!frontier_active_ || fr_plane_k_.empty() || frontier_len_ > history_.size()) {
    if (error_msg != nullptr) *error_msg = "inkling: no prompt frontier to rewind to";
    return false;
  }
  const auto& cfg = model_->weights_->config;
  const std::size_t h = cfg.hidden_size;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  for (std::size_t i = 0; i < fr_plane_k_.size(); ++i) {
    if (fr_plane_k_[i] == nullptr) continue;
    (void)hipMemcpyAsync(k_cache_[i], fr_plane_k_[i],
                         static_cast<std::size_t>(cfg.sliding_window) * kv_row_stride_k_,
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(v_cache_[i], fr_plane_v_[i],
                         static_cast<std::size_t>(cfg.sliding_window) * kv_row_stride_v_,
                         hipMemcpyDeviceToDevice, stream_);
  }
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const std::size_t rep =
        (l >= cfg.loop_core_start && l < cfg.loop_core_end) ? 3 : 1;
    (void)hipMemcpyAsync(sconv_k_[l], fr_sc_k_[l], rep * kv_dim * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(sconv_v_[l], fr_sc_v_[l], rep * kv_dim * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(sconv_pa_[l], fr_sc_pa_[l], rep * h * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
    (void)hipMemcpyAsync(sconv_pm_[l], fr_sc_pm_[l], rep * h * 3 * sizeof(float),
                         hipMemcpyDeviceToDevice, stream_);
  }
  if (dspark_ != nullptr && !dspark_->RewindToFrontier(error_msg)) return false;
  history_.resize(frontier_len_);
  rewound_ = true;
  rewound_len_ = frontier_len_;
  host_logits_ = fr_logits_;
  if (!Check(hipMemcpyAsync(d_logits_, host_logits_.data(),
                            static_cast<std::size_t>(vocab_rows_) * sizeof(float),
                            hipMemcpyHostToDevice, stream_),
             error_msg, "restore frontier logits") ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync frontier rewind")) {
    return false;
  }
  return true;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  history_.push_back(token);
  return Forward(std::span<const std::int32_t>(&token, 1),
                 static_cast<std::uint32_t>(history_.size() - 1), error_msg);
}

bool Session::MaskPadding(float* logits, std::size_t rows,
                          std::string* error_msg) {
  const std::size_t usable = model_->weights_->config.vocab_unpadded;
  if (usable >= vocab_rows_)
    return true;
  const int lowest =
      std::bit_cast<int>(-std::numeric_limits<float>::infinity());
  for (std::size_t r = 0; r < rows; ++r) {
    if (!Check(hipMemsetD32Async(logits + r * vocab_rows_ + usable, lowest,
                                 vocab_rows_ - usable, stream_),
               error_msg, "mask vocabulary padding"))
      return false;
  }
  return true;
}

bool Session::JointLogits(std::string* error_msg) {
  const auto& cfg = model_->weights_->config;
  const auto& w = *model_->weights_;
  const std::size_t h = cfg.hidden_size;
  if (joint_all_logits_) {
    const std::uint32_t rows = segs_.back().row + segs_.back().n;
    float* logits = model_->joint_.logits;
    InklingGemm(w.output, d_hidden_, d_x16_, d_wdq_, wdq_elems_ * 2, d_preq_,
                preq_bytes_, logits, rows, vocab_rows_,
                static_cast<std::uint32_t>(h), stream_);
    core::compute::gemm::SoftCap(logits, cfg.final_logit_softcap,
                                 static_cast<std::size_t>(rows) * vocab_rows_,
                                 stream_);
    return MaskPadding(logits, rows, error_msg);
  }
  const auto count = static_cast<std::uint32_t>(segs_.size());
  for (std::uint32_t i = 0; i < count; ++i) {
    const std::size_t last = segs_[i].row + segs_[i].n - 1U;
    if (!Check(hipMemcpyAsync(d_normed_ + static_cast<std::size_t>(i) * h,
                              d_hidden_ + last * h, h * sizeof(float),
                              hipMemcpyDeviceToDevice, stream_),
               error_msg, "gather last rows")) {
      return false;
    }
  }
  // The narrow GEMM covers up to 8 rows.
  for (std::uint32_t at = 0; at < count; at += 8U) {
    InklingGemm(w.output, d_normed_ + static_cast<std::size_t>(at) * h, d_x16_,
                d_wdq_, wdq_elems_ * 2, d_preq_, preq_bytes_,
                d_all_logits_ + static_cast<std::size_t>(at) * vocab_rows_,
                std::min(8U, count - at), vocab_rows_,
                static_cast<std::uint32_t>(h), stream_);
  }
  core::compute::gemm::SoftCap(d_all_logits_, cfg.final_logit_softcap,
                               static_cast<std::size_t>(count) * vocab_rows_,
                               stream_);
  return MaskPadding(d_all_logits_, count, error_msg);
}

bool Session::FinishJoint(std::string* error_msg) {
  const std::size_t h = model_->weights_->config.hidden_size;
  const std::size_t bytes =
      static_cast<std::size_t>(vocab_rows_) * sizeof(float);
  if (joint_all_logits_)
    return true;  // SpeculativeRoundBatch settles every lane
  WaitStream(stream_);
  for (std::size_t i = 0; i < segs_.size(); ++i) {
    Session& s = *segs_[i].session;
    const float* row = d_all_logits_ + i * vocab_rows_;
    if (!Check(hipMemcpyAsync(s.d_logits_, row, bytes, hipMemcpyDeviceToDevice,
                              stream_),
               error_msg, "joint logits") ||
        !Check(hipMemcpyAsync(s.host_logits_.data(), row, bytes,
                              hipMemcpyDeviceToHost, stream_),
               error_msg, "joint host logits")) {
      return false;
    }
  }
  if (!Check(hipStreamSynchronize(stream_), error_msg, "sync joint forward"))
    return false;
  // Every session keeps its draft context current, so drafting resumes as soon
  // as it decodes alone again. One stream at a time: core kernels share
  // process-wide scratch.
  for (const Segment& seg : segs_) {
    Session& s = *seg.session;
    if (s.dspark_ == nullptr)
      continue;
    const std::size_t at = static_cast<std::size_t>(seg.row) * h;
    // Eagle3 lanes capture from the per-pass tap buffers (captured into the
    // lead session during the joint forward), offset to this lane's rows.
    const std::array<const float*, DsparkModel::kNumTargetLayers> th =
        s.eagle_taps_
            ? std::array<const float*,
                         DsparkModel::kNumTargetLayers>{d_eagle1_ + at,
                                                        d_eagle2_ + at,
                                                        d_eagle3_ + at,
                                                        d_hidden_ + at}
            : std::array<const float*, DsparkModel::kNumTargetLayers>{
                  d_dspark_h5_ + at, d_dspark_h23_ + at, d_dspark_h41_ + at,
                  d_hidden_ + at};
    if (!s.dspark_->CaptureContext(th, seg.pos, seg.n, error_msg) ||
        !Check(hipStreamSynchronize(s.stream_), error_msg,
               "sync joint draft context")) {
      return false;
    }
  }
  return true;
}

bool Session::AdvanceJoint(std::span<Session* const> lanes,
                           std::span<const std::int32_t> tokens, Session* chunk,
                           std::span<const std::int32_t> chunk_tokens,
                           std::string* error_msg) {
  Session& lead = chunk != nullptr ? *chunk : *lanes.front();
  // Frontier copies and conv rollbacks may still be queued on a lane's stream.
  for (Session* lane : lanes) {
    if (!Check(hipStreamSynchronize(lane->stream_), error_msg, "sync lane"))
      return false;
  }
  std::vector<std::int32_t> rows(tokens.begin(), tokens.end());
  lead.segs_.clear();
  for (std::uint32_t i = 0; i < lanes.size(); ++i)
    lead.segs_.push_back({lanes[i], i, 1U, lanes[i]->Length()});
  if (chunk != nullptr) {
    if (chunk->history_.empty())
      chunk->ResetStreamState();
    lead.segs_.push_back({chunk, static_cast<std::uint32_t>(lanes.size()),
                          static_cast<std::uint32_t>(chunk_tokens.size()),
                          chunk->Length()});
    rows.insert(rows.end(), chunk_tokens.begin(), chunk_tokens.end());
  }
  lead.joint_ = true;
  const bool ok = lead.ForwardChunk(rows, 0, error_msg);
  lead.joint_ = false;
  if (!ok)
    return false;
  for (std::size_t i = 0; i < lanes.size(); ++i)
    lanes[i]->history_.push_back(tokens[i]);
  if (chunk != nullptr)
    chunk->history_.insert(chunk->history_.end(), chunk_tokens.begin(),
                           chunk_tokens.end());
  return true;
}

core::engine::BatchExecStatus Session::AdvanceBatchWithChunk(
    std::span<Session* const> lanes, std::span<const std::int32_t> tokens,
    Session* chunk, std::span<const std::int32_t> prefix,
    std::string* error_msg) {
  const auto refuse = [&](const char* why) {
    if (error_msg != nullptr) *error_msg = std::string("inkling batch refused: ") + why;
    return core::engine::BatchExecStatus::kRefused;
  };
  if (lanes.size() != tokens.size()) return refuse("lane/token count mismatch");
  if (lanes.empty() && chunk == nullptr) return refuse("nothing to run");
  if (lanes.size() >= kMaxSegments)
    return refuse("too many lanes");
  if (InklingDebugEnabled() || ParityEnabled() || ProfileEnabled()) {
    return refuse("debug/parity/profile mode runs one session at a time");
  }
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    Session* lane = lanes[i];
    if (lane == nullptr || lane == chunk) return refuse("invalid lane");
    for (std::size_t j = 0; j < i; ++j) {
      if (lanes[j] == lane) return refuse("duplicate lane");
    }
    if (lane->history_.empty()) return refuse("lane has no prefix");
    if (lane->history_.size() + 1 > lane->model_->MaxContext()) {
      return refuse("lane context full");
    }
  }
  if (chunk != nullptr) {
    if (prefix.empty()) return refuse("empty chunk prefix");
    if (prefix.size() > chunk->model_->MaxContext()) return refuse("chunk exceeds context");
    // A chunk that extends its session's history joins the lanes' pass. Images
    // and rewinds go through Sync.
    const std::size_t held = chunk->history_.size();
    if (!lanes.empty() && chunk->image_injections_.empty() &&
        chunk->history_images_.empty() && prefix.size() > held &&
        prefix.size() - held + lanes.size() <= kChunk &&
        std::equal(chunk->history_.begin(), chunk->history_.end(),
                   prefix.begin())) {
      chunk->frontier_active_ = false;
      chunk->rewound_ = false;
      return AdvanceJoint(lanes, tokens, chunk, prefix.subspan(held),
                          error_msg)
                 ? core::engine::BatchExecStatus::kExecuted
                 : core::engine::BatchExecStatus::kError;
    }
  }
  // Up to 8 rows take the narrow kernels.
  for (std::size_t at = 0; at < lanes.size(); at += 8) {
    const std::size_t count = std::min<std::size_t>(8, lanes.size() - at);
    const bool ok = count == 1 ? lanes[at]->Evaluate(tokens[at], error_msg)
                               : AdvanceJoint(lanes.subspan(at, count),
                                              tokens.subspan(at, count),
                                              nullptr, {}, error_msg);
    if (!ok)
      return core::engine::BatchExecStatus::kError;
  }
  return (chunk == nullptr || chunk->Sync(prefix, error_msg))
             ? core::engine::BatchExecStatus::kExecuted
             : core::engine::BatchExecStatus::kError;
}

std::span<const float> Session::Logits() const noexcept {
  return std::span<const float>(host_logits_.data(), host_logits_.size());
}

std::uint32_t Session::Length() const noexcept {
  return static_cast<std::uint32_t>(history_.size());
}

std::int32_t Session::SampleGreedy() {
  namespace gemm = core::compute::gemm;
  auto* scratch =
      static_cast<gemm::ArgmaxCandidate*>(d_argmax_scratch_);
  gemm::Argmax(d_logits_, scratch, d_argmax_, 1, vocab_rows_, stream_);
  std::int32_t host_out = 0;
  (void)hipMemcpyAsync(&host_out, d_argmax_, sizeof(host_out),
                       hipMemcpyDeviceToHost, stream_);
  (void)hipStreamSynchronize(stream_);
  return host_out;
}

bool Session::CopyRingRows(std::uint32_t first, std::uint32_t last,
                           bool restore, hipStream_t stream,
                           std::string* error_msg) {
  const auto& cfg = model_->weights_->config;
  const std::uint32_t window = cfg.sliding_window;
  const std::size_t loops = cfg.loop_core_end - cfg.loop_core_start;
  for (std::size_t plane = 0; plane < k_cache_.size(); ++plane) {
    const std::size_t layer =
        plane < cfg.num_layers
            ? plane
            : cfg.loop_core_start + (plane - cfg.num_layers) % loops;
    if (layer < cfg.is_swa_layer.size() && cfg.is_swa_layer[layer])
      continue;  // global layers keep every row
    std::uint8_t* kept =
        d_ring_rows_ +
        plane * DsparkModel::kBlockSize *
            (static_cast<std::size_t>(kv_row_stride_k_) + kv_row_stride_v_);
    const auto copy = [&](void* cache, std::size_t stride) {
      for (std::uint32_t row = first; row < last;) {
        const std::uint32_t at = (ring_base_ + row) % window;
        const std::uint32_t count = std::min(last - row, window - at);
        auto* live = static_cast<std::uint8_t*>(cache) + at * stride;
        std::uint8_t* held = kept + row * stride;
        if (!Check(
                hipMemcpyAsync(restore ? live : held, restore ? held : live,
                               count * stride, hipMemcpyDeviceToDevice, stream),
                error_msg, "verify ring rows"))
          return false;
        row += count;
      }
      kept += DsparkModel::kBlockSize * stride;
      return true;
    };
    if (!copy(k_cache_[plane], kv_row_stride_k_) ||
        !copy(v_cache_[plane], kv_row_stride_v_))
      return false;
  }
  return true;
}

bool Session::KeepRingRows(std::uint32_t pos, std::uint32_t n,
                           hipStream_t stream, std::string* error_msg) {
  ring_base_ = pos;
  // Before the ring is full, the rows ahead hold nothing.
  ring_rows_ = pos + n > model_->weights_->config.sliding_window ? n : 0U;
  // The first row of a round is always committed.
  return ring_rows_ == 0U ||
         CopyRingRows(1U, ring_rows_, false, stream, error_msg);
}

bool Session::RestoreSconvPrefix(std::uint32_t prefix_idx,
                                 std::string* error_msg) {
  if (prefix_idx + 1U < ring_rows_ &&
      !CopyRingRows(prefix_idx + 1U, ring_rows_, true, stream_, error_msg))
    return false;
  const auto& cfg = model_->weights_->config;
  const std::size_t h = cfg.hidden_size;
  const std::size_t kv_dim =
      static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const bool is_loop =
        (l >= cfg.loop_core_start && l < cfg.loop_core_end);
    const std::size_t rep = is_loop ? 3 : 1;
    // Snapshots are stored per (pass p, token t) at flat index p + t * rep
    // (one dim*3 block each); the live state keeps one dim*3 block per pass
    // slot. A partial accept must restore EVERY pass slot: restoring only
    // slot 0 leaves passes 1/2 running on rejected-token state, permanently
    // corrupting the stream (every later round then rejects).
    for (std::size_t p = 0; p < rep; ++p) {
      const std::size_t bk_base =
          p + static_cast<std::size_t>(prefix_idx) * rep;
      const float* bk_k =
          static_cast<const float*>(sconv_bk_k_[l]) + bk_base * kv_dim * 3;
      const float* bk_v =
          static_cast<const float*>(sconv_bk_v_[l]) + bk_base * kv_dim * 3;
      const float* bk_pa =
          static_cast<const float*>(sconv_bk_pa_[l]) + bk_base * h * 3;
      const float* bk_pm =
          static_cast<const float*>(sconv_bk_pm_[l]) + bk_base * h * 3;
      float* dst_k = static_cast<float*>(sconv_k_[l]) + p * kv_dim * 3;
      float* dst_v = static_cast<float*>(sconv_v_[l]) + p * kv_dim * 3;
      float* dst_pa = static_cast<float*>(sconv_pa_[l]) + p * h * 3;
      float* dst_pm = static_cast<float*>(sconv_pm_[l]) + p * h * 3;
      if (!Check(hipMemcpyAsync(dst_k, bk_k, kv_dim * 3 * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 error_msg, "restore sconv k") ||
          !Check(hipMemcpyAsync(dst_v, bk_v, kv_dim * 3 * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 error_msg, "restore sconv v") ||
          !Check(hipMemcpyAsync(dst_pa, bk_pa, h * 3 * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 error_msg, "restore sconv pa") ||
          !Check(hipMemcpyAsync(dst_pm, bk_pm, h * 3 * sizeof(float),
                                hipMemcpyDeviceToDevice, stream_),
                 error_msg, "restore sconv pm")) {
        return false;
      }
    }
  }
  return true;
}

bool Session::ForwardWithAllLogits(std::span<const std::int32_t> tokens,
                                   std::uint32_t start_pos,
                                   std::vector<std::int32_t>* out_argmax,
                                   std::string* error_msg) {
  if (!KeepRingRows(start_pos, static_cast<std::uint32_t>(tokens.size()),
                    stream_, error_msg))
    return false;
  save_sconv_prefixes_ = true;
  const bool ok = ForwardChunk(tokens, start_pos, error_msg, /*all_logits=*/true);
  save_sconv_prefixes_ = false;
  if (!ok) return false;
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  namespace gemm = core::compute::gemm;
  auto* scratch =
      static_cast<gemm::ArgmaxCandidate*>(d_argmax_scratch_);
  gemm::Argmax(d_all_logits_, scratch, d_all_argmax_, n, vocab_rows_, stream_);
  out_argmax->resize(n);
  WaitStream(stream_);
  if (!Check(hipMemcpyAsync(out_argmax->data(), d_all_argmax_,
                            static_cast<std::size_t>(n) * sizeof(std::int32_t),
                            hipMemcpyDeviceToHost, stream_),
             error_msg, "copy all argmax") ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync all argmax")) {
    return false;
  }
  return true;
}

namespace {
struct DraftPolicy {
  bool adaptive{true};
  double plain_ms{29.4};   // plain decode step incl. DSpark context capture
  double base_ms{41.6};    // fixed cost of a speculative round (draft + verify)
  double per_tok_ms{5.0};  // incremental cost per drafted token
  double decay{0.92};
  std::uint32_t probe_every{64};
};
const DraftPolicy& GetDraftPolicy() {
  static const DraftPolicy policy = [] {
    DraftPolicy d;
    auto num = [](const char* name, double def) {
      const char* e = std::getenv(name);
      return e != nullptr ? std::atof(e) : def;
    };
    d.adaptive = num("MBUFO_DSPARK_ADAPT", 1.0) != 0.0;
    d.plain_ms = num("MBUFO_DSPARK_PLAIN_MS", d.plain_ms);
    d.base_ms = num("MBUFO_DSPARK_BASE_MS", d.base_ms);
    d.per_tok_ms = num("MBUFO_DSPARK_TOK_MS", d.per_tok_ms);
    d.decay = num("MBUFO_DSPARK_DECAY", d.decay);
    d.probe_every =
        static_cast<std::uint32_t>(num("MBUFO_DSPARK_PROBE", d.probe_every));
    return d;
  }();
  return policy;
}
}  // namespace

// Picks how many tokens to draft this round. A round drafting n tokens costs
// about base + n * per_tok and yields 1 + p + ... + p^n tokens on average
// (p = per-position acceptance), a plain step yields 1 token for plain_ms.
// With low acceptance (prose) the plain step wins, so drafting is skipped,
// with a periodic 2-token probe to notice when acceptance recovers.
std::uint32_t Session::ChooseDraftLen(std::uint32_t max_n) {
  const auto& pol = GetDraftPolicy();
  if (!pol.adaptive || max_n == 0) return max_n;
  const double p = dspark_acc_sum_ / (dspark_acc_sum_ + dspark_rej_sum_);
  std::uint32_t best_n = 0;
  double best = 1.0 / pol.plain_ms;
  double expect = 1.0;
  double pk = 1.0;
  for (std::uint32_t n = 1; n <= max_n; ++n) {
    pk *= p;
    expect += pk;
    const double rate = expect / (pol.base_ms + pol.per_tok_ms * n);
    if (rate > best) {
      best = rate;
      best_n = n;
    }
  }
  if (best_n == 0) {
    if (++dspark_plain_streak_ >= pol.probe_every) {
      dspark_plain_streak_ = 0;
      best_n = std::min<std::uint32_t>(2U, max_n);
    }
  } else {
    dspark_plain_streak_ = 0;
  }
  return best_n;
}

void Session::UpdateDraftStats(std::uint32_t n_draft, std::uint32_t accepted) {
  if (n_draft == 0) return;
  const double d = GetDraftPolicy().decay;
  dspark_acc_sum_ = d * dspark_acc_sum_ + accepted;
  dspark_rej_sum_ = d * dspark_rej_sum_ + (accepted < n_draft ? 1.0 : 0.0);
}

bool Session::SpeculativeRound(std::uint32_t n_draft,
                               std::vector<std::int32_t>* out_tokens,
                               std::string* error_msg,
                               std::span<const std::int32_t> boundary) {
  if (!dspark_) {
    if (error_msg != nullptr) {
      *error_msg = "inkling SpeculativeRound called without DSpark model";
    }
    return false;
  }
  const std::uint32_t anchor_pos = static_cast<std::uint32_t>(history_.size());
  if (anchor_pos >= model_->MaxContext()) {
    if (error_msg != nullptr) *error_msg = "inkling SpeculativeRound: context full";
    return false;
  }
  const std::uint32_t max_avail =
      model_->MaxContext() - anchor_pos - 1;
  n_draft = std::min({n_draft, DsparkModel::kMaxDraft, max_avail});
  static const bool sweep = [] {
    const char* e = std::getenv("MBUFO_DSPARK_STATS");
    return e != nullptr && e[0] == '3';
  }();
  static std::uint64_t sweep_round = 0;
  const auto sweep_t0 = std::chrono::steady_clock::now();
  if (sweep) {
    n_draft = std::min(n_draft, 1U + static_cast<std::uint32_t>(sweep_round++ % 7U));
  } else {
    n_draft = ChooseDraftLen(n_draft);
  }
  last_draft_n_ = n_draft;

  const std::int32_t t0 = SampleGreedy();
  last_round_logprobs_.clear();
  // The verify pass replaces the host logits t0 was drawn from.
  if (greedy_logprobs_) {
    if (auto v = sampling::CollectLogprobs(host_logits_, t0, greedy_logprobs_))
      last_round_logprobs_.push_back(std::move(*v));
  }

  if (n_draft == 0 || model_->IsStopToken(t0)) {
    if (!Evaluate(t0, error_msg)) return false;
    out_tokens->assign(1, t0);
    return true;
  }

  std::vector<std::int32_t> drafts;
  const auto& w = *model_->weights_;
  if (!dspark_->DraftBlock(t0, anchor_pos, n_draft, w.token_embd, w.output,
                           &drafts, error_msg, &w.token_embd_norm)) {
    return false;
  }

  std::vector<std::int32_t> verify_tokens;
  verify_tokens.reserve(1 + n_draft);
  verify_tokens.push_back(t0);
  verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());

  std::vector<std::int32_t> target_next;
  if (!ForwardWithAllLogits(verify_tokens, anchor_pos, &target_next,
                            error_msg)) {
    return false;
  }
  if (greedy_logprobs_.has_value()) {
    host_all_logits_.resize(verify_tokens.size() * vocab_rows_);
    if (!Check(hipMemcpyAsync(host_all_logits_.data(), d_all_logits_,
                              verify_tokens.size() *
                                  static_cast<std::size_t>(vocab_rows_) *
                                  sizeof(float),
                              hipMemcpyDeviceToHost, stream_),
               error_msg, "copy all logits") ||
        !Check(hipStreamSynchronize(stream_), error_msg, "sync all logits")) {
      return false;
    }
  }

  std::uint32_t accepted = 0;
  while (accepted < n_draft && target_next[accepted] == drafts[accepted]) {
    ++accepted;
  }
  if (sweep) {
    // ms measured up to the verify sync (restore step excluded).
    std::fprintf(stderr, "[dspark-sweep] n=%u acc=%u ms=%.2f\n", n_draft, accepted,
                 std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - sweep_t0).count());
  }
  UpdateDraftStats(n_draft, accepted);
  if (!boundary.empty()) {
    const auto is_boundary = [&](std::int32_t t) {
      return std::find(boundary.begin(), boundary.end(), t) != boundary.end();
    };
    if (is_boundary(t0)) {
      accepted = 0;
    } else {
      for (std::uint32_t i = 0; i < accepted; ++i) {
        if (is_boundary(drafts[i])) {
          accepted = i + 1;
          break;
        }
      }
    }
  }

  if (const char* env2 = std::getenv("MBUFO_DSPARK_STATS"); env2 && env2[0] == '2') {
    std::fprintf(stderr, "[dspark-round] pos=%u t0=%d acc=%u drafts=", anchor_pos, t0, accepted);
    for (auto d : drafts) std::fprintf(stderr, "%d,", d);
    std::fprintf(stderr, " tgt=");
    for (std::uint32_t i = 0; i < n_draft; ++i) std::fprintf(stderr, "%d,", target_next[i]);
    std::fprintf(stderr, "\n");
  }
  if (const char* env = std::getenv("MBUFO_DSPARK_STATS"); env && env[0] == '1') {
    static uint64_t dbg_rounds = 0, dbg_drafted = 0, dbg_accepted = 0;
    ++dbg_rounds;
    dbg_drafted += n_draft;
    dbg_accepted += accepted;
    if (dbg_rounds % 25 == 0 || model_->IsStopToken(t0)) {
      std::fprintf(stderr,
          "[dspark-stats] r=%llu acc=%llu/%llu (%.1f%%, %.2f tok/step)\n",
          (unsigned long long)dbg_rounds, (unsigned long long)dbg_accepted,
          (unsigned long long)dbg_drafted,
          100.0 * dbg_accepted / (dbg_drafted ? dbg_drafted : 1),
          1.0 + static_cast<double>(dbg_accepted) / dbg_rounds);
    }
  }
  out_tokens->clear();
  out_tokens->reserve(1 + accepted);
  out_tokens->push_back(t0);
  for (std::uint32_t i = 0; i < accepted; ++i) {
    out_tokens->push_back(drafts[i]);
  }
  history_.insert(history_.end(), out_tokens->begin(), out_tokens->end());
  const auto want_lp = greedy_logprobs_.has_value();
  if (want_lp) {
    for (std::uint32_t i = 0; i < accepted; ++i) {
      const std::span<const float> row(
          host_all_logits_.data() + static_cast<std::size_t>(i) * vocab_rows_,
          vocab_rows_);
      if (auto v = sampling::CollectLogprobs(row, drafts[i], greedy_logprobs_))
        last_round_logprobs_.push_back(std::move(*v));
    }
    if (accepted < n_draft) {
      const std::span<const float> row(
          host_all_logits_.data() +
              static_cast<std::size_t>(accepted) * vocab_rows_,
          vocab_rows_);
      const auto corr = static_cast<std::int32_t>(
          std::max_element(row.begin(), row.end()) - row.begin());
      if (auto v = sampling::CollectLogprobs(row, corr, greedy_logprobs_))
        last_round_logprobs_.push_back(std::move(*v));
    }
  }

  if (accepted == n_draft) {
    return true;
  }
  if (!RestoreSconvPrefix(accepted, error_msg)) return false;
  const float* src_logits =
      d_all_logits_ + static_cast<std::size_t>(accepted) * vocab_rows_;
  if (!Check(hipMemcpyAsync(d_logits_, src_logits,
                            static_cast<std::size_t>(vocab_rows_) * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             error_msg, "restore d_logits") ||
      !Check(hipMemcpyAsync(host_logits_.data(), d_logits_,
                            static_cast<std::size_t>(vocab_rows_) * sizeof(float),
                            hipMemcpyDeviceToHost, stream_),
             error_msg, "restore host_logits") ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync restore prefix")) {
    return false;
  }
  return true;
}

bool Model::EnsureJointScratch(std::uint32_t vocab_rows,
                               std::string* error_msg) {
  if (joint_.logits != nullptr)
    return true;
  constexpr std::size_t kRows = DsparkBatch::kMaxRows;
  const auto alloc = [&](auto*& ptr, std::size_t bytes) {
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, bytes), error_msg, "joint round scratch"))
      return false;
    device_allocations_.push_back(dev);
    ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(dev);
    return true;
  };
  std::string batch_error;
  joint_.drafter = DsparkBatch::Create(
      *dspark_, vocab_rows,
      std::min(vocab_rows, weights_->config.vocab_unpadded), &batch_error);
  return alloc(joint_.argmax, kRows * sizeof(std::int32_t)) &&
         alloc(joint_.argmax_scratch,
               kRows * core::compute::gemm::kArgmaxParts *
                   sizeof(core::compute::gemm::ArgmaxCandidate)) &&
         alloc(joint_.logits, kRows * vocab_rows * sizeof(float));
}

namespace {
// Measured costs of a joint round in milliseconds. Passes beyond 8 rows take
// the wide kernels: a step up, then almost flat.
double JointPassMs(std::size_t rows) {
  const auto r = static_cast<double>(rows);
  return rows <= 8 ? 24.0 + 5.8 * r : 76.0 + 1.4 * r;
}
double JointDraftMs(std::size_t lanes) {
  return lanes == 0 ? 0.0 : 5.0 + 1.75 * static_cast<double>(lanes);
}
// Acceptance measured against the selector's confidence.
double ExpectedAccept(float confidence) {
  const double c = confidence;
  if (c >= 0.99)
    return 0.92;
  if (c >= 0.9)
    return 0.79;
  return c < 0.2 ? 0.1 : 0.2 + 0.4 * c;
}
}  // namespace

void Session::PlanJointDrafts(
    std::span<const DraftChain> chains, std::span<const std::uint32_t> limits,
    std::size_t drafted, std::span<std::uint32_t> drafts,
    const speculative::PassCostCalibrator* costs) {
  const std::size_t n = chains.size();
  std::ranges::fill(drafts, 0U);
  const auto verify_ms = [&](std::size_t rows) {
    const double prior = JointPassMs(rows);
    return costs != nullptr ? costs->EstimateVerifyMs(rows, prior) : prior;
  };
  const auto draft_ms = [&](std::size_t lanes) {
    const double prior = JointDraftMs(lanes);
    return costs != nullptr ? costs->EstimateDraftMs(lanes, prior) : prior;
  };
  const auto keep = speculative::PlanDraftsWithDraftCost(
      chains, limits, drafted, DsparkBatch::kMaxRows, verify_ms, draft_ms);
  for (std::size_t i = 0; i < n; ++i)
    drafts[i] = static_cast<std::uint32_t>(keep[i]);
}

core::engine::BatchExecStatus Session::SpeculativeRoundBatch(
    std::span<JointRound> rounds, std::string* error_msg) {
  const auto refuse = [&](const char* why) {
    if (error_msg != nullptr)
      *error_msg = std::string("inkling joint round refused: ") + why;
    return core::engine::BatchExecStatus::kRefused;
  };
  const std::size_t n = rounds.size();
  if (n == 0 || n > kMaxJointRounds)
    return refuse("lane count");
  if (InklingDebugEnabled() || ParityEnabled() || ProfileEnabled())
    return refuse("debug/parity/profile mode runs one session at a time");
  for (std::size_t i = 0; i < n; ++i) {
    const Session* s = rounds[i].session;
    if (s == nullptr || s->dspark_ == nullptr || s->history_.empty())
      return refuse("lane has no prefix or drafter");
    if (s->history_.size() >= s->model_->MaxContext())
      return refuse("lane context full");
    for (std::size_t j = 0; j < i; ++j) {
      if (rounds[j].session == s)
        return refuse("duplicate lane");
    }
  }
  Session& lead = *rounds.front().session;
  Model& model = *lead.model_;
  const std::size_t vocab = lead.vocab_rows_;
  if (!model.EnsureJointScratch(lead.vocab_rows_, error_msg))
    return refuse("scratch allocation");
  if (n == 1 && model.joint_.drafter == nullptr)
    return refuse("lone lane without draft confidence");
  // Frontier copies and conv rollbacks may still be queued on a lane's stream.
  for (const JointRound& r : rounds) {
    if (!Check(hipStreamSynchronize(r.session->stream_), error_msg,
               "sync lane"))
      return core::engine::BatchExecStatus::kError;
  }

  std::array<std::uint32_t, kMaxJointRounds> limits{};
  for (std::size_t i = 0; i < n; ++i) {
    JointRound& r = rounds[i];
    Session& s = *r.session;
    s.last_round_logprobs_.clear();
    r.out.clear();
    if (r.max_draft != 0) {
      const auto logits = s.Logits();
      const auto want = r.sampler != nullptr ? r.sampler->config().logprobs
                                             : s.greedy_logprobs_;
      r.token = r.sampler != nullptr
                    ? static_cast<std::int32_t>(r.sampler->Sample(logits))
                    : static_cast<std::int32_t>(
                          std::max_element(logits.begin(), logits.end()) -
                          logits.begin());
      if (want) {
        if (auto v = sampling::CollectLogprobs(logits, r.token, want))
          s.last_round_logprobs_.push_back(std::move(*v));
      }
      if (r.sampler != nullptr)
        r.sampler->Accept(static_cast<sampling::TokenId>(r.token));
      if (!model.IsStopToken(r.token) &&
          std::ranges::find(r.boundary, r.token) == r.boundary.end()) {
        limits[i] = std::min({r.max_draft, DsparkModel::kMaxDraft,
                              model.MaxContext() - s.Length() - 1U});
      }
    }
  }
  // Lanes whose recent proposals would have paid for themselves draft; the
  // others look again from time to time.
  const bool has_selector =
      model.dspark_ != nullptr &&
      model.dspark_->kind() == DsparkModel::Kind::kDflash2;
  std::array<std::uint32_t, kMaxJointRounds> lengths{};
  std::array<DraftChain, kMaxJointRounds> chains{};
  std::array<DraftChain, kMaxJointRounds> predicted{};
  for (std::size_t i = 0; i < n; ++i)
    rounds[i].session->joint_accept_.FillReach(chains[i]);
  PlanJointDrafts(std::span(chains).first(n), std::span(limits).first(n), 0,
                  std::span(lengths).first(n), &model.joint_.costs);
  std::array<bool, kMaxJointRounds> probed{};
  for (std::size_t i = 0; i < n; ++i) {
    Session& s = *rounds[i].session;
    auto& streak = s.dspark_plain_streak_;
    if (lengths[i] == 0 && limits[i] != 0 && ++streak >= s.joint_probe_every_) {
      lengths[i] = limits[i];
      probed[i] = true;
    }
    if (lengths[i] != 0)
      streak = 0;
  }

  std::array<DsparkBatch::Draft, kMaxJointRounds> drafts{};
  std::array<std::size_t, kMaxJointRounds> draft_of{};
  std::size_t drafting = 0;
  for (std::size_t i = 0; i < n; ++i) {
    if (lengths[i] == 0)
      continue;
    draft_of[i] = drafting;
    drafts[drafting].session = rounds[i].session->dspark_.get();
    drafts[drafting].anchor_token = rounds[i].token;
    drafts[drafting].anchor_pos = rounds[i].session->Length();
    ++drafting;
  }
  const ModelWeights& w = *model.weights_;
  if (drafting != 0 && model.joint_.drafter != nullptr) {
    const auto draft_t0 = std::chrono::steady_clock::now();
    if (!model.joint_.drafter->DraftBlocks(
            std::span(drafts).first(drafting), w.token_embd, w.output,
            w.token_embd_norm, lead.stream_, error_msg))
      return core::engine::BatchExecStatus::kError;
    const double draft_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - draft_t0)
            .count();
    model.joint_.costs.ObserveDraftMs(drafting, draft_ms, JointDraftMs(drafting));
  } else {
    for (std::size_t i = 0; i < n; ++i) {
      if (lengths[i] == 0)
        continue;
      auto& draft = drafts[draft_of[i]];
      std::vector<std::int32_t> tokens;
      if (!draft.session->DraftBlock(draft.anchor_token, draft.anchor_pos,
                                     lengths[i], w.token_embd, w.output,
                                     &tokens, error_msg, &w.token_embd_norm))
        return core::engine::BatchExecStatus::kError;
      std::copy_n(tokens.begin(), lengths[i], draft.tokens.begin());
    }
  }
  if (drafting != 0 && model.joint_.drafter != nullptr) {
    // Only proposals worth a row are verified. Drafters with a confidence
    // selector calibrate predicted reach against actual outcomes; drafters
    // without a selector (e.g. Eagle3) rely on measured per-step survival.
    for (std::size_t i = 0; i < n; ++i) {
      if (lengths[i] == 0) {
        limits[i] = 0;
        continue;
      }
      if (has_selector) {
        double chain = 1.0;
        for (std::size_t k = 0; k < predicted[i].size(); ++k) {
          chain *= ExpectedAccept(drafts[draft_of[i]].confidence[k]);
          predicted[i][k] = static_cast<float>(chain);
        }
        if (probed[i]) {
          // Do not squash a freshly probed lane by a stale low calibration
          // ratio before it has a chance to observe fresh acceptance.
          chains[i] = predicted[i];
        } else {
          rounds[i].session->joint_accept_.CalibrateReach(predicted[i],
                                                          chains[i]);
        }
      } else {
        rounds[i].session->joint_accept_.FillReach(chains[i]);
      }
    }
    PlanJointDrafts(std::span(chains).first(n), std::span(limits).first(n),
                    drafting, std::span(lengths).first(n), &model.joint_.costs);
    for (std::size_t i = 0; i < n; ++i) {
      if (limits[i] == 0)
        continue;
      // DraftBlocks was already paid for probed lanes; verify at least 1 high-
      // enough candidate so ObservePredicted breaks any stale low-ratio lock.
      if (has_selector && probed[i] && lengths[i] == 0 &&
          predicted[i][0] >= 0.35F) {
        lengths[i] = 1U;
      }
      auto& every = rounds[i].session->joint_probe_every_;
      every = lengths[i] != 0 ? kMinProbe : std::min(every * 2U, kMaxProbe);
    }
  }
  for (std::size_t i = 0; i < n; ++i)
    rounds[i].session->last_draft_n_ = lengths[i];
  const bool verifying =
      std::ranges::any_of(lengths, [](std::uint32_t k) { return k != 0; });

  std::vector<std::int32_t> tokens;
  lead.segs_.clear();
  for (std::size_t i = 0; i < n; ++i) {
    lead.segs_.push_back({rounds[i].session,
                          static_cast<std::uint32_t>(tokens.size()),
                          1U + lengths[i], rounds[i].session->Length()});
    tokens.push_back(rounds[i].token);
    if (lengths[i] != 0) {
      const auto& t = drafts[draft_of[i]].tokens;
      tokens.insert(tokens.end(), t.begin(), t.begin() + lengths[i]);
    }
  }
  const auto rows = static_cast<std::uint32_t>(tokens.size());
  const auto verify_t0 = std::chrono::steady_clock::now();
  for (const Segment& seg : lead.segs_) {
    if (seg.n > 1U &&
        !seg.session->KeepRingRows(seg.pos, seg.n, lead.stream_, error_msg))
      return core::engine::BatchExecStatus::kError;
  }
  lead.joint_ = true;
  lead.joint_all_logits_ = true;
  lead.save_sconv_prefixes_ = verifying;
  const bool ok = lead.ForwardChunk(tokens, 0, error_msg);
  lead.joint_ = false;
  lead.joint_all_logits_ = false;
  lead.save_sconv_prefixes_ = false;
  if (!ok)
    return core::engine::BatchExecStatus::kError;

  const auto& joint = model.joint_;
  const hipStream_t stream = lead.stream_;
  std::array<std::int32_t, DsparkBatch::kMaxRows> argmax{};
  if (verifying) {
    core::compute::gemm::Argmax(
        joint.logits,
        static_cast<core::compute::gemm::ArgmaxCandidate*>(
            joint.argmax_scratch),
        joint.argmax, rows, lead.vocab_rows_, stream);
  }
  WaitStream(stream);
  const double verify_ms =
      std::chrono::duration<double, std::milli>(
          std::chrono::steady_clock::now() - verify_t0)
          .count();
  model.joint_.costs.ObserveVerifyMs(rows, verify_ms, JointPassMs(rows));
  if (verifying && !Check(hipMemcpyAsync(argmax.data(), joint.argmax,
                                         rows * sizeof(std::int32_t),
                                         hipMemcpyDeviceToHost, stream),
                          error_msg, "copy joint argmax"))
    return core::engine::BatchExecStatus::kError;
  for (std::size_t i = 0; i < n; ++i) {
    // Sampled lanes and logprobs read the full rows on the host.
    Session& s = *rounds[i].session;
    if (lengths[i] == 0 ||
        (rounds[i].sampler == nullptr && !s.greedy_logprobs_.has_value()))
      continue;
    s.host_all_logits_.resize((1U + lengths[i]) * vocab);
    if (!Check(hipMemcpyAsync(s.host_all_logits_.data(),
                              joint.logits + lead.segs_[i].row * vocab,
                              s.host_all_logits_.size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream),
               error_msg, "copy joint rows"))
      return core::engine::BatchExecStatus::kError;
  }
  if (!Check(hipStreamSynchronize(stream), error_msg, "sync joint verify"))
    return core::engine::BatchExecStatus::kError;

  for (std::size_t i = 0; i < n; ++i) {
    JointRound& r = rounds[i];
    Session& s = *r.session;
    const Segment& seg = lead.segs_[i];
    std::uint32_t accepted = 0;
    if (lengths[i] != 0) {
      const std::span<const std::int32_t> proposed(
          drafts[draft_of[i]].tokens.data(), lengths[i]);
      if (r.sampler != nullptr) {
        accepted = s.VerifySampled(s.host_all_logits_.data(), r.token, proposed,
                                   *r.sampler, r.boundary);
        if (has_selector && model.joint_.drafter != nullptr) {
          s.joint_accept_.ObservePredicted(
              std::span<const float>(predicted[i]).first(lengths[i]), accepted);
        } else {
          s.joint_accept_.Observe(lengths[i], accepted);
        }
      } else {
        while (accepted < lengths[i] &&
               argmax[seg.row + accepted] == proposed[accepted])
          ++accepted;
        s.UpdateDraftStats(lengths[i], accepted);
        bool hit_boundary = false;
        for (std::uint32_t k = 0; k < accepted; ++k) {
          if (std::ranges::find(r.boundary, proposed[k]) != r.boundary.end()) {
            accepted = k + 1U;
            hit_boundary = true;
            break;
          }
        }
        const std::size_t obs_draft = hit_boundary ? accepted : lengths[i];
        if (has_selector && model.joint_.drafter != nullptr && obs_draft > 0) {
          s.joint_accept_.ObservePredicted(
              std::span<const float>(predicted[i]).first(obs_draft), accepted);
        } else {
          s.joint_accept_.Observe(obs_draft, accepted);
        }
        if (s.greedy_logprobs_) {
          for (std::uint32_t k = 0; k < accepted; ++k) {
            if (auto v = sampling::CollectLogprobs(
                    std::span<const float>(
                        s.host_all_logits_.data() + k * vocab, vocab),
                    proposed[k], s.greedy_logprobs_))
              s.last_round_logprobs_.push_back(std::move(*v));
          }
        }
      }
      r.out.assign(proposed.begin(), proposed.begin() + accepted);
    }
    r.out.insert(r.out.begin(), r.token);
    s.history_.insert(s.history_.end(), r.out.begin(), r.out.end());
    if (accepted < lengths[i] && !s.RestoreSconvPrefix(accepted, error_msg))
      return core::engine::BatchExecStatus::kError;
    const float* row = joint.logits + (seg.row + accepted) * vocab;
    if (!Check(hipMemcpyAsync(s.d_logits_, row, vocab * sizeof(float),
                              hipMemcpyDeviceToDevice, stream),
               error_msg, "joint logits") ||
        !Check(hipMemcpyAsync(s.host_logits_.data(), row, vocab * sizeof(float),
                              hipMemcpyDeviceToHost, stream),
               error_msg, "joint host logits"))
      return core::engine::BatchExecStatus::kError;
  }
  // Every lane keeps its draft context current, drafting or not. Eagle3
  // lanes capture from the per-pass tap buffers; the batch drafter is
  // DFlash2-only, so eagle always takes the per-lane branch below.
  const std::array<const float*, DsparkModel::kNumTargetLayers> features =
      lead.eagle_taps_
          ? std::array<const float*,
                       DsparkModel::kNumTargetLayers>{lead.d_eagle1_,
                                                      lead.d_eagle2_,
                                                      lead.d_eagle3_,
                                                      lead.d_hidden_}
          : std::array<const float*, DsparkModel::kNumTargetLayers>{
                lead.d_dspark_h5_, lead.d_dspark_h23_, lead.d_dspark_h41_,
                lead.d_hidden_};
  if (joint.drafter != nullptr) {
    std::array<DsparkBatch::Capture, kMaxJointRounds> captures{};
    for (std::size_t i = 0; i < n; ++i) {
      const Segment& seg = lead.segs_[i];
      captures[i] = {seg.session->dspark_.get(), seg.row,
                     static_cast<std::uint32_t>(rounds[i].out.size()), seg.pos};
    }
    if (!joint.drafter->CaptureContext(features, std::span(captures).first(n),
                                       stream, error_msg))
      return core::engine::BatchExecStatus::kError;
  } else {
    if (!Check(hipStreamSynchronize(stream), error_msg, "sync joint features"))
      return core::engine::BatchExecStatus::kError;
    for (const Segment& seg : lead.segs_) {
      auto lane = features;
      for (const float*& f : lane)
        f += static_cast<std::size_t>(seg.row) * w.config.hidden_size;
      if (!seg.session->dspark_->CaptureContext(lane, seg.pos, seg.n,
                                                error_msg))
        return core::engine::BatchExecStatus::kError;
    }
  }
  for (const JointRound& r : rounds) {
    if (!Check(hipStreamSynchronize(r.session->stream_), error_msg,
               "sync settled lane"))
      return core::engine::BatchExecStatus::kError;
  }
  return core::engine::BatchExecStatus::kExecuted;
}

std::uint32_t Session::VerifySampled(const float* rows, std::int32_t t0,
                                     std::span<const std::int32_t> drafts,
                                     sampling::SamplerState& sampler,
                                     std::span<const std::int32_t> boundary) {
  const auto n_draft = static_cast<std::uint32_t>(drafts.size());
  std::uint32_t accepted = 0;
  bool ended = false;
  std::optional<std::int32_t> replacement;
  while (accepted < n_draft) {
    const std::span<const float> row(
        rows + static_cast<std::size_t>(accepted) * vocab_rows_, vocab_rows_);
    const auto dist = sampler.Distribution(row);
    const auto d = static_cast<sampling::TokenId>(drafts[accepted]);
    if (sampler.Uniform() < dist.probability(d)) {
      if (sampler.config().logprobs)
        if (auto v = sampling::CollectLogprobs(row, d, sampler.config().logprobs))
          last_round_logprobs_.push_back(std::move(*v));
      sampler.Accept(d);
      ++accepted;
      // Nothing may be drawn past the end of a turn (a finished grammar allows
      // no token) or past a token the caller steers.
      if (model_->IsStopToken(drafts[accepted - 1]) ||
          std::find(boundary.begin(), boundary.end(), drafts[accepted - 1]) !=
              boundary.end()) {
        ended = true;
        break;
      }
      continue;
    }
    // One-hot proposal: the residual is the target distribution without d.
    const sampling::TokenId cand_id = d;
    const float cand_p = 1.0F;
    replacement = static_cast<std::int32_t>(dist.SampleResidual(
        std::span<const sampling::TokenId>(&cand_id, 1),
        std::span<const float>(&cand_p, 1), sampler.mutable_rng_state()));
    if (sampler.config().logprobs)
      if (auto v = sampling::CollectLogprobs(row, *replacement,
                                             sampler.config().logprobs))
        last_round_logprobs_.push_back(std::move(*v));
    break;
  }

  UpdateDraftStats(ended ? accepted : n_draft, accepted);
  if (!boundary.empty()) {
    // Cut the committed block right after the first boundary token; the
    // residual draw belongs to a position the caller steers, so drop it.
    const auto is_boundary = [&](std::int32_t t) {
      return std::find(boundary.begin(), boundary.end(), t) != boundary.end();
    };
    bool cut = false;
    if (is_boundary(t0)) {
      accepted = 0;
      cut = true;
    } else {
      for (std::uint32_t i = 0; i < accepted; ++i) {
        if (is_boundary(drafts[i])) {
          accepted = i + 1;
          cut = true;
          break;
        }
      }
    }
    if (cut) replacement.reset();
  }
  if (replacement.has_value())
    sampler.DeferSample(static_cast<sampling::TokenId>(*replacement));
  return accepted;
}

bool Session::SpeculativeRoundSampled(std::uint32_t n_draft,
                                      sampling::SamplerState& sampler,
                                      std::vector<std::int32_t>* out_tokens,
                                      std::string* error_msg,
                                      std::span<const std::int32_t> boundary) {
  if (!dspark_) {
    if (error_msg != nullptr) {
      *error_msg =
          "inkling SpeculativeRoundSampled called without DSpark model";
    }
    return false;
  }
  const std::uint32_t anchor_pos = static_cast<std::uint32_t>(history_.size());
  if (anchor_pos >= model_->MaxContext()) {
    if (error_msg != nullptr)
      *error_msg = "inkling SpeculativeRound: context full";
    return false;
  }
  const std::uint32_t max_avail = model_->MaxContext() - anchor_pos - 1;
  n_draft =
      ChooseDraftLen(std::min({n_draft, DsparkModel::kMaxDraft, max_avail}));
  last_draft_n_ = n_draft;

  last_round_logprobs_.clear();
  const auto t0_logits = Logits();
  const std::int32_t t0 = static_cast<std::int32_t>(sampler.Sample(t0_logits));
  if (sampler.config().logprobs)
    if (auto v =
            sampling::CollectLogprobs(t0_logits, t0, sampler.config().logprobs))
      last_round_logprobs_.push_back(std::move(*v));
  sampler.Accept(static_cast<sampling::TokenId>(t0));
  if (n_draft == 0 || model_->IsStopToken(t0) ||
      std::find(boundary.begin(), boundary.end(), t0) != boundary.end()) {
    last_draft_n_ = 0;
    if (!Evaluate(t0, error_msg))
      return false;
    out_tokens->assign(1, t0);
    return true;
  }

  std::vector<std::int32_t> drafts;
  const auto& w = *model_->weights_;
  if (!dspark_->DraftBlock(t0, anchor_pos, n_draft, w.token_embd, w.output,
                           &drafts, error_msg, &w.token_embd_norm)) {
    return false;
  }
  std::vector<std::int32_t> verify_tokens;
  verify_tokens.reserve(1 + n_draft);
  verify_tokens.push_back(t0);
  verify_tokens.insert(verify_tokens.end(), drafts.begin(), drafts.end());

  std::vector<std::int32_t> unused_argmax;
  if (!ForwardWithAllLogits(verify_tokens, anchor_pos, &unused_argmax,
                            error_msg)) {
    return false;
  }
  const std::size_t rows = verify_tokens.size();
  host_all_logits_.resize(rows * vocab_rows_);
  if (!Check(hipMemcpyAsync(
                 host_all_logits_.data(), d_all_logits_,
                 rows * static_cast<std::size_t>(vocab_rows_) * sizeof(float),
                 hipMemcpyDeviceToHost, stream_),
             error_msg, "copy all logits") ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync all logits")) {
    return false;
  }

  const std::uint32_t accepted =
      VerifySampled(host_all_logits_.data(), t0, drafts, sampler, boundary);
  out_tokens->clear();
  out_tokens->reserve(1 + accepted);
  out_tokens->push_back(t0);
  for (std::uint32_t i = 0; i < accepted; ++i) {
    out_tokens->push_back(drafts[i]);
  }
  history_.insert(history_.end(), out_tokens->begin(), out_tokens->end());
  if (accepted == n_draft) return true;
  if (!RestoreSconvPrefix(accepted, error_msg)) return false;
  // The frontier logits are those after the last committed token (row
  // `accepted`); the next round samples (or replays the deferred token) there.
  std::memcpy(host_logits_.data(),
              host_all_logits_.data() +
                  static_cast<std::size_t>(accepted) * vocab_rows_,
              static_cast<std::size_t>(vocab_rows_) * sizeof(float));
  const float* src_logits =
      d_all_logits_ + static_cast<std::size_t>(accepted) * vocab_rows_;
  if (!Check(hipMemcpyAsync(d_logits_, src_logits,
                            static_cast<std::size_t>(vocab_rows_) * sizeof(float),
                            hipMemcpyDeviceToDevice, stream_),
             error_msg, "restore d_logits") ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync restore prefix")) {
    return false;
  }
  return true;
}

std::size_t Session::SnapshotBytes(std::uint32_t pos) const noexcept {
  const auto& cfg = model_->weights_->config;
  const std::size_t kv_dim = static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  const std::size_t h = cfg.hidden_size;

  std::size_t total = static_cast<std::size_t>(pos) * sizeof(std::int32_t) +
                      host_logits_.size() * sizeof(float);
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const bool is_loop = (l >= cfg.loop_core_start && l < cfg.loop_core_end);
    const std::uint32_t pass_slots = is_loop ? 3U : 1U;
    const bool is_global =
        l < cfg.is_swa_layer.size() && cfg.is_swa_layer[l];
    const std::size_t valid_rows =
        is_global ? pos : std::min<std::size_t>(pos, cfg.sliding_window);
    const std::size_t plane_bytes =
        valid_rows * (static_cast<std::size_t>(kv_row_stride_k_) + kv_row_stride_v_);
    total += plane_bytes * (is_loop ? 3ULL : 1ULL);
    total += static_cast<std::size_t>(pass_slots) * (2ULL * kv_dim + 2ULL * h) *
             3ULL * sizeof(float);
  }
  if (dspark_ != nullptr) {
    total += dspark_->SnapshotBytes(pos);
  }
  return total;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::uint32_t pos, std::string* error_msg) const {
  const auto& cfg = model_->weights_->config;
  if (pos > history_.size()) {
    if (error_msg) *error_msg = "inkling: snapshot pos exceeds history";
    return nullptr;
  }
  const std::uint32_t num_loop_layers =
      (cfg.loop_core_end > cfg.loop_core_start)
          ? (cfg.loop_core_end - cfg.loop_core_start)
          : 0U;
  const std::size_t kv_dim = static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  const std::size_t h = cfg.hidden_size;

  auto snap = std::make_unique<SessionSnapshot>();
  snap->pos = pos;
  snap->sconv_slot = sconv_slot_;
  snap->history.assign(history_.begin(), history_.begin() + pos);
  for (const auto& mark : history_images_) {
    if (mark.offset < pos)
      snap->images.push_back(mark);
  }
  snap->host_logits = host_logits_;
  snap->planes.resize(k_cache_.size());
  snap->sconv.resize(cfg.num_layers);
  snap->dspark_adapt_ema = dspark_adapt_ema_;
  snap->dspark_adapt_cooldown = dspark_adapt_cooldown_;

  const std::size_t max_plane_k =
      static_cast<std::size_t>(pos) * kv_row_stride_k_;
  const std::size_t max_plane_v =
      static_cast<std::size_t>(pos) * kv_row_stride_v_;
  const std::size_t max_sconv =
      3ULL * std::max(kv_dim, h) * 3ULL * sizeof(float);
  const std::size_t needed_stage =
      std::max({max_plane_k, max_plane_v, max_sconv, std::size_t{4096}});
  if (snap_copier_ == nullptr) {
    snap_copier_ = std::make_unique<mbufo::hip::PinnedCopier>(
        stream_, std::min(needed_stage, std::size_t{16} << 20));
  }
  auto copy_d2h = [&](void* dst_vec_data, const void* src_dev, std::size_t bytes,
                      const char* what) -> bool {
    if (bytes == 0) return true;
    return Check(snap_copier_->ToHost(dst_vec_data, src_dev, bytes),
                 error_msg, what);
  };
  auto copy_plane = [&](std::size_t plane_idx, std::size_t valid_rows) -> bool {
    const std::size_t kb = valid_rows * kv_row_stride_k_;
    const std::size_t vb = valid_rows * kv_row_stride_v_;
    auto& dst = snap->planes[plane_idx];
    dst.k.resize(kb);
    dst.v.resize(vb);
    return copy_d2h(dst.k.data(), k_cache_[plane_idx], kb, "snap k_cache") &&
           copy_d2h(dst.v.data(), v_cache_[plane_idx], vb, "snap v_cache");
  };

  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const bool is_loop = (l >= cfg.loop_core_start && l < cfg.loop_core_end);
    const std::uint32_t pass_slots = is_loop ? 3U : 1U;
    const bool is_global =
        l < cfg.is_swa_layer.size() && cfg.is_swa_layer[l];
    const std::size_t valid_rows =
        is_global ? pos : std::min<std::size_t>(pos, cfg.sliding_window);
    if (!copy_plane(l, valid_rows)) return nullptr;
    if (is_loop) {
      const std::size_t li = l - cfg.loop_core_start;
      if (!copy_plane(static_cast<std::size_t>(cfg.num_layers) + li, valid_rows) ||
          !copy_plane(static_cast<std::size_t>(cfg.num_layers) +
                          num_loop_layers + li,
                      valid_rows)) {
        return nullptr;
      }
    }
    auto& sl = snap->sconv[l];
    const std::size_t kv_elems = static_cast<std::size_t>(pass_slots) * kv_dim * 3ULL;
    const std::size_t h_elems = static_cast<std::size_t>(pass_slots) * h * 3ULL;
    sl.k.resize(kv_elems);
    sl.v.resize(kv_elems);
    sl.pa.resize(h_elems);
    sl.pm.resize(h_elems);
    if (!copy_d2h(sl.k.data(), sconv_k_[l], kv_elems * sizeof(float), "snap sconv_k") ||
        !copy_d2h(sl.v.data(), sconv_v_[l], kv_elems * sizeof(float), "snap sconv_v") ||
        !copy_d2h(sl.pa.data(), sconv_pa_[l], h_elems * sizeof(float), "snap sconv_pa") ||
        !copy_d2h(sl.pm.data(), sconv_pm_[l], h_elems * sizeof(float), "snap sconv_pm")) {
      return nullptr;
    }
  }
  if (dspark_ != nullptr) {
    snap->has_dspark = true;
    if (!dspark_->SaveSnapshot(pos, &snap->dspark, error_msg)) {
      return nullptr;
    }
  }
  return snap;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snap,
                              std::string* error_msg) {
  const auto& cfg = model_->weights_->config;
  if (snap.planes.size() != k_cache_.size() ||
      snap.sconv.size() != cfg.num_layers ||
      snap.history.size() != snap.pos ||
      snap.pos > model_->MaxContext()) {
    if (error_msg) *error_msg = "inkling: snapshot metadata mismatch";
    return false;
  }
  const std::uint32_t num_loop_layers =
      (cfg.loop_core_end > cfg.loop_core_start)
          ? (cfg.loop_core_end - cfg.loop_core_start)
          : 0U;
  const std::size_t kv_dim = static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  const std::size_t h = cfg.hidden_size;

  auto restore_plane = [&](std::size_t plane_idx, std::size_t valid_rows) -> bool {
    const std::size_t kb = valid_rows * kv_row_stride_k_;
    const std::size_t vb = valid_rows * kv_row_stride_v_;
    const auto& src = snap.planes[plane_idx];
    if (src.k.size() != kb || src.v.size() != vb) {
      if (error_msg) *error_msg = "inkling: snapshot plane size mismatch";
      return false;
    }
    if (kb > 0 &&
        !Check(hipMemcpyAsync(k_cache_[plane_idx], src.k.data(), kb,
                              hipMemcpyHostToDevice, stream_),
               error_msg, "restore k_cache")) {
      return false;
    }
    if (vb > 0 &&
        !Check(hipMemcpyAsync(v_cache_[plane_idx], src.v.data(), vb,
                              hipMemcpyHostToDevice, stream_),
               error_msg, "restore v_cache")) {
      return false;
    }
    return true;
  };

  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const bool is_loop = (l >= cfg.loop_core_start && l < cfg.loop_core_end);
    const std::uint32_t pass_slots = is_loop ? 3U : 1U;
    const bool is_global =
        l < cfg.is_swa_layer.size() && cfg.is_swa_layer[l];
    const std::size_t valid_rows =
        is_global ? snap.pos : std::min<std::size_t>(snap.pos, cfg.sliding_window);
    if (!restore_plane(l, valid_rows)) return false;
    if (is_loop) {
      const std::size_t li = l - cfg.loop_core_start;
      if (!restore_plane(static_cast<std::size_t>(cfg.num_layers) + li, valid_rows) ||
          !restore_plane(static_cast<std::size_t>(cfg.num_layers) +
                             num_loop_layers + li,
                         valid_rows)) {
        return false;
      }
    }
    const auto& sl = snap.sconv[l];
    const std::size_t kv_elems = static_cast<std::size_t>(pass_slots) * kv_dim * 3ULL;
    const std::size_t h_elems = static_cast<std::size_t>(pass_slots) * h * 3ULL;
    if (sl.k.size() != kv_elems || sl.v.size() != kv_elems ||
        sl.pa.size() != h_elems || sl.pm.size() != h_elems) {
      if (error_msg) *error_msg = "inkling: snapshot sconv size mismatch";
      return false;
    }
    if (!Check(hipMemcpyAsync(sconv_k_[l], sl.k.data(),
                              kv_elems * sizeof(float), hipMemcpyHostToDevice,
                              stream_),
               error_msg, "restore sconv_k") ||
        !Check(hipMemcpyAsync(sconv_v_[l], sl.v.data(),
                              kv_elems * sizeof(float), hipMemcpyHostToDevice,
                              stream_),
               error_msg, "restore sconv_v") ||
        !Check(hipMemcpyAsync(sconv_pa_[l], sl.pa.data(),
                              h_elems * sizeof(float), hipMemcpyHostToDevice,
                              stream_),
               error_msg, "restore sconv_pa") ||
        !Check(hipMemcpyAsync(sconv_pm_[l], sl.pm.data(),
                              h_elems * sizeof(float), hipMemcpyHostToDevice,
                              stream_),
               error_msg, "restore sconv_pm")) {
      return false;
    }
  }
  if (!snap.host_logits.empty() &&
      snap.host_logits.size() == vocab_rows_ &&
      !Check(hipMemcpyAsync(d_logits_, snap.host_logits.data(),
                            snap.host_logits.size() * sizeof(float),
                            hipMemcpyHostToDevice, stream_),
             error_msg, "restore d_logits")) {
    return false;
  }
  if (dspark_ != nullptr && snap.has_dspark) {
    if (!dspark_->RestoreSnapshot(snap.dspark, error_msg)) {
      return false;
    }
  }
  if (!Check(hipStreamSynchronize(stream_), error_msg, "restore sync")) {
    return false;
  }
  history_ = snap.history;
  history_images_ = snap.images;
  host_logits_ = snap.host_logits;
  sconv_slot_ = snap.sconv_slot;
  dspark_adapt_ema_ = snap.dspark_adapt_ema;
  dspark_adapt_cooldown_ = snap.dspark_adapt_cooldown;
  frontier_active_ = false;
  frontier_len_ = snap.pos;
  return true;
}

}  // namespace mbufo::models::inkling
