// GPT-OSS runtime: GGUF load, chunked prefill, single-token decode, greedy
// sampling. Dense GEMM rides the shared core (narrow-prequant decode,
// DenseF16Gemm prefill, fused QKV/wo narrow variants for decode); prefill
// MoE rides the shared compact routed GEMM (RoutedCompact/RoutedF16Gemm over
// native MXFP4 slabs, model-local SwiGLU-OAI split) while decode takes the
// fused core MoE pair (MoeDecodeGateUpActMxfp4 + MoeDecodeDownEpiMxfp4, one
// wave per output row) with the routed/vec sequence as contract fallback;
// attention is a model-local dense F16 kernel (per-head sinks + sliding
// window) over f16 KV or over shared blocked-Q8 KV dequantized with
// blocked_kv::DequantizeKvRows.
#include "src/models/gptoss/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if !defined(_WIN32)
#include <sys/mman.h>
#endif

#include "src/core/compute/attention/attention_dispatcher.hpp"
#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/compute/attention/blocked_splitk.hpp"
#include "src/core/compute/attention/flash_blas.hpp"
#include "src/core/compute/attention/flash_sink.hpp"
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/models/gptoss/kernels/kernels.hpp"

namespace mbufo::models::gptoss {
namespace {

// Prefill chunk (tokens per Forward); GPTOSS_PREFILL_CHUNK overrides it (16..8192) for tuning.
inline std::uint32_t MaxChunkTokens() {
  static const std::uint32_t v = [] {
    const char* e = std::getenv("GPTOSS_PREFILL_CHUNK");
    const long n = e != nullptr ? std::atol(e) : 256;
    return (n >= 16 && n <= 8192) ? static_cast<std::uint32_t>(n) : 256u;
  }();
  return v;
}
#define kMaxChunk MaxChunkTokens()

// Env-gated per-section timing (GPTOSS_LAYER_TIME=1). Zero cost when unset
// (one cached getenv). Accumulates hipEvent deltas per ForwardLayer section,
// split by decode (n == 1) vs prefill (n > 1), plus ForwardFinish, and dumps
// averages at exit. Diag only; never affects numerics or launch order.
enum class LayerSection : std::uint32_t {
  kQkv = 0,
  kRopeKv,
  kAttn,
  kWo,
  kRouter,
  kMoe,
  kTail,
  kFinish,
  kCount
};

struct LayerTiming {
  bool ready{false};
  bool enabled{false};
  hipEvent_t ev[static_cast<std::size_t>(LayerSection::kCount) + 1]{};
  double decode_ms[static_cast<std::size_t>(LayerSection::kCount)]{};
  double prefill_ms[static_cast<std::size_t>(LayerSection::kCount)]{};
  std::uint64_t decode_calls{0};
  std::uint64_t prefill_calls{0};
};

inline LayerTiming& TimingState() {
  static LayerTiming state;
  return state;
}

inline void TimingDump() {
  LayerTiming& t = TimingState();
  if (!t.enabled) return;
  static const char* kNames[] = {"qkv",   "ropekv", "attn", "wo",
                                 "router", "moe",   "tail", "finish"};
  std::fprintf(stderr, "[gptoss-time] layer calls: decode=%llu prefill=%llu\n",
               static_cast<unsigned long long>(t.decode_calls),
               static_cast<unsigned long long>(t.prefill_calls));
  for (std::size_t i = 0;
       i < static_cast<std::size_t>(LayerSection::kCount); ++i) {
    const double d =
        t.decode_calls != 0 ? t.decode_ms[i] / t.decode_calls : 0.0;
    const double p =
        t.prefill_calls != 0 ? t.prefill_ms[i] / t.prefill_calls : 0.0;
    std::fprintf(stderr,
                 "[gptoss-time] %-6s decode_avg=%7.3fms prefill_avg=%7.3fms\n",
                 kNames[i], d, p);
  }
}

inline void TimingEnsure() {
  LayerTiming& t = TimingState();
  if (t.ready) return;
  t.ready = true;
  t.enabled = std::getenv("GPTOSS_LAYER_TIME") != nullptr;
  if (!t.enabled) return;
  for (auto& e : t.ev) {
    if (hipEventCreate(&e) != hipSuccess) {
      t.enabled = false;
      return;
    }
  }
  (void)std::atexit(TimingDump);
}

inline void TimingMark(LayerSection s) {
  LayerTiming& t = TimingState();
  if (t.enabled) {
    (void)hipEventRecord(t.ev[static_cast<std::size_t>(s)], 0);
  }
}

// Ends a ForwardLayer call: syncs (diag only), accumulates the 7 section
// deltas ev[0..7] into the decode/prefill bucket selected by n.
inline void TimingEndLayer(std::uint32_t n) {
  LayerTiming& t = TimingState();
  if (!t.enabled) return;
  (void)hipStreamSynchronize(0);
  double* bucket = (n == 1) ? t.decode_ms : t.prefill_ms;
  for (std::size_t i = 0; i < 7; ++i) {
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, t.ev[i], t.ev[i + 1]);
    bucket[i] += ms;
  }
  if (n == 1) {
    ++t.decode_calls;
  } else {
    ++t.prefill_calls;
  }
}

// Ends a ForwardFinish call: accumulates ev[0]->ev[1] into kFinish.
inline void TimingEndFinish(std::uint32_t n) {
  LayerTiming& t = TimingState();
  if (!t.enabled) return;
  (void)hipStreamSynchronize(0);
  float ms = 0.0F;
  (void)hipEventElapsedTime(&ms, t.ev[0], t.ev[1]);
  if (n == 1) {
    t.decode_ms[static_cast<std::size_t>(LayerSection::kFinish)] += ms;
  } else {
    t.prefill_ms[static_cast<std::size_t>(LayerSection::kFinish)] += ms;
  }
}

bool Check(hipError_t err, std::string* error_msg, const char* what) {
  if (err == hipSuccess)
    return true;
  if (error_msg != nullptr && error_msg->empty())
    *error_msg = std::string("gptoss HIP failure in ") + what;
  return false;
}

// Zero-copy weight mapping (GPTOSS_ZERO_COPY=1). GGUF tensor payloads stay
// in their file mmap; each mapped region is hipHostRegister-pinned once and
// tensors resolve to device pointers via hipHostGetDevicePointer, so a 59GB
// 120B artifact occupies its ~59GB once (unified memory) instead of mmap +
// arena + device mirror. Converted tensors (host arenas, e.g. dense Q8_0)
// miss every region and keep the MirrorTensor path. XNACK-off safe:
// registered host memory is directly addressable by the GPU without page
// faults. Lifetime: Model owns the reader (mmap) plus one registration per
// region (see ZeroCopyMap in engine.hpp); unregister (reverse order) runs
// before the reader dies, and zero-copy tensors are never added to the
// owned (hipFree) list.
inline bool ZeroCopyEnabled() {
  static const bool enabled = std::getenv("GPTOSS_ZERO_COPY") != nullptr;
  return enabled;
}

[[nodiscard]] inline const void* ZeroCopyResolve(
    const std::vector<ZeroCopyMap>& maps, const void* ptr, std::size_t size) {
  if (ptr == nullptr || size == 0) return nullptr;
  const auto* p = static_cast<const char*>(ptr);
  for (const auto& m : maps) {
    const auto* base = static_cast<const char*>(m.host);
    if (p >= base && p + size <= base + m.size) {
      return static_cast<const char*>(m.device) + (p - base);
    }
  }
  return nullptr;
}

// True when [ptr, ptr+size) lies fully inside one GGUF file mapping.
[[nodiscard]] inline bool InFileRegions(
    const std::vector<std::pair<const void*, std::size_t>>& regions,
    const void* ptr, std::size_t size) {
  if (ptr == nullptr || size == 0) return false;
  const auto* p = static_cast<const char*>(ptr);
  for (const auto& r : regions) {
    const auto* base = static_cast<const char*>(r.first);
    if (p >= base && p + size <= base + r.second) return true;
  }
  return false;
}

// Drops clean file pages never needed again after their H2D copy (see
// MirrorTensor). Aligned conservatively; failure is non-fatal. Windows
// section mappings have no madvise equivalent; the OS reclaims clean
// pages itself, so this is a no-op there.
inline void DropFilePages(const void* ptr, std::size_t size) {
#if !defined(_WIN32)
  const std::uintptr_t base =
      reinterpret_cast<std::uintptr_t>(ptr) & ~std::uintptr_t(4095);
  const std::uintptr_t end =
      (reinterpret_cast<std::uintptr_t>(ptr) + size + 4095) &
      ~std::uintptr_t(4095);
  if (end > base) {
    (void)madvise(reinterpret_cast<void*>(base), end - base, MADV_DONTNEED);
  }
#else
  (void)ptr;
  (void)size;
#endif
}

// Mirrors one weight tensor to device; converted tensors stay packed (the
// shared launchers dequantize on the fly). The H2D copy is chunked to
// <=256MB per hipMemcpy so one multi-GB tensor (e.g. merged 128-expert MoE
// slabs in 120B) never pins a giant range inside
// svm_range_cpu_invalidate_pagetables (a single 59GB H2D wedged the box in
// D-state). Sync-copy semantics unchanged: same bytes, same order.
bool MirrorTensor(TensorRef& t, std::vector<void*>& owned,
                  const std::vector<ZeroCopyMap>& zc_maps,
                  const std::vector<std::pair<const void*, std::size_t>>&
                      file_regions,
                  std::string* error_msg) {
  if (t.empty())
    return true;
  if (!zc_maps.empty()) {
    // Already-merged device slabs (gate_up streaming upload) carry their
    // device pointer; file-backed tensors resolve into the registered
    // mapping; arena-backed conversions fall through to the copy below.
    if (t.device != nullptr)
      return true;
    if (const void* dev = ZeroCopyResolve(zc_maps, t.data, t.size_bytes)) {
      t.device = dev;
      // Env-gated self-check (GPTOSS_VERIFY_ZC=1): read back through the
      // device pointer and compare with the file bytes. Diag only.
      if (std::getenv("GPTOSS_VERIFY_ZC") != nullptr) {
        std::vector<std::uint8_t> actual(t.size_bytes);
        if (hipMemcpy(actual.data(), dev, t.size_bytes,
                      hipMemcpyDeviceToHost) != hipSuccess ||
            std::memcmp(actual.data(), t.data, t.size_bytes) != 0) {
          t.device = nullptr;
          if (error_msg != nullptr && error_msg->empty())
            *error_msg = "zero-copy verify: device readback mismatch";
          return false;
        }
      }
      return true;
    }
  }
  void* dev = nullptr;
  if (!Check(hipMalloc(&dev, t.size_bytes), error_msg, "weight mirror alloc"))
    return false;
  constexpr std::size_t kMirrorChunkBytes = 256u * 1024u * 1024u;
  const auto* src = static_cast<const char*>(t.data);
  auto* dst = static_cast<char*>(dev);
  for (std::size_t off = 0; off < t.size_bytes; off += kMirrorChunkBytes) {
    const std::size_t n = std::min(kMirrorChunkBytes, t.size_bytes - off);
    if (!Check(hipMemcpy(dst + off, src + off, n, hipMemcpyHostToDevice),
               error_msg, "weight mirror copy")) {
      (void)hipFree(dev);
      return false;
    }
  }
  t.device = dev;
  owned.push_back(dev);
  // Streaming upload: the file page is never touched again once its bytes
  // sit on the device, so drop it from page cache immediately. This keeps
  // single occupancy (device only) instead of mmap + device double
  // residency — the 120B artifact would otherwise peak past RAM. Only
  // file-backed tensors qualify: converted-tensor arenas live on the
  // anonymous heap and must never see MADV_DONTNEED (it would discard live
  // heap pages and corrupt malloc metadata). Clean file pages only: always
  // safe, worst case a re-read.
  if (InFileRegions(file_regions, t.data, t.size_bytes)) {
    DropFilePages(t.data, t.size_bytes);
  }
  return true;
}

// Streams one layer's merged gate_up slab to device: gate/up stay in the

// Streams one layer's merged gate_up slab to device: gate/up stay in the
// file mapping and merge through a per-layer host temp that is freed before
// return (peak one layer, no persistent arena). H2D is chunked like
// MirrorTensor; sync-copy semantics unchanged.
bool UploadMergedGateUp(TensorRef& t,
                        const ModelWeights::GateUpMergePlan& plan,
                        std::vector<void*>& owned, std::string* error_msg) {
  if (t.device != nullptr)
    return true;
  if (!plan.valid || plan.gate_base == nullptr || plan.up_base == nullptr ||
      plan.slab_bytes == 0 || plan.experts == 0) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = "gate_up merge plan is missing";
    return false;
  }
  const std::size_t total = 2 * plan.slab_bytes * plan.experts;
  if (t.size_bytes != total) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = "gate_up merge plan size mismatch";
    return false;
  }
  std::vector<std::uint8_t> temp(total);
  const auto* g = static_cast<const std::uint8_t*>(plan.gate_base);
  const auto* u = static_cast<const std::uint8_t*>(plan.up_base);
  for (std::uint64_t e = 0; e < plan.experts; ++e) {
    std::memcpy(temp.data() + e * 2 * plan.slab_bytes,
                g + e * plan.slab_bytes, plan.slab_bytes);
    std::memcpy(temp.data() + e * 2 * plan.slab_bytes + plan.slab_bytes,
                u + e * plan.slab_bytes, plan.slab_bytes);
  }
  void* dev = nullptr;
  if (!Check(hipMalloc(&dev, total), error_msg, "merged gate_up alloc"))
    return false;
  constexpr std::size_t kMergeChunkBytes = 256u * 1024u * 1024u;
  auto* dst = static_cast<char*>(dev);
  const auto* src = reinterpret_cast<const char*>(temp.data());
  for (std::size_t off = 0; off < total; off += kMergeChunkBytes) {
    const std::size_t n = std::min(kMergeChunkBytes, total - off);
    if (!Check(hipMemcpy(dst + off, src + off, n, hipMemcpyHostToDevice),
               error_msg, "merged gate_up copy")) {
      (void)hipFree(dev);
      return false;
    }
  }
  t.device = dev;
  owned.push_back(dev);
  // Streaming upload: drop the merged file ranges from page cache now that
  // the device slab holds them (single occupancy; gate/up are file-backed
  // by construction, unlike converted arenas).
  DropFilePages(plan.gate_base, plan.slab_bytes * plan.experts);
  DropFilePages(plan.up_base, plan.slab_bytes * plan.experts);
  // Env-gated self-check (GPTOSS_VERIFY_MERGE=1): read the device slab
  // back and compare against a fresh host merge. Diag only.
  if (std::getenv("GPTOSS_VERIFY_MERGE") != nullptr) {
    std::vector<std::uint8_t> expect(total);
    for (std::uint64_t e = 0; e < plan.experts; ++e) {
      std::memcpy(expect.data() + e * 2 * plan.slab_bytes,
                  g + e * plan.slab_bytes, plan.slab_bytes);
      std::memcpy(expect.data() + e * 2 * plan.slab_bytes + plan.slab_bytes,
                  u + e * plan.slab_bytes, plan.slab_bytes);
    }
    std::vector<std::uint8_t> actual(total);
    if (hipMemcpy(actual.data(), dev, total, hipMemcpyDeviceToHost) !=
        hipSuccess) {
      if (error_msg != nullptr && error_msg->empty())
        *error_msg = "merge verify: device readback failed";
      return false;
    }
    if (std::memcmp(expect.data(), actual.data(), total) != 0) {
      if (error_msg != nullptr && error_msg->empty())
        *error_msg = "merge verify: device slab differs from host merge";
      return false;
    }
    std::fprintf(stderr, "[gptoss] merge verify OK (%zu bytes)\n", total);
  }
  return true;
}

bool UploadWeights(ModelWeights& w, std::vector<void*>& owned,
                   const std::vector<ZeroCopyMap>& zc_maps,
                   std::string* error_msg) {
  auto mirror = [&](TensorRef& t) {
    return MirrorTensor(t, owned, zc_maps, w.file_regions, error_msg);
  };
  if (!mirror(w.token_embd))
    return false;
  if (!mirror(w.output_norm))
    return false;
  if (!mirror(w.output))
    return false;
  for (std::uint32_t il = 0; il < w.layers.size(); ++il) {
    auto& l = w.layers[il];
    if (!mirror(l.attn_norm))
      return false;
    if (!mirror(l.wq))
      return false;
    if (!mirror(l.wk))
      return false;
    if (!mirror(l.wv))
      return false;
    if (!mirror(l.wq_b))
      return false;
    if (!mirror(l.wk_b))
      return false;
    if (!mirror(l.wv_b))
      return false;
    if (!mirror(l.wo))
      return false;
    if (!mirror(l.wq_n) || !mirror(l.wk_n) || !mirror(l.wo_n))
      return false;
    if (!mirror(l.wo_b))
      return false;
    if (!mirror(l.attn_sinks))
      return false;
    if (!mirror(l.post_norm))
      return false;
    if (!mirror(l.router))
      return false;
    if (!mirror(l.router_b))
      return false;
    if (!mirror(l.gate_b))
      return false;
    if (!mirror(l.up_b))
      return false;
    if (!mirror(l.down_b))
      return false;
    if (il < w.gate_up_plans.size() && w.gate_up_plans[il].valid) {
      if (!UploadMergedGateUp(l.gate_up_exps, w.gate_up_plans[il], owned,
                              error_msg))
        return false;
    } else if (!mirror(l.gate_up_exps)) {
      return false;
    }
    if (!mirror(l.down_exps))
      return false;
  }
  return true;
}

// One projection: narrow decode rides the shared prequant -> narrow-Q8 GEMV
// when the contract hits (Q8_0 weights, ungated, K % 32 == 0), otherwise the
// legacy wave32 GEMV; prefill converts activations to F16 once and rides the
// shared dense kernel (Q8_0 weights dequantize in LDS). F32 weights (router)
// ride the legacy wave32 GEMV, chunked to 8 rows by the caller.
void GptossGemm(const TensorRef& w, const float* x, __half* x16, float* y,
                std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                hipStream_t stream, void* preq_scratch = nullptr,
                std::size_t preq_bytes = 0) {
  namespace gemm = core::compute::gemm;
  const void* dev = w.device != nullptr ? w.device : w.data;
  if (n_tokens <= 8) {
    if (w.type == core::GgmlType::kQ8_0 && preq_scratch != nullptr) {
      if (gemm::DecideNarrowDecodePrequantRoute(
              /*weight_q8_0=*/true, /*gated=*/false, n_tokens, k, m) ==
          gemm::NarrowDecodeRoute::kNarrowQ80Prequant) {
        if (gemm::LaunchNarrowQ80Prequant(dev, x, y, k, m, n_tokens,
                                          preq_scratch, preq_bytes, stream)) {
          return;
        }
      }
    }
    gemm::GemvBatched(dev, static_cast<int>(w.type), w.RowBytes(), k, x, y,
                      n_tokens, m, 0.0F, stream);
    return;
  }
  if (w.type == core::GgmlType::kF32) {
    for (std::uint32_t t = 0; t < n_tokens; ++t) {
      gemm::GemvBatched(dev, static_cast<int>(w.type), w.RowBytes(), k,
                        x + static_cast<std::size_t>(t) * k,
                        y + static_cast<std::size_t>(t) * m, 1, m, 0.0F,
                        stream);
    }
    return;
  }
  kernels::F32ToF16(x, x16, static_cast<std::size_t>(n_tokens) * k, stream);
  if (w.type == core::GgmlType::kF16) {
    gemm::UnquantizedF16Gemm(dev, x16, y, n_tokens, m, k, stream);
  } else {
    gemm::DenseF16Gemm(dev, x16, y, n_tokens, m, k, stream);
  }
}

struct SessionBuffers {
  std::vector<void*> allocations;
  // KV caches, indexed by layer: F16 planes or blocked-Q8 rows (+F16 staging
  // for the q8 dequant-then-attend path).
  std::vector<__half*> kv_k;
  std::vector<__half*> kv_v;
  std::vector<std::uint8_t*> kv_bk;
  std::vector<std::uint8_t*> kv_bv;

  template <typename T>
  T* Alloc(std::size_t count, std::string* error) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess || p == nullptr) {
      if (error != nullptr && error->empty())
        *error = "gptoss session allocation failed";
      return nullptr;
    }
    allocations.push_back(p);
    return static_cast<T*>(p);
  }

  ~SessionBuffers() {
    for (void* p : allocations) {
      (void)hipFree(p);
    }
  }
};

}  // namespace

struct Session::Impl {
  SessionBuffers buffers;
  float* hidden{nullptr};
  float* normed{nullptr};
  float* qbuf{nullptr};
  float* kbuf{nullptr};
  float* vbuf{nullptr};
  float* attn_out{nullptr};
  float* router_logits{nullptr};
  std::int32_t* expert_ids{nullptr};
  float* expert_weights{nullptr};
  float* moe_gate{nullptr};
  float* moe_up{nullptr};
  float* moe_act{nullptr};
  float* moe_down{nullptr};
  // Compact routed-MoE prefill scratch (shared RoutedCompact/F16Gemm over
  // native MXFP4 slabs). Sized by RoutedCompactRows(chunk*used, experts).
  std::uint32_t* routed_counts{nullptr};
  std::int32_t* routed_bounds{nullptr};
  std::int32_t* routed_cursors{nullptr};
  std::int32_t* routed_rows_token{nullptr};
  std::int32_t* routed_rows_slot{nullptr};
  std::int32_t* routed_rows_expert{nullptr};
  std::int32_t* routed_tiles{nullptr};
  std::int32_t* routed_identity{nullptr};
  float* routed_gateup{nullptr};
  __half* routed_act{nullptr};
  std::vector<std::int32_t> routed_bounds_host;
  std::vector<std::int32_t> routed_tiles_host;
  std::vector<std::int32_t> routed_expert_host;
  float* ffn_out{nullptr};
  float* logits{nullptr};
  float* flash_partials{nullptr};
  std::size_t flash_partials_bytes{0};
  void* flash_blas_scratch{nullptr};
  std::size_t flash_blas_bytes{0};
  __half* x16{nullptr};
  std::int32_t* d_tokens{nullptr};
  std::uint32_t* d_pos{nullptr};
  void* preq_scratch{nullptr};
  std::size_t preq_bytes{0};
  core::compute::gemm::ArgmaxCandidate* argmax_scratch{nullptr};
  std::int32_t* argmax_out{nullptr};
  std::uint32_t capacity{0};
  std::uint32_t length{0};
  // Rows [0, grid_length) came from whole prefill blocks, as in a cold Sync.
  std::uint32_t grid_length{0};
  std::vector<float> host_logits;

  [[nodiscard]] bool Ensure(const ModelWeights& w, std::uint32_t capacity,
                            std::string* error) {
    namespace gemm = core::compute::gemm;
    this->capacity = capacity;
    const std::uint32_t hidden_dim = w.config.hidden_size;
    const std::uint32_t qdim = w.config.num_heads * w.config.head_dim;
    const std::uint32_t kvdim = w.config.num_kv_heads * w.config.head_dim;
    const std::uint32_t ff = w.config.expert_ff;
    const std::uint32_t used = w.config.experts_used;
    const std::size_t chunk = kMaxChunk;
    const std::size_t slots = chunk * used;
    hidden = buffers.Alloc<float>(chunk * hidden_dim, error);
    normed = buffers.Alloc<float>(chunk * hidden_dim, error);
    qbuf = buffers.Alloc<float>(chunk * qdim, error);
    kbuf = buffers.Alloc<float>(chunk * kvdim, error);
    vbuf = buffers.Alloc<float>(chunk * kvdim, error);
    attn_out = buffers.Alloc<float>(chunk * qdim, error);
    router_logits =
        buffers.Alloc<float>(chunk * w.config.num_experts, error);
    expert_ids = buffers.Alloc<std::int32_t>(chunk * used, error);
    expert_weights = buffers.Alloc<float>(chunk * used, error);
    moe_gate = buffers.Alloc<float>(slots * ff, error);
    moe_up = buffers.Alloc<float>(slots * ff, error);
    moe_act = buffers.Alloc<float>(slots * ff, error);
    moe_down = buffers.Alloc<float>(slots * hidden_dim, error);
    const std::size_t compact_cap =
        gemm::RoutedCompactRows(slots, w.config.num_experts);
    routed_counts = buffers.Alloc<std::uint32_t>(w.config.num_experts, error);
    routed_bounds =
        buffers.Alloc<std::int32_t>(w.config.num_experts + 1, error);
    routed_cursors =
        buffers.Alloc<std::int32_t>(w.config.num_experts, error);
    routed_rows_token = buffers.Alloc<std::int32_t>(compact_cap, error);
    routed_rows_slot = buffers.Alloc<std::int32_t>(compact_cap, error);
    routed_rows_expert = buffers.Alloc<std::int32_t>(compact_cap, error);
    routed_tiles = buffers.Alloc<std::int32_t>(compact_cap, error);
    routed_identity = buffers.Alloc<std::int32_t>(compact_cap, error);
    routed_gateup = buffers.Alloc<float>(compact_cap * 2 * ff, error);
    routed_act = buffers.Alloc<__half>(compact_cap * ff, error);
    routed_bounds_host.assign(w.config.num_experts + 1, 0);
    routed_tiles_host.reserve(compact_cap);
    routed_expert_host.assign(compact_cap, -1);
    {
      // Identity rows for the compact down-GEMM gather (one per session).
      std::vector<std::int32_t> ident(compact_cap);
      for (std::size_t i = 0; i < compact_cap; ++i)
        ident[i] = static_cast<std::int32_t>(i);
      if (hipMemcpy(routed_identity, ident.data(),
                    compact_cap * sizeof(std::int32_t),
                    hipMemcpyHostToDevice) != hipSuccess) {
        if (error != nullptr && error->empty())
          *error = "gptoss routed identity upload failed";
        return false;
      }
    }
    ffn_out = buffers.Alloc<float>(chunk * hidden_dim, error);
    logits = buffers.Alloc<float>(w.config.vocab_size, error);
    flash_partials_bytes =
        core::compute::flash_sink::FlashSinkDecodeScratchBytes(
            core::compute::flash_sink::kFlashSinkMaxTokens,
            w.config.num_heads);
    flash_partials =
        buffers.Alloc<float>(flash_partials_bytes / sizeof(float), error);
    flash_blas_bytes =
        core::compute::flash_blas::FlashBlasScratchBytes(chunk);
    flash_blas_scratch = buffers.Alloc<std::uint8_t>(flash_blas_bytes, error);
    const std::uint32_t max_k =
        hidden_dim > qdim ? hidden_dim : qdim;
    x16 = buffers.Alloc<__half>(chunk * max_k, error);
    d_tokens = buffers.Alloc<std::int32_t>(chunk, error);
    d_pos = buffers.Alloc<std::uint32_t>(1, error);
    preq_bytes = gemm::NarrowQ80PrequantScratchBytes(w.config.vocab_size);
    preq_scratch = buffers.Alloc<std::uint8_t>(preq_bytes, error);
    argmax_scratch = buffers.Alloc<core::compute::gemm::ArgmaxCandidate>(
        core::compute::gemm::kArgmaxParts, error);
    argmax_out = buffers.Alloc<std::int32_t>(1, error);
    host_logits.assign(w.config.vocab_size, 0.0f);
    return hidden != nullptr && normed != nullptr && qbuf != nullptr &&
           kbuf != nullptr && vbuf != nullptr && attn_out != nullptr &&
           router_logits != nullptr && expert_ids != nullptr &&
           expert_weights != nullptr && moe_gate != nullptr &&
           moe_up != nullptr && moe_act != nullptr && moe_down != nullptr &&
           routed_counts != nullptr && routed_bounds != nullptr &&
           routed_cursors != nullptr && routed_rows_token != nullptr &&
           routed_rows_slot != nullptr && routed_rows_expert != nullptr &&
           routed_tiles != nullptr && routed_identity != nullptr &&
           routed_gateup != nullptr && routed_act != nullptr &&
           ffn_out != nullptr && flash_partials != nullptr &&
           flash_blas_scratch != nullptr && logits != nullptr &&
           x16 != nullptr && d_tokens != nullptr && d_pos != nullptr && preq_scratch != nullptr &&
           argmax_scratch != nullptr && argmax_out != nullptr;
  }
};

void Model::ReleaseAllDeviceMemory() const {
  for (auto it = zc_maps_.rbegin(); it != zc_maps_.rend(); ++it) {
    (void)hipHostUnregister(it->handle);
  }
  zc_maps_.clear();
  for (void* p : device_allocations_) {
    if (p != nullptr) (void)hipFree(p);
  }
  device_allocations_.clear();
  if (blas_handle_ != nullptr) {
    (void)hipblasDestroy(blas_handle_);
    blas_handle_ = nullptr;
  }
}

Model::~Model() { ReleaseAllDeviceMemory(); }

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  std::string load_error;
  auto reader_owner = core::GgufReader::OpenFile(model_path, &load_error);
  if (reader_owner == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "Failed to open GGUF: " + load_error;
    return nullptr;
  }
  std::shared_ptr<core::GgufReader> reader(std::move(reader_owner));
  auto weights = ModelWeights::Bind(*reader, &load_error);
  if (!weights.has_value()) {
    if (error_msg != nullptr)
      *error_msg = "Failed to bind gptoss weights: " + load_error;
    return nullptr;
  }
  if (options.kv_cache_quant != "f16" && options.kv_cache_quant != "q8") {
    if (error_msg != nullptr)
      *error_msg = "kv cache quant must be f16 or q8";
    return nullptr;
  }
  if (weights->config.head_dim != 64) {
    if (error_msg != nullptr)
      *error_msg = "gptoss runtime supports head_dim 64 only";
    return nullptr;
  }
  auto model_owner = std::shared_ptr<Model>(new Model());
  model_owner->options_ = options;
  model_owner->reader_ = std::move(reader);
  model_owner->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  // Zero-copy setup (GPTOSS_ZERO_COPY=1): pin each GGUF mapping once and
  // resolve a device pointer per region. Converted (arena-backed) tensors
  // miss every region and keep the mirror path below. Registration failure
  // fails the load loudly (falling back to a 59GB mirror copy would wedge
  // the box, which is exactly what this path replaces).
  if (ZeroCopyEnabled()) {
    bool zc_ok = true;
    for (const auto& region : model_owner->reader_->GetMappedRegions()) {
      if (region.data == nullptr || region.size == 0) {
        zc_ok = false;
        load_error = "zero-copy: empty mapped region";
        break;
      }
      void* base = const_cast<void*>(region.data);
      // Round up to the page: the file tail shares its last page with
      // zeros, and the driver pins whole pages.
      const std::size_t len = (region.size + 4095) & ~static_cast<std::size_t>(4095);
      void* dev = nullptr;
      if (hipHostRegister(base, len, hipHostRegisterDefault) != hipSuccess ||
          hipHostGetDevicePointer(&dev, base, 0) != hipSuccess || dev == nullptr) {
        zc_ok = false;
        load_error = "zero-copy: hipHostRegister/GetDevicePointer failed";
        break;
      }
      ZeroCopyMap m;
      m.host = region.data;
      m.device = dev;
      m.handle = base;
      m.size = region.size;
      model_owner->zc_maps_.push_back(m);
    }
    if (!zc_ok) {
      for (auto it = model_owner->zc_maps_.rbegin();
           it != model_owner->zc_maps_.rend(); ++it) {
        (void)hipHostUnregister(it->handle);
      }
      model_owner->zc_maps_.clear();
      if (error_msg != nullptr)
        *error_msg = "Failed to set up gptoss zero-copy weights: " + load_error;
      return nullptr;
    }
  }
  if (!UploadWeights(*model_owner->weights_, model_owner->device_allocations_,
                     model_owner->zc_maps_, &load_error)) {
    if (error_msg != nullptr)
      *error_msg = "Failed to mirror gptoss weights to device: " + load_error;
    return nullptr;
  }
  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*model_owner->reader_,
                                                  &load_error);
  if (tokenizer == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "Failed to create gptoss tokenizer: " + load_error;
    return nullptr;
  }
  model_owner->tokenizer_ = std::move(tokenizer);
  // rocBLAS handle for batched-GEMM attention (best effort; null disables).
  hipblasHandle_t blas_handle = nullptr;
  if (hipblasCreate(&blas_handle) == HIPBLAS_STATUS_SUCCESS) {
    model_owner->blas_handle_ = blas_handle;
  }
  return model_owner;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text,
                                           bool add_bos) const {
  tokenization::TokenizerOptions opts;
  opts.add_bos = add_bos;
  opts.parse_special_tokens = true;
  const auto ids = tokenizer_->Encode(text, opts);
  std::vector<std::int32_t> out(ids.begin(), ids.end());
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids(tokens.begin(), tokens.end());
  return tokenizer_->Decode(ids);
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  return tokenizer_->IsStopToken(static_cast<tokenization::TokenId>(token)) ||
         token == EosToken();
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::string Model::ModelName() const { return "gptoss"; }

std::size_t Model::ResidentBytes() const noexcept {
  std::size_t total = 0;
  auto add = [&](const TensorRef& t) { total += t.size_bytes; };
  add(weights_->token_embd);
  add(weights_->output_norm);
  add(weights_->output);
  for (const auto& l : weights_->layers) {
    add(l.attn_norm);
    add(l.wq);
    add(l.wk);
    add(l.wv);
    add(l.wq_b);
    add(l.wk_b);
    add(l.wv_b);
    add(l.wo);
    add(l.wo_b);
    add(l.attn_sinks);
    add(l.post_norm);
    add(l.router);
    add(l.router_b);
    add(l.gate_b);
    add(l.up_b);
    add(l.down_b);
    add(l.gate_up_exps);
    add(l.down_exps);
  }
  return total;
}

Session::Session(std::shared_ptr<Model> model)
    : model_(std::move(model)), impl_(std::make_unique<Impl>()) {}

Session::~Session() = default;
std::unique_ptr<Session> Model::CreateSession(std::string* error_msg) {
  auto session = std::unique_ptr<Session>(new Session(shared_from_this()));
  std::string error;
  if (!session->impl_->Ensure(*weights_, options_.max_context, &error)) {
    if (error_msg != nullptr)
      *error_msg = error;
    return nullptr;
  }
  const auto& w = *weights_;
  auto& impl = *session->impl_;
  const bool use_blocked = options_.kv_cache_quant == "q8";
  const std::uint32_t k_bb = options_.kv_key_4bit.value_or(false) ? 18U : 34U;
  const std::uint32_t v_bb = options_.kv_value_4bit.value_or(false) ? 18U : 34U;
  impl.buffers.kv_k.assign(w.config.num_layers, nullptr);
  impl.buffers.kv_v.assign(w.config.num_layers, nullptr);
  impl.buffers.kv_bk.assign(w.config.num_layers, nullptr);
  impl.buffers.kv_bv.assign(w.config.num_layers, nullptr);
  const std::uint32_t kvdim =
      w.config.num_kv_heads * w.config.head_dim;
  for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
    if (use_blocked) {
      const std::uint32_t row_bytes_k =
          (w.config.head_dim / 32) * k_bb * w.config.num_kv_heads;
      const std::uint32_t row_bytes_v =
          (w.config.head_dim / 32) * v_bb * w.config.num_kv_heads;
      const std::size_t bytes_k =
          static_cast<std::size_t>(options_.max_context) * row_bytes_k;
      const std::size_t bytes_v =
          static_cast<std::size_t>(options_.max_context) * row_bytes_v;
      auto* kb = impl.buffers.Alloc<std::uint8_t>(bytes_k, &error);
      auto* vb = impl.buffers.Alloc<std::uint8_t>(bytes_v, &error);
      // F16 staging for the dequant-then-attend read path.
      const std::size_t felems =
          static_cast<std::size_t>(options_.max_context) * kvdim;
      auto* kk = impl.buffers.Alloc<__half>(felems, &error);
      auto* vv = impl.buffers.Alloc<__half>(felems, &error);
      if (kb == nullptr || vb == nullptr || kk == nullptr || vv == nullptr) {
        if (error_msg != nullptr)
          *error_msg = "blocked KV cache allocation failed (layer " +
                       std::to_string(il) + ")";
        return nullptr;
      }
      (void)hipMemset(kb, 0, bytes_k);
      (void)hipMemset(vb, 0, bytes_v);
      impl.buffers.kv_bk[il] = kb;
      impl.buffers.kv_bv[il] = vb;
      impl.buffers.kv_k[il] = kk;
      impl.buffers.kv_v[il] = vv;
      continue;
    }
    const std::size_t elems =
        static_cast<std::size_t>(options_.max_context) * kvdim;
    auto* kk = impl.buffers.Alloc<__half>(elems, &error);
    auto* vv = impl.buffers.Alloc<__half>(elems, &error);
    if (kk == nullptr || vv == nullptr) {
      if (error_msg != nullptr)
        *error_msg = "KV cache allocation failed (layer " +
                     std::to_string(il) + ")";
      return nullptr;
    }
    (void)hipMemset(kk, 0, elems * sizeof(__half));
    (void)hipMemset(vv, 0, elems * sizeof(__half));
    impl.buffers.kv_k[il] = kk;
    impl.buffers.kv_v[il] = vv;
  }
  return session;
}

void Session::ForwardLayer(Session& s, std::uint32_t il, std::uint32_t n,
                           std::uint32_t start_pos, hipStream_t stream) {
  namespace gemm = core::compute::gemm;
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t qdim = c.num_heads * d;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  const std::uint32_t nex = c.num_experts;
  const std::uint32_t used = c.experts_used;
  const std::uint32_t ff = c.expert_ff;
  const auto& l = w.layers[il];
  auto& impl = *s.impl_;
  const bool use_blocked = s.model_->options_.kv_cache_quant == "q8";
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(d));
  const std::uint32_t window = c.LayerWindow(il);

  float* hidden_buf = impl.hidden;
  // Attention block.
  TimingEnsure();
  TimingMark(LayerSection::kQkv);
  kernels::RmsNorm(hidden_buf,
                   static_cast<const float*>(l.attn_norm.device),
                   impl.normed, n, hidden, c.rms_eps, stream);
  // Fused QKV narrow decode: one prequant + one launch for wq/wk/wv when the
  // narrow-QKV contract holds (decode, all-Q8_0, shared activation row and
  // K). GPTOSS_NO_FUSED forces the three legacy GptossGemm calls for A/B.
  const bool no_fused = std::getenv("GPTOSS_NO_FUSED") != nullptr;
  const bool no_fused_qkv =
      no_fused || std::getenv("GPTOSS_NO_FUSED_QKV") != nullptr;
  const bool no_fused_moe =
      no_fused || std::getenv("GPTOSS_NO_FUSED_MOE") != nullptr;
  const bool no_fused_router =
      no_fused || std::getenv("GPTOSS_NO_FUSED_ROUTER") != nullptr;
  const bool no_fused_wo =
      no_fused || std::getenv("GPTOSS_NO_FUSED_WO") != nullptr;
  // Native-bit single-token decode (see LayerWeights::wq_n): Q5_0 q/k with the
  // bias folded in, Q8_0 v, one shared activation prequant.
  const bool no_native = std::getenv("GPTOSS_NO_NATIVE") != nullptr;
  bool qkv_native = false;
  if (n == 1 && !no_native && l.wq_n.device != nullptr &&
      l.wk_n.device != nullptr && l.wv.type == core::GgmlType::kQ8_0 &&
      gemm::PrequantizeQ8_1(impl.normed, impl.preq_scratch, 1, hidden,
                            stream) == 0) {
    const void* wvd = l.wv.device != nullptr ? l.wv.device : l.wv.data;
    qkv_native =
        gemm::LaunchNarrowQ50Planar(
            l.wq_n.device, impl.preq_scratch, impl.qbuf,
            static_cast<const float*>(l.wq_b.device), hidden, qdim, stream) &&
        gemm::LaunchNarrowQ50Planar(
            l.wk_n.device, impl.preq_scratch, impl.kbuf,
            static_cast<const float*>(l.wk_b.device), hidden, kvdim, stream) &&
        gemm::LaunchNarrowQ80Decode(
            wvd, impl.preq_scratch, impl.vbuf, hidden, kvdim, 1,
            gemm::NarrowQ80PrequantStrideBlocks(hidden), stream);
  }
  bool qkv_done = qkv_native;
  if (!qkv_done && !no_fused_qkv &&
      gemm::DecideNarrowQkvPrequantRoute(
          l.wq.type == core::GgmlType::kQ8_0 &&
              l.wk.type == core::GgmlType::kQ8_0 &&
              l.wv.type == core::GgmlType::kQ8_0,
          n, hidden, qdim, kvdim) ==
          gemm::NarrowDecodeRoute::kNarrowQ80Prequant) {
    const void* wqd = l.wq.device != nullptr ? l.wq.device : l.wq.data;
    const void* wkd = l.wk.device != nullptr ? l.wk.device : l.wk.data;
    const void* wvd = l.wv.device != nullptr ? l.wv.device : l.wv.data;
    if (gemm::PrequantizeQ8_1(impl.normed, impl.preq_scratch, n, hidden,
                              stream) == 0) {
      qkv_done = gemm::LaunchNarrowQ80QkvDecode(
          wqd, wkd, wvd, impl.preq_scratch, impl.qbuf, impl.kbuf, impl.vbuf,
          hidden, qdim, kvdim, n,
          gemm::NarrowQ80PrequantStrideBlocks(hidden), stream);
    }
  }
  if (!qkv_done) {
    GptossGemm(l.wq, impl.normed, impl.x16, impl.qbuf, n, qdim, hidden, stream,
               impl.preq_scratch, impl.preq_bytes);
    GptossGemm(l.wk, impl.normed, impl.x16, impl.kbuf, n, kvdim, hidden, stream,
               impl.preq_scratch, impl.preq_bytes);
    GptossGemm(l.wv, impl.normed, impl.x16, impl.vbuf, n, kvdim, hidden, stream,
               impl.preq_scratch, impl.preq_bytes);
  }
  // Q/K/V biases: llama.cpp adds wq_b/wk_b/wv_b right after projection,
  // before RoPE; the artifact carries them as F32.
  if (!qkv_native) {  // the native path folds the q/k bias into its kernel
    kernels::AddRowBias(impl.qbuf, static_cast<const float*>(l.wq_b.device), n,
                        qdim, stream);
    kernels::AddRowBias(impl.kbuf, static_cast<const float*>(l.wk_b.device), n,
                        kvdim, stream);
  }
  kernels::AddRowBias(impl.vbuf, static_cast<const float*>(l.wv_b.device), n,
                      kvdim, stream);
  TimingMark(LayerSection::kRopeKv);
  kernels::RopeYarn(impl.qbuf, n, c.num_heads, d, start_pos, c.rope_theta,
                    c.yarn.low, c.yarn.high, c.yarn.inv_factor, c.yarn.mscale,
                    stream);
  kernels::RopeYarn(impl.kbuf, n, c.num_kv_heads, d, start_pos, c.rope_theta,
                    c.yarn.low, c.yarn.high, c.yarn.inv_factor, c.yarn.mscale,
                    stream);
  TimingMark(LayerSection::kAttn);
  if (use_blocked) {
    namespace blocked = core::compute::blocked_kv;
    const bool k4 = s.model_->options_.kv_key_4bit.value_or(false);
    const bool v4 = s.model_->options_.kv_value_4bit.value_or(false);
    const std::uint32_t k_bb = k4 ? 18U : 34U;
    const std::uint32_t v_bb = v4 ? 18U : 34U;
    const float k_range = k4 ? 7.0F : 127.0F;
    const float v_range = v4 ? 7.0F : 127.0F;
    (void)blocked::QuantizeKvRows(
        impl.kbuf, kvdim, d, impl.buffers.kv_bk[il], kvdim,
        c.num_kv_heads, d, n, blocked::KvCodec::kQ8, k_range, k_bb,
        impl.d_pos, stream);
    (void)blocked::QuantizeKvRows(
        impl.vbuf, kvdim, d, impl.buffers.kv_bv[il], kvdim,
        c.num_kv_heads, d, n, blocked::KvCodec::kQ8, v_range, v_bb,
        impl.d_pos, stream);
    // Dispatcher consult: d == 64 has no blocked-read kernel (the scalar
    // direct read serves 128/256 only) and the sink/window math is
    // model-local, so every call routes kLegacy here. The consult runs
    // anyway (env-gated diag) so the contract evaluation is explicit, and
    // the shared blocked store is dequantized into F16 staging for the
    // exact local kernel.
    if (getenv("GPTOSS_ATTN_DIAG") != nullptr && il == 0) {
      namespace attn_disp = core::compute::attention_dispatcher;
      attn_disp::AttentionDispatchInput in;
      in.q_len = n;
      in.kv_len = start_pos + n;
      in.head_dim = d;
      in.heads = c.num_heads;
      in.kv_heads = c.num_kv_heads;
      in.k_codec = k4 ? attn_disp::DispatchCodec::kQ4 : attn_disp::DispatchCodec::kQ8;
      in.v_codec = v4 ? attn_disp::DispatchCodec::kQ4 : attn_disp::DispatchCodec::kQ8;
      in.window = 0;
      const auto route = attn_disp::RouteAttention(
          in, attn_disp::AttentionDispatchPolicy::WithEnvDefaults());
      std::fprintf(stderr, "[gptoss] q8 attn route: %s\n",
                   attn_disp::AttentionRouteName(route));
    }
    const std::uint32_t kv_len = start_pos + n;
    // Direct row-chunk Split-K currently handles 34-byte Q8 blocks only;
    // 4-bit K/V modes dequantize into the F16 staging path below.
    const bool direct_done =
        n == 1 && d == 64 && !k4 && !v4 && getenv("GPTOSS_NO_Q8_DIRECT") == nullptr &&
        core::compute::blocked_splitk::AttentionBlockedSinkRowChunk<core::compute::blocked_splitk::KvCodecQ8, 64>(
            impl.qbuf, impl.buffers.kv_bk[il], impl.buffers.kv_bv[il], static_cast<const float*>(l.attn_sinks.device),
            impl.attn_out, n, start_pos, c.num_heads, c.num_kv_heads, d, window, stream, score_scale, impl.flash_partials,
            impl.flash_partials_bytes, 128);
    if (!direct_done)
    (void)blocked::DequantizeKvRows(
        impl.buffers.kv_bk[il], impl.buffers.kv_k[il],
        impl.buffers.kv_bv[il], impl.buffers.kv_v[il],
        kv_len * c.num_kv_heads, d, k_bb, v_bb, blocked::KvCodec::kQ8, stream);
    // The dequantized staging is plain F16 KV, so decode can ride the shared
    // split-K flash-sink kernel (the scalar AttentionF16Sink scans every key
    // serially: ~70 us/layer even at short context).
    const bool wmma_done =
        n >= 16 && d == 64 && getenv("GPTOSS_NO_FLASH") == nullptr && getenv("GPTOSS_NO_WMMA_PREFILL") == nullptr &&
        core::compute::flash_wmma_gqa::IsFlashWmmaSupported(c.num_heads, c.num_kv_heads, d) &&
        core::compute::flash_wmma_gqa::FlashWmmaPrefill(
            impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
            static_cast<const float*>(l.attn_sinks.device), impl.attn_out, n, start_pos, c.num_heads, c.num_kv_heads, d,
            window, score_scale, stream);
    if (!direct_done && !wmma_done && !(n == 1 && d == 64 && getenv("GPTOSS_NO_FLASH") == nullptr &&
          core::compute::flash_sink::FlashSinkDecodeKernelSingleton().Decode({
              impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
              static_cast<const float*>(l.attn_sinks.device), impl.attn_out, n,
              start_pos, start_pos + n, c.num_heads, c.num_kv_heads, d, window,
              score_scale, stream, impl.flash_partials,
              impl.flash_partials_bytes}))) {
      kernels::AttentionF16Sink(
          impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
          static_cast<const float*>(l.attn_sinks.device), impl.attn_out, n,
          start_pos, c.num_heads, c.num_kv_heads, d, window, stream,
          score_scale);
    }
  } else {
    kernels::StoreKvF16(impl.kbuf, impl.buffers.kv_k[il], n, kvdim,
                        start_pos, stream);
    kernels::StoreKvF16(impl.vbuf, impl.buffers.kv_v[il], n, kvdim,
                        start_pos, stream);
    // F16 KV: shared flash-sink (tiled prefill / split-K decode) when the
    // d == 64 contract holds; GPTOSS_NO_FLASH forces the local kernel.
    // kv_len is start_pos + n (caches hold exactly the valid prefix).
    namespace flash = core::compute::flash_sink;
    namespace blas = core::compute::flash_blas;
    bool flashed = false;
    // Tensor-core flash prefill (sinks + window): the rocBLAS-batched route below spends ~60% of 8K prefill here.
    if (n >= 16 && d == 64 && getenv("GPTOSS_NO_FLASH") == nullptr && getenv("GPTOSS_NO_WMMA_PREFILL") == nullptr &&
        core::compute::flash_wmma_gqa::IsFlashWmmaSupported(c.num_heads, c.num_kv_heads, d)) {
      flashed = core::compute::flash_wmma_gqa::FlashWmmaPrefill(
          impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il], static_cast<const float*>(l.attn_sinks.device),
          impl.attn_out, n, start_pos, c.num_heads, c.num_kv_heads, d, window, score_scale, stream);
    }
    if (!flashed && d == 64 && getenv("GPTOSS_NO_FLASH") == nullptr) {
      if (n == 1) {
        flashed = flash::FlashSinkDecodeKernelSingleton().Decode({
            impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
            static_cast<const float*>(l.attn_sinks.device), impl.attn_out, n,
            start_pos, start_pos + n, c.num_heads, c.num_kv_heads, d, window,
            score_scale, stream, impl.flash_partials,
            impl.flash_partials_bytes});
      } else if (s.model_->blas_handle_ != nullptr &&
                 getenv("GPTOSS_NO_BLAS") == nullptr) {
        flashed = blas::FlashBlasPrefill(
            impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
            static_cast<const float*>(l.attn_sinks.device), impl.attn_out, n,
            start_pos, start_pos + n, c.num_heads, c.num_kv_heads, d, window,
            score_scale, stream, s.model_->blas_handle_,
            impl.flash_blas_scratch, impl.flash_blas_bytes);
      }
      if (!flashed && n > 1) {
        // Fallback: naive single-query kernel (proven bitwise vs legacy).
        flashed = flash::FlashSinkPrefill(
            impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
            static_cast<const float*>(l.attn_sinks.device), impl.attn_out, n,
            start_pos, start_pos + n, c.num_heads, c.num_kv_heads, d, window,
            score_scale, stream);
      }
    }
    if (!flashed) {
      kernels::AttentionF16Sink(
          impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
          static_cast<const float*>(l.attn_sinks.device), impl.attn_out, n,
          start_pos, c.num_heads, c.num_kv_heads, d, window, stream,
          score_scale);
    }
  }
  TimingMark(LayerSection::kWo);
  // Fused wo narrow decode: prequant + GEMV + wo bias + residual add in one
  // core launch (bitwise-identical store order). Falls back to the
  // three-launch sequence out of contract or under GPTOSS_NO_FUSED.
  bool wo_done = false;
  if (n == 1 && !no_native && l.wo_n.device != nullptr &&
      gemm::PrequantizeQ8_1(impl.attn_out, impl.preq_scratch, 1, qdim,
                            stream) == 0) {
    // Native Q4_K wo: dot + bias added into the residual stream.
    wo_done = gemm::LaunchNarrowQ4KRowAdd(
        l.wo_n.device, impl.preq_scratch,
        static_cast<const float*>(l.wo_b.device), hidden_buf, qdim, hidden,
        stream);
  }
  if (!wo_done && !no_fused_wo &&
      gemm::DecideNarrowDecodePrequantRoute(
          l.wo.type == core::GgmlType::kQ8_0, /*gated=*/false, n, qdim,
          hidden) == gemm::NarrowDecodeRoute::kNarrowQ80Prequant) {
    const void* wod = l.wo.device != nullptr ? l.wo.device : l.wo.data;
    wo_done = gemm::LaunchNarrowQ80PrequantRowAdd(
        wod, impl.attn_out,
        static_cast<const float*>(l.wo_b.device), hidden_buf, qdim, hidden, n,
        impl.preq_scratch, impl.preq_bytes, stream);
  }
  if (!wo_done) {
    GptossGemm(l.wo, impl.attn_out, impl.x16, impl.ffn_out, n, hidden, qdim,
               stream, impl.preq_scratch, impl.preq_bytes);
    // Attention output bias (gpt-oss wo_b) then residual add.
    kernels::AddRowBias(impl.ffn_out, static_cast<const float*>(l.wo_b.device),
                        n, hidden, stream);
    kernels::ResidualAdd(impl.ffn_out, hidden_buf,
                         static_cast<std::size_t>(n) * hidden, stream);
  }

  // MoE block: post-attention norm, router, shared vec MoE.
  TimingMark(LayerSection::kRouter);
  kernels::RmsNorm(hidden_buf,
                   static_cast<const float*>(l.post_norm.device),
                   impl.normed, n, hidden, c.rms_eps, stream);
  // Router GEMM (F32): shared SmallGemm narrow projection covers any n in
  // one launch; bias folded in after. GPTOSS_NO_FUSED(_ROUTER) keeps the
  // legacy wave32 GemvBatched path for A/B.
  if (!no_fused_router) {
    gemm::fn_compat::SmallGemm(l.router.device, 0, impl.normed,
                               impl.router_logits, n, nex, hidden, stream);
  } else {
    for (std::uint32_t off = 0; off < n; off += 8) {
      const std::uint32_t nr = std::min<std::uint32_t>(8, n - off);
      gemm::GemvBatched(l.router.device, static_cast<int>(l.router.type),
                        l.router.RowBytes(), hidden,
                        impl.normed + static_cast<std::size_t>(off) * hidden,
                        impl.router_logits + static_cast<std::size_t>(off) * nex,
                        nr, nex, 0.0F, stream);
    }
  }
  kernels::AddRowBias(impl.router_logits,
                      static_cast<const float*>(l.router_b.device), n, nex,
                      stream);
  gemm::RouterTopK(impl.router_logits, nex, impl.expert_ids,
                   impl.expert_weights, n, nex, used, stream);
  TimingMark(LayerSection::kMoe);
  const std::uint32_t slots = n * used;
  const void* gu_dev = l.gate_up_exps.device != nullptr
                           ? l.gate_up_exps.device
                           : l.gate_up_exps.data;
  const void* dn_dev = l.down_exps.device != nullptr
                           ? l.down_exps.device
                           : l.down_exps.data;
  const std::uint64_t gu_stride =
      static_cast<std::uint64_t>(2) * ff * l.gate_up_exps.RowBytes();
  const std::uint64_t dn_stride =
      static_cast<std::uint64_t>(hidden) * l.down_exps.RowBytes();
  // Fused MoE decode (core, two launches): gate+up GEMV + SwiGLU-OAI in one
  // wave-per-row kernel, down GEMV + bias + weighted epilogue in a second.
  // Takes precedence over the routed/vec sequence when the fused-MXFP4
  // contract holds; GPTOSS_NO_FUSED forces the legacy sequence for A/B.
  bool moe_done = false;
  if (!no_fused_moe &&
      gemm::DecideMoeDecodeFusedRoute(
          gu_dev != nullptr && dn_dev != nullptr &&
              l.gate_up_exps.type == core::GgmlType::kMXFP4 &&
              l.down_exps.type == core::GgmlType::kMXFP4,
          n, used, ff, hidden) == gemm::MoeDecodeFusedRoute::kFusedMxfp4) {
    moe_done =
        gemm::MoeDecodeGateUpActMxfp4(
            gu_dev, l.gate_up_exps.RowBytes(), gu_stride, impl.normed,
            impl.expert_ids,
            static_cast<const float*>(l.gate_b.device),
            static_cast<const float*>(l.up_b.device), impl.moe_act, slots,
            used, ff, hidden, stream) &&
        gemm::MoeDecodeDownEpiMxfp4(
            dn_dev, l.down_exps.RowBytes(), dn_stride, impl.moe_act,
            impl.expert_ids, impl.expert_weights,
            static_cast<const float*>(l.down_b.device), impl.ffn_out, n,
            used, hidden, ff, stream);
  }
  // Prefill AND decode MoE ride the shared compact routed GEMM over the
  // native MXFP4 slabs (one grouped GEMM per projection instead of one
  // GEMV per slot); any contract rejection falls back to the vec path.
  // GPTOSS_NO_ROUTED forces the vec path for A/B comparisons.
  std::uint32_t tile_rows = 64;
  if (const char* tr_env = getenv("GPTOSS_MOE_TILE")) {
    const unsigned long v = std::strtoul(tr_env, nullptr, 10);
    if (v == 16ul || v == 48ul || v == 64ul)
      tile_rows = static_cast<std::uint32_t>(v);
  }
  const bool native_mxfp4 = l.gate_up_exps.type == core::GgmlType::kMXFP4 && l.down_exps.type == core::GgmlType::kMXFP4;
  // Expert formats other than MXFP4 (Q4_0 / Q8_0 / Q5_1 / Q4_K / Q5_K) decode through the core lane-geometry MoE
  // (RowDot<F>::LaneDot, SwiGLU-OAI + biases) and prefill through the routed GEMM keyed on the tensor type.
  const auto weight_type = [](core::GgmlType t) {
    return t == core::GgmlType::kMXFP4 ? gemm::WeightType::kMXFP4
                                       : static_cast<gemm::WeightType>(static_cast<std::uint32_t>(t));
  };
  bool wave_done = false;
  const auto run_wave = [&]() {
    return gemm::LaunchMoeWaveGateUp(gu_dev, static_cast<gemm::WeightType>(static_cast<std::uint32_t>(l.gate_up_exps.type)),
                                     l.gate_up_exps.RowBytes(), gu_stride, impl.normed, impl.expert_ids, impl.moe_act,
                                     slots, used, ff, hidden, gemm::MoeGateAct::kSwigluOaiBias, stream,
                                     static_cast<const float*>(l.gate_b.device), static_cast<const float*>(l.up_b.device)) &&
           gemm::LaunchMoeWaveDown(dn_dev, static_cast<gemm::WeightType>(static_cast<std::uint32_t>(l.down_exps.type)),
                                   l.down_exps.RowBytes(), dn_stride, impl.moe_act, impl.expert_ids, impl.moe_down, slots,
                                   hidden, ff, stream);
  };
  if (!native_mxfp4 && !moe_done && n <= 8 && gu_dev != nullptr && dn_dev != nullptr) wave_done = run_wave();
  bool routed = getenv("GPTOSS_NO_ROUTED") == nullptr && !moe_done && !wave_done &&
                impl.routed_gateup != nullptr && gu_dev != nullptr &&
                dn_dev != nullptr;
  if (routed) {
    // F16 staging reuses x16 (chunk x max_k, max_k >= hidden); the dense
    // projections above are done with it.
    kernels::F32ToF16(impl.normed, impl.x16,
                      static_cast<std::size_t>(n) * hidden, stream);
    gemm::ExpertCounts(impl.expert_ids, impl.routed_counts, n, nex, used,
                       stream);
    gemm::RoutedCompact(impl.expert_ids, impl.routed_counts,
                        impl.routed_bounds, impl.routed_cursors,
                        impl.routed_rows_token, impl.routed_rows_slot, n, used,
                        nex, stream);
    // One (expert | tile<<16) entry per bucket tile (host loop over the
      // compact bounds, same contract as the gemma4 Q4-direct path).
      if (hipMemcpy(impl.routed_bounds_host.data(), impl.routed_bounds,
                  static_cast<std::size_t>(nex + 1) * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost) != hipSuccess) {
        routed = false;
      } else {
        auto& tiles_host = impl.routed_tiles_host;
        tiles_host.clear();
        auto& expert_host = impl.routed_expert_host;
        for (std::uint32_t e = 0; e < nex; ++e) {
          const std::uint32_t row_begin = static_cast<std::uint32_t>(
              impl.routed_bounds_host[e]);
          const std::uint32_t rows_e = static_cast<std::uint32_t>(
              impl.routed_bounds_host[e + 1]) - row_begin;
          const std::uint32_t n_e_tiles =
              (rows_e + tile_rows - 1) / tile_rows;
          for (std::uint32_t j = 0; j < n_e_tiles; ++j)
            tiles_host.push_back(static_cast<std::int32_t>(e | (j << 16)));
          for (std::uint32_t r = 0; r < rows_e; ++r)
            expert_host[row_begin + r] = static_cast<std::int32_t>(e);
        }
      const std::uint32_t n_tiles =
          static_cast<std::uint32_t>(tiles_host.size());
      const std::uint32_t q4_rows =
          static_cast<std::uint32_t>(impl.routed_bounds_host[nex]);
      if (n_tiles == 0 || q4_rows == 0) {
        routed = false;
      } else if (hipMemcpyAsync(impl.routed_tiles, tiles_host.data(),
                                static_cast<std::size_t>(n_tiles) *
                                    sizeof(std::int32_t),
                                hipMemcpyHostToDevice,
                                stream) != hipSuccess ||
                 hipMemcpyAsync(impl.routed_rows_expert,
                                expert_host.data(),
                                static_cast<std::size_t>(q4_rows) *
                                    sizeof(std::int32_t),
                                hipMemcpyHostToDevice,
                                stream) != hipSuccess) {
        routed = false;
      } else {
        routed = gemm::RoutedF16Gemm(
            gu_dev, weight_type(l.gate_up_exps.type), impl.x16, impl.routed_tiles,
            n_tiles, tile_rows, impl.routed_bounds, impl.routed_rows_token,
            impl.routed_identity, nullptr, impl.routed_gateup, nullptr,
            static_cast<std::size_t>(2) * ff, hidden, stream);
          if (routed) {
            kernels::MoeCompactSplitBiasAct(
                impl.routed_gateup, impl.routed_rows_token,
                impl.routed_rows_expert,
                static_cast<const float*>(l.gate_b.device),
                static_cast<const float*>(l.up_b.device), impl.routed_act,
                q4_rows, ff, stream);
            routed = gemm::RoutedF16Gemm(
                dn_dev, weight_type(l.down_exps.type), impl.routed_act,
                impl.routed_tiles, n_tiles, tile_rows, impl.routed_bounds,
                impl.routed_identity, impl.routed_rows_slot, nullptr,
                impl.moe_down, nullptr, hidden, ff, stream);
          }
      }
    }
  }
  if (!moe_done && !routed && !wave_done) {
    if (native_mxfp4) {
      gemm::MoeVecGateUpMxfp4(gu_dev, l.gate_up_exps.RowBytes(), gu_stride,
                         impl.normed, impl.expert_ids, impl.moe_gate,
                         impl.moe_up, slots, used, ff, hidden, stream);
      kernels::SwigluOaiBias(impl.moe_gate, impl.moe_up, impl.expert_ids,
                             static_cast<const float*>(l.gate_b.device),
                             static_cast<const float*>(l.up_b.device),
                             impl.moe_act, slots, ff, stream);
      gemm::GemvQSlotMxfp4(dn_dev, l.down_exps.RowBytes(), dn_stride,
                      impl.moe_act, impl.expert_ids, impl.moe_down, slots,
                      hidden, ff, stream);
    } else if (!run_wave()) {
      std::fprintf(stderr, "[gptoss] layer %u: no MoE kernel serves expert type %s\n", il,
                   std::string(core::ToString(l.gate_up_exps.type)).c_str());
    }
  }
  if (!moe_done) {
    kernels::DownBiasAdd(impl.moe_down, impl.expert_ids,
                         static_cast<const float*>(l.down_b.device), slots,
                         hidden, stream);
    gemm::MoeSlotEpilogueOverwrite(
        impl.moe_down, impl.expert_ids, impl.expert_weights,
        /*dscale=*/nullptr, impl.ffn_out, n, used, hidden, stream);
  }
  TimingMark(LayerSection::kTail);
  kernels::ResidualAdd(impl.ffn_out, hidden_buf,
                       static_cast<std::size_t>(n) * hidden, stream);
  TimingMark(LayerSection::kFinish);  // layer-end edge ev[6] -> ev[7]
  TimingEndLayer(n);
}
void Session::ForwardFinish(Session& s, std::uint32_t n,
                            std::uint32_t start_pos, hipStream_t stream) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  auto& impl = *s.impl_;
  TimingEnsure();
  TimingMark(LayerSection::kQkv);
  kernels::RmsNorm(impl.hidden,
                   static_cast<const float*>(w.output_norm.device),
                   impl.normed, n, hidden, c.rms_eps, stream);
  const float* last_row =
      impl.normed + static_cast<std::size_t>(n - 1) * hidden;
  GptossGemm(w.output, last_row, impl.x16, impl.logits, 1, c.vocab_size,
             hidden, stream, impl.preq_scratch, impl.preq_bytes);
  (void)hipMemcpyAsync(impl.host_logits.data(), impl.logits,
                       impl.host_logits.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream);
  impl.length = start_pos + n;
  const auto block = static_cast<std::uint32_t>(kMaxChunk);
  if (start_pos < impl.grid_length)
    impl.grid_length = start_pos / block * block;
  if (start_pos == impl.grid_length && n == block)
    impl.grid_length += block;
  TimingMark(LayerSection::kRopeKv);  // finish delta = ev[0] -> ev[1]
  TimingEndFinish(n);
}

bool Session::Forward(std::span<const std::int32_t> tokens,
                      std::uint32_t start_pos, std::string* error_msg) {
  const auto& w = *model_->weights_;
  const std::uint32_t hidden = w.config.hidden_size;
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > kMaxChunk) {
    if (error_msg != nullptr)
      *error_msg = "gptoss Forward needs 1..256 tokens";
    return false;
  }
  if (start_pos + n > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "gptoss context exhausted";
    return false;
  }
  hipStream_t stream = 0;
  auto& impl = *impl_;
  if (model_->options_.kv_cache_quant == "q8") {
    (void)hipMemcpyAsync(impl.d_pos, &start_pos, sizeof(start_pos),
                         hipMemcpyHostToDevice, stream);
  }
  std::vector<std::int32_t> host_tokens(tokens.begin(), tokens.end());
  (void)hipMemcpyAsync(impl.d_tokens, host_tokens.data(),
                       host_tokens.size() * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, stream);
  kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens,
                 impl.hidden, n, hidden, stream);
  for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
    ForwardLayer(*this, il, n, start_pos, stream);
  }
  ForwardFinish(*this, n, start_pos, stream);
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt,
                   std::string* error_msg) {
  if (prompt.size() > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "prompt exceeds gptoss KV capacity";
    return false;
  }
  impl_->length = 0;
  for (std::size_t off = 0; off < prompt.size(); off += kMaxChunk) {
    const std::size_t len =
        std::min<std::size_t>(kMaxChunk, prompt.size() - off);
    if (!Forward(prompt.subspan(off, len), static_cast<std::uint32_t>(off),
                 error_msg))
      return false;
  }
  (void)hipStreamSynchronize(0);
  return true;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  return Forward({&token, 1}, impl_->length, error_msg);
}

std::size_t Session::MixedChunkEnd(std::size_t offset) {
  const std::size_t k = kMaxChunk;
  return (offset / k + 1) * k;
}

// One layer-synchronous pass over the decode lanes and an optional prefill
// chunk. Every session runs the exact single-session Forward kernels on its
// own buffers (lanes with n == 1, the chunk with n rows), in the same
// per-session order as Forward; only the layer loop is shared, so the
// arithmetic of each session is unchanged. Callers have validated.
bool Session::RunLayerSynchronous(std::span<Session*> lanes,
                                  std::span<const std::int32_t> tokens,
                                  Session* chunk,
                                  std::span<const std::int32_t> chunk_tokens,
                                  std::uint32_t chunk_start) {
  Model& model = lanes.empty() ? *chunk->model_ : *lanes[0]->model_;
  const auto& w = *model.weights_;
  const std::uint32_t hidden = w.config.hidden_size;
  hipStream_t stream = 0;
  const bool q8 = model.options_.kv_cache_quant == "q8";
  std::vector<std::uint32_t> lane_pos(lanes.size());
  const auto stage = [&](Session& s, const std::int32_t* toks,
                         std::uint32_t n, const std::uint32_t* pos) {
    auto& impl = *s.impl_;
    if (q8) {
      (void)hipMemcpyAsync(impl.d_pos, pos, sizeof(*pos),
                           hipMemcpyHostToDevice, stream);
    }
    (void)hipMemcpyAsync(impl.d_tokens, toks, n * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream);
    kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens,
                   impl.hidden, n, hidden, stream);
  };
  // d_pos / d_tokens are per session, so staging every session up front
  // cannot collide; each token/pos source below outlives the final sync.
  std::vector<std::uint32_t> pos_store(lanes.size() + 1);
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    lane_pos[i] = lanes[i]->impl_->length;
    pos_store[i] = lane_pos[i];
    stage(*lanes[i], &tokens[i], 1, &pos_store[i]);
  }
  const std::uint32_t chunk_n = static_cast<std::uint32_t>(chunk_tokens.size());
  if (chunk != nullptr) {
    pos_store[lanes.size()] = chunk_start;
    stage(*chunk, chunk_tokens.data(), chunk_n, &pos_store[lanes.size()]);
  }
  for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
    for (std::size_t i = 0; i < lanes.size(); ++i)
      ForwardLayer(*lanes[i], il, 1, lane_pos[i], stream);
    if (chunk != nullptr) ForwardLayer(*chunk, il, chunk_n, chunk_start, stream);
  }
  for (std::size_t i = 0; i < lanes.size(); ++i)
    ForwardFinish(*lanes[i], 1, lane_pos[i], stream);
  if (chunk != nullptr) ForwardFinish(*chunk, chunk_n, chunk_start, stream);
  (void)hipStreamSynchronize(0);
  return true;
}

bool Session::PrefillBatch(std::span<const ChunkItem> items, std::string* error_msg) {
  const auto fail = [&](const char* m) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = m;
    return false;
  };
  if (items.size() < 2) return fail("gptoss prefill batch needs two chunks");
  Model* model = items[0].session != nullptr ? items[0].session->model_.get() : nullptr;
  if (model == nullptr) return fail("gptoss prefill batch has no session");
  const std::uint32_t vocab = model->weights_->config.vocab_size;
  const std::size_t k = kMaxChunk;
  struct Plan {
    std::uint32_t start;
    std::span<const std::int32_t> tokens;
  };
  std::vector<Plan> plans;
  plans.reserve(items.size());
  for (std::size_t i = 0; i < items.size(); ++i) {
    const ChunkItem& it = items[i];
    if (it.session == nullptr || it.session->model_.get() != model) return fail("gptoss prefill batch model mismatch");
    for (std::size_t j = 0; j < i; ++j)
      if (items[j].session == it.session) return fail("gptoss prefill batch duplicate session");
    const std::size_t size = it.prefix.size();
    if (size == 0 || size > model->options_.max_context) return fail("gptoss chunk prefix exceeds KV capacity");
    // Exactly what Extend runs for this piece: from the retained length (which may sit inside a block after an
    // earlier piece ended at a capture frontier) to the end of that block or the prompt, as one Forward.
    if (it.offset >= size || size > ((it.offset / k) + 1) * k)
      return fail("gptoss chunk does not stay inside one prefill block");
    if (it.offset != 0 && it.session->impl_->length != it.offset)
      return fail("gptoss chunk does not continue the retained prefix");
    const auto toks = it.prefix.subspan(it.offset);
    for (std::int32_t t : toks)
      if (t < 0 || static_cast<std::uint32_t>(t) >= vocab) return fail("gptoss chunk token out of range");
    plans.push_back({static_cast<std::uint32_t>(it.offset), toks});
  }
  const auto& w = *model->weights_;
  const std::uint32_t hidden = w.config.hidden_size;
  hipStream_t stream = 0;
  const bool q8 = model->options_.kv_cache_quant == "q8";
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& impl = *items[i].session->impl_;
    const auto n = static_cast<std::uint32_t>(plans[i].tokens.size());
    if (q8) (void)hipMemcpyAsync(impl.d_pos, &plans[i].start, sizeof(plans[i].start), hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(impl.d_tokens, plans[i].tokens.data(), n * sizeof(std::int32_t), hipMemcpyHostToDevice, stream);
    kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens, impl.hidden, n, hidden, stream);
  }
  // One session after another (layers outermost per session): with no cross-session GEMM stacking yet there is
  // nothing to gain from interleaving layers, and interleaving two prefill sessions measured different logits
  // (shared per-model state between layers), whereas this is bit-identical to Extend.
  for (std::size_t i = 0; i < items.size(); ++i)
    for (std::uint32_t il = 0; il < w.config.num_layers; ++il)
      ForwardLayer(*items[i].session, il, static_cast<std::uint32_t>(plans[i].tokens.size()), plans[i].start, stream);
  for (std::size_t i = 0; i < items.size(); ++i)
    ForwardFinish(*items[i].session, static_cast<std::uint32_t>(plans[i].tokens.size()), plans[i].start, stream);
  (void)hipStreamSynchronize(0);
  return true;
}

bool Session::EvaluateBatch(std::span<Session*> lanes,
                            std::span<const std::int32_t> tokens,
                            std::string* error_msg) {
  return EvaluateBatchWithChunk(lanes, tokens, nullptr, {}, 0, error_msg);
}

bool Session::EvaluateBatchWithChunk(std::span<Session*> lanes,
                                     std::span<const std::int32_t> tokens,
                                     Session* chunk,
                                     std::span<const std::int32_t> chunk_prefix,
                                     std::size_t chunk_offset,
                                     std::string* error_msg) {
  const auto fail = [&](const char* m) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = m;
    return false;
  };
  if (lanes.empty() || lanes.size() != tokens.size())
    return fail("gptoss batch needs one token per lane");
  Model* model = lanes[0]->model_.get();
  const std::uint32_t vocab = model->weights_->config.vocab_size;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    Session* s = lanes[i];
    if (s == nullptr || s->model_.get() != model)
      return fail("gptoss batch lanes must share the model");
    if (s == chunk) return fail("gptoss batch chunk session is also a lane");
    for (std::size_t j = 0; j < i; ++j)
      if (lanes[j] == s) return fail("gptoss batch has a duplicate lane");
    if (s->impl_->length + 1 > model->options_.max_context)
      return fail("gptoss context exhausted");
    if (tokens[i] < 0 || static_cast<std::uint32_t>(tokens[i]) >= vocab)
      return fail("gptoss batch token out of range");
  }
  std::uint32_t chunk_start = 0;
  std::span<const std::int32_t> chunk_tokens;
  if (chunk != nullptr) {
    if (chunk->model_.get() != model)
      return fail("gptoss chunk session must share the model");
    const std::size_t size = chunk_prefix.size();
    const std::size_t k = kMaxChunk;
    if (size == 0 || size > model->options_.max_context)
      return fail("gptoss chunk prefix exceeds KV capacity");
    const std::size_t block_start = ((size - 1) / k) * k;
    if (block_start > chunk_offset || chunk_offset >= size)
      return fail("gptoss chunk does not stay inside one prefill block");
    // Rows below block_start must already be in the KV (a fresh or reset
    // session has nothing there; Sync would re-run from 0).
    if (block_start > 0 && chunk->impl_->length < block_start)
      return fail("gptoss chunk does not continue the prefilled prefix");
    chunk_start = static_cast<std::uint32_t>(block_start);
    chunk_tokens = chunk_prefix.subspan(block_start);
    for (std::int32_t t : chunk_tokens)
      if (t < 0 || static_cast<std::uint32_t>(t) >= vocab)
        return fail("gptoss chunk token out of range");
  }
  return RunLayerSynchronous(lanes, tokens, chunk, chunk_tokens, chunk_start);
}

std::span<const float> Session::Logits() const noexcept {
  return impl_->host_logits;
}

std::uint32_t Session::Length() const noexcept { return impl_->length; }

void Session::RollbackToGrid() noexcept {
  impl_->length = std::min(impl_->length, impl_->grid_length);
}

bool Session::RollbackTo(std::size_t length, std::string* error_msg) {
  if (length > impl_->length) {
    if (error_msg != nullptr)
      *error_msg = "gptoss rollback target exceeds computed length";
    return false;
  }
  impl_->length = static_cast<std::uint32_t>(length);
  impl_->grid_length =
      std::min(impl_->grid_length,
               static_cast<std::uint32_t>(length / kMaxChunk * kMaxChunk));
  return true;
}

bool Session::Extend(std::span<const std::int32_t> prompt, std::size_t offset, std::string* error_msg) {
  if (offset == 0) return Sync(prompt, error_msg);
  if (prompt.size() > model_->options_.max_context) {
    if (error_msg != nullptr) *error_msg = "prompt exceeds gptoss KV capacity";
    return false;
  }
  if (offset >= prompt.size() || offset != impl_->length) {
    if (error_msg != nullptr) *error_msg = "gptoss Extend does not continue the retained prefix";
    return false;
  }
  for (std::size_t off = offset; off < prompt.size();) {
    const std::size_t end = std::min<std::size_t>(prompt.size(), (off / kMaxChunk + 1) * kMaxChunk);
    if (!Forward(prompt.subspan(off, end - off), static_cast<std::uint32_t>(off), error_msg)) return false;
    off = end;
  }
  (void)hipStreamSynchronize(0);
  return true;
}

std::size_t Session::PrefillTarget(std::size_t reported, std::size_t prompt_size) noexcept {
  if (reported >= prompt_size) return prompt_size;
  return reported / kMaxChunk * kMaxChunk;
}

namespace {

constexpr std::uint32_t kSnapshotMagic = 0x4E53534Fu;  // "OSSN"
constexpr std::uint32_t kSnapshotVersion = 2;
struct SnapshotHeader {
  std::uint32_t magic, version, length, blocked, layers, row_bytes, vocab,
      reserved, grid_length;
};
static_assert(sizeof(SnapshotHeader) == 36);

std::uint32_t SnapKvTag(const ModelOptions& opts) {
  if (opts.kv_cache_quant != "q8") return 0u;
  const bool k4 = opts.kv_key_4bit.value_or(false);
  const bool v4 = opts.kv_value_4bit.value_or(false);
  if (k4 && v4) return 4u;
  if (k4) return 3u;
  if (v4) return 2u;
  return 1u;
}

std::uint32_t KvRowBytesSide(const Config& c, bool blocked, bool is_4bit) {
  return blocked ? (c.head_dim / 32) * (is_4bit ? 18U : 34U) * c.num_kv_heads
                 : static_cast<std::uint32_t>(c.num_kv_heads * c.head_dim * sizeof(__half));
}

bool SnapFail(std::string* error_msg, const char* what) {
  if (error_msg != nullptr) *error_msg = what;
  return false;
}

}  // namespace

std::size_t Session::SnapshotPayloadBytes() const noexcept {
  const auto& impl = *impl_;
  if (impl.length == 0 || impl.host_logits.empty()) return 0;
  const auto& c = model_->weights_->config;
  const bool blocked = model_->options_.kv_cache_quant == "q8";
  const std::uint32_t rb_k = KvRowBytesSide(c, blocked, model_->options_.kv_key_4bit.value_or(false));
  const std::uint32_t rb_v = KvRowBytesSide(c, blocked, model_->options_.kv_value_4bit.value_or(false));
  return sizeof(SnapshotHeader) + impl.host_logits.size() * sizeof(float) +
         static_cast<std::size_t>(c.num_layers) * impl.length * (rb_k + rb_v);
}

bool Session::WriteSnapshot(std::span<std::uint8_t> destination, std::string* error_msg) const {
  const auto& impl = *impl_;
  const std::size_t total = SnapshotPayloadBytes();
  if (total == 0) return SnapFail(error_msg, "session has no computed state to snapshot");
  if (destination.size() != total) return SnapFail(error_msg, "snapshot destination has the wrong size");
  const auto& c = model_->weights_->config;
  const bool blocked = model_->options_.kv_cache_quant == "q8";
  const std::uint32_t rb_k = KvRowBytesSide(c, blocked, model_->options_.kv_key_4bit.value_or(false));
  const std::uint32_t rb_v = KvRowBytesSide(c, blocked, model_->options_.kv_value_4bit.value_or(false));
  const SnapshotHeader header{
      kSnapshotMagic,
      kSnapshotVersion,
      impl.length,
      SnapKvTag(model_->options_),
      c.num_layers,
      rb_k,
      static_cast<std::uint32_t>(impl.host_logits.size()),
      rb_v,
      std::min(impl.grid_length, impl.length)};
  std::uint8_t* out = destination.data();
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  std::memcpy(out, impl.host_logits.data(), impl.host_logits.size() * sizeof(float));
  out += impl.host_logits.size() * sizeof(float);
  const std::size_t bytes_k = static_cast<std::size_t>(impl.length) * rb_k;
  const std::size_t bytes_v = static_cast<std::size_t>(impl.length) * rb_v;
  hip::PinnedCopier copier;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const void* k = blocked ? static_cast<const void*>(impl.buffers.kv_bk[il]) : static_cast<const void*>(impl.buffers.kv_k[il]);
    const void* v = blocked ? static_cast<const void*>(impl.buffers.kv_bv[il]) : static_cast<const void*>(impl.buffers.kv_v[il]);
    if (copier.ToHost(out, k, bytes_k) != hipSuccess)
      return SnapFail(error_msg, "snapshot K copy failed");
    out += bytes_k;
    if (copier.ToHost(out, v, bytes_v) != hipSuccess)
      return SnapFail(error_msg, "snapshot V copy failed");
    out += bytes_v;
  }
  return true;
}

bool Session::RestoreFromPayload(std::span<const std::uint8_t> payload, std::string* error_msg) {
  auto& impl = *impl_;
  const auto& c = model_->weights_->config;
  const bool blocked = model_->options_.kv_cache_quant == "q8";
  const std::uint32_t tag = SnapKvTag(model_->options_);
  const std::uint32_t rb_k = KvRowBytesSide(c, blocked, model_->options_.kv_key_4bit.value_or(false));
  const std::uint32_t rb_v = KvRowBytesSide(c, blocked, model_->options_.kv_value_4bit.value_or(false));
  SnapshotHeader h{};
  if (payload.size() < sizeof(h)) return SnapFail(error_msg, "snapshot payload is truncated");
  std::memcpy(&h, payload.data(), sizeof(h));
  if (h.magic != kSnapshotMagic || h.version != kSnapshotVersion) return SnapFail(error_msg, "snapshot has a bad header");
  if (h.blocked != tag || h.layers != c.num_layers || h.row_bytes != rb_k ||
      (h.reserved != 0 && h.reserved != rb_v))
    return SnapFail(error_msg, "snapshot does not match this model or KV format");
  if (h.length == 0 || h.length > model_->options_.max_context ||
      h.vocab != c.vocab_size || h.grid_length > h.length ||
      h.grid_length % kMaxChunk != 0)
    return SnapFail(error_msg, "snapshot length or vocabulary is out of range");
  const std::size_t bytes_k = static_cast<std::size_t>(h.length) * rb_k;
  const std::size_t bytes_v = static_cast<std::size_t>(h.length) * rb_v;
  const std::size_t expected = sizeof(h) + static_cast<std::size_t>(h.vocab) * sizeof(float) +
                               static_cast<std::size_t>(c.num_layers) * (bytes_k + bytes_v);
  if (payload.size() != expected) return SnapFail(error_msg, "snapshot payload has the wrong size");
  const std::uint8_t* in = payload.data() + sizeof(h);
  std::vector<float> logits(h.vocab);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);
  impl.grid_length = 0;
  impl.length = 0;  // a failed copy must not leave a session that looks valid at its old length
  hip::PinnedCopier copier;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    void* k = blocked ? static_cast<void*>(impl.buffers.kv_bk[il]) : static_cast<void*>(impl.buffers.kv_k[il]);
    void* v = blocked ? static_cast<void*>(impl.buffers.kv_bv[il]) : static_cast<void*>(impl.buffers.kv_v[il]);
    if (copier.ToDevice(k, in, bytes_k) != hipSuccess)
      return SnapFail(error_msg, "restore K copy failed");
    in += bytes_k;
    if (copier.ToDevice(v, in, bytes_v) != hipSuccess)
      return SnapFail(error_msg, "restore V copy failed");
    in += bytes_v;
  }
  impl.host_logits = std::move(logits);
  impl.length = h.length;
  impl.grid_length = h.grid_length;
  return true;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(std::string* error_msg) const {
  const std::size_t total = SnapshotPayloadBytes();
  if (total == 0) {
    (void)SnapFail(error_msg, "session has no computed state to snapshot");
    return nullptr;
  }
  std::unique_ptr<SessionSnapshot> snapshot(new SessionSnapshot());
  snapshot->payload_.resize(total);
  if (!WriteSnapshot(snapshot->payload_, error_msg)) return nullptr;
  snapshot->length_ = impl_->length;
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot, std::string* error_msg) {
  return RestoreFromPayload(snapshot.payload_, error_msg);
}

std::int32_t Session::SampleGreedy() {
  auto& impl = *impl_;
  core::compute::gemm::Argmax(impl.logits, impl.argmax_scratch,
                              impl.argmax_out, 1,
                              model_->weights_->config.vocab_size, 0);
  std::int32_t tok = -1;
  (void)hipMemcpy(&tok, impl.argmax_out, sizeof(tok), hipMemcpyDeviceToHost);
  if (getenv("GPTOSS_DUMP_TOPK") != nullptr) {
    const auto& hl = impl.host_logits;
    std::vector<std::uint32_t> idx(hl.size());
    for (std::uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                        return hl[a] > hl[b];
                      });
    std::fprintf(stderr, "[gptoss] topk:");
    for (int k = 0; k < 10; ++k)
      std::fprintf(stderr, " %u:%.3f", idx[k], hl[idx[k]]);
    std::fprintf(stderr, " greedy=%d\n", tok);
  }
  return tok;
}

}  // namespace mbufo::models::gptoss
