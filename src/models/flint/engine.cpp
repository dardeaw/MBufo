#include "src/models/flint/engine.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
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
#include <vector>

#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/compute/attention/blocked_splitk.hpp"
#include "src/core/compute/attention/flash_sink.hpp"
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/core/quant/parallel.hpp"
#include "src/models/flint/kernels/kernels.hpp"

namespace mbufo::models::flint {
namespace {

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

constexpr std::uint32_t kMaxChunk = 4096;

struct FlintProfiler {
  bool active{false};
  std::uint32_t n{0};
  std::uint32_t pos{0};
  double ms[10]{};  // 0=qkv 1=qkr 2=kv+attn 3=wo 4=shexp 5=router 6=moe_pair 7=lmhead 8=moe_down 9=moe_misc
  hipEvent_t ev[2]{};
  FlintProfiler(bool enable, std::uint32_t tokens, std::uint32_t start_pos)
      : active(enable), n(tokens), pos(start_pos) {
    if (active) {
      (void)hipEventCreate(&ev[0]);
      (void)hipEventCreate(&ev[1]);
    }
  }
  ~FlintProfiler() {
    if (active) {
      (void)hipEventDestroy(ev[0]);
      (void)hipEventDestroy(ev[1]);
    }
  }
  void MarkStart(hipStream_t s) {
    if (active) (void)hipEventRecord(ev[0], s);
  }
  void MarkEnd(int bucket, hipStream_t s) {
    if (!active) return;
    (void)hipEventRecord(ev[1], s);
    (void)hipEventSynchronize(ev[1]);
    float m = 0.0F;
    (void)hipEventElapsedTime(&m, ev[0], ev[1]);
    ms[bucket] += static_cast<double>(m);
  }
  void Report() const {
    if (!active) return;
    double tot = 0.0;
    for (double x : ms) tot += x;
    std::fprintf(
        stderr,
        "[flint-prof] n=%u pos=%u total=%.3fms qkv=%.3f qkr=%.3f attn=%.3f "
        "wo=%.3f shexp=%.3f rtr=%.3f moe=%.3f(pair=%.3f,dn=%.3f,misc=%.3f) lm=%.3f\n",
        n, pos, tot, ms[0], ms[1], ms[2], ms[3], ms[4], ms[5],
        ms[6] + ms[8] + ms[9], ms[6], ms[8], ms[9], ms[7]);
    std::fflush(stderr);
  }
};

bool Check(hipError_t err, std::string* error_msg, const char* what) {
  if (err == hipSuccess) return true;
  if (error_msg != nullptr && error_msg->empty()) {
    *error_msg = std::string("flint HIP failure in ") + what + ": " +
                 hipGetErrorString(err);
  }
  return false;
}

void DropMappedPages(const void* data, std::size_t bytes) noexcept {
  if (data == nullptr || bytes < 4096) return;
  const std::uintptr_t addr = reinterpret_cast<std::uintptr_t>(data);
  const std::uintptr_t start = addr & ~std::uintptr_t(4095);
  const std::size_t len =
      (addr + bytes - start + 4095) & ~std::uintptr_t(4095);
#if !defined(_WIN32)
  (void)madvise(reinterpret_cast<void*>(start), len, MADV_DONTNEED);
#endif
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
            throw std::runtime_error("flint: failed to read mapped GGUF weights");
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
      *error_msg = "flint: failed to read mapped GGUF weights";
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

bool MirrorTensor(TensorRef& t,
                  const std::vector<Model::RegisteredRegion>& regions,
                  std::vector<void*>& owned, std::string* error_msg,
                  const std::shared_ptr<const std::atomic<bool>>& cancel = {}) {
  if (cancel != nullptr && cancel->load(std::memory_order_relaxed)) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = "load cancelled";
    return false;
  }
  if (t.empty()) return true;
  void* mapped_dev = ResolveRegisteredDevice(t.data, regions);
  // Convert F32 router weights (ffn_gate_inp) to F16 on GPU to halve decode BW
  // and skip dequantization in prefill.
  if (t.type == core::GgmlType::kF32 && t.rows == 256 && t.cols == 2048 &&
      t.depth == 1) {
    const std::size_t elems = t.cols * t.rows;
    void* f32_src = mapped_dev;
    void* f32_tmp = nullptr;
    if (f32_src == nullptr) {
      if (!Check(hipMalloc(&f32_tmp, t.size_bytes), error_msg, "rtr tmp alloc") ||
          !Check(hip::UploadHostBytes(f32_tmp, t.data, t.size_bytes), error_msg,
                 "rtr tmp copy")) {
        if (f32_tmp != nullptr) (void)hipFree(f32_tmp);
        return false;
      }
      f32_src = f32_tmp;
    }
    const std::size_t f16_bytes = elems * sizeof(__half);
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, f16_bytes), error_msg, "rtr f16 alloc")) {
      if (f32_tmp != nullptr) (void)hipFree(f32_tmp);
      return false;
    }
    kernels::ConvertF32ToF16(static_cast<const float*>(f32_src),
                             static_cast<__half*>(dev), elems, nullptr);
    if (!Check(hipStreamSynchronize(nullptr), error_msg, "rtr f32->f16")) {
      if (f32_tmp != nullptr) (void)hipFree(f32_tmp);
      (void)hipFree(dev);
      return false;
    }
    if (f32_tmp != nullptr) (void)hipFree(f32_tmp);
    t.device = dev;
    t.type = core::GgmlType::kF16;
    t.size_bytes = f16_bytes;
    owned.push_back(dev);
    return true;
  }
  // Convert Q6_K tensors (e.g. blk.14.ffn_down_exps.weight) to Q8_0 on GPU so
  // LaunchDecodeMoeKQuant and RoutedF16Gemm handle every MoE layer uniformly.
  if (t.type == core::GgmlType::kQ6_K) {
    const std::size_t elems = t.cols * t.rows * t.depth;
    if (elems > 0 && elems % 256 == 0) {
      void* q6k_src = mapped_dev;
      void* q6k_tmp = nullptr;
      if (q6k_src == nullptr) {
        if (!Check(hipMalloc(&q6k_tmp, t.size_bytes), error_msg,
                   "q6k tmp alloc") ||
            !Check(hip::UploadHostBytes(q6k_tmp, t.data, t.size_bytes),
                   error_msg, "q6k tmp copy")) {
          if (q6k_tmp != nullptr) (void)hipFree(q6k_tmp);
          return false;
        }
        q6k_src = q6k_tmp;
      }
      const std::size_t q80_bytes = (elems / 32) * 34;
      void* dev = nullptr;
      if (!Check(hipMalloc(&dev, q80_bytes), error_msg, "q80 expert alloc")) {
        if (q6k_tmp != nullptr) (void)hipFree(q6k_tmp);
        return false;
      }
      kernels::ConvertQ6KToQ80(q6k_src, dev, elems, nullptr);
      if (!Check(hipStreamSynchronize(nullptr), error_msg, "q6k->q80 convert")) {
        if (q6k_tmp != nullptr) (void)hipFree(q6k_tmp);
        (void)hipFree(dev);
        return false;
      }
      if (q6k_tmp != nullptr) (void)hipFree(q6k_tmp);
      t.device = dev;
      t.type = core::GgmlType::kQ8_0;
      t.size_bytes = q80_bytes;
      owned.push_back(dev);
      return true;
    }
  }
  if (mapped_dev != nullptr && t.type != core::GgmlType::kBF16) {
    t.device = mapped_dev;
    return true;
  }

  void* dev = nullptr;
  if (!Check(hipMalloc(&dev, t.size_bytes), error_msg, "weight mirror alloc")) {
    return false;
  }
  {
    constexpr std::size_t kChunkBytes = 32ull << 20;
    hip::PinnedCopier copier(nullptr, kChunkBytes);
    auto* dst = static_cast<std::uint8_t*>(dev);
    const auto* src = static_cast<const std::uint8_t*>(t.data);
    std::size_t off = 0;
    bool cancelled_mid = false;
    while (off < t.size_bytes) {
      if (cancel != nullptr && cancel->load(std::memory_order_relaxed)) {
        cancelled_mid = true;
        break;
      }
      const std::size_t n = std::min<std::size_t>(kChunkBytes, t.size_bytes - off);
      if (!Check(copier.ToDevice(dst + off, src + off, n), error_msg,
                 "weight mirror copy")) {
        (void)hipFree(dev);
        return false;
      }
      off += n;
    }
    if (cancelled_mid || (cancel != nullptr && cancel->load(std::memory_order_relaxed))) {
      (void)hipStreamSynchronize(nullptr);
      (void)hipFree(dev);
      if (error_msg != nullptr && error_msg->empty()) *error_msg = "load cancelled";
      return false;
    }
    if (!Check(hipStreamSynchronize(nullptr), error_msg, "weight mirror copy")) {
      (void)hipFree(dev);
      return false;
    }
  }
  DropMappedPages(t.data, t.size_bytes);
  t.device = dev;
  owned.push_back(dev);
  if (t.type == core::GgmlType::kBF16) {
    kernels::ConvertBf16ToF16(static_cast<const std::uint16_t*>(dev),
                              static_cast<__half*>(dev), t.size_bytes / 2,
                              nullptr);
    t.type = core::GgmlType::kF16;
  }
  return true;
}

bool UploadWeights(ModelWeights& w,
                   const std::vector<Model::RegisteredRegion>& regions,
                   std::vector<void*>& owned, std::string* error_msg,
                   const std::shared_ptr<const std::atomic<bool>>& cancel = {}) {
  const auto cancelled = [&cancel]() {
    return cancel != nullptr && cancel->load(std::memory_order_relaxed);
  };
  if (cancelled()) {
    if (error_msg != nullptr) *error_msg = "load cancelled";
    return false;
  }
  if (!MirrorTensor(w.token_embd, regions, owned, error_msg, cancel) ||
      !MirrorTensor(w.output_norm, regions, owned, error_msg, cancel) ||
      !MirrorTensor(w.output, regions, owned, error_msg, cancel)) {
    return false;
  }
  auto build_tiled = [&](TensorRef& wt) -> bool {
    if (wt.empty() || wt.device == nullptr || wt.depth != 1) return true;
    if (wt.rows % core::compute::gemm::kTiledRows != 0 || wt.cols % 32 != 0) {
      return true;
    }
    if (wt.type != core::GgmlType::kQ8_0 && wt.type != core::GgmlType::kF16 &&
        wt.type != core::GgmlType::kF32) {
      return true;
    }
    const std::size_t bytes =
        static_cast<std::size_t>(wt.rows) * wt.cols * sizeof(__half);
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, bytes), error_msg, "tiled f16 alloc")) {
      return false;
    }
    if (!core::compute::gemm::DequantRowsF16Tiled(
            wt.device, static_cast<int>(wt.type), static_cast<__half*>(dev),
            wt.rows, wt.cols, nullptr)) {
      (void)hipFree(dev);
      return true;
    }
    wt.tiled_f16 = dev;
    owned.push_back(dev);
    return true;
  };
  const bool pre_tile = true;
  std::size_t layer_idx = 0;
  for (auto& l : w.layers) {
    if (cancelled()) {
      if (error_msg != nullptr) *error_msg = "load cancelled";
      return false;
    }
    if (layer_idx % 8 == 0) {
      std::fprintf(stderr, "[flint] uploading weights: layer %zu/%zu\n",
                   layer_idx, w.layers.size());
      std::fflush(stderr);
    }
    ++layer_idx;
    if (!MirrorTensor(l.attn_norm, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.wq, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.wk, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.wv, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.wo, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.attn_q_norm, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.attn_k_norm, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.attn_sinks, regions, owned, error_msg, cancel) ||
        !MirrorTensor(l.ffn_norm, regions, owned, error_msg, cancel)) {
      return false;
    }
    if (!l.is_moe) {
      if (!MirrorTensor(l.ffn_gate, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_up, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_down, regions, owned, error_msg, cancel)) {
        return false;
      }
      if (pre_tile && (!build_tiled(l.ffn_gate) || !build_tiled(l.ffn_up) ||
                       !build_tiled(l.ffn_down))) {
        return false;
      }
    } else {
      if (!MirrorTensor(l.ffn_gate_inp, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_gate_exps, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_up_exps, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_down_exps, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_gate_shexp, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_up_shexp, regions, owned, error_msg, cancel) ||
          !MirrorTensor(l.ffn_down_shexp, regions, owned, error_msg, cancel)) {
        return false;
      }
      if (pre_tile &&
          (!build_tiled(l.ffn_gate_shexp) || !build_tiled(l.ffn_up_shexp) ||
           !build_tiled(l.ffn_down_shexp) || !build_tiled(l.ffn_gate_inp))) {
        return false;
      }
    }
    if (pre_tile && (!build_tiled(l.wq) || !build_tiled(l.wk) ||
                     !build_tiled(l.wv) || !build_tiled(l.wo))) {
      return false;
    }
    if (pre_tile && l.wq.tiled_f16 != nullptr && l.wk.tiled_f16 != nullptr &&
        l.wv.tiled_f16 != nullptr) {
      const std::size_t q_b = l.wq.rows * l.wq.cols * sizeof(__half);
      const std::size_t k_b = l.wk.rows * l.wk.cols * sizeof(__half);
      const std::size_t v_b = l.wv.rows * l.wv.cols * sizeof(__half);
      void* qkv_dev = nullptr;
      if (!Check(hipMalloc(&qkv_dev, q_b + k_b + v_b), error_msg,
                 "wqkv tiled alloc")) {
        return false;
      }
      auto* dst = static_cast<std::uint8_t*>(qkv_dev);
      if (!Check(hipMemcpy(dst, l.wq.tiled_f16, q_b, hipMemcpyDeviceToDevice),
                 error_msg, "wqkv copy q") ||
          !Check(hipMemcpy(dst + q_b, l.wk.tiled_f16, k_b,
                           hipMemcpyDeviceToDevice),
                 error_msg, "wqkv copy k") ||
          !Check(hipMemcpy(dst + q_b + k_b, l.wv.tiled_f16, v_b,
                           hipMemcpyDeviceToDevice),
                 error_msg, "wqkv copy v")) {
        (void)hipFree(qkv_dev);
        return false;
      }
      l.wqkv_tiled_f16 = qkv_dev;
      owned.push_back(qkv_dev);
    }
  }
  if (!Check(hipStreamSynchronize(nullptr), error_msg, "weight convert")) {
    return false;
  }
  return true;
}

core::compute::gemm::WeightType ToWeightType(core::GgmlType t) {
  return static_cast<core::compute::gemm::WeightType>(static_cast<int>(t));
}

void FlintGemm(const TensorRef& w, const float* x, __half* x16,
               __half* wdq_scratch, std::size_t wdq_bytes,
               void* preq_scratch, std::size_t preq_bytes, float* y,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  namespace gemm = core::compute::gemm;
  const void* dev = w.device != nullptr ? w.device : w.data;
  if (n_tokens <= 8 &&
      gemm::GemvDecode(dev, static_cast<int>(w.type), x, y, n_tokens, m, k,
                       preq_scratch, preq_bytes,
                       stream) == ::mbufo::core::quant::Status::kOk) {
    return;
  }
  gemm::ConvertF32ToF16(x, x16, static_cast<std::size_t>(n_tokens) * k, stream);
  if (gemm::QuantGemmPrefill(dev, static_cast<int>(w.type), x16, y, n_tokens, m,
                             k, wdq_scratch, wdq_bytes,
                             stream) == ::mbufo::core::quant::Status::kOk) {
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

std::uint32_t ComputeRowBytes(const FlintConfig& c, bool blocked, bool is_4bit) {
  const std::uint32_t kv_dim = c.num_kv_heads * c.head_dim;
  return blocked
             ? static_cast<std::uint32_t>(
                   core::compute::blocked_kv::KvBlockedRowBytes(
                       kv_dim, is_4bit ? 18U : 34U))
             : static_cast<std::uint32_t>(kv_dim * sizeof(__half));
}

}  // namespace

void Model::ReleaseAllDeviceMemory() const {
  for (void* p : device_allocations_) {
    if (p != nullptr) (void)hipFree(p);
  }
  device_allocations_.clear();
  for (auto& r : registered_regions_) {
    if (r.host_copy != nullptr) {
      (void)hipHostUnregister(r.host_copy);
      AnonFree(r.host_copy, r.size);
      r.host_copy = nullptr;
    }
  }
  registered_regions_.clear();
}

Model::~Model() { ReleaseAllDeviceMemory(); }

std::uint32_t Model::KvModeTag() const noexcept {
  if (options_.kv_cache_quant != "q8") return 0u;
  const bool k4 = options_.kv_key_4bit.value_or(false);
  const bool v4 = options_.kv_value_4bit.value_or(false);
  if (k4 && v4) return 4u;
  if (k4) return 3u;
  if (v4) return 2u;
  return 1u;
}

std::uint32_t Model::KRowBytes() const noexcept {
  const bool blocked = KvBlocked();
  return ComputeRowBytes(weights_->config, blocked,
                         blocked && options_.kv_key_4bit.value_or(false));
}

std::uint32_t Model::VRowBytes() const noexcept {
  const bool blocked = KvBlocked();
  return ComputeRowBytes(weights_->config, blocked,
                         blocked && options_.kv_value_4bit.value_or(false));
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  auto reader = core::GgufReader::OpenFile(model_path, error_msg);
  if (reader == nullptr) return nullptr;

  auto weights = ModelWeights::LoadFromGguf(*reader, error_msg);
  if (!weights) return nullptr;

  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*reader, error_msg);
  if (tokenizer == nullptr) return nullptr;

  auto m = std::shared_ptr<Model>(new Model());
  m->options_ = options;
  if (m->options_.max_context == 0 ||
      m->options_.max_context > weights->config.context_length) {
    m->options_.max_context = weights->config.context_length;
  }
  m->reader_ = std::move(reader);
  m->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  m->tokenizer_ = std::move(tokenizer);

  for (const auto& reg : m->reader_->GetMappedRegions()) {
    void* host_copy = AnonAlloc(reg.size);
    if (host_copy == nullptr) {
      if (error_msg != nullptr) *error_msg = "flint: host_copy allocation failed";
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
                     m->device_allocations_, error_msg, options.load_cancel)) {
    return nullptr;
  }
  const std::string kv_label =
      m->KvModeTag() == 0   ? "f16"
      : m->KvModeTag() == 1 ? "q8"
      : m->KvModeTag() == 2 ? "k8v4"
      : m->KvModeTag() == 3 ? "k4v8"
                            : "q4";
  std::fprintf(stderr, "[flint] kv_cache=%s k_row_bytes=%u v_row_bytes=%u ctx=%u\n",
               kv_label.c_str(), m->KRowBytes(), m->VRowBytes(),
               m->options_.max_context);
  std::fflush(stderr);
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

std::vector<std::int32_t> Model::TokenizeControl(std::string_view text) const {
  const auto raw = tokenizer_->Encode(text);
  std::vector<std::int32_t> out;
  out.reserve(raw.size());
  for (const auto id : raw) out.push_back(static_cast<std::int32_t>(id));
  return out;
}

std::string Model::Decode(std::span<const std::int32_t> tokens) const {
  std::vector<tokenization::TokenId> ids;
  ids.reserve(tokens.size());
  for (const auto t : tokens) {
    ids.push_back(static_cast<tokenization::TokenId>(t));
  }
  return tokenizer_->Decode(ids);
}

std::int32_t Model::EosToken() const noexcept {
  return static_cast<std::int32_t>(tokenizer_->GetEosTokenId());
}

bool Model::IsStopToken(std::int32_t token) const noexcept {
  if (static_cast<tokenization::TokenId>(token) == tokenizer_->GetEosTokenId()) {
    return true;
  }
  for (const auto id : weights_->config.eog_token_ids) {
    if (token == id) return true;
  }
  return false;
}

std::uint32_t Model::VocabSize() const noexcept {
  return weights_->config.vocab_size;
}

std::string Model::ModelName() const {
  return weights_->config.model_name;
}

std::size_t Model::ResidentBytes() const noexcept {
  std::size_t total = 0;
  for (const auto& l : weights_->layers) {
    total += l.attn_norm.size_bytes + l.wq.size_bytes + l.wk.size_bytes +
             l.wv.size_bytes + l.wo.size_bytes + l.attn_q_norm.size_bytes +
             l.attn_k_norm.size_bytes + l.attn_sinks.size_bytes +
             l.ffn_norm.size_bytes + l.ffn_gate.size_bytes +
             l.ffn_up.size_bytes + l.ffn_down.size_bytes +
             l.ffn_gate_inp.size_bytes + l.ffn_gate_exps.size_bytes +
             l.ffn_up_exps.size_bytes + l.ffn_down_exps.size_bytes +
             l.ffn_gate_shexp.size_bytes + l.ffn_up_shexp.size_bytes +
             l.ffn_down_shexp.size_bytes;
  }
  total += weights_->token_embd.size_bytes + weights_->output_norm.size_bytes +
           weights_->output.size_bytes;
  return total;
}

Session::Session(std::shared_ptr<Model> model) : model_(std::move(model)) {}

Session::~Session() {
  if (stream_ != nullptr) (void)hipStreamSynchronize(stream_);
  for (void* p : k_cache_) if (p != nullptr) (void)hipFree(p);
  for (void* p : v_cache_) if (p != nullptr) (void)hipFree(p);
  for (std::uint8_t* p : k_bk_) if (p != nullptr) (void)hipFree(p);
  for (std::uint8_t* p : v_bv_) if (p != nullptr) (void)hipFree(p);
  auto free_p = [](auto* p) { if (p != nullptr) (void)hipFree(p); };
  free_p(stage_k_);
  free_p(stage_v_);
  free_p(d_pos_);
  free_p(d_tokens_);
  free_p(d_argmax_);
  free_p(d_hidden_);
  free_p(d_normed_);
  free_p(d_q_);
  free_p(d_k_);
  free_p(d_v_);
  free_p(d_qkv_);
  free_p(d_attn_out_);
  free_p(d_proj_out_);
  free_p(d_mlp_gate_);
  free_p(d_mlp_up_);
  free_p(d_mlp_out_);
  free_p(d_shared_out_);
  free_p(d_router_logits_);
  free_p(d_exp_ids_);
  free_p(d_exp_weights_);
  free_p(d_act_scratch_);
  free_p(d_down_e_);
  free_p(d_x16_);
  free_p(d_routed_act16_);
  free_p(d_exp_counts_);
  free_p(d_pad_bounds_);
  free_p(d_cursors_);
  free_p(d_rows_token_);
  free_p(d_rows_slot_);
  free_p(d_tiles_);
  free_p(d_n_tiles_);
  free_p(d_rtr_counter_);
  free_p(d_unique_exp_);
  free_p(d_n_unique_);
  free_p(d_tok_flags_);
  free_p(d_q8_tiled_);
  free_p(d_wdq_scratch_);
  free_p(d_attn_partials_);
  free_p(d_preq_scratch_);
  free_p(d_logits_);
  free_p(d_verify_logits_);
  free_p(d_verify_argmax_);
  free_p(d_verify_argmax_parts_);
  free_p(d_verify_batch_logits_);
  free_p(d_verify_batch_argmax_);
  free_p(d_verify_batch_argmax_parts_);
  if (stream_ != nullptr) (void)hipStreamDestroy(stream_);
}

bool Session::Init(std::string* error_msg) {
  if (!Check(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking),
             error_msg, "stream create")) {
    return false;
  }
  const auto& cfg = model_->weights_->config;
  const std::size_t ctx = model_->MaxContext();
  const std::size_t kv_dim_sz =
      static_cast<std::size_t>(cfg.num_kv_heads) * cfg.head_dim;
  const std::size_t kv_bytes = ctx * kv_dim_sz * sizeof(__half);

  kv_blocked_ = model_->KvBlocked();
  kv_key_4bit_ = kv_blocked_ && model_->options_.kv_key_4bit.value_or(false);
  kv_value_4bit_ =
      kv_blocked_ && model_->options_.kv_value_4bit.value_or(false);
  k_bb_ = kv_key_4bit_ ? 18U : 34U;
  v_bb_ = kv_value_4bit_ ? 18U : 34U;

  allocated_bytes_ = 0;
  if (kv_blocked_) {
    const std::size_t rb_k = core::compute::blocked_kv::KvBlockedRowBytes(
        static_cast<std::uint32_t>(kv_dim_sz), k_bb_);
    const std::size_t rb_v = core::compute::blocked_kv::KvBlockedRowBytes(
        static_cast<std::uint32_t>(kv_dim_sz), v_bb_);
    k_bk_.resize(cfg.num_layers, nullptr);
    v_bv_.resize(cfg.num_layers, nullptr);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
      if (!Check(hipMalloc(reinterpret_cast<void**>(&k_bk_[l]), ctx * rb_k),
                 error_msg, "k_bk alloc") ||
          !Check(hipMalloc(reinterpret_cast<void**>(&v_bv_[l]), ctx * rb_v),
                 error_msg, "v_bv alloc")) {
        return false;
      }
      allocated_bytes_ += ctx * (rb_k + rb_v);
    }
    if (!Check(hipMalloc(reinterpret_cast<void**>(&stage_k_), kv_bytes),
               error_msg, "stage_k alloc") ||
        !Check(hipMalloc(reinterpret_cast<void**>(&stage_v_), kv_bytes),
               error_msg, "stage_v alloc") ||
        !Check(hipMalloc(reinterpret_cast<void**>(&d_pos_),
                         sizeof(std::uint32_t)),
               error_msg, "d_pos alloc")) {
      return false;
    }
    allocated_bytes_ += 2 * kv_bytes + sizeof(std::uint32_t);
  } else {
    k_cache_.resize(cfg.num_layers, nullptr);
    v_cache_.resize(cfg.num_layers, nullptr);
    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
      if (!Check(hipMalloc(&k_cache_[l], kv_bytes), error_msg, "k_cache alloc") ||
          !Check(hipMalloc(&v_cache_[l], kv_bytes), error_msg, "v_cache alloc")) {
        return false;
      }
      allocated_bytes_ += 2 * kv_bytes;
    }
  }

  const std::size_t h = cfg.hidden_size;
  const std::size_t q_dim = static_cast<std::size_t>(cfg.num_q_heads) * cfg.head_dim;
  const std::size_t kv_dim = kv_dim_sz;
  const std::size_t max_ff =
      std::max(cfg.intermediate_size, cfg.shared_expert_ffn_size);
  const std::size_t slots =
      static_cast<std::size_t>(kMaxChunk) * cfg.expert_used_count;
  routed_compact_rows_ =
      core::compute::gemm::RoutedCompactRows(slots, cfg.expert_count);
  tile_cap_ = std::max<std::size_t>(
      2 * slots,
      (slots + static_cast<std::size_t>(cfg.expert_count) * 15) / 16 +
          cfg.expert_count + 1);
  const std::size_t max_dense_elems = std::max<std::size_t>({
      q_dim * h,
      static_cast<std::size_t>(cfg.intermediate_size) * h,
      static_cast<std::size_t>(cfg.shared_expert_ffn_size) * h,
  });
  wdq_scratch_bytes_ = max_dense_elems * sizeof(__half);
  attn_partials_bytes_ = std::max<std::size_t>(
      core::compute::flash_sink::FlashSinkDecodeScratchBytes(
          kMaxVerify, cfg.num_q_heads),
      core::compute::blocked_splitk::RowChunkPartialBytes(
          1, cfg.num_q_heads, 64, cfg.head_dim));
  preq_scratch_bytes_ = 256ULL * 1024ULL;

  auto alloc = [&](auto** ptr, std::size_t count, const char* what) -> bool {
    const std::size_t bytes = count * sizeof(**ptr);
    allocated_bytes_ += bytes;
    return Check(hipMalloc(reinterpret_cast<void**>(ptr), bytes), error_msg,
                 what);
  };

  q8_tiled_bytes_ = core::compute::gemm::Q8TiledBytes(
      kMaxChunk, std::max({h, q_dim, max_ff}));
  if (!alloc(&d_tokens_, kMaxChunk, "d_tokens") ||
      !alloc(&d_argmax_, 1, "d_argmax") ||
      !alloc(&d_hidden_, kMaxChunk * h, "d_hidden") ||
      !alloc(&d_normed_, kMaxChunk * h, "d_normed") ||
      !alloc(&d_q_, kMaxChunk * q_dim, "d_q") ||
      !alloc(&d_k_, kMaxChunk * kv_dim, "d_k") ||
      !alloc(&d_v_, kMaxChunk * kv_dim, "d_v") ||
      !alloc(&d_qkv_, kMaxChunk * (q_dim + 2 * kv_dim), "d_qkv") ||
      !alloc(&d_attn_out_, kMaxChunk * q_dim, "d_attn_out") ||
      !alloc(&d_proj_out_, kMaxChunk * h, "d_proj_out") ||
      !alloc(&d_mlp_gate_, kMaxChunk * max_ff, "d_mlp_gate") ||
      !alloc(&d_mlp_up_, kMaxChunk * max_ff, "d_mlp_up") ||
      !alloc(&d_mlp_out_, kMaxChunk * h, "d_mlp_out") ||
      !alloc(&d_shared_out_, kMaxChunk * h, "d_shared_out") ||
      !alloc(&d_router_logits_, kMaxChunk * cfg.expert_count, "d_router_logits") ||
      !alloc(&d_exp_ids_, slots, "d_exp_ids") ||
      !alloc(&d_exp_weights_, slots, "d_exp_weights") ||
      !alloc(&d_act_scratch_, routed_compact_rows_ * cfg.expert_ffn_size, "d_act_scratch") ||
      !alloc(&d_down_e_, slots * h, "d_down_e") ||
      !alloc(&d_x16_, kMaxChunk * std::max({h, q_dim, max_ff}), "d_x16") ||
      !alloc(&d_routed_act16_, routed_compact_rows_ * cfg.expert_ffn_size, "d_routed_act16") ||
      !alloc(&d_exp_counts_, cfg.expert_count, "d_exp_counts") ||
      !alloc(&d_pad_bounds_, cfg.expert_count + 1, "d_pad_bounds") ||
      !alloc(&d_cursors_, cfg.expert_count, "d_cursors") ||
      !alloc(&d_rows_token_, routed_compact_rows_, "d_rows_token") ||
      !alloc(&d_rows_slot_, routed_compact_rows_, "d_rows_slot") ||
      !alloc(&d_tiles_, tile_cap_, "d_tiles") ||
      !alloc(&d_n_tiles_, 1, "d_n_tiles") ||
      !alloc(&d_rtr_counter_, 1, "d_rtr_counter") ||
      !Check(hipMemset(d_rtr_counter_, 0, sizeof(std::uint32_t)), error_msg,
             "zero d_rtr_counter") ||
      !Check(hipMalloc(&d_unique_exp_, 64ULL * 32ULL), error_msg,
             "d_unique_exp") ||
      !alloc(&d_n_unique_, 1, "d_n_unique") ||
      !alloc(&d_tok_flags_, kMaxChunk, "d_tok_flags") ||
      !Check(hipMalloc(&d_q8_tiled_, q8_tiled_bytes_), error_msg,
             "d_q8_tiled") ||
      !Check(hipMalloc(&d_wdq_scratch_,
                       max_dense_elems * sizeof(__half)),
             error_msg, "d_wdq_scratch") ||
      !Check(hipMalloc(reinterpret_cast<void**>(&d_attn_partials_),
                       attn_partials_bytes_),
             error_msg, "d_attn_partials") ||
      !Check(hipMalloc(&d_preq_scratch_, preq_scratch_bytes_), error_msg,
             "d_preq_scratch") ||
      !alloc(&d_logits_, cfg.vocab_size, "d_logits") ||
      !alloc(&d_verify_logits_,
             static_cast<std::size_t>(kMaxVerify) * cfg.vocab_size,
             "d_verify_logits") ||
      !alloc(&d_verify_argmax_, kMaxVerify, "d_verify_argmax") ||
      !Check(hipMalloc(&d_verify_argmax_parts_,
                       static_cast<std::size_t>(kMaxVerify) * 8ULL * 8ULL),
             error_msg, "d_verify_argmax_parts")) {
    return false;
  }
  allocated_bytes_ +=
      q8_tiled_bytes_ + max_dense_elems * sizeof(__half) + attn_partials_bytes_ +
      preq_scratch_bytes_;
  host_logits_.resize(cfg.vocab_size, 0.0F);
  return true;
}

void Session::Reset() {
  if (stream_ != nullptr) (void)hipStreamSynchronize(stream_);
  history_.clear();
  std::fill(host_logits_.begin(), host_logits_.end(), 0.0F);
}

std::int32_t* Session::BeginRestore(std::uint32_t tokens) {
  if (stream_ != nullptr && hipStreamSynchronize(stream_) != hipSuccess) {
    return nullptr;
  }
  history_.assign(tokens, 0);
  host_logits_.assign(model_->weights_->config.vocab_size, 0.0F);
  return history_.data();
}

void* Session::KPlane(std::uint32_t layer) const noexcept {
  return kv_blocked_ ? static_cast<void*>(k_bk_[layer]) : k_cache_[layer];
}

void* Session::VPlane(std::uint32_t layer) const noexcept {
  return kv_blocked_ ? static_cast<void*>(v_bv_[layer]) : v_cache_[layer];
}

bool Session::Sync(std::span<const std::int32_t> prompt,
                   std::string* error_msg) {
  if (prompt.empty()) {
    if (error_msg != nullptr) *error_msg = "flint Sync: empty prompt";
    return false;
  }
  if (prompt.size() > model_->MaxContext()) {
    if (error_msg != nullptr) *error_msg = "flint Sync: prompt exceeds context";
    return false;
  }
  std::size_t common = 0;
  while (common < history_.size() && common < prompt.size() &&
         history_[common] == prompt[common]) {
    ++common;
  }
  if (common == prompt.size() && history_.size() == prompt.size()) return true;
  if (common == prompt.size() && history_.size() > prompt.size()) {
    common = prompt.size() - 1;
  }
  history_.assign(prompt.begin(), prompt.begin() + common);
  return Forward(prompt.subspan(common), static_cast<std::uint32_t>(common),
                 error_msg);
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  const std::int32_t arr[1] = {token};
  return Forward(arr, static_cast<std::uint32_t>(history_.size()), error_msg);
}

bool Session::Forward(std::span<const std::int32_t> tokens,
                      std::uint32_t start_pos, std::string* error_msg) {
  return ForwardWithTaps(tokens, start_pos, nullptr, error_msg);
}

bool Session::ForwardWithTaps(std::span<const std::int32_t> tokens,
                              std::uint32_t start_pos, const TapSink* tap_sink,
                              std::string* error_msg) {
  if (tokens.empty()) return true;
  if (start_pos > history_.size()) {
    if (error_msg != nullptr) *error_msg = "flint Forward: start_pos out of range";
    return false;
  }
  if (start_pos + tokens.size() > model_->MaxContext()) {
    if (error_msg != nullptr) *error_msg = "flint Forward: context overflow";
    return false;
  }
  history_.resize(start_pos);
  std::size_t off = 0;
  while (off < tokens.size()) {
    const std::uint32_t chunk = static_cast<std::uint32_t>(
        std::min<std::size_t>(kMaxChunk, tokens.size() - off));
    const auto pos = start_pos + static_cast<std::uint32_t>(off);
    if (!EnqueueForward(tokens.subspan(off, chunk), pos, stream_, error_msg,
                        tap_sink, false) ||
        !EnqueueLogitsCopy(stream_, error_msg) ||
        !Check(hipStreamSynchronize(stream_), error_msg, "sync forward")) {
      return false;
    }
    history_.insert(history_.end(), tokens.begin() + off,
                    tokens.begin() + off + chunk);
    off += chunk;
  }
  return true;
}

bool Session::Verify(std::span<const std::int32_t> tokens,
                     std::uint32_t start_pos,
                     std::vector<std::int32_t>& best_out,
                     std::string* error_msg, const TapSink* tap_sink) {
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > kMaxVerify) {
    if (error_msg != nullptr) *error_msg = "flint Verify: invalid batch size";
    return false;
  }
  if (start_pos > history_.size() ||
      start_pos + n > model_->MaxContext()) {
    if (error_msg != nullptr) *error_msg = "flint Verify: position out of range";
    return false;
  }
  history_.resize(start_pos);
  if (!EnqueueForward(tokens, start_pos, stream_, error_msg, tap_sink, true)) {
    return false;
  }
  const std::uint32_t vocab = model_->weights_->config.vocab_size;
  best_out.resize(n);
  kernels::ArgmaxBatch(d_verify_logits_, n, vocab, d_verify_argmax_,
                       best_out.data(), stream_, d_verify_argmax_parts_);
  history_.insert(history_.end(), tokens.begin(), tokens.end());
  return true;
}

void Session::TruncateTo(std::uint32_t tokens) noexcept {
  if (tokens < history_.size()) {
    history_.resize(tokens);
  }
}

bool Session::EnqueueForward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos, hipStream_t stream,
                             std::string* error_msg, const TapSink* tap_sink,
                             bool all_row_logits) {
  namespace gemm = core::compute::gemm;
  const auto& w = *model_->weights_;
  const auto& cfg = w.config;
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  const std::uint32_t h = cfg.hidden_size;
  const std::uint32_t q_heads = cfg.num_q_heads;
  const std::uint32_t q_dim = q_heads * cfg.head_dim;
  const std::uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;

  if (write_hook_ != nullptr) {
    write_hook_(write_user_, start_pos, start_pos + n);
  }

  if (!Check(hipMemcpyAsync(d_tokens_, tokens.data(), n * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream),
             error_msg, "copy tokens")) {
    return false;
  }

  gemm::EmbedGather(w.token_embd.device, static_cast<int>(w.token_embd.type),
                    d_tokens_, d_hidden_, n, h, stream);

  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));
  const bool prof_enabled = false;
  FlintProfiler prof(prof_enabled, n, start_pos);
  const bool nan_check = true;
  const bool nan_all = false;
  const bool use_w8a8 = (n >= 16);
  const bool use_tiled = (n >= 16);
  const bool fuse_qkv = true;
  const bool fuse_wo = true;
  const bool fuse_shexp = true;
  const bool use_pair = true;
  const std::uint32_t moe_rows_hint = 256U;
  if (kv_blocked_) {
    if (!Check(hipMemcpyAsync(d_pos_, &start_pos, sizeof(start_pos),
                              hipMemcpyHostToDevice, stream),
               error_msg, "copy d_pos")) {
      return false;
    }
  }

  auto dense_prefill_w8a8 = [&](const TensorRef& wt, const float* x_f32,
                                bool x_already_quant, float* y,
                                std::uint32_t m, std::uint32_t k,
                                bool prefer_w8a8 = false) -> bool {
    if (!prefer_w8a8 && use_tiled && wt.tiled_f16 != nullptr) {
      if (!x_already_quant) {
        gemm::ConvertF32ToF16(x_f32, d_x16_, static_cast<std::size_t>(n) * k,
                              stream);
      }
      if (gemm::TiledF16Gemm(static_cast<const __half*>(wt.tiled_f16), d_x16_,
                             y, n, m, k, stream)) {
        return true;
      }
    }
    if (use_w8a8 && wt.type == core::GgmlType::kQ8_0) {
      if (!x_already_quant) {
        gemm::QuantizeQ8Tiled(x_f32, d_q8_tiled_, n, k, stream);
      }
      if (gemm::W8A8Gemm(wt.device, d_q8_tiled_, y, n, m, k, stream)) {
        return true;
      }
    }
    return false;
  };

  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const auto& lw = w.layers[l];

    prof.MarkStart(stream);
    const bool qkv_tiled_path =
        !fuse_qkv ? false
                  : (n > 8 && use_tiled && lw.wqkv_tiled_f16 != nullptr);
    if (qkv_tiled_path) {
      kernels::RmsNormToF16(
          d_hidden_, static_cast<const float*>(lw.attn_norm.device), nullptr,
          d_x16_, n, h, cfg.rms_norm_eps, stream);
    } else {
      kernels::RmsNorm(d_hidden_, static_cast<const float*>(lw.attn_norm.device),
                       d_normed_, n, h, cfg.rms_norm_eps, stream);
    }

    const bool qkv_fused_16b =
        !qkv_tiled_path &&
        fuse_qkv &&
        (n == 1) &&
        lw.wq.type == core::GgmlType::kQ8_0 &&
        lw.wk.type == core::GgmlType::kQ8_0 &&
        lw.wv.type == core::GgmlType::kQ8_0 &&
        preq_scratch_bytes_ >= gemm::NarrowQ80PrequantBytes(1, h) &&
        gemm::PrequantizeQ8_1(d_normed_, d_preq_scratch_, 1, h, stream) == 0 &&
        kernels::Q80DecodeTriple16B(lw.wq.device, lw.wk.device, lw.wv.device,
                                    d_preq_scratch_, d_q_, d_k_, d_v_, h, q_dim,
                                    kv_dim, kv_dim, stream);
    const bool qkv_fused_ok =
        qkv_fused_16b ||
        (!qkv_tiled_path &&
         fuse_qkv &&
         (n > 1 && n <= 8) &&
         lw.wq.type == core::GgmlType::kQ8_0 &&
         lw.wk.type == core::GgmlType::kQ8_0 &&
         lw.wv.type == core::GgmlType::kQ8_0 &&
         preq_scratch_bytes_ >= gemm::NarrowQ80PrequantBytes(n, h) &&
         gemm::PrequantizeQ8_1(d_normed_, d_preq_scratch_, n, h, stream) == 0 &&
         gemm::LaunchNarrowQ80QkvDecode(
             lw.wq.device, lw.wk.device, lw.wv.device, d_preq_scratch_, d_q_,
             d_k_, d_v_, h, q_dim, kv_dim, n,
             gemm::NarrowQ80PrequantStrideBlocks(h), stream));
    bool qkv_did_fused_tiled = false;
    if (!qkv_fused_ok) {
      if (qkv_tiled_path) {
        qkv_did_fused_tiled = gemm::TiledF16Gemm(
            static_cast<const __half*>(lw.wqkv_tiled_f16), d_x16_, d_qkv_, n,
            q_dim + 2 * kv_dim, h, stream);
      } else if (use_tiled && lw.wqkv_tiled_f16 != nullptr) {
        gemm::ConvertF32ToF16(d_normed_, d_x16_,
                              static_cast<std::size_t>(n) * h, stream);
        qkv_did_fused_tiled = gemm::TiledF16Gemm(
            static_cast<const __half*>(lw.wqkv_tiled_f16), d_x16_, d_qkv_, n,
            q_dim + 2 * kv_dim, h, stream);
      }
      if (!qkv_did_fused_tiled && use_tiled && lw.wq.tiled_f16 != nullptr &&
          lw.wk.tiled_f16 != nullptr && lw.wv.tiled_f16 != nullptr) {
        gemm::ConvertF32ToF16(d_normed_, d_x16_,
                              static_cast<std::size_t>(n) * h, stream);
        (void)dense_prefill_w8a8(lw.wq, d_normed_, true, d_q_, q_dim, h);
        (void)dense_prefill_w8a8(lw.wk, d_normed_, true, d_k_, kv_dim, h);
        (void)dense_prefill_w8a8(lw.wv, d_normed_, true, d_v_, kv_dim, h);
      } else if (!qkv_did_fused_tiled && use_w8a8 &&
          lw.wq.type == core::GgmlType::kQ8_0 &&
          lw.wk.type == core::GgmlType::kQ8_0 &&
          lw.wv.type == core::GgmlType::kQ8_0) {
        gemm::QuantizeQ8Tiled(d_normed_, d_q8_tiled_, n, h, stream);
        if (!dense_prefill_w8a8(lw.wq, d_normed_, true, d_q_, q_dim, h)) {
          FlintGemm(lw.wq, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
                    d_preq_scratch_, preq_scratch_bytes_, d_q_, n, q_dim, h, stream);
        }
        if (!dense_prefill_w8a8(lw.wk, d_normed_, true, d_k_, kv_dim, h)) {
          FlintGemm(lw.wk, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
                    d_preq_scratch_, preq_scratch_bytes_, d_k_, n, kv_dim, h, stream);
        }
        if (!dense_prefill_w8a8(lw.wv, d_normed_, true, d_v_, kv_dim, h)) {
          FlintGemm(lw.wv, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
                    d_preq_scratch_, preq_scratch_bytes_, d_v_, n, kv_dim, h, stream);
        }
      } else if (!qkv_did_fused_tiled) {
        FlintGemm(lw.wq, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
                  d_preq_scratch_, preq_scratch_bytes_, d_q_, n, q_dim, h, stream);
        FlintGemm(lw.wk, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
                  d_preq_scratch_, preq_scratch_bytes_, d_k_, n, kv_dim, h, stream);
        FlintGemm(lw.wv, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
                  d_preq_scratch_, preq_scratch_bytes_, d_v_, n, kv_dim, h, stream);
      }
    }
    prof.MarkEnd(0, stream);

    prof.MarkStart(stream);
    if (qkv_did_fused_tiled) {
      kernels::SplitQkvHeadRmsNormRope(
          d_qkv_, d_q_, static_cast<const float*>(lw.attn_q_norm.device),
          d_k_, static_cast<const float*>(lw.attn_k_norm.device), d_v_,
          n, start_pos, q_heads, cfg.num_kv_heads, cfg.head_dim,
          cfg.rms_norm_eps, lw.has_rope, cfg.rope_theta, stream);
    } else {
      kernels::HeadRmsNormRope(
          d_q_, static_cast<const float*>(lw.attn_q_norm.device),
          d_k_, static_cast<const float*>(lw.attn_k_norm.device),
          n, start_pos, q_heads, cfg.num_kv_heads, cfg.head_dim,
          cfg.rms_norm_eps, lw.has_rope, cfg.rope_theta, stream);
    }
    prof.MarkEnd(1, stream);

    prof.MarkStart(stream);
    const auto* sinks = static_cast<const float*>(lw.attn_sinks.device);
    const std::uint32_t swa = lw.is_swa ? cfg.sliding_window : 0U;
    bool attn_done = false;
    __half* kc = nullptr;
    __half* vc = nullptr;
    if (kv_blocked_) {
      namespace blocked = core::compute::blocked_kv;
      namespace bsplit = core::compute::blocked_splitk;
      const float k_range = kv_key_4bit_ ? 7.0F : 127.0F;
      const float v_range = kv_value_4bit_ ? 7.0F : 127.0F;
      blocked::QuantizeKvRows(d_k_, kv_dim, cfg.head_dim, k_bk_[l], kv_dim,
                              cfg.num_kv_heads, cfg.head_dim, n,
                              blocked::KvCodec::kQ8, k_range, k_bb_, d_pos_,
                              stream);
      blocked::QuantizeKvRows(d_v_, kv_dim, cfg.head_dim, v_bv_[l], kv_dim,
                              cfg.num_kv_heads, cfg.head_dim, n,
                              blocked::KvCodec::kQ8, v_range, v_bb_, d_pos_,
                              stream);
      if (n == 1 && cfg.head_dim == 128) {
        attn_done = bsplit::AttentionBlockedSinkRowChunk<bsplit::KvCodecQ8, 128>(
            d_q_, k_bk_[l], v_bv_[l], sinks, d_attn_out_, 1, start_pos, q_heads,
            cfg.num_kv_heads, cfg.head_dim, swa, stream, attn_scale,
            reinterpret_cast<float*>(d_attn_partials_), attn_partials_bytes_,
            128u, k_bb_, v_bb_);
      } else if (n <= kMaxVerify && cfg.head_dim == 128) {
        attn_done = true;
        for (std::uint32_t t = 0; t < n; ++t) {
          if (!bsplit::AttentionBlockedSinkRowChunk<bsplit::KvCodecQ8, 128>(
                  d_q_ + static_cast<std::size_t>(t) * q_dim, k_bk_[l], v_bv_[l],
                  sinks, d_attn_out_ + static_cast<std::size_t>(t) * q_dim, 1,
                  start_pos + t, q_heads, cfg.num_kv_heads, cfg.head_dim, swa,
                  stream, attn_scale, reinterpret_cast<float*>(d_attn_partials_),
                  attn_partials_bytes_, 128u, k_bb_, v_bb_)) {
            attn_done = false;
            break;
          }
        }
      }
      if (!attn_done) {
        const std::uint32_t kv_len = start_pos + n;
        const std::uint32_t row0 =
            (swa > 0 && start_pos >= swa) ? (start_pos - swa + 1U) : 0U;
        const std::size_t k_rb =
            blocked::KvBlockedRowBytes(kv_dim, k_bb_);
        const std::size_t v_rb =
            blocked::KvBlockedRowBytes(kv_dim, v_bb_);
        const std::size_t f16_off = static_cast<std::size_t>(row0) * kv_dim;
        (void)blocked::DequantizeKvRows(
            k_bk_[l] + static_cast<std::size_t>(row0) * k_rb,
            stage_k_ + f16_off,
            v_bv_[l] + static_cast<std::size_t>(row0) * v_rb,
            stage_v_ + f16_off,
            (kv_len - row0) * cfg.num_kv_heads, cfg.head_dim, k_bb_, v_bb_,
            blocked::KvCodec::kQ8, stream);
        kc = stage_k_;
        vc = stage_v_;
      }
    } else {
      kc = static_cast<__half*>(k_cache_[l]);
      vc = static_cast<__half*>(v_cache_[l]);
      kernels::StoreKvF16(d_k_, d_v_, kc, vc, n, start_pos, cfg.num_kv_heads,
                          cfg.head_dim, stream);
    }

    if (!attn_done) {
      if (n <= kMaxVerify) {
        const std::uint32_t span =
            (swa > 0 && start_pos + n > swa) ? swa : (start_pos + n);
        bool ok = (n >= 2u && span <= 512u &&
                   kernels::F16AttentionSinkVerify(
                       d_q_, kc, vc, sinks, d_attn_out_, n, start_pos, swa,
                       q_heads, cfg.num_kv_heads, cfg.head_dim, attn_scale,
                       stream));
        if (!ok) {
          ok = core::compute::flash_sink::FlashSinkDecodeKernelSingleton().Decode({
              d_q_, kc, vc, sinks, d_attn_out_, n, start_pos, start_pos + n,
              q_heads, cfg.num_kv_heads, cfg.head_dim, swa, attn_scale, stream,
              d_attn_partials_, attn_partials_bytes_});
        }
        if (!ok) {
          ok = true;
          for (std::uint32_t t = 0; t < n; ++t) {
            if (!core::compute::flash_sink::FlashSinkDecodeKernelSingleton().Decode({
                    d_q_ + static_cast<std::size_t>(t) * q_dim, kc, vc, sinks,
                    d_attn_out_ + static_cast<std::size_t>(t) * q_dim, 1,
                    start_pos + t, start_pos + t + 1, q_heads, cfg.num_kv_heads,
                    cfg.head_dim, swa, attn_scale, stream, d_attn_partials_,
                    attn_partials_bytes_})) {
              ok = false;
              break;
            }
          }
        }
        if (!ok) {
          kernels::F16AttentionSinkPrefill(d_q_, kc, vc, sinks, d_attn_out_, n,
                                           start_pos, swa, q_heads,
                                           cfg.num_kv_heads, cfg.head_dim,
                                           attn_scale, stream);
        }
      } else {
        const bool wmma_ok =
            (n >= 16) &&
            core::compute::flash_wmma_gqa::IsFlashWmmaSupported(
                q_heads, cfg.num_kv_heads, cfg.head_dim) &&
            core::compute::flash_wmma_gqa::FlashWmmaPrefill(
                d_q_, kc, vc, sinks, d_attn_out_, n, start_pos, q_heads,
                cfg.num_kv_heads, cfg.head_dim, swa, attn_scale, stream);
        if (!wmma_ok) {
          kernels::F16AttentionSinkPrefill(d_q_, kc, vc, sinks, d_attn_out_, n,
                                           start_pos, swa, q_heads,
                                           cfg.num_kv_heads, cfg.head_dim,
                                           attn_scale, stream);
        }
      }
    }
    prof.MarkEnd(2, stream);

    prof.MarkStart(stream);
    const bool wo_fused_ok =
        fuse_wo &&
        (n == 1) && lw.wo.type == core::GgmlType::kQ8_0 &&
        preq_scratch_bytes_ >= gemm::NarrowQ80PrequantBytes(1, q_dim) &&
        gemm::PrequantizeQ8_1(d_attn_out_, d_preq_scratch_, 1, q_dim, stream) == 0 &&
        kernels::Q80DecodeAdd16B(lw.wo.device, d_preq_scratch_, d_hidden_, q_dim,
                                 h, stream);
    bool ffn_norm_did_f16 = false;
    const bool ffn_want_f16 =
        use_tiled && (n > 8) &&
        (!lw.is_moe ? (lw.ffn_gate.tiled_f16 != nullptr &&
                       lw.ffn_up.tiled_f16 != nullptr &&
                       lw.ffn_down.tiled_f16 != nullptr)
                    : (lw.ffn_gate_shexp.tiled_f16 != nullptr &&
                       lw.ffn_up_shexp.tiled_f16 != nullptr &&
                       lw.ffn_down_shexp.tiled_f16 != nullptr));
    const bool ffn_need_f32 = lw.is_moe && nan_check && (nan_all || l >= 46U);
    if (!wo_fused_ok) {
      // Measured on gfx1151: W8A8 beats TiledF16 on wo (m=2048, k=4096) by ~21 ms/chunk.
      if (!dense_prefill_w8a8(lw.wo, d_attn_out_, false, d_proj_out_, h,
                              q_dim, /*prefer_w8a8=*/true)) {
        FlintGemm(lw.wo, d_attn_out_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
                  d_preq_scratch_, preq_scratch_bytes_, d_proj_out_, n, h, q_dim,
                  stream);
      }
      if (ffn_want_f16) {
        kernels::AddResidualRmsNormToF16(
            d_hidden_, d_proj_out_,
            static_cast<const float*>(lw.ffn_norm.device),
            ffn_need_f32 ? d_normed_ : nullptr, d_x16_, n, h, cfg.rms_norm_eps,
            stream);
        ffn_norm_did_f16 = true;
      } else {
        kernels::AddResidual(d_hidden_, d_proj_out_,
                             static_cast<std::size_t>(n) * h, stream);
      }
    }
    prof.MarkEnd(3, stream);

    if (!ffn_norm_did_f16) {
      kernels::RmsNorm(d_hidden_, static_cast<const float*>(lw.ffn_norm.device),
                       d_normed_, n, h, cfg.rms_norm_eps, stream);
    }

    if (!lw.is_moe) {
      prof.MarkStart(stream);
      const std::uint32_t ff = cfg.intermediate_size;
      const bool tiled_ok = use_tiled &&
                            lw.ffn_gate.tiled_f16 != nullptr &&
                            lw.ffn_up.tiled_f16 != nullptr &&
                            lw.ffn_down.tiled_f16 != nullptr;
      if (tiled_ok) {
        if (!ffn_norm_did_f16) {
          gemm::ConvertF32ToF16(d_normed_, d_x16_,
                                static_cast<std::size_t>(n) * h, stream);
        }
        auto* act16 = reinterpret_cast<__half*>(d_mlp_gate_);
        if (gemm::TiledF16SwiGlu(
                static_cast<const __half*>(lw.ffn_gate.tiled_f16),
                static_cast<const __half*>(lw.ffn_up.tiled_f16), d_x16_, act16,
                n, ff, h, stream) &&
            gemm::TiledF16Gemm(
                static_cast<const __half*>(lw.ffn_down.tiled_f16), act16,
                d_mlp_out_, n, h, ff, stream)) {
          kernels::AddResidual(d_hidden_, d_mlp_out_,
                               static_cast<std::size_t>(n) * h, stream);
          prof.MarkEnd(4, stream);
          continue;
        }
      }
      const bool w8_ok = !use_tiled && use_w8a8 &&
                         lw.ffn_gate.type == core::GgmlType::kQ8_0 &&
                         lw.ffn_up.type == core::GgmlType::kQ8_0;
      if (w8_ok) {
        gemm::QuantizeQ8Tiled(d_normed_, d_q8_tiled_, n, h, stream);
      }
      if (!w8_ok ||
          !dense_prefill_w8a8(lw.ffn_gate, d_normed_, true, d_mlp_gate_, ff,
                              h)) {
        FlintGemm(lw.ffn_gate, d_normed_, d_x16_, d_wdq_scratch_,
                  wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                  d_mlp_gate_, n, ff, h, stream);
      }
      if (!w8_ok ||
          !dense_prefill_w8a8(lw.ffn_up, d_normed_, true, d_mlp_up_, ff, h)) {
        FlintGemm(lw.ffn_up, d_normed_, d_x16_, d_wdq_scratch_,
                  wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                  d_mlp_up_, n, ff, h, stream);
      }
      kernels::SiluMul(d_mlp_gate_, d_mlp_up_, d_mlp_gate_,
                       static_cast<std::size_t>(n) * ff, stream);
      if (!dense_prefill_w8a8(lw.ffn_down, d_mlp_gate_, false, d_mlp_out_, h,
                              ff)) {
        FlintGemm(lw.ffn_down, d_mlp_gate_, d_x16_, d_wdq_scratch_,
                  wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                  d_mlp_out_, n, h, ff, stream);
      }
      kernels::AddResidual(d_hidden_, d_mlp_out_,
                           static_cast<std::size_t>(n) * h, stream);
      prof.MarkEnd(4, stream);
    } else {
      prof.MarkStart(stream);
      const std::uint32_t sff = cfg.shared_expert_ffn_size;
      const bool shexp_fused =
          fuse_shexp &&
          (n == 1) &&
          lw.ffn_gate_shexp.type == core::GgmlType::kQ8_0 &&
          lw.ffn_up_shexp.type == core::GgmlType::kQ8_0 &&
          preq_scratch_bytes_ >= gemm::NarrowQ80PrequantBytes(1, h) &&
          gemm::PrequantizeQ8_1(d_normed_, d_preq_scratch_, 1, h, stream) == 0 &&
          kernels::Q80DecodeGated16B(lw.ffn_up_shexp.device,
                                     lw.ffn_gate_shexp.device, d_preq_scratch_,
                                     d_mlp_gate_, h, sff, stream);
      bool shexp_tiled_done = false;
      bool x16_has_normed = false;
      if (!shexp_fused) {
        const bool tiled_ok = use_tiled &&
                              lw.ffn_gate_shexp.tiled_f16 != nullptr &&
                              lw.ffn_up_shexp.tiled_f16 != nullptr &&
                              lw.ffn_down_shexp.tiled_f16 != nullptr;
        if (tiled_ok) {
          if (!ffn_norm_did_f16) {
            gemm::ConvertF32ToF16(d_normed_, d_x16_,
                                  static_cast<std::size_t>(n) * h, stream);
          }
          x16_has_normed = true;
          auto* act16 = reinterpret_cast<__half*>(d_mlp_gate_);
          shexp_tiled_done =
              gemm::TiledF16SwiGlu(
                  static_cast<const __half*>(lw.ffn_gate_shexp.tiled_f16),
                  static_cast<const __half*>(lw.ffn_up_shexp.tiled_f16), d_x16_,
                  act16, n, sff, h, stream) &&
              gemm::TiledF16Gemm(
                  static_cast<const __half*>(lw.ffn_down_shexp.tiled_f16), act16,
                  d_shared_out_, n, h, sff, stream);
        }
        if (!shexp_tiled_done) {
          const bool w8_ok = use_w8a8 &&
                             lw.ffn_gate_shexp.type == core::GgmlType::kQ8_0 &&
                             lw.ffn_up_shexp.type == core::GgmlType::kQ8_0;
          if (w8_ok) gemm::QuantizeQ8Tiled(d_normed_, d_q8_tiled_, n, h, stream);
          if (!w8_ok || !dense_prefill_w8a8(lw.ffn_gate_shexp, d_normed_, true,
                                            d_mlp_gate_, sff, h)) {
            FlintGemm(lw.ffn_gate_shexp, d_normed_, d_x16_, d_wdq_scratch_,
                      wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                      d_mlp_gate_, n, sff, h, stream);
          }
          if (!w8_ok || !dense_prefill_w8a8(lw.ffn_up_shexp, d_normed_, true,
                                            d_mlp_up_, sff, h)) {
            FlintGemm(lw.ffn_up_shexp, d_normed_, d_x16_, d_wdq_scratch_,
                      wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                      d_mlp_up_, n, sff, h, stream);
          }
          kernels::SiluMul(d_mlp_gate_, d_mlp_up_, d_mlp_gate_,
                           static_cast<std::size_t>(n) * sff, stream);
        }
      }
      if (!shexp_tiled_done &&
          !dense_prefill_w8a8(lw.ffn_down_shexp, d_mlp_gate_, false,
                              d_shared_out_, h, sff)) {
        FlintGemm(lw.ffn_down_shexp, d_mlp_gate_, d_x16_, d_wdq_scratch_,
                  wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                  d_shared_out_, n, h, sff, stream);
      }
      prof.MarkEnd(4, stream);

      prof.MarkStart(stream);
      const bool rtr_fused_ok =
          (n == 1) && lw.ffn_gate_inp.type == core::GgmlType::kF16 &&
          kernels::F16RouterFused(
              static_cast<const __half*>(lw.ffn_gate_inp.device), d_normed_,
              d_router_logits_, d_exp_ids_, d_exp_weights_, d_rtr_counter_,
              cfg.expert_count, cfg.expert_used_count, h,
              cfg.expert_weights_norm, cfg.expert_weights_scale, stream);
      if (!rtr_fused_ok) {
        const bool rtr_f16_decode =
            (n <= 8) && lw.ffn_gate_inp.type == core::GgmlType::kF16;
        const bool rtr_fast =
            (n <= 8) && lw.ffn_gate_inp.type == core::GgmlType::kF32 &&
            gemm::LaunchRouterStaggerGemv(
                d_normed_, static_cast<const float*>(lw.ffn_gate_inp.device),
                d_router_logits_, n, cfg.expert_count, h, stream);
        if (rtr_f16_decode) {
          kernels::F16Gemv(static_cast<const __half*>(lw.ffn_gate_inp.device),
                           d_normed_, d_router_logits_, n, cfg.expert_count, h,
                           stream);
        } else if (use_tiled && lw.ffn_gate_inp.tiled_f16 != nullptr) {
          if (!x16_has_normed) {
            gemm::ConvertF32ToF16(d_normed_, d_x16_,
                                  static_cast<std::size_t>(n) * h, stream);
            x16_has_normed = true;
          }
          if (!gemm::TiledF16Gemm(
                  static_cast<const __half*>(lw.ffn_gate_inp.tiled_f16), d_x16_,
                  d_router_logits_, n, cfg.expert_count, h, stream)) {
            FlintGemm(lw.ffn_gate_inp, d_normed_, d_x16_, d_wdq_scratch_,
                      wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                      d_router_logits_, n, cfg.expert_count, h, stream);
          }
        } else if (!rtr_fast) {
          FlintGemm(lw.ffn_gate_inp, d_normed_, d_x16_, d_wdq_scratch_,
                    wdq_scratch_bytes_, d_preq_scratch_, preq_scratch_bytes_,
                    d_router_logits_, n, cfg.expert_count, h, stream);
        }
        kernels::SigmoidTopKRouter(
            d_router_logits_, d_exp_ids_, d_exp_weights_, n, cfg.expert_count,
            cfg.expert_used_count, cfg.expert_weights_norm,
            cfg.expert_weights_scale, stream);
      }
      prof.MarkEnd(5, stream);

      prof.MarkStart(stream);
      const bool moe_fast_gu =
          (n == 1) &&
          lw.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
          lw.ffn_up_exps.type == core::GgmlType::kQ4_K &&
          lw.ffn_down_exps.type == core::GgmlType::kQ5_K &&
          kernels::MoeDecodeGateUpQ4KFast(
              lw.ffn_gate_exps.device, lw.ffn_up_exps.device, d_normed_,
              d_exp_ids_, d_act_scratch_, cfg.expert_used_count, h,
              cfg.expert_ffn_size, stream);
      const bool moe_fast_dn =
          moe_fast_gu &&
          kernels::MoeDecodeDownQ5KFast(
              lw.ffn_down_exps.device, d_act_scratch_, d_exp_ids_, d_down_e_,
              cfg.expert_used_count, h, cfg.expert_ffn_size, stream);
      const bool moe_verify_unique =
          (n >= 2u && n <= 8u) &&
          lw.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
          lw.ffn_up_exps.type == core::GgmlType::kQ4_K &&
          lw.ffn_down_exps.type == core::GgmlType::kQ5_K &&
          kernels::MoeVerifyQ4KQ5KUnique(
              lw.ffn_gate_exps.device, lw.ffn_up_exps.device,
              lw.ffn_down_exps.device, d_normed_, d_exp_ids_, d_act_scratch_,
              d_down_e_, d_unique_exp_, d_n_unique_, n, cfg.expert_count,
              cfg.expert_used_count, h, cfg.expert_ffn_size, stream);
      const bool decode_moe_ok =
          moe_fast_dn || moe_verify_unique ||
          ((n <= 8) &&
           gemm::LaunchDecodeMoeKQuant(
               lw.ffn_gate_exps.device, ToWeightType(lw.ffn_gate_exps.type),
               lw.ffn_up_exps.device, lw.ffn_down_exps.device,
               ToWeightType(lw.ffn_down_exps.type), d_normed_, d_exp_ids_,
               d_act_scratch_, d_down_e_, n, cfg.expert_used_count, h,
               cfg.expert_ffn_size, stream, moe_rows_hint));

      if (decode_moe_ok) {
        kernels::MoeEpilogueAdd2F32(d_down_e_, d_exp_weights_, d_shared_out_,
                                    d_hidden_, n, cfg.expert_used_count, h,
                                    stream);
        prof.MarkEnd(9, stream);
      } else {
        const std::size_t slots =
            static_cast<std::size_t>(n) * cfg.expert_used_count;
        gemm::ExpertCounts(d_exp_ids_, d_exp_counts_, n, cfg.expert_count,
                           cfg.expert_used_count, stream);
        gemm::RoutedCompact(d_exp_ids_, d_exp_counts_, d_pad_bounds_,
                            d_cursors_, d_rows_token_, d_rows_slot_, n,
                            cfg.expert_used_count, cfg.expert_count, stream);
        const bool small_batch = (n <= 8);
        const std::uint32_t tile_rows =
            small_batch ? 48U
                        : (slots >= static_cast<std::size_t>(24) * cfg.expert_count
                               ? 64U
                               : (slots >= static_cast<std::size_t>(16) * cfg.expert_count
                                      ? 48U
                                      : 16U));
        std::uint32_t max_tiles = 0;
        const std::uint32_t* d_nt_ptr = nullptr;
        if (small_batch) {
          kernels::FillSlotTiles(d_exp_ids_, d_tiles_, slots, stream);
          max_tiles = static_cast<std::uint32_t>(2 * slots);
        } else {
          if (!Check(hipMemsetAsync(d_n_tiles_, 0, sizeof(std::uint32_t),
                                    stream),
                     error_msg, "zero n_tiles")) {
            return false;
          }
          kernels::BuildRoutedTiles(d_exp_counts_, cfg.expert_count, tile_rows,
                                    d_tiles_, d_n_tiles_, stream);
          max_tiles = static_cast<std::uint32_t>(
              std::min<std::size_t>(
                  tile_cap_,
                  (slots + tile_rows - 1) / tile_rows + cfg.expert_count + 1));
          d_nt_ptr = d_n_tiles_;
        }
        const std::uint32_t eff = cfg.expert_ffn_size;
        if (!x16_has_normed) {
          gemm::ConvertF32ToF16(d_normed_, d_x16_,
                                static_cast<std::size_t>(n) * h, stream);
        }
        prof.MarkEnd(9, stream);
        prof.MarkStart(stream);
        const bool pair_ok =
            use_pair &&
            lw.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
            lw.ffn_up_exps.type == core::GgmlType::kQ4_K &&
            gemm::RoutedF16PairGemm(
                lw.ffn_gate_exps.device, lw.ffn_up_exps.device,
                ToWeightType(lw.ffn_gate_exps.type), d_x16_, d_tiles_,
                max_tiles, tile_rows, d_pad_bounds_, d_rows_token_, d_rows_slot_,
                d_routed_act16_, eff, h, stream, d_nt_ptr);
        if (!pair_ok) {
          gemm::RoutedF16Gemm(
              lw.ffn_gate_exps.device, ToWeightType(lw.ffn_gate_exps.type),
              d_x16_, d_tiles_, max_tiles, tile_rows, d_pad_bounds_,
              d_rows_token_, d_rows_slot_, nullptr, d_act_scratch_, nullptr, eff,
              h, stream, d_nt_ptr);
          gemm::RoutedF16Gemm(
              lw.ffn_up_exps.device, ToWeightType(lw.ffn_up_exps.type), d_x16_,
              d_tiles_, max_tiles, tile_rows, d_pad_bounds_, d_rows_token_,
              d_rows_slot_, d_act_scratch_, nullptr, d_routed_act16_, eff, h,
              stream, d_nt_ptr);
        }
        prof.MarkEnd(6, stream);
        prof.MarkStart(stream);
        const bool need_f32_down =
            nan_check && (nan_all || l >= 46U);
        auto* down_f16 = reinterpret_cast<__half*>(d_down_e_);
        const bool use_f16_down = !need_f32_down;
        if (use_f16_down) {
          gemm::RoutedF16Gemm(
              lw.ffn_down_exps.device, ToWeightType(lw.ffn_down_exps.type),
              d_routed_act16_, d_tiles_, max_tiles, tile_rows, d_pad_bounds_,
              d_rows_slot_, d_rows_slot_, nullptr, nullptr, down_f16, h, eff,
              stream, d_nt_ptr);
        } else {
          gemm::RoutedF16Gemm(
              lw.ffn_down_exps.device, ToWeightType(lw.ffn_down_exps.type),
              d_routed_act16_, d_tiles_, max_tiles, tile_rows, d_pad_bounds_,
              d_rows_slot_, d_rows_slot_, nullptr, d_down_e_, nullptr, h, eff,
              stream, d_nt_ptr);
        }
        prof.MarkEnd(8, stream);
        prof.MarkStart(stream);

        if (need_f32_down) {
          kernels::FlagNonFiniteTokens(
              d_down_e_, n, static_cast<std::size_t>(cfg.expert_used_count) * h,
              d_tok_flags_, stream);
          std::vector<std::uint8_t> tok_flags(n, 0);
          if (!Check(hipMemcpyAsync(tok_flags.data(), d_tok_flags_, n,
                                    hipMemcpyDeviceToHost, stream),
                     error_msg, "copy token flags") ||
              !Check(hipStreamSynchronize(stream), error_msg,
                     "sync token flags")) {
            return false;
          }
          std::uint32_t ovf_count = 0;
          for (std::uint32_t t = 0; t < n; ++t) {
            if (tok_flags[t] == 0) continue;
            ++ovf_count;
            const std::size_t used = cfg.expert_used_count;
            if (!gemm::LaunchDecodeMoeKQuant(
                    lw.ffn_gate_exps.device, ToWeightType(lw.ffn_gate_exps.type),
                    lw.ffn_up_exps.device, lw.ffn_down_exps.device,
                    ToWeightType(lw.ffn_down_exps.type),
                    d_normed_ + static_cast<std::size_t>(t) * h,
                    d_exp_ids_ + t * used, d_act_scratch_ + t * used * eff,
                    d_down_e_ + t * used * h, 1, cfg.expert_used_count, h, eff,
                    stream, moe_rows_hint)) {
              if (error_msg != nullptr) {
                *error_msg = "flint MoE: F16 routed overflow and no F32 fallback";
              }
              return false;
            }
          }
          (void)ovf_count;
        }
        if (use_f16_down) {
          kernels::MoeEpilogueAdd2F16(down_f16, d_exp_weights_, d_shared_out_,
                                      d_hidden_, n, cfg.expert_used_count, h,
                                      stream);
        } else {
          kernels::MoeEpilogueAdd2F32(d_down_e_, d_exp_weights_, d_shared_out_,
                                      d_hidden_, n, cfg.expert_used_count, h,
                                      stream);
        }
        prof.MarkEnd(9, stream);
      }
    }
    if (tap_sink != nullptr && tap_sink->fn) {
      for (const std::uint32_t tl : tap_sink->layers) {
        if (tl == l) {
          tap_sink->fn(l, d_hidden_, n, start_pos);
          break;
        }
      }
    }
  }

  prof.MarkStart(stream);
  if (all_row_logits && n <= kMaxVerify) {
    kernels::RmsNorm(d_hidden_,
                     static_cast<const float*>(w.output_norm.device), d_normed_,
                     n, h, cfg.rms_norm_eps, stream);
    FlintGemm(w.output, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
              d_preq_scratch_, preq_scratch_bytes_, d_verify_logits_, n,
              cfg.vocab_size, h, stream);
    if (!Check(hipMemcpyAsync(d_logits_,
                              d_verify_logits_ +
                                  static_cast<std::size_t>(n - 1) * cfg.vocab_size,
                              cfg.vocab_size * sizeof(float),
                              hipMemcpyDeviceToDevice, stream),
               error_msg, "copy last verify logit")) {
      return false;
    }
  } else {
    const float* last_hidden = d_hidden_ + static_cast<std::size_t>(n - 1) * h;
    kernels::RmsNorm(last_hidden,
                     static_cast<const float*>(w.output_norm.device), d_normed_,
                     1, h, cfg.rms_norm_eps, stream);
    FlintGemm(w.output, d_normed_, d_x16_, d_wdq_scratch_, wdq_scratch_bytes_,
              d_preq_scratch_, preq_scratch_bytes_, d_logits_, 1, cfg.vocab_size,
              h, stream);
  }
  prof.MarkEnd(7, stream);
  prof.Report();
  return true;
}

bool Session::EnqueueLogitsCopy(hipStream_t stream, std::string* error_msg) {
  const auto& cfg = model_->weights_->config;
  return Check(hipMemcpyAsync(host_logits_.data(), d_logits_,
                              cfg.vocab_size * sizeof(float),
                              hipMemcpyDeviceToHost, stream),
               error_msg, "copy logits");
}

bool Session::ForwardTokens(std::span<const std::int32_t> tokens,
                            std::uint32_t start_pos, std::string* error_msg) {
  if (!EnqueueForward(tokens, start_pos, stream_, error_msg) ||
      !EnqueueLogitsCopy(stream_, error_msg) ||
      !Check(hipStreamSynchronize(stream_), error_msg, "sync forward")) {
    return false;
  }
  return true;
}

static_assert(kMaxChunk == Session::MaxChunkTokens(),
              "Session::MaxChunkTokens() must match kMaxChunk");

core::engine::BatchExecStatus Session::AdvanceBatchWithChunk(
    std::span<Session* const> lanes, std::span<const std::int32_t> tokens,
    Session* chunk, std::span<const std::int32_t> prefix, std::size_t offset,
    std::string* error_msg) {
  const auto refuse = [&](const char* why) {
    if (error_msg != nullptr) *error_msg = std::string("flint batch refused: ") + why;
    return core::engine::BatchExecStatus::kRefused;
  };
  if (lanes.size() != tokens.size()) return refuse("lane/token count mismatch");
  if (lanes.empty() && chunk == nullptr) return refuse("nothing to run");
  const Model* model =
      chunk != nullptr ? chunk->model_.get() : lanes.front()->model_.get();
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    Session* lane = lanes[i];
    if (lane == nullptr || lane == chunk || lane->model_.get() != model) {
      return refuse("invalid lane");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (lanes[j] == lane) return refuse("duplicate lane");
    }
    if (lane->history_.empty() ||
        lane->history_.size() + 1 > model->MaxContext()) {
      return refuse("lane has no retained prefix or would overflow the context");
    }
  }
  if (chunk != nullptr) {
    if (prefix.size() <= offset || prefix.size() - offset > kMaxChunk ||
        prefix.size() > model->MaxContext() ||
        chunk->history_.size() != offset ||
        !std::equal(chunk->history_.begin(), chunk->history_.end(),
                    prefix.begin())) {
      return refuse("chunk does not continue the retained prefix");
    }
  }

  hipStream_t stream =
      chunk != nullptr ? chunk->stream_ : lanes.front()->stream_;
  const auto fail = [&]() {
    (void)hipStreamSynchronize(stream);
    return core::engine::BatchExecStatus::kError;
  };
  const std::uint32_t B = static_cast<std::uint32_t>(lanes.size());
  const bool can_batch =
      (B >= 2U && B <= kMaxVerify &&
       [&]() {
         const bool blk = lanes[0]->kv_blocked_;
         for (std::uint32_t i = 1; i < B; ++i) {
           if (lanes[i]->kv_blocked_ != blk) return false;
         }
         return true;
       }());
  if (!can_batch) {
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      if (!lanes[i]->EnqueueForward(
              tokens.subspan(i, 1),
              static_cast<std::uint32_t>(lanes[i]->history_.size()), stream,
              error_msg)) {
        return fail();
      }
    }
  } else {
    // True batched decode: share every dense weight (wqkv/wo/shexp/router/
    // dense0-1/lm_head) once across all B lanes and union MoE routed expert
    // reads via MoeVerifyQ4KQ5KUnique.
    namespace gemm = core::compute::gemm;
    Session* lead = lanes[0];
    const auto& w = *model->weights_;
    const auto& cfg = w.config;
    const std::uint32_t h = cfg.hidden_size;
    const std::uint32_t q_heads = cfg.num_q_heads;
    const std::uint32_t q_dim = q_heads * cfg.head_dim;
    const std::uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
    const float attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));
    const std::uint32_t moe_rows_hint = 256U;
    std::uint32_t pos[kMaxVerify]{};
    for (std::uint32_t i = 0; i < B; ++i) {
      pos[i] = static_cast<std::uint32_t>(lanes[i]->history_.size());
      if (lanes[i]->write_hook_ != nullptr) {
        lanes[i]->write_hook_(lanes[i]->write_user_, pos[i], pos[i] + 1U);
      }
    }
    if (!Check(hipMemcpyAsync(lead->d_tokens_, tokens.data(),
                              B * sizeof(std::int32_t), hipMemcpyHostToDevice,
                              stream),
               error_msg, "batch copy tokens")) {
      return fail();
    }
    if (lead->kv_blocked_) {
      for (std::uint32_t i = 0; i < B; ++i) {
        if (!Check(hipMemcpyAsync(lanes[i]->d_pos_, &pos[i],
                                  sizeof(std::uint32_t), hipMemcpyHostToDevice,
                                  stream),
                   error_msg, "batch copy d_pos")) {
          return fail();
        }
      }
    }
    gemm::EmbedGather(w.token_embd.device, static_cast<int>(w.token_embd.type),
                      lead->d_tokens_, lead->d_hidden_, B, h, stream);

    for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
      const auto& lw = w.layers[l];
      kernels::RmsNorm(lead->d_hidden_,
                       static_cast<const float*>(lw.attn_norm.device),
                       lead->d_normed_, B, h, cfg.rms_norm_eps, stream);
      const bool qkv_fused =
          lw.wq.type == core::GgmlType::kQ8_0 &&
          lw.wk.type == core::GgmlType::kQ8_0 &&
          lw.wv.type == core::GgmlType::kQ8_0 &&
          lead->preq_scratch_bytes_ >= gemm::NarrowQ80PrequantBytes(B, h) &&
          gemm::PrequantizeQ8_1(lead->d_normed_, lead->d_preq_scratch_, B, h,
                                stream) == 0 &&
          gemm::LaunchNarrowQ80QkvDecode(
              lw.wq.device, lw.wk.device, lw.wv.device, lead->d_preq_scratch_,
              lead->d_q_, lead->d_k_, lead->d_v_, h, q_dim, kv_dim, B,
              gemm::NarrowQ80PrequantStrideBlocks(h), stream);
      if (!qkv_fused) {
        FlintGemm(lw.wq, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
                  lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                  lead->preq_scratch_bytes_, lead->d_q_, B, q_dim, h, stream);
        FlintGemm(lw.wk, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
                  lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                  lead->preq_scratch_bytes_, lead->d_k_, B, kv_dim, h, stream);
        FlintGemm(lw.wv, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
                  lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                  lead->preq_scratch_bytes_, lead->d_v_, B, kv_dim, h, stream);
      }

      const auto* sinks = static_cast<const float*>(lw.attn_sinks.device);
      const std::uint32_t swa = lw.is_swa ? cfg.sliding_window : 0U;
      for (std::uint32_t i = 0; i < B; ++i) {
        float* qi = lead->d_q_ + static_cast<std::size_t>(i) * q_dim;
        float* ki = lead->d_k_ + static_cast<std::size_t>(i) * kv_dim;
        float* vi = lead->d_v_ + static_cast<std::size_t>(i) * kv_dim;
        float* oi = lead->d_attn_out_ + static_cast<std::size_t>(i) * q_dim;
        kernels::HeadRmsNormRope(
            qi, static_cast<const float*>(lw.attn_q_norm.device), ki,
            static_cast<const float*>(lw.attn_k_norm.device), 1, pos[i],
            q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps,
            lw.has_rope, cfg.rope_theta, stream);
        if (lanes[i]->kv_blocked_) {
          namespace blocked = core::compute::blocked_kv;
          namespace bsplit = core::compute::blocked_splitk;
          const float k_range = lanes[i]->kv_key_4bit_ ? 7.0F : 127.0F;
          const float v_range = lanes[i]->kv_value_4bit_ ? 7.0F : 127.0F;
          blocked::QuantizeKvRows(ki, kv_dim, cfg.head_dim, lanes[i]->k_bk_[l],
                                  kv_dim, cfg.num_kv_heads, cfg.head_dim, 1,
                                  blocked::KvCodec::kQ8, k_range,
                                  lanes[i]->k_bb_, lanes[i]->d_pos_, stream);
          blocked::QuantizeKvRows(vi, kv_dim, cfg.head_dim, lanes[i]->v_bv_[l],
                                  kv_dim, cfg.num_kv_heads, cfg.head_dim, 1,
                                  blocked::KvCodec::kQ8, v_range,
                                  lanes[i]->v_bb_, lanes[i]->d_pos_, stream);
          bool ok =
              cfg.head_dim == 128 &&
              bsplit::AttentionBlockedSinkRowChunk<bsplit::KvCodecQ8, 128>(
                  qi, lanes[i]->k_bk_[l], lanes[i]->v_bv_[l], sinks, oi, 1,
                  pos[i], q_heads, cfg.num_kv_heads, cfg.head_dim, swa, stream,
                  attn_scale, reinterpret_cast<float*>(lead->d_attn_partials_),
                  lead->attn_partials_bytes_, 128u, lanes[i]->k_bb_,
                  lanes[i]->v_bb_);
          if (!ok) {
            const std::uint32_t kv_len = pos[i] + 1U;
            const std::uint32_t row0 =
                (swa > 0 && pos[i] >= swa) ? (pos[i] - swa + 1U) : 0U;
            const std::size_t k_rb =
                blocked::KvBlockedRowBytes(kv_dim, lanes[i]->k_bb_);
            const std::size_t v_rb =
                blocked::KvBlockedRowBytes(kv_dim, lanes[i]->v_bb_);
            const std::size_t f16_off = static_cast<std::size_t>(row0) * kv_dim;
            (void)blocked::DequantizeKvRows(
                lanes[i]->k_bk_[l] + static_cast<std::size_t>(row0) * k_rb,
                lead->stage_k_ + f16_off,
                lanes[i]->v_bv_[l] + static_cast<std::size_t>(row0) * v_rb,
                lead->stage_v_ + f16_off, (kv_len - row0) * cfg.num_kv_heads,
                cfg.head_dim, lanes[i]->k_bb_, lanes[i]->v_bb_,
                blocked::KvCodec::kQ8, stream);
            kernels::F16AttentionSinkPrefill(
                qi, lead->stage_k_, lead->stage_v_, sinks, oi, 1, pos[i], swa,
                q_heads, cfg.num_kv_heads, cfg.head_dim, attn_scale, stream);
          }
        } else {
          auto* kc = static_cast<__half*>(lanes[i]->k_cache_[l]);
          auto* vc = static_cast<__half*>(lanes[i]->v_cache_[l]);
          kernels::StoreKvF16(ki, vi, kc, vc, 1, pos[i], cfg.num_kv_heads,
                              cfg.head_dim, stream);
          const bool ok =
              core::compute::flash_sink::FlashSinkDecodeKernelSingleton()
                  .Decode({qi, kc, vc, sinks, oi, 1, pos[i], pos[i] + 1U,
                           q_heads, cfg.num_kv_heads, cfg.head_dim, swa,
                           attn_scale, stream, lead->d_attn_partials_,
                           lead->attn_partials_bytes_});
          if (!ok) {
            kernels::F16AttentionSinkPrefill(
                qi, kc, vc, sinks, oi, 1, pos[i], swa, q_heads,
                cfg.num_kv_heads, cfg.head_dim, attn_scale, stream);
          }
        }
      }

      FlintGemm(lw.wo, lead->d_attn_out_, lead->d_x16_, lead->d_wdq_scratch_,
                lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                lead->preq_scratch_bytes_, lead->d_proj_out_, B, h, q_dim,
                stream);
      kernels::AddResidual(lead->d_hidden_, lead->d_proj_out_,
                           static_cast<std::size_t>(B) * h, stream);
      kernels::RmsNorm(lead->d_hidden_,
                       static_cast<const float*>(lw.ffn_norm.device),
                       lead->d_normed_, B, h, cfg.rms_norm_eps, stream);

      if (!lw.is_moe) {
        const std::uint32_t ff = cfg.intermediate_size;
        FlintGemm(lw.ffn_gate, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_gate_, B, ff, h, stream);
        FlintGemm(lw.ffn_up, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_up_, B, ff, h, stream);
        kernels::SiluMul(lead->d_mlp_gate_, lead->d_mlp_up_, lead->d_mlp_gate_,
                         static_cast<std::size_t>(B) * ff, stream);
        FlintGemm(lw.ffn_down, lead->d_mlp_gate_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_out_, B, h, ff, stream);
        kernels::AddResidual(lead->d_hidden_, lead->d_mlp_out_,
                             static_cast<std::size_t>(B) * h, stream);
      } else {
        const std::uint32_t sff = cfg.shared_expert_ffn_size;
        FlintGemm(lw.ffn_gate_shexp, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_gate_, B, sff, h, stream);
        FlintGemm(lw.ffn_up_shexp, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_up_, B, sff, h, stream);
        kernels::SiluMul(lead->d_mlp_gate_, lead->d_mlp_up_, lead->d_mlp_gate_,
                         static_cast<std::size_t>(B) * sff, stream);
        FlintGemm(lw.ffn_down_shexp, lead->d_mlp_gate_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_shared_out_, B, h, sff, stream);

        if (lw.ffn_gate_inp.type == core::GgmlType::kF16) {
          kernels::F16Gemv(static_cast<const __half*>(lw.ffn_gate_inp.device),
                           lead->d_normed_, lead->d_router_logits_, B,
                           cfg.expert_count, h, stream);
        } else if (lw.ffn_gate_inp.type != core::GgmlType::kF32 ||
                   !gemm::LaunchRouterStaggerGemv(
                       lead->d_normed_,
                       static_cast<const float*>(lw.ffn_gate_inp.device),
                       lead->d_router_logits_, B, cfg.expert_count, h,
                       stream)) {
          FlintGemm(lw.ffn_gate_inp, lead->d_normed_, lead->d_x16_,
                    lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                    lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                    lead->d_router_logits_, B, cfg.expert_count, h, stream);
        }
        kernels::SigmoidTopKRouter(
            lead->d_router_logits_, lead->d_exp_ids_, lead->d_exp_weights_, B,
            cfg.expert_count, cfg.expert_used_count, cfg.expert_weights_norm,
            cfg.expert_weights_scale, stream);

        const bool moe_unique =
            lw.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
            lw.ffn_up_exps.type == core::GgmlType::kQ4_K &&
            lw.ffn_down_exps.type == core::GgmlType::kQ5_K &&
            kernels::MoeVerifyQ4KQ5KUnique(
                lw.ffn_gate_exps.device, lw.ffn_up_exps.device,
                lw.ffn_down_exps.device, lead->d_normed_, lead->d_exp_ids_,
                lead->d_act_scratch_, lead->d_down_e_, lead->d_unique_exp_,
                lead->d_n_unique_, B, cfg.expert_count, cfg.expert_used_count,
                h, cfg.expert_ffn_size, stream);
        if (!moe_unique &&
            !gemm::LaunchDecodeMoeKQuant(
                lw.ffn_gate_exps.device, ToWeightType(lw.ffn_gate_exps.type),
                lw.ffn_up_exps.device, lw.ffn_down_exps.device,
                ToWeightType(lw.ffn_down_exps.type), lead->d_normed_,
                lead->d_exp_ids_, lead->d_act_scratch_, lead->d_down_e_, B,
                cfg.expert_used_count, h, cfg.expert_ffn_size, stream,
                moe_rows_hint)) {
          if (error_msg != nullptr) {
            *error_msg = "flint batch MoE decode failed";
          }
          return fail();
        }
        kernels::MoeEpilogueAdd2F32(lead->d_down_e_, lead->d_exp_weights_,
                                    lead->d_shared_out_, lead->d_hidden_, B,
                                    cfg.expert_used_count, h, stream);
      }
    }

    kernels::RmsNorm(lead->d_hidden_,
                     static_cast<const float*>(w.output_norm.device),
                     lead->d_normed_, B, h, cfg.rms_norm_eps, stream);
    FlintGemm(w.output, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
              lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
              lead->preq_scratch_bytes_, lead->d_verify_logits_, B,
              cfg.vocab_size, h, stream);
    for (std::uint32_t i = 0; i < B; ++i) {
      const float* row = lead->d_verify_logits_ +
                         static_cast<std::size_t>(i) * cfg.vocab_size;
      if (!Check(hipMemcpyAsync(lanes[i]->d_logits_, row,
                                cfg.vocab_size * sizeof(float),
                                hipMemcpyDeviceToDevice, stream),
                 error_msg, "batch copy lane logits d2d")) {
        return fail();
      }
    }
  }
  if (chunk != nullptr &&
      !chunk->EnqueueForward(prefix.subspan(offset),
                             static_cast<std::uint32_t>(offset), stream,
                             error_msg)) {
    return fail();
  }
  for (Session* lane : lanes) {
    if (!lane->EnqueueLogitsCopy(stream, error_msg)) return fail();
  }
  if (chunk != nullptr && !chunk->EnqueueLogitsCopy(stream, error_msg)) {
    return fail();
  }
  if (!Check(hipStreamSynchronize(stream), error_msg, "sync batch forward")) {
    return core::engine::BatchExecStatus::kError;
  }

  for (std::size_t i = 0; i < lanes.size(); ++i) {
    lanes[i]->history_.push_back(tokens[i]);
  }
  if (chunk != nullptr) chunk->history_.assign(prefix.begin(), prefix.end());
  return core::engine::BatchExecStatus::kExecuted;
}

bool Session::VerifyBatch(std::span<const VerifyBatchItem> items,
                          std::vector<std::vector<std::int32_t>>& best_out,
                          std::vector<std::uint32_t>& row_offsets_out,
                          std::string* error_msg) {
  const auto fail = [&](const std::string& msg) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = msg;
    return false;
  };
  const std::size_t B = items.size();
  if (B < 2 || B > kMaxVerify) {
    return fail("flint VerifyBatch requires 2..kMaxVerify lanes");
  }
  Session* lead = items[0].session;
  if (lead == nullptr) return fail("flint VerifyBatch null lead session");
  const Model* model = lead->model_.get();
  const bool kv_blocked = lead->kv_blocked_;
  row_offsets_out.assign(B, 0);
  std::uint32_t total_rows = 0;
  std::vector<std::int32_t> flat_tokens;
  flat_tokens.reserve(kMaxVerifyBatch);
  for (std::size_t i = 0; i < B; ++i) {
    const auto& it = items[i];
    if (it.session == nullptr || it.session->model_.get() != model ||
        it.session->kv_blocked_ != kv_blocked) {
      return fail("flint VerifyBatch incompatible lane session");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == it.session) {
        return fail("flint VerifyBatch duplicate lane session");
      }
    }
    const std::uint32_t n_i = static_cast<std::uint32_t>(it.tokens.size());
    if (n_i == 0 || n_i > kMaxVerify) {
      return fail("flint VerifyBatch invalid lane token count");
    }
    if (it.start_pos > it.session->history_.size() ||
        it.start_pos + n_i > model->MaxContext()) {
      return fail("flint VerifyBatch lane position out of range");
    }
    if (total_rows + n_i > kMaxVerifyBatch) {
      return fail("flint VerifyBatch exceeds kMaxVerifyBatch rows");
    }
    row_offsets_out[i] = total_rows;
    total_rows += n_i;
    flat_tokens.insert(flat_tokens.end(), it.tokens.begin(), it.tokens.end());
  }

  namespace gemm = core::compute::gemm;
  const auto& w = *model->weights_;
  const auto& cfg = w.config;
  const std::uint32_t h = cfg.hidden_size;
  const std::uint32_t q_heads = cfg.num_q_heads;
  const std::uint32_t q_dim = q_heads * cfg.head_dim;
  const std::uint32_t kv_dim = cfg.num_kv_heads * cfg.head_dim;
  const std::uint32_t qkv_dim = q_dim + 2U * kv_dim;
  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(cfg.head_dim));
  const std::uint32_t moe_rows_hint = 256U;
  const bool use_w8a8 = (total_rows > 8U);
  const bool use_tiled = (total_rows > 8U);
  const bool use_pair = true;
  const bool nan_check = true;
  hipStream_t stream = lead->stream_;

  // Lazily allocate the shared batch-verify logits/argmax buffers on `lead`.
  if (lead->verify_batch_logits_cap_ < total_rows) {
    const std::uint32_t cap = kMaxVerifyBatch;
    if (lead->d_verify_batch_logits_ != nullptr) {
      (void)hipFree(lead->d_verify_batch_logits_);
      lead->d_verify_batch_logits_ = nullptr;
    }
    if (lead->d_verify_batch_argmax_ != nullptr) {
      (void)hipFree(lead->d_verify_batch_argmax_);
      lead->d_verify_batch_argmax_ = nullptr;
    }
    if (lead->d_verify_batch_argmax_parts_ != nullptr) {
      (void)hipFree(lead->d_verify_batch_argmax_parts_);
      lead->d_verify_batch_argmax_parts_ = nullptr;
    }
    lead->verify_batch_logits_cap_ = 0;
    const std::size_t logits_bytes =
        static_cast<std::size_t>(cap) * cfg.vocab_size * sizeof(float);
    const std::size_t argmax_bytes =
        static_cast<std::size_t>(cap) * sizeof(std::int32_t);
    const std::size_t parts_bytes =
        static_cast<std::size_t>(cap) * 8ULL * 8ULL;
    if (!Check(hipMalloc(reinterpret_cast<void**>(&lead->d_verify_batch_logits_),
                         logits_bytes),
               error_msg, "d_verify_batch_logits") ||
        !Check(hipMalloc(reinterpret_cast<void**>(&lead->d_verify_batch_argmax_),
                         argmax_bytes),
               error_msg, "d_verify_batch_argmax") ||
        !Check(hipMalloc(&lead->d_verify_batch_argmax_parts_, parts_bytes),
               error_msg, "d_verify_batch_argmax_parts")) {
      return false;
    }
    lead->verify_batch_logits_cap_ = cap;
  }

  for (std::size_t i = 0; i < B; ++i) {
    Session* s = items[i].session;
    const std::uint32_t n_i = static_cast<std::uint32_t>(items[i].tokens.size());
    s->history_.resize(items[i].start_pos);
    if (s->write_hook_ != nullptr) {
      s->write_hook_(s->write_user_, items[i].start_pos,
                     items[i].start_pos + n_i);
    }
  }

  if (!Check(hipMemcpyAsync(lead->d_tokens_, flat_tokens.data(),
                            total_rows * sizeof(std::int32_t),
                            hipMemcpyHostToDevice, stream),
             error_msg, "VerifyBatch copy tokens")) {
    return false;
  }
  if (kv_blocked) {
    for (std::size_t i = 0; i < B; ++i) {
      const std::uint32_t p = items[i].start_pos;
      if (!Check(hipMemcpyAsync(items[i].session->d_pos_, &p,
                                sizeof(std::uint32_t), hipMemcpyHostToDevice,
                                stream),
                 error_msg, "VerifyBatch copy d_pos")) {
        return false;
      }
    }
  }

  auto dense_prefill_w8a8 = [&](const TensorRef& wt, const float* x_f32,
                                bool x_already_quant, float* y,
                                std::uint32_t m, std::uint32_t k,
                                bool prefer_w8a8 = false) -> bool {
    if (!prefer_w8a8 && use_tiled && wt.tiled_f16 != nullptr) {
      if (!x_already_quant) {
        gemm::ConvertF32ToF16(x_f32, lead->d_x16_,
                              static_cast<std::size_t>(total_rows) * k, stream);
      }
      if (gemm::TiledF16Gemm(static_cast<const __half*>(wt.tiled_f16),
                             lead->d_x16_, y, total_rows, m, k, stream)) {
        return true;
      }
    }
    if (use_w8a8 && wt.type == core::GgmlType::kQ8_0) {
      if (!x_already_quant) {
        gemm::QuantizeQ8Tiled(x_f32, lead->d_q8_tiled_, total_rows, k, stream);
      }
      if (gemm::W8A8Gemm(wt.device, lead->d_q8_tiled_, y, total_rows, m, k,
                         stream)) {
        return true;
      }
    }
    return false;
  };

  gemm::EmbedGather(w.token_embd.device, static_cast<int>(w.token_embd.type),
                    lead->d_tokens_, lead->d_hidden_, total_rows, h, stream);

  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    const auto& lw = w.layers[l];
    const bool qkv_tiled_path = (use_tiled && lw.wqkv_tiled_f16 != nullptr);
    if (qkv_tiled_path) {
      kernels::RmsNormToF16(lead->d_hidden_,
                            static_cast<const float*>(lw.attn_norm.device),
                            nullptr, lead->d_x16_, total_rows, h,
                            cfg.rms_norm_eps, stream);
    } else {
      kernels::RmsNorm(lead->d_hidden_,
                       static_cast<const float*>(lw.attn_norm.device),
                       lead->d_normed_, total_rows, h, cfg.rms_norm_eps,
                       stream);
    }

    bool qkv_did_fused_tiled = false;
    const bool qkv_fused_ok =
        !qkv_tiled_path &&
        (total_rows <= 8U) &&
        lw.wq.type == core::GgmlType::kQ8_0 &&
        lw.wk.type == core::GgmlType::kQ8_0 &&
        lw.wv.type == core::GgmlType::kQ8_0 &&
        lead->preq_scratch_bytes_ >= gemm::NarrowQ80PrequantBytes(total_rows, h) &&
        gemm::PrequantizeQ8_1(lead->d_normed_, lead->d_preq_scratch_,
                              total_rows, h, stream) == 0 &&
        gemm::LaunchNarrowQ80QkvDecode(
            lw.wq.device, lw.wk.device, lw.wv.device, lead->d_preq_scratch_,
            lead->d_q_, lead->d_k_, lead->d_v_, h, q_dim, kv_dim, total_rows,
            gemm::NarrowQ80PrequantStrideBlocks(h), stream);
    if (!qkv_fused_ok) {
      if (qkv_tiled_path) {
        qkv_did_fused_tiled = gemm::TiledF16Gemm(
            static_cast<const __half*>(lw.wqkv_tiled_f16), lead->d_x16_,
            lead->d_qkv_, total_rows, qkv_dim, h, stream);
      }
      if (!qkv_did_fused_tiled && use_tiled && lw.wq.tiled_f16 != nullptr &&
          lw.wk.tiled_f16 != nullptr && lw.wv.tiled_f16 != nullptr) {
        if (!qkv_tiled_path) {
          gemm::ConvertF32ToF16(lead->d_normed_, lead->d_x16_,
                                static_cast<std::size_t>(total_rows) * h,
                                stream);
        }
        (void)dense_prefill_w8a8(lw.wq, lead->d_normed_, true, lead->d_q_,
                                 q_dim, h);
        (void)dense_prefill_w8a8(lw.wk, lead->d_normed_, true, lead->d_k_,
                                 kv_dim, h);
        (void)dense_prefill_w8a8(lw.wv, lead->d_normed_, true, lead->d_v_,
                                 kv_dim, h);
      } else if (!qkv_did_fused_tiled) {
        FlintGemm(lw.wq, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
                  lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                  lead->preq_scratch_bytes_, lead->d_q_, total_rows, q_dim, h,
                  stream);
        FlintGemm(lw.wk, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
                  lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                  lead->preq_scratch_bytes_, lead->d_k_, total_rows, kv_dim, h,
                  stream);
        FlintGemm(lw.wv, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
                  lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                  lead->preq_scratch_bytes_, lead->d_v_, total_rows, kv_dim, h,
                  stream);
      }
    }

    const auto* sinks = static_cast<const float*>(lw.attn_sinks.device);
    const std::uint32_t swa = lw.is_swa ? cfg.sliding_window : 0U;
    for (std::size_t i = 0; i < B; ++i) {
      Session* s = items[i].session;
      const std::uint32_t off = row_offsets_out[i];
      const std::uint32_t n_i = static_cast<std::uint32_t>(items[i].tokens.size());
      const std::uint32_t sp = items[i].start_pos;
      float* qi = lead->d_q_ + static_cast<std::size_t>(off) * q_dim;
      float* ki = lead->d_k_ + static_cast<std::size_t>(off) * kv_dim;
      float* vi = lead->d_v_ + static_cast<std::size_t>(off) * kv_dim;
      float* oi = lead->d_attn_out_ + static_cast<std::size_t>(off) * q_dim;
      if (qkv_did_fused_tiled) {
        kernels::SplitQkvHeadRmsNormRope(
            lead->d_qkv_ + static_cast<std::size_t>(off) * qkv_dim, qi,
            static_cast<const float*>(lw.attn_q_norm.device), ki,
            static_cast<const float*>(lw.attn_k_norm.device), vi, n_i, sp,
            q_heads, cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps,
            lw.has_rope, cfg.rope_theta, stream);
      } else {
        kernels::HeadRmsNormRope(
            qi, static_cast<const float*>(lw.attn_q_norm.device), ki,
            static_cast<const float*>(lw.attn_k_norm.device), n_i, sp, q_heads,
            cfg.num_kv_heads, cfg.head_dim, cfg.rms_norm_eps, lw.has_rope,
            cfg.rope_theta, stream);
      }

      if (kv_blocked) {
        namespace blocked = core::compute::blocked_kv;
        namespace bsplit = core::compute::blocked_splitk;
        const float k_range = s->kv_key_4bit_ ? 7.0F : 127.0F;
        const float v_range = s->kv_value_4bit_ ? 7.0F : 127.0F;
        blocked::QuantizeKvRows(ki, kv_dim, cfg.head_dim, s->k_bk_[l], kv_dim,
                                cfg.num_kv_heads, cfg.head_dim, n_i,
                                blocked::KvCodec::kQ8, k_range, s->k_bb_,
                                s->d_pos_, stream);
        blocked::QuantizeKvRows(vi, kv_dim, cfg.head_dim, s->v_bv_[l], kv_dim,
                                cfg.num_kv_heads, cfg.head_dim, n_i,
                                blocked::KvCodec::kQ8, v_range, s->v_bb_,
                                s->d_pos_, stream);
        bool attn_done = (cfg.head_dim == 128);
        if (attn_done) {
          for (std::uint32_t t = 0; t < n_i; ++t) {
            if (!bsplit::AttentionBlockedSinkRowChunk<bsplit::KvCodecQ8, 128>(
                    qi + static_cast<std::size_t>(t) * q_dim, s->k_bk_[l],
                    s->v_bv_[l], sinks,
                    oi + static_cast<std::size_t>(t) * q_dim, 1, sp + t,
                    q_heads, cfg.num_kv_heads, cfg.head_dim, swa, stream,
                    attn_scale, reinterpret_cast<float*>(lead->d_attn_partials_),
                    lead->attn_partials_bytes_, 128u, s->k_bb_, s->v_bb_)) {
              attn_done = false;
              break;
            }
          }
        }
        if (!attn_done) {
          const std::uint32_t kv_len = sp + n_i;
          const std::uint32_t row0 =
              (swa > 0 && sp >= swa) ? (sp - swa + 1U) : 0U;
          const std::size_t k_rb = blocked::KvBlockedRowBytes(kv_dim, s->k_bb_);
          const std::size_t v_rb = blocked::KvBlockedRowBytes(kv_dim, s->v_bb_);
          const std::size_t f16_off = static_cast<std::size_t>(row0) * kv_dim;
          (void)blocked::DequantizeKvRows(
              s->k_bk_[l] + static_cast<std::size_t>(row0) * k_rb,
              lead->stage_k_ + f16_off,
              s->v_bv_[l] + static_cast<std::size_t>(row0) * v_rb,
              lead->stage_v_ + f16_off, (kv_len - row0) * cfg.num_kv_heads,
              cfg.head_dim, s->k_bb_, s->v_bb_, blocked::KvCodec::kQ8, stream);
          kernels::F16AttentionSinkPrefill(
              qi, lead->stage_k_, lead->stage_v_, sinks, oi, n_i, sp, swa,
              q_heads, cfg.num_kv_heads, cfg.head_dim, attn_scale, stream);
        }
      } else {
        auto* kc = static_cast<__half*>(s->k_cache_[l]);
        auto* vc = static_cast<__half*>(s->v_cache_[l]);
        kernels::StoreKvF16(ki, vi, kc, vc, n_i, sp, cfg.num_kv_heads,
                            cfg.head_dim, stream);
        const std::uint32_t span =
            (swa > 0 && sp + n_i > swa) ? swa : (sp + n_i);
        bool ok = (n_i >= 2u && span <= 512u &&
                   kernels::F16AttentionSinkVerify(
                       qi, kc, vc, sinks, oi, n_i, sp, swa, q_heads,
                       cfg.num_kv_heads, cfg.head_dim, attn_scale, stream));
        if (!ok) {
          ok = core::compute::flash_sink::FlashSinkDecodeKernelSingleton()
                   .Decode({qi, kc, vc, sinks, oi, n_i, sp, sp + n_i, q_heads,
                            cfg.num_kv_heads, cfg.head_dim, swa, attn_scale,
                            stream, lead->d_attn_partials_,
                            lead->attn_partials_bytes_});
        }
        if (!ok) {
          ok = true;
          for (std::uint32_t t = 0; t < n_i; ++t) {
            if (!core::compute::flash_sink::FlashSinkDecodeKernelSingleton()
                     .Decode({qi + static_cast<std::size_t>(t) * q_dim, kc, vc,
                              sinks, oi + static_cast<std::size_t>(t) * q_dim, 1,
                              sp + t, sp + t + 1, q_heads, cfg.num_kv_heads,
                              cfg.head_dim, swa, attn_scale, stream,
                              lead->d_attn_partials_,
                              lead->attn_partials_bytes_})) {
              ok = false;
              break;
            }
          }
        }
        if (!ok) {
          kernels::F16AttentionSinkPrefill(
              qi, kc, vc, sinks, oi, n_i, sp, swa, q_heads, cfg.num_kv_heads,
              cfg.head_dim, attn_scale, stream);
        }
      }
    }

    const bool ffn_want_f16 =
        use_tiled &&
        (!lw.is_moe ? (lw.ffn_gate.tiled_f16 != nullptr &&
                       lw.ffn_up.tiled_f16 != nullptr &&
                       lw.ffn_down.tiled_f16 != nullptr)
                    : (lw.ffn_gate_shexp.tiled_f16 != nullptr &&
                       lw.ffn_up_shexp.tiled_f16 != nullptr &&
                       lw.ffn_down_shexp.tiled_f16 != nullptr));
    const bool ffn_need_f32 = lw.is_moe && nan_check && (l >= 46U);
    if (!dense_prefill_w8a8(lw.wo, lead->d_attn_out_, false, lead->d_proj_out_,
                            h, q_dim, /*prefer_w8a8=*/true)) {
      FlintGemm(lw.wo, lead->d_attn_out_, lead->d_x16_, lead->d_wdq_scratch_,
                lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
                lead->preq_scratch_bytes_, lead->d_proj_out_, total_rows, h,
                q_dim, stream);
    }
    bool ffn_norm_did_f16 = false;
    if (ffn_want_f16) {
      kernels::AddResidualRmsNormToF16(
          lead->d_hidden_, lead->d_proj_out_,
          static_cast<const float*>(lw.ffn_norm.device),
          ffn_need_f32 ? lead->d_normed_ : nullptr, lead->d_x16_, total_rows, h,
          cfg.rms_norm_eps, stream);
      ffn_norm_did_f16 = true;
    } else {
      kernels::AddResidual(lead->d_hidden_, lead->d_proj_out_,
                           static_cast<std::size_t>(total_rows) * h, stream);
      kernels::RmsNorm(lead->d_hidden_,
                       static_cast<const float*>(lw.ffn_norm.device),
                       lead->d_normed_, total_rows, h, cfg.rms_norm_eps,
                       stream);
    }

    if (!lw.is_moe) {
      const std::uint32_t ff = cfg.intermediate_size;
      const bool tiled_ok = use_tiled && lw.ffn_gate.tiled_f16 != nullptr &&
                            lw.ffn_up.tiled_f16 != nullptr &&
                            lw.ffn_down.tiled_f16 != nullptr;
      if (tiled_ok) {
        if (!ffn_norm_did_f16) {
          gemm::ConvertF32ToF16(lead->d_normed_, lead->d_x16_,
                                static_cast<std::size_t>(total_rows) * h,
                                stream);
        }
        auto* act16 = reinterpret_cast<__half*>(lead->d_mlp_gate_);
        if (gemm::TiledF16SwiGlu(
                static_cast<const __half*>(lw.ffn_gate.tiled_f16),
                static_cast<const __half*>(lw.ffn_up.tiled_f16), lead->d_x16_,
                act16, total_rows, ff, h, stream) &&
            gemm::TiledF16Gemm(
                static_cast<const __half*>(lw.ffn_down.tiled_f16), act16,
                lead->d_mlp_out_, total_rows, h, ff, stream)) {
          kernels::AddResidual(lead->d_hidden_, lead->d_mlp_out_,
                               static_cast<std::size_t>(total_rows) * h,
                               stream);
        } else {
          FlintGemm(lw.ffn_gate, lead->d_normed_, lead->d_x16_,
                    lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                    lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                    lead->d_mlp_gate_, total_rows, ff, h, stream);
          FlintGemm(lw.ffn_up, lead->d_normed_, lead->d_x16_,
                    lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                    lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                    lead->d_mlp_up_, total_rows, ff, h, stream);
          kernels::SiluMul(lead->d_mlp_gate_, lead->d_mlp_up_,
                           lead->d_mlp_gate_,
                           static_cast<std::size_t>(total_rows) * ff, stream);
          FlintGemm(lw.ffn_down, lead->d_mlp_gate_, lead->d_x16_,
                    lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                    lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                    lead->d_mlp_out_, total_rows, h, ff, stream);
          kernels::AddResidual(lead->d_hidden_, lead->d_mlp_out_,
                               static_cast<std::size_t>(total_rows) * h,
                               stream);
        }
      } else {
        FlintGemm(lw.ffn_gate, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_gate_, total_rows, ff, h, stream);
        FlintGemm(lw.ffn_up, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_up_, total_rows, ff, h, stream);
        kernels::SiluMul(lead->d_mlp_gate_, lead->d_mlp_up_, lead->d_mlp_gate_,
                         static_cast<std::size_t>(total_rows) * ff, stream);
        FlintGemm(lw.ffn_down, lead->d_mlp_gate_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_out_, total_rows, h, ff, stream);
        kernels::AddResidual(lead->d_hidden_, lead->d_mlp_out_,
                             static_cast<std::size_t>(total_rows) * h, stream);
      }
    } else {
      const std::uint32_t sff = cfg.shared_expert_ffn_size;
      bool shexp_tiled_done = false;
      bool x16_has_normed = false;
      const bool shexp_tiled_ok = use_tiled &&
                                  lw.ffn_gate_shexp.tiled_f16 != nullptr &&
                                  lw.ffn_up_shexp.tiled_f16 != nullptr &&
                                  lw.ffn_down_shexp.tiled_f16 != nullptr;
      if (shexp_tiled_ok) {
        if (!ffn_norm_did_f16) {
          gemm::ConvertF32ToF16(lead->d_normed_, lead->d_x16_,
                                static_cast<std::size_t>(total_rows) * h,
                                stream);
        }
        x16_has_normed = true;
        auto* act16 = reinterpret_cast<__half*>(lead->d_mlp_gate_);
        shexp_tiled_done =
            gemm::TiledF16SwiGlu(
                static_cast<const __half*>(lw.ffn_gate_shexp.tiled_f16),
                static_cast<const __half*>(lw.ffn_up_shexp.tiled_f16),
                lead->d_x16_, act16, total_rows, sff, h, stream) &&
            gemm::TiledF16Gemm(
                static_cast<const __half*>(lw.ffn_down_shexp.tiled_f16), act16,
                lead->d_shared_out_, total_rows, h, sff, stream);
      }
      if (!shexp_tiled_done) {
        FlintGemm(lw.ffn_gate_shexp, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_gate_, total_rows, sff, h, stream);
        FlintGemm(lw.ffn_up_shexp, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_mlp_up_, total_rows, sff, h, stream);
        kernels::SiluMul(lead->d_mlp_gate_, lead->d_mlp_up_, lead->d_mlp_gate_,
                         static_cast<std::size_t>(total_rows) * sff, stream);
        FlintGemm(lw.ffn_down_shexp, lead->d_mlp_gate_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_shared_out_, total_rows, h, sff, stream);
      }

      const bool rtr_f16_decode =
          (total_rows <= 8U) && lw.ffn_gate_inp.type == core::GgmlType::kF16;
      const bool rtr_fast =
          (total_rows <= 8U) && lw.ffn_gate_inp.type == core::GgmlType::kF32 &&
          gemm::LaunchRouterStaggerGemv(
              lead->d_normed_,
              static_cast<const float*>(lw.ffn_gate_inp.device),
              lead->d_router_logits_, total_rows, cfg.expert_count, h, stream);
      if (rtr_f16_decode) {
        kernels::F16Gemv(static_cast<const __half*>(lw.ffn_gate_inp.device),
                         lead->d_normed_, lead->d_router_logits_, total_rows,
                         cfg.expert_count, h, stream);
      } else if (use_tiled && lw.ffn_gate_inp.tiled_f16 != nullptr) {
        if (!x16_has_normed) {
          gemm::ConvertF32ToF16(lead->d_normed_, lead->d_x16_,
                                static_cast<std::size_t>(total_rows) * h,
                                stream);
          x16_has_normed = true;
        }
        if (!gemm::TiledF16Gemm(
                static_cast<const __half*>(lw.ffn_gate_inp.tiled_f16),
                lead->d_x16_, lead->d_router_logits_, total_rows,
                cfg.expert_count, h, stream)) {
          FlintGemm(lw.ffn_gate_inp, lead->d_normed_, lead->d_x16_,
                    lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                    lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                    lead->d_router_logits_, total_rows, cfg.expert_count, h,
                    stream);
        }
      } else if (!rtr_fast) {
        FlintGemm(lw.ffn_gate_inp, lead->d_normed_, lead->d_x16_,
                  lead->d_wdq_scratch_, lead->wdq_scratch_bytes_,
                  lead->d_preq_scratch_, lead->preq_scratch_bytes_,
                  lead->d_router_logits_, total_rows, cfg.expert_count, h,
                  stream);
      }
      kernels::SigmoidTopKRouter(
          lead->d_router_logits_, lead->d_exp_ids_, lead->d_exp_weights_,
          total_rows, cfg.expert_count, cfg.expert_used_count,
          cfg.expert_weights_norm, cfg.expert_weights_scale, stream);

      const bool moe_verify_unique =
          (total_rows >= 2u && total_rows <= 8u) &&
          lw.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
          lw.ffn_up_exps.type == core::GgmlType::kQ4_K &&
          lw.ffn_down_exps.type == core::GgmlType::kQ5_K &&
          kernels::MoeVerifyQ4KQ5KUnique(
              lw.ffn_gate_exps.device, lw.ffn_up_exps.device,
              lw.ffn_down_exps.device, lead->d_normed_, lead->d_exp_ids_,
              lead->d_act_scratch_, lead->d_down_e_, lead->d_unique_exp_,
              lead->d_n_unique_, total_rows, cfg.expert_count,
              cfg.expert_used_count, h, cfg.expert_ffn_size, stream);
      const bool decode_moe_ok =
          moe_verify_unique ||
          ((total_rows <= 8U) &&
           gemm::LaunchDecodeMoeKQuant(
               lw.ffn_gate_exps.device, ToWeightType(lw.ffn_gate_exps.type),
               lw.ffn_up_exps.device, lw.ffn_down_exps.device,
               ToWeightType(lw.ffn_down_exps.type), lead->d_normed_,
               lead->d_exp_ids_, lead->d_act_scratch_, lead->d_down_e_,
               total_rows, cfg.expert_used_count, h, cfg.expert_ffn_size,
               stream, moe_rows_hint));
      if (decode_moe_ok) {
        kernels::MoeEpilogueAdd2F32(lead->d_down_e_, lead->d_exp_weights_,
                                    lead->d_shared_out_, lead->d_hidden_,
                                    total_rows, cfg.expert_used_count, h,
                                    stream);
      } else {
        const std::size_t slots =
            static_cast<std::size_t>(total_rows) * cfg.expert_used_count;
        gemm::ExpertCounts(lead->d_exp_ids_, lead->d_exp_counts_, total_rows,
                           cfg.expert_count, cfg.expert_used_count, stream);
        gemm::RoutedCompact(lead->d_exp_ids_, lead->d_exp_counts_,
                            lead->d_pad_bounds_, lead->d_cursors_,
                            lead->d_rows_token_, lead->d_rows_slot_, total_rows,
                            cfg.expert_used_count, cfg.expert_count, stream);
        const std::uint32_t tile_rows =
            (total_rows <= 8U) ? 48U : 16U;
        std::uint32_t max_tiles = 0;
        const std::uint32_t* d_nt_ptr = nullptr;
        if (total_rows <= 8U) {
          kernels::FillSlotTiles(lead->d_exp_ids_, lead->d_tiles_, slots,
                                 stream);
          max_tiles = static_cast<std::uint32_t>(2 * slots);
        } else {
          if (!Check(hipMemsetAsync(lead->d_n_tiles_, 0, sizeof(std::uint32_t),
                                    stream),
                     error_msg, "VerifyBatch zero n_tiles")) {
            return false;
          }
          kernels::BuildRoutedTiles(lead->d_exp_counts_, cfg.expert_count,
                                    tile_rows, lead->d_tiles_,
                                    lead->d_n_tiles_, stream);
          max_tiles = static_cast<std::uint32_t>(std::min<std::size_t>(
              lead->tile_cap_,
              (slots + tile_rows - 1) / tile_rows + cfg.expert_count + 1));
          d_nt_ptr = lead->d_n_tiles_;
        }
        const std::uint32_t eff = cfg.expert_ffn_size;
        if (!x16_has_normed) {
          gemm::ConvertF32ToF16(lead->d_normed_, lead->d_x16_,
                                static_cast<std::size_t>(total_rows) * h,
                                stream);
        }
        const bool pair_ok =
            use_pair &&
            lw.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
            lw.ffn_up_exps.type == core::GgmlType::kQ4_K &&
            gemm::RoutedF16PairGemm(
                lw.ffn_gate_exps.device, lw.ffn_up_exps.device,
                ToWeightType(lw.ffn_gate_exps.type), lead->d_x16_,
                lead->d_tiles_, max_tiles, tile_rows, lead->d_pad_bounds_,
                lead->d_rows_token_, lead->d_rows_slot_, lead->d_routed_act16_,
                eff, h, stream, d_nt_ptr);
        if (!pair_ok) {
          gemm::RoutedF16Gemm(
              lw.ffn_gate_exps.device, ToWeightType(lw.ffn_gate_exps.type),
              lead->d_x16_, lead->d_tiles_, max_tiles, tile_rows,
              lead->d_pad_bounds_, lead->d_rows_token_, lead->d_rows_slot_,
              nullptr, lead->d_act_scratch_, nullptr, eff, h, stream, d_nt_ptr);
          gemm::RoutedF16Gemm(
              lw.ffn_up_exps.device, ToWeightType(lw.ffn_up_exps.type),
              lead->d_x16_, lead->d_tiles_, max_tiles, tile_rows,
              lead->d_pad_bounds_, lead->d_rows_token_, lead->d_rows_slot_,
              lead->d_act_scratch_, nullptr, lead->d_routed_act16_, eff, h,
              stream, d_nt_ptr);
        }
        const bool need_f32_down = nan_check && (l >= 46U);
        auto* down_f16 = reinterpret_cast<__half*>(lead->d_down_e_);
        const bool use_f16_down = !need_f32_down;
        if (use_f16_down) {
          gemm::RoutedF16Gemm(
              lw.ffn_down_exps.device, ToWeightType(lw.ffn_down_exps.type),
              lead->d_routed_act16_, lead->d_tiles_, max_tiles, tile_rows,
              lead->d_pad_bounds_, lead->d_rows_slot_,
              lead->d_rows_slot_, nullptr, nullptr, down_f16, h, eff, stream,
              d_nt_ptr);
        } else {
          gemm::RoutedF16Gemm(
              lw.ffn_down_exps.device, ToWeightType(lw.ffn_down_exps.type),
              lead->d_routed_act16_, lead->d_tiles_, max_tiles, tile_rows,
              lead->d_pad_bounds_, lead->d_rows_slot_, lead->d_rows_slot_,
              nullptr, lead->d_down_e_, nullptr, h, eff, stream, d_nt_ptr);
          kernels::FlagNonFiniteTokens(
              lead->d_down_e_, total_rows,
              static_cast<std::size_t>(cfg.expert_used_count) * h,
              lead->d_tok_flags_, stream);
          std::vector<std::uint8_t> tok_flags(total_rows, 0);
          if (!Check(hipMemcpyAsync(tok_flags.data(), lead->d_tok_flags_,
                                    total_rows, hipMemcpyDeviceToHost, stream),
                     error_msg, "VerifyBatch copy token flags") ||
              !Check(hipStreamSynchronize(stream), error_msg,
                     "VerifyBatch sync token flags")) {
            return false;
          }
          for (std::uint32_t t = 0; t < total_rows; ++t) {
            if (tok_flags[t] == 0) continue;
            const std::size_t used = cfg.expert_used_count;
            if (!gemm::LaunchDecodeMoeKQuant(
                    lw.ffn_gate_exps.device,
                    ToWeightType(lw.ffn_gate_exps.type), lw.ffn_up_exps.device,
                    lw.ffn_down_exps.device,
                    ToWeightType(lw.ffn_down_exps.type),
                    lead->d_normed_ + static_cast<std::size_t>(t) * h,
                    lead->d_exp_ids_ + t * used,
                    lead->d_act_scratch_ + t * used * eff,
                    lead->d_down_e_ + t * used * h, 1, cfg.expert_used_count,
                    h, eff, stream, moe_rows_hint)) {
              return fail("flint VerifyBatch: F16 routed overflow fallback failed");
            }
          }
        }
        if (use_f16_down) {
          kernels::MoeEpilogueAdd2F16(down_f16, lead->d_exp_weights_,
                                      lead->d_shared_out_, lead->d_hidden_,
                                      total_rows, cfg.expert_used_count, h,
                                      stream);
        } else {
          kernels::MoeEpilogueAdd2F32(lead->d_down_e_, lead->d_exp_weights_,
                                      lead->d_shared_out_, lead->d_hidden_,
                                      total_rows, cfg.expert_used_count, h,
                                      stream);
        }
      }
    }

    for (std::size_t i = 0; i < B; ++i) {
      const TapSink* sink = items[i].tap_sink;
      if (sink == nullptr || !sink->fn) continue;
      for (const std::uint32_t tl : sink->layers) {
        if (tl == l) {
          const std::uint32_t n_i =
              static_cast<std::uint32_t>(items[i].tokens.size());
          sink->fn(l,
                   lead->d_hidden_ +
                       static_cast<std::size_t>(row_offsets_out[i]) * h,
                   n_i, items[i].start_pos);
          break;
        }
      }
    }
  }

  kernels::RmsNorm(lead->d_hidden_,
                   static_cast<const float*>(w.output_norm.device),
                   lead->d_normed_, total_rows, h, cfg.rms_norm_eps, stream);
  FlintGemm(w.output, lead->d_normed_, lead->d_x16_, lead->d_wdq_scratch_,
            lead->wdq_scratch_bytes_, lead->d_preq_scratch_,
            lead->preq_scratch_bytes_, lead->d_verify_batch_logits_, total_rows,
            cfg.vocab_size, h, stream);

  std::vector<std::int32_t> flat_best(total_rows, 0);
  kernels::ArgmaxBatch(lead->d_verify_batch_logits_, total_rows, cfg.vocab_size,
                       lead->d_verify_batch_argmax_, flat_best.data(), stream,
                       lead->d_verify_batch_argmax_parts_);

  best_out.resize(B);
  for (std::size_t i = 0; i < B; ++i) {
    const std::uint32_t n_i = static_cast<std::uint32_t>(items[i].tokens.size());
    const std::uint32_t off = row_offsets_out[i];
    best_out[i].assign(flat_best.begin() + off,
                       flat_best.begin() + off + n_i);
    Session* s = items[i].session;
    s->history_.insert(s->history_.end(), items[i].tokens.begin(),
                       items[i].tokens.end());
  }
  return true;
}

std::span<const float> Session::Logits() const noexcept {
  return host_logits_;
}

std::uint32_t Session::Length() const noexcept {
  return static_cast<std::uint32_t>(history_.size());
}

std::int32_t Session::SampleGreedy() {
  return kernels::Argmax(d_logits_, model_->VocabSize(), d_argmax_, stream_);
}

}  // namespace mbufo::models::flint
