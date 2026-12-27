// Llama dense-decoder runtime: GGUF load, chunked prefill, single-token
// decode, greedy sampling. GEMM rides the shared core (GemvBatched for
// n <= 8, DenseF16Gemm prefill); q8 KV rides the shared dispatcher
// (Split-K-128 decode, scalar-blocked prefill); f16 KV uses the local
// dense kernel. No SWA, no MoE, no speculative drafts in v1.
#include "src/models/llama/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "src/core/compute/attention/attention_dispatcher.hpp"
#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/compute/attention/blocked_splitk.hpp"
#include "src/core/compute/attention/flash_sink.hpp"
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/compute/gemm/predequant.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/models/llama/kernels/kernels.hpp"

namespace mbufo::models::llama {
namespace {

// Prefill chunk (tokens per Forward); LLAMA_PREFILL_CHUNK overrides it (16..8192) for tuning.
inline std::uint32_t MaxChunkTokens() {
  static const std::uint32_t v = [] {
    const char* e = std::getenv("LLAMA_PREFILL_CHUNK");
    const long n = e != nullptr ? std::atol(e) : 512;
    return (n >= 16 && n <= 8192) ? static_cast<std::uint32_t>(n) : 512u;
  }();
  return v;
}
#define kMaxChunk MaxChunkTokens()

bool Check(hipError_t err, std::string* error_msg, const char* what) {
  if (err == hipSuccess)
    return true;
  if (error_msg != nullptr && error_msg->empty())
    *error_msg = std::string("llama HIP failure in ") + what;
  return false;
}

// Mirrors one weight tensor to device; norms stay F32, projections stay
// packed (the shared GEMM launchers dequantize on the fly).
bool MirrorTensor(TensorRef& t, std::vector<void*>& owned,
                  std::string* error_msg) {
  if (t.empty())
    return true;
  void* dev = nullptr;
  if (!Check(hipMalloc(&dev, t.size_bytes), error_msg, "weight mirror alloc"))
    return false;
  if (!Check(hip::UploadHostBytes(dev, t.data, t.size_bytes), error_msg,
             "weight mirror copy")) {
    (void)hipFree(dev);
    return false;
  }
  t.device = dev;
  owned.push_back(dev);
  if (t.type == core::GgmlType::kBF16) {
    // The dense runtime is F16-native (Embed, UnquantizedF16Gemm,
    // GemvBatched): narrow BF16 weights to F16 once at upload.
    // Same footprint (2 bytes/elem); converted in place on the
    // default stream, which also orders all later runtime use.
    kernels::ConvertBf16ToF16(static_cast<const std::uint16_t*>(dev),
                             static_cast<__half*>(dev),
                             t.size_bytes / 2, nullptr);
    if (!Check(hipStreamSynchronize(nullptr), error_msg,
             "bf16 upload convert")) {
      return false;
    }
    t.type = core::GgmlType::kF16;
  }
  return true;
}

bool UploadWeights(ModelWeights& w, std::vector<void*>& owned,
                   std::string* error_msg) {
  if (!MirrorTensor(w.token_embd, owned, error_msg))
    return false;
  if (!MirrorTensor(w.output_norm, owned, error_msg))
    return false;
  if (!MirrorTensor(w.output, owned, error_msg))
    return false;
  for (auto& l : w.layers) {
    if (!MirrorTensor(l.attn_norm, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wq, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wk, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wv, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wo, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_norm, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_gate, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_up, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_down, owned, error_msg))
      return false;
  }
  return true;
}

// One projection: narrow decode rides the fused quant GEMV, prefill converts
// activations to F16 once and rides the shared dense kernel (Q8_0 weights
// dequantize in LDS).
void LlamaGemm(const core::compute::gemm::PreDequant* predq, const TensorRef& w, const float* x,
               __half* x16, float* y,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  const void* dev = w.device != nullptr ? w.device : w.data;
  if (n_tokens <= 8) {
    core::compute::gemm::GemvBatched(dev, static_cast<int>(w.type),
                                     w.RowBytes(), k, x, y, n_tokens, m, 0.0F,
                                     stream);
    return;
  }
  kernels::F32ToF16(x, x16, static_cast<std::size_t>(n_tokens) * k, stream);
  if (predq != nullptr && predq->count != 0) {  // layer-major prefill: weights already dequantized (tiled F16)
    if (const __half* wt = predq->Find(dev)) {
      if (core::compute::gemm::TiledF16Gemm(wt, x16, y, n_tokens, m, k, stream)) return;
    }
  }
  if (w.type == core::GgmlType::kF16) {
    core::compute::gemm::UnquantizedF16Gemm(dev, x16, y, n_tokens, m, k,
                                           stream);
  } else {
    core::compute::gemm::DenseF16Gemm(dev, x16, y, n_tokens, m, k, stream);
  }
  if (getenv("LLAMA_DUMP_QKV") != nullptr && m == 4096 && k == 4096 &&
      n_tokens == 17) {
    (void)hipStreamSynchronize(stream);
    std::string xpath = "/tmp/llama_x16_first.bin";
    FILE* probe = std::fopen(xpath.c_str(), "rb");
    if (probe == nullptr) {
      std::vector<__half> xh(static_cast<std::size_t>(n_tokens) * k);
      (void)hipMemcpy(xh.data(), x16, xh.size() * sizeof(__half),
                      hipMemcpyDeviceToHost);
      FILE* xf = std::fopen(xpath.c_str(), "wb");
      if (xf != nullptr) {
        (void)std::fwrite(xh.data(), sizeof(__half), xh.size(), xf);
        (void)std::fclose(xf);
      }
      std::vector<float> yh(static_cast<std::size_t>(n_tokens) * m);
      (void)hipMemcpy(yh.data(), y, yh.size() * sizeof(float),
                      hipMemcpyDeviceToHost);
      std::string ypath = "/tmp/llama_y_first.bin";
      FILE* yf = std::fopen(ypath.c_str(), "wb");
      if (yf != nullptr) {
        (void)std::fwrite(yh.data(), sizeof(float), yh.size(), yf);
        (void)std::fclose(yf);
      }
    } else {
      (void)std::fclose(probe);
    }
    return;
  }
}

struct SessionBuffers {
  std::vector<void*> allocations;
  // KV caches, indexed by layer: F16 planes or blocked-Q8 rows.
  std::vector<__half*> kv_k;
  std::vector<__half*> kv_v;
  std::vector<std::uint8_t*> kv_bk;
  std::vector<std::uint8_t*> kv_bv;
  // F16 staging planes ([max_context][kv_heads * d]) the blocked-Q8 prefill dequantizes the visible range into before
  // the WMMA flash kernel (one pair per session, reused by every layer).
  __half* stage_k{nullptr};
  __half* stage_v{nullptr};

  template <typename T>
  T* Alloc(std::size_t count, std::string* error) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess || p == nullptr) {
      if (error != nullptr && error->empty())
        *error = "llama session allocation failed";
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
  float* gate_out{nullptr};
  float* up_out{nullptr};
  float* ffn_out{nullptr};
  float* logits{nullptr};
  __half* x16{nullptr};
  std::int32_t* d_tokens{nullptr};
  std::uint32_t* d_pos{nullptr};
  float* splitk_partials{nullptr};
  float* flash_partials{nullptr};  ///< F16 split-K decode scratch
  std::size_t flash_partials_bytes{0};
  core::compute::gemm::ArgmaxCandidate* argmax_scratch{nullptr};
  std::int32_t* argmax_out{nullptr};
  std::uint32_t capacity{0};
  std::uint32_t length{0};
  std::vector<float> host_logits;
  core::compute::gemm::PreDequant predq;  ///< current layer's tiled F16 weights (layer-major prefill)
  __half* predq_arena{nullptr};           ///< one layer's worth of tiled F16 weights
  float* hidden_all{nullptr};             ///< residual stream of the whole prompt ([capacity][hidden])

  [[nodiscard]] bool Ensure(const ModelWeights& w, std::uint32_t capacity,
                            std::string* error) {
    this->capacity = capacity;
    const std::uint32_t hidden_dim = w.config.hidden_size;
    const std::uint32_t qdim = w.config.num_heads * w.config.head_dim;
    const std::uint32_t kvdim = w.config.num_kv_heads * w.config.head_dim;
    const std::uint32_t ff = w.config.intermediate_size;
    const std::size_t chunk = kMaxChunk;
    hidden = buffers.Alloc<float>(chunk * hidden_dim, error);
    normed = buffers.Alloc<float>(chunk * hidden_dim, error);
    qbuf = buffers.Alloc<float>(chunk * qdim, error);
    kbuf = buffers.Alloc<float>(chunk * kvdim, error);
    vbuf = buffers.Alloc<float>(chunk * kvdim, error);
    attn_out = buffers.Alloc<float>(chunk * qdim, error);
    gate_out = buffers.Alloc<float>(chunk * ff, error);
    up_out = buffers.Alloc<float>(chunk * ff, error);
    ffn_out = buffers.Alloc<float>(chunk * hidden_dim, error);
    logits = buffers.Alloc<float>(w.config.vocab_size, error);
    // ffn_down stages n * intermediate rows through x16 (not n *
    // hidden); size it for the widest GEMM K or long prefills
    // overflow the heap (faulted at n >= 147 for hidden=4096).
    const std::uint32_t x16_width =
        ff > hidden_dim ? ff : hidden_dim;
    x16 = buffers.Alloc<__half>(chunk * x16_width, error);
    d_tokens = buffers.Alloc<std::int32_t>(chunk, error);
    d_pos = buffers.Alloc<std::uint32_t>(1, error);
    splitk_partials = buffers.Alloc<float>(
        core::compute::blocked_splitk::AttentionBlockedSplitKScratchBytes() /
            sizeof(float),
        error);
    flash_partials_bytes =
        core::compute::flash_sink::FlashSinkDecodeScratchBytes(
            core::compute::flash_sink::kFlashSinkMaxTokens,
            w.config.num_heads);
    flash_partials =
        buffers.Alloc<float>(flash_partials_bytes / sizeof(float), error);
    argmax_scratch = buffers.Alloc<core::compute::gemm::ArgmaxCandidate>(
        core::compute::gemm::kArgmaxParts, error);
    argmax_out = buffers.Alloc<std::int32_t>(1, error);
    host_logits.assign(w.config.vocab_size, 0.0f);
    {  // optional layer-major prefill buffers (without them prefill stays chunk-major)
      std::size_t arena_elems = 0;
      for (const auto& l : w.layers) {
        std::size_t sum = 0;
        for (const TensorRef* t : {&l.wq, &l.wk, &l.wv, &l.wo, &l.ffn_gate, &l.ffn_up, &l.ffn_down})
          if (!t->empty() && core::compute::gemm::PreDequantEligible(t->rows, t->cols)) sum += t->rows * t->cols;
        arena_elems = std::max(arena_elems, sum);
      }
      const std::size_t hidden_bytes = static_cast<std::size_t>(capacity) * hidden_dim * sizeof(float);
      if (arena_elems != 0 && arena_elems * sizeof(__half) <= (std::size_t{6} << 30) &&
          hidden_bytes <= (std::size_t{2} << 30)) {
        predq_arena = buffers.Alloc<__half>(arena_elems, error);
        hidden_all = buffers.Alloc<float>(static_cast<std::size_t>(capacity) * hidden_dim, error);
        if (predq_arena == nullptr || hidden_all == nullptr) predq_arena = nullptr, hidden_all = nullptr;
      }
    }
    return hidden != nullptr && normed != nullptr && qbuf != nullptr &&
           kbuf != nullptr && vbuf != nullptr && attn_out != nullptr &&
           gate_out != nullptr && up_out != nullptr && ffn_out != nullptr &&
           logits != nullptr && x16 != nullptr && d_tokens != nullptr &&
           d_pos != nullptr && splitk_partials != nullptr &&
           argmax_scratch != nullptr && argmax_out != nullptr;
  }
};

void Model::ReleaseAllDeviceMemory() const {
  for (void* p : device_allocations_) {
    if (p != nullptr) (void)hipFree(p);
  }
  device_allocations_.clear();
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
      *error_msg = "Failed to bind llama weights: " + load_error;
    return nullptr;
  }
  if (options.kv_cache_quant != "f16" && options.kv_cache_quant != "q8") {
    if (error_msg != nullptr)
      *error_msg = "kv cache quant must be f16 or q8";
    return nullptr;
  }
  if (weights->config.head_dim != 128) {
    if (error_msg != nullptr)
      *error_msg = "llama runtime supports head_dim 128 only";
    return nullptr;
  }
  auto model_owner = std::shared_ptr<Model>(new Model());
  model_owner->options_ = options;
  model_owner->reader_ = std::move(reader);
  model_owner->weights_ =
      std::make_unique<ModelWeights>(std::move(*weights));
  if (!UploadWeights(*model_owner->weights_, model_owner->device_allocations_,
                     &load_error)) {
    if (error_msg != nullptr)
      *error_msg = "Failed to mirror llama weights to device: " + load_error;
    return nullptr;
  }
  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*model_owner->reader_,
                                                  &load_error);
  if (tokenizer == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "Failed to create llama tokenizer: " + load_error;
    return nullptr;
  }
  model_owner->tokenizer_ = std::move(tokenizer);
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

std::string Model::ModelName() const { return "llama"; }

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
    add(l.wo);
    add(l.ffn_norm);
    add(l.ffn_gate);
    add(l.ffn_up);
    add(l.ffn_down);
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
      if (kb == nullptr || vb == nullptr) {
        if (error_msg != nullptr)
          *error_msg = "blocked KV cache allocation failed (layer " +
                       std::to_string(il) + ")";
        return nullptr;
      }
      (void)hipMemset(kb, 0, bytes_k);
      (void)hipMemset(vb, 0, bytes_v);
      impl.buffers.kv_bk[il] = kb;
      impl.buffers.kv_bv[il] = vb;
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
  if (use_blocked) {
    const std::size_t stage_elems = static_cast<std::size_t>(options_.max_context) * kvdim;
    if (stage_elems * sizeof(__half) * 2 <= (std::size_t{1} << 30)) {
      impl.buffers.stage_k = impl.buffers.Alloc<__half>(stage_elems, &error);
      impl.buffers.stage_v = impl.buffers.Alloc<__half>(stage_elems, &error);
      if (impl.buffers.stage_k == nullptr || impl.buffers.stage_v == nullptr)
        impl.buffers.stage_k = impl.buffers.stage_v = nullptr;  // optional: scalar prefill still works
    }
  }
  return session;
}

// Rope, KV append and attention for the n rows currently in impl.qbuf/kbuf/vbuf; result in impl.attn_out. Shared by the
// per-session forward and the packed-lane step (which points the four row buffers into its packed scratch).
void Session::AttentionCore(Session& s, std::uint32_t il, std::uint32_t n,
                            std::uint32_t start_pos, hipStream_t stream) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  [[maybe_unused]] const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  [[maybe_unused]] const std::uint32_t qdim = c.num_heads * d;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  [[maybe_unused]] const auto& l = w.layers[il];
  auto& impl = *s.impl_;
  const bool use_blocked = s.model_->options_.kv_cache_quant == "q8";
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(d));
  kernels::Rope(impl.qbuf, n, c.num_heads, d, start_pos, c.rope_theta,
                stream);
  kernels::Rope(impl.kbuf, n, c.num_kv_heads, d, start_pos, c.rope_theta,
                stream);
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
    // WMMA flash prefill: dequantize the visible rows into the F16 staging planes and run the shared tensor-core
    // kernel (the scalar blocked read below is ~5 TFLOPS and dominated 8B prefill at 6K tokens).
    bool wmma_done = false;
    if (n >= 16 && impl.buffers.stage_k != nullptr && std::getenv("LLAMA_NO_WMMA_PREFILL") == nullptr &&
        core::compute::flash_wmma_gqa::IsFlashWmmaSupported(c.num_heads, c.num_kv_heads, d)) {
      const std::uint32_t kv_len = start_pos + n;
      wmma_done = blocked::DequantizeKvRows(impl.buffers.kv_bk[il], impl.buffers.stage_k, impl.buffers.kv_bv[il],
                                            impl.buffers.stage_v, static_cast<std::size_t>(kv_len) * c.num_kv_heads, d,
                                            k_bb, v_bb, blocked::KvCodec::kQ8, stream) &&
                  core::compute::flash_wmma_gqa::FlashWmmaPrefill(impl.qbuf, impl.buffers.stage_k, impl.buffers.stage_v, /*sinks=*/nullptr, impl.attn_out, n, start_pos,
                      c.num_heads, c.num_kv_heads, d, /*window=*/0, score_scale, stream);
    }
    if (!wmma_done) {
    // Shared dispatcher: long-context decode rides Split-K-128, everything
    // else runs the scalar direct read (same math, fused dequant).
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
    bool ran = false;
    if (route == attn_disp::AttentionRoute::kBlockedSplitK) {
      ran = core::compute::blocked_splitk::AttentionBlockedSplitK<
          core::compute::blocked_splitk::KvCodecQ8, 128>(
          impl.qbuf, impl.buffers.kv_bk[il], impl.buffers.kv_bv[il],
          impl.attn_out, n, impl.d_pos, start_pos + n, c.num_heads,
          c.num_kv_heads, d, stream, score_scale, k_bb, v_bb,
          impl.splitk_partials,
          core::compute::blocked_splitk::
              AttentionBlockedSplitKScratchBytes());
    }
    if (!ran) {
      blocked::AttentionKv(
          impl.qbuf, impl.buffers.kv_bk[il], impl.buffers.kv_bv[il],
          /*mask=*/nullptr, /*mask_words=*/0, impl.attn_out,
          /*partials=*/nullptr, /*splits=*/1, n, impl.d_pos,
          c.num_heads, c.num_kv_heads, d, /*ratio=*/1, k_bb, v_bb,
          blocked::KvCodec::kQ8, stream, score_scale);
    }
    }  // !wmma_done
  } else {
    kernels::StoreKvF16(impl.kbuf, impl.buffers.kv_k[il], n, kvdim,
                        start_pos, stream);
    kernels::StoreKvF16(impl.vbuf, impl.buffers.kv_v[il], n, kvdim,
                        start_pos, stream);
    // Single-token decode rides the shared lane-per-key split-K kernel (the
    // scalar kernel scans every key serially); LLAMA_NO_FLASH_DECODE keeps it.
    const bool wmma_done =
        n >= 16 && std::getenv("LLAMA_NO_WMMA_PREFILL") == nullptr &&
        core::compute::flash_wmma_gqa::IsFlashWmmaSupported(c.num_heads, c.num_kv_heads, d) &&
        core::compute::flash_wmma_gqa::FlashWmmaPrefill(impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il], /*sinks=*/nullptr, impl.attn_out, n, start_pos, c.num_heads,
            c.num_kv_heads, d, /*window=*/0, score_scale, stream);
    if (!wmma_done && !(n == 1 && std::getenv("LLAMA_NO_FLASH_DECODE") == nullptr &&
          core::compute::flash_sink::FlashSinkDecodeKernelSingleton().Decode({
              impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
              /*sinks=*/nullptr, impl.attn_out, n, start_pos, start_pos + n,
              c.num_heads, c.num_kv_heads, d, /*window=*/0, score_scale,
              stream, impl.flash_partials, impl.flash_partials_bytes}))) {
      kernels::AttentionF16(impl.qbuf, impl.buffers.kv_k[il],
                            impl.buffers.kv_v[il], impl.attn_out, n, start_pos,
                            c.num_heads, c.num_kv_heads, d, stream,
                            score_scale);
    }
    if (getenv("LLAMA_DUMP_QKV") != nullptr && n <= 32) {
      (void)hipStreamSynchronize(stream);
      auto dump = [&](const float* dev, std::size_t cnt, const char* name) {
        std::vector<float> h(cnt);
        (void)hipMemcpy(h.data(), dev, cnt * sizeof(float),
                        hipMemcpyDeviceToHost);
        std::string path = std::string("/tmp/llama_qkv_L") +
                           std::to_string(il) + "_" + name + "_" +
                           std::to_string(start_pos) + ".bin";
        FILE* f = std::fopen(path.c_str(), "wb");
        if (f != nullptr) {
          (void)std::fwrite(h.data(), sizeof(float), cnt, f);
          (void)std::fclose(f);
        }
      };
    dump(impl.qbuf, static_cast<std::size_t>(n) * qdim, "q");
    dump(impl.kbuf, static_cast<std::size_t>(n) * kvdim, "k");
    dump(impl.vbuf, static_cast<std::size_t>(n) * kvdim, "v");
    dump(impl.attn_out, static_cast<std::size_t>(n) * qdim, "attn");
    dump(impl.normed, static_cast<std::size_t>(n) * hidden, "normed");
    if (il == 0) {
      // Raw Q8_0 mirror bytes of L0 wq for mirror-vs-file audit.
      const std::size_t wq_bytes = w.layers[0].wq.RowBytes() *
                                   w.layers[0].wq.rows;
      std::vector<std::uint8_t> wh(wq_bytes);
      (void)hipMemcpy(wh.data(), w.layers[0].wq.device, wq_bytes,
                      hipMemcpyDeviceToHost);
      std::string wpath = std::string("/tmp/llama_qkv_L0_wqmirror_") +
                          std::to_string(start_pos) + ".bin";
      FILE* wf = std::fopen(wpath.c_str(), "wb");
      if (wf != nullptr) {
        (void)std::fwrite(wh.data(), 1, wq_bytes, wf);
        (void)std::fclose(wf);
      }
    }
  }
  }
}

void Session::ForwardLayer(Session& s, std::uint32_t il, std::uint32_t n,
                           std::uint32_t start_pos, hipStream_t stream) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t qdim = c.num_heads * d;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  const auto& l = w.layers[il];
  auto& impl = *s.impl_;

  float* hidden_buf = impl.hidden;
  // Attention block.
  kernels::RmsNorm(hidden_buf,
                   static_cast<const float*>(l.attn_norm.device),
                   impl.normed, n, hidden, c.rms_eps, stream);
  LlamaGemm(&impl.predq, l.wq, impl.normed, impl.x16, impl.qbuf, n, qdim,
            hidden, stream);
  LlamaGemm(&impl.predq, l.wk, impl.normed, impl.x16, impl.kbuf, n, kvdim,
            hidden, stream);
  LlamaGemm(&impl.predq, l.wv, impl.normed, impl.x16, impl.vbuf, n, kvdim,
            hidden, stream);
  if (getenv("LLAMA_DUMP_QKV") != nullptr && n <= 32 && il < 2) {
    (void)hipStreamSynchronize(stream);
    auto dump0 = [&](const float* dev, std::size_t cnt, const char* name) {
      std::vector<float> h(cnt);
      (void)hipMemcpy(h.data(), dev, cnt * sizeof(float),
                      hipMemcpyDeviceToHost);
      std::string path = std::string("/tmp/llama_qkv_L") +
                         std::to_string(il) + "_" + name + "_" +
                         std::to_string(start_pos) + ".bin";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (f != nullptr) {
        (void)std::fwrite(h.data(), sizeof(float), cnt, f);
        (void)std::fclose(f);
      }
    };
    dump0(impl.qbuf, static_cast<std::size_t>(n) * qdim, "qprerope");
  }
  AttentionCore(s, il, n, start_pos, stream);
  LlamaGemm(&impl.predq, l.wo, impl.attn_out, impl.x16, impl.ffn_out, n, hidden,
            qdim, stream);
  // Llama has no post-attention norm: plain residual add.
  kernels::ResidualAdd(impl.ffn_out, hidden_buf,
                       static_cast<std::size_t>(n) * hidden, stream);
  if (getenv("LLAMA_DUMP_QKV") != nullptr && n <= 32 && il < 2) {
    (void)hipStreamSynchronize(stream);
    auto dump2 = [&](const float* dev, std::size_t cnt, const char* name) {
      std::vector<float> h(cnt);
      (void)hipMemcpy(h.data(), dev, cnt * sizeof(float),
                      hipMemcpyDeviceToHost);
      std::string path = std::string("/tmp/llama_qkv_L") +
                         std::to_string(il) + "_" + name + "_" +
                         std::to_string(start_pos) + ".bin";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (f != nullptr) {
        (void)std::fwrite(h.data(), sizeof(float), cnt, f);
        (void)std::fclose(f);
      }
    };
    dump2(impl.ffn_out, static_cast<std::size_t>(n) * hidden, "wo_out");
  }

  // FFN block (SwiGLU).
  kernels::RmsNorm(hidden_buf,
                   static_cast<const float*>(l.ffn_norm.device),
                   impl.normed, n, hidden, c.rms_eps, stream);
  LlamaGemm(&impl.predq, l.ffn_gate, impl.normed, impl.x16, impl.gate_out, n,
            c.intermediate_size, hidden, stream);
  LlamaGemm(&impl.predq, l.ffn_up, impl.normed, impl.x16, impl.up_out, n,
            c.intermediate_size, hidden, stream);
  kernels::SiluMul(impl.gate_out, impl.up_out, impl.gate_out,
                   static_cast<std::size_t>(n) * c.intermediate_size,
                   stream);
  LlamaGemm(&impl.predq, l.ffn_down, impl.gate_out, impl.x16, impl.ffn_out, n,
            hidden, c.intermediate_size, stream);
  if (getenv("LLAMA_DUMP_QKV") != nullptr && n <= 32 && il < 2) {
    (void)hipStreamSynchronize(stream);
    auto dump3 = [&](const float* dev, std::size_t cnt, const char* name) {
      std::vector<float> h(cnt);
      (void)hipMemcpy(h.data(), dev, cnt * sizeof(float),
                      hipMemcpyDeviceToHost);
      std::string path = std::string("/tmp/llama_qkv_L") +
                         std::to_string(il) + "_" + name + "_" +
                         std::to_string(start_pos) + ".bin";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (f != nullptr) {
        (void)std::fwrite(h.data(), sizeof(float), cnt, f);
        (void)std::fclose(f);
      }
    };
    dump3(impl.gate_out, static_cast<std::size_t>(n) * c.intermediate_size,
          "act");
    dump3(impl.ffn_out, static_cast<std::size_t>(n) * hidden, "down_out");
    dump3(impl.normed, static_cast<std::size_t>(n) * hidden, "ffn_in");
  }
  // Llama has no post-FFN norm: plain residual add.
  kernels::ResidualAdd(impl.ffn_out, hidden_buf,
                       static_cast<std::size_t>(n) * hidden, stream);
  if (getenv("LLAMA_DUMP_QKV") != nullptr && n <= 32) {
    (void)hipStreamSynchronize(stream);
    std::vector<float> h(static_cast<std::size_t>(n) * hidden);
    (void)hipMemcpy(h.data(), hidden_buf, h.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    std::string path = std::string("/tmp/llama_qkv_L") +
                       std::to_string(il) + "_full_" +
                       std::to_string(start_pos) + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    if (f != nullptr) {
      (void)std::fwrite(h.data(), sizeof(float), h.size(), f);
      (void)std::fclose(f);
    }
  }
}

void Session::ForwardFinish(Session& s, std::uint32_t n,
                            std::uint32_t start_pos, hipStream_t stream) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  auto& impl = *s.impl_;
  kernels::RmsNorm(impl.hidden,
                   static_cast<const float*>(w.output_norm.device),
                   impl.normed, n, hidden, c.rms_eps, stream);
  const float* last_row =
      impl.normed + static_cast<std::size_t>(n - 1) * hidden;
  LlamaGemm(&impl.predq, w.output, last_row, impl.x16, impl.logits, 1,
            c.vocab_size, hidden, stream);
  if (getenv("LLAMA_DUMP_QKV") != nullptr && n <= 32) {
    (void)hipStreamSynchronize(stream);
    auto dump = [&](const float* dev, std::size_t cnt, const char* name) {
      std::vector<float> h(cnt);
      (void)hipMemcpy(h.data(), dev, cnt * sizeof(float),
                      hipMemcpyDeviceToHost);
      std::string path = std::string("/tmp/llama_") + name + "_" +
                         std::to_string(start_pos) + ".bin";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (f != nullptr) {
        (void)std::fwrite(h.data(), sizeof(float), cnt, f);
        (void)std::fclose(f);
      }
    };
    dump(last_row, hidden, "finalhidden");
    dump(impl.logits, c.vocab_size, "logits");
  }
  (void)hipMemcpyAsync(impl.host_logits.data(), impl.logits,
                       impl.host_logits.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream);
  impl.length = start_pos + n;
}

bool Session::Forward(std::span<const std::int32_t> tokens,
                      std::uint32_t start_pos, std::string* error_msg) {
  const auto& w = *model_->weights_;
  const std::uint32_t hidden = w.config.hidden_size;
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > kMaxChunk) {
    if (error_msg != nullptr)
      *error_msg = "llama Forward needs 1..512 tokens";
    return false;
  }
  if (start_pos + n > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "llama context exhausted";
    return false;
  }
  hipStream_t stream = 0;
  auto& impl = *impl_;
  if (model_->options_.kv_cache_quant == "q8") {
    (void)hipMemcpyAsync(impl.d_pos, &start_pos, sizeof(start_pos),
                         hipMemcpyHostToDevice, stream);
  }
  std::vector<std::int32_t> host_tokens(tokens.begin(), tokens.end());
  if (host_tokens.size() > kMaxChunk) {
    if (error_msg != nullptr)
      *error_msg = "llama chunk exceeds device token staging";
    return false;
  }
  (void)hipMemcpyAsync(impl.d_tokens, host_tokens.data(),
                       host_tokens.size() * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, stream);
  if (getenv("LLAMA_DEBUG_SUMS") != nullptr && n <= 32) {
    (void)hipMemset(impl.hidden, 0,
                    static_cast<std::size_t>(n) * hidden * sizeof(float));
    std::vector<std::int32_t> ids_back(n, -999);
    (void)hipMemcpy(ids_back.data(), impl.d_tokens, n * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost);
    std::fprintf(stderr, "[llama] d_tokens_back:");
    for (std::uint32_t ti = 0; ti < n && ti < 20; ++ti)
      std::fprintf(stderr, " %d", ids_back[ti]);
    std::fprintf(stderr, "\n");
  }
  kernels::Embed(w.token_embd.device, w.token_embd.type,
                 impl.d_tokens, impl.hidden, n, hidden,
                 stream);
  if (getenv("LLAMA_DEBUG_SUMS") != nullptr && n <= 32) {
    (void)hipStreamSynchronize(stream);
    std::fprintf(stderr, "[llama] embd type=%d bytes=%zu ids:",
                 static_cast<int>(w.token_embd.type),
                 w.token_embd.size_bytes);
    for (std::uint32_t ti = 0; ti < n && ti < 20; ++ti)
      std::fprintf(stderr, " %d", host_tokens[ti]);
    std::fprintf(stderr, "\n");
    auto sum_of = [&](const float* d, std::size_t cnt, const char* tag) {
      std::vector<float> h(cnt);
      (void)hipMemcpy(h.data(), d, cnt * sizeof(float),
                      hipMemcpyDeviceToHost);
      double s = 0.0;
      float mx = 0.0f;
      for (float v : h) {
        s += (double)v;
        float a = v < 0 ? -v : v;
        if (!(a <= mx))
          mx = a;  // NaN-safe max
      }
      std::fprintf(stderr, "[llama] %s sum=%f maxabs=%f\n", tag, s, mx);
    };
    sum_of(impl.hidden, static_cast<std::size_t>(n) * hidden, "embed");
  }
  for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
    ForwardLayer(*this, il, n, start_pos, stream);
    if (getenv("LLAMA_DEBUG_SUMS") != nullptr && n <= 32 &&
        (il < 2 || il % 4 == 0 || il + 1 == w.config.num_layers)) {
      (void)hipStreamSynchronize(stream);
      auto sum_of = [&](const float* d, std::size_t cnt, const char* tag,
                        std::uint32_t layer) {
        std::vector<float> h(cnt);
        (void)hipMemcpy(h.data(), d, cnt * sizeof(float),
                        hipMemcpyDeviceToHost);
        double s = 0.0;
        float mx = 0.0f;
        for (float v : h) {
          s += (double)v;
          float a = v < 0 ? -v : v;
          if (!(a <= mx))
            mx = a;
        }
        std::fprintf(stderr, "[llama] L%u %s sum=%f maxabs=%f\n", layer, tag,
                     s, mx);
      };
      const std::uint32_t qdim_l =
          w.config.num_heads * w.config.head_dim;
      sum_of(impl.qbuf, static_cast<std::size_t>(n) * qdim_l, "qbuf", il);
      sum_of(impl.attn_out, static_cast<std::size_t>(n) * qdim_l, "attn", il);
      sum_of(impl.hidden, static_cast<std::size_t>(n) * hidden, "post", il);
    }
  }
  ForwardFinish(*this, n, start_pos, stream);
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt,
                   std::string* error_msg) {
  if (prompt.empty()) {
    impl_->length = 0;
    return true;
  }
  return Extend(prompt, 0, error_msg);
}

bool Session::Extend(std::span<const std::int32_t> prompt, std::size_t offset,
                     std::string* error_msg) {
  if (prompt.size() > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "prompt exceeds llama KV capacity";
    return false;
  }
  if (offset >= prompt.size() || (offset != 0 && offset != impl_->length)) {
    if (error_msg != nullptr)
      *error_msg = "llama Extend does not continue the retained prefix";
    return false;
  }
  impl_->length = static_cast<std::uint32_t>(offset);
  // Canonical grid: pieces end at multiples of the prefill grain (the last one at the prompt end). The arithmetic of a
  // piece depends on its row count and start (small or odd row counts take other kernel routes), so the pieces must be a
  // function of the prompt alone, never of how the scheduler sliced the prefill budget (see PrefillTarget).
  struct Span { std::size_t off, len; };
  std::vector<Span> chunks;
  for (std::size_t off = offset; off < prompt.size();) {
    const std::size_t end = std::min<std::size_t>(prompt.size(), (off / kMaxChunk + 1) * kMaxChunk);
    chunks.push_back({off, end - off});
    off = end;
  }
  const std::size_t n_chunks = chunks.size();
  if (n_chunks >= 2 && impl_->predq_arena != nullptr && impl_->hidden_all != nullptr &&
      std::getenv("LLAMA_NO_LAYER_MAJOR") == nullptr) {
    // Layer-major prefill: each layer's weights are dequantized once (tiled F16) and every chunk of the prompt runs
    // through the layer before the next one starts; the residual stream of the whole prompt lives in hidden_all and
    // the layer code sees one chunk's slice through impl.hidden.
    auto& impl = *impl_;
    const auto& w = *model_->weights_;
    const std::uint32_t hidden = w.config.hidden_size;
    hipStream_t stream = 0;
    float* const saved_hidden = impl.hidden;
    const auto slice = [&](const Span& c) { return impl.hidden_all + c.off * hidden; };
    const auto set_pos = [&](std::size_t off) {
      if (model_->options_.kv_cache_quant == "q8") {
        const std::uint32_t sp = static_cast<std::uint32_t>(off);
        (void)hipMemcpyAsync(impl.d_pos, &sp, sizeof(sp), hipMemcpyHostToDevice, stream);
      }
    };
    for (const Span& c : chunks) {
      std::vector<std::int32_t> host_tokens(prompt.begin() + c.off, prompt.begin() + c.off + c.len);
      (void)hipMemcpy(impl.d_tokens, host_tokens.data(), host_tokens.size() * sizeof(std::int32_t),
                      hipMemcpyHostToDevice);
      kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens, slice(c),
                     static_cast<std::uint32_t>(c.len), hidden, stream);
    }
    for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
      const auto& l = w.layers[il];
      impl.predq.count = 0;
      __half* cursor = impl.predq_arena;
      for (const TensorRef* t : {&l.wq, &l.wk, &l.wv, &l.wo, &l.ffn_gate, &l.ffn_up, &l.ffn_down}) {
        if (t->empty()) continue;
        const void* dev = t->device != nullptr ? t->device : t->data;
        (void)core::compute::gemm::PreDequantAdd(impl.predq, cursor, dev, static_cast<int>(t->type), t->rows, t->cols,
                                                 stream);
      }
      for (const Span& c : chunks) {
        impl.hidden = slice(c);
        set_pos(c.off);
        ForwardLayer(*this, il, static_cast<std::uint32_t>(c.len), static_cast<std::uint32_t>(c.off), stream);
      }
    }
    impl.predq.count = 0;
    const Span& last = chunks.back();
    impl.hidden = slice(last);
    set_pos(last.off);
    ForwardFinish(*this, static_cast<std::uint32_t>(last.len), static_cast<std::uint32_t>(last.off), stream);
    impl.hidden = saved_hidden;
  } else {
    for (const Span& c : chunks) {
      if (!Forward(prompt.subspan(c.off, c.len), static_cast<std::uint32_t>(c.off), error_msg)) return false;
    }
  }
  (void)hipStreamSynchronize(0);
  return true;
}

std::uint32_t Session::PrefillGrain() noexcept { return kMaxChunk; }

std::size_t Session::PrefillTarget(std::size_t reported, std::size_t prompt_size) noexcept {
  if (reported >= prompt_size) return prompt_size;
  return reported / kMaxChunk * kMaxChunk;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  return Forward({&token, 1}, impl_->length, error_msg);
}

std::span<const float> Session::Logits() const noexcept {
  return impl_->host_logits;
}

std::uint32_t Session::Length() const noexcept { return impl_->length; }

namespace {

constexpr std::uint32_t kSnapshotMagic = 0x4E534C4Cu;  // "LLSN"
constexpr std::uint32_t kSnapshotVersion = 1;
struct SnapshotHeader {
  std::uint32_t magic, version, length, blocked, layers, row_bytes, vocab, reserved;
};
static_assert(sizeof(SnapshotHeader) == 32);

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
  if (total == 0) return SnapFail(error_msg, "llama session has no computed state to snapshot");
  if (destination.size() != total) return SnapFail(error_msg, "llama snapshot destination has the wrong size");
  const auto& c = model_->weights_->config;
  const bool blocked = model_->options_.kv_cache_quant == "q8";
  const std::uint32_t rb_k = KvRowBytesSide(c, blocked, model_->options_.kv_key_4bit.value_or(false));
  const std::uint32_t rb_v = KvRowBytesSide(c, blocked, model_->options_.kv_value_4bit.value_or(false));
  const SnapshotHeader header{kSnapshotMagic, kSnapshotVersion, impl.length, SnapKvTag(model_->options_),
                              c.num_layers, rb_k, static_cast<std::uint32_t>(impl.host_logits.size()), rb_v};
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
      return SnapFail(error_msg, "llama snapshot K copy failed");
    out += bytes_k;
    if (copier.ToHost(out, v, bytes_v) != hipSuccess)
      return SnapFail(error_msg, "llama snapshot V copy failed");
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
  if (payload.size() < sizeof(h)) return SnapFail(error_msg, "llama snapshot payload is truncated");
  std::memcpy(&h, payload.data(), sizeof(h));
  if (h.magic != kSnapshotMagic || h.version != kSnapshotVersion) return SnapFail(error_msg, "llama snapshot has a bad header");
  if (h.blocked != tag || h.layers != c.num_layers || h.row_bytes != rb_k ||
      (h.reserved != 0 && h.reserved != rb_v))
    return SnapFail(error_msg, "llama snapshot does not match this model or KV format");
  if (h.length == 0 || h.length > model_->options_.max_context || h.vocab != c.vocab_size)
    return SnapFail(error_msg, "llama snapshot length or vocabulary is out of range");
  const std::size_t bytes_k = static_cast<std::size_t>(h.length) * rb_k;
  const std::size_t bytes_v = static_cast<std::size_t>(h.length) * rb_v;
  const std::size_t expected = sizeof(h) + static_cast<std::size_t>(h.vocab) * sizeof(float) +
                               static_cast<std::size_t>(c.num_layers) * (bytes_k + bytes_v);
  if (payload.size() != expected) return SnapFail(error_msg, "llama snapshot payload has the wrong size");
  const std::uint8_t* in = payload.data() + sizeof(h);
  std::vector<float> logits(h.vocab);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);
  // Invalidate first: a failed copy must not leave a session that looks valid at its old length.
  impl.length = 0;
  hip::PinnedCopier copier;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    void* k = blocked ? static_cast<void*>(impl.buffers.kv_bk[il]) : static_cast<void*>(impl.buffers.kv_k[il]);
    void* v = blocked ? static_cast<void*>(impl.buffers.kv_bv[il]) : static_cast<void*>(impl.buffers.kv_v[il]);
    if (copier.ToDevice(k, in, bytes_k) != hipSuccess)
      return SnapFail(error_msg, "llama restore K copy failed");
    in += bytes_k;
    if (copier.ToDevice(v, in, bytes_v) != hipSuccess)
      return SnapFail(error_msg, "llama restore V copy failed");
    in += bytes_v;
  }
  impl.host_logits = std::move(logits);
  impl.length = h.length;
  return true;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(std::string* error_msg) const {
  const std::size_t total = SnapshotPayloadBytes();
  if (total == 0) {
    (void)SnapFail(error_msg, "llama session has no computed state to snapshot");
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
                              impl.argmax_out, 1, model_->weights_->config.vocab_size,
                              0);
  std::int32_t tok = -1;
  (void)hipMemcpy(&tok, impl.argmax_out, sizeof(tok), hipMemcpyDeviceToHost);
  if (getenv("LLAMA_DUMP_TOPK") != nullptr) {
    const auto& hl = impl.host_logits;
    std::vector<std::uint32_t> idx(hl.size());
    for (std::uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                        return hl[a] > hl[b];
                      });
    std::fprintf(stderr, "[llama] topk:");
    for (int k = 0; k < 20; ++k)
      std::fprintf(stderr, " %u:%.3f", idx[k], hl[idx[k]]);
    std::fprintf(stderr, " greedy=%d\n", tok);
  }
  return tok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Packed decode lanes and the merged lanes + prefill-chunk step.
//
// Several sessions each decode one token in one layer-synchronous pass: the dense projections of all lanes share one
// GemvBatched weight read (rows are independent in that kernel and, for Q8_0 weights, n = 1 takes the same kernel as
// n > 1, so a lane's result is bit-identical to Evaluate), while each lane keeps its own rope / KV append / attention
// core (AttentionCore, the exact code Evaluate runs) on its own cache. A prefill chunk never shares a GEMM with the lanes:
// it runs Extend, the same prefill core as Sync, in the same call.
// ---------------------------------------------------------------------------------------------------------------------

bool Model::PackedLanesExact() const noexcept {
  const auto q8 = [](const TensorRef& t) {
    return !t.empty() && t.type == core::GgmlType::kQ8_0 && (t.cols % 32) == 0;
  };
  if (!q8(weights_->output)) return false;
  for (const auto& l : weights_->layers) {
    if (!q8(l.wq) || !q8(l.wk) || !q8(l.wv) || !q8(l.wo) || !q8(l.ffn_gate) || !q8(l.ffn_up) || !q8(l.ffn_down))
      return false;
  }
  return true;
}

bool Model::EnsureLaneScratch(std::string* error_msg) {
  if (lane_.hidden != nullptr) return true;
  const auto& c = weights_->config;
  const std::size_t lanes = Session::kMaxLanes;
  const std::size_t qdim = static_cast<std::size_t>(c.num_heads) * c.head_dim;
  const std::size_t kvdim = static_cast<std::size_t>(c.num_kv_heads) * c.head_dim;
  const std::size_t ff = c.intermediate_size;
  std::vector<void*> got;
  const auto alloc = [&](std::size_t floats) -> float* {
    void* p = nullptr;
    if (hipMalloc(&p, floats * sizeof(float)) != hipSuccess || p == nullptr) return nullptr;
    got.push_back(p);
    return static_cast<float*>(p);
  };
  LaneScratch s;
  s.hidden = alloc(lanes * c.hidden_size);
  s.normed = alloc(lanes * c.hidden_size);
  s.q = alloc(lanes * qdim);
  s.k = alloc(lanes * kvdim);
  s.v = alloc(lanes * kvdim);
  s.attn = alloc(lanes * qdim);
  s.gate = alloc(lanes * ff);
  s.up = alloc(lanes * ff);
  s.ffn = alloc(lanes * c.hidden_size);
  s.logits = alloc(lanes * c.vocab_size);
  if (s.hidden == nullptr || s.normed == nullptr || s.q == nullptr || s.k == nullptr || s.v == nullptr ||
      s.attn == nullptr || s.gate == nullptr || s.up == nullptr || s.ffn == nullptr || s.logits == nullptr) {
    for (void* p : got) (void)hipFree(p);
    if (error_msg != nullptr) *error_msg = "llama lane scratch allocation failed";
    return false;
  }
  for (void* p : got) device_allocations_.push_back(p);
  lane_ = s;
  return true;
}

namespace {
core::engine::BatchExecStatus Refuse(std::string* error_msg, const char* why) {
  if (error_msg != nullptr) *error_msg = why;
  return core::engine::BatchExecStatus::kRefused;
}
}  // namespace

core::engine::BatchExecStatus Session::ValidateLanes(
    std::span<const LaneItem> lanes, const Session* chunk_session,
    std::string* error_msg) {
  if (lanes.empty() || lanes.size() > kMaxLanes) return Refuse(error_msg, "llama lane count out of range");
  const Model* model = lanes[0].session != nullptr ? lanes[0].session->model_.get() : nullptr;
  if (model == nullptr) return Refuse(error_msg, "llama lane has no session");
  if (!model->PackedLanesExact()) return Refuse(error_msg, "llama packed lanes need Q8_0 weights");
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const Session* s = lanes[i].session;
    if (s == nullptr || s->model_.get() != model) return Refuse(error_msg, "llama lane model mismatch");
    if (s == chunk_session) return Refuse(error_msg, "llama lane is the prefill session");
    for (std::size_t j = 0; j < i; ++j)
      if (lanes[j].session == s) return Refuse(error_msg, "llama duplicate lane");
    if (s->impl_->length + 1 > model->options_.max_context)
      return Refuse(error_msg, "llama lane context exhausted");
    if (lanes[i].token < 0 || static_cast<std::uint32_t>(lanes[i].token) >= model->weights_->config.vocab_size)
      return Refuse(error_msg, "llama lane token out of range");
  }
  return core::engine::BatchExecStatus::kExecuted;
}

bool Session::StepLanes(std::span<const LaneItem> lanes, std::string* error_msg) {
  Model& m = *lanes[0].session->model_;
  if (!m.EnsureLaneScratch(error_msg)) return false;
  const auto& w = *m.weights_;
  const auto& c = w.config;
  const auto& sc = m.lane_;
  const std::uint32_t nl = static_cast<std::uint32_t>(lanes.size());
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t qdim = c.num_heads * c.head_dim;
  const std::uint32_t kvdim = c.num_kv_heads * c.head_dim;
  const std::uint32_t ff = c.intermediate_size;
  const bool use_blocked = m.options_.kv_cache_quant == "q8";
  hipStream_t stream = 0;

  for (std::uint32_t i = 0; i < nl; ++i) {
    auto& li = *lanes[i].session->impl_;
    if (use_blocked) {
      const std::uint32_t pos = li.length;
      (void)hipMemcpyAsync(li.d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice, stream);
    }
    const std::int32_t tok = lanes[i].token;
    (void)hipMemcpyAsync(li.d_tokens, &tok, sizeof(tok), hipMemcpyHostToDevice, stream);
    kernels::Embed(w.token_embd.device, w.token_embd.type, li.d_tokens, sc.hidden + static_cast<std::size_t>(i) * hidden,
                   1, hidden, stream);
  }
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    kernels::RmsNorm(sc.hidden, static_cast<const float*>(l.attn_norm.device), sc.normed, nl, hidden, c.rms_eps, stream);
    LlamaGemm(nullptr, l.wq, sc.normed, nullptr, sc.q, nl, qdim, hidden, stream);
    LlamaGemm(nullptr, l.wk, sc.normed, nullptr, sc.k, nl, kvdim, hidden, stream);
    LlamaGemm(nullptr, l.wv, sc.normed, nullptr, sc.v, nl, kvdim, hidden, stream);
    for (std::uint32_t i = 0; i < nl; ++i) {
      Session& s = *lanes[i].session;
      auto& li = *s.impl_;
      float* const saved[4] = {li.qbuf, li.kbuf, li.vbuf, li.attn_out};
      li.qbuf = sc.q + static_cast<std::size_t>(i) * qdim;
      li.kbuf = sc.k + static_cast<std::size_t>(i) * kvdim;
      li.vbuf = sc.v + static_cast<std::size_t>(i) * kvdim;
      li.attn_out = sc.attn + static_cast<std::size_t>(i) * qdim;
      AttentionCore(s, il, 1, li.length, stream);
      li.qbuf = saved[0];
      li.kbuf = saved[1];
      li.vbuf = saved[2];
      li.attn_out = saved[3];
    }
    LlamaGemm(nullptr, l.wo, sc.attn, nullptr, sc.ffn, nl, hidden, qdim, stream);
    kernels::ResidualAdd(sc.ffn, sc.hidden, static_cast<std::size_t>(nl) * hidden, stream);
    kernels::RmsNorm(sc.hidden, static_cast<const float*>(l.ffn_norm.device), sc.normed, nl, hidden, c.rms_eps, stream);
    LlamaGemm(nullptr, l.ffn_gate, sc.normed, nullptr, sc.gate, nl, ff, hidden, stream);
    LlamaGemm(nullptr, l.ffn_up, sc.normed, nullptr, sc.up, nl, ff, hidden, stream);
    kernels::SiluMul(sc.gate, sc.up, sc.gate, static_cast<std::size_t>(nl) * ff, stream);
    LlamaGemm(nullptr, l.ffn_down, sc.gate, nullptr, sc.ffn, nl, hidden, ff, stream);
    kernels::ResidualAdd(sc.ffn, sc.hidden, static_cast<std::size_t>(nl) * hidden, stream);
  }
  kernels::RmsNorm(sc.hidden, static_cast<const float*>(w.output_norm.device), sc.normed, nl, hidden, c.rms_eps, stream);
  LlamaGemm(nullptr, w.output, sc.normed, nullptr, sc.logits, nl, c.vocab_size, hidden, stream);
  for (std::uint32_t i = 0; i < nl; ++i) {
    auto& li = *lanes[i].session->impl_;
    (void)hipMemcpyAsync(li.logits, sc.logits + static_cast<std::size_t>(i) * c.vocab_size,
                         c.vocab_size * sizeof(float), hipMemcpyDeviceToDevice, stream);
    (void)hipMemcpyAsync(li.host_logits.data(), li.logits, li.host_logits.size() * sizeof(float),
                         hipMemcpyDeviceToHost, stream);
    li.length += 1;
  }
  return Check(hipStreamSynchronize(stream), error_msg, "lane step sync");
}

core::engine::BatchExecStatus Session::StepBatch(
    std::span<const LaneItem> lanes, std::string* error_msg) {
  const auto status = ValidateLanes(lanes, nullptr, error_msg);
  if (status != core::engine::BatchExecStatus::kExecuted) return status;
  return StepLanes(lanes, error_msg) ? core::engine::BatchExecStatus::kExecuted
                                     : core::engine::BatchExecStatus::kError;
}

std::uint32_t Session::PrefillBatchRows() noexcept { return kMaxChunk; }

core::engine::BatchExecStatus Session::PrefillBatch(
    std::span<const ChunkItem> items, std::string* error_msg) {
  if (items.size() < 2) return Refuse(error_msg, "llama prefill batch needs two pieces");
  Session* first = items[0].session;
  const Model* model = first != nullptr ? first->model_.get() : nullptr;
  if (model == nullptr) return Refuse(error_msg, "llama prefill batch has no session");
  std::size_t total = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const ChunkItem& it = items[i];
    if (it.session == nullptr || it.session->model_.get() != model)
      return Refuse(error_msg, "llama prefill batch model mismatch");
    for (std::size_t j = 0; j < i; ++j)
      if (items[j].session == it.session) return Refuse(error_msg, "llama prefill batch duplicate session");
    if (it.offset >= it.prompt.size() || it.prompt.size() > model->options_.max_context ||
        (it.offset != 0 && it.offset != it.session->impl_->length))
      return Refuse(error_msg, "llama prefill piece does not continue the retained prefix");
    const std::size_t rows = it.prompt.size() - it.offset;
    const std::size_t grid_end = std::min<std::size_t>(it.prompt.size(), (it.offset / kMaxChunk + 1) * kMaxChunk);
    if (grid_end != it.prompt.size())
      return Refuse(error_msg, "llama prefill piece spans several grid pieces");
    total += rows;
  }
  if (total > kMaxChunk) return Refuse(error_msg, "llama prefill batch exceeds one pass");
  const auto& w = *model->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t qdim = c.num_heads * c.head_dim;
  const std::uint32_t kvdim = c.num_kv_heads * c.head_dim;
  const std::uint32_t ff = c.intermediate_size;
  const bool use_blocked = model->options_.kv_cache_quant == "q8";
  hipStream_t stream = 0;
  auto& b = *first->impl_;
  const auto tot = static_cast<std::uint32_t>(total);

  std::vector<std::uint32_t> row0(items.size()), rows(items.size());
  std::vector<std::int32_t> host_tokens;
  host_tokens.reserve(total);
  for (std::size_t i = 0; i < items.size(); ++i) {
    row0[i] = static_cast<std::uint32_t>(host_tokens.size());
    rows[i] = static_cast<std::uint32_t>(items[i].prompt.size() - items[i].offset);
    host_tokens.insert(host_tokens.end(), items[i].prompt.begin() + static_cast<std::ptrdiff_t>(items[i].offset),
                       items[i].prompt.end());
  }
  (void)hipMemcpy(b.d_tokens, host_tokens.data(), host_tokens.size() * sizeof(std::int32_t), hipMemcpyHostToDevice);
  kernels::Embed(w.token_embd.device, w.token_embd.type, b.d_tokens, b.hidden, tot, hidden, stream);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    kernels::RmsNorm(b.hidden, static_cast<const float*>(l.attn_norm.device), b.normed, tot, hidden, c.rms_eps, stream);
    LlamaGemm(&b.predq, l.wq, b.normed, b.x16, b.qbuf, tot, qdim, hidden, stream);
    LlamaGemm(&b.predq, l.wk, b.normed, b.x16, b.kbuf, tot, kvdim, hidden, stream);
    LlamaGemm(&b.predq, l.wv, b.normed, b.x16, b.vbuf, tot, kvdim, hidden, stream);
    for (std::size_t i = 0; i < items.size(); ++i) {
      Session& s = *items[i].session;
      auto& li = *s.impl_;
      const auto start = static_cast<std::uint32_t>(items[i].offset);
      if (use_blocked) (void)hipMemcpyAsync(li.d_pos, &start, sizeof(start), hipMemcpyHostToDevice, stream);
      float* const saved[4] = {li.qbuf, li.kbuf, li.vbuf, li.attn_out};
      li.qbuf = b.qbuf + static_cast<std::size_t>(row0[i]) * qdim;
      li.kbuf = b.kbuf + static_cast<std::size_t>(row0[i]) * kvdim;
      li.vbuf = b.vbuf + static_cast<std::size_t>(row0[i]) * kvdim;
      li.attn_out = b.attn_out + static_cast<std::size_t>(row0[i]) * qdim;
      AttentionCore(s, il, rows[i], start, stream);
      li.qbuf = saved[0];
      li.kbuf = saved[1];
      li.vbuf = saved[2];
      li.attn_out = saved[3];
    }
    LlamaGemm(&b.predq, l.wo, b.attn_out, b.x16, b.ffn_out, tot, hidden, qdim, stream);
    kernels::ResidualAdd(b.ffn_out, b.hidden, static_cast<std::size_t>(tot) * hidden, stream);
    kernels::RmsNorm(b.hidden, static_cast<const float*>(l.ffn_norm.device), b.normed, tot, hidden, c.rms_eps, stream);
    LlamaGemm(&b.predq, l.ffn_gate, b.normed, b.x16, b.gate_out, tot, ff, hidden, stream);
    LlamaGemm(&b.predq, l.ffn_up, b.normed, b.x16, b.up_out, tot, ff, hidden, stream);
    kernels::SiluMul(b.gate_out, b.up_out, b.gate_out, static_cast<std::size_t>(tot) * ff, stream);
    LlamaGemm(&b.predq, l.ffn_down, b.gate_out, b.x16, b.ffn_out, tot, hidden, ff, stream);
    kernels::ResidualAdd(b.ffn_out, b.hidden, static_cast<std::size_t>(tot) * hidden, stream);
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    Session& s = *items[i].session;
    auto& li = *s.impl_;
    const auto start = static_cast<std::uint32_t>(items[i].offset);
    if (use_blocked) (void)hipMemcpyAsync(li.d_pos, &start, sizeof(start), hipMemcpyHostToDevice, stream);
    float* const saved_hidden = li.hidden;
    li.hidden = b.hidden + static_cast<std::size_t>(row0[i]) * hidden;
    ForwardFinish(s, rows[i], start, stream);
    li.hidden = saved_hidden;
  }
  const hipError_t err = hipStreamSynchronize(stream);
  if (err != hipSuccess) {
    if (error_msg != nullptr) *error_msg = std::string("llama prefill batch sync: ") + hipGetErrorString(err);
    return core::engine::BatchExecStatus::kError;
  }
  return core::engine::BatchExecStatus::kExecuted;
}

core::engine::BatchExecStatus Session::DecodeBatchWithChunk(
    std::span<const LaneItem> lanes, const ChunkItem& chunk,
    std::string* error_msg, bool* lanes_advanced) {
  if (lanes_advanced != nullptr) *lanes_advanced = false;
  if (chunk.session == nullptr || chunk.offset > chunk.prompt.size() ||
      (chunk.offset != 0 && chunk.offset != chunk.prompt.size() && chunk.session->impl_->length != chunk.offset))
    return Refuse(error_msg, "llama chunk does not continue the retained prefix");
  if (chunk.prompt.size() > chunk.session->model_->options_.max_context)
    return Refuse(error_msg, "llama chunk exceeds the context");
  const auto status = ValidateLanes(lanes, chunk.session, error_msg);
  if (status != core::engine::BatchExecStatus::kExecuted) return status;
  if (!StepLanes(lanes, error_msg)) return core::engine::BatchExecStatus::kError;
  if (lanes_advanced != nullptr) *lanes_advanced = true;
  if (chunk.offset == chunk.prompt.size())
    return core::engine::BatchExecStatus::kExecuted;  // the chunk rows are deferred to a later grid boundary
  return chunk.session->Extend(chunk.prompt, chunk.offset, error_msg)
             ? core::engine::BatchExecStatus::kExecuted
             : core::engine::BatchExecStatus::kError;
}

}  // namespace mbufo::models::llama
