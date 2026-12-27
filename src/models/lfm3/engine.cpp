// LFM3 hybrid decoder runtime: GGUF load (BF16 weights narrowed to F16 at
// mirror time, the shared core GEMM contract), chunked prefill, single-token
// decode. Layers follow HF Lfm3DecoderLayer exactly:
//   h = op(norm(x)); y = post_op(attn_or_conv(h)) [sandwich]; x += y
//   f = post_ffn(MLP(ffn_norm(x))); x += f
// Attention: per-head RMSNorm on Q/K, zero-tail partial RoPE (full layers
// theta 1e6 partial 0.5; sliding layers theta 1e4 partial 1.0), per-head
// sigmoid gate on the attention output. Conv layers: gated depthwise causal
// conv7 with a [6, hidden] rolling state.
#include "src/models/lfm3/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/models/lfm3/kernels/kernels.hpp"
#include "src/models/llama/kernels/kernels.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"

namespace mbufo::models::lfm3 {
namespace {

bool Check(hipError_t err, std::string* error_msg, const char* what) {
  if (err == hipSuccess)
    return true;
  if (error_msg != nullptr && error_msg->empty())
    *error_msg = std::string("lfm3 HIP failure in ") + what;
  return false;
}

// Mirrors one weight tensor to device. The converted GGUF stores the
// weights as F32; the dense runtime is F16-native, so matrices are
// narrowed to a separate F16 device buffer (norms stay F32 on device).
// BF16 artifacts narrow in place, as in llama.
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
    llama::kernels::ConvertBf16ToF16(static_cast<const std::uint16_t*>(dev),
                                     static_cast<__half*>(dev),
                                     t.size_bytes / 2, nullptr);
    if (!Check(hipStreamSynchronize(nullptr), error_msg,
               "bf16 upload convert")) {
      return false;
    }
    t.type = core::GgmlType::kF16;
  } else if (t.type == core::GgmlType::kF32 && t.rows > 1) {
    // Matrix weights are F32 in the artifact but the shared GEMM paths are
    // F16-native: narrow to a second device buffer and drop the F32 copy.
    const std::size_t elems = static_cast<std::size_t>(t.rows) * t.cols;
    void* narrow = nullptr;
    if (!Check(hipMalloc(&narrow, elems * sizeof(__half)), error_msg,
               "f32->f16 weight alloc")) {
      return false;
    }
    llama::kernels::F32ToF16(static_cast<const float*>(dev),
                             static_cast<__half*>(narrow), elems, nullptr);
    if (!Check(hipStreamSynchronize(nullptr), error_msg,
               "f32->f16 weight convert")) {
      (void)hipFree(narrow);
      return false;
    }
    (void)hipFree(dev);
    owned.back() = narrow;
    t.device = narrow;
    t.size_bytes = elems * sizeof(__half);
    t.type = core::GgmlType::kF16;
  }
  return true;
}

bool UploadWeights(ModelWeights& w, std::vector<void*>& owned,
                   std::string* error_msg) {
  auto M = [&](TensorRef& t) { return MirrorTensor(t, owned, error_msg); };
  if (!M(w.token_embd) || !M(w.output_norm) || !M(w.output))
    return false;
  for (auto& l : w.layers) {
    if (!M(l.attn_norm) || !M(l.post_attention_norm) || !M(l.ffn_norm) ||
        !M(l.post_ffn_norm) || !M(l.ffn_gate) || !M(l.ffn_up) || !M(l.ffn_down))
      return false;
    if (l.is_attention) {
      if (!M(l.wq) || !M(l.wk) || !M(l.wv) || !M(l.wo) || !M(l.attn_gate) ||
          !M(l.attn_q_norm) || !M(l.attn_k_norm))
        return false;
    } else {
      if (!M(l.ssm_in) || !M(l.ssm_conv1d) || !M(l.ssm_out))
        return false;
    }
  }
  return true;
}

// Shared GEMM shape: decode rides the type-dispatched GemvDecode (F16
// dense and quantized alike); prefill stages F16 activations once and
// rides QuantGemmPrefill (F16 unquantized, Q8_0 dense, K-quants
// dequantized). Falls back to the legacy batched GEMV for shapes the
// dispatcher refuses. Writes Y[n, m] = X[n, k] * W[m, k]^T.
void Gemm(const TensorRef& w, const float* x, float* y, std::uint32_t n,
          std::uint32_t m, std::uint32_t k, __half* x16_scratch,
          hipStream_t stream, void* q8_act_scratch = nullptr,
          std::size_t q8_act_capacity = 0, void* preq_scratch = nullptr,
          std::size_t preq_bytes = 0) {
  namespace gemm = core::compute::gemm;
  const void* dev = w.device != nullptr ? w.device : w.data;
  if (n <= 8 && gemm::GemvDecode(dev, static_cast<int>(w.type), x, y, n, m, k,
                                 preq_scratch, preq_bytes,
                                 stream) == ::mbufo::core::quant::Status::kOk) {
    return;
  }
  if (n <= 8) {
    gemm::GemvBatched(dev, static_cast<int>(w.type), w.RowBytes(), k, x, y, n,
                      m, 0.0F, stream);
    return;
  }
  if (w.type == core::GgmlType::kQ8_0 && q8_act_scratch != nullptr &&
      hip::QuantizedActivationBytes(n, k) <= q8_act_capacity) {
    hip::LaunchQuantizeActivationQ8_1FromFp32(x, q8_act_scratch, n, k, stream);
    hip::LaunchBatchedQuantGEMMPreQuantized(w.type, dev, q8_act_scratch, y, n,
                                            m, k, stream);
    return;
  }
  llama::kernels::F32ToF16(x, x16_scratch, static_cast<std::size_t>(n) * k,
                           stream);
  if (gemm::QuantGemmPrefill(dev, static_cast<int>(w.type), x16_scratch, y, n,
                             m, k, nullptr, 0,
                             stream) == ::mbufo::core::quant::Status::kOk) {
    return;
  }
  if (w.type == core::GgmlType::kF16) {
    gemm::UnquantizedF16Gemm(dev, x16_scratch, y, n, m, k, stream);
  } else {
    gemm::DenseF16Gemm(dev, x16_scratch, y, n, m, k, stream);
  }
}

}  // namespace

struct Session::Impl {
  // Per-session device buffers (allocated once at first Ensure).
  float* hidden{nullptr};    // [n, H] residual stream
  float* normed{nullptr};    // [n, H]
  float* op_out{nullptr};    // [n, H] post-norm operator output
  float* qbuf{nullptr};      // [n, heads*d]
  float* kbuf{nullptr};      // [n, kv*d]
  float* vbuf{nullptr};      // [n, kv*d]
  float* attn_out{nullptr};  // [n, heads*d]
  float* gated{nullptr};     // [n, H] conv gated output
  float* gatebuf{nullptr};   // [n, heads] sigmoid gate inputs
  float* ffn_gate{nullptr};  // [n, I]
  float* ffn_up{nullptr};    // [n, I]
  float* ffn_act{nullptr};   // [n, I]
  float* ffn_out{nullptr};   // [n, H]
  float* logits{nullptr};    // [vocab]
  core::compute::gemm::ArgmaxCandidate* argmax_scratch{nullptr};
  std::int32_t* argmax_out{nullptr};
  std::int32_t* token_slot{nullptr};  // [1] pinned device token for Evaluate
  float* img_feats{nullptr};  // device copy of injected image features
  __half* x16{nullptr};       // [n, max(H, I, vocab-in)] F16 GEMM staging
  void* q8_act{nullptr};     // tiled Q8_1 activation staging (prefill)
  std::size_t q8_act_capacity{0};
  void* preq{nullptr};       // Q8_1 activations for narrow decode GEMV
  std::size_t preq_bytes{0};
  std::vector<__half*> kv_k;  // per layer (attention layers only, F16 mode)
  std::vector<__half*> kv_v;
  std::vector<std::uint8_t*> kv_bk;  // per layer (attention layers only, blocked mode)
  std::vector<std::uint8_t*> kv_bv;
  __half* stage_k{nullptr};  // single shared F16 staging buffer (blocked mode)
  __half* stage_v{nullptr};
  std::uint32_t* d_pos{nullptr};
  bool use_blocked{false};
  bool kv_key_4bit{false};
  bool kv_value_4bit{false};
  std::uint32_t k_bb{34};
  std::uint32_t v_bb{34};
  std::vector<float*> conv_state;  // per layer [K-1, H] (conv layers only)
  std::vector<std::int32_t> history;
  std::vector<float> pending_feats;              // host copy until Forward
  std::vector<std::uint32_t> pending_positions;  // absolute positions
  std::uint32_t length{0};
  std::size_t cap_tokens{0};

  ~Impl() {
    auto free = [](auto* p) {
      if (p != nullptr)
        (void)hipFree(p);
    };
    free(hidden);
    free(normed);
    free(op_out);
    free(qbuf);
    free(kbuf);
    free(vbuf);
    free(attn_out);
    free(gated);
    free(gatebuf);
    free(ffn_gate);
    free(ffn_up);
    free(ffn_act);
    free(ffn_out);
    free(logits);
    free(argmax_scratch);
    free(argmax_out);
    free(token_slot);
    free(img_feats);
    free(x16);
    free(q8_act);
    free(preq);
    for (auto* p : kv_k)
      free(p);
    for (auto* p : kv_v)
      free(p);
    for (auto* p : kv_bk)
      free(p);
    for (auto* p : kv_bv)
      free(p);
    free(stage_k);
    free(stage_v);
    free(d_pos);
    for (auto* p : conv_state)
      free(p);
  }

  bool Ensure(const ModelWeights& w, const ModelOptions& opts,
              std::string* error_msg) {
    const std::uint32_t max_context = opts.max_context;
    if (cap_tokens >= max_context)
      return true;
    use_blocked = (opts.kv_cache_quant == "q8");
    kv_key_4bit = use_blocked && opts.kv_key_4bit.value_or(false);
    kv_value_4bit = use_blocked && opts.kv_value_4bit.value_or(false);
    k_bb = kv_key_4bit ? 18U : 34U;
    v_bb = kv_value_4bit ? 18U : 34U;
    const auto& c = w.config;
    if (use_blocked && (c.head_dim % 32U != 0U)) {
      if (error_msg != nullptr) {
        *error_msg = "lfm3 blocked KV requires head_dim to be a multiple of 32";
      }
      return false;
    }
    const std::size_t n = max_context;
    const std::size_t h = c.hidden_size;
    const std::size_t i = c.intermediate_size;
    const std::size_t qd = c.num_heads * c.head_dim;
    const std::size_t kvd = c.num_kv_heads * c.head_dim;
    const std::size_t rb_k = use_blocked
                                 ? core::compute::blocked_kv::KvBlockedRowBytes(
                                       static_cast<std::uint32_t>(kvd), k_bb)
                                 : kvd * sizeof(__half);
    const std::size_t rb_v = use_blocked
                                 ? core::compute::blocked_kv::KvBlockedRowBytes(
                                       static_cast<std::uint32_t>(kvd), v_bb)
                                 : kvd * sizeof(__half);
    {
      // Session buffers scale with max_context and a fresh span runs as one
      // activation span, so an oversized context otherwise fails midway
      // through allocation with a cryptic HIP error. Estimate the total up
      // front and fail with the feasible context instead.
      std::size_t attn_layers = 0;
      std::size_t conv_elems = 0;
      for (const auto& l : w.layers) {
        if (l.is_attention)
          ++attn_layers;
        else if (c.conv_kernel > 1)
          conv_elems += static_cast<std::size_t>(c.conv_kernel - 1) * h;
      }
      const std::size_t kv_per_tok =
          attn_layers * (rb_k + rb_v) +
          (use_blocked ? 2 * kvd * sizeof(__half) : 0);
      const std::size_t per_token =
          (5 * h + 2 * qd + 2 * kvd + c.num_heads + 3 * i) * sizeof(float) +
          static_cast<std::size_t>(std::max({h, i, static_cast<std::size_t>(c.vocab_size)})) *
              sizeof(__half) +
          kv_per_tok +
          hip::QuantizedActivationBytes(1, std::max(h, i));
      const std::size_t fixed = c.vocab_size * sizeof(float) + conv_elems * sizeof(float) +
                                core::compute::gemm::NarrowQ80PrequantBytes(8, std::max(h, i)) +
                                core::compute::gemm::kArgmaxParts * sizeof(core::compute::gemm::ArgmaxCandidate) +
                                2 * sizeof(std::int32_t);
      const std::size_t total = fixed + per_token * n;
      std::size_t free_bytes = 0, dev_total = 0;
      if (hipMemGetInfo(&free_bytes, &dev_total) == hipSuccess && per_token > 0) {
        const std::size_t budget = free_bytes / 10 * 9;
        if (total > budget) {
          const std::size_t feasible =
              budget > fixed ? (budget - fixed) / per_token : 0;
          if (error_msg != nullptr)
            *error_msg = "lfm3 session buffers for context " + std::to_string(n) +
                         " need ~" + std::to_string(total >> 20) +
                         " MiB (device free " + std::to_string(free_bytes >> 20) +
                         " MiB); reduce --context to at most " +
                         std::to_string(feasible) + " tokens";
          return false;
        }
      }
    }
    auto alloc = [&](float** p, std::size_t elems) {
      return Check(
          hipMalloc(reinterpret_cast<void**>(p), elems * sizeof(float)),
          error_msg, "buffer alloc");
    };
    if (!alloc(&hidden, n * h) || !alloc(&normed, n * h) ||
        !alloc(&op_out, n * h) || !alloc(&qbuf, n * qd) ||
        !alloc(&kbuf, n * kvd) || !alloc(&vbuf, n * kvd) ||
        !alloc(&attn_out, n * qd) || !alloc(&gated, n * h) ||
        !alloc(&gatebuf, n * c.num_heads) || !alloc(&ffn_gate, n * i) ||
        !alloc(&ffn_up, n * i) || !alloc(&ffn_act, n * i) ||
        !alloc(&ffn_out, n * h) || !alloc(&logits, c.vocab_size))
      return false;
    if (!Check(
            hipMalloc(
                reinterpret_cast<void**>(&x16),
                n * std::max({h, i, static_cast<std::size_t>(c.vocab_size)}) *
                    sizeof(__half)),
            error_msg, "buffer alloc"))
      return false;
    q8_act_capacity =
        hip::QuantizedActivationBytes(n, std::max(h, i));
    if (!Check(hipMalloc(reinterpret_cast<void**>(&q8_act), q8_act_capacity),
               error_msg, "q8 act alloc"))
      return false;
    preq_bytes = core::compute::gemm::NarrowQ80PrequantBytes(8, std::max(h, i));
    if (!Check(hipMalloc(reinterpret_cast<void**>(&preq), preq_bytes),
               error_msg, "preq alloc"))
      return false;
    if (!Check(hipMalloc(reinterpret_cast<void**>(&argmax_scratch),
                         core::compute::gemm::kArgmaxParts *
                             sizeof(core::compute::gemm::ArgmaxCandidate)),
               error_msg, "argmax scratch alloc") ||
        !Check(hipMalloc(reinterpret_cast<void**>(&argmax_out),
                         sizeof(std::int32_t)),
               error_msg, "argmax out alloc") ||
        !Check(hipMalloc(reinterpret_cast<void**>(&token_slot),
                         sizeof(std::int32_t)),
               error_msg, "token slot alloc"))
      return false;
    kv_k.assign(c.num_layers, nullptr);
    kv_v.assign(c.num_layers, nullptr);
    kv_bk.assign(c.num_layers, nullptr);
    kv_bv.assign(c.num_layers, nullptr);
    conv_state.assign(c.num_layers, nullptr);
    if (use_blocked) {
      const std::size_t stage_bytes =
          static_cast<std::size_t>(max_context) * kvd * sizeof(__half);
      if (!Check(hipMalloc(reinterpret_cast<void**>(&stage_k), stage_bytes),
                 error_msg, "stage_k alloc") ||
          !Check(hipMalloc(reinterpret_cast<void**>(&stage_v), stage_bytes),
                 error_msg, "stage_v alloc") ||
          !Check(hipMalloc(reinterpret_cast<void**>(&d_pos),
                           sizeof(std::uint32_t)),
                 error_msg, "d_pos alloc"))
        return false;
    }
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (w.layers[il].is_attention) {
        if (use_blocked) {
          if (!Check(hipMalloc(reinterpret_cast<void**>(&kv_bk[il]),
                               static_cast<std::size_t>(max_context) * rb_k),
                     error_msg, "kv_bk alloc") ||
              !Check(hipMalloc(reinterpret_cast<void**>(&kv_bv[il]),
                               static_cast<std::size_t>(max_context) * rb_v),
                     error_msg, "kv_bv alloc"))
            return false;
        } else {
          const std::size_t bytes =
              static_cast<std::size_t>(max_context) * kvd * sizeof(__half);
          if (!Check(hipMalloc(reinterpret_cast<void**>(&kv_k[il]), bytes),
                     error_msg, "kv alloc") ||
              !Check(hipMalloc(reinterpret_cast<void**>(&kv_v[il]), bytes),
                     error_msg, "kv alloc"))
            return false;
        }
      } else if (c.conv_kernel > 1) {
        const std::size_t elems =
            static_cast<std::size_t>(c.conv_kernel - 1) * h;
        if (!alloc(&conv_state[il], elems))
          return false;
        if (!Check(hipMemset(conv_state[il], 0, elems * sizeof(float)),
                   error_msg, "conv state init"))
          return false;
      }
    }
    cap_tokens = max_context;
    return true;
  }
};

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------
Model::~Model() {
  ReleaseAllDeviceMemory();
}

void Model::ReleaseAllDeviceMemory() const {
  for (void* p : device_allocations_) {
    (void)hipFree(p);
  }
  device_allocations_.clear();
}

std::shared_ptr<Model> Model::Load(const std::string& model_path,
                                   const ModelOptions& options,
                                   std::string* error_msg) {
  auto model_owner = std::shared_ptr<Model>(new Model());
  model_owner->options_ = options;
  std::string load_error;
  model_owner->reader_ = core::GgufReader::OpenFile(model_path, &load_error);
  if (!model_owner->reader_) {
    if (error_msg != nullptr)
      *error_msg = "Failed to open LFM3 GGUF: " + load_error;
    return nullptr;
  }
  auto weights = ModelWeights::Bind(*model_owner->reader_, &load_error);
  if (!weights.has_value()) {
    if (error_msg != nullptr)
      *error_msg = "Failed to bind LFM3 weights: " + load_error;
    return nullptr;
  }
  model_owner->weights_ = std::make_unique<ModelWeights>(std::move(*weights));
  if (model_owner->options_.max_context == 0) {
    model_owner->options_.max_context =
        model_owner->weights_->config.context_length;
  }
  if (!UploadWeights(*model_owner->weights_, model_owner->device_allocations_,
                     &load_error)) {
    if (error_msg != nullptr)
      *error_msg = "Failed to mirror LFM3 weights to device: " + load_error;
    return nullptr;
  }
  auto tokenizer = tokenization::QwenTokenizer::CreateFromGguf(
      *model_owner->reader_, &load_error);
  if (tokenizer == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "Failed to create LFM3 tokenizer: " + load_error;
    return nullptr;
  }
  model_owner->tokenizer_ = std::move(tokenizer);
  if (!options.vision_model_path.empty()) {
    auto vision = VisionEncoder::Load(options.vision_model_path,
                                      model_owner->weights_->config.hidden_size,
                                      nullptr, &load_error);
    if (!vision) {
      if (error_msg != nullptr)
        *error_msg = "Failed to load LFM3 vision encoder: " + load_error;
      return nullptr;
    }
    model_owner->vision_ = std::move(vision);
  }
  return model_owner;
}

std::vector<std::int32_t> Model::Tokenize(std::string_view text,
                                          bool add_bos) const {
  tokenization::TokenizerOptions opts;
  opts.add_bos = add_bos;
  opts.parse_special_tokens = true;
  const auto ids = tokenizer_->Encode(text, opts);
  return {ids.begin(), ids.end()};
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

std::string Model::ModelName() const {
  return "lfm3";
}

std::size_t Model::ResidentBytes() const noexcept {
  std::size_t total = 0;
  auto add = [&](const TensorRef& t) { total += t.size_bytes; };
  add(weights_->token_embd);
  add(weights_->output_norm);
  add(weights_->output);
  for (const auto& l : weights_->layers) {
    add(l.attn_norm);
    add(l.post_attention_norm);
    add(l.ffn_norm);
    add(l.post_ffn_norm);
    add(l.ffn_gate);
    add(l.ffn_up);
    add(l.ffn_down);
    add(l.wq);
    add(l.wk);
    add(l.wv);
    add(l.wo);
    add(l.attn_gate);
    add(l.attn_q_norm);
    add(l.attn_k_norm);
    add(l.ssm_in);
    add(l.ssm_conv1d);
    add(l.ssm_out);
  }
  if (vision_)
    total += vision_->ResidentBytes();
  return total;
}

bool Model::EncodeImage(const core::Image& image, VisionEncoder::Result* out,
                        std::string* error_msg) {
  if (vision_ == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "LFM3 model was loaded without --mmproj (vision disabled)";
    return false;
  }
  return vision_->Encode(image, out, error_msg);
}

// ---------------------------------------------------------------------------
// Session
// ---------------------------------------------------------------------------
Session::Session(std::shared_ptr<Model> model, std::string* error_msg)
    : model_(std::move(model)), impl_(std::make_unique<Impl>()) {
  (void)error_msg;
}

Session::~Session() = default;

std::unique_ptr<Session> Model::CreateSession(std::string* error_msg) {
  auto session =
      std::unique_ptr<Session>(new Session(shared_from_this(), error_msg));
  std::string error;
  if (!session->impl_->Ensure(*weights_, options_, &error)) {
    if (error_msg != nullptr)
      *error_msg = error;
    return nullptr;
  }
  return session;
}

void Session::SetImageFeatures(std::vector<float> features,
                               std::vector<std::uint32_t> positions) {
  impl_->pending_feats = std::move(features);
  impl_->pending_positions = std::move(positions);
}

// One forward pass over `n` tokens starting at absolute `start_pos`.
// `ids` are device token ids (already uploaded by the caller) or nullptr
// when hidden states were prefilled by image injection.
namespace {
class Lfm3FlashDecodeKernel final
    : public core::compute::flash_sink::IFlashDecodeKernel {
 public:
  [[nodiscard]] bool Decode(
      const core::compute::flash_sink::FlashDecodeArgs& a) const override {
    const bool flashed =
        a.n_tokens >= 1 &&
        core::compute::flash_wmma_gqa::FlashWmmaPrefill(
            a.q, static_cast<const __half*>(a.k_cache),
            static_cast<const __half*>(a.v_cache), a.sinks, a.out, a.n_tokens,
            a.start_pos, a.heads, a.kv_heads, a.d, a.window, a.score_scale,
            static_cast<hipStream_t>(a.stream));
    if (!flashed) {
      kernels::AttentionF16Window(
          a.q, static_cast<const __half*>(a.k_cache),
          static_cast<const __half*>(a.v_cache), a.out, a.n_tokens,
          a.start_pos, a.heads, a.kv_heads, a.d, a.window, a.score_scale,
          static_cast<hipStream_t>(a.stream));
    }
    return true;
  }
  [[nodiscard]] std::string_view Name() const override {
    return "lfm3_wmma_f16window";
  }
};
}  // namespace

const core::compute::flash_sink::IFlashDecodeKernel& DecodeKernel() {
  static const Lfm3FlashDecodeKernel kInstance;
  return kInstance;
}

bool Session::ForwardSpan(const std::int32_t* ids, std::uint32_t n,
                          std::uint32_t start_pos, std::string* error_msg) {
  auto& impl = *impl_;
  auto& model = *model_;
  const auto& w = *model.weights_;
  const auto& c = w.config;
  const std::uint32_t H = c.hidden_size;
  const std::uint32_t I = c.intermediate_size;
  const std::uint32_t QD = c.num_heads * c.head_dim;
  const std::uint32_t KVD = c.num_kv_heads * c.head_dim;
  hipStream_t stream = nullptr;

  if (ids != nullptr) {
    llama::kernels::Embed(w.token_embd.device, w.token_embd.type, ids,
                          impl.hidden, n, H, stream);
  }

  // Image feature injection: replace rows at pending positions (positions
  // are absolute in the full sequence). Uploaded once per Sync span.
  if (!impl.pending_feats.empty()) {
    const std::uint32_t rows =
        static_cast<std::uint32_t>(impl.pending_positions.size());
    if (impl.img_feats != nullptr) {
      (void)hipFree(impl.img_feats);
      impl.img_feats = nullptr;
    }
    if (!Check(hipMalloc(reinterpret_cast<void**>(&impl.img_feats),
                         impl.pending_feats.size() * sizeof(float)),
               error_msg, "image feats alloc"))
      return false;
    if (!Check(hipMemcpy(impl.img_feats, impl.pending_feats.data(),
                         impl.pending_feats.size() * sizeof(float),
                         hipMemcpyHostToDevice),
               error_msg, "image feats copy"))
      return false;
    // Small device-side scatter: one block per image token.
    // (Implemented as a tiny kernel via lambda-free global below would need
    // a named kernel; use a synchronous per-row copy instead — image token
    // counts are small (<= ~1024) and this runs once per request.)
    for (std::uint32_t r = 0; r < rows; ++r) {
      const std::uint32_t pos = impl.pending_positions[r];
      if (pos < start_pos || pos >= start_pos + n)
        continue;
      if (!Check(hipMemcpy(impl.hidden +
                               static_cast<std::size_t>(pos - start_pos) * H,
                           impl.img_feats + static_cast<std::size_t>(r) * H,
                           H * sizeof(float), hipMemcpyDeviceToDevice),
                 error_msg, "image feats inject"))
        return false;
    }
    impl.pending_feats.clear();
    impl.pending_positions.clear();
    (void)hipFree(impl.img_feats);
    impl.img_feats = nullptr;
  }

  const float score_scale = 1.0F / std::sqrt(static_cast<float>(c.head_dim));
  if (impl.use_blocked) {
    if (!Check(hipMemcpyAsync(impl.d_pos, &start_pos, sizeof(start_pos),
                              hipMemcpyHostToDevice, stream),
               error_msg, "lfm3 copy d_pos"))
      return false;
  }

  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    // --- operator block (sandwich norm) ---
    llama::kernels::RmsNorm(impl.hidden,
                            static_cast<const float*>(l.attn_norm.device),
                            impl.normed, n, H, c.rms_eps, stream);
    float* opnorm = impl.normed;
    if (l.is_attention) {
      // Decode (n==1, all Q8_0): one prequantize + one QKV GEMV and a
      // narrow gate GEMV on the same prequantized input (per-row math
      // identical to four GemvDecode calls). Falls back cleanly.
      bool fused_qkv = false;
      if (n == 1 && l.wq.type == core::GgmlType::kQ8_0 &&
          l.wk.type == core::GgmlType::kQ8_0 &&
          l.wv.type == core::GgmlType::kQ8_0 &&
          l.attn_gate.type == core::GgmlType::kQ8_0 &&
          impl.preq != nullptr &&
          impl.preq_bytes >=
              core::compute::gemm::NarrowQ80PrequantBytes(1, H)) {
        if (core::compute::gemm::PrequantizeQ8_1(opnorm, impl.preq, 1, H,
                                                  stream) == 0) {
        const core::compute::gemm::NarrowQ80Target targets[4] = {
            {l.wq.device, impl.qbuf, QD},
            {l.wk.device, impl.kbuf, KVD},
            {l.wv.device, impl.vbuf, KVD},
            {l.attn_gate.device, impl.gatebuf, c.num_heads}};
        fused_qkv = core::compute::gemm::LaunchNarrowQ80MultiDecode(
            targets, 4, impl.preq, H, 1,
            core::compute::gemm::NarrowQ80PrequantStrideBlocks(H), stream);
      }
      }
      if (!fused_qkv) {
        Gemm(l.wq, opnorm, impl.qbuf, n, QD, H, impl.x16, stream, impl.q8_act,
             impl.q8_act_capacity, impl.preq, impl.preq_bytes);
        Gemm(l.wk, opnorm, impl.kbuf, n, KVD, H, impl.x16, stream, impl.q8_act,
             impl.q8_act_capacity, impl.preq, impl.preq_bytes);
        Gemm(l.wv, opnorm, impl.vbuf, n, KVD, H, impl.x16, stream, impl.q8_act,
             impl.q8_act_capacity, impl.preq, impl.preq_bytes);
      }
      const bool sliding = l.is_sliding;
      const std::uint32_t rot_dim =
          sliding ? c.head_dim
                  : static_cast<std::uint32_t>(static_cast<float>(c.head_dim) *
                                               c.rope_partial_full) &
                        ~1u;
      const float theta = sliding ? c.rope_theta_sliding : c.rope_theta_full;
      // Decode (n==1, d==128): fused norm+rope(+store) kernels reproduce
      // HeadRmsNorm+RopeZeroTail(+StoreKvF16) bit-for-bit with fewer
      // launches. V store stays separate (V has no norm/rope).
      const bool fused_qk = (!impl.use_blocked && n == 1 && c.head_dim == 128u);
      __half* k_plane = impl.kv_k[il];
      __half* v_plane = impl.kv_v[il];
      if (fused_qk) {
        kernels::QNormRopeFused(impl.qbuf,
                                static_cast<const float*>(l.attn_q_norm.device),
                                n, c.num_heads, c.head_dim, rot_dim, start_pos,
                                theta, c.rms_eps, stream);
        kernels::KNormRopeStoreFused(
            impl.kbuf, static_cast<const float*>(l.attn_k_norm.device),
            impl.kv_k[il], n, c.num_kv_heads, c.head_dim, rot_dim, start_pos,
            theta, c.rms_eps, stream);
        llama::kernels::StoreKvF16(impl.vbuf, impl.kv_v[il], n, KVD, start_pos,
                                   stream);
      } else {
        kernels::HeadRmsNorm(
            impl.qbuf, static_cast<const float*>(l.attn_q_norm.device), impl.qbuf,
            n, c.num_heads, c.head_dim, c.rms_eps, stream);
        kernels::HeadRmsNorm(
            impl.kbuf, static_cast<const float*>(l.attn_k_norm.device), impl.kbuf,
            n, c.num_kv_heads, c.head_dim, c.rms_eps, stream);
        kernels::RopeZeroTail(impl.qbuf, n, c.num_heads, c.head_dim, rot_dim,
                              start_pos, theta, stream);
        kernels::RopeZeroTail(impl.kbuf, n, c.num_kv_heads, c.head_dim, rot_dim,
                              start_pos, theta, stream);
        if (impl.use_blocked) {
          namespace blocked = core::compute::blocked_kv;
          const float k_range = impl.kv_key_4bit ? 7.0F : 127.0F;
          const float v_range = impl.kv_value_4bit ? 7.0F : 127.0F;
          blocked::QuantizeKvRows(impl.kbuf, KVD, c.head_dim, impl.kv_bk[il],
                                  KVD, c.num_kv_heads, c.head_dim, n,
                                  blocked::KvCodec::kQ8, k_range, impl.k_bb,
                                  impl.d_pos, stream);
          blocked::QuantizeKvRows(impl.vbuf, KVD, c.head_dim, impl.kv_bv[il],
                                  KVD, c.num_kv_heads, c.head_dim, n,
                                  blocked::KvCodec::kQ8, v_range, impl.v_bb,
                                  impl.d_pos, stream);
          (void)blocked::DequantizeKvRows(
              impl.kv_bk[il], impl.stage_k, impl.kv_bv[il], impl.stage_v,
              (start_pos + n) * c.num_kv_heads, c.head_dim, impl.k_bb,
              impl.v_bb, blocked::KvCodec::kQ8, stream);
          k_plane = impl.stage_k;
          v_plane = impl.stage_v;
        } else {
          llama::kernels::StoreKvF16(impl.kbuf, impl.kv_k[il], n, KVD,
                                     start_pos, stream);
          llama::kernels::StoreKvF16(impl.vbuf, impl.kv_v[il], n, KVD,
                                     start_pos, stream);
        }
      }
      // WMMA flash attention (d=128, any even GQA ratio, sliding
      // window native) for prefill AND decode; unsupported shapes
      // keep the scalar grouped window kernel. Math: F16 QK/P with
      // F32 online softmax - different rounding than the scalar
      // path, standard flash tradeoff; validated by generation
      // determinism checks.
      (void)DecodeKernel().Decode(
          {impl.qbuf, k_plane, v_plane, nullptr, impl.attn_out, n,
           start_pos, start_pos + n, c.num_heads, c.num_kv_heads, c.head_dim,
           sliding ? c.sliding_window : 0u, score_scale, stream, nullptr, 0});
      if (!fused_qkv) {
        Gemm(l.attn_gate, opnorm, impl.gatebuf, n, c.num_heads, H, impl.x16,
             stream, impl.q8_act, impl.q8_act_capacity, impl.preq,
             impl.preq_bytes);
      }
      kernels::SigmoidGate(impl.attn_out, impl.gatebuf, impl.attn_out, n,
                           c.num_heads, c.head_dim, stream);
      Gemm(l.wo, impl.attn_out, impl.op_out, n, H, QD, impl.x16, stream,
           impl.q8_act, impl.q8_act_capacity, impl.preq, impl.preq_bytes);
    } else {
      // Gated short-conv: normed -> ssm_in (B|C|x) -> gated conv -> ssm_out.
      // impl.gated doubles as the B|C|x buffer's low half? No: B|C|x needs
      // its own [n, 3H] buffer; reuse ffn_gate ([n, I], I >= 3H here since
      // 7680 >= 6144) as scratch.
      float* bct = impl.ffn_gate;
      Gemm(l.ssm_in, opnorm, bct, n, 3 * H, H, impl.x16, stream, impl.q8_act,
           impl.q8_act_capacity, impl.preq, impl.preq_bytes);
      const __half* conv_w = static_cast<const __half*>(l.ssm_conv1d.device);
      if (n == 1) {
        kernels::GatedConvDecode(bct, conv_w, impl.gated, impl.conv_state[il],
                                 H, c.conv_kernel, stream);
      } else {
        float* st =
            (start_pos == 0) ? impl.conv_state[il] : impl.conv_state[il];
        // Prefill reads history from state only through the save kernel at
        // the end; positions before the span have no B*x rows in bct, so a
        // nonzero start_pos prefill (extension) must go through decode
        // steps. Extensions are handled by Sync chunking (see Sync).
        (void)st;
        kernels::GatedConvPrefill(bct, conv_w, impl.gated, impl.conv_state[il],
                                  n, H, c.conv_kernel, stream, start_pos != 0);
      }
      Gemm(l.ssm_out, impl.gated, impl.op_out, n, H, H, impl.x16, stream,
           impl.q8_act, impl.q8_act_capacity, impl.preq, impl.preq_bytes);
    }
    if (c.sandwich_norm) {
      llama::kernels::RmsNormAdd(
          impl.op_out, static_cast<const float*>(l.post_attention_norm.device),
          impl.hidden, n, H, c.rms_eps, stream);
    } else {
      llama::kernels::ResidualAdd(impl.op_out, impl.hidden,
                                static_cast<std::size_t>(n) * H, stream);
    }

    // --- FFN block (sandwich norm) ---
    llama::kernels::RmsNorm(impl.hidden,
                            static_cast<const float*>(l.ffn_norm.device),
                            impl.normed, n, H, c.rms_eps, stream);
    // Decode (n==1, both Q8_0): fused gated prequant kernel evaluates
    // silu(gate)*up in one launch (same dot order as gate/up GEMVs +
    // SiluMul; the has_gate core was validated against the trio).
    bool fused_ffn = false;
    if (n == 1 && l.ffn_gate.type == core::GgmlType::kQ8_0 &&
        l.ffn_up.type == core::GgmlType::kQ8_0 &&
        impl.preq != nullptr &&
        impl.preq_bytes >=
            core::compute::gemm::NarrowQ80PrequantBytes(1, H)) {
      fused_ffn = core::compute::gemm::LaunchNarrowQ80GatedPrequant(
          l.ffn_up.device, l.ffn_gate.device, impl.normed, impl.ffn_act, H,
          I, impl.preq, impl.preq_bytes, stream);
    }
    if (!fused_ffn) {
      // Prefill FFN: one quantize of the normed input feeds both GEMMs
      // (shared activation reads), then SiluMul - identical math to two
      // Gemm calls, which re-quantized the same input twice.
      bool batched_ffn = false;
      if (n > 8 && l.ffn_gate.type == core::GgmlType::kQ8_0 &&
          l.ffn_up.type == core::GgmlType::kQ8_0 &&
          impl.q8_act != nullptr &&
          hip::QuantizedActivationBytes(n, H) <= impl.q8_act_capacity) {
        hip::LaunchQuantizeActivationQ8_1FromFp32(impl.normed, impl.q8_act, n,
                                                  H, stream);
        hip::LaunchBatchedDualQuantGEMMPreQuantized(
            core::GgmlType::kQ8_0, l.ffn_gate.device, l.ffn_up.device,
            impl.q8_act, impl.ffn_gate, impl.ffn_up, n, I, H, stream);
        llama::kernels::SiluMul(impl.ffn_gate, impl.ffn_up, impl.ffn_act,
                                static_cast<std::size_t>(n) * I, stream);
        batched_ffn = true;
      }
      if (!batched_ffn) {
        Gemm(l.ffn_gate, impl.normed, impl.ffn_gate, n, I, H, impl.x16, stream,
             impl.q8_act, impl.q8_act_capacity, impl.preq, impl.preq_bytes);
        Gemm(l.ffn_up, impl.normed, impl.ffn_up, n, I, H, impl.x16, stream,
             impl.q8_act, impl.q8_act_capacity, impl.preq, impl.preq_bytes);
        llama::kernels::SiluMul(impl.ffn_gate, impl.ffn_up, impl.ffn_act,
                                static_cast<std::size_t>(n) * I, stream);
      }
    }
    Gemm(l.ffn_down, impl.ffn_act, impl.ffn_out, n, H, I, impl.x16, stream,
         impl.q8_act, impl.q8_act_capacity, impl.preq, impl.preq_bytes);
    if (c.sandwich_norm) {
      llama::kernels::RmsNormAdd(
          impl.ffn_out, static_cast<const float*>(l.post_ffn_norm.device),
          impl.hidden, n, H, c.rms_eps, stream);
    } else {
      llama::kernels::ResidualAdd(impl.ffn_out, impl.hidden,
                                static_cast<std::size_t>(n) * H, stream);
    }
  }

  // Head: final norm + tied embedding logits (last row only).
  llama::kernels::RmsNorm(impl.hidden + static_cast<std::size_t>(n - 1) * H,
                          static_cast<const float*>(w.output_norm.device),
                          impl.normed, 1, H, c.rms_eps, stream);
  Gemm(w.output, impl.normed, impl.logits, 1, c.vocab_size, H, impl.x16, stream,
       impl.q8_act, impl.q8_act_capacity, impl.preq, impl.preq_bytes);
  return Check(hipGetLastError(), error_msg, "lfm3 forward");
}

bool Session::Sync(std::span<const std::int32_t> prompt,
                   std::string* error_msg) {
  if (prompt.empty()) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 Sync: empty prompt";
    return false;
  }
  if (prompt.size() > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 Sync: prompt exceeds context";
    return false;
  }
  auto& impl = *impl_;
  // Common prefix with committed history.
  std::size_t common = 0;
  while (common < impl.history.size() && common < prompt.size() &&
         impl.history[common] == prompt[common]) {
    ++common;
  }
  const bool identical =
      common == prompt.size() && common == impl.history.size();
  if (identical)
    return true;

  std::uint32_t start_pos = 0;
  std::span<const std::int32_t> span = prompt;
  const bool extension = common == impl.history.size() && !impl.history.empty();
  if (extension) {
    // Pure extension: forward only the tail (conv state carries over).
    start_pos = static_cast<std::uint32_t>(common);
    span = prompt.subspan(common);
  } else {
    // Divergence (or fresh): reset rolling conv states, full prefill.
    const auto& cfg = model_->weights_->config;
    for (auto* st : impl.conv_state) {
      if (st != nullptr) {
        const std::size_t elems =
            static_cast<std::size_t>(cfg.conv_kernel - 1) * cfg.hidden_size;
        if (!Check(hipMemset(st, 0, elems * sizeof(float)), error_msg,
                   "conv state reset"))
          return false;
      }
    }
    impl.history.clear();
    impl.length = 0;
  }

  // Upload token ids for the span.
  std::vector<std::int32_t> dev_ids(span.begin(), span.end());
  std::int32_t* d_ids = nullptr;
  if (!Check(hipMalloc(reinterpret_cast<void**>(&d_ids),
                       span.size() * sizeof(std::int32_t)),
             error_msg, "ids alloc"))
    return false;
  (void)hipMemcpy(d_ids, dev_ids.data(), span.size() * sizeof(std::int32_t),
                  hipMemcpyHostToDevice);

  // Chunked prefill keeps activation memory bounded. An extension span
  // must step token-by-token: the conv prefill kernel only sees its own
  // span, so history in the rolling state is honored solely by the decode
  // kernel. A fresh span can prefill in chunks (the save kernel runs per
  // chunk in order, seeding the next chunk's state — but the prefill
  // kernel itself does not read state, so chunk boundaries > kernel-1
  // tokens into the span are also wrong for conv layers... therefore
  // fresh spans with conv layers prefill as ONE span; chunking applies
  // only to the activation-size bound, and one span is bounded by
  // max_context which the buffers already cover.
  bool ok = true;
  // An extension runs as ONE span too: the conv prefill kernel reads the
  // rolling state for positions before the span (was: one token at a time,
  // decode speed, for every chunk after the first).
  ok = ForwardSpan(d_ids, static_cast<std::uint32_t>(span.size()), start_pos,
                   error_msg);
  (void)hipFree(d_ids);
  if (!ok)
    return false;

  impl.history.assign(prompt.begin(), prompt.end());
  impl.length = static_cast<std::uint32_t>(prompt.size());
  return true;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  auto& impl = *impl_;
  if (impl.length >= model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 Evaluate: context full";
    return false;
  }
  if (impl.token_slot == nullptr) {
    if (!Check(hipMalloc(reinterpret_cast<void**>(&impl.token_slot),
                         sizeof(token)),
               error_msg, "ids alloc"))
      return false;
  }
  // The token slot is read by the Embed kernel inside ForwardSpan;
  // the whole span must finish before the slot is overwritten by the
  // next Evaluate. The synchronous hipMemcpy only orders the copy
  // itself, not the prior span's kernels queued ahead of it, so wait
  // for the legacy stream to drain first.
  (void)hipStreamSynchronize(nullptr);
  (void)hipMemcpy(impl.token_slot, &token, sizeof(token),
                  hipMemcpyHostToDevice);
  const bool ok = ForwardSpan(impl.token_slot, 1, impl.length, error_msg);
  (void)hipStreamSynchronize(nullptr);
  if (!ok)
    return false;
  impl.history.push_back(token);
  impl.length += 1;
  return true;
}

bool Session::Forward(std::span<const std::int32_t> tokens,
                      std::uint32_t start_pos, std::string* error_msg) {
  if (tokens.empty())
    return true;
  auto& impl = *impl_;
  if (start_pos + tokens.size() > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 Forward: exceeds context";
    return false;
  }
  std::int32_t* d_ids = nullptr;
  if (!Check(hipMalloc(reinterpret_cast<void**>(&d_ids),
                       tokens.size() * sizeof(std::int32_t)),
             error_msg, "ids alloc"))
    return false;
  (void)hipMemcpy(d_ids, tokens.data(), tokens.size() * sizeof(std::int32_t),
                  hipMemcpyHostToDevice);
  const bool ok = ForwardSpan(d_ids, static_cast<std::uint32_t>(tokens.size()),
                              start_pos, error_msg);
  (void)hipFree(d_ids);
  if (!ok)
    return false;
  // Forward is a span evaluation starting at start_pos; model the committed
  // suffix for the next Sync classification.
  if (start_pos + tokens.size() > impl.history.size()) {
    impl.history.resize(start_pos);
    impl.history.insert(impl.history.end(), tokens.begin(), tokens.end());
  } else {
    std::copy(tokens.begin(), tokens.end(),
              impl.history.begin() + static_cast<std::ptrdiff_t>(start_pos));
  }
  impl.length = start_pos + static_cast<std::uint32_t>(tokens.size());
  return true;
}

std::span<const float> Session::Logits() const noexcept {
  auto& impl = *impl_;
  return {impl.logits, model_->weights_->config.vocab_size};
}

std::uint32_t Session::Length() const noexcept {
  return impl_->length;
}

std::int32_t Session::SampleGreedy() {
  auto& impl = *impl_;
  core::compute::gemm::Argmax(impl.logits, impl.argmax_scratch, impl.argmax_out,
                              1, model_->weights_->config.vocab_size, nullptr);
  std::int32_t tok = -1;
  (void)hipMemcpy(&tok, impl.argmax_out, sizeof(tok), hipMemcpyDeviceToHost);
  return tok;
}

// ---------------------------------------------------------------------------
// Snapshot (host copy: history + KV planes + conv states)
// ---------------------------------------------------------------------------
namespace {
struct SnapHeader {
  std::uint32_t length;
  std::uint32_t layers;
  std::uint32_t context;
  std::uint32_t hidden;
  std::uint32_t kvdim;
  std::uint32_t conv_keep;
  std::uint32_t kv_tag;
  std::uint32_t rb_k;
  std::uint32_t rb_v;
};

std::uint32_t Lfm3SnapKvTag(const ModelOptions& opts) {
  if (opts.kv_cache_quant != "q8") return 0u;
  const bool k4 = opts.kv_key_4bit.value_or(false);
  const bool v4 = opts.kv_value_4bit.value_or(false);
  if (k4 && v4) return 4u;
  if (k4) return 3u;
  if (v4) return 2u;
  return 1u;
}

std::uint32_t Lfm3RowBytesSide(const Config& c, bool blocked,
                               bool is_4bit) {
  const std::uint32_t kvdim = c.num_kv_heads * c.head_dim;
  return blocked ? static_cast<std::uint32_t>(
                       core::compute::blocked_kv::KvBlockedRowBytes(
                           kvdim, is_4bit ? 18U : 34U))
                 : static_cast<std::uint32_t>(kvdim * sizeof(std::uint16_t));
}
}  // namespace

std::size_t Session::SnapshotPayloadBytes() const {
  const auto& c = model_->weights_->config;
  const std::size_t rb_k =
      Lfm3RowBytesSide(c, impl_->use_blocked, impl_->kv_key_4bit);
  const std::size_t rb_v =
      Lfm3RowBytesSide(c, impl_->use_blocked, impl_->kv_value_4bit);
  std::size_t bytes =
      sizeof(SnapHeader) + impl_->history.size() * sizeof(std::int32_t);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.LayerHasKv(il)) {
      bytes += static_cast<std::size_t>(impl_->length) * (rb_k + rb_v);
    }
    if (!c.LayerIsAttention(il) && c.conv_kernel > 1) {
      bytes += static_cast<std::size_t>(c.conv_kernel - 1) * c.hidden_size *
               sizeof(float);
    }
  }
  return bytes;
}

bool Session::WriteSnapshot(std::span<std::uint8_t> dst,
                            std::string* error_msg) const {
  const auto& c = model_->weights_->config;
  if (dst.size() != SnapshotPayloadBytes()) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 snapshot size mismatch";
    return false;
  }
  const std::uint32_t rb_k =
      Lfm3RowBytesSide(c, impl_->use_blocked, impl_->kv_key_4bit);
  const std::uint32_t rb_v =
      Lfm3RowBytesSide(c, impl_->use_blocked, impl_->kv_value_4bit);
  std::uint8_t* p = dst.data();
  SnapHeader h{impl_->length,
               c.num_layers,
               model_->options_.max_context,
               c.hidden_size,
               c.num_kv_heads * c.head_dim,
               c.conv_kernel > 0 ? c.conv_kernel - 1 : 0,
               Lfm3SnapKvTag(model_->options_),
               rb_k,
               rb_v};
  std::memcpy(p, &h, sizeof(h));
  p += sizeof(h);
  std::memcpy(p, impl_->history.data(),
              impl_->history.size() * sizeof(std::int32_t));
  p += impl_->history.size() * sizeof(std::int32_t);
  hip::PinnedCopier copier;
  auto copy_out = [&](const void* src, std::size_t bytes) {
    if (!Check(copier.ToHost(p, src, bytes), error_msg, "snapshot copy"))
      return false;
    p += bytes;
    return true;
  };
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.LayerHasKv(il)) {
      const std::size_t bytes_k = static_cast<std::size_t>(impl_->length) * rb_k;
      const std::size_t bytes_v = static_cast<std::size_t>(impl_->length) * rb_v;
      const void* k = impl_->use_blocked
                          ? static_cast<const void*>(impl_->kv_bk[il])
                          : static_cast<const void*>(impl_->kv_k[il]);
      const void* v = impl_->use_blocked
                          ? static_cast<const void*>(impl_->kv_bv[il])
                          : static_cast<const void*>(impl_->kv_v[il]);
      if (!copy_out(k, bytes_k) || !copy_out(v, bytes_v))
        return false;
    }
    if (!c.LayerIsAttention(il) && c.conv_kernel > 1) {
      const std::size_t bytes = static_cast<std::size_t>(c.conv_kernel - 1) *
                                c.hidden_size * sizeof(float);
      if (!copy_out(impl_->conv_state[il], bytes))
        return false;
    }
  }
  return true;
}

bool Session::RestoreFromPayload(std::span<const std::uint8_t> payload,
                                 std::string* error_msg) {
  const auto& c = model_->weights_->config;
  if (payload.size() < sizeof(SnapHeader)) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 snapshot size mismatch";
    return false;
  }
  const std::uint32_t rb_k =
      Lfm3RowBytesSide(c, impl_->use_blocked, impl_->kv_key_4bit);
  const std::uint32_t rb_v =
      Lfm3RowBytesSide(c, impl_->use_blocked, impl_->kv_value_4bit);
  const std::uint32_t tag = Lfm3SnapKvTag(model_->options_);
  const std::uint8_t* p = payload.data();
  SnapHeader h{};
  std::memcpy(&h, p, sizeof(h));
  p += sizeof(h);
  if (h.layers != c.num_layers || h.hidden != c.hidden_size ||
      h.kvdim != c.num_kv_heads * c.head_dim || h.length > impl_->cap_tokens ||
      h.conv_keep != (c.conv_kernel > 0 ? c.conv_kernel - 1 : 0) ||
      h.kv_tag != tag || h.rb_k != rb_k || h.rb_v != rb_v) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 snapshot header mismatch";
    return false;
  }
  // Expected size derives from the PAYLOAD header (history holds exactly
  // h.length tokens, KV rows h.length), never from destination session
  // state: SnapshotPayloadBytes() reads impl_->length/history, which after
  // an unrelated longer run makes every restore fail the size check.
  std::size_t expected = sizeof(SnapHeader) +
                         static_cast<std::size_t>(h.length) * sizeof(std::int32_t);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.LayerHasKv(il)) {
      expected += static_cast<std::size_t>(h.length) * (rb_k + rb_v);
    }
    if (!c.LayerIsAttention(il) && c.conv_kernel > 1) {
      expected += static_cast<std::size_t>(c.conv_kernel - 1) * c.hidden_size *
                  sizeof(float);
    }
  }
  if (payload.size() != expected) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 snapshot size mismatch";
    return false;
  }
  impl_->history.assign(reinterpret_cast<const std::int32_t*>(p),
                        reinterpret_cast<const std::int32_t*>(p) + h.length);
  p += h.length * sizeof(std::int32_t);
  impl_->length = h.length;
  hip::PinnedCopier copier;
  auto copy_in = [&](void* dst, std::size_t bytes) {
    if (!Check(copier.ToDevice(dst, p, bytes), error_msg, "snapshot restore"))
      return false;
    p += bytes;
    return true;
  };
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    if (c.LayerHasKv(il)) {
      const std::size_t bytes_k = static_cast<std::size_t>(impl_->length) * rb_k;
      const std::size_t bytes_v = static_cast<std::size_t>(impl_->length) * rb_v;
      void* k = impl_->use_blocked ? static_cast<void*>(impl_->kv_bk[il])
                                   : static_cast<void*>(impl_->kv_k[il]);
      void* v = impl_->use_blocked ? static_cast<void*>(impl_->kv_bv[il])
                                   : static_cast<void*>(impl_->kv_v[il]);
      if (!copy_in(k, bytes_k) || !copy_in(v, bytes_v))
        return false;
    }
    if (!c.LayerIsAttention(il) && c.conv_kernel > 1) {
      const std::size_t bytes = static_cast<std::size_t>(c.conv_kernel - 1) *
                                c.hidden_size * sizeof(float);
      if (!copy_in(impl_->conv_state[il], bytes))
        return false;
    }
  }
  (void)hipStreamSynchronize(nullptr);
  return true;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg) const {
  const std::size_t total = SnapshotPayloadBytes();
  if (impl_->length == 0 || total == 0) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 session has no computed state to snapshot";
    return nullptr;
  }
  auto snapshot = std::unique_ptr<SessionSnapshot>(new SessionSnapshot());
  snapshot->payload_.resize(total);
  if (!WriteSnapshot(snapshot->payload_, error_msg))
    return nullptr;
  snapshot->length_ = impl_->length;
  return snapshot;
}

bool Session::RestoreSnapshot(const SessionSnapshot& snapshot,
                              std::string* error_msg) {
  return RestoreFromPayload(snapshot.payload_, error_msg);
}

}  // namespace mbufo::models::lfm3
