// glimmer dense-decoder runtime: GGUF load, chunked prefill, single-token
// decode, greedy sampling. GEMM rides the shared core (GemvBatched decode,
// DenseF16Gemm prefill); attention is a local dense/SWA F16 kernel (F16 KV
// planes, or the shared blocked-Q8 grid with --kv-quant q8). The attention
// phase of every forward runs through the shared unified mixed-batch
// launcher first (single block for Forward, one block per session for
// DecodeBatch) and falls back to the legacy cores on refusal, so F16
// semantics never change. Sync is incremental on append-only growth.
#include "src/models/glimmer/engine.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "src/core/compute/attention/attention_dispatcher.hpp"
#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/compute/attention/blocked_splitk.hpp"
#include "src/core/compute/attention/flash_sink.hpp"
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
#include "src/core/compute/attention/mixed_batch_attn.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/compute/gemm/predequant.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/core/speculative/draft_backend.hpp"
#include "src/core/speculative/draft_plan.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/kernels/kernels.hpp"

namespace mbufo::models::glimmer {
namespace {

// Prefill chunk (tokens per Forward). Each chunk re-dequantizes every weight matrix to F16, so bigger chunks amortize
// that cost (6.3K prompt: 512 -> 2048 = 27.6 -> 19.0 s; 4096 gains only 5% more). GLIMMER_PREFILL_CHUNK overrides (16..8192).
inline std::uint32_t MaxChunkTokens() {
  static const std::uint32_t v = [] {
    const char* e = std::getenv("GLIMMER_PREFILL_CHUNK");
    const long n = e != nullptr ? std::atol(e) : 2048;
    return (n >= 16 && n <= 8192) ? static_cast<std::uint32_t>(n) : 2048u;
  }();
  return v;
}
#define kMaxChunk MaxChunkTokens()
/// Prompt rows that share one dequantization of every layer. Longer prompts
/// repeat it per segment (under 1% of the segment's time), which bounds the
/// residual-stream buffer.
constexpr std::size_t kSegmentRows = 16384;
/// Below this the projections read packed weights directly, so there is no
/// dequantization to share.
constexpr std::size_t kMinSegmentRows = 256;
/// First of `left` near-equal parts of `rows`, rounded up to the GEMM's
/// 128-token tile and capped at `cap`.
std::size_t TiledPart(std::size_t rows, std::size_t left, std::size_t cap) {
  const std::size_t part = (rows + left - 1) / left;
  return std::min({rows, cap, (part + 127) / 128 * 128});
}
/// Batched-verify row cap: [anchor + drafts] rows scored in one forward.
constexpr std::uint32_t kMaxVerify = 32;

/// Unified-batch opt-out valve (default on): MBUFO_GLIMMER_UNIFIED_BATCH=0
/// keeps the legacy per-session attention cores everywhere (Forward and
/// DecodeBatch). Read per call so tests can switch modes mid-process.
[[nodiscard]] bool UnifiedBatchEnabled() {
  const char* e = std::getenv("MBUFO_GLIMMER_UNIFIED_BATCH");
  return e == nullptr || e[0] != '0';
}

bool Check(hipError_t err, std::string* error_msg, const char* what) {
  if (err == hipSuccess)
    return true;
  if (error_msg != nullptr && error_msg->empty())
    *error_msg = std::string("glimmer HIP failure in ") + what;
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
  return true;
}

bool UploadWeights(ModelWeights& w, std::vector<void*>& owned,
                   std::string* error_msg,
                   const std::shared_ptr<const std::atomic<bool>>& cancel = {}) {
  const auto cancelled = [&cancel]() {
    return cancel != nullptr && cancel->load(std::memory_order_relaxed);
  };
  if (cancelled()) {
    if (error_msg != nullptr) *error_msg = "load cancelled";
    return false;
  }
  if (!MirrorTensor(w.token_embd, owned, error_msg))
    return false;
  if (!MirrorTensor(w.output_norm, owned, error_msg))
    return false;
  if (!MirrorTensor(w.output, owned, error_msg))
    return false;
  std::size_t layer_idx = 0;
  for (auto& l : w.layers) {
    if (cancelled()) {
      if (error_msg != nullptr) *error_msg = "load cancelled";
      return false;
    }
    if (layer_idx % 8 == 0 || w.layers.size() <= 8) {
      std::fprintf(stderr,
                   "[glimmer] uploading weights: layer %zu/%zu\n", layer_idx,
                   w.layers.size());
      std::fflush(stderr);
    }
    ++layer_idx;
    if (!MirrorTensor(l.attn_norm, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wq, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wk, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wv, owned, error_msg))
      return false;
    if (!MirrorTensor(l.attn_q_norm, owned, error_msg))
      return false;
    if (!MirrorTensor(l.attn_k_norm, owned, error_msg))
      return false;
    if (!MirrorTensor(l.gate, owned, error_msg))
      return false;
    if (!MirrorTensor(l.wo, owned, error_msg))
      return false;
    if (!MirrorTensor(l.attn_post_norm, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_norm, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_gate, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_up, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_down, owned, error_msg))
      return false;
    if (!MirrorTensor(l.ffn_post_norm, owned, error_msg))
      return false;
  }
  return true;
}

// One projection: narrow decode rides the shared prequant Q8_0 narrow GEMV
// (preq-q81, same core as the Qwen/gemma4 decode path); large-batch
// prefill quantizes activations once and rides the shared W8A8 core (WMMA
// int8, same kernels as the Qwen prefill path). Batches below 96 stay on the
// Dense F16 path so short prompts are bit-identical to the f16 reference;
// shapes the narrow/W8A8 launchers reject fall through to the legacy
// GemvBatched route (narrow misses keep yesterday's numerics bit-for-bit).
using PreDequant = core::compute::gemm::PreDequant;

// Which F32 activation x16 currently holds the F16 copy of. A projection that follows another one on the SAME activation
// (K/V after Q, FFN up after gate) passes reuse_x16 and skips the F32->F16 conversion when the tracked source, token
// count and width still match; every conversion updates the tracking, so a route that did not convert (W8A8, decode)
// can never leave a stale copy behind.
struct X16State {
  const float* src{nullptr};
  std::size_t n{0};
  std::size_t k{0};
};

// True when the projection reads only the F16 copy of its input at this batch size (K/Q/F16 weights beyond the decode
// GEMV range): the producing elementwise kernel may then write F16 straight into x16 and skip the F32 tensor. Q8_0
// (W8A8 quantizes the F32 input itself) and the decode range (F32 GEMV) keep the F32 path.
[[nodiscard]] bool ReadsOnlyF16Input(core::GgmlType type, std::uint32_t n_tokens) {
  return n_tokens > core::compute::gemm::kQuantGemvGroupedMaxTokens && type != core::GgmlType::kQ8_0;
}

// Multi-row decode (2..kQ8MultiMax tokens) of Q4_K weights: the activations are quantized to Q8_1 once and one or several
// weights that share them run in one int8-dot launch (QuantGemvQ8Group, after llama.cpp's mul_mat_vec_q). Beyond the
// row limit the WMMA kernel is faster (the int8 kernel turns ALU bound), below it the weights stream at ~200 GB/s.
// MBUFO_GLIMMER_Q8_MULTI=<max rows> (0 disables, default 4).
[[nodiscard]] std::uint32_t Q8MultiMaxRows() {
  static const std::uint32_t v = [] {
    const char* e = std::getenv("MBUFO_GLIMMER_Q8_MULTI");
    if (e == nullptr) return 4u;
    const long n = std::atol(e);
    return n < 0 ? 0u : (n > 8 ? 8u : static_cast<std::uint32_t>(n));
  }();
  return v;
}

bool TryQ8Group(const TensorRef* const* ws, float* const* ys, int nw, const float* x, std::uint32_t n_tokens,
                std::uint32_t k, void* preq_scratch, std::size_t preq_bytes, hipStream_t stream) {
  namespace gemm = core::compute::gemm;
  if (n_tokens < 2 || n_tokens > Q8MultiMaxRows() || nw < 1 || nw > 4 || preq_scratch == nullptr || k % 256 != 0 ||
      preq_bytes < gemm::PreqQ81Bytes(n_tokens, k))
    return false;
  const void* dev[4];
  std::size_t rows[4];
  for (int i = 0; i < nw; ++i) {
    if (ws[i]->type != core::GgmlType::kQ4_K || ws[i]->cols != k) return false;
    dev[i] = ws[i]->device != nullptr ? ws[i]->device : ws[i]->data;
    rows[i] = ws[i]->rows;
  }
  if (gemm::PrequantizeQ8_1(x, preq_scratch, n_tokens, k, stream) != 0) return false;
  return gemm::QuantGemvQ8Group(dev, ys, rows, nw, preq_scratch, gemm::PreqQ81RowPad(k) / 32, n_tokens, k, stream);
}

void GlimmerGemm(const TensorRef& w, const float* x, __half* x16,
                 void* q8tiled, void* preq_scratch, std::size_t preq_bytes,
                 __half* wdq, std::size_t wdq_bytes, const PreDequant* predq, float* y,
                 std::uint32_t n_tokens,
                 std::uint32_t m, std::uint32_t k, hipStream_t stream,
                 X16State* x16s = nullptr, bool reuse_x16 = false) {
  namespace gemm = core::compute::gemm;
  namespace quant = core::quant;
  if (x16s != nullptr && !reuse_x16) *x16s = X16State{};  // a fresh activation: nothing tracked until a route converts it
  const auto to_f16 = [&](const float* src, std::size_t n_rows) {
    if (x16s != nullptr) {
      if (reuse_x16 && x16s->src == src && x16s->n == n_rows && x16s->k == k) return;
      *x16s = X16State{src, n_rows, k};
    }
    kernels::F32ToF16(src, x16, n_rows * k, stream);
  };
  const void* dev = w.device != nullptr ? w.device : w.data;
  const int type = static_cast<int>(w.type);
  {
    const TensorRef* wp = &w;
    float* yp = y;
    if (TryQ8Group(&wp, &yp, 1, x, n_tokens, k, preq_scratch, preq_bytes, stream)) return;
  }
  if (n_tokens <= core::compute::gemm::kQuantGemvGroupedMaxTokens) {
    // Decode / short verify batches: the core picks the kernel per format (narrow Q8_0 prequant, K-quant block GEMV, wave32
    // GEMV). Formats without a decode kernel (Q6_K) report kUnsupportedType and use the dense path below.
    const quant::Status st = gemm::GemvDecode(dev, type, x, y, n_tokens, m, k,
                                              preq_scratch, preq_bytes, stream);
    if (st == quant::Status::kOk)
      return;
    if (st != quant::Status::kUnsupportedType) {
      std::fprintf(stderr, "[glimmer] GemvDecode failed for weight type %d (%ux%u, status %d)\n", type, m, k,
                   static_cast<int>(st));
      std::abort();
    }
  }
  if (n_tokens >= 96 && q8tiled != nullptr &&
      w.type == core::GgmlType::kQ8_0) {
    // Host-side 16-split (dispatcher contract): mirror W8A8TailSplit so
    // only rows the scalar tail kernel would otherwise burn (~40x slower
    // per row, k <= 10240 only) divert to the Dense F16 path. Every other
    // batch rides one W8A8 launch whose edge clamping is exact, so common
    // shapes keep yesterday's numerics bit-for-bit.
    std::size_t main_n = n_tokens, tail_n = 0;
    const std::size_t tail128 = n_tokens % 128;
    if (n_tokens > 128 && tail128 != 0 && tail128 <= 16 &&
        k <= core::compute::gemm::kW8A8VarlenMaxK) {
      main_n = n_tokens - tail128;
      tail_n = tail128;
    }
    bool w8a8_ok = (main_n == 0);
    if (main_n != 0) {
      core::compute::gemm::QuantizeQ8Tiled(x, q8tiled, main_n, k, stream);
      w8a8_ok = core::compute::gemm::W8A8Gemm(dev, q8tiled, y, main_n, m, k,
                                              stream);
    }
    if (w8a8_ok && tail_n != 0) {
      const float* xt = x + static_cast<std::size_t>(main_n) * k;
      float* yt = y + static_cast<std::size_t>(main_n) * m;
      to_f16(xt, tail_n);
      core::compute::gemm::DenseF16Gemm(dev, x16, yt, tail_n, m, k, stream);
      return;
    }
    if (w8a8_ok) {
      return;
    }
  }
  if (predq != nullptr && predq->count != 0) {
    if (const __half* wt = predq->Find(dev)) {
      to_f16(x, n_tokens);
      if (gemm::TiledF16Gemm(wt, x16, y, n_tokens, m, k, stream)) return;
    }
  }
  to_f16(x, n_tokens);
  // Batched path for every format: Q8_0 dense GEMM, F16 unquantized GEMM, everything else dequantized into
  // the session's F16 scratch (QuantGemmPrefill decides; an unsupported format aborts, never miscomputes).
  const quant::Status st =
      gemm::QuantGemmPrefill(dev, type, x16, y, n_tokens, m, k, wdq, wdq_bytes, stream);
  if (st != quant::Status::kOk) {
    std::fprintf(stderr, "[glimmer] QuantGemmPrefill failed for weight type %d (%ux%u, batch %u, status %d)\n",
                 type, m, k, n_tokens, static_cast<int>(st));
    std::abort();
  }
}

struct SessionBuffers {
  std::vector<void*> allocations;
  // KV caches, indexed by layer. F16 planes for the f16 path; shared
  // blocked-Q8 grids (with per-layer row bytes) for the q8 path.
  std::vector<__half*> kv_k;
  std::vector<__half*> kv_v;
  std::vector<std::uint8_t*> kv_bk;
  std::vector<std::uint8_t*> kv_bv;
  std::vector<std::uint32_t> kv_row_bytes_k;
  std::vector<std::uint32_t> kv_row_bytes_v;
  // F16 staging planes ([max_context][kv_heads * d]) the blocked-Q8 prefill dequantizes the visible range into
  // before the WMMA flash kernel (one pair per session, reused by every layer).
  __half* stage_k{nullptr};
  __half* stage_v{nullptr};

  template <typename T>
  T* Alloc(std::size_t count, std::string* error) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess || p == nullptr) {
      if (error != nullptr && error->empty())
        *error = "glimmer session allocation failed";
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

// Overwrites the embedding rows of absolute positions [pos0, pos0 + n) that an
// input-row span covers (image features); `dst` is the [n][hidden] staging.
void ApplyInputRows(const std::vector<Session::InputRows>& spans, float* dst,
                    std::size_t pos0, std::size_t n, std::uint32_t hidden,
                    hipStream_t stream) {
  for (const auto& r : spans) {
    const std::size_t lo = std::max(r.first, pos0);
    const std::size_t hi = std::min(r.first + r.count, pos0 + n);
    if (lo >= hi) continue;
    (void)hipMemcpyAsync(dst + (lo - pos0) * hidden, r.rows + (lo - r.first) * hidden,
                         (hi - lo) * hidden * sizeof(float),
                         hipMemcpyDeviceToDevice, stream);
  }
}

// Token ledger mirroring KV rows [0, length): Sync forwards only the
// delta when the ledger is valid and matches the prompt prefix.
// Speculative verify rounds perform KV surgery past the anchor, so they
// run under a Surgery guard: BeginSurgery invalidates the ledger and
// Commit rebuilds it for exactly the forwarded tokens. An uncommitted
// guard at scope exit is a programming error (abort in debug builds;
// release logs and keeps the invalid state, which Sync treats as a
// full resync -- slow but correct). There is deliberately no clear():
// every invalidation is an explicit Reset/Invalidate paired with a
// length reset, or a Surgery.
struct SyncedLedger {
  std::vector<std::int32_t> tokens;
  bool valid{true};
  [[nodiscard]] bool empty() const noexcept { return tokens.empty(); }
  [[nodiscard]] std::size_t size() const noexcept { return tokens.size(); }
  [[nodiscard]] std::span<const std::int32_t> Tokens() const noexcept {
    return tokens;
  }
  [[nodiscard]] bool ValidFor(std::size_t length) const noexcept {
    return valid && tokens.size() == length;
  }
  void Reset() noexcept {
    tokens.clear();
    valid = true;
  }
  void Invalidate() noexcept {
    tokens.clear();
    valid = false;
  }
  void Rebuild(std::span<const std::int32_t> forwarded) {
    tokens.assign(forwarded.begin(), forwarded.end());
    valid = true;
  }
  void AppendToken(std::int32_t token) {
    if (valid) tokens.push_back(token);
  }
  void AppendTokens(std::span<const std::int32_t> forwarded) {
    if (valid) tokens.insert(tokens.end(), forwarded.begin(), forwarded.end());
  }
  void AppendIfSynced(std::size_t length_before,
                      std::span<const std::int32_t> forwarded) {
    if (ValidFor(length_before)) AppendTokens(forwarded);
  }
  void TruncateTo(std::size_t n) {
    if (valid && tokens.size() > n) tokens.resize(n);
  }
  class Surgery {
   public:
    explicit Surgery(SyncedLedger& ledger) : ledger_(&ledger) {
      ledger_->valid = false;
    }
    Surgery(const Surgery&) = delete;
    Surgery& operator=(const Surgery&) = delete;
    Surgery(Surgery&& other) noexcept
        : ledger_(other.ledger_), committed_(other.committed_) {
      other.ledger_ = nullptr;
    }
    ~Surgery() {
      if (!committed_ && ledger_ != nullptr) {
#ifndef NDEBUG
        std::fprintf(stderr,
                     "[glimmer] FATAL synced ledger surgery exited "
                     "without Commit\n");
        std::abort();
#else
        std::fprintf(stderr,
                     "[glimmer] synced ledger surgery exited without "
                     "Commit (resync fallback)\n");
#endif
      }
    }
    void Commit(std::span<const std::int32_t> forwarded) {
      ledger_->Rebuild(forwarded);
      committed_ = true;
    }
    void Commit(std::span<const std::int32_t> prefix,
                std::span<const std::int32_t> appended) {
      ledger_->tokens.assign(prefix.begin(), prefix.end());
      ledger_->tokens.insert(ledger_->tokens.end(), appended.begin(),
                             appended.end());
      ledger_->valid = true;
      committed_ = true;
    }

   private:
    SyncedLedger* ledger_;
    bool committed_{false};
  };
  [[nodiscard]] Surgery BeginSurgery() { return Surgery(*this); }
};

struct Session::Impl {
  SessionBuffers buffers;
  std::vector<Session::InputRows> input_rows;  ///< image feature spans
  std::string rows_key;                        ///< identity of input_rows
  float* hidden{nullptr};
  PreDequant predq;                 ///< current layer's tiled F16 weights (layer-major prefill)
  __half* predq_arena{nullptr};     ///< one layer's worth of tiled F16 weights
  float* hidden_all{nullptr};       ///< residual stream of one prefill segment
                                    ///< ([kSegmentRows][hidden])
  float* normed{nullptr};
  float* qbuf{nullptr};
  float* kbuf{nullptr};
  float* vbuf{nullptr};
  float* attn_out{nullptr};
  float* gate_out{nullptr};
  float* up_out{nullptr};
  float* gate_attn{nullptr};  ///< attention output gate activations [n, qdim]
  bool gate_ready{false};     ///< the joint decode pass already computed gate_attn together with Q/K/V
  float* ffn_out{nullptr};
  float* logits{nullptr};
  float* verify_logits{nullptr};  ///< [kMaxVerify, vocab] batched verify rows
  std::int32_t* verify_out{nullptr};  ///< [kMaxVerify] device verify argmax
  __half* x16{nullptr};
  X16State x16_state;
  void* q8tiled{nullptr};
  void* preq_scratch{nullptr};  ///< session arena for preq-q81 narrow decode
  __half* wdq{nullptr};         ///< F16 scratch for dequantized K-quant weights
  std::size_t wdq_bytes{0};
  float* flash_partials{nullptr};  ///< F16 split-K decode scratch
  std::size_t flash_partials_bytes{0};
  std::size_t preq_bytes{0};
  std::int32_t* d_tokens{nullptr};
  std::uint32_t* d_pos{nullptr};  ///< device position scalar (blocked path)
  std::uint32_t* d_pos_win{nullptr};  ///< rebased position (SWA shift)
  float* splitk_partials{nullptr};  ///< blocked Split-K partials (q8 path)
  core::compute::gemm::ArgmaxCandidate* argmax_scratch{nullptr};
  std::int32_t* argmax_out{nullptr};
  std::uint32_t capacity{0};
  std::uint32_t length{0};
  std::vector<float> host_logits;
  /// Logits after the prefix lengths marked by the last Sync (cache checkpoints
  /// inside a pass).
  std::vector<std::pair<std::uint32_t, std::vector<float>>> marks;
  [[nodiscard]] const std::vector<float>* LogitsAt(
      std::uint32_t at) const noexcept {
    if (at == length)
      return &host_logits;
    for (const auto& mark : marks)
      if (mark.first == at)
        return &mark.second;
    return nullptr;
  }
  std::optional<std::uint32_t> round_logprobs;
  std::vector<sampling::TokenLogprobs> last_round_logprobs;
  /// Previously synced prompt tokens: append-only growth forwards only the
  /// delta (O(n) prefix + delta instead of O(n^2) replays).
  SyncedLedger synced_;
  /// Zero-based tapped layer outputs for draft feature capture (empty =
  /// taps disabled). Staging holds the last forwarded row per tap.
  std::vector<std::uint32_t> tap_layers_;
  float* tap_staging_{nullptr};

  [[nodiscard]] bool Ensure(const ModelWeights& w, std::uint32_t capacity,
                            bool use_blocked, std::string* error) {
    this->capacity = capacity;
    const std::uint32_t hidden_dim = w.config.hidden_size;
    const std::uint32_t qdim = w.config.num_heads * w.config.head_dim;
    const std::uint32_t kvdim = w.config.num_kv_heads * w.config.head_dim;
    const std::uint32_t ff = w.config.intermediate_size;
    // x16 stages F16 activations for every prefill GEMM, including the FFN
    // down-projection whose row width (intermediate) exceeds hidden. Size it
    // for the widest row: with hidden only, prompts past
    // chunk*hidden/intermediate tokens write past the buffer and corrupt the
    // session heap (GPU page fault on long prompts).
    const std::uint32_t wide_dim = std::max({hidden_dim, ff, qdim});
    const std::size_t chunk = kMaxChunk;
    hidden = buffers.Alloc<float>(chunk * hidden_dim, error);
    normed = buffers.Alloc<float>(chunk * hidden_dim, error);
    qbuf = buffers.Alloc<float>(chunk * qdim, error);
    kbuf = buffers.Alloc<float>(chunk * kvdim, error);
    vbuf = buffers.Alloc<float>(chunk * kvdim, error);
    attn_out = buffers.Alloc<float>(chunk * qdim, error);
    gate_out = buffers.Alloc<float>(chunk * ff, error);
    up_out = buffers.Alloc<float>(chunk * ff, error);
    gate_attn = buffers.Alloc<float>(chunk * qdim, error);
    ffn_out = buffers.Alloc<float>(chunk * hidden_dim, error);
    logits = buffers.Alloc<float>(w.config.vocab_size, error);
    verify_logits = buffers.Alloc<float>(
        static_cast<std::size_t>(kMaxVerify) * w.config.vocab_size, error);
    x16 = buffers.Alloc<__half>(chunk * wide_dim, error);
    q8tiled = buffers.Alloc<std::uint8_t>(
        core::compute::gemm::Q8TiledBytes(chunk, ff), error);
    // §4.2 prequant arena (no statics): 8-token ceiling over the widest
    // decode projection input row (ffn_down K == intermediate_size);
    // LaunchNarrowQ80Prequant only uses it, never grows it.
    preq_bytes = core::compute::gemm::NarrowQ80PrequantScratchBytes(wide_dim);
    preq_scratch = buffers.Alloc<std::uint8_t>(preq_bytes, error);
    // Prefill scratch for packed weights that have no WMMA kernel (anything
    // but Q8_0/F16): sized for the largest such projection.
    {
      std::size_t wdq_elems = 0;
      for (const auto& l : w.layers) {
        for (const TensorRef* t : {&l.wq, &l.wk, &l.wv, &l.gate, &l.wo,
                                   &l.ffn_gate, &l.ffn_up, &l.ffn_down}) {
          if (!t->empty() && t->type != core::GgmlType::kQ8_0 &&
              t->type != core::GgmlType::kF16) {
            wdq_elems = std::max<std::size_t>(
                wdq_elems, static_cast<std::size_t>(t->rows) * t->cols);
          }
        }
      }
      if (wdq_elems != 0) {
        wdq = buffers.Alloc<__half>(wdq_elems, error);
        wdq_bytes = wdq_elems * sizeof(__half);
      }
    }
    // Layer-major prefill: one layer's K-quant weights dequantized once (tiled F16) for the whole prompt, plus the
    // prompt's residual stream. Both are optional; without them prefill stays chunk-major.
    {
      const auto eligible = [](const TensorRef* t) {
        return !t->empty() && t->type != core::GgmlType::kQ8_0 && t->type != core::GgmlType::kF16 &&
               t->rows % core::compute::gemm::kTiledRows == 0 && t->cols % 32 == 0;
      };
      std::size_t arena_elems = 0;
      for (const auto& l : w.layers) {
        std::size_t sum = 0;
        for (const TensorRef* t : {&l.wq, &l.wk, &l.wv, &l.gate, &l.wo, &l.ffn_gate, &l.ffn_up, &l.ffn_down})
          if (eligible(t)) sum += static_cast<std::size_t>(t->rows) * t->cols;
        arena_elems = std::max(arena_elems, sum);
      }
      const std::size_t segment = std::min<std::size_t>(capacity, kSegmentRows);
      if (arena_elems != 0 &&
          arena_elems * sizeof(__half) <= (std::size_t{6} << 30)) {
        predq_arena = buffers.Alloc<__half>(arena_elems, error);
        hidden_all = buffers.Alloc<float>(segment * hidden_dim, error);
        if (predq_arena == nullptr || hidden_all == nullptr) predq_arena = nullptr, hidden_all = nullptr;
      }
    }
    flash_partials_bytes =
        core::compute::flash_sink::FlashSinkDecodeScratchBytes(
            core::compute::flash_sink::kFlashSinkMaxTokens,
            w.config.num_heads);
    flash_partials =
        buffers.Alloc<float>(flash_partials_bytes / sizeof(float), error);
    d_tokens = buffers.Alloc<std::int32_t>(chunk, error);
    d_pos = buffers.Alloc<std::uint32_t>(1, error);
    d_pos_win = buffers.Alloc<std::uint32_t>(1, error);
    if (use_blocked) {
      splitk_partials = buffers.Alloc<float>(
          core::compute::blocked_splitk::
              AttentionBlockedSplitKScratchBytes() /
              sizeof(float),
          error);
    }
    argmax_scratch = buffers.Alloc<core::compute::gemm::ArgmaxCandidate>(
        core::compute::gemm::kArgmaxParts * kMaxVerify, error);
    argmax_out = buffers.Alloc<std::int32_t>(1, error);
    verify_out = buffers.Alloc<std::int32_t>(kMaxVerify, error);
    host_logits.assign(w.config.vocab_size, 0.0f);
    const bool ok = hidden != nullptr && normed != nullptr &&
           qbuf != nullptr && kbuf != nullptr && vbuf != nullptr &&
           attn_out != nullptr && gate_out != nullptr && up_out != nullptr &&
           gate_attn != nullptr && ffn_out != nullptr && logits != nullptr &&
           verify_logits != nullptr && x16 != nullptr && q8tiled != nullptr &&
           preq_scratch != nullptr && d_tokens != nullptr &&
           d_pos != nullptr && d_pos_win != nullptr &&
           argmax_scratch != nullptr && argmax_out != nullptr &&
           verify_out != nullptr;
    return ok && (!use_blocked || splitk_partials != nullptr);
  }
};

void Model::ReleaseAllDeviceMemory() const {
  for (void* p : device_allocations_) {
    if (p != nullptr) (void)hipFree(p);
  }
  device_allocations_.clear();
  if (mixed_scratch_ != nullptr) {
    (void)hipFree(mixed_scratch_);
    mixed_scratch_ = nullptr;
    mixed_scratch_bytes_ = 0;
  }
}

Model::~Model() { ReleaseAllDeviceMemory(); }

bool Model::EnsureMixedScratch(std::size_t need, std::string* error_msg) {
  if (mixed_scratch_ != nullptr && mixed_scratch_bytes_ >= need)
    return true;
  if (mixed_scratch_ != nullptr) {
    (void)hipFree(mixed_scratch_);
    mixed_scratch_ = nullptr;
    mixed_scratch_bytes_ = 0;
  }
  void* p = nullptr;
  if (hipMalloc(&p, need) != hipSuccess || p == nullptr) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = "glimmer mixed-batch scratch allocation failed";
    return false;
  }
  mixed_scratch_ = p;
  mixed_scratch_bytes_ = need;
  return true;
}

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
      *error_msg = "Failed to bind glimmer weights: " + load_error;
    return nullptr;
  }
  if (options.kv_cache_quant != "f16" && options.kv_cache_quant != "q8") {
    if (error_msg != nullptr)
      *error_msg = "glimmer kv_cache_quant must be f16 or q8";
    return nullptr;
  }
  if (weights->config.head_dim != 128) {
    if (error_msg != nullptr)
      *error_msg = "glimmer runtime supports head_dim 128 only";
    return nullptr;
  }
  auto model_owner = std::shared_ptr<Model>(new Model());
  model_owner->options_ = options;
  model_owner->reader_ = std::move(reader);
  model_owner->weights_ =
      std::make_unique<ModelWeights>(std::move(*weights));
  if (!UploadWeights(*model_owner->weights_, model_owner->device_allocations_,
                     &load_error, options.load_cancel)) {
    if (error_msg != nullptr)
      *error_msg = "Failed to mirror glimmer weights to device: " + load_error;
    return nullptr;
  }
  auto tokenizer =
      tokenization::QwenTokenizer::CreateFromGguf(*model_owner->reader_,
                                                  &load_error);
  if (tokenizer == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "Failed to create glimmer tokenizer: " + load_error;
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

std::string Model::ModelName() const { return "glimmer"; }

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
    add(l.attn_q_norm);
    add(l.attn_k_norm);
    add(l.gate);
    add(l.wo);
    add(l.attn_post_norm);
    add(l.ffn_norm);
    add(l.ffn_gate);
    add(l.ffn_up);
    add(l.ffn_down);
    add(l.ffn_post_norm);
  }
  return total;
}

Session::Session(std::shared_ptr<Model> model)
    : model_(std::move(model)), impl_(std::make_unique<Impl>()) {}

Session::~Session() = default;

std::unique_ptr<Session> Model::CreateSession(std::string* error_msg) {
  const bool use_blocked = options_.kv_cache_quant == "q8";
  auto session = std::unique_ptr<Session>(new Session(shared_from_this()));
  std::string error;
  if (!session->impl_->Ensure(*weights_, options_.max_context, use_blocked,
                              &error)) {
    if (error_msg != nullptr)
      *error_msg = error;
    return nullptr;
  }
  const auto& w = *weights_;
  auto& impl = *session->impl_;
  impl.buffers.kv_k.assign(w.config.num_layers, nullptr);
  impl.buffers.kv_v.assign(w.config.num_layers, nullptr);
  impl.buffers.kv_bk.assign(w.config.num_layers, nullptr);
  impl.buffers.kv_bv.assign(w.config.num_layers, nullptr);
  impl.buffers.kv_row_bytes_k.assign(w.config.num_layers, 0);
  impl.buffers.kv_row_bytes_v.assign(w.config.num_layers, 0);
  const std::uint32_t kvdim =
      w.config.num_kv_heads * w.config.head_dim;
  const std::uint32_t row_bytes_k =
      (w.config.head_dim / 32) * (options_.kv_key_4bit.value_or(false) ? 18U : 34U) *
      w.config.num_kv_heads;
  const std::uint32_t row_bytes_v =
      (w.config.head_dim / 32) * (options_.kv_value_4bit.value_or(false) ? 18U : 34U) *
      w.config.num_kv_heads;
  for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
    if (use_blocked) {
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
      impl.buffers.kv_row_bytes_k[il] = row_bytes_k;
      impl.buffers.kv_row_bytes_v[il] = row_bytes_v;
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
  }  if (use_blocked) {
    const std::size_t stage_elems = static_cast<std::size_t>(options_.max_context) * kvdim;
    if (stage_elems * sizeof(__half) * 2 <= (std::size_t{1} << 30)) {
      impl.buffers.stage_k = impl.buffers.Alloc<__half>(stage_elems, &error);
      impl.buffers.stage_v = impl.buffers.Alloc<__half>(stage_elems, &error);
      if (impl.buffers.stage_k == nullptr || impl.buffers.stage_v == nullptr) {
        impl.buffers.stage_k = impl.buffers.stage_v = nullptr;  // staging is optional: scalar prefill still works
      }
    }
  }
  return session;
}

void Session::ForwardLayerPre(Session& s, std::uint32_t il, std::uint32_t n,
                              std::uint32_t start_pos, hipStream_t stream) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t qdim = c.num_heads * d;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  const auto& l = w.layers[il];
  auto& impl = *s.impl_;
  const bool swa = c.LayerIsSwa(il);
  const bool use_blocked = s.model_->options_.kv_cache_quant == "q8";

  float* hidden_buf = impl.hidden;
  // Pre-attention norm. Wide batches only read the F16 copy, which stays in x16
  // through the output gate's projection.
  const bool f16_in =
      ReadsOnlyF16Input(l.wq.type, n) && ReadsOnlyF16Input(l.wk.type, n) &&
      ReadsOnlyF16Input(l.wv.type, n) && ReadsOnlyF16Input(l.gate.type, n) &&
      kernels::ResidualNorm(nullptr, nullptr, hidden_buf,
                            static_cast<const float*>(l.attn_norm.device),
                            impl.x16, n, hidden, 0.0F, c.rms_eps, stream);
  if (f16_in) {
    impl.x16_state = X16State{impl.normed, n, hidden};
  } else {
    kernels::RmsNorm(hidden_buf, static_cast<const float*>(l.attn_norm.device),
                     impl.normed, n, hidden, c.rms_eps, stream);
  }
  GlimmerGemm(l.wq, impl.normed, impl.x16, impl.q8tiled, impl.preq_scratch,
              impl.preq_bytes, impl.wdq, impl.wdq_bytes, &impl.predq, impl.qbuf,
              n, qdim, hidden, stream, &impl.x16_state, /*reuse_x16=*/f16_in);
  GlimmerGemm(l.wk, impl.normed, impl.x16, impl.q8tiled, impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes, &impl.predq, impl.kbuf, n, kvdim,
              hidden, stream, &impl.x16_state, /*reuse_x16=*/true);
  GlimmerGemm(l.wv, impl.normed, impl.x16, impl.q8tiled, impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes, &impl.predq, impl.vbuf, n, kvdim,
              hidden, stream, &impl.x16_state, /*reuse_x16=*/true);
  // QK-norm (per-head RMS over d; absorbs the qk_scale_factor), then RoPE on
  // SWA layers only (dense layers skip it, per the reference).
  const float theta = swa ? c.rope_theta_swa : 0.0F;
  kernels::HeadNormRope(impl.qbuf,
                        static_cast<const float*>(l.attn_q_norm.device), n,
                        c.num_heads, start_pos, c.rms_eps, theta, stream);
  kernels::HeadNormRope(impl.kbuf,
                        static_cast<const float*>(l.attn_k_norm.device), n,
                        c.num_kv_heads, start_pos, c.rms_eps, theta, stream);
  if (use_blocked) {
    namespace blocked = core::compute::blocked_kv;
    const bool k4 = s.model_->options_.kv_key_4bit.value_or(false);
    const bool v4 = s.model_->options_.kv_value_4bit.value_or(false);
    (void)blocked::QuantizeKvRows(
        impl.kbuf, kvdim, d, impl.buffers.kv_bk[il], kvdim, c.num_kv_heads,
        d, n, blocked::KvCodec::kQ8, k4 ? 7.0F : 127.0F, k4 ? 18U : 34U,
        impl.d_pos, stream);
    (void)blocked::QuantizeKvRows(
        impl.vbuf, kvdim, d, impl.buffers.kv_bv[il], kvdim, c.num_kv_heads,
        d, n, blocked::KvCodec::kQ8, v4 ? 7.0F : 127.0F, v4 ? 18U : 34U,
        impl.d_pos, stream);
    return;
  }
  // F16 KV store (v1 dense planes).
  kernels::StoreKvF16(impl.kbuf, impl.buffers.kv_k[il], n, kvdim,
                      start_pos, stream);
  kernels::StoreKvF16(impl.vbuf, impl.buffers.kv_v[il], n, kvdim,
                      start_pos, stream);
}

void Session::SwaShiftedKV(Session& s, std::uint32_t il, std::uint32_t window,
                           std::uint32_t start_pos, hipStream_t stream,
                           const std::uint8_t*& k2, const std::uint8_t*& v2,
                           const std::uint32_t*& sp, std::uint32_t& rebased) {
  (void)stream;
  k2 = s.impl_->buffers.kv_bk[il];
  v2 = s.impl_->buffers.kv_bv[il];
  sp = s.impl_->d_pos;
  rebased = start_pos;
  if (window != 0 && start_pos + 1 > window) {
    const std::uint32_t lo = (start_pos + 1 - window) & ~3u;
    if (lo != 0 && lo <= start_pos) {
      rebased = start_pos - lo;
      if (hipMemcpy(s.impl_->d_pos_win, &rebased, sizeof(rebased),
                    hipMemcpyHostToDevice) == hipSuccess) {
        k2 += static_cast<std::size_t>(lo) *
              s.impl_->buffers.kv_row_bytes_k[il];
        v2 += static_cast<std::size_t>(lo) *
              s.impl_->buffers.kv_row_bytes_v[il];
        sp = s.impl_->d_pos_win;
      }
    }
  }
}

// F16 planes: the lane-per-key split-K kernel for one row, the WMMA flash
// kernel for more. False when neither takes the shape.
bool Session::AttentionF16Fast(Session& s, std::uint32_t il, const float* q,
                               float* out, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream) {
  const auto& c = s.model_->weights_->config;
  auto& impl = *s.impl_;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t window = c.LayerIsSwa(il) ? c.sliding_window : 0;
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(d));
  if (n == 1)
    return std::getenv("GLIMMER_NO_FLASH_DECODE") == nullptr &&
           core::compute::flash_sink::FlashSinkDecodeKernelSingleton().Decode(
               {q, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
                /*sinks=*/nullptr, out, n, start_pos, start_pos + n,
                c.num_heads, c.num_kv_heads, d, window, score_scale, stream,
                impl.flash_partials, impl.flash_partials_bytes});
  return std::getenv("GLIMMER_NO_WMMA_PREFILL") == nullptr &&
         core::compute::flash_wmma_gqa::IsFlashWmmaSupported(
             c.num_heads, c.num_kv_heads, d) &&
         core::compute::flash_wmma_gqa::FlashWmmaPrefill(
             q, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
             /*sinks=*/nullptr, out, n, start_pos, c.num_heads, c.num_kv_heads,
             d, window, score_scale, stream);
}

void Session::ForwardLayerAttn(Session& s, std::uint32_t il, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream,
                               bool try_unified) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t d = c.head_dim;
  auto& impl = *s.impl_;
  const bool swa = c.LayerIsSwa(il);
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(d));
  const std::uint32_t window = swa ? c.sliding_window : 0;
  const bool use_blocked = s.model_->options_.kv_cache_quant == "q8";

  if (use_blocked) {
    const bool k4 = s.model_->options_.kv_key_4bit.value_or(false);
    const bool v4 = s.model_->options_.kv_value_4bit.value_or(false);
    const std::uint32_t k_bb = k4 ? 18U : 34U;
    const std::uint32_t v_bb = v4 ? 18U : 34U;
    // WMMA flash prefill: dequantize the visible range into the F16 staging planes and run the shared kernel
    // (the blocked scalar read below is ~5 TFLOPS; the WMMA kernel is the tensor-core path).
    if (n >= 16 && impl.buffers.stage_k != nullptr && std::getenv("GLIMMER_NO_WMMA_PREFILL") == nullptr &&
        core::compute::flash_wmma_gqa::IsFlashWmmaSupported(c.num_heads, c.num_kv_heads, d)) {
      const std::uint32_t kvd = c.num_kv_heads * d;
      const std::uint32_t kv_len = start_pos + n;
      // The kernel loads whole 64-key tiles, so fill the first one completely:
      // a masked stale NaN still turns the row into NaN (0 * NaN).
      std::uint32_t lo = 0;
      if (window != 0 && start_pos + 1 > window) lo = (start_pos + 1 - window) & ~63u;
      if (core::compute::blocked_kv::DequantizeKvRows(
              impl.buffers.kv_bk[il] + static_cast<std::size_t>(lo) * impl.buffers.kv_row_bytes_k[il],
              impl.buffers.stage_k + static_cast<std::size_t>(lo) * kvd,
              impl.buffers.kv_bv[il] + static_cast<std::size_t>(lo) * impl.buffers.kv_row_bytes_v[il],
              impl.buffers.stage_v + static_cast<std::size_t>(lo) * kvd, (kv_len - lo) * c.num_kv_heads, d, k_bb, v_bb,
              core::compute::blocked_kv::KvCodec::kQ8, stream) &&
          core::compute::flash_wmma_gqa::FlashWmmaPrefill(impl.qbuf, impl.buffers.stage_k, impl.buffers.stage_v, /*sinks=*/nullptr, impl.attn_out, n, start_pos, c.num_heads,
              c.num_kv_heads, d, window, score_scale, stream)) {
        return;
      }
    }
    // Blocked path (codec branch; MQB cannot consume blocked KV): the
    // unified mixed-batch launcher runs first, with the legacy dispatcher
    // cores below as backup.
    const std::uint8_t* k2 = impl.buffers.kv_bk[il];
    const std::uint8_t* v2 = impl.buffers.kv_bv[il];
    const std::uint32_t* sp = impl.d_pos;
    std::uint32_t base = start_pos;
    if (window != 0) {
      SwaShiftedKV(s, il, window, start_pos, stream, k2, v2, sp, base);
    }
    namespace attn_disp = core::compute::attention_dispatcher;
    attn_disp::AttentionDispatchInput din;
    din.q_len = n;
    din.kv_len = base + n;
    din.head_dim = d;
    din.heads = c.num_heads;
    din.kv_heads = c.num_kv_heads;
    din.k_codec = k4 ? attn_disp::DispatchCodec::kQ4 : attn_disp::DispatchCodec::kQ8;
    din.v_codec = v4 ? attn_disp::DispatchCodec::kQ4 : attn_disp::DispatchCodec::kQ8;
    din.window = 0;
    din.is_verify = false;
    bool attn_unified_ran = false;
    if (try_unified) {
      namespace mb = core::compute::mixed_batch;
      mb::MixedBlk blk{};
      blk.q = impl.qbuf;
      blk.k = k2;
      blk.v = v2;
      blk.gate = nullptr;  // the output gate stays a post-hoc SigmoidMul
      blk.out = impl.attn_out;
      blk.kv_len = base + n;
      blk.q_pos_base = base;
      blk.n_rows = n;
      blk.k_codec = k4 ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
      blk.v_codec = v4 ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
      blk.head_dim = d;
      blk.heads = c.num_heads;
      blk.kv_heads = c.num_kv_heads;
      blk.score_scale = score_scale;
      blk.q_stride = 0;
      blk.k_stride = 0;
      blk.v_stride = 0;
      blk.k_head_stride = 0;
      blk.v_head_stride = 0;
      blk.gate_stride = 0;
      blk.out_stride = 0;
      blk.window = 0;  // SWA already pre-shifted above; dense-causal from here
      blk.key_block_bytes = k_bb;
      blk.value_block_bytes = v_bb;
      std::string scratch_error;
      if (s.model_->EnsureMixedScratch(mb::MixedBatchScratchBytes(1),
                                       &scratch_error)) {
        attn_unified_ran = mb::LaunchMixedBatchAttention(
            &blk, 1, s.model_->mixed_scratch_, s.model_->mixed_scratch_bytes_,
            stream);
      }
    }
    if (!attn_unified_ran) {
      const auto route = attn_disp::RouteAttention(
          din, attn_disp::AttentionDispatchPolicy::WithEnvDefaults());
      bool ran = false;
      if (route == attn_disp::AttentionRoute::kBlockedSplitK &&
          impl.splitk_partials != nullptr) {
        ran = core::compute::blocked_splitk::AttentionBlockedSplitK<
            core::compute::blocked_splitk::KvCodecQ8, 128>(
            impl.qbuf, k2, v2, impl.attn_out, n, sp, base + n, c.num_heads,
            c.num_kv_heads, d, stream, score_scale, k_bb, v_bb,
            impl.splitk_partials,
            core::compute::blocked_splitk::
                AttentionBlockedSplitKScratchBytes());
      }
      if (!ran) {
        core::compute::blocked_kv::AttentionKv(
            impl.qbuf, k2, v2, /*mask=*/nullptr, /*mask_words=*/0,
            impl.attn_out, /*partials=*/nullptr, /*splits=*/1, n, sp,
            c.num_heads, c.num_kv_heads, d, /*ratio=*/1, k_bb, v_bb,
            core::compute::blocked_kv::KvCodec::kQ8, stream, score_scale);
      }
    }
    return;
  }
  // F16 path (codec branch): the MQB fast path runs first (verbatim legacy
  // core); only on refusal does the unified mixed-batch launcher run as
  // backup, with dense causal as the last resort.
  // Prefill attention consults the shared dispatcher and stays on the F16
  // legacy route; the multi-query blocking kernel below is that route's
  // accelerator (same online-softmax math, F16 semantics unchanged).
  // `false` = unsupported shape (tiny/decode/non-d128) -> legacy runs.
  if (AttentionF16Fast(s, il, impl.qbuf, impl.attn_out, n, start_pos, stream))
    return;
  bool attn_mqb_ran = false;
  {
    namespace attn_disp = core::compute::attention_dispatcher;
    attn_disp::AttentionDispatchInput din;
    din.q_len = n;
    din.kv_len = start_pos + n;
    din.head_dim = d;
    din.heads = c.num_heads;
    din.kv_heads = c.num_kv_heads;
    din.k_codec = attn_disp::DispatchCodec::kF16;
    din.v_codec = attn_disp::DispatchCodec::kF16;
    din.window = window;
    din.is_verify = false;
    const auto attn_policy =
        attn_disp::AttentionDispatchPolicy::WithEnvDefaults();
    if (attn_policy.dispatch_enabled &&
        attn_disp::RouteAttention(din, attn_policy) ==
            attn_disp::AttentionRoute::kLegacy) {
      attn_mqb_ran = kernels::AttentionF16MQB(
          impl.qbuf, impl.buffers.kv_k[il], impl.buffers.kv_v[il],
          impl.attn_out, n, start_pos, c.num_heads, c.num_kv_heads, d,
          stream, score_scale, window);
    }
  }
  bool attn_unified_ran = false;
  if (!attn_mqb_ran && try_unified) {
    namespace mb = core::compute::mixed_batch;
    mb::MixedBlk blk{};
    blk.q = impl.qbuf;
    blk.k = impl.buffers.kv_k[il];
    blk.v = impl.buffers.kv_v[il];
    blk.gate = nullptr;  // the output gate stays a post-hoc SigmoidMul
    blk.out = impl.attn_out;
    blk.kv_len = start_pos + n;
    blk.q_pos_base = start_pos;
    blk.n_rows = n;
    blk.k_codec = mb::MixedKvCodec::kF16;
    blk.v_codec = mb::MixedKvCodec::kF16;
    blk.head_dim = d;
    blk.heads = c.num_heads;
    blk.kv_heads = c.num_kv_heads;
    blk.score_scale = score_scale;
    blk.q_stride = 0;
    blk.k_stride = 0;
    blk.v_stride = 0;
    blk.k_head_stride = 0;
    blk.v_head_stride = 0;
    blk.gate_stride = 0;
    blk.out_stride = 0;
    blk.window = window;
    blk.key_block_bytes = 34;
    blk.value_block_bytes = 34;
    std::string scratch_error;
    if (s.model_->EnsureMixedScratch(mb::MixedBatchF16ScratchBytes(1),
                                     &scratch_error)) {
      attn_unified_ran = mb::LaunchMixedBatchAttention(
          &blk, 1, s.model_->mixed_scratch_, s.model_->mixed_scratch_bytes_,
          stream);
    }
  }
  if (!attn_mqb_ran && !attn_unified_ran) {
    kernels::AttentionF16(impl.qbuf, impl.buffers.kv_k[il],
                          impl.buffers.kv_v[il], impl.attn_out, n, start_pos,
                          c.num_heads, c.num_kv_heads, d, stream,
                          score_scale, window);
  }
}

void Session::ForwardLayerPost(Session& s, std::uint32_t il, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream,
                               TapSink* tap) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t qdim = c.num_heads * d;
  const auto& l = w.layers[il];
  auto& impl = *s.impl_;

  float* hidden_buf = impl.hidden;
  // Attention output gate: attn_out *= sigmoid(gate_proj(pre-attn hidden)).
  if (impl.gate_ready) {
    impl.gate_ready = false;  // computed with Q/K/V by the joint decode pass
  } else {
    GlimmerGemm(l.gate, impl.normed, impl.x16, impl.q8tiled, impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes, &impl.predq, impl.gate_attn, n, qdim,
                hidden, stream, &impl.x16_state, /*reuse_x16=*/true);  // normed is untouched since the Q projection
  }
  if (ReadsOnlyF16Input(l.wo.type, n) && qdim % 4 == 0) {
    kernels::SigmoidMulToF16(impl.gate_attn, impl.attn_out, impl.x16, static_cast<std::size_t>(n) * qdim, stream);
    impl.x16_state = X16State{impl.attn_out, n, qdim};
  } else {
    kernels::SigmoidMul(impl.gate_attn, impl.attn_out, impl.attn_out,
                        static_cast<std::size_t>(n) * qdim, stream);
  }
  // o_proj, post-attention norm (eps 1e-8), residual add.
  GlimmerGemm(l.wo, impl.attn_out, impl.x16, impl.q8tiled, impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes, &impl.predq, impl.ffn_out, n, hidden,
              qdim, stream, &impl.x16_state, /*reuse_x16=*/ReadsOnlyF16Input(l.wo.type, n) && qdim % 4 == 0);
  const bool ffn_f16 =
      ReadsOnlyF16Input(l.ffn_gate.type, n) &&
      ReadsOnlyF16Input(l.ffn_up.type, n) &&
      kernels::ResidualNorm(
          impl.ffn_out, static_cast<const float*>(l.attn_post_norm.device),
          hidden_buf, static_cast<const float*>(l.ffn_norm.device), impl.x16, n,
          hidden, c.post_norm_eps, c.rms_eps, stream);
  if (ffn_f16) {
    impl.x16_state = X16State{impl.normed, n, hidden};
  } else {
    kernels::RmsNormAdd(impl.ffn_out,
                        static_cast<const float*>(l.attn_post_norm.device),
                        hidden_buf, n, hidden, c.post_norm_eps, stream);
    kernels::RmsNorm(hidden_buf, static_cast<const float*>(l.ffn_norm.device),
                     impl.normed, n, hidden, c.rms_eps, stream);
  }

  // FFN block (SwiGLU). With both weights predequantized the activation is
  // formed inside the GEMM, straight into the down projection's F16 input
  // (staged in up_out: x16 is the GEMM's own input).
  __half* down_x16 = impl.x16;
  const bool down_reads_f16 =
      ReadsOnlyF16Input(l.ffn_down.type, n) && c.intermediate_size % 4 == 0;
  const auto dev = [](const TensorRef& t) {
    return t.device != nullptr ? t.device : t.data;
  };
  const bool fused_ffn =
      ffn_f16 && down_reads_f16 && impl.predq.count != 0 &&
      core::compute::gemm::TiledF16SwiGlu(
          impl.predq.Find(dev(l.ffn_gate)), impl.predq.Find(dev(l.ffn_up)),
          impl.x16, reinterpret_cast<__half*>(impl.up_out), n,
          c.intermediate_size, hidden, stream);
  if (fused_ffn) {
    down_x16 = reinterpret_cast<__half*>(impl.up_out);
    impl.x16_state = X16State{impl.gate_out, n, c.intermediate_size};
  } else {
    const TensorRef* ws[2] = {&l.ffn_gate, &l.ffn_up};
    float* ys[2] = {impl.gate_out, impl.up_out};
    if (!TryQ8Group(ws, ys, 2, impl.normed, n, hidden, impl.preq_scratch, impl.preq_bytes, stream)) {
      GlimmerGemm(l.ffn_gate, impl.normed, impl.x16, impl.q8tiled,
                  impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes,
                  &impl.predq, impl.gate_out, n, c.intermediate_size, hidden,
                  stream, &impl.x16_state, /*reuse_x16=*/ffn_f16);
      GlimmerGemm(l.ffn_up, impl.normed, impl.x16, impl.q8tiled, impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes, &impl.predq, impl.up_out, n,
                  c.intermediate_size, hidden, stream, &impl.x16_state, /*reuse_x16=*/true);
    }
    if (down_reads_f16) {
      kernels::SiluMulToF16(impl.gate_out, impl.up_out, impl.x16,
                            static_cast<std::size_t>(n) * c.intermediate_size,
                            stream);
      impl.x16_state = X16State{impl.gate_out, n, c.intermediate_size};
    } else {
      kernels::SiluMul(impl.gate_out, impl.up_out, impl.gate_out,
                       static_cast<std::size_t>(n) * c.intermediate_size,
                       stream);
    }
  }
  GlimmerGemm(l.ffn_down, impl.gate_out, down_x16, impl.q8tiled,
              impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes,
              &impl.predq, impl.ffn_out, n, hidden, c.intermediate_size, stream,
              &impl.x16_state, /*reuse_x16=*/down_reads_f16);
  if (getenv("GLIMMER_DUMP_QKV") != nullptr && n <= 32 && il < 2) {
    (void)hipStreamSynchronize(stream);
    auto dump3 = [&](const float* dev, std::size_t cnt, const char* name) {
      std::vector<float> h(cnt);
      (void)hipMemcpy(h.data(), dev, cnt * sizeof(float),
                      hipMemcpyDeviceToHost);
      std::string path = std::string("/tmp/GLIMMER_qkv_L") +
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
  // Post-FFN norm (eps 1e-8) + residual add.
  if (!ReadsOnlyF16Input(l.ffn_down.type, n) ||
      !kernels::ResidualNorm(impl.ffn_out,
                             static_cast<const float*>(l.ffn_post_norm.device),
                             hidden_buf, nullptr, nullptr, n, hidden,
                             c.post_norm_eps, 0.0F, stream))
    kernels::RmsNormAdd(impl.ffn_out,
                        static_cast<const float*>(l.ffn_post_norm.device),
                        hidden_buf, n, hidden, c.post_norm_eps, stream);
  // Draft feature taps: refresh the staged last row for tapped layers and
  // fire the one-shot sink (prompt priming / verify capture). Both see the
  // finished residual stream of this layer.
  if (!impl.tap_layers_.empty() || tap != nullptr) {
    const float* last_row =
        hidden_buf + static_cast<std::size_t>(n - 1) * hidden;
    for (std::size_t t = 0; t < impl.tap_layers_.size(); ++t) {
      if (impl.tap_layers_[t] == il && impl.tap_staging_ != nullptr) {
        (void)hipMemcpyAsync(
            impl.tap_staging_ + static_cast<std::size_t>(t) * hidden,
            last_row, hidden * sizeof(float), hipMemcpyDeviceToDevice,
            stream);
      }
    }
    if (tap != nullptr) {
      for (const std::uint32_t tapped : tap->layers) {
        if (tapped == il && tap->fn) {
          tap->fn(il, hidden_buf, n, start_pos);
        }
      }
    }
  }
  if (getenv("GLIMMER_DUMP_QKV") != nullptr && n <= 32) {
    (void)hipStreamSynchronize(stream);
    std::vector<float> h(static_cast<std::size_t>(n) * hidden);
    (void)hipMemcpy(h.data(), hidden_buf, h.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    std::string path = std::string("/tmp/GLIMMER_qkv_L") +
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
                            std::uint32_t start_pos, hipStream_t stream,
                            bool all_logits) {
  auto& w = *s.model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  auto& impl = *s.impl_;
  kernels::RmsNorm(impl.hidden,
                   static_cast<const float*>(w.output_norm.device),
                   impl.normed, n, hidden, c.rms_eps, stream);
  if (all_logits && n <= kMaxVerify) {
    // Batched verify: score every row with ONE multi-row head GEMM (n <= kMaxVerify): the output head is read once.
    float* rows_out = impl.verify_logits;
    GlimmerGemm(w.output, impl.normed, impl.x16, impl.q8tiled, impl.preq_scratch, impl.preq_bytes, impl.wdq,
                impl.wdq_bytes, &impl.predq, rows_out, n, c.vocab_size, hidden, stream);
    if (c.logit_scale != 1.0F) {
      kernels::ScaleInplace(rows_out, c.logit_scale, static_cast<std::size_t>(n) * c.vocab_size, stream);
    }
    kernels::SoftCap(rows_out, c.final_logit_softcapping, static_cast<std::size_t>(n) * c.vocab_size, stream);
  } else {
    const float* last_row =
        impl.normed + static_cast<std::size_t>(n - 1) * hidden;
    GlimmerGemm(w.output, last_row, impl.x16, impl.q8tiled, impl.preq_scratch, impl.preq_bytes, impl.wdq, impl.wdq_bytes, &impl.predq, impl.logits, 1,
                c.vocab_size, hidden, stream);
    // Output gain then tanh softcap (matches the reference order).
    if (c.logit_scale != 1.0F) {
      kernels::ScaleInplace(impl.logits, c.logit_scale,
                            static_cast<std::size_t>(1) * c.vocab_size,
                            stream);
    }
    kernels::SoftCap(impl.logits, c.final_logit_softcapping,
                     static_cast<std::size_t>(1) * c.vocab_size, stream);
  }
  if (getenv("GLIMMER_DUMP_QKV") != nullptr && n <= 32) {
    (void)hipStreamSynchronize(stream);
    auto dump = [&](const float* dev, std::size_t cnt, const char* name) {
      std::vector<float> h(cnt);
      (void)hipMemcpy(h.data(), dev, cnt * sizeof(float),
                      hipMemcpyDeviceToHost);
      std::string path = std::string("/tmp/GLIMMER_") + name + "_" +
                         std::to_string(start_pos) + ".bin";
      FILE* f = std::fopen(path.c_str(), "wb");
      if (f != nullptr) {
        (void)std::fwrite(h.data(), sizeof(float), cnt, f);
        (void)std::fclose(f);
      }
    };
    dump(impl.normed + static_cast<std::size_t>(n - 1) * hidden, hidden,
         "finalhidden");
    dump(impl.logits, c.vocab_size, "logits");
  }
  (void)hipMemcpyAsync(impl.host_logits.data(), impl.logits,
                       impl.host_logits.size() * sizeof(float),
                       hipMemcpyDeviceToHost, stream);
  impl.length = start_pos + n;
}

bool Session::Forward(std::span<const std::int32_t> tokens,
                      std::uint32_t start_pos, std::string* error_msg,
                      bool all_logits, TapSink* tap) {
  const auto& w = *model_->weights_;
  const std::uint32_t hidden = w.config.hidden_size;
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > kMaxChunk) {
    if (error_msg != nullptr)
      *error_msg = "glimmer Forward needs 1..512 tokens";
    return false;
  }
  if (start_pos + n > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "glimmer context exhausted";
    return false;
  }
  hipStream_t stream = 0;
  auto& impl = *impl_;
  if (model_->options_.kv_cache_quant == "q8") {
    // Blocked-path destination rows [pos, pos+n) for every layer below.
    (void)hipMemcpyAsync(impl.d_pos, &start_pos, sizeof(start_pos),
                         hipMemcpyHostToDevice, stream);
  }
  std::vector<std::int32_t> host_tokens(tokens.begin(), tokens.end());
  if (host_tokens.size() > kMaxChunk) {
    if (error_msg != nullptr)
      *error_msg = "glimmer chunk exceeds device token staging";
    return false;
  }
  (void)hipMemcpyAsync(impl.d_tokens, host_tokens.data(),
                       host_tokens.size() * sizeof(std::int32_t),
                       hipMemcpyHostToDevice, stream);
  if (getenv("GLIMMER_DEBUG_SUMS") != nullptr && n <= 32) {
    (void)hipMemset(impl.hidden, 0,
                    static_cast<std::size_t>(n) * hidden * sizeof(float));
    std::vector<std::int32_t> ids_back(n, -999);
    (void)hipMemcpy(ids_back.data(), impl.d_tokens, n * sizeof(std::int32_t),
                    hipMemcpyDeviceToHost);
    std::fprintf(stderr, "[glimmer] d_tokens_back:");
    for (std::uint32_t ti = 0; ti < n && ti < 20; ++ti)
      std::fprintf(stderr, " %d", ids_back[ti]);
    std::fprintf(stderr, "\n");
  }
  kernels::Embed(w.token_embd.device, w.token_embd.type,
                 impl.d_tokens, impl.hidden, n, hidden,
                 stream);
  if (!impl.input_rows.empty())
    ApplyInputRows(impl.input_rows, impl.hidden, start_pos, n, hidden, stream);
  // Embedding RMSNorm (no gamma), mirroring the reference embd_norm.
  kernels::RmsNormPlain(impl.hidden, impl.hidden, n, hidden,
                        w.config.rms_eps,
                        stream);
  if (getenv("GLIMMER_DEBUG_SUMS") != nullptr && n <= 32) {
    (void)hipStreamSynchronize(stream);
    std::fprintf(stderr, "[glimmer] embd type=%d bytes=%zu ids:",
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
      std::fprintf(stderr, "[glimmer] %s sum=%f maxabs=%f\n", tag, s, mx);
    };
    sum_of(impl.hidden, static_cast<std::size_t>(n) * hidden, "embed");
  }
  for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
    ForwardLayerPre(*this, il, n, start_pos, stream);
    ForwardLayerAttn(*this, il, n, start_pos, stream,
                     /*try_unified=*/UnifiedBatchEnabled());
    ForwardLayerPost(*this, il, n, start_pos, stream, tap);
    if (getenv("GLIMMER_DEBUG_SUMS") != nullptr && n <= 32 &&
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
        std::fprintf(stderr, "[glimmer] L%u %s sum=%f maxabs=%f\n", layer, tag,
                     s, mx);
      };
      const std::uint32_t qdim_l =
          w.config.num_heads * w.config.head_dim;
      sum_of(impl.qbuf, static_cast<std::size_t>(n) * qdim_l, "qbuf", il);
      sum_of(impl.attn_out, static_cast<std::size_t>(n) * qdim_l, "attn", il);
      sum_of(impl.hidden, static_cast<std::size_t>(n) * hidden, "post", il);
    }
  }
  ForwardFinish(*this, n, start_pos, stream, all_logits);
  return true;
}

bool Session::DecodeBatch(std::span<BatchItem> items,
                          std::string* error_msg) {
  return DecodeBatchImpl(items, /*exact=*/false, error_msg);
}

bool Session::StepBatchExact(std::span<BatchItem> items,
                             std::string* error_msg) {
  return DecodeBatchImpl(items, /*exact=*/true, error_msg);
}

bool Session::DecodeBatchJoint(std::span<BatchItem> items) {
  namespace mb = core::compute::mixed_batch;
  namespace blocked = core::compute::blocked_kv;
  const auto count = static_cast<std::uint32_t>(items.size());
  if (count < 2 || count > kMaxVerify || !UnifiedBatchEnabled())
    return false;
  Model* model =
      (items[0].session != nullptr) ? items[0].session->model_.get() : nullptr;
  if (model == nullptr)
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    Session* s = items[i].session;
    if (s == nullptr || s->model_.get() != model || items[i].tokens.size() != 1 ||
        !s->impl_->tap_layers_.empty() ||
        s->impl_->length + 1 > s->impl_->capacity)
      return false;
    for (std::size_t j = 0; j < i; ++j)
      if (items[j].session == s)
        return false;
  }
  std::string scratch_error;
  if (!model->EnsureMixedScratch(mb::MixedBatchScratchBytes(items.size()),
                                 &scratch_error))
    return false;
  const auto& w = *model->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t qdim = c.num_heads * d;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  const bool use_blocked = model->options_.kv_cache_quant == "q8";
  hipStream_t stream = 0;
  auto& i0 = *items[0].session->impl_;
  const auto gemm = [&](const auto& weight, const float* in, float* out,
                        std::uint32_t n_out, std::uint32_t n_in) {
    GlimmerGemm(weight, in, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes,
                i0.wdq, i0.wdq_bytes, &i0.predq, out, count, n_out, n_in,
                stream);
  };
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& impl = *items[i].session->impl_;
    const std::int32_t token = items[i].tokens[0];
    (void)hipMemcpyAsync(impl.d_tokens, &token, sizeof(token),
                         hipMemcpyHostToDevice, stream);
    if (use_blocked) {
      const std::uint32_t pos = impl.length;
      (void)hipMemcpyAsync(impl.d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice,
                           stream);
    }
    kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens,
                   i0.hidden + i * hidden, 1, hidden, stream);
  }
  kernels::RmsNormPlain(i0.hidden, i0.hidden, count, hidden, c.rms_eps, stream);
  mb::MixedBlk blks[mb::kMaxMixedBlks];
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(d));
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    const bool swa = c.LayerIsSwa(il);
    const std::uint32_t window = swa ? c.sliding_window : 0;
    kernels::RmsNorm(i0.hidden, static_cast<const float*>(l.attn_norm.device),
                     i0.normed, count, hidden, c.rms_eps, stream);
    {
      const TensorRef* ws[4] = {&l.wq, &l.wk, &l.wv, &l.gate};
      float* ys[4] = {i0.qbuf, i0.kbuf, i0.vbuf, i0.gate_attn};
      if (TryQ8Group(ws, ys, 4, i0.normed, count, hidden, i0.preq_scratch, i0.preq_bytes, stream)) {
        i0.gate_ready = true;
      } else {
        gemm(l.wq, i0.normed, i0.qbuf, qdim, hidden);
        gemm(l.wk, i0.normed, i0.kbuf, kvdim, hidden);
        gemm(l.wv, i0.normed, i0.vbuf, kvdim, hidden);
      }
    }
    kernels::RmsNorm(i0.qbuf, static_cast<const float*>(l.attn_q_norm.device),
                     i0.qbuf, count * c.num_heads, d, c.rms_eps, stream);
    kernels::RmsNorm(i0.kbuf, static_cast<const float*>(l.attn_k_norm.device),
                     i0.kbuf, count * c.num_kv_heads, d, c.rms_eps, stream);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& impl = *items[i].session->impl_;
      float* qrow = i0.qbuf + i * qdim;
      float* krow = i0.kbuf + i * kvdim;
      float* vrow = i0.vbuf + i * kvdim;
      if (swa) {
        kernels::Rope(qrow, 1, c.num_heads, d, impl.length, c.rope_theta_swa,
                      stream);
        kernels::Rope(krow, 1, c.num_kv_heads, d, impl.length,
                      c.rope_theta_swa, stream);
      }
      if (use_blocked) {
        const bool k4 = model->options_.kv_key_4bit.value_or(false);
        const bool v4 = model->options_.kv_value_4bit.value_or(false);
        (void)blocked::QuantizeKvRows(krow, kvdim, d, impl.buffers.kv_bk[il],
                                      kvdim, c.num_kv_heads, d, 1,
                                      blocked::KvCodec::kQ8,
                                      k4 ? 7.0F : 127.0F, k4 ? 18U : 34U,
                                      impl.d_pos, stream);
        (void)blocked::QuantizeKvRows(vrow, kvdim, d, impl.buffers.kv_bv[il],
                                      kvdim, c.num_kv_heads, d, 1,
                                      blocked::KvCodec::kQ8,
                                      v4 ? 7.0F : 127.0F, v4 ? 18U : 34U,
                                      impl.d_pos, stream);
      } else {
        kernels::StoreKvF16(krow, impl.buffers.kv_k[il], 1, kvdim, impl.length,
                            stream);
        kernels::StoreKvF16(vrow, impl.buffers.kv_v[il], 1, kvdim, impl.length,
                            stream);
      }
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      Session* s = items[i].session;
      auto& impl = *s->impl_;
      const bool k4 = model->options_.kv_key_4bit.value_or(false);
      const bool v4 = model->options_.kv_value_4bit.value_or(false);
      mb::MixedBlk& b = blks[i];
      b.q = i0.qbuf + i * qdim;
      b.gate = nullptr;
      b.out = i0.attn_out + i * qdim;
      b.head_dim = d;
      b.heads = c.num_heads;
      b.kv_heads = c.num_kv_heads;
      b.score_scale = score_scale;
      b.q_stride = 0;
      b.k_stride = 0;
      b.v_stride = 0;
      b.k_head_stride = 0;
      b.v_head_stride = 0;
      b.gate_stride = 0;
      b.out_stride = 0;
      b.key_block_bytes = k4 ? 18U : 34U;
      b.value_block_bytes = v4 ? 18U : 34U;
      if (!use_blocked) {
        b.k = impl.buffers.kv_k[il];
        b.v = impl.buffers.kv_v[il];
        b.k_codec = mb::MixedKvCodec::kF16;
        b.v_codec = mb::MixedKvCodec::kF16;
        b.window = window;
        b.kv_len = impl.length + 1;
        b.q_pos_base = impl.length;
        b.n_rows = 1;
      } else {
        const std::uint8_t* k2 = nullptr;
        const std::uint8_t* v2 = nullptr;
        const std::uint32_t* sp = nullptr;
        std::uint32_t rebased = 0;
        SwaShiftedKV(*s, il, window, impl.length, stream, k2, v2, sp, rebased);
        (void)sp;
        b.k = k2;
        b.v = v2;
        b.k_codec = k4 ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
        b.v_codec = v4 ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
        b.window = 0;
        b.kv_len = rebased + 1;
        b.q_pos_base = rebased;
        b.n_rows = 1;
      }
    }
    if (!mb::LaunchMixedBatchAttention(blks, items.size(), model->mixed_scratch_,
                                       model->mixed_scratch_bytes_, stream)) {
      // The unified launcher refused: each session's own attention core runs
      // on its row (the K/V are already stored).
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& impl = *items[i].session->impl_;
        (void)hipMemcpyAsync(impl.qbuf, i0.qbuf + i * qdim,
                             qdim * sizeof(float), hipMemcpyDeviceToDevice,
                             stream);
        ForwardLayerAttn(*items[i].session, il, 1, impl.length, stream,
                         /*try_unified=*/false);
        (void)hipMemcpyAsync(i0.attn_out + i * qdim, impl.attn_out,
                             qdim * sizeof(float), hipMemcpyDeviceToDevice,
                             stream);
      }
    }
    ForwardLayerPost(*items[0].session, il, count, i0.length, stream, nullptr);
  }
  kernels::RmsNorm(i0.hidden, static_cast<const float*>(w.output_norm.device),
                   i0.normed, count, hidden, c.rms_eps, stream);
  float* rows_out = i0.verify_logits;
  gemm(w.output, i0.normed, rows_out, c.vocab_size, hidden);
  const std::size_t total = static_cast<std::size_t>(count) * c.vocab_size;
  if (c.logit_scale != 1.0F)
    kernels::ScaleInplace(rows_out, c.logit_scale, total, stream);
  kernels::SoftCap(rows_out, c.final_logit_softcapping, total, stream);
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& impl = *items[i].session->impl_;
    (void)hipMemcpyAsync(impl.logits, rows_out + i * c.vocab_size,
                         static_cast<std::size_t>(c.vocab_size) * sizeof(float),
                         hipMemcpyDeviceToDevice, stream);
    (void)hipMemcpyAsync(impl.host_logits.data(), impl.logits,
                         impl.host_logits.size() * sizeof(float),
                         hipMemcpyDeviceToHost, stream);
    impl.length += 1;
  }
  (void)hipStreamSynchronize(stream);
  return true;
}

bool Session::DecodeBatchImpl(std::span<BatchItem> items, bool exact,
                              std::string* error_msg) {
  namespace mb = core::compute::mixed_batch;
  const auto fail = [&](const std::string& m) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = m;
    return false;
  };
  if (items.empty() || items.size() > mb::kMaxMixedBlks)
    return fail("glimmer DecodeBatch needs 1..32 batch items");
  // Decode-only batches share one weight pass across the sessions.
  std::vector<char> synced_ok(items.size(), 0);
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session != nullptr &&
        items[i].session->impl_->synced_.size() ==
            items[i].session->impl_->length)
      synced_ok[i] = 1;
  }
  const auto maintain_synced = [&]() {
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!synced_ok[i]) continue;
      auto& impl = *items[i].session->impl_;
      impl.synced_.AppendTokens(items[i].tokens);
    }
  };
  if (DecodeBatchJoint(items)) {
    maintain_synced();
    return true;
  }
  Model* model =
      (items[0].session != nullptr) ? items[0].session->model_.get() : nullptr;
  if (model == nullptr)
    return fail("glimmer DecodeBatch has a null session");
  const auto& w = *model->weights_;
  const auto& c = w.config;
  const bool use_blocked = model->options_.kv_cache_quant == "q8";
  hipStream_t stream = 0;
  std::vector<std::uint32_t> rows;
  rows.reserve(items.size());
  for (const auto& item : items) {
    if (item.session == nullptr || item.session->model_.get() != model)
      return fail("glimmer DecodeBatch sessions must share one model");
    const std::uint32_t n = static_cast<std::uint32_t>(item.tokens.size());
    if (n == 0 || n > kMaxChunk)
      return fail("glimmer DecodeBatch item needs 1..512 tokens");
    if (item.session->impl_->length + n > item.session->impl_->capacity)
      return fail("glimmer DecodeBatch token exceeds KV capacity");
    rows.push_back(n);
  }
  // Stage one token span per session; the blocked path additionally stages
  // the per-session decode position each layer's QuantizeKvRows writes to.
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& impl = *items[i].session->impl_;
    std::vector<std::int32_t> host_tokens(items[i].tokens.begin(),
                                          items[i].tokens.end());
    (void)hipMemcpyAsync(impl.d_tokens, host_tokens.data(),
                         host_tokens.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream);
    if (use_blocked) {
      const std::uint32_t pos = impl.length;
      (void)hipMemcpyAsync(impl.d_pos, &pos, sizeof(pos),
                           hipMemcpyHostToDevice, stream);
    }
  }
  // Embed + embd_norm prologue per session (mirrors Forward): each item's
  // rows enter its own hidden staging before the joint layer loop.
  for (std::size_t i = 0; i < items.size(); ++i) {
    auto& impl = *items[i].session->impl_;
    kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens,
                   impl.hidden, rows[i], c.hidden_size, stream);
    kernels::RmsNormPlain(impl.hidden, impl.hidden, rows[i], c.hidden_size,
                          c.rms_eps, stream);
  }
  // Caller-owned arena (§4.2): sized for this width, regrown on demand.
  // Opt-out valve (default on): MBUFO_GLIMMER_UNIFIED_BATCH=0 keeps the
  // legacy per-session attention cores everywhere (Forward and DecodeBatch).
  const bool use_unified = UnifiedBatchEnabled() && !exact;
  if (use_unified) {
    std::string scratch_error;
    if (!model->EnsureMixedScratch(mb::MixedBatchScratchBytes(items.size()),
                                   &scratch_error)) {
      return fail("glimmer DecodeBatch scratch allocation failed: " +
                  scratch_error);
    }
  }
  mb::MixedBlk blks[mb::kMaxMixedBlks];
  const float score_scale =
      1.0F / std::sqrt(static_cast<float>(c.head_dim));
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    for (std::size_t i = 0; i < items.size(); ++i) {
      ForwardLayerPre(*items[i].session, il, rows[i],
                      items[i].session->impl_->length, stream);
    }
    bool attn_ran = false;
    if (use_unified) {
      const bool swa = c.LayerIsSwa(il);
      const std::uint32_t window = swa ? c.sliding_window : 0;
      for (std::size_t i = 0; i < items.size(); ++i) {
        Session* s = items[i].session;
        auto& impl = *s->impl_;
        mb::MixedBlk& b = blks[i];
        b.q = impl.qbuf;
        b.gate = nullptr;  // the output gate stays a post-hoc SigmoidMul
        b.out = impl.attn_out;
        b.head_dim = c.head_dim;
        b.heads = c.num_heads;
        b.kv_heads = c.num_kv_heads;
        b.score_scale = score_scale;
        b.q_stride = 0;
        b.k_stride = 0;
        b.v_stride = 0;
        b.k_head_stride = 0;
        b.v_head_stride = 0;
        b.gate_stride = 0;
        b.out_stride = 0;
        b.key_block_bytes = model->options_.kv_key_4bit.value_or(false) ? 18U : 34U;
        b.value_block_bytes = model->options_.kv_value_4bit.value_or(false) ? 18U : 34U;
        if (!use_blocked) {
          b.k = impl.buffers.kv_k[il];
          b.v = impl.buffers.kv_v[il];
          b.k_codec = mb::MixedKvCodec::kF16;
          b.v_codec = mb::MixedKvCodec::kF16;
          b.window = window;
          b.kv_len = impl.length + rows[i];
          b.q_pos_base = impl.length;
          b.n_rows = rows[i];
        } else {
          // Blocked SWA layers are pre-shifted past the window (dense-causal
          // from here, exactly like the single-session path above).
          const std::uint8_t* k2 = nullptr;
          const std::uint8_t* v2 = nullptr;
          const std::uint32_t* sp = nullptr;
          std::uint32_t rebased = 0;
          SwaShiftedKV(*s, il, window, impl.length, stream, k2, v2, sp,
                       rebased);
          (void)sp;
          b.k = k2;
          b.v = v2;
          b.k_codec = model->options_.kv_key_4bit.value_or(false) ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
          b.v_codec = model->options_.kv_value_4bit.value_or(false) ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
          b.window = 0;
          b.kv_len = rebased + rows[i];
          b.q_pos_base = rebased;
          b.n_rows = rows[i];
        }
      }
      attn_ran = mb::LaunchMixedBatchAttention(
          blks, items.size(), model->mixed_scratch_,
          model->mixed_scratch_bytes_, stream);
    }
    if (!attn_ran) {
      // Unified refusal (or opt-out): per-session cores. Exact mode runs them
      // exactly as Forward does (unified launcher only as ITS own fallback),
      // so every item matches its serial Evaluate/Sync bit for bit.
      for (std::size_t i = 0; i < items.size(); ++i) {
        ForwardLayerAttn(*items[i].session, il, rows[i],
                         items[i].session->impl_->length, stream,
                         /*try_unified=*/exact && UnifiedBatchEnabled());
      }
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      ForwardLayerPost(*items[i].session, il, rows[i],
                       items[i].session->impl_->length, stream);
    }
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    ForwardFinish(*items[i].session, rows[i],
                  items[i].session->impl_->length, stream,
                  /*all_logits=*/false);
  }
  (void)hipStreamSynchronize(0);
  maintain_synced();
  return true;
}

core::engine::BatchExecStatus Session::DecodeBatchWithChunk(
    std::span<BatchItem> decodes, const ChunkItem& chunk,
    std::string* error_msg) {
  namespace mb = core::compute::mixed_batch;
  const auto refuse = [&](const std::string& m) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = m;
    return core::engine::BatchExecStatus::kRefused;
  };
  Session* cs = chunk.session;
  if (cs == nullptr || decodes.empty() ||
      decodes.size() + 1 > mb::kMaxMixedBlks)
    return refuse("glimmer mixed batch shape unsupported");
  if (!cs->impl_->input_rows.empty())
    return refuse("glimmer mixed chunk session carries image rows");
  if (chunk.offset >= chunk.prompt.size())
    return refuse("glimmer mixed chunk is empty");
  const std::size_t n = chunk.prompt.size() - chunk.offset;
  if (n > kMaxChunk)
    return refuse("glimmer mixed chunk exceeds 512 rows");
  if (chunk.prompt.size() > cs->impl_->capacity)
    return refuse("glimmer mixed prompt exceeds KV capacity");
  for (const auto& d : decodes) {
    if (d.session == nullptr || d.session == cs ||
        d.session->model_.get() != cs->model_.get())
      return refuse("glimmer mixed decode session invalid");
    if (d.tokens.size() != 1)
      return refuse("glimmer mixed decodes must be single-token");
    if (d.session->impl_->length + 1 > d.session->impl_->capacity)
      return refuse("glimmer mixed decode exceeds KV capacity");
  }
  // Mirror Sync's start selection exactly: the chunk must begin where Sync
  // would begin forwarding, otherwise the legacy path owns this prompt.
  auto& cimpl = *cs->impl_;
  const auto prev = cimpl.synced_.Tokens();
  std::size_t start = 0;
  if (!prev.empty() && chunk.prompt.size() >= prev.size() &&
      cimpl.synced_.ValidFor(cimpl.length) &&
      std::equal(prev.begin(), prev.end(), chunk.prompt.begin())) {
    start = prev.size();
  }
  if (start != chunk.offset)
    return refuse("glimmer mixed chunk does not continue the synced prefix");
  if (start == 0)
    cimpl.length = 0;  // fresh prompt: Sync resets the frontier
  std::vector<BatchItem> items(decodes.begin(), decodes.end());
  items.push_back({cs, chunk.prompt.subspan(chunk.offset, n)});
  std::string error;
  if (!StepBatchExact(items, &error)) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = error;
    return core::engine::BatchExecStatus::kError;
  }
  cimpl.synced_.Rebuild(chunk.prompt);
  return core::engine::BatchExecStatus::kExecuted;
}

std::uint32_t Session::PrefillChunkRows() { return kMaxChunk; }

core::engine::BatchExecStatus Session::PrefillBatch(
    std::span<const ChunkItem> chunks, std::string* error_msg) {
  namespace blocked = core::compute::blocked_kv;
  const auto refuse = [&](const std::string& m) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = m;
    return core::engine::BatchExecStatus::kRefused;
  };
  const std::size_t count = chunks.size();
  if (count < 2 || count > core::compute::mixed_batch::kMaxMixedBlks || !UnifiedBatchEnabled())
    return refuse("glimmer prefill batch shape unsupported");
  Model* model = chunks[0].session != nullptr ? chunks[0].session->model_.get() : nullptr;
  if (model == nullptr) return refuse("glimmer prefill batch has a null session");
  std::vector<std::uint32_t> rows(count), starts(count);
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < count; ++i) {
    Session* s = chunks[i].session;
    if (s == nullptr || s->model_.get() != model ||
        (!s->impl_->tap_layers_.empty() &&
         (chunks[i].tap == nullptr || !chunks[i].tap->fn ||
          chunks[i].tap->layers != s->impl_->tap_layers_)))
      return refuse("glimmer prefill batch session invalid");
    if (!s->impl_->input_rows.empty())
      return refuse("glimmer prefill batch session carries image rows");
    for (std::size_t j = 0; j < i; ++j)
      if (chunks[j].session == s) return refuse("glimmer prefill batch has a duplicate session");
    if (chunks[i].offset >= chunks[i].prompt.size()) return refuse("glimmer prefill chunk is empty");
    if (chunks[i].prompt.size() > s->impl_->capacity) return refuse("glimmer prefill prompt exceeds KV capacity");
    auto& impl = *s->impl_;
    const auto prev = impl.synced_.Tokens();
    std::size_t start = 0;
    if (!prev.empty() && chunks[i].prompt.size() >= prev.size() && impl.synced_.ValidFor(impl.length) &&
        std::equal(prev.begin(), prev.end(), chunks[i].prompt.begin()))
      start = prev.size();
    if (start != chunks[i].offset) return refuse("glimmer prefill chunk does not continue the synced prefix");
    rows[i] = static_cast<std::uint32_t>(chunks[i].prompt.size() - chunks[i].offset);
    starts[i] = static_cast<std::uint32_t>(start);
    total += rows[i];
  }
  if (total > kMaxChunk) return refuse("glimmer prefill batch exceeds the chunk row cap");
  for (std::size_t i = 0; i < count; ++i)
    if (starts[i] == 0) chunks[i].session->impl_->length = 0;  // fresh prompt: Sync resets the frontier
  const auto& w = *model->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size, d = c.head_dim, qdim = c.num_heads * d, kvdim = c.num_kv_heads * d;
  const bool use_blocked = model->options_.kv_cache_quant == "q8";
  hipStream_t stream = 0;
  auto& i0 = *chunks[0].session->impl_;
  i0.gate_ready = false;
  std::vector<std::uint32_t> off(count);
  {
    std::uint32_t o = 0;
    for (std::size_t i = 0; i < count; ++i) {
      off[i] = o;
      o += rows[i];
    }
  }
  for (std::size_t i = 0; i < count; ++i) {
    auto& impl = *chunks[i].session->impl_;
    std::vector<std::int32_t> host_tokens(chunks[i].prompt.begin() + chunks[i].offset, chunks[i].prompt.end());
    (void)hipMemcpyAsync(impl.d_tokens, host_tokens.data(), host_tokens.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream);
    if (use_blocked) {
      const std::uint32_t pos = impl.length;
      (void)hipMemcpyAsync(impl.d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice, stream);
    }
    kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens,
                   i0.hidden + static_cast<std::size_t>(off[i]) * hidden, rows[i], hidden, stream);
    // The staged copies above read host_tokens: make sure they are consumed before it dies.
    (void)hipStreamSynchronize(stream);
  }
  kernels::RmsNormPlain(i0.hidden, i0.hidden, total, hidden, c.rms_eps, stream);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    const bool swa = c.LayerIsSwa(il);
    kernels::RmsNorm(i0.hidden, static_cast<const float*>(l.attn_norm.device), i0.normed, total, hidden, c.rms_eps,
                     stream);
    GlimmerGemm(l.wq, i0.normed, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes, i0.wdq, i0.wdq_bytes, &i0.predq,
                i0.qbuf, total, qdim, hidden, stream, &i0.x16_state, /*reuse_x16=*/false);
    GlimmerGemm(l.wk, i0.normed, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes, i0.wdq, i0.wdq_bytes, &i0.predq,
                i0.kbuf, total, kvdim, hidden, stream, &i0.x16_state, /*reuse_x16=*/true);
    GlimmerGemm(l.wv, i0.normed, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes, i0.wdq, i0.wdq_bytes, &i0.predq,
                i0.vbuf, total, kvdim, hidden, stream, &i0.x16_state, /*reuse_x16=*/true);
    kernels::RmsNorm(i0.qbuf, static_cast<const float*>(l.attn_q_norm.device), i0.qbuf, total * c.num_heads, d,
                     c.rms_eps, stream);
    kernels::RmsNorm(i0.kbuf, static_cast<const float*>(l.attn_k_norm.device), i0.kbuf, total * c.num_kv_heads, d,
                     c.rms_eps, stream);
    for (std::size_t i = 0; i < count; ++i) {
      auto& impl = *chunks[i].session->impl_;
      float* qrow = i0.qbuf + static_cast<std::size_t>(off[i]) * qdim;
      float* krow = i0.kbuf + static_cast<std::size_t>(off[i]) * kvdim;
      float* vrow = i0.vbuf + static_cast<std::size_t>(off[i]) * kvdim;
      if (swa) {
        kernels::Rope(qrow, rows[i], c.num_heads, d, impl.length, c.rope_theta_swa, stream);
        kernels::Rope(krow, rows[i], c.num_kv_heads, d, impl.length, c.rope_theta_swa, stream);
      }
      if (use_blocked) {
        const bool k4 = model->options_.kv_key_4bit.value_or(false);
        const bool v4 = model->options_.kv_value_4bit.value_or(false);
        (void)blocked::QuantizeKvRows(krow, kvdim, d, impl.buffers.kv_bk[il], kvdim, c.num_kv_heads, d, rows[i],
                                      blocked::KvCodec::kQ8, k4 ? 7.0F : 127.0F, k4 ? 18U : 34U, impl.d_pos, stream);
        (void)blocked::QuantizeKvRows(vrow, kvdim, d, impl.buffers.kv_bv[il], kvdim, c.num_kv_heads, d, rows[i],
                                      blocked::KvCodec::kQ8, v4 ? 7.0F : 127.0F, v4 ? 18U : 34U, impl.d_pos, stream);
      } else {
        kernels::StoreKvF16(krow, impl.buffers.kv_k[il], rows[i], kvdim, impl.length, stream);
        kernels::StoreKvF16(vrow, impl.buffers.kv_v[il], rows[i], kvdim, impl.length, stream);
      }
    }
    // Attention stays the per-session core (exactly what Forward runs); item 0 already sits at row 0 of the shared
    // buffers, the others are staged through their own q/attn_out planes.
    for (std::size_t i = 0; i < count; ++i) {
      auto& impl = *chunks[i].session->impl_;
      if (i > 0) {
        (void)hipMemcpyAsync(impl.qbuf, i0.qbuf + static_cast<std::size_t>(off[i]) * qdim,
                             static_cast<std::size_t>(rows[i]) * qdim * sizeof(float), hipMemcpyDeviceToDevice,
                             stream);
      }
      ForwardLayerAttn(*chunks[i].session, il, rows[i], impl.length, stream, /*try_unified=*/true);
      if (i > 0) {
        (void)hipMemcpyAsync(i0.attn_out + static_cast<std::size_t>(off[i]) * qdim, impl.attn_out,
                             static_cast<std::size_t>(rows[i]) * qdim * sizeof(float), hipMemcpyDeviceToDevice,
                             stream);
      }
    }
    ForwardLayerPost(*chunks[0].session, il, total, i0.length, stream, nullptr);
    for (std::size_t i = 0; i < count; ++i) {
      TapSink* tap = chunks[i].tap;
      if (tap == nullptr || !tap->fn)
        continue;
      for (const std::uint32_t tapped : tap->layers) {
        if (tapped == il) {
          tap->fn(il, i0.hidden + static_cast<std::size_t>(off[i]) * hidden,
                  rows[i], chunks[i].session->impl_->length);
        }
      }
    }
  }
  for (std::size_t i = 0; i < count; ++i) {
    auto& impl = *chunks[i].session->impl_;
    if (i > 0) {
      (void)hipMemcpyAsync(impl.hidden, i0.hidden + static_cast<std::size_t>(off[i]) * hidden,
                           static_cast<std::size_t>(rows[i]) * hidden * sizeof(float), hipMemcpyDeviceToDevice,
                           stream);
    }
    ForwardFinish(*chunks[i].session, rows[i], impl.length, stream, /*all_logits=*/false);
  }
  (void)hipStreamSynchronize(stream);
  for (std::size_t i = 0; i < count; ++i) chunks[i].session->impl_->synced_.Rebuild(chunks[i].prompt);
  return core::engine::BatchExecStatus::kExecuted;
}
bool Session::Verify(std::span<const std::int32_t> tokens,
                     std::uint32_t start_pos, std::vector<std::int32_t>& vbest,
                     std::string* error_msg, TapSink* tap) {
  const std::uint32_t n = static_cast<std::uint32_t>(tokens.size());
  if (n == 0 || n > kMaxVerify) {
    if (error_msg != nullptr)
      *error_msg = "glimmer Verify needs 1..32 tokens";
    return false;
  }
  if (!Forward(tokens, start_pos, error_msg, /*all_logits=*/true, tap))
    return false;
  auto& impl = *impl_;
  // Device-side argmax over every verify row (the host must never
  // dereference the device verify_logits staging directly).
  core::compute::gemm::Argmax(impl.verify_logits, impl.argmax_scratch,
                              impl.verify_out, n,
                              model_->weights_->config.vocab_size, 0);
  vbest.assign(n, -1);
  (void)hipMemcpy(vbest.data(), impl.verify_out, n * sizeof(std::int32_t),
                  hipMemcpyDeviceToHost);
  // Keep both logits views on the last row so SampleGreedy/Logits work
  // right after a verify (the round commit moves them to the accepted row).
  const std::size_t vocab = impl.host_logits.size();
  hipStream_t stream = 0;
  (void)hipMemcpyAsync(impl.logits,
                       impl.verify_logits +
                           static_cast<std::size_t>(n - 1) * vocab,
                       vocab * sizeof(float), hipMemcpyDeviceToDevice, stream);
  (void)hipMemcpyAsync(impl.host_logits.data(), impl.logits,
                       vocab * sizeof(float), hipMemcpyDeviceToHost, stream);
  (void)hipStreamSynchronize(0);
  return true;
}

bool Session::EnableDraftTaps(std::span<const std::uint32_t> layers,
                               std::string* error_msg) {
  auto& impl = *impl_;
  impl.tap_layers_.assign(layers.begin(), layers.end());
  const auto& w = *model_->weights_;
  for (const std::uint32_t il : impl.tap_layers_) {
    if (il >= w.config.num_layers) {
      if (error_msg != nullptr)
        *error_msg = "glimmer tap layer out of range";
      impl.tap_layers_.clear();
      return false;
    }
  }
  if (!impl.tap_layers_.empty() && impl.tap_staging_ == nullptr) {
    std::string error;
    impl.tap_staging_ = impl.buffers.Alloc<float>(
        impl.tap_layers_.size() * w.config.hidden_size, &error);
    if (impl.tap_staging_ == nullptr) {
      if (error_msg != nullptr)
        *error_msg = error;
      impl.tap_layers_.clear();
      return false;
    }
  }
  return true;
}

bool Session::CopyTappedRow(std::span<float> host_out,
                            std::string* error_msg) const {
  const auto& impl = *impl_;
  const std::size_t need =
      impl.tap_layers_.size() * model_->weights_->config.hidden_size;
  if (impl.tap_staging_ == nullptr || host_out.size() < need) {
    if (error_msg != nullptr)
      *error_msg = "glimmer tapped rows unavailable (enable taps first)";
    return false;
  }
  if (hipMemcpy(host_out.data(), impl.tap_staging_,
                need * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = "glimmer tapped row copy failed";
    return false;
  }
  return true;
}

bool Session::SpeculativeRound(speculative::IDraftBackend& draft,
                               std::span<const std::int32_t> prefix,
                               std::uint32_t n_draft,
                               std::vector<std::int32_t>* out,
                               std::string* error_msg) {
  const auto fail = [&](const std::string& m) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = m;
    return false;
  };
  if (out == nullptr)
    return fail("glimmer SpeculativeRound needs an output");
  if (impl_->length == 0)
    return fail("speculative round needs a prompt");
  if (prefix.size() != impl_->length)
    return fail("speculative prefix desync (needs Length())");
  auto* dflash = dynamic_cast<GlimmerDflashDraftBackend*>(&draft);
  if (dflash == nullptr)
    return fail("glimmer SpeculativeRound needs the glimmer-dflash backend");
  const auto tap_span = dflash->TargetHiddenLayerIds();
  const std::vector<std::uint32_t> taps(tap_span.begin(), tap_span.end());
  if (taps.empty() || impl_->tap_layers_ != taps)
    return fail("draft tap mismatch (call EnableDraftTaps first)");
  const std::uint32_t hidden = model_->weights_->config.hidden_size;
  const std::uint32_t feat_width =
      static_cast<std::uint32_t>(taps.size()) * hidden;
  const std::uint32_t P = impl_->length;
  // Anchor prediction for position P (from the last committed row).
  const std::int32_t T0 = SampleGreedy();
  // Plain step shared by the spec-off / no-room / no-proposal paths.
  // It advances the target AND the draft (bonus-equivalent single row),
  // keeping the two in lockstep.
  auto surgery = impl_->synced_.BeginSurgery();
  auto plain_step = [&](std::string* err) -> bool {
    out->assign(1, T0);
    if (!Forward({&T0, 1}, P, err))
      return false;
    {
      const std::int32_t one[1] = {T0};
      surgery.Commit(prefix, std::span<const std::int32_t>(one, 1));
    }
    if (dflash->primed()) {
      std::vector<float> anchor_feats(feat_width);
      if (!CopyTappedRow(anchor_feats, err))
        return false;
      std::vector<tokenization::TokenId> toks = {
          static_cast<tokenization::TokenId>(T0)};
      speculative::DraftTargetContext ctx;
      ctx.prompt_tokens = toks;
      ctx.prompt_hidden_states = anchor_feats;
      ctx.hidden_size = feat_width;
      ctx.first_token = toks[0];
      if (!dflash->AppendTargetContext(ctx, P)) {
        if (err != nullptr && err->empty())
          *err = "glimmer draft append failed";
        return false;
      }
      std::vector<tokenization::TokenId> empty;
      dflash->AcceptFeedback(empty,
                             static_cast<tokenization::TokenId>(T0));
    }
    return true;
  };
  // Cap the round: verify width and context (commit + bonus must fit).
  if (P + 1 > impl_->capacity)
    return fail("glimmer context exhausted");
  std::uint32_t k = std::min({n_draft, kMaxVerify, impl_->capacity - P - 1});
  if (k == 0)
    return plain_step(error_msg);
  // Advisory prefix for the draft (the draft tracks positions itself).
  std::vector<tokenization::TokenId> advisory;
  advisory.reserve(prefix.size());
  for (const std::int32_t t : prefix)
    advisory.push_back(static_cast<tokenization::TokenId>(t));
  // The verify below performs KV surgery past P; the ledger was
  // invalidated by the Surgery guard and is rebuilt at commit.
  auto proposal = draft.Propose(advisory, P, k);
  if (proposal.tokens.empty())
    return plain_step(error_msg);
  k = std::min(static_cast<std::uint32_t>(proposal.tokens.size()),
               kMaxVerify);
  if (k == 0)
    return plain_step(error_msg);
  // Verify [d_0..] with a one-shot tap capturing every verify row per
  // tapped layer (host, [taps][k][hidden]).
  std::vector<std::vector<float>> tap_rows(taps.size());
  TapSink sink;
  sink.layers = taps;
  sink.fn = [&](std::uint32_t il, const float* d_rows, std::uint32_t n,
                std::uint32_t start) {
    (void)start;
    for (std::size_t s = 0; s < taps.size(); ++s) {
      if (taps[s] == il) {
        tap_rows[s].assign(static_cast<std::size_t>(n) * hidden, 0.0F);
        (void)hipMemcpy(tap_rows[s].data(), d_rows,
                        static_cast<std::size_t>(n) * hidden * sizeof(float),
                        hipMemcpyDeviceToHost);
      }
    }
  };
  std::vector<std::int32_t> vtoks;
  vtoks.reserve(k);
  for (std::uint32_t i = 0; i < k; ++i)
    vtoks.push_back(static_cast<std::int32_t>(proposal.tokens[i]));
  std::vector<std::int32_t> vbest;
  if (!Verify(vtoks, P, vbest, error_msg, &sink))
    return false;
  // Greedy prefix-accept: T[0] is the carried anchor prediction,
  // T[j>=1] is verify row j-1 (row j-1 predicts position P+j).
  std::uint32_t accepted = 0;
  while (accepted < k &&
         static_cast<std::int32_t>(proposal.tokens[accepted]) ==
             (accepted == 0 ? T0 : vbest[accepted - 1])) {
    ++accepted;
  }
  const std::int32_t bonus = (accepted == 0) ? T0 : vbest[accepted - 1];
  out->clear();
  for (std::uint32_t i = 0; i < accepted; ++i)
    out->push_back(static_cast<std::int32_t>(proposal.tokens[i]));
  out->push_back(bonus);
  // Commit the target: rewind to P+accepted, then forward the bonus
  // (extends the KV past the accepted rows and refreshes the tap
  // staging with the bonus features for the next round).
  impl_->length = P + accepted;
  if (!Evaluate(bonus, error_msg))
    return false;
  // Commit the draft: accepted rows (true verify features) + bonus row.
  std::vector<tokenization::TokenId> commit_toks;
  commit_toks.reserve(accepted + 1);
  for (std::uint32_t i = 0; i < accepted; ++i)
    commit_toks.push_back(proposal.tokens[i]);
  commit_toks.push_back(static_cast<tokenization::TokenId>(bonus));
  {
    std::vector<std::int32_t> committed_ids;
    committed_ids.reserve(commit_toks.size());
    for (const auto t : commit_toks)
      committed_ids.push_back(static_cast<std::int32_t>(t));
    surgery.Commit(prefix, committed_ids);
  }
  std::vector<float> commit_feats;
  commit_feats.reserve(static_cast<std::size_t>(accepted + 1) * feat_width);
  for (std::uint32_t j = 0; j < accepted; ++j) {
    for (std::size_t s = 0; s < taps.size(); ++s) {
      const float* row =
          tap_rows[s].data() + static_cast<std::size_t>(j) * hidden;
      commit_feats.insert(commit_feats.end(), row, row + hidden);
    }
  }
  std::vector<float> bonus_feats(feat_width);
  if (!CopyTappedRow(bonus_feats, error_msg))
    return false;
  commit_feats.insert(commit_feats.end(), bonus_feats.begin(),
                      bonus_feats.end());
  speculative::DraftTargetContext commit_ctx;
  commit_ctx.prompt_tokens = commit_toks;
  commit_ctx.prompt_hidden_states = commit_feats;
  commit_ctx.hidden_size = feat_width;
  commit_ctx.first_token = commit_toks[0];
  if (!dflash->AppendTargetContext(commit_ctx, P)) {
    if (error_msg != nullptr && error_msg->empty())
      *error_msg = "glimmer draft append failed";
    return false;
  }
  std::vector<tokenization::TokenId> matched(
      proposal.tokens.begin(), proposal.tokens.begin() + accepted);
  dflash->AcceptFeedback(matched, static_cast<tokenization::TokenId>(bonus));
  return true;
}

namespace {

struct AcceptedDrafts {
  std::uint32_t accepted;
  std::int32_t bonus;  ///< the target's token after the accepted drafts
};

/// Accepts drafts while each equals what the target says at its verify row: the
/// argmax, or the selector's choice.
AcceptedDrafts AcceptDrafts(std::span<const std::int32_t> drafts,
                            std::span<const std::int32_t> best,
                            const float* row_logits, std::size_t vocab,
                            Session::SpecSelector* selector) {
  for (std::uint32_t row = 0;; ++row) {
    const std::int32_t choice =
        selector != nullptr
            ? selector->Choose(row, best[row], row_logits + row * vocab)
            : best[row];
    if (row == drafts.size() || drafts[row] != choice)
      return {row, choice};
    if (selector != nullptr)
      selector->Accept(choice);
  }
}

/// Measured milliseconds of a verification: the matrix kernels run tiles of
/// 4, 16 and 32 rows.
constexpr float VerifyMs(std::size_t rows) {
  return rows <= 1 ? 77.0F : rows <= 4 ? 83.0F : rows <= 16 ? 96.0F : 143.0F;
}

}  // namespace

bool Session::SpeculativeStep(speculative::IDraftBackend& draft, std::span<const std::int32_t> committed,
                              std::uint32_t n_draft, std::vector<std::int32_t>* out, std::string* error_msg,
                              std::uint32_t max_emit, SpecSelector* selector) {
  const auto fail = [&](const std::string& m) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = m;
    return false;
  };
  if (out == nullptr) return fail("glimmer SpeculativeStep needs an output");
  if (committed.empty() || impl_->length == 0) return fail("speculative step needs a prompt and a pending anchor");
  if (committed.size() != static_cast<std::size_t>(impl_->length) + 1)
    return fail("speculative prefix desync (needs Length() + 1: forwarded tokens plus the pending anchor)");
  auto* dflash = dynamic_cast<GlimmerDflashDraftBackend*>(&draft);
  if (dflash == nullptr) return fail("glimmer SpeculativeStep needs the glimmer-dflash backend");
  const auto tap_span = dflash->TargetHiddenLayerIds();
  const std::vector<std::uint32_t> taps(tap_span.begin(), tap_span.end());
  if (taps.empty() || impl_->tap_layers_ != taps) return fail("draft tap mismatch (call EnableDraftTaps first)");
  const std::uint32_t hidden = model_->weights_->config.hidden_size;
  const std::uint32_t feat_width = static_cast<std::uint32_t>(taps.size()) * hidden;
  const std::uint32_t L = impl_->length;  // forwarded tokens; the pending anchor sits at position L
  const std::int32_t pending = committed.back();
  if (L + 1 > impl_->capacity) return fail("glimmer context exhausted");
  auto surgery = impl_->synced_.BeginSurgery();
  const auto append_to_draft = [&](std::span<const std::int32_t> toks, std::span<const float> feats,
                                   std::uint32_t position) {
    std::vector<tokenization::TokenId> ids(toks.begin(), toks.end());
    speculative::DraftTargetContext ctx;
    ctx.prompt_tokens = ids;
    ctx.prompt_hidden_states = feats;
    ctx.hidden_size = feat_width;
    ctx.first_token = ids[0];
    return dflash->AppendTargetContext(ctx, position);
  };
  // Plain step: forward the anchor, emit the target's next token (the new pending anchor), keep the draft in lockstep.
  const auto plain_step = [&](std::string* err) -> bool {
    impl_->last_round_logprobs.clear();
    if (!Forward({&pending, 1}, L, err)) return false;
    surgery.Commit(committed);
    if (dflash->primed()) {
      std::vector<float> anchor_feats(feat_width);
      if (!CopyTappedRow(anchor_feats, err)) return false;
      if (!append_to_draft({&pending, 1}, anchor_feats, L)) return fail("glimmer draft append failed");
      std::vector<tokenization::TokenId> none;
      dflash->AcceptFeedback(none, static_cast<tokenization::TokenId>(pending));
    }
    const std::int32_t best = SampleGreedy();
    out->assign(1, selector != nullptr
                       ? selector->Choose(0, best, impl_->logits)
                       : best);
    if (impl_->round_logprobs) {
      if (hipStreamSynchronize(0) != hipSuccess) return false;
      if (auto v = sampling::CollectLogprobs(
              impl_->host_logits, out->front(), impl_->round_logprobs))
        impl_->last_round_logprobs.push_back(std::move(*v));
    }
    return true;
  };
  // max_emit bounds the tokens this step may commit (accepted drafts + bonus), so a caller with a token budget never loses any.
  std::uint32_t k = std::min({n_draft, kMaxVerify - 1, impl_->capacity - L - 1, max_emit > 0 ? max_emit - 1 : 0u});
  if (k == 0 || !dflash->primed()) return plain_step(error_msg);
  // (ledger invalidated by the Surgery guard above; rebuilt at commit)
  const bool prof = std::getenv("GLIMMER_SPEC_PROF") != nullptr;
  const auto tp0 = std::chrono::steady_clock::now();
  GlimmerDflashDraftBackend::PendingProposal proposal{
      .backend = dflash, .anchor = pending, .position = L, .max_tokens = k};
  if (!GlimmerDflashDraftBackend::ProposePending({&proposal, 1}) ||
      proposal.tokens.empty())
    return plain_step(error_msg);
  const auto tp1 = std::chrono::steady_clock::now();
  k = static_cast<std::uint32_t>(proposal.tokens.size());
  // Verify [anchor, d_1..d_k]; a one-shot tap captures every verify row of every tapped layer (host [taps][k+1][hidden]).
  const std::uint32_t rows = k + 1;
  std::vector<std::vector<float>> tap_rows(taps.size());
  TapSink sink;
  sink.layers = taps;
  sink.fn = [&](std::uint32_t il, const float* d_rows, std::uint32_t n, std::uint32_t start) {
    (void)start;
    for (std::size_t s = 0; s < taps.size(); ++s) {
      if (taps[s] == il) {
        tap_rows[s].assign(static_cast<std::size_t>(n) * hidden, 0.0F);
        (void)hipMemcpy(tap_rows[s].data(), d_rows, static_cast<std::size_t>(n) * hidden * sizeof(float),
                        hipMemcpyDeviceToHost);
      }
    }
  };
  std::vector<std::int32_t> vtoks;
  vtoks.reserve(rows);
  vtoks.push_back(pending);
  for (std::uint32_t i = 0; i < k; ++i) vtoks.push_back(static_cast<std::int32_t>(proposal.tokens[i]));
  std::vector<std::int32_t> vbest;
  if (!Verify(vtoks, L, vbest, error_msg, &sink)) return false;
  const auto tp2 = std::chrono::steady_clock::now();
  // Row j of the verify batch predicts position L + j + 1: draft d_{j+1} is accepted while it equals row j's argmax.
  const auto [accepted, bonus] =
      AcceptDrafts(std::span(proposal.tokens).first(k), vbest,
                   impl_->verify_logits, impl_->host_logits.size(), selector);
  impl_->last_round_logprobs.clear();
  if (impl_->round_logprobs) {
    const std::size_t vocab = impl_->host_logits.size();
    std::vector<float> rows(static_cast<std::size_t>(accepted + 1) * vocab);
    if (hipMemcpy(rows.data(),
                  impl_->verify_logits,
                  rows.size() * sizeof(float), hipMemcpyDeviceToHost) ==
        hipSuccess) {
      for (std::uint32_t i = 0; i < accepted; ++i) {
        const std::span<const float> row(
            rows.data() + static_cast<std::size_t>(i) * vocab, vocab);
        if (auto v = sampling::CollectLogprobs(
                row, proposal.tokens[i], impl_->round_logprobs))
          impl_->last_round_logprobs.push_back(std::move(*v));
      }
      const std::span<const float> brow(
          rows.data() + static_cast<std::size_t>(accepted) * vocab, vocab);
      if (auto v = sampling::CollectLogprobs(brow, bonus,
                                             impl_->round_logprobs))
        impl_->last_round_logprobs.push_back(std::move(*v));
    }
  }
  out->clear();
  for (std::uint32_t i = 0; i < accepted; ++i) out->push_back(static_cast<std::int32_t>(proposal.tokens[i]));
  out->push_back(bonus);
  // Target commit: the KV rows of the anchor and the accepted drafts are valid; the bonus stays pending. Point the logits
  // at the bonus row so the session is consistent for a plain continuation.
  impl_->length = L + accepted + 1;
  // The verify performed KV surgery past L and the ledger was dropped;
  // rebuild it for exactly the forwarded tokens (anchor + accepted
  // drafts) so the next Sync extends incrementally instead of
  // resyncing the whole prompt.
  {
    std::vector<std::int32_t> accepted_ids;
    accepted_ids.reserve(accepted);
    for (std::uint32_t i = 0; i < accepted; ++i)
      accepted_ids.push_back(static_cast<std::int32_t>(proposal.tokens[i]));
    surgery.Commit(committed, accepted_ids);
  }
  {
    auto& impl = *impl_;
    const std::size_t vocab = impl.host_logits.size();
    hipStream_t stream = 0;
    (void)hipMemcpyAsync(impl.logits, impl.verify_logits + static_cast<std::size_t>(accepted) * vocab,
                         vocab * sizeof(float), hipMemcpyDeviceToDevice, stream);
    (void)hipMemcpyAsync(impl.host_logits.data(), impl.logits, vocab * sizeof(float), hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(0);
  }
  // Draft commit: the anchor and the accepted drafts with their true verify-row features, starting at the block start L.
  std::vector<std::int32_t> commit_toks;
  commit_toks.reserve(accepted + 1);
  commit_toks.push_back(pending);
  for (std::uint32_t i = 0; i < accepted; ++i) commit_toks.push_back(static_cast<std::int32_t>(proposal.tokens[i]));
  std::vector<float> commit_feats;
  commit_feats.reserve(static_cast<std::size_t>(accepted + 1) * feat_width);
  for (std::uint32_t j = 0; j <= accepted; ++j)
    for (std::size_t s = 0; s < taps.size(); ++s) {
      const float* row = tap_rows[s].data() + static_cast<std::size_t>(j) * hidden;
      commit_feats.insert(commit_feats.end(), row, row + hidden);
    }
  if (!append_to_draft(commit_toks, commit_feats, L)) return fail("glimmer draft append failed");
  std::vector<tokenization::TokenId> matched(proposal.tokens.begin(), proposal.tokens.begin() + accepted);
  dflash->AcceptFeedback(matched, static_cast<tokenization::TokenId>(bonus));
  if (prof) {
    const auto tp3 = std::chrono::steady_clock::now();
    const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::fprintf(stderr, "[spec] k=%u accepted=%u propose=%.1f ms verify=%.1f ms commit=%.1f ms\n", k, accepted,
                 ms(tp0, tp1), ms(tp1, tp2), ms(tp2, tp3));
  }
  return true;
}


bool Session::VerifyBatch(std::span<VerifyItem> items, std::vector<std::vector<std::int32_t>>& vbest,
                          std::vector<std::uint32_t>& row_offset, std::string* error_msg) {
  namespace mb = core::compute::mixed_batch;
  namespace blocked = core::compute::blocked_kv;
  const auto fail = [&](const std::string& m) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = m;
    return false;
  };
  const auto count = static_cast<std::uint32_t>(items.size());
  if (count < 2 || count > mb::kMaxMixedBlks || !UnifiedBatchEnabled()) return fail("glimmer VerifyBatch not eligible");
  Model* model = items[0].session != nullptr ? items[0].session->model_.get() : nullptr;
  if (model == nullptr) return fail("glimmer VerifyBatch has a null session");
  row_offset.assign(count, 0);
  std::uint32_t total = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    Session* s = items[i].session;
    if (s == nullptr || s->model_.get() != model) return fail("glimmer VerifyBatch sessions must share one model");
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    if (n == 0 || s->impl_->length + n > s->impl_->capacity || s->impl_->length + n > model->options_.max_context ||
        !s->impl_->input_rows.empty())
      return fail("glimmer VerifyBatch item not eligible");
    for (std::uint32_t j = 0; j < i; ++j)
      if (items[j].session == s) return fail("glimmer VerifyBatch session repeated");
    row_offset[i] = total;
    total += n;
  }
  if (total > kMaxVerify) return fail("glimmer VerifyBatch rows exceed 32");
  std::string scratch_error;
  if (!model->EnsureMixedScratch(mb::MixedBatchScratchBytes(count), &scratch_error)) return fail(scratch_error);
  const auto& w = *model->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t qdim = c.num_heads * d;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  const bool use_blocked = model->options_.kv_cache_quant == "q8";
  hipStream_t stream = 0;
  auto& i0 = *items[0].session->impl_;
  const auto gemm = [&](const auto& weight, const float* in, float* out, std::uint32_t n_out, std::uint32_t n_in) {
    GlimmerGemm(weight, in, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes, i0.wdq, i0.wdq_bytes, &i0.predq, out,
                total, n_out, n_in, stream);
  };
  for (std::uint32_t i = 0; i < count; ++i) {
    auto& impl = *items[i].session->impl_;
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    std::vector<std::int32_t> host_tokens(items[i].tokens.begin(), items[i].tokens.end());
    (void)hipMemcpyAsync(impl.d_tokens, host_tokens.data(), host_tokens.size() * sizeof(std::int32_t),
                         hipMemcpyHostToDevice, stream);
    if (use_blocked) {
      const std::uint32_t pos = impl.length;
      (void)hipMemcpyAsync(impl.d_pos, &pos, sizeof(pos), hipMemcpyHostToDevice, stream);
    }
    kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens,
                   i0.hidden + static_cast<std::size_t>(row_offset[i]) * hidden, n, hidden, stream);
  }
  kernels::RmsNormPlain(i0.hidden, i0.hidden, total, hidden, c.rms_eps, stream);
  mb::MixedBlk blks[mb::kMaxMixedBlks];
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(d));
  const bool vdbg = std::getenv("GLIMMER_VB_SYNC") != nullptr;
  const auto vchk = [&](const char* what, std::uint32_t il) {
    if (!vdbg || il > 1) return;
    const hipError_t st = hipDeviceSynchronize();
    std::fprintf(stderr, "[vb] L%u %s -> %s\n", il, what, hipGetErrorString(st));
  };
  vchk("embed", 0);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    const bool swa = c.LayerIsSwa(il);
    const std::uint32_t window = swa ? c.sliding_window : 0;
    kernels::RmsNorm(i0.hidden, static_cast<const float*>(l.attn_norm.device), i0.normed, total, hidden, c.rms_eps,
                     stream);
    vchk("norm", il);
    {
      const TensorRef* ws[4] = {&l.wq, &l.wk, &l.wv, &l.gate};
      float* ys[4] = {i0.qbuf, i0.kbuf, i0.vbuf, i0.gate_attn};
      if (TryQ8Group(ws, ys, 4, i0.normed, total, hidden, i0.preq_scratch, i0.preq_bytes, stream)) {
        i0.gate_ready = true;
      } else {
        GlimmerGemm(l.wq, i0.normed, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes, i0.wdq, i0.wdq_bytes,
                    &i0.predq, i0.qbuf, total, qdim, hidden, stream, &i0.x16_state, /*reuse_x16=*/false);
        GlimmerGemm(l.wk, i0.normed, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes, i0.wdq, i0.wdq_bytes,
                    &i0.predq, i0.kbuf, total, kvdim, hidden, stream, &i0.x16_state, /*reuse_x16=*/true);
        GlimmerGemm(l.wv, i0.normed, i0.x16, i0.q8tiled, i0.preq_scratch, i0.preq_bytes, i0.wdq, i0.wdq_bytes,
                    &i0.predq, i0.vbuf, total, kvdim, hidden, stream, &i0.x16_state, /*reuse_x16=*/true);
      }
    }
    vchk("qkv", il);
    kernels::RmsNorm(i0.qbuf, static_cast<const float*>(l.attn_q_norm.device), i0.qbuf, total * c.num_heads, d,
                     c.rms_eps, stream);
    kernels::RmsNorm(i0.kbuf, static_cast<const float*>(l.attn_k_norm.device), i0.kbuf, total * c.num_kv_heads, d,
                     c.rms_eps, stream);
    for (std::uint32_t i = 0; i < count; ++i) {
      auto& impl = *items[i].session->impl_;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      float* qrow = i0.qbuf + static_cast<std::size_t>(row_offset[i]) * qdim;
      float* krow = i0.kbuf + static_cast<std::size_t>(row_offset[i]) * kvdim;
      float* vrow = i0.vbuf + static_cast<std::size_t>(row_offset[i]) * kvdim;
      if (swa) {
        kernels::Rope(qrow, n, c.num_heads, d, impl.length, c.rope_theta_swa, stream);
        kernels::Rope(krow, n, c.num_kv_heads, d, impl.length, c.rope_theta_swa, stream);
      }
      if (use_blocked) {
        const bool k4 = model->options_.kv_key_4bit.value_or(false);
        const bool v4 = model->options_.kv_value_4bit.value_or(false);
        (void)blocked::QuantizeKvRows(krow, kvdim, d, impl.buffers.kv_bk[il], kvdim, c.num_kv_heads, d, n,
                                      blocked::KvCodec::kQ8, k4 ? 7.0F : 127.0F, k4 ? 18U : 34U, impl.d_pos, stream);
        (void)blocked::QuantizeKvRows(vrow, kvdim, d, impl.buffers.kv_bv[il], kvdim, c.num_kv_heads, d, n,
                                      blocked::KvCodec::kQ8, v4 ? 7.0F : 127.0F, v4 ? 18U : 34U, impl.d_pos, stream);
      } else {
        kernels::StoreKvF16(krow, impl.buffers.kv_k[il], n, kvdim, impl.length, stream);
        kernels::StoreKvF16(vrow, impl.buffers.kv_v[il], n, kvdim, impl.length, stream);
      }
    }
    for (std::uint32_t i = 0; i < count; ++i) {
      Session* s = items[i].session;
      auto& impl = *s->impl_;
      const bool k4 = model->options_.kv_key_4bit.value_or(false);
      const bool v4 = model->options_.kv_value_4bit.value_or(false);
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      mb::MixedBlk& b = blks[i];
      b.q = i0.qbuf + static_cast<std::size_t>(row_offset[i]) * qdim;
      b.gate = nullptr;
      b.out = i0.attn_out + static_cast<std::size_t>(row_offset[i]) * qdim;
      b.head_dim = d;
      b.heads = c.num_heads;
      b.kv_heads = c.num_kv_heads;
      b.score_scale = score_scale;
      b.q_stride = 0;
      b.k_stride = 0;
      b.v_stride = 0;
      b.k_head_stride = 0;
      b.v_head_stride = 0;
      b.gate_stride = 0;
      b.out_stride = 0;
      b.key_block_bytes = k4 ? 18U : 34U;
      b.value_block_bytes = v4 ? 18U : 34U;
      if (!use_blocked) {
        b.k = impl.buffers.kv_k[il];
        b.v = impl.buffers.kv_v[il];
        b.k_codec = mb::MixedKvCodec::kF16;
        b.v_codec = mb::MixedKvCodec::kF16;
        b.window = window;
        b.kv_len = impl.length + n;
        b.q_pos_base = impl.length;
        b.n_rows = n;
      } else {
        const std::uint8_t* k2 = nullptr;
        const std::uint8_t* v2 = nullptr;
        const std::uint32_t* sp = nullptr;
        std::uint32_t rebased = 0;
        SwaShiftedKV(*s, il, window, impl.length, stream, k2, v2, sp, rebased);
        (void)sp;
        b.k = k2;
        b.v = v2;
        b.k_codec = k4 ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
        b.v_codec = v4 ? mb::MixedKvCodec::kQ4 : mb::MixedKvCodec::kQ8;
        b.window = 0;
        b.kv_len = rebased + n;
        b.q_pos_base = rebased;
        b.n_rows = n;
      }
    }
    vchk("kvstore", il);
    bool attn_ok = !use_blocked;
    for (std::uint32_t i = 0; attn_ok && i < count; ++i)
      attn_ok = AttentionF16Fast(*items[i].session, il, blks[i].q, blks[i].out,
                                 blks[i].n_rows,
                                 items[i].session->impl_->length, stream);
    const bool unified_ok = attn_ok || mb::LaunchMixedBatchAttention(
                                           blks, count, model->mixed_scratch_,
                                           model->mixed_scratch_bytes_, stream);
    if (vdbg && il < 2) std::fprintf(stderr, "[vb] L%u unified=%d\n", il, unified_ok ? 1 : 0);
    vchk("attn-unified", il);
    if (!unified_ok) {
      for (std::uint32_t i = 0; i < count; ++i) {
        auto& impl = *items[i].session->impl_;
        const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
        const std::size_t off = static_cast<std::size_t>(row_offset[i]) * qdim;
        (void)hipMemcpyAsync(impl.qbuf, i0.qbuf + off, static_cast<std::size_t>(n) * qdim * sizeof(float),
                             hipMemcpyDeviceToDevice, stream);
        ForwardLayerAttn(*items[i].session, il, n, impl.length, stream, /*try_unified=*/false);
        (void)hipMemcpyAsync(i0.attn_out + off, impl.attn_out, static_cast<std::size_t>(n) * qdim * sizeof(float),
                             hipMemcpyDeviceToDevice, stream);
      }
    }
    vchk("attn", il);
    ForwardLayerPost(*items[0].session, il, total, i0.length, stream, nullptr);
    if (std::getenv("GLIMMER_VB_SYNC") != nullptr) {
      const hipError_t st = hipStreamSynchronize(stream);
      if (st != hipSuccess) {
        std::fprintf(stderr, "[verify-batch] layer %u failed: %s\n", il, hipGetErrorString(st));
        return fail("glimmer VerifyBatch device error");
      }
    }
    for (std::uint32_t i = 0; i < count; ++i) {
      TapSink* tap = items[i].tap;
      if (tap == nullptr || !tap->fn) continue;
      for (const std::uint32_t tapped : tap->layers) {
        if (tapped == il) {
          tap->fn(il, i0.hidden + static_cast<std::size_t>(row_offset[i]) * hidden,
                  static_cast<std::uint32_t>(items[i].tokens.size()), items[i].session->impl_->length);
        }
      }
    }
  }
  vchk("layers-done", 0);
  kernels::RmsNorm(i0.hidden, static_cast<const float*>(w.output_norm.device), i0.normed, total, hidden, c.rms_eps,
                   stream);
  vchk("final-norm", 0);
  float* rows_out = i0.verify_logits;
  gemm(w.output, i0.normed, rows_out, c.vocab_size, hidden);
  vchk("head-gemm", 0);
  const std::size_t total_logits = static_cast<std::size_t>(total) * c.vocab_size;
  if (c.logit_scale != 1.0F) kernels::ScaleInplace(rows_out, c.logit_scale, total_logits, stream);
  kernels::SoftCap(rows_out, c.final_logit_softcapping, total_logits, stream);
  vchk("softcap", 0);
  core::compute::gemm::Argmax(i0.verify_logits, i0.argmax_scratch, i0.verify_out, total, c.vocab_size, 0);
  vchk("argmax", 0);
  std::vector<std::int32_t> all(total, -1);
  if (hipMemcpy(all.data(), i0.verify_out, total * sizeof(std::int32_t), hipMemcpyDeviceToHost) != hipSuccess)
    return fail("glimmer VerifyBatch device error");
  vbest.assign(count, {});
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
    vbest[i].assign(all.begin() + row_offset[i], all.begin() + row_offset[i] + n);
  }
  return true;
}

bool Session::SpeculativeStepBatch(std::span<SpecBatchItem> items, std::string* error_msg) {
  const auto fail = [&](const std::string& m) {
    if (error_msg != nullptr && error_msg->empty()) *error_msg = m;
    return false;
  };
  const auto count = static_cast<std::uint32_t>(items.size());
  if (count < 2 || count > kMaxVerify) return fail("glimmer SpeculativeStepBatch needs 2..32 lanes");
  struct Lane {
    GlimmerDflashDraftBackend* dflash{nullptr};
    std::vector<std::uint32_t> taps;
    std::uint32_t hidden{0};
    std::uint32_t feat_width{0};
    std::uint32_t L{0};
    std::int32_t pending{0};
    std::uint32_t limit{0};
    std::uint32_t k{0};
    std::vector<std::int32_t> drafts;
    std::vector<std::vector<float>> tap_rows;
    TapSink sink;
    std::vector<std::int32_t> vtoks;
  };
  std::vector<Lane> lanes(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    auto& it = items[i];
    auto& ln = lanes[i];
    if (it.session == nullptr || it.draft == nullptr || it.out == nullptr || it.committed.empty())
      return fail("glimmer SpeculativeStepBatch lane is incomplete");
    auto& impl = *it.session->impl_;
    if (impl.length == 0 || it.committed.size() != static_cast<std::size_t>(impl.length) + 1 || impl.round_logprobs)
      return fail("glimmer SpeculativeStepBatch lane not eligible");
    ln.dflash = dynamic_cast<GlimmerDflashDraftBackend*>(it.draft);
    if (ln.dflash == nullptr || !ln.dflash->primed()) return fail("glimmer SpeculativeStepBatch draft not primed");
    const auto tap_span = ln.dflash->TargetHiddenLayerIds();
    ln.taps.assign(tap_span.begin(), tap_span.end());
    if (ln.taps.empty() || impl.tap_layers_ != ln.taps) return fail("draft tap mismatch");
    ln.hidden = it.session->model_->weights_->config.hidden_size;
    ln.feat_width = static_cast<std::uint32_t>(ln.taps.size()) * ln.hidden;
    ln.L = impl.length;
    ln.pending = it.committed.back();
    if (ln.L + 1 > impl.capacity) return fail("glimmer context exhausted");
    ln.limit = std::min(
        {it.n_draft, draft::DraftSession::kMaxBlockRows / count - 1,
         impl.capacity - ln.L - 1, it.max_emit > 0 ? it.max_emit - 1 : 0u});
    for (std::uint32_t j = 0; j < i; ++j)
      if (items[j].session == it.session) return fail("glimmer SpeculativeStepBatch session repeated");
  }
  const bool prof = std::getenv("GLIMMER_SPEC_PROF") != nullptr;
  const auto tp0 = std::chrono::steady_clock::now();
  // Draft for every lane in one pass, then verify the drafts worth their time
  // jointly.
  const bool dbg = std::getenv("GLIMMER_VB_SYNC") != nullptr;
  const auto stage = [&](const char* what, std::uint32_t lane) {
    if (!dbg) return;
    const hipError_t st = hipDeviceSynchronize();
    std::fprintf(stderr, "[sb] %s lane=%u -> %s\n", what, lane, hipGetErrorString(st));
  };
  std::vector<GlimmerDflashDraftBackend::PendingProposal> proposals;
  proposals.reserve(count);
  // Drafting costs by the row, so the lanes share one 32-row pass.
  const std::uint32_t width = std::max(1U, 32U / count - 1U);
  for (const Lane& ln : lanes)
    proposals.push_back({.backend = ln.dflash,
                         .anchor = ln.pending,
                         .position = ln.L,
                         .max_tokens = std::min(ln.limit, width)});
  if (!GlimmerDflashDraftBackend::ProposePending(proposals))
    return fail("glimmer draft failed");
  std::vector<std::vector<float>> reach(count);
  for (std::uint32_t i = 0; i < count; ++i)
    reach[i] = std::move(proposals[i].reach);
  const auto& verify_costs = items[0].session->model_->verify_costs_;
  const auto keep = speculative::PlanDrafts(
      reach, 0, kMaxVerify, [&](std::size_t rows) {
        return static_cast<float>(
            verify_costs.EstimateVerifyMs(rows, VerifyMs(rows)));
      });
  std::vector<SyncedLedger::Surgery> surgeries;
  surgeries.reserve(count);
  for (std::uint32_t i = 0; i < count; ++i) {
    auto& it = items[i];
    auto& ln = lanes[i];
    surgeries.emplace_back(it.session->impl_->synced_);
    ln.k = static_cast<std::uint32_t>(keep[i]);
    ln.dflash->KeepProposed(ln.k);
    ln.drafts = std::move(proposals[i].tokens);
    ln.vtoks.reserve(ln.k + 1);
    ln.vtoks.push_back(ln.pending);
    ln.vtoks.insert(ln.vtoks.end(), ln.drafts.begin(),
                    ln.drafts.begin() + ln.k);
    ln.tap_rows.assign(ln.taps.size(), {});
    ln.sink.layers = ln.taps;
    Lane* lp = &ln;
    ln.sink.fn = [lp](std::uint32_t il, const float* d_rows, std::uint32_t n, std::uint32_t) {
      for (std::size_t s = 0; s < lp->taps.size(); ++s) {
        if (lp->taps[s] == il) {
          lp->tap_rows[s].assign(static_cast<std::size_t>(n) * lp->hidden, 0.0F);
          (void)hipMemcpy(lp->tap_rows[s].data(), d_rows, static_cast<std::size_t>(n) * lp->hidden * sizeof(float),
                          hipMemcpyDeviceToHost);
        }
      }
    };
  }
  std::vector<VerifyItem> vitems(count);
  for (std::uint32_t i = 0; i < count; ++i) vitems[i] = {items[i].session, lanes[i].vtoks, &lanes[i].sink};
  std::vector<std::vector<std::int32_t>> vbest;
  std::vector<std::uint32_t> row_offset;
  stage("pre-verify", 99);
  const auto tp1 = std::chrono::steady_clock::now();
  if (!VerifyBatch(vitems, vbest, row_offset, error_msg)) return false;
  stage("verify", 99);
  const auto tp2 = std::chrono::steady_clock::now();
  {
    std::size_t vrows = 0;
    for (const auto& vi : vitems)
      vrows += vi.tokens.size();
    const double vms =
        std::chrono::duration<double, std::milli>(tp2 - tp1).count();
    items[0].session->model_->verify_costs_.ObserveVerifyMs(
        vrows, vms, VerifyMs(vrows));
  }
  auto& i0 = *items[0].session->impl_;
  const std::size_t vocab = i0.host_logits.size();
  hipStream_t stream = 0;
  for (std::uint32_t i = 0; i < count; ++i) {
    auto& it = items[i];
    auto& ln = lanes[i];
    auto& impl = *it.session->impl_;
    const auto [accepted, bonus] = AcceptDrafts(
        std::span(ln.drafts).first(ln.k), vbest[i],
        i0.verify_logits + static_cast<std::size_t>(row_offset[i]) * vocab,
        vocab, it.selector);
    impl.last_round_logprobs.clear();
    it.out->clear();
    for (std::uint32_t t = 0; t < accepted; ++t)
      it.out->push_back(static_cast<std::int32_t>(ln.drafts[t]));
    it.out->push_back(bonus);
    impl.length = ln.L + accepted + 1;
    {
      std::vector<std::int32_t> accepted_ids;
      accepted_ids.reserve(accepted);
      for (std::uint32_t t = 0; t < accepted; ++t)
        accepted_ids.push_back(static_cast<std::int32_t>(ln.drafts[t]));
      surgeries[i].Commit(it.committed, accepted_ids);
    }
    (void)hipMemcpyAsync(impl.logits, i0.verify_logits + static_cast<std::size_t>(row_offset[i] + accepted) * vocab,
                         vocab * sizeof(float), hipMemcpyDeviceToDevice, stream);
    (void)hipMemcpyAsync(impl.host_logits.data(), impl.logits, vocab * sizeof(float), hipMemcpyDeviceToHost, stream);
    (void)hipStreamSynchronize(0);
    std::vector<std::int32_t> commit_toks;
    commit_toks.reserve(accepted + 1);
    commit_toks.push_back(ln.pending);
    for (std::uint32_t t = 0; t < accepted; ++t)
      commit_toks.push_back(static_cast<std::int32_t>(ln.drafts[t]));
    std::vector<float> commit_feats;
    commit_feats.reserve(static_cast<std::size_t>(accepted + 1) * ln.feat_width);
    for (std::uint32_t j = 0; j <= accepted; ++j)
      for (std::size_t s = 0; s < ln.taps.size(); ++s) {
        const float* row = ln.tap_rows[s].data() + static_cast<std::size_t>(j) * ln.hidden;
        commit_feats.insert(commit_feats.end(), row, row + ln.hidden);
      }
    std::vector<tokenization::TokenId> ids(commit_toks.begin(), commit_toks.end());
    speculative::DraftTargetContext ctx;
    ctx.prompt_tokens = ids;
    ctx.prompt_hidden_states = commit_feats;
    ctx.hidden_size = ln.feat_width;
    ctx.first_token = ids[0];
    if (!ln.dflash->AppendTargetContext(ctx, ln.L)) return fail("glimmer draft append failed");
    std::vector<tokenization::TokenId> matched(ln.drafts.begin(),
                                               ln.drafts.begin() + accepted);
    ln.dflash->AcceptFeedback(matched, static_cast<tokenization::TokenId>(bonus));
    stage("commit", i);
  }
  if (prof) {
    const auto ms = [](auto a, auto b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::size_t rows = 0, emitted = 0;
    for (std::uint32_t i = 0; i < count; ++i) {
      rows += lanes[i].vtoks.size();
      emitted += items[i].out->size();
    }
    std::fprintf(stderr,
                 "[spec-batch] lanes=%u rows=%zu tokens=%zu propose=%.1f ms "
                 "verify=%.1f ms commit=%.1f ms\n",
                 count, rows, emitted, ms(tp0, tp1), ms(tp1, tp2),
                 ms(tp2, std::chrono::steady_clock::now()));
  }
  return true;
}

bool Session::Sync(std::span<const std::int32_t> prompt, std::string* error_msg,
                   TapSink* tap, SyncControl* control) {
  if (control != nullptr)
    control->synced = prompt.size();
  impl_->marks.clear();
  if (prompt.size() > impl_->capacity) {
    if (error_msg != nullptr)
      *error_msg = "prompt exceeds glimmer KV capacity";
    return false;
  }
  // Incremental prefix: when the new prompt extends the previously synced
  // prefix, KV rows [0, synced) are intact (Evaluate only appends past
  // them) and only the delta is forwarded. Anything else falls back to a
  // full resync from 0. This turns append-only multi-turn growth from O(n^2)
  // replays into O(n) prefix + delta.
  std::size_t start = 0;
  const auto prev = impl_->synced_.Tokens();
  // Length must match the synced prefix exactly: tokens evaluated past
  // it leave a stale tail that a zero-length delta would never refresh
  // (stale length and last-row logits), so any drift forces resync.
  // When the ledger is intact but diverges from the new prompt partway
  // (a retained frontier snapshot carries model-generated tokens whose
  // rendered form in the next turn differs), KV rows [0, common) are
  // still valid: truncate there and forward only the delta instead of
  // resyncing the whole prompt (~20 s at 10K tokens).
  if (!prev.empty() && impl_->synced_.ValidFor(impl_->length)) {
    const std::size_t lim = std::min(prev.size(), prompt.size());
    std::size_t common = 0;
    while (common < lim && prev[common] == prompt[common]) ++common;
    if (common == prompt.size() && common == prev.size()) {
      start = common;  // identical prompt: nothing to forward, logits stand
    } else if (common > 0 && common < prompt.size()) {
      start = common;
      impl_->length = common;  // rows past common are overwritten below
    } else {
      impl_->length = 0;
    }
  } else {
    impl_->length = 0;
  }
  // Even split into ceil(n / kMaxChunk) chunks: a short tail chunk would pay a
  // whole-model weight dequantize for a handful of tokens (and fall under the
  // tiled GEMM's 256-token floor). Per-token results do not depend on how the
  // prompt is chunked. Logits of the marked prefixes inside rows [off, off +
  // len) of `rows`, the residual stream after the last layer.
  const auto record_marks = [&](float* rows, std::size_t off, std::size_t len) {
    if (control == nullptr)
      return;
    auto& impl = *impl_;
    const std::size_t hidden = model_->weights_->config.hidden_size;
    for (const std::size_t mark : control->marks) {
      if (mark <= off || mark > off + len || mark == prompt.size())
        continue;
      float* const saved =
          std::exchange(impl.hidden, rows + (mark - 1 - off) * hidden);
      ForwardFinish(*this, 1, static_cast<std::uint32_t>(mark - 1), 0,
                    /*all_logits=*/false);
      (void)hipStreamSynchronize(0);
      impl.hidden = saved;
      impl.marks.emplace_back(static_cast<std::uint32_t>(mark),
                              impl.host_logits);
    }
  };
  const std::size_t total_tokens = prompt.size() - start;
  const std::size_t n_chunks = (total_tokens + kMaxChunk - 1) / kMaxChunk;
  if (total_tokens >= kMinSegmentRows && impl_->predq_arena != nullptr &&
      impl_->hidden_all != nullptr &&
      std::getenv("GLIMMER_NO_LAYER_MAJOR") == nullptr) {
    // Layer-major prefill: every layer's weights are dequantized once and all
    // chunks of a segment run through the layer before the next one starts
    // (chunk-major re-dequantized the whole model for every chunk). The
    // segment's residual stream lives in hidden_all; the layer code sees one
    // chunk's slice through impl.hidden.
    auto& impl = *impl_;
    const auto& w = *model_->weights_;
    const std::uint32_t hidden = w.config.hidden_size;
    hipStream_t stream = 0;
    struct Span { std::size_t off, len; };
    float* const saved_hidden = impl.hidden;
    std::size_t seg_start = start;
    const auto slice = [&](const Span& c) {
      return impl.hidden_all + (c.off - seg_start) * hidden;
    };
    const auto set_pos = [&](std::size_t off) {
      if (model_->options_.kv_cache_quant == "q8") {
        const std::uint32_t sp = static_cast<std::uint32_t>(off);
        (void)hipMemcpyAsync(impl.d_pos, &sp, sizeof(sp), hipMemcpyHostToDevice, stream);
      }
    };
    Span last{};
    std::size_t last_segment = start;
    const std::size_t layers = w.config.num_layers;
    bool finish_early = false;
    double done_rows = 0.0;  // rows x layers finished
    for (std::size_t segments =
             (total_tokens + kSegmentRows - 1) / kSegmentRows;
         seg_start < prompt.size() && !finish_early;
         seg_start = last.off + last.len, --segments) {
      const std::size_t seg_end =
          seg_start +
          TiledPart(prompt.size() - seg_start, segments, kSegmentRows);
      std::vector<Span> chunks;
      for (std::size_t off = seg_start,
                       left = (seg_end - seg_start + kMaxChunk - 1) / kMaxChunk;
           off < seg_end; --left) {
        const std::size_t len = TiledPart(seg_end - off, left, kMaxChunk);
        chunks.push_back({off, len});
        off += len;
      }
      last_segment = seg_start;
      for (const Span& c : chunks) {
        std::vector<std::int32_t> host_tokens(prompt.begin() + c.off,
                                              prompt.begin() + c.off + c.len);
        (void)hipMemcpy(impl.d_tokens, host_tokens.data(),
                        host_tokens.size() * sizeof(std::int32_t),
                        hipMemcpyHostToDevice);
        const std::uint32_t n = static_cast<std::uint32_t>(c.len);
        kernels::Embed(w.token_embd.device, w.token_embd.type, impl.d_tokens,
                       slice(c), n, hidden, stream);
        if (!impl.input_rows.empty())
          ApplyInputRows(impl.input_rows, slice(c), c.off, n, hidden, stream);
        kernels::RmsNormPlain(slice(c), slice(c), n, hidden, w.config.rms_eps,
                              stream);
      }
      for (std::uint32_t il = 0; il < w.config.num_layers; ++il) {
        const auto& l = w.layers[il];
        impl.predq.count = 0;
        __half* cursor = impl.predq_arena;
        for (const TensorRef* t : {&l.wq, &l.wk, &l.wv, &l.gate, &l.wo,
                                   &l.ffn_gate, &l.ffn_up, &l.ffn_down}) {
          if (t->empty() || t->type == core::GgmlType::kQ8_0 ||
              t->type == core::GgmlType::kF16 ||
              t->rows % core::compute::gemm::kTiledRows != 0 ||
              t->cols % 32 != 0)
            continue;
          const void* dev = t->device != nullptr ? t->device : t->data;
          (void)core::compute::gemm::PreDequantAdd(impl.predq, cursor, dev,
                                                   static_cast<int>(t->type),
                                                   t->rows, t->cols, stream);
        }
        for (std::size_t at = 0; at < chunks.size(); ++at) {
          const Span c = chunks[at];
          if (control != nullptr && control->poll && !finish_early) {
            (void)hipStreamSynchronize(stream);
            if (control->poll(done_rows / (static_cast<double>(total_tokens) *
                                           static_cast<double>(layers)))) {
              // Work already spent on later chunks is lost, so keep as many as
              // fit the time one chunk takes.
              finish_early = true;
              chunks.resize(std::clamp<std::size_t>(layers / (layers - il), 1,
                                                    chunks.size()));
              if (at >= chunks.size())
                break;
            }
          }
          const std::uint32_t n = static_cast<std::uint32_t>(c.len);
          impl.hidden = slice(c);
          set_pos(c.off);
          ForwardLayerPre(*this, il, n, static_cast<std::uint32_t>(c.off),
                          stream);
          ForwardLayerAttn(*this, il, n, static_cast<std::uint32_t>(c.off),
                           stream,
                           /*try_unified=*/UnifiedBatchEnabled());
          ForwardLayerPost(*this, il, n, static_cast<std::uint32_t>(c.off),
                           stream, tap);
          done_rows += static_cast<double>(n);
        }
      }
      last = chunks.back();
      record_marks(impl.hidden_all, seg_start, last.off + last.len - seg_start);
    }
    impl.predq.count = 0;
    seg_start = last_segment;
    impl.hidden = slice(last);
    set_pos(last.off);
    ForwardFinish(*this, static_cast<std::uint32_t>(last.len), static_cast<std::uint32_t>(last.off), stream,
                  /*all_logits=*/false);
    impl.hidden = saved_hidden;
    const std::size_t synced = last.off + last.len;
    if (control != nullptr)
      control->synced = synced;
    prompt = prompt.first(synced);
  } else {
    std::size_t chunks_left = n_chunks;
    for (std::size_t off = start; off < prompt.size(); --chunks_left) {
      const std::size_t len = (prompt.size() - off + chunks_left - 1) / chunks_left;
      if (!Forward(prompt.subspan(off, len), static_cast<std::uint32_t>(off),
                   error_msg, /*all_logits=*/false, tap))
        return false;
      if (control != nullptr && !control->marks.empty()) {
        record_marks(impl_->hidden, off, len);
        // The marks reuse the logits and the length of this chunk's own
        // frontier: put them back.
        if (!impl_->marks.empty() && off + len == prompt.size())
          ForwardFinish(*this, static_cast<std::uint32_t>(len),
                        static_cast<std::uint32_t>(off), 0);
      }
      off += len;
    }
  }
  impl_->synced_.Rebuild(prompt);
  (void)hipStreamSynchronize(0);
  return true;
}

bool Session::Evaluate(std::int32_t token, std::string* error_msg) {
  const std::uint32_t length_before = impl_->length;
  if (!Forward({&token, 1}, impl_->length, error_msg)) return false;
  impl_->synced_.AppendIfSynced(
      length_before, std::span<const std::int32_t>(&token, 1));
  return true;
}

std::span<const float> Session::Logits() const noexcept {
  return impl_->host_logits;
}

std::uint32_t Session::Length() const noexcept { return impl_->length; }

std::span<const std::int32_t> Session::SyncedTokens() const noexcept { return impl_->synced_.Tokens(); }

void Session::TruncateTo(std::uint32_t n) noexcept {
  if (n >= impl_->length) return;
  impl_->length = n;
  // Rows [0, n) keep their tokens; shrink the ledger with the length
  // instead of dropping it (dropping forced the next Sync to resync
  // the whole prompt on retained-lane continuation).
  impl_->synced_.TruncateTo(n);
}

void Session::SetInputRows(std::span<const InputRows> rows, const std::string& key) {
  auto& impl = *impl_;
  if (key != impl.rows_key) {
    impl.synced_.Reset();
    impl.length = 0;
    impl.rows_key = key;
  }
  impl.input_rows.assign(rows.begin(), rows.end());
}

const std::vector<sampling::TokenLogprobs>& Session::LastRoundLogprobs()
    const noexcept {
  return impl_->last_round_logprobs;
}

void Session::SetRoundLogprobs(std::optional<std::uint32_t> count) {
  impl_->round_logprobs = count;
}

namespace {

constexpr std::uint32_t kSnapshotMagic = 0x4E4D4C47u;  // "GLMN"
constexpr std::uint32_t kSnapshotVersion = 1;
struct SnapshotHeader {
  std::uint32_t magic, version, length, blocked, layers, row_bytes, vocab, synced;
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

std::uint32_t SnapKvRowBytesSide(const Config& c, bool blocked, bool is_4bit) {
  return blocked ? (c.head_dim / 32) * (is_4bit ? 18U : 34U) * c.num_kv_heads
                 : static_cast<std::uint32_t>(c.num_kv_heads * c.head_dim * sizeof(__half));
}

bool SnapFail(std::string* error_msg, const char* what) {
  if (error_msg != nullptr) *error_msg = what;
  return false;
}

}  // namespace

std::size_t Session::SnapshotBytesFor(std::size_t length) const noexcept {
  const auto& c = model_->weights_->config;
  const bool blocked = model_->options_.kv_cache_quant == "q8";
  const std::uint32_t rb_k = SnapKvRowBytesSide(c, blocked, model_->options_.kv_key_4bit.value_or(false));
  const std::uint32_t rb_v = SnapKvRowBytesSide(c, blocked, model_->options_.kv_value_4bit.value_or(false));
  return sizeof(SnapshotHeader) + length * sizeof(std::int32_t) +
         impl_->host_logits.size() * sizeof(float) +
         static_cast<std::size_t>(c.num_layers) * length * (rb_k + rb_v);
}

std::size_t Session::SnapshotPayloadBytes(std::uint32_t length) const noexcept {
  const auto& impl = *impl_;
  if (impl.length == 0 || impl.host_logits.empty() ||
      !impl.synced_.ValidFor(impl.length))
    return 0;
  if (length == 0)
    length = impl.length;
  return length <= impl.length && impl.LogitsAt(length) != nullptr
             ? SnapshotBytesFor(length)
             : 0;
}

bool Session::WriteSnapshot(std::span<std::uint8_t> destination,
                            std::string* error_msg,
                            std::uint32_t length) const {
  const auto& impl = *impl_;
  const std::size_t total = SnapshotPayloadBytes(length);
  if (total == 0) return SnapFail(error_msg, "glimmer session has no snapshotable state");
  if (destination.size() != total) return SnapFail(error_msg, "glimmer snapshot destination has the wrong size");
  if (length == 0)
    length = impl.length;
  const std::vector<float>& logits = *impl.LogitsAt(length);
  const auto& c = model_->weights_->config;
  const bool blocked = model_->options_.kv_cache_quant == "q8";
  const std::uint32_t rb_k = SnapKvRowBytesSide(c, blocked, model_->options_.kv_key_4bit.value_or(false));
  const std::uint32_t rb_v = SnapKvRowBytesSide(c, blocked, model_->options_.kv_value_4bit.value_or(false));
  const SnapshotHeader header{kSnapshotMagic,
                              kSnapshotVersion,
                              length,
                              SnapKvTag(model_->options_),
                              c.num_layers,
                              rb_k,
                              static_cast<std::uint32_t>(logits.size()),
                              length};
  std::uint8_t* out = destination.data();
  std::memcpy(out, &header, sizeof(header));
  out += sizeof(header);
  std::memcpy(out, impl.synced_.Tokens().data(), length * sizeof(std::int32_t));
  out += length * sizeof(std::int32_t);
  std::memcpy(out, logits.data(), logits.size() * sizeof(float));
  out += logits.size() * sizeof(float);
  const std::size_t bytes_k = static_cast<std::size_t>(length) * rb_k;
  const std::size_t bytes_v = static_cast<std::size_t>(length) * rb_v;
  hip::PinnedCopier copier;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const void* k = blocked ? static_cast<const void*>(impl.buffers.kv_bk[il]) : static_cast<const void*>(impl.buffers.kv_k[il]);
    const void* v = blocked ? static_cast<const void*>(impl.buffers.kv_bv[il]) : static_cast<const void*>(impl.buffers.kv_v[il]);
    if (copier.ToHost(out, k, bytes_k) != hipSuccess)
      return SnapFail(error_msg, "glimmer snapshot K copy failed");
    out += bytes_k;
    if (copier.ToHost(out, v, bytes_v) != hipSuccess)
      return SnapFail(error_msg, "glimmer snapshot V copy failed");
    out += bytes_v;
  }
  return true;
}

bool Session::RestoreFromPayload(std::span<const std::uint8_t> payload, std::string* error_msg) {
  auto& impl = *impl_;
  const auto& c = model_->weights_->config;
  const bool blocked = model_->options_.kv_cache_quant == "q8";
  const std::uint32_t tag = SnapKvTag(model_->options_);
  const std::uint32_t rb_k = SnapKvRowBytesSide(c, blocked, model_->options_.kv_key_4bit.value_or(false));
  const std::uint32_t rb_v = SnapKvRowBytesSide(c, blocked, model_->options_.kv_value_4bit.value_or(false));
  SnapshotHeader h{};
  if (payload.size() < sizeof(h)) return SnapFail(error_msg, "glimmer snapshot payload is truncated");
  std::memcpy(&h, payload.data(), sizeof(h));
  if (h.magic != kSnapshotMagic || h.version != kSnapshotVersion) return SnapFail(error_msg, "glimmer snapshot has a bad header");
  if (h.blocked != tag || h.layers != c.num_layers || h.row_bytes != rb_k)
    return SnapFail(error_msg, "glimmer snapshot does not match this model or KV format");
  if (h.length == 0 || h.length > model_->options_.max_context || h.vocab != c.vocab_size || h.synced != h.length)
    return SnapFail(error_msg, "glimmer snapshot length or vocabulary is out of range");
  const std::size_t bytes_k = static_cast<std::size_t>(h.length) * rb_k;
  const std::size_t bytes_v = static_cast<std::size_t>(h.length) * rb_v;
  const std::size_t expected = sizeof(h) + static_cast<std::size_t>(h.synced) * sizeof(std::int32_t) +
                               static_cast<std::size_t>(h.vocab) * sizeof(float) +
                               static_cast<std::size_t>(c.num_layers) * (bytes_k + bytes_v);
  if (payload.size() != expected) return SnapFail(error_msg, "glimmer snapshot payload has the wrong size");
  const std::uint8_t* in = payload.data() + sizeof(h);
  std::vector<std::int32_t> synced(h.synced);
  std::memcpy(synced.data(), in, synced.size() * sizeof(std::int32_t));
  in += synced.size() * sizeof(std::int32_t);
  std::vector<float> logits(h.vocab);
  std::memcpy(logits.data(), in, logits.size() * sizeof(float));
  in += logits.size() * sizeof(float);
  // Invalidate first: a failed copy must not leave a session that looks valid at its old length.
  impl.length = 0;
  impl.synced_.Invalidate();
  hip::PinnedCopier copier;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    void* k = blocked ? static_cast<void*>(impl.buffers.kv_bk[il]) : static_cast<void*>(impl.buffers.kv_k[il]);
    void* v = blocked ? static_cast<void*>(impl.buffers.kv_bv[il]) : static_cast<void*>(impl.buffers.kv_v[il]);
    if (copier.ToDevice(k, in, bytes_k) != hipSuccess)
      return SnapFail(error_msg, "glimmer restore K copy failed");
    in += bytes_k;
    if (copier.ToDevice(v, in, bytes_v) != hipSuccess)
      return SnapFail(error_msg, "glimmer restore V copy failed");
    in += bytes_v;
  }
  // SampleGreedy reads the device logits; Logits() reads the host copy. Restore both.
  if (copier.ToDevice(impl.logits, logits.data(),
                      logits.size() * sizeof(float)) != hipSuccess)
    return SnapFail(error_msg, "glimmer restore logits copy failed");
  impl.host_logits = std::move(logits);
  impl.synced_.Rebuild(synced);
  impl.length = h.length;
  return true;
}

std::unique_ptr<SessionSnapshot> Session::SaveSnapshot(
    std::string* error_msg, std::uint32_t length) const {
  const std::size_t total = SnapshotPayloadBytes(length);
  if (total == 0) {
    (void)SnapFail(error_msg, "glimmer session has no snapshotable state");
    return nullptr;
  }
  std::unique_ptr<SessionSnapshot> snapshot(new SessionSnapshot());
  snapshot->payload_.resize(total);
  if (!WriteSnapshot(snapshot->payload_, error_msg, length))
    return nullptr;
  snapshot->length_ = length != 0 ? length : impl_->length;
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
  if (getenv("GLIMMER_DUMP_TOPK") != nullptr) {
    const auto& hl = impl.host_logits;
    std::vector<std::uint32_t> idx(hl.size());
    for (std::uint32_t i = 0; i < idx.size(); ++i) idx[i] = i;
    std::partial_sort(idx.begin(), idx.begin() + 20, idx.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                        return hl[a] > hl[b];
                      });
    std::fprintf(stderr, "[glimmer] topk:");
    for (int k = 0; k < 20; ++k)
      std::fprintf(stderr, " %u:%.3f", idx[k], hl[idx[k]]);
    std::fprintf(stderr, " greedy=%d\n", tok);
  }
  return tok;
}

}  // namespace mbufo::models::glimmer
