// DFlash draft runtime (muse-glimmer companion draft, e.g. dflash-kquant):
// a block-diffusion feature draft. A depth-pruned dense decoder (5 layers,
// same width/dim as the target) consumes FUSED TARGET hidden states and
// predicts with the TARGET's output head. Weights are F32 device mirrors
// (dequantized once at load); KV lives on the shared blocked-Q8 grid
// (core blocked_kv); no F16 mirror.
#include "src/models/glimmer/draft_engine.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "src/core/compute/attention/attention_dispatcher.hpp"
#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/core/compute/attention/blocked_splitk.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/compute/gemm/predequant.hpp"
#include "src/models/glimmer/draft_model.hpp"
#include "src/models/glimmer/kernels/kernels.hpp"

namespace mbufo::models::glimmer::draft {
namespace {

/// Block rows, of all lanes, the draft transformer runs at once.
constexpr std::uint32_t kDraftChunk = DraftSession::kMaxBlockRows;
/// Rows of prompt features encoded at once.
constexpr std::uint32_t kPrimeChunk = 512;
/// Fewer rows (committed tokens) keep the packed weights: a GEMM tile holds
/// 128.
constexpr std::uint32_t kPrimeMatrixRows = 64;
constexpr std::uint32_t kMaxScoreRows = 32;

// One F32 projection over the shared SmallGemm core (no activation
// staging: the core reads F32 rows directly).
void DraftGemm(const DraftTensorRef& w, const float* x, float* y,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  if (w.type == 12) {  // packed Q4_K: read once for up to 32 rows (single- or
                       // multi-token K-quant kernel)
    for (std::uint32_t done = 0; done < n_tokens; done += 32) {
      const auto st = core::compute::gemm::GemvDecode(
          w.device, w.type, x + static_cast<std::size_t>(done) * k,
          y + static_cast<std::size_t>(done) * m,
          std::min(32U, n_tokens - done), m, k, nullptr, 0, stream);
      if (st != core::quant::Status::kOk) {
        std::fprintf(
            stderr,
            "[glimmer draft] GemvDecode failed (%ux%u, n=%u, status %d)\n", m,
            k, n_tokens, static_cast<int>(st));
        std::abort();
      }
    }
    return;
  }
  if (w.type == 14) {  // packed Q6_K: multi-token WMMA kernel, groups of <= 32 tokens (each group reads the matrix once)
    constexpr std::uint32_t kMaxGroup = static_cast<std::uint32_t>(core::compute::gemm::kQuantGemvMultiMaxTokens);
    const std::uint32_t groups = (n_tokens + kMaxGroup - 1) / kMaxGroup;
    const std::uint32_t per = (n_tokens + groups - 1) / groups;
    for (std::uint32_t done = 0; done < n_tokens; done += per) {
      const std::uint32_t cnt = std::min(per, n_tokens - done);
      if (!core::compute::gemm::QuantGemvMulti(w.device, w.type, x + static_cast<std::size_t>(done) * k,
                                               y + static_cast<std::size_t>(done) * m, cnt, m, k, stream)) {
        std::fprintf(stderr, "[glimmer draft] QuantGemvMulti(Q6_K) refused (%ux%u, n=%u)\n", m, k, cnt);
        std::abort();
      }
    }
    return;
  }
  core::compute::gemm::fn_compat::SmallGemm(w.device, w.type, x, y, n_tokens, m, k, stream);
}

/// First row a block ending at row `last` attends (aligned down to 4 rows).
std::uint32_t WindowStart(std::uint32_t last, std::uint32_t window) {
  return window != 0 && last + 1 > window ? (last + 1 - window) & ~3U : 0;
}

/// One priming projection. `x16` holds `x` as F16 when `tiled` is used.
void PrimeGemm(const DraftTensorRef& w, const __half* tiled, const float* x,
               const __half* x16, float* y, std::uint32_t n, std::uint32_t m,
               std::uint32_t k, hipStream_t stream) {
  if (tiled != nullptr && n >= kPrimeMatrixRows &&
      core::compute::gemm::TiledF16Gemm(tiled, x16, y, n, m, k, stream))
    return;
  DraftGemm(w, x, y, n, m, k, stream);
}

struct DraftSessionBuffers {
  std::vector<void*> allocations;
  // Blocked-Q8 KV caches, indexed by draft layer.
  std::vector<std::uint8_t*> kv_bk;
  std::vector<std::uint8_t*> kv_bv;
  std::uint32_t kv_row_bytes{0};

  template <typename T>
  T* Alloc(std::size_t count, std::string* error) {
    void* p = nullptr;
    if (hipMalloc(&p, count * sizeof(T)) != hipSuccess || p == nullptr) {
      if (error != nullptr && error->empty())
        *error = "glimmer draft session allocation failed";
      return nullptr;
    }
    allocations.push_back(p);
    return static_cast<T*>(p);
  }

  ~DraftSessionBuffers() {
    for (void* p : allocations) {
      (void)hipFree(p);
    }
  }
};

}  // namespace

struct DraftSession::Impl {
  DraftSessionBuffers buffers;
  float* feat{nullptr};  ///< [chunk][5h] uploaded target features (device)
  __half* prime_x16{nullptr};  ///< [chunk][5h] F16 input of a priming GEMM
  float* fused{nullptr};  ///< [chunk][h] fused rows (device staging)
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
  float* score_logits{nullptr};      ///< [kMaxScoreRows][vocab] multi-row head scores
  std::int32_t* score_out{nullptr};  ///< [kMaxScoreRows] device argmax per scored row
  std::uint32_t* d_pos{nullptr};
  std::uint32_t* d_pos_win{nullptr};  ///< last visible row, in the window
  std::int32_t* d_tok{nullptr};  ///< [chunk] staged block token ids (device)
  float* splitk_partials{nullptr};
  core::compute::gemm::ArgmaxCandidate* argmax_scratch{nullptr};
  void* preq{nullptr};  ///< Q8_1 activations for narrow lm_head decode
  std::size_t preq_bytes{0};
  std::int32_t* argmax_out{nullptr};
  std::uint32_t capacity{0};
  std::uint32_t length{0};
  std::uint32_t feat_width{0};  ///< n_taps * hidden
  std::vector<float> host_logits;
  // DFlash2 scratch (sized 1 for DFlash1 artifacts).
  float* dyn{nullptr};        ///< [chunk][2 * kernel * groups] per-token tap coefficients
  float* conv_buf{nullptr};   ///< [chunk][hidden] conv output (never aliases its input)
  std::int32_t* topk_ids{nullptr};  ///< [kMaxScoreRows][top_k]
  float* topk_vals{nullptr};        ///< [kMaxScoreRows][top_k]
  std::int32_t* topk_tmp_ids{nullptr};  ///< [kMaxScoreRows][64 splits][top_k]
  float* topk_tmp_vals{nullptr};
  core::compute::gemm::TopKCandidate* topk_scratch{nullptr};
  float* gate_buf{nullptr};         ///< [kMaxScoreRows][rank]
  float* lattice{nullptr};          ///< [chunk][top_k + top_k^2]
  std::vector<float> host_lattice;

  [[nodiscard]] bool Ensure(const DraftConfig& c, std::uint32_t capacity,
                            std::uint32_t vocab, std::string* error) {
    this->capacity = capacity;
    this->feat_width =
        static_cast<std::uint32_t>(c.target_layer_ids.size()) * c.hidden_size;
    const std::uint32_t hidden_dim = c.hidden_size;
    const std::uint32_t qdim = c.num_heads * c.head_dim;
    const std::uint32_t kvdim = c.num_kv_heads * c.head_dim;
    const std::size_t chunk = kDraftChunk;
    const std::size_t prime = kPrimeChunk;
    feat = buffers.Alloc<float>(prime * feat_width, error);
    prime_x16 = buffers.Alloc<__half>(prime * feat_width, error);
    fused = buffers.Alloc<float>(prime * hidden_dim, error);
    hidden = buffers.Alloc<float>(chunk * hidden_dim, error);
    normed = buffers.Alloc<float>(chunk * hidden_dim, error);
    qbuf = buffers.Alloc<float>(chunk * qdim, error);
    kbuf = buffers.Alloc<float>(prime * kvdim, error);
    vbuf = buffers.Alloc<float>(prime * kvdim, error);
    attn_out = buffers.Alloc<float>(chunk * qdim, error);
    gate_out = buffers.Alloc<float>(chunk * c.intermediate_size, error);
    up_out = buffers.Alloc<float>(chunk * c.intermediate_size, error);
    ffn_out = buffers.Alloc<float>(chunk * hidden_dim, error);
    logits = buffers.Alloc<float>(vocab, error);
    score_logits = buffers.Alloc<float>(static_cast<std::size_t>(kMaxScoreRows) * vocab, error);
    score_out = buffers.Alloc<std::int32_t>(kMaxScoreRows, error);
    d_pos = buffers.Alloc<std::uint32_t>(1, error);
    d_pos_win = buffers.Alloc<std::uint32_t>(1, error);
    d_tok = buffers.Alloc<std::int32_t>(chunk, error);
    splitk_partials = buffers.Alloc<float>(
        core::compute::blocked_splitk::
            AttentionBlockedSplitKScratchBytes() /
            sizeof(float),
        error);
    argmax_scratch = buffers.Alloc<core::compute::gemm::ArgmaxCandidate>(
        core::compute::gemm::kArgmaxParts, error);
    argmax_out = buffers.Alloc<std::int32_t>(1, error);
    preq_bytes =
        core::compute::gemm::NarrowQ80PrequantBytes(kMaxScoreRows, hidden_dim);
    preq = buffers.Alloc<std::uint8_t>(preq_bytes, error);
    host_logits.assign(vocab, 0.0f);
    const std::size_t proj = std::max<std::size_t>(c.conv_projected(), 1);
    const std::size_t top_k = std::max<std::size_t>(c.selector_top_k, 1);
    const std::size_t rank = std::max<std::size_t>(c.selector_rank, 1);
    dyn = buffers.Alloc<float>(chunk * proj, error);
    conv_buf = buffers.Alloc<float>(chunk * hidden_dim, error);
    topk_ids = buffers.Alloc<std::int32_t>(kMaxScoreRows * top_k, error);
    topk_vals = buffers.Alloc<float>(kMaxScoreRows * top_k, error);
    topk_tmp_ids = buffers.Alloc<std::int32_t>(kMaxScoreRows * 64 * top_k, error);
    topk_tmp_vals = buffers.Alloc<float>(kMaxScoreRows * 64 * top_k, error);
    if (top_k == 16) {
      topk_scratch = buffers.Alloc<core::compute::gemm::TopKCandidate>(
          kMaxScoreRows * core::compute::gemm::kTopKMaxParts * 16, error);
    }
    gate_buf = buffers.Alloc<float>(kMaxScoreRows * rank, error);
    lattice = buffers.Alloc<float>(chunk * (top_k + top_k * top_k), error);
    host_lattice.assign(chunk * (top_k + top_k * top_k), 0.0f);
    return dyn != nullptr && conv_buf != nullptr && topk_ids != nullptr &&
           topk_vals != nullptr && topk_tmp_ids != nullptr &&
           topk_tmp_vals != nullptr && (top_k != 16 || topk_scratch != nullptr) &&
           gate_buf != nullptr &&
           lattice != nullptr && feat != nullptr && prime_x16 != nullptr &&
           fused != nullptr && hidden != nullptr && normed != nullptr &&
           qbuf != nullptr && kbuf != nullptr && vbuf != nullptr &&
           attn_out != nullptr && gate_out != nullptr && up_out != nullptr &&
           ffn_out != nullptr && logits != nullptr && score_logits != nullptr &&
           score_out != nullptr && d_pos != nullptr && d_pos_win != nullptr &&
           d_tok != nullptr && splitk_partials != nullptr &&
           argmax_scratch != nullptr && argmax_out != nullptr &&
           preq != nullptr;
  }
};

DraftModel::~DraftModel() {
  for (void* p : device_allocations_) {
    (void)hipFree(p);
  }
}

std::shared_ptr<DraftModel> DraftModel::Load(
    const std::string& model_path, const DraftModelOptions& options,
    const std::vector<std::uint32_t>& target_layer_ids,
    std::string* error_msg) {
  std::string load_error;
  auto reader_owner = core::GgufReader::OpenFile(model_path, &load_error);
  if (reader_owner == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "Failed to open dflash GGUF: " + load_error;
    return nullptr;
  }
  std::shared_ptr<core::GgufReader> reader(std::move(reader_owner));
  std::vector<void*> owned;
  auto weights = DraftModelWeights::Bind(*reader, owned, &load_error);
  if (!weights.has_value()) {
    if (error_msg != nullptr)
      *error_msg = "Failed to bind dflash weights: " + load_error;
    return nullptr;
  }
  if (weights->config.head_dim != 128) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft runtime supports head_dim 128 only";
    return nullptr;
  }
  if (!target_layer_ids.empty() &&
      target_layer_ids != weights->config.target_layer_ids) {
    if (error_msg != nullptr)
      *error_msg = "dflash target_layer_ids mismatch";
    return nullptr;
  }
  auto model_owner = std::shared_ptr<DraftModel>(new DraftModel());
  model_owner->options_ = options;
  model_owner->reader_ = std::move(reader);
  model_owner->weights_ =
      std::make_unique<DraftModelWeights>(std::move(*weights));
  model_owner->device_allocations_ = std::move(owned);
  // Priming runs every prompt's window through these weights, so they stay
  // dequantized for the matrix cores.
  const auto& bound = *model_owner->weights_;
  const std::size_t hidden = bound.config.hidden_size;
  const auto tile = [&](const DraftTensorRef& w, std::size_t rows,
                        std::size_t cols) {
    namespace gemm = core::compute::gemm;
    void* tiled = nullptr;
    if (gemm::PreDequantEligible(rows, cols) &&
        hipMalloc(&tiled, rows * cols * sizeof(__half)) == hipSuccess) {
      model_owner->device_allocations_.push_back(tiled);
      if (!gemm::DequantRowsF16Tiled(w.device, static_cast<int>(w.type),
                                     static_cast<__half*>(tiled), rows, cols,
                                     0))
        tiled = nullptr;
    }
    model_owner->prime_weights_.push_back(static_cast<const __half*>(tiled));
  };
  tile(bound.fc, hidden, bound.config.target_layer_ids.size() * hidden);
  const std::size_t kvdim =
      static_cast<std::size_t>(bound.config.num_kv_heads) *
      bound.config.head_dim;
  for (const auto& layer : bound.layers) {
    tile(layer.wk, kvdim, hidden);
    tile(layer.wv, kvdim, hidden);
  }
  (void)hipStreamSynchronize(0);
  model_owner->target_layer_ids_ = model_owner->weights_->config.target_layer_ids;
  return model_owner;
}

std::uint32_t DraftModel::HiddenSize() const noexcept {
  return weights_ != nullptr ? weights_->config.hidden_size : 0;
}

std::uint32_t DraftModel::SlidingWindow() const noexcept {
  return weights_->config.sliding_window;
}

bool DraftModel::IsDflash2() const noexcept {
  return weights_ != nullptr && weights_->config.dflash2();
}

std::uint32_t DraftModel::BlockSize() const noexcept {
  return weights_ != nullptr ? weights_->config.block_size : 0;
}

std::uint32_t DraftModel::MaskTokenId() const noexcept {
  return weights_ != nullptr ? weights_->config.mask_token_id : 0;
}

DraftSession::DraftSession(std::shared_ptr<DraftModel> model)
    : model_(std::move(model)), impl_(std::make_unique<Impl>()) {}

DraftSession::~DraftSession() = default;

std::unique_ptr<DraftSession> DraftModel::CreateSession(
    std::string* error_msg) {
  if (std::getenv("GLIMMER_DRAFT_DUMP") != nullptr) {
    const auto& ww = weights_->config;
    (void)ww;
    const auto& layers = weights_->layers;
    std::fprintf(stderr, "[draft] wq head vals:");
    for (std::uint32_t il = 0; il < layers.size(); ++il) {
      float h[4] = {0, 0, 0, 0};
      (void)hipMemcpy(h, layers[il].wq.device, sizeof(h),
                      hipMemcpyDeviceToHost);
      std::fprintf(stderr, " L%u=%.5f", il, h[0]);
    }
    std::fprintf(stderr, "\n");
  }
  if (target_head_.output.empty() || target_head_.vocab_size == 0) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft target head is not bound";
    return nullptr;
  }
  if (target_embed_.device == nullptr) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft target embedding is not bound";
    return nullptr;
  }
  auto session = std::unique_ptr<DraftSession>(new DraftSession(
      shared_from_this()));
  std::string error;
  if (!session->impl_->Ensure(session->model_->weights_->config,
                              options_.max_context,
                              target_head_.vocab_size, &error)) {
    if (error_msg != nullptr)
      *error_msg = error;
    return nullptr;
  }
  const auto& c = session->model_->weights_->config;
  auto& impl = *session->impl_;
  impl.buffers.kv_bk.assign(c.num_layers, nullptr);
  impl.buffers.kv_bv.assign(c.num_layers, nullptr);
  // Shared blocked grid: (d/32) blocks of 34 bytes per KV head, packed per
  // row (same convention as the target q8 path).
  impl.buffers.kv_row_bytes =
      (c.head_dim / 32) * 34 * c.num_kv_heads;
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const std::size_t bytes = static_cast<std::size_t>(
                                  options_.max_context) *
                              impl.buffers.kv_row_bytes;
    auto* kb = impl.buffers.Alloc<std::uint8_t>(bytes, &error);
    auto* vb = impl.buffers.Alloc<std::uint8_t>(bytes, &error);
    if (kb == nullptr || vb == nullptr) {
      if (error_msg != nullptr)
        *error_msg = "draft blocked KV cache allocation failed (layer " +
                     std::to_string(il) + ")";
      return nullptr;
    }
    (void)hipMemset(kb, 0, bytes);
    (void)hipMemset(vb, 0, bytes);
    impl.buffers.kv_bk[il] = kb;
    impl.buffers.kv_bv[il] = vb;
  }
  return session;
}

// One diffusion-decoder layer over the staged block rows of every lane. The
// weights are read once for all rows; convolution, rotation and attention run
// per lane. Visibility is full, like the reference non-causal block decode:
// the block's K/V is appended first, then every query reads the lane's prefix
// plus its whole block. QKV/FFN math mirrors the reference token branch
// (pre-attn norm, QK-norm, RoPE, plain residuals, SwiGLU FFN, no post norms).
void DraftSession::ForwardBlockLayer(std::span<BlockLane> lanes,
                                     std::uint32_t il, std::uint32_t n,
                                     hipStream_t stream) {
  namespace blocked = core::compute::blocked_kv;
  namespace splitk = core::compute::blocked_splitk;
  namespace dispatch = core::compute::attention_dispatcher;
  const auto& w = *lanes[0].session->model_->weights_;
  const auto& c = w.config;
  const auto& l = w.layers[il];
  auto& impl = *lanes[0].session->impl_;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t qdim = c.num_heads * d;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  const float score_scale = 1.0F / std::sqrt(static_cast<float>(d));
  const auto row = [](auto* base, std::uint32_t r, std::uint32_t width) {
    return base + static_cast<std::size_t>(r) * width;
  };
  // DFlash2: dynamic short convolution along each lane's block; side 0 before
  // a sublayer, side 1 on its output (same tap coefficients).
  const auto convolve = [&](const float* x, const DraftTensorRef& base,
                            std::uint32_t side) {
    for (const BlockLane& lane : lanes)
      kernels::Dflash2Conv(row(x, lane.row, hidden),
                           row(impl.dyn, lane.row, c.conv_projected()),
                           static_cast<const float*>(base.device),
                           row(impl.conv_buf, lane.row, hidden), lane.count + 1,
                           hidden, c.conv_kernel, c.conv_group, side, stream);
    return static_cast<const float*>(impl.conv_buf);
  };
  const auto sublayer_input = [&](const DraftTensorRef& norm,
                                  const DraftTensorRef& conv_proj,
                                  const DraftTensorRef& conv_base) {
    kernels::RmsNorm(impl.hidden, static_cast<const float*>(norm.device),
                     impl.normed, n, hidden, c.rms_eps, stream);
    if (!c.dflash2())
      return static_cast<const float*>(impl.normed);
    DraftGemm(conv_proj, impl.normed, impl.dyn, n, c.conv_projected(), hidden,
              stream);
    return convolve(impl.normed, conv_base, 0);
  };
  const auto add_output = [&](const DraftTensorRef& conv_base) {
    kernels::ResidualAdd(
        c.dflash2() ? convolve(impl.ffn_out, conv_base, 1) : impl.ffn_out,
        impl.hidden, static_cast<std::size_t>(n) * hidden, stream);
  };

  const float* in =
      sublayer_input(l.attn_norm, l.attn_conv_proj, l.attn_conv_base);
  DraftGemm(l.wq, in, impl.qbuf, n, qdim, hidden, stream);
  DraftGemm(l.wk, in, impl.kbuf, n, kvdim, hidden, stream);
  DraftGemm(l.wv, in, impl.vbuf, n, kvdim, hidden, stream);
  kernels::RmsNorm(impl.qbuf, static_cast<const float*>(l.attn_q_norm.device),
                   impl.qbuf, n * c.num_heads, d, c.rms_eps, stream);
  kernels::RmsNorm(impl.kbuf, static_cast<const float*>(l.attn_k_norm.device),
                   impl.kbuf, n * c.num_kv_heads, d, c.rms_eps, stream);
  for (const BlockLane& lane : lanes) {
    auto& own = *lane.session->impl_;
    const std::uint32_t rows = lane.count + 1;
    float* const q = row(impl.qbuf, lane.row, qdim);
    float* const k = row(impl.kbuf, lane.row, kvdim);
    float* const out = row(impl.attn_out, lane.row, qdim);
    // NeoX (split-half) RoPE: the draft is trained with it, unlike the
    // target's consecutive pairs.
    kernels::RopeNeox(q, rows, c.num_heads, d, lane.start_pos, c.rope_theta,
                      stream);
    kernels::RopeNeox(k, rows, c.num_kv_heads, d, lane.start_pos, c.rope_theta,
                      stream);
    (void)blocked::QuantizeKvRows(
        k, kvdim, d, own.buffers.kv_bk[il], kvdim, c.num_kv_heads, d, rows,
        blocked::KvCodec::kQ8, 127.0F, 34, own.d_pos, stream);
    (void)blocked::QuantizeKvRows(row(impl.vbuf, lane.row, kvdim), kvdim, d,
                                  own.buffers.kv_bv[il], kvdim, c.num_kv_heads,
                                  d, rows, blocked::KvCodec::kQ8, 127.0F, 34,
                                  own.d_pos, stream);
    const std::uint32_t last = lane.start_pos + lane.count;
    const std::uint32_t lo = WindowStart(last, c.sliding_window);
    const std::uint32_t kv_len = last - lo + 1;
    const std::uint8_t* keys =
        row(own.buffers.kv_bk[il], lo, own.buffers.kv_row_bytes);
    const std::uint8_t* values =
        row(own.buffers.kv_bv[il], lo, own.buffers.kv_row_bytes);
    dispatch::AttentionDispatchInput din;
    din.q_len = 1;
    din.kv_len = kv_len;
    din.head_dim = d;
    din.heads = c.num_heads;
    din.kv_heads = c.num_kv_heads;
    din.k_codec = dispatch::DispatchCodec::kQ8;
    din.v_codec = dispatch::DispatchCodec::kQ8;
    const bool split =
        dispatch::RouteAttention(
            din, dispatch::AttentionDispatchPolicy::WithEnvDefaults()) ==
        dispatch::AttentionRoute::kBlockedSplitK;
    // Every block row sees the same keys: row_step 0, several rows a launch.
    const std::uint32_t step = split ? splitk::kBlockedSplitKMaxTokens : 1;
    for (std::uint32_t r = 0; r < rows; r += step) {
      const std::uint32_t part = std::min(step, rows - r);
      if (split && splitk::AttentionBlockedSplitK<splitk::KvCodecQ8, 128>(
                       row(q, r, qdim), keys, values, row(out, r, qdim), part,
                       own.d_pos_win, kv_len, c.num_heads, c.num_kv_heads, d,
                       stream, score_scale, 34, 34, impl.splitk_partials,
                       splitk::AttentionBlockedSplitKScratchBytes(), 0))
        continue;
      for (std::uint32_t t = r; t < r + part; ++t)
        blocked::AttentionKv(row(q, t, qdim), keys, values, /*mask=*/nullptr,
                             /*mask_words=*/0, row(out, t, qdim),
                             /*partials=*/nullptr, /*splits=*/1, 1,
                             own.d_pos_win, c.num_heads, c.num_kv_heads, d,
                             /*ratio=*/1, 34, 34, blocked::KvCodec::kQ8, stream,
                             score_scale);
    }
  }
  DraftGemm(l.wo, impl.attn_out, impl.ffn_out, n, hidden, qdim, stream);
  add_output(l.attn_conv_base);

  in = sublayer_input(l.ffn_norm, l.ffn_conv_proj, l.ffn_conv_base);
  DraftGemm(l.ffn_gate, in, impl.gate_out, n, c.intermediate_size, hidden,
            stream);
  DraftGemm(l.ffn_up, in, impl.up_out, n, c.intermediate_size, hidden, stream);
  kernels::SiluMul(impl.gate_out, impl.up_out, impl.gate_out,
                   static_cast<std::size_t>(n) * c.intermediate_size, stream);
  DraftGemm(l.ffn_down, impl.gate_out, impl.ffn_out, n, hidden,
            c.intermediate_size, stream);
  add_output(l.ffn_conv_base);
}

bool DraftSession::FuseRows(std::span<const float> feats, std::uint32_t n,
                            std::string* error_msg) {
  const std::uint32_t hidden = model_->weights_->config.hidden_size;
  auto& impl = *impl_;
  if (feats.size() < static_cast<std::size_t>(n) * impl.feat_width) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft FuseRows needs n fused feature rows";
    return false;
  }
  if (n == 0 || n > kPrimeChunk) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft FuseRows needs 1..512 rows";
    return false;
  }
  hipStream_t stream = 0;
  {
    // Stage through pinned memory: pageable-source async copies go through
    // the driver's small staging buffer and dominated long priming passes.
    thread_local void* pinned = nullptr;
    thread_local std::size_t pinned_bytes = 0;
    const std::size_t bytes = static_cast<std::size_t>(n) * impl.feat_width *
                              sizeof(float);
    if (bytes > pinned_bytes) {
      if (pinned != nullptr)
        (void)hipFreeHost(pinned);
      pinned_bytes = bytes;
      pinned = nullptr;
      if (hipHostMalloc(&pinned, bytes) != hipSuccess) {
        if (error_msg != nullptr)
          *error_msg = "glimmer draft FuseRows staging alloc failed";
        return false;
      }
    }
    std::memcpy(pinned, feats.data(), bytes);
    (void)hipMemcpyAsync(impl.feat, pinned, bytes, hipMemcpyHostToDevice,
                         stream);
  }
  (void)hipStreamSynchronize(stream);
  const auto& dw = *model_->weights_;
  // 27B DFlash2 convention: project the concatenated tapped features
  // first, then normalize the fused row (enc norm is [hidden]-wide).
  if (n >= kPrimeMatrixRows)
    kernels::F32ToF16(impl.feat, impl.prime_x16,
                      static_cast<std::size_t>(n) * impl.feat_width, stream);
  PrimeGemm(dw.fc, model_->prime_weights_[0], impl.feat, impl.prime_x16,
            impl.fused, n, hidden, impl.feat_width, stream);
  if (std::getenv("GLIMMER_ZERO_PREFIX") != nullptr) {
    (void)hipMemset(impl.fused, 0,
                    static_cast<std::size_t>(n) * hidden * sizeof(float));
  }
  kernels::RmsNorm(impl.fused,
                   static_cast<const float*>(dw.enc_norm.device),
                   impl.fused, n, hidden, dw.config.rms_eps, stream);
  (void)hipStreamSynchronize(stream);
  if (std::getenv("GLIMMER_DRAFT_DUMP") != nullptr) {
    std::vector<float> hf(static_cast<std::size_t>(n) * hidden);
    (void)hipMemcpy(hf.data(), impl.fused, hf.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    double s = 0;
    for (float v : hf)
      s += v < 0 ? -v : v;
    std::fprintf(stderr, "[draft] enc n=%u meanabs=%.5f head=", n,
                 hf.empty() ? 0.0 : s / hf.size());
    for (std::uint32_t i = 0; i < 5 && i < hf.size(); ++i)
      std::fprintf(stderr, " %.5f", hf[i]);
    std::fprintf(stderr, "\n");
  }
  return true;
}

// Reference embd-batch branch: the fused encoder output seeds the draft
// KV directly (K = qk-norm(wk(enc)) + RoPE @ target pos, V = wv(enc)
// with no norm and no RoPE). No queries, no attention, no FFN.
bool DraftSession::InjectFused(std::uint32_t n, std::uint32_t start_pos,
                               std::string* error_msg) {
  if (n == 0 || n > kPrimeChunk) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft InjectFused needs 1..512 rows";
    return false;
  }
  auto& w = *model_->weights_;
  const auto& c = w.config;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t kvdim = c.num_kv_heads * d;
  auto& impl = *impl_;
  hipStream_t stream = 0;
  (void)hipMemcpyAsync(impl.d_pos, &start_pos, sizeof(start_pos),
                       hipMemcpyHostToDevice, stream);
  if (std::getenv("GLIMMER_DRAFT_DUMP") != nullptr) {
    (void)hipStreamSynchronize(stream);
    std::uint32_t pos_back = 0xFFFFFFFFu;
    (void)hipMemcpy(&pos_back, impl.d_pos, sizeof(pos_back),
                    hipMemcpyDeviceToHost);
    std::fprintf(stderr, "[draft] inject start_pos=%u d_pos=%u\n", start_pos,
                 pos_back);
  }
  namespace blocked = core::compute::blocked_kv;
  if (n >= kPrimeMatrixRows)
    kernels::F32ToF16(impl.fused, impl.prime_x16,
                      static_cast<std::size_t>(n) * hidden, stream);
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    const __half* const* tiled = &model_->prime_weights_[1 + 2 * il];
    PrimeGemm(l.wk, tiled[0], impl.fused, impl.prime_x16, impl.kbuf, n, kvdim,
              hidden, stream);
    if (std::getenv("GLIMMER_DRAFT_DUMP") != nullptr && il == 0) {
      (void)hipStreamSynchronize(stream);
      std::vector<float> hk(static_cast<std::size_t>(n) * kvdim);
      std::vector<float> hv(static_cast<std::size_t>(n) * kvdim);
      DraftGemm(l.wv, impl.fused, impl.vbuf, n, kvdim, hidden, stream);
      (void)hipStreamSynchronize(stream);
      (void)hipMemcpy(hk.data(), impl.kbuf, hk.size() * sizeof(float),
                      hipMemcpyDeviceToHost);
      (void)hipMemcpy(hv.data(), impl.vbuf, hv.size() * sizeof(float),
                      hipMemcpyDeviceToHost);
      auto meanabs = [](const std::vector<float>& v) {
        double s = 0;
        for (float x : v)
          s += x < 0 ? -x : x;
        return v.empty() ? 0.0 : s / v.size();
      };
      std::fprintf(stderr,
                   "[draft] inject pre-norm K meanabs=%.4f V meanabs=%.4f\n",
                   meanabs(hk), meanabs(hv));
    }
    PrimeGemm(l.wv, tiled[1], impl.fused, impl.prime_x16, impl.vbuf, n, kvdim,
              hidden, stream);
    kernels::RmsNorm(impl.kbuf,
                     static_cast<const float*>(l.attn_k_norm.device),
                     impl.kbuf, n * c.num_kv_heads, d, c.rms_eps, stream);
    kernels::RopeNeox(impl.kbuf, n, c.num_kv_heads, d, start_pos, c.rope_theta,
                  stream);
    (void)blocked::QuantizeKvRows(
        impl.kbuf, kvdim, d, impl.buffers.kv_bk[il], kvdim,
        c.num_kv_heads, d, n, blocked::KvCodec::kQ8, 127.0F, 34,
        impl.d_pos, stream);
    (void)blocked::QuantizeKvRows(
        impl.vbuf, kvdim, d, impl.buffers.kv_bv[il], kvdim,
        c.num_kv_heads, d, n, blocked::KvCodec::kQ8, 127.0F, 34,
        impl.d_pos, stream);
    if (std::getenv("GLIMMER_DRAFT_DUMP") != nullptr && il == 0) {
      (void)hipStreamSynchronize(stream);
      std::vector<float> kf(static_cast<std::size_t>(n) * kvdim);
      {
        std::vector<float> _kn(static_cast<std::size_t>(n) * kvdim);
        (void)hipMemcpy(_kn.data(), impl.kbuf,
                        _kn.size() * sizeof(float), hipMemcpyDeviceToHost);
        std::fprintf(stderr, "[draft] k rownorms:");
        for (std::uint32_t _r = 0; _r < n; ++_r) {
          double _s = 0;
          for (std::uint32_t _i = 0; _i < kvdim; ++_i) {
            const float _v =
                _kn[static_cast<std::size_t>(_r) * kvdim + _i];
            _s += _v * _v;
          }
          std::fprintf(stderr, " %.3f", std::sqrt(_s / kvdim));
        }
        std::fprintf(stderr, "\n");
      }
      std::vector<std::uint8_t> kq(static_cast<std::size_t>(n) *
                                   impl.buffers.kv_row_bytes);
      auto f16toF = [](std::uint16_t v) {
        std::uint32_t sign = (v >> 15) & 1u;
        std::uint32_t e2 = (v >> 10) & 0x1Fu;
        std::uint32_t mant = v & 0x3FFu;
        std::uint32_t f;
        if (e2 == 0)
          f = sign << 31;
        else if (e2 == 31)
          f = (sign << 31) | 0x7F800000u;
        else
          f = (sign << 31) | ((e2 + 112u) << 23) | (mant << 13);
        float out = 0.0F;
        std::memcpy(&out, &f, sizeof(float));
        return out;
      };
      std::fprintf(stderr, "[draft] prefix q8err maxblk:");
      for (std::uint32_t r = 0; r < n; ++r) {
        (void)hipMemcpy(
            const_cast<float*>(kf.data()) + static_cast<std::size_t>(r) *
                                                kvdim,
            impl.kbuf + static_cast<std::size_t>(r) * kvdim,
            kvdim * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(kq.data() + static_cast<std::size_t>(r) *
                                        impl.buffers.kv_row_bytes,
                        impl.buffers.kv_bk[0] +
                            static_cast<std::size_t>(start_pos + r) *
                                impl.buffers.kv_row_bytes,
                        impl.buffers.kv_row_bytes, hipMemcpyDeviceToHost);
        double worst = 0;
        std::uint32_t worstb = 0;
        for (std::uint32_t bb = 0; bb < 32; ++bb) {
          double se = 0, sv = 0;
          for (std::uint32_t e = 0; e < 32; ++e) {
            const std::uint32_t i = bb * 32u + e;
            const std::uint8_t* blk =
                kq.data() + static_cast<std::size_t>(r) *
                                impl.buffers.kv_row_bytes +
                (i / 32u) * 34u;
            std::int8_t code = static_cast<std::int8_t>(blk[i % 32u]);
            std::uint16_t scb =
                static_cast<std::uint16_t>(blk[32] | (blk[33] << 8));
            const float dq = static_cast<float>(code) * f16toF(scb);
            const float fv = kf[static_cast<std::size_t>(r) * kvdim + i];
            se += (dq - fv) * (dq - fv);
            sv += fv * fv;
          }
          const double rel = se / (sv + 1e-9);
          if (rel > worst) {
            worst = rel;
            worstb = bb;
          }
        }
        std::fprintf(stderr, " r%u=%.4f@%u", start_pos + r, worst, worstb);
      }
      std::fprintf(stderr, "\n");
    }
  }
  impl.length = start_pos + n;
  return true;
}

bool DraftSession::PrimeRows(std::span<const float> feats, std::uint32_t n,
                             std::uint32_t start_pos, std::string* error_msg) {
  if (n == 0) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft PrimeRows needs rows";
    return false;
  }
  if (start_pos + n > model_->options_.max_context) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft context exhausted";
    return false;
  }
  auto& impl = *impl_;
  for (std::uint32_t off = 0; off < n;) {
    const std::uint32_t len = std::min(kPrimeChunk, n - off);
    if (!FuseRows(feats.subspan(static_cast<std::size_t>(off) *
                                    impl.feat_width,
                                static_cast<std::size_t>(len) *
                                    impl.feat_width),
                  len, error_msg))
      return false;
    if (!InjectFused(len, start_pos + off, error_msg))
      return false;
    off += len;
  }
  (void)hipStreamSynchronize(0);
  return true;
}

bool DraftSession::PrimeRowsBatch(std::span<const PrimeLane> lanes,
                                  std::string* error_msg) {
  if (lanes.empty()) return true;
  if (lanes.size() == 1) {
    return lanes[0].session->PrimeRows(lanes[0].feats, lanes[0].count,
                                       lanes[0].start_pos, error_msg);
  }
  const auto fail = [&](const char* what) {
    if (error_msg != nullptr) *error_msg = what;
    return false;
  };
  DraftSession* lead = lanes[0].session;
  if (lead == nullptr) return fail("glimmer draft PrimeRowsBatch null lead");
  auto& model = *lead->model_;
  auto& w = *model.weights_;
  const auto& c = w.config;
  auto& impl = *lead->impl_;
  const std::uint32_t fw = impl.feat_width;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t d = c.head_dim;
  const std::uint32_t kvdim = c.num_kv_heads * d;

  std::uint32_t total = 0;
  std::vector<std::uint32_t> offsets(lanes.size(), 0);
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const PrimeLane& ln = lanes[i];
    if (ln.session == nullptr || ln.count == 0 ||
        ln.session->model_.get() != &model ||
        ln.feats.size() < static_cast<std::size_t>(ln.count) * fw) {
      return fail("glimmer draft PrimeRowsBatch invalid lane");
    }
    if (ln.start_pos + ln.count > model.options_.max_context) {
      return fail("glimmer draft context exhausted");
    }
    offsets[i] = total;
    total += ln.count;
  }
  if (total > kPrimeChunk) {
    for (const PrimeLane& ln : lanes) {
      if (!ln.session->PrimeRows(ln.feats, ln.count, ln.start_pos, error_msg)) {
        return false;
      }
    }
    return true;
  }

  std::vector<float> flat(static_cast<std::size_t>(total) * fw);
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const std::size_t n_elems = static_cast<std::size_t>(lanes[i].count) * fw;
    std::memcpy(flat.data() + static_cast<std::size_t>(offsets[i]) * fw,
                lanes[i].feats.data(), n_elems * sizeof(float));
  }
  if (!lead->FuseRows(flat, total, error_msg)) return false;

  hipStream_t stream = 0;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const std::uint32_t sp = lanes[i].start_pos;
    (void)hipMemcpyAsync(lanes[i].session->impl_->d_pos, &sp, sizeof(sp),
                         hipMemcpyHostToDevice, stream);
  }
  namespace blocked = core::compute::blocked_kv;
  if (total >= kPrimeMatrixRows) {
    kernels::F32ToF16(impl.fused, impl.prime_x16,
                      static_cast<std::size_t>(total) * hidden, stream);
  }
  for (std::uint32_t il = 0; il < c.num_layers; ++il) {
    const auto& l = w.layers[il];
    const __half* const* tiled = &model.prime_weights_[1 + 2 * il];
    PrimeGemm(l.wk, tiled[0], impl.fused, impl.prime_x16, impl.kbuf, total,
              kvdim, hidden, stream);
    PrimeGemm(l.wv, tiled[1], impl.fused, impl.prime_x16, impl.vbuf, total,
              kvdim, hidden, stream);
    kernels::RmsNorm(impl.kbuf,
                     static_cast<const float*>(l.attn_k_norm.device),
                     impl.kbuf, total * c.num_kv_heads, d, c.rms_eps, stream);
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      const PrimeLane& ln = lanes[i];
      auto& own = *ln.session->impl_;
      float* ki = impl.kbuf + static_cast<std::size_t>(offsets[i]) * kvdim;
      float* vi = impl.vbuf + static_cast<std::size_t>(offsets[i]) * kvdim;
      kernels::RopeNeox(ki, ln.count, c.num_kv_heads, d, ln.start_pos,
                        c.rope_theta, stream);
      (void)blocked::QuantizeKvRows(ki, kvdim, d, own.buffers.kv_bk[il], kvdim,
                                    c.num_kv_heads, d, ln.count,
                                    blocked::KvCodec::kQ8, 127.0F, 34,
                                    own.d_pos, stream);
      (void)blocked::QuantizeKvRows(vi, kvdim, d, own.buffers.kv_bv[il], kvdim,
                                    c.num_kv_heads, d, ln.count,
                                    blocked::KvCodec::kQ8, 127.0F, 34,
                                    own.d_pos, stream);
    }
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    return fail("glimmer draft PrimeRowsBatch device error");
  }
  for (const PrimeLane& ln : lanes) {
    ln.session->impl_->length = ln.start_pos + ln.count;
  }
  return true;
}

bool DraftSession::ProposeBlocks(std::span<BlockLane> lanes,
                                 std::string* error_msg) {
  const auto fail = [&](const char* what) {
    if (error_msg != nullptr)
      *error_msg = what;
    return false;
  };
  if (lanes.empty())
    return fail("glimmer draft needs a block");
  const auto& model = *lanes[0].session->model_;
  const auto& c = model.weights_->config;
  auto& impl = *lanes[0].session->impl_;
  if (lanes.size() > 1 && !c.dflash2())
    return fail("glimmer joint drafting needs a DFlash2 draft");
  hipStream_t stream = 0;
  std::vector<std::int32_t> ids;
  // {start, last visible row relative to the window} of each lane.
  std::vector<std::array<std::uint32_t, 2>> positions(lanes.size());
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    BlockLane& lane = lanes[i];
    auto& own = *lane.session->impl_;
    // The anchor overwrites the last committed row, or it is a pending token
    // that has no row yet.
    if (lane.start_pos + 1 != own.length && lane.start_pos != own.length)
      return fail(
          "glimmer draft block must start at or overlap the current length");
    if (lane.start_pos + lane.count + 1 > model.options_.max_context)
      return fail("glimmer draft context exhausted");
    if (lane.count == 0 || lane.count > kMaxScoreRows ||
        ids.size() + lane.count + 1 > kMaxBlockRows)
      return fail("glimmer draft block is too wide");
    lane.row = static_cast<std::uint32_t>(ids.size());
    ids.push_back(lane.anchor);
    ids.insert(ids.end(), lane.count,
               static_cast<std::int32_t>(model.MaskTokenId()));
    const std::uint32_t last = lane.start_pos + lane.count;
    positions[i] = {lane.start_pos, last - WindowStart(last, c.sliding_window)};
    (void)hipMemcpyAsync(own.d_pos, &positions[i][0], sizeof(std::uint32_t),
                         hipMemcpyHostToDevice, stream);
    (void)hipMemcpyAsync(own.d_pos_win, &positions[i][1], sizeof(std::uint32_t),
                         hipMemcpyHostToDevice, stream);
  }
  (void)hipMemcpyAsync(impl.d_tok, ids.data(), ids.size() * sizeof(ids[0]),
                       hipMemcpyHostToDevice, stream);
  const auto n = static_cast<std::uint32_t>(ids.size());
  // Raw gather without the target's embd_norm, like the reference decoder.
  kernels::Embed(model.target_embed_.device, model.target_embed_.type,
                 impl.d_tok, impl.hidden, n, c.hidden_size, stream);
  for (std::uint32_t il = 0; il < c.num_layers; ++il)
    ForwardBlockLayer(lanes, il, n, stream);
  const bool scored = c.dflash2()
                          ? ScoreLattices(lanes, error_msg)
                          : lanes[0].session->ScoreRows(
                                1, lanes[0].count, &lanes[0].tokens, error_msg);
  if (hipStreamSynchronize(stream) != hipSuccess)
    return fail("glimmer draft device error");
  if (!scored)
    return false;
  for (const BlockLane& lane : lanes)
    lane.session->impl_->length = lane.start_pos + lane.count + 1;
  return true;
}

bool DraftSession::ScoreRows(std::uint32_t first, std::uint32_t count, std::vector<std::int32_t>* tokens,
                             std::string* error_msg) {
  auto& w = *model_->weights_;
  const auto& head = model_->target_head_;
  if (head.output.empty() || head.vocab_size == 0 || tokens == nullptr) {
    if (error_msg != nullptr) *error_msg = "glimmer draft target head is not bound";
    return false;
  }
  if (count == 0 || count > kMaxScoreRows || first + count > kDraftChunk) {
    if (error_msg != nullptr) *error_msg = "glimmer draft ScoreRows is out of range";
    return false;
  }
  const std::uint32_t hidden = model_->weights_->config.hidden_size;
  const std::uint32_t vocab = head.vocab_size;
  auto& impl = *impl_;
  hipStream_t stream = 0;
  kernels::RmsNorm(impl.hidden + static_cast<std::size_t>(first) * hidden,
                   static_cast<const float*>(w.output_norm.device), impl.normed, count, hidden, w.config.rms_eps, stream);
  const void* dev = head.output.device != nullptr ? head.output.device : head.output.data;
  const int type = static_cast<int>(head.output.type);
  if (core::compute::gemm::GemvDecode(dev, type, impl.normed, impl.score_logits, count, vocab, hidden, impl.preq,
                                      impl.preq_bytes, stream) != core::quant::Status::kOk) {
    bool prefill_ok = false;
    if (count > 8) {
      kernels::F32ToF16(impl.normed, impl.prime_x16,
                        static_cast<std::size_t>(count) * hidden, stream);
      prefill_ok = (core::compute::gemm::QuantGemmPrefill(
                        dev, type, impl.prime_x16, impl.score_logits, count,
                        vocab, hidden, nullptr, 0, stream) ==
                    core::quant::Status::kOk);
    }
    if (!prefill_ok) {
      for (std::uint32_t r = 0; r < count; r += 8) {
        const std::uint32_t chunk = std::min(8U, count - r);
        if (core::compute::gemm::GemvDecode(
                dev, type, impl.normed + static_cast<std::size_t>(r) * hidden,
                impl.score_logits + static_cast<std::size_t>(r) * vocab, chunk,
                vocab, hidden, impl.preq, impl.preq_bytes, stream) !=
            core::quant::Status::kOk) {
          for (std::uint32_t rr = 0; rr < chunk; ++rr)
            core::compute::gemm::GemvBatched(
                dev, type, head.output.RowBytes(), hidden,
                impl.normed + static_cast<std::size_t>(r + rr) * hidden,
                impl.score_logits + static_cast<std::size_t>(r + rr) * vocab, 1,
                vocab, 0.0F, stream);
        }
      }
    }
  }
  if (head.logit_scale != 1.0F)
    kernels::ScaleInplace(impl.score_logits, head.logit_scale, static_cast<std::size_t>(count) * vocab, stream);
  kernels::SoftCap(impl.score_logits, head.final_logit_softcapping, static_cast<std::size_t>(count) * vocab, stream);
  core::compute::gemm::Argmax(impl.score_logits, impl.argmax_scratch, impl.score_out, count, vocab, stream);
  tokens->assign(count, -1);
  (void)hipMemcpyAsync(tokens->data(), impl.score_out, count * sizeof(std::int32_t), hipMemcpyDeviceToHost, stream);
  (void)hipStreamSynchronize(stream);
  return true;
}

bool DraftSession::ScoreLattices(std::span<BlockLane> lanes,
                                 std::string* error_msg) {
  const auto& model = *lanes[0].session->model_;
  const auto& w = *model.weights_;
  const auto& c = w.config;
  const auto& head = model.target_head_;
  const std::uint32_t hidden = c.hidden_size;
  const std::uint32_t vocab = head.vocab_size;
  const std::uint32_t top_k = c.selector_top_k;
  const std::uint32_t rank = c.selector_rank;
  const std::size_t row_width = static_cast<std::size_t>(top_k) * (top_k + 1);
  const void* dev =
      head.output.device != nullptr ? head.output.device : head.output.data;
  const int type = static_cast<int>(head.output.type);
  auto& impl = *lanes[0].session->impl_;
  hipStream_t stream = 0;
  // Lanes share a head pass while their rows fit one. The draft artifact's own
  // scale and cap apply: its selector was trained against raw head logits.
  for (std::size_t first = 0; first < lanes.size();) {
    std::size_t end = first;
    std::uint32_t count = 0;
    for (; end < lanes.size() && count + lanes[end].count <= kMaxScoreRows;
         ++end) {
      // Row 0 of a block is the anchor.
      kernels::RmsNorm(
          impl.hidden + static_cast<std::size_t>(lanes[end].row + 1) * hidden,
          static_cast<const float*>(w.output_norm.device),
          impl.normed + static_cast<std::size_t>(count) * hidden,
          lanes[end].count, hidden, c.rms_eps, stream);
      count += lanes[end].count;
    }
    if (core::compute::gemm::GemvDecode(
            dev, type, impl.normed, impl.score_logits, count, vocab, hidden,
            impl.preq, impl.preq_bytes, stream) != core::quant::Status::kOk) {
      bool prefill_ok = false;
      if (count > 8) {
        kernels::F32ToF16(impl.normed, impl.prime_x16,
                          static_cast<std::size_t>(count) * hidden, stream);
        prefill_ok = (core::compute::gemm::QuantGemmPrefill(
                          dev, type, impl.prime_x16, impl.score_logits, count,
                          vocab, hidden, nullptr, 0, stream) ==
                      core::quant::Status::kOk);
      }
      if (!prefill_ok) {
        for (std::uint32_t r = 0; r < count; r += 8) {
          const std::uint32_t chunk = std::min(8U, count - r);
          if (core::compute::gemm::GemvDecode(
                  dev, type, impl.normed + static_cast<std::size_t>(r) * hidden,
                  impl.score_logits + static_cast<std::size_t>(r) * vocab,
                  chunk, vocab, hidden, impl.preq, impl.preq_bytes, stream) !=
              core::quant::Status::kOk) {
            for (std::uint32_t rr = 0; rr < chunk; ++rr)
              core::compute::gemm::GemvBatched(
                  dev, type, head.output.RowBytes(), hidden,
                  impl.normed + static_cast<std::size_t>(r + rr) * hidden,
                  impl.score_logits + static_cast<std::size_t>(r + rr) * vocab,
                  1, vocab, 0.0F, stream);
          }
        }
      }
    }
    DraftGemm(w.selector_hidden, impl.normed, impl.gate_buf, count, rank,
              hidden, stream);
    if (top_k == 16 && vocab >= 180000 && impl.topk_scratch != nullptr) {
      // Positive scale and softcap are strictly monotonic, so rank raw logits
      // first with the fast two-stage Top16 and transform only the winners.
      core::compute::gemm::Top16(impl.score_logits, impl.topk_scratch,
                                 impl.topk_vals, impl.topk_ids, count, vocab,
                                 vocab, stream);
      const std::size_t win_count = static_cast<std::size_t>(count) * top_k;
      if (c.logit_scale > 0.0F && c.logit_scale != 1.0F)
        kernels::ScaleInplace(impl.topk_vals, c.logit_scale, win_count, stream);
      if (c.final_logit_softcapping > 0.0F)
        kernels::SoftCap(impl.topk_vals, c.final_logit_softcapping, win_count,
                         stream);
    } else {
      const std::size_t logit_count = static_cast<std::size_t>(count) * vocab;
      if (c.logit_scale > 0.0F && c.logit_scale != 1.0F)
        kernels::ScaleInplace(impl.score_logits, c.logit_scale, logit_count,
                              stream);
      if (c.final_logit_softcapping > 0.0F)
        kernels::SoftCap(impl.score_logits, c.final_logit_softcapping,
                         logit_count, stream);
      kernels::Dflash2TopK(impl.score_logits, impl.topk_ids, impl.topk_vals,
                           impl.topk_tmp_ids, impl.topk_tmp_vals, count, vocab,
                           top_k, stream);
    }
    for (std::uint32_t at = 0; first < end; at += lanes[first++].count)
      kernels::Dflash2Lattice(
          impl.topk_ids + static_cast<std::size_t>(at) * top_k,
          impl.topk_vals + static_cast<std::size_t>(at) * top_k,
          impl.gate_buf + static_cast<std::size_t>(at) * rank,
          w.selector_prev.device, w.selector_next.device, lanes[first].anchor,
          impl.lattice + lanes[first].row * row_width, lanes[first].count,
          top_k, rank, 0.0F, stream);
  }
  const std::size_t rows = lanes.back().row + lanes.back().count;
  if (hipMemcpyAsync(impl.host_lattice.data(), impl.lattice,
                     rows * row_width * sizeof(float), hipMemcpyDeviceToHost,
                     stream) != hipSuccess ||
      hipStreamSynchronize(stream) != hipSuccess) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft device error";
    return false;
  }
  // Greedy walk (llama.cpp draft-dflash2): each row's scores are read at the
  // slab of the previous pick; the best successor is the row's draft token and
  // the next slab.
  for (BlockLane& lane : lanes) {
    lane.tokens.clear();
    lane.probabilities.clear();
    std::size_t pred = 0;
    for (std::uint32_t i = 0; i < lane.count; ++i) {
      const float* row = impl.host_lattice.data() + (lane.row + i) * row_width;
      const float* scores = row + top_k + pred * top_k;
      pred = static_cast<std::size_t>(std::max_element(scores, scores + top_k) -
                                      scores);
      float total = 0.0F;
      for (std::uint32_t s = 0; s < top_k; ++s)
        total += std::exp(scores[s] - scores[pred]);
      lane.tokens.push_back(static_cast<std::int32_t>(row[pred]));
      lane.probabilities.push_back(1.0F / total);
    }
  }
  return true;
}

bool DraftSession::Rewind(std::uint32_t new_length, std::string* error_msg) {
  if (new_length > impl_->length) {
    if (error_msg != nullptr)
      *error_msg = "glimmer draft rewind past the current length";
    return false;
  }
  // KV rows beyond new_length stay valid and are overwritten by the next
  // forwards; only the length marker moves back.
  impl_->length = new_length;
  return true;
}

std::uint32_t DraftSession::Length() const noexcept { return impl_->length; }

}  // namespace mbufo::models::glimmer::draft
