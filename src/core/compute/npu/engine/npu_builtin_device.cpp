#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <vector>

#include "src/core/compute/gelu/gelu.hpp"
#include "src/core/compute/layernorm/layernorm.hpp"
#include "src/core/compute/npu/engine/npu_builtin_ops_internal.hpp"
#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_adaln.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_conv1d.hpp"
#include "src/core/compute/npu/npu_host_conv2d.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/pooling_norm.hpp"

namespace mbufo::core::npu::engine {
namespace {

// ----------------------------------------------------------------------------------------------
// NPU linear

/// out = in @ W^T (+ bias) (+ residual).   spec.in = {x [, residual]},
/// spec.weights = {W [, bias]}.
class NpuLinearOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kLinear; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "quant_gemm"; }

  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    if (rt_ == nullptr)
      return Fail(e, "linear needs the HRX runtime");
    if (s.weights.empty())
      return Fail(e, "linear without a weight");
    WeightView w;
    if (!ctx.weights->Find(s.weights[0], &w) || w.data == nullptr)
      return Fail(e, "missing weight " + s.weights[0]);
    if (w.cols % 256U != 0 || w.rows % 256U != 0)
      return Fail(e,
                  "linear " + s.weights[0] + " needs K and N multiples of 256");
    if (shared_.count(s.weights[0]) == 0) {
      // (the packed matrix is per op instance; a weight shared by several ops
      // would be packed once per op, so models name distinct weights)
    }
    std::vector<float> rounded(w.data, w.data + w.rows * w.cols);
    const bool q4 = rt_->q4_weights();
    if (!q4)
      graph::RoundBfp16Ebs8NK(rounded.data(), w.rows, w.cols);
    streaming_ = rt_->weight_budget() > 0;
    if (!rt_->quant()->PackMatrixNK(
            rounded.data(), w.rows, w.cols,
            q4 ? NpuQuantMode::kQ4Q4nx : NpuQuantMode::kQ8Bfp16, !streaming_,
            &packed_, e,
            /*force_1024_blocks=*/true))
      return false;
    if (s.weights.size() > 1) {
      WeightView b;
      if (!ctx.weights->Find(s.weights[1], &b) || b.data == nullptr ||
          b.rows * b.cols != w.rows)
        return Fail(e, "missing or mis-sized bias " + s.weights[1]);
      if (!rt_->gemm()->MakeBias(b.data, w.rows, &bias_, e))
        return false;
      has_bias_ = true;
    }
    return true;
  }

  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    NpuTensor* r = s.in.size() > 1 ? ctx.tensors->Get(s.in[1]) : nullptr;
    if (x == nullptr || (s.in.size() > 1 && r == nullptr))
      return Fail(e, "linear: input missing");
    if (x->cols != packed_.K)
      return Fail(e, "linear: K mismatch");
    const auto a = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    const auto res = r != nullptr
                         ? std::static_pointer_cast<NpuDeviceMatrix>(r->device)
                         : nullptr;
    if (r != nullptr && (r->rows != x->rows || r->cols != packed_.N))
      return Fail(e, "linear: residual shape mismatch");
    if (streaming_ && !rt_->EnsureWeight(&packed_, e))
      return false;
    auto c = rt_->Acquire(x->rows, packed_.N, e);
    if (c == nullptr)
      return false;
    double ms = 0;
    if (!rt_->gemm()->Run(*a, packed_, c.get(), &ms, e,
                          has_bias_ ? &bias_ : nullptr, res.get()))
      return false;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = x->rows;
    o->cols = packed_.N;
    o->where = Device::kNpu;
    o->host.clear();
    o->device = std::move(c);
    return true;
  }

  void Release() override {
    if (rt_ != nullptr)
      rt_->ForgetWeight(&packed_);
    packed_ = QuantWeightMatrix{};
    bias_ = NpuDeviceBias{};
  }

private:
  bool streaming_{false};
  HrxNpuRuntime* rt_{nullptr};
  QuantWeightMatrix packed_;
  NpuDeviceBias bias_;
  bool has_bias_{false};
  std::map<std::string, int> shared_;
};

/// out = act(in), element-wise on the device (GELU tanh form, tanh, sigmoid,
/// SiLU: IRON kernels, one xclbin each).
class NpuGeluOp final : public INpuOp {
public:
  using Act = NpuDeviceGemm::Act;
  NpuGeluOp(OpKind kind, Act act) : kind_(kind), act_(act) {}
  OpKind kind() const noexcept override { return kind_; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "gelu"; }
  bool Prepare(const OpSpec&, OpPrepareContext& ctx, std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    if (rt_ == nullptr || !rt_->gemm()->HasAct(act_))
      return Fail(e, "the activation kernel is not available");
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr)
      return Fail(e, "gelu: input missing");
    const auto a = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    auto c = rt_->Acquire(x->rows, x->cols, e);
    if (c == nullptr)
      return false;
    double ms = 0;
    if (!rt_->gemm()->Activate(act_, *a, c.get(), &ms, e))
      return false;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = x->rows;
    o->cols = x->cols;
    o->where = Device::kNpu;
    o->host.clear();
    o->device = std::move(c);
    return true;
  }
  void Release() override {}

private:
  OpKind kind_;
  Act act_;
  HrxNpuRuntime* rt_{nullptr};
};

/// out = LayerNorm(in) * gamma + beta for a 1024-wide row. The kernel
/// normalizes; the scale and shift are one Linear with the diagonal weight
/// diag(gamma) and the bias beta, on the shared GEMM xclbin.
class NpuLayerNormOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kLayerNorm; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "layer_norm"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    if (rt_ == nullptr ||
        !(rt_->gemm()->HasLayerNormAffine() || rt_->gemm()->HasLayerNorm()))
      return Fail(e, "the LayerNorm kernel is not available");
    if (std::abs(s.Attr("eps", 1e-5) - 1e-5) > 1e-9)
      return Fail(e, "the LayerNorm kernel has eps fixed at 1e-5");
    WeightView g, b;
    if (s.weights.size() < 2 || !ctx.weights->Find(s.weights[0], &g) ||
        !ctx.weights->Find(s.weights[1], &b) || g.data == nullptr ||
        b.data == nullptr || g.rows * g.cols != 1024 || b.rows * b.cols != 1024)
      return Fail(e, "layer_norm needs 1024-wide scale and shift");
    if (rt_->gemm()
            ->HasLayerNormAffine()) {  // one kernel, gamma and beta in it
      affine_ = true;
      return rt_->gemm()->MakeAffine(g.data, b.data, &aff_, e);
    }
    std::vector<float> diag(1024 * 1024, 0.0F);
    for (std::size_t i = 0; i < 1024; ++i)
      diag[i * 1024 + i] = g.data[i];
    graph::RoundBfp16Ebs8NK(diag.data(), 1024, 1024);
    if (!rt_->quant()->PackMatrixNK(diag.data(), 1024, 1024,
                                    NpuQuantMode::kQ8Bfp16, true, &diag_, e,
                                    true))
      return false;
    return rt_->gemm()->MakeBias(b.data, 1024, &beta_, e);
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr || x->cols != 1024)
      return Fail(e, "layer_norm: input missing or not 1024 wide");
    const auto a = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    auto n = rt_->Acquire(x->rows, 1024, e);
    auto c = n != nullptr ? rt_->Acquire(x->rows, 1024, e) : nullptr;
    if (c == nullptr)
      return false;
    double ms = 0;
    if (affine_) {
      if (!rt_->gemm()->LayerNormAffine(*a, aff_, n.get(), &ms, e))
        return false;
      c = std::move(n);
    } else if (!rt_->gemm()->LayerNorm(*a, n.get(), &ms, e) ||
               !rt_->gemm()->Run(*n, diag_, c.get(), &ms, e, &beta_))
      return false;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = x->rows;
    o->cols = 1024;
    o->where = Device::kNpu;
    o->host.clear();
    o->device = std::move(c);
    return true;
  }
  void Release() override {
    diag_ = QuantWeightMatrix{};
    beta_ = NpuDeviceBias{};
    aff_ = NpuDeviceAffine{};
  }

private:
  HrxNpuRuntime* rt_{nullptr};
  bool affine_{false};
  NpuDeviceAffine aff_;
  QuantWeightMatrix diag_;
  NpuDeviceBias beta_;
};

/// CLS and last-token pooling pick one row: that is a read of the result, the
/// program's download boundary, not arithmetic. (Mean pooling averages rows and
/// needs a kernel, so it is declined here.)
class NpuRowPoolBoundary final : public INpuOp {
public:
  explicit NpuRowPoolBoundary(bool last, bool all = false)
      : last_(last), all_(all) {}
  OpKind kind() const noexcept override { return OpKind::kPool; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "boundary"; }
  bool Prepare(const OpSpec&, OpPrepareContext& ctx, std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    return rt_ != nullptr || Fail(e, "pool needs the HRX runtime");
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr || x->rows == 0)
      return Fail(e, "pool: input missing");
    const auto m = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    const std::size_t nrows = all_ ? x->rows : 1;
    std::vector<float> row(nrows * x->cols);
    rt_->gemm()->DownloadRows(*m, last_ ? x->rows - 1 : 0, nrows, row.data());
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t cols = x->cols;
    o->rows = nrows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(row);
    return true;
  }
  void Release() override {}

private:
  HrxNpuRuntime* rt_{nullptr};
  bool last_;
  bool all_;
};

/// Bidirectional multi-head attention on device matrices (flash kernel with a
/// device-layout DMA).
class NpuAttentionOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kAttention; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "flash_mha"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    heads_ = static_cast<std::size_t>(s.Attr("heads"));
    d_ = static_cast<std::size_t>(s.Attr("head_dim"));
    const std::size_t kv =
        static_cast<std::size_t>(s.Attr("kv_heads", double(heads_)));
    flash_ = rt_ != nullptr ? rt_->Flash(d_, s.Attr("causal") != 0.0,
                                         kv == heads_ ? 0 : kv)
                            : nullptr;
    // Overlay prefill attention (no image switch): head_dim 64, 16 heads,
    // bidirectional, up to 512 tokens. K and V are copied (overlay add) into
    // one arena (K rows [0,512), V rows [512,1024), 4 pad rows, header word
    // with the valid length), the attention runs on the GEMM cores.
    sess_ = rt_ != nullptr && rt_->quant() != nullptr ? rt_->quant()->session()
                                                      : nullptr;
    pf_ = sess_ != nullptr && rt_->quant()->overlay_active() && d_ == 64 &&
          heads_ == 16 && kv == heads_ && s.Attr("causal") == 0.0 &&
          sess_->HasIronKernel("pf_p64") && sess_->HasIronKernel("pf_p512");
    // head_dim 128, 16 q / 8 kv heads (Qwen3 encoders), causal or not, up to
    // 256 tokens (variants pg_p*, 16-key objects)
    pg_ = sess_ != nullptr && rt_->quant()->overlay_active() && d_ == 128 &&
          (heads_ == 16 ||
           (heads_ == 32 && std::getenv("MBUFO_NPU_PH") != nullptr)) &&
          kv == 8 &&
          sess_->HasIronKernel(heads_ == 16 ? "pg_p64" : "ph0_p64") &&
          sess_->HasIronKernel(heads_ == 16 ? "pg_p256b" : "ph1_p256b");
    if (pf_ || pg_) {
      arena_ = sess_->AllocBo(kPfBytes, e);
      zero_ = sess_->AllocBo(NpuDeviceMatrix::kBlockBytes, e);
      if (arena_ == nullptr || zero_ == nullptr)
        return false;
      std::memset(arena_->map<void*>(), 0, arena_->size());
      std::memset(zero_->map<void*>(), 0, zero_->size());
      arena_->flush();
      zero_->flush();
    }
    return flash_ != nullptr ||
           Fail(e, "no device flash bundle for head_dim " + std::to_string(d_));
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* q = ctx.tensors->Get(s.in[0]);
    NpuTensor* k = ctx.tensors->Get(s.in[1]);
    NpuTensor* v = ctx.tensors->Get(s.in[2]);
    if (q == nullptr || k == nullptr || v == nullptr)
      return Fail(e, "attention: input missing");
    if ((pf_ || pg_) && q->rows <= (pg_ ? 256 : 512)) {
      const auto qm = std::static_pointer_cast<NpuDeviceMatrix>(q->device);
      const auto km = std::static_pointer_cast<NpuDeviceMatrix>(k->device);
      const auto vm = std::static_pointer_cast<NpuDeviceMatrix>(v->device);
      const std::size_t pad = q->rows <= 64    ? 64
                              : q->rows <= 128 ? 128
                              : q->rows <= 256 ? 256
                                               : 512;
      const std::size_t chunks = (pad + 255) / 256;
      constexpr std::size_t kBlk = NpuDeviceMatrix::kBlockBytes;
      if (qm->cols_pad == (pg_ ? heads_ * 128 : 1024) && km->cols_pad == 1024 &&
          vm->cols_pad == 1024 && qm->rows_pad >= pad && km->rows_pad >= pad &&
          vm->rows_pad >= pad) {
        auto o = rt_->Acquire(q->rows, q->cols, e);
        if (o == nullptr)
          return false;
        if (o->rows_pad >= pad && o->cols_pad == qm->cols_pad) {
          // the header word is only read by this op's own dispatches, which
          // are finished (the previous request was flushed)
          auto* hd = reinterpret_cast<std::int32_t*>(
              arena_->map<std::uint8_t*>() + kPfHdr);
          hd[0] = static_cast<std::int32_t>(q->rows);
          hd[1] = pg_ ? (pad <= 64 ? 1 : 2)
                      : static_cast<std::int32_t>(
                            std::min<std::size_t>(pad / 64, 4));
          hd[2] = pg_ ? 2 : 1;
          hd[3] = pg_ && s.Attr("causal") != 0.0 ? 1 : 0;
          hd[4] = 0;
          arena_->flush();
          std::vector<std::unique_ptr<hrx::bo>> views;
          std::vector<std::pair<std::string, std::vector<const hrx::bo*>>>
              chain;
          auto view = [&](hrx::bo& parent, std::size_t bytes, std::size_t off) {
            views.push_back(std::make_unique<hrx::bo>(parent, bytes, off));
            return views.back().get();
          };
          // the copies move only the rows the variant reads (overlay add twins)
          const std::string add_k =
              pad <= 64 && sess_->HasIronKernel("add_bf16_m64")
                  ? "add_bf16_m64"
                  : (pad <= 128 && sess_->HasIronKernel("add_bf16_m128")
                         ? "add_bf16_m128"
                         : "add_bf16_262144");
          const std::size_t cb = add_k == "add_bf16_m64"    ? kBlk / 4
                                 : add_k == "add_bf16_m128" ? kBlk / 2
                                                            : kBlk;
          for (std::size_t c = 0; c < chunks; ++c) {
            chain.push_back({add_k,
                             {view(*km->bo, cb, km->BlockOffset(c, 0)),
                              zero_.get(), view(*arena_, cb, c * kBlk)}});
            chain.push_back(
                {add_k,
                 {view(*vm->bo, cb, vm->BlockOffset(c, 0)), zero_.get(),
                  view(*arena_, cb, kPfV + c * kBlk)}});
          }
          if (pg_) {
            const std::size_t nqb = pad <= 64 ? 1 : 2;
            const std::size_t bytes = kBlk + nqb * 64 * 2048;
            const std::size_t passes =
                heads_ / 16;  // 32 heads: two 16-head passes
            for (std::size_t ps = 0; ps < passes; ++ps)
              for (std::size_t d = 0; d < (pad <= 128 ? 1u : 2u); ++d) {
                const std::string sfx = pad == 64 ? "p64"
                                        : pad == 128
                                            ? "p128"
                                            : (d == 0 ? "p256" : "p256b");
                const std::string name =
                    heads_ == 16 ? "pg_" + sfx
                                 : "ph" + std::to_string(ps) + "_" + sfx;
                chain.push_back(
                    {name,
                     {view(*qm->bo, bytes,
                           qm->BlockOffset(0, 2 * ps) + d * 128 * 2048),
                      arena_.get(),
                      view(*o->bo, bytes,
                           o->BlockOffset(0, 2 * ps) + d * 128 * 2048)}});
              }
          }
          for (std::size_t c = 0; c < (pg_ ? 0 : chunks); ++c) {
            const std::size_t rows = std::min<std::size_t>(pad, 256);
            chain.push_back(
                {"pf_p" + std::to_string(pad),
                 {view(*qm->bo, rows * 2048, qm->BlockOffset(c, 0)),
                  arena_.get(),
                  view(*o->bo, rows * 2048, o->BlockOffset(c, 0))}});
          }
          if (!sess_->RunKernelChain(chain, e))
            return false;
          NpuTensor* out = ctx.tensors->Put(s.out[0]);
          out->rows = q->rows;
          out->cols = q->cols;
          out->where = Device::kNpu;
          out->host.clear();
          out->device = std::move(o);
          return true;
        }
      }
    }
    if (!flash_->Supports(q->rows, heads_))
      return Fail(e, "attention: no flash kernel for " +
                         std::to_string(q->rows) + " tokens");
    // the flash wrapper touches its operands on the host (padding rows): all
    // enqueued work has to be finished first
    if (!rt_->Flush(e))
      return false;
    auto o = rt_->Acquire(q->rows, q->cols, e);
    if (o == nullptr)
      return false;
    double ms = 0;
    if (!flash_->Run(*std::static_pointer_cast<NpuDeviceMatrix>(q->device),
                     *std::static_pointer_cast<NpuDeviceMatrix>(k->device),
                     *std::static_pointer_cast<NpuDeviceMatrix>(v->device),
                     q->rows, heads_, o.get(), &ms, e))
      return false;
    NpuTensor* out = ctx.tensors->Put(s.out[0]);
    out->rows = q->rows;
    out->cols = q->cols;
    out->where = Device::kNpu;
    out->host.clear();
    out->device = std::move(o);
    return true;
  }
  void Release() override {
    flash_ = nullptr;
    arena_.reset();
    zero_.reset();
  }

private:
  static constexpr std::size_t kPfV = 512 * 2048;
  static constexpr std::size_t kPfHdr = 2 * kPfV + 4 * 2048;
  static constexpr std::size_t kPfBytes = kPfHdr + 8192;
  HrxNpuRuntime* rt_{nullptr};
  NpuDeviceFlash* flash_{nullptr};
  std::size_t heads_{0}, d_{0};
  HrxSession* sess_{nullptr};
  bool pf_{false}, pg_{false};
  std::unique_ptr<hrx::ext::bo> arena_, zero_;
};

/// Causal attention with a KV cache that stays on the device (Qwen3 decoders).
/// The op owns one layer's K and V matrices. ctx.pos0 == 0: prefill (causal
/// flash over the new rows, which are also stored); pos0 > 0 with one row:
/// decode (the row is appended, then the query attends to the whole cache with
/// the bidirectional kernel, the query being the last position).
class NpuCachedAttentionOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kAttention; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "flash_mha"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    heads_ = static_cast<std::size_t>(s.Attr("heads"));
    kv_ = static_cast<std::size_t>(s.Attr("kv_heads", double(heads_)));
    d_ = static_cast<std::size_t>(s.Attr("head_dim"));
    max_ctx_ = static_cast<std::size_t>(s.Attr("max_context"));
    if (rt_ == nullptr)
      return Fail(e, "cached attention needs the HRX runtime");
    pre_ = rt_->Flash(d_, true, kv_ == heads_ ? 0 : kv_);
    dec_ = rt_->Flash(d_, false, kv_ == heads_ ? 0 : kv_);
    if (pre_ == nullptr || dec_ == nullptr)
      return Fail(
          e, "no causal and bidirectional flash bundles for this head layout");
    // Overlay decode attention (no image switch): head_dim 128, 8 KV heads
    // with 2 query heads each, a context of at most kOvlTok tokens. K and V
    // live in one buffer (K at token 0, V at token kOvlTok).
    sess_ = rt_->quant() != nullptr ? rt_->quant()->session() : nullptr;
    ovl_ = sess_ != nullptr && rt_->quant()->overlay_active() && d_ == 128 &&
           kv_ == 8 && heads_ == 16 && max_ctx_ <= kOvlTok &&
           sess_->HasIronKernel("attn_p256");
    if (ovl_) {
      if (!rt_->gemm()->Allocate(2 * kOvlTok, kv_ * d_, &kv_buf_, e))
        return false;
      // rows past the context are masked by the kernel but must be finite
      std::memset(kv_buf_.bo->map<void*>(), 0, kv_buf_.bo->size_);
      kv_buf_.bo->flush();
      return true;
    }
    return rt_->gemm()->Allocate(max_ctx_, kv_ * d_, &kc_, e) &&
           rt_->gemm()->Allocate(max_ctx_, kv_ * d_, &vc_, e);
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* q = ctx.tensors->Get(s.in[0]);
    NpuTensor* k = ctx.tensors->Get(s.in[1]);
    NpuTensor* v = ctx.tensors->Get(s.in[2]);
    if (q == nullptr || k == nullptr || v == nullptr)
      return Fail(e, "attention: input missing");
    const std::size_t rows = q->rows, pos0 = ctx.pos0, total = pos0 + rows;
    if (total > max_ctx_)
      return Fail(e, "attention: sequence longer than the KV cache");
    const auto qm = std::static_pointer_cast<NpuDeviceMatrix>(q->device);
    const auto km = std::static_pointer_cast<NpuDeviceMatrix>(k->device);
    const auto vm = std::static_pointer_cast<NpuDeviceMatrix>(v->device);
    auto& g = *rt_->gemm();
    // Decode on the overlay appends K/V and carries the context length on the
    // device (m64 adds), so nothing has to be finished first. Everything else
    // copies K/V on the host: wait for what is enqueued.
    // (the length word goes through a bf16 add: the carrier sets bit 14 so it
    // is a normal number, the overlay attention kernel masks it off)
    const bool dev_kv = ovl_ && rows == 1 && pos0 > 0 && g.Deferring() &&
                        g.HasDeviceAppend() && pos0 + 64 <= kOvlTok &&
                        qm->cols_pad == 2048 &&
                        km->cols_pad == NpuDeviceMatrix::kColSlice &&
                        vm->cols_pad == NpuDeviceMatrix::kColSlice &&
                        kv_buf_.cols_pad == NpuDeviceMatrix::kColSlice;
    std::shared_ptr<NpuDeviceMatrix> qn;
    static const int dbg = [] {
      const char* v = std::getenv("MBUFO_DBG_KV");
      return v != nullptr ? std::atoi(v) : 3;
    }();
    if (dev_kv) {
      if (dbg & 1) {
        if (!g.AppendRowDevice(*km, &kv_buf_, pos0, e) ||
            !g.AppendRowDevice(*vm, &kv_buf_, kOvlTok + pos0, e))
          return false;
      } else {
        if (!rt_->Flush(e) || !g.CopyRows(*km, 0, &kv_buf_, pos0, rows, e) ||
            !g.CopyRows(*vm, 0, &kv_buf_, kOvlTok + pos0, rows, e))
          return false;
      }
      if (dbg & 2) {
        const NpuDeviceMatrix* carrier = g.LengthCarrier(total, e);
        // row 1 of the rope output is exactly zero (see NpuDeviceGemm::Rope)
        qn = carrier != nullptr ? rt_->Acquire(1, q->cols, e) : nullptr;
        if (qn == nullptr || !g.AddRows64(*qm, *carrier, qn.get(), e))
          return false;
        if (std::getenv("MBUFO_DBG_Q") != nullptr) {
          static int cnt = 0;
          if (cnt++ < 2) {
            (void)rt_->Flush(e);
            qm->bo->invalidate();
            qn->bo->invalidate();
            const auto* a = qm->bo->map<const std::uint16_t*>();
            const auto* b = qn->bo->map<const std::uint16_t*>();
            for (int rr = 0; rr < 3; ++rr) {
              std::fprintf(stderr, "[dbgq] row%d qm:", rr);
              for (int i = 0; i < 4; ++i)
                std::fprintf(stderr, " %04x", a[rr * 1024 + i]);
              std::fprintf(stderr, " | qm@512:");
              for (int i = 0; i < 4; ++i)
                std::fprintf(stderr, " %04x", a[rr * 1024 + 512 + i]);
              std::fprintf(stderr, " | qn:");
              for (int i = 0; i < 4; ++i)
                std::fprintf(stderr, " %04x", b[rr * 1024 + i]);
              std::fprintf(stderr, " | qn@512:");
              for (int i = 0; i < 4; ++i)
                std::fprintf(stderr, " %04x", b[rr * 1024 + 512 + i]);
              std::fprintf(stderr, "\n");
            }
            std::fprintf(stderr, "[dbgq] total=%zu\n", total);
          }
        }
      } else if (!rt_->Flush(e)) {
        return false;
      }
    } else if (!rt_->Flush(e)) {
      return false;
    } else if (ovl_) {
      if (!g.CopyRows(*km, 0, &kv_buf_, pos0, rows, e) ||
          !g.CopyRows(*vm, 0, &kv_buf_, kOvlTok + pos0, rows, e))
        return false;
    } else if (!g.CopyRows(*km, 0, &kc_, pos0, rows, e) ||
               !g.CopyRows(*vm, 0, &vc_, pos0, rows, e)) {
      return false;
    }
    double ms = 0;
    std::shared_ptr<NpuDeviceMatrix> o;
    if (pos0 == 0) {
      if (!pre_->Supports(rows, heads_))
        return Fail(e, "attention: no flash kernel for " +
                           std::to_string(rows) + " tokens");
      o = rt_->Acquire(rows, q->cols, e);
      if (o == nullptr ||
          !pre_->Run(*qm, *km, *vm, rows, heads_, o.get(), &ms, e))
        return false;
    } else if (rows == 1 && ovl_) {
      if (qm->cols_pad != 2048)
        return Fail(e, "attention: overlay decode needs a 2048-wide query");
      o = rt_->Acquire(1, q->cols, e);
      if (o == nullptr)
        return false;
      // the valid context length rides in row 1 of the query blocks (int32 at
      // the start of each column's second query half)
      if (qn == nullptr) {
        auto* qp = qm->bo->map<std::uint16_t*>();
        const std::size_t blk = NpuDeviceMatrix::kBlockBytes / 2;
        for (std::size_t c = 0; c < 4; ++c) {
          const std::size_t at = (c / 2) * blk + 1024 + (c % 2) * 512;
          qp[at] = static_cast<std::uint16_t>(total & 0xFFFF);
          qp[at + 1] = static_cast<std::uint16_t>(total >> 16);
        }
        qm->bo->flush();
      }
      std::size_t pad = 256;
      while (pad < total)
        pad *= 2;
      if (pad > kOvlTok ||
          !sess_->HasIronKernel("attn_p" + std::to_string(pad)))
        return Fail(e, "attention: no overlay kernel for this context");
      const auto t0 = std::chrono::steady_clock::now();
      if (!sess_->RunKernelChain({{"attn_p" + std::to_string(pad),
                                   {qn != nullptr ? qn->bo.get() : qm->bo.get(),
                                    kv_buf_.bo.get(), o->bo.get()}}},
                                 e))
        return false;
      (void)t0;
      o->rows = 1;
      o->rows_pad = 256;
    } else if (rows == 1) {
      if (!dec_->Supports(total, heads_))
        return Fail(e, "attention: no flash kernel for a cache of " +
                           std::to_string(total));
      const std::size_t pad = NpuDeviceFlash::PaddedLength(total);
      auto qb = rt_->Acquire(pad, q->cols, e);
      o = qb != nullptr ? rt_->Acquire(pad, q->cols, e) : nullptr;
      if (o == nullptr || !g.CopyRows(*qm, 0, qb.get(), 0, 1, e) ||
          !dec_->Run(*qb, kc_, vc_, total, heads_, o.get(), &ms, e, 1))
        return false;
      o->rows = 1;  // the buffer is padded-length sized, the matrix is one row
      o->rows_pad = 256;
    } else {
      return Fail(e, "attention: a continuation must be one token");
    }
    NpuTensor* out = ctx.tensors->Put(s.out[0]);
    out->rows = rows;
    out->cols = q->cols;
    out->where = Device::kNpu;
    out->host.clear();
    out->device = std::move(o);
    return true;
  }
  void Release() override {
    kc_ = NpuDeviceMatrix{};
    vc_ = NpuDeviceMatrix{};
    kv_buf_ = NpuDeviceMatrix{};
    pre_ = dec_ = nullptr;
  }

private:
  HrxNpuRuntime* rt_{nullptr};
  NpuDeviceFlash *pre_{nullptr}, *dec_{nullptr};
  std::size_t heads_{0}, kv_{0}, d_{0}, max_ctx_{0};
  NpuDeviceMatrix kc_, vc_;
  static constexpr std::size_t kOvlTok = 4096;
  HrxSession* sess_{nullptr};
  bool ovl_{false};
  NpuDeviceMatrix kv_buf_;
};

/// Mean pooling over the rows (device column-sum kernel); the pooled row is
/// read back as the program output.
class NpuMeanPoolBoundary final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kPool; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "colsum"; }
  bool Prepare(const OpSpec&, OpPrepareContext& ctx, std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    return (rt_ != nullptr && rt_->gemm()->HasMeanRows()) ||
           Fail(e, "the mean-pool kernel is not available");
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr || x->rows == 0 || x->cols != 1024)
      return Fail(e, "mean pool: input missing or not 1024 wide");
    const auto m = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    NpuDeviceMatrix out;
    double ms = 0;
    if (!rt_->gemm()->MeanRows(m.get(), x->rows, &out, &ms, e))
      return false;
    std::vector<float> row(1024);
    rt_->gemm()->DownloadRows(out, 0, 1, row.data());
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = 1;
    o->cols = 1024;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(row);
    return true;
  }
  void Release() override {}

private:
  HrxNpuRuntime* rt_{nullptr};
};

/// The index of the largest element of a one-row device matrix, computed on the
/// device; the result is a one-element host tensor holding the token id (the
/// program's output boundary reads 16 bytes).
class NpuArgMaxOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kArgmax; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "argmax"; }
  bool Prepare(const OpSpec&, OpPrepareContext& ctx, std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    return rt_ != nullptr || Fail(e, "argmax needs the HRX runtime");
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr)
      return Fail(e, "argmax: input missing");
    if (s.Attr("k") > 0.0) {  // top-k: 64 indices then 64 values, as floats
      std::uint32_t idx[NpuDeviceGemm::kTopK];
      float val[NpuDeviceGemm::kTopK];
      if (!rt_->gemm()->TopK(
              *std::static_pointer_cast<NpuDeviceMatrix>(x->device), idx, val,
              e))
        return false;
      NpuTensor* o = ctx.tensors->Put(s.out[0]);
      o->rows = 1;
      o->cols = 2 * NpuDeviceGemm::kTopK;
      o->where = Device::kHost;
      o->device.reset();
      o->host.resize(o->cols);
      for (std::size_t j = 0; j < NpuDeviceGemm::kTopK; ++j) {
        o->host[j] = static_cast<float>(idx[j]);
        o->host[NpuDeviceGemm::kTopK + j] = val[j];
      }
      return true;
    }
    std::uint32_t idx = 0;
    if (!rt_->gemm()->ArgMax(
            *std::static_pointer_cast<NpuDeviceMatrix>(x->device), &idx, e))
      return false;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = 1;
    o->cols = 1;
    o->where = Device::kHost;
    o->device.reset();
    o->host.assign(1, static_cast<float>(idx));
    return true;
  }
  void Release() override {}

private:
  HrxNpuRuntime* rt_{nullptr};
};

/// The last row of a device matrix as a one-row device matrix (stays on the
/// device).
class NpuLastRowOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kPool; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "boundary"; }
  bool Prepare(const OpSpec&, OpPrepareContext& ctx, std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    return rt_ != nullptr || Fail(e, "pool needs the HRX runtime");
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr || x->rows == 0)
      return Fail(e, "pool: input missing");
    const auto m = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    auto o = rt_->Acquire(1, x->cols, e);
    if (o == nullptr ||
        !rt_->gemm()->CopyRows(*m, x->rows - 1, o.get(), 0, 1, e))
      return false;
    NpuTensor* out = ctx.tensors->Put(s.out[0]);
    out->rows = 1;
    out->cols = x->cols;
    out->where = Device::kNpu;
    out->host.clear();
    out->device = std::move(o);
    return true;
  }
  void Release() override {}

private:
  HrxNpuRuntime* rt_{nullptr};
};

// ----------------------------------------------------------------------------------------------
// host ops (kAllowHost only)

}  // namespace

std::unique_ptr<INpuOp> MakeNpuLinearOp() {
  return std::make_unique<NpuLinearOp>();
}
std::unique_ptr<INpuOp> MakeNpuGeluOp(OpKind kind, NpuDeviceGemm::Act act) {
  return std::make_unique<NpuGeluOp>(kind, act);
}
std::unique_ptr<INpuOp> MakeNpuLayerNormOp() {
  return std::make_unique<NpuLayerNormOp>();
}
std::unique_ptr<INpuOp> MakeNpuRowPoolBoundary(bool a, bool b) {
  return std::make_unique<NpuRowPoolBoundary>(a, b);
}
std::unique_ptr<INpuOp> MakeNpuAttentionOp() {
  return std::make_unique<NpuAttentionOp>();
}
std::unique_ptr<INpuOp> MakeNpuCachedAttentionOp() {
  return std::make_unique<NpuCachedAttentionOp>();
}
std::unique_ptr<INpuOp> MakeNpuMeanPoolBoundary() {
  return std::make_unique<NpuMeanPoolBoundary>();
}
std::unique_ptr<INpuOp> MakeNpuArgMaxOp() {
  return std::make_unique<NpuArgMaxOp>();
}
std::unique_ptr<INpuOp> MakeNpuLastRowOp() {
  return std::make_unique<NpuLastRowOp>();
}

}  // namespace mbufo::core::npu::engine
