#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_adaln.hpp"
#include "src/core/compute/npu/npu_host_conv1d.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/pooling_norm.hpp"
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <vector>

#include "src/core/compute/gelu/gelu.hpp"
#include "src/core/compute/layernorm/layernorm.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"

namespace mbufo::core::npu::engine {
namespace {

bool Fail(std::string* e, std::string m) {
  if (e != nullptr)
    *e = std::move(m);
  return false;
}

// ----------------------------------------------------------------------------------------------
// runtime pool

}  // namespace

struct HrxNpuRuntime::Pool {
  std::mutex mu;
  std::map<std::pair<std::size_t, std::size_t>,
           std::vector<std::unique_ptr<NpuDeviceMatrix>>>
      free;
};

bool HrxNpuRuntime::Init(std::string* error) {
  quant_ = graph::SharedQuantEngine(error);
  if (quant_ == nullptr)
    return false;
  auto g = std::make_unique<NpuDeviceGemm>(quant_.get());
  if (!g->Init(error)) {
    quant_.reset();
    return false;
  }
  gemm_ = std::move(g);
  pool_ = std::make_shared<Pool>();
  if (const char* mb = std::getenv("MBUFO_NPU_WEIGHT_BUDGET_MIB"))
    weight_budget_ = std::strtoull(mb, nullptr, 10) << 20;
  if (const char* q4 = std::getenv("MBUFO_NPU_WEIGHT_Q4"))
    q4_weights_ = q4[0] == '1';
  return true;
}

bool HrxNpuRuntime::EnsureWeight(QuantWeightMatrix* w, std::string* error) {
  for (auto it = weight_lru_.begin(); it != weight_lru_.end(); ++it) {
    if (it->first == w) {
      weight_lru_.splice(weight_lru_.begin(), weight_lru_, it);
      return true;
    }
  }
  std::uint64_t bytes = 0;
  for (const auto& b : w->blocks)
    bytes += b.host_bytes.size();
  while (!weight_lru_.empty() && weight_used_ + bytes > weight_budget_) {
    auto& victim = weight_lru_.back();
    NpuQuantGemmEngine::DropBlocks(victim.first);
    weight_used_ -= victim.second;
    weight_lru_.pop_back();
  }
  if (!quant_->UploadBlocks(w, error))
    return false;
  weight_lru_.emplace_front(w, bytes);
  weight_used_ += bytes;
  ++weight_uploads_;
  return true;
}

void HrxNpuRuntime::ForgetWeight(QuantWeightMatrix* w) noexcept {
  for (auto it = weight_lru_.begin(); it != weight_lru_.end(); ++it) {
    if (it->first == w) {
      weight_used_ -= it->second;
      weight_lru_.erase(it);
      return;
    }
  }
}

NpuDeviceFlash* HrxNpuRuntime::Flash(std::size_t head_dim, bool causal,
                                     std::size_t kv_heads) {
  if (!ready())
    return nullptr;
  auto& slot = flash_[{head_dim, causal, kv_heads}];
  if (slot == nullptr) {
    const auto dir =
        std::filesystem::path(quant_->kernel_dir()).parent_path() / "flash_mha";
    slot = std::make_unique<NpuDeviceFlash>(quant_->session(), dir.string(),
                                            head_dim, causal, kv_heads);
    // Evicting the flash program: one dispatch of the GELU kernel (another
    // xclbin) on a scratch block.
    slot->set_evict([this](std::string* e) {
      if (!gemm_->HasGelu())
        return Fail(e, "device flash needs the GELU kernel to switch lengths");
      if (evict_in_ == nullptr) {
        evict_in_ = std::make_unique<NpuDeviceMatrix>();
        evict_out_ = std::make_unique<NpuDeviceMatrix>();
        if (!gemm_->Allocate(1, 1024, evict_in_.get(), e) ||
            !gemm_->Allocate(1, 1024, evict_out_.get(), e))
          return false;
      }
      double ms = 0;
      return gemm_->Gelu(*evict_in_, evict_out_.get(), &ms, e);
    });
  }
  return slot->bundle_count() == 0 ? nullptr : slot.get();
}

void HrxNpuRuntime::Shutdown() {
  flash_.clear();
  evict_in_.reset();
  evict_out_.reset();
  pool_.reset();
  gemm_.reset();
  quant_.reset();
}

std::uint64_t HrxNpuRuntime::bytes_allocated() const {
  return quant_ != nullptr ? quant_->session()->allocated_bytes() : 0;
}

std::shared_ptr<NpuDeviceMatrix> HrxNpuRuntime::Acquire(std::size_t rows,
                                                        std::size_t cols,
                                                        std::string* error) {
  if (!ready()) {
    Fail(error, "runtime not ready");
    return nullptr;
  }
  // Pooled by padded size: sequences of 89 and 92 tokens share buffers (a
  // distinct pool per length exhausted the device memory after a few requests).
  const std::size_t key_rows = (rows + 511) / 512 * 512;
  std::unique_ptr<NpuDeviceMatrix> m;
  {
    std::lock_guard<std::mutex> lk(pool_->mu);
    auto& v = pool_->free[{key_rows, cols}];
    if (!v.empty()) {
      m = std::move(v.back());
      v.pop_back();
    }
  }
  if (m == nullptr)
    m = std::make_unique<NpuDeviceMatrix>();
  // a fresh matrix is sized here; a pooled one only has its logical rows set
  if (!gemm_->Allocate(rows, cols, m.get(), error))
    return nullptr;
  std::weak_ptr<Pool> weak = pool_;
  return std::shared_ptr<NpuDeviceMatrix>(
      m.release(), [weak, key_rows, cols](NpuDeviceMatrix* p) {
        std::unique_ptr<NpuDeviceMatrix> owned(p);
        if (auto pool = weak.lock()) {
          std::lock_guard<std::mutex> lk(pool->mu);
          pool->free[{key_rows, cols}].push_back(std::move(owned));
        }
      });
}

void HrxNpuRuntime::SetDeferred(bool on) {
  if (quant_ != nullptr)
    quant_->session()->SetDeferred(on);
}

bool HrxNpuRuntime::Flush(std::string* error) {
  return quant_ == nullptr || quant_->session()->FlushPending(error);
}

bool HrxNpuRuntime::ToDevice(NpuTensor* t, std::string* error) {
  if (t->where == Device::kNpu)
    return true;
  auto m = Acquire(t->rows, t->cols, error);
  if (m == nullptr)
    return false;
  if (!gemm_->Upload(t->host.data(), t->rows, t->cols, m.get(), error))
    return false;
  t->device = std::move(m);
  t->host.clear();
  t->host.shrink_to_fit();
  t->where = Device::kNpu;
  return true;
}

bool HrxNpuRuntime::ToHost(NpuTensor* t, std::string* error) {
  if (t->where == Device::kHost)
    return true;
  const auto m = std::static_pointer_cast<NpuDeviceMatrix>(t->device);
  if (m == nullptr)
    return Fail(error, "tensor has no device data");
  t->host.assign(t->rows * t->cols, 0.0F);
  gemm_->Download(*m, t->host.data());
  t->device.reset();
  t->where = Device::kHost;
  return true;
}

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
    sess_ = rt_ != nullptr && rt_->quant() != nullptr
                ? rt_->quant()->session()
                : nullptr;
    pf_ = sess_ != nullptr && rt_->quant()->overlay_active() && d_ == 64 &&
          heads_ == 16 && kv == heads_ && s.Attr("causal") == 0.0 &&
          sess_->HasIronKernel("pf_p64") && sess_->HasIronKernel("pf_p512") &&
          std::getenv("MBUFO_NPU_NO_OVL_PF") == nullptr;
    // head_dim 128, 16 q / 8 kv heads (Qwen3 encoders), causal or not, up to
    // 256 tokens (variants pg_p*, 16-key objects)
    pg_ = sess_ != nullptr && rt_->quant()->overlay_active() && d_ == 128 &&
          (heads_ == 16 ||
           (heads_ == 32 && std::getenv("MBUFO_NPU_PH") != nullptr)) &&
          kv == 8 &&
          sess_->HasIronKernel(heads_ == 16 ? "pg_p64" : "ph0_p64") &&
          sess_->HasIronKernel(heads_ == 16 ? "pg_p256b" : "ph1_p256b") &&
          std::getenv("MBUFO_NPU_NO_OVL_PF") == nullptr;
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
      const std::size_t pad =
          q->rows <= 64 ? 64 : q->rows <= 128 ? 128 : q->rows <= 256 ? 256 : 512;
      const std::size_t chunks = (pad + 255) / 256;
      constexpr std::size_t kBlk = NpuDeviceMatrix::kBlockBytes;
      if (qm->cols_pad == (pg_ ? heads_ * 128 : 1024) && km->cols_pad == 1024 &&
          vm->cols_pad == 1024 && qm->rows_pad >= pad &&
          km->rows_pad >= pad && vm->rows_pad >= pad) {
        auto o = rt_->Acquire(q->rows, q->cols, e);
        if (o == nullptr)
          return false;
        if (o->rows_pad >= pad && o->cols_pad == qm->cols_pad) {
          // the header word is only read by this op's own dispatches, which
          // are finished (the previous request was flushed)
          auto* hd = reinterpret_cast<std::int32_t*>(arena_->map<std::uint8_t*>() +
                                                     kPfHdr);
          hd[0] = static_cast<std::int32_t>(q->rows);
          hd[1] = pg_ ? (pad <= 64 ? 1 : 2)
                      : static_cast<std::int32_t>(std::min<std::size_t>(pad / 64, 4));
          hd[2] = pg_ ? 2 : 1;
          hd[3] = pg_ && s.Attr("causal") != 0.0 ? 1 : 0;
          hd[4] = 0;
          arena_->flush();
          std::vector<std::unique_ptr<hrx::bo>> views;
          std::vector<std::pair<std::string, std::vector<const hrx::bo*>>> chain;
          auto view = [&](hrx::bo& parent, std::size_t bytes,
                          std::size_t off) {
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
            const std::size_t passes = heads_ / 16;   // 32 heads: two 16-head passes
            for (std::size_t ps = 0; ps < passes; ++ps)
              for (std::size_t d = 0; d < (pad <= 128 ? 1u : 2u); ++d) {
                const std::string sfx =
                    pad == 64 ? "p64"
                              : pad == 128 ? "p128"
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
            chain.push_back({"pf_p" + std::to_string(pad),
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
           sess_->HasIronKernel("attn_p256") &&
           std::getenv("MBUFO_NPU_NO_OVL_ATTN") == nullptr;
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
    static const bool no_dev_kv = std::getenv("MBUFO_NPU_NO_DEV_KV") != nullptr;
    // (the length word goes through a bf16 add: the carrier sets bit 14 so it
    // is a normal number, the overlay attention kernel masks it off)
    const bool dev_kv = ovl_ && rows == 1 && pos0 > 0 && !no_dev_kv &&
                        g.Deferring() && g.HasDeviceAppend() && pos0 + 64 <= kOvlTok &&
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
        if (!rt_->Flush(e) ||
            !g.CopyRows(*km, 0, &kv_buf_, pos0, rows, e) ||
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
      if (pad > kOvlTok || !sess_->HasIronKernel("attn_p" + std::to_string(pad)))
        return Fail(e, "attention: no overlay kernel for this context");
      const auto t0 = std::chrono::steady_clock::now();
      if (!sess_->RunKernelChain(
              {{"attn_p" + std::to_string(pad),
                {qn != nullptr ? qn->bo.get() : qm->bo.get(), kv_buf_.bo.get(),
                 o->bo.get()}}},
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
class HostOp : public INpuOp {
public:
  explicit HostOp(OpKind k) : kind_(k) {}
  OpKind kind() const noexcept override { return kind_; }
  Device device() const noexcept override { return Device::kHost; }
  std::string_view package() const noexcept override { return "host"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    weights_.clear();
    for (const auto& n : s.weights) {
      WeightView w;
      if (!ctx.weights->Find(n, &w) || w.data == nullptr)
        return Fail(e, "missing weight " + n);
      weights_.push_back(w);
    }
    return true;
  }
  void Release() override { weights_.clear(); }

protected:
  static NpuTensor* In(OpRunContext& c, const OpSpec& s, std::size_t i,
                       std::string* e) {
    NpuTensor* t = i < s.in.size() ? c.tensors->Get(s.in[i]) : nullptr;
    if (t == nullptr)
      Fail(e, "input missing");
    return t;
  }
  OpKind kind_;
  std::vector<WeightView> weights_;
};

class HostEmbed final : public HostOp {
public:
  HostEmbed() : HostOp(OpKind::kEmbed) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    if (weights_.empty())
      return Fail(e, "embed without a table");
    const WeightView& tok = weights_[0];
    const WeightView* pos = weights_.size() > 1 ? &weights_[1] : nullptr;
    const WeightView* typ = weights_.size() > 2 ? &weights_[2] : nullptr;
    const std::size_t n = ctx.ids.size(), d = tok.cols;
    // caller-supplied rows (a tensor named "embeds", n x d): the lookup is skipped
    // (audio / prompt embeddings fed straight into a decoder)
    if (const NpuTensor* ext = ctx.tensors->Get("embeds");
        ext != nullptr && ext->where == Device::kHost) {
      if (ext->rows != n || ext->cols != d)
        return Fail(e, "embeds tensor has the wrong shape");
      NpuTensor* out = ctx.tensors->Put(s.out[0]);
      out->rows = n;
      out->cols = d;
      out->where = Device::kHost;
      out->device.reset();
      out->host = ext->host;
      return true;
    }
    if (pos != nullptr && pos->rows < n)
      return Fail(e, "sequence longer than the position table");
    NpuTensor* out = ctx.tensors->Put(s.out[0]);
    out->rows = n;
    out->cols = d;
    out->where = Device::kHost;
    out->device.reset();
    out->host.assign(n * d, 0.0F);
    for (std::size_t t = 0; t < n; ++t) {
      if (ctx.ids[t] >= tok.rows)
        return Fail(e, "token id out of vocabulary");
      float* row = out->host.data() + t * d;
      for (std::size_t c = 0; c < d; ++c) {
        float v = tok.data[std::size_t(ctx.ids[t]) * d + c];
        if (pos != nullptr)
          v += pos->data[t * d + c];
        if (typ != nullptr)
          v += typ->data[c];
        row[c] = v;
      }
    }
    return true;
  }
};

/// Embedding lookup as the program's upload boundary: the rows (token +
/// position + type tables) are gathered and written straight into a device
/// matrix. That is data movement (DMA setup), not model arithmetic, so it is
/// declared on the NPU side and never needs a kernel; the placement report
/// names it like any other op.
class NpuEmbedBoundary final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kEmbed; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "boundary"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    if (rt_ == nullptr)
      return Fail(e, "embed needs the HRX runtime");
    return host_.Prepare(s, ctx, e);
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    if (!host_.Run(s, ctx, e))
      return false;
    return rt_->ToDevice(ctx.tensors->Get(s.out[0]), e);
  }
  void Release() override { host_.Release(); }

private:
  HrxNpuRuntime* rt_{nullptr};
  HostEmbed host_;
};

class HostLayerNorm final : public HostOp {
public:
  HostLayerNorm() : HostOp(OpKind::kLayerNorm) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    if (weights_.size() < 2)
      return Fail(e, "layer_norm needs scale and shift");
    const float eps = static_cast<float>(s.Attr("eps", 1e-5));
    std::vector<float> out(in->rows * in->cols);
    for (std::size_t r = 0; r < in->rows; ++r) {
      if (!core::ln::LayerNorm(
              std::span<const float>(in->host.data() + r * in->cols, in->cols),
              std::span<const float>(weights_[0].data, in->cols),
              std::span<const float>(weights_[1].data, in->cols), eps,
              std::span<float>(out.data() + r * in->cols, in->cols)))
        return Fail(e, "layer norm failed");
    }
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = in->rows, cols = in->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->host = std::move(out);
    return true;
  }
};

class HostGelu final : public HostOp {
public:
  HostGelu() : HostOp(OpKind::kGelu) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    std::vector<float> out(in->host.size());
    if (!core::gelu::ApplyGelu(std::span<const float>(in->host),
                               std::span<float>(out),
                               core::gelu::GeluMode::kExact))
      return Fail(e, "gelu failed");
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = in->rows, cols = in->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->host = std::move(out);
    return true;
  }
};

class HostResidual final : public HostOp {
public:
  HostResidual() : HostOp(OpKind::kResidual) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* a = In(ctx, s, 0, e);
    NpuTensor* b = In(ctx, s, 1, e);
    if (a == nullptr || b == nullptr)
      return false;
    if (a->host.size() != b->host.size())
      return Fail(e, "residual shape mismatch");
    const float scale = static_cast<float>(s.Attr("scale", 1.0));
    std::vector<float> out(a->host.size());
    for (std::size_t i = 0; i < out.size(); ++i)
      out[i] = (a->host[i] + b->host[i]) * scale;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = a->rows, cols = a->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->host = std::move(out);
    return true;
  }
};

/// Row-wise L2 normalisation (out = in / ||in||): the shared module behind the embedding
/// models' final unit-norm step; the maths is core::embedding::L2Normalize. A zero or
/// non-finite row is refused, never turned into a silent zero embedding.
class HostL2Norm final : public HostOp {
public:
  HostL2Norm() : HostOp(OpKind::kL2Norm) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    std::vector<float> out = in->host;
    for (std::size_t r = 0; r < in->rows; ++r) {
      if (!(core::embedding::L2Normalize(
                std::span<float>(out.data() + r * in->cols, in->cols)) > 0.0))
        return Fail(e, "L2Norm of a zero or non-finite row");
    }
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = in->rows, cols = in->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
};

/// GroupNorm on a channels-last [positions, channels] tensor (weights: gamma, beta), attrs
/// groups (32), eps (1e-6), silu (0/1, fused activation). Shared with the VAE decoder.
class HostGroupNorm final : public HostOp {
public:
  HostGroupNorm() : HostOp(OpKind::kGroupNorm) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    const std::size_t groups = static_cast<std::size_t>(s.Attr("groups", 32));
    if (weights_.size() < 2 || groups == 0 || in->cols % groups != 0 ||
        weights_[0].cols != in->cols || weights_[1].cols != in->cols)
      return Fail(e, "group_norm: bad groups or gamma/beta width");
    std::vector<float> out = in->host;
    GroupNormChannelsLast(out.data(), in->rows, in->cols, groups,
                          weights_[0].data, weights_[1].data,
                          s.Attr("eps", 1e-6), s.Attr("silu", 0.0) != 0.0);
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = in->rows, cols = in->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
};

/// Depthwise conv1d on a token-major [T, C] tensor. Weights: w [C*K] (checkpoint order
/// [C][K]) and optional bias [C]; attrs k, stride (1), causal (1), silu (0). Shared with
/// the D3-Lite linear-attention conv and the TTS vocoder (npu_host_conv1d.hpp).
class HostDepthwiseConv1d final : public HostOp {
public:
  HostDepthwiseConv1d() : HostOp(OpKind::kDepthwiseConv1d) {}
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx, std::string* e) override {
    if (!HostOp::Prepare(s, ctx, e))
      return false;
    const std::size_t k = static_cast<std::size_t>(s.Attr("k", 4));
    if (weights_.empty() || k == 0 || weights_[0].cols % k != 0)
      return Fail(e, "depthwise_conv1d: weight size is not channels * k");
    c_ = weights_[0].cols / k;
    wt_ = DwConvWeightsTapMajor(weights_[0].data, c_, k);
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    if (in->cols != c_)
      return Fail(e, "depthwise_conv1d: channel mismatch");
    DwConv1dSpec sp;
    sp.K = static_cast<std::size_t>(s.Attr("k", 4));
    sp.stride = std::max<std::size_t>(1, static_cast<std::size_t>(s.Attr("stride", 1)));
    sp.causal = s.Attr("causal", 1.0) != 0.0;
    sp.silu = s.Attr("silu", 0.0) != 0.0;
    const std::size_t To = (in->rows + sp.stride - 1) / sp.stride;
    std::vector<float> out(To * c_);
    DepthwiseConv1d(in->host.data(), in->rows, c_, c_, wt_.data(),
                    weights_.size() > 1 ? weights_[1].data : nullptr, sp, out.data(), c_);
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = To;
    o->cols = c_;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
  void Release() override {
    HostOp::Release();
    wt_.clear();
  }

private:
  std::size_t c_{0};
  std::vector<float> wt_;
};

/// Gated RMSNorm: out = w * rmsnorm(x) * silu(z), per group of d = w.cols channels (heads =
/// cols / d). Inputs x, z ([T, cols]); weight w[d]; attr eps. Shared with D3-Lite.
class HostGatedRmsNorm final : public HostOp {
public:
  HostGatedRmsNorm() : HostOp(OpKind::kGatedRmsNorm) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = In(ctx, s, 0, e);
    NpuTensor* z = In(ctx, s, 1, e);
    if (x == nullptr || z == nullptr)
      return false;
    if (weights_.empty() || weights_[0].cols == 0 || x->cols % weights_[0].cols != 0 ||
        z->rows != x->rows || z->cols != x->cols)
      return Fail(e, "gated_rms_norm: shape mismatch");
    const std::size_t d = weights_[0].cols;
    std::vector<float> out = x->host;
    GatedRmsNorm(out.data(), x->cols, z->host.data(), z->cols, x->rows, x->cols / d, d,
                 weights_[0].data, static_cast<float>(s.Attr("eps", 1e-6)));
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = x->rows, cols = x->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
};

/// adaLN pieces on [T, D] tensors with per-channel (1 x D) vectors. attr mode 0: modulate,
/// out = x * (1 + scale) [+ shift]; inputs x, scale[, shift]. mode 1: gated residual, out = h +
/// g * y with g = gate or tanh(gate) (attr tanh); inputs h, y, gate. Shared by Z-Image and FLUX.
class HostAdaLnModulate final : public HostOp {
public:
  HostAdaLnModulate() : HostOp(OpKind::kAdaLnModulate) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = In(ctx, s, 0, e);
    NpuTensor* a = In(ctx, s, 1, e);
    if (x == nullptr || a == nullptr)
      return false;
    const bool gated = s.Attr("mode", 0.0) != 0.0;
    NpuTensor* b = s.in.size() > 2 ? In(ctx, s, 2, e) : nullptr;
    const std::size_t D = x->cols;
    std::vector<float> out = x->host;
    if (!gated) {
      if (a->host.size() != D || (b != nullptr && b->host.size() != D))
        return Fail(e, "adaln_modulate: scale/shift must be 1 x D");
      AdaLnModulate(out.data(), x->rows, D, a->host.data(), b != nullptr ? b->host.data() : nullptr);
    } else {
      if (b == nullptr || a->host.size() != x->host.size() || b->host.size() != D)
        return Fail(e, "adaln_modulate: gated residual needs h, y, gate");
      GatedResidualAdd(out.data(), a->host.data(), x->rows, D, b->host.data(), s.Attr("tanh", 0.0) != 0.0);
    }
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = x->rows;
    o->rows = rows;
    o->cols = D;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
};

/// GeGLU: out = gelu(gate) * up (tanh approximation; attr exact=1 for erf). Inputs gate, up.
class HostGeGlu final : public HostOp {
public:
  HostGeGlu() : HostOp(OpKind::kGeGlu) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* g = In(ctx, s, 0, e);
    NpuTensor* u = In(ctx, s, 1, e);
    if (g == nullptr || u == nullptr)
      return false;
    if (g->host.size() != u->host.size())
      return Fail(e, "geglu: shape mismatch");
    std::vector<float> out(g->host.size());
    GeGlu(g->host.data(), u->host.data(), out.data(), out.size(), s.Attr("exact", 0.0) != 0.0);
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = g->rows, cols = g->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
};

/// Snake: y = x + sin(x * exp(alpha))^2 / (exp(beta) + 1e-9) per channel (weights alpha, beta,
/// both log-scale as stored in the checkpoint). Shared with the TTS vocoder.
class HostSnake final : public HostOp {
public:
  HostSnake() : HostOp(OpKind::kSnake) {}
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx, std::string* e) override {
    if (!HostOp::Prepare(s, ctx, e))
      return false;
    if (weights_.size() < 2 || weights_[0].cols != weights_[1].cols)
      return Fail(e, "snake: needs alpha and beta of equal width");
    const std::size_t c = weights_[0].cols;
    ea_.resize(c);
    ib_.resize(c);
    for (std::size_t i = 0; i < c; ++i) {
      ea_[i] = std::exp(weights_[0].data[i]);
      ib_[i] = 1.0F / (std::exp(weights_[1].data[i]) + 1e-9F);
    }
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = In(ctx, s, 0, e);
    if (x == nullptr)
      return false;
    if (x->cols != ea_.size())
      return Fail(e, "snake: channel mismatch");
    std::vector<float> out(x->host.size());
    for (std::size_t r = 0; r < x->rows; ++r)
      SnakeRow(&x->host[r * x->cols], ea_.data(), ib_.data(), &out[r * x->cols], x->cols);
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = x->rows, cols = x->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
  void Release() override {
    HostOp::Release();
    ea_.clear();
    ib_.clear();
  }

private:
  std::vector<float> ea_, ib_;
};

class HostAttention final : public HostOp {
public:
  HostAttention() : HostOp(OpKind::kAttention) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* q = In(ctx, s, 0, e);
    NpuTensor* k = In(ctx, s, 1, e);
    NpuTensor* v = In(ctx, s, 2, e);
    if (q == nullptr || k == nullptr || v == nullptr)
      return false;
    const std::size_t H = static_cast<std::size_t>(s.Attr("heads")),
                      KVH = static_cast<std::size_t>(
                          s.Attr("kv_heads", double(H))),
                      hd = static_cast<std::size_t>(s.Attr("head_dim"));
    if (H == 0 || hd == 0 || q->cols != H * hd || k->cols != KVH * hd ||
        v->cols != KVH * hd)
      return Fail(e, "attention shape mismatch");
    npu::HostAttentionParams ap;
    ap.n = q->rows;
    ap.heads = H;
    ap.kv_heads = KVH;
    ap.head_dim = hd;
    ap.scale = 1.0F / std::sqrt(static_cast<float>(hd));
    ap.causal = s.Attr("causal") != 0.0;
    std::vector<float> ctxv(q->rows * H * hd);
    npu::HostAttention(q->host.data(), k->host.data(), v->host.data(), ap,
                       ctxv.data());
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = q->rows;
    o->rows = rows;
    o->cols = H * hd;
    o->where = Device::kHost;
    o->host = std::move(ctxv);
    return true;
  }
};

class HostPool final : public HostOp {
public:
  explicit HostPool() : HostOp(OpKind::kPool) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    const int mode = static_cast<int>(s.Attr("mode"));  // 0 cls, 1 mean, 2 last
    std::vector<float> out(in->cols, 0.0F);
    if (mode == 0) {
      std::copy(in->host.begin(), in->host.begin() + in->cols, out.begin());
    } else if (mode == 2) {
      std::copy(in->host.begin() + (in->rows - 1) * in->cols, in->host.end(),
                out.begin());
    } else {
      for (std::size_t r = 0; r < in->rows; ++r)
        for (std::size_t c = 0; c < in->cols; ++c)
          out[c] += in->host[r * in->cols + c];
      for (auto& x : out)
        x /= static_cast<float>(in->rows);
    }
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t cols = in->cols;
    o->rows = 1;
    o->cols = cols;
    o->where = Device::kHost;
    o->host = std::move(out);
    return true;
  }
};

}  // namespace

/// out = x / sqrt(mean(x^2) + 1e-6) * weight for a 1024-wide row (vendor
/// kernel).
class NpuRmsNormOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kRmsNorm; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "rms_norm"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    if (rt_ == nullptr || !rt_->gemm()->HasRmsNorm())
      return Fail(e, "the RMSNorm kernel is not available");
    if (std::abs(s.Attr("eps", 1e-6) - 1e-6) > 1e-12)
      return Fail(e, "the RMSNorm kernel has eps fixed at 1e-6");
    WeightView w;
    if (s.weights.empty() || !ctx.weights->Find(s.weights[0], &w) ||
        w.data == nullptr)
      return Fail(e, "rms_norm needs a weight");
    width_ = w.rows * w.cols;
    if (width_ == 0 || width_ % 1024 != 0 || width_ > 4096 ||
        !rt_->gemm()->HasRmsNorm(width_))
      return Fail(e, "rms_norm needs a 1024/2048/3072/4096-wide weight");
    return rt_->gemm()->MakeRmsWeight(w.data, &w_, e, width_);
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr || x->cols != width_)
      return Fail(e, "rms_norm: input missing or not " +
                         std::to_string(width_) + " wide");
    const auto a = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    auto c = rt_->Acquire(x->rows, width_, e);
    double ms = 0;
    if (c == nullptr ||
        !rt_->gemm()->RmsNorm(*a, w_, c.get(), &ms, e, width_))
      return false;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = x->rows;
    o->cols = width_;
    o->where = Device::kNpu;
    o->host.clear();
    o->device = std::move(c);
    return true;
  }
  void Release() override { w_ = NpuDeviceAffine{}; }

private:
  HrxNpuRuntime* rt_{nullptr};
  NpuDeviceAffine w_;
  std::size_t width_{1024};
};

/// Per-head RMSNorm (Qwen3 QK-norm): every head_dim-wide head of a row is
/// normalized with the same weight.
class NpuQkNormOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kQkNorm; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "rms_norm"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    hd_ = static_cast<std::size_t>(s.Attr("head_dim"));
    if (rt_ == nullptr || !rt_->gemm()->HasRmsNorm(hd_))
      return Fail(e, "no per-head RMSNorm kernel for this head_dim");
    if (std::abs(s.Attr("eps", 1e-6) - 1e-6) > 1e-12)
      return Fail(e, "the RMSNorm kernel has eps fixed at 1e-6");
    WeightView w;
    if (s.weights.empty() || !ctx.weights->Find(s.weights[0], &w) ||
        w.data == nullptr || w.rows * w.cols != hd_)
      return Fail(e, "qk_norm needs a head_dim-wide weight");
    return rt_->gemm()->MakeRmsWeight(w.data, &w_, e, hd_);
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr || x->cols % hd_ != 0)
      return Fail(e, "qk_norm: input missing or not a multiple of head_dim");
    const auto a = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    auto c = rt_->Acquire(x->rows, x->cols, e);
    double ms = 0;
    if (c == nullptr || !rt_->gemm()->RmsNorm(*a, w_, c.get(), &ms, e, hd_))
      return false;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = x->rows;
    o->cols = x->cols;
    o->where = Device::kNpu;
    o->host.clear();
    o->device = std::move(c);
    return true;
  }
  void Release() override { w_ = NpuDeviceAffine{}; }

private:
  HrxNpuRuntime* rt_{nullptr};
  std::size_t hd_{0};
  NpuDeviceAffine w_;
};

/// out = silu(gate) * up on the device (in[0] = gate, in[1] = up).
class NpuSwiGluOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kSwiGlu; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "swiglu"; }
  bool Prepare(const OpSpec&, OpPrepareContext& ctx, std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    if (rt_ == nullptr || !rt_->gemm()->HasMul() ||
        !rt_->gemm()->HasAct(NpuDeviceGemm::Act::kSilu))
      return Fail(e, "the SiLU or mul kernel is not available");
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* g = s.in.size() == 2 ? ctx.tensors->Get(s.in[0]) : nullptr;
    NpuTensor* u = s.in.size() == 2 ? ctx.tensors->Get(s.in[1]) : nullptr;
    if (g == nullptr || u == nullptr || g->rows != u->rows ||
        g->cols != u->cols)
      return Fail(e, "swiglu: needs gate and up of one shape");
    const auto ga = std::static_pointer_cast<NpuDeviceMatrix>(g->device);
    const auto ua = std::static_pointer_cast<NpuDeviceMatrix>(u->device);
    double ms = 0;
    if (rt_->gemm()->HasSwiGlu()) {  // overlay: silu(gate) * up in one dispatch
      auto fused = rt_->Acquire(g->rows, g->cols, e);
      if (fused == nullptr ||
          !rt_->gemm()->SwiGlu(*ga, *ua, fused.get(), &ms, e))
        return false;
      NpuTensor* o = ctx.tensors->Put(s.out[0]);
      o->rows = g->rows;
      o->cols = g->cols;
      o->where = Device::kNpu;
      o->host.clear();
      o->device = std::move(fused);
      return true;
    }
    auto act = rt_->Acquire(g->rows, g->cols, e);
    auto c = act != nullptr ? rt_->Acquire(g->rows, g->cols, e) : nullptr;
    if (c == nullptr ||
        !rt_->gemm()->Activate(NpuDeviceGemm::Act::kSilu, *ga, act.get(), &ms,
                               e) ||
        !rt_->gemm()->Mul(*act, *ua, c.get(), &ms, e))
      return false;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = g->rows;
    o->cols = g->cols;
    o->where = Device::kNpu;
    o->host.clear();
    o->device = std::move(c);
    return true;
  }
  void Release() override {}

private:
  HrxNpuRuntime* rt_{nullptr};
};

/// Rotary embedding of every head of the input (attrs: head_dim, theta, pos0).
class NpuRopeOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kRope; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "rope"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    hd_ = static_cast<std::size_t>(s.Attr("head_dim"));
    if (rt_ == nullptr || !rt_->gemm()->HasRope(hd_))
      return Fail(e, "no RoPE kernel for this head_dim");
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = ctx.tensors->Get(s.in[0]);
    if (x == nullptr)
      return Fail(e, "rope: input missing");
    const auto a = std::static_pointer_cast<NpuDeviceMatrix>(x->device);
    auto c = rt_->Acquire(x->rows, x->cols, e);
    double ms = 0;
    if (c == nullptr ||
        !rt_->gemm()->Rope(
            *a, hd_, static_cast<std::size_t>(s.Attr("pos0", 0)) + ctx.pos0,
            s.Attr("theta", 10000.0), c.get(), &ms, e))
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
  HrxNpuRuntime* rt_{nullptr};
  std::size_t hd_{0};
};

void RegisterBuiltinOps(NpuOpLibrary* lib) {
  lib->Register(OpKind::kLinear, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuLinearOp>(); });
  lib->Register(OpKind::kEmbed, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuEmbedBoundary>();
  });
  lib->Register(OpKind::kEmbed, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostEmbed>(); });
  using Act = NpuDeviceGemm::Act;
  lib->Register(OpKind::kGelu, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kGelu, Act::kGelu);
  });
  lib->Register(OpKind::kTanh, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kTanh, Act::kTanh);
  });
  lib->Register(OpKind::kSigmoid, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kSigmoid, Act::kSigmoid);
  });
  lib->Register(OpKind::kSilu, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuGeluOp>(OpKind::kSilu, Act::kSilu);
  });
  lib->Register(OpKind::kRmsNorm, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuRmsNormOp>(); });
  lib->Register(OpKind::kQkNorm, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuQkNormOp>(); });
  lib->Register(OpKind::kArgmax, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuArgMaxOp>(); });
  lib->Register(OpKind::kRope, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuRopeOp>(); });
  lib->Register(OpKind::kSwiGlu, Device::kNpu,
                [](const OpSpec&) { return std::make_unique<NpuSwiGluOp>(); });
  lib->Register(OpKind::kLayerNorm, Device::kNpu, [](const OpSpec&) {
    return std::make_unique<NpuLayerNormOp>();
  });
  lib->Register(OpKind::kLayerNorm, Device::kHost, [](const OpSpec&) {
    return std::make_unique<HostLayerNorm>();
  });
  lib->Register(OpKind::kGelu, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGelu>(); });
  lib->Register(OpKind::kL2Norm, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostL2Norm>(); });
  lib->Register(OpKind::kGroupNorm, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGroupNorm>(); });
  lib->Register(OpKind::kDepthwiseConv1d, Device::kHost, [](const OpSpec&) {
    return std::make_unique<HostDepthwiseConv1d>();
  });
  lib->Register(OpKind::kGatedRmsNorm, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGatedRmsNorm>(); });
  lib->Register(OpKind::kAdaLnModulate, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostAdaLnModulate>(); });
  lib->Register(OpKind::kGeGlu, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostGeGlu>(); });
  lib->Register(OpKind::kSnake, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostSnake>(); });
  lib->Register(OpKind::kResidual, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostResidual>(); });
  lib->Register(OpKind::kAttention, Device::kNpu,
                [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
                  const double heads = sp.Attr("heads");
                  const double hd = sp.Attr("head_dim");
                  const bool gqa = sp.Attr("kv_heads", heads) != heads;
                  // d=64: bidirectional multi-head; d=128: causal
                  // (grouped-query allowed) or bidirectional multi-head, when
                  // bundles exist
                  if (hd != 64.0 && hd != 128.0)
                    return nullptr;
                  if (hd == 64.0 && (sp.Attr("causal") != 0.0 || gqa))
                    return nullptr;
                  if (hd == 128.0 && sp.Attr("causal") == 0.0 && gqa)
                    return nullptr;
                  if (sp.Attr("max_context") != 0.0)
                    return std::make_unique<NpuCachedAttentionOp>();
                  return std::make_unique<NpuAttentionOp>();
                });
  lib->Register(OpKind::kAttention, Device::kHost, [](const OpSpec&) {
    return std::make_unique<HostAttention>();
  });
  lib->Register(OpKind::kPool, Device::kNpu,
                [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
                  const int mode = static_cast<int>(sp.Attr("mode"));
                  if (mode == 1)
                    return std::make_unique<NpuMeanPoolBoundary>();
                  if (mode == 3)
                    return std::make_unique<NpuLastRowOp>();
                  if (mode == 4)
                    return std::make_unique<NpuRowPoolBoundary>(false, true);
                  return std::make_unique<NpuRowPoolBoundary>(mode == 2);
                });
  lib->Register(OpKind::kPool, Device::kHost,
                [](const OpSpec&) { return std::make_unique<HostPool>(); });
}

}  // namespace mbufo::core::npu::engine
