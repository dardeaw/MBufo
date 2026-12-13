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
    if (c == nullptr || !rt_->gemm()->RmsNorm(*a, w_, c.get(), &ms, e, width_))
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

}  // namespace

std::unique_ptr<INpuOp> MakeNpuRmsNormOp() {
  return std::make_unique<NpuRmsNormOp>();
}
std::unique_ptr<INpuOp> MakeNpuQkNormOp() {
  return std::make_unique<NpuQkNormOp>();
}
std::unique_ptr<INpuOp> MakeNpuSwiGluOp() {
  return std::make_unique<NpuSwiGluOp>();
}
std::unique_ptr<INpuOp> MakeNpuRopeOp() {
  return std::make_unique<NpuRopeOp>();
}

}  // namespace mbufo::core::npu::engine
