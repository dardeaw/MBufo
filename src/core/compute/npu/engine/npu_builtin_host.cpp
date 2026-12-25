#include <algorithm>
#include <atomic>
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
    // caller-supplied rows (a tensor named "embeds", n x d): the lookup is
    // skipped (audio / prompt embeddings fed straight into a decoder)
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
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    std::vector<float> out;
    if (o != in)
      out = std::move(o->host);  // storage the caller may have provided
    out.resize(in->rows * in->cols);
    std::atomic<bool> ok{true};
    PoolFor(
        in->rows,
        [&](std::size_t b, std::size_t end) {
          for (std::size_t r = b; r < end; ++r)
            if (!core::ln::LayerNorm(
                    std::span<const float>(in->host.data() + r * in->cols,
                                           in->cols),
                    std::span<const float>(weights_[0].data, in->cols),
                    std::span<const float>(weights_[1].data, in->cols), eps,
                    std::span<float>(out.data() + r * in->cols, in->cols)))
              ok = false;
        },
        8);
    if (!ok)
      return Fail(e, "layer norm failed");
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

/// Row-wise L2 normalisation (out = in / ||in||): the shared module behind the
/// embedding models' final unit-norm step; the maths is
/// core::embedding::L2Normalize. A zero or non-finite row is refused, never
/// turned into a silent zero embedding.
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

/// GroupNorm on a channels-last [positions, channels] tensor (weights: gamma,
/// beta), attrs groups (32), eps (1e-6), silu (0/1, fused activation). Shared
/// with the VAE decoder.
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

/// Depthwise conv1d on a token-major [T, C] tensor. Weights: w [C*K]
/// (checkpoint order [C][K]) and optional bias [C]; attrs k, stride (1), causal
/// (1), silu (0). Shared with the D3-Lite linear-attention conv and the TTS
/// vocoder (npu_host_conv1d.hpp).
class HostDepthwiseConv1d final : public HostOp {
public:
  HostDepthwiseConv1d() : HostOp(OpKind::kDepthwiseConv1d) {}
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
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
    sp.stride =
        std::max<std::size_t>(1, static_cast<std::size_t>(s.Attr("stride", 1)));
    sp.causal = s.Attr("causal", 1.0) != 0.0;
    sp.silu = s.Attr("silu", 0.0) != 0.0;
    const std::size_t To = (in->rows + sp.stride - 1) / sp.stride;
    std::vector<float> out(To * c_);
    DepthwiseConv1d(in->host.data(), in->rows, c_, c_, wt_.data(),
                    weights_.size() > 1 ? weights_[1].data : nullptr, sp,
                    out.data(), c_);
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

/// 2-D convolution on NHWC activations ([H*W, cin] -> [Ho*Wo, cout], host
/// tensors). Weights: [cout, cin/groups, kh, kw] (Paddle / PyTorch layout,
/// flattened) and an optional bias [cout]. Attrs: h, w (input size), cin, cout;
/// kernel kh, kw (or k for a square one); stride_h, stride_w (or stride);
/// padding: pad_mode 0 (default) = explicit pad_h, pad_w on both sides (default
/// kh/2, kw/2 = "same" for odd kernels), pad_mode 1 = Paddle/TF SAME (extra
/// pixel at the bottom / right); groups (1, or cin = cout for depthwise). NPU
/// only (dense, groups 1): group (pixel group, default 1) and npu_share (0 =
/// all on the NPU; 0 < s < 1 = the first s of the output pixels on the NPU
/// while the host fp32 GEMM computes the rest at the same time).
struct ConvGeometry {
  std::size_t h{0}, w{0}, kh{3}, kw{3}, cin{0}, cout{0}, groups{1};
  Conv2dGeom geo;
  bool Read(const OpSpec& s, const WeightView& wt, std::string* e) {
    h = static_cast<std::size_t>(s.Attr("h"));
    w = static_cast<std::size_t>(s.Attr("w"));
    const std::size_t k = static_cast<std::size_t>(s.Attr("k", 3));
    kh = static_cast<std::size_t>(s.Attr("kh", double(k)));
    kw = static_cast<std::size_t>(s.Attr("kw", double(k)));
    const std::size_t st =
        std::max<std::size_t>(1, static_cast<std::size_t>(s.Attr("stride", 1)));
    const std::size_t sh = std::max<std::size_t>(
        1, static_cast<std::size_t>(s.Attr("stride_h", double(st))));
    const std::size_t sw = std::max<std::size_t>(
        1, static_cast<std::size_t>(s.Attr("stride_w", double(st))));
    cin = static_cast<std::size_t>(s.Attr("cin"));
    cout = static_cast<std::size_t>(s.Attr("cout"));
    groups =
        std::max<std::size_t>(1, static_cast<std::size_t>(s.Attr("groups", 1)));
    if (h == 0 || w == 0 || cin == 0 || cout == 0 || kh == 0 || kw == 0)
      return Fail(e, "conv: needs h, w, cin, cout and a kernel");
    if (groups != 1 && !(groups == cin && cout == cin))
      return Fail(
          e, "conv: groups must be 1 or depthwise (groups == cin == cout)");
    if (wt.rows * wt.cols != cout * (cin / groups) * kh * kw)
      return Fail(e, "conv: weight is not cout * cin/groups * kh * kw values");
    if (s.Attr("pad_mode", 0) != 0) {
      geo = Conv2dGeom::Same(h, w, kh, kw, sh, sw);
    } else {
      geo = Conv2dGeom::Explicit(
          static_cast<std::size_t>(s.Attr("pad_h", double(kh / 2))),
          static_cast<std::size_t>(s.Attr("pad_w", double(kw / 2))), sh, sw);
    }
    return true;
  }
  [[nodiscard]] std::size_t Ho() const { return geo.Ho(h, kh); }
  [[nodiscard]] std::size_t Wo() const { return geo.Wo(w, kw); }
};

bool PutConvOutput(OpRunContext& ctx, const OpSpec& s, std::size_t rows,
                   std::size_t cols, std::vector<float> y) {
  NpuTensor* o = ctx.tensors->Put(s.out[0]);
  o->rows = rows;
  o->cols = cols;
  o->where = Device::kHost;
  o->device.reset();
  o->host = std::move(y);
  return true;
}

class HostConv2d final : public HostOp {
public:
  HostConv2d() : HostOp(OpKind::kConv) {}
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    if (!HostOp::Prepare(s, ctx, e))
      return false;
    if (weights_.empty())
      return Fail(e, "conv without a weight");
    if (!geo_.Read(s, weights_[0], e))
      return false;
    const float* bias = weights_.size() > 1 ? weights_[1].data : nullptr;
    if (geo_.groups > 1) {  // depthwise
      dw_ = DepthwiseWeightsTapMajor2d(weights_[0].data, geo_.cin, geo_.kh,
                                       geo_.kw);
      dw_bias_.assign(geo_.cout, 0.0F);
      if (bias != nullptr)
        std::copy(bias, bias + geo_.cout, dw_bias_.begin());
      return true;
    }
    return PackConv2dRect(nullptr, weights_[0].data, bias, geo_.cin, geo_.cout,
                          geo_.kh, geo_.kw, &cw_, e, /*cpu_only=*/true);
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    if (in->rows != geo_.h * geo_.w || in->cols != geo_.cin)
      return Fail(e, "conv: input is not [h*w, cin]");
    std::vector<float> y(geo_.Ho() * geo_.Wo() * geo_.cout);
    if (geo_.groups > 1) {
      DepthwiseConv2dNhwc(in->host.data(), geo_.h, geo_.w, geo_.cin, dw_.data(),
                          dw_bias_.data(), geo_.kh, geo_.kw, geo_.geo,
                          y.data());
    } else if (!RunConv2dNhwcGeom(nullptr, cw_, geo_.geo, in->host.data(),
                                  geo_.h, geo_.w, y.data(), nullptr, e)) {
      return false;
    }
    return PutConvOutput(ctx, s, geo_.Ho() * geo_.Wo(), geo_.cout,
                         std::move(y));
  }
  void Release() override {
    HostOp::Release();
    cw_ = Conv2dWeights{};
    dw_.clear();
    dw_bias_.clear();
  }

private:
  ConvGeometry geo_;
  Conv2dWeights cw_;
  std::vector<float> dw_, dw_bias_;
};

class NpuConv2dOp final : public INpuOp {
public:
  OpKind kind() const noexcept override { return OpKind::kConv; }
  Device device() const noexcept override { return Device::kNpu; }
  std::string_view package() const noexcept override { return "quant_gemm"; }
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    rt_ = dynamic_cast<HrxNpuRuntime*>(ctx.runtime);
    if (rt_ == nullptr)
      return Fail(e, "conv needs the HRX runtime");
    if (s.weights.empty())
      return Fail(e, "conv without a weight");
    WeightView w, b;
    if (!ctx.weights->Find(s.weights[0], &w) || w.data == nullptr)
      return Fail(e, "missing weight " + s.weights[0]);
    const bool has_bias = s.weights.size() > 1;
    if (has_bias && (!ctx.weights->Find(s.weights[1], &b) || b.data == nullptr))
      return Fail(e, "missing bias " + s.weights[1]);
    if (!geo_.Read(s, w, e))
      return false;
    share_ = s.Attr("npu_share", 0.0);
    const std::size_t group =
        std::max<std::size_t>(1, static_cast<std::size_t>(s.Attr("group", 1)));
    const float* bias = has_bias ? b.data : nullptr;
    if (!PackConv2dRect(rt_->quant(), w.data, bias, geo_.cin, geo_.cout,
                        geo_.kh, geo_.kw, &npu_w_, e, false, group))
      return false;
    if (share_ > 0.0 && share_ < 1.0)
      return PackConv2dRect(nullptr, w.data, bias, geo_.cin, geo_.cout, geo_.kh,
                            geo_.kw, &cpu_w_, e, /*cpu_only=*/true);
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = ctx.tensors->Get(s.in.empty() ? std::string() : s.in[0]);
    if (in == nullptr)
      return Fail(e, "input missing");
    if (in->where != Device::kHost)
      return Fail(e, "conv reads a host activation (im2col is a host gather)");
    if (in->rows != geo_.h * geo_.w || in->cols != geo_.cin)
      return Fail(e, "conv: input is not [h*w, cin]");
    std::vector<float> y(geo_.Ho() * geo_.Wo() * geo_.cout);
    double npu_ms = 0;
    const bool ok =
        share_ > 0.0 && share_ < 1.0
            ? RunConv2dNhwcHeteroGeom(rt_->quant(), npu_w_, cpu_w_, geo_.geo,
                                      in->host.data(), geo_.h, geo_.w, y.data(),
                                      share_, &npu_ms, e)
            : RunConv2dNhwcGeom(rt_->quant(), npu_w_, geo_.geo, in->host.data(),
                                geo_.h, geo_.w, y.data(), &npu_ms, e);
    return ok && PutConvOutput(ctx, s, geo_.Ho() * geo_.Wo(), geo_.cout,
                               std::move(y));
  }
  void Release() override {
    npu_w_ = Conv2dWeights{};
    cpu_w_ = Conv2dWeights{};
  }

private:
  HrxNpuRuntime* rt_{nullptr};
  ConvGeometry geo_;
  Conv2dWeights npu_w_, cpu_w_;
  double share_{0.0};
};

/// Transposed convolution with kernel == stride and no padding (the 2x2
/// stride-2 up-sampling of the DB head): [h*w, cin] -> [h*kh*w*kw, cout].
/// Weight [cin, cout, kh, kw] (Paddle layout), optional bias [cout]. Attrs: h,
/// w, cin, cout, kh, kw (or k; stride must equal the kernel).
class HostConvTranspose2d final : public HostOp {
public:
  HostConvTranspose2d() : HostOp(OpKind::kConvTranspose) {}
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    if (!HostOp::Prepare(s, ctx, e))
      return false;
    if (weights_.empty())
      return Fail(e, "conv_transpose without a weight");
    h_ = static_cast<std::size_t>(s.Attr("h"));
    w_ = static_cast<std::size_t>(s.Attr("w"));
    cin_ = static_cast<std::size_t>(s.Attr("cin"));
    cout_ = static_cast<std::size_t>(s.Attr("cout"));
    const std::size_t k = static_cast<std::size_t>(s.Attr("k", 2));
    kh_ = static_cast<std::size_t>(s.Attr("kh", double(k)));
    kw_ = static_cast<std::size_t>(s.Attr("kw", double(k)));
    const std::size_t st =
        static_cast<std::size_t>(s.Attr("stride", double(k)));
    if (h_ == 0 || w_ == 0 || cin_ == 0 || cout_ == 0 || kh_ == 0 || kw_ == 0 ||
        weights_[0].rows * weights_[0].cols != cin_ * cout_ * kh_ * kw_)
      return Fail(e,
                  "conv_transpose: needs h, w, cin, cout, kernel and a [cin, "
                  "cout, kh, kw] weight");
    if (st != kh_ || st != kw_)
      return Fail(e,
                  "conv_transpose: only kernel == stride (non-overlapping) is "
                  "implemented");
    nk_ = ConvTransposeWeightsNK(weights_[0].data, cin_, cout_, kh_, kw_);
    bias_n_.assign(kh_ * kw_ * cout_, 0.0F);
    if (weights_.size() > 1)
      for (std::size_t t = 0; t < kh_ * kw_; ++t)
        std::copy(weights_[1].data, weights_[1].data + cout_,
                  bias_n_.begin() + t * cout_);
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    if (in->rows != h_ * w_ || in->cols != cin_)
      return Fail(e, "conv_transpose: input is not [h*w, cin]");
    std::vector<float> y(h_ * kh_ * w_ * kw_ * cout_);
    if (!ConvTransposeNhwc(in->host.data(), h_, w_, cin_, cout_, kh_, kw_,
                           nk_.data(), bias_n_.data(), y.data()))
      return Fail(e,
                  "conv_transpose: host GEMM unavailable (libopenblaso.so.0)");
    return PutConvOutput(ctx, s, h_ * kh_ * w_ * kw_, cout_, std::move(y));
  }
  void Release() override {
    HostOp::Release();
    nk_.clear();
    bias_n_.clear();
  }

private:
  std::size_t h_{0}, w_{0}, cin_{0}, cout_{0}, kh_{0}, kw_{0};
  std::vector<float> nk_, bias_n_;
};

/// Element-wise activations on the host (relu, SiLU/swish, sigmoid): in-shape =
/// out-shape, any layout.
class HostActivation final : public HostOp {
public:
  explicit HostActivation(OpKind k) : HostOp(k) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* a = In(ctx, s, 0, e);
    if (a == nullptr)
      return false;
    std::vector<float> y(a->host.size());
    const float* x = a->host.data();
    const std::size_t n = y.size();
    const OpKind k = kind_;
    PoolFor(
        n,
        [&](std::size_t b, std::size_t en) {
          for (std::size_t i = b; i < en; ++i) {
            const float v = x[i];
            y[i] = k == OpKind::kRelu ? (v > 0.0F ? v : 0.0F)
                   : k == OpKind::kSigmoid
                       ? 1.0F / (1.0F + std::exp(-v))
                       : v / (1.0F + std::exp(-v));  // kSilu = swish
          }
        },
        4096);
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = a->rows, cols = a->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(y);
    return true;
  }
};

/// y = x * scale + bias (scalar attrs `scale`, `bias`; Paddle `scale` op with
/// bias_after_scale).
class HostScale final : public HostOp {
public:
  HostScale() : HostOp(OpKind::kScale) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* a = In(ctx, s, 0, e);
    if (a == nullptr)
      return false;
    const float sc = static_cast<float>(s.Attr("scale", 1.0)),
                bi = static_cast<float>(s.Attr("bias", 0.0));
    std::vector<float> y(a->host.size());
    for (std::size_t i = 0; i < y.size(); ++i)
      y[i] = a->host[i] * sc + bi;
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = a->rows, cols = a->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(y);
    return true;
  }
};

/// Per-channel y[p, c] = x[p, c] * scale[c] + shift[c] on a [pixels, C]
/// activation (a batch norm that is not folded into a convolution). Weights:
/// scale [C], shift [C].
class HostAffine final : public HostOp {
public:
  HostAffine() : HostOp(OpKind::kAffine) {}
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
    if (!HostOp::Prepare(s, ctx, e))
      return false;
    if (weights_.size() != 2 || weights_[0].rows * weights_[0].cols !=
                                    weights_[1].rows * weights_[1].cols)
      return Fail(e, "affine needs scale and shift of the same length");
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* a = In(ctx, s, 0, e);
    if (a == nullptr)
      return false;
    const std::size_t C = weights_[0].rows * weights_[0].cols;
    if (a->cols != C)
      return Fail(e, "affine: channel count mismatch");
    const float* sc = weights_[0].data;
    const float* sh = weights_[1].data;
    std::vector<float> y(a->host.size());
    const float* x = a->host.data();
    PoolFor(
        a->rows,
        [&](std::size_t b, std::size_t en) {
          for (std::size_t r = b; r < en; ++r)
            for (std::size_t c = 0; c < C; ++c)
              y[r * C + c] = x[r * C + c] * sc[c] + sh[c];
        },
        64);
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    const std::size_t rows = a->rows, cols = a->cols;
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(y);
    return true;
  }
};

/// Max pooling on an NHWC activation [h*w, c]. Attrs: h, w, k (or kh, kw),
/// stride (or stride_h, stride_w), pad_h, pad_w (explicit, default 0), pad_mode
/// 1 = Paddle/TF SAME (out = ceil(in/stride)), ceil_mode. Padded positions
/// never win (they are skipped, as in Paddle's max pool).
class HostMaxPool2d final : public HostOp {
public:
  HostMaxPool2d() : HostOp(OpKind::kMaxPool2d) {}
  bool Prepare(const OpSpec& s, OpPrepareContext&, std::string* e) override {
    h_ = static_cast<std::size_t>(s.Attr("h"));
    w_ = static_cast<std::size_t>(s.Attr("w"));
    const std::size_t k = static_cast<std::size_t>(s.Attr("k", 2));
    kh_ = static_cast<std::size_t>(s.Attr("kh", double(k)));
    kw_ = static_cast<std::size_t>(s.Attr("kw", double(k)));
    const std::size_t st =
        static_cast<std::size_t>(s.Attr("stride", double(k)));
    sh_ = static_cast<std::size_t>(s.Attr("stride_h", double(st)));
    sw_ = static_cast<std::size_t>(s.Attr("stride_w", double(st)));
    if (h_ == 0 || w_ == 0 || kh_ == 0 || kw_ == 0 || sh_ == 0 || sw_ == 0)
      return Fail(e, "max_pool2d: needs h, w, kernel, stride");
    const bool same = s.Attr("pad_mode", 0) != 0,
               ceil_mode = s.Attr("ceil_mode", 0) != 0;
    auto axis = [&](std::size_t in, std::size_t kk, std::size_t ss,
                    std::size_t pad, std::size_t* out, std::size_t* before) {
      if (same) {
        *out = (in + ss - 1) / ss;
        const std::size_t total =
            (*out - 1) * ss + kk > in ? (*out - 1) * ss + kk - in : 0;
        *before = total / 2;
      } else {
        const std::size_t span = in + 2 * pad >= kk ? in + 2 * pad - kk : 0;
        *out = (ceil_mode ? (span + ss - 1) / ss : span / ss) + 1;
        *before = pad;
      }
    };
    axis(h_, kh_, sh_, static_cast<std::size_t>(s.Attr("pad_h", 0)), &oh_,
         &pt_);
    axis(w_, kw_, sw_, static_cast<std::size_t>(s.Attr("pad_w", 0)), &ow_,
         &pl_);
    return true;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* a = In(ctx, s, 0, e);
    if (a == nullptr)
      return false;
    if (a->rows != h_ * w_)
      return Fail(e, "max_pool2d: input is not [h*w, c]");
    const std::size_t C = a->cols;
    std::vector<float> y(oh_ * ow_ * C);
    const float* x = a->host.data();
    PoolFor(
        oh_,
        [&](std::size_t b, std::size_t en) {
          for (std::size_t oy = b; oy < en; ++oy)
            for (std::size_t ox = 0; ox < ow_; ++ox) {
              float* out = y.data() + (oy * ow_ + ox) * C;
              std::fill(out, out + C, -std::numeric_limits<float>::infinity());
              for (std::size_t ky = 0; ky < kh_; ++ky) {
                const std::ptrdiff_t yy =
                    std::ptrdiff_t(oy * sh_ + ky) - std::ptrdiff_t(pt_);
                if (yy < 0 || yy >= std::ptrdiff_t(h_))
                  continue;
                for (std::size_t kx = 0; kx < kw_; ++kx) {
                  const std::ptrdiff_t xx =
                      std::ptrdiff_t(ox * sw_ + kx) - std::ptrdiff_t(pl_);
                  if (xx < 0 || xx >= std::ptrdiff_t(w_))
                    continue;
                  const float* in =
                      x + (std::size_t(yy) * w_ + std::size_t(xx)) * C;
                  for (std::size_t c = 0; c < C; ++c)
                    out[c] = std::max(out[c], in[c]);
                }
              }
            }
        },
        4);
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = oh_ * ow_;
    o->cols = C;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(y);
    return true;
  }

private:
  std::size_t h_{0}, w_{0}, kh_{0}, kw_{0}, sh_{0}, sw_{0}, oh_{0}, ow_{0},
      pt_{0}, pl_{0};
};

/// Nearest-neighbour upsample of an NHWC activation: [h*w, c] -> [h*w*scale^2,
/// c]. Attrs h, w, scale (default 2).
class HostUpsample final : public HostOp {
public:
  HostUpsample() : HostOp(OpKind::kUpsample) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* in = In(ctx, s, 0, e);
    if (in == nullptr)
      return false;
    const std::size_t h = static_cast<std::size_t>(s.Attr("h")),
                      w = static_cast<std::size_t>(s.Attr("w"));
    const std::size_t sc =
        std::max<std::size_t>(1, static_cast<std::size_t>(s.Attr("scale", 2)));
    if (h == 0 || w == 0 || in->rows != h * w)
      return Fail(e, "upsample: input is not [h*w, c]");
    const std::size_t c = in->cols, ow = w * sc;
    std::vector<float> out(h * sc * ow * c);
    for (std::size_t y = 0; y < h * sc; ++y)
      for (std::size_t x = 0; x < ow; ++x)
        std::memcpy(&out[(y * ow + x) * c],
                    &in->host[((y / sc) * w + x / sc) * c], c * sizeof(float));
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = h * sc * ow;
    o->cols = c;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
};

/// Channel concat of NHWC activations with the same number of pixels: [P, c0]
/// ++ [P, c1] ++ ... -> [P, sum c].
class HostConcat final : public HostOp {
public:
  HostConcat() : HostOp(OpKind::kConcat) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    if (s.in.size() < 2)
      return Fail(e, "concat needs two or more inputs");
    std::vector<NpuTensor*> ins;
    std::size_t cols = 0;
    for (std::size_t i = 0; i < s.in.size(); ++i) {
      NpuTensor* t = In(ctx, s, i, e);
      if (t == nullptr)
        return false;
      if (t->rows != (ins.empty() ? t->rows : ins[0]->rows))
        return Fail(e, "concat: pixel counts differ");
      ins.push_back(t);
      cols += t->cols;
    }
    const std::size_t rows = ins[0]->rows;
    std::vector<float> out(rows * cols);
    std::size_t off = 0;
    for (const NpuTensor* t : ins) {
      for (std::size_t r = 0; r < rows; ++r)
        std::memcpy(&out[r * cols + off], &t->host[r * t->cols],
                    t->cols * sizeof(float));
      off += t->cols;
    }
    NpuTensor* o = ctx.tensors->Put(s.out[0]);
    o->rows = rows;
    o->cols = cols;
    o->where = Device::kHost;
    o->device.reset();
    o->host = std::move(out);
    return true;
  }
};

/// Gated RMSNorm: out = w * rmsnorm(x) * silu(z), per group of d = w.cols
/// channels (heads = cols / d). Inputs x, z ([T, cols]); weight w[d]; attr eps.
/// Shared with D3-Lite.
class HostGatedRmsNorm final : public HostOp {
public:
  HostGatedRmsNorm() : HostOp(OpKind::kGatedRmsNorm) {}
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    NpuTensor* x = In(ctx, s, 0, e);
    NpuTensor* z = In(ctx, s, 1, e);
    if (x == nullptr || z == nullptr)
      return false;
    if (weights_.empty() || weights_[0].cols == 0 ||
        x->cols % weights_[0].cols != 0 || z->rows != x->rows ||
        z->cols != x->cols)
      return Fail(e, "gated_rms_norm: shape mismatch");
    const std::size_t d = weights_[0].cols;
    std::vector<float> out = x->host;
    GatedRmsNorm(out.data(), x->cols, z->host.data(), z->cols, x->rows,
                 x->cols / d, d, weights_[0].data,
                 static_cast<float>(s.Attr("eps", 1e-6)));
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

/// adaLN pieces on [T, D] tensors with per-channel (1 x D) vectors. attr mode
/// 0: modulate, out = x * (1 + scale) [+ shift]; inputs x, scale[, shift]. mode
/// 1: gated residual, out = h + g * y with g = gate or tanh(gate) (attr tanh);
/// inputs h, y, gate. Shared by Z-Image and FLUX.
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
      AdaLnModulate(out.data(), x->rows, D, a->host.data(),
                    b != nullptr ? b->host.data() : nullptr);
    } else {
      if (b == nullptr || a->host.size() != x->host.size() ||
          b->host.size() != D)
        return Fail(e, "adaln_modulate: gated residual needs h, y, gate");
      GatedResidualAdd(out.data(), a->host.data(), x->rows, D, b->host.data(),
                       s.Attr("tanh", 0.0) != 0.0);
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

/// GeGLU: out = gelu(gate) * up (tanh approximation; attr exact=1 for erf).
/// Inputs gate, up.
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
    GeGlu(g->host.data(), u->host.data(), out.data(), out.size(),
          s.Attr("exact", 0.0) != 0.0);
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

/// Snake: y = x + sin(x * exp(alpha))^2 / (exp(beta) + 1e-9) per channel
/// (weights alpha, beta, both log-scale as stored in the checkpoint). Shared
/// with the TTS vocoder.
class HostSnake final : public HostOp {
public:
  HostSnake() : HostOp(OpKind::kSnake) {}
  bool Prepare(const OpSpec& s, OpPrepareContext& ctx,
               std::string* e) override {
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
      SnakeRow(&x->host[r * x->cols], ea_.data(), ib_.data(), &out[r * x->cols],
               x->cols);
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

std::unique_ptr<INpuOp> MakeNpuEmbedBoundary() {
  return std::make_unique<NpuEmbedBoundary>();
}
std::unique_ptr<INpuOp> MakeNpuConv2dOp() {
  return std::make_unique<NpuConv2dOp>();
}
std::unique_ptr<INpuOp> MakeHostEmbed() {
  return std::make_unique<HostEmbed>();
}
std::unique_ptr<INpuOp> MakeHostLayerNorm() {
  return std::make_unique<HostLayerNorm>();
}
std::unique_ptr<INpuOp> MakeHostGelu() {
  return std::make_unique<HostGelu>();
}
std::unique_ptr<INpuOp> MakeHostResidual() {
  return std::make_unique<HostResidual>();
}
std::unique_ptr<INpuOp> MakeHostL2Norm() {
  return std::make_unique<HostL2Norm>();
}
std::unique_ptr<INpuOp> MakeHostGroupNorm() {
  return std::make_unique<HostGroupNorm>();
}
std::unique_ptr<INpuOp> MakeHostDepthwiseConv1d() {
  return std::make_unique<HostDepthwiseConv1d>();
}
std::unique_ptr<INpuOp> MakeHostGatedRmsNorm() {
  return std::make_unique<HostGatedRmsNorm>();
}
std::unique_ptr<INpuOp> MakeHostAdaLnModulate() {
  return std::make_unique<HostAdaLnModulate>();
}
std::unique_ptr<INpuOp> MakeHostGeGlu() {
  return std::make_unique<HostGeGlu>();
}
std::unique_ptr<INpuOp> MakeHostSnake() {
  return std::make_unique<HostSnake>();
}
std::unique_ptr<INpuOp> MakeHostConv2d() {
  return std::make_unique<HostConv2d>();
}
std::unique_ptr<INpuOp> MakeHostConvTranspose2d() {
  return std::make_unique<HostConvTranspose2d>();
}
std::unique_ptr<INpuOp> MakeHostActivation(OpKind kind) {
  return std::make_unique<HostActivation>(kind);
}
std::unique_ptr<INpuOp> MakeHostScale() {
  return std::make_unique<HostScale>();
}
std::unique_ptr<INpuOp> MakeHostAffine() {
  return std::make_unique<HostAffine>();
}
std::unique_ptr<INpuOp> MakeHostMaxPool2d() {
  return std::make_unique<HostMaxPool2d>();
}
std::unique_ptr<INpuOp> MakeHostUpsample() {
  return std::make_unique<HostUpsample>();
}
std::unique_ptr<INpuOp> MakeHostConcat() {
  return std::make_unique<HostConcat>();
}
std::unique_ptr<INpuOp> MakeHostAttention() {
  return std::make_unique<HostAttention>();
}
std::unique_ptr<INpuOp> MakeHostPool() {
  return std::make_unique<HostPool>();
}

}  // namespace mbufo::core::npu::engine
