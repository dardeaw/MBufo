#pragma once
// AutoencoderKL decoder (Z-Image / FLUX.2 VAE: latent 16, blocks 128/256/512/512,
// 2 layers per block, 32-group norms) with every convolution and Linear on the
// NPU (im2col GEMM, npu_conv2d.hpp). GroupNorm, SiLU, the nearest-neighbour
// upsample, the residual adds and the mid-block softmax attention are host
// elementwise / data-movement steps for now.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

class NpuVaeDecoder {
public:
  struct Prof {
    double gn_ms{0}, att_ms{0}, up_ms{0}, conv_ms{0}, add_ms{0};
  } prof;
  static double Ms(std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - a).count();
  }
  bool Open(const std::string& vae_dir, NpuQuantGemmEngine* eng,
            std::string* err) {
    eng_ = eng;
    return NpuShardReader::OpenDir(vae_dir, &rd_, err);
  }

  /// z: [16, H, W] (already un-scaled latent) -> img: [3, 8H, 8W].
  bool Decode(const std::vector<float>& z, std::size_t H, std::size_t W,
              std::vector<float>* img, double* npu_ms, std::string* err) {
    npu_ms_ = npu_ms;
    err_ = err;
    prof = Prof{};
    std::vector<float> x;
    std::size_t c = 16, h = H, w = W;
    if (!Conv("decoder.conv_in", 16, 512, 3, z, h, w, &x))
      return false;
    c = 512;
    if (!Resnet("decoder.mid_block.resnets.0", c, c, &x, h, w) ||
        !MidAttention("decoder.mid_block.attentions.0", c, &x, h, w) ||
        !Resnet("decoder.mid_block.resnets.1", c, c, &x, h, w))
      return false;
    const std::size_t outc[4] = {512, 512, 256, 128};
    for (std::size_t b = 0; b < 4; ++b) {
      const std::string p = "decoder.up_blocks." + std::to_string(b);
      for (std::size_t r = 0; r < 3; ++r) {
        if (!Resnet(p + ".resnets." + std::to_string(r), c, outc[b], &x, h, w))
          return false;
        c = outc[b];
      }
      if (b < 3) {
        const auto tu = std::chrono::steady_clock::now();
        std::vector<float> up(c * 4 * h * w);
        for (std::size_t ch = 0; ch < c; ++ch)
          for (std::size_t y = 0; y < 2 * h; ++y)
            for (std::size_t xx = 0; xx < 2 * w; ++xx)
              up[(ch * 2 * h + y) * 2 * w + xx] = x[(ch * h + y / 2) * w + xx / 2];
        h *= 2;
        w *= 2;
        prof.up_ms += Ms(tu);
        std::vector<float> y;
        if (!Conv(p + ".upsamplers.0.conv", c, c, 3, up, h, w, &y))
          return false;
        x = std::move(y);
      }
    }
    GroupNormSilu("decoder.conv_norm_out", c, h, w, &x);
    return Conv("decoder.conv_out", 128, 3, 3, x, h, w, img);
  }

private:
  bool Load(const std::string& name, std::size_t n, std::vector<float>* out) {
    return rd_.ReadF32(name, n, out, err_);
  }

  Conv2dWeights* Weights(const std::string& name, std::size_t cin,
                         std::size_t cout, std::size_t k) {
    auto it = cache_.find(name);
    if (it != cache_.end())
      return it->second.get();
    std::vector<float> w, b;
    if (!Load(name + ".weight", cout * cin * k * k, &w) ||
        !Load(name + ".bias", cout, &b))
      return nullptr;
    auto cw = std::make_unique<Conv2dWeights>();
    if (!PackConv2d(eng_, w.data(), b.data(), cin, cout, k, cw.get(), err_))
      return nullptr;
    return cache_.emplace(name, std::move(cw)).first->second.get();
  }

  bool Conv(const std::string& name, std::size_t cin, std::size_t cout,
            std::size_t k, const std::vector<float>& x, std::size_t h,
            std::size_t w, std::vector<float>* y) {
    Conv2dWeights* cw = Weights(name, cin, cout, k);
    if (cw == nullptr)
      return false;
    const auto t0 = std::chrono::steady_clock::now();
    y->assign(cout * h * w, 0.0F);
    const bool ok = RunConv2d(eng_, *cw, x.data(), h, w, y->data(), npu_ms_, err_);
    prof.conv_ms += Ms(t0);
    return ok;
  }

  void GroupNorm(const std::string& name, std::size_t c, std::size_t h,
                 std::size_t w, std::vector<float>* x) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> g, b;
    Load(name + ".weight", c, &g);
    Load(name + ".bias", c, &b);
    const std::size_t groups = 32, cg = c / groups, hw = h * w;
    for (std::size_t gi = 0; gi < groups; ++gi) {
      double s = 0, s2 = 0;
      for (std::size_t ch = gi * cg; ch < (gi + 1) * cg; ++ch)
        for (std::size_t i = 0; i < hw; ++i) {
          const double v = (*x)[ch * hw + i];
          s += v;
          s2 += v * v;
        }
      const double n = double(cg * hw), mean = s / n;
      const double inv = 1.0 / std::sqrt(s2 / n - mean * mean + 1e-6);
      for (std::size_t ch = gi * cg; ch < (gi + 1) * cg; ++ch)
        for (std::size_t i = 0; i < hw; ++i) {
          float& v = (*x)[ch * hw + i];
          v = float((v - mean) * inv * g[ch] + b[ch]);
        }
    }
    prof.gn_ms += Ms(t0);
  }
  void GroupNormSilu(const std::string& name, std::size_t c, std::size_t h,
                     std::size_t w, std::vector<float>* x) {
    GroupNorm(name, c, h, w, x);
    const auto t0 = std::chrono::steady_clock::now();
    for (auto& v : *x)
      v = v / (1.0F + std::exp(-v));
    prof.gn_ms += Ms(t0);
  }

  bool Resnet(const std::string& p, std::size_t cin, std::size_t cout,
              std::vector<float>* x, std::size_t h, std::size_t w) {
    std::vector<float> t = *x, t2;
    GroupNormSilu(p + ".norm1", cin, h, w, &t);
    if (!Conv(p + ".conv1", cin, cout, 3, t, h, w, &t2))
      return false;
    GroupNormSilu(p + ".norm2", cout, h, w, &t2);
    if (!Conv(p + ".conv2", cout, cout, 3, t2, h, w, &t))
      return false;
    std::vector<float> sc;
    if (cin != cout) {
      if (!Conv(p + ".conv_shortcut", cin, cout, 1, *x, h, w, &sc))
        return false;
    } else {
      sc = *x;
    }
    for (std::size_t i = 0; i < t.size(); ++i)
      t[i] += sc[i];
    *x = std::move(t);
    return true;
  }

  // single-head self-attention over the h*w pixels (GroupNorm first), the
  // q/k/v/out projections are 1x1 convs on the NPU
  bool MidAttention(const std::string& p, std::size_t c, std::vector<float>* x,
                    std::size_t h, std::size_t w) {
    std::vector<float> n = *x;
    GroupNorm(p + ".group_norm", c, h, w, &n);
    const std::size_t hw = h * w;
    std::vector<float> q, k, v;
    auto proj = [&](const char* nm, const std::vector<float>& in,
                    std::vector<float>* out) -> bool {
      // Linear weights are [c, c]; a 1x1 conv with the same weights
      Conv2dWeights* cw = ProjWeights(p + nm, c);
      if (cw == nullptr)
        return false;
      out->assign(c * hw, 0.0F);
      return RunConv2d(eng_, *cw, in.data(), h, w, out->data(), npu_ms_, err_);
    };
    if (!proj(".to_q", n, &q) || !proj(".to_k", n, &k) || !proj(".to_v", n, &v))
      return false;
    const auto ta = std::chrono::steady_clock::now();
    std::vector<float> o(c * hw, 0.0F), s(hw);
    const float scale = 1.0F / std::sqrt(float(c));
    for (std::size_t i = 0; i < hw; ++i) {
      float mx = -1e30F;
      for (std::size_t j = 0; j < hw; ++j) {
        double d = 0;
        for (std::size_t ch = 0; ch < c; ++ch)
          d += double(q[ch * hw + i]) * k[ch * hw + j];
        s[j] = float(d) * scale;
        mx = std::max(mx, s[j]);
      }
      double sum = 0;
      for (std::size_t j = 0; j < hw; ++j) {
        s[j] = std::exp(s[j] - mx);
        sum += s[j];
      }
      for (std::size_t ch = 0; ch < c; ++ch) {
        double d = 0;
        for (std::size_t j = 0; j < hw; ++j)
          d += double(s[j]) * v[ch * hw + j];
        o[ch * hw + i] = float(d / sum);
      }
    }
    prof.att_ms += Ms(ta);
    std::vector<float> y;
    Conv2dWeights* cw = ProjWeights(p + ".to_out.0", c);
    if (cw == nullptr)
      return false;
    y.assign(c * hw, 0.0F);
    if (!RunConv2d(eng_, *cw, o.data(), h, w, y.data(), npu_ms_, err_))
      return false;
    for (std::size_t i = 0; i < x->size(); ++i)
      (*x)[i] += y[i];
    return true;
  }

  Conv2dWeights* ProjWeights(const std::string& name, std::size_t c) {
    auto it = cache_.find(name);
    if (it != cache_.end())
      return it->second.get();
    std::vector<float> w, b;
    if (!Load(name + ".weight", c * c, &w) || !Load(name + ".bias", c, &b))
      return nullptr;
    auto cw = std::make_unique<Conv2dWeights>();
    if (!PackConv2d(eng_, w.data(), b.data(), c, c, 1, cw.get(), err_))
      return nullptr;
    return cache_.emplace(name, std::move(cw)).first->second.get();
  }

  NpuQuantGemmEngine* eng_{nullptr};
  NpuShardReader rd_;
  std::map<std::string, std::unique_ptr<Conv2dWeights>> cache_;
  double* npu_ms_{nullptr};
  std::string* err_{nullptr};
};

}  // namespace mbufo::core::npu
