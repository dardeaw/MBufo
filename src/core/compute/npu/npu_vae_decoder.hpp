#pragma once
// AutoencoderKL decoder (Z-Image / FLUX.2 VAE: latent 16, blocks 128/256/512/512,
// 2 layers per block, 32-group norms) with every convolution and Linear on the
// NPU (im2col GEMM, npu_conv2d.hpp). Activations are NHWC ([H*W, C]) all the
// way; GroupNorm, SiLU, the nearest-neighbour upsample, the residual adds and
// the mid-block softmax attention are multithreaded host steps for now.

#include <algorithm>
#include <algorithm>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iterator>
#include <cmath>
#include <cstring>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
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
    lat_c_ = 16;
    post_quant_ = false;
    // config.json: latent_channels (16 Z-Image, 32 FLUX.2) and use_post_quant_conv (FLUX.2).
    std::ifstream cf(vae_dir + "/config.json");
    std::string cfg((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
    cfg.erase(std::remove_if(cfg.begin(), cfg.end(), [](unsigned char ch) { return std::isspace(ch); }), cfg.end());
    const auto lp = cfg.find("\"latent_channels\":");
    if (lp != std::string::npos)
      lat_c_ = static_cast<std::size_t>(std::strtoul(cfg.c_str() + lp + 18, nullptr, 10));
    post_quant_ = cfg.find("\"use_post_quant_conv\":true") != std::string::npos;
    // decoder_block_out_channels (e.g. FLUX.2 [128,256,512,512], MOSS
    // [96,192,384,384]): up-block outputs run deepest-first.
    {
      const std::string key = "\"decoder_block_out_channels\":[";
      const std::size_t kp = cfg.find(key);
      if (kp != std::string::npos) {
        std::vector<std::size_t> chans;
        const char* cur = cfg.c_str() + kp + key.size();
        while (*cur != '\0' && *cur != ']') {
          if (*cur >= '0' && *cur <= '9') {
            chans.push_back(std::strtoul(cur, const_cast<char**>(&cur), 10));
          } else {
            ++cur;
          }
        }
        if (chans.size() == 4) {
          up_outc_[0] = chans[3]; up_outc_[1] = chans[2]; up_outc_[2] = chans[1]; up_outc_[3] = chans[0];
        }
      }
    }
    return NpuShardReader::OpenDir(vae_dir, &rd_, err);
  }

  /// Latent channels of the opened VAE (16 or 32).
  std::size_t latent_channels() const { return lat_c_; }

  /// z: [latent_channels, H, W] (already un-scaled latent) -> img: [3, 8H, 8W] (NCHW).
  bool Decode(const std::vector<float>& z, std::size_t H, std::size_t W,
              std::vector<float>* img, double* npu_ms, std::string* err) {
    npu_ms_ = npu_ms;
    err_ = err;
    prof = Prof{};
    std::size_t c = lat_c_, h = H, w = W;
    std::vector<float> x(h * w * c);
    PoolFor(h * w, [&](std::size_t b, std::size_t e) {
      for (std::size_t p = b; p < e; ++p)
        for (std::size_t ch = 0; ch < c; ++ch)
          x[p * c + ch] = z[ch * h * w + p];
    }, 1024);
    std::vector<float> t;
    if (post_quant_) {  // 1x1 conv c->c on the host (tiny: c*c MACs per pixel)
      if (pq_w_.empty() &&
          (!Load("post_quant_conv.weight", c * c, &pq_w_) || !Load("post_quant_conv.bias", c, &pq_b_)))
        return false;
      std::vector<float> y(x.size());
      PoolFor(h * w, [&](std::size_t b, std::size_t e) {
        for (std::size_t p = b; p < e; ++p)
          for (std::size_t o = 0; o < c; ++o) {
            float acc = pq_b_[o];
            for (std::size_t i = 0; i < c; ++i) acc += pq_w_[o * c + i] * x[p * c + i];
            y[p * c + o] = acc;
          }
      }, 256);
      x = std::move(y);
    }
    if (!Conv("decoder.conv_in", lat_c_, up_outc_[0], 3, x, h, w, &t))
      return false;
    x = std::move(t);
    c = up_outc_[0];
    if (!Resnet("decoder.mid_block.resnets.0", c, c, &x, h, w) ||
        !MidAttention("decoder.mid_block.attentions.0", c, &x, h, w) ||
        !Resnet("decoder.mid_block.resnets.1", c, c, &x, h, w))
      return false;
    const std::size_t* outc = up_outc_;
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
        const std::size_t w2 = 2 * w;
        PoolFor(h, [&](std::size_t b0, std::size_t e0) {
          const std::size_t row_bytes = w2 * c * sizeof(float);
          for (std::size_t ry = b0; ry < e0; ++ry) {
            const float* src = x.data() + ry * w * c;
            float* dst0 = up.data() + (2 * ry) * w2 * c;
            for (std::size_t rx = 0; rx < w; ++rx) {
              const float* s = src + rx * c;
              std::memcpy(dst0 + (2 * rx) * c, s, c * sizeof(float));
              std::memcpy(dst0 + (2 * rx + 1) * c, s, c * sizeof(float));
            }
            std::memcpy(dst0 + w2 * c, dst0, row_bytes);
          }
        }, 4);
        h *= 2;
        w *= 2;
        prof.up_ms += Ms(tu);
        if (!Conv(p + ".upsamplers.0.conv", c, c, 3, up, h, w, &t))
          return false;
        x = std::move(t);
      }
    }
    GroupNorm("decoder.conv_norm_out", c, h, w, &x, true);
    if (!Conv("decoder.conv_out", up_outc_[3], 3, 3, x, h, w, &t))
      return false;
    img->assign(3 * h * w, 0.0F);
    PoolFor(h * w, [&](std::size_t b, std::size_t e) {
      for (std::size_t p = b; p < e; ++p)
        for (std::size_t ch = 0; ch < 3; ++ch)
          (*img)[ch * h * w + p] = t[p * 3 + ch];
    }, 4096);
    return true;
  }

private:
  std::size_t lat_c_{16};
  std::size_t up_outc_[4] = {512, 512, 256, 128};
  bool post_quant_{false};
  std::vector<float> pq_w_, pq_b_;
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
    if (!PackConv2d(eng_, w.data(), b.data(), cin, cout, k, cw.get(), err_, !npu_gemm_))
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
    y->resize(cout * h * w);
    const bool ok =
        RunConv2dNhwc(eng_, *cw, x.data(), h, w, y->data(), npu_ms_, err_);
    prof.conv_ms += Ms(t0);
    return ok;
  }

  // GroupNorm(32, eps 1e-6) on NHWC, optionally fused with SiLU
  void GroupNorm(const std::string& name, std::size_t c, std::size_t h,
                 std::size_t w, std::vector<float>* x, bool silu) {
    const auto t0 = std::chrono::steady_clock::now();
    auto it = gn_cache_.find(name);
    if (it == gn_cache_.end()) {
      std::vector<float> g, b;
      Load(name + ".weight", c, &g);
      Load(name + ".bias", c, &b);
      it = gn_cache_.emplace(name, std::make_pair(std::move(g), std::move(b))).first;
    }
    GroupNormChannelsLast(x->data(), h * w, c, 32, it->second.first.data(),
                          it->second.second.data(), 1e-6, silu);
    prof.gn_ms += Ms(t0);
  }

  bool Resnet(const std::string& p, std::size_t cin, std::size_t cout,
              std::vector<float>* x, std::size_t h, std::size_t w) {
    std::vector<float> t = *x, t2;
    GroupNorm(p + ".norm1", cin, h, w, &t, true);
    if (!Conv(p + ".conv1", cin, cout, 3, t, h, w, &t2))
      return false;
    GroupNorm(p + ".norm2", cout, h, w, &t2, true);
    if (!Conv(p + ".conv2", cout, cout, 3, t2, h, w, &t))
      return false;
    std::vector<float> sc;
    const std::vector<float>* scp = x;
    if (cin != cout) {
      if (!Conv(p + ".conv_shortcut", cin, cout, 1, *x, h, w, &sc))
        return false;
      scp = &sc;
    }
    const auto ta = std::chrono::steady_clock::now();
    PoolFor(t.size(), [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i)
        t[i] += (*scp)[i];
    }, 16384);
    prof.add_ms += Ms(ta);
    *x = std::move(t);
    return true;
  }

  // single-head self-attention over the h*w pixels (GroupNorm first); the
  // q/k/v/out projections are 1x1 convs on the NPU
  bool MidAttention(const std::string& p, std::size_t c, std::vector<float>* x,
                    std::size_t h, std::size_t w) {
    std::vector<float> n = *x;
    GroupNorm(p + ".group_norm", c, h, w, &n, false);
    const std::size_t hw = h * w;
    std::vector<float> q, k, v;
    auto proj = [&](const std::string& nm, const std::vector<float>& in,
                    std::vector<float>* out) -> bool {
      Conv2dWeights* cw = Weights(nm, c, c, 1);  // Linear [c,c] = 1x1 conv
      if (cw == nullptr)
        return false;
      out->resize(hw * c);
      return RunConv2dNhwc(eng_, *cw, in.data(), h, w, out->data(), npu_ms_, err_);
    };
    if (!proj(p + ".to_q", n, &q) || !proj(p + ".to_k", n, &k) ||
        !proj(p + ".to_v", n, &v))
      return false;
    const auto ta = std::chrono::steady_clock::now();
    std::vector<float> o(hw * c, 0.0F);
    const float scale = 1.0F / std::sqrt(float(c));
    if (const SgemmFn gemm = HostSgemmFn(); gemm != nullptr) {
      // Blocked: S = scale Q_b K^T, softmax rows, O_b = S V / sum.
      constexpr std::size_t kBlk = 256;
      std::vector<float> S(kBlk * hw), sums(kBlk);
      for (std::size_t i0 = 0; i0 < hw; i0 += kBlk) {
        const std::size_t bn = std::min(kBlk, hw - i0);
        gemm(101, 111, 112, int(bn), int(hw), int(c), scale, q.data() + i0 * c,
             int(c), k.data(), int(c), 0.0F, S.data(), int(hw));
        PoolFor(bn, [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r)
            sums[r] = SoftmaxExpRow(S.data() + r * hw, hw);
        }, 8);
        gemm(101, 111, 111, int(bn), int(c), int(hw), 1.0F, S.data(), int(hw),
             v.data(), int(c), 0.0F, o.data() + i0 * c, int(c));
        PoolFor(bn, [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            const float inv = 1.0F / sums[r];
            float* orow = o.data() + (i0 + r) * c;
            for (std::size_t ch = 0; ch < c; ++ch)
              orow[ch] *= inv;
          }
        }, 16);
      }
    } else
    PoolFor(hw, [&](std::size_t i0, std::size_t i1) {
      std::vector<float> s(hw);
      for (std::size_t i = i0; i < i1; ++i) {
        float mx = -1e30F;
        for (std::size_t j = 0; j < hw; ++j) {
          float d = 0;
          for (std::size_t ch = 0; ch < c; ++ch)
            d += q[i * c + ch] * k[j * c + ch];
          s[j] = d * scale;
          mx = std::max(mx, s[j]);
        }
        double sum = 0;
        for (std::size_t j = 0; j < hw; ++j) {
          s[j] = std::exp(s[j] - mx);
          sum += s[j];
        }
        const float inv = float(1.0 / sum);
        float* orow = o.data() + i * c;
        for (std::size_t j = 0; j < hw; ++j) {
          const float pj = s[j] * inv;
          const float* vr = v.data() + j * c;
          for (std::size_t ch = 0; ch < c; ++ch)
            orow[ch] += pj * vr[ch];
        }
      }
    }, 8);
    prof.att_ms += Ms(ta);
    std::vector<float> y;
    Conv2dWeights* cw = Weights(p + ".to_out.0", c, c, 1);
    if (cw == nullptr)
      return false;
    y.resize(hw * c);
    if (!RunConv2dNhwc(eng_, *cw, o.data(), h, w, y.data(), npu_ms_, err_))
      return false;
    PoolFor(x->size(), [&](std::size_t b, std::size_t e) {
      for (std::size_t i = b; i < e; ++i)
        (*x)[i] += y[i];
    }, 16384);
    return true;
  }

  NpuQuantGemmEngine* eng_{nullptr};
  NpuShardReader rd_;
  // Default: fp32 host GEMM (faster than the NPU for the VAE, Stage 52). MBUFO_VAE_NPU=1 selects the NPU GEMM.
  bool npu_gemm_{std::getenv("MBUFO_VAE_NPU") != nullptr};
  std::map<std::string, std::unique_ptr<Conv2dWeights>> cache_;
  std::map<std::string, std::pair<std::vector<float>, std::vector<float>>> gn_cache_;
  double* npu_ms_{nullptr};
  std::string* err_{nullptr};
};

}  // namespace mbufo::core::npu
