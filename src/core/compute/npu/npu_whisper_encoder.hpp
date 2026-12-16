#pragma once
// Whisper (large-v3-turbo geometry) audio encoder on the NPU quantized-GEMM
// engine. Weights come straight from a whisper.cpp ggml .bin. Linears and the
// two convolutions (im2col) run as engine GEMMs; attention uses the d=128 NPU
// flash kernel with head_dim 64 zero-padded to 128 (q pre-scaled by sqrt(2) to
// keep the 1/sqrt(64) score scale) and 20 heads padded to 24; LayerNorm, GELU,
// residuals stay on the host (parallel / AVX-512).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

class GgmlWhisperFile {
public:
  struct Info {
    std::vector<std::int32_t> dims;
    std::int32_t type{0};  // 0 f32, 1 f16
    std::uint64_t offset{0};
    std::size_t count{0};
  };
  std::int32_t hp[11]{};
  std::vector<std::string> vocab;

  bool Open(const std::string& path, std::string* err) {
    f_.open(path, std::ios::binary);
    if (!f_) {
      *err = "cannot open " + path;
      return false;
    }
    std::int32_t magic = 0;
    f_.read(reinterpret_cast<char*>(&magic), 4);
    if (magic != 0x67676d6c) {
      *err = "not a ggml file";
      return false;
    }
    f_.read(reinterpret_cast<char*>(hp), sizeof hp);
    std::int32_t nm = 0, nf = 0;
    f_.read(reinterpret_cast<char*>(&nm), 4);
    f_.read(reinterpret_cast<char*>(&nf), 4);
    f_.seekg(std::streamoff(nm) * nf * 4, std::ios::cur);
    std::int32_t nv = 0;
    f_.read(reinterpret_cast<char*>(&nv), 4);
    vocab.resize(static_cast<std::size_t>(nv));
    for (std::int32_t i = 0; i < nv; ++i) {
      std::int32_t l = 0;
      f_.read(reinterpret_cast<char*>(&l), 4);
      vocab[static_cast<std::size_t>(i)].resize(static_cast<std::size_t>(l));
      f_.read(vocab[static_cast<std::size_t>(i)].data(), l);
    }
    for (;;) {
      std::int32_t nd = 0, nl = 0, tt = 0;
      f_.read(reinterpret_cast<char*>(&nd), 4);
      if (!f_) break;
      f_.read(reinterpret_cast<char*>(&nl), 4);
      f_.read(reinterpret_cast<char*>(&tt), 4);
      Info in;
      in.type = tt;
      in.dims.resize(static_cast<std::size_t>(nd));
      f_.read(reinterpret_cast<char*>(in.dims.data()), 4 * nd);
      std::string name(static_cast<std::size_t>(nl), '\0');
      f_.read(name.data(), nl);
      in.count = 1;
      for (auto d : in.dims) in.count *= static_cast<std::size_t>(d);
      in.offset = static_cast<std::uint64_t>(f_.tellg());
      f_.seekg(std::streamoff(in.count * (tt == 0 ? 4 : 2)), std::ios::cur);
      tensors_[name] = in;
    }
    f_.clear();
    return true;
  }
  const Info* Find(const std::string& n) const {
    auto it = tensors_.find(n);
    return it == tensors_.end() ? nullptr : &it->second;
  }
  bool Read(const std::string& name, std::size_t expect, std::vector<float>* out,
            std::string* err) {
    const Info* in = Find(name);
    if (in == nullptr || in->count != expect) {
      *err = "tensor missing or wrong size: " + name;
      return false;
    }
    f_.clear();
    f_.seekg(std::streamoff(in->offset));
    out->resize(in->count);
    if (in->type == 0) {
      f_.read(reinterpret_cast<char*>(out->data()), std::streamsize(in->count * 4));
    } else {
      std::vector<std::uint16_t> h(in->count);
      f_.read(reinterpret_cast<char*>(h.data()), std::streamsize(in->count * 2));
      for (std::size_t i = 0; i < in->count; ++i) {
        const std::uint32_t s = (h[i] >> 15U) & 1U, e = (h[i] >> 10U) & 31U,
                            m = h[i] & 1023U;
        std::uint32_t bits;
        if (e == 0) {
          if (m == 0) bits = s << 31U;
          else {  // subnormal
            std::uint32_t ee = 127 - 15 + 1, mm = m;
            while ((mm & 1024U) == 0) { mm <<= 1U; --ee; }
            bits = (s << 31U) | (ee << 23U) | ((mm & 1023U) << 13U);
          }
        } else if (e == 31) bits = (s << 31U) | 0x7F800000U | (m << 13U);
        else bits = (s << 31U) | ((e - 15 + 127) << 23U) | (m << 13U);
        std::memcpy(&(*out)[i], &bits, 4);
      }
    }
    return static_cast<bool>(f_);
  }

private:
  std::ifstream f_;
  std::map<std::string, Info> tensors_;
};

class NpuWhisperEncoder {
public:
  static constexpr std::size_t kD = 1280, kFf = 5120, kHeads = 20, kHd = 64,
                               kLayers = 32, kMel = 128, kFramesIn = 3000,
                               kTokens = 1500;
  struct Prof {
    double conv_ms{0}, gemm_ms{0}, flash_ms{0}, ln_ms{0}, act_ms{0}, total_ms{0}, att_prep_ms{0}, att_call_ms{0}, att_post_ms{0};
  } prof;

  GgmlWhisperFile* file() { return &file_; }
  bool Init(NpuQuantGemmEngine* eng, const std::string& path, std::string* err) {
    eng_ = eng;
    if (!file_.Open(path, err)) return false;
    std::vector<float> w;
    auto pack = [&](const std::string& n, std::size_t N, std::size_t K,
                    QuantWeightMatrix* out) {
      if (!file_.Read(n, N * K, &w, err)) return false;
      graph::RoundBfp16Ebs8NK(w.data(), N, K);
      return eng_->PackMatrixNK(w.data(), N, K, NpuQuantMode::kQ8Bfp16, true, out,
                                err, true);
    };
    auto vec = [&](const std::string& n, std::size_t c, std::vector<float>* o) {
      return file_.Read(n, c, o, err);
    };
    // conv1: ggml [cout][cin][k] -> tap-major K, K padded to 512.
    {
      if (!file_.Read("encoder.conv1.weight", 1280 * 128 * 3, &w, err)) return false;
      std::vector<float> wp(1280 * 512, 0.0F);
      for (std::size_t co = 0; co < 1280; ++co)
        for (std::size_t ci = 0; ci < 128; ++ci)
          for (std::size_t t = 0; t < 3; ++t)
            wp[co * 512 + t * 128 + ci] = w[(co * 128 + ci) * 3 + t];
      graph::RoundBfp16Ebs8NK(wp.data(), 1280, 512);
      if (!eng_->PackMatrixNK(wp.data(), 1280, 512, NpuQuantMode::kQ8Bfp16, true,
                              &conv1_, err, true))
        return false;
      if (!file_.Read("encoder.conv2.weight", 1280 * 1280 * 3, &w, err)) return false;
      wp.assign(1280 * 3840, 0.0F);
      for (std::size_t co = 0; co < 1280; ++co)
        for (std::size_t ci = 0; ci < 1280; ++ci)
          for (std::size_t t = 0; t < 3; ++t)
            wp[co * 3840 + t * 1280 + ci] = w[(co * 1280 + ci) * 3 + t];
      graph::RoundBfp16Ebs8NK(wp.data(), 1280, 3840);
      if (!eng_->PackMatrixNK(wp.data(), 1280, 3840, NpuQuantMode::kQ8Bfp16, true,
                              &conv2_, err, true))
        return false;
    }
    if (!vec("encoder.conv1.bias", 1280, &b1_) ||
        !vec("encoder.conv2.bias", 1280, &b2_) ||
        !vec("encoder.positional_embedding", kTokens * kD, &pos_) ||
        !vec("encoder.ln_post.weight", kD, &lnp_w_) ||
        !vec("encoder.ln_post.bias", kD, &lnp_b_))
      return false;
    layers_.resize(kLayers);
    for (std::size_t l = 0; l < kLayers; ++l) {
      const std::string p = "encoder.blocks." + std::to_string(l) + ".";
      Layer& L = layers_[l];
      if (!pack(p + "attn.query.weight", kD, kD, &L.q) ||
          !pack(p + "attn.key.weight", kD, kD, &L.k) ||
          !pack(p + "attn.value.weight", kD, kD, &L.v) ||
          !pack(p + "attn.out.weight", kD, kD, &L.o) ||
          !pack(p + "mlp.0.weight", kFf, kD, &L.f1) ||
          !pack(p + "mlp.2.weight", kD, kFf, &L.f2) ||
          !vec(p + "attn.query.bias", kD, &L.bq) ||
          !vec(p + "attn.value.bias", kD, &L.bv) ||
          !vec(p + "attn.out.bias", kD, &L.bo) ||
          !vec(p + "mlp.0.bias", kFf, &L.b1) ||
          !vec(p + "mlp.2.bias", kD, &L.b2) ||
          !vec(p + "attn_ln.weight", kD, &L.aw) ||
          !vec(p + "attn_ln.bias", kD, &L.ab) ||
          !vec(p + "mlp_ln.weight", kD, &L.mw) || !vec(p + "mlp_ln.bias", kD, &L.mb))
        return false;
    }
    return true;
  }

  /// mel: [128, 3000] mel-major (WhisperFeatureExtractor layout). out: [1500, 1280].
  bool Encode(const std::vector<float>& mel, std::vector<float>* out,
              std::string* err) {
    using Clock = std::chrono::steady_clock;
    auto ms = [](Clock::time_point t) {
      return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    prof = Prof{};
    std::fprintf(stderr, "[dbg] Encode entry mel=%zu\n", mel.size());
    const auto t_all = Clock::now();
    static const bool host_attn = std::getenv("NPU_WHISPER_HOST_ATTN") != nullptr;
    auto t0 = Clock::now();
    // conv1: im2col [3000, 512]
    std::vector<float> a(kFramesIn * 512, 0.0F), c(kFramesIn * kD);
    ParFor(kFramesIn, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t tap = 0; tap < 3; ++tap) {
          const std::ptrdiff_t s = std::ptrdiff_t(t + tap) - 1;
          if (s < 0 || s >= std::ptrdiff_t(kFramesIn)) continue;
          for (std::size_t m = 0; m < kMel; ++m)
            a[t * 512 + tap * 128 + m] = mel[m * kFramesIn + std::size_t(s)];
        }
    }, 64);
    double g = 0;
    std::fprintf(stderr, "[dbg] conv1 Gemm start\n");
    if (!eng_->Gemm(a.data(), kFramesIn, conv1_, c.data(), b1_.data(), &g, err))
      return false;
    std::fprintf(stderr, "[dbg] conv1 Gemm done\n");
    ParFor(c.size(), [&](std::size_t b, std::size_t e) {
      GeluErf(c.data() + b, c.data() + b, e - b);
    }, 8192);
    // conv2 stride 2: im2col [1500, 3840]
    std::vector<float> a2(kTokens * 3840), x(kTokens * kD);
    ParFor(kTokens, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t tap = 0; tap < 3; ++tap) {
          const std::ptrdiff_t s = std::ptrdiff_t(2 * t + tap) - 1;
          float* dst = a2.data() + t * 3840 + tap * kD;
          if (s < 0 || s >= std::ptrdiff_t(kFramesIn))
            std::memset(dst, 0, kD * sizeof(float));
          else
            std::memcpy(dst, c.data() + std::size_t(s) * kD, kD * sizeof(float));
        }
    }, 64);
    std::fprintf(stderr, "[dbg] conv2 Gemm start\n");
    if (!eng_->Gemm(a2.data(), kTokens, conv2_, x.data(), b2_.data(), &g, err))
      return false;
    std::fprintf(stderr, "[dbg] conv2 Gemm done\n");
    ParFor(x.size(), [&](std::size_t b, std::size_t e) {
      GeluErf(x.data() + b, x.data() + b, e - b);
      for (std::size_t i = b; i < e; ++i) x[i] += pos_[i];
    }, 8192);
    prof.conv_ms = ms(t0);

    std::vector<float> h(kTokens * kD), q, k, v, o, f1, f2;
    std::vector<float> qp(kTokens * kHeads * 128), kp(kTokens * kHeads * 128),
        vp(kTokens * kHeads * 128), cp(kTokens * kHeads * 128), ctx(kTokens * kD);
    std::fill(qp.begin(), qp.end(), 0.0F);
    std::fill(kp.begin(), kp.end(), 0.0F);
    std::fill(vp.begin(), vp.end(), 0.0F);
    q.resize(kTokens * kD); k.resize(kTokens * kD); v.resize(kTokens * kD);
    o.resize(kTokens * kD); f1.resize(kTokens * kFf); f2.resize(kTokens * kD);
    auto gemm = [&](const std::vector<float>& A, const QuantWeightMatrix& W,
                    const std::vector<float>& bias, std::vector<float>* C) {
      const auto t = Clock::now();
      const bool ok = eng_->Gemm(A.data(), kTokens, W, C->data(),
                                 bias.empty() ? nullptr : bias.data(), &g, err);
      prof.gemm_ms += ms(t);
      return ok;
    };
    const std::vector<float> none;
    for (std::size_t l = 0; l < kLayers; ++l) {
      Layer& L = layers_[l];
      auto t = Clock::now();
      LayerNorm(x, L.aw, L.ab, &h);
      prof.ln_ms += ms(t);
      if (!gemm(h, L.q, L.bq, &q) || !gemm(h, L.k, none, &k) ||
          !gemm(h, L.v, L.bv, &v))
        return false;
      t = Clock::now();
      bool done = false;
      if (!host_attn) {
        const auto tp0 = Clock::now();
        const float qs = 1.41421356F;  // kernel scale is 1/sqrt(128), want 1/sqrt(64)
        ParFor(kTokens, [&](std::size_t b, std::size_t e) {
          for (std::size_t r = b; r < e; ++r)
            for (std::size_t hh = 0; hh < kHeads; ++hh) {
              const std::size_t s = r * kD + hh * kHd, d = r * kHeads * 128 + hh * 128;
              for (std::size_t i = 0; i < kHd; ++i) {
                qp[d + i] = q[s + i] * qs;
                kp[d + i] = k[s + i];
                vp[d + i] = v[s + i];
              }
            }
        }, 32);
        prof.att_prep_ms += ms(tp0);
        std::string fe;
        const auto tp1 = Clock::now();
        const bool fok = eng_->FlashAttention(qp.data(), kp.data(), vp.data(), kTokens, kHeads,
                                 cp.data(), &fe);
        prof.att_call_ms += ms(tp1);
        if (fok) {
          const auto tp2 = Clock::now();
          ParFor(kTokens, [&](std::size_t b, std::size_t e) {
            for (std::size_t r = b; r < e; ++r)
              for (std::size_t hh = 0; hh < kHeads; ++hh)
                std::memcpy(&ctx[r * kD + hh * kHd], &cp[r * kHeads * 128 + hh * 128],
                            kHd * sizeof(float));
          }, 32);
          prof.att_post_ms += ms(tp2);
          done = true;
        } else if (l == 0) {
          std::fprintf(stderr, "[whisper] flash unavailable (%s), host attention\n",
                       fe.c_str());
        }
      }
      if (!done) {
        HostAttentionParams ap;
        ap.n = kTokens; ap.heads = kHeads; ap.kv_heads = kHeads; ap.head_dim = kHd;
        ap.scale = 0.125F;
        HostAttention(q.data(), k.data(), v.data(), ap, ctx.data());
      }
      prof.flash_ms += ms(t);
      if (!gemm(ctx, L.o, L.bo, &o)) return false;
      t = Clock::now();
      ParFor(x.size(), [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) x[i] += o[i];
      }, 16384);
      LayerNorm(x, L.mw, L.mb, &h);
      prof.ln_ms += ms(t);
      if (!gemm(h, L.f1, L.b1, &f1)) return false;
      t = Clock::now();
      ParFor(f1.size(), [&](std::size_t b, std::size_t e) {
        GeluErf(f1.data() + b, f1.data() + b, e - b);
      }, 16384);
      prof.act_ms += ms(t);
      const auto t2 = Clock::now();
      if (!eng_->Gemm(f1.data(), kTokens, L.f2, f2.data(), L.b2.data(), &g, err))
        return false;
      prof.gemm_ms += ms(t2);
      ParFor(x.size(), [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) x[i] += f2[i];
      }, 16384);
    }
    LayerNorm(x, lnp_w_, lnp_b_, out);
    prof.total_ms = ms(t_all);
    return true;
  }

private:
  struct Layer {
    QuantWeightMatrix q, k, v, o, f1, f2;
    std::vector<float> bq, bv, bo, b1, b2, aw, ab, mw, mb;
  };
  static void LayerNorm(const std::vector<float>& x, const std::vector<float>& w,
                        const std::vector<float>& b, std::vector<float>* y) {
    y->resize(x.size());
    ParFor(kTokens, [&](std::size_t r0, std::size_t r1) {
      for (std::size_t r = r0; r < r1; ++r) {
        const float* p = x.data() + r * kD;
        double s = 0, ss = 0;
        for (std::size_t i = 0; i < kD; ++i) { s += p[i]; ss += double(p[i]) * p[i]; }
        const double mean = s / kD, var = ss / kD - mean * mean;
        const float inv = float(1.0 / std::sqrt(var + 1e-5));
        float* o = y->data() + r * kD;
        for (std::size_t i = 0; i < kD; ++i)
          o[i] = (p[i] - float(mean)) * inv * w[i] + b[i];
      }
    }, 16);
  }

  NpuQuantGemmEngine* eng_{nullptr};
  GgmlWhisperFile file_;
  QuantWeightMatrix conv1_, conv2_;
  std::vector<float> b1_, b2_, pos_, lnp_w_, lnp_b_;
  std::vector<Layer> layers_;
};

}  // namespace mbufo::core::npu