#pragma once
// Qwen3-TTS Base speech-tokenizer *encoder* (24 kHz reference audio -> 12.5 Hz, 16-group
// codec codes, used by ICL voice cloning) on the NPU quantized-GEMM engine.
// Every conv (im2col) and linear runs as an engine GEMM; ELU, LayerNorm, RoPE,
// sliding-window attention, layer scale and the residual vector quantizer are
// multithreaded host code. Mirrors src/models/qwen3_tts/hip/speech_encoder_runtime.cpp
// (including the bfloat16 rounding after each op).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

class NpuTtsSpeechEncoder {
public:
  struct Params {
    std::size_t heads{8}, head_dim{64}, window{250};
    float rope_theta{10000.0F}, norm_eps{1e-5F};
  };
  struct Prof {
    double conv_ms{0}, lin_ms{0}, host_ms{0}, quant_ms{0}, total_ms{0};
  } prof;

  /// dir = <model>/speech_tokenizer
  bool Open(const std::string& dir, NpuQuantGemmEngine* eng, const Params& p, std::string* err) {
    eng_ = eng;
    err_ = &own_err_;  // `err` may not outlive Open(); Encode() errors are read via error()
    p_ = p;
    cpu_ = std::getenv("MBUFO_NPU_CPU_BASELINE") != nullptr;
    if (!NpuShardReader::OpenDir(dir, &rd_, err)) return false;
    if (Load()) return true;
    if (err != nullptr) *err = own_err_;
    return false;
  }
  const std::string& error() const { return own_err_; }

  /// wave: mono 24 kHz. codes: frame-major [frames, 16].
  bool Encode(const std::vector<float>& wave, std::vector<std::uint32_t>* codes,
              std::size_t* frames) {
    prof = Prof{};
    const auto t_all = Clock::now();
    if (wave.empty()) { Fail("empty reference audio"); return false; }
    std::vector<float> x(wave), y, t, u;
    for (float& v : x) v = Bf(v);
    std::size_t L = wave.size();
    if (!Conv(convs_[0], x, L, &y)) return false;
    x.swap(y);
    for (std::size_t i = 0; i < 4; ++i) {
      const auto& r = res_[i];
      t = x;
      Elu(&t);
      if (!Conv(r.c1, t, L, &u)) return false;
      Elu(&u);
      if (!Conv(r.c2, u, L, &t)) return false;
      const auto h0 = Clock::now();
      ParFor(x.size(), [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) x[k] = Bf(x[k] + t[k]);
      }, 65536);
      Elu(&x);
      prof.host_ms += Ms(h0);
      if (!Conv(convs_[i + 1], x, L, &y)) return false;
      L = (L + convs_[i + 1].stride - 1) / convs_[i + 1].stride;
      x.swap(y);
    }
    Elu(&x);
    if (!Conv(convs_[5], x, L, &y)) return false;
    x.swap(y);  // [L, 512]
    // --- transformer
    const std::size_t D = 512;
    std::vector<float> nrm, qkv, att, o, f;
    for (const auto& ly : layers_) {
      LayerNorm(x, ly.n1w, ly.n1b, L, D, &nrm);
      if (!Linear(ly.qkv, nrm, L, &qkv)) return false;
      const auto h0 = Clock::now();
      Rope(&qkv, L);
      Attention(qkv, L, &att);
      prof.host_ms += Ms(h0);
      if (!Linear(ly.o, att, L, &o)) return false;
      ScaleAdd(&x, o, ly.s_attn, L, D);
      LayerNorm(x, ly.n2w, ly.n2b, L, D, &nrm);
      if (!Linear(ly.fc1, nrm, L, &f)) return false;
      const auto h1 = Clock::now();
      ParFor(f.size(), [&](std::size_t b, std::size_t e) {
        for (std::size_t k = b; k < e; ++k) {
          const float v = f[k];
          f[k] = Bf(0.5F * v * (1.0F + std::erf(v * 0.70710678118654752440F)));
        }
      }, 16384);
      prof.host_ms += Ms(h1);
      if (!Linear(ly.fc2, f, L, &o)) return false;
      ScaleAdd(&x, o, ly.s_mlp, L, D);
    }
    // --- downsample (stride 2, replicate padding), projections, quantizer
    if (!Conv(down_, x, L, &y)) return false;
    L = (L + 1) / 2;
    std::vector<float> sem, aco;
    if (!Conv(sem_proj_, y, L, &sem) || !Conv(aco_proj_, y, L, &aco)) return false;
    const auto tq = Clock::now();
    codes->assign(L * 16, 0);
    Quantize(sem, L, cb_sem_, 0, false, codes);
    for (std::size_t g = 1; g < 16; ++g) Quantize(aco, L, cb_aco_[g - 1], g, true, codes);
    prof.quant_ms += Ms(tq);
    *frames = L;
    prof.total_ms = Ms(t_all);
    return true;
  }

private:
  using Clock = std::chrono::steady_clock;
  static double Ms(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
  }
  void Fail(const std::string& m) { if (err_ != nullptr) *err_ = m; }
  static float Bf(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return v;
    u += 0x7fffU + ((u >> 16) & 1U);
    u &= 0xffff0000U;
    std::memcpy(&v, &u, 4);
    return v;
  }

  struct G {
    QuantWeightMatrix qm;
    std::size_t n{0}, k{0}, np{0}, kp{0};
    std::vector<float> bias;
    std::vector<float> w_cpu;  // exact fp32 [n, k] (MBUFO_NPU_CPU_BASELINE only)
  };
  struct Cv {
    G g;
    std::size_t cin{0}, cout{0}, k{0}, stride{1};
    bool replicate{false};
  };
  struct Res { Cv c1, c2; };
  struct Layer {
    G qkv, o, fc1, fc2;
    std::vector<float> n1w, n1b, n2w, n2b, s_attn, s_mlp;
  };

  bool Rd(const std::string& n, std::size_t c, std::vector<float>* o) {
    return rd_.ReadF32(n, c, o, err_);
  }
  bool PackG(const std::vector<float>& w, std::size_t N, std::size_t K,
             const std::vector<float>* bias, G* g) {
    g->n = N; g->k = K;
    if (cpu_) {
      g->np = N; g->kp = K; g->w_cpu = w;
      g->bias.assign(N, 0.0F);
      if (bias != nullptr) std::copy(bias->begin(), bias->end(), g->bias.begin());
      return true;
    }
    g->np = (N + 255) / 256 * 256;
    g->kp = (K + 255) / 256 * 256;
    std::vector<float> wp(g->np * g->kp, 0.0F);
    for (std::size_t r = 0; r < N; ++r) std::memcpy(&wp[r * g->kp], &w[r * K], K * sizeof(float));
    graph::RoundBfp16Ebs8NK(wp.data(), g->np, g->kp);
    g->bias.assign(g->np, 0.0F);
    if (bias != nullptr) std::copy(bias->begin(), bias->end(), g->bias.begin());
    return eng_->PackMatrixNK(wp.data(), g->np, g->kp, NpuQuantMode::kQ8Bfp16, true, &g->qm,
                              err_, true);
  }
  bool LoadConv(const std::string& pre, std::size_t cin, std::size_t cout, std::size_t k,
                std::size_t stride, bool bias, bool replicate, Cv* c) {
    std::vector<float> w, b;
    if (!Rd(pre + ".weight", cout * cin * k, &w)) return false;
    if (bias && !Rd(pre + ".bias", cout, &b)) return false;
    std::vector<float> nk(cout * k * cin);
    for (std::size_t co = 0; co < cout; ++co)
      for (std::size_t ci = 0; ci < cin; ++ci)
        for (std::size_t t = 0; t < k; ++t)
          nk[co * k * cin + t * cin + ci] = w[(co * cin + ci) * k + t];
    c->cin = cin; c->cout = cout; c->k = k; c->stride = stride; c->replicate = replicate;
    return PackG(nk, cout, k * cin, bias ? &b : nullptr, &c->g);
  }
  bool LoadLin(const std::string& pre, std::size_t N, std::size_t K, G* g) {
    std::vector<float> w;
    return Rd(pre + ".weight", N * K, &w) && PackG(w, N, K, nullptr, g);
  }
  bool LoadCodebook(const std::string& pre, std::vector<float>* cb) {
    std::vector<float> sums, use;
    if (!Rd(pre + "embed_sum", 2048 * 256, &sums) || !Rd(pre + "cluster_usage", 2048, &use))
      return false;
    cb->resize(2048 * 256);
    for (std::size_t c = 0; c < 2048; ++c) {
      const float den = std::max(Bf(use[c]), 1.0e-5F);
      for (std::size_t d = 0; d < 256; ++d)
        (*cb)[c * 256 + d] = Bf(Bf(sums[c * 256 + d]) / den);
    }
    return true;
  }
  bool Load() {
    static const char* names[6] = {"encoder.encoder.layers.0.conv",  "encoder.encoder.layers.3.conv",
                                   "encoder.encoder.layers.6.conv",  "encoder.encoder.layers.9.conv",
                                   "encoder.encoder.layers.12.conv", "encoder.encoder.layers.14.conv"};
    static const std::size_t shp[6][4] = {{1, 64, 7, 1},    {64, 128, 8, 4},   {128, 256, 10, 5},
                                          {256, 512, 12, 6}, {512, 1024, 16, 8}, {1024, 512, 3, 1}};
    for (int i = 0; i < 6; ++i)
      if (!LoadConv(names[i], shp[i][0], shp[i][1], shp[i][2], shp[i][3], true, false, &convs_[i]))
        return false;
    static const std::size_t ridx[4] = {1, 4, 7, 10}, rch[4] = {64, 128, 256, 512};
    for (int i = 0; i < 4; ++i) {
      const std::string pre = "encoder.encoder.layers." + std::to_string(ridx[i]) + ".block.";
      if (!LoadConv(pre + "1.conv", rch[i], rch[i] / 2, 3, 1, true, false, &res_[i].c1) ||
          !LoadConv(pre + "3.conv", rch[i] / 2, rch[i], 1, 1, true, false, &res_[i].c2))
        return false;
    }
    layers_.resize(8);
    for (std::size_t l = 0; l < 8; ++l) {
      const std::string pre = "encoder.encoder_transformer.layers." + std::to_string(l);
      Layer& L = layers_[l];
      std::vector<float> q, k, v;
      if (!Rd(pre + ".self_attn.q_proj.weight", 512 * 512, &q) ||
          !Rd(pre + ".self_attn.k_proj.weight", 512 * 512, &k) ||
          !Rd(pre + ".self_attn.v_proj.weight", 512 * 512, &v))
        return false;
      q.insert(q.end(), k.begin(), k.end());
      q.insert(q.end(), v.begin(), v.end());
      if (!PackG(q, 1536, 512, nullptr, &L.qkv)) return false;
      if (!LoadLin(pre + ".self_attn.o_proj", 512, 512, &L.o) ||
          !LoadLin(pre + ".mlp.fc1", 2048, 512, &L.fc1) ||
          !LoadLin(pre + ".mlp.fc2", 512, 2048, &L.fc2) ||
          !Rd(pre + ".input_layernorm.weight", 512, &L.n1w) ||
          !Rd(pre + ".input_layernorm.bias", 512, &L.n1b) ||
          !Rd(pre + ".post_attention_layernorm.weight", 512, &L.n2w) ||
          !Rd(pre + ".post_attention_layernorm.bias", 512, &L.n2b) ||
          !Rd(pre + ".self_attn_layer_scale.scale", 512, &L.s_attn) ||
          !Rd(pre + ".mlp_layer_scale.scale", 512, &L.s_mlp))
        return false;
    }
    if (!LoadConv("encoder.downsample.conv", 512, 512, 4, 2, false, true, &down_) ||
        !LoadConv("encoder.quantizer.semantic_residual_vector_quantizer.input_proj", 512, 256, 1, 1,
                  false, false, &sem_proj_) ||
        !LoadConv("encoder.quantizer.acoustic_residual_vector_quantizer.input_proj", 512, 256, 1, 1,
                  false, false, &aco_proj_))
      return false;
    if (!LoadCodebook("encoder.quantizer.semantic_residual_vector_quantizer.layers.0.codebook.",
                      &cb_sem_))
      return false;
    cb_aco_.resize(15);
    for (std::size_t g = 0; g < 15; ++g)
      if (!LoadCodebook("encoder.quantizer.acoustic_residual_vector_quantizer.layers." +
                            std::to_string(g) + ".codebook.",
                        &cb_aco_[g]))
        return false;
    return true;
  }

  bool RunG(const G& g, const float* A, std::size_t m, float* C) {
    if (cpu_) {
      ParFor(m, [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r)
          for (std::size_t c = 0; c < g.n; ++c) {
            const float* w = &g.w_cpu[c * g.k];
            const float* a = &A[r * g.k];
            float d = 0;
            for (std::size_t i = 0; i < g.k; ++i) d += a[i] * w[i];
            C[r * g.n + c] = d + g.bias[c];
          }
      }, 4);
      return true;
    }
    return eng_->Gemm(A, m, g.qm, C, g.bias.data(), nullptr, err_);
  }
  bool Linear(const G& g, const std::vector<float>& x, std::size_t m, std::vector<float>* y) {
    const auto t0 = Clock::now();
    y->resize(m * g.n);
    std::vector<float> c;
    const float* A = x.data();
    std::vector<float> a;
    if (g.kp != g.k) {
      a.assign(m * g.kp, 0.0F);
      for (std::size_t r = 0; r < m; ++r) std::memcpy(&a[r * g.kp], &x[r * g.k], g.k * sizeof(float));
      A = a.data();
    }
    if (g.np == g.n) {
      if (!RunG(g, A, m, y->data())) return false;
    } else {
      c.resize(m * g.np);
      if (!RunG(g, A, m, c.data())) return false;
      for (std::size_t r = 0; r < m; ++r) std::memcpy(&(*y)[r * g.n], &c[r * g.np], g.n * sizeof(float));
    }
    ParFor(y->size(), [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) (*y)[k] = Bf((*y)[k]);
    }, 65536);
    prof.lin_ms += Ms(t0);
    return true;
  }
  /// Zero (or replicate) padded strided conv: out length ceil(T/stride), left pad k - stride.
  bool Conv(const Cv& cv, const std::vector<float>& x, std::size_t T, std::vector<float>* y) {
    const auto t0 = Clock::now();
    const G& g = cv.g;
    const std::size_t To = (T + cv.stride - 1) / cv.stride;
    const std::ptrdiff_t lpad = std::ptrdiff_t(cv.k) - std::ptrdiff_t(cv.stride);
    y->resize(To * cv.cout);
    const std::size_t tile = 8192;
    std::vector<float> a, c;
    for (std::size_t t1 = 0; t1 < To; t1 += tile) {
      const std::size_t m = std::min(tile, To - t1);
      const float* A;
      if (cv.k == 1 && g.kp == cv.cin) {
        A = &x[t1 * cv.cin];
      } else {
        a.assign(m * g.kp, 0.0F);
        ParFor(m, [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i)
            for (std::size_t tap = 0; tap < cv.k; ++tap) {
              std::ptrdiff_t s = std::ptrdiff_t((t1 + i) * cv.stride + tap) - lpad;
              if (s < 0 || s >= std::ptrdiff_t(T)) {
                if (!cv.replicate) continue;
                s = std::clamp<std::ptrdiff_t>(s, 0, std::ptrdiff_t(T) - 1);
              }
              std::memcpy(&a[i * g.kp + tap * cv.cin], &x[std::size_t(s) * cv.cin],
                          cv.cin * sizeof(float));
            }
        }, 16);
        A = a.data();
      }
      float* dst = &(*y)[t1 * cv.cout];
      if (g.np == cv.cout) {
        if (!RunG(g, A, m, dst)) return false;
      } else {
        c.resize(m * g.np);
        if (!RunG(g, A, m, c.data())) return false;
        ParFor(m, [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i)
            std::memcpy(&dst[i * cv.cout], &c[i * g.np], cv.cout * sizeof(float));
        }, 64);
      }
    }
    ParFor(y->size(), [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) (*y)[k] = Bf((*y)[k]);
    }, 65536);
    prof.conv_ms += Ms(t0);
    return true;
  }

  // ---- host ops
  void Elu(std::vector<float>* v) {
    const auto t0 = Clock::now();
    ParFor(v->size(), [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) {
        float x = (*v)[k];
        if (x < 0.0F) x = std::expm1(x);
        (*v)[k] = Bf(x);
      }
    }, 65536);
    prof.host_ms += Ms(t0);
  }
  void LayerNorm(const std::vector<float>& x, const std::vector<float>& w,
                 const std::vector<float>& b, std::size_t T, std::size_t C, std::vector<float>* y) {
    const auto t0 = Clock::now();
    y->resize(x.size());
    ParFor(T, [&](std::size_t b0, std::size_t e0) {
      for (std::size_t r = b0; r < e0; ++r) {
        const float* p = &x[r * C];
        float s = 0;
        for (std::size_t i = 0; i < C; ++i) s += p[i];
        const float mean = s / float(C);
        float ss = 0;
        for (std::size_t i = 0; i < C; ++i) { const float d = p[i] - mean; ss += d * d; }
        const float inv = 1.0F / std::sqrt(ss / float(C) + p_.norm_eps);
        for (std::size_t i = 0; i < C; ++i)
          (*y)[r * C + i] = Bf((p[i] - mean) * inv * w[i] + b[i]);
      }
    }, 16);
    prof.host_ms += Ms(t0);
  }
  void ScaleAdd(std::vector<float>* r, const std::vector<float>& u, const std::vector<float>& sc,
                std::size_t T, std::size_t C) {
    ParFor(T, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t c = 0; c < C; ++c)
          (*r)[t * C + c] = Bf((*r)[t * C + c] + u[t * C + c] * sc[c]);
    }, 16);
  }
  /// qkv: [T, 1536] = q | k | v; rotates q and k in place (half-split pairs), rounds to bf16.
  void Rope(std::vector<float>* qkv, std::size_t T) {
    const std::size_t hd = p_.head_dim, half = hd / 2, W = 1536;
    std::vector<float> inv(half);
    for (std::size_t i = 0; i < half; ++i)
      inv[i] = std::pow(p_.rope_theta, -2.0F * float(i) / float(hd));
    ParFor(T, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t h = 0; h < p_.heads; ++h)
          for (std::size_t i = 0; i < half; ++i) {
            const float ang = float(t) * inv[i];
            const float sn = std::sin(ang), cs = std::cos(ang);
            for (std::size_t part = 0; part < 2; ++part) {  // 0 = q, 1 = k
              float* p = &(*qkv)[t * W + part * 512 + h * hd + i];
              const float l = p[0], r = p[half];
              p[0] = Bf(l * cs - r * sn);
              p[half] = Bf(r * cs + l * sn);
            }
          }
    }, 4);
  }
  void Attention(const std::vector<float>& qkv, std::size_t T, std::vector<float>* out) {
    const std::size_t hd = p_.head_dim, W = 1536;
    out->assign(T * 512, 0.0F);
    const float scale = 1.0F / std::sqrt(float(hd));
    ParFor(T * p_.heads, [&](std::size_t b, std::size_t e) {
      std::vector<float> sc(T);
      for (std::size_t idx = b; idx < e; ++idx) {
        const std::size_t t = idx / p_.heads, h = idx % p_.heads;
        const std::size_t first = t + 1 > p_.window ? t + 1 - p_.window : 0;
        const float* q = &qkv[t * W + h * hd];
        float mx = -std::numeric_limits<float>::infinity();
        for (std::size_t s = first; s <= t; ++s) {
          const float* k = &qkv[s * W + 512 + h * hd];
          float d = 0;
          for (std::size_t i = 0; i < hd; ++i) d = std::fma(q[i], k[i], d);
          sc[s] = d * scale;
          mx = std::max(mx, sc[s]);
        }
        float sum = 0;
        for (std::size_t s = first; s <= t; ++s) { sc[s] = std::exp(sc[s] - mx); sum += sc[s]; }
        const float inv = 1.0F / sum;
        float* o = &(*out)[t * 512 + h * hd];
        for (std::size_t i = 0; i < hd; ++i) {
          float r = 0;
          for (std::size_t s = first; s <= t; ++s)
            r = std::fma(sc[s] * inv, qkv[s * W + 1024 + h * hd + i], r);
          o[i] = Bf(r);
        }
      }
    }, 1);
  }
  /// Nearest centroid per frame (ties -> lowest code); optionally residual -= centroid.
  void Quantize(std::vector<float>& x, std::size_t T, const std::vector<float>& cb, std::size_t group,
                bool update, std::vector<std::uint32_t>* codes) {
    ParFor(T, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t) {
        const float* v = &x[t * 256];
        float best = std::numeric_limits<float>::infinity();
        std::uint32_t bi = 0;
        for (std::size_t c = 0; c < 2048; ++c) {
          const float* ce = &cb[c * 256];
          float d = 0;
          for (std::size_t i = 0; i < 256; ++i) { const float df = v[i] - ce[i]; d = std::fma(df, df, d); }
          if (d < best) { best = d; bi = std::uint32_t(c); }
        }
        (*codes)[t * 16 + group] = bi;
        if (update)
          for (std::size_t i = 0; i < 256; ++i) x[t * 256 + i] = Bf(v[i] - cb[bi * 256 + i]);
      }
    }, 1);
  }

  NpuQuantGemmEngine* eng_{nullptr};
  std::string* err_{nullptr};
  std::string own_err_;
  NpuShardReader rd_;
  Params p_;
  bool cpu_{false};
  Cv convs_[6], down_, sem_proj_, aco_proj_;
  Res res_[4];
  std::vector<Layer> layers_;
  std::vector<float> cb_sem_;
  std::vector<std::vector<float>> cb_aco_;
};

}  // namespace mbufo::core::npu
