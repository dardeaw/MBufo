#pragma once
// Qwen3-ASR audio tower on the NPU: three stride-2 3x3 convolutions (im2col
// GEMM), conv_out Linear, per-chunk sinusoidal positions, 24 pre-LN encoder
// layers (16 x 64 bidirectional MHA, GELU FFN 4096), ln_post and the two
// projection Linears (1024 -> 1024 -> 2048). The structure follows
// `src/models/qwen3_asr/hip/audio_encoder_runtime.cpp` (the GPU reference), with
// every GEMM on the NPU through the shared quant engine; the elementwise ops of
// the transformer run in the op-graph executor.
//
// Windowed attention: the audio tower attends inside windows of
// `window_tokens` (n_window_infer = 800 frames = 104 tokens). Windows are
// independent through all layers, so each window is run as its own graph
// execution. 0 = one window over the whole sequence (what the HIP runtime does).
//
// Input: log-mel [128, frames] row-major (mel-major). Output: [tokens, 2048].
//
// `reference = true` builds the same pipeline on the host in fp32 (naive
// convolutions, exact Linears) for regression checks.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_pooling.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_safetensors_bridge.hpp"

namespace mbufo::core::npu {

class NpuAsrEncoder {
public:
  struct Config {
    std::string model_dir;
    std::size_t layers{24};
    std::size_t window_tokens{0};
    bool reference{false};  ///< host fp32 everywhere (no NPU)
    bool device_linear{true};  ///< LinearBackend::kNpuDevice for the layers
  };
  struct Stats {
    double frontend_ms{0}, layers_ms{0}, total_ms{0}, npu_ms{0};
  };

  static constexpr std::size_t kMel = 128, kChunk = 100, kCh = 480,
                               kFreq = 16, kTime = 13, kHidden = 1024,
                               kFlat = 7680, kOut = 2048, kHeads = 16,
                               kHeadDim = 64, kFfn = 4096;

  [[nodiscard]] bool Init(const Config& cfg,
                          std::shared_ptr<NpuQuantGemmEngine> engine,
                          std::string* error) {
    cfg_ = cfg;
    engine_ = std::move(engine);
    if (!cfg_.reference && (engine_ == nullptr || !engine_->ready())) {
      Fail(error, "NpuAsrEncoder: engine not ready");
      return false;
    }
    if (!OpenShards(error))
      return false;
    // Stem convolutions + conv_out.
    const char* kConvNames[3] = {"conv2d1", "conv2d2", "conv2d3"};
    const std::size_t cin[3] = {1, kCh, kCh};
    for (int i = 0; i < 3; ++i) {
      std::vector<float> w, b;
      const std::string base = std::string("thinker.audio_tower.") + kConvNames[i];
      if (!ReadF32(base + ".weight", &w, error) ||
          !ReadF32(base + ".bias", &b, error))
        return false;
      if (w.size() != kCh * cin[i] * 9 || b.size() != kCh) {
        Fail(error, "NpuAsrEncoder: unexpected shape of " + base);
        return false;
      }
      if (cfg_.reference) {
        conv_w_[i] = std::move(w);
        conv_b_[i] = std::move(b);
      } else if (!PackConv2d(engine_.get(), w.data(), b.data(), cin[i], kCh, 3,
                             &conv_[i], error)) {
        return false;
      }
    }
    if (!ReadF32("thinker.audio_tower.conv_out.weight", &conv_out_w_, error))
      return false;
    if (conv_out_w_.size() != kHidden * kFlat) {
      Fail(error, "NpuAsrEncoder: unexpected conv_out shape");
      return false;
    }
    if (!cfg_.reference) {
      std::vector<float> tmp = conv_out_w_;
      graph::RoundBfp16Ebs8NK(tmp.data(), kHidden, kFlat);
      if (!engine_->PackMatrixNK(tmp.data(), kHidden, kFlat,
                                 NpuQuantMode::kQ8Bfp16, true, &conv_out_qm_,
                                 error))
        return false;
    }
    // Transformer weights + graph.
    if (!LoadTransformer(error))
      return false;
    graph::Graph g = BuildGraph();
    const auto backend =
        cfg_.reference ? graph::LinearBackend::kHostF32
                       : (cfg_.device_linear ? graph::LinearBackend::kNpuDevice
                                             : graph::LinearBackend::kNpuQ8);
    if (!exec_.Prepare(std::move(g), &weights_, cfg_.reference ? nullptr : engine_,
                       backend, error))
      return false;
    ready_ = true;
    return true;
  }

  /// log_mel: [128, frames] row-major. out: [tokens, 2048].
  [[nodiscard]] bool Encode(std::span<const float> log_mel, std::size_t frames,
                            std::vector<float>* out, std::size_t* tokens,
                            Stats* stats, std::string* error) {
    if (!ready_) {
      Fail(error, "NpuAsrEncoder: not initialized");
      return false;
    }
    if (frames == 0 || log_mel.size() != kMel * frames) {
      Fail(error, "NpuAsrEncoder: log-mel must be [128, frames]");
      return false;
    }
    Stats local;
    Stats& st = stats != nullptr ? *stats : local;
    st = Stats{};
    const auto t0 = Clock::now();
    std::vector<float> h;
    std::size_t n = 0;
    if (!Frontend(log_mel, frames, &h, &n, &st, error))
      return false;
    const auto t1 = Clock::now();
    st.frontend_ms = Ms(t0, t1);
    const std::size_t win = cfg_.window_tokens == 0 ? n : cfg_.window_tokens;
    out->assign(n * kOut, 0.0F);
    for (std::size_t r0 = 0; r0 < n; r0 += win) {
      const std::size_t m = std::min(win, n - r0);
      graph::RunStats rs;
      std::vector<float> y;
      if (!exec_.RunFrom("x", h.data() + r0 * kHidden, m, kHidden, &y, &rs,
                         error))
        return false;
      if (y.size() != m * kOut) {
        Fail(error, "NpuAsrEncoder: unexpected output size");
        return false;
      }
      std::copy(y.begin(), y.end(), out->begin() + r0 * kOut);
      st.npu_ms += rs.npu_ms;
    }
    st.layers_ms = Ms(t1, Clock::now());
    st.total_ms = Ms(t0, Clock::now());
    *tokens = n;
    return true;
  }

  /// Frontend only (stem convs + conv_out + positions): [tokens, 1024].
  [[nodiscard]] bool EncodeFrontend(std::span<const float> log_mel,
                                    std::size_t frames, std::vector<float>* out,
                                    std::size_t* tokens, Stats* stats,
                                    std::string* error) {
    if (!ready_ || frames == 0 || log_mel.size() != kMel * frames) {
      Fail(error, "NpuAsrEncoder: bad frontend call");
      return false;
    }
    Stats local;
    return Frontend(log_mel, frames, out, tokens, stats ? stats : &local,
                    error);
  }

private:
  using Clock = std::chrono::steady_clock;
  static double Ms(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
  static void Fail(std::string* e, std::string m) {
    if (e != nullptr)
      *e = std::move(m);
  }
  static float Bf16(float v) { return Bf16BitsToFloat(FloatToBf16Rne(v)); }
  static float Gelu(float x) {
    return 0.5F * x * (1.0F + std::erf(x * 0.70710678118654752440F));
  }

  /// GELU of a whole feature map; the reference path keeps the scalar form.
  void Activate(std::vector<float>* x) const {
    PoolFor(
        x->size(),
        [&](std::size_t b, std::size_t e) {
          if (!cfg_.reference) {
            GeluErf(x->data() + b, x->data() + b, e - b);
            return;
          }
          for (std::size_t i = b; i < e; ++i)
            (*x)[i] = Gelu((*x)[i]);
        },
        16384);
  }

  [[nodiscard]] bool OpenShards(std::string* error) {
    for (const char* nm :
         {"model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"}) {
      auto idx = SafetensorsIndex::Open(cfg_.model_dir + "/" + nm, error);
      if (!idx)
        return false;
      shards_.push_back(std::move(*idx));
    }
    return true;
  }

  [[nodiscard]] bool ReadF32(const std::string& name, std::vector<float>* out,
                             std::string* error) const {
    for (const auto& s : shards_) {
      const SafetensorEntry* e = s.Find(name);
      if (e == nullptr)
        continue;
      std::vector<std::uint8_t> raw;
      if (!s.ReadChunk(*e, 0, static_cast<std::size_t>(e->ByteSize()), raw,
                       error))
        return false;
      const std::size_t n = e->ElementCount();
      out->resize(n);
      if (e->dtype == "BF16") {
        for (std::size_t i = 0; i < n; ++i) {
          const std::uint16_t b = static_cast<std::uint16_t>(
              raw[2 * i] | (std::uint16_t(raw[2 * i + 1]) << 8));
          (*out)[i] = Bf16BitsToFloat(b);
        }
      } else if (e->dtype == "F32") {
        std::memcpy(out->data(), raw.data(), n * sizeof(float));
      } else {
        Fail(error, "NpuAsrEncoder: unsupported dtype " + e->dtype + " for " +
                        name);
        return false;
      }
      return true;
    }
    Fail(error, "NpuAsrEncoder: missing tensor " + name);
    return false;
  }

  [[nodiscard]] bool Put(const std::string& key, const std::string& src,
                         std::size_t rows, std::size_t cols,
                         std::string* error) {
    std::vector<float> v;
    if (!ReadF32("thinker.audio_tower." + src, &v, error))
      return false;
    if (v.size() != rows * cols) {
      Fail(error, "NpuAsrEncoder: unexpected shape of " + src);
      return false;
    }
    weights_.Put(key, graph::Tensor::Owned(std::move(v), rows, cols));
    return true;
  }

  [[nodiscard]] bool LoadTransformer(std::string* error) {
    for (std::size_t i = 0; i < cfg_.layers; ++i) {
      const std::string p = "layers." + std::to_string(i) + ".";
      const std::string k = "L" + std::to_string(i) + ".";
      struct Item {
        const char* key;
        const char* src;
        std::size_t rows, cols;
      };
      const Item items[] = {
          {"q.w", "self_attn.q_proj.weight", kHidden, kHidden},
          {"q.b", "self_attn.q_proj.bias", 1, kHidden},
          {"k.w", "self_attn.k_proj.weight", kHidden, kHidden},
          {"k.b", "self_attn.k_proj.bias", 1, kHidden},
          {"v.w", "self_attn.v_proj.weight", kHidden, kHidden},
          {"v.b", "self_attn.v_proj.bias", 1, kHidden},
          {"o.w", "self_attn.out_proj.weight", kHidden, kHidden},
          {"o.b", "self_attn.out_proj.bias", 1, kHidden},
          {"ln1.w", "self_attn_layer_norm.weight", 1, kHidden},
          {"ln1.b", "self_attn_layer_norm.bias", 1, kHidden},
          {"fc1.w", "fc1.weight", kFfn, kHidden},
          {"fc1.b", "fc1.bias", 1, kFfn},
          {"fc2.w", "fc2.weight", kHidden, kFfn},
          {"fc2.b", "fc2.bias", 1, kHidden},
          {"ln2.w", "final_layer_norm.weight", 1, kHidden},
          {"ln2.b", "final_layer_norm.bias", 1, kHidden},
      };
      for (const auto& it : items)
        if (!Put(k + it.key, p + it.src, it.rows, it.cols, error))
          return false;
    }
    struct Item {
      const char* key;
      const char* src;
      std::size_t rows, cols;
    };
    const Item tail[] = {
        {"post.w", "ln_post.weight", 1, kHidden},
        {"post.b", "ln_post.bias", 1, kHidden},
        {"proj1.w", "proj1.weight", kHidden, kHidden},
        {"proj1.b", "proj1.bias", 1, kHidden},
        {"proj2.w", "proj2.weight", kOut, kHidden},
        {"proj2.b", "proj2.bias", 1, kOut},
    };
    for (const auto& it : tail)
      if (!Put(it.key, it.src, it.rows, it.cols, error))
        return false;
    return true;
  }

  static graph::Op Linear(std::string in, std::string out, std::string w,
                          std::string b) {
    graph::Op o;
    o.kind = graph::OpKind::kLinear;
    o.in = std::move(in);
    o.out = std::move(out);
    o.w = std::move(w);
    o.b = std::move(b);
    return o;
  }
  static graph::Op LayerNorm(std::string in, std::string out, std::string w,
                             std::string b) {
    graph::Op o;
    o.kind = graph::OpKind::kLayerNorm;
    o.in = std::move(in);
    o.out = std::move(out);
    o.w = std::move(w);
    o.b = std::move(b);
    o.eps = 1e-5F;
    return o;
  }

  [[nodiscard]] graph::Graph BuildGraph() const {
    graph::Graph g;
    g.name = "qwen3_asr_audio_encoder";
    for (std::size_t i = 0; i < cfg_.layers; ++i) {
      const std::string k = "L" + std::to_string(i) + ".";
      g.ops.push_back(LayerNorm("x", "n1", k + "ln1.w", k + "ln1.b"));
      g.ops.push_back(Linear("n1", "q", k + "q.w", k + "q.b"));
      g.ops.push_back(Linear("n1", "k", k + "k.w", k + "k.b"));
      g.ops.push_back(Linear("n1", "v", k + "v.w", k + "v.b"));
      graph::Op a;
      a.kind = graph::OpKind::kAttention;
      a.in = "q";
      a.in2 = "k";
      a.in3 = "v";
      a.out = "ctx";
      a.heads = a.kv_heads = static_cast<std::uint32_t>(kHeads);
      a.head_dim = static_cast<std::uint32_t>(kHeadDim);
      a.causal = false;
      g.ops.push_back(a);
      g.ops.push_back(Linear("ctx", "proj", k + "o.w", k + "o.b"));
      graph::Op r1;
      r1.kind = graph::OpKind::kResidual;
      r1.in = "x";
      r1.in2 = "proj";
      r1.out = "x1";
      g.ops.push_back(r1);
      g.ops.push_back(LayerNorm("x1", "n2", k + "ln2.w", k + "ln2.b"));
      g.ops.push_back(Linear("n2", "up", k + "fc1.w", k + "fc1.b"));
      graph::Op ge;
      ge.kind = graph::OpKind::kGelu;
      ge.in = "up";
      ge.out = "up";
      g.ops.push_back(ge);
      g.ops.push_back(Linear("up", "dn", k + "fc2.w", k + "fc2.b"));
      graph::Op r2;
      r2.kind = graph::OpKind::kResidual;
      r2.in = "x1";
      r2.in2 = "dn";
      r2.out = "x";
      g.ops.push_back(r2);
    }
    g.ops.push_back(LayerNorm("x", "xp", "post.w", "post.b"));
    g.ops.push_back(Linear("xp", "p1", "proj1.w", "proj1.b"));
    graph::Op ge;
    ge.kind = graph::OpKind::kGelu;
    ge.in = "p1";
    ge.out = "p1";
    g.ops.push_back(ge);
    g.ops.push_back(Linear("p1", "y", "proj2.w", "proj2.b"));
    g.output = "y";
    return g;
  }

  // Naive host convolution (reference mode): x [H*W, cin] NHWC -> [Ho*Wo, cout].
  void HostConv(int li, const float* x, std::size_t H, std::size_t W,
                std::size_t cin, float* y) const {
    const std::size_t Ho = (H + 2 - 3) / 2 + 1, Wo = (W + 2 - 3) / 2 + 1;
    const auto& w = conv_w_[li];  // [cout, cin, 3, 3]
    const auto& b = conv_b_[li];
    PoolFor(Ho * Wo, [&](std::size_t b0, std::size_t e0) {
      for (std::size_t p = b0; p < e0; ++p) {
        const std::size_t py = p / Wo * 2, px = p % Wo * 2;
        for (std::size_t co = 0; co < kCh; ++co) {
          double acc = b[co];
          for (std::size_t ci = 0; ci < cin; ++ci)
            for (std::size_t ky = 0; ky < 3; ++ky) {
              const std::ptrdiff_t yy = std::ptrdiff_t(py + ky) - 1;
              if (yy < 0 || yy >= std::ptrdiff_t(H))
                continue;
              for (std::size_t kx = 0; kx < 3; ++kx) {
                const std::ptrdiff_t xx = std::ptrdiff_t(px + kx) - 1;
                if (xx < 0 || xx >= std::ptrdiff_t(W))
                  continue;
                acc += double(x[(std::size_t(yy) * W + std::size_t(xx)) * cin + ci]) *
                       w[((co * cin + ci) * 3 + ky) * 3 + kx];
              }
            }
          y[p * kCh + co] = static_cast<float>(acc);
        }
      }
    });
  }

  [[nodiscard]] bool Frontend(std::span<const float> mel, std::size_t frames,
                              std::vector<float>* out, std::size_t* tokens,
                              Stats* st, std::string* error) {
    const std::size_t chunks = (frames + kChunk - 1) / kChunk;
    std::vector<float> flat(chunks * kTime * kFlat);
    std::vector<float> x(kMel * kChunk), c1(64 * 50 * kCh), c2(32 * 25 * kCh),
        c3(kFreq * kTime * kCh);
    for (std::size_t c = 0; c < chunks; ++c) {
      for (std::size_t hh = 0; hh < kMel; ++hh)
        for (std::size_t t = 0; t < kChunk; ++t) {
          const std::size_t src = c * kChunk + t;
          x[hh * kChunk + t] = src < frames ? Bf16(mel[hh * frames + src]) : 0.0F;
        }
      if (cfg_.reference) {
        HostConv(0, x.data(), kMel, kChunk, 1, c1.data());
      } else if (!RunConv2dNhwc(engine_.get(), conv_[0], x.data(), kMel, kChunk,
                                c1.data(), &st->npu_ms, error, 4096, 2)) {
        return false;
      }
      Activate(&c1);
      if (cfg_.reference) {
        HostConv(1, c1.data(), 64, 50, kCh, c2.data());
      } else if (!RunConv2dNhwc(engine_.get(), conv_[1], c1.data(), 64, 50,
                                c2.data(), &st->npu_ms, error, 4096, 2)) {
        return false;
      }
      Activate(&c2);
      if (cfg_.reference) {
        HostConv(2, c2.data(), 32, 25, kCh, c3.data());
      } else if (!RunConv2dNhwc(engine_.get(), conv_[2], c2.data(), 32, 25,
                                c3.data(), &st->npu_ms, error, 4096, 2)) {
        return false;
      }
      Activate(&c3);
      // c3 is NHWC [freq(16)][time(13)][channel]; row t = channel-major
      // flatten (channel * 16 + freq).
      float* dst = flat.data() + c * kTime * kFlat;
      for (std::size_t t = 0; t < kTime; ++t)
        for (std::size_t ch = 0; ch < kCh; ++ch)
          for (std::size_t f = 0; f < kFreq; ++f)
            dst[t * kFlat + ch * kFreq + f] = c3[(f * kTime + t) * kCh + ch];
    }
    // conv_out (no bias).
    std::vector<float> proj(chunks * kTime * kHidden);
    const std::size_t rows = chunks * kTime;
    if (cfg_.reference) {
      PoolFor(rows, [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r)
          for (std::size_t n = 0; n < kHidden; ++n) {
            double acc = 0;
            const float* a = flat.data() + r * kFlat;
            const float* w = conv_out_w_.data() + n * kFlat;
            for (std::size_t k = 0; k < kFlat; ++k)
              acc += double(a[k]) * w[k];
            proj[r * kHidden + n] = static_cast<float>(acc);
          }
      });
    } else if (!engine_->Gemm(flat.data(), rows, conv_out_qm_, proj.data(),
                              nullptr, &st->npu_ms, error)) {
      return false;
    }
    // Compact the valid tokens of each chunk and add the sinusoidal positions
    // (restarting at every chunk), rounding like the HIP runtime.
    std::size_t total = 0;
    for (std::size_t c = 0; c < chunks; ++c) {
      const std::size_t cf = std::min(kChunk, frames - c * kChunk);
      total += (cf + 7) / 8;
    }
    out->assign(total * kHidden, 0.0F);
    constexpr float kLogInc = 9.210340371976184F / 511.0F;
    std::size_t tok = 0;
    for (std::size_t c = 0; c < chunks; ++c) {
      const std::size_t cf = std::min(kChunk, frames - c * kChunk);
      const std::size_t valid = (cf + 7) / 8;
      for (std::size_t t = 0; t < valid; ++t, ++tok)
        for (std::size_t col = 0; col < kHidden; ++col) {
          const std::size_t fr = col % (kHidden / 2);
          const float phase = float(t) * std::exp(-kLogInc * float(fr));
          const float pos = col < kHidden / 2 ? std::sin(phase) : std::cos(phase);
          (*out)[tok * kHidden + col] =
              Bf16(Bf16(proj[(c * kTime + t) * kHidden + col]) + Bf16(pos));
        }
    }
    *tokens = total;
    return true;
  }

  Config cfg_;
  std::shared_ptr<NpuQuantGemmEngine> engine_;
  std::vector<SafetensorsIndex> shards_;
  Conv2dWeights conv_[3];
  std::vector<float> conv_w_[3], conv_b_[3];
  std::vector<float> conv_out_w_;
  QuantWeightMatrix conv_out_qm_;
  graph::WeightStore weights_;
  graph::GraphExecutor exec_;
  bool ready_{false};
};

}  // namespace mbufo::core::npu
