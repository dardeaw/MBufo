#pragma once
// Qwen3-TTS 12 Hz speech-tokenizer decoder ("vocoder": codes -> 24 kHz audio)
// on the NPU quantized-GEMM engine. Linears, causal convs (im2col) and
// transposed convs (GEMM into [T, cout*k], then overlap-add) run as engine
// GEMMs; Snake, depthwise conv, RMS/LayerNorm, rope, sliding-window attention
// and residuals are multithreaded host code. Mirrors
// src/models/qwen3_tts/hip/speech_decoder_*. Speech can be decoded in one go or
// piece by piece: a Stream keeps what the causal layers remember, so no frame
// is computed twice.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_bf16.hpp"
#include "src/core/compute/npu/npu_host_conv1d.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

class NpuTtsVocoder {
public:
  struct Prof {
    double lin_ms{0}, conv_ms{0}, convt_ms{0}, snake_ms{0}, attn_ms{0}, other_ms{0},
        total_ms{0};
  } prof;

  /// `hybrid`: the wide convolutions on the NPU, everything else in fp32 on
  /// the host. Otherwise every matrix goes to the NPU.
  bool Open(const std::string& dir, NpuQuantGemmEngine* eng, std::string* err,
            bool hybrid = false) {
    eng_ = eng;
    err_ = &own_err_;  // `err` may not outlive Open()
    hybrid_ = hybrid;
    if (!NpuShardReader::OpenDir(dir, &rd_, err)) return false;
    if (Load())
      return true;
    if (err != nullptr)
      *err = own_err_;
    return false;
  }
  const std::string& error() const { return own_err_; }

  /// What the layers carry from one piece of speech to the next.
  struct Stream {
    std::deque<std::vector<float>> rows;  // per layer, in call order
    std::size_t next{0};
    std::size_t frames{0};  // decoded so far
  };

  /// The next piece of one utterance; a new Stream starts one.
  /// codes: [frames, 16] -> samples ((frames - skip) * 1920), clamped to
  /// [-1, 1]. The first `skip` frames of the first piece are context whose
  /// audio is not returned.
  bool Decode(const std::vector<std::uint32_t>& codes, std::size_t F,
              std::vector<float>* wav, std::size_t skip = 0,
              Stream* stream = nullptr) {
    Stream whole;
    st_ = stream != nullptr ? stream : &whole;
    st_->next = 0;
    prof = Prof{};
    const auto t_all = Clock::now();
    auto t = Clock::now();
    // --- quantizer
    std::vector<float> sem(F * 256), aco(F * 256, 0.0F), h(F * 512), ap(F * 512);
    PoolFor(F, [&](std::size_t b, std::size_t e) {
      for (std::size_t f = b; f < e; ++f) {
        const std::uint32_t c0 = codes[f * 16];
        for (std::size_t i = 0; i < 256; ++i)
          sem[f * 256 + i] = cb_sem_[c0 * 256 + i] / std::max(use_sem_[c0], 1e-5F);
        for (std::size_t g = 1; g < 16; ++g) {
          const std::uint32_t c = codes[f * 16 + g];
          const float inv = 1.0F / std::max(use_aco_[g - 1][c], 1e-5F);
          for (std::size_t i = 0; i < 256; ++i)
            aco[f * 256 + i] += cb_aco_[g - 1][c * 256 + i] * inv;
        }
      }
    }, 4);
    prof.other_ms += Ms(t);
    if (!Linear(proj_sem_, sem, F, &h) || !Linear(proj_aco_, aco, F, &ap)) return false;
    Add(&h, ap);
    // --- pre-conv + transformer
    std::vector<float> x1024;
    if (!Conv(pre_conv_, h, F, &x1024)) return false;
    std::vector<float> x(F * 512);
    if (!Linear(tin_, x1024, F, &x)) return false;
    if (!Transformer(&x, F)) return false;
    std::vector<float> y;
    if (!Linear(tout_, x, F, &y)) return false;
    // Everything below is a causal convolution reaching back under 11 frames,
    // so context audio needs no synthesis beyond that warm-up.
    constexpr std::size_t kConvContext = 11;
    skip = std::min(skip, F);
    const std::size_t warm = std::min(skip, kConvContext);
    y.erase(y.begin(), y.begin() + std::ptrdiff_t((skip - warm) * 1024));
    // --- upsample x2 x2 with ConvNeXt
    std::size_t T = F - (skip - warm);
    for (auto& st : up_) {
      std::vector<float> u;
      if (!ConvT(st.up, y, T, &u)) return false;
      T *= 2;
      t = Clock::now();
      std::vector<float> dw(T * 1024), nm(T * 1024);
      Depthwise(st, u, T, &dw);
      LayerNorm(dw, st.nw, st.nb, T, 1024, 1e-6F, &nm);
      prof.other_ms += Ms(t);
      std::vector<float> wide;
      if (!Linear(st.pw1, nm, T, &wide)) return false;
      t = Clock::now();
      PoolFor(wide.size(), [&](std::size_t b, std::size_t e) {
        GeluErf(wide.data() + b, wide.data() + b, e - b);
      }, 16384);
      prof.other_ms += Ms(t);
      if (!Linear(st.pw2, wide, T, &nm)) return false;
      t = Clock::now();
      ScaleAdd(&u, nm, st.gamma, T, 1024);
      prof.other_ms += Ms(t);
      y = std::move(u);
    }
    // --- decoder
    std::vector<float> d;
    if (!Conv(dec_in_, y, T, &d)) return false;
    std::size_t C = 1536;
    for (auto& blk : blocks_) {
      std::vector<float> a(d.size());
      Snake(blk.act, d, T, C, &a);
      std::vector<float> u;
      if (!ConvT(blk.up, a, T, &u)) return false;
      T *= blk.up.stride;
      C /= 2;
      for (auto& r : blk.res) {
        std::vector<float> br(u.size()), w1;
        Snake(r.a1, u, T, C, &br);
        if (!Conv(r.c1, br, T, &w1)) return false;
        Snake(r.a2, w1, T, C, &br);
        if (!Conv(r.c2, br, T, &w1)) return false;
        t = Clock::now();
        Add(&u, w1);
        prof.other_ms += Ms(t);
      }
      d = std::move(u);
    }
    std::vector<float> a(d.size());
    Snake(act_out_, d, T, 96, &a);
    std::vector<float> o;
    if (!Conv(out_conv_, a, T, &o)) return false;
    const std::size_t drop = std::min(T, warm * 1920);
    wav->resize(T - drop);
    for (std::size_t i = drop; i < T; ++i)
      (*wav)[i - drop] = std::min(1.0F, std::max(-1.0F, o[i]));
    st_->frames += F;
    prof.total_ms = Ms(t_all);
    return true;
  }

private:
  using Clock = std::chrono::steady_clock;
  static double Ms(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
  }

  /// One matrix [n, k]: packed for the NPU, or fp32 on the host.
  struct G {
    QuantWeightMatrix qm;
    std::size_t n{0}, k{0};
    std::vector<float> bias;  // n values (zeros when absent)
    std::vector<float> host;  // empty: on the NPU
  };
  struct Conv1 {
    G g;
    std::size_t cin{0}, cout{0}, k{0}, dil{1};
    /// On the NPU one matrix row can produce `group` output steps from the
    /// unbroken input they span; 0 = one step from its gathered taps.
    std::size_t group{0};
  };
  struct ConvTr {
    G g;  // rows n = tap*cout + co, K = cin
    std::vector<float> bias;
    std::size_t cin{0}, cout{0}, k{0}, stride{1};
  };
  struct Snk { std::vector<float> ea, ib; };
  struct Res { Snk a1, a2; Conv1 c1, c2; };
  struct Blk { Snk act; ConvTr up; Res res[3]; };
  struct Stage {
    ConvTr up;
    std::vector<float> dw, dwb, nw, nb, gamma;
    mutable std::vector<float> dwT;  // dw as tap-major [7][1024], built on first use
    G pw1, pw2;
  };
  struct Layer {
    G q, k, v, o, gate, up, down;
    std::vector<float> in_n, post_n, s_attn, s_mlp;
  };

  bool Rd(const std::string& n, std::size_t c, std::vector<float>* o) {
    return rd_.ReadF32(n, c, o, err_);
  }
  bool PackG(const std::vector<float>& w, std::size_t N, std::size_t K,
             const std::vector<float>* bias, bool on_npu, G* g) {
    g->n = N;
    g->k = K;
    g->bias.assign(N, 0.0F);
    if (bias != nullptr)
      std::copy(bias->begin(), bias->end(), g->bias.begin());
    if (!on_npu || CpuPackRequested()) {
      g->host = w;
      return true;
    }
    const std::size_t np = (N + 255) / 256 * 256, kp = (K + 255) / 256 * 256;
    std::vector<float> wp(np * kp, 0.0F);
    for (std::size_t r = 0; r < N; ++r)
      std::memcpy(&wp[r * kp], &w[r * K], K * sizeof(float));
    graph::RoundBfp16Ebs8NK(wp.data(), np, kp);
    if (!eng_->PackMatrixNK(wp.data(), np, kp, NpuQuantMode::kQ8Bfp16, true,
                            &g->qm, err_, true))
      return false;
    // The engine pads activations and drops the padded outputs itself.
    g->qm.N = N;
    g->qm.K = K;
    return true;
  }
  bool LoadLin(const std::string& p, std::size_t N, std::size_t K, bool bias, G* g) {
    std::vector<float> w, b;
    if (!Rd(p + ".weight", N * K, &w)) return false;
    if (bias && !Rd(p + ".bias", N, &b)) return false;
    return PackG(w, N, K, bias ? &b : nullptr, !hybrid_, g);
  }
  /// The kernels work in 1024 x 1024 blocks whatever a matrix fills of them, so
  /// narrow convolutions take several output steps per row. Picks the number
  /// with the least NPU time per step.
  static std::size_t StepsPerRow(const Conv1& c) {
    // us per dispatch of 1..4 blocks in K (npu_quant_gemm.cpp)
    static constexpr double kUs[5] = {0, 111, 182, 259, 316};
    const auto cost = [](std::size_t k, std::size_t n) {
      const std::size_t blocks = (k + 1023) / 1024;
      return (double(blocks / 4) * kUs[4] + kUs[blocks % 4]) *
             double((n + 1023) / 1024);
    };
    double best = cost(c.k * c.cin, c.cout);
    std::size_t group = 0;
    for (std::size_t g = 1; g * c.cout <= 1024; ++g) {
      const double us =
          cost(((c.k - 1) * c.dil + g) * c.cin, g * c.cout) / double(g);
      if (us < best) {
        best = us;
        group = g;
      }
    }
    return group;
  }
  bool LoadConv(const std::string& p, std::size_t cin, std::size_t cout,
                std::size_t k, std::size_t dil, bool wide, Conv1* c) {
    std::vector<float> w, b;
    if (!Rd(p + ".weight", cout * cin * k, &w) || !Rd(p + ".bias", cout, &b))
      return false;
    c->cin = cin; c->cout = cout; c->k = k; c->dil = dil;
    const bool on_npu = (wide || !hybrid_) && !CpuPackRequested();
    c->group = on_npu ? StepsPerRow(*c) : 0;
    const std::size_t steps = std::max<std::size_t>(1, c->group);
    const std::size_t apart = c->group > 0 ? dil : 1;  // rows between taps
    const std::size_t K = ((k - 1) * apart + steps) * cin;
    std::vector<float> nk(steps * cout * K, 0.0F), bias(steps * cout);
    for (std::size_t g = 0; g < steps; ++g) {
      std::copy(b.begin(), b.end(), bias.begin() + std::ptrdiff_t(g * cout));
      for (std::size_t co = 0; co < cout; ++co)
        for (std::size_t t = 0; t < k; ++t)
          for (std::size_t ci = 0; ci < cin; ++ci)
            nk[(g * cout + co) * K + (g + t * apart) * cin + ci] =
                w[(co * cin + ci) * k + t];
    }
    return PackG(nk, steps * cout, K, &bias, on_npu, &c->g);
  }
  bool LoadConvT(const std::string& p, std::size_t cin, std::size_t cout,
                 std::size_t k, std::size_t stride, bool wide, ConvTr* c) {
    std::vector<float> w;
    if (!Rd(p + ".weight", cin * cout * k, &w) || !Rd(p + ".bias", cout, &c->bias))
      return false;
    std::vector<float> nk(cout * k * cin);
    for (std::size_t ci = 0; ci < cin; ++ci)
      for (std::size_t co = 0; co < cout; ++co)
        for (std::size_t t = 0; t < k; ++t)
          nk[(t * cout + co) * cin + ci] = w[(ci * cout + co) * k + t];
    c->cin = cin; c->cout = cout; c->k = k; c->stride = stride;
    return PackG(nk, cout * k, cin, nullptr, wide || !hybrid_, &c->g);
  }
  bool LoadSnake(const std::string& a, const std::string& b, std::size_t c, Snk* s) {
    std::vector<float> al, be;
    if (!Rd(a, c, &al) || !Rd(b, c, &be)) return false;
    s->ea.resize(c); s->ib.resize(c);
    for (std::size_t i = 0; i < c; ++i) {
      s->ea[i] = std::exp(al[i]);
      s->ib[i] = 1.0F / (std::exp(be[i]) + 1e-9F);
    }
    return true;
  }

  bool Load() {
    std::vector<float> w;
    const std::string q = "decoder.quantizer.";
    if (!Rd(q + "rvq_first.vq.layers.0._codebook.embedding_sum", 2048 * 256, &cb_sem_) ||
        !Rd(q + "rvq_first.vq.layers.0._codebook.cluster_usage", 2048, &use_sem_))
      return false;
    cb_aco_.resize(15);
    use_aco_.resize(15);
    for (std::size_t g = 0; g < 15; ++g) {
      const std::string p = q + "rvq_rest.vq.layers." + std::to_string(g) + "._codebook.";
      if (!Rd(p + "embedding_sum", 2048 * 256, &cb_aco_[g]) ||
          !Rd(p + "cluster_usage", 2048, &use_aco_[g]))
        return false;
    }
    if (!LoadLin(q + "rvq_first.output_proj", 512, 256, false, &proj_sem_) ||
        !LoadLin(q + "rvq_rest.output_proj", 512, 256, false, &proj_aco_))
      return false;
    if (!LoadConv("decoder.pre_conv.conv", 512, 1024, 3, 1, false, &pre_conv_))
      return false;
    const std::string t = "decoder.pre_transformer.";
    if (!LoadLin(t + "input_proj", 512, 1024, true, &tin_) ||
        !LoadLin(t + "output_proj", 1024, 512, true, &tout_) ||
        !Rd(t + "norm.weight", 512, &norm_w_))
      return false;
    layers_.resize(8);
    for (std::size_t l = 0; l < 8; ++l) {
      const std::string p = t + "layers." + std::to_string(l) + ".";
      Layer& L = layers_[l];
      if (!LoadLin(p + "self_attn.q_proj", 1024, 512, false, &L.q) ||
          !LoadLin(p + "self_attn.k_proj", 1024, 512, false, &L.k) ||
          !LoadLin(p + "self_attn.v_proj", 1024, 512, false, &L.v) ||
          !LoadLin(p + "self_attn.o_proj", 512, 1024, false, &L.o) ||
          !LoadLin(p + "mlp.gate_proj", 1024, 512, false, &L.gate) ||
          !LoadLin(p + "mlp.up_proj", 1024, 512, false, &L.up) ||
          !LoadLin(p + "mlp.down_proj", 512, 1024, false, &L.down) ||
          !Rd(p + "input_layernorm.weight", 512, &L.in_n) ||
          !Rd(p + "post_attention_layernorm.weight", 512, &L.post_n) ||
          !Rd(p + "self_attn_layer_scale.scale", 512, &L.s_attn) ||
          !Rd(p + "mlp_layer_scale.scale", 512, &L.s_mlp))
        return false;
    }
    up_.resize(2);
    for (std::size_t i = 0; i < 2; ++i) {
      const std::string p = "decoder.upsample." + std::to_string(i) + ".";
      Stage& s = up_[i];
      if (!LoadConvT(p + "0.conv", 1024, 1024, 2, 2, false, &s.up) ||
          !Rd(p + "1.dwconv.conv.weight", 1024 * 7, &s.dw) ||
          !Rd(p + "1.dwconv.conv.bias", 1024, &s.dwb) ||
          !Rd(p + "1.norm.weight", 1024, &s.nw) ||
          !Rd(p + "1.norm.bias", 1024, &s.nb) ||
          !Rd(p + "1.gamma", 1024, &s.gamma) ||
          !LoadLin(p + "1.pwconv1", 4096, 1024, true, &s.pw1) ||
          !LoadLin(p + "1.pwconv2", 1024, 4096, true, &s.pw2))
        return false;
    }
    if (!LoadConv("decoder.decoder.0.conv", 1024, 1536, 7, 1, false, &dec_in_))
      return false;
    const std::size_t rates[4] = {8, 5, 4, 3};
    const std::size_t dils[3] = {1, 3, 9};
    std::size_t cin = 1536;
    blocks_.resize(4);
    for (std::size_t b = 0; b < 4; ++b) {
      const std::size_t cout = cin / 2;
      const std::string p = "decoder.decoder." + std::to_string(b + 1) + ".block.";
      Blk& B = blocks_[b];
      if (!LoadSnake(p + "0.alpha", p + "0.beta", cin, &B.act) ||
          !LoadConvT(p + "1.conv", cin, cout, rates[b] * 2, rates[b], true,
                     &B.up))
        return false;
      for (std::size_t u = 0; u < 3; ++u) {
        const std::string r = p + std::to_string(u + 2) + ".";
        if (!LoadSnake(r + "act1.alpha", r + "act1.beta", cout, &B.res[u].a1) ||
            !LoadConv(r + "conv1.conv", cout, cout, 7, dils[u], true,
                      &B.res[u].c1) ||
            !LoadSnake(r + "act2.alpha", r + "act2.beta", cout, &B.res[u].a2) ||
            !LoadConv(r + "conv2.conv", cout, cout, 1, 1, true, &B.res[u].c2))
          return false;
      }
      cin = cout;
    }
    return LoadSnake("decoder.decoder.5.alpha", "decoder.decoder.5.beta", 96,
                     &act_out_) &&
           LoadConv("decoder.decoder.6.conv", 96, 1, 7, 1, false, &out_conv_);
  }

  // ---- streaming state
  /// The slot of the calling layer; layers run in the same order every time.
  std::vector<float>& Memory(std::size_t size) {
    if (st_->next == st_->rows.size())
      st_->rows.emplace_back(size, 0.0F);
    return st_->rows[st_->next++];
  }
  /// Moves the last rows of memory + x into memory.
  static void Remember(std::vector<float>* memory, const float* x,
                       std::size_t size) {
    const std::size_t n = memory->size();
    if (size >= n) {
      std::copy_n(x + (size - n), n, memory->begin());
      return;
    }
    std::copy(memory->begin() + std::ptrdiff_t(size), memory->end(),
              memory->begin());
    std::copy_n(x, size, memory->end() - std::ptrdiff_t(size));
  }

  // ---- GEMM wrappers
  bool RunG(const G& g, const float* A, std::size_t m, float* C) {
    if (g.host.empty())
      return eng_->Gemm(A, m, g.qm, C, g.bias.data(), nullptr, err_);
    if (NpuQuantGemmEngine::CpuGemmNK(A, m, g.host.data(), g.n, g.k,
                                      g.bias.data(), C))
      return true;
    *err_ = "no OpenBLAS";
    return false;
  }
  bool Linear(const G& g, const std::vector<float>& x, std::size_t m,
              std::vector<float>* y) {
    const auto t0 = Clock::now();
    y->resize(m * g.n);
    const bool ok = RunG(g, x.data(), m, y->data());
    prof.lin_ms += Ms(t0);
    return ok;
  }
  /// The input of a convolution preceded by what the layer remembers. Each
  /// output step reads `k` rows of it, `dil` rows apart.
  template<class T>
  static void CopyWindow(const T* rows, const Conv1& cv, std::size_t step,
                         std::size_t k0, std::size_t n, T* dst) {
    while (n > 0) {
      const std::size_t tap = k0 / cv.cin, offset = k0 % cv.cin;
      const std::size_t part = std::min(n, cv.cin - offset);
      std::memcpy(dst, rows + (step + tap * cv.dil) * cv.cin + offset,
                  part * sizeof(T));
      dst += part;
      k0 += part;
      n -= part;
    }
  }
  bool Conv(const Conv1& cv, const std::vector<float>& x, std::size_t T,
            std::vector<float>* y) {
    const auto t0 = Clock::now();
    const G& g = cv.g;
    y->resize(T * cv.cout);
    const std::size_t pad = (cv.k - 1) * cv.dil * cv.cin;
    std::vector<float>& before = Memory(pad);
    bool ok = true;
    if (g.host.empty()) {
      const std::size_t steps = std::max<std::size_t>(1, cv.group);
      const std::size_t m = (T + steps - 1) / steps;
      // Converted once: the windows overlap. The last row may reach past the
      // end, into zeros and outputs that are dropped.
      std::vector<std::uint16_t> rows(pad + m * steps * cv.cin);
      PackBf16Row(before.data(), rows.data(), pad);
      PoolFor(
          T,
          [&](std::size_t b, std::size_t e) {
            PackBf16Row(&x[b * cv.cin], &rows[pad + b * cv.cin],
                        (e - b) * cv.cin);
          },
          256);
      y->resize(m * steps * cv.cout);
      ok = eng_->Gemm(
          [&](std::size_t row, std::size_t k0, std::size_t n,
              std::uint16_t* dst) {
            if (cv.group == 0)
              CopyWindow(rows.data(), cv, row, k0, n, dst);
            else
              std::memcpy(dst, &rows[row * steps * cv.cin + k0],
                          n * sizeof(std::uint16_t));
          },
          m, g.qm, y->data(), g.bias.data(), err_);
      y->resize(T * cv.cout);
    } else if (cv.k == 1) {
      ok = RunG(g, x.data(), T, y->data());
    } else {
      std::vector<float> rows(before), a;
      rows.insert(rows.end(), x.begin(),
                  x.begin() + std::ptrdiff_t(T * cv.cin));
      constexpr std::size_t kTile = 8192;
      for (std::size_t t1 = 0; ok && t1 < T; t1 += kTile) {
        const std::size_t m = std::min(kTile, T - t1);
        a.resize(m * g.k);
        PoolFor(
            m,
            [&](std::size_t b, std::size_t e) {
              for (std::size_t i = b; i < e; ++i)
                CopyWindow(rows.data(), cv, t1 + i, 0, g.k, &a[i * g.k]);
            },
            16);
        ok = RunG(g, a.data(), m, &(*y)[t1 * cv.cout]);
      }
    }
    Remember(&before, x.data(), T * cv.cin);
    prof.conv_ms += Ms(t0);
    return ok;
  }
  bool ConvT(const ConvTr& cv, const std::vector<float>& x, std::size_t T,
             std::vector<float>* y) {
    const auto t0 = Clock::now();
    const G& g = cv.g;
    const std::size_t To = T * cv.stride;
    // The taps past the end belong to the next piece.
    std::vector<float>& over = Memory((cv.k - cv.stride) * cv.cout);
    y->assign(To * cv.cout + over.size(), 0.0F);
    std::copy(over.begin(), over.end(), y->begin());
    std::vector<float> c;
    constexpr std::size_t kTile = 4096;
    for (std::size_t t1 = 0; t1 < T; t1 += kTile) {
      const std::size_t m = std::min(kTile, T - t1);
      c.resize(m * g.n);
      if (!RunG(g, &x[t1 * cv.cin], m, c.data()))
        return false;
      // overlap-add: input step t -> output steps t*stride + tap. Split over
      // output channels: neighbouring steps write the same rows.
      PoolFor(
          cv.cout,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t i = 0; i < m; ++i) {
              for (std::size_t tap = 0; tap < cv.k; ++tap) {
                const float* row = &c[i * g.n + tap * cv.cout];
                float* o = &(*y)[((t1 + i) * cv.stride + tap) * cv.cout];
                for (std::size_t co = b; co < e; ++co)
                  o[co] += row[co];
              }
            }
          },
          16);
    }
    std::copy(y->end() - std::ptrdiff_t(over.size()), y->end(), over.begin());
    y->resize(To * cv.cout);
    PoolFor(To, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = b; r < e; ++r)
        for (std::size_t co = 0; co < cv.cout; ++co) (*y)[r * cv.cout + co] += cv.bias[co];
    }, 256);
    prof.convt_ms += Ms(t0);
    return true;
  }

  // ---- host ops
  void Snake(const Snk& s, const std::vector<float>& x, std::size_t T, std::size_t C,
             std::vector<float>* y) {
    const auto t0 = Clock::now();
    y->resize(x.size());
    PoolFor(T, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = b; r < e; ++r) {
        const float* p = &x[r * C];
        float* o = &(*y)[r * C];
        SnakeRow(p, s.ea.data(), s.ib.data(), o, C);
      }
    }, 64);
    prof.snake_ms += Ms(t0);
  }
  static void Add(std::vector<float>* a, const std::vector<float>& b) {
    PoolFor(a->size(), [&](std::size_t s, std::size_t e) {
      for (std::size_t i = s; i < e; ++i) (*a)[i] += b[i];
    }, 65536);
  }
  static void ScaleAdd(std::vector<float>* r, const std::vector<float>& u,
                       const std::vector<float>& sc, std::size_t T, std::size_t C) {
    PoolFor(T, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t c = 0; c < C; ++c)
          (*r)[t * C + c] += u[t * C + c] * sc[c];
    }, 64);
  }
  static void LayerNorm(const std::vector<float>& x, const std::vector<float>& w,
                        const std::vector<float>& b, std::size_t T, std::size_t C,
                        float eps, std::vector<float>* y) {
    y->resize(x.size());
    PoolFor(T, [&](std::size_t b0, std::size_t e0) {
      for (std::size_t r = b0; r < e0; ++r) {
        const float* p = &x[r * C];
        double s = 0, ss = 0;
        for (std::size_t i = 0; i < C; ++i) { s += p[i]; ss += double(p[i]) * p[i]; }
        const double mean = s / C, var = ss / C - mean * mean;
        const float inv = float(1.0 / std::sqrt(var + eps));
        for (std::size_t i = 0; i < C; ++i)
          (*y)[r * C + i] = (p[i] - float(mean)) * inv * w[i] + b[i];
      }
    }, 16);
  }
  static void RmsNorm(const std::vector<float>& x, const std::vector<float>& w,
                      std::size_t T, std::size_t C, std::vector<float>* y) {
    y->resize(x.size());
    PoolFor(T, [&](std::size_t b0, std::size_t e0) {
      for (std::size_t r = b0; r < e0; ++r) {
        const float* p = &x[r * C];
        double ss = 0;
        for (std::size_t i = 0; i < C; ++i) ss += double(p[i]) * p[i];
        const float inv = float(1.0 / std::sqrt(ss / C + 1e-5));
        for (std::size_t i = 0; i < C; ++i) (*y)[r * C + i] = p[i] * inv * w[i];
      }
    }, 16);
  }
  void Depthwise(const Stage& st, const std::vector<float>& x, std::size_t T,
                 std::vector<float>* y) {
    if (st.dwT.empty()) st.dwT = DwConvWeightsTapMajor(st.dw.data(), 1024, 7);
    constexpr std::size_t kPad = 6;
    std::vector<float>& before = Memory(kPad * 1024);
    std::vector<float> in(before), out((kPad + T) * 1024);
    in.insert(in.end(), x.begin(), x.end());
    DepthwiseConv1d(in.data(), kPad + T, 1024, 1024, st.dwT.data(),
                    st.dwb.data(), DwConv1dSpec{7, 1, true, false}, out.data(),
                    1024, nullptr, 32);
    y->assign(out.begin() + std::ptrdiff_t(kPad * 1024), out.end());
    Remember(&before, x.data(), T * 1024);
  }
  bool Transformer(std::vector<float>* x, std::size_t F) {
    std::vector<float> nrm, q, k, v, att(F * 1024), o, gt, up, act(F * 1024);
    for (auto& L : layers_) {
      auto t0 = Clock::now();
      RmsNorm(*x, L.in_n, F, 512, &nrm);
      prof.other_ms += Ms(t0);
      if (!Linear(L.q, nrm, F, &q) || !Linear(L.k, nrm, F, &k) || !Linear(L.v, nrm, F, &v))
        return false;
      t0 = Clock::now();
      Rope(&q, &k, F, st_->frames);
      // Keys and values of the earlier frames in the window come first.
      const std::size_t had = std::min(st_->frames, kWindow - 1);
      std::vector<float>& old_k = Memory((kWindow - 1) * 1024);
      std::vector<float>& old_v = Memory((kWindow - 1) * 1024);
      const auto tail = [&](const std::vector<float>& m) {
        return m.end() - std::ptrdiff_t(had * 1024);
      };
      std::vector<float> ks(tail(old_k), old_k.cend()),
          vs(tail(old_v), old_v.cend());
      ks.insert(ks.end(), k.begin(), k.end());
      vs.insert(vs.end(), v.begin(), v.end());
      Remember(&old_k, k.data(), F * 1024);
      Remember(&old_v, v.data(), F * 1024);
      {
        PoolFor(
            F * 16,
            [&](std::size_t b, std::size_t e) {
              float sc[kWindow];
              for (std::size_t it = b; it < e; ++it) {
                const std::size_t t = it / 16, h = it % 16;
                const std::size_t last = had + t;
                const std::size_t first =
                    last + 1 > kWindow ? last + 1 - kWindow : 0;
                float mx = -1e30F;
                for (std::size_t s = first; s <= last; ++s) {
                  float d = 0;
                  for (std::size_t i = 0; i < 64; ++i)
                    d += q[t * 1024 + h * 64 + i] * ks[s * 1024 + h * 64 + i];
                  sc[s - first] = d * 0.125F;
                  mx = std::max(mx, sc[s - first]);
                }
                float sum = 0;
                for (std::size_t s = first; s <= last; ++s) {
                  sc[s - first] = std::exp(sc[s - first] - mx);
                  sum += sc[s - first];
                }
                for (std::size_t i = 0; i < 64; ++i) {
                  float r = 0;
                  for (std::size_t s = first; s <= last; ++s)
                    r += sc[s - first] * vs[s * 1024 + h * 64 + i];
                  att[t * 1024 + h * 64 + i] = r / sum;
                }
              }
            },
            8);
      }
      prof.attn_ms += Ms(t0);
      if (!Linear(L.o, att, F, &o)) return false;
      t0 = Clock::now();
      ScaleAdd(x, o, L.s_attn, F, 512);
      RmsNorm(*x, L.post_n, F, 512, &nrm);
      prof.other_ms += Ms(t0);
      if (!Linear(L.gate, nrm, F, &gt) || !Linear(L.up, nrm, F, &up)) return false;
      t0 = Clock::now();
      PoolFor(F * 1024, [&](std::size_t b, std::size_t e) {
        for (std::size_t i = b; i < e; ++i) act[i] = gt[i] / (1.0F + std::exp(-gt[i])) * up[i];
      }, 4096);
      prof.other_ms += Ms(t0);
      if (!Linear(L.down, act, F, &o)) return false;
      t0 = Clock::now();
      ScaleAdd(x, o, L.s_mlp, F, 512);
      prof.other_ms += Ms(t0);
    }
    std::vector<float> n2;
    RmsNorm(*x, norm_w_, F, 512, &n2);
    *x = std::move(n2);
    return true;
  }
  static void Rope(std::vector<float>* q, std::vector<float>* k, std::size_t F,
                   std::size_t pos) {
    float inv_freq[32];
    for (std::size_t p = 0; p < 32; ++p)
      inv_freq[p] = std::pow(10000.0F, -2.0F * float(p) / 64.0F);
    PoolFor(F, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t) {
        for (std::size_t p = 0; p < 32; ++p) {
          const float ang = float(pos + t) * inv_freq[p];
          const float sn = std::sin(ang), cs = std::cos(ang);
          const std::size_t row_base = t * 1024 + p;
          for (std::size_t h = 0; h < 16; ++h) {
            const std::size_t base = row_base + h * 64;
            const float ql = (*q)[base], qr = (*q)[base + 32];
            (*q)[base] = ql * cs - qr * sn;
            (*q)[base + 32] = qr * cs + ql * sn;
            const float kl = (*k)[base], kr = (*k)[base + 32];
            (*k)[base] = kl * cs - kr * sn;
            (*k)[base + 32] = kr * cs + kl * sn;
          }
        }
      }
    }, 8);
  }

  static constexpr std::size_t kWindow = 72;
  Stream* st_{nullptr};  // of the current call
  bool hybrid_{false};
  NpuQuantGemmEngine* eng_{nullptr};
  std::string* err_{nullptr};
  std::string own_err_;
  NpuShardReader rd_;
  std::vector<float> cb_sem_, use_sem_, norm_w_;
  std::vector<std::vector<float>> cb_aco_, use_aco_;
  G proj_sem_, proj_aco_, tin_, tout_;
  Conv1 pre_conv_, dec_in_, out_conv_;
  std::vector<Layer> layers_;
  std::vector<Stage> up_;
  std::vector<Blk> blocks_;
  Snk act_out_;
};

}  // namespace mbufo::core::npu