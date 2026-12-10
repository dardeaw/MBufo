#pragma once
// Qwen3-TTS Base speaker encoder (ECAPA-TDNN: reference audio -> 2048-d x-vector) on the
// NPU quantized-GEMM engine. Every conv (im2col, reflect padding) and the final fc run as
// engine GEMMs; log-mel front end, ReLU/tanh/sigmoid, Res2Net channel splits, squeeze-excite,
// attentive statistics pooling and the residual adds are host code. Mirrors
// src/models/qwen3_tts/hip/speaker_encoder_runtime.cpp (bfloat16 rounding after each conv).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numbers>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

class NpuTtsSpeakerEncoder {
public:
  struct Prof { double mel_ms{0}, conv_ms{0}, host_ms{0}, total_ms{0}; } prof;

  /// dir = model root (the shards holding `speaker_encoder.*`).
  bool Open(const std::string& dir, NpuQuantGemmEngine* eng, std::string* err) {
    eng_ = eng;
    err_ = &own_err_;
    cpu_ = std::getenv("MBUFO_NPU_CPU_BASELINE") != nullptr;
    if (!NpuShardReader::OpenDir(dir, &rd_, err)) return false;
    if (Load()) return true;
    if (err != nullptr) *err = own_err_;
    return false;
  }
  const std::string& error() const { return own_err_; }

  /// wave24: mono 24 kHz reference audio -> 2048-d embedding.
  bool Encode(const std::vector<float>& wave24, std::vector<float>* embedding) {
    prof = Prof{};
    const auto t_all = Clock::now();
    std::vector<float> feat;
    std::size_t F = 0;
    auto t0 = Clock::now();
    if (!Features(wave24, &feat, &F)) return false;
    prof.mel_ms = Ms(t0);
    Round(&feat);
    std::vector<float> x;
    if (!Tdnn(block0_, feat, F, &x)) return false;
    std::vector<float> h1, h2, h3;
    if (!Block(blocks_[0], x, F, &h1) || !Block(blocks_[1], h1, F, &h2) ||
        !Block(blocks_[2], h2, F, &h3))
      return false;
    t0 = Clock::now();
    std::vector<float> cat(F * 1536);
    for (std::size_t r = 0; r < F; ++r) {
      std::memcpy(&cat[r * 1536], &h1[r * 512], 512 * 4);
      std::memcpy(&cat[r * 1536 + 512], &h2[r * 512], 512 * 4);
      std::memcpy(&cat[r * 1536 + 1024], &h3[r * 512], 512 * 4);
    }
    prof.host_ms += Ms(t0);
    std::vector<float> agg;
    if (!Tdnn(mfa_, cat, F, &agg)) return false;
    // attentive statistics pooling
    t0 = Clock::now();
    std::vector<float> asp_in(F * 4608);
    ParFor(1536, [&](std::size_t b, std::size_t e) {
      for (std::size_t c = b; c < e; ++c) {
        float sum = 0, sq = 0;
        for (std::size_t r = 0; r < F; ++r) { const float v = agg[r * 1536 + c]; sum += v; sq = std::fma(v, v, sq); }
        const float mean = sum / float(F);
        const float var = std::max(sq / float(F) - mean * mean, 0.0F);
        const float sd = std::sqrt(var + 1.0e-12F);
        for (std::size_t r = 0; r < F; ++r) {
          asp_in[r * 4608 + c] = agg[r * 1536 + c];
          asp_in[r * 4608 + 1536 + c] = mean;
          asp_in[r * 4608 + 3072 + c] = sd;
        }
      }
    }, 16);
    Round(&asp_in);
    prof.host_ms += Ms(t0);
    std::vector<float> a1, a2;
    if (!Tdnn(asp_tdnn_, asp_in, F, &a1)) return false;
    for (float& v : a1) v = std::tanh(v);
    if (!Conv(asp_conv_, a1, F, &a2)) return false;
    t0 = Clock::now();
    ParFor(1536, [&](std::size_t b, std::size_t e) {  // softmax over time per channel
      for (std::size_t c = b; c < e; ++c) {
        float mx = -std::numeric_limits<float>::infinity();
        for (std::size_t r = 0; r < F; ++r) mx = std::max(mx, a2[r * 1536 + c]);
        float sum = 0;
        for (std::size_t r = 0; r < F; ++r) { const float v = std::exp(a2[r * 1536 + c] - mx); a2[r * 1536 + c] = v; sum += v; }
        const float inv = 1.0F / sum;
        for (std::size_t r = 0; r < F; ++r) a2[r * 1536 + c] = Bf(a2[r * 1536 + c] * inv);
      }
    }, 16);
    std::vector<float> pooled(3072);
    ParFor(1536, [&](std::size_t b, std::size_t e) {
      for (std::size_t c = b; c < e; ++c) {
        float mean = 0, second = 0;
        for (std::size_t r = 0; r < F; ++r) {
          const float w = a2[r * 1536 + c], v = agg[r * 1536 + c];
          mean = std::fma(w, v, mean);
          second = std::fma(w, v * v, second);
        }
        pooled[c] = Bf(mean);
        pooled[1536 + c] = Bf(std::sqrt(std::max(second - mean * mean, 0.0F) + 1.0e-12F));
      }
    }, 16);
    prof.host_ms += Ms(t0);
    if (!Conv(fc_, pooled, 1, embedding)) return false;
    prof.total_ms = Ms(t_all);
    return true;
  }

private:
  using Clock = std::chrono::steady_clock;
  static double Ms(Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
  }
  static float Bf(float v) {
    std::uint32_t u;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7fffffffU) > 0x7f800000U) return v;
    u += 0x7fffU + ((u >> 16) & 1U);
    u &= 0xffff0000U;
    std::memcpy(&v, &u, 4);
    return v;
  }
  static void Round(std::vector<float>* v) {
    ParFor(v->size(), [&](std::size_t b, std::size_t e) {
      for (std::size_t k = b; k < e; ++k) (*v)[k] = Bf((*v)[k]);
    }, 65536);
  }

  struct G {
    QuantWeightMatrix qm;
    std::size_t n{0}, k{0}, np{0}, kp{0};
    std::vector<float> bias, w_cpu;
  };
  struct Cv { G g; std::size_t cin{0}, cout{0}, k{0}, dil{1}; };
  struct Blk { Cv tdnn1, tdnn2, se1, se2; Cv res[7]; };

  bool PackG(const std::vector<float>& w, std::size_t N, std::size_t K,
             const std::vector<float>& bias, G* g) {
    g->n = N; g->k = K;
    if (cpu_) {
      g->np = N; g->kp = K; g->w_cpu = w; g->bias = bias;
      return true;
    }
    g->np = (N + 255) / 256 * 256;
    g->kp = (K + 255) / 256 * 256;
    std::vector<float> wp(g->np * g->kp, 0.0F);
    for (std::size_t r = 0; r < N; ++r) std::memcpy(&wp[r * g->kp], &w[r * K], K * sizeof(float));
    graph::RoundBfp16Ebs8NK(wp.data(), g->np, g->kp);
    g->bias.assign(g->np, 0.0F);
    std::copy(bias.begin(), bias.end(), g->bias.begin());
    return eng_->PackMatrixNK(wp.data(), g->np, g->kp, NpuQuantMode::kQ8Bfp16, true, &g->qm,
                              err_, true);
  }
  bool LoadConv(const std::string& suffix, std::size_t cin, std::size_t cout, std::size_t k,
                std::size_t dil, Cv* c) {
    const std::string pre = "speaker_encoder." + suffix;
    std::vector<float> w, b;
    if (!rd_.ReadF32(pre + ".weight", cout * cin * k, &w, err_) ||
        !rd_.ReadF32(pre + ".bias", cout, &b, err_))
      return false;
    c->cin = cin; c->cout = cout; c->k = k; c->dil = dil;
    return PackG(w, cout, cin * k, b, &c->g);  // [cout, cin, k] already row-major [cout, cin*k]
  }
  bool Load() {
    if (!LoadConv("blocks.0.conv", 128, 512, 5, 1, &block0_)) return false;
    blocks_.resize(3);
    for (std::size_t b = 1; b <= 3; ++b) {
      const std::string pre = "blocks." + std::to_string(b);
      Blk& L = blocks_[b - 1];
      if (!LoadConv(pre + ".tdnn1.conv", 512, 512, 1, 1, &L.tdnn1) ||
          !LoadConv(pre + ".tdnn2.conv", 512, 512, 1, 1, &L.tdnn2) ||
          !LoadConv(pre + ".se_block.conv1", 512, 128, 1, 1, &L.se1) ||
          !LoadConv(pre + ".se_block.conv2", 128, 512, 1, 1, &L.se2))
        return false;
      for (std::size_t i = 0; i < 7; ++i)
        if (!LoadConv(pre + ".res2net_block.blocks." + std::to_string(i) + ".conv", 64, 64, 3,
                      b + 1, &L.res[i]))
          return false;
    }
    return LoadConv("mfa.conv", 1536, 1536, 1, 1, &mfa_) &&
           LoadConv("asp.tdnn.conv", 4608, 128, 1, 1, &asp_tdnn_) &&
           LoadConv("asp.conv", 128, 1536, 1, 1, &asp_conv_) && LoadConv("fc", 3072, 2048, 1, 1, &fc_);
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
  static std::ptrdiff_t Reflect(std::ptrdiff_t i, std::ptrdiff_t n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - i - 2;
    return i;
  }
  /// Same-length conv, reflect padding (dil*(k-1)/2 each side), bias, bf16 round.
  bool Conv(const Cv& cv, const std::vector<float>& x, std::size_t T, std::vector<float>* y) {
    const auto t0 = Clock::now();
    const G& g = cv.g;
    y->resize(T * cv.cout);
    const std::ptrdiff_t pad = std::ptrdiff_t(cv.dil * (cv.k - 1) / 2);
    const std::size_t tile = 4096;
    std::vector<float> a, c;
    for (std::size_t t1 = 0; t1 < T; t1 += tile) {
      const std::size_t m = std::min(tile, T - t1);
      const float* A;
      if (cv.k == 1 && g.kp == cv.cin) {
        A = &x[t1 * cv.cin];
      } else {
        a.assign(m * g.kp, 0.0F);
        ParFor(m, [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i)
            for (std::size_t tap = 0; tap < cv.k; ++tap) {
              const std::ptrdiff_t s = Reflect(std::ptrdiff_t(t1 + i + tap * cv.dil) - pad, std::ptrdiff_t(T));
              const float* src = &x[std::size_t(s) * cv.cin];
              for (std::size_t ci = 0; ci < cv.cin; ++ci) a[i * g.kp + ci * cv.k + tap] = src[ci];
            }
        }, 8);
        A = a.data();
      }
      float* dst = &(*y)[t1 * cv.cout];
      if (g.np == cv.cout) {
        if (!RunG(g, A, m, dst)) return false;
      } else {
        c.resize(m * g.np);
        if (!RunG(g, A, m, c.data())) return false;
        for (std::size_t i = 0; i < m; ++i) std::memcpy(&dst[i * cv.cout], &c[i * g.np], cv.cout * 4);
      }
    }
    Round(y);
    prof.conv_ms += Ms(t0);
    return true;
  }
  bool Tdnn(const Cv& cv, const std::vector<float>& x, std::size_t T, std::vector<float>* y) {
    if (!Conv(cv, x, T, y)) return false;
    for (float& v : *y) v = std::max(v, 0.0F);
    return true;
  }
  bool Block(const Blk& b, const std::vector<float>& in, std::size_t F, std::vector<float>* out) {
    std::vector<float> t1, third(F * 512), chunk(F * 64), prev(F * 64), comb, o;
    if (!Tdnn(b.tdnn1, in, F, &t1)) return false;
    for (std::size_t s = 0; s < 8; ++s) {
      for (std::size_t r = 0; r < F; ++r) std::memcpy(&chunk[r * 64], &t1[r * 512 + s * 64], 64 * 4);
      const std::vector<float>* branch = &chunk;
      if (s == 0) {
        prev = chunk;
      } else {
        if (s > 1) {
          comb.resize(F * 64);
          for (std::size_t i = 0; i < comb.size(); ++i) comb[i] = chunk[i] + prev[i];
          branch = &comb;
        }
        if (!Tdnn(b.res[s - 1], *branch, F, &o)) return false;
        prev = o;
        branch = &o;
      }
      for (std::size_t r = 0; r < F; ++r) std::memcpy(&third[r * 512 + s * 64], &(*branch)[r * 64], 64 * 4);
    }
    std::vector<float> y, v, v2;
    if (!Tdnn(b.tdnn2, third, F, &y)) return false;
    v.assign(512, 0.0F);
    for (std::size_t c = 0; c < 512; ++c) {
      float sum = 0;
      for (std::size_t r = 0; r < F; ++r) sum += y[r * 512 + c];
      v[c] = sum / float(F);
    }
    if (!Tdnn(b.se1, v, 1, &v2) || !Conv(b.se2, v2, 1, &v)) return false;
    out->resize(F * 512);
    for (std::size_t r = 0; r < F; ++r)
      for (std::size_t c = 0; c < 512; ++c)
        (*out)[r * 512 + c] = Bf(y[r * 512 + c] * (1.0F / (1.0F + std::exp(-v[c]))) + in[r * 512 + c]);
    return true;
  }

  // ---- log-mel front end (24 kHz, 1024 FFT, hop 256, 128 mel bins), as the HIP runtime
  static void Fft(std::vector<std::complex<float>>& v) {
    const std::size_t n = v.size();
    for (std::size_t i = 1, j = 0; i < n; ++i) {
      std::size_t bit = n >> 1U;
      for (; (j & bit) != 0; bit >>= 1U) j ^= bit;
      j ^= bit;
      if (i < j) std::swap(v[i], v[j]);
    }
    for (std::size_t len = 2; len <= n; len <<= 1U) {
      const float ang = -2.0F * std::numbers::pi_v<float> / float(len);
      const std::complex<float> root(std::cos(ang), std::sin(ang));
      for (std::size_t off = 0; off < n; off += len) {
        std::complex<float> f(1.0F, 0.0F);
        for (std::size_t i = 0; i < len / 2; ++i) {
          const std::complex<float> ev = v[off + i], od = f * v[off + i + len / 2];
          v[off + i] = ev + od;
          v[off + i + len / 2] = ev - od;
          f *= root;
        }
      }
    }
  }
  static float HzToMel(float hz) {
    constexpr float scale = 200.0F / 3.0F, bh = 1000.0F, bm = bh / scale, ls = 0.06875177742094912F;
    return hz >= bh ? bm + std::log(hz / bh) / ls : hz / scale;
  }
  static float MelToHz(float mel) {
    constexpr float scale = 200.0F / 3.0F, bh = 1000.0F, bm = bh / scale, ls = 0.06875177742094912F;
    return mel >= bm ? bh * std::exp(ls * (mel - bm)) : mel * scale;
  }
  static const std::vector<float>& Filterbank() {
    static const std::vector<float> fb = [] {
      constexpr std::size_t kMel = 128, kBins = 513;
      const float mmin = HzToMel(0.0F), mmax = HzToMel(12000.0F);
      std::vector<float> hz(kMel + 2);
      for (std::size_t i = 0; i < hz.size(); ++i)
        hz[i] = MelToHz(mmin + (mmax - mmin) * float(i) / float(kMel + 1));
      std::vector<float> f(kMel * kBins, 0.0F);
      for (std::size_t m = 0; m < kMel; ++m) {
        const float l = hz[m], c = hz[m + 1], r = hz[m + 2];
        const float norm = 2.0F / std::max(r - l, 1.0e-12F);
        for (std::size_t b = 0; b < kBins; ++b) {
          const float fr = 24000.0F * 0.5F * float(b) / float(kBins - 1);
          const float lo = (fr - l) / std::max(c - l, 1.0e-12F), up = (r - fr) / std::max(r - c, 1.0e-12F);
          f[m * kBins + b] = std::max(0.0F, std::min(lo, up)) * norm;
        }
      }
      return f;
    }();
    return fb;
  }
  bool Features(const std::vector<float>& wave, std::vector<float>* out, std::size_t* frames) {
    constexpr std::size_t kFft = 1024, kHop = 256, kBins = 513, kMel = 128, kPre = (kFft - kHop) / 2;
    if (wave.empty()) { *err_ = "empty reference audio"; return false; }
    std::vector<float> pad(wave.size() + 2 * kPre);
    for (std::size_t i = 0; i < pad.size(); ++i)
      pad[i] = wave[std::size_t(Reflect(std::ptrdiff_t(i) - std::ptrdiff_t(kPre), std::ptrdiff_t(wave.size())))];
    if (pad.size() < kFft) { *err_ = "reference audio too short for speaker encoding"; return false; }
    const std::size_t F = 1 + (pad.size() - kFft) / kHop;
    std::vector<float> mag(kBins * F, 0.0F), win(kFft);
    for (std::size_t i = 0; i < kFft; ++i)
      win[i] = 0.5F - 0.5F * std::cos(2.0F * std::numbers::pi_v<float> * float(i) / float(kFft));
    ParFor(F, [&](std::size_t b, std::size_t e) {
      std::vector<std::complex<float>> sp(kFft);
      for (std::size_t f = b; f < e; ++f) {
        for (std::size_t i = 0; i < kFft; ++i) sp[i] = std::complex<float>(pad[f * kHop + i] * win[i], 0.0F);
        Fft(sp);
        for (std::size_t k = 0; k < kBins; ++k) mag[k * F + f] = std::sqrt(std::norm(sp[k]) + 1.0e-9F);
      }
    }, 4);
    const auto& fb = Filterbank();
    out->resize(F * kMel);
    ParFor(F, [&](std::size_t b, std::size_t e) {
      for (std::size_t f = b; f < e; ++f)
        for (std::size_t m = 0; m < kMel; ++m) {
          long double sum = 0.0;
          for (std::size_t k = 0; k < kBins; ++k) sum += (long double)fb[m * kBins + k] * mag[k * F + f];
          (*out)[f * kMel + m] = std::log(std::max(float(sum), 1.0e-5F));
        }
    }, 4);
    *frames = F;
    return true;
  }

  NpuQuantGemmEngine* eng_{nullptr};
  std::string* err_{nullptr};
  std::string own_err_;
  NpuShardReader rd_;
  bool cpu_{false};
  Cv block0_, mfa_, asp_tdnn_, asp_conv_, fc_;
  std::vector<Blk> blocks_;
};

}  // namespace mbufo::core::npu
