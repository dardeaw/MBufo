#pragma once
// Whisper decoder on the CPU (4 layers: far too few blocks for the NPU to pay,
// see docs): fp32 weights from the ggml file, KV caches, greedy decoding.

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_lm_head.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_whisper_encoder.hpp"

namespace mbufo::core::npu {

__attribute__((target("avx512f"))) inline void MatVecRange(const float* W, std::size_t n0,
                                                            std::size_t n1, std::size_t K,
                                                            const float* x, const float* bias,
                                                            float* y) {
  for (std::size_t n = n0; n < n1; ++n) {
    const float* w = W + n * K;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    std::size_t k = 0;
    for (; k + 32 <= K; k += 32) {
      a0 = _mm512_fmadd_ps(_mm512_loadu_ps(w + k), _mm512_loadu_ps(x + k), a0);
      a1 = _mm512_fmadd_ps(_mm512_loadu_ps(w + k + 16), _mm512_loadu_ps(x + k + 16), a1);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; k < K; ++k) s += w[k] * x[k];
    y[n] = s + (bias != nullptr ? bias[n] : 0.0F);
  }
}

inline void MatVec(const float* W, std::size_t N, std::size_t K, const float* x,
                   const float* bias, float* y) {
  PoolFor(N, [&](std::size_t n0, std::size_t n1) {
    MatVecRange(W, n0, n1, K, x, bias, y);
  }, 64);
}


using Q8Mat = HostQ8Mat;

/// bf16 weights (halves the traffic of the memory-bound decode), fp32 activations.
struct Bf16Mat {
  std::vector<std::uint16_t> w;
  std::size_t N{0}, K{0};
  void Set(const std::vector<float>& f, std::size_t n, std::size_t k) {
    N = n; K = k;
    w.resize(n * k);
    for (std::size_t i = 0; i < n * k; ++i) {
      std::uint32_t b;
      std::memcpy(&b, &f[i], 4);
      w[i] = static_cast<std::uint16_t>((b + 0x7FFFU + ((b >> 16) & 1U)) >> 16);
    }
  }
};

__attribute__((target("avx512f"))) inline void MatVecBf16Range(const Bf16Mat& M, std::size_t n0,
                                                                std::size_t n1, const float* x,
                                                                const float* bias, float* y) {
  const std::size_t K = M.K;
  for (std::size_t n = n0; n < n1; ++n) {
    const std::uint16_t* w = M.w.data() + n * K;
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    std::size_t k = 0;
    for (; k + 32 <= K; k += 32) {
      const __m512 w0 = _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k))), 16));
      const __m512 w1 = _mm512_castsi512_ps(_mm512_slli_epi32(
          _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + k + 16))), 16));
      a0 = _mm512_fmadd_ps(w0, _mm512_loadu_ps(x + k), a0);
      a1 = _mm512_fmadd_ps(w1, _mm512_loadu_ps(x + k + 16), a1);
    }
    float s = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
    for (; k < K; ++k) {
      std::uint32_t b = std::uint32_t(w[k]) << 16;
      float wf;
      std::memcpy(&wf, &b, 4);
      s += wf * x[k];
    }
    y[n] = s + (bias != nullptr ? bias[n] : 0.0F);
  }
}

inline void MatVecBf16(const Bf16Mat& M, const float* x, const float* bias, float* y) {
  PoolFor(M.N, [&](std::size_t n0, std::size_t n1) {
    MatVecBf16Range(M, n0, n1, x, bias, y);
  }, 64);
}

class WhisperDecoderCpu {
public:
  static constexpr std::size_t kD = 1280, kFf = 5120, kHeads = 20, kHd = 64,
                               kLayers = 4, kEnc = 1500, kVocab = 51866, kVocabPad = 51968;
  /// eng != nullptr: every Linear, the cross-attention K/V projection and the LM head run on the NPU (Q8 GEMM engine,
  /// M = 1 per token); the norms, attention and sampling stay on the host.
  bool Init(GgmlWhisperFile* f, std::string* err, NpuQuantGemmEngine* eng = nullptr) {
    f_ = f;
    eng_ = eng;
    if (!f->Read("decoder.token_embedding.weight", kVocab * kD, &emb_, err) ||
        !f->Read("decoder.positional_embedding", 448 * kD, &pos_, err) ||
        !f->Read("decoder.ln.weight", kD, &lnw_, err) ||
        !f->Read("decoder.ln.bias", kD, &lnb_, err))
      return false;
    L_.resize(kLayers);
    for (std::size_t l = 0; l < kLayers; ++l) {
      const std::string p = "decoder.blocks." + std::to_string(l) + ".";
      Layer& L = L_[l];
      auto rd = [&](const std::string& n, std::size_t c, std::vector<float>* o) {
        return f->Read(p + n, c, o, err);
      };
      if (!rd("attn.query.weight", kD * kD, &L.wq) || !rd("attn.query.bias", kD, &L.bq) ||
          !rd("attn.key.weight", kD * kD, &L.wk) ||
          !rd("attn.value.weight", kD * kD, &L.wv) || !rd("attn.value.bias", kD, &L.bv) ||
          !rd("attn.out.weight", kD * kD, &L.wo) || !rd("attn.out.bias", kD, &L.bo) ||
          !rd("attn_ln.weight", kD, &L.aw) || !rd("attn_ln.bias", kD, &L.ab) ||
          !rd("cross_attn.query.weight", kD * kD, &L.cq) ||
          !rd("cross_attn.query.bias", kD, &L.cbq) ||
          !rd("cross_attn.key.weight", kD * kD, &L.ck) ||
          !rd("cross_attn.value.weight", kD * kD, &L.cv) ||
          !rd("cross_attn.value.bias", kD, &L.cbv) ||
          !rd("cross_attn.out.weight", kD * kD, &L.co) ||
          !rd("cross_attn.out.bias", kD, &L.cbo) ||
          !rd("cross_attn_ln.weight", kD, &L.cw) || !rd("cross_attn_ln.bias", kD, &L.cb) ||
          !rd("mlp.0.weight", kFf * kD, &L.w1) || !rd("mlp.0.bias", kFf, &L.b1) ||
          !rd("mlp.2.weight", kD * kFf, &L.w2) || !rd("mlp.2.bias", kD, &L.b2) ||
          !rd("mlp_ln.weight", kD, &L.mw) || !rd("mlp_ln.bias", kD, &L.mb))
        return false;
    }
    use_bf16_head_ = std::getenv("MBUFO_WHISPER_BF16_HEAD") != nullptr;
    if (use_bf16_head_) {
      emb_b_.Set(emb_, kVocab, kD);
    } else {
      emb_q8_.Build(emb_.data(), kVocab, kD);
    }
    for (auto& L : L_) {
      L.bwq.Set(L.wq, kD, kD); L.bwk.Set(L.wk, kD, kD); L.bwv.Set(L.wv, kD, kD);
      L.bwo.Set(L.wo, kD, kD); L.bcq.Set(L.cq, kD, kD); L.bco.Set(L.co, kD, kD);
      L.bw1.Set(L.w1, kFf, kD); L.bw2.Set(L.w2, kD, kFf);
      L.qwq.Set(L.wq, kD, kD); L.qwk.Set(L.wk, kD, kD); L.qwv.Set(L.wv, kD, kD);
      L.qwo.Set(L.wo, kD, kD); L.qcq.Set(L.cq, kD, kD); L.qco.Set(L.co, kD, kD);
      L.qw1.Set(L.w1, kFf, kD); L.qw2.Set(L.w2, kD, kFf);
    }
    if (eng_ != nullptr && !PackNpu(err)) return false;
    return true;
  }
  [[nodiscard]] bool npu() const noexcept { return eng_ != nullptr; }
  /// True if an NPU GEMM failed during the last SetEncoder / Decode (the output is then invalid).
  [[nodiscard]] bool failed() const noexcept { return failed_; }
  [[nodiscard]] const std::string& error() const noexcept { return err_; }

  /// enc: [1500, 1280]. Precomputes the cross-attention K/V per layer.
  void SetEncoder(const std::vector<float>& enc) {
    failed_ = false;
    if (eng_ != nullptr) {
      std::vector<float> kv(kEnc * 2 * kD);
      for (auto& L : L_) {
        L.ckv_k.resize(kEnc * kD);
        L.ckv_v.resize(kEnc * kD);
        if (!eng_->Gemm(enc.data(), kEnc, L.ckv_q, kv.data(), L.bckv.data(), nullptr, &err_)) { failed_ = true; return; }
        PoolFor(kEnc, [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            std::memcpy(&L.ckv_k[r * kD], &kv[r * 2 * kD], kD * sizeof(float));
            std::memcpy(&L.ckv_v[r * kD], &kv[r * 2 * kD + kD], kD * sizeof(float));
          }
        }, 64);
        L.sk.clear();
        L.sv.clear();
      }
      return;
    }
    const SgemmFn gemm = HostSgemmFn();
    if (gemm == nullptr) {
      // No OpenBLAS shared library on this host (the Windows build normally
      // stages libopenblas.dll beside the exe): fail cleanly, never call
      // through a null pointer.
      failed_ = true;
      err_ = "OpenBLAS not available for the CPU whisper decoder";
      return;
    }
    for (auto& L : L_) {
      L.ckv_k.assign(kEnc * kD, 0.0F);
      L.ckv_v.assign(kEnc * kD, 0.0F);
      gemm(101, 111, 112, int(kEnc), int(kD), int(kD), 1.0F, enc.data(), int(kD),
           L.ck.data(), int(kD), 0.0F, L.ckv_k.data(), int(kD));
      gemm(101, 111, 112, int(kEnc), int(kD), int(kD), 1.0F, enc.data(), int(kD),
           L.cv.data(), int(kD), 0.0F, L.ckv_v.data(), int(kD));
      for (std::size_t r = 0; r < kEnc; ++r)
        for (std::size_t i = 0; i < kD; ++i) L.ckv_v[r * kD + i] += L.cbv[i];
      L.sk.clear();
      L.sv.clear();
    }
  }

  /// Greedy decode (no timestamps). prompt = sot, lang, task, notimestamps.
  std::vector<int> Decode(const std::vector<int>& prompt, std::size_t max_new, int eot) {
    // Self-attention cache starts empty: DetectLanguage() (and any earlier Decode) leaves
    // entries behind, and a stale leading <|startoftranscript|> key skews every later step.
    for (auto& L : L_) { L.sk.clear(); L.sv.clear(); }
    std::vector<int> out;
    std::vector<float> logits(kVocab);
    int tok = prompt[0];
    std::size_t pos = 0;
    for (std::size_t step = 0; step < prompt.size() + max_new; ++step) {
      const bool need_logits = (step + 1 >= prompt.size());
      if (need_logits && eng_ == nullptr && !use_bf16_head_ && emb_q8_.ready && !out.empty()) {
        int fast_tok = -1;
        StepCpu(tok, pos, nullptr, &fast_tok);
        if (failed_) return out;
        ++pos;
        tok = fast_tok;
      } else {
        Step(tok, pos, need_logits ? &logits : nullptr);
        if (failed_) return out;
        ++pos;
        if (!need_logits) {
          tok = prompt[step + 1];
          continue;
        }
        // text tokens + eot only; no blank / eot as the very first token
        for (std::size_t i = 50258; i < kVocab; ++i) logits[i] = -1e30F;
        if (out.empty()) { logits[eot] = -1e30F; logits[220] = -1e30F; }
        tok = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
      }
      if (tok == eot) break;
      out.push_back(tok);
    }
    return out;
  }

  /// Language token (50259..50358) the model prefers after <|startoftranscript|>; SetEncoder() first.
  int DetectLanguage() {
    std::vector<float> logits(kVocab);
    Step(50258, 0, &logits);
    int best = 50259;
    for (int i = 50259; i < 50359; ++i)
      if (logits[std::size_t(i)] > logits[std::size_t(best)]) best = i;
    return best;
  }

private:
  struct Layer {
    std::vector<float> wq, bq, wk, wv, bv, wo, bo, aw, ab, cq, cbq, ck, cv, cbv, co, cbo,
        cw, cb, w1, b1, w2, b2, mw, mb;
    std::vector<float> sk, sv, ckv_k, ckv_v;
    Bf16Mat bwq, bwk, bwv, bwo, bcq, bco, bw1, bw2;
    Q8Mat qwq, qwk, qwv, qwo, qcq, qco, qw1, qw2;
    QuantWeightMatrix qkv_q, o_q, cq_q, co_q, w1_q, w2_q, ckv_q;  // NPU path
    std::vector<float> bqkv, bckv;
  };
  static void LN(const float* x, const std::vector<float>& w, const std::vector<float>& b,
                 float* y) {
    double s = 0, ss = 0;
    for (std::size_t i = 0; i < kD; ++i) { s += x[i]; ss += double(x[i]) * x[i]; }
    const double mean = s / kD, var = ss / kD - mean * mean;
    const float inv = float(1.0 / std::sqrt(var + 1e-5));
    for (std::size_t i = 0; i < kD; ++i) y[i] = (x[i] - float(mean)) * inv * w[i] + b[i];
  }
  __attribute__((target("avx512f"))) static void AttendHeadAvx(const float* q, const float* K, const float* V,
                                                              std::size_t n, float* ctx, float* sc) {
    // head_dim 64: q in 4 registers, 4 keys per step; K / V rows have stride kD.
    __m512 qv[4];
    const __m512 s = _mm512_set1_ps(0.125F);
    for (int j = 0; j < 4; ++j) qv[j] = _mm512_mul_ps(_mm512_loadu_ps(q + 16 * j), s);
    for (std::size_t t = 0; t < n; t += 4) {
      const float* kp[4];
      for (std::size_t j = 0; j < 4; ++j) kp[j] = K + std::min(t + j, n - 1) * kD;
      float r[4];
      for (std::size_t j = 0; j < 4; ++j) {
        __m512 a = _mm512_mul_ps(qv[0], _mm512_loadu_ps(kp[j]));
        for (int c = 1; c < 4; ++c) a = _mm512_fmadd_ps(qv[c], _mm512_loadu_ps(kp[j] + 16 * c), a);
        r[j] = _mm512_reduce_add_ps(a);
      }
      for (std::size_t j = 0; j < 4 && t + j < n; ++j) sc[t + j] = r[j];
    }
    const float inv = 1.0F / SoftmaxExpRow(sc, n);
    __m512 acc[4];
    for (int j = 0; j < 4; ++j) acc[j] = _mm512_setzero_ps();
    for (std::size_t t = 0; t < n; ++t) {
      const __m512 p = _mm512_set1_ps(sc[t]);
      const float* v = V + t * kD;
      for (int j = 0; j < 4; ++j) acc[j] = _mm512_fmadd_ps(p, _mm512_loadu_ps(v + 16 * j), acc[j]);
    }
    const __m512 vi = _mm512_set1_ps(inv);
    for (int j = 0; j < 4; ++j) _mm512_storeu_ps(ctx + 16 * j, _mm512_mul_ps(acc[j], vi));
  }
  static void Attend(const float* q, const float* K, const float* V, std::size_t n,
                     float* ctx) {
    static const bool scalar = std::getenv("MBUFO_WHISPER_ATTN_SCALAR") != nullptr;
    if (!scalar && kHd == 64 && __builtin_cpu_supports("avx512f")) {
      if (n >= 256) {
        PoolFor(kHeads, [&](std::size_t h0, std::size_t h1) {
          std::vector<float> sc(n);
          for (std::size_t h = h0; h < h1; ++h) {
            AttendHeadAvx(q + h * kHd, K + h * kHd, V + h * kHd, n,
                          ctx + h * kHd, sc.data());
          }
        }, 1);
      } else {
        std::vector<float> sc(n);
        for (std::size_t h = 0; h < kHeads; ++h)
          AttendHeadAvx(q + h * kHd, K + h * kHd, V + h * kHd, n, ctx + h * kHd, sc.data());
      }
      return;
    }
    PoolFor(kHeads, [&](std::size_t h0, std::size_t h1) {
      std::vector<float> sc(n);
      for (std::size_t h = h0; h < h1; ++h) {
        float mx = -1e30F;
        for (std::size_t t = 0; t < n; ++t) {
          const float* k = K + t * kD + h * kHd;
          float d = 0;
          for (std::size_t i = 0; i < kHd; ++i) d += q[h * kHd + i] * k[i];
          sc[t] = d * 0.125F;
          mx = std::max(mx, sc[t]);
        }
        float sum = 0;
        for (std::size_t t = 0; t < n; ++t) { sc[t] = std::exp(sc[t] - mx); sum += sc[t]; }
        for (std::size_t i = 0; i < kHd; ++i) ctx[h * kHd + i] = 0;
        for (std::size_t t = 0; t < n; ++t) {
          const float p = sc[t] / sum;
          const float* v = V + t * kD + h * kHd;
          for (std::size_t i = 0; i < kHd; ++i) ctx[h * kHd + i] += p * v[i];
        }
      }
    }, 1);
  }
  bool PackNpu(std::string* err) {
    auto pack = [&](std::vector<float>& w, std::size_t N, std::size_t K, QuantWeightMatrix* out) {
      graph::RoundBfp16Ebs8NK(w.data(), N, K);
      return eng_->PackMatrixNK(w.data(), N, K, NpuQuantMode::kQ8Bfp16, true, out, err, true);
    };
    auto cat = [](const std::vector<float>& a, const std::vector<float>& b, const std::vector<float>* c = nullptr) {
      std::vector<float> r;
      r.reserve(a.size() + b.size() + (c != nullptr ? c->size() : 0));
      r.insert(r.end(), a.begin(), a.end());
      r.insert(r.end(), b.begin(), b.end());
      if (c != nullptr) r.insert(r.end(), c->begin(), c->end());
      return r;
    };
    const std::vector<float> zero(kD, 0.0F);
    for (auto& L : L_) {
      auto qkv = cat(L.wq, L.wk, &L.wv);
      if (!pack(qkv, 3 * kD, kD, &L.qkv_q)) return false;
      L.bqkv = cat(L.bq, zero, &L.bv);
      auto ckv = cat(L.ck, L.cv);
      if (!pack(ckv, 2 * kD, kD, &L.ckv_q)) return false;
      L.bckv = cat(zero, L.cbv);
      if (!pack(L.wo, kD, kD, &L.o_q) || !pack(L.cq, kD, kD, &L.cq_q) || !pack(L.co, kD, kD, &L.co_q) ||
          !pack(L.w1, kFf, kD, &L.w1_q) || !pack(L.w2, kD, kFf, &L.w2_q))
        return false;
    }
    // the packer needs N % 256 == 0: pad the vocabulary with zero rows (their logits are dropped)
    std::vector<float> e(kVocabPad * kD, 0.0F);
    std::copy(emb_.begin(), emb_.end(), e.begin());
    return pack(e, kVocabPad, kD, &emb_q_);
  }
  bool Lin(const QuantWeightMatrix& q, const float* x, const float* bias, float* y) {
    if (failed_) return false;
    const auto t0 = std::chrono::steady_clock::now();
    if (!eng_->Gemm(x, 1, q, y, bias, nullptr, &err_)) failed_ = true;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    (&q == &emb_q_ ? prof_head_ms : prof_lin_ms) += ms;
    return !failed_;
  }
  void StepNpu(int tok, std::size_t pos, std::vector<float>* logits) {
    std::vector<float> x(kD), h(kD), qkv(3 * kD), ctx(kD), o(kD), f(kFf), q(kD);
    struct StepTimer { double* a; std::chrono::steady_clock::time_point t0; std::size_t* n;
      ~StepTimer() { *a += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); ++*n; } }
      step_timer{&prof_step_ms, std::chrono::steady_clock::now(), &prof_steps};
    auto timed_attend = [&](double* acc, const float* qq, const float* K, const float* V, std::size_t n, float* c) {
      const auto ta = std::chrono::steady_clock::now();
      Attend(qq, K, V, n, c);
      *acc += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta).count();
    };
    for (std::size_t i = 0; i < kD; ++i) x[i] = emb_[std::size_t(tok) * kD + i] + pos_[pos * kD + i];
    for (auto& L : L_) {
      LN(x.data(), L.aw, L.ab, h.data());
      if (!Lin(L.qkv_q, h.data(), L.bqkv.data(), qkv.data())) return;
      L.sk.insert(L.sk.end(), qkv.begin() + kD, qkv.begin() + 2 * kD);
      L.sv.insert(L.sv.end(), qkv.begin() + 2 * kD, qkv.end());
      timed_attend(&prof_att_self_ms, qkv.data(), L.sk.data(), L.sv.data(), pos + 1, ctx.data());
      if (!Lin(L.o_q, ctx.data(), L.bo.data(), o.data())) return;
      for (std::size_t i = 0; i < kD; ++i) x[i] += o[i];
      LN(x.data(), L.cw, L.cb, h.data());
      if (!Lin(L.cq_q, h.data(), L.cbq.data(), q.data())) return;
      timed_attend(&prof_att_cross_ms, q.data(), L.ckv_k.data(), L.ckv_v.data(), kEnc, ctx.data());
      if (!Lin(L.co_q, ctx.data(), L.cbo.data(), o.data())) return;
      for (std::size_t i = 0; i < kD; ++i) x[i] += o[i];
      LN(x.data(), L.mw, L.mb, h.data());
      if (!Lin(L.w1_q, h.data(), L.b1.data(), f.data())) return;
      GeluErf(f.data(), f.data(), kFf);
      if (!Lin(L.w2_q, f.data(), L.b2.data(), o.data())) return;
      for (std::size_t i = 0; i < kD; ++i) x[i] += o[i];
    }
    if (logits == nullptr) return;
    LN(x.data(), lnw_, lnb_, h.data());
    std::vector<float> lg(kVocabPad);
    if (Lin(emb_q_, h.data(), nullptr, lg.data())) std::copy(lg.begin(), lg.begin() + kVocab, logits->begin());
  }
  void Step(int tok, std::size_t pos, std::vector<float>* logits) {
    if (eng_ != nullptr) { StepNpu(tok, pos, logits); return; }
    StepCpu(tok, pos, logits, nullptr);
  }
  void StepCpu(int tok, std::size_t pos, std::vector<float>* logits, int* fast_top1) {
    std::vector<float> x(kD), h(kD), q(kD), k(kD), v(kD), ctx(kD), o(kD), f(kFf);
    for (std::size_t i = 0; i < kD; ++i) x[i] = emb_[std::size_t(tok) * kD + i] + pos_[pos * kD + i];
    for (auto& L : L_) {
      LN(x.data(), L.aw, L.ab, h.data());
      if (!use_bf16_dec_ && L.qwq.ready) {
        MatVecQ8(L.qwq, h.data(), L.bq.data(), q.data());
        MatVecQ8(L.qwk, h.data(), nullptr, k.data());
        MatVecQ8(L.qwv, h.data(), L.bv.data(), v.data());
      } else {
        MatVecBf16(L.bwq, h.data(), L.bq.data(), q.data());
        MatVecBf16(L.bwk, h.data(), nullptr, k.data());
        MatVecBf16(L.bwv, h.data(), L.bv.data(), v.data());
      }
      L.sk.insert(L.sk.end(), k.begin(), k.end());
      L.sv.insert(L.sv.end(), v.begin(), v.end());
      Attend(q.data(), L.sk.data(), L.sv.data(), pos + 1, ctx.data());
      if (!use_bf16_dec_ && L.qwo.ready) MatVecQ8(L.qwo, ctx.data(), L.bo.data(), o.data());
      else MatVecBf16(L.bwo, ctx.data(), L.bo.data(), o.data());
      for (std::size_t i = 0; i < kD; ++i) x[i] += o[i];
      LN(x.data(), L.cw, L.cb, h.data());
      if (!use_bf16_dec_ && L.qcq.ready) MatVecQ8(L.qcq, h.data(), L.cbq.data(), q.data());
      else MatVecBf16(L.bcq, h.data(), L.cbq.data(), q.data());
      Attend(q.data(), L.ckv_k.data(), L.ckv_v.data(), kEnc, ctx.data());
      if (!use_bf16_dec_ && L.qco.ready) MatVecQ8(L.qco, ctx.data(), L.cbo.data(), o.data());
      else MatVecBf16(L.bco, ctx.data(), L.cbo.data(), o.data());
      for (std::size_t i = 0; i < kD; ++i) x[i] += o[i];
      LN(x.data(), L.mw, L.mb, h.data());
      if (!use_bf16_dec_ && L.qw1.ready) MatVecQ8(L.qw1, h.data(), L.b1.data(), f.data());
      else MatVecBf16(L.bw1, h.data(), L.b1.data(), f.data());
      GeluErf(f.data(), f.data(), kFf);
      if (!use_bf16_dec_ && L.qw2.ready) MatVecQ8(L.qw2, f.data(), L.b2.data(), o.data());
      else MatVecBf16(L.bw2, f.data(), L.b2.data(), o.data());
      for (std::size_t i = 0; i < kD; ++i) x[i] += o[i];
    }
    if (logits == nullptr && fast_top1 == nullptr) return;
    LN(x.data(), lnw_, lnb_, h.data());
    if (fast_top1 != nullptr) {
      *fast_top1 = static_cast<int>(emb_q8_.Argmax(h.data(), 50258));
      return;
    }
    if (!use_bf16_head_ && emb_q8_.ready) {
      emb_q8_.Logits(h.data(), logits->data());
    } else {
      MatVecBf16(emb_b_, h.data(), nullptr, logits->data());
    }
  }

  GgmlWhisperFile* f_{nullptr};
  NpuQuantGemmEngine* eng_{nullptr};
  QuantWeightMatrix emb_q_;
  bool failed_{false};
  std::string err_;
 public:
  double prof_lin_ms{0}, prof_head_ms{0}, prof_att_self_ms{0}, prof_att_cross_ms{0}, prof_step_ms{0};
  std::size_t prof_steps{0};
 private:
  std::vector<float> emb_, pos_, lnw_, lnb_;
  Bf16Mat emb_b_;
  HostLmHead emb_q8_;
  bool use_bf16_head_{false};
  bool use_bf16_dec_{std::getenv("MBUFO_WHISPER_DEC_BF16") != nullptr};
  std::vector<Layer> L_;
};

}  // namespace mbufo::core::npu