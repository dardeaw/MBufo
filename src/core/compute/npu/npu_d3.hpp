#pragma once
// D3 (code-readout decision model on a Qwen3.5 backbone) on the NPU GEMM engine.
//   - 24 layers: Gated DeltaNet (linear attention, causal scan) x3 then one full
//     attention layer (NON-causal for D3, gated q, partial RoPE) x1, SwiGLU MLP.
//   - Linears (fused QKV+Z, Q+K+V, gate+up, out/o/down) run on the NPU engine in Q8
//     (kQ8Bfp16) or Q4 (kQ4Q4nx); conv1d, delta-rule scan, norms, RoPE, attention
//     and the 255-way readout stay on the host (they are small).
//   - Output: softmax(readout @ last_hidden / T) over the 255 answer codes.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

template <class F>
inline void D3ParFor(std::size_t n, F&& fn, std::size_t min_chunk = 1) {
  PoolFor(n, std::forward<F>(fn), min_chunk);
}

#if defined(__GNUC__) && defined(__x86_64__)
#define D3_CLONES __attribute__((target_clones("avx512f", "avx2,fma", "default")))
#else
#define D3_CLONES
#endif
#if defined(__GNUC__) && defined(__x86_64__)
#include <immintrin.h>
__attribute__((target("avx512f"))) static float D3DotAvx512(const float* a, const float* b, std::size_t n) {
  __m512 s0 = _mm512_setzero_ps(), s1 = _mm512_setzero_ps(), s2 = _mm512_setzero_ps(), s3 = _mm512_setzero_ps();
  std::size_t i = 0;
  for (; i + 64 <= n; i += 64) {
    s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 32), _mm512_loadu_ps(b + i + 32), s2);
    s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 48), _mm512_loadu_ps(b + i + 48), s3);
  }
  for (; i + 16 <= n; i += 16) s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
  float r = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}
#endif
static inline float D3Dot(const float* a, const float* b, std::size_t n) {
#if defined(__GNUC__) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) return D3DotAvx512(a, b, n);
#endif
  float d = 0;
  for (std::size_t i = 0; i < n; ++i) d += a[i] * b[i];
  return d;
}
/// One token row of the causal depthwise conv + SiLU: out[c] = silu(sum_j wT[j*C + c] * rows[j][c]); rows[j] == nullptr is a
/// masked (before the sequence start) tap.
#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target("avx512f"))) static void D3ConvRowAvx(float* out, const float* const* rows, const float* wT,
                                                            std::size_t C, std::size_t K) {
  for (std::size_t c = 0; c + 16 <= C; c += 16) {
    __m512 acc = _mm512_setzero_ps();
    for (std::size_t j = 0; j < K; ++j)
      if (rows[j] != nullptr) acc = _mm512_fmadd_ps(_mm512_loadu_ps(wT + j * C + c), _mm512_loadu_ps(rows[j] + c), acc);
    const __m512 e = Exp512(_mm512_sub_ps(_mm512_setzero_ps(), acc));
    _mm512_storeu_ps(out + c, _mm512_div_ps(acc, _mm512_add_ps(_mm512_set1_ps(1.0F), e)));
  }
}
#endif
static void D3ConvRow(float* out, const float* const* rows, const float* wT, std::size_t C, std::size_t K) {
  std::size_t c0 = 0;
#if defined(__GNUC__) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) { D3ConvRowAvx(out, rows, wT, C, K); c0 = C / 16 * 16; }
#endif
  for (std::size_t c = c0; c < C; ++c) {
    float sm = 0;
    for (std::size_t j = 0; j < K; ++j)
      if (rows[j] != nullptr) sm += wT[j * C + c] * rows[j][c];
    out[c] = sm / (1.0F + std::exp(-sm));
  }
}

/// C[n x N] (+)= A[n x K] * B[K x N], row-major with leading dimensions (acc: add to C, else overwrite).
/// AVX-512 register-tiled path (4 rows x 64 columns) when N % 64 == 0.
#if defined(__GNUC__) && defined(__x86_64__)
__attribute__((target("avx512f"))) static void D3GemmAvx512(float* C, std::size_t ldc, const float* A, std::size_t lda,
                                                            const float* B, std::size_t ldb, std::size_t n, std::size_t K,
                                                            std::size_t N, bool acc) {
  for (std::size_t i0 = 0; i0 < n; i0 += 4) {
    const std::size_t nr = std::min<std::size_t>(4, n - i0);
    for (std::size_t j0 = 0; j0 < N; j0 += 64) {
      __m512 a0[4], a1[4], a2[4], a3[4];
      for (std::size_t r = 0; r < 4; ++r) {
        if (acc && r < nr) {
          const float* c = C + (i0 + r) * ldc + j0;
          a0[r] = _mm512_loadu_ps(c); a1[r] = _mm512_loadu_ps(c + 16);
          a2[r] = _mm512_loadu_ps(c + 32); a3[r] = _mm512_loadu_ps(c + 48);
        } else {
          a0[r] = a1[r] = a2[r] = a3[r] = _mm512_setzero_ps();
        }
      }
      for (std::size_t m = 0; m < K; ++m) {
        const float* b = B + m * ldb + j0;
        const __m512 b0 = _mm512_loadu_ps(b), b1 = _mm512_loadu_ps(b + 16), b2 = _mm512_loadu_ps(b + 32),
                     b3 = _mm512_loadu_ps(b + 48);
        for (std::size_t r = 0; r < nr; ++r) {
          const __m512 av = _mm512_set1_ps(A[(i0 + r) * lda + m]);
          a0[r] = _mm512_fmadd_ps(av, b0, a0[r]); a1[r] = _mm512_fmadd_ps(av, b1, a1[r]);
          a2[r] = _mm512_fmadd_ps(av, b2, a2[r]); a3[r] = _mm512_fmadd_ps(av, b3, a3[r]);
        }
      }
      for (std::size_t r = 0; r < nr; ++r) {
        float* c = C + (i0 + r) * ldc + j0;
        _mm512_storeu_ps(c, a0[r]); _mm512_storeu_ps(c + 16, a1[r]);
        _mm512_storeu_ps(c + 32, a2[r]); _mm512_storeu_ps(c + 48, a3[r]);
      }
    }
  }
}
#endif
static void D3Gemm(float* C, std::size_t ldc, const float* A, std::size_t lda, const float* B, std::size_t ldb,
                   std::size_t n, std::size_t K, std::size_t N, bool acc) {
#if defined(__GNUC__) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512 && N % 64 == 0) { D3GemmAvx512(C, ldc, A, lda, B, ldb, n, K, N, acc); return; }
#endif
  for (std::size_t i = 0; i < n; ++i) {
    float* c = C + i * ldc;
    if (!acc) for (std::size_t j = 0; j < N; ++j) c[j] = 0.0F;
    for (std::size_t m = 0; m < K; ++m) {
      const float a = A[i * lda + m];
      const float* b = B + m * ldb;
      for (std::size_t j = 0; j < N; ++j) c[j] += a * b[j];
    }
  }
}

/// Chunked gated delta rule for one head over tokens [t0, t1): exactly the per-token recurrence, restructured so the
/// 128x128 state is touched three times per chunk instead of twice per token (see docs, Stage 22).
/// q, k: [n x dk] already normalised; v: pointer to row 0 with row stride vstride; out rows have stride ostride.
static void D3ChunkScan(const float* q, const float* k, const float* v, std::size_t vstride, const float* gdec,
                        const float* beta, std::size_t n_total, std::size_t dk, std::size_t dv, float* out,
                        std::size_t ostride, std::vector<float>& S, std::vector<float>& work, std::size_t C = 64) {
  std::fill(S.begin(), S.end(), 0.0F);
  work.resize(C * (dv * 3 + dk) + C * C * 2 + dk * C + C * 4);
  float* Vc = work.data();               // C x dv
  float* KS = Vc + C * dv;               // C x dv : K S0
  float* QS = KS + C * dv;               // C x dv : Q S0
  float* Kp = QS + C * dv;               // C x dk : decay-weighted K (for the state update)
  float* Lc = Kp + C * dk;               // C x C  : e^(b_i-b_j) k_i.k_j  (strict lower)
  float* P = Lc + C * C;                 // C x C  : e^(b_i-b_j) q_i.k_j  (lower incl. diagonal)
  float* KpT = P + C * C;                // dk x C
  float* bs = KpT + dk * C;              // C : cumulative log decay
  float* ebs = bs + C;                   // C
  for (std::size_t c0 = 0; c0 < n_total; c0 += C) {
    const std::size_t n = std::min(C, n_total - c0);
    const float* Q = q + c0 * dk;
    const float* K = k + c0 * dk;
    float run = 0;
    for (std::size_t i = 0; i < n; ++i) {
      run += gdec[c0 + i];
      bs[i] = run;
      ebs[i] = std::exp(run);
      std::memcpy(Vc + i * dv, v + (c0 + i) * vstride, dv * sizeof(float));
    }
    D3Gemm(KS, dv, K, dk, S.data(), dv, n, dk, dv, false);
    D3Gemm(QS, dv, Q, dk, S.data(), dv, n, dk, dv, false);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; ++j) {
        const float dec = std::exp(bs[i] - bs[j]);
        Lc[i * C + j] = j < i ? dec * D3Dot(K + i * dk, K + j * dk, dk) : 0.0F;
        P[i * C + j] = dec * D3Dot(Q + i * dk, K + j * dk, dk);
      }
    // forward substitution: Vc becomes d  (d_i = beta_i (v_i - e^b_i (K S0)_i - sum_{j<i} Lc_ij d_j))
    for (std::size_t i = 0; i < n; ++i) {
      float* di = Vc + i * dv;
      const float e = ebs[i];
      for (std::size_t x = 0; x < dv; ++x) di[x] -= e * KS[i * dv + x];
      for (std::size_t j = 0; j < i; ++j) {
        const float l = Lc[i * C + j];
        const float* dj = Vc + j * dv;
        for (std::size_t x = 0; x < dv; ++x) di[x] -= l * dj[x];
      }
      const float bt = beta[c0 + i];
      for (std::size_t x = 0; x < dv; ++x) di[x] *= bt;
    }
    // o = e^b Q S0 + P d
    for (std::size_t i = 0; i < n; ++i) {
      float* o = out + (c0 + i) * ostride;
      for (std::size_t x = 0; x < dv; ++x) o[x] = ebs[i] * QS[i * dv + x];
    }
    D3Gemm(out + c0 * ostride, ostride, P, C, Vc, dv, n, n, dv, true);
    // state: S = e^bC S0 + K'^T d
    const float eC = ebs[n - 1];
    for (std::size_t i = 0; i < n; ++i) {
      const float w = std::exp(bs[n - 1] - bs[i]);
      for (std::size_t m = 0; m < dk; ++m) KpT[m * C + i] = w * K[i * dk + m];
    }
    for (float& x : S) x *= eC;
    D3Gemm(S.data(), dv, KpT, C, Vc, dv, dk, n, dv, true);
  }
}

/// One gated-delta-rule token step for one head: S = dec*S; d = (v - S^T k)*beta; S += k d^T; o = S^T q.
D3_CLONES static void D3ScanStep(float* __restrict S, const float* __restrict q,
                                 const float* __restrict k, const float* __restrict v, float dec,
                                 float bt, float* __restrict o, float* __restrict kv,
                                 float* __restrict d, std::size_t dk, std::size_t dv) {
  for (std::size_t j = 0; j < dv; ++j) kv[j] = 0.0F;
  for (std::size_t i = 0; i < dk; ++i) {
    float* Si = S + i * dv;
    const float ki = k[i];
    for (std::size_t j = 0; j < dv; ++j) { Si[j] *= dec; kv[j] += Si[j] * ki; }
  }
  for (std::size_t j = 0; j < dv; ++j) { d[j] = (v[j] - kv[j]) * bt; o[j] = 0.0F; }
  for (std::size_t i = 0; i < dk; ++i) {
    float* Si = S + i * dv;
    const float ki = k[i], qi = q[i];
    for (std::size_t j = 0; j < dv; ++j) { Si[j] += ki * d[j]; o[j] += Si[j] * qi; }
  }
}

class NpuD3 {
 public:
  struct Prof { double sub_conv_ms{0}, sub_beta_ms{0}, sub_scan_ms{0}, sub_gn_ms{0}; double lin_ms{0}, scan_ms{0}, attn_ms{0}, other_ms{0}, total_ms{0}; } prof;

  /// dir: HF checkpoint dir (model-*.safetensors, readout.safetensors, config.json).
  bool Open(const std::string& dir, NpuQuantGemmEngine* eng, NpuQuantMode mode,
            std::string* err) {
    eng_ = eng; err_ = err; mode_ = mode;
    cpu_ = std::getenv("MBUFO_NPU_CPU_BASELINE") != nullptr;
    if (!NpuShardReader::OpenDir(dir, &rd_, err)) return false;
    return Load(dir);
  }

  /// tokens -> hidden [L, H] after the final norm (non-causal full attention).
  bool Forward(const std::vector<std::uint32_t>& ids, std::vector<float>* hidden,
               std::vector<std::vector<float>>* taps = nullptr) {
    return ForwardBatch({ids}, hidden, taps);
  }

  /// Several independent prompts in ONE pass: the GEMMs see all rows stacked (M = total
  /// tokens costs about the same as one prompt), conv/scan/attention stay per prompt.
  /// hidden = [sum(len), H] rows in prompt order.
  bool ForwardBatch(const std::vector<std::vector<std::uint32_t>>& seqs, std::vector<float>* hidden,
                    std::vector<std::vector<float>>* taps = nullptr) {
    prof = Prof{};
    const auto t_all = Clock::now();
    std::vector<std::uint32_t> ids;
    bounds_.assign(1, 0);
    tok_start_.clear(); tok_end_.clear();
    for (const auto& sq : seqs) {
      ids.insert(ids.end(), sq.begin(), sq.end());
      for (std::size_t i = 0; i < sq.size(); ++i) { tok_start_.push_back(bounds_.back()); tok_end_.push_back(bounds_.back() + sq.size()); }
      bounds_.push_back(bounds_.back() + sq.size());
    }
    const std::size_t L = ids.size();
    std::vector<float> x;
    if (!rd_.GatherRowsF32("language_model.embed_tokens.weight", ids, H_, &x, err_)) return false;
    std::vector<float> nrm(L * H_), y;
    for (std::size_t li = 0; li < layers_.size(); ++li) {
      Layer& ly = layers_[li];
      auto t = Clock::now();
      RmsNorm1p(x.data(), ly.in_n.data(), nrm.data(), L, H_);
      prof.other_ms += Ms(t);
      if (ly.linear) {
        if (!LinearAttn(ly, nrm, L, &y)) return false;
      } else {
        if (!FullAttn(ly, nrm, L, &y)) return false;
      }
      for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
      t = Clock::now();
      RmsNorm1p(x.data(), ly.post_n.data(), nrm.data(), L, H_);
      prof.other_ms += Ms(t);
      std::vector<float> gu;
      if (!Linear(ly.gate_up, nrm, L, &gu)) return false;
      t = Clock::now();
      std::vector<float> act(L * I_);
      D3ParFor(L, [&](std::size_t b, std::size_t e) {
        for (std::size_t r = b; r < e; ++r)
          for (std::size_t c = 0; c < I_; ++c) {
            const float g = gu[r * 2 * I_ + c], u = gu[r * 2 * I_ + I_ + c];
            act[r * I_ + c] = g / (1.0F + std::exp(-g)) * u;
          }
      }, 8);
      prof.other_ms += Ms(t);
      if (!Linear(ly.down, act, L, &y)) return false;
      for (std::size_t i = 0; i < x.size(); ++i) x[i] += y[i];
      if (taps != nullptr) taps->push_back(x);
    }
    hidden->resize(L * H_);
    RmsNorm1p(x.data(), norm_.data(), hidden->data(), L, H_);
    prof.total_ms = Ms(t_all);
    return true;
  }

  /// Probabilities over the 255 answer codes from the last-position hidden.
  void Readout(const float* last, std::vector<float>* logits, std::vector<float>* probs) const {
    logits->assign(kCodes, 0.0F);
    for (std::size_t c = 0; c < kCodes; ++c) {
      double s = 0;
      for (std::size_t i = 0; i < H_; ++i) s += double(readout_[c * H_ + i]) * last[i];
      (*logits)[c] = float(s / temperature_);
    }
    float mx = *std::max_element(logits->begin(), logits->end());
    probs->resize(kCodes);
    double sum = 0;
    for (std::size_t c = 0; c < kCodes; ++c) { (*probs)[c] = std::exp((*logits)[c] - mx); sum += (*probs)[c]; }
    for (auto& p : *probs) p = float(p / sum);
  }

  static constexpr std::size_t kCodes = 255;
  std::size_t hidden_size() const { return H_; }

 private:
  using Clock = std::chrono::steady_clock;
  static double Ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  }
  struct G {
    QuantWeightMatrix qm;
    std::size_t n{0}, k{0}, np{0}, kp{0};
    std::vector<float> w_cpu;
    std::vector<float> zero_bias;
  };
  struct Layer {
    bool linear{true};
    std::vector<float> in_n, post_n;
    G gate_up, down;
    // linear attention
    G qkvz, out;
    std::vector<float> wa, wb, a_log, dt_bias, conv_w, conv_wT, gnorm;  // wa/wb [16,H]; conv_w [6144,4]
    // full attention
    G qkv, o;
    std::vector<float> qn, kn;
  };

  bool Rd(const std::string& n, std::size_t c, std::vector<float>* o) {
    return rd_.ReadF32(n, c, o, err_);
  }
  static std::string P(std::size_t i, const char* s) {
    return "language_model.layers." + std::to_string(i) + "." + s;
  }
  bool PackG(const std::vector<float>& w, std::size_t N, std::size_t K, G* g) {
    g->n = N; g->k = K;
    if (cpu_) { g->np = N; g->kp = K; g->w_cpu = w; g->zero_bias.assign(N, 0.0F); return true; }
    g->np = (N + 255) / 256 * 256;
    g->kp = (K + 255) / 256 * 256;
    std::vector<float> wp(g->np * g->kp, 0.0F);
    for (std::size_t r = 0; r < N; ++r) std::memcpy(&wp[r * g->kp], &w[r * K], K * sizeof(float));
    if (mode_ == NpuQuantMode::kQ8Bfp16) graph::RoundBfp16Ebs8NK(wp.data(), g->np, g->kp);
    g->zero_bias.assign(g->np, 0.0F);
    return eng_->PackMatrixNK(wp.data(), g->np, g->kp, mode_, true, &g->qm, err_, true);
  }
  bool LoadCat(const std::vector<std::pair<std::string, std::size_t>>& parts, std::size_t K, G* g) {
    std::vector<float> all;
    std::size_t N = 0;
    for (auto& [name, n] : parts) {
      std::vector<float> w;
      if (!Rd(name, n * K, &w)) return false;
      all.insert(all.end(), w.begin(), w.end());
      N += n;
    }
    return PackG(all, N, K, g);
  }

  static std::size_t CfgInt(const std::string& txt, const std::string& key, std::size_t def) {
    const auto p = txt.find("\"" + key + "\"");
    if (p == std::string::npos) return def;
    const auto c = txt.find(':', p);
    return std::size_t(std::strtoull(txt.c_str() + c + 1, nullptr, 10));
  }
  static double CfgNum(const std::string& txt, const std::string& key, double def) {
    const auto p = txt.find("\"" + key + "\"");
    if (p == std::string::npos) return def;
    const auto c = txt.find(':', p);
    return std::strtod(txt.c_str() + c + 1, nullptr);
  }

  bool Load(const std::string& dir) {
    std::string cfg;
    {
      std::FILE* f = std::fopen((dir + "/config.json").c_str(), "rb");
      if (f == nullptr) { *err_ = "no config.json"; return false; }
      char buf[4096]; std::size_t n;
      while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) cfg.append(buf, n);
      std::fclose(f);
    }
    // text_config nested (Qwen3_5ForConditionalGeneration) or flat.
    const auto tp = cfg.find("\"text_config\"");
    const std::string t = tp == std::string::npos ? cfg : cfg.substr(tp);
    H_ = CfgInt(t, "hidden_size", 1024);
    I_ = CfgInt(t, "intermediate_size", 3584);
    nl_ = CfgInt(t, "num_hidden_layers", 24);
    nh_ = CfgInt(t, "num_attention_heads", 8);
    nkv_ = CfgInt(t, "num_key_value_heads", 2);
    hd_ = CfgInt(t, "head_dim", 256);
    full_every_ = CfgInt(t, "full_attention_interval", 4);
    lkh_ = CfgInt(t, "linear_num_key_heads", 16);
    lvh_ = CfgInt(t, "linear_num_value_heads", 16);
    lkd_ = CfgInt(t, "linear_key_head_dim", 128);
    lvd_ = CfgInt(t, "linear_value_head_dim", 128);
    conv_k_ = CfgInt(t, "linear_conv_kernel_dim", 4);
    eps_ = float(CfgNum(t, "rms_norm_eps", 1e-6));
    rope_theta_ = CfgNum(t, "rope_theta", 1e7);
    rot_dim_ = std::size_t(hd_ * CfgNum(t, "partial_rotary_factor", 0.25));
    key_dim_ = lkh_ * lkd_;
    val_dim_ = lvh_ * lvd_;
    conv_dim_ = 2 * key_dim_ + val_dim_;
    {  // temperature from decision_config.json
      std::FILE* f = std::fopen((dir + "/decision_config.json").c_str(), "rb");
      std::string d;
      if (f != nullptr) {
        char buf[4096]; std::size_t n;
        while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) d.append(buf, n);
        std::fclose(f);
      }
      temperature_ = CfgNum(d, "temperature", 1.0);
    }
    if (!Rd("language_model.norm.weight", H_, &norm_)) return false;
    if (!LoadReadout(dir)) return false;
    layers_.resize(nl_);
    for (std::size_t i = 0; i < nl_; ++i) {
      Layer& L = layers_[i];
      L.linear = ((i + 1) % full_every_) != 0;
      if (!Rd(P(i, "input_layernorm.weight"), H_, &L.in_n) ||
          !Rd(P(i, "post_attention_layernorm.weight"), H_, &L.post_n))
        return false;
      if (!LoadCat({{P(i, "mlp.gate_proj.weight"), I_}, {P(i, "mlp.up_proj.weight"), I_}}, H_, &L.gate_up) ||
          !LoadCat({{P(i, "mlp.down_proj.weight"), H_}}, I_, &L.down))
        return false;
      if (L.linear) {
        if (!LoadCat({{P(i, "linear_attn.in_proj_qkv.weight"), conv_dim_},
                      {P(i, "linear_attn.in_proj_z.weight"), val_dim_}}, H_, &L.qkvz) ||
            !LoadCat({{P(i, "linear_attn.out_proj.weight"), H_}}, val_dim_, &L.out) ||
            !Rd(P(i, "linear_attn.in_proj_a.weight"), lvh_ * H_, &L.wa) ||
            !Rd(P(i, "linear_attn.in_proj_b.weight"), lvh_ * H_, &L.wb) ||
            !Rd(P(i, "linear_attn.A_log"), lvh_, &L.a_log) ||
            !Rd(P(i, "linear_attn.dt_bias"), lvh_, &L.dt_bias) ||
            !Rd(P(i, "linear_attn.conv1d.weight"), conv_dim_ * conv_k_, &L.conv_w) ||
            !Rd(P(i, "linear_attn.norm.weight"), lvd_, &L.gnorm))
          return false;
      } else {
        if (!LoadCat({{P(i, "self_attn.q_proj.weight"), nh_ * hd_ * 2},
                      {P(i, "self_attn.k_proj.weight"), nkv_ * hd_},
                      {P(i, "self_attn.v_proj.weight"), nkv_ * hd_}}, H_, &L.qkv) ||
            !LoadCat({{P(i, "self_attn.o_proj.weight"), H_}}, nh_ * hd_, &L.o) ||
            !Rd(P(i, "self_attn.q_norm.weight"), hd_, &L.qn) ||
            !Rd(P(i, "self_attn.k_norm.weight"), hd_, &L.kn))
          return false;
      }
    }
    return true;
  }

  bool LoadReadout(const std::string& dir) {
    NpuShardReader ro;
    if (!NpuShardReader::OpenDir(dir, &ro, err_)) return false;
    return ro.ReadF32("weight", kCodes * H_, &readout_, err_);
  }

  // ---- GEMM wrappers
  bool RunG(const G& g, const float* A, std::size_t m, float* C) {
    if (cpu_) {
      const SgemmFn sg = HostSgemmFn();
      if (sg == nullptr) { *err_ = "no OpenBLAS"; return false; }
      sg(101, 111, 112, int(m), int(g.n), int(g.k), 1.0F, A, int(g.k), g.w_cpu.data(),
         int(g.k), 0.0F, C, int(g.n));
      return true;
    }
    return eng_->Gemm(A, m, g.qm, C, g.zero_bias.data(), nullptr, err_);
  }
  bool Linear(const G& g, const std::vector<float>& x, std::size_t m, std::vector<float>* y) {
    const auto t0 = Clock::now();
    y->resize(m * g.n);
    if (g.np == g.n && g.kp == g.k) {
      if (!RunG(g, x.data(), m, y->data())) return false;
    } else {
      std::vector<float> a(m * g.kp, 0.0F), c(m * g.np);
      for (std::size_t r = 0; r < m; ++r) std::memcpy(&a[r * g.kp], &x[r * g.k], g.k * sizeof(float));
      if (!RunG(g, a.data(), m, c.data())) return false;
      for (std::size_t r = 0; r < m; ++r) std::memcpy(&(*y)[r * g.n], &c[r * g.np], g.n * sizeof(float));
    }
    prof.lin_ms += Ms(t0);
    return true;
  }

  // ---- host ops
  void RmsNorm1p(const float* x, const float* w, float* out, std::size_t rows, std::size_t d) const {
    D3ParFor(rows, [&](std::size_t b, std::size_t e) {
      for (std::size_t r = b; r < e; ++r) {
        double ss = 0;
        for (std::size_t i = 0; i < d; ++i) ss += double(x[r * d + i]) * x[r * d + i];
        const float inv = 1.0F / std::sqrt(float(ss / d) + eps_);
        for (std::size_t i = 0; i < d; ++i) out[r * d + i] = x[r * d + i] * inv * (1.0F + w[i]);
      }
    }, 8);
  }

  bool LinearAttn(Layer& ly, const std::vector<float>& nrm, std::size_t L, std::vector<float>* out) {
    std::vector<float> pz;
    if (!Linear(ly.qkvz, nrm, L, &pz)) return false;
    const auto t0 = Clock::now();
    const std::size_t NZ = conv_dim_ + val_dim_;
    // conv1d (depthwise, causal, kernel conv_k_) + SiLU over the qkv part
    std::vector<float> qkv(L * conv_dim_);
    if (ly.conv_wT.empty()) {
      ly.conv_wT.resize(conv_k_ * conv_dim_);
      for (std::size_t c = 0; c < conv_dim_; ++c)
        for (std::size_t j = 0; j < conv_k_; ++j) ly.conv_wT[j * conv_dim_ + c] = ly.conv_w[c * conv_k_ + j];
    }
    D3ParFor(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t) {
        const float* rows[8];
        for (std::size_t j = 0; j < conv_k_; ++j) {
          const long src = long(t) - long(conv_k_ - 1) + long(j);
          rows[j] = src >= long(tok_start_[t]) ? &pz[std::size_t(src) * NZ] : nullptr;
        }
        D3ConvRow(&qkv[t * conv_dim_], rows, ly.conv_wT.data(), conv_dim_, conv_k_);
      }
    }, 4);
    prof.sub_conv_ms += Ms(t0);
    const auto tb_ = Clock::now();
    // beta, g per (token, v-head)
    std::vector<float> beta(L * lvh_), gdec(L * lvh_);
    D3ParFor(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t h = 0; h < lvh_; ++h) {
          double sa = 0, sb = 0;
          for (std::size_t i = 0; i < H_; ++i) {
            sa += double(ly.wa[h * H_ + i]) * nrm[t * H_ + i];
            sb += double(ly.wb[h * H_ + i]) * nrm[t * H_ + i];
          }
          beta[t * lvh_ + h] = 1.0F / (1.0F + std::exp(-float(sb)));
          const float xa = float(sa) + ly.dt_bias[h];
          const float sp = xa > 20.0F ? xa : std::log1p(std::exp(xa));
          gdec[t * lvh_ + h] = -std::exp(ly.a_log[h]) * sp;
        }
    }, 4);
    if (std::getenv("D3_DUMP_SCAN") != nullptr) {
      static int dcall = 0;
      if (dcall == 0 || dcall == 9 || dcall == 17) {
        const std::string fn = std::string(std::getenv("D3_DUMP_SCAN")) + "_" + std::to_string(dcall) + ".bin";
        if (std::FILE* f = std::fopen(fn.c_str(), "wb")) {
          const std::int64_t hdr[7] = {std::int64_t(L), std::int64_t(lvh_), std::int64_t(lkh_), std::int64_t(lkd_),
                                       std::int64_t(lvd_), std::int64_t(conv_dim_), std::int64_t(key_dim_)};
          std::fwrite(hdr, sizeof(hdr), 1, f);
          std::fwrite(qkv.data(), 4, L * conv_dim_, f);
          std::fwrite(beta.data(), 4, L * lvh_, f);
          std::fwrite(gdec.data(), 4, L * lvh_, f);
          std::fclose(f);
        }
      }
      ++dcall;
    }
    prof.sub_beta_ms += Ms(tb_);
    const auto ts_ = Clock::now();
    // gated delta rule scan, per v-head independent (k heads repeat-interleaved)
    const std::size_t rep = lvh_ / lkh_;
    std::vector<float> core(L * val_dim_);
    const std::size_t nseq = bounds_.size() - 1;
    D3ParFor(lvh_ * nseq, [&](std::size_t hb, std::size_t he) {
      std::vector<float> S(lkd_ * lvd_), q(lkd_), k(lkd_), kv(lvd_), d(lvd_);
      for (std::size_t item = hb; item < he; ++item) {
        const std::size_t h = item % lvh_, sq = item / lvh_;
        const std::size_t kh = h / rep;
        static const bool chunk_scan = std::getenv("D3_CHUNK_SCAN") != nullptr;
        if (chunk_scan && lvd_ % 64 == 0) {
          const std::size_t t0s = bounds_[sq], ns = bounds_[sq + 1] - bounds_[sq];
          std::vector<float> qn(ns * lkd_), kn(ns * lkd_), gh(ns), bh(ns);
          for (std::size_t i = 0; i < ns; ++i) {
            const std::size_t t = t0s + i;
            const float* qs = &qkv[t * conv_dim_ + kh * lkd_];
            const float* ks = &qkv[t * conv_dim_ + key_dim_ + kh * lkd_];
            double qq = 0, kk = 0;
            for (std::size_t x = 0; x < lkd_; ++x) { qq += double(qs[x]) * qs[x]; kk += double(ks[x]) * ks[x]; }
            const float qi = 1.0F / std::sqrt(float(qq) + 1e-6F) / std::sqrt(float(lkd_));
            const float ki = 1.0F / std::sqrt(float(kk) + 1e-6F);
            for (std::size_t x = 0; x < lkd_; ++x) { qn[i * lkd_ + x] = qs[x] * qi; kn[i * lkd_ + x] = ks[x] * ki; }
            gh[i] = gdec[t * lvh_ + h];
            bh[i] = beta[t * lvh_ + h];
          }
          std::vector<float> work;
          D3ChunkScan(qn.data(), kn.data(), &qkv[t0s * conv_dim_ + 2 * key_dim_ + h * lvd_], conv_dim_, gh.data(),
                      bh.data(), ns, lkd_, lvd_, &core[t0s * val_dim_ + h * lvd_], val_dim_, S, work);
          continue;
        }
        std::fill(S.begin(), S.end(), 0.0F);
        for (std::size_t t = bounds_[sq]; t < bounds_[sq + 1]; ++t) {
          const float* qs = &qkv[t * conv_dim_ + kh * lkd_];
          const float* ks = &qkv[t * conv_dim_ + key_dim_ + kh * lkd_];
          const float* vs = &qkv[t * conv_dim_ + 2 * key_dim_ + h * lvd_];
          double qq = 0, kk = 0;
          for (std::size_t i = 0; i < lkd_; ++i) { qq += double(qs[i]) * qs[i]; kk += double(ks[i]) * ks[i]; }
          const float qi = 1.0F / std::sqrt(float(qq) + 1e-6F) / std::sqrt(float(lkd_));
          const float ki = 1.0F / std::sqrt(float(kk) + 1e-6F);
          for (std::size_t i = 0; i < lkd_; ++i) { q[i] = qs[i] * qi; k[i] = ks[i] * ki; }
          const float dec = std::exp(gdec[t * lvh_ + h]), bt = beta[t * lvh_ + h];
          D3ScanStep(S.data(), q.data(), k.data(), vs, dec, bt, &core[t * val_dim_ + h * lvd_],
                     kv.data(), d.data(), lkd_, lvd_);
        }
      }
    }, 1);
    prof.sub_scan_ms += Ms(ts_);
    const auto tg_ = Clock::now();
    // gated RMSNorm (plain weight) * silu(z)
    D3ParFor(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t h = 0; h < lvh_; ++h) {
          float* o = &core[t * val_dim_ + h * lvd_];
          const float* z = &pz[t * NZ + conv_dim_ + h * lvd_];
          double ss = 0;
          for (std::size_t j = 0; j < lvd_; ++j) ss += double(o[j]) * o[j];
          const float inv = 1.0F / std::sqrt(float(ss / lvd_) + eps_);
          for (std::size_t j = 0; j < lvd_; ++j)
            o[j] = ly.gnorm[j] * (o[j] * inv) * (z[j] / (1.0F + std::exp(-z[j])));
        }
    }, 4);
    prof.sub_gn_ms += Ms(tg_);
    prof.scan_ms += Ms(t0);
    return Linear(ly.out, core, L, out);
  }

  bool FullAttn(Layer& ly, const std::vector<float>& nrm, std::size_t L, std::vector<float>* out) {
    std::vector<float> pr;
    if (!Linear(ly.qkv, nrm, L, &pr)) return false;
    const auto t0 = Clock::now();
    const std::size_t NQ = nh_ * hd_ * 2, NK = nkv_ * hd_, NT = NQ + 2 * NK;
    std::vector<float> q(L * nh_ * hd_), k(L * NK), v(L * NK), gate(L * nh_ * hd_);
    const std::size_t half = rot_dim_ / 2;
    std::vector<float> cs, sn;
    std::size_t maxlen = 0;
    for (std::size_t i = 0; i + 1 < bounds_.size(); ++i) maxlen = std::max(maxlen, bounds_[i + 1] - bounds_[i]);
    cs.assign(maxlen * half, 0.0F); sn.assign(maxlen * half, 0.0F);
    for (std::size_t t = 0; t < maxlen; ++t)
      for (std::size_t i = 0; i < half; ++i) {
        const double f = double(t) / std::pow(rope_theta_, double(2 * i) / double(rot_dim_));
        cs[t * half + i] = float(std::cos(f));
        sn[t * half + i] = float(std::sin(f));
      }
    auto head_norm_rope = [&](const float* src, const float* w, float* dst, std::size_t tabs) {
      const std::size_t t = tabs - tok_start_[tabs];
      double ss = 0;
      for (std::size_t i = 0; i < hd_; ++i) ss += double(src[i]) * src[i];
      const float inv = 1.0F / std::sqrt(float(ss / hd_) + eps_);
      for (std::size_t i = 0; i < hd_; ++i) dst[i] = src[i] * inv * (1.0F + w[i]);
      for (std::size_t i = 0; i < half; ++i) {
        const float a = dst[i], b = dst[i + half];
        dst[i] = a * cs[t * half + i] - b * sn[t * half + i];
        dst[i + half] = b * cs[t * half + i] + a * sn[t * half + i];
      }
    };
    D3ParFor(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t) {
        const float* row = &pr[t * NT];
        for (std::size_t h = 0; h < nh_; ++h) {
          head_norm_rope(row + h * hd_ * 2, ly.qn.data(), &q[(t * nh_ + h) * hd_], t);
          std::memcpy(&gate[(t * nh_ + h) * hd_], row + h * hd_ * 2 + hd_, hd_ * sizeof(float));
        }
        for (std::size_t h = 0; h < nkv_; ++h) {
          head_norm_rope(row + NQ + h * hd_, ly.kn.data(), &k[(t * nkv_ + h) * hd_], t);
          std::memcpy(&v[(t * nkv_ + h) * hd_], row + NQ + NK + h * hd_, hd_ * sizeof(float));
        }
      }
    }, 4);
    // NON-causal attention, every query reads every position
    std::vector<float> att(L * nh_ * hd_);
    const float scale = 1.0F / std::sqrt(float(hd_));
    const std::size_t grp = nh_ / nkv_;
    // one task per (token, kv head): the grp query heads sharing a kv head are processed together so every K and V row is
    // loaded once for all of them (4x less memory traffic than one head at a time)
    D3ParFor(L * nkv_, [&](std::size_t b, std::size_t e) {
      std::vector<float> sc(grp * L);
      for (std::size_t qi = b; qi < e; ++qi) {
        const std::size_t t = qi / nkv_, kh = qi % nkv_;
        const std::size_t s0 = tok_start_[t], s1 = tok_end_[t];
        float mx[16];
        for (std::size_t g = 0; g < grp; ++g) mx[g] = -1e30F;
        for (std::size_t s = s0; s < s1; ++s) {
          const float* kk = &k[(s * nkv_ + kh) * hd_];
          for (std::size_t g = 0; g < grp; ++g) {
            const float d = D3Dot(&q[(t * nh_ + kh * grp + g) * hd_], kk, hd_) * scale;
            sc[g * L + s] = d;
            mx[g] = std::max(mx[g], d);
          }
        }
        float sum[16];
        for (std::size_t g = 0; g < grp; ++g) {
          float sm = 0;
          float* row = &sc[g * L];
          for (std::size_t s = s0; s < s1; ++s) { row[s] = std::exp(row[s] - mx[g]); sm += row[s]; }
          sum[g] = 1.0F / sm;
          float* o = &att[(t * nh_ + kh * grp + g) * hd_];
          std::fill(o, o + hd_, 0.0F);
        }
        for (std::size_t s = s0; s < s1; ++s) {
          const float* vv = &v[(s * nkv_ + kh) * hd_];
          for (std::size_t g = 0; g < grp; ++g) {
            const float w = sc[g * L + s] * sum[g];
            float* o = &att[(t * nh_ + kh * grp + g) * hd_];
            for (std::size_t i = 0; i < hd_; ++i) o[i] += w * vv[i];
          }
        }
        for (std::size_t g = 0; g < grp; ++g) {
          float* o = &att[(t * nh_ + kh * grp + g) * hd_];
          const float* gt = &gate[(t * nh_ + kh * grp + g) * hd_];
          for (std::size_t i = 0; i < hd_; ++i) o[i] *= 1.0F / (1.0F + std::exp(-gt[i]));
        }
      }
    }, 1);
    prof.attn_ms += Ms(t0);
    return Linear(ly.o, att, L, out);
  }

  NpuQuantGemmEngine* eng_{nullptr};
  std::string* err_{nullptr};
  NpuQuantMode mode_{NpuQuantMode::kQ8Bfp16};
  bool cpu_{false};
  NpuShardReader rd_;
  std::size_t H_{0}, I_{0}, nl_{0}, nh_{0}, nkv_{0}, hd_{0}, full_every_{4}, lkh_{0}, lvh_{0},
      lkd_{0}, lvd_{0}, conv_k_{4}, key_dim_{0}, val_dim_{0}, conv_dim_{0}, rot_dim_{0};
  float eps_{1e-6F};
  double rope_theta_{1e7}, temperature_{1.0};
  std::vector<float> norm_, readout_;
  std::vector<std::size_t> bounds_, tok_start_, tok_end_;
  std::vector<Layer> layers_;
};

}  // namespace mbufo::core::npu
