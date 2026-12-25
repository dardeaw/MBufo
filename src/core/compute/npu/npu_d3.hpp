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
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/dit_host_ops.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_conv1d.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_row_q8_head.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"
#include "src/core/compute/npu/npu_text_batch.hpp"

namespace mbufo::core::npu {

template <class F>
inline void D3ParFor(std::size_t n, F&& fn, std::size_t min_chunk = 1) {
  PoolFor(n, std::forward<F>(fn), min_chunk);
}

// target_clones relies on ELF ifunc; PE/Windows targets cannot call it.
#if defined(__GNUC__) && defined(__x86_64__) && !defined(_WIN32)
#define D3_CLONES __attribute__((target_clones("avx512f", "avx2,fma", "default")))
#else
#define D3_CLONES
#endif
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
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
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  static const bool avx512 = __builtin_cpu_supports("avx512f");
  if (avx512) return D3DotAvx512(a, b, n);
#endif
  float d = 0;
  for (std::size_t i = 0; i < n; ++i) d += a[i] * b[i];
  return d;
}
/// C[n x N] (+)= A[n x K] * B[K x N], row-major with leading dimensions (acc: add to C, else overwrite).
/// AVX-512 register-tiled path (4 rows x 64 columns) when N % 64 == 0.
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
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
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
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

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
/// Chunked gated delta rule for one head over n_total tokens: exactly the
/// per-token recurrence, restructured so the dk x dv state is touched three
/// times per chunk instead of twice per token. dv and C are multiples of 64. q,
/// k: [n x dk] already normalised; v: pointer to row 0 with row stride vstride;
/// out rows have stride ostride.
__attribute__((target("avx512f,fma"))) static void D3ChunkScan(
    const float* q, const float* k, const float* v, std::size_t vstride,
    const float* gdec, const float* beta, std::size_t n_total, std::size_t dk,
    std::size_t dv, float* out, std::size_t ostride, std::vector<float>& S,
    std::vector<float>& work) {
  constexpr std::size_t C = 64;
  S.assign(dk * dv, 0.0F);
  work.resize(C * dv * 3 + C * C * 2 + dk * C + C * 2);
  float* Vc = work.data();  // C x dv
  float* KS = Vc + C * dv;  // C x dv : K S0
  float* QS = KS + C * dv;  // C x dv : Q S0
  float* Lc = QS + C * dv;  // C x C  : e^(b_i-b_j) k_i.k_j  (strict lower)
  float* P =
      Lc + C * C;  // C x C  : e^(b_i-b_j) q_i.k_j  (lower incl. diagonal)
  float* KT = P + C * C;    // dk x C : K^T
  float* bs = KT + dk * C;  // C : cumulative log decay
  float* ebs = bs + C;      // C
  for (std::size_t c0 = 0; c0 < n_total; c0 += C) {
    const std::size_t n = std::min(C, n_total - c0);
    const float* Q = q + c0 * dk;
    const float* K = k + c0 * dk;
    float run = 0;
    for (std::size_t i = 0; i < C; ++i) {
      if (i < n)
        run += gdec[c0 + i];
      bs[i] = run;
      ebs[i] = std::exp(run);
      for (std::size_t m = 0; m < dk; ++m)
        KT[m * C + i] = i < n ? K[i * dk + m] : 0.0F;
    }
    for (std::size_t i = 0; i < n; ++i)
      std::memcpy(Vc + i * dv, v + (c0 + i) * vstride, dv * sizeof(float));
    D3Gemm(KS, dv, K, dk, S.data(), dv, n, dk, dv, false);
    D3Gemm(QS, dv, Q, dk, S.data(), dv, n, dk, dv, false);
    D3Gemm(Lc, C, K, dk, KT, C, n, dk, C, false);
    D3Gemm(P, C, Q, dk, KT, C, n, dk, C, false);
    for (std::size_t i = 0; i < n; ++i)
      for (std::size_t j = 0; j <= i; j += 16) {
        const __m512 dec = Exp512(
            _mm512_sub_ps(_mm512_set1_ps(bs[i]), _mm512_loadu_ps(bs + j)));
        _mm512_storeu_ps(Lc + i * C + j,
                         _mm512_mul_ps(dec, _mm512_loadu_ps(Lc + i * C + j)));
        _mm512_storeu_ps(P + i * C + j,
                         _mm512_mul_ps(dec, _mm512_loadu_ps(P + i * C + j)));
      }
    // forward substitution: Vc becomes d  (d_i = beta_i (v_i - e^b_i (K S0)_i - sum_{j<i} Lc_ij d_j))
    for (std::size_t i = 0; i < n; ++i) {
      const __m512 e = _mm512_set1_ps(ebs[i]),
                   bt = _mm512_set1_ps(beta[c0 + i]);
      for (std::size_t x = 0; x < dv; x += 32) {
        float* di = Vc + i * dv + x;
        __m512 a = _mm512_fnmadd_ps(e, _mm512_loadu_ps(KS + i * dv + x),
                                    _mm512_loadu_ps(di));
        __m512 b = _mm512_fnmadd_ps(e, _mm512_loadu_ps(KS + i * dv + x + 16),
                                    _mm512_loadu_ps(di + 16));
        for (std::size_t j = 0; j < i; ++j) {
          const __m512 l = _mm512_set1_ps(Lc[i * C + j]);
          a = _mm512_fnmadd_ps(l, _mm512_loadu_ps(Vc + j * dv + x), a);
          b = _mm512_fnmadd_ps(l, _mm512_loadu_ps(Vc + j * dv + x + 16), b);
        }
        _mm512_storeu_ps(di, _mm512_mul_ps(a, bt));
        _mm512_storeu_ps(di + 16, _mm512_mul_ps(b, bt));
      }
    }
    // o = e^b Q S0 + P d; the part of P above the diagonal is not ours to see
    for (std::size_t i = 0; i < n; ++i) {
      float* o = out + (c0 + i) * ostride;
      for (std::size_t x = 0; x < dv; ++x) o[x] = ebs[i] * QS[i * dv + x];
      for (std::size_t j = i + 1; j < n; ++j)
        P[i * C + j] = 0.0F;
    }
    D3Gemm(out + c0 * ostride, ostride, P, C, Vc, dv, n, n, dv, true);
    if (c0 + n >= n_total)
      break;
    // state: S = e^bC S0 + K'^T d, K' = decay-weighted K
    const float eC = ebs[n - 1];
    for (std::size_t j = 0; j < C; ++j)
      ebs[j] = std::exp(bs[n - 1] - bs[j]);
    for (std::size_t m = 0; m < dk; ++m)
      for (std::size_t j = 0; j < C; ++j)
        KT[m * C + j] *= ebs[j];
    for (float& x : S) x *= eC;
    D3Gemm(S.data(), dv, KT, C, Vc, dv, dk, n, dv, true);
  }
}
#endif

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

class NpuD3 final : public NpuTextBatchModel {
public:
  struct Prof { double sub_conv_ms{0}, sub_beta_ms{0}, sub_scan_ms{0}, sub_gn_ms{0}; double lin_ms{0}, scan_ms{0}, attn_ms{0}, other_ms{0}, total_ms{0}; } prof;

  /// dir: HF checkpoint dir (model-*.safetensors, readout.safetensors, config.json).
  bool Open(const std::string& dir, NpuQuantGemmEngine* eng, NpuQuantMode mode,
            std::string* err) {
    eng_ = eng;
    mode_ = mode;
    err_ = &own_err_;  // `err` may not outlive Open()
    cpu_ = std::getenv("MBUFO_NPU_CPU_BASELINE") != nullptr;
    if (!NpuShardReader::OpenDir(dir, &rd_, err)) return false;
    if (Load(dir))
      return true;
    if (err != nullptr)
      *err = own_err_;
    return false;
  }
  const std::string& error() const { return own_err_; }

  /// tokens -> hidden [L, H] after the final norm (non-causal full attention).
  bool Forward(const Ids& ids, std::vector<float>* hidden,
               std::vector<std::vector<float>>* taps = nullptr) {
    const std::lock_guard<std::mutex> lock(run_mu_);
    return Run({&ids, 1}, false, hidden, taps);
  }

  /// The hidden row [H] of each prompt's last token, which Readout takes. The
  /// GEMMs see the rows of all prompts stacked; conv, scan and attention stay
  /// per prompt. The full-attention layers look both ways, so prompts cannot
  /// share a start and `keep` has no effect.
  [[nodiscard]] bool ForwardBatch(std::span<const Ids> texts,
                                  std::vector<std::vector<float>>* rows,
                                  double* ms, std::string* error,
                                  std::size_t keep = 0) override {
    (void)keep;
    const std::lock_guard<std::mutex> lock(run_mu_);
    rows->clear();
    double sum_ms = 0;
    for (std::size_t first = 0, last = 0; first < texts.size(); first = last) {
      std::size_t used = 0;
      while (last < texts.size() &&
             (last == first || used + texts[last].size() <= kBatchRows))
        used += texts[last++].size();
      std::vector<float> h;
      if (!Run(texts.subspan(first, last - first), true, &h, nullptr)) {
        if (error != nullptr)
          *error = own_err_;
        return false;
      }
      for (std::size_t i = 0; i < last - first; ++i)
        rows->emplace_back(h.begin() + i * H_, h.begin() + (i + 1) * H_);
      sum_ms += prof.total_ms;
    }
    if (ms != nullptr)
      *ms = sum_ms;
    return true;
  }

  /// Probabilities over the 255 answer codes from the last-position hidden.
  void Readout(const float* last, std::vector<float>* logits, std::vector<float>* probs) const {
    logits->assign(kCodes, 0.0F);
    // Shared host head tier (group-wise int8, AVX2/512 dot); FP32 loop below is
    // the fallback. MBUFO_D3_FP32_READOUT=1 forces FP32 for A/B accuracy.
    if (readout_q8_.ready && std::getenv("MBUFO_D3_FP32_READOUT") == nullptr) {
      readout_q8_.Logits(last, logits->data());
      for (auto& v : *logits) v = float(v / temperature_);
    } else {
      for (std::size_t c = 0; c < kCodes; ++c) {
        double s = 0;
        for (std::size_t i = 0; i < H_; ++i) s += double(readout_[c * H_ + i]) * last[i];
        (*logits)[c] = float(s / temperature_);
      }
    }
    float mx = *std::max_element(logits->begin(), logits->end());
    probs->resize(kCodes);
    double sum = 0;
    for (std::size_t c = 0; c < kCodes; ++c) { (*probs)[c] = std::exp((*logits)[c] - mx); sum += (*probs)[c]; }
    for (auto& p : *probs) p = float(p / sum);
  }

  static constexpr std::size_t kCodes = 255;
  static constexpr std::size_t kBatchRows = 1024;
  std::size_t hidden_size() const { return H_; }

 private:
  using Clock = std::chrono::steady_clock;

  /// hidden: every row, or with `last_only` the last row of each prompt.
  bool Run(std::span<const Ids> seqs, bool last_only,
           std::vector<float>* hidden, std::vector<std::vector<float>>* taps) {
    prof = Prof{};
    const auto t_all = Clock::now();
    std::vector<std::uint32_t> ids;
    segs_.clear();
    tok_start_.clear();
    for (const auto& sq : seqs) {
      if (sq.empty()) {
        own_err_ = "empty prompt";
        return false;
      }
      segs_.push_back({ids.size(), ids.size() + sq.size(), 0});
      tok_start_.insert(tok_start_.end(), sq.size(), ids.size());
      ids.insert(ids.end(), sq.begin(), sq.end());
    }
    std::size_t L = ids.size();
    std::vector<float> x;
    if (!rd_.GatherRowsF32("language_model.embed_tokens.weight", ids, H_, &x,
                           err_))
      return false;
    // x += y, then the normed copy the next projection reads.
    const auto add_norm = [&](const float* y, const std::vector<float>& w,
                              float* out) {
      const auto t = Clock::now();
      D3ParFor(
          L,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t r = b; r < e; ++r) {
              float* xr = x.data() + r * H_;
              if (y != nullptr)
                for (std::size_t i = 0; i < H_; ++i)
                  xr[i] += y[r * H_ + i];
              RmsNormRow(xr, w.data(), H_, eps_, 1.0F, out + r * H_);
            }
          },
          8);
      prof.other_ms += Ms(t);
    };
    const float* y = nullptr;
    for (std::size_t li = 0; li < layers_.size(); ++li) {
      Layer& ly = layers_[li];
      add_norm(y, ly.in_n, Buf(nrm_, L * H_));
      // Only the last tokens are read, so the last layer finishes just those.
      const bool narrow = last_only && li + 1 == layers_.size();
      if (!(ly.linear ? LinearAttn(ly, L, narrow) : FullAttn(ly, L, narrow)))
        return false;
      if (narrow) {
        KeepLastRows(x.data(), H_);
        L = segs_.size();
      }
      add_norm(y_.data(), ly.post_n, nrm_.data());
      float* gu = Buf(gu_, L * 2 * I_);
      if (!Linear(ly.gate_up, nrm_.data(), L, gu))
        return false;
      const auto t = Clock::now();
      float* act = Buf(act_, L * I_);
      D3ParFor(
          L,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t r = b; r < e; ++r) {
              const float* g = gu + r * 2 * I_;
              dit::SwigluRow(g, g + I_, act + r * I_, I_);
            }
          },
          8);
      prof.other_ms += Ms(t);
      if (!Linear(ly.down, act, L, Buf(y_, L * H_)))
        return false;
      y = y_.data();
      if (taps != nullptr) {
        taps->emplace_back(x.begin(), x.begin() + L * H_);
        for (std::size_t i = 0; i < L * H_; ++i)
          taps->back()[i] += y[i];
      }
    }
    hidden->resize(L * H_);
    add_norm(y, norm_, hidden->data());
    prof.total_ms = Ms(t_all);
    return true;
  }

  /// Working buffers live as long as the model: at these sizes a fresh one
  /// costs more in page faults than the arithmetic on it.
  static float* Buf(std::vector<float>& v, std::size_t n) {
    if (v.size() < n)
      v.resize(n);
    return v.data();
  }
  /// Moves the last row of each prompt to the front.
  void KeepLastRows(float* m, std::size_t width) const {
    for (std::size_t i = 0; i < segs_.size(); ++i)
      std::copy_n(m + (segs_[i].end - 1) * width, width, m + i * width);
  }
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
  /// Norm weights are stored around zero: scale = 1 + w.
  bool RdNorm(const std::string& n, std::size_t c, std::vector<float>* o) {
    if (!Rd(n, c, o))
      return false;
    for (float& w : *o)
      w += 1.0F;
    return true;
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
    if (!RdNorm("language_model.norm.weight", H_, &norm_))
      return false;
    if (!LoadReadout(dir)) return false;
    layers_.resize(nl_);
    for (std::size_t i = 0; i < nl_; ++i) {
      Layer& L = layers_[i];
      L.linear = ((i + 1) % full_every_) != 0;
      if (!RdNorm(P(i, "input_layernorm.weight"), H_, &L.in_n) ||
          !RdNorm(P(i, "post_attention_layernorm.weight"), H_, &L.post_n))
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
                      {P(i, "self_attn.v_proj.weight"), nkv_ * hd_}},
                     H_, &L.qkv) ||
            !LoadCat({{P(i, "self_attn.o_proj.weight"), H_}}, nh_ * hd_,
                     &L.o) ||
            !RdNorm(P(i, "self_attn.q_norm.weight"), hd_, &L.qn) ||
            !RdNorm(P(i, "self_attn.k_norm.weight"), hd_, &L.kn))
          return false;
      }
    }
    return true;
  }

  bool LoadReadout(const std::string& dir) {
    NpuShardReader ro;
    if (!NpuShardReader::OpenDir(dir, &ro, err_)) return false;
    if (!ro.ReadF32("weight", kCodes * H_, &readout_, err_)) return false;
    // Group-wise (128): decision probabilities are logit-sensitive.
    readout_q8_.Build(readout_.data(), kCodes, H_, 128);
    return true;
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
  bool Linear(const G& g, const float* x, std::size_t m, float* y) {
    const auto t0 = Clock::now();
    if (g.np == g.n && g.kp == g.k) {
      if (!RunG(g, x, m, y))
        return false;
    } else {
      std::vector<float> a(m * g.kp, 0.0F), c(m * g.np);
      for (std::size_t r = 0; r < m; ++r)
        std::memcpy(&a[r * g.kp], x + r * g.k, g.k * sizeof(float));
      if (!RunG(g, a.data(), m, c.data())) return false;
      for (std::size_t r = 0; r < m; ++r)
        std::memcpy(y + r * g.n, &c[r * g.np], g.n * sizeof(float));
    }
    prof.lin_ms += Ms(t0);
    return true;
  }

  // ---- host ops; both read nrm_ and leave their output in y_
  bool LinearAttn(Layer& ly, std::size_t L, bool narrow) {
    const std::size_t NZ = conv_dim_ + val_dim_;
    const float* nrm = nrm_.data();
    float* pz = Buf(proj_, L * NZ);
    if (!Linear(ly.qkvz, nrm, L, pz))
      return false;
    const auto t0 = Clock::now();
    // conv1d (depthwise, causal, kernel conv_k_) + SiLU over the qkv part
    float* qkv = Buf(qkv_, L * conv_dim_);
    if (ly.conv_wT.empty()) {
      ly.conv_wT = DwConvWeightsTapMajor(ly.conv_w.data(), conv_dim_, conv_k_);
    }
    DepthwiseConv1d(pz, L, conv_dim_, NZ, ly.conv_wT.data(), nullptr,
                    DwConv1dSpec{conv_k_, 1, true, true}, qkv, conv_dim_,
                    tok_start_.data());
    prof.sub_conv_ms += Ms(t0);
    const auto tb_ = Clock::now();
    // beta, g per (token, v-head)
    std::vector<float> beta(L * lvh_), gdec(L * lvh_);
    D3ParFor(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t)
        for (std::size_t h = 0; h < lvh_; ++h) {
          const float sa = D3Dot(&ly.wa[h * H_], nrm + t * H_, H_);
          const float sb = D3Dot(&ly.wb[h * H_], nrm + t * H_, H_);
          beta[t * lvh_ + h] = 1.0F / (1.0F + std::exp(-sb));
          const float xa = sa + ly.dt_bias[h];
          const float sp = xa > 20.0F ? xa : std::log1p(std::exp(xa));
          gdec[t * lvh_ + h] = -std::exp(ly.a_log[h]) * sp;
        }
    }, 4);
    prof.sub_beta_ms += Ms(tb_);
    const auto ts_ = Clock::now();
    // gated delta rule scan, per v-head independent (k heads repeat-interleaved)
    const std::size_t rep = lvh_ / lkh_;
    float* core = Buf(core_, L * val_dim_);
    D3ParFor(
        lvh_ * segs_.size(),
        [&](std::size_t hb, std::size_t he) {
          thread_local std::vector<float> S, work, qn, kn, gh, bh;
          for (std::size_t item = hb; item < he; ++item) {
            const std::size_t h = item % lvh_, kh = h / rep;
            const std::size_t t0s = segs_[item / lvh_].begin,
                              ns = segs_[item / lvh_].end - t0s;
            float* q = Buf(qn, ns * lkd_);
            float* k = Buf(kn, ns * lkd_);
            float* g = Buf(gh, ns);
            float* b = Buf(bh, ns);
            const float scale = 1.0F / std::sqrt(float(lkd_));
            for (std::size_t i = 0; i < ns; ++i) {
              const float* qs = qkv + (t0s + i) * conv_dim_ + kh * lkd_;
              const float* ks = qs + key_dim_;
              const float qi = scale / std::sqrt(D3Dot(qs, qs, lkd_) + 1e-6F);
              const float ki = 1.0F / std::sqrt(D3Dot(ks, ks, lkd_) + 1e-6F);
              for (std::size_t x = 0; x < lkd_; ++x)
                q[i * lkd_ + x] = qs[x] * qi;
              for (std::size_t x = 0; x < lkd_; ++x)
                k[i * lkd_ + x] = ks[x] * ki;
              g[i] = gdec[(t0s + i) * lvh_ + h];
              b[i] = beta[(t0s + i) * lvh_ + h];
            }
            const float* v = qkv + t0s * conv_dim_ + 2 * key_dim_ + h * lvd_;
            float* out = core + t0s * val_dim_ + h * lvd_;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
            static const bool avx512 = __builtin_cpu_supports("avx512f");
            if (avx512 && lvd_ % 64 == 0) {
              D3ChunkScan(q, k, v, conv_dim_, g, b, ns, lkd_, lvd_, out,
                          val_dim_, S, work);
              continue;
            }
#endif
            S.assign(lkd_ * lvd_, 0.0F);
            work.resize(2 * lvd_);
            for (std::size_t i = 0; i < ns; ++i)
              D3ScanStep(S.data(), q + i * lkd_, k + i * lkd_,
                         v + i * conv_dim_, std::exp(g[i]), b[i],
                         out + i * val_dim_, work.data(), work.data() + lvd_,
                         lkd_, lvd_);
          }
        },
        1);
    prof.sub_scan_ms += Ms(ts_);
    const auto tg_ = Clock::now();
    // gated RMSNorm (plain weight) * silu(z)
    GatedRmsNorm(core, val_dim_, pz + conv_dim_, NZ, L, lvh_, lvd_,
                 ly.gnorm.data(), eps_);
    prof.sub_gn_ms += Ms(tg_);
    prof.scan_ms += Ms(t0);
    if (narrow) {
      KeepLastRows(core, val_dim_);
      L = segs_.size();
    }
    return Linear(ly.out, core, L, Buf(y_, L * H_));
  }

  bool FullAttn(Layer& ly, std::size_t L, bool narrow) {
    const std::size_t QD = nh_ * hd_, NQ = QD * 2, NK = nkv_ * hd_,
                      NT = NQ + 2 * NK;
    float* pr = Buf(proj_, L * NT);
    if (!Linear(ly.qkv, nrm_.data(), L, pr))
      return false;
    const auto t0 = Clock::now();
    std::size_t maxlen = 0;
    for (const auto& sg : segs_)
      maxlen = std::max(maxlen, sg.end - sg.begin);
    EnsureRope(maxlen);
    float* q = Buf(q_, L * QD);
    float* k = Buf(k_, L * NK);
    float* v = Buf(v_, L * NK);
    const std::size_t half = rot_dim_ / 2;
    const auto norm_rope = [&](const float* src, const std::vector<float>& w,
                               float* dst, std::size_t pos) {
      RmsNormRow(src, w.data(), hd_, eps_, 1.0F, dst);
      const float *cs = &rope_cs_[pos * half], *sn = &rope_sn_[pos * half];
      for (std::size_t i = 0; i < half; ++i) {
        const float a = dst[i], b = dst[i + half];
        dst[i] = a * cs[i] - b * sn[i];
        dst[i + half] = b * cs[i] + a * sn[i];
      }
    };
    // q_proj interleaves [query | gate] per head
    D3ParFor(L, [&](std::size_t b, std::size_t e) {
      for (std::size_t t = b; t < e; ++t) {
        const float* row = pr + t * NT;
        const std::size_t pos = t - tok_start_[t];
        for (std::size_t h = 0; h < nh_; ++h)
          norm_rope(row + h * hd_ * 2, ly.qn, q + t * QD + h * hd_, pos);
        for (std::size_t h = 0; h < nkv_; ++h)
          norm_rope(row + NQ + h * hd_, ly.kn, k + t * NK + h * hd_, pos);
        std::memcpy(v + t * NK, row + NQ + NK, NK * sizeof(float));
      }
    }, 4);
    float* att = Buf(att_, L * QD);
    HostAttentionParams p{.n = L,
                          .heads = nh_,
                          .kv_heads = nkv_,
                          .head_dim = hd_,
                          .scale = 1.0F / std::sqrt(float(hd_))};
    p.segments = segs_;
    HostAttention(q, k, v, p, att);
    if (narrow) {
      KeepLastRows(att, QD);
      KeepLastRows(pr, NT);
      L = segs_.size();
    }
    D3ParFor(
        L,
        [&](std::size_t b, std::size_t e) {
          for (std::size_t t = b; t < e; ++t)
            for (std::size_t h = 0; h < nh_; ++h)
              GateRow(pr + t * NT + h * hd_ * 2 + hd_, att + t * QD + h * hd_,
                      hd_);
        },
        4);
    prof.attn_ms += Ms(t0);
    return Linear(ly.o, att, L, Buf(y_, L * H_));
  }

#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
  __attribute__((target("avx512f"))) static std::size_t GateRowAvx512(
      const float* gate, float* o, std::size_t n) {
    std::size_t i = 0;
    const __m512 one = _mm512_set1_ps(1.0F);
    for (; i + 16 <= n; i += 16) {
      const __m512 e =
          Exp512(_mm512_sub_ps(_mm512_setzero_ps(), _mm512_loadu_ps(gate + i)));
      _mm512_storeu_ps(
          o + i, _mm512_div_ps(_mm512_loadu_ps(o + i), _mm512_add_ps(one, e)));
    }
    return i;
  }
#endif
  /// o *= sigmoid(gate)
  static void GateRow(const float* gate, float* o, std::size_t n) {
    std::size_t i = 0;
#if (defined(__GNUC__) || defined(__clang__)) && defined(__x86_64__)
    static const bool avx512 = __builtin_cpu_supports("avx512f");
    if (avx512)
      i = GateRowAvx512(gate, o, n);
#endif
    for (; i < n; ++i)
      o[i] /= 1.0F + std::exp(-gate[i]);
  }

  void EnsureRope(std::size_t n) {
    const std::size_t half = rot_dim_ / 2;
    for (std::size_t t = rope_cs_.size() / half; t < n; ++t)
      for (std::size_t i = 0; i < half; ++i) {
        const double f =
            double(t) / std::pow(rope_theta_, double(2 * i) / double(rot_dim_));
        rope_cs_.push_back(float(std::cos(f)));
        rope_sn_.push_back(float(std::sin(f)));
      }
  }

  NpuQuantGemmEngine* eng_{nullptr};
  std::string* err_{nullptr};
  std::string own_err_;
  NpuQuantMode mode_{NpuQuantMode::kQ8Bfp16};
  bool cpu_{false};
  NpuShardReader rd_;
  std::size_t H_{0}, I_{0}, nl_{0}, nh_{0}, nkv_{0}, hd_{0}, full_every_{4}, lkh_{0}, lvh_{0},
      lkd_{0}, lvd_{0}, conv_k_{4}, key_dim_{0}, val_dim_{0}, conv_dim_{0}, rot_dim_{0};
  float eps_{1e-6F};
  double rope_theta_{1e7}, temperature_{1.0};
  std::vector<float> norm_, readout_;
  RowQ8Head readout_q8_;  // quantized copy of readout_ for the Readout GEMV
  std::mutex
      run_mu_;  ///< guards everything below, which one forward uses at a time
  std::vector<HostAttentionSegment> segs_;  ///< rows of each prompt
  std::vector<std::size_t> tok_start_;
  std::vector<float> rope_cs_, rope_sn_;
  std::vector<float> nrm_, y_, proj_, qkv_, core_, gu_, act_, q_, k_, v_, att_;
  std::vector<Layer> layers_;
};

}  // namespace mbufo::core::npu
