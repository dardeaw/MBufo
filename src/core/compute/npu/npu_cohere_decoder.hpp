#pragma once
// Text decoder of Cohere Transcribe 2 on the CPU: 4 pre-RMSNorm layers of
// causal attention, cross attention and SwiGLU, head tied to the embedding.
// One token is a matrix-vector product per weight, which the NPU cannot batch,
// so it stays on the host in int8 (the encoder keeps the NPU busy meanwhile).
// The cross-attention keys and values arrive from the encoder graph.

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/dit_host_ops.hpp"
#include "src/core/compute/npu/npu_cohere_encoder.hpp"
#include "src/core/compute/npu/npu_host_lm_head.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

/// out = softmax(scale * q K^T) V for one query of one head.
__attribute__((target("avx512f"))) inline void AttendOne(
    const float* q, const float* k, const float* v, std::size_t n,
    std::size_t hd, float scale, float* scores, float* out) {
  for (std::size_t t = 0; t < n; ++t) {
    __m512 sum = _mm512_setzero_ps();
    for (std::size_t i = 0; i < hd; i += 16)
      sum = _mm512_fmadd_ps(_mm512_loadu_ps(q + i),
                            _mm512_loadu_ps(k + t * hd + i), sum);
    scores[t] = _mm512_reduce_add_ps(sum) * scale;
  }
  const float inverse = 1.0F / SoftmaxExpRow(scores, n);
  for (std::size_t i = 0; i < hd; i += 64) {
    __m512 a[4] = {_mm512_setzero_ps(), _mm512_setzero_ps(),
                   _mm512_setzero_ps(), _mm512_setzero_ps()};
    for (std::size_t t = 0; t < n; ++t) {
      const __m512 w = _mm512_set1_ps(scores[t] * inverse);
      for (std::size_t j = 0; j < 4; ++j)
        a[j] =
            _mm512_fmadd_ps(w, _mm512_loadu_ps(v + t * hd + i + 16 * j), a[j]);
    }
    for (std::size_t j = 0; j < 4; ++j)
      _mm512_storeu_ps(out + i + 16 * j, a[j]);
  }
}

class CohereDecoderCpu {
public:
  static constexpr std::size_t kLayers = 4, kHidden = 1024, kInter = 3072,
                               kHeads = 8, kKvHeads = 4, kHeadDim = 128,
                               kVocab = 16384, kMaxTokens = 512;
  /// Width of the encoder graph's output: keys then values of every layer.
  static constexpr std::size_t kCrossWidth = kLayers * 2 * kHidden;

  [[nodiscard]] bool Init(const CohereAsrFile& f, bool reference,
                          std::string* error) {
    reference_ = reference;
    const std::string root = "transf_decoder._decoder.";
    const auto join = [&](const std::string& p,
                          std::initializer_list<const char*> names,
                          std::size_t cols, std::size_t rows, Mat* out) {
      std::vector<float> all, one;
      for (const char* n : names) {
        const std::size_t r =
            rows / (std::string_view(n).starts_with("k_") ||
                            std::string_view(n).starts_with("v_")
                        ? kHeads / kKvHeads
                        : 1);
        if (!f.Read(p + n + ".weight", r * cols, &one, error))
          return false;
        all.insert(all.end(), one.begin(), one.end());
      }
      out->Set(std::move(all), cols, reference);
      return true;
    };
    for (std::size_t l = 0; l < kLayers; ++l) {
      Layer& L = layers_[l];
      const std::string p = root + "layers." + std::to_string(l) + ".";
      const std::string s = p + "self_attention.", c = p + "cross_attention.",
                        m = p + "ffn.";
      if (!f.Read(p + "self_norm.weight", kHidden, &L.self_norm, error) ||
          !f.Read(p + "cross_norm.weight", kHidden, &L.cross_norm, error) ||
          !f.Read(p + "ffn_norm.weight", kHidden, &L.ffn_norm, error) ||
          !f.Read(s + "q_norm.weight", kHeadDim, &L.self_q, error) ||
          !f.Read(s + "k_norm.weight", kHeadDim, &L.self_k, error) ||
          !f.Read(c + "q_norm.weight", kHeadDim, &L.cross_q, error) ||
          !f.Read(c + "k_norm.weight", kHeadDim, &L.cross_k, error) ||
          !join(s, {"q_proj", "k_proj", "v_proj"}, kHidden, kHidden, &L.qkv) ||
          !join(s, {"o_proj"}, kHidden, kHidden, &L.so) ||
          !join(c, {"q_proj"}, kHidden, kHidden, &L.cq) ||
          !join(c, {"o_proj"}, kHidden, kHidden, &L.co) ||
          !join(m, {"gate_proj", "up_proj"}, kHidden, kInter, &L.gate_up) ||
          !join(m, {"down_proj"}, kInter, kHidden, &L.down))
        return false;
    }
    std::vector<float> table;
    if (!f.Read(root + "final_norm.weight", kHidden, &final_norm_, error) ||
        !f.Read(root + "embedding.token_embedding.weight", kVocab * kHidden,
                &table, error))
      return false;
    (void)head_.Build(table.data(), kVocab, kHidden);
    embedding_ = std::move(table);
    rope_.resize(kMaxTokens * kHeadDim);
    for (std::size_t t = 0; t < kMaxTokens; ++t)
      for (std::size_t i = 0; i < kHeadDim / 2; ++i) {
        const double a =
            double(t) * std::pow(10000.0, -2.0 * double(i) / kHeadDim);
        rope_[t * kHeadDim + i] = float(std::cos(a));
        rope_[t * kHeadDim + kHeadDim / 2 + i] = float(std::sin(a));
      }
    return true;
  }

  /// One piece of audio: what the encoder graph returned for it,
  /// [tokens, kCrossWidth], and a name that OnToken gets back.
  struct Audio {
    std::size_t id{0}, tokens{0};
    std::vector<float> kv;
  };
  /// The next piece; with `wait`, blocks until there is one. Nothing then ends
  /// the decoding after the pieces at hand.
  using Source = std::function<std::optional<Audio>(bool wait)>;
  /// Called with every token of a piece, and with `eos` or after `max_new`
  /// tokens once with `last`; false stops everything.
  using OnToken =
      std::function<bool(std::size_t id, std::uint32_t token, bool last)>;

  /// Greedy text of every piece after the common `prompt`. Pieces advance
  /// together and join whenever they arrive, so each weight is read once per
  /// step for all of them. False when `on_token` stopped it.
  bool Decode(const Source& next, std::span<const std::uint32_t> prompt,
              std::size_t max_new, std::uint32_t eos, const OnToken& on_token) {
    std::vector<std::size_t> idle(streams_.size());
    std::iota(idle.begin(), idle.end(), std::size_t{0});
    std::vector<Row> rows;
    for (;;) {
      while (std::optional<Audio> audio = next(rows.empty())) {
        if (idle.empty()) {
          idle.push_back(streams_.size());
          streams_.emplace_back();
        }
        const std::size_t s = idle.back();
        idle.pop_back();
        SetAudio(*audio, &streams_[s]);
        for (std::size_t i = 0; i < prompt.size(); ++i)
          rows.push_back({s, i, prompt[i], i + 1 == prompt.size()});
      }
      if (rows.empty())
        return true;
      const std::vector<std::uint32_t> tokens = Forward(rows);
      std::vector<Row> more;
      std::size_t n = 0;
      for (const Row& r : rows) {
        if (!r.last)
          continue;
        const std::uint32_t token = tokens[n++];
        const std::size_t made = r.position + 2 - prompt.size();
        const bool last =
            token == eos || made >= max_new || r.position + 2 >= kMaxTokens;
        if (!on_token(streams_[r.stream].id, token, last))
          return false;
        if (last)
          idle.push_back(r.stream);
        else
          more.push_back({r.stream, r.position + 1, token, true});
      }
      rows = std::move(more);
    }
  }

private:
  static constexpr double kEps = 2.44140625e-10;
  static constexpr float kScale = 0.08838834764831845F;  // 1 / sqrt(128)

  /// Int8 rows, or fp32 for the exact reference.
  struct Mat {
    HostQ8Mat q8;
    std::vector<float> f32;
    std::size_t rows{0}, cols{0};
    void Set(std::vector<float> w, std::size_t k, bool reference) {
      cols = k;
      rows = w.size() / k;
      if (reference)
        f32 = std::move(w);
      else
        q8.Set(w, rows, cols);
    }
    void Apply(const float* x, std::size_t m, std::vector<float>* y) const {
      y->resize(m * rows);
      if (f32.empty())
        MatMulQ8(q8, x, m, y->data());
      else
        (void)NpuQuantGemmEngine::CpuGemmNK(x, m, f32.data(), rows, cols,
                                            nullptr, y->data());
    }
  };
  struct Layer {
    std::vector<float> self_norm, cross_norm, ffn_norm, self_q, self_k, cross_q,
        cross_k;
    Mat qkv, so, cq, co, gate_up, down;
  };
  /// Keys and values of one piece of audio by layer and head, [tokens,
  /// head_dim].
  struct Stream {
    std::size_t id{0}, tokens{0};
    std::vector<float> self_k[kLayers][kKvHeads], self_v[kLayers][kKvHeads];
    std::vector<float> audio_k[kLayers][kHeads], audio_v[kLayers][kHeads];
  };
  struct Row {
    std::size_t stream, position;
    std::uint32_t id;
    bool last;  ///< its output predicts the next token
  };

  void SetAudio(const Audio& audio, Stream* stream) const {
    stream->id = audio.id;
    stream->tokens = audio.tokens;
    PoolFor(
        kLayers * kHeads,
        [&](std::size_t b, std::size_t e) {
          for (std::size_t i = b; i < e; ++i) {
            const std::size_t l = i / kHeads, h = i % kHeads;
            const float* from =
                audio.kv.data() + l * 2 * kHidden + h * kHeadDim;
            std::vector<float>& k = stream->audio_k[l][h];
            std::vector<float>& v = stream->audio_v[l][h];
            k.resize(audio.tokens * kHeadDim);
            v.resize(audio.tokens * kHeadDim);
            for (std::size_t t = 0; t < audio.tokens;
                 ++t, from += kCrossWidth) {
              RmsNormRow(from, layers_[l].cross_k.data(), kHeadDim, kEps, 1.0F,
                         k.data() + t * kHeadDim);
              std::copy_n(from + kHidden, kHeadDim, v.data() + t * kHeadDim);
            }
          }
        },
        1);
  }

  void Rotate(float* v, std::size_t position) const {
    const float* c = rope_.data() + position * kHeadDim;
    constexpr std::size_t half = kHeadDim / 2;
    for (std::size_t i = 0; i < half; ++i) {
      const float a = v[i], b = v[i + half];
      v[i] = a * c[i] - b * c[half + i];
      v[i + half] = b * c[i] + a * c[half + i];
    }
  }

  void Norm(const std::vector<float>& w, std::size_t m) {
    normed_.resize(m * kHidden);
    for (std::size_t r = 0; r < m; ++r)
      RmsNormRow(x_.data() + r * kHidden, w.data(), kHidden, kEps, 1.0F,
                 normed_.data() + r * kHidden);
  }
  void Add(const std::vector<float>& y) {
    for (std::size_t i = 0; i < x_.size(); ++i)
      x_[i] += y[i];
  }

  void SelfAttention(std::size_t l, std::span<const Row> rows) {
    const Layer& L = layers_[l];
    const std::size_t m = rows.size();
    Norm(L.self_norm, m);
    L.qkv.Apply(normed_.data(), m, &a_);
    const std::size_t width = L.qkv.rows;
    for (std::size_t r = 0; r < m; ++r) {
      const std::size_t at = rows[r].position * kHeadDim;
      for (std::size_t h = 0; h < kKvHeads; ++h) {
        std::vector<float>& keys = streams_[rows[r].stream].self_k[l][h];
        std::vector<float>& values = streams_[rows[r].stream].self_v[l][h];
        keys.resize(at + kHeadDim);
        values.resize(at + kHeadDim);
        const float* k = a_.data() + r * width + kHidden + h * kHeadDim;
        RmsNormRow(k, L.self_k.data(), kHeadDim, kEps, 1.0F, keys.data() + at);
        Rotate(keys.data() + at, rows[r].position);
        std::copy_n(k + kKvHeads * kHeadDim, kHeadDim, values.data() + at);
      }
    }
    b_.resize(m * kHidden);
    PoolFor(
        m * kHeads,
        [&](std::size_t i0, std::size_t i1) {
          float scores[kMaxTokens];
          for (std::size_t i = i0; i < i1; ++i) {
            const std::size_t r = i / kHeads, h = i % kHeads,
                              g = h / (kHeads / kKvHeads);
            float* q = a_.data() + r * width + h * kHeadDim;
            RmsNormRow(q, L.self_q.data(), kHeadDim, kEps, 1.0F, q);
            const Stream& S = streams_[rows[r].stream];
            Rotate(q, rows[r].position);
            AttendOne(q, S.self_k[l][g].data(), S.self_v[l][g].data(),
                      rows[r].position + 1, kHeadDim, kScale, scores,
                      b_.data() + i * kHeadDim);
          }
        },
        4);
    L.so.Apply(b_.data(), m, &a_);
    Add(a_);
  }

  void CrossAttention(std::size_t l, std::span<const Row> rows) {
    const Layer& L = layers_[l];
    const std::size_t m = rows.size();
    Norm(L.cross_norm, m);
    L.cq.Apply(normed_.data(), m, &a_);
    b_.resize(m * kHidden);
    PoolFor(
        m * kHeads,
        [&](std::size_t i0, std::size_t i1) {
          thread_local std::vector<float> scores;
          for (std::size_t i = i0; i < i1; ++i) {
            const std::size_t h = i % kHeads;
            const Stream& S = streams_[rows[i / kHeads].stream];
            scores.resize(S.tokens);
            float* q = a_.data() + i * kHeadDim;
            RmsNormRow(q, L.cross_q.data(), kHeadDim, kEps, 1.0F, q);
            AttendOne(q, S.audio_k[l][h].data(), S.audio_v[l][h].data(),
                      S.tokens, kHeadDim, kScale, scores.data(),
                      b_.data() + i * kHeadDim);
          }
        },
        1);
    L.co.Apply(b_.data(), m, &a_);
    Add(a_);
  }

  void FeedForward(const Layer& L, std::size_t m) {
    Norm(L.ffn_norm, m);
    L.gate_up.Apply(normed_.data(), m, &a_);
    b_.resize(m * kInter);
    PoolFor(
        m,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            const float* g = a_.data() + r * 2 * kInter;
            dit::SwigluRow(g, g + kInter, b_.data() + r * kInter, kInter);
          }
        },
        2);
    L.down.Apply(b_.data(), m, &a_);
    Add(a_);
  }

  /// The most likely next id of every row marked `last`.
  std::vector<std::uint32_t> Forward(std::span<const Row> rows) {
    const std::size_t m = rows.size();
    x_.resize(m * kHidden);
    for (std::size_t r = 0; r < m; ++r)
      std::copy_n(embedding_.data() + std::size_t(rows[r].id) * kHidden,
                  kHidden, x_.data() + r * kHidden);
    for (std::size_t l = 0; l < kLayers; ++l) {
      SelfAttention(l, rows);
      CrossAttention(l, rows);
      FeedForward(layers_[l], m);
    }
    Norm(final_norm_, m);
    std::size_t n = 0;
    for (std::size_t r = 0; r < m; ++r)
      if (rows[r].last)
        std::copy_n(normed_.data() + r * kHidden, kHidden,
                    normed_.data() + n++ * kHidden);
    std::vector<std::uint32_t> next(n);
    if (!reference_) {
      head_.ArgmaxRows(normed_.data(), n, next.data());
      return next;
    }
    std::vector<float> logits(n * kVocab);
    (void)NpuQuantGemmEngine::CpuGemmNK(normed_.data(), n, embedding_.data(),
                                        kVocab, kHidden, nullptr,
                                        logits.data());
    for (std::size_t i = 0; i < n; ++i) {
      const auto row = logits.begin() + std::ptrdiff_t(i * kVocab);
      next[i] = std::uint32_t(std::max_element(row, row + kVocab) - row);
    }
    return next;
  }

  bool reference_{false};
  Layer layers_[kLayers];
  std::vector<float> final_norm_, embedding_, rope_;
  HostLmHead head_;
  std::vector<Stream> streams_;
  std::vector<float> x_, normed_, a_, b_;
};

}  // namespace mbufo::core::npu