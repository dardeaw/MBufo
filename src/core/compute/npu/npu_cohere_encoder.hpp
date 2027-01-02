#pragma once
// FastConformer encoder of Cohere Transcribe 2 on the shared op graph:
// a convolutional stem (8x in time) on the host, then 24 macaron blocks
// (half FFN, RoPE attention, convolution, half FFN) whose matrix products run
// on the NPU. `reference` computes everything on the host in fp32.
//
// Input: normalized log-mel [128, frames], mel-major.
// Output: the decoder's cross-attention keys and values, [tokens, layers * 2 *
// 1024]: the bridge and every projection of it are one product.

#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "src/core/compute/npu/npu_host_subsample.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_pooling.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_safetensors_bridge.hpp"

namespace mbufo::core::npu {

/// fp32 tensors of a BF16 / F32 safetensors file, checked against their size.
class CohereAsrFile {
public:
  [[nodiscard]] bool Open(const std::string& path, std::string* error) {
    index_ = SafetensorsIndex::Open(path, error);
    return index_.has_value();
  }
  [[nodiscard]] bool Read(const std::string& name, std::size_t count,
                          std::vector<float>* out, std::string* error) const {
    const SafetensorEntry* e = index_->Find(name);
    if (e == nullptr || e->ElementCount() != count ||
        (e->dtype != "BF16" && e->dtype != "F32")) {
      *error = "missing or unexpected tensor " + name;
      return false;
    }
    out->resize(count);
    if (e->dtype == "F32")
      return index_->ReadInto(*e, 0, count * 4, out->data(), error);
    std::vector<std::uint16_t> raw(count);
    if (!index_->ReadInto(*e, 0, count * 2, raw.data(), error))
      return false;
    for (std::size_t i = 0; i < count; ++i)
      (*out)[i] = Bf16BitsToFloat(raw[i]);
    return true;
  }

private:
  std::optional<SafetensorsIndex> index_;
};

struct CohereAsrEncoderConfig {
  std::size_t layers{24}, hidden{768}, heads{8}, inter{2304}, kernel{9};
  std::size_t mel{128}, channels{256};
  std::size_t decoder_layers{4}, decoder_hidden{1024};
  float eps{2.44140625e-10F}, rope_theta{10000.0F};
};

class NpuCohereEncoder {
public:
  struct Stats {
    double stem_ms{0}, blocks_ms{0};
    graph::RunStats graph;
  };

  [[nodiscard]] bool Init(const CohereAsrFile& file,
                          std::shared_ptr<NpuQuantGemmEngine> engine,
                          bool reference, std::string* error) {
    reference_ = reference;
    if (!LoadStem(file, error) || !LoadBlocks(file, error))
      return false;
    const auto backend = reference ? graph::LinearBackend::kHostF32
                                   : graph::LinearBackend::kNpuQ8;
    stems_[1] = stems_[0];
    return lanes_[0].Prepare(BuildGraph(), &weights_, std::move(engine),
                             backend, error) &&
           lanes_[1].PrepareLane(lanes_[0], error);
  }

  struct Input {
    std::span<const float> mel;
    std::size_t frames{0};
  };
  struct Output {
    std::vector<float> values;  ///< [tokens, kv width]
    std::size_t tokens{0};
  };

  /// Runs that may be in progress at once, each from a thread of its own.
  static constexpr std::size_t kLanes = 2;

  /// Encodes independent pieces of audio, stacked so that the NPU gets full
  /// blocks. Two lanes finish sooner than one after the other: one is on the
  /// host while the other has the NPU.
  [[nodiscard]] bool Encode(std::size_t lane, std::span<const Input> audio,
                            std::vector<Output>* out, Stats* stats,
                            std::string* error) {
    const auto start = Clock::now();
    std::vector<float> x, one, all;
    std::vector<std::size_t> tokens(audio.size());
    std::size_t rows = 0;
    for (std::size_t i = 0; i < audio.size(); ++i) {
      const Input& in = audio[i];
      if (in.frames == 0 || in.mel.size() != cfg_.mel * in.frames) {
        *error = "the encoder needs log-mel features [128, frames]";
        return false;
      }
      stems_[lane].Run(in.mel, in.frames, cfg_.mel, &one, &tokens[i]);
      rows += tokens[i];
      if (audio.size() == 1)
        x = std::move(one);
      else
        x.insert(x.end(), one.begin(), one.end());
    }
    if (rows == 0) {
      *error = "no audio to encode";
      return false;
    }
    stats->stem_ms = Ms(start);
    const auto blocks = Clock::now();
    if (!lanes_[lane].RunFrom("stem", x.data(), rows, x.size() / rows, &all,
                              &stats->graph, error, tokens))
      return false;
    const std::size_t width = all.size() / rows;
    out->assign(audio.size(), {});
    const float* from = all.data();
    for (std::size_t i = 0; i < audio.size(); ++i) {
      (*out)[i].tokens = tokens[i];
      (*out)[i].values.assign(from, from + tokens[i] * width);
      from += tokens[i] * width;
    }
    stats->blocks_ms = Ms(blocks);
    return true;
  }

  [[nodiscard]] const CohereAsrEncoderConfig& config() const noexcept {
    return cfg_;
  }

private:
  using Clock = std::chrono::steady_clock;
  static double Ms(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
  }

  [[nodiscard]] bool LoadStem(const CohereAsrFile& f, std::string* error) {
    const std::size_t C = cfg_.channels;
    const std::string p = "encoder.pre_encode.";
    std::vector<float> w;
    const int conv[] = {0, 2, 5}, point[] = {3, 6};
    for (std::size_t i = 0; i < 3; ++i) {
      const std::string n = p + "conv." + std::to_string(conv[i]);
      if (!f.Read(n + ".weight", C * 9, &w, error) ||
          !f.Read(n + ".bias", C, &stems_[0].conv[i].b, error))
        return false;
      stems_[0].conv[i].w.resize(C * 9);
      for (std::size_t c = 0; c < C; ++c)
        for (std::size_t k = 0; k < 9; ++k)
          stems_[0].conv[i].w[k * C + c] = w[c * 9 + k];
    }
    for (std::size_t i = 0; i < 2; ++i) {
      const std::string n = p + "conv." + std::to_string(point[i]);
      if (!f.Read(n + ".weight", C * C, &stems_[0].point[i].w, error) ||
          !f.Read(n + ".bias", C, &stems_[0].point[i].b, error))
        return false;
    }
    // The checkpoint flattens [channel, bin]; the stem keeps [bin, channel].
    const std::size_t F = cfg_.mel / 8, H = cfg_.hidden;
    std::vector<float> b, turned(H * C * F);
    if (!f.Read(p + "out.weight", H * C * F, &w, error) ||
        !f.Read(p + "out.bias", H, &b, error))
      return false;
    for (std::size_t h = 0; h < H; ++h)
      for (std::size_t c = 0; c < C; ++c)
        for (std::size_t q = 0; q < F; ++q)
          turned[h * C * F + q * C + c] = w[h * C * F + c * F + q];
    weights_.Put("in.w", graph::Tensor::Owned(std::move(turned), H, C * F));
    weights_.Put("in.b", graph::Tensor::Owned(std::move(b), 1, H));
    return true;
  }

  [[nodiscard]] bool LoadBlocks(const CohereAsrFile& f, std::string* error) {
    const std::size_t H = cfg_.hidden, I = cfg_.inter, D = H / cfg_.heads;
    const auto put = [&](const std::string& key, const std::string& name,
                         std::size_t rows, std::size_t cols, float scale = 1) {
      std::vector<float> v;
      if (!f.Read(name, rows * cols, &v, error))
        return false;
      if (scale != 1)
        for (float& x : v)
          x *= scale;
      weights_.Put(key, graph::Tensor::Owned(std::move(v), rows, cols));
      return true;
    };
    for (std::size_t l = 0; l < cfg_.layers; ++l) {
      const std::string k = Key(l, "");
      const std::string p = "encoder.layers." + std::to_string(l) + ".";
      for (const char* n : {"1", "2"}) {
        const std::string ff = p + "feed_forward" + n + ".", to = k + "ff" + n;
        // The blocks add half of each FFN: fold it into the last product.
        if (!put(to + ".n", p + "norm_feed_forward" + n + ".weight", 1, H) ||
            !put(to + ".g.w", ff + "gate_proj.weight", I, H) ||
            !put(to + ".g.b", ff + "gate_proj.bias", 1, I) ||
            !put(to + ".u.w", ff + "up_proj.weight", I, H) ||
            !put(to + ".u.b", ff + "up_proj.bias", 1, I) ||
            !put(to + ".d.w", ff + "down_proj.weight", H, I, 0.5F) ||
            !put(to + ".d.b", ff + "down_proj.bias", 1, H, 0.5F))
          return false;
      }
      const std::string a = p + "self_attn.", c = p + "conv.";
      if (!put(k + "at.n", p + "norm_self_att.weight", 1, H) ||
          !put(k + "q.w", a + "linear_q.weight", H, H) ||
          !put(k + "k.w", a + "linear_k.weight", H, H) ||
          !put(k + "v.w", a + "linear_v.weight", H, H) ||
          !put(k + "o.w", a + "linear_out.weight", H, H) ||
          !put(k + "o.b", a + "linear_out.bias", 1, H) ||
          !put(k + "qn", a + "q_norm.weight", 1, D) ||
          !put(k + "kn", a + "k_norm.weight", 1, D) ||
          !put(k + "cv.n", p + "norm_conv.weight", 1, H) ||
          !put(k + "p1.w", c + "pointwise_conv1.weight", 2 * H, H) ||
          !put(k + "p1.b", c + "pointwise_conv1.bias", 1, 2 * H) ||
          !put(k + "p2.w", c + "pointwise_conv2.weight", H, H) ||
          !put(k + "p2.b", c + "pointwise_conv2.bias", 1, H) ||
          !LoadDepthwise(f, c, k, error))
        return false;
    }
    return put("out.n", "encoder.final_norm.weight", 1, H) &&
           LoadCross(f, error);
  }

  /// kv = [k0; v0; k1; v1; ...] @ bridge.
  [[nodiscard]] bool LoadCross(const CohereAsrFile& f, std::string* error) {
    const std::size_t H = cfg_.hidden, D = cfg_.decoder_hidden;
    const std::string p = "transf_decoder._decoder.";
    std::vector<float> bridge, w, product(D * H), all;
    if (!f.Read(p + "encoder_bridge.weight", D * H, &bridge, error))
      return false;
    std::vector<float> columns(H * D);
    for (std::size_t d = 0; d < D; ++d)
      for (std::size_t h = 0; h < H; ++h)
        columns[h * D + d] = bridge[d * H + h];
    for (std::size_t l = 0; l < cfg_.decoder_layers; ++l)
      for (const char* n : {"k_proj", "v_proj"}) {
        if (!f.Read(p + "layers." + std::to_string(l) + ".cross_attention." +
                        n + ".weight",
                    D * D, &w, error))
          return false;
        if (!NpuQuantGemmEngine::CpuGemmNK(w.data(), D, columns.data(), H, D,
                                           nullptr, product.data())) {
          *error = "cannot combine the cross-attention weights";
          return false;
        }
        all.insert(all.end(), product.begin(), product.end());
      }
    const std::size_t rows = all.size() / H;
    weights_.Put("kv.w", graph::Tensor::Owned(std::move(all), rows, H));
    return true;
  }

  /// The batch norm after the depthwise convolution has fixed statistics, so it
  /// is a scale and a shift of that convolution.
  [[nodiscard]] bool LoadDepthwise(const CohereAsrFile& f, const std::string& c,
                                   const std::string& k, std::string* error) {
    const std::size_t H = cfg_.hidden, K = cfg_.kernel;
    std::vector<float> w, b, gain, shift, mean, var;
    const std::string n = c + "batch_norm.";
    if (!f.Read(c + "depthwise_conv.weight", H * K, &w, error) ||
        !f.Read(c + "depthwise_conv.bias", H, &b, error) ||
        !f.Read(n + "weight", H, &gain, error) ||
        !f.Read(n + "bias", H, &shift, error) ||
        !f.Read(n + "running_mean", H, &mean, error) ||
        !f.Read(n + "running_var", H, &var, error))
      return false;
    std::vector<float> taps(H * K);
    for (std::size_t h = 0; h < H; ++h) {
      const float scale = gain[h] / std::sqrt(var[h] + 1e-5F);
      for (std::size_t i = 0; i < K; ++i)
        taps[i * H + h] = w[h * K + i] * scale;
      b[h] = (b[h] - mean[h]) * scale + shift[h];
    }
    weights_.Put(k + "dw.w", graph::Tensor::Owned(std::move(taps), K, H));
    weights_.Put(k + "dw.b", graph::Tensor::Owned(std::move(b), 1, H));
    return true;
  }

  static std::string Key(std::size_t layer, const std::string& name) {
    return "L" + std::to_string(layer) + "." + name;
  }

  [[nodiscard]] graph::Graph BuildGraph() const {
    using graph::Op;
    using graph::OpKind;
    graph::Graph g;
    g.name = "cohere_asr_encoder";
    const auto add = [&](OpKind kind, std::string in, std::string out,
                         std::string w = {}, std::string b = {}) -> Op& {
      Op o;
      o.kind = kind;
      o.in = std::move(in);
      o.out = std::move(out);
      o.w = std::move(w);
      o.b = std::move(b);
      o.eps = cfg_.eps;
      return g.ops.emplace_back(std::move(o));
    };
    const auto residual = [&](const char* y) {
      add(OpKind::kResidual, "x", "x").in2 = y;
    };
    const auto half_ffn = [&](const std::string& k) {
      add(OpKind::kRmsNorm, "x", "n", k + ".n");
      add(OpKind::kLinear, "n", "g", k + ".g.w", k + ".g.b");
      add(OpKind::kLinear, "n", "u", k + ".u.w", k + ".u.b");
      add(OpKind::kSwiGlu, "g", "a").in2 = "u";
      add(OpKind::kLinear, "a", "y", k + ".d.w", k + ".d.b");
      residual("y");
    };
    add(OpKind::kLinear, "stem", "x", "in.w", "in.b");
    for (std::size_t l = 0; l < cfg_.layers; ++l) {
      const std::string k = Key(l, "");
      half_ffn(k + "ff1");
      add(OpKind::kRmsNorm, "x", "n", k + "at.n");
      add(OpKind::kLinear, "n", "q", k + "q.w");
      add(OpKind::kLinear, "n", "k", k + "k.w");
      add(OpKind::kLinear, "n", "v", k + "v.w");
      Op& at = add(OpKind::kAttention, "q", "a");
      at.in2 = "k";
      at.in3 = "v";
      at.w2 = k + "qn";
      at.w3 = k + "kn";
      at.heads = at.kv_heads = std::uint32_t(cfg_.heads);
      at.head_dim = std::uint32_t(cfg_.hidden / cfg_.heads);
      at.rope_theta = cfg_.rope_theta;
      add(OpKind::kLinear, "a", "y", k + "o.w", k + "o.b");
      residual("y");
      add(OpKind::kRmsNorm, "x", "n", k + "cv.n");
      add(OpKind::kLinear, "n", "g", k + "p1.w", k + "p1.b");
      add(OpKind::kGlu, "g", "u");
      add(OpKind::kDepthwiseSilu, "u", "a", k + "dw.w", k + "dw.b");
      add(OpKind::kLinear, "a", "y", k + "p2.w", k + "p2.b");
      residual("y");
      half_ffn(k + "ff2");
    }
    add(OpKind::kRmsNorm, "x", "n", "out.n");
    add(OpKind::kLinear, "n", "out", "kv.w");
    g.output = "out";
    return g;
  }

  CohereAsrEncoderConfig cfg_;
  bool reference_{false};
  ConvSubsampler8x stems_[kLanes];
  graph::WeightStore weights_;
  graph::GraphExecutor lanes_[kLanes];
};

}  // namespace mbufo::core::npu