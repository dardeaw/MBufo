#include "src/core/compute/npu/engine/qwen3_embedding_engine.hpp"

#include <algorithm>
#include <cmath>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu::engine {
namespace {
std::string L(std::size_t i, const char* s) {
  return "L" + std::to_string(i) + "." + s;
}
}  // namespace

bool Qwen3EmbeddingEngine::Source::Find(std::string_view name,
                                        WeightView* out) const {
  const auto it = table.find(name);
  if (it == table.end())
    return false;
  *out = it->second;
  return true;
}

bool Qwen3EmbeddingEngine::Bind(const core::GgufReader& r,
                                const std::string& name,
                                const std::string& gguf) {
  const auto* t = r.FindTensor(gguf);
  if (t == nullptr) {
    error_ = "missing tensor " + gguf;
    return false;
  }
  graph::TensorKind kind;
  switch (t->type) {
    case core::GgmlType::kF32:
      kind = graph::TensorKind::kF32;
      break;
    case core::GgmlType::kF16:
      kind = graph::TensorKind::kF16;
      break;
    case core::GgmlType::kBF16:
      kind = graph::TensorKind::kBf16;
      break;
    case core::GgmlType::kQ8_0:
      kind = graph::TensorKind::kQ8_0;
      break;
    default:
      error_ = "unsupported tensor type for " + gguf;
      return false;
  }
  const std::size_t cols = t->dimensions.empty() ? 0 : t->dimensions[0];
  const std::size_t rows = t->dimensions.size() > 1 ? t->dimensions[1] : 1;
  graph::Tensor::View(kind, t->data, rows, cols).ReadAll(&source_.data[name]);
  source_.table[name] = WeightView{source_.data[name].data(), rows, cols};
  return true;
}

Qwen3EmbeddingEngine::Qwen3EmbeddingEngine(
    INpuRuntime* runtime, const NpuOpLibrary* library,
    const core::GgufReader& r, PlacementPolicy policy,
    std::optional<std::pair<std::uint32_t, std::uint32_t>> no_yes_ids)
    : NpuEncoderEngine(runtime, library, policy) {
  if (r.GetMetadataString("general.architecture").value_or("") != "qwen3") {
    error_ = "architecture must be qwen3";
    return;
  }
  auto u32 = [&](const char* k, std::size_t def) -> std::size_t {
    return r.GetMetadataUint32(k).value_or(static_cast<std::uint32_t>(def));
  };
  layers_ = u32("qwen3.block_count", 0);
  hidden_ = u32("qwen3.embedding_length", 0);
  heads_ = u32("qwen3.attention.head_count", 0);
  kv_heads_ = u32("qwen3.attention.head_count_kv", 0);
  head_dim_ =
      u32("qwen3.attention.key_length", heads_ != 0 ? hidden_ / heads_ : 0);
  inter_ = u32("qwen3.feed_forward_length", 0);
  eps_ = r.GetMetadataFloat32("qwen3.attention.layer_norm_rms_epsilon")
             .value_or(1e-6F);
  rope_theta_ = r.GetMetadataFloat32("qwen3.rope.freq_base").value_or(1e6F);
  if (layers_ == 0 || hidden_ == 0 || heads_ == 0 || kv_heads_ == 0 ||
      head_dim_ == 0 || inter_ == 0) {
    error_ = "incomplete qwen3 metadata";
    return;
  }
  hidden_pad_ = hidden_;
  inter_pad_ = inter_;
  if (!Bind(r, "tok", "token_embd.weight") ||
      !Bind(r, "out_norm.w", "output_norm.weight"))
    return;
  if (no_yes_ids.has_value()) {
    const auto& tok = source_.data["tok"];
    const auto [no, yes] = *no_yes_ids;
    if ((std::size_t(no) + 1) * hidden_ > tok.size() ||
        (std::size_t(yes) + 1) * hidden_ > tok.size()) {
      error_ = "yes/no token id outside the vocabulary";
      return;
    }
    auto& hw = source_.data["head.w"];
    hw.assign(hidden_ * hidden_,
              0.0F);  // only row 0 is non-zero: logit(yes) - logit(no)
    for (std::size_t c = 0; c < hidden_; ++c)
      hw[c] = tok[std::size_t(yes) * hidden_ + c] -
              tok[std::size_t(no) * hidden_ + c];
    source_.table["head.w"] = WeightView{hw.data(), hidden_, hidden_};
    reranker_ = true;
  }
  if (const auto* ot = r.FindTensor("output.weight"); ot != nullptr)
    (void)Bind(r, "out.w", "output.weight");
  for (std::size_t i = 0; i < layers_; ++i) {
    const std::string p = "blk." + std::to_string(i) + ".";
    if (!Bind(r, L(i, "attn_norm.w"), p + "attn_norm.weight") ||
        !Bind(r, L(i, "q.w"), p + "attn_q.weight") ||
        !Bind(r, L(i, "k.w"), p + "attn_k.weight") ||
        !Bind(r, L(i, "v.w"), p + "attn_v.weight") ||
        !Bind(r, L(i, "o.w"), p + "attn_output.weight") ||
        !Bind(r, L(i, "q_norm.w"), p + "attn_q_norm.weight") ||
        !Bind(r, L(i, "k_norm.w"), p + "attn_k_norm.weight") ||
        !Bind(r, L(i, "ffn_norm.w"), p + "ffn_norm.weight") ||
        !Bind(r, L(i, "gate.w"), p + "ffn_gate.weight") ||
        !Bind(r, L(i, "up.w"), p + "ffn_up.weight") ||
        !Bind(r, L(i, "down.w"), p + "ffn_down.weight"))
      return;
  }
}

Qwen3EmbeddingEngine::Qwen3EmbeddingEngine(INpuRuntime* runtime,
                                           const NpuOpLibrary* library,
                                           const SafetensorsConfig& c,
                                           PlacementPolicy policy)
    : NpuEncoderEngine(runtime, library, policy) {
  layers_ = c.layers;
  hidden_ = c.hidden;
  heads_ = c.heads;
  kv_heads_ = c.kv_heads;
  head_dim_ = c.head_dim;
  inter_ = c.inter;
  eps_ = c.eps;
  rope_theta_ = c.rope_theta;
  hidden_pad_ = (hidden_ + 1023) / 1024 * 1024;
  inter_pad_ = (inter_ + 1023) / 1024 * 1024;
  tap_rows_ = !c.decoder;
  taps_ = c.taps;
  for (const std::size_t t : taps_)
    layers_ = std::max(layers_, t + 1);
  NpuShardReader rd;
  if (!NpuShardReader::OpenDir(c.dir, &rd, &error_))
    return;
  const std::size_t qd = heads_ * head_dim_, kd = kv_heads_ * head_dim_;
  const double nscale = std::sqrt(double(hidden_) / double(hidden_pad_));
  // reads [rows, cols] and stores it zero-padded to [rows_p, cols_p]
  auto mat = [&](const std::string& name, const std::string& hf,
                 std::size_t rows, std::size_t cols, std::size_t rows_p,
                 std::size_t cols_p) {
    std::vector<float> raw;
    if (!rd.ReadF32(hf, rows * cols, &raw, &error_))
      return false;
    auto& d = source_.data[name];
    d.assign(rows_p * cols_p, 0.0F);
    for (std::size_t r = 0; r < rows; ++r)
      std::copy(raw.begin() + r * cols, raw.begin() + (r + 1) * cols,
                d.begin() + r * cols_p);
    source_.table[name] = WeightView{d.data(), rows_p, cols_p};
    return true;
  };
  auto vec = [&](const std::string& name, const std::string& hf,
                 std::size_t n, std::size_t n_p, double scale) {
    std::vector<float> raw;
    if (!rd.ReadF32(hf, n, &raw, &error_))
      return false;
    auto& d = source_.data[name];
    d.assign(n_p, 0.0F);
    for (std::size_t i = 0; i < n; ++i)
      d[i] = static_cast<float>(raw[i] * scale);
    source_.table[name] = WeightView{d.data(), 1, n_p};
    return true;
  };
  if (!mat("tok", c.prefix + "embed_tokens.weight", 151936, hidden_, 151936,
           hidden_pad_))
    return;
  if (c.decoder && !vec("out_norm.w", c.prefix + "norm.weight", hidden_, hidden_pad_, nscale))
    return;
  for (std::size_t i = 0; i < layers_; ++i) {
    const std::string h = c.prefix + "layers." + std::to_string(i) + ".";
    if (!vec(L(i, "attn_norm.w"), h + "input_layernorm.weight", hidden_,
             hidden_pad_, nscale) ||
        !mat(L(i, "q.w"), h + "self_attn.q_proj.weight", qd, hidden_, qd,
             hidden_pad_) ||
        !mat(L(i, "k.w"), h + "self_attn.k_proj.weight", kd, hidden_, kd,
             hidden_pad_) ||
        !mat(L(i, "v.w"), h + "self_attn.v_proj.weight", kd, hidden_, kd,
             hidden_pad_) ||
        !mat(L(i, "o.w"), h + "self_attn.o_proj.weight", hidden_, qd,
             hidden_pad_, qd) ||
        !vec(L(i, "q_norm.w"), h + "self_attn.q_norm.weight", head_dim_,
             head_dim_, 1.0) ||
        !vec(L(i, "k_norm.w"), h + "self_attn.k_norm.weight", head_dim_,
             head_dim_, 1.0) ||
        !vec(L(i, "ffn_norm.w"), h + "post_attention_layernorm.weight",
             hidden_, hidden_pad_, nscale) ||
        !mat(L(i, "gate.w"), h + "mlp.gate_proj.weight", inter_, hidden_,
             inter_pad_, hidden_pad_) ||
        !mat(L(i, "up.w"), h + "mlp.up_proj.weight", inter_, hidden_,
             inter_pad_, hidden_pad_) ||
        !mat(L(i, "down.w"), h + "mlp.down_proj.weight", hidden_, inter_,
             hidden_pad_, inter_pad_))
      return;
  }
}

bool Qwen3EmbeddingEngine::EncodeTaps(std::span<const std::uint32_t> ids,
                                      std::vector<std::vector<float>>* out,
                                      std::string* error) {
  if (taps_.empty() || ids.empty()) {
    if (error != nullptr)
      *error = "EncodeTaps: no taps configured or empty input";
    return false;
  }
  ProgramIO io;
  io.ids.assign(ids.begin(), ids.end());
  if (!RunProgram(&io, error))
    return false;
  out->clear();
  for (std::size_t k = 0; k < taps_.size(); ++k) {
    const auto it = io.tensors.find("tap" + std::to_string(k));
    if (it == io.tensors.end() || it->second.where != Device::kHost) {
      if (error != nullptr)
        *error = "tap output missing";
      return false;
    }
    const std::size_t T = it->second.rows, cp = it->second.cols;
    std::vector<float> v(T * hidden_);
    for (std::size_t t = 0; t < T; ++t)
      std::copy(it->second.host.begin() + t * cp,
                it->second.host.begin() + t * cp + hidden_,
                v.begin() + t * hidden_);
    out->push_back(std::move(v));
  }
  return true;
}

void Qwen3EmbeddingEngine::EnableDecoder(std::size_t max_context,
                                         std::size_t layers) {
  if (!valid())
    return;
  if (layers != 0 && layers < layers_)
    layers_ = layers;
  max_context_ = max_context;
  const auto it = source_.data.find("out.w");
  const std::vector<float>& src =
      it != source_.data.end() ? it->second : source_.data["tok"];
  vocab_ = src.size() / hidden_;
  const std::size_t rows =
      (vocab_ + 1023) / 1024 *
      1024;  // whole 1024-column slices: the device argmax scans them
  auto& lm = source_.data["lm.w"];
  lm.assign(rows * hidden_, 0.0F);
  std::copy(src.begin(), src.end(), lm.begin());
  source_.table["lm.w"] = WeightView{lm.data(), rows, hidden_};
  auto& lb = source_.data["lm.b"];  // padded vocabulary entries must never win
  lb.assign(rows, 0.0F);
  for (std::size_t i = vocab_; i < rows; ++i)
    lb[i] = -30000.0F;
  source_.table["lm.b"] = WeightView{lb.data(), 1, rows};
}

bool Qwen3EmbeddingEngine::StepToken(std::span<const std::uint32_t> ids,
                                     std::size_t pos0, std::uint32_t* token,
                                     std::vector<float>* logits,
                                     std::string* error) {
  if (max_context_ == 0 || ids.empty() || pos0 + ids.size() > max_context_) {
    if (error != nullptr)
      *error = "qwen3 decoder: not enabled or sequence outside the context";
    return false;
  }
  ProgramIO io;
  io.ids.assign(ids.begin(), ids.end());
  io.pos0 = pos0;
  if (!RunProgram(&io, error))
    return false;
  const auto t = io.tensors.find("token");
  const auto l = io.tensors.find("logits");
  if (t == io.tensors.end() || t->second.host.empty() ||
      l == io.tensors.end()) {
    if (error != nullptr)
      *error = "token or logits missing";
    return false;
  }
  *token = static_cast<std::uint32_t>(t->second.host[0]);
  if (logits != nullptr)
    logits->assign(l->second.host.begin(), l->second.host.begin() + vocab_);
  return true;
}

std::size_t Qwen3EmbeddingEngine::ReleaseHostWeights() {
  if (!placement().AllOnNpu())
    return 0;
  std::size_t freed = 0;
  for (auto it = source_.data.begin(); it != source_.data.end();) {
    if (it->first == "tok") {
      ++it;
      continue;
    }
    freed += it->second.size() * sizeof(float);
    source_.table.erase(it->first);
    it = source_.data.erase(it);
  }
  return freed;
}

bool Qwen3EmbeddingEngine::TokenEmbedding(std::uint32_t id, float* out) const {
  const auto it = source_.data.find("tok");
  if (it == source_.data.end() || (std::size_t(id) + 1) * hidden_pad_ > it->second.size())
    return false;
  std::copy_n(it->second.begin() + std::size_t(id) * hidden_pad_, hidden_pad_, out);
  return true;
}

bool Qwen3EmbeddingEngine::StepEmbeds(std::span<const float> rows,
                                      std::size_t n, std::size_t pos0,
                                      std::uint32_t* token,
                                      std::vector<float>* logits,
                                      std::string* error) {
  if (max_context_ == 0 || n == 0 || pos0 + n > max_context_ ||
      rows.size() != n * hidden_pad_) {
    if (error != nullptr)
      *error = "qwen3 decoder: bad embeds step (not enabled, size or position)";
    return false;
  }
  ProgramIO io;
  io.ids.assign(n, 0U);
  io.pos0 = pos0;
  NpuTensor& e = io.tensors["embeds"];
  e.rows = n;
  e.cols = hidden_pad_;
  e.where = Device::kHost;
  e.host.assign(rows.begin(), rows.end());
  if (!RunProgram(&io, error))
    return false;
  const auto t = io.tensors.find("token");
  const auto l = io.tensors.find("logits");
  if (t == io.tensors.end() || t->second.host.empty() ||
      l == io.tensors.end()) {
    if (error != nullptr)
      *error = "token or logits missing";
    return false;
  }
  *token = static_cast<std::uint32_t>(t->second.host[0]);
  if (logits != nullptr)
    logits->assign(l->second.host.begin(), l->second.host.begin() + vocab_);
  return true;
}

std::uint32_t Qwen3EmbeddingEngine::PickFromTopK(const std::uint32_t* idx,
                                                 const float* val,
                                                 std::size_t n,
                                                 const SampleParams& p) {
  n = std::min<std::size_t>({n, p.top_k == 0 ? n : p.top_k, 64});
  if (n == 0)
    return 0;
  if (p.temperature <= 0.f || n == 1)
    return idx[0];
  std::vector<double> w(n);
  double sum = 0;
  for (std::size_t j = 0; j < n; ++j) {
    w[j] = std::exp((double(val[j]) - double(val[0])) / p.temperature);
    sum += w[j];
  }
  // top-p: smallest prefix whose probability mass reaches top_p
  std::size_t keep = n;
  double acc = 0;
  for (std::size_t j = 0; j < n; ++j) {
    acc += w[j] / sum;
    if (acc >= p.top_p) {
      keep = j + 1;
      break;
    }
  }
  double kept = 0;
  for (std::size_t j = 0; j < keep; ++j)
    kept += w[j];
  double r = std::clamp(p.uniform, 0.0, 0.9999999999) * kept;
  for (std::size_t j = 0; j < keep; ++j) {
    r -= w[j];
    if (r < 0)
      return idx[j];
  }
  return idx[keep - 1];
}

bool Qwen3EmbeddingEngine::StepSample(std::span<const std::uint32_t> ids,
                                      std::size_t pos0, const SampleParams& p,
                                      std::uint32_t* token,
                                      std::string* error) {
  if (!topk_ || max_context_ == 0 || ids.empty() ||
      pos0 + ids.size() > max_context_) {
    if (error != nullptr)
      *error = "qwen3 decoder: top-k sampling not enabled or bad position";
    return false;
  }
  ProgramIO io;
  io.ids.assign(ids.begin(), ids.end());
  io.pos0 = pos0;
  if (!RunProgram(&io, error))
    return false;
  const auto t = io.tensors.find("top");
  if (t == io.tensors.end() || t->second.host.size() < 128) {
    if (error != nullptr)
      *error = "top-k result missing";
    return false;
  }
  std::uint32_t idx[64];
  for (std::size_t j = 0; j < 64; ++j)
    idx[j] = static_cast<std::uint32_t>(t->second.host[j]);
  *token = PickFromTopK(idx, t->second.host.data() + 64, 64, p);
  return true;
}

bool Qwen3EmbeddingEngine::Step(std::span<const std::uint32_t> ids,
                                std::size_t pos0, std::vector<float>* logits,
                                std::string* error) {
  if (max_context_ == 0 || ids.empty() || pos0 + ids.size() > max_context_) {
    if (error != nullptr)
      *error = "qwen3 decoder: not enabled or sequence outside the context";
    return false;
  }
  ProgramIO io;
  io.ids.assign(ids.begin(), ids.end());
  io.pos0 = pos0;
  if (!RunProgram(&io, error))
    return false;
  const auto t = io.tensors.find("logits");
  if (t == io.tensors.end() || t->second.where != Device::kHost) {
    if (error != nullptr)
      *error = "logits missing";
    return false;
  }
  logits->assign(t->second.host.begin(), t->second.host.begin() + vocab_);
  return true;
}

ModelSpec Qwen3EmbeddingEngine::Describe() const {
  ModelSpec m;
  m.id = max_context_ != 0 ? "qwen3-decoder"
         : reranker_       ? "qwen3-reranker"
                           : "qwen3-embedding";
  m.family = EngineFamily::kEncoder;
  m.max_tokens = max_context_ != 0 ? max_context_ : 2048;
  return m;
}

bool Qwen3EmbeddingEngine::WarmupInputs(WarmupRequest* out) const {
  out->ids.assign(48, 6U);
  return true;
}

bool Qwen3EmbeddingEngine::BuildProgram(ProgramBuilder& b, std::string* error) {
  if (!valid() || hidden_pad_ % 1024 != 0 || hidden_pad_ > 4096 ||
      head_dim_ != 128 || heads_ * head_dim_ != 2048 * (heads_ / 16) ||
      kv_heads_ * head_dim_ != 1024) {
    if (error != nullptr)
      *error = "qwen3 embedding: unsupported geometry (" +
               (valid() ? std::string("hidden/head sizes") : error_) + ")";
    return false;
  }
  const double hd = static_cast<double>(head_dim_);
  b.Input(InputBuffer());
  b.Add({OpKind::kEmbed, "embed", {InputBuffer()}, {"h"}, {"tok"}, {}});
  for (std::size_t i = 0; i < layers_; ++i) {
    const std::string p = "L" + std::to_string(i) + ".";
    b.Add({OpKind::kRmsNorm,
           p + "attn_norm",
           {"h"},
           {"x"},
           {L(i, "attn_norm.w")},
           {{"eps", eps_}}});
    b.Add({OpKind::kLinear, p + "q", {"x"}, {"q0"}, {L(i, "q.w")}, {}});
    b.Add({OpKind::kLinear, p + "k", {"x"}, {"k0"}, {L(i, "k.w")}, {}});
    b.Add({OpKind::kLinear, p + "v", {"x"}, {"v"}, {L(i, "v.w")}, {}});
    b.Add({OpKind::kQkNorm,
           p + "q_norm",
           {"q0"},
           {"q1"},
           {L(i, "q_norm.w")},
           {{"head_dim", hd}, {"eps", eps_}}});
    b.Add({OpKind::kQkNorm,
           p + "k_norm",
           {"k0"},
           {"k1"},
           {L(i, "k_norm.w")},
           {{"head_dim", hd}, {"eps", eps_}}});
    b.Add({OpKind::kRope,
           p + "q_rope",
           {"q1"},
           {"q"},
           {},
           {{"head_dim", hd}, {"theta", rope_theta_}}});
    b.Add({OpKind::kRope,
           p + "k_rope",
           {"k1"},
           {"k"},
           {},
           {{"head_dim", hd}, {"theta", rope_theta_}}});
    b.Add({OpKind::kAttention,
           p + "attn",
           {"q", "k", "v"},
           {"ctx"},
           {},
           {{"heads", double(heads_)},
            {"kv_heads", double(kv_heads_)},
            {"head_dim", hd},
            {"causal", 1},
            {"max_context", double(max_context_)}}});
    b.Add({OpKind::kLinear, p + "o", {"ctx", "h"}, {"r1"}, {L(i, "o.w")}, {}});
    b.Add({OpKind::kRmsNorm,
           p + "ffn_norm",
           {"r1"},
           {"x2"},
           {L(i, "ffn_norm.w")},
           {{"eps", eps_}}});
    b.Add(
        {OpKind::kLinear, p + "gate", {"x2"}, {"gate"}, {L(i, "gate.w")}, {}});
    b.Add({OpKind::kLinear, p + "up", {"x2"}, {"up"}, {L(i, "up.w")}, {}});
    b.Add({OpKind::kSwiGlu, p + "swiglu", {"gate", "up"}, {"act"}, {}, {}});
    b.Add({OpKind::kLinear,
           p + "down",
           {"act", "r1"},
           {"h"},
           {L(i, "down.w")},
           {}});
    for (std::size_t k = 0; k < taps_.size(); ++k)
      if (taps_[k] == i) {
        b.Add({OpKind::kPool, p + "tap", {"h"}, {"tap" + std::to_string(k)},
               {}, {{"mode", 4}}});
        b.Output("tap" + std::to_string(k));
      }
  }
  if (tap_rows_) {  // raw hidden state of the last layer run, every row
    if (!taps_.empty())
      return true;  // the snapshots are the outputs
    b.Add({OpKind::kPool, "rows", {"h"}, {OutputBuffer()}, {}, {{"mode", 4}}});
    b.Output(OutputBuffer());
    return true;
  }
  b.Add({OpKind::kRmsNorm,
         "out_norm",
         {"h"},
         {"hn"},
         {"out_norm.w"},
         {{"eps", eps_}}});
  if (max_context_ != 0) {  // decoder: the last row stays on the device, LM
                            // head, logits to the host
    b.Add({OpKind::kPool, "last_row", {"hn"}, {"hl"}, {}, {{"mode", 3}}});
    b.Add({OpKind::kLinear, "lm_head", {"hl"}, {"lgt"}, {"lm.w", "lm.b"}, {}});
    b.Add({OpKind::kArgmax, "sample", {"lgt"}, {"token"}, {}, {}});
    b.Output("token");
    if (topk_) {
      b.Add(
          {OpKind::kArgmax, "sample_topk", {"lgt"}, {"top"}, {}, {{"k", 64}}});
      b.Output("top");
    }
    b.Add({OpKind::kPool, "logits", {"lgt"}, {"logits"}, {}, {{"mode", 0}}});
    b.Output("logits");
    return true;
  }
  std::string tail = "hn";
  if (reranker_) {
    b.Add({OpKind::kLinear, "head", {"hn"}, {"lg"}, {"head.w"}, {}});
    b.Add({OpKind::kSigmoid, "head_sigmoid", {"lg"}, {"sg"}, {}, {}});
    tail = "sg";
  }
  b.Add({OpKind::kPool, "pool", {tail}, {OutputBuffer()}, {}, {{"mode", 2}}});
  b.Output(OutputBuffer());
  return true;
}

}  // namespace mbufo::core::npu::engine