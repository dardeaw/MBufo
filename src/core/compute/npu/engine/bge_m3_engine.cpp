#include "src/core/compute/npu/engine/bge_m3_engine.hpp"

namespace mbufo::core::npu::engine {
namespace {
std::string L(std::size_t i, const char* s) {
  return "L" + std::to_string(i) + "." + s;
}
}  // namespace

bool BgeM3Engine::Source::Find(std::string_view name, WeightView* out) const {
  const auto it = table.find(name);
  if (it == table.end())
    return false;
  *out = it->second;
  return true;
}

BgeM3Engine::BgeM3Engine(INpuRuntime* runtime, const NpuOpLibrary* library,
                         const models::bge_m3::BgeM3F32Weights* weights,
                         PlacementPolicy policy)
    : NpuEncoderEngine(runtime, library, policy), w_(weights) {
  const auto& cfg = w_->config;
  const std::size_t H = cfg.hidden_size, F = cfg.intermediate_size;
  auto put = [&](const std::string& n, const std::vector<float>& v,
                 std::size_t r, std::size_t c) {
    source_.table[n] = WeightView{v.data(), r, c};
  };
  put("tok", w_->token_embd, cfg.vocab_size, H);
  put("pos", w_->position_embd, w_->position_rows, H);
  put("type", w_->token_types, 1, H);
  put("emb_ln.w", w_->emb_norm_w, 1, H);
  put("emb_ln.b", w_->emb_norm_b, 1, H);
  for (std::size_t i = 0; i < w_->layers.size(); ++i) {
    const auto& l = w_->layers[i];
    put(L(i, "q.w"), l.q_w, H, H);
    put(L(i, "q.b"), l.q_b, 1, H);
    put(L(i, "k.w"), l.k_w, H, H);
    put(L(i, "k.b"), l.k_b, 1, H);
    put(L(i, "v.w"), l.v_w, H, H);
    put(L(i, "v.b"), l.v_b, 1, H);
    put(L(i, "o.w"), l.out_w, H, H);
    put(L(i, "o.b"), l.out_b, 1, H);
    put(L(i, "attn_ln.w"), l.attn_norm_w, 1, H);
    put(L(i, "attn_ln.b"), l.attn_norm_b, 1, H);
    put(L(i, "up.w"), l.up_w, F, H);
    put(L(i, "up.b"), l.up_b, 1, F);
    put(L(i, "down.w"), l.down_w, H, F);
    put(L(i, "down.b"), l.down_b, 1, H);
    put(L(i, "out_ln.w"), l.out_norm_w, 1, H);
    put(L(i, "out_ln.b"), l.out_norm_b, 1, H);
  }
}

ModelSpec BgeM3Engine::Describe() const {
  ModelSpec m;
  m.id = "bge-m3";
  m.family = EngineFamily::kEncoder;
  m.max_tokens = 2048;
  return m;
}

bool BgeM3Engine::WarmupInputs(WarmupRequest* out) const {
  out->ids.assign(48, 6U);
  return true;
}

bool BgeM3Engine::BuildProgram(ProgramBuilder& b, std::string* error) {
  const auto& cfg = w_->config;
  if (cfg.hidden_size == 0 || w_->layers.size() != cfg.num_layers ||
      cfg.num_attention_heads == 0) {
    if (error != nullptr)
      *error = "bge-m3: unsupported geometry";
    return false;
  }
  const double eps = cfg.layer_norm_eps;
  const double heads = static_cast<double>(cfg.num_attention_heads);
  const double hd =
      static_cast<double>(cfg.hidden_size / cfg.num_attention_heads);
  b.Input(InputBuffer());
  b.Add({OpKind::kEmbed,
         "embed",
         {InputBuffer()},
         {"h0"},
         {"tok", "pos", "type"},
         {}});
  b.Add({OpKind::kLayerNorm,
         "emb_ln",
         {"h0"},
         {"h"},
         {"emb_ln.w", "emb_ln.b"},
         {{"eps", eps}}});
  for (std::size_t i = 0; i < cfg.num_layers; ++i) {
    const std::string p = "L" + std::to_string(i) + ".";
    b.Add({OpKind::kLinear,
           p + "q",
           {"h"},
           {"q"},
           {L(i, "q.w"), L(i, "q.b")},
           {}});
    b.Add({OpKind::kLinear,
           p + "k",
           {"h"},
           {"k"},
           {L(i, "k.w"), L(i, "k.b")},
           {}});
    b.Add({OpKind::kLinear,
           p + "v",
           {"h"},
           {"v"},
           {L(i, "v.w"), L(i, "v.b")},
           {}});
    b.Add({OpKind::kAttention,
           p + "attn",
           {"q", "k", "v"},
           {"ctx"},
           {},
           {{"heads", heads},
            {"kv_heads", heads},
            {"head_dim", hd},
            {"causal", 0}}});
    // projection + bias + the residual (h), summed on the device
    b.Add({OpKind::kLinear,
           p + "o",
           {"ctx", "h"},
           {"r1"},
           {L(i, "o.w"), L(i, "o.b")},
           {}});
    b.Add({OpKind::kLayerNorm,
           p + "attn_ln",
           {"r1"},
           {"a"},
           {L(i, "attn_ln.w"), L(i, "attn_ln.b")},
           {{"eps", eps}}});
    b.Add({OpKind::kLinear,
           p + "up",
           {"a"},
           {"up"},
           {L(i, "up.w"), L(i, "up.b")},
           {}});
    b.Add({OpKind::kGelu, p + "gelu", {"up"}, {"upg"}, {}, {}});
    b.Add({OpKind::kLinear,
           p + "down",
           {"upg", "a"},
           {"r2"},
           {L(i, "down.w"), L(i, "down.b")},
           {}});
    b.Add({OpKind::kLayerNorm,
           p + "out_ln",
           {"r2"},
           {"h"},
           {L(i, "out_ln.w"), L(i, "out_ln.b")},
           {{"eps", eps}}});
  }
  b.Add({OpKind::kPool, "pool", {"h"}, {OutputBuffer()}, {}, {{"mode", 0}}});
  b.Output(OutputBuffer());
  return true;
}

}  // namespace mbufo::core::npu::engine
