// The Hy4 Flash trunk's GGUF metadata: what the model is, and which of its
// layers this engine runs.

#include "runtime/hy4_config.hpp"

#include <algorithm>
#include <charconv>
#include <cstring>
#include <string>
#include <string_view>
#include <variant>

#include "exl3/pack.hpp"

namespace mbufo::models::hy4_flash {

namespace {

constexpr const char* kArch = "hy_v4_flash";

std::string Key(const char* suffix) {
  return std::string(kArch) + "." + suffix;
}

// Metadata arrays as doubles, whatever their element type.
std::vector<double> MetaArray(const core::GgufReader& r,
                              const std::string& key) {
  std::vector<double> out;
  const auto* v = r.FindMetadata(key);
  if (!v)
    return out;
  std::visit(
      [&](const auto& x) {
        using T = std::decay_t<decltype(x)>;
        if constexpr (std::is_same_v<T, std::vector<std::uint64_t>> ||
                      std::is_same_v<T, std::vector<std::int64_t>> ||
                      std::is_same_v<T, std::vector<double>>) {
          for (const auto e : x)
            out.push_back(static_cast<double>(e));
        } else if constexpr (std::is_same_v<T, std::uint64_t> ||
                             std::is_same_v<T, std::int64_t> ||
                             std::is_same_v<T, double>) {
          out.push_back(static_cast<double>(x));
        } else if constexpr (std::is_same_v<T, bool>) {
          out.push_back(x ? 1.0 : 0.0);
        }
      },
      v->value);
  return out;
}

// Exact integer arrays (the Engram multipliers exceed double precision).
std::vector<std::uint64_t> MetaU64Array(const core::GgufReader& r,
                                        const std::string& key) {
  std::vector<std::uint64_t> out;
  const auto* v = r.FindMetadata(key);
  if (!v)
    return out;
  if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&v->value))
    return *u;
  if (const auto* s = std::get_if<std::vector<std::int64_t>>(&v->value)) {
    for (const auto e : *s)
      out.push_back(static_cast<std::uint64_t>(e));
  }
  return out;
}

double MetaScalar(const core::GgufReader& r, const std::string& key,
                  double fallback) {
  const auto a = MetaArray(r, key);
  return a.empty() ? fallback : a[0];
}

}  // namespace

int Config::EngramIndex(std::uint32_t layer) const {
  for (std::size_t e = 0; e < engram_layers.size(); ++e) {
    if (engram_layers[e] == layer)
      return static_cast<int>(e);
  }
  return -1;
}

bool ReadConfig(const core::GgufReader& r, Config* c, std::string* error) {
  if (r.GetMetadataString("general.architecture").value_or("") != kArch) {
    if (error)
      *error = "not an hy_v4_flash GGUF";
    return false;
  }
  const std::uint32_t blocks =
      static_cast<std::uint32_t>(MetaScalar(r, Key("block_count"), 0));
  c->n_nextn =
      static_cast<std::uint32_t>(MetaScalar(r, Key("nextn_predict_layers"), 0));
  if (c->n_nextn >= blocks) {
    if (error)
      *error = "block_count holds no backbone layers";
    return false;
  }
  c->n_layer = blocks - c->n_nextn;
  c->n_embd =
      static_cast<std::uint32_t>(MetaScalar(r, Key("embedding_length"), 0));
  c->n_vocab = static_cast<std::uint32_t>(MetaScalar(r, Key("vocab_size"), 0));
  c->n_ff_dense =
      static_cast<std::uint32_t>(MetaScalar(r, Key("feed_forward_length"), 0));
  c->n_dense_lead = static_cast<std::uint32_t>(
      MetaScalar(r, Key("leading_dense_block_count"), 0));
  c->q_lora = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.q_lora_rank"), 0));
  c->kv_lora = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.kv_lora_rank"), 0));
  c->head_k = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.key_length_mla"), 0));
  c->head_v = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.value_length_mla"), 0));
  c->n_rot =
      static_cast<std::uint32_t>(MetaScalar(r, Key("rope.dimension_count"), 0));
  c->rope_base =
      static_cast<float>(MetaScalar(r, Key("rope.freq_base"), 10000.0));
  c->rope_base_swa =
      static_cast<float>(MetaScalar(r, Key("rope.freq_base_swa"), 10000.0));
  c->swa_window = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.sliding_window"), 0));
  c->rms_eps = static_cast<float>(
      MetaScalar(r, Key("attention.layer_norm_rms_epsilon"), 1e-5));
  c->n_expert =
      static_cast<std::uint32_t>(MetaScalar(r, Key("expert_count"), 0));
  c->n_expert_used =
      static_cast<std::uint32_t>(MetaScalar(r, Key("expert_used_count"), 0));
  c->n_ff_exp = static_cast<std::uint32_t>(
      MetaScalar(r, Key("expert_feed_forward_length"), 0));
  c->n_latent =
      static_cast<std::uint32_t>(MetaScalar(r, Key("expert_latent_length"), 0));
  c->expert_scale =
      static_cast<float>(MetaScalar(r, Key("expert_weights_scale"), 1.0));
  c->expert_norm = MetaScalar(r, Key("expert_weights_norm"), 1.0) != 0.0;
  c->hc = static_cast<std::uint32_t>(
      MetaScalar(r, Key("hyper_connection.count"), 0));
  c->hc_eps =
      static_cast<float>(MetaScalar(r, Key("hyper_connection.epsilon"), 1e-6));
  c->hc_magnitude =
      static_cast<float>(MetaScalar(r, Key("hyper_connection.magnitude"), 1.0));
  c->idx_heads = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.indexer.head_count"), 0));
  c->idx_dim = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.indexer.key_length"), 0));
  c->idx_top_k = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.indexer.top_k"), 0));
  c->kpool = static_cast<std::uint32_t>(
      MetaScalar(r, Key("attention.indexer.kpool"), 0));

  if (MetaScalar(r, Key("expert_gating_func"), 0) != 2.0) {
    if (error)
      *error = "unsupported expert gating function (expected sigmoid)";
    return false;
  }
  if (!MetaScalar(r, Key("attention.indexer.kpool_select_tail"), 0)) {
    if (error)
      *error = "unsupported indexer: kpool_select_tail must be set";
    return false;
  }

  // A trunk with draft layers records them in block_count. Its per-layer
  // arrays either describe them too, so the backbone is the leading entries,
  // or already hold one entry per backbone layer.
  std::vector<double> heads = MetaArray(r, Key("attention.head_count"));
  std::vector<double> swa =
      MetaArray(r, Key("attention.sliding_window_pattern"));
  std::vector<double> idx = MetaArray(r, Key("attention.indexer.types"));
  std::vector<double> clamp = MetaArray(r, Key("swiglu_clamp_exp"));
  const auto backbone = [&](const char* key, const std::vector<double>& v) {
    if (v.size() == c->n_layer || v.size() == blocks)
      return true;
    if (error)
      *error = "per-layer metadata " + Key(key) + " has " +
               std::to_string(v.size()) +
               " entries, not one per backbone layer";
    return false;
  };
  if (!backbone("attention.head_count", heads) ||
      !backbone("attention.sliding_window_pattern", swa) ||
      !backbone("attention.indexer.types", idx) ||
      !backbone("swiglu_clamp_exp", clamp)) {
    return false;
  }
  heads.resize(c->n_layer);
  swa.resize(c->n_layer);
  idx.resize(c->n_layer);
  clamp.resize(c->n_layer);
  for (std::uint32_t i = 0; i < c->n_layer; ++i) {
    c->n_head.push_back(static_cast<std::uint32_t>(heads[i]));
    c->is_swa.push_back(swa[i] != 0.0);
    c->has_indexer.push_back(idx[i] != 0.0);
    c->swiglu_clamp.push_back(static_cast<float>(clamp[i]));
  }

  for (const double l : MetaArray(r, Key("ple.layers"))) {
    c->engram_layers.push_back(static_cast<std::uint32_t>(l));
  }
  c->engram_ngram =
      static_cast<std::uint32_t>(MetaScalar(r, Key("ple.ngram_size"), 0));
  c->engram_heads_per_ngram =
      static_cast<std::uint32_t>(MetaScalar(r, Key("ple.heads_per_ngram"), 0));
  c->engram_dim = static_cast<std::uint32_t>(
      MetaScalar(r, Key("embedding_length_per_layer_input"), 0));
  c->engram_mult = MetaU64Array(r, Key("ple.layer_multipliers"));
  for (const auto v : MetaU64Array(r, Key("ple.head_offsets"))) {
    c->engram_offsets.push_back(static_cast<std::uint32_t>(v));
  }
  for (const auto v : MetaU64Array(r, Key("ple.head_vocab_sizes"))) {
    c->engram_primes.push_back(static_cast<std::uint32_t>(v));
  }
  for (const auto v : MetaU64Array(r, Key("engram.token_map"))) {
    c->engram_token_map.push_back(static_cast<std::int64_t>(v));
  }
  c->engram_pad =
      static_cast<std::uint32_t>(MetaScalar(r, Key("engram.pad_token_id"), 0));
  const std::size_t n_e = c->engram_layers.size();
  if (n_e > 0 && (c->engram_mult.size() != n_e * c->engram_ngram ||
                  c->engram_primes.size() != n_e * c->EngramCols() ||
                  c->engram_offsets.size() != n_e * c->EngramCols() ||
                  c->engram_pad >= c->engram_token_map.size())) {
    if (error)
      *error = "inconsistent Engram metadata";
    return false;
  }
  for (const std::uint32_t l : c->engram_layers) {
    if (l >= c->n_layer) {
      if (error)
        *error = "Engram layer outside the backbone";
      return false;
    }
  }
  if (c->n_layer == 0 || c->n_embd == 0 || c->hc == 0 || c->kv_lora == 0 ||
      c->n_rot == 0) {
    if (error)
      *error = "missing model dimensions";
    return false;
  }
  return true;
}

bool BackboneTensor(std::string_view name, const Config& c) {
  constexpr std::string_view prefix = "blk.";
  if (!name.starts_with(prefix))
    return true;  // an embedding, a head, a norm
  const char* const first = name.data() + prefix.size();
  const char* const last = name.data() + name.size();
  std::uint64_t index = 0;
  const auto parsed = std::from_chars(first, last, index);
  if (parsed.ec != std::errc{} || parsed.ptr == first || parsed.ptr >= last ||
      *parsed.ptr != '.')
    return true;  // not a layer tensor
  return index < c.n_layer;
}

bool ReadConfigFromExl3(const exl3::Pack& pack, Config* c, std::string* error) {
  const auto& root = pack.Config();
  if (root.member_str("model_type") != kArch) {
    if (error)
      *error = "not an hy_v4_flash EXL3 checkpoint";
    return false;
  }
  const auto& tc = pack.TextConfig();
  c->n_layer = static_cast<std::uint32_t>(tc.member_size("num_hidden_layers"));
  c->n_nextn = 0;
  c->n_embd = static_cast<std::uint32_t>(tc.member_size("hidden_size"));
  c->n_vocab = static_cast<std::uint32_t>(tc.member_size("vocab_size"));
  c->n_ff_dense =
      static_cast<std::uint32_t>(tc.member_size("intermediate_size"));
  c->n_dense_lead =
      static_cast<std::uint32_t>(tc.member_size("first_k_dense_replace"));
  c->q_lora = static_cast<std::uint32_t>(tc.member_size("q_lora_rank"));
  c->kv_lora = static_cast<std::uint32_t>(tc.member_size("kv_lora_rank"));
  c->head_k = static_cast<std::uint32_t>(tc.member_size("qk_head_dim"));
  c->head_v = static_cast<std::uint32_t>(tc.member_size("v_head_dim"));
  c->n_rot = static_cast<std::uint32_t>(tc.member_size("qk_rope_head_dim"));
  c->swa_window = static_cast<std::uint32_t>(tc.member_size("sliding_window"));
  c->rms_eps = static_cast<float>(tc.member_double("rms_norm_eps"));
  if (c->rms_eps <= 0.0f)
    c->rms_eps = 1e-5f;

  // RoPE bases from rope_parameters.
  c->rope_base = 10000000.0f;
  c->rope_base_swa = 10000.0f;
  if (const auto* rp = tc.find("rope_parameters"); rp && rp->is_object()) {
    if (const auto* sp = rp->find("deepseek_sparse_attention");
        sp && sp->is_object()) {
      const double theta = sp->member_double("rope_theta");
      if (theta > 0.0)
        c->rope_base = static_cast<float>(theta);
    } else if (const auto* sp2 = rp->find("sparse_attention");
               sp2 && sp2->is_object()) {
      const double theta = sp2->member_double("rope_theta");
      if (theta > 0.0)
        c->rope_base = static_cast<float>(theta);
    }
    if (const auto* sw = rp->find("sliding_attention"); sw && sw->is_object()) {
      const double theta = sw->member_double("rope_theta");
      if (theta > 0.0)
        c->rope_base_swa = static_cast<float>(theta);
    }
  }

  // MoE
  c->n_expert = static_cast<std::uint32_t>(tc.member_size("n_routed_experts"));
  c->n_expert_used =
      static_cast<std::uint32_t>(tc.member_size("num_experts_per_tok"));
  c->n_ff_exp =
      static_cast<std::uint32_t>(tc.member_size("moe_intermediate_size"));
  c->n_latent =
      static_cast<std::uint32_t>(tc.member_size("routed_expert_hidden_size"));
  c->expert_scale =
      static_cast<float>(tc.member_double("routed_scaling_factor"));
  if (c->expert_scale == 0.0f)
    c->expert_scale = 1.0f;
  c->expert_norm = true;
  if (const auto* ntp = tc.find("norm_topk_prob"); ntp && ntp->is_bool()) {
    c->expert_norm = ntp->as_bool();
  }

  // Hyper-connections
  c->hc = static_cast<std::uint32_t>(tc.member_size("hc_mult"));
  c->hc_eps = static_cast<float>(tc.member_double("hc_eps"));
  if (c->hc_eps <= 0.0f)
    c->hc_eps = 1e-6f;
  c->hc_magnitude = static_cast<float>(tc.member_double("hc_magnitude"));
  if (c->hc_magnitude == 0.0f)
    c->hc_magnitude = 1.0f;

  // Indexer
  c->idx_heads = static_cast<std::uint32_t>(tc.member_size("index_n_heads"));
  c->idx_dim = static_cast<std::uint32_t>(tc.member_size("index_head_dim"));
  c->idx_top_k = static_cast<std::uint32_t>(tc.member_size("index_topk"));
  c->kpool = static_cast<std::uint32_t>(
      tc.member_size("compressed_indexer_compress_ratio"));
  if (c->kpool == 0)
    c->kpool = 4;

  // Per-layer arrays from layer_types / swa_pattern.
  const std::uint32_t n_head_sparse =
      static_cast<std::uint32_t>(tc.member_size("num_attention_heads"));
  const std::uint32_t n_head_swa =
      static_cast<std::uint32_t>(tc.member_size("swa_num_attention_heads"));
  const float swiglu_limit =
      static_cast<float>(tc.member_double("swiglu_limit"));
  const auto* lt = tc.find("layer_types");
  if (!lt || !lt->is_array() || lt->size() < c->n_layer) {
    if (error)
      *error = "EXL3 config missing layer_types";
    return false;
  }
  c->n_head.clear();
  c->is_swa.clear();
  c->has_indexer.clear();
  c->swiglu_clamp.clear();
  for (std::uint32_t i = 0; i < c->n_layer; ++i) {
    const std::string& t = lt->items()[i].str();
    const bool swa = (t == "sliding_attention");
    c->is_swa.push_back(swa);
    c->n_head.push_back(swa ? n_head_swa : n_head_sparse);
    c->has_indexer.push_back(!swa);
    c->swiglu_clamp.push_back(swiglu_limit);
  }

  // Engram metadata from config.json + ngram_embedding.safetensors +
  // lookup_table.
  c->engram_layers.clear();
  if (const auto* el = tc.find("engram_layer_ids"); el && el->is_array()) {
    for (const auto& item : el->items()) {
      const std::uint32_t lid1 = static_cast<std::uint32_t>(item.as_size());
      if (lid1 == 0 || lid1 > c->n_layer) {
        if (error)
          *error = "engram_layer_ids out of range";
        return false;
      }
      c->engram_layers.push_back(lid1 - 1);
    }
    std::sort(c->engram_layers.begin(), c->engram_layers.end());
  }
  if (!c->engram_layers.empty()) {
    c->engram_ngram =
        static_cast<std::uint32_t>(tc.member_size("engram_max_ngram_size"));
    c->engram_heads_per_ngram =
        static_cast<std::uint32_t>(tc.member_size("engram_n_head_per_ngram"));
    const std::uint32_t emb_per_ngram =
        static_cast<std::uint32_t>(tc.member_size("engram_n_embed_per_ngram"));
    c->engram_dim = c->engram_heads_per_ngram > 0
                        ? emb_per_ngram / c->engram_heads_per_ngram
                        : 0;
    c->engram_pad = static_cast<std::uint32_t>(tc.member_size("engram_pad_id"));
    if (c->engram_ngram < 2 || c->engram_heads_per_ngram == 0 ||
        c->engram_dim == 0 ||
        c->engram_dim * c->engram_heads_per_ngram != emb_per_ngram) {
      if (error) {
        *error = "config.json has incomplete Engram dimensions";
      }
      return false;
    }
    const std::uint32_t cols = c->EngramCols();

    // Read per-layer multipliers, primes and offsets from
    // ngram_embedding.safetensors.
    c->engram_mult.clear();
    c->engram_primes.clear();
    c->engram_offsets.clear();
    std::uint32_t base = 0;
    for (const std::uint32_t il : c->engram_layers) {
      const std::string pfx = "model.layers." + std::to_string(il) +
                              ".engram_layer.multi_head_embedding.embedding.";
      const auto* mult_t = pack.Find(pfx + "layer_multipliers");
      const auto* sizes_t = pack.Find(pfx + "head_vocab_sizes");
      if (!mult_t || !sizes_t || mult_t->dtype != exl3::DType::kI64 ||
          sizes_t->dtype != exl3::DType::kI64 ||
          mult_t->Elements() != c->engram_ngram ||
          sizes_t->Elements() != cols) {
        if (error)
          *error = "EXL3 pack missing Engram hash metadata for layer " +
                   std::to_string(il);
        return false;
      }
      const auto* mult_p = static_cast<const std::int64_t*>(mult_t->data);
      for (std::uint32_t j = 0; j < c->engram_ngram; ++j)
        c->engram_mult.push_back(static_cast<std::uint64_t>(mult_p[j]));
      const auto* sizes_p = static_cast<const std::int64_t*>(sizes_t->data);
      for (std::uint32_t j = 0; j < cols; ++j) {
        const auto p = static_cast<std::uint32_t>(sizes_p[j]);
        c->engram_offsets.push_back(base);
        c->engram_primes.push_back(p);
        base += p;
      }
    }

    // Token map from the first Engram layer's lookup_table tensor.
    const std::string map_name = "model.layers." +
                                 std::to_string(c->engram_layers[0]) +
                                 ".engram_layer.lookup_table";
    const auto* map_t = pack.Find(map_name);
    if (!map_t || map_t->Elements() < c->n_vocab) {
      if (error)
        *error = "EXL3 pack missing " + map_name;
      return false;
    }
    c->engram_token_map.resize(c->n_vocab);
    if (map_t->dtype == exl3::DType::kI32) {
      const auto* p = static_cast<const std::int32_t*>(map_t->data);
      for (std::uint32_t i = 0; i < c->n_vocab; ++i)
        c->engram_token_map[i] = static_cast<std::int64_t>(p[i]);
    } else if (map_t->dtype == exl3::DType::kI64) {
      const auto* p = static_cast<const std::int64_t*>(map_t->data);
      for (std::uint32_t i = 0; i < c->n_vocab; ++i)
        c->engram_token_map[i] = p[i];
    } else {
      if (error)
        *error = "EXL3 lookup_table has unsupported dtype";
      return false;
    }
    if (c->engram_pad >= c->engram_token_map.size()) {
      if (error)
        *error = "EXL3 engram_pad out of range";
      return false;
    }
  }

  if (c->n_layer == 0 || c->n_embd == 0 || c->hc == 0 || c->kv_lora == 0 ||
      c->n_rot == 0) {
    if (error)
      *error = "EXL3 config missing model dimensions";
    return false;
  }
  return true;
}

}  // namespace mbufo::models::hy4_flash
