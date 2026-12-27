#include "src/models/flint/config.hpp"

#include <variant>

namespace mbufo::models::flint {
namespace {

bool Refuse(std::string* error_msg, const std::string& msg) {
  if (error_msg != nullptr) *error_msg = msg;
  return false;
}

std::vector<bool> ReadBoolArray(const core::GgufReader& gguf, const char* key) {
  std::vector<bool> out;
  const auto* meta = gguf.FindMetadata(key);
  if (meta == nullptr) return out;
  if (const auto* u64s = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    out.reserve(u64s->size());
    for (auto v : *u64s) out.push_back(v != 0);
  } else if (const auto* i64s = std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    out.reserve(i64s->size());
    for (auto v : *i64s) out.push_back(v != 0);
  }
  return out;
}

std::vector<std::int32_t> ReadI32Array(const core::GgufReader& gguf, const char* key) {
  std::vector<std::int32_t> out;
  const auto* meta = gguf.FindMetadata(key);
  if (meta == nullptr) return out;
  if (const auto* u64s = std::get_if<std::vector<std::uint64_t>>(&meta->value)) {
    out.reserve(u64s->size());
    for (auto v : *u64s) out.push_back(static_cast<std::int32_t>(v));
  } else if (const auto* i64s = std::get_if<std::vector<std::int64_t>>(&meta->value)) {
    out.reserve(i64s->size());
    for (auto v : *i64s) out.push_back(static_cast<std::int32_t>(v));
  }
  return out;
}

}  // namespace

std::optional<FlintConfig> FlintConfig::FromGguf(const core::GgufReader& gguf,
                                                 std::string* error_msg) {
  if (gguf.GetMetadataString("general.architecture") != "flint") {
    Refuse(error_msg, "flint: expected general.architecture == 'flint'");
    return std::nullopt;
  }

  FlintConfig cfg;
  cfg.model_name =
      std::string(gguf.GetMetadataString("general.name").value_or("Flint-v1.1"));

  auto req_u32 = [&](const char* key, std::uint32_t* out) -> bool {
    auto v = gguf.GetMetadataUint32(key);
    if (!v) return Refuse(error_msg, std::string("flint: missing ") + key);
    *out = *v;
    return true;
  };

  if (!req_u32("flint.block_count", &cfg.num_layers) ||
      !req_u32("flint.embedding_length", &cfg.hidden_size) ||
      !req_u32("flint.attention.head_count", &cfg.num_q_heads) ||
      !req_u32("flint.attention.head_count_kv", &cfg.num_kv_heads) ||
      !req_u32("flint.attention.key_length", &cfg.head_dim)) {
    return std::nullopt;
  }

  if (const auto* emb = gguf.FindTensor("token_embd.weight");
      emb != nullptr && emb->dimensions.size() >= 2) {
    cfg.vocab_size = static_cast<std::uint32_t>(emb->dimensions[1]);
  }
  cfg.vocab_size = gguf.GetMetadataUint32("flint.vocab_size").value_or(cfg.vocab_size);
  cfg.intermediate_size =
      gguf.GetMetadataUint32("flint.feed_forward_length").value_or(6144);
  cfg.context_length =
      gguf.GetMetadataUint32("flint.context_length").value_or(262144);
  cfg.sliding_window =
      gguf.GetMetadataUint32("flint.attention.sliding_window").value_or(513);
  cfg.rms_norm_eps =
      gguf.GetMetadataFloat32("flint.attention.layer_norm_rms_epsilon").value_or(1e-6F);
  cfg.rope_theta =
      gguf.GetMetadataFloat32("flint.rope.freq_base").value_or(10000.0F);

  cfg.leading_dense_blocks =
      gguf.GetMetadataUint32("flint.leading_dense_block_count").value_or(2);
  cfg.expert_count = gguf.GetMetadataUint32("flint.expert_count").value_or(256);
  cfg.expert_used_count =
      gguf.GetMetadataUint32("flint.expert_used_count").value_or(6);
  cfg.expert_ffn_size =
      gguf.GetMetadataUint32("flint.expert_feed_forward_length").value_or(512);
  cfg.shared_expert_ffn_size =
      gguf.GetMetadataUint32("flint.expert_shared_feed_forward_length")
          .value_or(cfg.expert_ffn_size *
                    gguf.GetMetadataUint32("flint.expert_shared_count").value_or(2));
  cfg.expert_weights_norm =
      gguf.GetMetadataBool("flint.expert_weights_norm").value_or(true);
  cfg.expert_weights_scale =
      gguf.GetMetadataFloat32("flint.expert_weights_scale").value_or(1.0F);
  cfg.expert_gating_func =
      gguf.GetMetadataUint32("flint.expert_gating_func").value_or(2);

  cfg.is_swa_layer = ReadBoolArray(gguf, "flint.attention.sliding_window_pattern");
  if (cfg.is_swa_layer.size() != cfg.num_layers) {
    Refuse(error_msg,
           "flint: missing or mismatched flint.attention.sliding_window_pattern");
    return std::nullopt;
  }

  cfg.has_rope_layer = ReadBoolArray(gguf, "flint.attention.rope_pattern");
  if (cfg.has_rope_layer.size() != cfg.num_layers) {
    // Fallback: SWA layers carry RoPE, full-attention layers are NoPE.
    cfg.has_rope_layer = cfg.is_swa_layer;
  }

  cfg.eog_token_ids = ReadI32Array(gguf, "tokenizer.ggml.eog_token_ids");
  if (cfg.eog_token_ids.empty()) {
    if (const auto eos = gguf.GetMetadataUint32("tokenizer.ggml.eos_token_id")) {
      cfg.eog_token_ids.push_back(static_cast<std::int32_t>(*eos));
    }
  }

  return cfg;
}

}  // namespace mbufo::models::flint
