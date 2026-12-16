#include "src/models/lfm3/config.hpp"

#include <cmath>
#include <string>
#include <variant>

namespace mbufo::models::lfm3 {
namespace {

constexpr std::string_view kArchitecture = "lfm3";

struct Reader {
  const core::GgufReader& gguf;
  std::string* error;
  bool ok{true};

  void Fail(std::string message) {
    if (ok && error != nullptr) {
      *error = std::move(message);
    }
    ok = false;
  }

  std::uint32_t U32(std::string_view key, bool required = true,
                    std::uint32_t fallback = 0) {
    const auto value = gguf.GetMetadataUint32(key);
    if (value.has_value()) {
      return *value;
    }
    if (required || gguf.FindMetadata(key) != nullptr) {
      Fail("missing or invalid GGUF integer " + std::string(key));
    }
    return fallback;
  }

  float F32(std::string_view key, float fallback) {
    const auto value = gguf.GetMetadataFloat32(key);
    if (!value || !std::isfinite(*value)) {
      Fail("missing or invalid GGUF float " + std::string(key));
      return fallback;
    }
    return *value;
  }

  bool Bool(std::string_view key, bool fallback) {
    const auto* meta = gguf.FindMetadata(key);
    if (meta == nullptr) {
      return fallback;
    }
    if (const auto* b = std::get_if<bool>(&meta->value)) {
      return *b;
    }
    Fail("GGUF value must be bool: " + std::string(key));
    return fallback;
  }

  std::vector<std::string> StringArray(std::string_view key) {
    const auto* meta = gguf.FindMetadata(key);
    std::vector<std::string> out;
    if (meta == nullptr) {
      Fail("missing GGUF array " + std::string(key));
      return out;
    }
    if (const auto* arr =
            std::get_if<std::vector<std::string_view>>(&meta->value)) {
      out.assign(arr->begin(), arr->end());
      return out;
    }
    Fail("GGUF array must contain strings: " + std::string(key));
    return out;
  }
};

}  // namespace

std::optional<Config> Config::FromGguf(const core::GgufReader& gguf,
                                       std::string* error_msg) {
  Reader r{gguf, error_msg};
  if (gguf.GetMetadataString("general.architecture") != kArchitecture) {
    r.Fail("GGUF architecture is not lfm3");
    return std::nullopt;
  }

  Config c;
  const std::string_view p = "lfm3.";
  auto key = [&](std::string_view suffix) {
    return std::string(p) + std::string(suffix);
  };

  c.num_layers = r.U32(key("block_count"));
  c.hidden_size = r.U32(key("embedding_length"));
  c.intermediate_size = r.U32(key("feed_forward_length"));
  c.context_length = r.U32(key("context_length"));
  c.rms_eps = r.F32(key("attention.layer_norm_rms_epsilon"), 1e-5F);
  c.num_heads = r.U32(key("attention.head_count"));
  c.num_kv_heads = r.U32(key("attention.head_count_kv"));
  c.head_dim = r.U32(key("head_dim"), false, 0);
  c.sandwich_norm = r.Bool(key("sandwich_norm"), true);
  c.sliding_window = r.U32(key("sliding_window"));
  c.conv_kernel = r.U32(key("conv_kernel"), false, 7);
  c.rope_theta_full = r.F32(key("rope.full_theta"), 1e6F);
  c.rope_partial_full = r.F32(key("rope.full_partial"), 0.5F);
  c.rope_theta_sliding = r.F32(key("rope.sliding_theta"), 1e4F);

  if (c.head_dim == 0 && c.num_heads > 0) {
    c.head_dim = c.hidden_size / c.num_heads;
  }

  const auto kinds = r.StringArray(key("layer_types"));
  if (kinds.size() != c.num_layers) {
    r.Fail("lfm3.layer_types must have one entry per layer");
  } else {
    c.layer_kinds.reserve(kinds.size());
    for (const auto& kind : kinds) {
      if (kind == "conv") {
        c.layer_kinds.push_back(LayerKind::kConv);
      } else if (kind == "full_attention") {
        c.layer_kinds.push_back(LayerKind::kFullAttention);
      } else if (kind == "sliding_attention") {
        c.layer_kinds.push_back(LayerKind::kSlidingAttention);
      } else {
        r.Fail("unknown lfm3 layer type: " + kind);
        break;
      }
    }
  }

  const auto* embd = gguf.FindTensor("token_embd.weight");
  if (embd == nullptr || embd->dimensions.size() < 2 ||
      embd->dimensions[0] != c.hidden_size) {
    r.Fail("token_embd.weight shape does not match lfm3.embedding_length");
    return std::nullopt;
  }
  c.vocab_size = static_cast<std::uint32_t>(embd->dimensions[1]);

  if (c.num_layers == 0 || c.hidden_size == 0 || c.num_heads == 0 ||
      c.num_kv_heads == 0 || c.head_dim == 0 || c.vocab_size == 0 ||
      c.intermediate_size == 0 || c.context_length == 0) {
    r.Fail("lfm3 artifact is missing required dimensions");
  }
  if ((c.hidden_size % c.num_heads) != 0 ||
      (c.hidden_size / c.num_heads) != c.head_dim ||
      (c.num_heads % c.num_kv_heads) != 0) {
    r.Fail("lfm3 artifact has inconsistent dimensions");
  }
  if (c.rope_partial_full <= 0.0F || c.rope_partial_full > 1.0F ||
      c.rope_theta_full <= 0.0F || c.rope_theta_sliding <= 0.0F) {
    r.Fail("lfm3 artifact has invalid RoPE parameters");
  }
  if (c.conv_kernel == 0) {
    r.Fail("lfm3 artifact has an invalid conv kernel size");
  }
  if (!r.ok) {
    return std::nullopt;
  }
  return c;
}

}  // namespace mbufo::models::lfm3
