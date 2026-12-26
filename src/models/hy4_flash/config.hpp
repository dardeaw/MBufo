#ifndef MBUFO_MODELS_HY4_FLASH_CONFIG_HPP_
#define MBUFO_MODELS_HY4_FLASH_CONFIG_HPP_

// Tencent Hy4-Flash / Hy4.1-Flash (hy_v4_flash) configuration.
// Derived from official config.json, generation_config.json, and chat_template.jinja,
// structured to match the MBufo OOP engine and speculative contracts.

#include <array>
#include <cstdint>
#include <string>

namespace mbufo::models::hy4_flash {

enum class KvMode : std::uint8_t {
  kF16,        ///< FP16 latent KV (MLA) + FP16 ring buffer (SWA)
  kBlockedQ8,  ///< Shared blocked-Q8 (34-byte blocks: 32 int8 + F16 scale)
  kK8V4,       ///< Asymmetric Q8 keys / 4-bit values (unrotated grid)
};

struct Hy4Config {
  // Backbone (42 layers: 1 dense + 41 sparse LatentMoE)
  std::uint32_t num_hidden_layers{42};
  std::uint32_t first_k_dense_replace{1};
  std::uint32_t hidden_size{3072};
  std::uint32_t intermediate_size{13824};
  std::uint32_t vocab_size{120832};
  std::uint32_t vocab_unpadded{120832};  // MaskPadding drops [vocab_unpadded, vocab_size)
  std::uint32_t max_position_embeddings{1048576};  // 1M native
  std::uint32_t default_context{131072};           // 128K serving default
  float rms_norm_eps{1e-5f};

  // MoE (LatentMoE, sigmoid router with expert bias)
  std::uint32_t n_routed_experts{512};
  std::uint32_t num_experts_per_tok{16};
  std::uint32_t n_shared_experts{1};
  std::uint32_t moe_intermediate_size{1536};
  float routed_scaling_factor{3.998f};
  bool moe_router_use_sigmoid{true};
  bool moe_router_enable_expert_bias{true};
  bool norm_topk_prob{true};

  // Hybrid Attention (1:3 sparse MLA : sliding-window)
  std::uint32_t num_attention_heads{32};
  std::uint32_t num_key_value_heads{32};
  std::uint32_t q_lora_rank{1024};
  std::uint32_t kv_lora_rank{512};
  std::uint32_t qk_nope_head_dim{192};
  std::uint32_t qk_rope_head_dim{64};
  std::uint32_t v_head_dim{256};
  bool gated_mla{true};
  bool qk_norm{true};
  bool learnable_sink{true};

  // Sliding-window attention (31 of 42 layers)
  std::uint32_t swa_num_attention_heads{64};
  std::uint32_t sliding_window{512};
  float swa_rope_theta{10000.0f};
  float dsa_rope_theta{10000000.0f};

  // Compressed Indexer (for 11 deepseek_sparse_attention layers)
  std::uint32_t index_n_heads{16};
  std::uint32_t index_head_dim{128};
  std::uint32_t index_topk{2048};
  std::uint32_t indexer_compress_ratio{4};
  std::uint32_t indexer_group_topk{512};

  // Identity Hyper-Connections (iHC)
  std::uint32_t hc_mult{4};
  float hc_magnitude{2.0f};
  float hc_eps{1e-6f};

  // Engram N-gram memory (read on demand from shard 2 / SSD)
  static constexpr std::array<std::uint32_t, 4> kEngramLayerIds{2, 12, 22, 32};
  std::uint32_t engram_max_ngram_size{3};
  std::uint32_t engram_n_head_per_ngram{8};
  std::uint32_t engram_n_embed_per_ngram{768};

  // Vision encoder (mmproj, SigLIP2-derived)
  std::uint32_t vision_layers{27};
  std::uint32_t vision_hidden_size{1152};
  std::uint32_t vision_heads{16};
  std::uint32_t vision_patch_size{16};
  std::uint32_t vision_spatial_merge{2};
  std::uint32_t vision_min_image_size{512};
  std::uint32_t vision_max_image_size{2048};
  std::uint32_t vision_max_tokens{4096};

  // Official sampling defaults (generation_config.json)
  std::int32_t bos_token_id{120000};
  std::int32_t eos_token_id{120025};
  std::int32_t pad_token_id{120002};
  float default_temperature{0.9f};
  float default_top_p{1.0f};
  std::int32_t default_top_k{-1};

  // KV Cache scheme
  KvMode kv_mode{KvMode::kBlockedQ8};

  // Returns true for the 11 deepseek_sparse_attention (MLA + indexer) layers.
  [[nodiscard]] static constexpr bool IsSparseMlaLayer(std::uint32_t layer) noexcept {
    // Matches swa_pattern == 0 in config.json
    return layer == 0 || layer == 1 || (layer >= 5 && (layer - 5) % 4 == 0);
  }
  [[nodiscard]] static constexpr bool IsEngramLayer(std::uint32_t layer) noexcept {
    for (std::uint32_t id : kEngramLayerIds) {
      if (id == layer) return true;
    }
    return false;
  }
};

// Canonical :opensource chat/tool/thinking dialect markers (chat_template.jinja).
struct Hy4Dialect {
  static constexpr const char* kStart = "<\xef\xbd\x9chy_start:opensource\xef\xbd\x9c>";
  static constexpr const char* kMiddle = "<\xef\xbd\x9chy_middle:opensource\xef\xbd\x9c>";
  static constexpr const char* kEnd = "<\xef\xbd\x9chy_end:opensource\xef\xbd\x9c>";
  static constexpr const char* kThinkBegin = "<think:opensource>";
  static constexpr const char* kThinkEnd = "</think:opensource>";
  static constexpr const char* kToolCallsBegin = "<tool_calls:opensource>";
  static constexpr const char* kToolCallsEnd = "</tool_calls:opensource>";
  static constexpr const char* kToolCallBegin = "<tool_call:opensource>";
  static constexpr const char* kToolCallEnd = "</tool_call:opensource>";
  static constexpr const char* kArgKeyBegin = "<arg_key:opensource>";
  static constexpr const char* kArgKeyEnd = "</arg_key:opensource>";
  static constexpr const char* kArgValueBegin = "<arg_value:opensource>";
  static constexpr const char* kArgValueEnd = "</arg_value:opensource>";
  static constexpr const char* kToolRespBegin = "<tool_response:opensource>";
  static constexpr const char* kToolRespEnd = "</tool_response:opensource>";
  // reasoning_effort only accepts "no_think" or "high" (default "high").
  static constexpr const char* kEffortOff = "no_think";
  static constexpr const char* kEffortHigh = "high";
};

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_CONFIG_HPP_
