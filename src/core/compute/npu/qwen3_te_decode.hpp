#pragma once
// Shared Qwen3-4B text-encoder NPU path (P3).
//
// FLUX.2-klein and Z-Image-Turbo ship byte-identical Qwen3-4B text encoders
// (H=2560/F=9728/Q=32x128/KV=8x128, 36 layers, verified by weight hash), so
// one adapter serves both DiTs. The encoder is prefill-only: Encode() runs
// the full prompt through all 36 layers on NPU silicon and returns the
// final-normed [T, hidden] sequence for cross-attention conditioning.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/qwen3_decoder_npu.hpp"

namespace mbufo::core::npu {

struct TeDecodeConfig {
  std::string layers_prefix = "model.layers";
  std::string norm_key = "model.norm.weight";
  std::string embed_key = "model.embed_tokens.weight";
  std::size_t layers = 36;
  std::size_t hidden = 2560;
  std::size_t inter = 9728;
  std::size_t n_heads = 32;
  std::size_t n_kv_heads = 8;
  std::size_t head_dim = 128;
  float rms_eps = 1.0e-6F;
  float rope_theta = 1000000.0F;
  std::size_t max_seq = 512;
  // Qwen3.5 hybrid support (MOSS-Image): empty = pure full attention.
  std::vector<std::string> layer_types;
  std::size_t gdn_num_k_heads = 0;
  std::size_t gdn_num_v_heads = 0;
  std::size_t gdn_key_dim = 0;
  std::size_t gdn_val_dim = 0;
  std::size_t gdn_conv_kernel = 0;
  float rotary_factor = 1.0F;
  bool attn_output_gate = false;
  bool rms_zero_centered = false;
  // Keep packed weights resident across Encode calls (image backends
  // re-encode on every request; without this each Encode re-reads and
  // re-packs every layer weight ~8s per encode on the MOSS TE).
  bool cache_weights = false;
};

class TeNpuDecoder {
public:
  TeNpuDecoder() = default;

  [[nodiscard]] bool Open(const std::string& model_dir,
                          NpuQuantGemmEngine* engine, NpuQuantMode mode,
                          const TeDecodeConfig& config = {},
                          std::string* error = nullptr);

  /// Keeps packed weights across encodes, or frees them.
  void SetCacheWeights(bool on) {
    cfg_.cache_weights = on;
    dec_.SetCacheWeights(on);
  }

  /// Full-sequence encode: [T, hidden] final-normed conditioning rows.
  [[nodiscard]] bool Encode(std::span<const float> prompt_hidden, std::size_t T,
                            std::vector<float>* all_hidden,
                            double* npu_ms = nullptr,
                            std::string* error = nullptr);

  /// Tap encode for DiT conditioning: raw post-layer snapshots at the given
  /// layer indices plus the raw final sequence (shell: taps at layer 0,
  /// layer n/2, final, concatenated 3x2560 -> 7680).
  /// Optional key_keep mask (1=keep, 0=masked padding key) mirrors the
  /// pipeline's causal+padding mask.
  [[nodiscard]] bool EncodeTaps(
      std::span<const float> prompt_hidden, std::size_t T,
      std::span<const std::size_t> tap_layers,
      std::vector<std::vector<float>>* taps, std::vector<float>* final_raw,
      double* npu_ms = nullptr, std::string* error = nullptr,
      const std::vector<std::uint8_t>* key_keep = nullptr);

  // Prefill/DecodeStep exposed for the decode-consistency gate (same
  // prefill-vs-incremental math check as P1/P2a on TE weights).
  // Raw full-sequence prefill (Z-Image caption path needs pre-norm rows).
  [[nodiscard]] bool PrefillFull(std::span<const float> prompt_hidden,
                                 std::size_t T, std::vector<float>* all_raw,
                                 double* npu_ms = nullptr,
                                 std::string* error = nullptr);
  [[nodiscard]] bool Prefill(std::span<const float> prompt_hidden,
                             std::size_t T, std::vector<float>* last_hidden,
                             double* npu_ms = nullptr,
                             std::string* error = nullptr);
  [[nodiscard]] bool DecodeStep(std::span<const float> embed_row,
                                std::vector<float>* next_hidden,
                                double* npu_ms = nullptr,
                                std::string* error = nullptr);

  [[nodiscard]] std::size_t pos() const noexcept { return dec_.pos(); }
  [[nodiscard]] const TeDecodeConfig& config() const noexcept { return cfg_; }

private:
  Qwen3NpuDecoder dec_;
  TeDecodeConfig cfg_;
};

}  // namespace mbufo::core::npu
