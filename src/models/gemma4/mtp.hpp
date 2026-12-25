#ifndef MBUFO_MODELS_GEMMA4_MTP_HPP_
#define MBUFO_MODELS_GEMMA4_MTP_HPP_

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "src/core/gguf_reader.hpp"

namespace mbufo::models::gemma4 {

/// Gemma 4 Assistant (MTP draft head) — architecture per llama.cpp
/// gemma4-assistant.cpp & common/speculative.cpp (draft-mtp):
///   4 dense decoder layers, draft hidden 1024, 16 query heads,
///   head_dim 256 for the sliding layers and 512 for the full layer.
///   Cross-attends the target model's shared KV caches at position `rope_pos`
///   (`n_past`) over valid cache prefix `[0, kv_len)`.
class MtpDrafter final {
public:
  ~MtpDrafter();
  MtpDrafter(const MtpDrafter&) = delete;
  MtpDrafter& operator=(const MtpDrafter&) = delete;

  /// `backbone_hidden` is the TARGET hidden width (2816 for 26B-A4B).
  [[nodiscard]] static std::unique_ptr<MtpDrafter> Load(
      const std::string& path, std::uint32_t backbone_hidden,
      std::string* error_msg);

  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t HiddenSize() const noexcept;
  [[nodiscard]] std::uint32_t BackboneHidden() const noexcept;
  [[nodiscard]] int SwaLayer() const noexcept;
  [[nodiscard]] int FullLayer() const noexcept;

  /// Sessions one StepBatch drafts for.
  static constexpr std::size_t kMaxLanes = 8;

  /// What the drafted-for sessions share: the target's token table and the
  /// geometry of the two KV caches the head attends.
  struct Target {
    const void* embed{nullptr};
    core::GgmlType embed_type{};
    float embed_scale{1.0F};
    std::uint32_t swa_stride{0};
    std::uint32_t swa_kv_heads{0};
    std::uint32_t full_stride{0};
    std::uint32_t full_kv_heads{0};
    std::uint32_t sliding_window{0};
    float rope_theta_swa{0.0F};
    float rope_theta_full{0.0F};
    const float* rope_freqs_full{nullptr};
  };

  /// One session's draft chain. `token` and `hidden` are the step's input and
  /// become the next step's: the drafted token and its feedback hidden.
  struct Lane {
    std::int32_t token{0};
    const float* hidden{nullptr};
    const void* swa_k{nullptr};
    const void* swa_v{nullptr};
    const void* full_k{nullptr};
    const void* full_v{nullptr};
    std::uint32_t position{0};  ///< KV rows, and the query's position
    float probability{0.0F};    ///< the head's own, of the drafted token
  };

  /// Drafts one token for each lane, reading the head's weights once.
  [[nodiscard]] bool StepBatch(const Target& target,
                               std::span<Lane* const> lanes,
                               std::string* error_msg);

private:
  MtpDrafter();
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mbufo::models::gemma4

#endif  // MBUFO_MODELS_GEMMA4_MTP_HPP_
