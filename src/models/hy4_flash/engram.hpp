#ifndef MBUFO_MODELS_HY4_FLASH_ENGRAM_HPP_
#define MBUFO_MODELS_HY4_FLASH_ENGRAM_HPP_

// RAII owner for Hy4-Flash Engram N-gram lookup tables (layers 2, 12, 22, 32).
// Backed by shard 2 (00002-of-00002.gguf, ~63 GB FP8/Q8) or EXL3
// ngram_embedding.safetensors, read on demand from SSD to keep VRAM free.
// Implementation ports ref-hy4-gufo-extension/runtime/hy4_engram.{hpp,cpp}.

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/models/hy4_flash/config.hpp"

namespace mbufo::models::hy4_flash {

class EngramTable final {
 public:
  EngramTable() = default;
  ~EngramTable() = default;
  EngramTable(const EngramTable&) = delete;
  EngramTable& operator=(const EngramTable&) = delete;

  [[nodiscard]] bool Open(const std::string& shard_path, const Hy4Config& cfg,
                          std::string* error_msg = nullptr);
  [[nodiscard]] bool IsOpen() const noexcept { return open_; }

  /// Prefetch hash rows for `tokens` for a given Engram layer ([2,12,22,32]).
  [[nodiscard]] bool LookupRows(std::uint32_t layer_id,
                                std::span<const std::int32_t> tokens,
                                std::vector<float>* out_embeddings,
                                std::string* error_msg = nullptr) const;

 private:
  bool open_{false};
  std::string path_;
  Hy4Config cfg_{};
};

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_ENGRAM_HPP_
