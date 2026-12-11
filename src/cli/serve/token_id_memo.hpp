#ifndef MBUFO_TOKENIZATION_TOKEN_ID_MEMO_HPP_
#define MBUFO_TOKENIZATION_TOKEN_ID_MEMO_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::tokenization {

/// Cache entry: rendered text hash → token IDs.
struct TokenIdMemoEntry {
  std::string rendered_hash;  // SHA-256 of rendered text (hex)
  std::vector<TokenId> tokens;
  std::size_t byte_length{0};  // Original rendered size for boundary alignment
};

/// Prefix memo cache with LRU eviction and longest-common-prefix reuse.
class TokenIdMemoCache {
public:
  explicit TokenIdMemoCache(std::size_t max_entries = 64);

  /// Look up cached tokens by rendered text hash. Returns nullopt on miss.
  [[nodiscard]] std::optional<std::vector<TokenId>> Lookup(
      std::string_view rendered_hash) const;

  /// Store tokens under a rendered text hash. Evicts oldest if full.
  void Insert(std::string rendered_hash, std::vector<TokenId> tokens,
              std::size_t byte_length);

  /// Find the longest common prefix between two token sequences, aligned to
  /// special token boundaries. Returns the number of matching tokens from start.
  [[nodiscard]] static std::size_t LongestCommonPrefixAligned(
      std::span<const TokenId> a, std::span<const TokenId> b,
      const QwenTokenizer& tokenizer);

  /// Clear all entries.
  void Clear();

  /// Number of cached entries.
  [[nodiscard]] std::size_t Size() const noexcept { return cache_.size(); }

private:
  struct LRUNode {
    std::string hash;
    std::vector<TokenId> tokens;
    std::size_t byte_length{0};
    uint64_t last_used_clock{0};
  };

  std::unordered_map<std::string, LRUNode> cache_;
  std::uint64_t clock_{0};
  std::size_t max_entries_;

  void EvictOldest();
  [[nodiscard]] uint64_t Tick() noexcept { return ++clock_; }
};

/// Compute SHA-256 hash of rendered text (returns hex string).
[[nodiscard]] std::string HashRenderedText(std::string_view rendered);

}  // namespace mbufo::tokenization

#endif  // MBUFO_TOKENIZATION_TOKEN_ID_MEMO_HPP_