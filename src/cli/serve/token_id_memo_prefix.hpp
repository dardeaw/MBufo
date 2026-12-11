#ifndef MBUFO_TOKENIZATION_TOKEN_ID_MEMO_PREFIX_HPP_
#define MBUFO_TOKENIZATION_TOKEN_ID_MEMO_PREFIX_HPP_

#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::tokenization {

/// Cache entry for prefix-based reuse: stores rendered text and token IDs.
struct PrefixMemoEntry {
  std::string rendered_text;  // Full rendered text for prefix comparison
  std::vector<TokenId> tokens;
};

/// Prefix memo cache with longest-common-prefix reuse.
class TokenIdPrefixCache {
public:
  explicit TokenIdPrefixCache(std::size_t max_entries = 64);

  /// Find the best matching cached entry by rendered text prefix similarity.
  /// Returns nullopt if no good match found or exact hash miss.
  [[nodiscard]] std::optional<std::pair<std::string, std::vector<TokenId>>> 
  LookupWithPrefixReuse(std::string_view new_rendered) const;

  /// Store a new entry after tokenization.
  void Insert(std::string rendered_text, std::vector<TokenId> tokens);

  /// Clear all entries.
  void Clear();

  /// Number of cached entries.
  [[nodiscard]] std::size_t Size() const noexcept { return cache_.size(); }

private:
  struct Entry {
    std::string rendered_text;
    std::vector<TokenId> tokens;
    uint64_t last_used_clock{0};
  };

  std::unordered_map<std::string, Entry> cache_;
  std::uint64_t clock_{0};
  std::size_t max_entries_;

  void EvictIfNeeded();
  [[nodiscard]] uint64_t Tick() noexcept { return ++clock_; }
  
  /// Compute common prefix length between two strings.
  [[nodiscard]] static std::size_t CommonPrefixLength(
      std::string_view a, std::string_view b);
};

}  // namespace mbufo::tokenization

#endif  // MBUFO_TOKENIZATION_TOKEN_ID_MEMO_PREFIX_HPP_