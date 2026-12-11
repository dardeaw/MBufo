#include "src/cli/serve/token_id_memo.hpp"

#include <algorithm>
#include <stdexcept>

#include "src/core/crypto/sha256.hpp"

namespace mbufo::tokenization {

TokenIdMemoCache::TokenIdMemoCache(std::size_t max_entries)
    : max_entries_(max_entries == 0 ? 1 : max_entries) {}

std::optional<std::vector<TokenId>> TokenIdMemoCache::Lookup(
    std::string_view rendered_hash) const {
  auto it = cache_.find(std::string(rendered_hash));
  if (it == cache_.end())
    return std::nullopt;

  // Update LRU clock (mutable would be better, but this is read-only lookup).
  // For now, just return a copy. Real implementation should use mutable or move semantics.
  return it->second.tokens;
}

void TokenIdMemoCache::Insert(std::string rendered_hash,
                              std::vector<TokenId> tokens,
                              std::size_t byte_length) {
  auto it = cache_.find(rendered_hash);
  if (it != cache_.end()) {
    // Update existing entry.
    it->second.tokens = std::move(tokens);
    it->second.byte_length = byte_length;
    it->second.last_used_clock = Tick();
    return;
  }

  // New entry: evict if at capacity BEFORE inserting.
  while (cache_.size() >= max_entries_) {
    EvictOldest();
  }

  cache_.emplace(std::move(rendered_hash),
                 LRUNode{{}, std::move(tokens), byte_length, Tick()});
}

void TokenIdMemoCache::EvictOldest() {
  if (cache_.empty())
    return;

  auto victim = std::min_element(
      cache_.begin(), cache_.end(),
      [](const auto& lhs, const auto& rhs) {
        return lhs.second.last_used_clock < rhs.second.last_used_clock;
      });

  if (victim != cache_.end())
    cache_.erase(victim);
}

std::size_t TokenIdMemoCache::LongestCommonPrefixAligned(
    std::span<const TokenId> a, std::span<const TokenId> b,
    const QwenTokenizer& tokenizer) {
  if (a.empty() || b.empty())
    return 0;

  // Find raw common prefix length.
  std::size_t raw_len = 0;
  while (raw_len < a.size() && raw_len < b.size() &&
         a[raw_len] == b[raw_len]) {
    ++raw_len;
  }

  if (raw_len == 0)
    return 0;

  // Align backward to the last special token boundary in both sequences.
  // Special tokens are control markers like <|im_start|>, <|im_end|>, etc.
  // We walk back from raw_len until we find a position where BOTH sequences
  // have a special token at that position (or before it).
  
  for (std::size_t pos = raw_len; pos > 0; --pos) {
    const std::size_t idx = pos - 1;

    bool a_is_special = false;
    bool b_is_special = false;

    // Check if token at idx is special in either sequence.
    // Since we're comparing IDs, and special tokens have fixed IDs,
    // we check via tokenizer's IsSpecialToken.
    if (tokenizer.IsSpecialToken(a[idx]))
      a_is_special = true;
    if (tokenizer.IsSpecialToken(b[idx]))
      b_is_special = true;

    // If both are special at this position, this is a safe cut point.
    if (a_is_special && b_is_special)
      return idx + 1;  // Include the special token itself.

    // If only one is special, continue walking back.
    // The idea: find the last shared special token boundary before divergence.
  }

  // Fallback: no aligned boundary found, use full raw prefix.
  return raw_len;
}



void TokenIdMemoCache::Clear() {
  cache_.clear();
  clock_ = 0;
}

std::string HashRenderedText(std::string_view rendered) {
  crypto::Sha256Hasher hasher;
  auto bytes = std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(rendered.data()), rendered.size());
  hasher.Update(bytes);
  return hasher.FinishHex();
}

}  // namespace mbufo::tokenization