#include "src/cli/serve/token_id_memo_prefix.hpp"

#include <algorithm>
#include <stdexcept>

namespace mbufo::tokenization {

TokenIdPrefixCache::TokenIdPrefixCache(std::size_t max_entries)
    : max_entries_(max_entries == 0 ? 1 : max_entries) {}

std::optional<std::pair<std::string, std::vector<TokenId>>> 
TokenIdPrefixCache::LookupWithPrefixReuse(
    std::string_view new_rendered) const {
  
  if (cache_.empty()) return std::nullopt;

  // Find the entry with longest common prefix.
  std::size_t best_prefix_len = 0;
  const Entry* best_entry = nullptr;

  for (const auto& [key, entry] : cache_) {
    std::size_t common_len = CommonPrefixLength(new_rendered, entry.rendered_text);
    
    // Only consider entries with significant prefix overlap (>50% of new rendered).
    if (common_len > best_prefix_len && 
        common_len * 2 >= new_rendered.size()) {
      best_prefix_len = common_len;
      best_entry = &entry;
    }
  }

  if (!best_entry || best_prefix_len == 0) return std::nullopt;

  // Return the cached tokens and rendered text for suffix-only tokenize.
  return std::make_pair(best_entry->rendered_text, best_entry->tokens);
}

void TokenIdPrefixCache::Insert(std::string rendered_text, 
                                std::vector<TokenId> tokens) {
  EvictIfNeeded();

  // Use first 64 chars as key for simplicity (could use full hash in production).
  std::string key = rendered_text.substr(0, std::min(rendered_text.size(), size_t{64}));
  
  auto it = cache_.find(key);
  if (it != cache_.end()) {
    // Update existing entry.
    it->second.rendered_text = std::move(rendered_text);
    it->second.tokens = std::move(tokens);
    it->second.last_used_clock = Tick();
    return;
  }

  cache_.emplace(std::move(key), 
                 Entry{std::move(rendered_text), std::move(tokens), Tick()});
}

void TokenIdPrefixCache::EvictIfNeeded() {
  while (cache_.size() >= max_entries_) {
    // Evict oldest by last_used_clock.
    auto victim = std::min_element(
        cache_.begin(), cache_.end(),
        [](const auto& lhs, const auto& rhs) {
          return lhs.second.last_used_clock < rhs.second.last_used_clock;
        });

    if (victim != cache_.end())
      cache_.erase(victim);
    else
      break;
  }
}

void TokenIdPrefixCache::Clear() {
  cache_.clear();
  clock_ = 0;
}

std::size_t TokenIdPrefixCache::CommonPrefixLength(
    std::string_view a, std::string_view b) {
  std::size_t len = 0;
  while (len < a.size() && len < b.size() && a[len] == b[len]) {
    ++len;
  }
  return len;
}

}  // namespace mbufo::tokenization