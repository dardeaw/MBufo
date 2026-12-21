#pragma once
// Shared prefix/image cache for NPU LLM/VLM decoders, backed by the
// repository's ResourceLedger (`src/cache/ledger.hpp`) and SHA-256 checksumming
// (`src/core/crypto/sha256.hpp`).
//
// Zero HIP dependency: compiles on Linux, Windows, and CPU-only CI.
// Supports:
//   - RAM LRU cache with exact byte accounting via `mbufo::cache::ResourceLedger`
//   - Optional atomic disk persistence (`*.mnps` files, SHA-256 verified)
//   - Two prefix granularities: image-prefix (skips ViT + image prefill on
//     different questions over the same image) and full-prefix (skips 100% of
//     prefill on exact repeats)

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>

#include "src/cache/ledger.hpp"
#include "src/core/compute/npu/npu_snapshot.hpp"

namespace mbufo::core::npu {

struct NpuPrefixCacheOptions {
  std::size_t ram_budget_bytes{512ull * 1024ull * 1024ull};   // 512 MiB
  std::size_t disk_budget_bytes{2048ull * 1024ull * 1024ull}; // 2 GiB
  std::filesystem::path disk_dir{};  ///< Empty = RAM-only
};

struct NpuPrefixCacheStats {
  std::uint64_t hits_ram{0};
  std::uint64_t hits_disk{0};
  std::uint64_t misses{0};
  std::uint64_t stores{0};
  std::uint64_t evictions_ram{0};
  std::size_t entries_ram{0};
  std::size_t bytes_ram{0};
  std::size_t uncompressed_kv_bytes_ram{0};
};

class NpuPrefixCache {
 public:
  explicit NpuPrefixCache(NpuPrefixCacheOptions opts = {});

  /// Looks up a snapshot by key (`SHA-256` hex or canonical string) and
  /// validates `expected_compat`. Checks RAM first, then optional disk dir.
  [[nodiscard]] std::shared_ptr<const Qwen3NpuSnapshot> Lookup(
      const std::string& key, const std::string& expected_compat);

  /// Stores a snapshot in RAM (evicting LRU entries under ResourceLedger if
  /// needed) and optionally writes it atomically to `disk_dir`.
  void Store(const std::string& key,
             std::shared_ptr<const Qwen3NpuSnapshot> snapshot);

  void Clear();
  void SetDiskDir(std::filesystem::path dir, std::size_t budget_bytes = 0);

  [[nodiscard]] NpuPrefixCacheStats Stats() const;

  /// Canonical SHA-256 hex cache key builder.
  [[nodiscard]] static std::string MakeKey(const std::string& compat_id,
                                           const std::string& kind_tag,
                                           const std::string& image_sha256,
                                           const std::string& token_blob);

 private:
  struct Entry {
    std::string key;
    std::shared_ptr<const Qwen3NpuSnapshot> snap;
    mbufo::cache::ResourceCharge charge;
    std::uint64_t last_used{0};
  };

  void EvictToFitLocked(std::size_t need_bytes);
  [[nodiscard]] std::filesystem::path DiskPathFor(
      const std::string& key_hash) const;
  void WriteDiskLocked(const std::string& key_hash,
                       const Qwen3NpuSnapshot& snap) const;
  void PruneDiskIfNeededLocked() const;

  mutable std::mutex mu_;
  NpuPrefixCacheOptions opts_;
  std::unique_ptr<mbufo::cache::ResourceLedger> ledger_;
  std::unordered_map<std::string, Entry> entries_;
  std::uint64_t clock_{0};
  NpuPrefixCacheStats stats_;
};

}  // namespace mbufo::core::npu
