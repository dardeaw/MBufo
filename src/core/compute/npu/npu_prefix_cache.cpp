#include "src/core/compute/npu/npu_prefix_cache.hpp"

#include <algorithm>
#include <fstream>
#include <span>
#include <system_error>
#include <utility>
#include <vector>

#include "src/core/crypto/sha256.hpp"

namespace mbufo::core::npu {
namespace {

std::string HashKey(const std::string& raw) {
  return mbufo::crypto::Sha256Hex(std::span<const std::uint8_t>(
      reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()));
}

}  // namespace

NpuPrefixCache::NpuPrefixCache(NpuPrefixCacheOptions opts)
    : opts_(std::move(opts)) {
  if (opts_.ram_budget_bytes == 0) {
    opts_.ram_budget_bytes = 256ull * 1024ull * 1024ull;
  }
  mbufo::cache::ResourceLimits lim{};
  lim.total_bytes = opts_.ram_budget_bytes;
  lim.ram_bytes = opts_.ram_budget_bytes;
  lim.staging_bytes = opts_.ram_budget_bytes;
  lim.persistence_pinned_bytes = 0;
  ledger_ = std::make_unique<mbufo::cache::ResourceLedger>(lim);
}

std::string NpuPrefixCache::MakeKey(const std::string& compat_id,
                                    const std::string& kind_tag,
                                    const std::string& image_sha256,
                                    const std::string& token_blob) {
  std::string raw;
  raw.reserve(compat_id.size() + kind_tag.size() + image_sha256.size() +
              token_blob.size() + 8u);
  raw += compat_id;
  raw.push_back('\0');
  raw += kind_tag;
  raw.push_back('\0');
  raw += image_sha256;
  raw.push_back('\0');
  raw += token_blob;
  return HashKey(raw);
}

std::filesystem::path NpuPrefixCache::DiskPathFor(
    const std::string& key_hash) const {
  return opts_.disk_dir / (key_hash + ".mnps");
}

void NpuPrefixCache::SetDiskDir(std::filesystem::path dir,
                                std::size_t budget_bytes) {
  std::lock_guard<std::mutex> lock(mu_);
  opts_.disk_dir = std::move(dir);
  if (budget_bytes > 0) opts_.disk_budget_bytes = budget_bytes;
  if (!opts_.disk_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(opts_.disk_dir, ec);
  }
}

void NpuPrefixCache::EvictToFitLocked(std::size_t need_bytes) {
  while (!entries_.empty()) {
    const auto snap = ledger_->Snapshot();
    if (snap.ram_bytes + need_bytes <= opts_.ram_budget_bytes) break;
    auto victim = entries_.end();
    for (auto it = entries_.begin(); it != entries_.end(); ++it) {
      if (victim == entries_.end() || it->second.last_used < victim->second.last_used) {
        victim = it;
      }
    }
    if (victim == entries_.end()) break;
    entries_.erase(victim);
    ++stats_.evictions_ram;
  }
}

void NpuPrefixCache::WriteDiskLocked(const std::string& key_hash,
                                     const Qwen3NpuSnapshot& snap) const {
  if (opts_.disk_dir.empty()) return;
  std::error_code ec;
  std::filesystem::create_directories(opts_.disk_dir, ec);
  if (ec) return;
  const auto bytes = snap.Serialize();
  const auto dst = DiskPathFor(key_hash);
  const auto tmp = dst.string() + ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) return;
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    ofs.flush();
    if (!ofs) {
      std::filesystem::remove(tmp, ec);
      return;
    }
  }
  std::filesystem::rename(tmp, dst, ec);
  if (ec) {
    std::filesystem::remove(dst, ec);
    ec.clear();
    std::filesystem::rename(tmp, dst, ec);
    if (ec) std::filesystem::remove(tmp, ec);
  }
  PruneDiskIfNeededLocked();
}

void NpuPrefixCache::PruneDiskIfNeededLocked() const {
  if (opts_.disk_dir.empty() || opts_.disk_budget_bytes == 0) return;
  struct FileInfo {
    std::filesystem::path path;
    std::uint64_t size;
    std::filesystem::file_time_type mtime;
  };
  std::vector<FileInfo> files;
  std::uint64_t total = 0;
  std::error_code ec;
  for (const auto& de : std::filesystem::directory_iterator(opts_.disk_dir, ec)) {
    if (ec) break;
    if (!de.is_regular_file(ec) || de.path().extension() != ".mnps") continue;
    const auto sz = de.file_size(ec);
    if (ec) continue;
    const auto mt = de.last_write_time(ec);
    if (ec) continue;
    total += sz;
    files.push_back({de.path(), sz, mt});
  }
  if (total <= opts_.disk_budget_bytes) return;
  std::sort(files.begin(), files.end(),
            [](const FileInfo& a, const FileInfo& b) { return a.mtime < b.mtime; });
  for (const auto& f : files) {
    if (total <= opts_.disk_budget_bytes) break;
    std::filesystem::remove(f.path, ec);
    if (!ec) total -= f.size;
  }
}

std::shared_ptr<const Qwen3NpuSnapshot> NpuPrefixCache::Lookup(
    const std::string& key, const std::string& expected_compat) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = entries_.find(key);
  if (it != entries_.end()) {
    if (expected_compat.empty() || it->second.snap->compat_id == expected_compat) {
      it->second.last_used = ++clock_;
      ++stats_.hits_ram;
      return it->second.snap;
    }
    entries_.erase(it);
  }
  if (!opts_.disk_dir.empty()) {
    const auto p = DiskPathFor(key);
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
      std::ifstream ifs(p, std::ios::binary | std::ios::ate);
      if (ifs) {
        const auto sz = static_cast<std::size_t>(ifs.tellg());
        ifs.seekg(0, std::ios::beg);
        std::vector<std::uint8_t> raw(sz);
        if (ifs.read(reinterpret_cast<char*>(raw.data()),
                     static_cast<std::streamsize>(sz))) {
          auto snap = std::make_shared<Qwen3NpuSnapshot>();
          std::string err;
          if (Qwen3NpuSnapshot::Deserialize(raw, expected_compat, snap.get(),
                                            &err)) {
            const std::size_t nbytes = snap->bytes();
            if (nbytes <= opts_.ram_budget_bytes) {
              EvictToFitLocked(nbytes);
              try {
                auto res = ledger_->Reserve(
                    mbufo::cache::ResourceCategory::kPrivateState, nbytes);
                Entry ent;
                ent.key = key;
                ent.snap = snap;
                ent.charge = res.Convert();
                ent.last_used = ++clock_;
                entries_[key] = std::move(ent);
              } catch (...) {
                // Accounting refusal never breaks returning the validated snap.
              }
            }
            ++stats_.hits_disk;
            return snap;
          }
          // Corrupt or incompatible file: remove cleanly so it won't retry.
          std::filesystem::remove(p, ec);
        }
      }
    }
  }
  ++stats_.misses;
  return nullptr;
}

void NpuPrefixCache::Store(const std::string& key,
                           std::shared_ptr<const Qwen3NpuSnapshot> snapshot) {
  if (!snapshot || !snapshot->valid_layout()) return;
  const std::size_t nbytes = snapshot->bytes();
  std::lock_guard<std::mutex> lock(mu_);
  WriteDiskLocked(key, *snapshot);
  if (nbytes > opts_.ram_budget_bytes) return;
  entries_.erase(key);
  EvictToFitLocked(nbytes);
  try {
    auto res = ledger_->Reserve(mbufo::cache::ResourceCategory::kPrivateState,
                                nbytes);
    Entry ent;
    ent.key = key;
    ent.snap = std::move(snapshot);
    ent.charge = res.Convert();
    ent.last_used = ++clock_;
    entries_[key] = std::move(ent);
    ++stats_.stores;
  } catch (...) {
    // Admission failure is advisory (continuation_contract / KV-CACHE.md rule).
  }
}

void NpuPrefixCache::Clear() {
  std::lock_guard<std::mutex> lock(mu_);
  entries_.clear();
}

NpuPrefixCacheStats NpuPrefixCache::Stats() const {
  std::lock_guard<std::mutex> lock(mu_);
  NpuPrefixCacheStats s = stats_;
  s.entries_ram = entries_.size();
  s.bytes_ram = ledger_->Snapshot().ram_bytes;
  std::size_t raw_kv = 0;
  for (const auto& [k, e] : entries_) {
    (void)k;
    raw_kv += e.snap->uncompressed_kv_bytes();
  }
  s.uncompressed_kv_bytes_ram = raw_kv;
  return s;
}

}  // namespace mbufo::core::npu
