#include "src/core/gguf_identity.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#if defined(_WIN32)
#include <malloc.h>  // _aligned_malloc/_aligned_free (MSVC and MinGW)
#endif

#include "src/core/crypto/sha256.hpp"
#include "src/core/platform/fs.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace mbufo::core {
namespace {

namespace pf = platform;

class FileHandle {
 public:
  explicit FileHandle(pf::PlatformFile file) : file_(file) {}
  ~FileHandle() {
    if (pf::FileValid(file_)) {
      pf::CloseFile(file_);
    }
  }
  FileHandle(const FileHandle&) = delete;
  FileHandle& operator=(const FileHandle&) = delete;
  [[nodiscard]] pf::PlatformFile get() const { return file_; }

 private:
  pf::PlatformFile file_;
};

void HashString(crypto::Sha256Hasher& hash, std::string_view value) {
  hash.Update(
      {reinterpret_cast<const std::uint8_t*>(value.data()), value.size()});
}

std::string FileStamp(pf::PlatformFile file, std::size_t size) {
  pf::FileInfo info{};
  std::error_code ec;
  if (!pf::FileValid(file) || !pf::Stat(file, &info, ec) || !info.regular ||
      info.size != size) {
    throw std::runtime_error("GGUF file changed or cannot be inspected");
  }
  // Identity token compared within the process only (change detection);
  // the exact format is ours to choose across platforms.
  return std::to_string(info.device) + ':' + std::to_string(info.inode) +
         ':' + std::to_string(info.size) + ':' +
         std::to_string(info.modified_ns) + ':' +
         std::to_string(info.changed_ns);
}

// Per-user GGUF digest cache directory, created with owner-only privacy
// where the platform has an owner model (OwnerOnly is always true on
// Windows until ACL checks exist). Returns an invalid Directory when the
// cache is unavailable; callers then skip caching.
pf::Directory OpenCacheDirectory() {
  const auto base = pf::UserCacheDirectory();
  if (base.empty()) {
    return {};
  }
  const auto path = base / "mbufo" / "gguf-sha256-v1";
  std::error_code ec;
  std::filesystem::create_directories(path, ec);
  if (ec) {
    return {};
  }
  // The leaf must be owner-only (the check below rejects group/other
  // access); create_directories applies the umask, so tighten explicitly
  // like the old mkdir(0700) did. Best effort: the check still guards.
  std::filesystem::permissions(
      path, std::filesystem::perms::owner_all,
      std::filesystem::perm_options::replace, ec);
  pf::Directory dir;
  if (!dir.Open(path, ec)) {
    return {};
  }
  pf::Directory parent;
  if (!parent.Open(path.parent_path(), ec)) {
    return {};
  }
  pf::FileInfo info{};
  if (!pf::StatAt(parent, "gguf-sha256-v1", false, &info, ec) ||
      info.regular || !pf::OwnerOnly(info, 0077)) {
    return {};
  }
  return dir;
}

std::string ReadDigest(const pf::Directory& directory, const std::string& key) {
  if (!directory.valid()) {
    return {};
  }
  std::error_code ec;
  FileHandle file(pf::OpenAt(directory, key, pf::FileMode::kRead, ec));
  pf::FileInfo info{};
  if (!pf::FileValid(file.get()) || !pf::Stat(file.get(), &info, ec) ||
      !info.regular || !pf::OwnerOnly(info, 0022) || info.size != 65) {
    return {};
  }
  std::array<char, 65> bytes{};
  if (pf::ReadAt(file.get(), 0, bytes.data(), bytes.size(), ec) !=
          bytes.size() ||
      bytes.back() != '\n' ||
      !std::all_of(bytes.begin(), bytes.end() - 1, [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
      })) {
    return {};
  }
  return {bytes.data(), bytes.size() - 1};
}

void StoreDigest(const pf::Directory& directory, const std::string& key,
                 const std::string& digest) {
  if (!directory.valid()) {
    return;
  }
  static std::atomic<unsigned long> serial{0};
  const std::string contents = digest + '\n';
  const std::string thread_tag =
      std::to_string(std::hash<std::thread::id>{}(std::this_thread::get_id()));
  std::error_code ec;
  for (int attempt = 0; attempt < 8; ++attempt) {
    const std::string temp = "." + key + "." + thread_tag + "." +
                             std::to_string(serial.fetch_add(1));
    bool stored = false;
    {
      FileHandle file(
          pf::OpenAt(directory, temp, pf::FileMode::kCreateNew, ec));
      if (!pf::FileValid(file.get())) {
        continue;  // Temp name taken by another writer; retry a fresh one.
      }
      std::size_t done = 0;
      while (done < contents.size()) {
        const std::size_t n =
            pf::Write(file.get(), contents.data() + done,
                      contents.size() - done, ec);
        if (n == 0) {
          break;
        }
        done += n;
      }
      stored = done == contents.size() && pf::SyncFile(file.get(), ec);
    }  // Handle closed here: Windows cannot rename an open file.
    if (stored && pf::Rename(directory, temp, directory, key, ec)) {
      return;
    }
    (void)pf::Unlink(directory, temp, ec);
  }
}

void HashFile(crypto::Sha256Hasher& hash, pf::PlatformFile fd,
              std::size_t size) {
  constexpr std::size_t kChunk = 8 * 1024 * 1024;
  constexpr std::size_t kAlignment = 4096;
  constexpr std::size_t kReaders = 4;
  // Preserve the open inode and avoid filling the remaining UMA with a second
  // copy of weights after GPU loading. Hashing stays in exact file order.
  FileHandle direct(size >= kChunk ? pf::ReopenUnbuffered(fd)
                                   : pf::kInvalidFile);
  struct AlignedFree {
    void operator()(void* p) const noexcept {
#if defined(_WIN32)
      _aligned_free(p);
#else
      std::free(p);
#endif
    }
  };
  using AlignedBuffer = std::unique_ptr<std::uint8_t, AlignedFree>;
  struct Slot {
    AlignedBuffer buffer{nullptr, AlignedFree{}};
    std::future<void> read;
    std::size_t size{0};
  };
  std::array<Slot, kReaders> slots;
  std::size_t next = 0;
  const auto queue = [&](Slot& slot) {
    if (next == size)
      return;
    if (!slot.buffer) {
#if defined(_WIN32)
      slot.buffer.reset(static_cast<std::uint8_t*>(
          _aligned_malloc(kChunk, kAlignment)));
#else
      slot.buffer.reset(static_cast<std::uint8_t*>(
          std::aligned_alloc(kAlignment, kChunk)));
#endif
      if (!slot.buffer)
        throw std::bad_alloc();
    }
    const auto offset = next;
    slot.size = std::min(kChunk, size - next);
    next += slot.size;
    slot.read = std::async(std::launch::async, [&, offset] {
      std::size_t done = 0;
      bool buffered = !pf::FileValid(direct.get());
      while (done < slot.size) {
        const auto remaining = slot.size - done;
        const auto requested =
            buffered ? remaining
                     : (remaining + kAlignment - 1) / kAlignment * kAlignment;
        std::error_code ec;
        const std::size_t count =
            pf::ReadAt(buffered ? fd : direct.get(), offset + done,
                       slot.buffer.get() + done, requested, ec);
        if (ec && !buffered) {
          // Direct I/O refused this range; finish the chunk buffered.
          buffered = true;
          continue;
        }
        if (count == 0)
          throw std::runtime_error("cannot read complete GGUF for identity");
        done += std::min(count, remaining);
        if (done % kAlignment != 0)
          buffered = true;
      }
    });
  };
  for (auto& slot : slots)
    queue(slot);
  for (std::size_t index = 0; slots[index].read.valid();
       index = (index + 1) % slots.size()) {
    auto& slot = slots[index];
    slot.read.get();
    hash.Update({slot.buffer.get(), slot.size});
    queue(slot);
  }
}

std::string RegionDigest(const GgufMappedRegion& region) {
  std::string stamp;
  if (pf::FileValid(region.file_descriptor))
    stamp = FileStamp(region.file_descriptor, region.size);
  pf::Directory cache =
      stamp.empty() ? pf::Directory{} : OpenCacheDirectory();
  crypto::Sha256Hasher key_hash;
  HashString(key_hash, stamp);
  const auto key = key_hash.FinishHex();
  std::string digest = ReadDigest(cache, key);
  const bool cached = !digest.empty();
  if (!cached) {
    crypto::Sha256Hasher hash;
    constexpr std::size_t chunk = 8 * 1024 * 1024;
    if (pf::FileValid(region.file_descriptor)) {
      HashFile(hash, region.file_descriptor, region.size);
    } else {
      const auto* bytes = static_cast<const std::uint8_t*>(region.data);
      for (std::size_t offset = 0; offset < region.size;) {
        const auto length = std::min(chunk, region.size - offset);
        hash.Update({bytes + offset, length});
        offset += length;
      }
    }
    digest = hash.FinishHex();
  }
  if (!stamp.empty() &&
      FileStamp(region.file_descriptor, region.size) != stamp) {
    throw std::runtime_error("GGUF file changed during identity lookup");
  }
  if (!cached)
    StoreDigest(cache, key, digest);
  return digest;
}

}  // namespace

std::string GgufIdentityHex(const GgufReader& reader) {
  std::vector<std::string> stamps;
  for (const auto& region : reader.GetMappedRegions())
    stamps.push_back(!pf::FileValid(region.file_descriptor)
                         ? std::string{}
                         : FileStamp(region.file_descriptor, region.size));
  crypto::Sha256Hasher hash;
  HashString(hash, kGgufIdentityScheme);
  for (const auto& region : reader.GetMappedRegions()) {
    HashString(hash, ":" + std::to_string(region.size) + ":");
    HashString(hash, RegionDigest(region));
  }
  for (std::size_t index = 0; index < stamps.size(); ++index) {
    const auto& region = reader.GetMappedRegions()[index];
    if (!stamps[index].empty() &&
        stamps[index] != FileStamp(region.file_descriptor, region.size))
      throw std::runtime_error("GGUF artifact changed during identity lookup");
  }
  return hash.FinishHex();
}

}  // namespace mbufo::core
