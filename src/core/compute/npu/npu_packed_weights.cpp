#include "src/core/compute/npu/npu_packed_weights.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <vector>

#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/platform/mapped_file.hpp"

namespace mbufo::core::npu {
namespace {

namespace fs = std::filesystem;

constexpr std::size_t kHeaderBytes = 4096;
constexpr std::uintmax_t kFreeSpaceReserve = std::uintmax_t{20} << 30U;

/// Header page: magic, version, shape and identity; the payload follows. Empty
/// when the identity does not fit.
std::vector<std::uint8_t> MakeHeader(const PackedWeightKey& key,
                                     std::span<const std::uint64_t> shape,
                                     std::uint64_t payload) {
  std::vector<std::uint8_t> page(kHeaderBytes, 0);
  std::size_t at = 0;
  const auto put = [&](const void* data, std::size_t n) {
    if (at + n > page.size())
      return false;
    std::memcpy(page.data() + at, data, n);
    at += n;
    return true;
  };
  const std::uint32_t version = kPackedWeightVersion;
  const std::uint32_t dims = static_cast<std::uint32_t>(shape.size());
  const std::uint64_t length = key.identity.size();
  const bool ok = put("MBNPUWT", 8) && put(&version, sizeof(version)) &&
                  put(&dims, sizeof(dims)) && put(&payload, sizeof(payload)) &&
                  put(shape.data(), shape.size_bytes()) &&
                  put(&length, sizeof(length)) &&
                  put(key.identity.data(), key.identity.size());
  if (!ok)
    page.clear();
  return page;
}

struct File {
  platform::PlatformFile handle{platform::kInvalidFile};
  File() = default;
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  ~File() { platform::CloseFile(handle); }
};

bool ReadAll(platform::PlatformFile file, std::uint64_t offset,
             std::uint8_t* out, std::size_t bytes) {
  while (bytes > 0) {
    const std::size_t n = platform::ReadFileAt(file, out, bytes, offset);
    if (n == 0)
      return false;
    out += n;
    offset += n;
    bytes -= n;
  }
  return true;
}

}  // namespace

bool ReadPackedWeight(const PackedWeightKey& key,
                      std::span<const std::uint64_t> shape,
                      std::span<std::uint8_t> out) {
  std::error_code ec;
  if (key.file.empty() ||
      fs::file_size(key.file, ec) != kHeaderBytes + out.size() || ec)
    return false;
  const auto expected = MakeHeader(key, shape, out.size());
  if (expected.empty())
    return false;
  File file;
  file.handle = platform::ReopenCachedRandomReadFile(
      platform::ReadOnlyMappedFile::Open(key.file, nullptr).PlatformHandle());
  if (!platform::FileValid(file.handle))
    return false;
  std::vector<std::uint8_t> header(kHeaderBytes);
  if (!ReadAll(file.handle, 0, header.data(), header.size()) ||
      header != expected)
    return false;
  constexpr std::size_t kPiece = std::size_t{4} << 20U;
  std::atomic<bool> ok{true};
  PoolFor((out.size() + kPiece - 1) / kPiece,
          [&](std::size_t b, std::size_t e) {
            for (std::size_t i = b; i < e && ok; ++i) {
              const std::size_t at = i * kPiece;
              if (!ReadAll(file.handle, kHeaderBytes + at, out.data() + at,
                           std::min(kPiece, out.size() - at)))
                ok = false;
            }
          },
          1);
  return ok;
}

void WritePackedWeight(const PackedWeightKey& key,
                       std::span<const std::uint64_t> shape,
                       std::span<const std::uint8_t> bytes) {
  if (key.file.empty())
    return;
  const auto header = MakeHeader(key, shape, bytes.size());
  if (header.empty())
    return;
  std::error_code ec;
  const fs::path target(key.file);
  fs::create_directories(target.parent_path(), ec);
  const auto space = fs::space(target.parent_path(), ec);
  if (ec || space.available < kFreeSpaceReserve + bytes.size())
    return;
  static std::atomic<std::uint64_t> sequence{0};
  // The clock keeps two servers that pack the same model apart.
  const auto stamp =
      std::chrono::steady_clock::now().time_since_epoch().count();
  fs::path temporary = target;
  temporary += "." + std::to_string(stamp) + "-" +
               std::to_string(sequence.fetch_add(1)) + ".tmp";
  bool ok = false;
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(header.data()),
              static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    out.close();
    ok = !out.fail();
  }
  if (ok)
    fs::rename(temporary, target, ec);
  if (!ok || ec)
    fs::remove(temporary, ec);
}

}  // namespace mbufo::core::npu
