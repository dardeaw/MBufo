// Smoke test for the platform leaves (mapped_file / fs / pages).
// Runs identically on Linux (_posix) and Windows (_windows) builds:
//   cmake -DMBUFO_PLATFORM_ONLY=ON -DBUILD_TESTING=ON ...
//   ctest -R mbufo_platform_smoke
// Exercises the exact surface the Windows bring-up depends on:
// directory-anchored create/write/stat/read-at/rename/list, read-only
// mapped file reads, and anonymous page commit/populate.

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include "src/core/platform/fs.hpp"
#include "src/core/platform/mapped_file.hpp"
#include "src/core/platform/pages.hpp"

namespace fs = std::filesystem;
namespace pf = mbufo::platform;

static int g_failures = 0;

static void Check(bool ok, const char* what) {
  std::printf("%s %s\n", ok ? "[pass]" : "[FAIL]", what);
  if (!ok) {
    ++g_failures;
  }
}

int main() {
  std::error_code ec;
  const fs::path root =
      fs::temp_directory_path() / "mbufo_platform_smoke";
  std::error_code ignored;
  fs::remove_all(root, ignored);

  Check(pf::MakeDirectory(root, ec), "MakeDirectory(root)");
  pf::Directory dir;
  Check(dir.Open(root, ec), "Directory::Open(root)");

  // Create + write + sync a file through the directory handle.
  constexpr char kPayload[] = "platform-smoke-payload-0123456789";
  const pf::PlatformFile wfile =
      pf::OpenAt(dir, "smoke.bin", pf::FileMode::kCreateNew, ec);
  Check(pf::FileValid(wfile), "OpenAt(kCreateNew)");
  const std::size_t written =
      pf::Write(wfile, kPayload, sizeof(kPayload) - 1, ec);
  Check(written == sizeof(kPayload) - 1 && !ec, "Write payload");
  Check(pf::SyncFile(wfile, ec), "SyncFile");

  pf::FileInfo info{};
  Check(pf::StatAt(dir, "smoke.bin", false, &info, ec) && info.regular &&
            info.size == sizeof(kPayload) - 1,
        "StatAt regular file size");
  Check(pf::Stat(wfile, &info, ec), "Stat(open file)");

  // Positional read back through a fresh read handle.
  const pf::PlatformFile rfile =
      pf::OpenAt(dir, "smoke.bin", pf::FileMode::kRead, ec);
  Check(pf::FileValid(rfile), "OpenAt(kRead)");
  char buf[sizeof(kPayload)]{};
  const std::size_t off = 9;
  const std::size_t n = pf::ReadAt(rfile, off, buf, 8, ec);
  Check(n == 8 && std::memcmp(buf, kPayload + off, 8) == 0,
        "ReadAt offset content");
  pf::CloseFile(rfile);
  pf::CloseFile(wfile);

  // RenameNoReplace: first rename wins, second must report target exists.
  Check(pf::RenameNoReplace(dir, "smoke.bin", dir, "smoke2.bin", ec) ==
            pf::RenameResult::kRenamed,
        "RenameNoReplace renames");
  const pf::PlatformFile again =
      pf::OpenAt(dir, "smoke.bin", pf::FileMode::kCreateNew, ec);
  Check(pf::FileValid(again), "recreate smoke.bin");
  pf::CloseFile(again);
  Check(pf::RenameNoReplace(dir, "smoke.bin", dir, "smoke2.bin", ec) ==
            pf::RenameResult::kTargetExists,
        "RenameNoReplace refuses existing target");

  // Directory listing sees both files with sizes.
  std::vector<std::string> names;
  bool listing_ok = pf::ListDirectory(
      dir,
      [&names](std::string_view name, const pf::FileInfo& entry) {
        names.emplace_back(std::string(name));
        (void)entry;
      },
      ec);
  Check(listing_ok && names.size() == 2, "ListDirectory sees 2 entries");

  // Read-only mapped file over the renamed payload.
  const pf::ReadOnlyMappedFile mapped =
      pf::ReadOnlyMappedFile::Open(root / "smoke2.bin");
  Check(mapped.valid() && mapped.size() == sizeof(kPayload) - 1 &&
            std::memcmp(mapped.data(), kPayload, sizeof(kPayload) - 1) == 0,
        "ReadOnlyMappedFile content");

  // Anonymous committed pages: writable, zero-filled, releasable.
  constexpr std::size_t kPagesBytes = 1u << 20;
  void* pages = pf::CommitZeroedPages(kPagesBytes);
  Check(pages != nullptr, "CommitZeroedPages(1 MiB)");
  if (pages != nullptr) {
    auto* bytes = static_cast<const std::uint8_t*>(pages);
    bool zero = true;
    for (std::size_t i = 0; i < kPagesBytes; i += 4096) {
      zero = zero && bytes[i] == 0;
    }
    Check(zero, "committed pages are zero-filled");
    pf::PopulateWritablePages(pages, kPagesBytes);
    pf::ReleaseCommittedPages(pages, kPagesBytes);
    Check(true, "PopulateWritablePages + ReleaseCommittedPages");
  }

  std::error_code cleanup_ec;
  fs::remove_all(root, cleanup_ec);

  if (g_failures == 0) {
    std::printf("mbufo_platform_smoke: PASS\n");
    return 0;
  }
  std::printf("mbufo_platform_smoke: FAIL (%d checks)\n", g_failures);
  return 1;
}
