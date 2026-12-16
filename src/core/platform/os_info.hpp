#ifndef MBUFO_CORE_PLATFORM_OS_INFO_HPP_
#define MBUFO_CORE_PLATFORM_OS_INFO_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>

namespace mbufo::platform {

/// OS page size in bytes; never zero.
std::size_t PageSizeBytes();

/// Current process id (GetCurrentProcessId on Windows, getpid elsewhere).
/// For temp/output naming uniqueness; callers must not treat it as a
/// security token.
[[nodiscard]] std::uint64_t ProcessId() noexcept;

/// Best-effort physically available memory in bytes. Linux reports
/// sysconf(_SC_AVPHYS_PAGES) times the page size; Windows reports
/// GlobalMemoryStatusEx available physical memory. Callers layer their own
/// refinements (MemAvailable parsing, cgroup limits) on top. Returns 0
/// when the OS cannot answer.
std::uint64_t AvailableMemoryBytes();

struct HostMemoryInfo {
  std::uint64_t total_bytes{0};
  std::uint64_t available_bytes{0};
};

/// Total/available host memory for budget decisions. Linux parses
/// MemTotal/MemAvailable from /proc/meminfo; other platforms fall back to
/// sysconf/GlobalMemoryStatusEx. Nullopt when neither answers.
[[nodiscard]] std::optional<HostMemoryInfo> QueryHostMemory() noexcept;

}  // namespace mbufo::platform

#endif  // MBUFO_CORE_PLATFORM_OS_INFO_HPP_
