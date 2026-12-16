#include "src/core/platform/os_info.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>

#include <cstdio>
#endif

namespace mbufo::platform {

std::size_t PageSizeBytes() {
#if defined(_WIN32)
  SYSTEM_INFO info{};
  GetSystemInfo(&info);
  return info.dwPageSize != 0 ? static_cast<std::size_t>(info.dwPageSize)
                              : static_cast<std::size_t>(4096);
#else
  const long page_size = ::sysconf(_SC_PAGESIZE);
  return page_size > 0 ? static_cast<std::size_t>(page_size)
                       : static_cast<std::size_t>(4096);
#endif
}

std::uint64_t ProcessId() noexcept {
#if defined(_WIN32)
  return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
  return static_cast<std::uint64_t>(::getpid());
#endif
}

std::uint64_t AvailableMemoryBytes() {
#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (!GlobalMemoryStatusEx(&status))
    return 0;
  return status.ullAvailPhys;
#else
  const long pages = ::sysconf(_SC_AVPHYS_PAGES);
  const long page_size = ::sysconf(_SC_PAGESIZE);
  return (pages > 0 && page_size > 0)
             ? static_cast<std::uint64_t>(pages) * page_size
             : 0;
#endif
}

std::optional<HostMemoryInfo> QueryHostMemory() noexcept {
#if defined(_WIN32)
  MEMORYSTATUSEX status{};
  status.dwLength = sizeof(status);
  if (!GlobalMemoryStatusEx(&status))
    return std::nullopt;
  return HostMemoryInfo{status.ullTotalPhys, status.ullAvailPhys};
#else
  std::uint64_t total = 0, available = 0;
  if (FILE* const file = ::fopen("/proc/meminfo", "r")) {
    char line[128];
    while (::fgets(line, sizeof(line), file) != nullptr) {
      unsigned long long value = 0;
      if (::sscanf(line, "MemTotal: %llu kB", &value) == 1)
        total = value * 1024ULL;
      else if (::sscanf(line, "MemAvailable: %llu kB", &value) == 1)
        available = value * 1024ULL;
    }
    ::fclose(file);
  }
  if (total == 0) {
    const long pages = ::sysconf(_SC_PHYS_PAGES);
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (pages > 0 && page_size > 0)
      total = static_cast<std::uint64_t>(pages) * page_size;
  }
  if (total == 0)
    return std::nullopt;
  if (available == 0)
    available = AvailableMemoryBytes();
  return HostMemoryInfo{total, available};
#endif
}

}  // namespace mbufo::platform
