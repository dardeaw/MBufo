#include "src/core/platform/device_memory.hpp"

#if defined(_WIN32)
#include <dxgi1_4.h>
#include <pdh.h>
#include <pdhmsg.h>
#include <windows.h>

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <string>
#include <vector>
#endif

namespace mbufo::platform {

#if defined(_WIN32)
namespace {

template<typename T>
struct ComRef {
  T* ptr{nullptr};
  ComRef() = default;
  ComRef(const ComRef&) = delete;
  ComRef& operator=(const ComRef&) = delete;
  ~ComRef() {
    if (ptr != nullptr)
      ptr->Release();
  }
};

/// GPU memory this process has committed, as Task Manager counts it. DXGI's
/// CurrentUsage leaves out allocations shared with the NPU.
std::optional<std::uint64_t> CommittedBytes() {
  static std::mutex mutex;
  static PDH_HQUERY query = nullptr;
  static PDH_HCOUNTER counter = nullptr;
  const std::lock_guard<std::mutex> lock(mutex);
  if (query == nullptr) {
    PDH_HQUERY opened = nullptr;
    if (PdhOpenQueryW(nullptr, 0, &opened) != ERROR_SUCCESS)
      return std::nullopt;
    const std::wstring path = L"\\GPU Process Memory(pid_" +
                              std::to_wstring(GetCurrentProcessId()) +
                              L"_*)\\Total Committed";
    if (PdhAddEnglishCounterW(opened, path.c_str(), 0, &counter) !=
        ERROR_SUCCESS) {
      PdhCloseQuery(opened);
      return std::nullopt;
    }
    query = opened;
  }
  if (PdhCollectQueryData(query) != ERROR_SUCCESS)
    return std::nullopt;
  DWORD bytes = 0, count = 0;
  if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count,
                                   nullptr) != static_cast<LONG>(PDH_MORE_DATA))
    return std::nullopt;
  std::vector<std::byte> buffer(bytes);
  auto* items = reinterpret_cast<PDH_FMT_COUNTERVALUE_ITEM_W*>(buffer.data());
  if (PdhGetFormattedCounterArrayW(counter, PDH_FMT_LARGE, &bytes, &count,
                                   items) != ERROR_SUCCESS)
    return std::nullopt;
  std::uint64_t total = 0;
  for (DWORD i = 0; i < count; ++i)
    total += static_cast<std::uint64_t>(items[i].FmtValue.largeValue);
  return total;
}

}  // namespace

std::optional<DeviceMemoryInfo> QueryDeviceMemory() noexcept {
  ComRef<IDXGIFactory1> factory;
  if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory1),
                                reinterpret_cast<void**>(&factory.ptr))))
    return std::nullopt;
  for (UINT i = 0;; ++i) {
    ComRef<IDXGIAdapter1> adapter;
    if (factory.ptr->EnumAdapters1(i, &adapter.ptr) != S_OK)
      return std::nullopt;
    DXGI_ADAPTER_DESC1 desc{};
    if (FAILED(adapter.ptr->GetDesc1(&desc)) ||
        (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0)
      continue;
    ComRef<IDXGIAdapter3> adapter3;
    if (FAILED(adapter.ptr->QueryInterface(
            __uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&adapter3.ptr))))
      continue;
    DeviceMemoryInfo info;
    for (const auto group : {DXGI_MEMORY_SEGMENT_GROUP_LOCAL,
                             DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL}) {
      DXGI_QUERY_VIDEO_MEMORY_INFO segment{};
      if (FAILED(adapter3.ptr->QueryVideoMemoryInfo(0, group, &segment)))
        continue;
      info.budget_bytes += segment.Budget;
      info.usage_bytes += segment.CurrentUsage;
    }
    if (info.budget_bytes == 0)
      continue;
    if (const auto committed = CommittedBytes())
      info.usage_bytes = std::max(info.usage_bytes, *committed);
    return info;
  }
}
#else
std::optional<DeviceMemoryInfo> QueryDeviceMemory() noexcept {
  return std::nullopt;
}
#endif

}  // namespace mbufo::platform
