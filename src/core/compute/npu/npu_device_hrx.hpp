#pragma once
// HrxSession: real NPU open/register/load/run/sync over hrx +
// npu_xclbin_manager. Compiled only with MBUFO_ENABLE_NPU (needs FastFlow SDK
// headers + libhrx).

#include <climits>  // first: SDK npu_cmd.hpp uses UCHAR_MAX without including it
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "hrx_cpp/hrx_cpp.hpp"
#include "npu_utils/npu_utils_hrx.hpp"

namespace mbufo::core::npu {

/// RAII wrapper for a built HRX executable handle.
struct HrxExecutable {
  hrx_executable_t exe{nullptr};
  std::uint32_t ordinal{0};

  HrxExecutable() = default;
  HrxExecutable(hrx_executable_t e, std::uint32_t ord) noexcept
      : exe(e), ordinal(ord) {}
  ~HrxExecutable() { Reset(); }

  HrxExecutable(HrxExecutable&& other) noexcept
      : exe(other.exe), ordinal(other.ordinal) {
    other.exe = nullptr;
    other.ordinal = 0;
  }
  HrxExecutable& operator=(HrxExecutable&& other) noexcept {
    if (this != &other) {
      Reset();
      exe = other.exe;
      ordinal = other.ordinal;
      other.exe = nullptr;
      other.ordinal = 0;
    }
    return *this;
  }
  HrxExecutable(const HrxExecutable&) = delete;
  HrxExecutable& operator=(const HrxExecutable&) = delete;

  void Reset() noexcept {
    if (exe != nullptr) {
      hrx_executable_release(exe);
      exe = nullptr;
    }
    ordinal = 0;
  }
};

/// One NPU device handle + its xclbin/executable registry. Not thread-safe by
/// itself: callers serialize via NpuDeviceLock / NpuScheduler.
class HrxSession {
public:
  /// Open device `index`, probe with a synchronize. Null + error on failure.
  static std::unique_ptr<HrxSession> Open(int index, std::string* error);
  ~HrxSession();

  HrxSession(const HrxSession&) = delete;
  HrxSession& operator=(const HrxSession&) = delete;

  /// Legacy xclbin registration (npu_xclbin_manager).
  bool RegisterXclbin(const std::string& name, const std::string& path,
                      std::string* error);

  /// Build and cache an IRON executable directly from `.xclbin` + `.insts.bin`.
  bool LoadIronKernel(const std::string& name, const std::string& xclbin_path,
                      const std::string& insts_path, std::string* error);
  /// Same, from an in-memory instruction stream (already patched by the
  /// caller).
  bool LoadIronKernelWords(const std::string& name,
                           const std::string& xclbin_path,
                           const std::vector<std::uint32_t>& words,
                           std::string* error);
  void UnloadIronKernel(const std::string& name);
  void ClearIronKernels();
  [[nodiscard]] bool HasIronKernel(const std::string& name) const;

  /// Allocate a persistent-mapped zeroed HRX BO of `bytes` size.
  [[nodiscard]] std::unique_ptr<hrx::ext::bo> AllocBo(std::size_t bytes,
                                                      std::string* error);

  /// Dispatch one loaded IRON kernel synchronously with ordered BO bindings.
  bool RunKernelSync(const std::string& name,
                     const std::vector<const hrx::bo*>& bindings,
                     std::string* error);

  /// Record a sequence of IRON kernel dispatches and wait once for the chain.
  bool RunKernelChain(
      const std::vector<std::pair<std::string, std::vector<const hrx::bo*>>>&
          steps,
      std::string* error);

  /// Deferred submission: while `SetDeferred(true)`, RunKernelChain only
  /// records its dispatches into the stream (flushed every few dispatches so
  /// the device runs while the host keeps building) and returns at once.
  /// `FlushPending` submits and waits for everything recorded; every other
  /// synchronous entry point (RunKernelSync, a non-deferred chain, Sync,
  /// AllocBo-free paths that call it) flushes first. Host reads/writes of a BO
  /// a pending dispatch uses must be preceded by FlushPending.
  void SetDeferred(bool on) noexcept { defer_ok_ = on; }
  [[nodiscard]] bool deferred() const noexcept { return defer_ok_; }
  [[nodiscard]] bool has_pending() const noexcept { return !pending_.empty(); }
  bool FlushPending(std::string* error);
  /// Start the recorded dispatches on the device without waiting (the host can
  /// keep working; `FlushPending` still has to run before touching their BOs).
  bool Kick(std::string* error);

  /// Dispatch accounting (a diagnostic for the perf backlog): chains executed,
  /// kernel dispatches, how often consecutive dispatches used different
  /// kernels (a different xclbin means a hardware-context switch), and the wall
  /// time spent waiting for chains.
  struct ChainStats {
    std::uint64_t chains{0}, dispatches{0}, transitions{0};
    double wall_ms{0};
    std::map<std::string, std::pair<std::uint64_t, std::uint64_t>>
        per_kernel;  ///< name -> {dispatches, transitions into it}
  };
  [[nodiscard]] const ChainStats& chain_stats() const noexcept {
    return chain_stats_;
  }
  void ResetChainStats() { chain_stats_ = ChainStats{}; }

  /// Block until the device is idle.
  bool Sync(std::string* error);

  /// Bytes handed out by AllocBo over the session's life (frees are not
  /// subtracted: a diagnostic).
  [[nodiscard]] std::uint64_t allocated_bytes() const noexcept {
    return allocated_bytes_;
  }

  npu_app_manager* App(const std::string& name);
  bool HasApp(const std::string& name) const;
  std::string device_info() const;

private:
  ChainStats chain_stats_;
  bool defer_ok_{false};
  std::vector<hrx::run> pending_;
  std::size_t unflushed_{0};
  std::string last_kernel_;
  std::uint64_t allocated_bytes_{0};
  HrxSession(hrx::device dev, int index);
  hrx::device device_;
  npu_xclbin_manager mgr_;
  std::unordered_map<std::string, npu_app_manager*> apps_;
  std::unordered_map<std::string, HrxExecutable> iron_kernels_;
  int index_;
};

}  // namespace mbufo::core::npu
