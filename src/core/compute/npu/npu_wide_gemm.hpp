#pragma once
// One-dispatch Q8 GEMM for widths that are multiples of 768 (kernel
// q8_wide768, assets/e41_gemm_wide_export.py): C[M, N] = A[M, K] @ W[N, K]^T
// without padding to 1024 blocks. One xclbin serves every shape; each
// (K, N, rows) has its own instruction stream, and a shape without one is not
// supported. Run() may be called from several threads: the host work of one
// then overlaps the dispatches of another.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <tuple>
#include <vector>

#include "src/core/compute/npu/npu_device_hrx.hpp"

namespace mbufo::core::npu {

class NpuWideGemm {
public:
  static constexpr std::size_t kUnitN = 768, kMaxRows = 256, kRowStep = 64;
  static constexpr std::size_t kQueue = 8;  ///< dispatches in flight

  /// A matrix in the kernel's tile order, resident on the device.
  struct Matrix {
    std::size_t K{0}, N{0}, padded_n{0};
    std::unique_ptr<hrx::ext::bo> bo;
  };
  /// Receives row `row` of a product as BF16; called from many threads.
  using Sink = std::function<void(std::size_t row, const std::uint16_t* c)>;

  /// Null when `dir` holds no such kernel.
  [[nodiscard]] static std::unique_ptr<NpuWideGemm> Open(
      HrxSession* session, const std::string& dir);

  [[nodiscard]] bool Supports(std::size_t K, std::size_t N) const;
  [[nodiscard]] std::shared_ptr<const Matrix> Pack(const float* w_nk,
                                                   std::size_t N, std::size_t K,
                                                   std::string* error) const;
  /// `device` is held while this run uses the session.
  [[nodiscard]] bool Run(const float* a, std::size_t M, const Matrix& w,
                         const Sink& sink, std::mutex& device, double* npu_ms,
                         std::string* error);

private:
  struct Io {
    std::unique_ptr<hrx::ext::bo> a, c;
    std::unique_ptr<hrx::bo> a_view, c_view;
    std::size_t a_bytes{0}, c_bytes{0};
  };
  using Lane = std::array<Io, kQueue>;  ///< buffers of one run
  NpuWideGemm(HrxSession* session, std::string dir)
      : session_(session), dir_(std::move(dir)) {}
  [[nodiscard]] std::string Path(std::size_t K, std::size_t N,
                                 std::size_t rows) const;
  /// Name of the loaded kernel for a shape; empty on failure. This and
  /// Reserve() take `device` only when there is something to load.
  [[nodiscard]] std::string Kernel(std::size_t K, std::size_t N,
                                   std::size_t rows, std::mutex& device,
                                   std::string* error);
  [[nodiscard]] bool Reserve(Io* io, std::size_t a_bytes, std::size_t c_bytes,
                             std::mutex& device, std::string* error) const;

  HrxSession* session_;
  std::string dir_;
  std::map<std::tuple<std::size_t, std::size_t, std::size_t>, std::string>
      loaded_;
  std::mutex mu_;  ///< loaded_ and idle_
  std::vector<std::unique_ptr<Lane>> idle_;
};

}  // namespace mbufo::core::npu