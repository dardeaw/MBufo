#pragma once

// Minimal synchronous adapter over Mike's XRT backend table (see
// xrt_backend.hpp): one fixed-shape block-float GEMM program family
// (tokens x K x 1024) with pinned, userptr-imported buffers that the GPU
// writes/reads directly. Used by the NPU slice-assist path; the HRX
// engine remains the default everywhere else.
//
// Layout/license note: the backend table and kernel designs follow
// gufo-org/gufo (MIT) via mikealanni's fork; see THIRD_PARTY_NOTICES.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace mbufo::core::npu::mike {

/// GPU encode: F16 activations -> block-float A staging (9 bytes / 8 values).
void EncodeActivations(const __half* x, std::size_t ldx, std::uint32_t tokens,
                       std::uint32_t k_slice, std::uint32_t k_offset,
                       std::uint32_t k_valid, void* dst, hipStream_t stream);
/// GPU encode: Q8_0 weight rows [row0, row0+cols) -> block-float B staging.
void EncodeWeights(const void* q8, std::uint32_t k_total, std::uint32_t row0,
                   std::uint32_t cols, std::uint32_t k_slice,
                   std::uint32_t k_offset, std::uint32_t k_valid, void* dst,
                   hipStream_t stream);
/// GPU decode: block-float C stream -> F32 rows at (pitch, col0).
void DecodeOutput(const void* src, float* out, std::uint32_t tokens,
                  std::uint32_t cols, std::size_t out_pitch, std::uint32_t col0,
                  hipStream_t stream);

class MikeGemm {
public:
  struct Config {
    std::string xclbin;
    std::string insts;  // program 0 instruction stream
    std::uint32_t tokens{2048};
    std::uint32_t k{2304};
    std::uint32_t n{1024};
  };

  static std::unique_ptr<MikeGemm> Create(const Config& config,
                                          std::string* error);
  ~MikeGemm();

  MikeGemm(const MikeGemm&) = delete;
  MikeGemm& operator=(const MikeGemm&) = delete;

  /// Another instruction stream for the same kernel (different K).
  /// Returns program id (>0) or -1.
  int AddProgram(const std::string& insts, std::string* error);

  [[nodiscard]] std::size_t ABytes(std::uint32_t k) const noexcept;
  [[nodiscard]] std::size_t BBytes(std::uint32_t k) const noexcept;
  [[nodiscard]] std::size_t CBytes() const noexcept;
  [[nodiscard]] std::uint32_t tokens() const noexcept { return config_.tokens; }

  /// Pinned buffer imported into the NPU (userptr): GPU-visible and
  /// NPU-visible with no copies. Returns id or -1.
  int NewBuffer(std::size_t bytes, std::string* error);
  void* Host(int id) const;
  void* Device(int id) const;  // GPU pointer to the pinned memory
  void SyncToDevice(int id);
  void SyncFromDevice(int id);

  /// Synchronous run: A x B[i] -> C[i] for i in [0, count) on `program`.
  /// Blocks until the NPU finishes all runs.
  bool Run(int a_id, const int* b_ids, const int* c_ids, int count, int program,
           std::string* error);

  /// Async run handles (bank/deferred mode): SubmitAsync starts the runs
  /// and returns immediately; WaitRuns blocks until they complete.
  struct AsyncRun {
    void* handle{nullptr};
    const void* c_device{nullptr};
  };
  bool SubmitAsync(int a_id, const int* b_ids, const int* c_ids, int count,
                   int program, std::vector<AsyncRun>* out_runs,
                   std::string* error);
  bool WaitRuns(const AsyncRun* runs, int count, std::string* error);

  // Exposed for the .cpp helpers; not part of the stable surface.
  struct Impl;

private:
  MikeGemm() = default;
  std::unique_ptr<Impl> impl_;
  Config config_;
};

}  // namespace mbufo::core::npu::mike
