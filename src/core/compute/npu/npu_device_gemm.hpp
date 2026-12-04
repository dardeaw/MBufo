#pragma once
// GEMM with the activations resident on the device (P1 of
// docs/NPU_ALL_NPU_HANDOFF.md).
//
// A matrix lives in a bf16 buffer object, laid out as row chunks of 256 rows;
// inside a chunk, column slices of 1024; each slice is one contiguous [256 x
// 1024] block. That is exactly the block a GEMM kernel reads as its A operand
// (a 64- or 128-row kernel reads a sub-range of it) and exactly the block it
// writes as its output, so the output of one Linear is the input of the next
// with no host step. The only CPU work is the fp32 <-> bf16 copy at the model
// boundary (Upload / Download).
//
// Run() multiplies by an already packed Q8 weight matrix (resident BOs, every
// block 1024x1024; pack with force_1024_blocks). The K blocks' partial outputs,
// and the bias, are summed on the device:
//
//  * Sum path (P1b, preferred). The same GEMM cores are used as an adder: only
//  the instruction stream differs
//    (e10_quant_gemm.py, variants "pitch4", "sum", "sum_pitch4"). The partial
//    outputs are written by the "pitch4" GEMM streams into four interleaved
//    slots per row of a workspace, and a "sum" stream adds four slots (B is a
//    constant selector matrix: identity tiles where they pick the slot's tile,
//    zero elsewhere). More than four operands are summed in two levels (up to
//    16). All streams are loaded with the ORDINARY kernel's xclbin, so the
//    hardware context never changes (a different xclbin costs ~1.25 ms per
//    switch). The bias is one more operand, produced by a GEMM block whose A
//    has a 1 in column 0 and whose weight holds the bias in row 0.
//  * Add path (fallback, P1). One bf16 add kernel (`add_bf16_262144`) per
//  256x1024 block; it is a different
//    xclbin, so every Run that needs a sum pays two context switches.
//
// Rows at or beyond `rows` of a matrix are undefined (they may hold stale
// data): every operation here is row-independent and Download ignores them.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_device_hrx.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

struct NpuDeviceMatrix {
  static constexpr std::size_t kRowChunk = 256;
  static constexpr std::size_t kColSlice = 1024;
  static constexpr std::size_t kBlockBytes =
      kRowChunk * kColSlice * sizeof(std::uint16_t);

  std::size_t rows{0};  ///< logical
  std::size_t cols{0};
  std::size_t rows_pad{0};  ///< multiples of 256 and 1024
  std::size_t cols_pad{0};
  std::unique_ptr<hrx::ext::bo> bo;

  [[nodiscard]] std::size_t BlockOffset(std::size_t chunk,
                                        std::size_t slice) const noexcept {
    return (chunk * (cols_pad / kColSlice) + slice) * kBlockBytes;
  }
  [[nodiscard]] std::size_t bytes() const noexcept {
    return rows_pad * cols_pad * sizeof(std::uint16_t);
  }
};

/// Bias of a Linear, resident on the device: for each 1024-column slice a [256
/// x 1024] bf16 block with every row equal to that slice of the bias (0.5 MB
/// per slice). The add path adds it directly; the sum path passes it as A
/// through a GEMM stream whose weight is one shared identity block (`bias_rows
/// @ I = bias_rows`) to get it into an operand slot.
/// gamma ++ beta of a 1024-wide LayerNorm as bf16 (2048 values), resident.
struct NpuDeviceAffine {
  std::unique_ptr<hrx::ext::bo> gb;
  /// overlay LayerNorm: beta replicated over 256 rows (one device block)
  std::unique_ptr<hrx::ext::bo> beta_rows;
};

struct NpuDeviceBias {
  std::size_t n{0};
  std::size_t slices{0};
  std::unique_ptr<hrx::ext::bo> blocks;
  /// Per 1024-slice: any non-zero entry? (an all-zero slice needs no add; the
  /// LM head's bias only masks the padded vocabulary in its last slice.)
  std::vector<std::uint8_t> nonzero;
};

class NpuDeviceGemm {
public:
  explicit NpuDeviceGemm(NpuQuantGemmEngine* engine) : engine_(engine) {}

  /// Loads whatever is available in the engine's kernel directory: the sum-mode
  /// streams (preferred) and/or the add kernel. False (and Ready() false) if
  /// neither is there.
  [[nodiscard]] bool Init(std::string* error);
  [[nodiscard]] bool Ready() const noexcept { return ready_; }
  [[nodiscard]] bool UsesSumPath() const noexcept { return sum_ready_; }
  /// Forces the add-kernel path (for comparison); only meaningful when the add
  /// kernel is loaded.
  void DisableSumPath() noexcept { sum_ready_ = false; }

  /// fp32 [rows, cols] row-major -> device matrix (CPU: conversion and
  /// re-layout only).
  [[nodiscard]] bool Upload(const float* x, std::size_t rows, std::size_t cols,
                            NpuDeviceMatrix* out, std::string* error);
  /// Device matrix -> fp32 [rows, cols] row-major.
  void Download(const NpuDeviceMatrix& m, float* out) const;

  /// Builds the device-side bias (fp32 [n]). CPU work, once per weight.
  [[nodiscard]] bool MakeBias(const float* bias, std::size_t n,
                              NpuDeviceBias* out, std::string* error);

  /// C[rows, W.N] = A[rows, W.K] @ W (+ bias). `npu_ms` accumulates the chain
  /// time.
  /// With `residual` (a device matrix of the output's shape) the result is C =
  /// A @ W + bias + residual: the residual is one more operand of the same
  /// on-device sum, so it costs one dispatch and no extra pass.
  [[nodiscard]] bool Run(const NpuDeviceMatrix& a, const QuantWeightMatrix& w,
                         NpuDeviceMatrix* c, double* npu_ms, std::string* error,
                         const NpuDeviceBias* bias = nullptr,
                         const NpuDeviceMatrix* residual = nullptr);

  /// Element-wise GELU (tanh form, IRON kernel) of a device matrix, one
  /// 256x1024 block per dispatch. The kernel is a different xclbin than the
  /// GEMM: it costs a hardware-context switch on each side.
  [[nodiscard]] bool Gelu(const NpuDeviceMatrix& in, NpuDeviceMatrix* out,
                          double* npu_ms, std::string* error);
  /// Row-wise LayerNorm without scale and shift (IRON kernel, eps 1e-5) of a
  /// matrix exactly 1024 columns wide. The scale and shift are applied by a
  /// Linear with a diagonal weight (see NpuLayerNormOp).
  [[nodiscard]] bool LayerNorm(const NpuDeviceMatrix& in, NpuDeviceMatrix* out,
                               double* npu_ms, std::string* error);
  /// LayerNorm with scale and shift in one kernel (custom AIE2P kernel, eps
  /// 1e-5, the row rounded to bf16 once): replaces LayerNorm + a diagonal
  /// Linear. `MakeAffine` stores gamma and beta (1024 each) for it.
  [[nodiscard]] bool MakeAffine(const float* gamma, const float* beta,
                                NpuDeviceAffine* out, std::string* error);
  [[nodiscard]] bool LayerNormAffine(const NpuDeviceMatrix& in,
                                     const NpuDeviceAffine& affine,
                                     NpuDeviceMatrix* out, double* npu_ms,
                                     std::string* error);
  [[nodiscard]] bool HasLayerNormAffine() const noexcept {
    return ln_affine_ready_;
  }
  /// RMSNorm over 1024-wide rows (vendor kernel, eps 1e-6) with a weight vector
  /// (`MakeRmsWeight` stores it as bf16), and element-wise a*b of two device
  /// matrices of one shape (the SwiGLU gate).
  [[nodiscard]] bool MakeRmsWeight(const float* w, NpuDeviceAffine* out,
                                   std::string* error,
                                   std::size_t count = 1024);
  // `count` may be up to 4096 (cross-slice RMSNorm: weight spans the slices).
  [[nodiscard]] bool RmsNorm(const NpuDeviceMatrix& in,
                             const NpuDeviceAffine& weight,
                             NpuDeviceMatrix* out, double* npu_ms,
                             std::string* error, std::size_t width = 1024);
  [[nodiscard]] bool RmsNormWide(const NpuDeviceMatrix& in,
                                 const NpuDeviceAffine& weight,
                                 NpuDeviceMatrix* out, double* npu_ms,
                                 std::string* error, std::size_t width);
  /// out = silu(gate) * up in one dispatch per block (overlay image only).
  [[nodiscard]] bool HasSwiGlu() const;
  [[nodiscard]] bool SwiGlu(const NpuDeviceMatrix& gate,
                            const NpuDeviceMatrix& up, NpuDeviceMatrix* out,
                            double* npu_ms, std::string* error);
  /// Device-side KV append (overlay only): row 0 of `src` (one 1024-wide
  /// slice) is written to row `dst_row` of `dst` by an m64 add against a zero
  /// block, so rows dst_row+1..dst_row+63 receive src rows 1..63 (zero in
  /// decode; the caller keeps dst_row + 64 inside the buffer).
  [[nodiscard]] bool HasDeviceAppend() const;
  /// True while the session defers dispatches (see HrxSession::SetDeferred).
  [[nodiscard]] bool Deferring() const;
  [[nodiscard]] bool AppendRowDevice(const NpuDeviceMatrix& src,
                                     NpuDeviceMatrix* dst, std::size_t dst_row,
                                     std::string* error);
  /// out = a + b over the first 64 rows (overlay m64 add; decode vectors).
  [[nodiscard]] bool AddRows64(const NpuDeviceMatrix& a,
                               const NpuDeviceMatrix& b, NpuDeviceMatrix* out,
                               std::string* error);
  /// A 2048-wide constant that carries a context length n in the layout the
  /// overlay attention reads (int32 in row 1 of each column's query block);
  /// rewritten (after a flush of pending dispatches) only when n changes.
  [[nodiscard]] const NpuDeviceMatrix* LengthCarrier(std::size_t n,
                                                     std::string* error);
  /// 2048-wide constant: 1.0 in row 0, zero elsewhere. Rows 1.. of a decode
  /// activation are not zero in deeper layers (attention writes garbage rows),
  /// so the query is masked (mul) before the length carrier is added.
  [[nodiscard]] const NpuDeviceMatrix* RowZeroMask(std::string* error);
  [[nodiscard]] bool Mul(const NpuDeviceMatrix& a, const NpuDeviceMatrix& b,
                         NpuDeviceMatrix* out, double* npu_ms,
                         std::string* error);
  /// Rotary embedding (HF two-halves layout) of every head_dim-wide head of the
  /// matrix, positions pos0, pos0+1, ... down the rows. head_dim 128 or 64;
  /// `theta` is the base (Qwen3: 1e6). All 1024-column slices share the angles.
  [[nodiscard]] bool Rope(const NpuDeviceMatrix& in, std::size_t head_dim,
                          std::size_t pos0, double theta, NpuDeviceMatrix* out,
                          double* npu_ms, std::string* error);
  [[nodiscard]] bool HasRope(std::size_t head_dim) const noexcept {
    return head_dim == 128 ? rope128_ready_ : head_dim == 64 && rope64_ready_;
  }
  [[nodiscard]] bool HasRmsNorm(std::size_t width = 1024) const noexcept {
    if (width == 1024)
      return rms_ready_;
    if (width == 128)
      return rms128_ready_;
    return width % 1024 == 0 && width / 1024 >= 2 && width / 1024 <= 4 &&
           rmsx_ready_[width / 1024 - 2];
  }
  [[nodiscard]] bool HasMul() const noexcept { return mul_ready_; }
  /// Other element-wise activations, each its own xclbin like GELU.
  enum class Act : std::uint8_t { kGelu, kTanh, kSigmoid, kSilu };
  [[nodiscard]] bool Activate(Act a, const NpuDeviceMatrix& in,
                              NpuDeviceMatrix* out, double* npu_ms,
                              std::string* error);
  [[nodiscard]] bool HasAct(Act a) const noexcept {
    return act_ready_[static_cast<std::size_t>(a)];
  }
  [[nodiscard]] bool HasGelu() const noexcept { return gelu_ready_; }
  [[nodiscard]] bool HasLayerNorm() const noexcept { return ln_ready_; }

  /// Sizes (and allocates) a device matrix for `rows` x `cols` without writing
  /// it.
  [[nodiscard]] bool Allocate(std::size_t rows, std::size_t cols,
                              NpuDeviceMatrix* m, std::string* error) {
    return EnsureMatrix(rows, cols, m, error);
  }
  /// Index of the first maximum over row 0 of a device matrix (one core, scalar
  /// scan of every 1024-column slice; kernel `argmax_dev_bf16_<cols_pad>`,
  /// built by e26_argmax_export.py with ARGMAX_LAYOUT=device).
  [[nodiscard]] bool ArgMax(const NpuDeviceMatrix& m, std::uint32_t* index,
                            std::string* error);
  [[nodiscard]] bool HasArgMax(std::size_t cols) const;
  /// The 64 largest elements of a one-row matrix (value descending, lower
  /// index first on ties), computed on the device in one pass.
  static constexpr std::size_t kTopK = 64;
  [[nodiscard]] bool TopK(const NpuDeviceMatrix& m, std::uint32_t* index,
                          float* value, std::string* error);
  [[nodiscard]] bool HasTopK(std::size_t cols) const;
  /// Mean of the first `n` rows of a matrix exactly 1024 columns wide (n <=
  /// 2048), as a one-row device matrix. Rows from n up to the next 256 are
  /// cleared first (the kernel sums whole 256-row blocks); kernels
  /// `colsum_c<k>_bf16`.
  [[nodiscard]] bool MeanRows(NpuDeviceMatrix* in, std::size_t n,
                              NpuDeviceMatrix* out, double* npu_ms,
                              std::string* error);
  [[nodiscard]] bool HasMeanRows() const;
  /// Raw bf16 copy of rows between device matrices of the same width (data
  /// movement only, no arithmetic).
  [[nodiscard]] bool CopyRows(const NpuDeviceMatrix& src, std::size_t src_row0,
                              NpuDeviceMatrix* dst, std::size_t dst_row0,
                              std::size_t n, std::string* error);
  /// Rows [row0, row0 + n) of a device matrix as fp32 [n, cols].
  void DownloadRows(const NpuDeviceMatrix& m, std::size_t row0, std::size_t n,
                    float* out) const;

private:
  struct Family {
    const char* base;  ///< the ordinary kernel, e.g. "q8_1024x1024_m128"
    std::size_t rows;
    double cost_us;
    bool sum_ok{false};
    NpuQuantMode mode{NpuQuantMode::kQ8Bfp16};
  };

  bool RunUnary(
      const char* kernel, const NpuDeviceMatrix& in, NpuDeviceMatrix* out,
      double* npu_ms, std::string* error, const hrx::bo* middle = nullptr,
      const NpuDeviceMatrix* second = nullptr,
      const std::vector<std::unique_ptr<hrx::ext::bo>>* per_chunk = nullptr);
  bool EnsureMatrix(std::size_t rows, std::size_t cols, NpuDeviceMatrix* m,
                    std::string* error);
  bool EnsureBuffer(std::unique_ptr<hrx::ext::bo>* bo, std::size_t bytes,
                    std::string* error);
  bool RunAddPath(const NpuDeviceMatrix& a, const QuantWeightMatrix& w,
                  NpuDeviceMatrix* c, double* npu_ms, std::string* error,
                  const NpuDeviceBias* bias);
  bool RunLongKPath(const NpuDeviceMatrix& a, const QuantWeightMatrix& w,
                    NpuDeviceMatrix* c, double* npu_ms, std::string* error,
                    const NpuDeviceMatrix* residual, const NpuDeviceBias* bias);
  bool RunSumPath(const NpuDeviceMatrix& a, const QuantWeightMatrix& w,
                  NpuDeviceMatrix* c, double* npu_ms, std::string* error,
                  const NpuDeviceBias* bias, const NpuDeviceMatrix* residual,
                  const Family& fam);

  NpuQuantGemmEngine* engine_;
  bool ready_{false};
  bool add_ready_{false};
  bool sum_ready_{false};
  /// What the RoPE angle table currently holds: the same (head_dim, position,
  /// theta, rows) is reused by every layer and by the query and key RoPE of a
  /// decode step.
  struct RopeKey {
    std::size_t head_dim{0}, pos0{0}, rows{0};
    double theta{0};
    bool valid{false};
  } rope_key_;
  bool gelu_ready_{false};
  bool act_ready_[4] = {false, false, false, false};
  bool ln_ready_{false};
  bool ln_affine_ready_{false};
  std::unique_ptr<hrx::ext::bo> argmax_state_, topk_state_, mean_scale_;
  bool rms_ready_{false};
  bool rms128_ready_{false};
  bool rmsx_ready_[3]{false, false, false};  // cross-slice widths 2048..4096
  bool rope128_ready_{false};
  bool rope64_ready_{false};
  std::vector<std::unique_ptr<hrx::ext::bo>> rope_angles_;
  bool mul_ready_{false};
  bool ln_overlay_{false};
  NpuDeviceMatrix ln_tmp_;
  std::unique_ptr<hrx::ext::bo> zero64_;
  NpuDeviceMatrix length_carrier_, row_mask_;
  std::size_t length_value_{0};
  Family fams_[6] = {
      {"q8_1024x1024", 64, 60.0, false, NpuQuantMode::kQ8Bfp16},
      {"q8_1024x1024_m128", 128, 80.0, false, NpuQuantMode::kQ8Bfp16},
      {"q8_1024x1024_m256", 256, 122.0, false, NpuQuantMode::kQ8Bfp16},
      {"q4_1024x1024", 64, 60.0, false, NpuQuantMode::kQ4Q4nx},
      {"q4_1024x1024_m128", 128, 80.0, false, NpuQuantMode::kQ4Q4nx},
      {"q4_1024x1024_m256", 256, 122.0, false, NpuQuantMode::kQ4Q4nx}};
  std::unique_ptr<hrx::ext::bo> selector_;  ///< constant B of the sum streams
  std::unique_ptr<hrx::ext::bo> selector_q4_;  ///< the same in q4nx
  QuantWeightMatrix eye_w_q4_;
  QuantWeightMatrix
      eye_w_;  ///< shared 1024x1024 identity weight (bias through the sum path)
  // add path
  std::vector<std::unique_ptr<hrx::ext::bo>> partials_;
  std::unique_ptr<hrx::ext::bo> scratch_[2];
  // sum path workspaces, keyed by the operand count (unused slots must stay
  // zero)
  std::map<std::size_t, std::unique_ptr<hrx::ext::bo>> ws0_, ws1_;
};

}  // namespace mbufo::core::npu