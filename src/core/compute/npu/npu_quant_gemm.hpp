#pragma once
// Universal NPU2 Shared Quantized GEMM Engine (Q8 bfp16ebs8 & Q4 q4nx).
//
// Powers all 5 models on XDNA2 (AIE2P) within 4 shared hwctx slots:
//   1. EmbeddingGemma 2 (24L)
//   2. Qwen3-TTS 12Hz 1.7B (Talker 28L + CodePredictor 5L + SpeechTokenizer 8L)
//   3. Qwen3-ASR 1.7B (AudioEncoder 24L + Thinker 28L)
//   4. FLUX.2-klein-4B (DiT 5+20L + Qwen3-4B TE 36L)
//   5. Z-Image-Turbo (DiT 30+4L + Qwen3-4B TE 36L)
//
// Compiled only when MBUFO_ENABLE_NPU=ON.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_device_hrx.hpp"
#include "src/core/compute/npu/npu_packed_weights.hpp"
#include "src/core/compute/npu/npu_wide_gemm.hpp"

namespace mbufo::core::npu {

class NpuFlashAttention;

/// Where the time of every Gemm went: `npu_ms` inside the kernel chains, the
/// rest of `wall_ms` is host work (fp32 -> bf16 conversion of A, fp32
/// accumulation of the K blocks, weight staging).
struct NpuGemmStats {
  std::uint64_t calls{0};
  double wall_ms{0.0};
  double npu_ms{0.0};
  double flop{0.0};
  [[nodiscard]] double host_ms() const noexcept { return wall_ms - npu_ms; }
};

enum class NpuQuantMode : std::uint8_t {
  kBf16 = 0,
  kQ8Bfp16 = 1,  ///< W8A16 bfp16ebs8 (9 bytes / 8 weights, 8x8x8 BFP16 MAC)
  kQ4Q4nx = 2,   ///< W4A16 q4nx group=32 -> on-core L1 q4nx_dequant -> mm_bfp
};

[[nodiscard]] inline const char* NpuQuantModeName(NpuQuantMode mode) noexcept {
  switch (mode) {
    case NpuQuantMode::kBf16:
      return "bf16";
    case NpuQuantMode::kQ8Bfp16:
      return "q8_bfp16";
    case NpuQuantMode::kQ4Q4nx:
      return "q4_q4nx";
  }
  return "unknown";
}

/// Constants matching e10_quant_gemm.py.
inline constexpr std::size_t kQuantGemmM = 64;
inline constexpr std::size_t kQ8TileBytes = 64 * 64 * 9 / 8;  // 4608
inline constexpr std::size_t kQ4TileBytes =
    64 * 64 / 2 + 4 * (64 * 64 / 32);                               // 2560
inline constexpr std::size_t kQ8Block256Bytes = 16 * kQ8TileBytes;  // 73,728
inline constexpr std::size_t kQ8Block1024Bytes =
    256 * kQ8TileBytes;                                             // 1,179,648
inline constexpr std::size_t kQ4Block256Bytes = 16 * kQ4TileBytes;  // 40,960
inline constexpr std::size_t kQ4Block1024Bytes = 256 * kQ4TileBytes;  // 655,360

/// Pack one 64x64 tile (given as row-major W_kn[k * ld_n + n]) into Q8
/// bfp16ebs8 (4608B).
void PackTileQ8Bfp16KN(const float* w_kn, std::size_t ld_n,
                       std::uint8_t* out_4608) noexcept;

/// Pack one 64x64 tile (given as row-major W_kn[k * ld_n + n]) into Q4 q4nx
/// (2560B).
void PackTileQ4Q4nxKN(const float* w_kn, std::size_t ld_n,
                      std::uint8_t* out_2560) noexcept;

/// Reference host dequantizer for one Q4 q4nx 64x64 tile back to float
/// W_kn[64*64].
void DequantTileQ4Q4nxToFloatKN(const std::uint8_t* in_2560,
                                float* out_kn_64x64) noexcept;

struct QuantWeightBlock {
  std::size_t k0{0};
  std::size_t n0{0};
  std::size_t block_dim{256};  ///< 1024 or 256
  std::vector<std::uint8_t> host_bytes;
  std::unique_ptr<hrx::ext::bo> bo;  ///< Optional resident HRX BO
  /// Sub-view of the matrix's `arena` (one device buffer per matrix: the
  /// driver caps the number of buffers, ~1017 per process, not their bytes).
  std::unique_ptr<hrx::bo> view;
  [[nodiscard]] const hrx::bo* device() const noexcept {
    return bo ? static_cast<const hrx::bo*>(bo.get()) : view.get();
  }
};

struct QuantWeightMatrix {
  NpuQuantMode mode{NpuQuantMode::kQ8Bfp16};
  /// Set by PackWideNK: the whole matrix in the layout of the 768-wide kernel;
  /// `blocks` is then empty.
  std::shared_ptr<const NpuWideGemm::Matrix> wide;
  std::size_t K{0};  ///< Logical dimensions (what callers pass / receive).
  std::size_t N{0};
  std::size_t Kp{0};  ///< Scheduled dimensions: K / N, or zero-padded up to a
  std::size_t Np{0};  ///< multiple of 1024 when that schedule is cheaper.
  std::size_t total_packed_bytes{0};
  /// CPU baseline (MBUFO_NPU_CPU_BASELINE=1): fp32 W[N,K]; Gemm then runs
  /// multithreaded OpenBLAS sgemm on the host instead of the NPU.
  std::shared_ptr<std::vector<float>> cpu_w_nk;
  std::unique_ptr<hrx::ext::bo> arena;  ///< destroyed after the block views
  std::vector<QuantWeightBlock> blocks;
  /// Overlay long-K layout: for a Q8 matrix of 1024-blocks with 2..4 K blocks,
  /// one composite region per N block ([column][n tile][K block][k tile]) so a
  /// single dispatch runs the whole K (kernel q8_1024x1024_k<S>). Lives in the
  /// arena; empty unless the overlay is active.
  std::size_t long_k_s{0};
  std::vector<std::unique_ptr<hrx::bo>> long_k;
  /// Overlay: a Q8 matrix with 5..16 K blocks is also kept as composite chunks
  /// of up to 4 K blocks (one region per N block, same layout as `long_k`), so
  /// the sum path runs one k<S>_pitch4 dispatch per chunk instead of one per
  /// K block. s == 1 chunks have no region (the plain block view is used).
  struct KChunk {
    std::size_t kb0{0}, s{0};
    std::vector<std::unique_ptr<hrx::bo>> regions;
  };
  std::vector<KChunk> k_chunks;
  /// 1..4 blocks of one N column that follow each other in K, as one view of
  /// the arena: the 32-core long-K kernel ({q8,q4}_c8_1024x1024_m256) runs
  /// them in one dispatch from the plain block layout, without a second copy.
  struct KSpan {
    std::size_t k0{0}, n0{0}, s{0};
    std::unique_ptr<hrx::bo> view;
  };
  std::vector<KSpan> k_spans;
  /// Stage 63 (built lazily on the first M <= 16 Gemm, see NpuQuantGemmEngine::BuildGemvChunks): the matrix as greedy
  /// K chunks of 4 / 2 / 1 K blocks for the K-extended Q8 GEMV (q8_gemv4_kv_*). A chunk of s >= 2 blocks keeps one
  /// composite region per N block ([column][n tile][K block][k tile], a copy in `gv_arena`); s == 1 reuses the plain
  /// block view. `gv_arena` is declared first so it is destroyed after the regions that view it.
  struct GvChunk {
    std::size_t kb0{0}, s{1};
    std::vector<std::unique_ptr<hrx::bo>> regions;
  };
  mutable std::unique_ptr<hrx::ext::bo> gv_arena;
  mutable std::vector<GvChunk> gv_chunks;
  mutable bool gv_built{false};
  mutable bool gv_failed{false};
  void ResetGemvChunks() noexcept {
    gv_chunks.clear();
    gv_arena.reset();
    gv_built = false;
    gv_failed = false;
  }
  /// Bytes of one 1024x1024 Q8 block rebuilt from the composite long-K region
  /// (`MBUFO_NPU_LONGK_ONLY=1` drops the per-block copies and their host
  /// bytes; the host `Gemm` and any other per-block consumer still need them).
  /// `dst` holds kQ8Block1024Bytes. False when there is no composite region.
  [[nodiscard]] bool ExtractBlock(const QuantWeightBlock& blk,
                                  std::uint8_t* dst) const;
};

/// Heterogeneous placement (Stage 66): while a CpuPackScope is alive on this thread, every weight matrix packed by
/// the engine keeps only an exact fp32 host copy (no NPU blocks, no device upload) and `Gemm` runs it on the CPU
/// (OpenBLAS / AVX-512 skinny kernel). Components that read CpuPackRequested() at Open (the TTS vocoder, speaker and
/// speech encoders) take their host path too. MBUFO_NPU_CPU_BASELINE=1 still forces this for the whole process.
bool CpuPackRequested();
class CpuPackScope {
public:
  explicit CpuPackScope(bool on = true);
  ~CpuPackScope();
  CpuPackScope(const CpuPackScope&) = delete;
  CpuPackScope& operator=(const CpuPackScope&) = delete;

private:
  bool prev_;
};

class NpuQuantGemmEngine {
public:
  static constexpr std::size_t kMaxK1024Slices = 16;  // up to K = 16384
  static constexpr std::size_t kMaxK256Slices = 64;   // up to K = 16384
  static constexpr std::size_t kBatch1024 = 24;
  static constexpr std::size_t kBatch256 = 48;

  NpuQuantGemmEngine();
  ~NpuQuantGemmEngine();
  NpuQuantGemmEngine(const NpuQuantGemmEngine&) = delete;
  NpuQuantGemmEngine& operator=(const NpuQuantGemmEngine&) = delete;

  /// Opens (or shares) an HrxSession and loads the 4 shared quantized GEMM
  /// kernels (`q8_256x256`, `q8_1024x1024`, `q4_256x256`, `q4_1024x1024`).
  [[nodiscard]] bool Init(
      const std::string& kernel_dir =
          "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm",
      std::string* error = nullptr);

  [[nodiscard]] bool ready() const noexcept { return ready_; }
  /// Estimated time for M rows times one 1024 x 1024 weight block.
  [[nodiscard]] double BlockMicros(std::size_t M, NpuQuantMode mode) const;
  [[nodiscard]] const std::string& kernel_dir() const noexcept {
    return kernel_dir_;
  }
  [[nodiscard]] const NpuGemmStats& stats() const noexcept { return stats_; }
  void ResetStats() noexcept { stats_ = NpuGemmStats{}; }
  [[nodiscard]] HrxSession* session() noexcept { return session_.get(); }

  /// True when the Q8 m64 GEMM family and the add/mul/silu/rms/rms128/rope
  /// kernels run from the shared overlay image (env MBUFO_NPU_OVERLAY_DIR, see
  /// assets/e32_gemm_elt_overlay.py). Overlay unary kernels take a second
  /// operand
  /// (`overlay_dummy()` for silu).
  [[nodiscard]] bool overlay_active() const noexcept { return overlay_; }
  [[nodiscard]] const hrx::ext::bo* overlay_dummy() const noexcept {
    return overlay_dummy_.get();
  }

  /// Weight streaming: copy a matrix packed with `make_bo_resident=false` into
  /// device buffers (host bytes stay for a later re-upload) / free them again.
  [[nodiscard]] bool UploadBlocks(QuantWeightMatrix* w, std::string* error);
  static void DropBlocks(QuantWeightMatrix* w) noexcept;

  /// `PackMatrixNK` for a device-resident matrix, with a copy of the packed
  /// bytes on disk: later loads read them straight into the device buffer.
  /// `produce` delivers the N x K floats and runs only without a valid copy.
  bool PackCachedNK(const PackedWeightKey& key,
                    const std::function<bool(std::vector<float>*)>& produce,
                    std::size_t N, std::size_t K, NpuQuantMode mode,
                    QuantWeightMatrix* out, std::string* error,
                    bool force_1024_blocks = false);

  /// Quantize and pack row-major `W_kn[K, N]` (`C = A[M, K] @ W_kn[K, N]`).
  /// Requires `K % 256 == 0 && N % 256 == 0`.
  /// When `make_bo_resident == true`, allocates persistent HRX BOs per block.
  [[nodiscard]] bool PackMatrixKN(const float* w_kn, std::size_t K,
                                  std::size_t N, NpuQuantMode mode,
                                  bool make_bo_resident, QuantWeightMatrix* out,
                                  std::string* error = nullptr,
                                  bool force_1024_blocks = false);

  /// Quantize and pack PyTorch/GGUF row-major `W_nk[N, K]` (`C = A[M, K] @
  /// W_nk^T`). Requires `K % 256 == 0 && N % 256 == 0`.
  [[nodiscard]] bool PackMatrixNK(const float* w_nk, std::size_t N,
                                  std::size_t K, NpuQuantMode mode,
                                  bool make_bo_resident, QuantWeightMatrix* out,
                                  std::string* error = nullptr,
                                  bool force_1024_blocks = false);

  /// Packs for the 768-wide one-dispatch kernel. False without an error when
  /// that kernel has no instruction stream for (K, N): use PackMatrixNK.
  [[nodiscard]] bool PackWideNK(const float* w_nk, std::size_t N, std::size_t K,
                                QuantWeightMatrix* out, std::string* error);

  /// Host fp32 `C[M,N] = A[M,K] @ W_nk[N,K]^T (+bias)` on the engine's CPU baseline kernels
  /// (OpenBLAS sgemm / AVX-512 skinny GEMM); no NPU, any K and N. `ms_accum` receives the time.
  [[nodiscard]] static bool CpuGemmNK(const float* A, std::size_t M, const float* W_nk,
                                      std::size_t N, std::size_t K, const float* bias,
                                      float* C, double* ms_accum = nullptr);

  /// Direct BF16 `W_nk[N, K]` packer (avoids allocating a full FP32 matrix copy
  /// when streaming multi-GB safetensors/GGUF weights).
  [[nodiscard]] bool PackMatrixBf16NK(const std::uint16_t* w_bf16_nk,
                                      std::size_t N, std::size_t K,
                                      NpuQuantMode mode, bool make_bo_resident,
                                      QuantWeightMatrix* out,
                                      std::string* error = nullptr,
                                      bool force_1024_blocks = false);

  /// d=128 bidirectional multi-head attention on the NPU, q/k/v/ctx row-major
  /// [n, heads * 128] fp32. False when no kernel bundle covers (n, heads); the
  /// caller uses the host. The bundle directory is `flash_mha` next to the
  /// quantized-GEMM kernel directory.
  [[nodiscard]] bool FlashAttention(const float* q, const float* k,
                                    const float* v, std::size_t n,
                                    std::size_t heads, float* ctx,
                                    std::string* error = nullptr);
  [[nodiscard]] bool FlashAttentionSupports(std::size_t n, std::size_t heads);
  [[nodiscard]] bool FlashAttentionD64(const float* q, const float* k,
                                       const float* v, std::size_t n,
                                       std::size_t heads, float* ctx,
                                       std::string* error, std::size_t src_row_stride = 0);
  [[nodiscard]] bool FlashAttentionD64Supports(std::size_t n, std::size_t heads);

  /// Execute `C[M, N] = A[M, K] @ W[K, N]` (+ optional `bias[N]`) on NPU2
  /// silicon. Handles arbitrary `M >= 1` in 64-row chunks and accumulates
  /// K-blocks in FP32.
  [[nodiscard]] bool Gemm(const float* A, std::size_t M,
                          const QuantWeightMatrix& W, float* C,
                          const float* bias = nullptr,
                          double* npu_ms_accum = nullptr,
                          std::string* error = nullptr);

  /// Writes elements [k0, k0 + n) of activation row `row` as BF16.
  using FillRow = std::function<void(std::size_t row, std::size_t k0,
                                     std::size_t n, std::uint16_t* dst)>;
  /// `Gemm` for activations the caller can write straight into the device
  /// buffer, such as the overlapping windows of a convolution. Needs a matrix
  /// packed for the NPU.
  [[nodiscard]] bool Gemm(const FillRow& fill, std::size_t M,
                          const QuantWeightMatrix& W, float* C,
                          const float* bias, std::string* error);

  /// Columns of a product that go to a buffer of their own.
  struct Output {
    float* c{nullptr};  ///< [M, n]
    std::size_t n{0};
    const float* bias{nullptr};
  };
  /// `Gemm` for several matrices that read the same activations (Q, K and V of
  /// one layer), packed as one: the activations are converted and uploaded
  /// once. The widths of `outs` add up to W.N. Needs a matrix packed for the
  /// NPU.
  [[nodiscard]] bool Gemm(const float* A, std::size_t M,
                          const QuantWeightMatrix& W,
                          std::span<const Output> outs, double* npu_ms_accum,
                          std::string* error);

  /// `Gemm` whose product goes row by row to `sink`, from many threads, as BF16
  /// without bias: work on single rows then needs no second pass over memory.
  /// Only for a matrix packed with PackWideNK.
  [[nodiscard]] bool GemmRows(const float* A, std::size_t M,
                              const QuantWeightMatrix& W,
                              const NpuWideGemm::Sink& sink,
                              double* npu_ms_accum, std::string* error);

  /// Staged-A GEMM: activations already encoded as BF16 in pinned memory in
  /// the long-K tiled layout (per 256-row chunk, per K-span segment), read
  /// zero-copy via imported HRX buffers. Supports long-K Q8 shapes only;
  /// returns false (output untouched) when not applicable.
  [[nodiscard]] bool GemmStaged(const std::uint16_t* tiled_bf16, std::size_t M,
                                const QuantWeightMatrix& W, float* C,
                                const float* bias, double* npu_ms_accum,
                                std::string* error);
  [[nodiscard]] bool SupportsStaged(const QuantWeightMatrix& W) const noexcept;

private:
  struct StagedInfo {
    const hrx::bo* parent{nullptr};
    const std::vector<std::unique_ptr<hrx::bo>>* seg_views{
        nullptr};  ///< [chunk][span]
  };
  [[nodiscard]] bool RunGemm(const float* A, const FillRow* fill, std::size_t M,
                             const QuantWeightMatrix& W,
                             std::span<const Output> outs, double* npu_ms_accum,
                             std::string* error,
                             const StagedInfo* staged = nullptr);
  std::map<std::pair<const void*, std::size_t>, std::unique_ptr<hrx::bo>>
      staged_parents_;  ///< imported pinned activation buffers, by (ptr, bytes)
  bool MaterializeBlocks(QuantWeightMatrix* out, bool make_bo_resident,
                         std::string* error);
  /// Stage 63: K-extended Q8 GEMV (M <= 16). Returns 1 = done, 0 = not applicable (caller uses the regular path),
  /// -1 = error.
  int GemvKv(const float* A, std::size_t M, const QuantWeightMatrix& W, float* C, double* npu_ms_accum,
             std::string* error);
  bool BuildGemvChunks(const QuantWeightMatrix& W, std::string* error);
  bool gemv_kv_ = false;      ///< q8_gemv4_kv xclbin + its 12 instruction streams (K 1/2/4 x 1..4 blocks) loaded
  std::size_t gv_smax_ = 4;   ///< largest K chunk in 1024-blocks (MBUFO_NPU_GEMV_KMAX=1|2|4)
  std::mutex run_mu_;  ///< one NPU Gemm at a time: the A/C buffers are shared
  std::mutex gv_mu_;
  bool gv_adapt_ = true;  ///< pick the K split per matrix from a cost model (MBUFO_NPU_NO_GEMV_ADAPT=1: greedy)
  bool gv_trace_on_ = false;  ///< MBUFO_NPU_GEMV_TRACE=1: per (K, N, plan) call count and ms, printed at exit
  std::map<std::string, std::pair<std::size_t, double>> gv_trace_;
  std::array<std::unique_ptr<hrx::ext::bo>, kMaxK1024Slices> gv_a_;  ///< one A chunk ([16][s*1024] bf16) per K chunk
  std::array<std::unique_ptr<hrx::ext::bo>, kBatch1024 * 2> gv_c_;   ///< one [16][1024] bf16 result per block

  bool ready_{false};
  NpuGemmStats stats_;
  std::unique_ptr<NpuWideGemm> wide768_;

  /// Allocations behind the sliced staging buffers; outlives the slices.
  std::vector<std::unique_ptr<hrx::ext::bo>> io_arenas_;
  /// Fills out[0..count) with equal slices of one allocation. A submission may
  /// reference only a few buffer objects on Windows, and slices count as one.
  bool AllocSliced(std::size_t bytes, std::size_t count,
                   std::unique_ptr<hrx::bo>* out, std::string* error);

  /// Optional wide Q8 kernel: `rows` rows per dispatch instead of 64.
  struct WideKernel {
    const char* name;
    std::size_t rows;
    double cost_us;  ///< estimated chained cost of one dim x dim block
    std::size_t dim = 1024;  ///< block size the kernel works on (1024, or 256 for the tail blocks)
    bool q8 = true;          ///< weight format it serves
    bool lazy = false;       ///< buffers are allocated on first use (rarely-needed kernels)
    bool loaded{false};
    bool has_bufs{false};
    std::array<std::unique_ptr<hrx::bo>, kMaxK256Slices> a_bo;
    std::array<std::unique_ptr<hrx::bo>, kBatch256> c_bo;
    // Second buffer set for the pipelined Gemm, allocated on first use.
    std::array<std::unique_ptr<hrx::bo>, kMaxK256Slices> a_bo2;
    std::array<std::unique_ptr<hrx::bo>, kBatch256> c_bo2;
  };
  // The 16-row "gemv" kernel (e33_gemv_q8.py) gives every core its own B tiles instead of broadcasting them, so a
  // block streams a quarter of the bytes per core: it is the kernel for M <= 16 (decode).
  // "q8_gemv4_1024x1024" (e34_gemv4_q8.py) does four such blocks per dispatch; when it exists it replaces the
  // single-block one (a second xclbin would cost a hardware-context switch whenever the two alternate).
  // Entries 4.. (Q4 1024 blocks, and the 256x256 tail blocks of both formats at 128 / 256 rows) are the m128 / m256
  // twins added in Stage 55 (e29 for Q4 1024, e36 for the 256 tails); MBUFO_NPU_NO_WIDE_NEW=1 skips them.
  std::array<WideKernel, 10> wide_{
      {{"q8_1024x1024_m128", 128, 78.0},
       {"q8_1024x1024_m256", 256, 112.0},
       {"q8_gemv_1024x1024", 16, 42.0},
       {"q8_gemv4_1024x1024", 16, 26.0},
       {"q4_1024x1024_m128", 128, 90.0, 1024, false, true},
       {"q4_1024x1024_m256", 256, 158.0, 1024, false, true},
       {"q8_256x256_m128", 128, 6.0, 256, true, true},
       {"q8_256x256_m256", 256, 11.0, 256, true, true},
       {"q4_256x256_m128", 128, 9.2, 256, false, true},
       {"q4_256x256_m256", 256, 12.0, 256, false, true}}};
  bool EnsureWideBuffers(WideKernel& wk, std::string* error);
  /// 32-core long-K kernel (e40_gemm_c8_longk_export.py): 256 rows and 1..4 K
  /// blocks per dispatch, the K sum happens in the cores. One hardware image
  /// per weight format. [0] = Q8, [1] = Q4.
  static constexpr std::size_t kLongKRows = 256;
  static constexpr std::size_t kLongKMax = 4;
  std::array<bool, 2> long_k_ready_{};
  /// Activations: slot ks views the slices ks..ks+3. Two sets, on first use.
  std::array<std::array<std::unique_ptr<hrx::bo>, kMaxK1024Slices>, 2> lk_a_;
  std::array<std::array<std::unique_ptr<hrx::bo>, kBatch1024>, 2> lk_c_;
  bool EnsureLongKBuffers(std::string* error);
  /// Views of the blocks (and K spans) in the arena, from offset 0; returns
  /// the blocks in memory order.
  std::vector<QuantWeightBlock*> PlaceBlocks(QuantWeightMatrix* w) const;
  /// Allocates the stock-path A/B/C buffers for one phase on first use:
  /// A slices flagged in `need`, B stage/C slots up to `batch`. Counts
  /// only; run_phase owns the sizes. False leaves the engine usable on
  /// the non-pipelined path (same fallback as the second buffer set).
  bool EnsureStockBuffers(std::size_t dim, const bool* need,
                          std::size_t n_slices, std::size_t batch,
                          bool q8, std::string* error);
  std::unique_ptr<hrx::ext::bo> gemv_scratch_c_;
  bool gemv4_nb_ = false;  ///< nb1..nb3 instruction streams loaded (no padding to 4 blocks)
  std::string kernel_dir_;
  bool overlay_ = false;
  std::unique_ptr<hrx::ext::bo> overlay_dummy_;
  std::unique_ptr<HrxSession> session_;
  std::unique_ptr<NpuFlashAttention> flash_;
  std::unique_ptr<NpuFlashAttention> flash_d64_;
  QuantWeightMatrix evict_w_;  ///< 256x256 weight for the eviction dispatch

  std::array<std::unique_ptr<hrx::bo>, kMaxK1024Slices> a_bo_1024_;
  std::array<std::unique_ptr<hrx::bo>, kMaxK256Slices> a_bo_256_;

  std::array<std::unique_ptr<hrx::ext::bo>, kBatch1024> b_q8_stage_1024_;
  std::array<std::unique_ptr<hrx::ext::bo>, kBatch1024> b_q4_stage_1024_;
  std::array<std::unique_ptr<hrx::bo>, kBatch1024> c_bo_1024_;
  std::array<std::unique_ptr<hrx::bo>, kMaxK1024Slices> a_bo2_1024_;
  std::array<std::unique_ptr<hrx::bo>, kBatch1024> c_bo2_1024_;

  std::array<std::unique_ptr<hrx::ext::bo>, kBatch256> b_q8_stage_256_;
  std::array<std::unique_ptr<hrx::ext::bo>, kBatch256> b_q4_stage_256_;
  std::array<std::unique_ptr<hrx::bo>, kBatch256> c_bo_256_;
};

}  // namespace mbufo::core::npu
