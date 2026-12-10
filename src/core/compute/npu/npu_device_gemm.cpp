#include "src/core/compute/npu/npu_device_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>

#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_pooling.hpp"

namespace mbufo::core::npu {

namespace {
constexpr const char* kAddKernel = "add_bf16_262144";
constexpr const char* kGeluKernel = "gelu_bf16_262144";
constexpr const char* kLnKernel = "layer_norm_bf16_262144";
constexpr const char* kRmsKernel = "rms_norm_bf16_262144";
constexpr const char* kMulKernel = "mul_bf16_262144";
constexpr const char* kLnAffineKernel = "layer_norm_affine_bf16_262144";
constexpr std::size_t kChunk = NpuDeviceMatrix::kRowChunk;
constexpr std::size_t kSlice = NpuDeviceMatrix::kColSlice;
constexpr std::size_t kBatchSteps = 48;
constexpr std::size_t kSlots = 4;
constexpr std::size_t kRegionElems =
    kChunk * kSlots * kSlice;  // one [256 x 4 slots x 1024] region
constexpr std::size_t kRegionBytes = kRegionElems * sizeof(std::uint16_t);
constexpr std::size_t kSlack =
    8192;  // a pitch-4 view of the last slot runs 3 slots past its region
std::size_t RoundUp(std::size_t v, std::size_t m) {
  return (v + m - 1) / m * m;
}
const char* kVariantSuffix[3] = {"_pitch4", "_sum", "_sum_pitch4"};
}  // namespace

bool NpuDeviceGemm::Init(std::string* error) {
  ready_ = add_ready_ = sum_ready_ = false;
  if (engine_ == nullptr || !engine_->ready()) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: engine not ready";
    return false;
  }
  HrxSession* s = engine_->session();
  const std::string dir = engine_->kernel_dir();

  // Sum path: the variant instruction streams on the ordinary kernel's xclbin
  // (all three row families, or none).
  bool all = true;
  for (Family& f : fams_) {
    f.sum_ok = false;
    if (!s->HasIronKernel(f.base) && f.mode == NpuQuantMode::kQ4Q4nx) {
      const std::string xcl = dir + "/" + f.base + ".xclbin";
      const std::string ins = dir + "/" + f.base + ".insts.bin";
      std::string ignore;
      if (std::filesystem::exists(xcl) && std::filesystem::exists(ins))
        (void)s->LoadIronKernel(f.base, xcl, ins, &ignore);
    }
    if (!s->HasIronKernel(f.base))
      continue;
    bool ok = true;
    for (const char* suf : kVariantSuffix) {
      const std::string name = std::string(f.base) + suf;
      const std::string insts = dir + "/" + name + ".insts.bin";
      if (s->HasIronKernel(name))
        continue;
      if (!std::filesystem::exists(insts) ||
          !s->LoadIronKernel(name, dir + "/" + f.base + ".xclbin", insts,
                             nullptr)) {
        ok = false;
        break;
      }
    }
    f.sum_ok = ok;
    all = all && ok;
  }
  (void)all;
  const bool any_sum = fams_[0].sum_ok || fams_[1].sum_ok || fams_[2].sum_ok;
  const bool any_sum_q4 = fams_[3].sum_ok || fams_[4].sum_ok || fams_[5].sum_ok;
  if (any_sum_q4) {
    // q4nx twin of the selector: an identity tile where kt % 4 == column, an
    // all-zero tile (all-zero bytes) elsewhere.
    std::vector<float> eye(64 * 64, 0.f);
    for (int i = 0; i < 64; ++i)
      eye[i * 64 + i] = 1.f;
    std::vector<std::uint8_t> eye_tile(kQ4TileBytes),
        sel(4 * 4 * 16 * kQ4TileBytes, 0);
    PackTileQ4Q4nxKN(eye.data(), 64, eye_tile.data());
    for (int c = 0; c < 4; ++c)
      for (int nt = 0; nt < 4; ++nt)
        for (int kt = 0; kt < 16; ++kt)
          if (kt % 4 == c)
            std::memcpy(sel.data() + ((c * 4 + nt) * 16 + kt) * kQ4TileBytes,
                        eye_tile.data(), kQ4TileBytes);
    selector_q4_ = s->AllocBo(sel.size(), error);
    if (!selector_q4_)
      return false;
    std::vector<float> id(kSlice * kSlice, 0.0f);
    for (std::size_t i = 0; i < kSlice; ++i)
      id[i * kSlice + i] = 1.0f;
    if (!engine_->PackMatrixKN(id.data(), kSlice, kSlice, NpuQuantMode::kQ4Q4nx,
                               true, &eye_w_q4_, error, true))
      return false;
    std::memcpy(selector_q4_->map<void*>(), sel.data(), sel.size());
    selector_q4_->flush();
  }
  if (any_sum) {
    std::vector<float> eye(64 * 64, 0.f);
    for (int i = 0; i < 64; ++i)
      eye[i * 64 + i] = 1.f;
    std::vector<std::uint8_t> eye_tile(kQ8TileBytes),
        sel(4 * 4 * 16 * kQ8TileBytes, 0);
    PackTileQ8Bfp16KN(eye.data(), 64, eye_tile.data());
    for (int c = 0; c < 4; ++c)
      for (int nt = 0; nt < 4; ++nt)
        for (int kt = 0; kt < 16; ++kt)
          if (kt % 4 == c)
            std::memcpy(sel.data() + ((c * 4 + nt) * 16 + kt) * kQ8TileBytes,
                        eye_tile.data(), kQ8TileBytes);
    selector_ = s->AllocBo(sel.size(), error);
    if (!selector_)
      return false;
    std::vector<float> id(kSlice * kSlice, 0.0f);
    for (std::size_t i = 0; i < kSlice; ++i)
      id[i * kSlice + i] = 1.0f;
    if (!engine_->PackMatrixKN(id.data(), kSlice, kSlice,
                               NpuQuantMode::kQ8Bfp16, true, &eye_w_, error,
                               true)) {
      return false;
    }
    std::memcpy(selector_->map<void*>(), sel.data(), sel.size());
    selector_->flush();
    sum_ready_ = true;
  }

  // Add path: a separate xclbin (optional when the sum path is available).
  if (!s->HasIronKernel(kAddKernel)) {
    const std::string xcl = dir + "/" + kAddKernel + ".xclbin";
    if (std::filesystem::exists(xcl) &&
        s->LoadIronKernel(kAddKernel, xcl,
                          dir + "/" + kAddKernel + ".insts.bin", nullptr)) {
      add_ready_ = true;
    }
  } else {
    add_ready_ = true;
  }
  // Non-linear kernels (optional): one xclbin each, one 256x1024 block per
  // dispatch.
  auto load_unary = [&](const char* name) {
    if (s->HasIronKernel(name))
      return true;
    const std::string xcl = dir + "/" + name + ".xclbin";
    return std::filesystem::exists(xcl) &&
           s->LoadIronKernel(name, xcl, dir + "/" + name + ".insts.bin",
                             nullptr);
  };
  gelu_ready_ = load_unary(kGeluKernel);
  act_ready_[0] = gelu_ready_;
  act_ready_[1] = load_unary("tanh_bf16_262144");
  act_ready_[2] = load_unary("sigmoid_bf16_262144");
  act_ready_[3] = load_unary("silu_bf16_262144");
  ln_ready_ = load_unary(kLnKernel);
  ln_overlay_ = engine_->overlay_active() &&
                s->HasIronKernel("ln_gamma_bf16_262144") &&
                s->HasIronKernel("add_bf16_262144");
  ln_affine_ready_ = load_unary(kLnAffineKernel) || ln_overlay_;
  rms_ready_ = load_unary(kRmsKernel);
  rms128_ready_ = load_unary("rms_norm_bf16_hd128_262144");
  rmsx_ready_[0] = load_unary("rms_norm_x2_bf16");
  rmsx_ready_[1] = load_unary("rms_norm_x3_bf16");
  rmsx_ready_[2] = load_unary("rms_norm_x4_bf16");
  rope128_ready_ = load_unary("rope_bf16_hd128_262144");
  rope64_ready_ = load_unary("rope_bf16_hd64_262144");
  mul_ready_ = load_unary(kMulKernel);
  ready_ = sum_ready_ || add_ready_;
  if (!ready_ && error != nullptr)
    *error =
        "NpuDeviceGemm: neither the sum streams nor the add kernel are in " +
        dir;
  return ready_;
}

bool NpuDeviceGemm::EnsureBuffer(std::unique_ptr<hrx::ext::bo>* bo,
                                 std::size_t bytes, std::string* error) {
  if (*bo != nullptr && (*bo)->size_ >= bytes)
    return true;
  (void)engine_->session()->FlushPending(nullptr);
  bo->reset();
  *bo = engine_->session()->AllocBo(bytes, error);
  return *bo != nullptr;
}

bool NpuDeviceGemm::EnsureMatrix(std::size_t rows, std::size_t cols,
                                 NpuDeviceMatrix* m, std::string* error) {
  m->rows = rows;
  m->cols = cols;
  m->rows_pad = RoundUp(rows, kChunk);
  m->cols_pad = RoundUp(cols, kSlice);
  // The buffer covers the rows rounded up to 512: the flash attention DMA works
  // on padded lengths of that unit.
  return EnsureBuffer(
      &m->bo, RoundUp(rows, 2 * kChunk) * m->cols_pad * sizeof(std::uint16_t),
      error);
}

bool NpuDeviceGemm::HasArgMax(std::size_t cols) const {
  const std::string name =
      "argmax_dev_bf16_" + std::to_string(RoundUp(cols, kSlice));
  return engine_->session()->HasIronKernel(name) ||
         std::filesystem::exists(engine_->kernel_dir() + "/" + name +
                                 ".xclbin");
}

bool NpuDeviceGemm::ArgMax(const NpuDeviceMatrix& m, std::uint32_t* index,
                           std::string* error) {
  const std::string name = "argmax_dev_bf16_" + std::to_string(m.cols_pad);
  HrxSession* s = engine_->session();
  if (!s->HasIronKernel(name)) {
    const std::string dir = engine_->kernel_dir();
    if (!std::filesystem::exists(dir + "/" + name + ".xclbin") ||
        !s->LoadIronKernel(name, dir + "/" + name + ".xclbin",
                           dir + "/" + name + ".insts.bin", error)) {
      if (error != nullptr && error->empty())
        *error = "NpuDeviceGemm: no argmax kernel for " +
                 std::to_string(m.cols_pad) + " columns";
      return false;
    }
  }
  if (!EnsureBuffer(&argmax_state_, 16, error))
    return false;
  if (!s->RunKernelSync(name, {m.bo.get(), argmax_state_.get()}, error))
    return false;
  argmax_state_->invalidate();
  *index =
      static_cast<std::uint32_t>(argmax_state_->map<const std::int32_t*>()[0]);
  return true;
}

bool NpuDeviceGemm::HasTopK(std::size_t cols) const {
  const std::string name =
      "topk64_dev_bf16_" + std::to_string(RoundUp(cols, kSlice));
  return engine_->session()->HasIronKernel(name) ||
         std::filesystem::exists(engine_->kernel_dir() + "/" + name +
                                 ".xclbin");
}

bool NpuDeviceGemm::TopK(const NpuDeviceMatrix& m, std::uint32_t* index,
                         float* value, std::string* error) {
  const std::string name = "topk64_dev_bf16_" + std::to_string(m.cols_pad);
  HrxSession* s = engine_->session();
  if (!s->HasIronKernel(name)) {
    const std::string dir = engine_->kernel_dir();
    if (!std::filesystem::exists(dir + "/" + name + ".xclbin") ||
        !s->LoadIronKernel(name, dir + "/" + name + ".xclbin",
                           dir + "/" + name + ".insts.bin", error)) {
      if (error != nullptr && error->empty())
        *error = "NpuDeviceGemm: no top-k kernel for " +
                 std::to_string(m.cols_pad) + " columns";
      return false;
    }
  }
  if (!EnsureBuffer(&topk_state_, (2 * kTopK + 4) * sizeof(std::int32_t),
                    error))
    return false;
  if (!s->RunKernelSync(name, {m.bo.get(), topk_state_.get()}, error))
    return false;
  topk_state_->invalidate();
  const auto* st = topk_state_->map<const std::int32_t*>();
  for (std::size_t j = 0; j < kTopK; ++j) {
    index[j] = static_cast<std::uint32_t>(st[j]);
    std::memcpy(&value[j], &st[kTopK + j], sizeof(float));
  }
  return true;
}

bool NpuDeviceGemm::HasMeanRows() const {
  return engine_->session()->HasIronKernel("colsum_c1_bf16") ||
         std::filesystem::exists(engine_->kernel_dir() +
                                 "/colsum_c1_bf16.xclbin");
}

bool NpuDeviceGemm::MeanRows(NpuDeviceMatrix* in, std::size_t n,
                             NpuDeviceMatrix* out, double* npu_ms,
                             std::string* error) {
  auto fail = [&](const char* m) {
    if (error != nullptr)
      *error = m;
    return false;
  };
  if (in->cols != kSlice || n == 0 || n > 2048 || n > in->rows)
    return fail("NpuDeviceGemm::MeanRows: needs 1024 columns and 1..2048 rows");
  std::size_t chunks = 1;
  while (chunks * kChunk < n)
    chunks *= 2;
  const std::string name = "colsum_c" + std::to_string(chunks) + "_bf16";
  HrxSession* s = engine_->session();
  if (!s->HasIronKernel(name)) {
    const std::string dir = engine_->kernel_dir();
    if (!std::filesystem::exists(dir + "/" + name + ".xclbin") ||
        !s->LoadIronKernel(name, dir + "/" + name + ".xclbin",
                           dir + "/" + name + ".insts.bin", error))
      return fail("NpuDeviceGemm::MeanRows: kernel missing");
  }
  if (in->bo->size_ < chunks * NpuDeviceMatrix::kBlockBytes)
    return fail(
        "NpuDeviceGemm::MeanRows: matrix buffer smaller than the row blocks");
  if (!EnsureMatrix(1, kSlice, out, error) ||
      !EnsureBuffer(&mean_scale_, kSlice * 2, error))
    return false;
  // clear the rows the kernel must not see (they are pad rows of a finished
  // activation)
  auto* base = in->bo->map<std::uint8_t*>();
  in->bo->invalidate();
  for (std::size_t r = n; r < chunks * kChunk; ++r)
    std::memset(
        base + in->BlockOffset(r / kChunk, 0) + (r % kChunk) * kSlice * 2, 0,
        kSlice * 2);
  in->bo->flush();
  auto* sc = mean_scale_->map<std::uint16_t*>();
  const std::uint16_t inv = FloatToBf16Rne(1.0F / static_cast<float>(n));
  for (std::size_t i = 0; i < kSlice; ++i)
    sc[i] = inv;
  mean_scale_->flush();
  const auto t0 = std::chrono::steady_clock::now();
  if (!s->RunKernelSync(name, {in->bo.get(), mean_scale_.get(), out->bo.get()},
                        error))
    return false;
  if (npu_ms != nullptr)
    *npu_ms += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
  return true;
}

bool NpuDeviceGemm::CopyRows(const NpuDeviceMatrix& src, std::size_t src_row0,
                             NpuDeviceMatrix* dst, std::size_t dst_row0,
                             std::size_t n, std::string* error) {
  if (src.cols_pad != dst->cols_pad || src.bo == nullptr ||
      dst->bo == nullptr || src_row0 + n > src.rows_pad ||
      dst_row0 + n > dst->rows_pad) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::CopyRows: shape or range mismatch";
    return false;
  }
  const auto* sb = src.bo->map<const std::uint8_t*>();
  auto* db = dst->bo->map<std::uint8_t*>();
  src.bo->invalidate();
  dst->bo->invalidate();
  const std::size_t slices = src.cols_pad / kSlice;
  for (std::size_t r = 0; r < n; ++r)
    for (std::size_t s = 0; s < slices; ++s) {
      const std::size_t so = src.BlockOffset((src_row0 + r) / kChunk, s) +
                             ((src_row0 + r) % kChunk) * kSlice * 2;
      const std::size_t dof = dst->BlockOffset((dst_row0 + r) / kChunk, s) +
                              ((dst_row0 + r) % kChunk) * kSlice * 2;
      std::memcpy(db + dof, sb + so, kSlice * 2);
    }
  dst->bo->flush();
  return true;
}

bool NpuDeviceGemm::Upload(const float* x, std::size_t rows, std::size_t cols,
                           NpuDeviceMatrix* out, std::string* error) {
  if (!EnsureMatrix(rows, cols, out, error))
    return false;
  auto* base = out->bo->map<std::uint16_t*>();
  const std::size_t chunks = out->rows_pad / kChunk,
                    slices = out->cols_pad / kSlice;
#pragma omp parallel for collapse(2) num_threads(HostThreads()) schedule(static)
  for (std::size_t c = 0; c < chunks; ++c) {
    for (std::size_t s = 0; s < slices; ++s) {
      std::uint16_t* blk =
          base + out->BlockOffset(c, s) / sizeof(std::uint16_t);
      const std::size_t col0 = s * kSlice;
      const std::size_t valid_cols =
          col0 < cols ? std::min(kSlice, cols - col0) : 0;
      for (std::size_t r = 0; r < kChunk; ++r) {
        const std::size_t row = c * kChunk + r;
        std::uint16_t* d = blk + r * kSlice;
        if (row < rows) {
          const float* src = x + row * cols + col0;
          for (std::size_t i = 0; i < valid_cols; ++i)
            d[i] = FloatToBf16Rne(src[i]);
          std::memset(d + valid_cols, 0,
                      (kSlice - valid_cols) * sizeof(std::uint16_t));
        } else {
          std::memset(d, 0, kSlice * sizeof(std::uint16_t));
        }
      }
    }
  }
  out->bo->flush();
  return true;
}

void NpuDeviceGemm::Download(const NpuDeviceMatrix& m, float* out) const {
  m.bo->invalidate();
  const auto* base = m.bo->map<const std::uint16_t*>();
  const std::size_t slices = m.cols_pad / kSlice;
#pragma omp parallel for num_threads(HostThreads()) schedule(static)
  for (std::size_t row = 0; row < m.rows; ++row) {
    const std::size_t c = row / kChunk, r = row % kChunk;
    for (std::size_t s = 0; s < slices; ++s) {
      const std::uint16_t* blk =
          base + m.BlockOffset(c, s) / sizeof(std::uint16_t) + r * kSlice;
      const std::size_t col0 = s * kSlice;
      const std::size_t n = col0 < m.cols ? std::min(kSlice, m.cols - col0) : 0;
      for (std::size_t i = 0; i < n; ++i)
        out[row * m.cols + col0 + i] = Bf16BitsToFloat(blk[i]);
    }
  }
}

bool NpuDeviceGemm::MakeBias(const float* bias, std::size_t n,
                             NpuDeviceBias* out, std::string* error) {
  out->n = n;
  out->slices = RoundUp(n, kSlice) / kSlice;
  const std::size_t np = out->slices * kSlice;
  // add path: [slices][256 x 1024] blocks, every row the bias slice
  if (!EnsureBuffer(&out->blocks, out->slices * NpuDeviceMatrix::kBlockBytes,
                    error))
    return false;
  auto* base = out->blocks->map<std::uint16_t*>();
  out->nonzero.assign(out->slices, 0);
  for (std::size_t sl = 0; sl < out->slices; ++sl) {
    std::uint16_t* blk =
        base + sl * NpuDeviceMatrix::kBlockBytes / sizeof(std::uint16_t);
    for (std::size_t i = 0; i < kSlice; ++i) {
      const std::size_t col = sl * kSlice + i;
      blk[i] = col < n ? FloatToBf16Rne(bias[col]) : 0;
      if (blk[i] != 0)
        out->nonzero[sl] = 1;
    }
    for (std::size_t r = 1; r < kChunk; ++r)
      std::memcpy(blk + r * kSlice, blk, kSlice * sizeof(std::uint16_t));
  }
  out->blocks->flush();
  (void)np;
  return true;
}

void NpuDeviceGemm::DownloadRows(const NpuDeviceMatrix& m, std::size_t row0,
                                 std::size_t n, float* out) const {
  m.bo->invalidate();
  const auto* base = m.bo->map<const std::uint16_t*>();
  const std::size_t slices = m.cols_pad / kSlice;
  for (std::size_t i = 0; i < n; ++i) {
    const std::size_t row = row0 + i;
    const std::size_t c = row / kChunk, r = row % kChunk;
    for (std::size_t s = 0; s < slices; ++s) {
      const std::uint16_t* blk =
          base + m.BlockOffset(c, s) / sizeof(std::uint16_t) + r * kSlice;
      const std::size_t col0 = s * kSlice;
      const std::size_t cnt =
          col0 < m.cols ? std::min(kSlice, m.cols - col0) : 0;
      for (std::size_t k = 0; k < cnt; ++k)
        out[i * m.cols + col0 + k] = Bf16BitsToFloat(blk[k]);
    }
  }
}

bool NpuDeviceGemm::Run(const NpuDeviceMatrix& a, const QuantWeightMatrix& w,
                        NpuDeviceMatrix* c, double* npu_ms, std::string* error,
                        const NpuDeviceBias* bias,
                        const NpuDeviceMatrix* residual) {
  if (!ready_ || a.bo == nullptr) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: not ready";
    return false;
  }
  if ((w.mode != NpuQuantMode::kQ8Bfp16 && w.mode != NpuQuantMode::kQ4Q4nx) ||
      w.Kp != a.cols_pad) {
    if (error != nullptr)
      *error =
          "NpuDeviceGemm::Run: needs a Q8 or Q4 weight whose padded K equals "
          "A's padded width";
    return false;
  }
  const std::size_t kb_count = w.Kp / kSlice;
  const std::size_t operands =
      kb_count + (bias != nullptr ? 1 : 0) + (residual != nullptr ? 1 : 0);
  if (std::getenv("MBUFO_NPU_RUN_TRACE") != nullptr)
    std::fprintf(stderr, "[gemm-run] kb=%zu nb=%zu bias=%d res=%d rows=%zu\n",
                 kb_count, w.Np / kSlice, bias != nullptr, residual != nullptr,
                 a.rows);
  if (residual != nullptr &&
      (!sum_ready_ || residual->bo == nullptr || residual->cols_pad != w.Np ||
       residual->rows_pad < a.rows_pad)) {
    if (error != nullptr)
      *error =
          "NpuDeviceGemm::Run: a residual needs the sum path and a matrix of "
          "the output's shape";
    return false;
  }
  bool plain_blocks = w.blocks.size() == kb_count * (w.Np / kSlice);
  for (const auto& blk : w.blocks)
    plain_blocks = plain_blocks && blk.block_dim == kSlice && blk.device();
  const bool longk_ok =
      (kb_count >= 2 && kb_count <= 4 && w.long_k_s == kb_count &&
       w.long_k.size() == w.Np / kSlice) ||
      (kb_count == 1 && plain_blocks && operands > 1);
  if (engine_->overlay_active() && add_ready_ && longk_ok &&
      (bias == nullptr ||
       (bias->blocks != nullptr && bias->slices == w.Np / kSlice)) &&
      w.mode == NpuQuantMode::kQ8Bfp16 &&
      (residual == nullptr ||
       (residual->bo != nullptr && residual->cols_pad == w.Np &&
        residual->rows_pad >= a.rows_pad)) &&
      std::getenv("MBUFO_NPU_NO_LONGK") == nullptr) {
    return RunLongKPath(a, w, c, npu_ms, error, residual, bias);
  }
  if (!w.blocks.empty() && w.blocks[0].device() == nullptr) {
    // composite-only weight (MBUFO_NPU_LONGK_ONLY) that the long-K path could
    // not take: the per-block paths below have nothing to read
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: composite-only weight needs the long-K path "
               "(Q8 overlay, add kernel, K 2..4 blocks)";
    return false;
  }
  if (operands > 1 && sum_ready_) {
    // Row family by the same cost rule as NpuQuantGemmEngine::Gemm.
    const Family* fam = nullptr;
    double best = 1e30;
    for (const Family& f : fams_) {
      if (!f.sum_ok || f.mode != w.mode)
        continue;
      const double cost = double((a.rows + f.rows - 1) / f.rows) * f.cost_us;
      if (cost < best) {
        best = cost;
        fam = &f;
      }
    }
    if (fam != nullptr && operands <= kSlots * kSlots) {
      return RunSumPath(a, w, c, npu_ms, error, bias, residual, *fam);
    }
  }
  if (operands > 1 && !add_ready_) {
    if (error != nullptr)
      *error =
          "NpuDeviceGemm::Run: more operands than the sum path takes and no "
          "add kernel";
    return false;
  }
  return RunAddPath(a, w, c, npu_ms, error, bias);
}

bool NpuDeviceGemm::RunUnary(
    const char* kernel, const NpuDeviceMatrix& in, NpuDeviceMatrix* out,
    double* npu_ms, std::string* error, const hrx::bo* middle,
    const NpuDeviceMatrix* second,
    const std::vector<std::unique_ptr<hrx::ext::bo>>* per_chunk) {
  if (!EnsureMatrix(in.rows, in.cols, out, error))
    return false;
  if (out->rows_pad != in.rows_pad || out->cols_pad != in.cols_pad) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: unary output shape mismatch";
    return false;
  }
  HrxSession* s = engine_->session();
  std::vector<std::unique_ptr<hrx::bo>> views;
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  std::vector<Step> steps;
  const std::size_t chunks = (in.rows + kChunk - 1) / kChunk,
                    slices = in.cols_pad / kSlice;
  // overlay: the first-64-rows twin of the kernel ("..._262144" -> "..._m64")
  std::string kernel_m64, kernel_m128;
  if (engine_->overlay_active()) {
    const std::string kn(kernel);
    const std::string suffix = "_262144";
    if (kn.size() > suffix.size() &&
        kn.compare(kn.size() - suffix.size(), suffix.size(), suffix) == 0) {
      kernel_m64 = kn.substr(0, kn.size() - suffix.size()) + "_m64";
      if (!s->HasIronKernel(kernel_m64))
        kernel_m64.clear();
      kernel_m128 = kn.substr(0, kn.size() - suffix.size()) + "_m128";
      if (!s->HasIronKernel(kernel_m128))
        kernel_m128.clear();
    }
  }
  for (std::size_t ch = 0; ch < chunks; ++ch) {
    const std::size_t valid = in.rows - ch * kChunk;
    const bool small = !kernel_m64.empty() && valid <= 64;
    const bool half = !small && !kernel_m128.empty() && valid <= 128;
    const std::string& kern =
        small ? kernel_m64 : (half ? kernel_m128 : std::string(kernel));
    const std::size_t blk = small  ? NpuDeviceMatrix::kBlockBytes / 4
                            : half ? NpuDeviceMatrix::kBlockBytes / 2
                                   : NpuDeviceMatrix::kBlockBytes;
    for (std::size_t sl = 0; sl < slices; ++sl) {
      // SwiGLU, <= 64 rows: G consecutive slices in one dispatch
      if (small && second != nullptr && middle == nullptr &&
          per_chunk == nullptr && kernel_m64 == "swiglu_bf16_m64") {
        std::size_t g_use = 0;
        for (std::size_t g : {std::size_t{10}, std::size_t{5}, std::size_t{3},
                              std::size_t{2}}) {
          if (sl + g <= slices &&
              s->HasIronKernel(kernel_m64 + "_g" + std::to_string(g))) {
            g_use = g;
            break;
          }
        }
        if (g_use != 0) {
          const std::size_t span =
              (g_use - 1) * NpuDeviceMatrix::kBlockBytes + blk;
          views.push_back(std::make_unique<hrx::bo>(*in.bo, span,
                                                    in.BlockOffset(ch, sl)));
          const hrx::bo* iv = views.back().get();
          views.push_back(std::make_unique<hrx::bo>(*out->bo, span,
                                                    out->BlockOffset(ch, sl)));
          const hrx::bo* ov = views.back().get();
          views.push_back(std::make_unique<hrx::bo>(
              *second->bo, span, second->BlockOffset(ch, sl)));
          steps.push_back(
              {kernel_m64 + "_g" + std::to_string(g_use),
               {iv, views.back().get(), ov}});
          sl += g_use - 1;
          continue;
        }
      }
      views.push_back(
          std::make_unique<hrx::bo>(*in.bo, blk, in.BlockOffset(ch, sl)));
      const hrx::bo* iv = views.back().get();
      views.push_back(
          std::make_unique<hrx::bo>(*out->bo, blk, out->BlockOffset(ch, sl)));
      if (second != nullptr) {
        views.push_back(std::make_unique<hrx::bo>(*second->bo, blk,
                                                  second->BlockOffset(ch, sl)));
        steps.push_back(
            {kern, {iv, views.back().get(), views[views.size() - 2].get()}});
      } else if (per_chunk != nullptr)
        steps.push_back(
            {kern, {iv, (*per_chunk)[ch].get(), views.back().get()}});
      else if (middle != nullptr)
        steps.push_back({kern, {iv, middle, views.back().get()}});
      else if (engine_->overlay_active() &&
               (std::string_view(kernel) == "silu_bf16_262144" ||
                std::string_view(kernel) == "gelu_bf16_262144"))
        steps.push_back(
            {kern, {iv, engine_->overlay_dummy(), views.back().get()}});
      else
        steps.push_back({kern, {iv, views.back().get()}});
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::size_t i = 0;
  while (i < steps.size()) {
    const std::size_t n = std::min(kBatchSteps, steps.size() - i);
    std::vector<Step> part(steps.begin() + i, steps.begin() + i + n);
    if (!s->RunKernelChain(part, error))
      return false;
    i += n;
  }
  if (npu_ms != nullptr)
    *npu_ms += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
  return true;
}

bool NpuDeviceGemm::Gelu(const NpuDeviceMatrix& in, NpuDeviceMatrix* out,
                         double* npu_ms, std::string* error) {
  if (!gelu_ready_) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: GELU kernel not loaded";
    return false;
  }
  return RunUnary(kGeluKernel, in, out, npu_ms, error);
}

bool NpuDeviceGemm::Activate(Act a, const NpuDeviceMatrix& in,
                             NpuDeviceMatrix* out, double* npu_ms,
                             std::string* error) {
  static const char* const kNames[] = {kGeluKernel, "tanh_bf16_262144",
                                       "sigmoid_bf16_262144",
                                       "silu_bf16_262144"};
  if (!HasAct(a)) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: activation kernel not loaded";
    return false;
  }
  return RunUnary(kNames[static_cast<std::size_t>(a)], in, out, npu_ms, error);
}

bool NpuDeviceGemm::LayerNorm(const NpuDeviceMatrix& in, NpuDeviceMatrix* out,
                              double* npu_ms, std::string* error) {
  if (!ln_ready_) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: LayerNorm kernel not loaded";
    return false;
  }
  if (in.cols != kSlice) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: LayerNorm needs exactly 1024 columns";
    return false;
  }
  return RunUnary(kLnKernel, in, out, npu_ms, error);
}

bool NpuDeviceGemm::MakeAffine(const float* gamma, const float* beta,
                               NpuDeviceAffine* out, std::string* error) {
  if (!EnsureBuffer(&out->gb, 2 * kSlice * sizeof(std::uint16_t), error))
    return false;
  auto* p = out->gb->map<std::uint16_t*>();
  for (std::size_t i = 0; i < kSlice; ++i) {
    p[i] = FloatToBf16Rne(gamma[i]);
    p[kSlice + i] = FloatToBf16Rne(beta[i]);
  }
  out->gb->flush();
  if (ln_overlay_) {
    constexpr std::size_t kBlk = NpuDeviceMatrix::kBlockBytes;
    if (!EnsureBuffer(&out->beta_rows, kBlk, error))
      return false;
    auto* q = out->beta_rows->map<std::uint16_t*>();
    for (std::size_t r = 0; r < NpuDeviceMatrix::kRowChunk; ++r)
      std::memcpy(q + r * kSlice, p + kSlice, kSlice * sizeof(std::uint16_t));
    out->beta_rows->flush();
  }
  return true;
}

bool NpuDeviceGemm::LayerNormAffine(const NpuDeviceMatrix& in,
                                    const NpuDeviceAffine& affine,
                                    NpuDeviceMatrix* out, double* npu_ms,
                                    std::string* error) {
  if (!ln_affine_ready_ || affine.gb == nullptr) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: affine LayerNorm kernel not loaded";
    return false;
  }
  if (in.cols != kSlice) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: LayerNorm needs exactly 1024 columns";
    return false;
  }
  if (ln_overlay_ && affine.beta_rows != nullptr) {
    // y = ln(x) * gamma in the overlay (gamma = first 1024 values of gb), then
    // + beta (m64 add when the chunk has at most 64 valid rows)
    return RunUnary("ln_gamma_bf16_262144", in, &ln_tmp_, npu_ms, error,
                    affine.gb.get()) &&
           RunUnary(kAddKernel, ln_tmp_, out, npu_ms, error,
                    affine.beta_rows.get());
  }
  return RunUnary(kLnAffineKernel, in, out, npu_ms, error, affine.gb.get());
}

bool NpuDeviceGemm::MakeRmsWeight(const float* w, NpuDeviceAffine* out,
                                  std::string* error, std::size_t count) {
  if (count == 0 || count > 4 * kSlice) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: RMSNorm weight is 1..4096 values";
    return false;
  }
  const std::size_t cap = std::max<std::size_t>(2 * kSlice, count);
  if (!EnsureBuffer(&out->gb, cap * sizeof(std::uint16_t), error))
    return false;
  auto* p = out->gb->map<std::uint16_t*>();
  for (std::size_t i = 0; i < cap; ++i)
    p[i] = i < count ? FloatToBf16Rne(w[i]) : 0;
  out->gb->flush();
  return true;
}

bool NpuDeviceGemm::RmsNorm(const NpuDeviceMatrix& in,
                            const NpuDeviceAffine& weight, NpuDeviceMatrix* out,
                            double* npu_ms, std::string* error,
                            std::size_t width) {
  if (!HasRmsNorm(width) || weight.gb == nullptr || in.cols % width != 0) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: RMSNorm kernel missing for this width";
    return false;
  }
  if (width > kSlice && width != 128)
    return RmsNormWide(in, weight, out, npu_ms, error, width);
  return RunUnary(width == 1024 ? kRmsKernel : "rms_norm_bf16_hd128_262144", in,
                  out, npu_ms, error, weight.gb.get());
}

// Rows of `width` = S*1024 columns span S slices of a chunk; one dispatch per
// 256-row chunk gathers each row across the slices (see rms_xslice_design.py).
bool NpuDeviceGemm::RmsNormWide(const NpuDeviceMatrix& in,
                                const NpuDeviceAffine& weight,
                                NpuDeviceMatrix* out, double* npu_ms,
                                std::string* error, std::size_t width) {
  const std::size_t S = width / kSlice;
  if (in.cols != width) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: wide RMSNorm needs cols == width";
    return false;
  }
  if (!EnsureMatrix(in.rows, in.cols, out, error))
    return false;
  std::string name = "rms_norm_x" + std::to_string(S) + "_bf16";
  // overlay twin: only the first 64 rows (a decode step) instead of the whole chunk
  const bool m64 = in.rows <= 64 && engine_->overlay_active() &&
                   engine_->session()->HasIronKernel(name + "_m64");
  if (m64)
    name += "_m64";
  const std::size_t blk = NpuDeviceMatrix::kBlockBytes;
  const std::size_t chunks = (in.rows + kChunk - 1) / kChunk;
  std::vector<std::unique_ptr<hrx::bo>> views;
  std::vector<std::pair<std::string, std::vector<const hrx::bo*>>> steps;
  for (std::size_t ch = 0; ch < chunks; ++ch) {
    views.push_back(
        std::make_unique<hrx::bo>(*in.bo, S * blk, in.BlockOffset(ch, 0)));
    views.push_back(
        std::make_unique<hrx::bo>(*out->bo, S * blk, out->BlockOffset(ch, 0)));
    steps.push_back(
        {name,
         {views[views.size() - 2].get(), weight.gb.get(), views.back().get()}});
  }
  const auto t0 = std::chrono::steady_clock::now();
  std::size_t i = 0;
  while (i < steps.size()) {
    const std::size_t n = std::min(kBatchSteps, steps.size() - i);
    std::vector<std::pair<std::string, std::vector<const hrx::bo*>>> part(
        steps.begin() + i, steps.begin() + i + n);
    if (!engine_->session()->RunKernelChain(part, error))
      return false;
    i += n;
  }
  if (npu_ms != nullptr)
    *npu_ms += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
  return true;
}

bool NpuDeviceGemm::HasSwiGlu() const {
  return engine_->overlay_active() &&
         engine_->session()->HasIronKernel("swiglu_bf16_262144");
}

bool NpuDeviceGemm::SwiGlu(const NpuDeviceMatrix& gate,
                           const NpuDeviceMatrix& up, NpuDeviceMatrix* out,
                           double* npu_ms, std::string* error) {
  if (!HasSwiGlu() || gate.rows_pad != up.rows_pad ||
      gate.cols_pad != up.cols_pad) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: swiglu kernel missing or operand shapes differ";
    return false;
  }
  return RunUnary("swiglu_bf16_262144", gate, out, npu_ms, error, nullptr, &up);
}

bool NpuDeviceGemm::Deferring() const {
  return engine_->session()->deferred();
}

bool NpuDeviceGemm::HasDeviceAppend() const {
  return add_ready_ && engine_->overlay_active() &&
         engine_->session()->HasIronKernel("add_bf16_m64");
}

bool NpuDeviceGemm::AppendRowDevice(const NpuDeviceMatrix& src,
                                    NpuDeviceMatrix* dst, std::size_t dst_row,
                                    std::string* error) {
  constexpr std::size_t kView = NpuDeviceMatrix::kBlockBytes / 4;  // 64 rows
  const std::size_t off =
      dst->BlockOffset(dst_row / kChunk, 0) +
      (dst_row % kChunk) * NpuDeviceMatrix::kColSlice * 2;
  if (!HasDeviceAppend() || src.cols_pad != NpuDeviceMatrix::kColSlice ||
      dst->cols_pad != NpuDeviceMatrix::kColSlice || src.bo == nullptr ||
      dst->bo == nullptr || off + kView > dst->bo->size()) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::AppendRowDevice: unsupported shape or range";
    return false;
  }
  if (zero64_ == nullptr) {
    zero64_ = engine_->session()->AllocBo(kView, error);
    if (zero64_ == nullptr)
      return false;
  }
  hrx::bo in_v(*src.bo, kView, src.BlockOffset(0, 0));
  hrx::bo out_v(*dst->bo, kView, off);
  return engine_->session()->RunKernelChain(
      {{"add_bf16_m64", {&in_v, zero64_.get(), &out_v}}}, error);
}

bool NpuDeviceGemm::AddRows64(const NpuDeviceMatrix& a,
                              const NpuDeviceMatrix& b, NpuDeviceMatrix* out,
                              std::string* error) {
  if (!HasDeviceAppend() || a.rows > 64 || a.rows_pad != b.rows_pad ||
      a.cols_pad != b.cols_pad) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::AddRows64: unsupported operands";
    return false;
  }
  return RunUnary(kAddKernel, a, out, nullptr, error, nullptr, &b);
}

const NpuDeviceMatrix* NpuDeviceGemm::RowZeroMask(std::string* error) {
  if (row_mask_.bo == nullptr) {
    if (!Allocate(2, 2048, &row_mask_, error))
      return nullptr;
    auto* p = row_mask_.bo->map<std::uint16_t*>();
    std::memset(p, 0, row_mask_.bo->size());
    for (std::size_t s = 0; s < 2; ++s)
      for (std::size_t i = 0; i < NpuDeviceMatrix::kColSlice; ++i)
        p[row_mask_.BlockOffset(0, s) / 2 + i] = 0x3F80;  // 1.0 bf16
    row_mask_.bo->flush();
  }
  return &row_mask_;
}

const NpuDeviceMatrix* NpuDeviceGemm::LengthCarrier(std::size_t n,
                                                    std::string* error) {
  if (length_carrier_.bo == nullptr) {
    if (!Allocate(2, 2048, &length_carrier_, error))
      return nullptr;
    std::memset(length_carrier_.bo->map<void*>(), 0, length_carrier_.bo->size());
    length_value_ = 0;
  }
  if (length_value_ != n) {
    (void)engine_->session()->FlushPending(nullptr);
    auto* p = length_carrier_.bo->map<std::uint16_t*>();
    for (std::size_t c = 0; c < 4; ++c) {
      const std::size_t at =
          length_carrier_.BlockOffset(0, c / 2) / 2 + 1024 + (c % 2) * 512;
      p[at] = static_cast<std::uint16_t>((n & 0x3FFF) | 0x4000);  // normal bf16
      p[at + 1] = 0;
    }
    length_carrier_.bo->flush();
    length_value_ = n;
  }
  return &length_carrier_;
}

bool NpuDeviceGemm::Mul(const NpuDeviceMatrix& a, const NpuDeviceMatrix& b,
                        NpuDeviceMatrix* out, double* npu_ms,
                        std::string* error) {
  if (!mul_ready_ || a.rows_pad != b.rows_pad || a.cols_pad != b.cols_pad) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: mul kernel missing or operand shapes differ";
    return false;
  }
  return RunUnary(kMulKernel, a, out, npu_ms, error, nullptr, &b);
}

bool NpuDeviceGemm::Rope(const NpuDeviceMatrix& in, std::size_t head_dim,
                         std::size_t pos0, double theta, NpuDeviceMatrix* out,
                         double* npu_ms, std::string* error) {
  if (!HasRope(head_dim) || in.cols % head_dim != 0) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: no RoPE kernel for this head_dim";
    return false;
  }
  const std::size_t chunks = (in.rows + kChunk - 1) / kChunk;
  const std::size_t half = head_dim / 2;
  if (rope_angles_.size() < chunks)
    rope_angles_.resize(chunks);
  const bool same = rope_key_.valid && rope_key_.head_dim == head_dim &&
                    rope_key_.pos0 == pos0 && rope_key_.rows == in.rows &&
                    rope_key_.theta == theta;
  if (!same)
    rope_key_.valid = false;
  std::vector<double> inv(half);
  for (std::size_t i = 0; i < half; ++i)
    inv[i] = std::pow(theta, -2.0 * double(i) / double(head_dim));
  for (std::size_t ch = 0; ch < chunks && !same; ++ch) {
    if (!EnsureBuffer(&rope_angles_[ch],
                      (kChunk * head_dim + kSlice) * sizeof(std::uint16_t),
                      error))
      return false;
    auto* p = rope_angles_[ch]->map<std::uint16_t*>();
    // only the valid rows: the rest of the chunk is never read back
    const std::size_t valid_rows = std::min(kChunk, in.rows - ch * kChunk);
    for (std::size_t r = 0; r < valid_rows; ++r) {
      const double pos = double(pos0 + ch * kChunk + r);
      for (std::size_t i = 0; i < half; ++i) {
        p[r * head_dim + 2 * i] = FloatToBf16Rne(float(std::cos(pos * inv[i])));
        p[r * head_dim + 2 * i + 1] =
            FloatToBf16Rne(float(std::sin(pos * inv[i])));
      }
    }
    // a chunk with at most 64 valid rows runs the m64 kernel: rows past the
    // valid ones get a zero angle (cos = sin = 0), so the output rows are
    // exactly zero (the decode query needs a zero row 1 for the length word)
    if (valid_rows < 128)
      std::memset(p + valid_rows * head_dim, 0,
                  (128 - valid_rows) * head_dim * sizeof(std::uint16_t));
    rope_angles_[ch]->flush();
  }
  if (!same)
    rope_key_ = RopeKey{head_dim, pos0, in.rows, theta, true};
  return RunUnary(
      head_dim == 128 ? "rope_bf16_hd128_262144" : "rope_bf16_hd64_262144", in,
      out, npu_ms, error, nullptr, nullptr, &rope_angles_);
}

bool NpuDeviceGemm::RunSumPath(const NpuDeviceMatrix& a,
                               const QuantWeightMatrix& w, NpuDeviceMatrix* c,
                               double* npu_ms, std::string* error,
                               const NpuDeviceBias* bias,
                               const NpuDeviceMatrix* residual,
                               const Family& fam) {
  const std::size_t kb_count = w.Kp / kSlice, nb_count = w.Np / kSlice;
  if (bias != nullptr &&
      (bias->blocks == nullptr || bias->slices != nb_count)) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: bias does not match the weight width";
    return false;
  }
  std::vector<const hrx::bo*> wb(kb_count * nb_count, nullptr);
  for (const auto& blk : w.blocks) {
    if (blk.block_dim != kSlice || blk.device() == nullptr) {
      if (error != nullptr)
        *error = "NpuDeviceGemm::Run: weight must be resident 1024x1024 blocks";
      return false;
    }
    wb[(blk.k0 / kSlice) * nb_count + blk.n0 / kSlice] = blk.device();
  }
  if (!EnsureMatrix(a.rows, w.N, c, error))
    return false;
  if (c->cols_pad != w.Np) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: output width mismatch";
    return false;
  }
  // K > 4 blocks on the overlay: one composite k<S>_pitch4 dispatch per chunk
  // of up to 4 K blocks instead of one dispatch per K block
  bool chunked = kb_count > 4 && !w.k_chunks.empty() && fam.rows == 64 &&
                 fam.mode == NpuQuantMode::kQ8Bfp16 &&
                 std::getenv("MBUFO_NPU_NO_LONGK") == nullptr;
  for (std::size_t j = 0; chunked && j < w.k_chunks.size(); ++j) {
    const auto& kc = w.k_chunks[j];
    chunked = kc.s == 1 ||
              (kc.regions.size() == nb_count &&
               engine_->session()->HasIronKernel(
                   std::string(fam.base) + "_k" + std::to_string(kc.s) +
                   "_pitch4"));
  }
  const std::size_t nk_eff = chunked ? w.k_chunks.size() : kb_count;
  const std::size_t n_ops =
      nk_eff + (bias != nullptr ? 1 : 0) + (residual != nullptr ? 1 : 0);
  const std::size_t bias_slot = bias != nullptr ? nk_eff : n_ops;
  const std::size_t groups =
      (n_ops + kSlots - 1) / kSlots;  // level-0 groups per output block (<= 4)
  const std::size_t chunks = c->rows_pad / kChunk;
  const std::size_t R = fam.rows;
  const bool q4 = fam.mode == NpuQuantMode::kQ4Q4nx;
  const hrx::bo* const eye_bo = (q4 ? eye_w_q4_ : eye_w_).blocks[0].device();
  const hrx::ext::bo* const sel_bo = (q4 ? selector_q4_ : selector_).get();
  const std::string base(fam.base);
  const std::string k_p4 = base + "_pitch4", k_sum = base + "_sum",
                    k_sum_p4 = base + "_sum_pitch4";

  const std::size_t ws0_bytes =
      chunks * nb_count * groups * kRegionBytes + kSlack;
  if (!EnsureBuffer(&ws0_[n_ops], ws0_bytes, error))
    return false;
  hrx::ext::bo* ws0 = ws0_[n_ops].get();
  hrx::ext::bo* ws1 = nullptr;
  if (groups > 1) {
    if (!EnsureBuffer(&ws1_[n_ops], chunks * nb_count * kRegionBytes + kSlack,
                      error))
      return false;
    ws1 = ws1_[n_ops].get();
  }

  std::vector<std::unique_ptr<hrx::bo>> views;
  auto view = [&](hrx::bo* parent, std::size_t bytes,
                  std::size_t off) -> const hrx::bo* {
    views.push_back(std::make_unique<hrx::bo>(*parent, bytes, off));
    return views.back().get();
  };
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  std::vector<Step> steps;
  HrxSession* s = engine_->session();
  auto flush = [&]() -> bool {
    if (steps.empty())
      return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = s->RunKernelChain(steps, error);
    if (npu_ms != nullptr) {
      *npu_ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    }
    steps.clear();
    return ok;
  };

  const std::size_t sub_bytes = R * kSlice * sizeof(std::uint16_t);
  const std::size_t row_bytes4 = kSlots * kSlice * sizeof(std::uint16_t);
  for (std::size_t ch = 0; ch < chunks; ++ch) {
    for (std::size_t sub = 0; sub < kChunk / R; ++sub) {
      const std::size_t row0 = sub * R;
      if (ch * kChunk + row0 >= a.rows)
        break;
      for (std::size_t nb = 0; nb < nb_count; ++nb) {
        const std::size_t reg0 = ((ch * nb_count + nb) * groups) * kRegionBytes;
        // 1. every operand into its slot (pitch-4 GEMM streams): the K blocks,
        // then the bias
        for (std::size_t j = 0; j < n_ops; ++j) {
          const std::size_t g = j / kSlots, slot = j % kSlots;
          const hrx::bo* out =
              view(ws0, R * row_bytes4,
                   reg0 + g * kRegionBytes + row0 * row_bytes4 +
                       slot * kSlice * sizeof(std::uint16_t));
          if (j < nk_eff && chunked) {
            const auto& kc = w.k_chunks[j];
            const hrx::bo* av = view(
                a.bo.get(), (kc.s - 1) * NpuDeviceMatrix::kBlockBytes + sub_bytes,
                a.BlockOffset(ch, kc.kb0) +
                    row0 * kSlice * sizeof(std::uint16_t));
            if (kc.s == 1)
              steps.push_back({k_p4, {av, wb[kc.kb0 * nb_count + nb], out}});
            else
              steps.push_back({base + "_k" + std::to_string(kc.s) + "_pitch4",
                               {av, kc.regions[nb].get(), out}});
          } else if (j < kb_count && !chunked) {
            const hrx::bo* av = view(
                a.bo.get(), sub_bytes,
                a.BlockOffset(ch, j) + row0 * kSlice * sizeof(std::uint16_t));
            steps.push_back({k_p4, {av, wb[j * nb_count + nb], out}});
          } else if (j == bias_slot) {
            const hrx::bo* av = view(bias->blocks.get(), sub_bytes,
                                     nb * NpuDeviceMatrix::kBlockBytes);
            steps.push_back({k_p4, {av, eye_bo, out}});
          } else {  // the residual, copied into its slot by an identity GEMM
            const hrx::bo* av = view(residual->bo.get(), sub_bytes,
                                     residual->BlockOffset(ch, nb) +
                                         row0 * kSlice * sizeof(std::uint16_t));
            steps.push_back({k_p4, {av, eye_bo, out}});
          }
        }
        // 2. level 0: add the four slots of each group
        for (std::size_t g = 0; g < groups; ++g) {
          const hrx::bo* av = view(ws0, R * row_bytes4,
                                   reg0 + g * kRegionBytes + row0 * row_bytes4);
          if (groups == 1) {
            const hrx::bo* cv = view(
                c->bo.get(), sub_bytes,
                c->BlockOffset(ch, nb) + row0 * kSlice * sizeof(std::uint16_t));
            steps.push_back({k_sum, {av, sel_bo, cv}});
          } else {
            const std::size_t reg1 = (ch * nb_count + nb) * kRegionBytes;
            const hrx::bo* o1 = view(
                ws1, R * row_bytes4,
                reg1 + row0 * row_bytes4 + g * kSlice * sizeof(std::uint16_t));
            steps.push_back({k_sum_p4, {av, sel_bo, o1}});
          }
        }
        // 3. level 1: add the group sums
        if (groups > 1) {
          const std::size_t reg1 = (ch * nb_count + nb) * kRegionBytes;
          const hrx::bo* av =
              view(ws1, R * row_bytes4, reg1 + row0 * row_bytes4);
          const hrx::bo* cv = view(
              c->bo.get(), sub_bytes,
              c->BlockOffset(ch, nb) + row0 * kSlice * sizeof(std::uint16_t));
          steps.push_back({k_sum, {av, sel_bo, cv}});
        }
        if (steps.size() >= kBatchSteps && !flush())
          return false;
      }
    }
  }
  return flush();
}

// Overlay only: the whole K (2..4 blocks) in one dispatch per (64-row
// sub-block, N block), then an optional residual add on the 256-row block.
bool NpuDeviceGemm::RunLongKPath(const NpuDeviceMatrix& a,
                                 const QuantWeightMatrix& w, NpuDeviceMatrix* c,
                                 double* npu_ms, std::string* error,
                                 const NpuDeviceMatrix* residual,
                                 const NpuDeviceBias* bias) {
  const std::size_t kb_count = w.Kp / kSlice, nb_count = w.Np / kSlice;
  std::vector<const hrx::bo*> wsrc(nb_count, nullptr);
  if (kb_count == 1) {
    for (const auto& blk : w.blocks)
      wsrc[blk.n0 / kSlice] = blk.device();
  } else {
    for (std::size_t nb = 0; nb < nb_count; ++nb)
      wsrc[nb] = w.long_k[nb].get();
  }
  if (!EnsureMatrix(a.rows, w.N, c, error))
    return false;
  if (c->cols_pad != w.Np) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: output width mismatch";
    return false;
  }
  const std::string kernel = kb_count == 1
                                 ? std::string("q8_1024x1024")
                                 : "q8_1024x1024_k" + std::to_string(kb_count);
  const std::size_t chunks = c->rows_pad / kChunk;
  const std::size_t blk = NpuDeviceMatrix::kBlockBytes;
  constexpr std::size_t R = 64;
  const std::size_t sub_bytes = R * kSlice * sizeof(std::uint16_t);
  const bool adds = residual != nullptr || bias != nullptr;
  // a bias slice that is all zero needs no add
  auto bias_at = [&](std::size_t nb) {
    return bias != nullptr &&
           (bias->nonzero.size() != nb_count || bias->nonzero[nb] != 0);
  };
  // up to 64 valid rows in a chunk: add only those (the m64 add streams a
  // quarter of the block); more: the whole 256-row block in one dispatch
  const bool m64_add = engine_->session()->HasIronKernel("add_bf16_m64");
  const bool m128_add = engine_->session()->HasIronKernel("add_bf16_m128");
  if (adds && (!EnsureBuffer(&scratch_[0], blk, error) ||
               !EnsureBuffer(&scratch_[1], blk, error)))
    return false;
  if (adds) {
    if (partials_.empty())
      partials_.resize(1);
    if (!EnsureBuffer(&partials_[0], c->bytes(), error))
      return false;
  }
  hrx::ext::bo* const partial = adds ? partials_[0].get() : nullptr;
  std::vector<std::unique_ptr<hrx::bo>> views;
  auto view = [&](hrx::bo* parent, std::size_t bytes,
                  std::size_t off) -> const hrx::bo* {
    views.push_back(std::make_unique<hrx::bo>(*parent, bytes, off));
    return views.back().get();
  };
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  std::vector<Step> steps;
  HrxSession* s = engine_->session();
  auto flush = [&]() -> bool {
    if (steps.empty())
      return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = s->RunKernelChain(steps, error);
    if (npu_ms != nullptr) {
      *npu_ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    }
    steps.clear();
    return ok;
  };
  // Wide-N (LM head): 8 consecutive 1024-wide N blocks in one dispatch, for
  // runs of blocks without a bias/residual add, when the chunk has <= 64 valid
  // rows and the weight blocks are contiguous in the arena in N order.
  constexpr std::size_t kWide = 8;
  bool wide_ok = kb_count == 1 && w.arena != nullptr && residual == nullptr &&
                 engine_->session()->HasIronKernel("q8_1024x1024_wn8") &&
                 w.blocks.size() == nb_count;
  for (std::size_t i = 0; wide_ok && i < w.blocks.size(); ++i)
    wide_ok = w.blocks[i].n0 == i * kSlice && w.blocks[i].k0 == 0 &&
              w.blocks[i].view != nullptr &&
              w.blocks[i].view->size() == kQ8Block1024Bytes &&
              w.blocks[i].view->bind_offset_ == i * kQ8Block1024Bytes;
  for (std::size_t ch = 0; ch < chunks; ++ch) {
    if (ch * kChunk >= a.rows)
      break;
    for (std::size_t nb = 0; nb < nb_count; ++nb) {
      if (wide_ok && a.rows - ch * kChunk <= R && nb + kWide <= nb_count) {
        bool plain = true;
        for (std::size_t j = 0; j < kWide; ++j)
          plain = plain && !bias_at(nb + j);
        if (plain) {
          const hrx::bo* av = view(
              a.bo.get(), sub_bytes, a.BlockOffset(ch, 0));
          const hrx::bo* wv = view(w.arena.get(), kWide * kQ8Block1024Bytes,
                                   nb * kQ8Block1024Bytes);
          const hrx::bo* cv =
              view(c->bo.get(), kWide * blk, c->BlockOffset(ch, nb));
          steps.push_back({"q8_1024x1024_wn8", {av, wv, cv}});
          nb += kWide - 1;
          if (steps.size() >= kBatchSteps && !flush())
            return false;
          continue;
        }
      }
      for (std::size_t sub = 0; sub < kChunk / R; ++sub) {
        const std::size_t row0 = sub * R;
        if (ch * kChunk + row0 >= a.rows)
          break;
        // A spans the S consecutive K blocks of this chunk; the kernel reads
        // this row sub-block of each (block stride = one 256x1024 block).
        const hrx::bo* av =
            view(a.bo.get(), (kb_count - 1) * blk + sub_bytes,
                 a.BlockOffset(ch, 0) + row0 * kSlice * sizeof(std::uint16_t));
        const bool nb_adds = residual != nullptr || bias_at(nb);
        hrx::ext::bo* const target = nb_adds ? partial : c->bo.get();
        const hrx::bo* cv =
            view(target, sub_bytes,
                 c->BlockOffset(ch, nb) + row0 * kSlice * sizeof(std::uint16_t));
        steps.push_back({kernel, {av, wsrc[nb], cv}});
      }
      if (residual != nullptr || bias_at(nb)) {
        hrx::ext::bo* const target = partial;
        const std::size_t off = c->BlockOffset(ch, nb);
        const bool small = m64_add && a.rows - ch * kChunk <= 64;
        const bool half = !small && m128_add && a.rows - ch * kChunk <= 128;
        const std::size_t len = small ? sub_bytes : (half ? blk / 2 : blk);
        const char* add_k =
            small ? "add_bf16_m64" : (half ? "add_bf16_m128" : kAddKernel);
        const hrx::bo* acc = view(target, len, off);
        const std::size_t n_add = (residual != nullptr) + (bias_at(nb) ? 1 : 0);
        for (std::size_t i = 0; i < n_add; ++i) {
          const bool is_res = residual != nullptr && i == 0;
          const hrx::bo* in = is_res ? view(residual->bo.get(), len,
                                            residual->BlockOffset(ch, nb))
                                     : view(bias->blocks.get(), len, nb * blk);
          const hrx::bo* out =
              i + 1 == n_add
                  ? view(c->bo.get(), len, off)
                  : static_cast<const hrx::bo*>(scratch_[i & 1].get());
          steps.push_back({add_k, {acc, in, out}});
          acc = out;
        }
      }
      if (steps.size() >= kBatchSteps && !flush())
        return false;
    }
  }
  return flush();
}

bool NpuDeviceGemm::RunAddPath(const NpuDeviceMatrix& a,
                               const QuantWeightMatrix& w, NpuDeviceMatrix* c,
                               double* npu_ms, std::string* error,
                               const NpuDeviceBias* bias) {
  const std::size_t kb_count = w.Kp / kSlice, nb_count = w.Np / kSlice;
  // Weight blocks by (k block, n block); every block must be a resident
  // 1024x1024.
  std::vector<const hrx::bo*> wb(kb_count * nb_count, nullptr);
  for (const auto& blk : w.blocks) {
    if (blk.block_dim != kSlice || blk.device() == nullptr) {
      if (error != nullptr)
        *error = "NpuDeviceGemm::Run: weight must be resident 1024x1024 blocks";
      return false;
    }
    wb[(blk.k0 / kSlice) * nb_count + blk.n0 / kSlice] = blk.device();
  }
  if (!EnsureMatrix(a.rows, w.N, c, error))
    return false;
  if (c->cols_pad != w.Np) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: output width mismatch";
    return false;
  }
  if (bias != nullptr &&
      (bias->blocks == nullptr || bias->slices != nb_count)) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: bias does not match the weight width";
    return false;
  }
  const std::size_t operands = kb_count + (bias != nullptr ? 1 : 0);

  HrxSession* s = engine_->session();
  const Family* fam = &fams_[w.mode == NpuQuantMode::kQ4Q4nx ? 3 : 0];
  double best = 1e30;
  for (const Family& f : fams_) {
    if (f.mode != w.mode || !s->HasIronKernel(f.base))
      continue;
    const double cost = double((a.rows + f.rows - 1) / f.rows) * f.cost_us;
    if (cost < best) {
      best = cost;
      fam = &f;
    }
  }
  if (!s->HasIronKernel(fam->base)) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: no 1024 kernel loaded for this weight mode";
    return false;
  }
  const std::size_t R = fam->rows;
  const std::size_t chunks = c->rows_pad / kChunk;

  std::vector<hrx::ext::bo*> target(kb_count, nullptr);
  if (operands == 1) {
    target[0] = c->bo.get();
  } else {
    if (partials_.size() < kb_count)
      partials_.resize(kb_count);
    for (std::size_t k = 0; k < kb_count; ++k) {
      if (!EnsureBuffer(&partials_[k], c->bytes(), error))
        return false;
      target[k] = partials_[k].get();
    }
  }

  std::vector<std::unique_ptr<hrx::bo>> views;
  auto view = [&](hrx::bo* parent, std::size_t bytes,
                  std::size_t off) -> const hrx::bo* {
    views.push_back(std::make_unique<hrx::bo>(*parent, bytes, off));
    return views.back().get();
  };
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  std::vector<Step> steps;
  auto flush = [&]() -> bool {
    if (steps.empty())
      return true;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = s->RunKernelChain(steps, error);
    if (npu_ms != nullptr) {
      *npu_ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    }
    steps.clear();
    return ok;
  };

  const std::size_t sub_bytes = R * kSlice * sizeof(std::uint16_t);
  for (std::size_t ch = 0; ch < chunks; ++ch) {
    for (std::size_t sub = 0; sub < kChunk / R; ++sub) {
      if (ch * kChunk + sub * R >= a.rows)
        break;
      for (std::size_t nb = 0; nb < nb_count; ++nb) {
        for (std::size_t kb = 0; kb < kb_count; ++kb) {
          const hrx::bo* av = view(a.bo.get(), sub_bytes,
                                   a.BlockOffset(ch, kb) + sub * sub_bytes);
          const hrx::bo* cv = view(target[kb], sub_bytes,
                                   c->BlockOffset(ch, nb) + sub * sub_bytes);
          steps.push_back({fam->base, {av, wb[kb * nb_count + nb], cv}});
          if (steps.size() >= kBatchSteps && !flush())
            return false;
        }
      }
    }
  }
  if (!flush())
    return false;

  if (operands > 1) {
    if (!EnsureBuffer(&scratch_[0], NpuDeviceMatrix::kBlockBytes, error) ||
        !EnsureBuffer(&scratch_[1], NpuDeviceMatrix::kBlockBytes, error)) {
      return false;
    }
    const std::size_t blk = NpuDeviceMatrix::kBlockBytes;
    for (std::size_t ch = 0; ch < chunks; ++ch) {
      if (ch * kChunk >= a.rows)
        break;
      for (std::size_t nb = 0; nb < nb_count; ++nb) {
        const std::size_t off = c->BlockOffset(ch, nb);
        const hrx::bo* acc = view(target[0], blk, off);
        for (std::size_t k = 1; k < operands; ++k) {
          const hrx::bo* in = k < kb_count
                                  ? view(target[k], blk, off)
                                  : view(bias->blocks.get(), blk, nb * blk);
          const hrx::bo* out =
              (k + 1 == operands)
                  ? view(c->bo.get(), blk, off)
                  : static_cast<const hrx::bo*>(scratch_[k & 1].get());
          steps.push_back({kAddKernel, {acc, in, out}});
          acc = out;
          if (steps.size() >= kBatchSteps && !flush())
            return false;
        }
      }
    }
    if (!flush())
      return false;
  }
  return true;
}

}  // namespace mbufo::core::npu