#include "src/core/compute/npu/npu_device_gemm.hpp"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>

#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_pooling.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

namespace {
constexpr const char* kAddKernel = "add_bf16_262144";
constexpr std::size_t kChunk = NpuDeviceMatrix::kRowChunk;
constexpr std::size_t kSlice = NpuDeviceMatrix::kColSlice;
constexpr std::size_t kBatchSteps = 48;
std::size_t RoundUp(std::size_t v, std::size_t m) {
  return (v + m - 1) / m * m;
}
}  // namespace

bool NpuDeviceGemm::Init(std::string* error) {
  ready_ = false;
  if (engine_ == nullptr || !engine_->ready()) {
    if (error != nullptr)
      *error = "NpuDeviceGemm: engine not ready";
    return false;
  }
  HrxSession* s = engine_->session();
  if (!s->HasIronKernel(kAddKernel)) {
    const std::string dir = engine_->kernel_dir();
    const std::string xcl = dir + "/" + kAddKernel + ".xclbin";
    if (!std::filesystem::exists(xcl)) {
      if (error != nullptr)
        *error = std::string("NpuDeviceGemm: missing ") + xcl;
      return false;
    }
    if (!s->LoadIronKernel(kAddKernel, xcl,
                           dir + "/" + kAddKernel + ".insts.bin", error)) {
      return false;
    }
  }
  ready_ = true;
  return true;
}

bool NpuDeviceGemm::EnsureBuffer(std::unique_ptr<hrx::ext::bo>* bo,
                                 std::size_t bytes, std::string* error) {
  if (*bo != nullptr && (*bo)->size_ >= bytes)
    return true;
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
  return EnsureBuffer(&m->bo, m->bytes(), error);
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
  if (!EnsureBuffer(&out->bo, out->slices * NpuDeviceMatrix::kBlockBytes,
                    error))
    return false;
  auto* base = out->bo->map<std::uint16_t*>();
  for (std::size_t sl = 0; sl < out->slices; ++sl) {
    std::uint16_t* blk =
        base + sl * NpuDeviceMatrix::kBlockBytes / sizeof(std::uint16_t);
    for (std::size_t i = 0; i < kSlice; ++i) {
      const std::size_t col = sl * kSlice + i;
      blk[i] = col < n ? FloatToBf16Rne(bias[col]) : 0;
    }
    for (std::size_t r = 1; r < kChunk; ++r)
      std::memcpy(blk + r * kSlice, blk, kSlice * sizeof(std::uint16_t));
  }
  out->bo->flush();
  return true;
}

bool NpuDeviceGemm::Run(const NpuDeviceMatrix& a, const QuantWeightMatrix& w,
                        NpuDeviceMatrix* c, double* npu_ms, std::string* error,
                        const NpuDeviceBias* bias) {
  if (!ready_ || a.bo == nullptr) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: not ready";
    return false;
  }
  if (w.mode != NpuQuantMode::kQ8Bfp16 || w.Kp != a.cols_pad) {
    if (error != nullptr)
      *error =
          "NpuDeviceGemm::Run: needs a Q8 weight whose padded K equals A's "
          "padded width";
    return false;
  }
  const std::size_t kb_count = w.Kp / kSlice, nb_count = w.Np / kSlice;
  // Weight blocks by (k block, n block); every block must be a resident
  // 1024x1024.
  std::vector<const hrx::bo*> wb(kb_count * nb_count, nullptr);
  for (const auto& blk : w.blocks) {
    if (blk.block_dim != kSlice || blk.bo == nullptr) {
      if (error != nullptr)
        *error = "NpuDeviceGemm::Run: weight must be resident 1024x1024 blocks";
      return false;
    }
    wb[(blk.k0 / kSlice) * nb_count + blk.n0 / kSlice] = blk.bo.get();
  }
  if (!EnsureMatrix(a.rows, w.N, c, error))
    return false;
  if (c->cols_pad != w.Np) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: output width mismatch";
    return false;
  }

  // Kernel family by row count, the same cost rule as NpuQuantGemmEngine::Gemm.
  HrxSession* s = engine_->session();
  struct Fam {
    const char* name;
    std::size_t rows;
    double cost;
  };
  const Fam fams[] = {{"q8_1024x1024", 64, 60.0},
                      {"q8_1024x1024_m128", 128, 80.0},
                      {"q8_1024x1024_m256", 256, 122.0}};
  const Fam* fam = &fams[0];
  double best = 1e30;
  for (const Fam& f : fams) {
    if (!s->HasIronKernel(f.name))
      continue;
    const double cost = double((a.rows + f.rows - 1) / f.rows) * f.cost;
    if (cost < best) {
      best = cost;
      fam = &f;
    }
  }
  if (!s->HasIronKernel(fam->name)) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: no Q8 1024 kernel loaded";
    return false;
  }
  const std::size_t R = fam->rows;
  const std::size_t chunks = c->rows_pad / kChunk;

  if (bias != nullptr && (bias->bo == nullptr || bias->slices != nb_count)) {
    if (error != nullptr)
      *error = "NpuDeviceGemm::Run: bias does not match the weight width";
    return false;
  }
  const std::size_t operands = kb_count + (bias != nullptr ? 1 : 0);

  // Partial targets: the output itself when there is a single operand,
  // otherwise one buffer per K block.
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

  std::vector<std::unique_ptr<hrx::bo>>
      views;  // keep the sub-buffers alive for the chain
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

  // Phase 1: every GEMM block, one kernel family (a hardware-context switch
  // costs ~2 ms).
  const std::size_t sub_bytes = R * kSlice * sizeof(std::uint16_t);
  for (std::size_t ch = 0; ch < chunks; ++ch) {
    for (std::size_t sub = 0; sub < kChunk / R; ++sub) {
      if (ch * kChunk + sub * R >= a.rows)
        break;  // wholly past the valid rows
      for (std::size_t nb = 0; nb < nb_count; ++nb) {
        for (std::size_t kb = 0; kb < kb_count; ++kb) {
          const hrx::bo* av = view(a.bo.get(), sub_bytes,
                                   a.BlockOffset(ch, kb) + sub * sub_bytes);
          const hrx::bo* cv = view(target[kb], sub_bytes,
                                   c->BlockOffset(ch, nb) + sub * sub_bytes);
          steps.push_back({fam->name, {av, wb[kb * nb_count + nb], cv}});
          if (steps.size() >= kBatchSteps && !flush())
            return false;
        }
      }
    }
  }
  if (!flush())
    return false;

  // Phase 2: sum the K blocks and the bias on the device (ping-pong through two
  // scratch blocks).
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
                                  : view(bias->bo.get(), blk,
                                         nb * NpuDeviceMatrix::kBlockBytes);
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