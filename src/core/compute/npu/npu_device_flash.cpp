#include "src/core/compute/npu/npu_device_flash.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace mbufo::core::npu {
namespace {

bool ReadWords(const std::string& path, std::vector<std::uint32_t>* out) {
  std::ifstream f(path, std::ios::binary);
  if (!f)
    return false;
  std::vector<char> bytes((std::istreambuf_iterator<char>(f)),
                          std::istreambuf_iterator<char>());
  if (bytes.size() % sizeof(std::uint32_t) != 0)
    return false;
  out->resize(bytes.size() / sizeof(std::uint32_t));
  std::memcpy(out->data(), bytes.data(), bytes.size());
  return true;
}

bool Fail(std::string* e, std::string m) {
  if (e != nullptr)
    *e = std::move(m);
  return false;
}

/// Zero rows [from, to) of a device matrix, in every column slice.
void ZeroRows(const NpuDeviceMatrix& m, std::size_t from, std::size_t to) {
  auto* base = m.bo->map<std::uint8_t*>();
  m.bo->invalidate();
  const std::size_t slices = m.cols_pad / NpuDeviceMatrix::kColSlice;
  for (std::size_t r = from; r < to; ++r) {
    for (std::size_t s = 0; s < slices; ++s) {
      std::uint8_t* row =
          base + m.BlockOffset(r / NpuDeviceMatrix::kRowChunk, s) +
          (r % NpuDeviceMatrix::kRowChunk) * NpuDeviceMatrix::kColSlice *
              sizeof(std::uint16_t);
      std::memset(row, 0, NpuDeviceMatrix::kColSlice * sizeof(std::uint16_t));
    }
  }
  m.bo->flush();
}

}  // namespace

NpuDeviceFlash::NpuDeviceFlash(HrxSession* session, std::string dir,
                               std::size_t head_dim, bool causal,
                               std::size_t kv_heads)
    : session_(session),
      dir_(std::move(dir)),
      d_(head_dim),
      causal_(causal),
      kv_heads_(kv_heads) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir_, ec))
    return;
  const std::string prefix =
      std::string(causal_ ? "flash_devc_d" : "flash_dev_d") +
      std::to_string(d_);
  const std::string kvpart =
      kv_heads_ != 0 ? "_k" + std::to_string(kv_heads_) : std::string();
  const std::string fmt = prefix + "_h%lu" + kvpart + "_p%lu.%15s";
  for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
    const std::string name = entry.path().filename().string();
    unsigned long heads = 0, pad = 0;
    char tail[16] = {0};
    if (std::sscanf(name.c_str(), fmt.c_str(), &heads, &pad, tail) != 3 ||
        std::string(tail) != "xclbin" || pad % kPadUnit != 0)
      continue;
    Bundle b;
    b.stem = dir_ + "/" + prefix + "_h" + std::to_string(heads) + kvpart +
             "_p" + std::to_string(pad);
    std::ifstream pf(b.stem + ".patch");
    if (!pf || !std::filesystem::exists(b.stem + ".insts.bin", ec))
      continue;
    unsigned long w = 0;
    while (pf >> w)
      b.patch.push_back(static_cast<std::uint32_t>(w));
    if (!b.patch.empty())
      bundles_[{heads, pad}] = std::move(b);
  }
}

bool NpuDeviceFlash::Supports(std::size_t n, std::size_t heads) const {
  return session_ != nullptr && n > 0 &&
         bundles_.count({heads, PaddedLength(n)}) != 0;
}

bool NpuDeviceFlash::EnsureKernel(const Bundle& b, std::size_t n,
                                  const NpuDeviceMatrix& q,
                                  const NpuDeviceMatrix& k,
                                  const NpuDeviceMatrix& v, NpuDeviceMatrix* o,
                                  std::string* error) {
  if (loaded_stem_ == b.stem && loaded_n_ == n)
    return true;
  std::vector<std::uint32_t> words;
  if (!ReadWords(b.stem + ".insts.bin", &words))
    return Fail(error, "device flash: cannot read " + b.stem + ".insts.bin");
  for (const std::uint32_t at : b.patch) {
    if (at >= words.size())
      return Fail(error, "device flash: patch offset out of range");
    words[at] = static_cast<std::uint32_t>(n);
  }
  (void)session_->Sync(nullptr);
  const bool same_xclbin = loaded_stem_ == b.stem;
  if (!loaded_stem_.empty())
    session_->UnloadIronKernel(loaded_stem_);
  loaded_stem_.clear();
  loaded_n_ = 0;
  // The cores of this design read the sequence length only when their program
  // is loaded. Loading new length words for the xclbin that is already resident
  // changes nothing on the device (every later length ran as the first one,
  // measured: the same kernel time for 700, 900 and 1000 tokens). Dispatching
  // any other xclbin first evicts the resident program, so the next dispatch of
  // this one starts its cores again.
  if (same_xclbin && evict_ && !evict_(error))
    return false;
  // A freshly loaded kernel can time out on its first dispatch and a timed-out
  // context never recovers: warm up right after loading and, on failure, load a
  // fresh context (see NpuFlashAttention).
  for (int attempt = 0; attempt < 3; ++attempt) {
    if (!session_->LoadIronKernelWords(b.stem, b.stem + ".xclbin", words,
                                       error))
      return false;
    (void)session_->Sync(nullptr);
    if (session_->RunKernelSync(
            b.stem, {q.bo.get(), k.bo.get(), v.bo.get(), o->bo.get()}, error)) {
      loaded_stem_ = b.stem;
      loaded_n_ = n;
      return true;
    }
    session_->UnloadIronKernel(b.stem);
    (void)session_->Sync(nullptr);
  }
  return false;
}

bool NpuDeviceFlash::Run(const NpuDeviceMatrix& q, const NpuDeviceMatrix& k,
                         const NpuDeviceMatrix& v, std::size_t n,
                         std::size_t heads, NpuDeviceMatrix* ctx,
                         double* npu_ms, std::string* error,
                         std::size_t q_rows) {
  const std::size_t pad = PaddedLength(n);
  const auto it = bundles_.find({heads, pad});
  if (session_ == nullptr || it == bundles_.end())
    return Fail(error, "device flash: no kernel for this shape");
  const std::size_t kv_cols = (kv_heads_ != 0 ? kv_heads_ : heads) * d_;
  if (q.cols != heads * d_ || k.cols != kv_cols || v.cols != kv_cols ||
      ctx->bo == nullptr || ctx->cols != q.cols)
    return Fail(error,
                "device flash: matrix shapes do not match heads * head_dim");
  for (const NpuDeviceMatrix* m :
       {&q, &k, &v, static_cast<const NpuDeviceMatrix*>(ctx)}) {
    const std::size_t need = pad * m->cols_pad * sizeof(std::uint16_t);
    if (m->bo == nullptr || m->bo->size_ < need)
      return Fail(
          error,
          "device flash: a matrix buffer is smaller than the padded length");
  }
  ZeroRows(q, q_rows != 0 ? q_rows : n, pad);
  ZeroRows(k, n, pad);
  ZeroRows(v, n, pad);
  if (!EnsureKernel(it->second, n, q, k, v, ctx, error))
    return false;
  const auto t0 = std::chrono::steady_clock::now();
  if (!session_->RunKernelSync(
          loaded_stem_, {q.bo.get(), k.bo.get(), v.bo.get(), ctx->bo.get()},
          error))
    return false;
  if (npu_ms != nullptr)
    *npu_ms += std::chrono::duration<double, std::milli>(
                   std::chrono::steady_clock::now() - t0)
                   .count();
  return true;
}

}  // namespace mbufo::core::npu