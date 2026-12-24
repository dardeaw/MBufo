#include "src/core/compute/npu/npu_flash_attention.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include "src/core/compute/npu/npu_host_bf16.hpp"


#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_pooling.hpp"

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

}  // namespace

NpuFlashAttention::NpuFlashAttention(HrxSession* session, std::string dir,
                                     std::size_t head_dim)
    : session_(session), dir_(std::move(dir)), head_dim_(head_dim) {
  std::error_code ec;
  if (!std::filesystem::is_directory(dir_, ec))
    return;
  for (const auto& entry : std::filesystem::directory_iterator(dir_, ec)) {
    const std::string name = entry.path().filename().string();
    unsigned long heads = 0, pad = 0;
    char tail[16] = {0};
    const std::string pat = "flash_d" + std::to_string(head_dim_) + "_h%lu_p%lu.%15s";
    if (std::sscanf(name.c_str(), pat.c_str(), &heads, &pad,
                    tail) != 3 ||
        std::string(tail) != "xclbin" || pad % kPadUnit != 0) {
      continue;
    }
    Bundle b;
    b.stem = dir_ + "/flash_d" + std::to_string(head_dim_) + "_h" +
             std::to_string(heads) + "_p" + std::to_string(pad);
    std::ifstream pf(b.stem + ".patch");
    if (!pf || !std::filesystem::exists(b.stem + ".insts.bin", ec))
      continue;
    unsigned long w = 0;
    while (pf >> w)
      b.patch.push_back(static_cast<std::uint32_t>(w));
    if (b.patch.empty())
      continue;
    bundles_[{heads, pad}] = std::move(b);
  }
}

bool NpuFlashAttention::Supports(std::size_t n, std::size_t heads) const {
  if (session_ == nullptr || n == 0)
    return false;
  const auto it = bundles_.lower_bound({heads, PaddedLength(n)});
  return it != bundles_.end() && it->first.first == heads;
}

bool NpuFlashAttention::EnsureKernel(const Bundle& b, std::size_t n,
                                     std::string* error) {
  if (loaded_stem_ == b.stem && loaded_n_ == n)
    return true;
  std::vector<std::uint32_t> words;
  if (!ReadWords(b.stem + ".insts.bin", &words)) {
    if (error != nullptr)
      *error = "flash attention: cannot read " + b.stem + ".insts.bin";
    return false;
  }
  for (const std::uint32_t at : b.patch) {
    if (at >= words.size()) {
      if (error != nullptr)
        *error = "flash attention: patch offset out of range";
      return false;
    }
    words[at] = static_cast<std::uint32_t>(n);
  }
  (void)session_->Sync(
      nullptr);  // nothing in flight while the context is replaced
  const bool same_xclbin = loaded_stem_ == b.stem;
  if (!loaded_stem_.empty())
    session_->UnloadIronKernel(loaded_stem_);
  loaded_stem_.clear();
  loaded_n_ = 0;
  // The cores read the sequence length only when their program is loaded, so
  // new length words for the xclbin that is already resident change nothing on
  // the device (the old length keeps being used). Dispatching another xclbin
  // first evicts the resident program (see NpuDeviceFlash).
  if (same_xclbin && evict_ && !evict_(error))
    return false;

  // The first dispatch of a freshly loaded kernel can time out on the device,
  // and a timed-out context never recovers (every later dispatch on it fails).
  // A kernel loaded after that one works, so warm up right after loading and,
  // on failure, load a fresh context and try again.
  constexpr int kMaxLoads = 3;
  for (int attempt = 0; attempt < kMaxLoads; ++attempt) {
    if (!session_->LoadIronKernelWords(b.stem, b.stem + ".xclbin", words,
                                       error)) {
      return false;
    }
    (void)session_->Sync(nullptr);
    if (session_->RunKernelSync(
            b.stem, {q_.get(), k_.get(), v_.get(), o_.get()}, error)) {
      loaded_stem_ = b.stem;
      loaded_n_ = n;
      return true;
    }
    session_->UnloadIronKernel(b.stem);
    (void)session_->Sync(nullptr);
  }
  return false;  // never completed: the caller falls back to the host
}

bool NpuFlashAttention::EnsureBuffers(std::size_t bytes, std::string* error) {
  if (bo_bytes_ == bytes && q_ && k_ && v_ && o_)
    return true;
  q_ = session_->AllocBo(bytes, error);
  k_ = session_->AllocBo(bytes, error);
  v_ = session_->AllocBo(bytes, error);
  o_ = session_->AllocBo(bytes, error);
  if (!q_ || !k_ || !v_ || !o_) {
    q_.reset();
    k_.reset();
    v_.reset();
    o_.reset();
    bo_bytes_ = 0;
    return false;
  }
  bo_bytes_ = bytes;
  return true;
}

bool NpuFlashAttention::Run(const float* q, const float* k, const float* v,
                            std::size_t n, std::size_t heads, float* ctx,
                            std::string* error, std::size_t src_row_stride) {
  // Smallest bundle of this head count that holds n rows (a longer bundle runs
  // a shorter n through the patched length, as for 4128 -> 4608).
  auto it = bundles_.lower_bound({heads, PaddedLength(n)});
  const std::size_t pad_exact = it != bundles_.end() ? it->first.second : 0;
  if (session_ == nullptr || it == bundles_.end() || it->first.first != heads) {
    if (error != nullptr)
      *error = "flash attention: no kernel for this shape";
    return false;
  }
  // A kernel's time follows heads * pad^2. When the only bundle of this head
  // count is much longer than n, several passes of a shorter bundle with
  // another head count cost less; heads are independent of each other.
  const auto cost = [&](std::size_t bundle_heads, std::size_t pad) {
    return (heads + bundle_heads - 1) / bundle_heads * bundle_heads * pad * pad;
  };
  std::size_t best = cost(heads, pad_exact);
  for (auto b = bundles_.begin(); b != bundles_.end(); ++b) {
    if (b->first.second < PaddedLength(n))
      continue;
    const std::size_t c = cost(b->first.first, b->first.second);
    if (c < best) {
      best = c;
      it = b;
    }
  }
  for (std::size_t h = 0; h < heads; h += it->first.first) {
    if (!RunHeads(it->second, it->first.first, it->first.second, q, k, v, n,
                  heads, h, ctx, error, src_row_stride)) {
      return false;
    }
  }
  return true;
}

bool NpuFlashAttention::RunHeads(const Bundle& bundle, std::size_t slots,
                                 std::size_t pad, const float* q,
                                 const float* k, const float* v, std::size_t n,
                                 std::size_t heads, std::size_t first,
                                 float* ctx, std::string* error,
                                 std::size_t src_row_stride) {
  const std::size_t active = std::min(slots, heads - first);
  const std::size_t elems = slots * pad * head_dim_;
  if (!EnsureBuffers(elems * sizeof(std::uint16_t), error))
    return false;
  if (!EnsureKernel(bundle, n, error))
    return false;

  const auto fp0 = std::chrono::steady_clock::now();
  const std::size_t row = heads * head_dim_;
  const std::size_t srow = src_row_stride ? src_row_stride : row;
  auto* dq = q_->map<std::uint16_t*>();
  auto* dk = k_->map<std::uint16_t*>();
  auto* dv = v_->map<std::uint16_t*>();
  PoolFor(
      slots,
      [&](std::size_t h0, std::size_t h1) {
        for (std::size_t h = h0; h < h1; ++h) {
          const std::size_t off_d = h * pad * head_dim_;
          const std::size_t off_s = (first + h) * head_dim_;
          if (h >= active) {  // unused head slot
            const std::size_t bytes = pad * head_dim_ * sizeof(std::uint16_t);
            std::memset(dq + off_d, 0, bytes);
            std::memset(dk + off_d, 0, bytes);
            std::memset(dv + off_d, 0, bytes);
            continue;
          }
          for (std::size_t t = 0; t < n; ++t) {
            PackBf16Row(q + t * srow + off_s, dq + off_d + t * head_dim_,
                        head_dim_);
            PackBf16Row(k + t * srow + off_s, dk + off_d + t * head_dim_,
                        head_dim_);
            PackBf16Row(v + t * srow + off_s, dv + off_d + t * head_dim_,
                        head_dim_);
          }
          const std::size_t zbytes =
              (pad - n) * head_dim_ * sizeof(std::uint16_t);
          if (zbytes > 0) {
            std::memset(dq + off_d + n * head_dim_, 0, zbytes);
            std::memset(dk + off_d + n * head_dim_, 0, zbytes);
            std::memset(dv + off_d + n * head_dim_, 0, zbytes);
          }
        }
      },
      1);
  q_->flush();
  k_->flush();
  v_->flush();

  const auto fp1 = std::chrono::steady_clock::now();
  if (!session_->RunKernelSync(
          loaded_stem_, {q_.get(), k_.get(), v_.get(), o_.get()}, error)) {
    return false;
  }
  const auto fp2 = std::chrono::steady_clock::now();
  o_->invalidate();
  const auto* src = o_->map<const std::uint16_t*>();
  PoolFor(
      active,
      [&](std::size_t h0, std::size_t h1) {
        for (std::size_t h = h0; h < h1; ++h) {
          const std::uint16_t* sp = src + h * pad * head_dim_;
          for (std::size_t t = 0; t < n; ++t) {
            UnpackBf16Row(sp + t * head_dim_,
                          ctx + t * row + (first + h) * head_dim_, head_dim_);
          }
        }
      },
      1);
  if (std::getenv("NPU_FLASH_PROF") != nullptr) {
    const auto fp3 = std::chrono::steady_clock::now();
    auto d = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    std::fprintf(stderr, "[flash-prof] n=%zu pad=%zu pack %.1f kernel %.1f unpack %.1f ms\n", n, pad, d(fp0, fp1), d(fp1, fp2), d(fp2, fp3));
  }
  return true;
}

}  // namespace mbufo::core::npu