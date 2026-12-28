// Hy4 Flash EXL3 safetensors checkpoint loader: configuration, resident
// trellis/Q8_0/F32 weights, token embedding decode, and EXL3 Engram mapping.

#include <hip/hip_runtime.h>
#if !defined(_WIN32)
#include <sys/mman.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "exl3/format.hpp"
#include "exl3/pack.hpp"
#include "exl3/reference.hpp"
#include "exl3/rocm/exl3.hpp"
#include "kernels/rocm/hy4_kernels.h"
#include "runtime/hy4_config.hpp"
#include "runtime/hy4_engram.hpp"
#include "runtime/hy4_internal.hpp"
#include "runtime/hy4_runtime.hpp"

namespace mbufo::models::hy4_flash {
namespace {

inline float Bf16ToFloat(std::uint16_t bits) noexcept {
  const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
  float f = 0.0f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float ToFloat(const exl3::PackTensor& t, std::size_t i) noexcept {
  if (t.dtype == exl3::DType::kF32)
    return static_cast<const float*>(t.data)[i];
  if (t.dtype == exl3::DType::kF16)
    return exl3::HalfToFloat(static_cast<const std::uint16_t*>(t.data)[i]);
  return Bf16ToFloat(static_cast<const std::uint16_t*>(t.data)[i]);
}

// Quantizes a row of `cols` floats (multiple of 32) into ggml Q8_0 blocks
// (2-byte fp16 scale + 32 int8 values = 34 bytes per 32 elements).
void QuantizeRowQ8_0(const float* src, std::uint32_t cols, std::uint8_t* dst) {
  const std::uint32_t nb = cols / 32;
  for (std::uint32_t b = 0; b < nb; ++b) {
    const float* x = src + std::size_t{b} * 32;
    float amax = 0.0f;
    for (int j = 0; j < 32; ++j)
      amax = std::max(amax, std::fabs(x[j]));
    const float d = amax / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const std::uint16_t dh = exl3::FloatToHalf(d);
    std::uint8_t* out = dst + std::size_t{b} * 34;
    std::memcpy(out, &dh, 2);
    auto* q = reinterpret_cast<std::int8_t*>(out + 2);
    for (int j = 0; j < 32; ++j) {
      const int v = static_cast<int>(std::lroundf(x[j] * id));
      q[j] = static_cast<std::int8_t>(std::clamp(v, -127, 127));
    }
  }
}

bool Fail(std::string* error, const std::string& what) {
  if (error)
    *error = what;
  return false;
}

}  // namespace

std::unique_ptr<Model> Model::LoadExl3(const std::string& dir_path,
                                       std::string* error,
                                       std::uint32_t max_context) {
  std::unique_ptr<Model> m(new Model());
  m->max_chunk_ =
      max_context != 0 && max_context <= kWideContext ? kMaxChunk : 4096;
  m->shards_ = std::make_unique<Shards>();
  m->shards_->exl3_pack = exl3::Pack::Open(dir_path, error);
  if (!m->shards_->exl3_pack)
    return nullptr;
  const exl3::Pack& pack = *m->shards_->exl3_pack;
  if (!ReadConfigFromExl3(pack, &m->config_, error))
    return nullptr;
  const Config& c = m->config_;

  // Open disk-backed EXL3 Engram table (ngram_embedding.safetensors).
  if (!c.engram_layers.empty()) {
    const std::uint32_t cols = c.EngramCols();
    const std::string pfx0 = "model.layers." +
                             std::to_string(c.engram_layers[0]) +
                             ".engram_layer.multi_head_embedding.embedding.";
    const auto* t0 = pack.Find(pfx0 + "trellis");
    if (!t0 || t0->dtype != exl3::DType::kI16 || t0->shape.size() != 2) {
      Fail(error, "hy4 exl3: missing " + pfx0 + "trellis");
      return nullptr;
    }
    const std::uint64_t row_words = t0->shape[1];
    if (row_words <= 1 || ((row_words - 1) * 16) % c.engram_dim != 0) {
      Fail(error, "hy4 exl3: invalid Engram trellis row width");
      return nullptr;
    }
    const int k_engram =
        static_cast<int>(((row_words - 1) * 16) / c.engram_dim);
    m->engram_exl3_k_ = k_engram;
    const std::uint32_t row_bytes = static_cast<std::uint32_t>(row_words * 2);

    // Verify all module trellis tensors sit contiguously in the same file,
    // and collect their [modules][cols][engram_dim] fp16 head biases.
    std::uint64_t total_rows = 0;
    m->engram_exl3_bias_.assign(c.engram_layers.size() * cols * c.engram_dim,
                                0);
    for (std::size_t e = 0; e < c.engram_layers.size(); ++e) {
      const std::string pfx = "model.layers." +
                              std::to_string(c.engram_layers[e]) +
                              ".engram_layer.multi_head_embedding.embedding.";
      const auto* tr = pack.Find(pfx + "trellis");
      if (!tr || tr->file != t0->file ||
          tr->file_offset != t0->file_offset + total_rows * row_bytes) {
        Fail(error, "hy4 exl3: Engram trellis shards are not contiguous");
        return nullptr;
      }
      if (tr->dtype != exl3::DType::kI16 || tr->shape.size() != 2 ||
          tr->shape[1] != row_words) {
        Fail(error, "hy4 exl3: Engram trellis rows differ in " + pfx);
        return nullptr;
      }
      total_rows += tr->shape[0];
      if (const auto* hb = pack.Find(pfx + "head_bias");
          hb && hb->dtype == exl3::DType::kF16 &&
          hb->Elements() == std::size_t{cols} * c.engram_dim) {
        std::memcpy(m->engram_exl3_bias_.data() + e * cols * c.engram_dim,
                    hb->data, std::size_t{cols} * c.engram_dim * 2);
      }
    }
    // Every hashed row, offset + [0, prime), must lie in the table.
    std::uint64_t hashed_rows = 0;
    for (std::size_t i = 0; i < c.engram_primes.size(); ++i)
      hashed_rows = std::max<std::uint64_t>(
          hashed_rows, std::uint64_t{c.engram_offsets[i]} + c.engram_primes[i]);
    if (hashed_rows > total_rows) {
      Fail(error, "hy4 exl3: Engram table has " + std::to_string(total_rows) +
                      " rows, the hashes reach " + std::to_string(hashed_rows));
      return nullptr;
    }
    const auto& region = pack.Regions()[t0->file];
    m->engram_reader_ = EngramReader::Open(
        region.file_descriptor, t0->file_offset, total_rows, row_bytes, error);
    if (!m->engram_reader_)
      return nullptr;

    m->engram_prime_inv_.resize(c.engram_primes.size(), 0);
    for (std::size_t i = 0; i < c.engram_primes.size(); ++i) {
      if (c.engram_primes[i] >= 2) {
        m->engram_prime_inv_[i] = static_cast<std::uint64_t>(
            (static_cast<unsigned __int128>(1) << 64) / c.engram_primes[i]);
      }
    }
  }

  if (hipStreamCreateWithFlags(&m->stream_, hipStreamNonBlocking) !=
      hipSuccess) {
    Fail(error, "hipStreamCreate failed");
    return nullptr;
  }

  // Estimate resident device bytes (~95 GiB upper bound for WeightAllocator)
  // and hint sequential readahead on trunk shards.
  std::uint64_t est_bytes = 0;
  for (const auto& reg : pack.Regions()) {
    if (reg.source_path.filename() != "ngram_embedding.safetensors") {
      est_bytes += reg.size;
      if (reg.data && reg.size > 0) {
#if !defined(_WIN32)
        (void)madvise(const_cast<void*>(reg.data), reg.size, MADV_SEQUENTIAL);
#endif
      }
    }
  }
  mbufo::hip::WeightAllocator alloc(est_bytes);
  std::fprintf(stderr, "hy4 exl3: loading from %s (%s)\n", dir_path.c_str(),
               alloc.placement() == mbufo::hip::Placement::kMalloc
                   ? "device heap"
                   : "managed");

  auto dev_alloc = [&](void** out, std::size_t bytes) -> bool {
    if (alloc.Allocate(out, std::max<std::size_t>(bytes, 64)) != hipSuccess)
      return Fail(error, "hy4 exl3: device out of memory");
    m->allocations_.push_back(*out);
    m->resident_bytes_ += bytes;
    return true;
  };

  auto upload_bytes = [&](const void* src, std::size_t bytes, int type,
                          std::vector<std::uint64_t> dims,
                          Tensor* out) -> bool {
    void* dev = nullptr;
    if (!dev_alloc(&dev, bytes))
      return false;
    if (hipMemcpyAsync(dev, src, bytes, hipMemcpyHostToDevice, m->stream_) !=
        hipSuccess)
      return Fail(error, "hy4 exl3: hipMemcpyAsync failed");
    out->data = dev;
    out->type = type;
    out->dims = std::move(dims);
    return true;
  };

  auto upload_f32_vec = [&](const std::vector<float>& v,
                            std::vector<std::uint64_t> dims,
                            Tensor* out) -> bool {
    return upload_bytes(v.data(), v.size() * sizeof(float), HY4_TYPE_F32,
                        std::move(dims), out);
  };

  auto load_f32 = [&](const std::string& name, Tensor* out,
                      bool required = true) -> bool {
    const auto* t = pack.Find(name);
    if (!t) {
      if (required)
        return Fail(error, "hy4 exl3: missing tensor " + name);
      return true;
    }
    const std::size_t n = t->Elements();
    std::vector<std::uint64_t> dims(t->shape.rbegin(), t->shape.rend());
    if (t->dtype == exl3::DType::kF32) {
      return upload_bytes(t->data, n * sizeof(float), HY4_TYPE_F32,
                          std::move(dims), out);
    }
    std::vector<float> buf(n);
    for (std::size_t i = 0; i < n; ++i)
      buf[i] = ToFloat(*t, i);
    return upload_f32_vec(buf, std::move(dims), out);
  };

  auto load_plain_as_f16 = [&](const std::string& name, Tensor* out) -> bool {
    const auto* t = pack.Find(name);
    if (!t)
      return Fail(error, "hy4 exl3: missing tensor " + name);
    std::vector<std::uint64_t> dims(t->shape.rbegin(), t->shape.rend());
    if (t->dtype == exl3::DType::kF16) {
      return upload_bytes(t->data, t->size_bytes, HY4_TYPE_F16, std::move(dims),
                          out);
    }
    if (t->dtype == exl3::DType::kBF16) {
      return upload_bytes(t->data, t->size_bytes, HY4_TYPE_BF16,
                          std::move(dims), out);
    }
    return load_f32(name, out);
  };

  // Reusable double-buffered GPU + pinned host staging and expansion buffers.
  struct Staging {
    void* dev[2] = {nullptr, nullptr};
    void* host[2] = {nullptr, nullptr};
    hipEvent_t evt[2] = {nullptr, nullptr};
    std::size_t cap = 0;
    std::uint64_t* offsets = nullptr;
    std::size_t offsets_cap = 0;
    void* tmp_tiles = nullptr;
    std::size_t tmp_tiles_cap = 0;
    void* tmp_suh = nullptr;
    std::size_t tmp_suh_cap = 0;
    void* tmp_svh = nullptr;
    std::size_t tmp_svh_cap = 0;
    void* tmp_q8 = nullptr;
    std::size_t tmp_q8_cap = 0;
    ~Staging() {
      for (int i = 0; i < 2; ++i) {
        if (evt[i])
          (void)hipEventDestroy(evt[i]);
        if (dev[i])
          (void)hipFree(dev[i]);
        if (host[i])
          (void)hipHostFree(host[i]);
      }
      if (offsets)
        (void)hipFree(offsets);
      if (tmp_tiles)
        (void)hipFree(tmp_tiles);
      if (tmp_suh)
        (void)hipFree(tmp_suh);
      if (tmp_svh)
        (void)hipFree(tmp_svh);
      if (tmp_q8)
        (void)hipFree(tmp_q8);
    }
  } stg;
  if (hipEventCreateWithFlags(&stg.evt[0], hipEventDisableTiming) !=
          hipSuccess ||
      hipEventCreateWithFlags(&stg.evt[1], hipEventDisableTiming) !=
          hipSuccess) {
    Fail(error, "hy4 exl3: hipEventCreate failed");
    return nullptr;
  }

  auto ensure_dev_buf = [&](void*& buf, std::size_t& cap,
                            std::size_t bytes) -> bool {
    if (bytes <= cap)
      return true;
    if (hipStreamSynchronize(m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: sync before resize failed");
    if (buf)
      (void)hipFree(buf);
    buf = nullptr;
    cap = 0;
    if (hipMalloc(&buf, bytes) != hipSuccess)
      return Fail(error, "hy4 exl3: temp device alloc failed");
    cap = bytes;
    return true;
  };
  auto ensure_stage = [&](std::size_t bytes) -> bool {
    if (bytes <= stg.cap)
      return true;
    if (hipStreamSynchronize(m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: sync before stage resize failed");
    for (int i = 0; i < 2; ++i) {
      if (stg.dev[i])
        (void)hipFree(stg.dev[i]);
      if (stg.host[i])
        (void)hipHostFree(stg.host[i]);
      stg.dev[i] = nullptr;
      stg.host[i] = nullptr;
    }
    stg.cap = 0;
    for (int i = 0; i < 2; ++i) {
      if (hipMalloc(&stg.dev[i], bytes) != hipSuccess ||
          hipHostMalloc(&stg.host[i], bytes, hipHostMallocDefault) !=
              hipSuccess)
        return Fail(error, "hy4 exl3: staging allocation failed");
    }
    stg.cap = bytes;
    return true;
  };
  auto ensure_offsets = [&](std::size_t count) -> bool {
    if (count <= stg.offsets_cap)
      return true;
    if (hipStreamSynchronize(m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: sync before offset resize failed");
    if (stg.offsets)
      (void)hipFree(stg.offsets);
    stg.offsets = nullptr;
    stg.offsets_cap = 0;
    if (hipMalloc(&stg.offsets, count * sizeof(std::uint64_t)) != hipSuccess)
      return Fail(error, "hy4 exl3: offset staging allocation failed");
    stg.offsets_cap = count;
    return true;
  };

  // Loads a single EXL3 linear `<prefix>.{trellis,suh,svh,mul1}`.
  // If K in [2..8], `out_dim == stored_out`, and dimensions are multiples of
  // 128, keeps it as native kTypeExl3 in front order. Otherwise (e.g. padded
  // kv_a 640->576), expands on GPU to Q8_0 and slices to `out_dim`.
  auto load_exl3_linear = [&](const std::string& prefix, std::uint32_t exp_in,
                              std::uint32_t exp_out, Tensor* out) -> bool {
    const auto* tr = pack.Find(prefix + ".trellis");
    const auto* suh = pack.Find(prefix + ".suh");
    const auto* svh = pack.Find(prefix + ".svh");
    if (!tr || !suh || !svh) {
      if (pack.Find(prefix + ".weight"))
        return load_plain_as_f16(prefix + ".weight", out);
      return Fail(error, "hy4 exl3: missing EXL3 linear " + prefix);
    }
    if (tr->shape.size() != 3 || tr->dtype != exl3::DType::kI16 ||
        suh->dtype != exl3::DType::kF16 || svh->dtype != exl3::DType::kF16)
      return Fail(error, "hy4 exl3: malformed EXL3 linear " + prefix);
    const auto in = static_cast<std::uint32_t>(tr->shape[0] * 16);
    const auto stored_out = static_cast<std::uint32_t>(tr->shape[1] * 16);
    const int k = static_cast<int>(tr->shape[2] / 16);
    if (in != exp_in || stored_out < exp_out || k < exl3::kMinTileK ||
        k > exl3::kMaxDequantK) {
      return Fail(error, "hy4 exl3: unexpected shape/K for " + prefix +
                             " (in=" + std::to_string(in) +
                             ", out=" + std::to_string(stored_out) +
                             ", k=" + std::to_string(k) + ")");
    }
    // Both the native kernels and the Q8_0 expansion work on 128x128 blocks.
    if (in % 128 != 0 || stored_out % 128 != 0) {
      return Fail(error, "hy4 exl3: " + prefix + " is " + std::to_string(in) +
                             "x" + std::to_string(stored_out) +
                             ", not a multiple of 128");
    }
    const bool expand_q8 = (k > exl3::kMaxTileK) || (stored_out != exp_out);
    const int front =
        expand_q8 ? 0 : exl3::rocm::Exl3DecodeSplits(in, stored_out, false);
    const std::size_t tile_bytes = tr->size_bytes;
    const std::size_t suh_bytes = std::size_t{in} * 2;
    const std::size_t svh_bytes = std::size_t{stored_out} * 2;

    if (!ensure_stage(tile_bytes) || !ensure_offsets(1))
      return false;
    if (hipEventSynchronize(stg.evt[0]) != hipSuccess)
      return Fail(error, "hy4 exl3: event sync failed for " + prefix);
    std::memcpy(stg.host[0], tr->data, tile_bytes);
    static constexpr std::uint64_t kZero = 0;
    if (hipMemcpyAsync(stg.dev[0], stg.host[0], tile_bytes,
                       hipMemcpyHostToDevice, m->stream_) != hipSuccess ||
        hipMemcpyAsync(stg.offsets, &kZero, sizeof(kZero),
                       hipMemcpyHostToDevice, m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: upload failed for " + prefix);

    if (expand_q8) {
      if (!ensure_dev_buf(stg.tmp_tiles, stg.tmp_tiles_cap, tile_bytes) ||
          !ensure_dev_buf(stg.tmp_suh, stg.tmp_suh_cap, suh_bytes) ||
          !ensure_dev_buf(stg.tmp_svh, stg.tmp_svh_cap, svh_bytes))
        return false;
      if (hipMemcpyAsync(stg.tmp_suh, suh->data, suh_bytes,
                         hipMemcpyHostToDevice, m->stream_) != hipSuccess ||
          hipMemcpyAsync(stg.tmp_svh, svh->data, svh_bytes,
                         hipMemcpyHostToDevice, m->stream_) != hipSuccess)
        return Fail(error, "hy4 exl3: scale upload failed for " + prefix);
      const std::size_t dst_stride = tile_bytes / 4;
      exl3::rocm::Exl3Repack(
          static_cast<const std::uint8_t*>(stg.dev[0]), stg.offsets,
          static_cast<std::uint32_t*>(stg.tmp_tiles), in, stored_out, in,
          stored_out, k, 1, dst_stride, nullptr, nullptr, 0, m->stream_);
      exl3::rocm::Exl3Weights ew{
          static_cast<const std::uint32_t*>(stg.tmp_tiles),
          static_cast<const __half*>(stg.tmp_suh),
          static_cast<const __half*>(stg.tmp_svh),
          in,
          stored_out,
          1,
          k,
          0};
      const std::size_t full_q8 = exl3::rocm::Exl3Q8Bytes(ew);
      const std::size_t want_q8 = std::size_t{exp_out} * (in / 32) * 34;
      void* dev_q8 = nullptr;
      if (!dev_alloc(&dev_q8, want_q8))
        return false;
      if (stored_out == exp_out) {
        if (!exl3::rocm::Exl3DequantizeQ8(ew, 0, dev_q8, m->stream_))
          return Fail(error, "hy4 exl3: Q8 expansion failed for " + prefix);
      } else {
        if (!ensure_dev_buf(stg.tmp_q8, stg.tmp_q8_cap, full_q8))
          return false;
        if (!exl3::rocm::Exl3DequantizeQ8(ew, 0, stg.tmp_q8, m->stream_) ||
            hipMemcpyAsync(dev_q8, stg.tmp_q8, want_q8, hipMemcpyDeviceToDevice,
                           m->stream_) != hipSuccess)
          return Fail(error,
                      "hy4 exl3: Q8 expansion/slice failed for " + prefix);
      }
      if (hipEventRecord(stg.evt[0], m->stream_) != hipSuccess)
        return Fail(error, "hy4 exl3: event record failed for " + prefix);
      out->data = dev_q8;
      out->type = HY4_TYPE_Q8_0;
      out->dims = {in, exp_out};
      return true;
    }

    // Native kTypeExl3 in front order.
    void* dev_tiles = nullptr;
    void* dev_suh = nullptr;
    void* dev_svh = nullptr;
    if (!dev_alloc(&dev_tiles, tile_bytes) || !dev_alloc(&dev_suh, suh_bytes) ||
        !dev_alloc(&dev_svh, svh_bytes))
      return false;
    if (hipMemcpyAsync(dev_suh, suh->data, suh_bytes, hipMemcpyHostToDevice,
                       m->stream_) != hipSuccess ||
        hipMemcpyAsync(dev_svh, svh->data, svh_bytes, hipMemcpyHostToDevice,
                       m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: scale upload failed for " + prefix);
    exl3::rocm::Exl3Repack(static_cast<const std::uint8_t*>(stg.dev[0]),
                           stg.offsets, static_cast<std::uint32_t*>(dev_tiles),
                           in, stored_out, in, stored_out, k, 1, tile_bytes / 4,
                           nullptr, nullptr, front, m->stream_);
    if (hipEventRecord(stg.evt[0], m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: event record failed for " + prefix);
    out->data = dev_tiles;
    out->type = kTypeExl3;
    out->dims = {in, exp_out};
    out->exl3 = {static_cast<const std::uint32_t*>(dev_tiles),
                 static_cast<const __half*>(dev_suh),
                 static_cast<const __half*>(dev_svh),
                 in,
                 stored_out,
                 1,
                 k,
                 front};
    return true;
  };

  const unsigned copy_threads =
      std::max(1U, std::min(8U, std::thread::hardware_concurrency()));

  // Loads a 512-expert routed EXL3 stack with double-buffered pinned staging
  // and parallel host copies overlapping GPU DMA + repack.
  auto load_exl3_experts = [&](std::uint32_t il, const char* proj,
                               std::uint32_t exp_in, std::uint32_t exp_out,
                               Tensor* out) -> bool {
    const std::uint32_t ne = c.n_expert;
    const std::string p0 =
        "model.layers." + std::to_string(il) + ".mlp.experts.0." + proj;
    const auto* tr0 = pack.Find(p0 + ".trellis");
    if (!tr0 || tr0->shape.size() != 3 || tr0->dtype != exl3::DType::kI16)
      return Fail(error, "hy4 exl3: missing expert tensor " + p0);
    const auto in = static_cast<std::uint32_t>(tr0->shape[0] * 16);
    const auto out_d = static_cast<std::uint32_t>(tr0->shape[1] * 16);
    const int k = static_cast<int>(tr0->shape[2] / 16);
    if (in != exp_in || out_d != exp_out || k < exl3::kMinTileK ||
        k > exl3::kMaxTileK)
      return Fail(error, "hy4 exl3: unsupported expert shape/K at layer " +
                             std::to_string(il) + " " + proj);
    const std::size_t one_tile_bytes = tr0->size_bytes;
    const std::size_t total_tile_bytes = one_tile_bytes * ne;
    const std::size_t suh_bytes = std::size_t{ne} * in * 2;
    const std::size_t svh_bytes = std::size_t{ne} * out_d * 2;
    const int front = exl3::rocm::Exl3DecodeSplits(in, out_d, true);

    void* dev_tiles = nullptr;
    void* dev_suh = nullptr;
    void* dev_svh = nullptr;
    if (!dev_alloc(&dev_tiles, total_tile_bytes) ||
        !dev_alloc(&dev_suh, suh_bytes) || !dev_alloc(&dev_svh, svh_bytes))
      return false;

    // Resolve all 512 expert pointers up front.
    std::vector<const void*> tr_ptrs(ne);
    std::vector<std::uint16_t> h_suh(std::size_t{ne} * in);
    std::vector<std::uint16_t> h_svh(std::size_t{ne} * out_d);
    for (std::uint32_t e = 0; e < ne; ++e) {
      const std::string pe = "model.layers." + std::to_string(il) +
                             ".mlp.experts." + std::to_string(e) + "." + proj;
      const auto* tr = pack.Find(pe + ".trellis");
      const auto* suh = pack.Find(pe + ".suh");
      const auto* svh = pack.Find(pe + ".svh");
      if (!tr || !suh || !svh || tr->size_bytes != one_tile_bytes)
        return Fail(error, "hy4 exl3: inconsistent expert " + pe);
      tr_ptrs[e] = tr->data;
      std::memcpy(h_suh.data() + std::size_t{e} * in, suh->data,
                  std::size_t{in} * 2);
      std::memcpy(h_svh.data() + std::size_t{e} * out_d, svh->data,
                  std::size_t{out_d} * 2);
    }

    // Stage experts in double-buffered batches of 128 (~150 MB per slot).
    constexpr std::uint32_t kBatch = 128;
    if (!ensure_stage(one_tile_bytes * kBatch) || !ensure_offsets(kBatch))
      return false;
    std::vector<std::uint64_t> h_offs(kBatch);
    for (std::uint32_t i = 0; i < kBatch; ++i)
      h_offs[i] = std::size_t{i} * one_tile_bytes;
    if (hipMemcpyAsync(stg.offsets, h_offs.data(),
                       kBatch * sizeof(std::uint64_t), hipMemcpyHostToDevice,
                       m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: expert offset upload failed");

    const std::size_t dst_stride = one_tile_bytes / 4;
    int slot = 0;
    for (std::uint32_t e0 = 0; e0 < ne; e0 += kBatch, slot ^= 1) {
      const std::uint32_t cnt = std::min(kBatch, ne - e0);
      if (hipEventSynchronize(stg.evt[slot]) != hipSuccess)
        return Fail(error, "hy4 exl3: expert stage event sync failed");
      auto* h_dst = static_cast<std::uint8_t*>(stg.host[slot]);
      std::vector<std::thread> workers;
      workers.reserve(copy_threads);
      for (unsigned tid = 0; tid < copy_threads; ++tid) {
        workers.emplace_back([&, tid] {
          const std::uint32_t b = cnt * tid / copy_threads;
          const std::uint32_t e = cnt * (tid + 1) / copy_threads;
          for (std::uint32_t j = b; j < e; ++j) {
            std::memcpy(h_dst + std::size_t{j} * one_tile_bytes,
                        tr_ptrs[e0 + j], one_tile_bytes);
          }
        });
      }
      for (auto& th : workers)
        th.join();
      if (hipMemcpyAsync(stg.dev[slot], h_dst, one_tile_bytes * cnt,
                         hipMemcpyHostToDevice, m->stream_) != hipSuccess)
        return Fail(error, "hy4 exl3: expert stage upload failed");
      exl3::rocm::Exl3Repack(
          static_cast<const std::uint8_t*>(stg.dev[slot]), stg.offsets,
          static_cast<std::uint32_t*>(dev_tiles) + std::size_t{e0} * dst_stride,
          in, out_d, in, out_d, k, cnt, dst_stride, nullptr, nullptr, front,
          m->stream_);
      if (hipEventRecord(stg.evt[slot], m->stream_) != hipSuccess)
        return Fail(error, "hy4 exl3: expert event record failed");
    }
    if (hipMemcpyAsync(dev_suh, h_suh.data(), suh_bytes, hipMemcpyHostToDevice,
                       m->stream_) != hipSuccess ||
        hipMemcpyAsync(dev_svh, h_svh.data(), svh_bytes, hipMemcpyHostToDevice,
                       m->stream_) != hipSuccess ||
        hipStreamSynchronize(m->stream_) != hipSuccess)
      return Fail(error, "hy4 exl3: expert scale upload failed");

    out->data = dev_tiles;
    out->type = kTypeExl3;
    out->dims = {in, out_d, ne};
    out->exl3 = {static_cast<const std::uint32_t*>(dev_tiles),
                 static_cast<const __half*>(dev_suh),
                 static_cast<const __half*>(dev_svh),
                 in,
                 out_d,
                 ne,
                 k,
                 front};
    return true;
  };

  Weights& w = m->weights_;

  // 1. Token embeddings: decode EXL3 trellis+signs (or plain F16/BF16) -> Q8_0.
  {
    const auto* emb_tr = pack.Find("model.embed_tokens.trellis");
    const auto* emb_signs = pack.Find("model.embed_tokens.signs");
    const std::size_t row_q8_bytes = (c.n_embd / 32) * 34;
    std::vector<std::uint8_t> q8_emb(std::size_t{c.n_vocab} * row_q8_bytes);
    if (emb_tr && emb_signs) {
      if (emb_tr->dtype != exl3::DType::kI16 ||
          emb_signs->dtype != exl3::DType::kF16 || emb_tr->shape.size() != 2 ||
          emb_signs->shape.size() != 2 || emb_signs->shape[1] != 256) {
        Fail(error, "hy4 exl3: malformed model.embed_tokens");
        return nullptr;
      }
      const std::uint32_t groups =
          static_cast<std::uint32_t>(emb_signs->shape[0]);
      const std::uint32_t row_words =
          static_cast<std::uint32_t>(emb_tr->shape[1]);
      if (emb_tr->shape[0] < c.n_vocab || groups == 0 ||
          std::uint64_t{groups} * 256 != c.n_embd || row_words % groups != 0 ||
          (row_words / groups - 1) % 16 != 0 || row_words / groups < 17 ||
          (row_words / groups - 1) / 16 > exl3::kMaxDequantK) {
        Fail(error, "hy4 exl3: model.embed_tokens does not match the config");
        return nullptr;
      }
      const std::uint32_t grp_words = row_words / groups;
      const int k_emb = static_cast<int>((grp_words - 1) / 16);
      const auto* tr_ptr = static_cast<const std::uint16_t*>(emb_tr->data);
      const auto* signs_ptr =
          static_cast<const std::uint16_t*>(emb_signs->data);
      // Warm Mul1Table before spawning worker threads.
      (void)exl3::Mul1Table();
      const unsigned n_threads =
          std::max(1U, std::min(16U, std::thread::hardware_concurrency()));
      std::vector<std::thread> threads;
      threads.reserve(n_threads);
      for (unsigned tid = 0; tid < n_threads; ++tid) {
        threads.emplace_back([&, tid] {
          std::vector<float> row(std::size_t{groups} * 256);
          const std::uint32_t begin = static_cast<std::uint32_t>(
              std::size_t{c.n_vocab} * tid / n_threads);
          const std::uint32_t end = static_cast<std::uint32_t>(
              std::size_t{c.n_vocab} * (tid + 1) / n_threads);
          for (std::uint32_t v = begin; v < end; ++v) {
            const std::uint16_t* vr = tr_ptr + std::size_t{v} * row_words;
            for (std::uint32_t g = 0; g < groups; ++g) {
              exl3::DecodeEmbedGroup256(vr + std::size_t{g} * grp_words, k_emb,
                                        signs_ptr + std::size_t{g} * 256,
                                        row.data() + std::size_t{g} * 256);
            }
            QuantizeRowQ8_0(row.data(), c.n_embd,
                            q8_emb.data() + std::size_t{v} * row_q8_bytes);
          }
        });
      }
      for (auto& th : threads)
        th.join();
    } else if (const auto* emb_w = pack.Find("model.embed_tokens.weight")) {
      if (emb_w->Elements() < std::size_t{c.n_vocab} * c.n_embd) {
        Fail(error, "hy4 exl3: model.embed_tokens.weight is too small");
        return nullptr;
      }
      std::vector<float> row(c.n_embd);
      for (std::uint32_t v = 0; v < c.n_vocab; ++v) {
        for (std::uint32_t d = 0; d < c.n_embd; ++d)
          row[d] = ToFloat(*emb_w, std::size_t{v} * c.n_embd + d);
        QuantizeRowQ8_0(row.data(), c.n_embd,
                        q8_emb.data() + std::size_t{v} * row_q8_bytes);
      }
    } else {
      Fail(error, "hy4 exl3: missing model.embed_tokens");
      return nullptr;
    }
    if (!upload_bytes(q8_emb.data(), q8_emb.size(), HY4_TYPE_Q8_0,
                      {c.n_embd, c.n_vocab}, &w.tok_embd))
      return nullptr;
  }

  // 2. Output head, output norm, HC head.
  if (!load_exl3_linear("lm_head", c.n_embd, c.n_vocab, &w.output) ||
      !load_f32("model.norm.weight", &w.output_norm) ||
      !load_f32("model.hc_head.hc_head_fn", &w.hc_head_fn) ||
      !load_f32("model.hc_head.hc_head_base", &w.hc_head_base) ||
      !load_f32("model.hc_head.hc_head_scale", &w.hc_head_scale))
    return nullptr;

  // 3. Transformer layers.
  w.layers.resize(c.n_layer);
  for (std::uint32_t i = 0; i < c.n_layer; ++i) {
    Layer& l = w.layers[i];
    const std::string lp = "model.layers." + std::to_string(i) + ".";
    const std::uint32_t heads = c.n_head[i];
    const std::uint32_t dk = c.kv_lora + c.n_rot;
    const std::uint32_t nope = c.head_k - c.n_rot;

    const char* ffn_post_name = i < c.n_dense_lead
                                    ? "mlp.post_fc2_norm.weight"
                                    : "mlp.combine_output_norm.weight";

    bool ok =
        load_f32(lp + "input_layernorm.weight", &l.attn_norm) &&
        load_f32(lp + "self_attn.learnable_sink_param", &l.attn_sinks) &&
        load_exl3_linear(lp + "self_attn.q_a_proj", c.n_embd, c.q_lora,
                         &l.wq_a) &&
        load_f32(lp + "self_attn.q_a_layernorm.weight", &l.q_a_norm) &&
        load_exl3_linear(lp + "self_attn.q_b_proj", c.q_lora, heads * c.head_k,
                         &l.wq_b) &&
        load_exl3_linear(lp + "self_attn.kv_a_proj_with_mqa", c.n_embd, dk,
                         &l.wkv_a) &&
        load_f32(lp + "self_attn.kv_a_layernorm.weight", &l.kv_a_norm) &&
        load_exl3_linear(lp + "self_attn.o_proj", heads * c.head_v, c.n_embd,
                         &l.wo) &&
        load_exl3_linear(lp + "self_attn.linear_gate", c.n_embd,
                         heads * c.head_v, &l.attn_gate) &&
        load_f32(lp + "self_attn.post_proj_norm.weight", &l.attn_post_norm) &&
        load_f32(lp + "hc_attn_layer.hc_pre.hc_fn", &l.hc_attn_fn) &&
        load_f32(lp + "hc_attn_layer.hc_pre.hc_base", &l.hc_attn_base) &&
        load_f32(lp + "hc_attn_layer.hc_pre.hc_scale", &l.hc_attn_scale) &&
        load_f32(lp + "hc_mlp_layer.hc_pre.hc_fn", &l.hc_ffn_fn) &&
        load_f32(lp + "hc_mlp_layer.hc_pre.hc_base", &l.hc_ffn_base) &&
        load_f32(lp + "hc_mlp_layer.hc_pre.hc_scale", &l.hc_ffn_scale) &&
        load_f32(lp + "post_attention_layernorm.weight", &l.ffn_norm) &&
        load_f32(lp + ffn_post_name, &l.ffn_post_norm);
    if (!ok)
      return nullptr;

    // Split kv_b_proj [heads * (nope + head_v), kv_lora] into wk_b and wv_b
    // (Q8_0).
    {
      const auto* kvb = pack.Find(lp + "self_attn.kv_b_proj.weight");
      if (!kvb || kvb->shape.size() != 2 ||
          kvb->shape[0] != std::size_t{heads} * (nope + c.head_v) ||
          kvb->shape[1] != c.kv_lora) {
        Fail(error, "hy4 exl3: missing or malformed " + lp +
                        "self_attn.kv_b_proj.weight");
        return nullptr;
      }
      const std::size_t kb_row_bytes = (nope / 32) * 34;
      const std::size_t vb_row_bytes = (c.kv_lora / 32) * 34;
      std::vector<std::uint8_t> kb_q8(std::size_t{heads} * c.kv_lora *
                                      kb_row_bytes);
      std::vector<std::uint8_t> vb_q8(std::size_t{heads} * c.head_v *
                                      vb_row_bytes);
      std::vector<std::thread> kv_workers;
      kv_workers.reserve(copy_threads);
      for (unsigned tid = 0; tid < copy_threads; ++tid) {
        kv_workers.emplace_back([&, tid] {
          std::vector<float> tmp_kb(nope);
          std::vector<float> tmp_vb(c.kv_lora);
          const std::uint32_t h0 = heads * tid / copy_threads;
          const std::uint32_t h1 = heads * (tid + 1) / copy_threads;
          for (std::uint32_t h = h0; h < h1; ++h) {
            const std::size_t h_off = std::size_t{h} * (nope + c.head_v);
            for (std::uint32_t r = 0; r < c.kv_lora; ++r) {
              for (std::uint32_t k0 = 0; k0 < nope; ++k0) {
                tmp_kb[k0] = ToFloat(*kvb, (h_off + k0) * c.kv_lora + r);
              }
              QuantizeRowQ8_0(tmp_kb.data(), nope,
                              kb_q8.data() + (std::size_t{h} * c.kv_lora + r) *
                                                 kb_row_bytes);
            }
            for (std::uint32_t r = 0; r < c.head_v; ++r) {
              for (std::uint32_t k0 = 0; k0 < c.kv_lora; ++k0) {
                tmp_vb[k0] = ToFloat(*kvb, (h_off + nope + r) * c.kv_lora + k0);
              }
              QuantizeRowQ8_0(tmp_vb.data(), c.kv_lora,
                              vb_q8.data() + (std::size_t{h} * c.head_v + r) *
                                                 vb_row_bytes);
            }
          }
        });
      }
      for (auto& th : kv_workers)
        th.join();
      if (!upload_bytes(kb_q8.data(), kb_q8.size(), HY4_TYPE_Q8_0,
                        {nope, c.kv_lora, heads}, &l.wk_b) ||
          !upload_bytes(vb_q8.data(), vb_q8.size(), HY4_TYPE_Q8_0,
                        {c.kv_lora, c.head_v, heads}, &l.wv_b))
        return nullptr;
    }

    if (i < c.n_dense_lead) {
      ok = load_exl3_linear(lp + "mlp.gate_proj", c.n_embd, c.n_ff_dense,
                            &l.ffn_gate) &&
           load_exl3_linear(lp + "mlp.up_proj", c.n_embd, c.n_ff_dense,
                            &l.ffn_up) &&
           load_exl3_linear(lp + "mlp.down_proj", c.n_ff_dense, c.n_embd,
                            &l.ffn_down);
    } else {
      ok =
          load_plain_as_f16(lp + "mlp.gate.weight", &l.gate_inp) &&
          load_f32(lp + "mlp.gate.e_score_correction_bias", &l.exp_bias,
                   false) &&
          load_exl3_linear(lp + "mlp.routed_expert_down_proj", c.n_embd,
                           c.n_latent, &l.routed_down) &&
          load_exl3_linear(lp + "mlp.routed_expert_up_proj", c.n_latent,
                           c.n_embd, &l.routed_up) &&
          load_exl3_experts(i, "gate_proj", c.n_latent, c.n_ff_exp,
                            &l.gate_exps) &&
          load_exl3_experts(i, "up_proj", c.n_latent, c.n_ff_exp, &l.up_exps) &&
          load_exl3_experts(i, "down_proj", c.n_ff_exp, c.n_latent,
                            &l.down_exps) &&
          load_exl3_linear(lp + "mlp.shared_experts.gate_proj", c.n_embd,
                           c.n_ff_exp, &l.gate_shexp) &&
          load_exl3_linear(lp + "mlp.shared_experts.up_proj", c.n_embd,
                           c.n_ff_exp, &l.up_shexp) &&
          load_exl3_linear(lp + "mlp.shared_experts.down_proj", c.n_ff_exp,
                           c.n_embd, &l.down_shexp);
    }
    if (!ok)
      return nullptr;

    if (c.has_indexer[i]) {
      const std::string ip = lp + "self_attn.compressed_indexer.";
      ok = load_f32(ip + "token_key_projection.weight", &l.idx_k) &&
           load_f32(ip + "token_key_norm.weight", &l.idx_k_norm) &&
           load_f32(ip + "key_value_projection.weight", &l.idx_value) &&
           load_f32(ip + "key_gate_projection.weight", &l.idx_gate) &&
           load_f32(ip + "intra_group_ape", &l.idx_ape) &&
           load_f32(ip + "key_norm.weight", &l.idx_comp_norm) &&
           load_exl3_linear(ip + "query_projection", c.q_lora,
                            c.idx_heads * c.idx_dim, &l.idx_q_b) &&
           load_f32(ip + "head_weight_projection.weight", &l.idx_proj);
      if (!ok)
        return nullptr;
    }

    if (c.EngramIndex(i) >= 0) {
      const std::string ep = lp + "engram_layer.";
      const auto* kp_w = pack.Find(ep + "key_proj.weight");
      const auto* vp_w = pack.Find(ep + "value_proj.weight");
      const auto* kp_b = pack.Find(ep + "key_proj.bias");
      const auto* vp_b = pack.Find(ep + "value_proj.bias");
      const auto* nk = pack.Find(ep + "norm_key.weight");
      const auto* nq = pack.Find(ep + "norm_query.weight");
      if (!kp_w || !vp_w || !kp_b || !vp_b || !nk || !nq) {
        Fail(error,
             "hy4 exl3: missing Engram tensors at layer " + std::to_string(i));
        return nullptr;
      }
      // Fuse key_proj + value_proj into engram_kv [(hc+1)*n_embd, width] as
      // Q8_0.
      const std::uint32_t width = c.EngramCols() * c.engram_dim;
      const std::uint32_t out_rows = (c.hc + 1) * c.n_embd;
      const std::size_t row_q8 = (width / 32) * 34;
      std::vector<std::uint8_t> kv_q8(std::size_t{out_rows} * row_q8);
      std::vector<float> tmp_row(width);
      for (std::uint32_t r = 0; r < c.hc * c.n_embd; ++r) {
        for (std::uint32_t j = 0; j < width; ++j)
          tmp_row[j] = ToFloat(*kp_w, std::size_t{r} * width + j);
        QuantizeRowQ8_0(tmp_row.data(), width, kv_q8.data() + r * row_q8);
      }
      for (std::uint32_t r = 0; r < c.n_embd; ++r) {
        for (std::uint32_t j = 0; j < width; ++j)
          tmp_row[j] = ToFloat(*vp_w, std::size_t{r} * width + j);
        QuantizeRowQ8_0(tmp_row.data(), width,
                        kv_q8.data() + (c.hc * c.n_embd + r) * row_q8);
      }
      if (!upload_bytes(kv_q8.data(), kv_q8.size(), HY4_TYPE_Q8_0,
                        {width, out_rows}, &l.engram_kv))
        return nullptr;

      // Fuse key_proj.bias + value_proj.bias into engram_kv_b [hc+1, n_embd]
      // F32.
      std::vector<float> kv_b(out_rows);
      for (std::uint32_t r = 0; r < c.hc * c.n_embd; ++r)
        kv_b[r] = ToFloat(*kp_b, r);
      for (std::uint32_t r = 0; r < c.n_embd; ++r)
        kv_b[c.hc * c.n_embd + r] = ToFloat(*vp_b, r);
      if (!upload_f32_vec(kv_b, {c.n_embd, c.hc + 1}, &l.engram_kv_b))
        return nullptr;

      // Fold norm_key * norm_query into engram_gate [hc, n_embd] F32.
      const std::size_t gate_n = std::size_t{c.hc} * c.n_embd;
      std::vector<float> gate(gate_n);
      for (std::size_t j = 0; j < gate_n; ++j)
        gate[j] = ToFloat(*nk, j) * ToFloat(*nq, j);
      if (!upload_f32_vec(gate, {c.n_embd, c.hc}, &l.engram_gate))
        return nullptr;

      if (!load_f32(ep + "head_norm.weight", &l.engram_lookup_norm) ||
          !load_f32(ep + "unified_pre_gamma", &l.engram_pre_gamma) ||
          !load_f32(ep + "branch_scales", &l.engram_hc_scale))
        return nullptr;
    }
  }

  if (hipStreamSynchronize(m->stream_) != hipSuccess) {
    Fail(error, "hy4 exl3: final upload sync failed");
    return nullptr;
  }
  if (!m->AllocScratch(error))
    return nullptr;
  std::fprintf(stderr, "hy4 exl3: %.2f GiB resident\n",
               m->resident_bytes_ / 1073741824.0);
  return m;
}

}  // namespace mbufo::models::hy4_flash
