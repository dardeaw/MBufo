#ifndef MBUFO_CORE_HIP_PINNED_COPY_HPP_
#define MBUFO_CORE_HIP_PINNED_COPY_HPP_

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>

namespace mbufo::hip {

/// Blocking copies between device memory and pageable host buffers, staged
/// through one pinned slab. A direct hipMemcpy registers the pageable pages
/// with the GPU, and they stay registered after the copy; when the kernel
/// reclaims or moves such a page it suspends every GPU queue of the process.
/// Reuse one copier for repeated copies.
class PinnedCopier {
public:
  explicit PinnedCopier(hipStream_t stream = nullptr,
                        std::size_t slab_bytes = std::size_t{16} << 20)
      : stream_(stream), slab_bytes_(slab_bytes) {}
  ~PinnedCopier() {
    if (slab_ != nullptr)
      (void)hipHostFree(slab_);
  }
  PinnedCopier(const PinnedCopier&) = delete;
  PinnedCopier& operator=(const PinnedCopier&) = delete;

  [[nodiscard]] hipError_t ToHost(void* host, const void* device,
                                  std::size_t bytes) {
    if (bytes == 0)
      return hipSuccess;
    if (const hipError_t e = Reserve(); e != hipSuccess)
      return e;
    auto* dst = static_cast<unsigned char*>(host);
    const auto* src = static_cast<const unsigned char*>(device);
    for (std::size_t off = 0; off < bytes;) {
      const std::size_t n = std::min(slab_bytes_, bytes - off);
      if (const hipError_t e =
              Transfer(slab_, src + off, n, hipMemcpyDeviceToHost);
          e != hipSuccess)
        return e;
      std::memcpy(dst + off, slab_, n);
      off += n;
    }
    return hipSuccess;
  }

  [[nodiscard]] hipError_t ToDevice(void* device, const void* host,
                                    std::size_t bytes) {
    if (bytes == 0)
      return hipSuccess;
    if (const hipError_t e = Reserve(); e != hipSuccess)
      return e;
    auto* dst = static_cast<unsigned char*>(device);
    const auto* src = static_cast<const unsigned char*>(host);
    for (std::size_t off = 0; off < bytes;) {
      const std::size_t n = std::min(slab_bytes_, bytes - off);
      std::memcpy(slab_, src + off, n);
      // Settled before the next turn overwrites the slab.
      if (const hipError_t e =
              Transfer(dst + off, slab_, n, hipMemcpyHostToDevice);
          e != hipSuccess)
        return e;
      off += n;
    }
    return hipSuccess;
  }

private:
  hipError_t Reserve() {
    return slab_ != nullptr ? hipSuccess : hipHostMalloc(&slab_, slab_bytes_);
  }
  hipError_t Transfer(void* dst, const void* src, std::size_t bytes,
                      hipMemcpyKind kind) {
    const hipError_t e = hipMemcpyAsync(dst, src, bytes, kind, stream_);
    return e != hipSuccess ? e : hipStreamSynchronize(stream_);
  }

  hipStream_t stream_{nullptr};
  std::size_t slab_bytes_;
  void* slab_{nullptr};
};

/// Double-buffered asynchronous host-to-device staging ring (2 pinned slabs +
/// 2 completion events). Overlaps CPU memcpy of chunk N+1 with GPU DMA of chunk
/// N without registering mapped/pageable source pages with the GPU.
class PinnedRingCopier {
public:
  explicit PinnedRingCopier(hipStream_t stream = nullptr,
                            std::size_t slab_bytes = std::size_t{64} << 20)
      : stream_(stream), slab_bytes_(slab_bytes) {}
  ~PinnedRingCopier() {
    for (std::size_t i = 0; i < slabs_.size(); ++i) {
      if (slabs_[i] != nullptr)
        (void)hipHostFree(slabs_[i]);
      if (done_[i] != nullptr)
        (void)hipEventDestroy(done_[i]);
    }
  }
  PinnedRingCopier(const PinnedRingCopier&) = delete;
  PinnedRingCopier& operator=(const PinnedRingCopier&) = delete;

  void SetStream(hipStream_t stream) noexcept { stream_ = stream; }

  [[nodiscard]] hipError_t ToDeviceAsync(void* device, const void* host,
                                         std::size_t bytes) {
    if (bytes == 0)
      return hipSuccess;
    for (std::size_t i = 0; i < slabs_.size(); ++i) {
      if (slabs_[i] == nullptr) {
        if (const hipError_t e =
                hipHostMalloc(&slabs_[i], slab_bytes_, hipHostMallocDefault);
            e != hipSuccess)
          return e;
      }
      if (done_[i] == nullptr) {
        if (const hipError_t e =
                hipEventCreateWithFlags(&done_[i], hipEventDisableTiming);
            e != hipSuccess)
          return e;
      }
    }
    auto* target = static_cast<unsigned char*>(device);
    const auto* source = static_cast<const unsigned char*>(host);
    for (std::size_t offset = 0, slot = 0; offset < bytes;
         offset += slab_bytes_, slot ^= 1U) {
      const std::size_t chunk = std::min(slab_bytes_, bytes - offset);
      if (const hipError_t e = hipEventSynchronize(done_[slot]);
          e != hipSuccess)
        return e;
      std::memcpy(slabs_[slot], source + offset, chunk);
      if (const hipError_t e = hipMemcpyAsync(
              target + offset, slabs_[slot], chunk, hipMemcpyHostToDevice,
              stream_);
          e != hipSuccess)
        return e;
      if (const hipError_t e = hipEventRecord(done_[slot], stream_);
          e != hipSuccess)
        return e;
    }
    return hipSuccess;
  }

private:
  hipStream_t stream_{nullptr};
  std::size_t slab_bytes_;
  std::array<void*, 2> slabs_{};
  std::array<hipEvent_t, 2> done_{};
};

/// Uploads one weight tensor from a file mapping without registering the
/// mapping with the GPU.
[[nodiscard]] inline hipError_t UploadHostBytes(void* device, const void* host,
                                                std::size_t bytes) {
  PinnedCopier copier(nullptr, std::min(bytes, std::size_t{64} << 20));
  return copier.ToDevice(device, host, bytes);
}

}  // namespace mbufo::hip

#endif  // MBUFO_CORE_HIP_PINNED_COPY_HPP_
