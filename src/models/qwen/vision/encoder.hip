#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <openssl/evp.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "src/core/gguf_reader.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/vision/encoder.hpp"

namespace mbufo::models::qwen::vision {
namespace {
using Bf16 = hip_bfloat16;
constexpr unsigned kHidden = 1152;
constexpr unsigned kHeads = 16;
constexpr unsigned kHeadDim = 72;
constexpr unsigned kFfn = 4304;
constexpr unsigned kMergeHidden = kHidden * 4;
constexpr unsigned kPatchDim = 3 * 2 * 16 * 16;
constexpr unsigned kThreads = 256;

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}
void CheckBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("vision hipBLAS failure: " +
                             std::to_string(status));
  }
}

struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) { Check(hipMalloc(&data, bytes)); }
  static Allocation Weight(std::size_t bytes) {
    // Keep the copied weights in the device heap when its reserve permits.
    // Movable managed pages can evict text inference queues even when no
    // image request is using this sidecar.
    Allocation allocation;
    Check(mbufo::hip::AllocateDevice(&allocation.data, bytes));
    return allocation;
  }
  ~Allocation() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)) {}
  Allocation& operator=(Allocation&& other) noexcept {
    if (this != &other) {
      if (data != nullptr)
        (void)hipFree(data);
      data = std::exchange(other.data, nullptr);
    }
    return *this;
  }
  template<class T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

// Pageable async copies leave the source ranges registered in ROCr's SVM
// cache. Moving those file/heap pages can then evict unrelated text queues
// long after upload. Copy through one bounded, explicitly owned host buffer.
class PinnedUpload {
public:
  explicit PinnedUpload(hipStream_t stream, std::size_t bytes = kBytes)
      : capacity_(std::min(bytes, kBytes)), stream_(stream) {
    Check(allocations_.Allocate(&data_, capacity_));
  }
  PinnedUpload(const PinnedUpload&) = delete;
  PinnedUpload& operator=(const PinnedUpload&) = delete;

  void Copy(void* destination, const void* source, std::size_t bytes) {
    auto* out = static_cast<std::byte*>(destination);
    const auto* in = static_cast<const std::byte*>(source);
    for (std::size_t offset = 0; offset < bytes;) {
      const auto count = std::min(capacity_, bytes - offset);
      std::memcpy(data_, in + offset, count);
      Check(hipMemcpyAsync(out + offset, data_, count, hipMemcpyHostToDevice,
                           stream_));
      // The next CPU copy must not overwrite a buffer still read by the GPU.
      Check(hipStreamSynchronize(stream_));
      offset += count;
    }
  }

private:
  static constexpr std::size_t kBytes = 16ULL << 20;
  mbufo::hip::HostAllocations allocations_;
  void* data_{nullptr};
  std::size_t capacity_;
  hipStream_t stream_;
};

__device__ __forceinline__ float Round(float x) {
  return static_cast<float>(Bf16(x));
}

__global__ void Patchify(const std::uint8_t* pixels, Bf16* patches,
                         unsigned width, unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPatchDim)
    return;
  const unsigned patch = i / kPatchDim;
  const unsigned element = i % kPatchDim;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const unsigned channel = element / (2 * 16 * 16);
  const unsigned spatial = element % (16 * 16);
  const unsigned pixel =
      ((y * 16 + spatial / 16) * width + x * 16 + spatial % 16) * 3;
  // Match rescale_and_normalize: multiply by 1/255 then subtract/divide.
  patches[i] = Bf16(
      (static_cast<float>(pixels[pixel + channel]) * (1.0F / 255.0F) - 0.5F) /
      0.5F);
}

template<unsigned kHidden>
__global__ void PatchPosition(float* hidden, const float* bias,
                              const float* positions, unsigned grid_height,
                              unsigned grid_width, unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned patch = i / kHidden;
  const unsigned dim = i % kHidden;
  const unsigned merge = patch / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (patch % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + patch % 2;
  const float fy = static_cast<float>(y) * (47.0F / (grid_height - 1));
  const float fx = static_cast<float>(x) * (47.0F / (grid_width - 1));
  const unsigned y0 = min(static_cast<unsigned>(fy), 47U);
  const unsigned x0 = min(static_cast<unsigned>(fx), 47U);
  const unsigned y1 = min(y0 + 1, 47U);
  const unsigned x1 = min(x0 + 1, 47U);
  const float wy = fy - y0;
  const float wx = fx - x0;
  // The reference sums four interpolation products in this order.
  float position =
      positions[(y0 * 48 + x0) * kHidden + dim] * ((1 - wy) * (1 - wx));
  position += positions[(y0 * 48 + x1) * kHidden + dim] * ((1 - wy) * wx);
  position += positions[(y1 * 48 + x0) * kHidden + dim] * (wy * (1 - wx));
  position += positions[(y1 * 48 + x1) * kHidden + dim] * (wy * wx);
  hidden[i] = Round(Round(Round(hidden[i]) + bias[dim]) + Round(position));
}

__global__ void LayerNorm(const float* input, Bf16* output, const float* weight,
                          const float* bias, unsigned width) {
  const unsigned row = blockIdx.x;
  __shared__ float sum[kThreads];
  float value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    value += input[row * width + j];
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float mean = sum[0] / width;
  __syncthreads();
  value = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float centered = input[row * width + j] - mean;
    value += centered * centered;
  }
  sum[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      sum[threadIdx.x] += sum[threadIdx.x + stride];
    __syncthreads();
  }
  const float scale = rsqrtf(sum[0] / width + 1e-6F);
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    output[row * width + j] =
        Bf16((input[row * width + j] - mean) * scale * weight[j] + bias[j]);
  }
}

__global__ void BiasResidual(float* hidden, const float* projection,
                             const float* bias, unsigned size, unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    hidden[i] = Round(hidden[i] + Round(projection[i] + bias[i % width]));
}

__global__ void Activate(const float* input, const float* bias, Bf16* output,
                         unsigned size, unsigned width, bool approximate) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= size)
    return;
  const float x = Round(input[i] + bias[i % width]);
  const float gelu = approximate
                         ? 0.5F * x *
                               (1.0F + tanhf(0.7978845608028654F *
                                             (x + 0.044715F * x * x * x)))
                         : 0.5F * x * (1.0F + erff(x * 0.7071067811865475F));
  output[i] = Bf16(gelu);
}

template<unsigned kHidden, unsigned kHeadDim>
__global__ void QkvRope(const float* input, const float* bias, Bf16* q, Bf16* k,
                        Bf16* v, unsigned count, unsigned grid_width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  const unsigned pair = d % (kHeadDim / 2);
  const unsigned merge = token / 4;
  const unsigned y = (merge / (grid_width / 2)) * 2 + (token % 4) / 2;
  const unsigned x = (merge % (grid_width / 2)) * 2 + token % 2;
  const unsigned position = pair < kHeadDim / 4 ? y : x;
  const float angle =
      position / powf(10000.0F, static_cast<float>(pair % (kHeadDim / 4)) /
                                    (kHeadDim / 4));
  const float cosine = cosf(angle);
  const float sine = sinf(angle);
  const unsigned first = head * kHeadDim + pair;
  const unsigned base = token * 3 * kHidden;
  const float q0 = Round(input[base + first] + bias[first]);
  const float q1 =
      Round(input[base + first + kHeadDim / 2] + bias[first + kHeadDim / 2]);
  const float k0 = Round(input[base + kHidden + first] + bias[kHidden + first]);
  const float k1 = Round(input[base + kHidden + first + kHeadDim / 2] +
                         bias[kHidden + first + kHeadDim / 2]);
  const unsigned target = (head * count + token) * kHeadDim + d;
  q[target] = Bf16(d < kHeadDim / 2 ? q0 * cosine - q1 * sine
                                    : q1 * cosine + q0 * sine);
  k[target] = Bf16(d < kHeadDim / 2 ? k0 * cosine - k1 * sine
                                    : k1 * cosine + k0 * sine);
  v[target] = Bf16(input[base + 2 * kHidden + head * kHeadDim + d] +
                   bias[2 * kHidden + head * kHeadDim + d]);
}

// Keep bounded rows in registers through normalization. Larger rows retain
// the streaming path; caching them would spill and reread private memory.
template<unsigned kValues, float kScale>
__global__ void Softmax(const float* scores, Bf16* probabilities,
                        unsigned length) {
  const unsigned row = blockIdx.x;
  __shared__ float reduce[kThreads];
  float values[kValues != 0 ? kValues : 1];
  float maximum = -INFINITY;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      values[j] =
          i < length
              ? Round(Round(scores[row * length + i]) * kScale)
              : -INFINITY;
      maximum = fmaxf(maximum, values[j]);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      maximum = fmaxf(maximum, Round(Round(scores[row * length + i]) *
                                     kScale));
    }
  }
  reduce[threadIdx.x] = maximum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] =
          fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + stride]);
    __syncthreads();
  }
  maximum = reduce[0];
  __syncthreads();
  float sum = 0;
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      if (threadIdx.x + j * kThreads < length) {
        values[j] = expf(values[j] - maximum);
        sum += values[j];
        // Limit overlapping exponential temporaries without changing their
        // order. Wider shapes otherwise spill registers on gfx1151.
        if constexpr (kValues > 16)
          __builtin_amdgcn_sched_barrier(0);
      }
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads)
      sum += expf(Round(Round(scores[row * length + i]) * kScale) -
                  maximum);
  }
  reduce[threadIdx.x] = sum;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride; stride /= 2) {
    if (threadIdx.x < stride)
      reduce[threadIdx.x] += reduce[threadIdx.x + stride];
    __syncthreads();
  }
  const float inverse = 1.0F / reduce[0];
  if constexpr (kValues != 0) {
#pragma unroll
    for (unsigned j = 0; j < kValues; ++j) {
      const unsigned i = threadIdx.x + j * kThreads;
      if (i < length)
        probabilities[row * length + i] = Bf16(values[j] * inverse);
    }
  } else {
    for (unsigned i = threadIdx.x; i < length; i += kThreads) {
      probabilities[row * length + i] = Bf16(
          expf(Round(Round(scores[row * length + i]) * kScale) -
               maximum) *
          inverse);
    }
  }
}

template<unsigned kHidden, unsigned kHeadDim>
__global__ void AttentionRows(const float* input, Bf16* output, unsigned begin,
                              unsigned rows) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * kHidden)
    return;
  const unsigned token = i / kHidden;
  const unsigned head = (i % kHidden) / kHeadDim;
  const unsigned d = i % kHeadDim;
  output[(begin + token) * kHidden + head * kHeadDim + d] =
      Bf16(input[(head * rows + token) * kHeadDim + d]);
}

__global__ void Finish(float* output, const float* bias, unsigned size,
                       unsigned width) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < size)
    output[i] = Round(output[i] + bias[i % width]);
}


using WmmaFragment = __attribute__((ext_vector_type(16))) unsigned short;
using WmmaAccumulator = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ WmmaFragment LoadWmma16(const std::uint16_t* x) {
  union {
    WmmaFragment f;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(x);
  value.u[1] = *reinterpret_cast<const uint4*>(x + 8);
  return value.f;
}

__device__ __forceinline__ WmmaFragment LoadWmma8Zero(const std::uint16_t* x) {
  union {
    WmmaFragment f;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(x);
  value.u[1] = uint4{0, 0, 0, 0};
  return value.f;
}

template<unsigned kHidden, unsigned kHeadDim, unsigned kFragments, float kScale2>
__global__ void FlashAttentionWmma(const std::uint16_t* __restrict__ queries,
                                   const std::uint16_t* __restrict__ keys,
                                   const std::uint16_t* __restrict__ values,
                                   Bf16* __restrict__ output,
                                   unsigned count) {
#if defined(__HIP_DEVICE_COMPILE__)
  __shared__ union {
    std::uint16_t key[32][kHeadDim + 16];
    std::uint16_t value[kHeadDim + 16][36];
  } staging;

  const unsigned tid = threadIdx.x;
  const unsigned lane = tid % 32;
  const unsigned wave = tid / 32;
  const unsigned first_query = blockIdx.x * 128 + wave * 16;
  const unsigned head = blockIdx.y;

  const std::size_t head_offset = std::size_t(head) * count * kHeadDim;
  queries += head_offset;
  keys += head_offset;
  values += head_offset;

  WmmaFragment q_frag[kFragments]{};
  const unsigned qr = first_query + lane % 16;
  if (qr < count) {
    const auto* qp = queries + std::size_t(qr) * kHeadDim;
#pragma unroll
    for (int d = 0; d + 1 < kFragments; ++d)
      q_frag[d] = LoadWmma16(qp + d * 16);
    q_frag[kFragments - 1] = LoadWmma8Zero(qp + (kFragments - 1) * 16);
  }

  WmmaAccumulator result[kFragments]{};
  float maximum = -INFINITY;
  float sum = 0.0F;

  for (unsigned base = 0; base < count; base += 32) {
    for (unsigned idx = tid; idx < 32 * 9; idx += 256) {
      const unsigned kr = idx / 9;
      const unsigned kd = (idx % 9) * 8;
      *reinterpret_cast<uint4*>(staging.key[kr] + kd) =
          (base + kr < count)
              ? *reinterpret_cast<const uint4*>(
                    keys + std::size_t(base + kr) * kHeadDim + kd)
              : uint4{0, 0, 0, 0};
    }
    staging.key[tid / 8][kHeadDim + (tid % 8)] = 0;
    __syncthreads();

    WmmaAccumulator scores[2]{};
#pragma unroll
    for (int d = 0; d < kFragments; ++d) {
#pragma unroll
      for (int half = 0; half < 2; ++half) {
        const WmmaFragment k_frag =
            LoadWmma16(staging.key[half * 16 + lane % 16] + d * 16);
        scores[half] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            k_frag, q_frag[d], scores[half]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();

    for (unsigned idx = tid; idx < 32 * 9; idx += 256) {
      const unsigned vk = idx / 9;
      const unsigned vd = (idx % 9) * 8;
      const uint4 vec =
          (base + vk < count)
              ? *reinterpret_cast<const uint4*>(
                    values + std::size_t(base + vk) * kHeadDim + vd)
              : uint4{0, 0, 0, 0};
      const auto* elems = reinterpret_cast<const std::uint16_t*>(&vec);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        staging.value[vd + e][vk] = elems[e];
    }
    staging.value[kHeadDim + (tid / 32)][tid % 32] = 0;

    if (base + 32 > count) {
#pragma unroll
      for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int i = 0; i < 8; ++i)
          if (base + half * 16 + 2 * i + lane / 16 >= count)
            scores[half][i] = -INFINITY;
    }

    float next = maximum;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        // log2(e) / sqrt(72) for base-2 online softmax.
        scores[half][i] *= kScale2;
        next = fmaxf(next, scores[half][i]);
      }
    }
    next = fmaxf(next, __uint_as_float(__builtin_amdgcn_permlanex16(
                           __float_as_uint(next), __float_as_uint(next),
                           0x76543210U, 0xfedcba98U, false, false)));

    const float correction = __builtin_amdgcn_exp2f(maximum - next);
    float subtotal = 0.0F;
    WmmaFragment probability_fragments[2];
#pragma unroll
    for (int half = 0; half < 2; ++half) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const float prob = __builtin_amdgcn_exp2f(scores[half][i] - next);
        subtotal += prob;
        const unsigned own = Bf16(prob).data;
        const unsigned peer = __builtin_amdgcn_permlanex16(
            own, own, 0x76543210U, 0xfedcba98U, false, false);
        probability_fragments[half][2 * i] = lane < 16 ? own : peer;
        probability_fragments[half][2 * i + 1] = lane < 16 ? peer : own;
      }
    }
    subtotal += __uint_as_float(__builtin_amdgcn_permlanex16(
        __float_as_uint(subtotal), __float_as_uint(subtotal), 0x76543210U,
        0xfedcba98U, false, false));
    sum = sum * correction + subtotal;
    maximum = next;

#pragma unroll
    for (int d = 0; d < kFragments; ++d)
      result[d] *= correction;

    __syncthreads();

#pragma unroll
    for (int half = 0; half < 2; ++half) {
      const WmmaFragment p_frag = probability_fragments[half];
#pragma unroll
      for (int d = 0; d < kFragments; ++d) {
        const WmmaFragment v_frag =
            LoadWmma16(staging.value[d * 16 + lane % 16] + half * 16);
        result[d] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(
            v_frag, p_frag, result[d]);
      }
    }
    __syncthreads();
  }

  const unsigned row = first_query + lane % 16;
  if (row < count) {
    const float inv = __builtin_amdgcn_rcpf(sum);
    auto* out = output + std::size_t(row) * kHidden + head * kHeadDim;
#pragma unroll
    for (int d = 0; d < kFragments; ++d) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const unsigned dim = d * 16 + 2 * i + lane / 16;
        if (dim < kHeadDim)
          out[dim] = Bf16(result[d][i] * inv);
      }
    }
  }
#endif
}

std::uint16_t ToBf16(float value) {
  const auto bits = std::bit_cast<std::uint32_t>(value);
  return static_cast<std::uint16_t>((bits + 0x7fff + ((bits >> 16) & 1)) >> 16);
}
// Manual F16 -> F32 decode (this TU has no host __half type visible).
inline float F16ToFloat(std::uint16_t h) {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1fu;
  const std::uint32_t frac = h & 0x3ffu;
  std::uint32_t bits = sign;
  if (exp == 0) {
    if (frac == 0) return reinterpret_cast<const float&>(bits);
    std::uint32_t e = 0;
    std::uint32_t f = frac;
    while ((f & 0x400u) == 0) { f <<= 1; ++e; }
    f &= 0x3ffu;
    bits |= ((113u - e) << 23) | (f << 13);
  } else if (exp == 31) {
    bits |= (255u << 23) | (frac << 13);
  } else {
    bits |= ((exp + 112u) << 23) | (frac << 13);
  }
  return reinterpret_cast<const float&>(bits);
}

}  // namespace

struct Encoder::Impl {
  // One validated configuration per supported checkpoint family. Anything
  // outside this whitelist is rejected at load, never approximated.
  struct Config {
    unsigned blocks;
    unsigned hidden;
    unsigned head_dim;
    unsigned ffn;
    unsigned image_size;
  };
  static constexpr Config kQwen38{27, kHidden, kHeadDim, kFfn, 768};
  static constexpr Config kQwen35{24, 1024, 64, 4096, 768};

  std::unique_ptr<core::GgufReader> reader;
  std::uint32_t output_width;
  Config cfg;
  std::string identity;
  std::once_flag identity_once;
  std::atomic<std::size_t> resident_bytes{0};
  std::unordered_map<std::string, Allocation> weights;
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::unique_ptr<mbufo::hip::HipblasLtGemm> lt;
  bool uploaded{false};

  Impl(const std::filesystem::path& path, std::uint32_t width)
      : output_width(width) {
    std::string error;
    reader = core::GgufReader::OpenFile(path, &error);
    if (!reader)
      throw std::invalid_argument(error);
    const auto expect = [&](std::string_view key, std::uint64_t value) {
      if (reader->GetMetadataUint64(key) != value) {
        throw std::invalid_argument("incompatible Qwen vision metadata: " +
                                    std::string(key));
      }
    };
    expect("clip.vision.projection_dim", width);
    expect("clip.vision.patch_size", 16);
    // Architecture whitelist: Qwen3.8 (27L) or Qwen3.5 (24L). Both share the
    // operator graph; only dimensions differ.
    cfg = [&]() -> Config {
      const auto blocks = reader->GetMetadataUint64("clip.vision.block_count");
      const auto hidden = reader->GetMetadataUint64(
          "clip.vision.embedding_length");
      const auto ffn = reader->GetMetadataUint64(
          "clip.vision.feed_forward_length");
      const auto heads = reader->GetMetadataUint64(
          "clip.vision.attention.head_count");
      const auto size = reader->GetMetadataUint64("clip.vision.image_size");
      if (blocks == kQwen38.blocks && hidden == kQwen38.hidden &&
          ffn == kQwen38.ffn && heads == kHeads && size == kQwen38.image_size &&
          (width == 5120 || width == 2560 || width == 2048))
        return kQwen38;
      if (blocks == kQwen35.blocks && hidden == kQwen35.hidden &&
          ffn == kQwen35.ffn && heads == kHeads && size == kQwen35.image_size &&
          width == 2560)
        return kQwen35;
      throw std::invalid_argument(
          "unsupported Qwen vision architecture (block_count/embedding/"
          "feed_forward/heads/image_size/projection_dim)");
    }();
    expect("clip.vision.spatial_merge_size", 2);
    if ((width != 5120 && width != 2560 && width != 2048) ||
        reader->GetMetadataString("general.architecture") != "clip" ||
        reader->GetMetadataString("general.type") != "mmproj" ||
        reader->GetMetadataBool("clip.has_vision_encoder") != true ||
        reader->GetMetadataBool("clip.use_gelu") != true ||
        reader->GetMetadataFloat32(
            "clip.vision.attention.layer_norm_epsilon") != 1e-6F) {
      throw std::invalid_argument(
          "vision sidecar does not match the Qwen3.8 model");
    }
    for (const auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
      const auto* value = reader->FindMetadata(key);
      const auto* array =
          value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
      if (!array || *array != std::vector<double>{0.5, 0.5, 0.5}) {
        throw std::invalid_argument("unsupported Qwen image normalization");
      }
    }
    const auto* deepstack_value =
        reader->FindMetadata("clip.vision.is_deepstack_layers");
    const auto* deepstack =
        deepstack_value
            ? std::get_if<std::vector<std::uint64_t>>(&deepstack_value->value)
            : nullptr;
    if (!deepstack || deepstack->size() != cfg.blocks ||
        std::any_of(deepstack->begin(), deepstack->end(),
                    [](auto enabled) { return enabled != 0; })) {
      throw std::invalid_argument(
          "Qwen vision requires a final-layer-only merger");
    }
    if (reader->GetMetadataString("clip.projector_type") != "qwen3vl_merger") {
      throw std::invalid_argument("unsupported Qwen vision projector");
    }
    const auto require = [&](const std::string& name,
                             std::initializer_list<std::uint64_t> shape,
                             core::GgmlType type) {
      const auto* tensor = reader->FindTensor(name);
      // Weight tensors arrive as BF16 in most mmproj files but F16 in
      // others (e.g. Qwen3.8-Flash-Next's mmproj-F16.gguf); Upload()
      // widens F16 to BF16, and 2-byte element size is identical.
      const bool type_ok = tensor != nullptr &&
                           (tensor->type == type ||
                            (type == core::GgmlType::kBF16 &&
                             tensor->type == core::GgmlType::kF16) ||
                            (name.rfind("v.patch_embd", 0) == 0 &&
                             tensor->type == core::GgmlType::kF16));
      if (tensor == nullptr ||
          tensor->dimensions != std::vector<std::uint64_t>(shape) ||
          !type_ok) {
        throw std::invalid_argument("invalid BF16 Qwen vision tensor: " + name);
      }
      const auto bytes =
          tensor->ElementCount() * (type == core::GgmlType::kF32 ? 4 : 2);
      const auto address = reinterpret_cast<std::uintptr_t>(tensor->data);
      const bool mapped = std::any_of(
          reader->GetMappedRegions().begin(), reader->GetMappedRegions().end(),
          [&](const auto& region) {
            const auto begin = reinterpret_cast<std::uintptr_t>(region.data);
            return address >= begin && address - begin <= region.size &&
                   bytes <= region.size - (address - begin);
          });
      if (!mapped)
        throw std::invalid_argument("truncated Qwen vision tensor: " + name);
    };
    const unsigned merge_hidden = cfg.hidden * 4;
    for (unsigned layer = 0; layer < cfg.blocks; ++layer) {
      const auto prefix = "v.blk." + std::to_string(layer) + ".";
      for (const auto* norm : {"ln1", "ln2"}) {
        require(prefix + norm + ".weight", {cfg.hidden}, core::GgmlType::kF32);
        require(prefix + norm + ".bias", {cfg.hidden}, core::GgmlType::kF32);
      }
      for (const auto& [name, in, out] :
           std::array{std::tuple{"attn_qkv", cfg.hidden, 3 * cfg.hidden},
                      std::tuple{"attn_out", cfg.hidden, cfg.hidden},
                      std::tuple{"ffn_up", cfg.hidden, cfg.ffn},
                      std::tuple{"ffn_down", cfg.ffn, cfg.hidden}}) {
        require(prefix + name + ".weight", {in, out}, core::GgmlType::kBF16);
        require(prefix + name + ".bias", {out}, core::GgmlType::kF32);
      }
    }
    require("v.patch_embd.weight", {16, 16, 3, cfg.hidden}, core::GgmlType::kF32);
    require("v.patch_embd.weight.1", {16, 16, 3, cfg.hidden},
            core::GgmlType::kF32);
    require("v.patch_embd.bias", {cfg.hidden}, core::GgmlType::kF32);
    require("v.position_embd.weight", {cfg.hidden, 2304}, core::GgmlType::kF32);
    require("v.post_ln.weight", {cfg.hidden}, core::GgmlType::kF32);
    require("v.post_ln.bias", {cfg.hidden}, core::GgmlType::kF32);
    require("mm.0.weight", {merge_hidden, merge_hidden}, core::GgmlType::kBF16);
    require("mm.0.bias", {merge_hidden}, core::GgmlType::kF32);
    require("mm.2.weight", {merge_hidden, width}, core::GgmlType::kBF16);
    require("mm.2.bias", {width}, core::GgmlType::kF32);
    // Per block: 2 norms x 2 + qkv/out/up/down x (weight+bias) = 12 tensors;
    // plus patch(3) + position(1) + post_ln(2) + merger(4) = 10.
    if (reader->GetTensorCount() != cfg.blocks * 12 + 10) {
      throw std::invalid_argument(
          "unexpected tensors in Qwen vision projector");
    }
  }

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamSynchronize(stream);
    lt.reset();
    weights.clear();
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  void Upload() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    Check(hipStreamSynchronize(stream));
    weights.clear();
    resident_bytes.store(0);
    std::size_t bytes_uploaded = 0;
    if (blas == nullptr)
      CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    lt = std::make_unique<mbufo::hip::HipblasLtGemm>(
        mbufo::hip::HipblasLtGemmOptions{.ignore_environment = true});
    PinnedUpload upload(stream);
    for (const auto& tensor : reader->GetTensors()) {
      if (tensor.name == "v.patch_embd.weight" ||
          tensor.name == "v.patch_embd.weight.1")
        continue;
      const std::size_t bytes =
          tensor.ElementCount() * (tensor.type == core::GgmlType::kF32 ? 4 : 2);
      Allocation buffer = Allocation::Weight(bytes);
      bytes_uploaded += bytes;
      if (tensor.type == core::GgmlType::kF16) {
        // Widen F16 -> BF16 host-side; the GEMMs read BF16.
        const auto* halves = static_cast<const std::uint16_t*>(tensor.data);
        std::vector<std::uint16_t> widened(tensor.ElementCount());
        for (std::size_t i = 0; i < widened.size(); ++i)
          widened[i] = ToBf16(F16ToFloat(halves[i]));
        upload.Copy(buffer.data, widened.data(), bytes);
      } else {
        upload.Copy(buffer.data, tensor.data, bytes);
      }
      weights.emplace(tensor.name, std::move(buffer));
    }
    const auto patch_floats = [&](const char* tname) {
      const auto* t = reader->FindTensor(tname);
      if (t->type == core::GgmlType::kF16) {
        const auto* halves = static_cast<const std::uint16_t*>(t->data);
        std::vector<float> out(t->ElementCount());
        for (std::size_t i = 0; i < out.size(); ++i) out[i] = F16ToFloat(halves[i]);
        return out;
      }
      const auto* f = static_cast<const float*>(t->data);
      return std::vector<float>(f, f + t->ElementCount());
    };
    const std::vector<float> first_v = patch_floats("v.patch_embd.weight");
    const std::vector<float> second_v = patch_floats("v.patch_embd.weight.1");
    const float* first = first_v.data();
    const float* second = second_v.data();
    std::vector<std::uint16_t> patch(cfg.hidden * kPatchDim);
    for (unsigned h = 0; h < cfg.hidden; ++h) {
      for (unsigned c = 0; c < 3; ++c) {
        for (unsigned t = 0; t < 2; ++t) {
          for (unsigned p = 0; p < 256; ++p) {
            patch[h * kPatchDim + (c * 2 + t) * 256 + p] =
                ToBf16((t == 0 ? first : second)[(h * 3 + c) * 256 + p]);
          }
        }
      }
    }
    Allocation buffer =
        Allocation::Weight(patch.size() * sizeof(std::uint16_t));
    upload.Copy(buffer.data, patch.data(),
                patch.size() * sizeof(std::uint16_t));
    weights.emplace("patch", std::move(buffer));
    Check(hipStreamSynchronize(stream));
    resident_bytes.store(bytes_uploaded + patch.size() * sizeof(std::uint16_t));
    uploaded = true;
  }

  const float* FloatWeight(const std::string& name) const {
    return weights.at(name).As<float>();
  }
  void Gemm(const std::string& weight, const Bf16* input, float* output,
            unsigned rows, unsigned out, unsigned in) {
    const auto* w = weights.at(weight).data;
    if (lt->RunBf16(w, input, output, rows, out, in, stream))
      return;
    constexpr float alpha = 1, beta = 0;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                            &alpha, w, HIP_R_16BF, in, input, HIP_R_16BF, in,
                            &beta, output, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT));
  }

  // Encode body instantiated per validated architecture. Dimension
  // template parameters shadow the file-scope Qwen3.8 constants so the
  // two supported configurations share one implementation.
  template<unsigned kHidden, unsigned kHeads, unsigned kHeadDim,
           unsigned kFfn, unsigned kBlocks, float kScale, float kScale2>
  std::shared_ptr<const Encoder::Embedding> EncodeRuns(
      const core::Image& image, const Encoder::Observer& observer,
      const Encoder::CancellationCheck& is_cancelled) {
    constexpr unsigned kFragments = (kHeadDim + 15) / 16;
    constexpr unsigned kMergeHidden = kHidden * 4;

  const auto check_cancelled = [&] {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("vision encoding cancelled");
  };
  check_cancelled();
  if (image.width == 0 || image.height == 0 || image.width % 32 != 0 ||
      image.height % 32 != 0 ||
      std::uint64_t{image.width} * image.height > 16777216 ||
      image.pixels.size() != std::size_t{image.width} * image.height * 3) {
    throw std::invalid_argument("vision encoder requires a resized RGB32 grid");
  }
  this->Upload();
  const auto stream = this->stream;
  const unsigned count = (image.width / 16) * (image.height / 16);
  const unsigned merged = count / 4;
  Allocation pixels(image.pixels.size());
  Allocation hidden(std::size_t{count} * kHidden * sizeof(float));
  Allocation work(std::size_t{count} * std::max(kFfn, 3 * kHidden) *
                  sizeof(float));
  Allocation normalized(std::size_t{count} * std::max(kFfn, kPatchDim) *
                        sizeof(Bf16));
  Allocation qkv(std::size_t{3} * count * kHidden * sizeof(Bf16));
  Allocation attention(std::size_t{count} * kHidden * sizeof(Bf16));
  // Smaller attention tiles reduce scratch traffic for the 4096-patch
  // shape while preserving its BLAS reductions. Ragged tails require
  // their existing GEMM shapes to preserve rounding.
  const unsigned tile = std::min(count, count == 4096 ? 64U : 128U);
  Allocation scores(std::size_t{kHeads} * tile * count * sizeof(float));
  Allocation probabilities(std::size_t{kHeads} * tile * count * sizeof(Bf16));
  Allocation output_tile(std::size_t{tile} * kHidden * sizeof(float));
  {
    // The input image can outlive encoding as part of a cached prompt.
    // Do not leave its pageable vector in ROCr's implicit SVM copy cache.
    PinnedUpload upload(stream, image.pixels.size());
    upload.Copy(pixels.data, image.pixels.data(), image.pixels.size());
  }
  Patchify<<<(count * kPatchDim + kThreads - 1) / kThreads, kThreads, 0,
             stream>>>(pixels.As<std::uint8_t>(), normalized.As<Bf16>(),
                       image.width, image.width / 16, count);
  this->Gemm("patch", normalized.As<Bf16>(), hidden.As<float>(), count,
              kHidden, kPatchDim);
  PatchPosition<kHidden><<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                  stream>>>(hidden.As<float>(),
                            this->FloatWeight("v.patch_embd.bias"),
                            this->FloatWeight("v.position_embd.weight"),
                            image.height / 16, image.width / 16, count);
  const auto observe = [&](const std::string& stage, const float* data,
                           std::size_t size) {
    if (!observer)
      return;
    std::vector<float> copy(size);
    Check(hipMemcpyAsync(copy.data(), data, size * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    observer(stage, copy);
  };
  observe("patch", hidden.As<float>(), std::size_t{count} * kHidden);
  for (unsigned layer = 0; layer < kBlocks; ++layer) {
    check_cancelled();
    const auto prefix = "v.blk." + std::to_string(layer) + ".";
    LayerNorm<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        this->FloatWeight(prefix + "ln1.weight"),
        this->FloatWeight(prefix + "ln1.bias"), kHidden);
    this->Gemm(prefix + "attn_qkv.weight", normalized.As<Bf16>(),
                work.As<float>(), count, 3 * kHidden, kHidden);
    auto* q = qkv.As<Bf16>();
    auto* k = q + count * kHidden;
    auto* v = k + count * kHidden;
    QkvRope<kHidden, kHeadDim><<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
              stream>>>(work.As<float>(),
                        this->FloatWeight(prefix + "attn_qkv.bias"), q, k, v,
                        count, image.width / 16);
    if (true) {
      FlashAttentionWmma<kHidden, kHeadDim, kFragments, kScale2><<<dim3((count + 127) / 128, kHeads), kThreads, 0,
                           stream>>>(
          reinterpret_cast<const std::uint16_t*>(q),
          reinterpret_cast<const std::uint16_t*>(k),
          reinterpret_cast<const std::uint16_t*>(v),
          attention.As<Bf16>(), count);
    } else {
    for (unsigned begin = 0; begin < count; begin += tile) {
      check_cancelled();
      const unsigned rows = std::min(tile, count - begin);
      constexpr float zero = 0, one = 1;
      CheckBlas(hipblasGemmStridedBatchedEx(
          this->blas, HIPBLAS_OP_T, HIPBLAS_OP_N, count, rows, kHeadDim, &one,
          k, HIP_R_16BF, kHeadDim, count * kHeadDim, q + begin * kHeadDim,
          HIP_R_16BF, kHeadDim, count * kHeadDim, &zero, scores.data, HIP_R_32F,
          count, rows * count, kHeads, HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT));
      if (count <= 1024)
        Softmax<4, kScale><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else if (count <= 2048)
        Softmax<8, kScale><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else if (count <= 4096)
        Softmax<16, kScale><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else if (count <= 8192)
        Softmax<32, kScale><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      else
        Softmax<0, kScale><<<kHeads * rows, kThreads, 0, stream>>>(
            scores.As<float>(), probabilities.As<Bf16>(), count);
      CheckBlas(hipblasGemmStridedBatchedEx(
          this->blas, HIPBLAS_OP_N, HIPBLAS_OP_N, kHeadDim, rows, count, &one,
          v, HIP_R_16BF, kHeadDim, count * kHeadDim, probabilities.data,
          HIP_R_16BF, count, rows * count, &zero, output_tile.data, HIP_R_32F,
          kHeadDim, rows * kHeadDim, kHeads, HIPBLAS_COMPUTE_32F,
          HIPBLAS_GEMM_DEFAULT));
      AttentionRows<kHidden, kHeadDim><<<(rows * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                      stream>>>(output_tile.As<float>(), attention.As<Bf16>(),
                                begin, rows);
    }
    }
    this->Gemm(prefix + "attn_out.weight", attention.As<Bf16>(),
                work.As<float>(), count, kHidden, kHidden);
    BiasResidual<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                   stream>>>(hidden.As<float>(), work.As<float>(),
                             this->FloatWeight(prefix + "attn_out.bias"),
                             count * kHidden, kHidden);
    LayerNorm<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), normalized.As<Bf16>(),
        this->FloatWeight(prefix + "ln2.weight"),
        this->FloatWeight(prefix + "ln2.bias"), kHidden);
    this->Gemm(prefix + "ffn_up.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kFfn, kHidden);
    Activate<<<(count * kFfn + kThreads - 1) / kThreads, kThreads, 0, stream>>>(
        work.As<float>(), this->FloatWeight(prefix + "ffn_up.bias"),
        normalized.As<Bf16>(), count * kFfn, kFfn, true);
    this->Gemm(prefix + "ffn_down.weight", normalized.As<Bf16>(),
                work.As<float>(), count, kHidden, kFfn);
    BiasResidual<<<(count * kHidden + kThreads - 1) / kThreads, kThreads, 0,
                   stream>>>(hidden.As<float>(), work.As<float>(),
                             this->FloatWeight(prefix + "ffn_down.bias"),
                             count * kHidden, kHidden);
    observe("layer" + std::to_string(layer), hidden.As<float>(),
            std::size_t{count} * kHidden);
  }
  LayerNorm<<<count, kThreads, 0, stream>>>(
      hidden.As<float>(), normalized.As<Bf16>(),
      this->FloatWeight("v.post_ln.weight"),
      this->FloatWeight("v.post_ln.bias"), kHidden);
  this->Gemm("mm.0.weight", normalized.As<Bf16>(), work.As<float>(), merged,
              kMergeHidden, kMergeHidden);
  Activate<<<(merged * kMergeHidden + kThreads - 1) / kThreads, kThreads, 0,
             stream>>>(work.As<float>(), this->FloatWeight("mm.0.bias"),
                       normalized.As<Bf16>(), merged * kMergeHidden,
                       kMergeHidden, false);
  auto embedding = std::shared_ptr<Encoder::Embedding>(new Encoder::Embedding);
  embedding->rows_ = merged;
  embedding->width_ = this->output_width;
  Check(hipMalloc(&embedding->data_,
                  std::size_t{merged} * embedding->width_ * sizeof(float)));
  this->Gemm("mm.2.weight", normalized.As<Bf16>(), embedding->data_, merged,
              embedding->width_, kMergeHidden);
  Finish<<<(merged * embedding->width_ + kThreads - 1) / kThreads, kThreads, 0,
           stream>>>(embedding->data_, this->FloatWeight("mm.2.bias"),
                     merged * embedding->width_, embedding->width_);
  Check(hipGetLastError());
  Check(hipStreamSynchronize(stream));
  check_cancelled();
  observe("embedding", embedding->data_,
          std::size_t{merged} * embedding->width_);
  return embedding;

  }

};

Encoder::Encoder(const std::filesystem::path& path, std::uint32_t width)
    : impl_(std::make_unique<Impl>(path, width)) {}
Encoder::~Encoder() = default;
std::shared_ptr<Encoder> Encoder::Open(const std::filesystem::path& target,
                                       const std::filesystem::path& sidecar,
                                       std::uint32_t width) {
  if (!sidecar.empty())
    return std::make_shared<Encoder>(sidecar, width);
  auto directory = target.parent_path();
  for (unsigned level = 0; level < 2; ++level) {
    const auto path = directory / "mmproj-BF16.gguf";
    if (std::filesystem::is_regular_file(path))
      return std::make_shared<Encoder>(path, width);
    directory = directory.parent_path();
  }
  return {};
}
const std::string& Encoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    // Hash the complete projector once. OpenSSL uses the CPU's SHA
    // instructions, avoiding seconds of scalar hashing on the first image.
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> hash(
        EVP_MD_CTX_new(), EVP_MD_CTX_free);
    if (!hash || EVP_DigestInit_ex(hash.get(), EVP_sha256(), nullptr) != 1)
      throw std::runtime_error("cannot initialize vision fingerprint");
    for (const auto& region : impl_->reader->GetMappedRegions()) {
      if (EVP_DigestUpdate(hash.get(), region.data, region.size) != 1)
        throw std::runtime_error("cannot hash vision projector");
    }
    std::array<unsigned char, 32> digest{};
    unsigned length = 0;
    if (EVP_DigestFinal_ex(hash.get(), digest.data(), &length) != 1 ||
        length != digest.size())
      throw std::runtime_error("cannot finish vision fingerprint");
    constexpr std::string_view hex = "0123456789abcdef";
    impl_->identity.reserve(digest.size() * 2);
    for (const auto byte : digest) {
      impl_->identity.push_back(hex[byte >> 4]);
      impl_->identity.push_back(hex[byte & 15]);
    }
  });
  return impl_->identity;
}
std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes.load();
}
void Encoder::Upload() {
  impl_->Upload();
}
Encoder::Embedding::~Embedding() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const core::Image& image, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  // Scale literals are the historical Qwen3.8 values (bit-exact); the
  // Qwen3.5 pair is log2(e)/sqrt(64) and 1/sqrt(64) rounded to float32.
  switch (impl_->cfg.blocks) {
    case 27:
      return impl_->EncodeRuns<kHidden, kHeads, kHeadDim, kFfn, 27,
                               0.1178511301977579F, 0.1700232325781962F>(
          image, observer, is_cancelled);
    case 24:
      return impl_->EncodeRuns<1024, 16, 64, 4096, 24, 0.125F,
                               0.1803368777036667F>(image, observer,
                                                     is_cancelled);
    default:
      throw std::invalid_argument("unsupported Qwen vision architecture");
  }
}

}  // namespace mbufo::models::qwen::vision
