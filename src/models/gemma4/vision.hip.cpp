#include "src/models/gemma4/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>

#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/models/gemma4/kernels/kernels.hpp"

namespace mbufo::models::gemma4 {
namespace {

// Patch geometry of the unified projector (llama.cpp PROJECTOR_TYPE_GEMMA4UV:
// base patch 16 pooled 3x3 into one 48px conv patch).
constexpr std::uint32_t kPatch = 48;
constexpr std::uint32_t kPatchDim = kPatch * kPatch * 3;  // 6912
constexpr std::uint32_t kMaxSoftTokens = 1120;
constexpr std::uint32_t kDefaultMaxTokens = 280;
constexpr std::uint32_t kMinSoftTokens = 70;
constexpr float kLnEps = 1e-5F;   // nn.LayerNorm default
constexpr float kRmsEps = 1e-6F;  // text model rms_eps

__global__ void LayerNormKernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b, float* __restrict__ out,
                                std::uint32_t cols, float eps) {
  const std::uint32_t row = blockIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * cols;
  float* yr = out + static_cast<std::size_t>(row) * cols;
  __shared__ float ssum[256];
  __shared__ float ssq[256];
  float s = 0.0F, sq = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    const float v = xr[i];
    s += v;
    sq += v * v;
  }
  ssum[threadIdx.x] = s;
  ssq[threadIdx.x] = sq;
  __syncthreads();
#pragma unroll
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < static_cast<std::uint32_t>(stride)) {
      ssum[threadIdx.x] += ssum[threadIdx.x + stride];
      ssq[threadIdx.x] += ssq[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = ssum[0] / static_cast<float>(cols);
  float var = ssq[0] / static_cast<float>(cols) - mean * mean;
  var = var > 0.0F ? var : 0.0F;
  const float inv = 1.0F / std::sqrt(var + eps);
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
  }
}

__global__ void BiasAddKernel(float* __restrict__ x, const float* __restrict__ bias,
                              std::uint32_t cols, std::size_t total) {
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += gridDim.x * blockDim.x) {
    x[i] += bias[i % cols];
  }
}

__global__ void AddPosKernel(float* __restrict__ x, const float* __restrict__ pos,
                             std::uint32_t cols, std::uint32_t grid_w,
                             std::uint32_t n_pos) {
  const std::uint32_t row = blockIdx.x;
  if (row >= grid_w * 65535u) return;
  const std::uint32_t px = row % grid_w;
  const std::uint32_t py = row / grid_w;
  const std::uint32_t cx = std::min(px, n_pos - 1);
  const std::uint32_t cy = std::min(py, n_pos - 1);
  float* yr = x + static_cast<std::size_t>(row) * cols;
  const float* tx = pos + static_cast<std::size_t>(cx) * cols;
  const float* ty = pos + (static_cast<std::size_t>(n_pos) + cy) * cols;
  for (std::uint32_t i = threadIdx.x; i < cols; i += blockDim.x) {
    yr[i] += tx[i] + ty[i];
  }
}

float CubicWeight(float t) {
  // Catmull-Rom (a = -0.5), matching the usual bicubic resize kernel.
  const float at = std::fabs(t);
  if (at < 1.0F) return (((1.5F * at - 2.5F) * at) * at + 1.0F) * at;
  if (at < 2.0F) return (((-0.5F * at + 2.5F) * at - 4.0F) * at + 2.0F);
  return 0.0F;
}

// Separable bicubic resize of RGB8 to (new_w x new_h), output normalized
// to [0,1] floats in patches: [grid_h][grid_w][48][48][3] flattened as
// (channel, ky, kx) per patch. src pixels are unpremultiplied RGB8.
std::vector<float> ResizeToPatches(const core::Image& image, std::uint32_t gw,
                                   std::uint32_t gh) {
  const std::uint32_t iw = image.width, ih = image.height;
  const std::uint32_t ow = gw * kPatch, oh = gh * kPatch;
  std::vector<float> out(static_cast<std::size_t>(gw) * gh * kPatchDim);
  const auto& px = image.pixels;
  auto sample = [&](float fx, float fy, int c) -> float {
    const int x0 = static_cast<int>(std::floor(fx));
    const int y0 = static_cast<int>(std::floor(fy));
    float acc = 0.0F;
    for (int dy = -1; dy <= 2; ++dy) {
      const int yy = std::clamp(y0 + dy, 0, static_cast<int>(ih) - 1);
      const float wy = CubicWeight(fy - static_cast<float>(y0 + dy));
      if (wy == 0.0F) continue;
      for (int dx = -1; dx <= 2; ++dx) {
        const int xx = std::clamp(x0 + dx, 0, static_cast<int>(iw) - 1);
        const float wx = CubicWeight(fx - static_cast<float>(x0 + dx));
        acc += wx * wy * static_cast<float>(px[(static_cast<std::size_t>(yy) * iw + xx) * 3 + c]);
      }
    }
    return acc / 255.0F;
  };
  const float sx = static_cast<float>(iw) / static_cast<float>(ow);
  const float sy = static_cast<float>(ih) / static_cast<float>(oh);
  for (std::uint32_t oy = 0; oy < oh; ++oy) {
    const float fy = (static_cast<float>(oy) + 0.5F) * sy - 0.5F;
    const std::uint32_t gy = oy / kPatch, ky = oy % kPatch;
    for (std::uint32_t ox = 0; ox < ow; ++ox) {
      const float fx = (static_cast<float>(ox) + 0.5F) * sx - 0.5F;
      const std::uint32_t gx = ox / kPatch, kx = ox % kPatch;
      const std::size_t patch = static_cast<std::size_t>(gy) * gw + gx;
      float* dst = out.data() + patch * kPatchDim;
      for (int c = 0; c < 3; ++c) {
        dst[static_cast<std::size_t>(c) * kPatch * kPatch + ky * kPatch + kx] =
            sample(fx, fy, c);
      }
    }
  }
  return out;
}

void GridForImage(std::uint32_t w, std::uint32_t h, std::uint32_t* gw,
                  std::uint32_t* gh) {
  const double area_px = static_cast<double>(w) * h;
  const double min_px = static_cast<double>(kMinSoftTokens) * kPatch * kPatch;
  const double max_px = static_cast<double>(kDefaultMaxTokens) * kPatch * kPatch;
  const double target = std::clamp(area_px, min_px, max_px);
  const double scale = std::sqrt(target / std::max(area_px, 1.0));
  std::uint32_t gwi = std::max(1u, static_cast<std::uint32_t>(std::lround(w * scale / kPatch)));
  std::uint32_t ghi = std::max(1u, static_cast<std::uint32_t>(std::lround(h * scale / kPatch)));
  while (static_cast<std::uint64_t>(gwi) * ghi > kMaxSoftTokens) {
    if (gwi >= ghi && gwi > 1) --gwi;
    else if (ghi > 1) --ghi;
    else break;
  }
  while (static_cast<std::uint64_t>(gwi) * ghi < kMinSoftTokens) {
    if (w >= h) ++gwi;
    else ++ghi;
  }
  *gw = gwi;
  *gh = ghi;
}

std::uint16_t FloatToHalfBits(float f) {
  unsigned u;
  std::memcpy(&u, &f, sizeof u);
  const int sign = static_cast<int>((u >> 16) & 0x8000u);
  int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
  const unsigned mant = u & 0x7FFFFFu;
  if (exp <= 0) return static_cast<std::uint16_t>(sign);
  if (exp >= 31) return static_cast<std::uint16_t>(sign | 0x7C00u);
  return static_cast<std::uint16_t>(sign | (exp << 10) | (mant >> 13));
}

}  // namespace

struct Gemma4Vision::Impl {
  // Device weights (F32 unless noted).
  float* patch_w_f16_as_half{nullptr};  // __half storage, patch GEMM
  __half* patch_w{nullptr};
  float* patch_bias{nullptr};
  float* norm1_w{nullptr};
  float* norm1_b{nullptr};
  float* norm2_w{nullptr};
  float* norm2_b{nullptr};
  float* norm3_w{nullptr};
  float* norm3_b{nullptr};
  float* pos{nullptr};       // [2][1120][hidden]
  __half* mm_proj{nullptr};  // [hidden][hidden]
  float* ones{nullptr};      // RMSNorm gamma = 1
  // Scratch (grown on demand, guarded by mutex).
  float* patches{nullptr};
  std::size_t patches_cap{0};
  float* buf{nullptr};
  std::size_t buf_cap{0};
  __half* buf16{nullptr};
  std::size_t buf16_cap{0};
  mutable std::mutex mutex;

  ~Impl() {
    auto free_all = [](auto*& p) {
      if (p != nullptr) (void)hipFree(p);
      p = nullptr;
    };
    free_all(patch_w);
    free_all(patch_bias);
    free_all(norm1_w);
    free_all(norm1_b);
    free_all(norm2_w);
    free_all(norm2_b);
    free_all(norm3_w);
    free_all(norm3_b);
    free_all(pos);
    free_all(mm_proj);
    free_all(ones);
    free_all(patches);
    free_all(buf);
    free_all(buf16);
  }
};

namespace {

template <typename T>
bool UploadTensor(const core::GgufReader& reader, const char* name,
                  std::uint64_t expect_ne0, T*& out, std::size_t* count,
                  std::string* error) {
  const auto* info = reader.FindTensor(name);
  if (info == nullptr) {
    if (error) *error = std::string("mmproj tensor missing: ") + name;
    return false;
  }
  if (info->dimensions.empty() || info->dimensions[0] != expect_ne0) {
    if (error) *error = std::string("mmproj tensor ") + name + " has unexpected shape";
    return false;
  }
  std::uint64_t elems = 1;
  for (const auto d : info->dimensions) elems *= d;
  std::vector<float> host(elems);
  if (info->type == core::GgmlType::kF32) {
    std::memcpy(host.data(), info->data, elems * sizeof(float));
  } else if (info->type == core::GgmlType::kF16) {
    const auto* h = static_cast<const __half*>(info->data);
    for (std::uint64_t i = 0; i < elems; ++i) host[i] = __half2float(h[i]);
  } else {
    if (error) *error = std::string("mmproj tensor ") + name + " has unsupported type";
    return false;
  }
  T* dev = nullptr;
  if (hipMalloc(&dev, elems * sizeof(T)) != hipSuccess) {
    if (error) *error = std::string("mmproj alloc failed for ") + name;
    return false;
  }
  if constexpr (std::is_same_v<T, float>) {
    if (hipMemcpy(dev, host.data(), elems * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(dev);
      if (error) *error = std::string("mmproj upload failed for ") + name;
      return false;
    }
  } else {
    std::vector<__half> half(elems);
    for (std::uint64_t i = 0; i < elems; ++i) half[i] = __float2half(host[i]);
    if (hipMemcpy(dev, half.data(), elems * sizeof(__half), hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipFree(dev);
      if (error) *error = std::string("mmproj upload failed for ") + name;
      return false;
    }
  }
  out = dev;
  if (count) *count = elems;
  return true;
}

}  // namespace

std::unique_ptr<Gemma4Vision> Gemma4Vision::Load(
    const std::string& mmproj_path, std::uint32_t hidden_size,
    std::string* error) {
  auto reader = core::GgufReader::OpenFile(mmproj_path, error);
  if (!reader) return nullptr;
  auto self = std::unique_ptr<Gemma4Vision>(new Gemma4Vision());
  self->hidden_ = hidden_size;
  self->impl_ = std::make_unique<Impl>();
  auto& im = *self->impl_;
  bool ok = true;
  ok &= UploadTensor<__half>(*reader, "v.patch_embd.weight", kPatchDim, im.patch_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_embd.bias", hidden_size, im.patch_bias, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.1.weight", kPatchDim, im.norm1_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.1.bias", kPatchDim, im.norm1_b, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.2.weight", hidden_size, im.norm2_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.2.bias", hidden_size, im.norm2_b, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.3.weight", hidden_size, im.norm3_w, nullptr, error);
  ok &= UploadTensor<float>(*reader, "v.patch_norm.3.bias", hidden_size, im.norm3_b, nullptr, error);
  std::size_t pos_count = 0;
  ok &= UploadTensor<float>(*reader, "v.position_embd.weight", hidden_size, im.pos, &pos_count, error);
  ok &= UploadTensor<__half>(*reader, "mm.input_projection.weight", hidden_size, im.mm_proj, nullptr, error);
  if (!ok) return nullptr;
  if (pos_count != static_cast<std::size_t>(hidden_size) * 2240) {
    if (error) *error = "mmproj position embedding has unexpected size";
    return nullptr;
  }
  if (hipMalloc(&im.ones, hidden_size * sizeof(float)) != hipSuccess) {
    if (error) *error = "mmproj ones alloc failed";
    return nullptr;
  }
  std::vector<float> ones(hidden_size, 1.0F);
  if (hipMemcpy(im.ones, ones.data(), hidden_size * sizeof(float),
                hipMemcpyHostToDevice) != hipSuccess) {
    if (error) *error = "mmproj ones upload failed";
    return nullptr;
  }
  return self;
}

Gemma4Vision::~Gemma4Vision() = default;

EncodedVision Gemma4Vision::Encode(const core::Image& image,
                                   std::string* error) const {
  EncodedVision out;
  std::lock_guard lock(impl_->mutex);
  auto& im = *impl_;
  std::uint32_t gw = 0, gh = 0;
  GridForImage(image.width, image.height, &gw, &gh);
  const std::size_t n = static_cast<std::size_t>(gw) * gh;
  const std::uint32_t hidden = hidden_;
  std::vector<float> patches = ResizeToPatches(image, gw, gh);

  auto grow = [&](auto*& ptr, std::size_t& cap, std::size_t need) -> bool {
    if (cap >= need) return true;
    if (ptr) (void)hipFree(ptr);
    ptr = nullptr;
    cap = 0;
    if (hipMalloc(&ptr, need * sizeof(*ptr)) != hipSuccess) return false;
    cap = need;
    return true;
  };
  if (!grow(im.patches, im.patches_cap, n * kPatchDim) ||
      !grow(im.buf, im.buf_cap, n * hidden) ||
      !grow(im.buf16, im.buf16_cap, n * std::max<std::uint32_t>(hidden, kPatchDim))) {
    if (error) *error = "gemma4 vision scratch alloc failed";
    return out;
  }
  hipStream_t stream = 0;
  if (hipMemcpyAsync(im.patches, patches.data(), n * kPatchDim * sizeof(float),
                     hipMemcpyHostToDevice, stream) != hipSuccess) {
    if (error) *error = "gemma4 vision patch upload failed";
    return out;
  }
  const auto n32 = static_cast<std::uint32_t>(n);
  // LayerNorm1 over the flattened patch (6912), in place on im.patches.
  hipLaunchKernelGGL(LayerNormKernel, dim3(n32), dim3(256), 0, stream,
                     im.patches, im.norm1_w, im.norm1_b, im.patches, kPatchDim, kLnEps);
  kernels::F32ToF16(im.patches, im.buf16, n * kPatchDim, stream);
  if (kernels::F16GemmStatus(im.patch_w, im.buf16, im.buf, n32, hidden, kPatchDim, stream) !=
      HIPBLAS_STATUS_SUCCESS) {
    if (error) *error = "gemma4 vision patch GEMM failed";
    return out;
  }
  hipLaunchKernelGGL(BiasAddKernel, dim3(256), dim3(256), 0, stream, im.buf,
                     im.patch_bias, hidden, n * hidden);
  // LayerNorm2, position add, LayerNorm3 (all in place on im.buf).
  hipLaunchKernelGGL(LayerNormKernel, dim3(n32), dim3(256), 0, stream, im.buf,
                     im.norm2_w, im.norm2_b, im.buf, hidden, kLnEps);
  hipLaunchKernelGGL(AddPosKernel, dim3(n32), dim3(256), 0, stream, im.buf,
                     im.pos, hidden, gw, 1120u);
  hipLaunchKernelGGL(LayerNormKernel, dim3(n32), dim3(256), 0, stream, im.buf,
                     im.norm3_w, im.norm3_b, im.buf, hidden, kLnEps);
  // RMSNorm (pre-projection norm of the unified multimodal embedder).
  kernels::RmsNorm(im.buf, im.ones, im.buf, n32, hidden, kRmsEps, stream);
  kernels::F32ToF16(im.buf, im.buf16, n * hidden, stream);
  if (kernels::F16GemmStatus(im.mm_proj, im.buf16, im.buf, n32, hidden, hidden, stream) !=
      HIPBLAS_STATUS_SUCCESS) {
    if (error) *error = "gemma4 vision projection GEMM failed";
    return out;
  }
  if (hipStreamSynchronize(stream) != hipSuccess) {
    if (error) *error = "gemma4 vision encode sync failed";
    return out;
  }
  out.embeds.resize(n * hidden);
  if (hipMemcpy(out.embeds.data(), im.buf, n * hidden * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error) *error = "gemma4 vision embedding download failed";
    out.embeds.clear();
    return out;
  }
  out.grid_w = gw;
  out.grid_h = gh;
  return out;
}

}  // namespace mbufo::models::gemma4
