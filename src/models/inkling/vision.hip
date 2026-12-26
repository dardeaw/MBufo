#include "src/models/inkling/vision.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#include "src/core/compute/attention/flash_f16_dense.hpp"
#include "src/core/compute/gemm/hipblaslt_runner.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/pinned_copy.hpp"

namespace mbufo::models::inkling {
namespace {

inline bool CheckHip(hipError_t err, std::string* msg, const char* what) {
  if (err == hipSuccess) return true;
  if (msg != nullptr) {
    *msg = std::string("inkling-vision: ") + what + ": " +
           hipGetErrorString(err);
  }
  return false;
}

// Row 0 is the class token, row 1 + p is patch p in raster order. The learned
// position table is resampled to the patch grid (bilinear, half-pixel centers).
__global__ void PatchEmbedPrependClsKernel(
    const float* __restrict__ img, const float* __restrict__ patch_w,
    const float* __restrict__ cls_emb, const float* __restrict__ cls_pos,
    const float* __restrict__ pos_emb, float* __restrict__ out,
    std::uint32_t grid_w, std::uint32_t grid_h) {
  constexpr std::uint32_t kP = VisionEncoder::kPatchSize;
  constexpr std::uint32_t kSide = VisionEncoder::kPosGrid;
  const std::uint32_t tok = blockIdx.x;
  if (tok == 0) {
    for (std::uint32_t c = threadIdx.x; c < VisionEncoder::kHidden;
         c += blockDim.x) {
      out[c] = cls_emb[c] + cls_pos[c];
    }
    return;
  }
  const std::uint32_t p = tok - 1U;
  const std::uint32_t py = p / grid_w;
  const std::uint32_t px = p % grid_w;
  const auto tap = [](std::uint32_t at, std::uint32_t n, std::uint32_t* i0,
                      std::uint32_t* i1, float* f) {
    const float s = (static_cast<float>(at) + 0.5F) *
                        static_cast<float>(kSide) / static_cast<float>(n) -
                    0.5F;
    const float lo = floorf(s);
    *f = s - lo;
    const int i = static_cast<int>(lo);
    const int last = static_cast<int>(kSide) - 1;
    *i0 = static_cast<std::uint32_t>(i < 0 ? 0 : (i > last ? last : i));
    *i1 = static_cast<std::uint32_t>(i + 1 > last ? last : i + 1);
  };
  std::uint32_t r0, r1, c0, c1;
  float fy, fx;
  tap(py, grid_h, &r0, &r1, &fy);
  tap(px, grid_w, &c0, &c1, &fx);
  const auto pos = [&](std::uint32_t r, std::uint32_t c) {
    return pos_emb +
           static_cast<std::size_t>(r * kSide + c) * VisionEncoder::kHidden;
  };
  const float *p00 = pos(r0, c0), *p01 = pos(r0, c1), *p10 = pos(r1, c0),
              *p11 = pos(r1, c1);
  const float* cell =
      img + (static_cast<std::size_t>(py) * kP * grid_w + px) * kP * 3U;
  for (std::uint32_t c = threadIdx.x; c < VisionEncoder::kHidden;
       c += blockDim.x) {
    float acc = (p00[c] * (1.0F - fx) + p01[c] * fx) * (1.0F - fy) +
                (p10[c] * (1.0F - fx) + p11[c] * fx) * fy;
    // Conv weight layout: [out][channel][ky][kx].
    const float* wc = patch_w + static_cast<std::size_t>(c) * (3U * kP * kP);
    for (std::uint32_t ch = 0; ch < 3U; ++ch) {
      const float* wch = wc + ch * (kP * kP);
      for (std::uint32_t ky = 0; ky < kP; ++ky) {
        const float* img_row =
            cell + static_cast<std::size_t>(ky) * grid_w * kP * 3U;
        for (std::uint32_t kx = 0; kx < kP; ++kx) {
          acc += img_row[kx * 3U + ch] * wch[ky * kP + kx];
        }
      }
    }
    out[static_cast<std::size_t>(tok) * VisionEncoder::kHidden + c] = acc;
  }
}

template <typename OutT>
__global__ void LayerNormKernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b,
                                OutT* __restrict__ out,
                                std::uint32_t dim, float eps) {
  const std::uint32_t row = blockIdx.x;
  const float* xr = x + static_cast<std::size_t>(row) * dim;
  OutT* yr = out + static_cast<std::size_t>(row) * dim;
  float sum = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) sum += xr[i];
  for (int off = 16; off > 0; off /= 2) sum += __shfl_xor(sum, off);
  __shared__ float sm[8];
  const std::uint32_t wave = threadIdx.x >> 5;
  const std::uint32_t lane = threadIdx.x & 31U;
  if (lane == 0U) sm[wave] = sum;
  __syncthreads();
  if (threadIdx.x == 0U) {
    float t = 0.0F;
    for (int i = 0; i < 8; ++i) t += sm[i];
    sm[0] = t / static_cast<float>(dim);
  }
  __syncthreads();
  const float mean = sm[0];
  float var = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    var += d * d;
  }
  for (int off = 16; off > 0; off /= 2) var += __shfl_xor(var, off);
  if (lane == 0U) sm[wave] = var;
  __syncthreads();
  if (threadIdx.x == 0U) {
    float t = 0.0F;
    for (int i = 0; i < 8; ++i) t += sm[i];
    sm[0] = rsqrtf(t / static_cast<float>(dim) + eps);
  }
  __syncthreads();
  const float inv = sm[0];
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = (xr[i] - mean) * inv * w[i] + b[i];
    if constexpr (std::is_same_v<OutT, __hip_bfloat16>) {
      yr[i] = __float2bfloat16(v);
    } else {
      yr[i] = v;
    }
  }
}

__global__ void AddBiasKernel(float* __restrict__ x,
                              const float* __restrict__ b, std::uint32_t rows,
                              std::uint32_t dim) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < rows && c < dim) x[static_cast<std::size_t>(r) * dim + c] += b[c];
}

// [n][heads * 64] -> [heads][n][64], optionally with the axial 2-D RoPE: the
// first half of a head rotates by the column, the second by the row, in
// adjacent pairs. Patches count from 1; the class token sits at (0, 0).
__global__ void TileHeadsKernel(const float* __restrict__ x,
                                float* __restrict__ out, std::uint32_t n,
                                std::uint32_t grid_w, bool rotate) {
  constexpr std::uint32_t kD = VisionEncoder::kHeadDim;
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t pair = threadIdx.x;  // 0..31
  const float* in = x + static_cast<std::size_t>(tok) * VisionEncoder::kHidden +
                    head * kD + 2U * pair;
  float* dst = out + (static_cast<std::size_t>(head) * n + tok) * kD + 2U * pair;
  const float a = in[0];
  const float b = in[1];
  if (!rotate || tok == 0U) {
    dst[0] = a;
    dst[1] = b;
    return;
  }
  const std::uint32_t j = pair % (kD / 4U);
  const std::uint32_t at =
      pair < kD / 4U ? (tok - 1U) % grid_w : (tok - 1U) / grid_w;
  const float freq = powf(10000.0F, -2.0F * static_cast<float>(j) /
                                        static_cast<float>(kD / 2U));
  float s, c;
  sincosf(static_cast<float>(at + 1U) * freq, &s, &c);
  dst[0] = a * c - b * s;
  dst[1] = b * c + a * s;
}

__global__ void UntileHeadsKernel(const float* __restrict__ x,
                                  __hip_bfloat16* __restrict__ out,
                                  std::uint32_t n) {
  constexpr std::uint32_t kD = VisionEncoder::kHeadDim;
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t d = threadIdx.x;
  out[static_cast<std::size_t>(tok) * VisionEncoder::kHidden + head * kD + d] =
      __float2bfloat16(x[(static_cast<std::size_t>(head) * n + tok) * kD + d]);
}

__global__ void LayerScaleAddKernel(float* __restrict__ x,
                                    const float* __restrict__ y,
                                    const float* __restrict__ ls,
                                    std::uint32_t rows, std::uint32_t dim) {
  const std::uint32_t r = blockIdx.x;
  const std::uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
  if (r < rows && c < dim) {
    const std::size_t off = static_cast<std::size_t>(r) * dim + c;
    x[off] += y[off] * ls[c];
  }
}

__global__ void GeluF32ToBf16Kernel(const float* __restrict__ x,
                                    __hip_bfloat16* __restrict__ out,
                                    std::size_t total) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < total) {
    const float v = x[i];
    const float g = 0.5F * v * (1.0F + erff(v * 0.7071067811865475F));
    out[i] = __float2bfloat16(g);
  }
}

__global__ void SpatialMerge2x2ToBf16Kernel(const float* __restrict__ x,
                                            __hip_bfloat16* __restrict__ out,
                                            std::uint32_t cols) {
  // Drops the class token and joins each 2x2 patch cell, row-major.
  const std::uint32_t m_idx = blockIdx.x;
  const std::uint32_t my = m_idx / cols;
  const std::uint32_t mx = m_idx % cols;
  for (std::uint32_t c = threadIdx.x; c < VisionEncoder::kMergeDim;
       c += blockDim.x) {
    const std::uint32_t sub = c / VisionEncoder::kHidden;  // 0..3
    const std::uint32_t ch = c % VisionEncoder::kHidden;
    const std::uint32_t sy = my * 2U + (sub >> 1);
    const std::uint32_t sx = mx * 2U + (sub & 1U);
    const std::uint32_t src_tok = 1U + sy * cols * 2U + sx;
    out[static_cast<std::size_t>(m_idx) * VisionEncoder::kMergeDim + c] =
        __float2bfloat16(
            x[static_cast<std::size_t>(src_tok) * VisionEncoder::kHidden + ch]);
  }
}

}  // namespace

struct VisionEncoder::Impl {
  struct Block {
    const float* ln1_w{nullptr};
    const float* ln1_b{nullptr};
    const float* ln2_w{nullptr};
    const float* ln2_b{nullptr};
    const float* ls1_w{nullptr};
    const float* ls2_w{nullptr};
    const void* attn_q_w{nullptr};
    const float* attn_q_b{nullptr};
    const void* attn_k_w{nullptr};
    const float* attn_k_b{nullptr};
    const void* attn_v_w{nullptr};
    const float* attn_v_b{nullptr};
    const void* attn_out_w{nullptr};
    const float* attn_out_b{nullptr};
    const void* ffn_up_w{nullptr};
    const float* ffn_up_b{nullptr};
    const void* ffn_down_w{nullptr};
    const float* ffn_down_b{nullptr};
  };

  std::unique_ptr<core::GgufReader> reader;
  hipStream_t stream{nullptr};
  std::unique_ptr<core::compute::gemm::HipBlasLtRunner> blaslt;
  std::vector<void*> device_allocs;
  std::mutex mu;

  const float* patch_w{nullptr};
  const float* cls_emb{nullptr};
  const float* cls_pos{nullptr};
  const float* pos_emb{nullptr};
  const float* pre_ln_w{nullptr};
  const float* pre_ln_b{nullptr};
  const void* mm1_w{nullptr};
  const void* mm2_w{nullptr};
  std::vector<Block> blocks;
  float ln_eps{1e-5F};

  ~Impl() {
    for (void* p : device_allocs) {
      if (p != nullptr) (void)hipFree(p);
    }
  }
};

VisionEncoder::~VisionEncoder() = default;

std::unique_ptr<VisionEncoder> VisionEncoder::Load(
    const std::string& mmproj_path, std::uint32_t proj_dim,
    hipStream_t stream, std::string* error_msg) {
  auto reader = core::GgufReader::OpenFile(mmproj_path, error_msg);
  if (!reader) return nullptr;
  if (reader->GetMetadataString("clip.vision.projector_type") != "inkling2v") {
    if (error_msg != nullptr) {
      *error_msg = "inkling-vision: unsupported clip.vision.projector_type";
    }
    return nullptr;
  }
  const std::uint32_t file_proj =
      reader->GetMetadataUint32("clip.vision.projection_dim").value_or(0);
  if (file_proj != proj_dim) {
    if (error_msg != nullptr) {
      *error_msg = "inkling-vision: projection_dim mismatch";
    }
    return nullptr;
  }

  auto enc = std::unique_ptr<VisionEncoder>(new VisionEncoder());
  enc->proj_dim_ = proj_dim;
  enc->impl_ = std::make_unique<Impl>();
  auto& im = *enc->impl_;
  im.reader = std::move(reader);
  im.stream = stream;
  im.ln_eps = im.reader->GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon")
                  .value_or(1e-5F);
  im.blaslt = core::compute::gemm::HipBlasLtRunner::Create(stream, error_msg);
  if (!im.blaslt) return nullptr;

  auto upload = [&](const std::string& name, const void** out_ptr,
                    core::GgmlType expect_type) -> bool {
    const auto* t = im.reader->FindTensor(name);
    if (t == nullptr || t->type != expect_type) {
      if (error_msg != nullptr) {
        *error_msg = "inkling-vision: missing/bad tensor " + name;
      }
      return false;
    }
    const std::size_t bytes =
        t->ElementCount() * (expect_type == core::GgmlType::kF32 ? 4ULL : 2ULL);
    void* dev = nullptr;
    if (!CheckHip(hipMalloc(&dev, bytes), error_msg, name.c_str()) ||
        !CheckHip(hip::UploadHostBytes(dev, t->data, bytes),
                  error_msg, name.c_str())) {
      if (dev != nullptr) (void)hipFree(dev);
      return false;
    }
    im.device_allocs.push_back(dev);
    enc->resident_bytes_ += bytes;
    *out_ptr = dev;
    return true;
  };
  auto upload_f32 = [&](const std::string& n, const float** p) {
    return upload(n, reinterpret_cast<const void**>(p), core::GgmlType::kF32);
  };
  auto upload_bf16 = [&](const std::string& n, const void** p) {
    return upload(n, p, core::GgmlType::kBF16);
  };

  if (!upload_f32("v.patch_embd.weight", &im.patch_w) ||
      !upload_f32("v.class_embd", &im.cls_emb) ||
      !upload_f32("v.class_position_embd.weight", &im.cls_pos) ||
      !upload_f32("v.position_embd.weight", &im.pos_emb) ||
      !upload_f32("v.pre_ln.weight", &im.pre_ln_w) ||
      !upload_f32("v.pre_ln.bias", &im.pre_ln_b) ||
      !upload_bf16("mm.1.weight", &im.mm1_w) ||
      !upload_bf16("mm.2.weight", &im.mm2_w)) {
    return nullptr;
  }

  im.blocks.resize(kBlocks);
  for (std::uint32_t i = 0; i < kBlocks; ++i) {
    const std::string p = "v.blk." + std::to_string(i) + ".";
    auto& b = im.blocks[i];
    if (!upload_f32(p + "ln1.weight", &b.ln1_w) ||
        !upload_f32(p + "ln1.bias", &b.ln1_b) ||
        !upload_f32(p + "ln2.weight", &b.ln2_w) ||
        !upload_f32(p + "ln2.bias", &b.ln2_b) ||
        !upload_f32(p + "ls1.weight", &b.ls1_w) ||
        !upload_f32(p + "ls2.weight", &b.ls2_w) ||
        !upload_bf16(p + "attn_q.weight", &b.attn_q_w) ||
        !upload_f32(p + "attn_q.bias", &b.attn_q_b) ||
        !upload_bf16(p + "attn_k.weight", &b.attn_k_w) ||
        !upload_f32(p + "attn_k.bias", &b.attn_k_b) ||
        !upload_bf16(p + "attn_v.weight", &b.attn_v_w) ||
        !upload_f32(p + "attn_v.bias", &b.attn_v_b) ||
        !upload_bf16(p + "attn_out.weight", &b.attn_out_w) ||
        !upload_f32(p + "attn_out.bias", &b.attn_out_b) ||
        !upload_bf16(p + "ffn_up.weight", &b.ffn_up_w) ||
        !upload_f32(p + "ffn_up.bias", &b.ffn_up_b) ||
        !upload_bf16(p + "ffn_down.weight", &b.ffn_down_w) ||
        !upload_f32(p + "ffn_down.bias", &b.ffn_down_b)) {
      return nullptr;
    }
  }

  im.reader.reset();
  return enc;
}

bool VisionEncoder::Encode(const core::Image& image,
                           std::vector<float>* out_host,
                           std::string* error_msg) {
  if (image.width == 0 || image.height == 0 ||
      image.pixels.size() !=
          static_cast<std::size_t>(image.width) * image.height * 3U) {
    if (error_msg != nullptr) *error_msg = "inkling-vision: invalid input image";
    return false;
  }
  const Grid grid = GridFor(image.width, image.height);
  const std::uint32_t img_w = grid.cols * kCell;
  const std::uint32_t img_h = grid.rows * kCell;
  const std::uint32_t grid_w = grid.cols * 2U;
  const std::uint32_t grid_h = grid.rows * 2U;
  const std::uint32_t seq = grid_w * grid_h + 1U;
  const std::uint32_t merged = grid.Tokens();
  // GEMMs run on whole blocks of rows, so image sizes share compiled kernels.
  const std::uint32_t rows = (seq + 255U) / 256U * 256U;

  // (p / 255 - 0.5) / 0.5; the padding is -1 on the 0..255 scale.
  std::vector<float> host_img(static_cast<std::size_t>(img_w) * img_h * 3U,
                              -1.0F / 127.5F - 1.0F);
  const auto at = [&](std::uint32_t y, std::uint32_t x, std::uint32_t c) {
    return static_cast<float>(
        image.pixels[(static_cast<std::size_t>(y) * image.width + x) * 3U + c]);
  };
  const bool resize =
      grid.width != image.width || grid.height != image.height;
  const float scale_y =
      static_cast<float>(image.height) / static_cast<float>(grid.height);
  const float scale_x =
      static_cast<float>(image.width) / static_cast<float>(grid.width);
  for (std::uint32_t y = 0; y < grid.height; ++y) {
    float* row = host_img.data() + static_cast<std::size_t>(y) * img_w * 3U;
    if (!resize) {
      for (std::uint32_t x = 0; x < grid.width; ++x)
        for (std::uint32_t c = 0; c < 3U; ++c)
          row[x * 3U + c] = at(y, x, c) / 127.5F - 1.0F;
      continue;
    }
    const float sy = std::clamp((static_cast<float>(y) + 0.5F) * scale_y - 0.5F,
                                0.0F, static_cast<float>(image.height - 1U));
    const auto y0 = static_cast<std::uint32_t>(sy);
    const std::uint32_t y1 = std::min(y0 + 1U, image.height - 1U);
    const float fy = sy - static_cast<float>(y0);
    for (std::uint32_t x = 0; x < grid.width; ++x) {
      const float sx =
          std::clamp((static_cast<float>(x) + 0.5F) * scale_x - 0.5F, 0.0F,
                     static_cast<float>(image.width - 1U));
      const auto x0 = static_cast<std::uint32_t>(sx);
      const std::uint32_t x1 = std::min(x0 + 1U, image.width - 1U);
      const float fx = sx - static_cast<float>(x0);
      for (std::uint32_t c = 0; c < 3U; ++c) {
        const float v =
            (at(y0, x0, c) * (1.0F - fx) + at(y0, x1, c) * fx) * (1.0F - fy) +
            (at(y1, x0, c) * (1.0F - fx) + at(y1, x1, c) * fx) * fy;
        row[x * 3U + c] = v / 127.5F - 1.0F;
      }
    }
  }

  std::lock_guard<std::mutex> lock(impl_->mu);
  auto& im = *impl_;
  struct Scratch {
    std::vector<void*> blocks;
    hipStream_t stream;
    ~Scratch() {
      if (!blocks.empty())
        (void)hipStreamSynchronize(stream);
      for (void* p : blocks)
        (void)hipFree(p);
    }
  } scratch{{}, im.stream};
  const auto alloc = [&](auto** ptr, std::size_t count) {
    void* p = nullptr;
    if (!CheckHip(hipMalloc(&p, count * sizeof(**ptr)), error_msg, "scratch"))
      return false;
    scratch.blocks.push_back(p);
    *ptr = reinterpret_cast<std::remove_reference_t<decltype(*ptr)>>(p);
    return true;
  };
  float *d_img = nullptr, *d_x = nullptr, *d_q = nullptr, *d_k = nullptr,
        *d_v = nullptr, *d_tmp = nullptr, *d_out = nullptr;
  __hip_bfloat16* d_h16 = nullptr;
  const std::size_t hidden = static_cast<std::size_t>(rows) * kHidden;
  if (!alloc(&d_img, host_img.size()) || !alloc(&d_x, hidden) ||
      !alloc(&d_q, hidden) || !alloc(&d_k, hidden) || !alloc(&d_v, hidden) ||
      !alloc(&d_tmp, hidden * 4U) || !alloc(&d_h16, hidden * 4U) ||
      !alloc(&d_out, static_cast<std::size_t>(rows) * proj_dim_))
    return false;
  hip::PinnedCopier copier(im.stream);
  if (!CheckHip(copier.ToDevice(d_img, host_img.data(),
                                host_img.size() * sizeof(float)),
                error_msg, "copy img"))
    return false;

  hipLaunchKernelGGL(PatchEmbedPrependClsKernel, dim3(seq), dim3(256), 0,
                     im.stream, d_img, im.patch_w, im.cls_emb, im.cls_pos,
                     im.pos_emb, d_x, grid_w, grid_h);
  hipLaunchKernelGGL((LayerNormKernel<float>), dim3(seq), dim3(256), 0,
                     im.stream, d_x, im.pre_ln_w, im.pre_ln_b, d_x, kHidden,
                     im.ln_eps);

  // One projection with its bias: d_h16 [rows, in] -> out [rows, dim].
  const auto linear = [&](const void* w, const float* bias, float* out,
                          std::uint32_t dim, std::uint32_t in) {
    if (!im.blaslt->LibraryGemm(w, d_h16, out, HIP_R_16BF,
                                static_cast<int>(dim), static_cast<int>(rows),
                                static_cast<int>(in), error_msg))
      return false;
    hipLaunchKernelGGL(AddBiasKernel, dim3(seq, dim / 256U), dim3(256), 0,
                       im.stream, out, bias, seq, dim);
    return true;
  };
  const auto tile = [&](const float* in, float* out, bool rotate) {
    hipLaunchKernelGGL(TileHeadsKernel, dim3(seq, kHeads), dim3(kHeadDim / 2U),
                       0, im.stream, in, out, seq, grid_w, rotate);
  };
  for (const auto& b : im.blocks) {
    hipLaunchKernelGGL((LayerNormKernel<__hip_bfloat16>), dim3(seq), dim3(256),
                       0, im.stream, d_x, b.ln1_w, b.ln1_b, d_h16, kHidden,
                       im.ln_eps);
    if (!linear(b.attn_q_w, b.attn_q_b, d_tmp, kHidden, kHidden) ||
        !linear(b.attn_k_w, b.attn_k_b, d_tmp + hidden, kHidden, kHidden) ||
        !linear(b.attn_v_w, b.attn_v_b, d_tmp + 2U * hidden, kHidden, kHidden))
      return false;
    tile(d_tmp, d_q, true);
    tile(d_tmp + hidden, d_k, true);
    tile(d_tmp + 2U * hidden, d_v, false);
    if (!core::compute::flash_f16::FlashF16DenseMha(
            d_q, d_k, d_v, d_tmp, seq, kHeads, kHeadDim, 0.125F, im.stream)) {
      if (error_msg != nullptr) *error_msg = "inkling-vision: attention refused";
      return false;
    }
    hipLaunchKernelGGL(UntileHeadsKernel, dim3(seq, kHeads), dim3(kHeadDim), 0,
                       im.stream, d_tmp, d_h16, seq);
    if (!linear(b.attn_out_w, b.attn_out_b, d_tmp, kHidden, kHidden))
      return false;
    hipLaunchKernelGGL(LayerScaleAddKernel, dim3(seq, kHidden / 256U),
                       dim3(256), 0, im.stream, d_x, d_tmp, b.ls1_w, seq,
                       kHidden);

    hipLaunchKernelGGL((LayerNormKernel<__hip_bfloat16>), dim3(seq), dim3(256),
                       0, im.stream, d_x, b.ln2_w, b.ln2_b, d_h16, kHidden,
                       im.ln_eps);
    if (!linear(b.ffn_up_w, b.ffn_up_b, d_tmp, kFfn, kHidden))
      return false;
    const std::size_t ffn = static_cast<std::size_t>(seq) * kFfn;
    hipLaunchKernelGGL(GeluF32ToBf16Kernel,
                       dim3(static_cast<std::uint32_t>((ffn + 255U) / 256U)),
                       dim3(256), 0, im.stream, d_tmp, d_h16, ffn);
    if (!linear(b.ffn_down_w, b.ffn_down_b, d_tmp, kHidden, kFfn))
      return false;
    hipLaunchKernelGGL(LayerScaleAddKernel, dim3(seq, kHidden / 256U),
                       dim3(256), 0, im.stream, d_x, d_tmp, b.ls2_w, seq,
                       kHidden);
  }

  hipLaunchKernelGGL(SpatialMerge2x2ToBf16Kernel, dim3(merged), dim3(256), 0,
                     im.stream, d_x, d_h16, grid.cols);
  const int merged_rows = static_cast<int>((merged + 63U) / 64U * 64U);
  if (!im.blaslt->LibraryGemm(im.mm1_w, d_h16, d_tmp, HIP_R_16BF, kMergeDim,
                              merged_rows, kMergeDim, error_msg))
    return false;
  const std::size_t mid = static_cast<std::size_t>(merged) * kMergeDim;
  hipLaunchKernelGGL(GeluF32ToBf16Kernel,
                     dim3(static_cast<std::uint32_t>((mid + 255U) / 256U)),
                     dim3(256), 0, im.stream, d_tmp, d_h16, mid);
  if (!im.blaslt->LibraryGemm(im.mm2_w, d_h16, d_out, HIP_R_16BF,
                              static_cast<int>(proj_dim_), merged_rows,
                              kMergeDim, error_msg))
    return false;

  out_host->resize(static_cast<std::size_t>(merged) * proj_dim_);
  return CheckHip(copier.ToHost(out_host->data(), d_out,
                                out_host->size() * sizeof(float)),
                  error_msg, "copy out");
}

}  // namespace mbufo::models::inkling
