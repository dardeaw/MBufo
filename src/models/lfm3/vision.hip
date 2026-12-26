// LFM3-VL vision encoder (GPU): mmproj GGUF -> merged-grid features.
// Pipeline mirrors the validated NPU host reference exactly:
//   patchify (merge-block order [block, in-block, C, T, Ph, Pw], T duplicated)
//   -> emb RMSNorm -> 14 mixed layers (attention: per-head RMSNorm + axial
//      RoPE + bidirectional softmax; conv: in_proj -> B*x -> rasterize ->
//      depthwise 3x3 -> demerge -> C*conv -> out_proj) -> FFN (no sandwich)
//   -> projector LayerNorm -> merge 2x2 -> linear1 -> GELU(exact) -> linear2.
// Weights mirror BF16->F16 at load; GEMMs ride DenseF16Gemm.
#include "src/models/lfm3/vision.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/models/lfm3/kernels/kernels.hpp"
#include "src/models/llama/kernels/kernels.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace mbufo::models::lfm3 {
namespace {

bool Check(hipError_t err, std::string* error_msg, const char* what) {
  if (err == hipSuccess)
    return true;
  if (error_msg != nullptr && error_msg->empty())
    *error_msg = std::string("lfm3 vision HIP failure in ") + what;
  return false;
}

struct Tensor {
  void* dev{nullptr};
  std::size_t bytes{0};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};
  std::uint64_t rows{1};
  [[nodiscard]] std::size_t RowBytes() const noexcept {
    return static_cast<std::size_t>(cols) * (type == core::GgmlType::kF32 ? 4 : 2);
  }
};

struct Layer {
  bool is_attention{false};
  bool has_post_norms{false};  // vision layers: sandwich-free (validated)
  Tensor ln1, ln2;
  // attention
  Tensor attn_q, attn_k, attn_v, attn_o, attn_qn, attn_kn;
  // conv
  Tensor conv_in, spatial, conv_out;
  // ffn
  Tensor ffn_gate, ffn_up, ffn_down;
};

constexpr std::uint32_t kVH = 1024;
constexpr std::uint32_t kFFN = 2560;
constexpr std::uint32_t kNH = 16;
constexpr std::uint32_t kNKV = 8;
constexpr std::uint32_t kHD = 64;
constexpr float kEps = 1e-5F;
constexpr float kProjEps = 1e-6F;

// ---------------------------------------------------------------------------
// Small kernels
// ---------------------------------------------------------------------------
__global__ void AxialRopeKernel(float* __restrict__ x,
                                const float* __restrict__ rcos,
                                const float* __restrict__ rsin,
                                std::uint32_t n_tokens, std::uint32_t vecs,
                                std::uint32_t hd) {
  const std::uint32_t row = blockIdx.x;
  const std::uint32_t v = blockIdx.y;
  const std::uint32_t half = hd / 2;
  float* vec = x + (static_cast<std::size_t>(row) * vecs + v) * hd;
  const float* cs = rcos + static_cast<std::size_t>(row) * hd;
  const float* sn = rsin + static_cast<std::size_t>(row) * hd;
  for (std::uint32_t i = threadIdx.x; i < half; i += blockDim.x) {
    const float a = vec[i];
    const float b = vec[i + half];
    vec[i] = a * cs[i] - b * sn[i];
    vec[i + half] = b * cs[i + half] + a * sn[i + half];
  }
}

__global__ void GateBxKernel(const float* __restrict__ bcx,
                             float* __restrict__ out, std::uint32_t n,
                             std::uint32_t hidden) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i >= static_cast<std::size_t>(n) * hidden) return;
  const std::size_t row = i / hidden;
  const std::uint32_t c = static_cast<std::uint32_t>(i % hidden);
  const float* r = bcx + row * 3 * hidden;
  out[i] = r[c] * r[2 * hidden + c];
}

__global__ void GateCKernel(const float* __restrict__ bcx,
                            const float* __restrict__ convd,
                            float* __restrict__ out, std::uint32_t n,
                            std::uint32_t hidden) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i >= static_cast<std::size_t>(n) * hidden) return;
  const std::size_t row = i / hidden;
  const std::uint32_t c = static_cast<std::uint32_t>(i % hidden);
  out[i] = bcx[row * 3 * hidden + hidden + c] * convd[i];
}

// Depthwise 3x3 on raster grid [GH, GW, H]; weights packed [H, 9] row-major.
__global__ void SpatialConvKernel(const float* __restrict__ in,
                                  const float* __restrict__ w,
                                  float* __restrict__ out,
                                  std::uint32_t gh, std::uint32_t gw,
                                  std::uint32_t hidden) {
  const std::uint32_t gy = blockIdx.x;
  const std::uint32_t gx = blockIdx.y;
  const std::uint32_t c = threadIdx.x;
  if (c >= hidden) return;
  float acc = 0.0f;
  #pragma unroll
  for (int dy = -1; dy <= 1; ++dy) {
    for (int dx = -1; dx <= 1; ++dx) {
      const int yy = static_cast<int>(gy) + dy;
      const int xx = static_cast<int>(gx) + dx;
      if (yy < 0 || xx < 0 || yy >= static_cast<int>(gh) ||
          xx >= static_cast<int>(gw))
        continue;
      const std::size_t tap = static_cast<std::size_t>((dy + 1) * 3 + (dx + 1));
      acc += in[(static_cast<std::size_t>(yy) * gw + xx) * hidden + c] *
             w[static_cast<std::size_t>(c) * 9 + tap];
    }
  }
  out[(static_cast<std::size_t>(gy) * gw + gx) * hidden + c] = acc;
}

__global__ void LayerNormKernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b, float* __restrict__ out,
                                std::uint32_t dim) {
  const std::uint32_t row = blockIdx.x;
  __shared__ float red[256];
  float mean = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
    mean += x[static_cast<std::size_t>(row) * dim + i];
  red[threadIdx.x] = mean;
  __syncthreads();
  for (std::uint32_t s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float m = red[0] / dim;
  float var = 0.0f;
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = x[static_cast<std::size_t>(row) * dim + i] - m;
    var += d * d;
  }
  red[threadIdx.x] = var;
  __syncthreads();
  for (std::uint32_t s = 128; s > 0; s >>= 1) {
    if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
    __syncthreads();
  }
  const float inv = rsqrtf(red[0] / dim + kProjEps);
  for (std::uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const std::size_t idx = static_cast<std::size_t>(row) * dim + i;
    out[idx] = (x[idx] - m) * inv * w[i] + b[i];
  }
}

__global__ void BiasGeluKernel(float* __restrict__ x,
                               const float* __restrict__ bias,
                               std::size_t count, std::uint32_t width) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i >= count) return;
  const float v = x[i] + bias[i % width];
  x[i] = 0.5f * v * (1.0f + erff(v * 0.7071067811865476f));
}

__global__ void BiasKernel(float* __restrict__ x,
                           const float* __restrict__ bias, std::size_t count,
                           std::uint32_t width) {
  const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x +
                        threadIdx.x;
  if (i >= count) return;
  x[i] += bias[i % width];
}

// Bidirectional GQA attention over F32 q/k/v buffers (vision tower):
// q [N, NH, D], k/v [N, NKV, D]; one wavefront per (query token, head).
__global__ void VisionAttentionKernel(const float* __restrict__ q,
                                      const float* __restrict__ k,
                                      const float* __restrict__ v,
                                      float* __restrict__ out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t heads,
                                      std::uint32_t kv_heads,
                                      std::uint32_t d, float scale) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t lane = threadIdx.x;
  const std::uint32_t kvh = h / (heads / kv_heads);
  const float* qrow = q + (static_cast<std::size_t>(t) * heads + h) * d;
  float m = -1e30f;
  float l = 0.0f;
  float acc0 = 0.0f, acc1 = 0.0f;
  const std::uint32_t dpl = d / 32u;  // d == 64 -> 2
  for (std::uint32_t j = 0; j < n_tokens; ++j) {
    const float* krow = k + (static_cast<std::size_t>(j) * kv_heads + kvh) * d;
    float dot = 0.0f;
    if (lane * dpl < d) {
      for (std::uint32_t u = 0; u < dpl; ++u) {
        const std::uint32_t e = lane * dpl + u;
        dot += qrow[e] * krow[e];
      }
    }
    dot += __shfl_down_sync(0xffffffffull, dot, 16);
    dot += __shfl_down_sync(0xffffffffull, dot, 8);
    dot += __shfl_down_sync(0xffffffffull, dot, 4);
    dot += __shfl_down_sync(0xffffffffull, dot, 2);
    dot += __shfl_down_sync(0xffffffffull, dot, 1);
    const float full = __shfl_sync(0xffffffffull, dot, 0);
    const float score = full * scale;
    float m_new = m;
    if (lane == 0) m_new = m > score ? m : score;
    const float msh = __shfl_sync(0xffffffffull, m_new, 0);
    const float corr = (lane == 0 && m == -1e30f) ? 0.0f : expf(m - msh);
    const float wgt = expf(score - msh);
    if (lane * dpl < d) {
      const float* vrow =
          v + (static_cast<std::size_t>(j) * kv_heads + kvh) * d;
      const std::uint32_t e0 = lane * dpl;
      acc0 = acc0 * corr + wgt * vrow[e0];
      if (dpl > 1 && e0 + 1 < d) acc1 = acc1 * corr + wgt * vrow[e0 + 1];
      if (dpl > 2 && e0 + 2 < d) acc0 = acc0 * corr + wgt * vrow[e0 + 2];
    }
    m = msh;
    if (lane == 0) l = l * corr + wgt;
  }
  if (lane * dpl < d) {
    const float inv = 1.0f / __shfl_sync(0xffffffffull, l, 0);
    float* orow = out + (static_cast<std::size_t>(t) * heads + h) * d;
    const std::uint32_t e0 = lane * dpl;
    orow[e0] = acc0 * inv;
    if (dpl > 1 && e0 + 1 < d) orow[e0 + 1] = acc1 * inv;
  }
}

}  // namespace

struct VisionEncoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  hipStream_t stream{nullptr};
  std::vector<Layer> layers;
  Tensor patch_w0, patch_w1, emb_norm;
  Tensor proj_ln_w, proj_ln_b, proj1_w, proj1_b, proj2_w, proj2_b;
  std::vector<void*> owned;
  std::vector<std::uint32_t> layer_kinds;  // 0 conv, 1 attention

  ~Impl() {
    for (void* p : owned) (void)hipFree(p);
  }

  bool Mirror(Tensor& t, const core::GgufTensorInfo& info, std::string* error) {
    t.bytes = info.size_bytes;
    t.type = info.type;
    // llama [in, out] for every tensor in this artifact, patchifier
    // included ([768, hidden] gguf dims, HF-native payload rows).
    t.cols = info.dimensions.empty() ? 0 : info.dimensions[0];
    t.rows = info.dimensions.size() > 1 ? info.dimensions[1] : 1;
    if (!Check(hipMalloc(&t.dev, t.bytes), error, "vision weight alloc"))
      return false;
    if (!Check(hipMemcpy(t.dev, info.data, t.bytes, hipMemcpyHostToDevice),
               error, "vision weight copy"))
      return false;
    owned.push_back(t.dev);
    if (t.type == core::GgmlType::kBF16) {
      llama::kernels::ConvertBf16ToF16(static_cast<const std::uint16_t*>(t.dev),
                                       static_cast<__half*>(t.dev),
                                       t.bytes / 2, stream);
      t.type = core::GgmlType::kF16;
    } else if (t.type == core::GgmlType::kF32 && t.rows > 1 && t.cols > 0) {
      // Artifact stores matrices as F32; GEMM paths are F16-native. Narrow
      // matrices to a second buffer (norms/vectors stay F32). The spatial
      // conv tensor and is consumed as raw FP32 taps by its kernel, so
      // it keeps the F32 payload there.
      const bool is_spatial =
          info.name.find("spatial_conv") != std::string_view::npos;
      if (!is_spatial) {
        const std::size_t elems =
            static_cast<std::size_t>(t.rows) * static_cast<std::size_t>(t.cols);
        void* narrow = nullptr;
        if (!Check(hipMalloc(&narrow, elems * sizeof(__half)), error,
                   "vision f32->f16 alloc"))
          return false;
        llama::kernels::F32ToF16(static_cast<const float*>(t.dev),
                                 static_cast<__half*>(narrow), elems, stream);
        if (!Check(hipStreamSynchronize(stream), error,
                   "vision f32->f16 convert")) {
          (void)hipFree(narrow);
          return false;
        }
        (void)hipFree(t.dev);
        owned.back() = narrow;
        t.dev = narrow;
        t.bytes = elems * sizeof(__half);
        t.type = core::GgmlType::kF16;
      }
    }
    return true;
  }

  bool Get(Tensor& t, const std::string& name, std::string* error) {
    const auto* info = reader->FindTensor(name);
    if (info == nullptr) {
      if (error != nullptr) *error = "missing mmproj tensor " + name;
      return false;
    }
    return Mirror(t, *info, error);
  }

  void Gemm(const Tensor& w, const float* x, float* y, std::uint32_t n,
            std::uint32_t m, std::uint32_t k, __half* x16) {
    if (n <= 8) {
      core::compute::gemm::GemvBatched(w.dev, static_cast<int>(w.type),
                                       w.RowBytes(), k, x, y, n, m, 0.0F,
                                       stream);
      return;
    }
    llama::kernels::F32ToF16(x, x16, static_cast<std::size_t>(n) * k, stream);
    core::compute::gemm::UnquantizedF16Gemm(w.dev, x16, y, n, m, k, stream);
  }
};

VisionEncoder::~VisionEncoder() = default;

std::unique_ptr<VisionEncoder> VisionEncoder::Load(
    const std::string& mmproj_path, std::uint32_t proj_dim,
    hipStream_t stream, std::string* error_msg) {
  auto enc = std::unique_ptr<VisionEncoder>(new VisionEncoder());
  enc->proj_dim_ = proj_dim;
  enc->impl_ = std::make_unique<Impl>();
  auto& impl = *enc->impl_;
  impl.stream = stream;
  std::string error;
  impl.reader = core::GgufReader::OpenFile(mmproj_path, &error);
  if (!impl.reader) {
    if (error_msg != nullptr) *error_msg = "failed to open mmproj: " + error;
    return nullptr;
  }
  const auto& r = *impl.reader;
  auto U32 = [&](const char* key) -> std::uint32_t {
    return r.GetMetadataUint32(key).value_or(0);
  };
  if (r.GetMetadataString("general.architecture") != "clip" ||
      r.GetMetadataString("clip.projector_type") != "lfm3_merger" ||
      U32("clip.vision.embedding_length") != kVH ||
      U32("clip.vision.feed_forward_length") != kFFN ||
      U32("clip.vision.attention.head_count") != kNH ||
      U32("clip.vision.attention.head_count_kv") != kNKV ||
      U32("clip.vision.attention.head_dim") != kHD ||
      U32("clip.vision.projection_dim") != proj_dim ||
      U32("clip.vision.patch_size") != 16 ||
      U32("clip.vision.spatial_merge_size") != 2) {
    if (error_msg != nullptr)
      *error_msg = "unsupported LFM3 mmproj metadata";
    return nullptr;
  }
  const std::uint32_t n_layers = U32("clip.vision.block_count");
  if (n_layers != 14) {
    if (error_msg != nullptr) *error_msg = "LFM3 mmproj must have 14 blocks";
    return nullptr;
  }
  std::vector<std::string> kinds;
  if (const auto* meta = r.FindMetadata("clip.vision.layer_types")) {
    if (const auto* arr =
            std::get_if<std::vector<std::string_view>>(&meta->value)) {
      kinds.assign(arr->begin(), arr->end());
    }
  }
  if (kinds.size() != n_layers) {
    if (error_msg != nullptr) *error_msg = "mmproj layer_types missing/size";
    return nullptr;
  }

  std::size_t resident = 0;
  auto G = [&](Tensor& t, const std::string& name) {
    if (!impl.Get(t, name, error_msg)) return false;
    resident += t.bytes;
    return true;
  };
  if (!G(impl.patch_w0, "v.patch_embd.weight") ||
      !G(impl.patch_w1, "v.patch_embd.weight.1") ||
      !G(impl.emb_norm, "v.embedding_norm.weight") ||
      !G(impl.proj_ln_w, "mm.norm.weight") ||
      !G(impl.proj_ln_b, "mm.norm.bias") ||
      !G(impl.proj1_w, "mm.0.weight") || !G(impl.proj1_b, "mm.0.bias") ||
      !G(impl.proj2_w, "mm.2.weight") || !G(impl.proj2_b, "mm.2.bias"))
    return nullptr;

  impl.layers.resize(n_layers);
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    auto& L = impl.layers[i];
    const std::string p = "v.blk." + std::to_string(i) + ".";
    L.is_attention = kinds[i] == "full_attention";
    if (!G(L.ln1, p + "ln1.weight") || !G(L.ln2, p + "ln2.weight") ||
        !G(L.ffn_gate, p + "ffn_gate.weight") ||
        !G(L.ffn_up, p + "ffn_up.weight") ||
        !G(L.ffn_down, p + "ffn_down.weight"))
      return nullptr;
    if (L.is_attention) {
      if (!G(L.attn_q, p + "attn_q.weight") || !G(L.attn_k, p + "attn_k.weight") ||
          !G(L.attn_v, p + "attn_v.weight") || !G(L.attn_o, p + "attn_output.weight") ||
          !G(L.attn_qn, p + "attn_q_norm.weight") ||
          !G(L.attn_kn, p + "attn_k_norm.weight"))
        return nullptr;
    } else {
      if (!G(L.conv_in, p + "conv_in.weight") ||
          !G(L.spatial, p + "spatial_conv.weight") ||
          !G(L.conv_out, p + "conv_out.weight"))
        return nullptr;
    }
  }
  enc->resident_bytes_ = resident;
  // Unmap the file: the uploads registered its pages with the GPU, and the
  // kernel suspends every GPU queue whenever it reclaims such a page.
  impl.reader.reset();
  return enc;
}

bool VisionEncoder::Encode(const core::Image& image, Result* out,
                           std::string* error_msg) {
  auto& impl = *impl_;
  hipStream_t stream = impl.stream;
  // Image already resized by qwen::vision::ResizeImage (multiples of 32).
  if (image.width == 0 || image.height == 0 || image.width % 32 != 0 ||
      image.height % 32 != 0) {
    if (error_msg != nullptr)
      *error_msg = "lfm3 vision: image grid must be a multiple of 32px";
    return false;
  }
  const std::uint32_t GH = image.height / 16, GW = image.width / 16;
  const std::uint32_t MBH = GH / 2, MBW = GW / 2;
  const std::size_t NTOK = static_cast<std::size_t>(GH) * GW;
  const std::size_t NFEAT = static_cast<std::size_t>(MBH) * MBW;
  constexpr std::size_t KP = 3 * 2 * 16 * 16;  // 1536

  // Patchify on host in merge-block order (same layout as the validated
  // NPU reference): patches [NTOK, KP] with K = [C, T, Ph, Pw].
  std::vector<float> patches(NTOK * KP);
  {
    std::size_t idx = 0;
    for (std::uint32_t by = 0; by < MBH; ++by)
      for (std::uint32_t bx = 0; bx < MBW; ++bx)
        for (std::uint32_t my = 0; my < 2; ++my)
          for (std::uint32_t mx = 0; mx < 2; ++mx) {
            const std::uint32_t y0 = (by * 2 + my) * 16;
            const std::uint32_t x0 = (bx * 2 + mx) * 16;
            float* dst = patches.data() + idx * KP;
            for (int c = 0; c < 3; ++c)
              for (int t = 0; t < 2; ++t)
                for (int py = 0; py < 16; ++py)
                  for (int px = 0; px < 16; ++px) {
                    // core::Image is packed interleaved RGB8 (HWC), not
                    // planar CHW: pixel index first, channel last.
                    const std::size_t src =
                        static_cast<std::size_t>(y0 + py) * image.width +
                        (x0 + px);
                    const float vc =
                        (static_cast<float>(
                             image.pixels[src * 3 + c]) *
                             (1.0F / 255.0F) -
                         0.5F) /
                        0.5F;
                    dst[(((static_cast<std::size_t>(c) * 2 + t) * 16 + py) * 16) +
                        px] = vc;
                  }
            ++idx;
          }
  }

  // Device buffers.
  auto alloc_f = [&](float** p, std::size_t elems) {
    return Check(hipMalloc(reinterpret_cast<void**>(p), elems * sizeof(float)),
                 error_msg, "vision buffer alloc");
  };
  float *d_patches = nullptr, *h = nullptr, *x = nullptr, *normed = nullptr;
  float* q = nullptr, *k = nullptr, *v = nullptr, *ctx = nullptr;
  float* op_out = nullptr, *bcx = nullptr, *gated = nullptr, *raster = nullptr;
  float* convd = nullptr, *merged = nullptr, *gated2 = nullptr;
  float* w1o = nullptr, *w3o = nullptr, *ffn = nullptr;
  float* ln = nullptr, *hid = nullptr, *feats = nullptr;
  float* rcos = nullptr, *rsin = nullptr;
  __half* x16 = nullptr;
  std::vector<void*> scratch;
  auto track = [&](void* p) { scratch.push_back(p); };
  bool ok = alloc_f(&d_patches, patches.size()) && alloc_f(&h, NTOK * kVH) &&
            alloc_f(&x, NTOK * kVH) && alloc_f(&normed, NTOK * kVH) &&
            alloc_f(&q, NTOK * kNH * kHD) && alloc_f(&k, NTOK * kNKV * kHD) &&
            alloc_f(&v, NTOK * kNKV * kHD) && alloc_f(&ctx, NTOK * kNH * kHD) &&
            alloc_f(&op_out, NTOK * kVH) && alloc_f(&bcx, NTOK * 3 * kVH) &&
            alloc_f(&gated, NTOK * kVH) && alloc_f(&raster, NTOK * kVH) &&
            alloc_f(&convd, NTOK * kVH) && alloc_f(&merged, NTOK * kVH) &&
            alloc_f(&gated2, NTOK * kVH) && alloc_f(&w1o, NTOK * kFFN) &&
            alloc_f(&w3o, NTOK * kFFN) && alloc_f(&ffn, NTOK * kVH) &&
            alloc_f(&ln, NTOK * kVH) && alloc_f(&hid, NFEAT * 4096) &&
            alloc_f(&feats, NFEAT * proj_dim_) &&
            alloc_f(&rcos, NTOK * kHD) && alloc_f(&rsin, NTOK * kHD) &&
            Check(hipMalloc(reinterpret_cast<void**>(&x16),
                            std::max({NTOK * kVH, NTOK * kFFN, NFEAT * 4096}) *
                                sizeof(__half)),
                  error_msg, "vision buffer alloc");
  for (void* p : {static_cast<void*>(d_patches), static_cast<void*>(h),
                  static_cast<void*>(x), static_cast<void*>(normed),
                  static_cast<void*>(q), static_cast<void*>(k),
                  static_cast<void*>(v), static_cast<void*>(ctx),
                  static_cast<void*>(op_out), static_cast<void*>(bcx),
                  static_cast<void*>(gated), static_cast<void*>(raster),
                  static_cast<void*>(convd), static_cast<void*>(merged),
                  static_cast<void*>(gated2), static_cast<void*>(w1o),
                  static_cast<void*>(w3o), static_cast<void*>(ffn),
                  static_cast<void*>(ln), static_cast<void*>(hid),
                  static_cast<void*>(feats), static_cast<void*>(rcos),
                  static_cast<void*>(rsin), static_cast<void*>(x16)})
    track(p);

  auto free_all = [&]() {
    for (void* p : scratch) (void)hipFree(p);
  };
  if (!ok) {
    free_all();
    return false;
  }

  // Patchifier: two temporal halves through their own weights, summed.
  // patch_w0/W1 are [768, 1024] F16 mirrors (768 = 3*16*16; K = [C][T][Ph][Pw],
  // half t holds columns c*512 + t*256 + j; see converter).
  float* half_in = nullptr;
  ok = alloc_f(&half_in, NTOK * (KP / 2));
  track(half_in);
  if (!ok) {
    free_all();
    return false;
  }
  {
    // Upload patches, then gather temporal halves on device via a kernel
    // would need another kernel; do it with two strided host copies into
    // pinned staging instead (NTOK*768 pushes once per half).
    std::vector<float> half(NTOK * (KP / 2));
    for (int t = 0; t < 2; ++t) {
      for (std::size_t tok = 0; tok < NTOK; ++tok) {
        for (int c = 0; c < 3; ++c)
          for (int j = 0; j < 256; ++j) {
            half[tok * (KP / 2) + c * 256 + j] =
                patches[tok * KP + (c * 2 + t) * 256 + j];
          }
      }
      (void)hipMemcpy(half_in, half.data(), half.size() * sizeof(float),
                      hipMemcpyHostToDevice);
      const Tensor& wgt = t == 0 ? impl.patch_w0 : impl.patch_w1;
      impl.Gemm(wgt, half_in, t == 0 ? h : x, static_cast<std::uint32_t>(NTOK),
                kVH, KP / 2, x16);
      if (t == 1) break;
    }
    // h currently holds half0 output in h and half1 in x; sum into h.
    // (Second GEMM wrote to x; first wrote to h.)
    // NOTE: order above writes t==0 -> h, t==1 -> x.
    llama::kernels::ResidualAdd(x, h, NTOK * kVH, stream);
  }
  llama::kernels::RmsNorm(h, static_cast<const float*>(impl.emb_norm.dev), h,
                          static_cast<std::uint32_t>(NTOK), kVH, kEps, stream);
  // Axial RoPE tables (host-built, uploaded once).
  {
    constexpr std::size_t SPATIAL = kHD / 2, NFREQ = SPATIAL / 2;
    double inv_freq[NFREQ];
    for (std::size_t i = 0; i < NFREQ; ++i) {
      inv_freq[i] = 1.0 / std::pow(1000000.0, (2.0 * static_cast<double>(i)) /
                                                  static_cast<double>(SPATIAL));
    }
    std::vector<float> hc(NTOK * kHD), hs(NTOK * kHD);
    std::size_t idx = 0;
    for (std::uint32_t by = 0; by < MBH; ++by)
      for (std::uint32_t bx = 0; bx < MBW; ++bx)
        for (std::uint32_t my = 0; my < 2; ++my)
          for (std::uint32_t mx = 0; mx < 2; ++mx) {
            const double ph = by * 2 + my, pw = bx * 2 + mx;
            for (std::uint32_t kk = 0; kk < kHD; ++kk) {
              // freq_hw = [freq_h(16), freq_w(16)] repeated twice: the
              // first half of each 32-block is H, the second half is W.
              const std::uint32_t in = kk % SPATIAL;
              const double pos = in < NFREQ ? ph : pw;
              const double ang = pos * inv_freq[in % NFREQ];
              (void)in;
              hc[idx * kHD + kk] = static_cast<float>(std::cos(ang));
              hs[idx * kHD + kk] = static_cast<float>(std::sin(ang));
            }
            ++idx;
          }
    (void)hipMemcpy(rcos, hc.data(), hc.size() * sizeof(float),
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(rsin, hs.data(), hs.size() * sizeof(float),
                    hipMemcpyHostToDevice);
  }

  const float attn_scale = 1.0F / std::sqrt(static_cast<float>(kHD));
  for (const auto& L : impl.layers) {
    llama::kernels::RmsNorm(h, static_cast<const float*>(L.ln1.dev), x,
                            static_cast<std::uint32_t>(NTOK), kVH, kEps, stream);
    if (L.is_attention) {
      impl.Gemm(L.attn_q, x, q, static_cast<std::uint32_t>(NTOK), kNH * kHD, kVH, x16);
      impl.Gemm(L.attn_k, x, k, static_cast<std::uint32_t>(NTOK), kNKV * kHD, kVH, x16);
      impl.Gemm(L.attn_v, x, v, static_cast<std::uint32_t>(NTOK), kNKV * kHD, kVH, x16);
      kernels::HeadRmsNorm(q, static_cast<const float*>(L.attn_qn.dev), q,
                           static_cast<std::uint32_t>(NTOK), kNH, kHD, kEps, stream);
      kernels::HeadRmsNorm(k, static_cast<const float*>(L.attn_kn.dev), k,
                           static_cast<std::uint32_t>(NTOK), kNKV, kHD, kEps, stream);
      hipLaunchKernelGGL(AxialRopeKernel,
                         dim3(static_cast<std::uint32_t>(NTOK), kNH),
                         dim3(kHD / 2), 0, stream, q, rcos, rsin,
                         static_cast<std::uint32_t>(NTOK), kNH, kHD);
      hipLaunchKernelGGL(AxialRopeKernel,
                         dim3(static_cast<std::uint32_t>(NTOK), kNKV),
                         dim3(kHD / 2), 0, stream, k, rcos, rsin,
                         static_cast<std::uint32_t>(NTOK), kNKV, kHD);
      hipLaunchKernelGGL(VisionAttentionKernel,
                         dim3(kNH, static_cast<std::uint32_t>(NTOK)),
                         dim3(32), 0, stream, q, k, v, ctx,
                         static_cast<std::uint32_t>(NTOK), kNH, kNKV, kHD,
                         attn_scale);
      impl.Gemm(L.attn_o, ctx, op_out, static_cast<std::uint32_t>(NTOK), kVH,
                kNH * kHD, x16);
    } else {
      impl.Gemm(L.conv_in, x, bcx, static_cast<std::uint32_t>(NTOK), 3 * kVH, kVH, x16);
      hipLaunchKernelGGL(GateBxKernel,
                         dim3(static_cast<std::uint32_t>((NTOK * kVH + 255) / 256)),
                         dim3(256), 0, stream, bcx, gated,
                         static_cast<std::uint32_t>(NTOK), kVH);
      // demerge-block -> raster copy (host round-trip on the gated buffer).
      {
        std::vector<float> hg(NTOK * kVH);
        (void)hipMemcpy(hg.data(), gated, hg.size() * sizeof(float),
                        hipMemcpyDeviceToHost);
        std::vector<float> hr(NTOK * kVH);
        std::size_t idx = 0;
        for (std::uint32_t by = 0; by < MBH; ++by)
          for (std::uint32_t bx = 0; bx < MBW; ++bx)
            for (std::uint32_t my = 0; my < 2; ++my)
              for (std::uint32_t mx = 0; mx < 2; ++mx) {
                const std::uint32_t gy = by * 2 + my, gx = bx * 2 + mx;
                std::copy_n(hg.data() + idx * kVH, kVH,
                            hr.data() +
                                (static_cast<std::size_t>(gy) * GW + gx) * kVH);
                ++idx;
              }
        (void)hipMemcpy(raster, hr.data(), hr.size() * sizeof(float),
                        hipMemcpyHostToDevice);
      }
      hipLaunchKernelGGL(SpatialConvKernel, dim3(GH, GW), dim3(kVH), 0, stream,
                         raster, static_cast<const float*>(L.spatial.dev), convd,
                         GH, GW, kVH);
      {
        std::vector<float> hc2(NTOK * kVH);
        (void)hipMemcpy(hc2.data(), convd, hc2.size() * sizeof(float),
                        hipMemcpyDeviceToHost);
        std::vector<float> hm(NTOK * kVH);
        std::size_t idx = 0;
        for (std::uint32_t by = 0; by < MBH; ++by)
          for (std::uint32_t bx = 0; bx < MBW; ++bx)
            for (std::uint32_t my = 0; my < 2; ++my)
              for (std::uint32_t mx = 0; mx < 2; ++mx) {
                const std::uint32_t gy = by * 2 + my, gx = bx * 2 + mx;
                std::copy_n(hc2.data() +
                                (static_cast<std::size_t>(gy) * GW + gx) * kVH,
                            kVH, hm.data() + idx * kVH);
                ++idx;
              }
        (void)hipMemcpy(merged, hm.data(), hm.size() * sizeof(float),
                        hipMemcpyHostToDevice);
      }
      hipLaunchKernelGGL(GateCKernel,
                         dim3(static_cast<std::uint32_t>((NTOK * kVH + 255) / 256)),
                         dim3(256), 0, stream, bcx, merged, gated2,
                         static_cast<std::uint32_t>(NTOK), kVH);
      impl.Gemm(L.conv_out, gated2, op_out, static_cast<std::uint32_t>(NTOK),
                kVH, kVH, x16);
    }
    llama::kernels::ResidualAdd(op_out, h, NTOK * kVH, stream);

    llama::kernels::RmsNorm(h, static_cast<const float*>(L.ln2.dev), normed,
                            static_cast<std::uint32_t>(NTOK), kVH, kEps, stream);
    impl.Gemm(L.ffn_gate, normed, w1o, static_cast<std::uint32_t>(NTOK), kFFN, kVH, x16);
    impl.Gemm(L.ffn_up, normed, w3o, static_cast<std::uint32_t>(NTOK), kFFN, kVH, x16);
    llama::kernels::SiluMul(w1o, w3o, w1o, NTOK * kFFN, stream);
    impl.Gemm(L.ffn_down, w1o, ffn, static_cast<std::uint32_t>(NTOK), kVH, kFFN, x16);
    llama::kernels::ResidualAdd(ffn, h, NTOK * kVH, stream);
  }

  // Projector: LayerNorm -> merge (block-major already) -> linear1 ->
  // GELU(exact) -> linear2.
  hipLaunchKernelGGL(LayerNormKernel, dim3(static_cast<std::uint32_t>(NTOK)),
                     dim3(256), 0, stream, h,
                     static_cast<const float*>(impl.proj_ln_w.dev),
                     static_cast<const float*>(impl.proj_ln_b.dev), ln, kVH);
  impl.Gemm(impl.proj1_w, ln, hid, static_cast<std::uint32_t>(NFEAT), 4096,
            4 * kVH, x16);
  hipLaunchKernelGGL(BiasGeluKernel,
                     dim3(static_cast<std::uint32_t>((NFEAT * 4096 + 255) / 256)),
                     dim3(256), 0, stream, hid,
                     static_cast<const float*>(impl.proj1_b.dev), NFEAT * 4096,
                     4096);
  impl.Gemm(impl.proj2_w, hid, feats, static_cast<std::uint32_t>(NFEAT),
            proj_dim_, 4096, x16);
  hipLaunchKernelGGL(BiasKernel,
                     dim3(static_cast<std::uint32_t>((NFEAT * proj_dim_ + 255) / 256)),
                     dim3(256), 0, stream, feats,
                     static_cast<const float*>(impl.proj2_b.dev),
                     NFEAT * proj_dim_, proj_dim_);

  out->features.resize(NFEAT * proj_dim_);
  out->grid_h = MBH;
  out->grid_w = MBW;
  const bool copied =
      Check(hipMemcpy(out->features.data(), feats,
                      out->features.size() * sizeof(float),
                      hipMemcpyDeviceToHost),
            error_msg, "vision features copy") &&
      Check(hipGetLastError(), error_msg, "lfm3 vision encode");
  free_all();
  return copied;
}

}  // namespace mbufo::models::lfm3
