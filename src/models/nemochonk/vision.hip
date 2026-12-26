// NemoChonk (Pixtral) vision encoder, GPU. See vision.hpp.
//
// Reference: llama.cpp tools/mtmd/models/pixtral.cpp. Every step below maps
// to one node of that graph:
//   conv 14x14/14 patch embed -> RMSNorm(pre_ln) -> 30 x { RMSNorm(ln1), q/k/v,
//   2-D RoPE, softmax attention, o, +res, RMSNorm(ln2), SwiGLU, +res }
//   -> RMSNorm(mm.input_norm) -> 2x2 merge (channel-major im2col) -> merger
//   linear -> mm.1 -> GELU -> mm.2 -> [IMG_BREAK] after every row but the last.
// Weights are held F16 (BF16/F32 in the artifact are narrowed at load); GEMMs
// run F16 in / F32 accumulate, the residual stream stays F32. Attention is a
// chunked-query pair of tensor-core batched GEMMs around an F32 softmax.
#include "src/models/nemochonk/vision.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <mutex>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/models/llama/kernels/kernels.hpp"

namespace mbufo::models::nemochonk::vision {
namespace {

namespace gemm = ::mbufo::core::compute::gemm;
namespace lk = ::mbufo::models::llama::kernels;

constexpr std::uint32_t kHidden = 2048;
constexpr std::uint32_t kFfn = 6144;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = 128;
constexpr std::uint32_t kLayers = 30;
constexpr std::uint32_t kPatchK = 3 * kPatch * kPatch;  // 588
constexpr std::uint32_t kPatchKPad = 608;               // GEMM needs K % 32 == 0
constexpr float kEps = 1e-5F;
constexpr float kRopeTheta = 10000.0F;

bool Check(hipError_t e, std::string* error, const char* what) {
  if (e == hipSuccess) return true;
  if (error != nullptr && error->empty())
    *error = std::string("pixtral vision HIP failure in ") + what + ": " +
             hipGetErrorString(e);
  return false;
}

// 2-D RoPE (ggml mode 0: adjacent pairs). First half of the head rotates by
// the patch row, the second half by the patch column; the column half runs
// every frequency scaled by theta^(-2/head_dim) (the odd frequencies of the
// original interleaved layout).
__global__ void Rope2dKernel(float* __restrict__ x, std::uint32_t grid_w,
                             std::uint32_t heads, float theta,
                             float odd_scale) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  float* v = x + (static_cast<std::size_t>(tok) * heads + head) * kHeadDim;
  const float pos_h = static_cast<float>(tok / grid_w);
  const float pos_w = static_cast<float>(tok % grid_w);
  for (std::uint32_t i = threadIdx.x; i < kHeadDim / 2; i += blockDim.x) {
    // i in [0, 64): half 0 for i < 32, half 1 otherwise; pair index j.
    const std::uint32_t half = i / (kHeadDim / 4);
    const std::uint32_t j = i % (kHeadDim / 4);
    const float freq = powf(theta, -2.0F * static_cast<float>(j) /
                                       static_cast<float>(kHeadDim / 2));
    const float ang = half == 0 ? pos_h * freq : pos_w * odd_scale * freq;
    float s, c;
    sincosf(ang, &s, &c);
    float* p = v + half * (kHeadDim / 2) + 2 * j;
    const float a = p[0];
    const float b = p[1];
    p[0] = a * c - b * s;
    p[1] = a * s + b * c;
  }
}

using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

__device__ __forceinline__ v8f Wmma(v16h a, v16h b, v8f c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ v16h LoadFrag(const __half* p) {
  union {
    v16h f;
    uint4 u[2];
  } cvt;
  cvt.u[0] = *reinterpret_cast<const uint4*>(p);
  cvt.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return cvt.f;
}

// Dense bidirectional flash attention, MHA, head_dim 128, F16 WMMA with F32
// accumulate and online softmax (no score matrix). The core d=64 kernel
// (core/compute/attention/flash_f16_dense) retiled to d=128: K-steps 4 -> 8
// (4 per wave, split over two S halves), two O tiles per wave. q/k/v/out are
// F32 token-major [n][heads * 128]; one block = 32 query rows of one head.
constexpr std::uint32_t kRows = 32;
constexpr std::uint32_t kKeys = 32;
constexpr std::uint32_t kRowBlocks = 2;
constexpr std::uint32_t kKeyBlocks = 2;
constexpr std::uint32_t kSTiles = 4;
constexpr std::uint32_t kKStepsPerWave = 4;
constexpr std::uint32_t kSoftmaxLanes = 8;
constexpr std::uint32_t kPerLane = 4;
constexpr std::uint32_t kQStride = kHeadDim + 8;
constexpr std::uint32_t kVtStride = kKeys + 8;
constexpr std::uint32_t kScoreStride = 20;
constexpr std::uint32_t kPStride = kKeys + 8;

__launch_bounds__(256, 2) __global__ void FlashD128Kernel(
    const float* __restrict__ q, const float* __restrict__ k,
    const float* __restrict__ v, float* __restrict__ out, std::uint32_t n,
    std::uint32_t heads, float scale) {
  const std::uint32_t tid = threadIdx.x;
  const std::uint32_t lane = tid & 31u;
  const std::uint32_t wave = tid >> 5u;
  const std::uint32_t sub = lane & 15u;
  const std::uint32_t half_id = lane >> 4u;
  const std::uint32_t head = blockIdx.y;
  const std::uint32_t query_start = blockIdx.x * kRows;
  const std::size_t stride = static_cast<std::size_t>(heads) * kHeadDim;
  const float* qh = q + head * kHeadDim;
  const float* kh = k + head * kHeadDim;
  const float* vh = v + head * kHeadDim;
  float* oh = out + head * kHeadDim;

  __shared__ __half q_lds[kRows][kQStride];
  __shared__ __half k_lds[kKeys][kQStride];
  __shared__ __half v_lds[kHeadDim][kVtStride];
  __shared__ float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __half p_lds[kRows][kPStride];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  for (std::uint32_t i = tid; i < kRows * kHeadDim; i += 256u) {
    const std::uint32_t r = i / kHeadDim;
    const std::uint32_t c = i % kHeadDim;
    const std::uint32_t qr = query_start + r;
    const float val = qr < n ? qh[qr * stride + c] * scale : 0.0F;
    q_lds[r][c] = __half(val);
  }
  __syncthreads();

  const std::uint32_t s_kh = wave / kSTiles;
  const std::uint32_t s_tile = wave % kSTiles;
  const std::uint32_t s_rb = s_tile % kRowBlocks;
  const std::uint32_t s_kb = s_tile / kRowBlocks;

  v16h q_frag[kKStepsPerWave];
#pragma unroll
  for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
    const std::uint32_t d0 = (s_kh * kKStepsPerWave + ks) * 16u;
    q_frag[ks] = LoadFrag(&q_lds[s_rb * 16u + sub][d0]);
  }

  const std::uint32_t rb_o = (wave >> 2u) & 1u;
  const std::uint32_t dim_o = wave & 3u;
  v8f o_acc[2] = {};
  float running_max = -INFINITY;
  float running_sum = 0.0F;

  const std::uint32_t n_key_tiles = (n + kKeys - 1u) / kKeys;
  for (std::uint32_t kb = 0; kb < n_key_tiles; ++kb) {
    const std::uint32_t key_start = kb * kKeys;
    // K and V tiles: 128-bit coalesced global reads (32 lanes cover one
    // 512-byte row); V is written transposed into LDS.
#pragma unroll
    for (std::uint32_t it = 0; it < kKeys * kHeadDim / 4u / 256u; ++it) {
      const std::uint32_t i = tid + it * 256u;
      const std::uint32_t r = i / (kHeadDim / 4u);
      const std::uint32_t c = (i % (kHeadDim / 4u)) * 4u;
      const std::uint32_t kr = key_start + r;
      float4 kv = make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      float4 vv = kv;
      if (kr < n) {
        kv = *reinterpret_cast<const float4*>(kh + kr * stride + c);
        vv = *reinterpret_cast<const float4*>(vh + kr * stride + c);
      }
      k_lds[r][c + 0] = __half(kv.x);
      k_lds[r][c + 1] = __half(kv.y);
      k_lds[r][c + 2] = __half(kv.z);
      k_lds[r][c + 3] = __half(kv.w);
      v_lds[c + 0][r] = __half(vv.x);
      v_lds[c + 1][r] = __half(vv.y);
      v_lds[c + 2][r] = __half(vv.z);
      v_lds[c + 3][r] = __half(vv.w);
    }
    __syncthreads();

    v8f s_acc = {};
#pragma unroll
    for (std::uint32_t ks = 0; ks < kKStepsPerWave; ++ks) {
      const std::uint32_t d0 = (s_kh * kKStepsPerWave + ks) * 16u;
      const v16h k_frag = LoadFrag(&k_lds[(s_kb * 16u + sub)][d0]);
      s_acc = Wmma(q_frag[ks], k_frag, s_acc);
    }
#pragma unroll
    for (std::uint32_t i = 0; i < 8u; ++i)
      s_lds[s_kh][s_tile][(2u * i) + half_id][sub] = s_acc[i];
    __syncthreads();

    {
      const std::uint32_t rg = tid / kSoftmaxLanes;
      const std::uint32_t seg = tid % kSoftmaxLanes;
      const std::uint32_t qr = query_start + rg;
      const bool row_live = qr < n;
      const std::uint32_t rb = rg / 16u;
      const std::uint32_t row = rg % 16u;
      float part_max = -INFINITY;
      float vals[kPerLane];
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const std::uint32_t col = seg * kPerLane + m;
        const std::uint32_t kc = key_start + col;
        const bool valid = row_live && kc < n;
        const std::uint32_t tile = (col / 16u) * kRowBlocks + rb;
        vals[m] = valid ? (s_lds[0][tile][row][col % 16u] +
                           s_lds[1][tile][row][col % 16u])
                        : -INFINITY;
        part_max = fmaxf(part_max, vals[m]);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1)
        part_max = fmaxf(part_max, __shfl_xor(part_max, off));
      const float prev_max = running_max;
      const float next_max = fmaxf(prev_max, part_max);
      const float prior_scale =
          isfinite(prev_max) ? __expf(prev_max - next_max) : 0.0F;
      float part_sum = 0.0F;
#pragma unroll
      for (std::uint32_t m = 0; m < kPerLane; ++m) {
        const float w = isfinite(vals[m]) ? __expf(vals[m] - next_max) : 0.0F;
        part_sum += w;
        p_lds[rg][seg * kPerLane + m] = __half(w);
      }
#pragma unroll
      for (std::uint32_t off = 1; off < kSoftmaxLanes; off <<= 1)
        part_sum += __shfl_xor(part_sum, off);
      running_max = next_max;
      running_sum = running_sum * prior_scale + part_sum;
      if (seg == 0) row_scale[rg] = prior_scale;
    }
    __syncthreads();

    {
      float sc[8];
#pragma unroll
      for (std::uint32_t i = 0; i < 8u; ++i)
        sc[i] = row_scale[rb_o * 16u + 2u * i + half_id];
#pragma unroll
      for (std::uint32_t t = 0; t < 2u; ++t)
#pragma unroll
        for (std::uint32_t i = 0; i < 8u; ++i) o_acc[t][i] *= sc[i];
    }

#pragma unroll
    for (std::uint32_t kbb = 0; kbb < kKeyBlocks; ++kbb) {
      const v16h p_frag = LoadFrag(&p_lds[(rb_o * 16u) + sub][kbb * 16u]);
#pragma unroll
      for (std::uint32_t t = 0; t < 2u; ++t) {
        const v16h v_frag =
            LoadFrag(&v_lds[((dim_o + 4u * t) * 16u) + sub][kbb * 16u]);
        o_acc[t] = Wmma(p_frag, v_frag, o_acc[t]);
      }
    }
    __syncthreads();
  }

  if (tid % kSoftmaxLanes == 0) row_sum[tid / kSoftmaxLanes] = running_sum;
  __syncthreads();

#pragma unroll
  for (std::uint32_t t = 0; t < 2u; ++t)
#pragma unroll
    for (std::uint32_t i = 0; i < 8u; ++i) {
      const std::uint32_t row = 2u * i + half_id;
      const std::uint32_t qr = query_start + rb_o * 16u + row;
      if (qr >= n) continue;
      const float denom = row_sum[rb_o * 16u + row];
      oh[qr * stride + (dim_o + 4u * t) * 16u + sub] =
          denom > 0.0F ? o_acc[t][i] / denom : 0.0F;
    }
}

// merged[m][c*4 + ky*2 + kx] = normed[(2*my+ky)*gw + 2*mx+kx][c]
__global__ void MergeKernel(const float* __restrict__ normed,
                            float* __restrict__ merged, std::uint32_t cols,
                            std::uint32_t grid_w) {
  const std::uint32_t m = blockIdx.x;
  const std::uint32_t my = m / cols;
  const std::uint32_t mx = m % cols;
  float* dst = merged + static_cast<std::size_t>(m) * 4 * kHidden;
  for (std::uint32_t c = threadIdx.x; c < kHidden; c += blockDim.x) {
    for (std::uint32_t ky = 0; ky < 2; ++ky)
      for (std::uint32_t kx = 0; kx < 2; ++kx) {
        const std::size_t tok =
            static_cast<std::size_t>(2 * my + ky) * grid_w + 2 * mx + kx;
        dst[c * 4 + ky * 2 + kx] = normed[tok * kHidden + c];
      }
  }
}

// ggml_gelu: tanh approximation.
__global__ void GeluTanhKernel(float* __restrict__ x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float v = x[i];
  x[i] = 0.5F * v *
         (1.0F + tanhf(0.79788456080286535588F * v * (1.0F + 0.044715F * v * v)));
}

struct Tensor {
  void* dev{nullptr};
  std::size_t bytes{0};
  core::GgmlType type{core::GgmlType::kF32};
  std::uint64_t cols{0};  // input width
  std::uint64_t rows{1};  // output width
  [[nodiscard]] std::size_t RowBytes() const noexcept {
    return static_cast<std::size_t>(cols) * (type == core::GgmlType::kF32 ? 4 : 2);
  }
};

struct Layer {
  Tensor ln1, ln2, q, k, v, o, gate, up, down;
};

}  // namespace

struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  hipStream_t stream{nullptr};
  std::vector<Layer> layers;
  Tensor patch_w, pre_ln, input_norm, merger, mm1, mm2, img_break;
  std::vector<float> img_break_host;
  std::vector<void*> owned;
  std::mutex mutex;

  ~Impl() {
    for (void* p : owned) (void)hipFree(p);
    if (stream != nullptr) (void)hipStreamDestroy(stream);
  }

  // Uploads a tensor; BF16 and F32 matrices are narrowed to F16, vectors stay
  // F32. `in` x `out` are the matrix dims (GGUF dim 0 is the input width).
  bool Mirror(Tensor& t, const core::GgufTensorInfo& info, std::uint64_t in,
              std::uint64_t out, std::string* error) {
    t.cols = in;
    t.rows = out;
    t.type = info.type;
    t.bytes = info.size_bytes;
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, t.bytes), error, "weight alloc")) return false;
    owned.push_back(dev);
    if (!Check(hipMemcpy(dev, info.data, t.bytes, hipMemcpyHostToDevice), error,
               "weight copy"))
      return false;
    t.dev = dev;
    const bool matrix = out > 1;
    if (info.type == core::GgmlType::kBF16 && matrix) {
      lk::ConvertBf16ToF16(static_cast<const std::uint16_t*>(dev),
                           static_cast<__half*>(dev), t.bytes / 2, stream);
      t.type = core::GgmlType::kF16;
    } else if (info.type == core::GgmlType::kF32 && matrix) {
      const std::size_t elems = static_cast<std::size_t>(in) * out;
      void* narrow = nullptr;
      if (!Check(hipMalloc(&narrow, elems * sizeof(__half)), error,
                 "narrow alloc"))
        return false;
      owned.push_back(narrow);
      lk::F32ToF16(static_cast<const float*>(dev), static_cast<__half*>(narrow),
                   elems, stream);
      if (!Check(hipStreamSynchronize(stream), error, "narrow")) return false;
      (void)hipFree(dev);
      owned.erase(owned.end() - 2);
      t.dev = narrow;
      t.bytes = elems * sizeof(__half);
      t.type = core::GgmlType::kF16;
    } else if (info.type != core::GgmlType::kF32 && !matrix) {
      if (error != nullptr) *error = "unexpected vector type in mmproj";
      return false;
    }
    return true;
  }

  bool Get(Tensor& t, const std::string& name, std::uint64_t in,
           std::uint64_t out, std::string* error) {
    const auto* info = reader->FindTensor(name);
    if (info == nullptr) {
      if (error != nullptr) *error = "missing mmproj tensor " + name;
      return false;
    }
    return Mirror(t, *info, in, out, error);
  }

  bool Linear(const Tensor& w, const float* x, float* y, std::uint32_t n,
              std::uint32_t m, std::uint32_t k, __half* x16) {
    if (n <= 8) {
      gemm::GemvBatched(w.dev, static_cast<int>(w.type), w.RowBytes(), k, x, y,
                        n, m, 0.0F, stream);
      return true;
    }
    lk::F32ToF16(x, x16, static_cast<std::size_t>(n) * k, stream);
    return gemm::UnquantizedF16Gemm(w.dev, x16, y, n, m, k, stream);
  }
};

Encoder::~Encoder() = default;

std::unique_ptr<Encoder> Encoder::Load(const std::string& path,
                                       std::string* error) {
  auto enc = std::unique_ptr<Encoder>(new Encoder());
  enc->impl_ = std::make_unique<Impl>();
  auto& im = *enc->impl_;
  std::string why;
  im.reader = core::GgufReader::OpenFile(path, &why);
  if (!im.reader) {
    if (error != nullptr) *error = "failed to open mmproj: " + why;
    return nullptr;
  }
  const auto& r = *im.reader;
  auto U32 = [&](const char* key) { return r.GetMetadataUint32(key).value_or(0); };
  if (r.GetMetadataString("general.architecture") != "clip" ||
      r.GetMetadataString("clip.projector_type") != "pixtral" ||
      U32("clip.vision.embedding_length") != kHidden ||
      U32("clip.vision.feed_forward_length") != kFfn ||
      U32("clip.vision.attention.head_count") != kHeads ||
      U32("clip.vision.block_count") != kLayers ||
      U32("clip.vision.patch_size") != kPatch ||
      U32("clip.vision.spatial_merge_size") != kMerge ||
      U32("clip.vision.projection_dim") != Encoder::kProjDim) {
    if (error != nullptr) *error = "unsupported Pixtral mmproj metadata";
    return nullptr;
  }
  if (!Check(hipStreamCreate(&im.stream), error, "stream")) return nullptr;

  // patch_embd [14,14,3,2048] F32: rows [c][y][x] of K = 588, padded to 608.
  {
    const auto* info = r.FindTensor("v.patch_embd.weight");
    if (info == nullptr || info->type != core::GgmlType::kF32 ||
        info->size_bytes != std::size_t{kHidden} * kPatchK * 4) {
      if (error != nullptr) *error = "bad v.patch_embd.weight";
      return nullptr;
    }
    std::vector<__half> padded(std::size_t{kHidden} * kPatchKPad,
                               __float2half(0.0F));
    const float* src = static_cast<const float*>(info->data);
    for (std::size_t o = 0; o < kHidden; ++o)
      for (std::size_t k = 0; k < kPatchK; ++k)
        padded[o * kPatchKPad + k] = __float2half(src[o * kPatchK + k]);
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, padded.size() * sizeof(__half)), error, "patch alloc"))
      return nullptr;
    im.owned.push_back(dev);
    hip::PinnedCopier copier(nullptr, padded.size() * sizeof(__half));
    if (!Check(copier.ToDevice(dev, padded.data(),
                               padded.size() * sizeof(__half)),
               error, "patch copy"))
      return nullptr;
    im.patch_w = {dev, padded.size() * sizeof(__half), core::GgmlType::kF16,
                  kPatchKPad, kHidden};
  }
  std::size_t resident = im.patch_w.bytes;
  auto G = [&](Tensor& t, const std::string& name, std::uint64_t in,
               std::uint64_t out) {
    if (!im.Get(t, name, in, out, error)) return false;
    resident += t.bytes;
    return true;
  };
  if (!G(im.pre_ln, "v.pre_ln.weight", kHidden, 1) ||
      !G(im.input_norm, "mm.input_norm.weight", kHidden, 1) ||
      !G(im.merger, "mm.patch_merger.weight", 4 * kHidden, kHidden) ||
      !G(im.mm1, "mm.1.weight", kHidden, Encoder::kProjDim) ||
      !G(im.mm2, "mm.2.weight", Encoder::kProjDim, Encoder::kProjDim) ||
      !G(im.img_break, "v.token_embd.img_break", Encoder::kProjDim, 1))
    return nullptr;
  im.img_break_host.resize(Encoder::kProjDim);
  {
    const auto* info = r.FindTensor("v.token_embd.img_break");
    if (info->type != core::GgmlType::kF32) {
      if (error != nullptr) *error = "img_break must be F32";
      return nullptr;
    }
    std::memcpy(im.img_break_host.data(), info->data,
                Encoder::kProjDim * sizeof(float));
  }
  im.layers.resize(kLayers);
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    auto& L = im.layers[i];
    const std::string p = "v.blk." + std::to_string(i) + ".";
    if (!G(L.ln1, p + "ln1.weight", kHidden, 1) ||
        !G(L.ln2, p + "ln2.weight", kHidden, 1) ||
        !G(L.q, p + "attn_q.weight", kHidden, kHidden) ||
        !G(L.k, p + "attn_k.weight", kHidden, kHidden) ||
        !G(L.v, p + "attn_v.weight", kHidden, kHidden) ||
        !G(L.o, p + "attn_out.weight", kHidden, kHidden) ||
        !G(L.gate, p + "ffn_gate.weight", kHidden, kFfn) ||
        !G(L.up, p + "ffn_up.weight", kHidden, kFfn) ||
        !G(L.down, p + "ffn_down.weight", kFfn, kHidden))
      return nullptr;
  }
  if (!Check(hipStreamSynchronize(im.stream), error, "load sync")) return nullptr;
  enc->resident_bytes_ = resident;
  enc->identity_ = "nemochonk-pixtral-v1/" +
                   std::filesystem::path(path).filename().string() + "/" +
                   std::to_string(std::filesystem::file_size(path));
  // Unmap the file: the uploads registered its pages with the GPU, and the
  // kernel suspends every GPU queue whenever it reclaims such a page.
  im.reader.reset();
  return enc;
}

bool Encoder::Encode(const Preprocessed& img, std::vector<float>* features,
                     std::string* error) {
  auto& im = *impl_;
  const std::lock_guard lock(im.mutex);
  const std::uint32_t gw = img.width / kPatch;
  const std::uint32_t gh = img.height / kPatch;
  const std::size_t N = static_cast<std::size_t>(gw) * gh;
  const std::uint32_t cols = img.cols, rows = img.rows;
  const std::size_t M = static_cast<std::size_t>(cols) * rows;
  if (N == 0 || gw % 2 != 0 || gh % 2 != 0 || cols * 2 != gw || rows * 2 != gh ||
      img.chw.size() != std::size_t{3} * img.width * img.height) {
    if (error != nullptr) *error = "bad preprocessed image geometry";
    return false;
  }
  const hipStream_t st = im.stream;

  std::vector<void*> scratch;
  auto alloc = [&](void** p, std::size_t bytes) {
    if (hipMalloc(p, bytes) != hipSuccess) {
      (void)hipGetLastError();
      return false;
    }
    scratch.push_back(*p);
    return true;
  };
  auto free_all = [&] {
    for (void* p : scratch) (void)hipFree(p);
  };
  float *h = nullptr, *x = nullptr, *q = nullptr, *k = nullptr, *v = nullptr,
        *ctx = nullptr, *tmp = nullptr, *g1 = nullptr, *g2 = nullptr,
        *merged = nullptr, *hid = nullptr, *feats = nullptr;
  __half* x16 = nullptr;
  bool ok = alloc(reinterpret_cast<void**>(&h), N * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&x), N * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&q), N * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&k), N * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&v), N * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&ctx), N * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&tmp), N * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&g1), N * kFfn * 4) &&
            alloc(reinterpret_cast<void**>(&g2), N * kFfn * 4) &&
            alloc(reinterpret_cast<void**>(&x16), N * std::max<std::size_t>(kFfn, kPatchKPad) * 2) &&
            alloc(reinterpret_cast<void**>(&merged), M * 4 * kHidden * 4) &&
            alloc(reinterpret_cast<void**>(&hid), M * kProjDim * 4) &&
            alloc(reinterpret_cast<void**>(&feats), M * kProjDim * 4);
  if (!ok) {
    free_all();
    if (error != nullptr) *error = "pixtral vision: out of device memory";
    return false;
  }

  // Patch embedding: host patchify (planar CHW -> [N][608] rows of
  // [c][y][x]), one GEMM.
  {
    std::vector<float> patches(N * kPatchKPad, 0.0F);
    const std::size_t plane = std::size_t{img.width} * img.height;
    for (std::uint32_t py = 0; py < gh; ++py)
      for (std::uint32_t px = 0; px < gw; ++px) {
        float* dst = patches.data() + (std::size_t{py} * gw + px) * kPatchKPad;
        for (std::uint32_t c = 0; c < 3; ++c)
          for (std::uint32_t y = 0; y < kPatch; ++y)
            std::memcpy(dst + c * kPatch * kPatch + y * kPatch,
                        img.chw.data() + c * plane +
                            (std::size_t{py} * kPatch + y) * img.width +
                            std::size_t{px} * kPatch,
                        kPatch * sizeof(float));
      }
    if (!Check(hipMemcpyAsync(q, patches.data(), patches.size() * 4,
                              hipMemcpyHostToDevice, st), error, "patch upload") ||
        !Check(hipStreamSynchronize(st), error, "patch sync")) {
      free_all();
      return false;
    }
    lk::F32ToF16(q, x16, N * kPatchKPad, st);
    if (!gemm::UnquantizedF16Gemm(im.patch_w.dev, x16, h, N, kHidden, kPatchKPad, st)) {
      free_all();
      if (error != nullptr) *error = "pixtral patch GEMM refused";
      return false;
    }
  }
  lk::RmsNorm(h, static_cast<const float*>(im.pre_ln.dev), h, N, kHidden, kEps, st);

  static const bool trace = std::getenv("MBUFO_VISION_TRACE") != nullptr;
  std::map<std::string, double> times;
  auto last = std::chrono::steady_clock::now();
  auto tick = [&](const char* what) {
    if (!trace) return;
    (void)hipStreamSynchronize(st);
    const auto now = std::chrono::steady_clock::now();
    times[what] += std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
  };
  const float scale = 1.0F / std::sqrt(static_cast<float>(kHeadDim));
  const float odd_scale = std::pow(kRopeTheta, -2.0F / static_cast<float>(kHeadDim));
  bool good = true;
  for (const auto& L : im.layers) {
    lk::RmsNorm(h, static_cast<const float*>(L.ln1.dev), x, N, kHidden, kEps, st);
    good &= im.Linear(L.q, x, q, N, kHidden, kHidden, x16);
    good &= im.Linear(L.k, x, k, N, kHidden, kHidden, x16);
    good &= im.Linear(L.v, x, v, N, kHidden, kHidden, x16);
    tick("qkv");
    hipLaunchKernelGGL(Rope2dKernel, dim3(N, kHeads), dim3(64), 0, st, q, gw,
                       kHeads, kRopeTheta, odd_scale);
    hipLaunchKernelGGL(Rope2dKernel, dim3(N, kHeads), dim3(64), 0, st, k, gw,
                       kHeads, kRopeTheta, odd_scale);
    tick("rope");
    hipLaunchKernelGGL(FlashD128Kernel, dim3((N + kRows - 1) / kRows, kHeads),
                       dim3(256), 0, st, q, k, v, ctx,
                       static_cast<std::uint32_t>(N), kHeads, scale);
    tick("attn");
    good &= im.Linear(L.o, ctx, tmp, N, kHidden, kHidden, x16);
    lk::ResidualAdd(tmp, h, N * kHidden, st);
    tick("o");

    lk::RmsNorm(h, static_cast<const float*>(L.ln2.dev), x, N, kHidden, kEps, st);
    good &= im.Linear(L.gate, x, g1, N, kFfn, kHidden, x16);
    good &= im.Linear(L.up, x, g2, N, kFfn, kHidden, x16);
    tick("gate+up");
    lk::SiluMul(g1, g2, g1, N * kFfn, st);
    tick("silu");
    good &= im.Linear(L.down, g1, tmp, N, kHidden, kFfn, x16);
    lk::ResidualAdd(tmp, h, N * kHidden, st);
    tick("down");
    if (!good) break;
  }

  if (good) {
    lk::RmsNorm(h, static_cast<const float*>(im.input_norm.dev), x, N, kHidden, kEps, st);
    hipLaunchKernelGGL(MergeKernel, dim3(M), dim3(256), 0, st, x, merged, cols, gw);
    good &= im.Linear(im.merger, merged, tmp, M, kHidden, 4 * kHidden, x16);
    good &= im.Linear(im.mm1, tmp, hid, M, kProjDim, kHidden, x16);
    hipLaunchKernelGGL(GeluTanhKernel, dim3((M * kProjDim + 255) / 256), dim3(256),
                       0, st, hid, M * kProjDim);
    good &= im.Linear(im.mm2, hid, feats, M, kProjDim, kProjDim, x16);
  }

  tick("tail");
  if (trace) {
    std::cerr << "[pixtral] N=" << N << " M=" << M;
    for (const auto& [k, ms] : times) std::cerr << ' ' << k << '=' << static_cast<int>(ms) << "ms";
    std::cerr << '\n';
  }
  std::vector<float> merged_host(M * kProjDim);
  bool copied = Check(hipMemcpyAsync(merged_host.data(), feats,
                                     merged_host.size() * 4,
                                     hipMemcpyDeviceToHost, st),
                      error, "features copy") &&
                Check(hipStreamSynchronize(st), error, "encode sync") &&
                Check(hipGetLastError(), error, "pixtral vision encode");
  free_all();
  if (!good && error != nullptr && error->empty())
    *error = "pixtral vision: a GEMM was refused";
  if (!copied || !good) return false;

  // Layout: each merged row, then [IMG_BREAK] unless it is the last row.
  features->assign(((std::size_t{cols} + 1) * rows - 1) * kProjDim, 0.0F);
  std::size_t out_row = 0;
  for (std::uint32_t r = 0; r < rows; ++r) {
    std::memcpy(features->data() + out_row * kProjDim,
                merged_host.data() + std::size_t{r} * cols * kProjDim,
                std::size_t{cols} * kProjDim * sizeof(float));
    out_row += cols;
    if (r + 1 < rows) {
      std::memcpy(features->data() + out_row * kProjDim,
                  im.img_break_host.data(), kProjDim * sizeof(float));
      ++out_row;
    }
  }
  return true;
}

}  // namespace mbufo::models::nemochonk::vision
