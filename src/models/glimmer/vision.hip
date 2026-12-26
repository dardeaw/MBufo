// Muse Glimmer 1.5 vision encoder, GPU. See vision.hpp.
//
// Reference: llama.cpp tools/mtmd/models/muse-glimmer.cpp. Graph:
//   conv 14x14/14 patch embed (+ bilinear-resized learned position grid) ->
//   window permutation -> LayerNorm(pre_ln) -> 50 x { LayerNorm, q/k/v (+bias),
//   2-D RoPE (first half of the head by column, second half by row, 1-based),
//   attention (32x32-patch windows; every 4th layer and the last one global),
//   o (+bias), +res, LayerNorm, up (+bias), GELU, down (+bias), +res } ->
//   LayerNorm(post_ln) -> inverse permutation -> 2x2 pixel shuffle (channel
//   outer) -> mm.0 -> GELU -> mm.1 -> GELU -> mm.2.
// Weights are held F16 (Q8_0 dequantised on the host at load); GEMMs run F16 in
// / F32 accumulate, the residual stream stays F32. The head size is 96; the
// attention kernel is the 128-wide WMMA flash kernel with the heads zero-padded
// (the padding adds nothing to q.k and the padded output columns are dropped).
#include "src/models/glimmer/vision.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>

#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/llama/kernels/kernels.hpp"

namespace mbufo::models::glimmer::vision {
namespace {

namespace gemm = ::mbufo::core::compute::gemm;
namespace lk = ::mbufo::models::llama::kernels;

constexpr std::uint32_t kHidden = 1536;
constexpr std::uint32_t kFfn = 8960;
constexpr std::uint32_t kHeads = 16;
constexpr std::uint32_t kHeadDim = 96;
constexpr std::uint32_t kFlashDim = 128;
constexpr std::uint32_t kPadWidth = kHeads * kFlashDim;  // 2048
constexpr std::uint32_t kLayers = 50;
constexpr std::uint32_t kPatchK = 3 * kPatch * kPatch;  // 588
constexpr std::uint32_t kPatchKPad = 608;
constexpr std::uint32_t kPosGrid = 32;
constexpr std::uint32_t kWindow = 32;
constexpr std::uint32_t kMergedDim = 4 * kHidden;  // 6144
constexpr std::uint32_t kMlpDim = 4096;
constexpr float kEps = 1e-5F;
constexpr float kRopeTheta = 10000.0F;

bool Check(hipError_t e, std::string* error, const char* what) {
  if (e == hipSuccess) return true;
  if (error != nullptr && error->empty())
    *error = std::string("glimmer vision HIP failure in ") + what + ": " +
             hipGetErrorString(e);
  return false;
}

// ---- flash attention (copied from the Pixtral encoder, head 128) ----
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
constexpr std::uint32_t kQStride = kFlashDim + 8;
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
  const std::size_t stride = static_cast<std::size_t>(heads) * kFlashDim;
  const float* qh = q + head * kFlashDim;
  const float* kh = k + head * kFlashDim;
  const float* vh = v + head * kFlashDim;
  float* oh = out + head * kFlashDim;

  __shared__ __half q_lds[kRows][kQStride];
  __shared__ __half k_lds[kKeys][kQStride];
  __shared__ __half v_lds[kFlashDim][kVtStride];
  __shared__ float s_lds[2][kSTiles][16][kScoreStride];
  __shared__ __half p_lds[kRows][kPStride];
  __shared__ float row_sum[kRows];
  __shared__ float row_scale[kRows];

  for (std::uint32_t i = tid; i < kRows * kFlashDim; i += 256u) {
    const std::uint32_t r = i / kFlashDim;
    const std::uint32_t c = i % kFlashDim;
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
    for (std::uint32_t it = 0; it < kKeys * kFlashDim / 4u / 256u; ++it) {
      const std::uint32_t i = tid + it * 256u;
      const std::uint32_t r = i / (kFlashDim / 4u);
      const std::uint32_t c = (i % (kFlashDim / 4u)) * 4u;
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

// ---- small kernels ---------------------------------------------------------

// y = (x - mean) / sqrt(var + eps) * w + b, one block per row of kHidden.
__global__ void LayerNormKernel(const float* __restrict__ x,
                                const float* __restrict__ w,
                                const float* __restrict__ b,
                                float* __restrict__ y, float eps) {
  const float* row = x + static_cast<std::size_t>(blockIdx.x) * kHidden;
  float* out = y + static_cast<std::size_t>(blockIdx.x) * kHidden;
  __shared__ float red[2][32];
  float s = 0.0F, ss = 0.0F;
  for (std::uint32_t i = threadIdx.x; i < kHidden; i += blockDim.x) {
    const float v = row[i];
    s += v;
    ss += v * v;
  }
  for (int off = 16; off > 0; off >>= 1) {
    s += __shfl_xor(s, off);
    ss += __shfl_xor(ss, off);
  }
  const std::uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5u;
  if (lane == 0) {
    red[0][wave] = s;
    red[1][wave] = ss;
  }
  __syncthreads();
  if (wave == 0) {
    s = lane < blockDim.x / 32 ? red[0][lane] : 0.0F;
    ss = lane < blockDim.x / 32 ? red[1][lane] : 0.0F;
    for (int off = 16; off > 0; off >>= 1) {
      s += __shfl_xor(s, off);
      ss += __shfl_xor(ss, off);
    }
    if (lane == 0) {
      red[0][0] = s;
      red[1][0] = ss;
    }
  }
  __syncthreads();
  const float mean = red[0][0] / kHidden;
  const float var = fmaxf(red[1][0] / kHidden - mean * mean, 0.0F);
  const float rstd = rsqrtf(var + eps);
  for (std::uint32_t i = threadIdx.x; i < kHidden; i += blockDim.x)
    out[i] = (row[i] - mean) * rstd * w[i] + b[i];
}

__global__ void BiasKernel(float* __restrict__ y, const float* __restrict__ bias,
                           std::size_t count, std::uint32_t width) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count) y[i] += bias[i % width];
}

__global__ void GeluErfKernel(float* __restrict__ x, std::size_t count) {
  const std::size_t i =
      static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float v = x[i];
  x[i] = 0.5F * v * (1.0F + erff(v * 0.70710678118654752440F));
}

// dst[r] = src[perm[r]] (rows of `width` floats).
__global__ void GatherRowsKernel(const float* __restrict__ src,
                                 float* __restrict__ dst,
                                 const int* __restrict__ perm,
                                 std::uint32_t width) {
  const float* s = src + static_cast<std::size_t>(perm[blockIdx.x]) * width;
  float* d = dst + static_cast<std::size_t>(blockIdx.x) * width;
  for (std::uint32_t i = threadIdx.x; i < width; i += blockDim.x) d[i] = s[i];
}

// [n][heads*96] -> [n][heads*128] (zero padded); with rope the first 48 dims of
// a head rotate by pos_w and the next 48 by pos_h (adjacent pairs, ggml mode 0,
// frequencies theta^(-2j/48)).
__global__ void PadRopeKernel(const float* __restrict__ in, float* __restrict__ out,
                              const int* __restrict__ pos_w,
                              const int* __restrict__ pos_h, bool rope) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const float* src = in + (static_cast<std::size_t>(tok) * kHeads + head) * kHeadDim;
  float* dst = out + (static_cast<std::size_t>(tok) * kHeads + head) * kFlashDim;
  const float pw = static_cast<float>(pos_w[tok]);
  const float ph = static_cast<float>(pos_h[tok]);
  for (std::uint32_t i = threadIdx.x; i < kFlashDim; i += blockDim.x) {
    if (i >= kHeadDim) {
      dst[i] = 0.0F;
    } else if (!rope) {
      dst[i] = src[i];
    } else {
      const std::uint32_t half = i / 48u;
      const std::uint32_t j = (i % 48u) / 2u;
      const float freq = powf(kRopeTheta, -2.0F * static_cast<float>(j) / 48.0F);
      const float ang = (half == 0 ? pw : ph) * freq;
      float s, c;
      sincosf(ang, &s, &c);
      const std::uint32_t base = half * 48u + 2u * j;
      const float a = src[base], b = src[base + 1];
      dst[i] = (i & 1u) == 0 ? a * c - b * s : a * s + b * c;
    }
  }
}

__global__ void UnpadKernel(const float* __restrict__ in, float* __restrict__ out) {
  const std::uint32_t tok = blockIdx.x;
  const std::uint32_t head = blockIdx.y;
  const float* src = in + (static_cast<std::size_t>(tok) * kHeads + head) * kFlashDim;
  float* dst = out + (static_cast<std::size_t>(tok) * kHeads + head) * kHeadDim;
  for (std::uint32_t i = threadIdx.x; i < kHeadDim; i += blockDim.x) dst[i] = src[i];
}

// merged[o][c*4 + ry*2 + rx] = x[inv_perm[(2*oy+ry)*gw + 2*ox+rx]][c]
__global__ void ShuffleKernel(const float* __restrict__ x,
                              const int* __restrict__ inv_perm,
                              float* __restrict__ merged, std::uint32_t cols,
                              std::uint32_t grid_w) {
  const std::uint32_t o = blockIdx.x;
  const std::uint32_t oy = o / cols, ox = o % cols;
  float* dst = merged + static_cast<std::size_t>(o) * kMergedDim;
  for (std::uint32_t c = threadIdx.x; c < kHidden; c += blockDim.x)
    for (std::uint32_t ry = 0; ry < 2; ++ry)
      for (std::uint32_t rx = 0; rx < 2; ++rx) {
        const std::size_t tok = inv_perm[(2 * oy + ry) * grid_w + 2 * ox + rx];
        dst[c * 4 + ry * 2 + rx] = x[tok * kHidden + c];
      }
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
  Tensor ln1_w, ln1_b, ln2_w, ln2_b;
  Tensor q, k, v, o, up, down;
  Tensor q_b, k_b, v_b, o_b, up_b, down_b;
};

// Pillow-style bilinear (ggml_interpolate, align_corners off) of the learned
// 32x32 position grid to the patch grid, in llama.cpp's axis order:
// pos[t = j0 + gh * j1] with j0 resized along the grid's inner axis to gh and
// j1 along its outer axis to gw (their graph swaps height and width).
void ResizePositions(const float* grid, std::uint32_t gw, std::uint32_t gh,
                     std::vector<float>* out) {
  out->assign(static_cast<std::size_t>(gw) * gh * kHidden, 0.0F);
  const float sf0 = static_cast<float>(gh) / static_cast<float>(kPosGrid);
  const float sf1 = static_cast<float>(gw) / static_cast<float>(kPosGrid);
  auto tap = [](float s, std::int64_t* lo, std::int64_t* hi, float* d) {
    const std::int64_t p = static_cast<std::int64_t>(std::floor(s));
    *lo = std::max<std::int64_t>(0, std::min<std::int64_t>(p, kPosGrid - 1));
    *hi = std::max<std::int64_t>(0, std::min<std::int64_t>(p + 1, kPosGrid - 1));
    *d = std::max(0.0F, std::min(s - static_cast<float>(p), 1.0F));
    // ggml clamps dx against the clamped lower index.
    *d = std::max(0.0F, std::min(s - static_cast<float>(*lo), 1.0F));
  };
  for (std::uint32_t j1 = 0; j1 < gw; ++j1) {
    std::int64_t b0, b1;
    float db;
    tap((static_cast<float>(j1) + 0.5F) / sf1 - 0.5F, &b0, &b1, &db);
    for (std::uint32_t j0 = 0; j0 < gh; ++j0) {
      std::int64_t a0, a1;
      float da;
      tap((static_cast<float>(j0) + 0.5F) / sf0 - 0.5F, &a0, &a1, &da);
      const float* r00 = grid + (a0 + kPosGrid * b0) * kHidden;
      const float* r10 = grid + (a1 + kPosGrid * b0) * kHidden;
      const float* r01 = grid + (a0 + kPosGrid * b1) * kHidden;
      const float* r11 = grid + (a1 + kPosGrid * b1) * kHidden;
      float* dst = out->data() + (static_cast<std::size_t>(j0) + gh * j1) * kHidden;
      for (std::uint32_t e = 0; e < kHidden; ++e)
        dst[e] = r00[e] * (1 - da) * (1 - db) + r10[e] * da * (1 - db) +
                 r01[e] * (1 - da) * db + r11[e] * da * db;
    }
  }
}

}  // namespace

struct Encoder::Impl {
  std::unique_ptr<core::GgufReader> reader;
  hipStream_t stream{nullptr};
  std::vector<Layer> layers;
  Tensor patch_w, pre_w, pre_b, post_w, post_b, mm0, mm1, mm2;
  std::vector<float> pos_grid;
  std::vector<void*> owned;
  std::mutex mutex;

  ~Impl() {
    for (void* p : owned) (void)hipFree(p);
    if (stream != nullptr) (void)hipStreamDestroy(stream);
  }

  bool Upload(Tensor& t, const void* host, std::size_t bytes, core::GgmlType type,
              std::uint64_t in, std::uint64_t out, std::string* error) {
    void* dev = nullptr;
    if (!Check(hipMalloc(&dev, bytes), error, "weight alloc")) return false;
    owned.push_back(dev);
    if (!Check(hipMemcpy(dev, host, bytes, hipMemcpyHostToDevice), error,
               "weight copy"))
      return false;
    t = {dev, bytes, type, in, out};
    return true;
  }

  // Matrix: Q8_0 / F16 / F32 on disk -> F16 on the device. `in` is the GGUF
  // dim 0 (input width), `out` the output width.
  bool Matrix(Tensor& t, const std::string& name, std::uint64_t in,
              std::uint64_t out, std::string* error) {
    const auto* info = reader->FindTensor(name);
    if (info == nullptr) {
      if (error != nullptr) *error = "missing mmproj tensor " + name;
      return false;
    }
    const std::size_t elems = static_cast<std::size_t>(in) * out;
    std::vector<__half> half(elems);
    const auto* bytes = static_cast<const std::uint8_t*>(info->data);
    if (info->type == core::GgmlType::kQ8_0) {
      if (info->size_bytes != elems / 32 * 34) {
        if (error != nullptr) *error = "unexpected Q8_0 size for " + name;
        return false;
      }
      for (std::size_t blk = 0; blk < elems / 32; ++blk) {
        const std::uint8_t* b = bytes + blk * 34;
        std::uint16_t raw;
        std::memcpy(&raw, b, 2);
        __half hs;
        std::memcpy(&hs, &raw, 2);
        const float scale = __half2float(hs);
        const auto* q = reinterpret_cast<const std::int8_t*>(b + 2);
        for (int i = 0; i < 32; ++i)
          half[blk * 32 + i] = __float2half(scale * static_cast<float>(q[i]));
      }
    } else if (info->type == core::GgmlType::kF16 && info->size_bytes == elems * 2) {
      std::memcpy(half.data(), bytes, elems * 2);
    } else if (info->type == core::GgmlType::kF32 && info->size_bytes == elems * 4) {
      const auto* f = reinterpret_cast<const float*>(bytes);
      for (std::size_t i = 0; i < elems; ++i) half[i] = __float2half(f[i]);
    } else {
      if (error != nullptr) *error = "unsupported mmproj tensor type for " + name;
      return false;
    }
    return Upload(t, half.data(), elems * 2, core::GgmlType::kF16, in, out, error);
  }

  bool Vector(Tensor& t, const std::string& name, std::uint64_t n,
              std::string* error) {
    const auto* info = reader->FindTensor(name);
    if (info == nullptr || info->type != core::GgmlType::kF32 ||
        info->size_bytes != n * 4) {
      if (error != nullptr) *error = "bad mmproj vector " + name;
      return false;
    }
    return Upload(t, info->data, info->size_bytes, core::GgmlType::kF32, n, 1, error);
  }

  bool Linear(const Tensor& w, const float* x, float* y, std::uint32_t n,
              std::uint32_t m, std::uint32_t k, __half* x16) {
    if (n <= 8) {
      gemm::GemvBatched(w.dev, static_cast<int>(w.type), w.RowBytes(), k, x, y, n,
                        m, 0.0F, stream);
      return true;
    }
    lk::F32ToF16(x, x16, static_cast<std::size_t>(n) * k, stream);
    return gemm::UnquantizedF16Gemm(w.dev, x16, y, n, m, k, stream);
  }
  bool LinearBias(const Tensor& w, const Tensor& b, const float* x, float* y,
                  std::uint32_t n, std::uint32_t m, std::uint32_t k, __half* x16) {
    const bool ok = Linear(w, x, y, n, m, k, x16);
    const std::size_t count = static_cast<std::size_t>(n) * m;
    hipLaunchKernelGGL(BiasKernel, dim3((count + 255) / 256), dim3(256), 0, stream,
                       y, static_cast<const float*>(b.dev), count, m);
    return ok;
  }
  void LayerNorm(const float* x, const Tensor& w, const Tensor& b, float* y,
                 std::uint32_t n) {
    hipLaunchKernelGGL(LayerNormKernel, dim3(n), dim3(256), 0, stream, x,
                       static_cast<const float*>(w.dev),
                       static_cast<const float*>(b.dev), y, kEps);
  }
};

Encoder::~Encoder() = default;

std::unique_ptr<Encoder> Encoder::Load(const std::string& path, std::string* error) {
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
  const std::string projector(r.GetMetadataString("clip.vision.projector_type").value_or(""));
  if (r.GetMetadataString("general.architecture") != "clip" ||
      (projector != "muse-glimmer-1.5" && projector != "muse-glimmer") ||
      U32("clip.vision.embedding_length") != kHidden ||
      U32("clip.vision.feed_forward_length") != kFfn ||
      U32("clip.vision.attention.head_count") != kHeads ||
      U32("clip.vision.block_count") != kLayers ||
      U32("clip.vision.patch_size") != kPatch ||
      U32("clip.vision.spatial_merge_size") != kMerge ||
      U32("clip.vision.projection_dim") != Encoder::kProjDim) {
    if (error != nullptr) *error = "unsupported Muse Glimmer mmproj metadata";
    return nullptr;
  }
  if (!Check(hipStreamCreate(&im.stream), error, "stream")) return nullptr;

  {  // patch_embd [14,14,3,1536] F32: rows [c][y][x], K = 588 padded to 608.
    const auto* info = r.FindTensor("v.patch_embd.weight");
    if (info == nullptr || info->type != core::GgmlType::kF32 ||
        info->size_bytes != std::size_t{kHidden} * kPatchK * 4) {
      if (error != nullptr) *error = "bad v.patch_embd.weight";
      return nullptr;
    }
    std::vector<__half> padded(std::size_t{kHidden} * kPatchKPad, __float2half(0.0F));
    const float* src = static_cast<const float*>(info->data);
    for (std::size_t o = 0; o < kHidden; ++o)
      for (std::size_t k = 0; k < kPatchK; ++k)
        padded[o * kPatchKPad + k] = __float2half(src[o * kPatchK + k]);
    if (!im.Upload(im.patch_w, padded.data(), padded.size() * 2,
                   core::GgmlType::kF16, kPatchKPad, kHidden, error))
      return nullptr;
  }
  {
    const auto* info = r.FindTensor("v.position_embd.weight");
    if (info == nullptr || info->type != core::GgmlType::kF32 ||
        info->size_bytes != std::size_t{kPosGrid} * kPosGrid * kHidden * 4) {
      if (error != nullptr) *error = "bad v.position_embd.weight";
      return nullptr;
    }
    im.pos_grid.resize(std::size_t{kPosGrid} * kPosGrid * kHidden);
    std::memcpy(im.pos_grid.data(), info->data, info->size_bytes);
  }
  if (!im.Vector(im.pre_w, "v.pre_ln.weight", kHidden, error) ||
      !im.Vector(im.pre_b, "v.pre_ln.bias", kHidden, error) ||
      !im.Vector(im.post_w, "v.post_ln.weight", kHidden, error) ||
      !im.Vector(im.post_b, "v.post_ln.bias", kHidden, error) ||
      !im.Matrix(im.mm0, "mm.0.weight", kMergedDim, kMlpDim, error) ||
      !im.Matrix(im.mm1, "mm.1.weight", kMlpDim, kMlpDim, error) ||
      !im.Matrix(im.mm2, "mm.2.weight", kMlpDim, Encoder::kProjDim, error))
    return nullptr;
  im.layers.resize(kLayers);
  for (std::uint32_t i = 0; i < kLayers; ++i) {
    auto& L = im.layers[i];
    const std::string p = "v.blk." + std::to_string(i) + ".";
    if (!im.Vector(L.ln1_w, p + "ln1.weight", kHidden, error) ||
        !im.Vector(L.ln1_b, p + "ln1.bias", kHidden, error) ||
        !im.Vector(L.ln2_w, p + "ln2.weight", kHidden, error) ||
        !im.Vector(L.ln2_b, p + "ln2.bias", kHidden, error) ||
        !im.Matrix(L.q, p + "attn_q.weight", kHidden, kHidden, error) ||
        !im.Matrix(L.k, p + "attn_k.weight", kHidden, kHidden, error) ||
        !im.Matrix(L.v, p + "attn_v.weight", kHidden, kHidden, error) ||
        !im.Matrix(L.o, p + "attn_out.weight", kHidden, kHidden, error) ||
        !im.Matrix(L.up, p + "ffn_up.weight", kHidden, kFfn, error) ||
        !im.Matrix(L.down, p + "ffn_down.weight", kFfn, kHidden, error) ||
        !im.Vector(L.q_b, p + "attn_q.bias", kHidden, error) ||
        !im.Vector(L.k_b, p + "attn_k.bias", kHidden, error) ||
        !im.Vector(L.v_b, p + "attn_v.bias", kHidden, error) ||
        !im.Vector(L.o_b, p + "attn_out.bias", kHidden, error) ||
        !im.Vector(L.up_b, p + "ffn_up.bias", kFfn, error) ||
        !im.Vector(L.down_b, p + "ffn_down.bias", kHidden, error))
      return nullptr;
  }
  std::size_t resident = 0;
  for (void* p : im.owned) {
    (void)p;
  }
  // Rough resident size: F16 matrices dominate.
  resident = std::size_t{kLayers} * (4 * kHidden * kHidden + 2 * kHidden * kFfn) * 2 +
             (std::size_t{kMergedDim} * kMlpDim + std::size_t{kMlpDim} * kMlpDim +
              std::size_t{kMlpDim} * Encoder::kProjDim) * 2;
  if (!Check(hipStreamSynchronize(im.stream), error, "load sync")) return nullptr;
  enc->resident_bytes_ = resident;
  enc->identity_ = "glimmer-vision-v1/" +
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

  // Window permutation (llama.cpp sp_perm), window sizes, positions.
  std::vector<std::int32_t> perm, inv(N), pos_w, pos_h;
  std::vector<std::uint32_t> win_len;
  perm.reserve(N);
  for (std::uint32_t wy = 0; wy * kWindow < gh; ++wy)
    for (std::uint32_t wx = 0; wx * kWindow < gw; ++wx) {
      std::uint32_t cnt = 0;
      for (std::uint32_t hh = 0; hh < kWindow; ++hh)
        for (std::uint32_t ww = 0; ww < kWindow; ++ww) {
          const std::uint32_t gy = wy * kWindow + hh, gx = wx * kWindow + ww;
          if (gy < gh && gx < gw) {
            perm.push_back(static_cast<std::int32_t>(gy * gw + gx));
            ++cnt;
          }
        }
      if (cnt > 0) win_len.push_back(cnt);
    }
  pos_w.resize(N);
  pos_h.resize(N);
  for (std::size_t i = 0; i < N; ++i) {
    const std::int32_t orig = perm[i];
    pos_w[i] = orig % static_cast<std::int32_t>(gw) + 1;
    pos_h[i] = orig / static_cast<std::int32_t>(gw) + 1;
    inv[static_cast<std::size_t>(orig)] = static_cast<std::int32_t>(i);
  }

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
        *qp = nullptr, *kp = nullptr, *vp = nullptr, *cp = nullptr,
        *ctx = nullptr, *tmp = nullptr, *g1 = nullptr, *merged = nullptr,
        *hid = nullptr, *hid2 = nullptr, *feats = nullptr, *pos = nullptr;
  int *d_perm = nullptr, *d_inv = nullptr, *d_pw = nullptr, *d_ph = nullptr;
  __half* x16 = nullptr;
  auto F = [&](float** p, std::size_t floats) {
    return alloc(reinterpret_cast<void**>(p), floats * 4);
  };
  auto I = [&](int** p, std::size_t n) {
    return alloc(reinterpret_cast<void**>(p), n * 4);
  };
  const bool ok =
      F(&h, N * kHidden) && F(&x, N * kHidden) && F(&q, N * kHidden) &&
      F(&k, N * kHidden) && F(&v, N * kHidden) && F(&qp, N * kPadWidth) &&
      F(&kp, N * kPadWidth) && F(&vp, N * kPadWidth) && F(&cp, N * kPadWidth) &&
      F(&ctx, N * kHidden) && F(&tmp, N * kHidden) && F(&g1, N * kFfn) &&
      F(&pos, N * kHidden) && F(&merged, M * kMergedDim) && F(&hid, M * kMlpDim) &&
      F(&hid2, M * kMlpDim) && F(&feats, M * Encoder::kProjDim) &&
      I(&d_perm, N) && I(&d_inv, N) && I(&d_pw, N) && I(&d_ph, N) &&
      alloc(reinterpret_cast<void**>(&x16),
            N * std::max<std::size_t>({kFfn, kPatchKPad, kMergedDim}) * 2);
  if (!ok) {
    free_all();
    if (error != nullptr) *error = "glimmer vision: out of device memory";
    return false;
  }
  auto up = [&](void* dst, const void* src, std::size_t bytes) {
    return hipMemcpyAsync(dst, src, bytes, hipMemcpyHostToDevice, st) == hipSuccess;
  };
  std::vector<float> pos_host;
  ResizePositions(im.pos_grid.data(), gw, gh, &pos_host);
  bool good = up(d_perm, perm.data(), N * 4) && up(d_inv, inv.data(), N * 4) &&
              up(d_pw, pos_w.data(), N * 4) && up(d_ph, pos_h.data(), N * 4) &&
              up(pos, pos_host.data(), pos_host.size() * 4);

  // Patch embedding: host patchify (planar CHW -> [N][608] rows of [c][y][x]).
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
    if (!gemm::UnquantizedF16Gemm(im.patch_w.dev, x16, tmp, N, kHidden, kPatchKPad, st)) {
      free_all();
      if (error != nullptr) *error = "glimmer patch GEMM refused";
      return false;
    }
  }
  lk::ResidualAdd(pos, tmp, N * kHidden, st);  // tmp = patches + positions
  hipLaunchKernelGGL(GatherRowsKernel, dim3(N), dim3(256), 0, st, tmp, h, d_perm,
                     kHidden);
  im.LayerNorm(h, im.pre_w, im.pre_b, h, N);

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
  for (std::uint32_t il = 0; il < kLayers && good; ++il) {
    const auto& L = im.layers[il];
    const bool global = il + 1 == kLayers || (il + 1) % 4 == 0;
    im.LayerNorm(h, L.ln1_w, L.ln1_b, x, N);
    good &= im.LinearBias(L.q, L.q_b, x, q, N, kHidden, kHidden, x16);
    good &= im.LinearBias(L.k, L.k_b, x, k, N, kHidden, kHidden, x16);
    good &= im.LinearBias(L.v, L.v_b, x, v, N, kHidden, kHidden, x16);
    tick("qkv");
    hipLaunchKernelGGL(PadRopeKernel, dim3(N, kHeads), dim3(128), 0, st, q, qp, d_pw, d_ph, true);
    hipLaunchKernelGGL(PadRopeKernel, dim3(N, kHeads), dim3(128), 0, st, k, kp, d_pw, d_ph, true);
    hipLaunchKernelGGL(PadRopeKernel, dim3(N, kHeads), dim3(128), 0, st, v, vp, d_pw, d_ph, false);
    tick("rope");
    if (global) {
      hipLaunchKernelGGL(FlashD128Kernel, dim3((N + kRows - 1) / kRows, kHeads),
                         dim3(256), 0, st, qp, kp, vp, cp,
                         static_cast<std::uint32_t>(N), kHeads, scale);
    } else {
      std::size_t off = 0;
      for (const std::uint32_t len : win_len) {
        const std::size_t at = off * kPadWidth;
        hipLaunchKernelGGL(FlashD128Kernel, dim3((len + kRows - 1) / kRows, kHeads),
                           dim3(256), 0, st, qp + at, kp + at, vp + at, cp + at,
                           len, kHeads, scale);
        off += len;
      }
    }
    tick("attn");
    hipLaunchKernelGGL(UnpadKernel, dim3(N, kHeads), dim3(96), 0, st, cp, ctx);
    good &= im.LinearBias(L.o, L.o_b, ctx, tmp, N, kHidden, kHidden, x16);
    lk::ResidualAdd(tmp, h, N * kHidden, st);
    tick("o");
    im.LayerNorm(h, L.ln2_w, L.ln2_b, x, N);
    good &= im.LinearBias(L.up, L.up_b, x, g1, N, kFfn, kHidden, x16);
    hipLaunchKernelGGL(GeluErfKernel, dim3((N * kFfn + 255) / 256), dim3(256), 0, st,
                       g1, N * kFfn);
    tick("up");
    good &= im.LinearBias(L.down, L.down_b, g1, tmp, N, kHidden, kFfn, x16);
    lk::ResidualAdd(tmp, h, N * kHidden, st);
    tick("down");
  }

  if (good) {
    im.LayerNorm(h, im.post_w, im.post_b, x, N);
    hipLaunchKernelGGL(ShuffleKernel, dim3(M), dim3(256), 0, st, x, d_inv, merged,
                       cols, gw);
    good &= im.Linear(im.mm0, merged, hid, M, kMlpDim, kMergedDim, x16);
    hipLaunchKernelGGL(GeluErfKernel, dim3((M * kMlpDim + 255) / 256), dim3(256), 0,
                       st, hid, M * kMlpDim);
    good &= im.Linear(im.mm1, hid, hid2, M, kMlpDim, kMlpDim, x16);
    hipLaunchKernelGGL(GeluErfKernel, dim3((M * kMlpDim + 255) / 256), dim3(256), 0,
                       st, hid2, M * kMlpDim);
    good &= im.Linear(im.mm2, hid2, feats, M, Encoder::kProjDim, kMlpDim, x16);
  }
  tick("tail");
  if (trace) {
    std::cerr << "[glimmer-vision] N=" << N << " M=" << M;
    for (const auto& [name, ms] : times)
      std::cerr << ' ' << name << '=' << static_cast<int>(ms) << "ms";
    std::cerr << '\n';
  }
  features->assign(M * Encoder::kProjDim, 0.0F);
  const bool copied =
      Check(hipMemcpyAsync(features->data(), feats, features->size() * 4,
                           hipMemcpyDeviceToHost, st), error, "features copy") &&
      Check(hipStreamSynchronize(st), error, "encode sync") &&
      Check(hipGetLastError(), error, "glimmer vision encode");
  free_all();
  if (!good && error != nullptr && error->empty())
    *error = "glimmer vision: a GEMM was refused or an upload failed";
  return copied && good;
}

}  // namespace mbufo::models::glimmer::vision