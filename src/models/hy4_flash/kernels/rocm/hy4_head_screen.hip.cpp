// A screened LM head (hy4_kernels.h, hy4_head_*): a two-bit sketch of a BF16
// head bounds every logit from above, and only rows whose bound reaches the
// best exact score are computed from the head itself. The sketch, its dither
// and its bound are adapted from Gufo's qwen4exp head sketch (UPSTREAM.md).
//
// Sketch. Values come in blocks of 32 with a scale s >= max |w|. With u_j in
// [0, 1) fixed per column j, a value's code is c = floor(1.5 (w / s + 1) + u_j)
// in 0..3 and stands for w' = s ((c + 0.5 - u_j) / 1.5 - 1). Over the draw of
// u_j, w - w' is uniform in +-s / 3 and independent between columns, so a
// row's error is sub-Gaussian with variance sum_b s_b^2 |x_b|^2 / 27 and
// exceeds kDeviations of it with a probability of at most 2^-50.
//
// Activations are rounded to eight bits per block for the integer dot
// products. That error is bounded outright: at most sqrt(32) s_b |x_b - x'_b|
// per block.

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "hy4_kernels.h"

namespace {

constexpr int kCols = HY4_HEAD_SCREEN_COLS;
constexpr int kValues = 32;                   // per block
constexpr int kColBlocks = kCols / kValues;   // 96
constexpr int kLaneBlocks = kColBlocks / 32;  // blocks per lane of a row
constexpr int kRecord = 2 * kLaneBlocks + 1;  // words per lane of a row
constexpr int kWaveRows = 8;
constexpr int kThreads = 256;
constexpr int kBlockRows = kThreads / 32 * kWaveRows;  // 64
constexpr int kMaxTokens = 8;                          // per screen launch
constexpr float kDeviations = 8.3256f;                 // sqrt(100 ln 2)
constexpr float kRounding = 2e-3f;  // FP32 sums of either side
constexpr float kSlack = kDeviations * 0.1924501f + kRounding;
constexpr float kMargin = 2e-5f;
// A scale's 10-bit code counts steps of 2^18 float bits (32 per octave) from
// 2^-24, so scales reach 2^8.
constexpr int kScaleShift = 18;
constexpr uint32_t kScaleBase = 0x33800000u;
constexpr uint32_t kScaleMax = 1023;

static_assert(kCols % 1024 == 0 && kLaneBlocks == 3);

__device__ __forceinline__ float Dither(uint32_t column) {
  uint32_t h = (column + 1) * 0x9E3779B9u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  return ((float)(h >> 16) + 0.5f) * 0x1p-16f;
}

__device__ __forceinline__ float ScaleOf(uint32_t code) {
  return __uint_as_float(kScaleBase + (code << kScaleShift));
}

// One block of an input: its values in code order, the factor of the codes'
// dot product, what every row adds per unit of scale (the dither's part and
// the rounding bound) and the squared norm.
struct InputBlock {
  int q[8];
  float scale, add, square, pad;
};

struct Shard {
  float score;
  int32_t row;
};

// The scratch: the prepared inputs, two sets of shards, filtered-sampling
// scratch, and the bounds.
constexpr uint32_t kShards = 128;
constexpr uint32_t kMaxFilterCand = 4096;
struct Scratch {
  InputBlock input[HY4_HEAD_SCREEN_TOKENS][kColBlocks];
  Shard nominee[HY4_HEAD_SCREEN_TOKENS][kShards];
  Shard best[HY4_HEAD_SCREEN_TOKENS][kShards];
  Shard filter_nom[2 * kShards];
  Shard filter_cand[kMaxFilterCand];
  uint32_t filter_count;
  float filter_threshold;
};
__device__ __host__ __forceinline__ float* Bounds(Scratch* s) {
  return reinterpret_cast<float*>(s + 1);
}

// Thread i encodes lane i % 32 of row i / 32.
__global__ void __launch_bounds__(kThreads)
    SketchKernel(const uint16_t* __restrict__ w, uint32_t rows,
                 uint32_t* __restrict__ sketch, int32_t* __restrict__ bad) {
  const uint64_t i = (uint64_t)blockIdx.x * kThreads + threadIdx.x;
  if (i >= (uint64_t)rows * 32)
    return;
  const uint32_t lane = i % 32;
  const uint16_t* row = w + i / 32 * kCols;
  uint32_t scales = 0;
  for (int b = 0; b < kLaneBlocks; ++b) {
    const uint32_t col = (lane + 32 * b) * kValues;
    float v[kValues];
    uint32_t top = 0;
#pragma unroll
    for (int j = 0; j < kValues; ++j) {
      const uint32_t bits = (uint32_t)row[col + j] << 16;
      v[j] = __uint_as_float(bits);
      top = max(top, bits & 0x7fffffffu);
    }
    uint32_t code =
        top <= kScaleBase
            ? 0u
            : (top - kScaleBase + (1u << kScaleShift) - 1) >> kScaleShift;
    if (code > kScaleMax) {
      *bad = 1;
      code = kScaleMax;
    }
    const float inv = 1.0f / ScaleOf(code);
    uint32_t words[2] = {};
#pragma unroll
    for (int j = 0; j < kValues; ++j) {
      const float at = 1.5f * (v[j] * inv + 1.0f) + Dither(col + j);
      const int c = min(max((int)floorf(at), 0), 3);
      words[j / 16] |= (uint32_t)c << (8 * (j % 4) + 2 * (j % 16 / 4));
    }
    sketch[i * kRecord + 2 * b] = words[0];
    sketch[i * kRecord + 2 * b + 1] = words[1];
    scales |= code << (10 * b);
  }
  sketch[i * kRecord + 2 * kLaneBlocks] = scales;
}

// Block t prepares input t, a thread per block of values.
__global__ void __launch_bounds__(kColBlocks)
    PrepareKernel(const float* __restrict__ x, Scratch* __restrict__ s) {
  const uint32_t b = threadIdx.x;
  const float* v = x + (uint64_t)blockIdx.x * kCols + b * kValues;
  float top = 0.0f;
  for (int j = 0; j < kValues; ++j)
    top = fmaxf(top, fabsf(v[j]));
  const float d = top / 127.0f, inv = top > 0.0f ? 127.0f / top : 0.0f;
  InputBlock out = {};
  float dither = 0.0f, square = 0.0f, error = 0.0f;
  for (int j = 0; j < kValues; ++j) {
    const int q = (int)rintf(v[j] * inv);
    const float r = d * (float)q, e = v[j] - r;
    out.q[j / 4] |= (int)((uint32_t)(q & 0xff) << (8 * (j % 4)));
    dither += ((0.5f - Dither(b * kValues + j)) / 1.5f - 1.0f) * r;
    square += r * r;
    error += e * e;
  }
  out.scale = d / 1.5f;
  out.add = dither + 5.656855f * sqrtf(error);
  out.square = square;
  s->input[blockIdx.x][b] = out;
}

template<int kOffset>
__device__ __forceinline__ float XorLane(float v) {
  const int x = __float_as_int(v);
  if constexpr (kOffset == 16)
    return __int_as_float(__builtin_amdgcn_permlanex16(
        x, x, 0x76543210, 0xfedcba98, false, false));
  else
    return __int_as_float(
        __builtin_amdgcn_update_dpp(0, x, 0x160 | kOffset, 0xF, 0xF, false));
}

// Sums v[r] over the wave; lanes 4r .. 4r + 3 receive row r's (r by the lane
// bits 16, 8, 4 from the top).
__device__ __forceinline__ float RowSums(float (&v)[kWaveRows], int lane) {
  const bool a = lane & 16, b = lane & 8, c = lane & 4;
#pragma unroll
  for (int r = 0; r < 4; ++r)
    v[r] = (a ? v[r + 4] : v[r]) + XorLane<16>(a ? v[r] : v[r + 4]);
#pragma unroll
  for (int r = 0; r < 2; ++r)
    v[r] = (b ? v[r + 2] : v[r]) + XorLane<8>(b ? v[r] : v[r + 2]);
  float s = (c ? v[1] : v[0]) + XorLane<4>(c ? v[0] : v[1]);
  s += XorLane<2>(s);
  return s + XorLane<1>(s);
}

struct __attribute__((packed, aligned(4))) Record {
  uint32_t word[kRecord];
};

// Upper bounds of 64 rows' logits for `n` <= kTokens inputs from input t0 on.
template<int kTokens>
__global__ void __launch_bounds__(kThreads)
    ScreenKernel(const uint32_t* __restrict__ sketch, uint32_t rows, uint32_t n,
                 uint32_t t0, Scratch* __restrict__ s) {
  __shared__ InputBlock staged[kTokens][kColBlocks];
  const int lane = threadIdx.x % 32;
  const uint32_t row0 = blockIdx.x * kBlockRows + threadIdx.x / 32 * kWaveRows;
  Record rec[kWaveRows];
#pragma unroll
  for (int r = 0; r < kWaveRows; ++r)
    rec[r] = reinterpret_cast<const Record*>(
        sketch)[(uint64_t)(row0 + r) * 32 + lane];
  for (uint32_t i = threadIdx.x; i < n * kColBlocks; i += kThreads)
    staged[i / kColBlocks][i % kColBlocks] =
        s->input[t0 + i / kColBlocks][i % kColBlocks];
  __syncthreads();
  float* out = Bounds(s);
#pragma unroll 1
  for (uint32_t t = 0; t < n; ++t) {
    float upper[kWaveRows] = {}, square[kWaveRows] = {};
#pragma unroll
    for (int b = 0; b < kLaneBlocks; ++b) {
      const InputBlock x = staged[t][lane + 32 * b];
#pragma unroll
      for (int r = 0; r < kWaveRows; ++r) {
        int dot = 0;
#pragma unroll
        for (int p = 0; p < 8; ++p)
          dot = __builtin_amdgcn_sudot4(
              false,
              (rec[r].word[2 * b + p / 4] >> (2 * (p % 4))) & 0x03030303u, true,
              x.q[p], dot, false);
        const float scale =
            ScaleOf((rec[r].word[2 * kLaneBlocks] >> (10 * b)) & kScaleMax);
        upper[r] += scale * (x.scale * (float)dot + x.add);
        square[r] += scale * scale * x.square;
      }
    }
    const float v = RowSums(upper, lane);
    const float c = kSlack * sqrtf(RowSums(square, lane));
    if (lane % 4 == 0)
      out[(uint64_t)(t0 + t) * rows + row0 + lane / 4] =
          v + c + kMargin * (fabsf(v) + c);
  }
}

// ---------------------------------------------------------------- selection

constexpr int kExactWaves = 4;

// The logit of `row` as hy4_gemv_float computes a BF16 row, bit for bit; the
// first kExactWaves waves of the block take part and every thread returns it.
__device__ __forceinline__ float ExactLogit(const uint16_t* __restrict__ w,
                                            const float* __restrict__ x,
                                            uint32_t row, float* part) {
  const uint32_t lane = threadIdx.x % 32, wave = threadIdx.x / 32;
  constexpr uint32_t kLen = kCols / kExactWaves;
  if (wave < kExactWaves) {
    const uint16_t* wr = w + (uint64_t)row * kCols;
    float acc = 0.0f;
#pragma unroll
    for (uint32_t i = wave * kLen + lane * 8; i < (wave + 1) * kLen; i += 256) {
      const uint4 raw = *(const uint4*)(wr + i);
      const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
      float v[8];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        v[2 * j] = __uint_as_float(u[j] << 16);
        v[2 * j + 1] = __uint_as_float(u[j] & 0xffff0000u);
      }
      const float4 xa = *(const float4*)(x + i);
      const float4 xb = *(const float4*)(x + i + 4);
      acc += v[0] * xa.x + v[1] * xa.y + v[2] * xa.z + v[3] * xa.w +
             v[4] * xb.x + v[5] * xb.y + v[6] * xb.z + v[7] * xb.w;
    }
    for (int o = 16; o > 0; o >>= 1)
      acc += __shfl_xor(acc, o);
    if (lane == 0)
      part[wave] = acc;
  }
  __syncthreads();
  float sum = 0.0f;
#pragma unroll
  for (int j = 0; j < kExactWaves; ++j)
    sum += part[j];
  __syncthreads();
  return sum;
}

// Row i's Gumbel noise for a draw: -log(E) of an exponential E from 32 hashed
// bits. log1p keeps small E, the likely winners, at full precision.
__device__ __forceinline__ float Gumbel(uint64_t seed, uint32_t i) {
  uint64_t h = seed + (uint64_t)(i + 1) * 0x9E3779B97F4A7C15ull;
  h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ull;
  h = (h ^ (h >> 27)) * 0x94D049BB133111EBull;
  h ^= h >> 31;
  const float v = ((float)(uint32_t)(h >> 32) + 0.5f) * 0x1p-32f;
  return -logf(-log1pf(-fminf(v, 0.99999994f)));
}

__device__ __forceinline__ bool Allowed(const uint32_t* mask, uint32_t i) {
  return !mask || (mask[i >> 5] >> (i & 31)) & 1u;
}

__device__ __forceinline__ bool Better(const Shard& a, const Shard& b) {
  return a.row >= 0 && (b.row < 0 || a.score > b.score ||
                        (a.score == b.score && a.row < b.row));
}

// The block's best entry, in e[0].
__device__ __forceinline__ void Tournament(Shard* e) {
  __syncthreads();
  for (uint32_t o = kThreads / 2; o > 0; o >>= 1) {
    if (threadIdx.x < o && Better(e[threadIdx.x + o], e[threadIdx.x]))
      e[threadIdx.x] = e[threadIdx.x + o];
    __syncthreads();
  }
}

// Block (b, t): among rows b, b + kShards, ... of input t0 + t, the exact
// score of the one with the largest bound.
__global__ void __launch_bounds__(kThreads)
    NominateKernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                   uint32_t rows, uint32_t t0,
                   const uint32_t* __restrict__ mask, float temperature,
                   uint64_t seed, Scratch* __restrict__ s) {
  __shared__ Shard e[kThreads];
  __shared__ float part[kExactWaves];
  const uint32_t t = t0 + blockIdx.y;
  const float* bounds = Bounds(s) + (uint64_t)t * rows;
  Shard mine{0.0f, -1};
  for (uint32_t i = blockIdx.x + threadIdx.x * kShards; i < rows;
       i += kThreads * kShards) {
    if (!Allowed(mask, i))
      continue;
    float v = bounds[i];
    if (temperature > 0.0f)
      v += temperature * Gumbel(seed, i);
    const Shard c{v, (int32_t)i};
    if (isfinite(v) && Better(c, mine))
      mine = c;
  }
  e[threadIdx.x] = mine;
  Tournament(e);
  const int32_t row = e[0].row;
  Shard out{0.0f, -1};
  if (row >= 0) {
    out.score = ExactLogit(w, x + (uint64_t)t * kCols, row, part);
    out.row = isfinite(out.score) ? row : -1;
    if (temperature > 0.0f)
      out.score += temperature * Gumbel(seed, row);
  }
  if (threadIdx.x == 0)
    s->nominee[t][blockIdx.x] = out;
}

// Block (b, t): the best exact score among its rows whose bound reaches the
// best nominee's.
__global__ void __launch_bounds__(kThreads)
    RescoreKernel(const uint16_t* __restrict__ w, const float* __restrict__ x,
                  uint32_t rows, uint32_t t0, const uint32_t* __restrict__ mask,
                  float temperature, uint64_t seed, Scratch* __restrict__ s) {
  __shared__ Shard e[kThreads];
  __shared__ float part[kExactWaves];
  __shared__ uint32_t count;
  __shared__ uint16_t list[HY4_HEAD_SCREEN_MAX_ROWS / kShards];
  const uint32_t t = t0 + blockIdx.y;
  const float* bounds = Bounds(s) + (uint64_t)t * rows;
  if (threadIdx.x == 0)
    count = 0;
  e[threadIdx.x] =
      threadIdx.x < kShards ? s->nominee[t][threadIdx.x] : Shard{0.0f, -1};
  Tournament(e);
  const Shard top = e[0];
  __syncthreads();
  // The noise may round differently here than in the nominating kernel.
  const float threshold =
      top.row < 0 ? -INFINITY : top.score - 1e-5f * (1.0f + fabsf(top.score));
  for (uint32_t k = threadIdx.x; blockIdx.x + k * kShards < rows;
       k += kThreads) {
    const uint32_t i = blockIdx.x + k * kShards;
    if (!Allowed(mask, i))
      continue;
    float v = bounds[i];
    if (temperature > 0.0f)
      v += temperature * Gumbel(seed, i);
    if (!(v < threshold))
      list[atomicAdd(&count, 1u)] = (uint16_t)k;
  }
  __syncthreads();
  const uint32_t n = count;
  Shard best{0.0f, -1};
  for (uint32_t j = 0; j < n; ++j) {
    const uint32_t row = blockIdx.x + list[j] * kShards;
    Shard c{ExactLogit(w, x + (uint64_t)t * kCols, row, part), (int32_t)row};
    if (!isfinite(c.score))
      continue;
    if (temperature > 0.0f)
      c.score += temperature * Gumbel(seed, row);
    if (Better(c, best))
      best = c;
  }
  if (threadIdx.x == 0)
    s->best[t][blockIdx.x] = best;
}

__global__ void __launch_bounds__(kThreads)
    FinishKernel(uint32_t t0, const Scratch* __restrict__ s,
                 int32_t* __restrict__ out) {
  __shared__ Shard e[kThreads];
  e[threadIdx.x] = threadIdx.x < kShards ? s->best[t0 + blockIdx.x][threadIdx.x]
                                         : Shard{0.0f, -1};
  Tournament(e);
  if (threadIdx.x == 0)
    out[blockIdx.x] = e[0].row;
}

// Bitonic sort of N power-of-two Shards in shared memory, best first (Better).
template<uint32_t kN>
__device__ __forceinline__ void BitonicSort(Shard* a) {
  for (uint32_t k = 2; k <= kN; k <<= 1) {
    for (uint32_t j = k >> 1; j > 0; j >>= 1) {
      for (uint32_t i = threadIdx.x; i < kN; i += kThreads) {
        const uint32_t ixj = i ^ j;
        if (ixj > i) {
          const bool asc = (i & k) == 0;
          const bool swap = asc ? Better(a[ixj], a[i]) : Better(a[i], a[ixj]);
          if (swap) {
            const Shard tmp = a[i];
            a[i] = a[ixj];
            a[ixj] = tmp;
          }
        }
      }
      __syncthreads();
    }
  }
}

// Block b: nominates the top 1 (when two == 0) or top 2 (when two == 1) rows
// by upper bound in shard b and scores them with ExactLogit.
__global__ void __launch_bounds__(kThreads)
    FilterNominateKernel(const uint16_t* __restrict__ w,
                         const float* __restrict__ x, uint32_t rows, uint32_t t,
                         const uint32_t* __restrict__ mask, int two,
                         Scratch* __restrict__ s) {
  __shared__ Shard e[kThreads];
  __shared__ float part[kExactWaves];
  const float* bounds = Bounds(s) + (uint64_t)t * rows;
  Shard best1{0.0f, -1}, best2{0.0f, -1};
  for (uint32_t i = blockIdx.x + threadIdx.x * kShards; i < rows;
       i += kThreads * kShards) {
    if (!Allowed(mask, i))
      continue;
    const float v = bounds[i];
    if (!isfinite(v))
      continue;
    const Shard c{v, (int32_t)i};
    if (Better(c, best1)) {
      best2 = best1;
      best1 = c;
    } else if (two && Better(c, best2)) {
      best2 = c;
    }
  }
  e[threadIdx.x] = best1;
  Tournament(e);
  const int32_t row1 = e[0].row;
  Shard out1{0.0f, -1};
  if (row1 >= 0) {
    out1.score = ExactLogit(w, x + (uint64_t)t * kCols, row1, part);
    out1.row = isfinite(out1.score) ? row1 : -1;
  }
  if (!two) {
    if (threadIdx.x == 0)
      s->filter_nom[blockIdx.x] = out1;
    return;
  }
  // Second best in shard: replace the winning thread's best1 with its best2.
  e[threadIdx.x] = (best1.row == row1) ? best2 : best1;
  Tournament(e);
  const int32_t row2 = e[0].row;
  Shard out2{0.0f, -1};
  if (row2 >= 0) {
    out2.score = ExactLogit(w, x + (uint64_t)t * kCols, row2, part);
    out2.row = isfinite(out2.score) ? row2 : -1;
  }
  if (threadIdx.x == 0) {
    s->filter_nom[2 * blockIdx.x] = out1;
    s->filter_nom[2 * blockIdx.x + 1] = out2;
  }
}

// Single block: computes the lower-bound cutoff from nominated exact logits.
__global__ void __launch_bounds__(kThreads)
    FilterThresholdKernel(int32_t top_k, int32_t min_keep, float temperature,
                          float min_p, Scratch* __restrict__ s) {
  __shared__ Shard a[2 * kShards];
  if (threadIdx.x == 0)
    s->filter_count = 0;
  if (top_k > 0) {
    a[threadIdx.x] = s->filter_nom[threadIdx.x];
    __syncthreads();
    BitonicSort<2 * kShards>(a);
    if (threadIdx.x == 0) {
      const uint32_t keep = (uint32_t)(top_k > min_keep ? top_k : min_keep);
      const Shard kth = a[keep - 1];
      s->filter_threshold = kth.row < 0
                                ? -INFINITY
                                : kth.score - 1e-5f * (1.0f + fabsf(kth.score));
    }
  } else {
    a[threadIdx.x] =
        threadIdx.x < kShards ? s->filter_nom[threadIdx.x] : Shard{0.0f, -1};
    Tournament(a);
    if (threadIdx.x == 0) {
      const Shard top = a[0];
      s->filter_threshold = top.row < 0
                                ? -INFINITY
                                : top.score + temperature * logf(min_p) -
                                      1e-5f * (1.0f + fabsf(top.score));
    }
  }
}

// Block b: scores every allowed row in shard b whose bound >= threshold and
// appends finite exact logits to s->filter_cand.
__global__ void __launch_bounds__(kThreads)
    FilterRescoreKernel(const uint16_t* __restrict__ w,
                        const float* __restrict__ x, uint32_t rows, uint32_t t,
                        const uint32_t* __restrict__ mask,
                        Scratch* __restrict__ s) {
  __shared__ float part[kExactWaves];
  __shared__ uint32_t count;
  __shared__ uint16_t list[HY4_HEAD_SCREEN_MAX_ROWS / kShards];
  const float* bounds = Bounds(s) + (uint64_t)t * rows;
  const float threshold = s->filter_threshold;
  if (threadIdx.x == 0)
    count = 0;
  __syncthreads();
  for (uint32_t k = threadIdx.x; blockIdx.x + k * kShards < rows;
       k += kThreads) {
    const uint32_t i = blockIdx.x + k * kShards;
    if (!Allowed(mask, i))
      continue;
    if (!(bounds[i] < threshold))
      list[atomicAdd(&count, 1u)] = (uint16_t)k;
  }
  __syncthreads();
  const uint32_t n = count;
  for (uint32_t j = 0; j < n; ++j) {
    const uint32_t row = blockIdx.x + list[j] * kShards;
    const float score = ExactLogit(w, x + (uint64_t)t * kCols, row, part);
    if (threadIdx.x == 0 && isfinite(score)) {
      const uint32_t dst = atomicAdd(&s->filter_count, 1u);
      if (dst < kMaxFilterCand)
        s->filter_cand[dst] = Shard{score, (int32_t)row};
    }
  }
}

// Single block: sorts the surviving candidates, applies top_k -> top_p -> min_p
// in Gufo's order, and draws with uniform u in [0, 1).
__global__ void __launch_bounds__(kThreads)
    FilterFinishKernel(float temperature, int32_t top_k, float top_p,
                       float min_p, int32_t min_keep, double u,
                       const Scratch* __restrict__ s,
                       int32_t* __restrict__ out) {
  __shared__ Shard a[kMaxFilterCand];
  const uint32_t n = s->filter_count;
  if (n == 0 || n > kMaxFilterCand) {
    if (threadIdx.x == 0)
      *out = -1;
    return;
  }
  for (uint32_t i = threadIdx.x; i < kMaxFilterCand; i += kThreads)
    a[i] = i < n ? s->filter_cand[i] : Shard{0.0f, -1};
  __syncthreads();
  BitonicSort<kMaxFilterCand>(a);
  if (threadIdx.x != 0)
    return;
  const uint32_t min_k = min_keep > 1 ? (uint32_t)min_keep : 1u;
  uint32_t keep = n;
  const uint32_t floor_k = min_k < keep ? min_k : keep;
  if (top_k > 0) {
    const uint32_t tk = (uint32_t)top_k > floor_k ? (uint32_t)top_k : floor_k;
    if (tk < keep)
      keep = tk;
  }
  const double inv_t = 1.0 / (double)temperature;
  const double mx = (double)a[0].score;
  if (top_p < 1.0f && keep > 1) {
    double sum = 0.0;
    for (uint32_t i = 0; i < keep; ++i)
      sum += exp(((double)a[i].score - mx) * inv_t);
    if (!(sum > 0.0) || !isfinite(sum)) {
      *out = -1;
      return;
    }
    const double target = (double)top_p * sum;
    double cum = 0.0;
    uint32_t tp_keep = 0;
    while (tp_keep < keep) {
      cum += exp(((double)a[tp_keep].score - mx) * inv_t);
      ++tp_keep;
      if (tp_keep >= floor_k && cum >= target)
        break;
    }
    keep = tp_keep;
  }
  if (min_p > 0.0f && keep > 1) {
    const double thr = (double)temperature * log((double)min_p);
    uint32_t mp_keep = 0;
    while (mp_keep < keep && (double)a[mp_keep].score - mx >= thr)
      ++mp_keep;
    const uint32_t mp_floor = min_k < keep ? min_k : keep;
    keep = mp_keep > mp_floor ? mp_keep : mp_floor;
  }
  double total = 0.0;
  for (uint32_t i = 0; i < keep; ++i)
    total += exp(((double)a[i].score - mx) * inv_t);
  if (!(total > 0.0) || !isfinite(total)) {
    *out = -1;
    return;
  }
  const double draw = u * total;
  double acc = 0.0;
  int32_t chosen = a[keep - 1].row;
  for (uint32_t i = 0; i < keep; ++i) {
    acc += exp(((double)a[i].score - mx) * inv_t);
    if (acc >= draw) {
      chosen = a[i].row;
      break;
    }
  }
  *out = chosen;
}

int Status() {
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "hy4: head screen launch failed: %s\n",
          hipGetErrorString(err));
  return 1;
}

bool Fits(uint32_t rows) {
  return rows != 0 && rows % kBlockRows == 0 &&
         rows <= HY4_HEAD_SCREEN_MAX_ROWS;
}

}  // namespace

extern "C" {

uint64_t hy4_head_sketch_bytes(uint32_t rows) {
  return (uint64_t)rows * 32 * kRecord * sizeof(uint32_t);
}

uint64_t hy4_head_screen_scratch_bytes(uint32_t rows) {
  return sizeof(Scratch) +
         (uint64_t)HY4_HEAD_SCREEN_TOKENS * rows * sizeof(float);
}

int hy4_head_sketch(const uint16_t* w, uint32_t rows, void* sketch,
                    hipStream_t stream) {
  if (!w || !sketch || !Fits(rows))
    return 1;
  int32_t* bad = nullptr;
  int32_t host = 1;
  if (hipMalloc(&bad, sizeof(*bad)) != hipSuccess)
    return 1;
  bool ok = hipMemsetAsync(bad, 0, sizeof(*bad), stream) == hipSuccess;
  if (ok) {
    SketchKernel<<<rows * 32 / kThreads, kThreads, 0, stream>>>(
        w, rows, static_cast<uint32_t*>(sketch), bad);
    ok = Status() == 0 &&
         hipMemcpyAsync(&host, bad, sizeof(host), hipMemcpyDeviceToHost,
                        stream) == hipSuccess &&
         hipStreamSynchronize(stream) == hipSuccess;
  }
  (void)hipFree(bad);
  return ok && host == 0 ? 0 : 1;
}

int hy4_head_screen(const void* sketch, uint32_t rows, const float* x,
                    uint32_t n, void* scratch, hipStream_t stream) {
  if (!sketch || !x || !scratch || !Fits(rows) || n == 0 ||
      n > HY4_HEAD_SCREEN_TOKENS)
    return 1;
  auto* s = static_cast<Scratch*>(scratch);
  const auto* k = static_cast<const uint32_t*>(sketch);
  const uint32_t grid = rows / kBlockRows;
  PrepareKernel<<<n, kColBlocks, 0, stream>>>(x, s);
  for (uint32_t t0 = 0; t0 < n; t0 += kMaxTokens) {
    const uint32_t nt = n - t0 < kMaxTokens ? n - t0 : kMaxTokens;
    if (nt == 1)
      ScreenKernel<1><<<grid, kThreads, 0, stream>>>(k, rows, nt, t0, s);
    else if (nt <= 4)
      ScreenKernel<4><<<grid, kThreads, 0, stream>>>(k, rows, nt, t0, s);
    else
      ScreenKernel<8><<<grid, kThreads, 0, stream>>>(k, rows, nt, t0, s);
  }
  return Status();
}

int hy4_head_select(const uint16_t* w, uint32_t rows, const float* x,
                    uint32_t first, uint32_t n, const uint32_t* mask,
                    float temperature, uint64_t seed, void* scratch,
                    int32_t* out, hipStream_t stream) {
  if (!w || !x || !scratch || !out || !Fits(rows) || n == 0 ||
      first + n > HY4_HEAD_SCREEN_TOKENS)
    return 1;
  auto* s = static_cast<Scratch*>(scratch);
  const dim3 grid(kShards, n);
  NominateKernel<<<grid, kThreads, 0, stream>>>(w, x, rows, first, mask,
                                                temperature, seed, s);
  RescoreKernel<<<grid, kThreads, 0, stream>>>(w, x, rows, first, mask,
                                               temperature, seed, s);
  FinishKernel<<<n, kThreads, 0, stream>>>(first, s, out);
  return Status();
}

int hy4_head_sample_filtered(const uint16_t* w, uint32_t rows, const float* x,
                             uint32_t row_idx, const uint32_t* mask,
                             float temperature, int32_t top_k, float top_p,
                             float min_p, int32_t min_keep, double u,
                             void* scratch, int32_t* out, hipStream_t stream) {
  if (!w || !x || !scratch || !out || !Fits(rows) ||
      row_idx >= HY4_HEAD_SCREEN_TOKENS || !(temperature > 0.0f) ||
      !(u >= 0.0 && u < 1.0))
    return 1;
  const int32_t eff_keep = min_keep > 1 ? min_keep : 1;
  const bool by_top_k = top_k > 0 && top_k <= (int32_t)(2 * kShards) &&
                        eff_keep <= (int32_t)(2 * kShards);
  const bool by_min_p = top_k == 0 && min_p > 0.0f && min_p < 1.0f &&
                        top_p >= 1.0f && eff_keep <= 1;
  if (!by_top_k && !by_min_p)
    return 1;
  auto* s = static_cast<Scratch*>(scratch);
  FilterNominateKernel<<<kShards, kThreads, 0, stream>>>(
      w, x, rows, row_idx, mask, by_top_k ? 1 : 0, s);
  FilterThresholdKernel<<<1, kThreads, 0, stream>>>(
      by_top_k ? top_k : 0, eff_keep, temperature, min_p, s);
  FilterRescoreKernel<<<kShards, kThreads, 0, stream>>>(w, x, rows, row_idx,
                                                        mask, s);
  FilterFinishKernel<<<1, kThreads, 0, stream>>>(
      temperature, by_top_k ? top_k : 0, top_p, min_p, eff_keep, u, s, out);
  return Status();
}

}  // extern "C"
