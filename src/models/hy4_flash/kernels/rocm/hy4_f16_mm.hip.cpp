// LLVM generates gfx11 code with real-true16 by default and moves f16 values
// through register halves, which slows these kernels (DS41 measured 2.5-13%).
// The attribute covers every function defined from here on; the HIP math
// wrappers are included before this line and would not inline into it, so
// these kernels call the builtins directly.
#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

/* Batched Q4_K, Q6_K and Q8_0 projections on the FP16 matrix cores, dense and
 * routed. Adapted from the DeepSeek V4.1 Flash extension's dense FP16 kernel
 * (ds41_dense_f16.hip.cpp, MIT). The activations are rounded to FP16 as they
 * are staged (11-bit mantissa, against the 8-bit block quantization of MMQ's
 * Q8_1 inputs), or arrive as FP16, and each weight decodes to FP16 as
 * (d sc) q - dmin m (Q6_K: (d sc) (q - 32), Q8_0: d q), so the K loop has no
 * per-block scale arithmetic beside the matrix-core products; the products
 * accumulate in FP32.
 *
 * Each wave holds 16 weight rows as the B operand (lane = weight row) against
 * up to eight 16-token tiles. A K16 step covers two 8-value groups of a
 * 32-value sub-block; each half-wave loads and decodes one of them (half h:
 * group 2 e + h of step e) and takes the other from the opposite half with
 * permlanex16, so half 1 holds every step with its groups swapped and reads
 * its activation fragment swapped to match. */
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <type_traits>

#include "kernels/rocm/hy4_kernels.h"

namespace {

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

constexpr int kThreads = 512;  // 16 waves
constexpr int kStageK = 64;    // activation values per LDS stage
constexpr int kPitch =
    kStageK;  // halves; XOR-swizzled 8-half chunks (32 KiB double-buffer)
constexpr uint32_t kHalfMagic = 0x64646464u;

__device__ __forceinline__ uint32_t scale_byte(const u32x4& head, int i) {
  const uint32_t word = i < 4   ? head.y
                        : i < 8 ? head.z
                                : head.w;  // scales start at byte 4
  return (word >> (8 * (i % 4))) & 0xffu;
}

/* (scale, bias) of K-quant sub-block j as a half2: weight = scale q - bias. */
__device__ __forceinline__ uint32_t k_affine(const u32x4& head, int j) {
  uint32_t sc, mn;
  if (j < 4) {
    sc = scale_byte(head, j) & 63;
    mn = scale_byte(head, j + 4) & 63;
  } else {
    sc =
        (scale_byte(head, j + 4) & 0xf) | ((scale_byte(head, j - 4) >> 6) << 4);
    mn = (scale_byte(head, j + 4) >> 4) | ((scale_byte(head, j) >> 6) << 4);
  }
  const float d = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x & 0xffffu)));
  const float dmin = static_cast<float>(
      __builtin_bit_cast(_Float16, static_cast<uint16_t>(head.x >> 16)));
  return __builtin_bit_cast(
      uint32_t, half2_t{static_cast<_Float16>(d * static_cast<float>(sc)),
                        static_cast<_Float16>(-dmin * static_cast<float>(mn))});
}

/* Eight unsigned values (one byte each, < 1024) as four half2 1024 + v. */
__device__ __forceinline__ void magic8(uint32_t b0, uint32_t b1, uint32_t* p) {
  p[0] = __builtin_amdgcn_perm(b0, kHalfMagic, 0x01050004u);
  p[1] = __builtin_amdgcn_perm(b0, kHalfMagic, 0x03070206u);
  p[2] = __builtin_amdgcn_perm(b1, kHalfMagic, 0x01050004u);
  p[3] = __builtin_amdgcn_perm(b1, kHalfMagic, 0x03070206u);
}

/* Q4_K (144 bytes: d, dmin, scales[12], qs[128]). A half-wave keeps the
 * header and, for value offsets 8 h .. 8 h + 7 and 16 + 8 h .. 16 + 8 h + 7
 * of each sub-block pair, the nibble bytes (low nibble: sub-block 2 p, high:
 * 2 p + 1). */
struct Q4Lane {
  u32x4 head;
  uint2 qs[4][2];  // [pair][part]
};

struct Q4K {
  static constexpr int kBlockBytes = 144;
  static constexpr bool kWide = false;
  using Lane = Q4Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
    q.head = *reinterpret_cast<const u32x4*>(b);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[pair][part] = *reinterpret_cast<const uint2*>(b + 16 + 32 * pair +
                                                           16 * part + 8 * h);
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return k_affine(q.head, j);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint2 low = q.qs[j / 2][part];
    const uint32_t b0 = (low.x >> (4 * (j % 2))) & 0x0f0f0f0fu;
    const uint32_t b1 = (low.y >> (4 * (j % 2))) & 0x0f0f0f0fu;
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
    const half2_t magic = {static_cast<_Float16>(-1024.0f),
                           static_cast<_Float16>(-1024.0f)};
    uint32_t p[4];
    magic8(b0, b1, p);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale + bias);
  }
};

/* Q5_K (176 bytes: d, dmin, scales[12], qh[32], qs[128]). Same sub-block
 * layout as Q4_K plus one high bit per value in qh[16 * part + 8 * h] at bit j
 * for sub-block j. */
struct Q5Lane {
  u32x4 head;
  uint2 qh[2];     // [part]
  uint2 qs[4][2];  // [pair][part]
};

struct Q5K {
  static constexpr int kBlockBytes = 176;
  static constexpr bool kWide = false;
  using Lane = Q5Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
    q.head = *reinterpret_cast<const u32x4*>(b);
#pragma unroll
    for (int part = 0; part < 2; ++part)
      q.qh[part] = *reinterpret_cast<const uint2*>(b + 16 + 16 * part + 8 * h);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[pair][part] = *reinterpret_cast<const uint2*>(b + 48 + 32 * pair +
                                                           16 * part + 8 * h);
    return q;
  }
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    return k_affine(q.head, j);
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const uint2 low = q.qs[j / 2][part];
    const uint2 hi = q.qh[part];
    const uint32_t b0 = ((low.x >> (4 * (j % 2))) & 0x0f0f0f0fu) |
                        (((hi.x >> j) & 0x01010101u) << 4);
    const uint32_t b1 = ((low.y >> (4 * (j % 2))) & 0x0f0f0f0fu) |
                        (((hi.y >> j) & 0x01010101u) << 4);
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const half2_t scale = {s.x, s.x}, bias = {s.y, s.y};
    const half2_t magic = {static_cast<_Float16>(-1024.0f),
                           static_cast<_Float16>(-1024.0f)};
    uint32_t p[4];
    magic8(b0, b1, p);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale + bias);
  }
};

/* Q6_K (210 bytes: ql[128], qh[64], scales[16], d). For value offsets
 * 8 h .. 8 h + 7 and 16 + 8 h .. 16 + 8 h + 7 of each 32-value sub-block
 * j = 4 n + g: the ql bytes of both ql vectors of half n (low nibbles for
 * g < 2, high for g >= 2) and the qh bytes of half n (bits 2 g), with the
 * 16 signed scales and d. Blocks are 210 bytes, so these loads are only
 * 2-byte aligned. */
struct Q6Lane {
  uint2 ql[2][2][2];  // [n][g & 1][part]
  uint2 qh[2][2];     // [n][part]
  u32x4 sc;
  uint32_t d;
};

struct Q6K {
  static constexpr int kBlockBytes = 210;
  static constexpr bool kWide = true;
  using Lane = Q6Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
#pragma unroll
    for (int n = 0; n < 2; ++n)
#pragma unroll
      for (int part = 0; part < 2; ++part) {
#pragma unroll
        for (int a = 0; a < 2; ++a)
          q.ql[n][a][part] = *reinterpret_cast<const uint2*>(
              b + 64 * n + 32 * a + 16 * part + 8 * h);
        q.qh[n][part] = *reinterpret_cast<const uint2*>(b + 128 + 32 * n +
                                                        16 * part + 8 * h);
      }
    q.sc = *reinterpret_cast<const u32x4*>(b + 192);
    q.d = *reinterpret_cast<const uint16_t*>(b + 208);
    return q;
  }
  /* The scales of parts 0 and 1 of sub-block j (scales 8 n + 2 g and the
   * next one) as a half2. */
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const int i = 8 * (j >> 2) + 2 * (j & 3);
    const uint32_t word = q.sc[i / 4] >> (8 * (i % 4));
    const float d = static_cast<float>(
        __builtin_bit_cast(_Float16, static_cast<uint16_t>(q.d)));
    return __builtin_bit_cast(
        uint32_t,
        half2_t{
            static_cast<_Float16>(
                d * static_cast<float>(static_cast<int8_t>(word & 0xffu))),
            static_cast<_Float16>(d * static_cast<float>(static_cast<int8_t>(
                                          (word >> 8) & 0xffu)))});
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    const int n = j >> 2, g = j & 3;
    const uint2 low = q.ql[n][g & 1][part];
    const uint2 high = q.qh[n][part];
    const int shift = 4 * (g >> 1);
    const uint32_t b0 = ((low.x >> shift) & 0x0f0f0f0fu) |
                        (((high.x >> (2 * g)) & 0x03030303u) << 4);
    const uint32_t b1 = ((low.y >> shift) & 0x0f0f0f0fu) |
                        (((high.y >> (2 * g)) & 0x03030303u) << 4);
    const half2_t s = __builtin_bit_cast(half2_t, affine);
    const _Float16 sc = part ? s.y : s.x;
    const half2_t scale = {sc, sc};
    /* 1024 + q - 1056 = q - 32, exact in FP16. */
    const half2_t magic = {static_cast<_Float16>(-1056.0f),
                           static_cast<_Float16>(-1056.0f)};
    uint32_t p[4];
    magic8(b0, b1, p);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

/* Eight Q8_0 blocks (d, qs[32]) as one 256-value block: sub-block j is
 * Q8_0 block j. A half-wave keeps the value bytes 8 h .. 8 h + 7 and
 * 16 + 8 h .. 16 + 8 h + 7 of each, and the eight scales two per word.
 * Blocks are 34 bytes, so these loads are only 2-byte aligned. */
struct Q8Lane {
  uint2 qs[8][2];  // [j][part]
  uint32_t d[4];
};

struct Q8 {
  static constexpr int kBlockBytes = 8 * 34;
  static constexpr bool kWide = true;
  using Lane = Q8Lane;
  static __device__ __forceinline__ Lane load(const uint8_t* b, int h) {
    Lane q;
#pragma unroll
    for (int j = 0; j < 8; ++j)
#pragma unroll
      for (int part = 0; part < 2; ++part)
        q.qs[j][part] =
            *reinterpret_cast<const uint2*>(b + 34 * j + 2 + 16 * part + 8 * h);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      q.d[i] = *reinterpret_cast<const uint16_t*>(b + 68 * i) |
               (uint32_t)*reinterpret_cast<const uint16_t*>(b + 68 * i + 34)
                   << 16;
    return q;
  }
  /* d of sub-block j in both halves. */
  static __device__ __forceinline__ uint32_t affine(const Lane& q, int j) {
    const uint32_t d = (q.d[j / 2] >> (16 * (j % 2))) & 0xffffu;
    return d | d << 16;
  }
  static __device__ __forceinline__ void decode8(const Lane& q, int j, int part,
                                                 uint32_t affine,
                                                 uint32_t* out) {
    /* Flipping the sign bit maps q to q + 128 in 0 .. 255; 1024 + q + 128 -
     * 1152 = q, exact in FP16. */
    const uint32_t b0 = q.qs[j][part].x ^ 0x80808080u,
                   b1 = q.qs[j][part].y ^ 0x80808080u;
    const half2_t scale = __builtin_bit_cast(half2_t, affine);
    const half2_t magic = {static_cast<_Float16>(-1152.0f),
                           static_cast<_Float16>(-1152.0f)};
    uint32_t p[4];
    magic8(b0, b1, p);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      out[i] = __builtin_bit_cast(
          uint32_t, (__builtin_bit_cast(half2_t, p[i]) + magic) * scale);
  }
};

/* Lane L's word from lane L ^ 16. With fetch-inactive and bound-control set
 * the instruction does not keep its destination's old value (every lane is
 * active here), so the compiler copies no register for it. */
__device__ __forceinline__ uint32_t other_half(uint32_t v) {
  return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, true,
                                      true);
}

/* ---- Register-weight Q8_0 F16 WMMA kernel (256 threads = 8 waves/block).
 * Adapted from Gufo qwen4exp RegWGemmKernel (UPSTREAM.md): half-waves decode
 * distinct weight rows (32 rows/wave), so each weight fragment feeds two WMMA
 * products (own and SwapHalves) per conflict-free XOR-swizzled activation load
 * from 32 KiB LDS, with no permlanex16 on activations and 3 blocks/WGP. ---- */
using u32x2 = uint32_t __attribute__((ext_vector_type(2)));
using u32x8 = uint32_t __attribute__((__vector_size__(32)));

class RegWUniformBase {
public:
  __device__ __forceinline__ explicit RegWUniformBase(const void* p)
      : p_((Global*)p) {
    u32x2 v = __builtin_bit_cast(u32x2, p_);
    v.x = __builtin_amdgcn_readfirstlane(v.x);
    v.y = __builtin_amdgcn_readfirstlane(v.y);
    p_ = __builtin_bit_cast(Global*, v);
  }
  template<typename T>
  __device__ __forceinline__ void Store(uint32_t& offset, T v) const {
    asm("" : "+v"(offset));
    *(__attribute__((address_space(1))) T*)(p_ + offset) = v;
  }
  template<typename T>
  __device__ __forceinline__ T Load(uint32_t& offset, int imm = 0) const {
    using Packed __attribute__((aligned(1))) = T;
    asm("" : "+v"(offset));
    return *(const __attribute__((address_space(1)))
             Packed*)(p_ + offset + imm);
  }

private:
  using Global = const __attribute__((address_space(1))) uint8_t;
  Global* p_;
};

struct RegWFrag {
  half16 v;
};

struct RegWQ8Block {
  u32x4 q[2];
  uint32_t d;
};

__device__ __forceinline__ half16 regw_swap_halves(half16 v) {
  u32x8 u = __builtin_bit_cast(u32x8, v);
#pragma unroll
  for (int i = 0; i < 8; ++i)
    u[i] = other_half(u[i]);
  return __builtin_bit_cast(half16, u);
}

__device__ __forceinline__ half16 regw_decode_q8(const RegWQ8Block& b,
                                                 int part) {
  const _Float16 ds = __builtin_bit_cast(_Float16, static_cast<uint16_t>(b.d));
  const half2_t scale = {ds, ds};
  const half2_t magic = {static_cast<_Float16>(-1152.0f),
                         static_cast<_Float16>(-1152.0f)};
  u32x4 q = b.q[part];
  asm volatile("" : "+v"(q));
  u32x8 r;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const uint32_t x = q[i] ^ 0x80808080u;
    const uint32_t p0 = __builtin_amdgcn_perm(x, kHalfMagic, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(x, kHalfMagic, 0x03070206u);
    r[2 * i] = __builtin_bit_cast(
        uint32_t, (__builtin_bit_cast(half2_t, p0) + magic) * scale);
    r[2 * i + 1] = __builtin_bit_cast(
        uint32_t, (__builtin_bit_cast(half2_t, p1) + magic) * scale);
  }
  return __builtin_bit_cast(half16, r);
}

constexpr int kRegWThreads = 256;  // 8 waves = 256 rows/block
constexpr int kRegWTile = 128;     // 128 tokens/block

template<bool kFull, int NA, typename Y>
__device__ __forceinline__ void regw_q8_tile(const uint8_t* __restrict__ w,
                                             const _Float16* __restrict__ x,
                                             Y* __restrict__ out, uint32_t m,
                                             uint32_t k, uint32_t r0,
                                             uint32_t t0, uint32_t count,
                                             u32x4* s_lds) {
  constexpr int kStage = 64;
  constexpr int kChunks = kStage / 8;  // 8
  constexpr int kTileTok = 16 * NA;
  constexpr int kUnits = kTileTok * kChunks / kRegWThreads;
  const int tid = threadIdx.x, lane = tid & 31;
  const int sub = lane & 15, half = lane >> 4;
  const uint32_t channel = r0 + tid;
  const uint32_t row = min(channel, m - 1);
  const int num_kb = (int)(k / 32);
  const int stages = num_kb / 2;

  uint32_t x_offset[kUnits];
  int x_slot[kUnits];
#pragma unroll
  for (int p = 0; p < kUnits; ++p) {
    const uint32_t unit = tid + p * kRegWThreads;
    const uint32_t tok = unit / kChunks;
    const uint32_t chunk = unit % kChunks;
    const uint32_t t_eff = kFull ? (t0 + tok) : (t0 + min(tok, count - 1));
    x_offset[p] = static_cast<uint32_t>((t_eff * (uint64_t)k + chunk * 8) *
                                        sizeof(_Float16));
    x_slot[p] = (int)(tok * kChunks + (chunk ^ (tok & 7u)));
  }
  u32x4 xv[kUnits];
  const auto load_x = [&](int stage) {
    const RegWUniformBase base(
        x + static_cast<uint64_t>(min(stage, stages - 1)) * kStage);
#pragma unroll
    for (int p = 0; p < kUnits; ++p)
      xv[p] = base.Load<u32x4>(x_offset[p]);
  };
  const auto stage_x = [&](int buffer) {
#pragma unroll
    for (int p = 0; p < kUnits; ++p)
      s_lds[buffer * kTileTok * kChunks + x_slot[p]] = xv[p];
  };

  uint32_t w_off = row * (uint32_t)(num_kb * 34);
  const auto load_w = [&](int kb, RegWQ8Block& b) {
    const int kbc = min(kb, num_kb - 1);
    const RegWUniformBase p(w + static_cast<uint64_t>(kbc) * 34);
    b.d = p.Load<uint16_t>(w_off);
    b.q[0] = p.Load<u32x4>(w_off, 2);
    b.q[1] = p.Load<u32x4>(w_off, 18);
  };

  float8 acc[NA][2];
#pragma unroll
  for (int f = 0; f < NA; ++f)
#pragma unroll
    for (int j = 0; j < 2; ++j)
      acc[f][j] = float8{};

  const auto multiply = [&](int buffer, int kb, const RegWQ8Block& blk) {
#pragma unroll
    for (int part = 0; part < 2; ++part) {
#pragma unroll
      for (int f = 0; f < NA; ++f)
        asm volatile("" : "+v"(acc[f][0]), "+v"(acc[f][1]));
      RegWFrag own, other;
      own.v = regw_decode_q8(blk, part);
      other.v = regw_swap_halves(own.v);
      const int chunk = kb * 4 + part * 2;
      const int first = sub * kChunks + (chunk ^ (sub & 7));
      const int second = sub * kChunks + ((chunk + 1) ^ (sub & 7));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        const u32x4* tokens = s_lds + (buffer * kTileTok + 16 * f) * kChunks;
        const u32x4 v[2] = {tokens[first], tokens[second]};
        RegWFrag a;
        a.v = __builtin_bit_cast(half16, v);
        acc[f][0] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.v, own.v, acc[f][0]);
        acc[f][1] =
            __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.v, other.v, acc[f][1]);
      }
    }
  };

  RegWQ8Block b0, b1;
  load_w(0, b0);
  load_w(1, b1);
  load_x(0);
  stage_x(0);
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  for (int stage = 0; stage < stages; ++stage) {
    load_x(stage + 1);
    multiply(stage & 1, 0, b0);
    load_w(2 * stage + 2, b0);
    multiply(stage & 1, 1, b1);
    load_w(2 * stage + 3, b1);
    stage_x((stage + 1) & 1);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }

#pragma unroll
  for (int j = 0; j < 2; ++j) {
    const uint32_t col = r0 + (tid ^ (16u * (uint32_t)j));
    if constexpr (sizeof(Y) == 4) {
      if (col < m) {
        uint32_t offset = static_cast<uint32_t>((half * (uint64_t)m + col) * 4);
#pragma unroll
        for (int f = 0; f < NA; ++f) {
          asm volatile("" : "+v"(acc[f][j]));
#pragma unroll
          for (int e = 0; e < 8; ++e) {
            if (kFull || 16 * f + 2 * e + half < (int)count) {
              const RegWUniformBase dst(
                  out + static_cast<uint64_t>(t0 + 16 * f + 2 * e) * m);
              const float fv = acc[f][j][e];
              dst.Store(offset, __builtin_isfinite(fv) ? fv : 0.0f);
            }
          }
        }
      }
    } else {
      // Pack adjacent channels (even/odd lane) into coalesced 32-bit stores.
      const uint32_t pair_col = col & ~1u;
      uint32_t offset =
          static_cast<uint32_t>((half * (uint64_t)m + pair_col) * 2);
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        asm volatile("" : "+v"(acc[f][j]));
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          const float fv = acc[f][j][e];
          const _Float16 hv =
              static_cast<_Float16>(__builtin_isfinite(fv) ? fv : 0.0f);
          const uint32_t lo = __builtin_bit_cast(uint16_t, hv);
          const uint32_t hi = __shfl_xor(lo, 1);
          if ((lane & 1) == 0 && pair_col < m &&
              (kFull || 16 * f + 2 * e + half < (int)count)) {
            const RegWUniformBase dst(
                out + static_cast<uint64_t>(t0 + 16 * f + 2 * e) * m);
            dst.Store(offset, lo | (hi << 16));
          }
        }
      }
    }
  }
}

template<bool kFull, int NA, typename Y>
__global__ __launch_bounds__(kRegWThreads)
    __attribute__((amdgpu_waves_per_eu(6))) void regw_q8_kernel(
        const uint8_t* __restrict__ w, const _Float16* __restrict__ x,
        Y* __restrict__ out, uint32_t m, uint32_t n, uint32_t k, uint32_t tile0,
        const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
        uint32_t row_blocks, uint32_t tiles, uint32_t chunk_rows,
        uint32_t chunk_tiles) {
  __shared__ __attribute__((aligned(16))) u32x4 s_lds[2 * (16 * NA) * 8];
  uint32_t index = blockIdx.x;
  const uint32_t tile_chunk = index / (row_blocks * chunk_tiles);
  index -= tile_chunk * row_blocks * chunk_tiles;
  const uint32_t tiles_here =
      min(chunk_tiles, tiles - tile_chunk * chunk_tiles);
  const uint32_t row_chunk = index / (chunk_rows * tiles_here);
  index -= row_chunk * chunk_rows * tiles_here;
  const uint32_t rows_here =
      min(chunk_rows, row_blocks - row_chunk * chunk_rows);
  const uint32_t tile = tile_chunk * chunk_tiles + index / rows_here;
  uint32_t block = row_chunk * chunk_rows + index % rows_here;
  const uint32_t blocks1 = (m + kRegWThreads - 1) / kRegWThreads;
  if (block >= blocks1) {
    block -= blocks1;
    w = w2;
    out = out2;
    m = m2;
  }
  const uint32_t r0 = block * kRegWThreads;
  const uint32_t t0 = (tile0 + tile) * kRegWTile;
  const uint32_t count = min((uint32_t)kRegWTile, n - t0);
  regw_q8_tile<kFull, NA, Y>(w, x, out, m, k, r0, t0, count, s_lds);
}


__device__ __forceinline__ float finite_or_zero(float v) {
  return __builtin_isfinite(v) ? v : 0.0f;
}

__device__ __forceinline__ half16 dec_bf16_to_f16(u32x4 a, u32x4 b) {
  const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
  _Float16 h[16];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float f0 = __builtin_bit_cast(float, (w[i] & 0xffffu) << 16);
    const float f1 = __builtin_bit_cast(float, w[i] & 0xffff0000u);
    h[2 * i] = (_Float16)f0;
    h[2 * i + 1] = (_Float16)f1;
  }
  return __builtin_bit_cast(half16, h);
}


template<bool kFull>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void regw_f16_kernel(const _Float16* __restrict__ w,
                     const _Float16* __restrict__ x, float* __restrict__ out,
                     uint32_t m, uint32_t n, uint32_t k) {
  constexpr int NA = 8, kStage = 64, kChunks = 8, kTileTok = 128;
  __shared__ __attribute__((aligned(16))) u32x4 s_lds[2 * kTileTok * kChunks];
  const int tid = threadIdx.x, lane = tid & 31, sub = lane & 15, half = lane >> 4;
  const uint32_t r0 = blockIdx.x * 256u;
  const uint32_t t0 = blockIdx.y * 128u;
  const uint32_t row = min(r0 + tid, m - 1);
  const int stages = (int)(k / kStage);

  uint32_t x_off[4];
  int x_slot[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t unit = tid + p * 256;
    const uint32_t tok = unit / kChunks, ch = unit % kChunks;
    const uint32_t t_eff = kFull ? (t0 + tok) : min(t0 + tok, n - 1);
    x_off[p] = static_cast<uint32_t>((t_eff * (uint64_t)k + ch * 8) * 2);
    x_slot[p] = (int)(tok * kChunks + (ch ^ (tok & 7u)));
  }
  u32x4 xv[4];
  const auto load_x = [&](int st) {
    const RegWUniformBase base(x + (uint64_t)min(st, stages - 1) * kStage);
#pragma unroll
    for (int p = 0; p < 4; ++p) xv[p] = base.Load<u32x4>(x_off[p]);
  };
  const auto stage_x = [&](int buf) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      s_lds[buf * kTileTok * kChunks + x_slot[p]] = xv[p];
  };
  uint32_t w_off = row * (k * 2u);
  const auto load_w = [&](int st, u32x4 (&wb)[8]) {
    const RegWUniformBase p(w + (uint64_t)min(st, stages - 1) * kStage);
#pragma unroll
    for (int i = 0; i < 8; ++i) wb[i] = p.Load<u32x4>(w_off, i * 16);
  };
  float8 acc[NA][2];
#pragma unroll
  for (int f = 0; f < NA; ++f) { acc[f][0] = float8{}; acc[f][1] = float8{}; }
  u32x4 wcur[8], wnxt[8];
  load_w(0, wcur);
  load_x(0);
  stage_x(0);
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  for (int st = 0; st < stages; ++st) {
    load_x(st + 1);
    if (st + 1 < stages) load_w(st + 1, wnxt);
    const int buf = st & 1;
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      const u32x4 wa = wcur[2 * part], wb = wcur[2 * part + 1];
      const uint32_t ww[8] = {wa.x, wa.y, wa.z, wa.w, wb.x, wb.y, wb.z, wb.w};
      const half16 own = __builtin_bit_cast(half16, ww);
      const half16 oth = regw_swap_halves(own);
      const int c0 = sub * kChunks + ((part * 2) ^ (sub & 7));
      const int c1 = sub * kChunks + ((part * 2 + 1) ^ (sub & 7));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        const u32x4* tok = s_lds + (buf * kTileTok + 16 * f) * kChunks;
        const u32x4 v[2] = {tok[c0], tok[c1]};
        const half16 a = __builtin_bit_cast(half16, v);
        acc[f][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, own, acc[f][0]);
        acc[f][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, oth, acc[f][1]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) wcur[i] = wnxt[i];
    stage_x((st + 1) & 1);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }
  float* stg = reinterpret_cast<float*>(s_lds);
  constexpr int kP = 260;
  const uint32_t s_tok = tid / 32, s_col = (tid % 32) * 8;
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t lc = tid ^ (16u * (uint32_t)j);
#pragma unroll
      for (int e = 0; e < 8; ++e) stg[(2 * e + half) * kP + lc] = acc[f][j][e];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t tt = t0 + f * 16 + s_tok + r * 8;
      if ((kFull || tt < n) && r0 + s_col < m) {
        float* o = out + (uint64_t)tt * m + r0 + s_col;
        *reinterpret_cast<float4*>(o) = *reinterpret_cast<const float4*>(stg + (s_tok + r * 8) * kP + s_col);
        *reinterpret_cast<float4*>(o + 4) = *reinterpret_cast<const float4*>(stg + (s_tok + r * 8) * kP + s_col + 4);
      }
    }
  }
}

template<bool kFull>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void regw_bf16_kernel(const uint16_t* __restrict__ w,
                      const _Float16* __restrict__ x, float* __restrict__ out,
                      uint32_t m, uint32_t n, uint32_t k) {
  constexpr int NA = 8, kStage = 64, kChunks = 8, kTileTok = 128;
  __shared__ __attribute__((aligned(16))) u32x4 s_lds[2 * kTileTok * kChunks];
  const int tid = threadIdx.x, lane = tid & 31, sub = lane & 15, half = lane >> 4;
  const uint32_t r0 = blockIdx.x * 256u;
  const uint32_t t0 = blockIdx.y * 128u;
  const uint32_t row = min(r0 + tid, m - 1);
  const int stages = (int)(k / kStage);

  uint32_t x_off[4];
  int x_slot[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t unit = tid + p * 256;
    const uint32_t tok = unit / kChunks, ch = unit % kChunks;
    const uint32_t t_eff = kFull ? (t0 + tok) : min(t0 + tok, n - 1);
    x_off[p] = static_cast<uint32_t>((t_eff * (uint64_t)k + ch * 8) * 2);
    x_slot[p] = (int)(tok * kChunks + (ch ^ (tok & 7u)));
  }
  u32x4 xv[4];
  const auto load_x = [&](int st) {
    const RegWUniformBase base(x + (uint64_t)min(st, stages - 1) * kStage);
#pragma unroll
    for (int p = 0; p < 4; ++p) xv[p] = base.Load<u32x4>(x_off[p]);
  };
  const auto stage_x = [&](int buf) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      s_lds[buf * kTileTok * kChunks + x_slot[p]] = xv[p];
  };
  uint32_t w_off = row * (k * 2u);
  const auto load_w = [&](int st, u32x4 (&wb)[8]) {
    const RegWUniformBase p(w + (uint64_t)min(st, stages - 1) * kStage);
#pragma unroll
    for (int i = 0; i < 8; ++i) wb[i] = p.Load<u32x4>(w_off, i * 16);
  };
  float8 acc[NA][2];
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    acc[f][0] = float8{};
    acc[f][1] = float8{};
  }
  u32x4 wcur[8], wnxt[8];
  load_w(0, wcur);
  load_x(0);
  stage_x(0);
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  for (int st = 0; st < stages; ++st) {
    load_x(st + 1);
    if (st + 1 < stages) load_w(st + 1, wnxt);
    const int buf = st & 1;
#pragma unroll
    for (int part = 0; part < 4; ++part) {
      half16 own = dec_bf16_to_f16(wcur[2 * part], wcur[2 * part + 1]);
      half16 oth = regw_swap_halves(own);
      const int c0 = sub * kChunks + ((part * 2) ^ (sub & 7));
      const int c1 = sub * kChunks + ((part * 2 + 1) ^ (sub & 7));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        const u32x4* tok = s_lds + (buf * kTileTok + 16 * f) * kChunks;
        const u32x4 v[2] = {tok[c0], tok[c1]};
        const half16 a = __builtin_bit_cast(half16, v);
        acc[f][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, own, acc[f][0]);
        acc[f][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, oth, acc[f][1]);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) wcur[i] = wnxt[i];
    stage_x((st + 1) & 1);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }
  float* stg = reinterpret_cast<float*>(s_lds);
  constexpr int kP = 260;
  const uint32_t s_tok = tid / 32, s_col = (tid % 32) * 8;
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t lc = tid ^ (16u * (uint32_t)j);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        stg[(2 * e + half) * kP + lc] = acc[f][j][e];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t tt = t0 + f * 16 + s_tok + r * 8;
      if ((kFull || tt < n) && r0 + s_col < m) {
        float* o = out + (uint64_t)tt * m + r0 + s_col;
        *reinterpret_cast<float4*>(o) =
            *reinterpret_cast<const float4*>(stg + (s_tok + r * 8) * kP + s_col);
        *reinterpret_cast<float4*>(o + 4) =
            *reinterpret_cast<const float4*>(stg + (s_tok + r * 8) * kP + s_col + 4);
      }
    }
  }
}

template<bool kFull, typename Y>
__global__ __launch_bounds__(256) __attribute__((amdgpu_waves_per_eu(6)))
void regw_q8_ag_kernel(const uint8_t* __restrict__ w,
                       const _Float16* __restrict__ x, Y* __restrict__ out,
                       uint32_t m, uint32_t n, uint32_t k, uint32_t row_blocks,
                       uint32_t tiles, uint32_t cr, uint32_t ct) {
  constexpr int NA = 8, kStage = 64, kChunks = 8, kTileTok = 128;
  __shared__ __attribute__((aligned(16))) u32x4 s_lds[2 * kTileTok * kChunks];
  uint32_t idx = blockIdx.x;
  const uint32_t tc = idx / (row_blocks * ct);
  idx -= tc * row_blocks * ct;
  const uint32_t th = min(ct, tiles - tc * ct);
  const uint32_t rc = idx / (cr * th);
  idx -= rc * cr * th;
  const uint32_t rh = min(cr, row_blocks - rc * cr);
  const uint32_t tile = tc * ct + idx / rh;
  const uint32_t block = rc * cr + idx % rh;

  const int tid = threadIdx.x, lane = tid & 31, sub = lane & 15, half = lane >> 4;
  const uint32_t r0 = block * 256u, t0 = tile * 128u;
  const uint32_t row = min(r0 + tid, m - 1);
  const int num_kb = (int)(k / 32), stages = num_kb / 2;

  uint32_t x_off[4];
  int x_slot[4];
#pragma unroll
  for (int p = 0; p < 4; ++p) {
    const uint32_t unit = tid + p * 256;
    const uint32_t tok = unit / kChunks, ch = unit % kChunks;
    const uint32_t t_eff = kFull ? (t0 + tok) : min(t0 + tok, n - 1);
    x_off[p] = static_cast<uint32_t>((t_eff * (uint64_t)k + ch * 8) * 2);
    x_slot[p] = (int)(tok * kChunks + (ch ^ (tok & 7u)));
  }
  u32x4 xv[4];
  const auto load_x = [&](int st) {
    const RegWUniformBase base(x + (uint64_t)min(st, stages - 1) * kStage);
#pragma unroll
    for (int p = 0; p < 4; ++p) xv[p] = base.Load<u32x4>(x_off[p]);
  };
  const auto stage_x = [&](int buf) {
#pragma unroll
    for (int p = 0; p < 4; ++p)
      s_lds[buf * kTileTok * kChunks + x_slot[p]] = xv[p];
  };
  uint32_t w_off = row * (uint32_t)(num_kb * 34);
  const auto load_w = [&](int kb, RegWQ8Block& b) {
    const RegWUniformBase p(w + (uint64_t)min(kb, num_kb - 1) * 34);
    b.d = p.Load<uint16_t>(w_off);
    b.q[0] = p.Load<u32x4>(w_off, 2);
    b.q[1] = p.Load<u32x4>(w_off, 18);
  };
  float8 acc[NA][2];
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    acc[f][0] = float8{};
    acc[f][1] = float8{};
  }
  const auto mul = [&](int buf, int kb, const RegWQ8Block& blk) {
#pragma unroll
    for (int part = 0; part < 2; ++part) {
      half16 own = regw_decode_q8(blk, part);
      half16 oth = regw_swap_halves(own);
      const int ch = kb * 4 + part * 2;
      const int c0 = sub * kChunks + (ch ^ (sub & 7));
      const int c1 = sub * kChunks + ((ch + 1) ^ (sub & 7));
#pragma unroll
      for (int f = 0; f < NA; ++f) {
        const u32x4* tok = s_lds + (buf * kTileTok + 16 * f) * kChunks;
        const u32x4 v[2] = {tok[c0], tok[c1]};
        const half16 a = __builtin_bit_cast(half16, v);
        acc[f][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, own, acc[f][0]);
        acc[f][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, oth, acc[f][1]);
      }
    }
  };
  RegWQ8Block b0, b1, n0, n1;
  load_w(0, b0);
  load_w(1, b1);
  load_x(0);
  stage_x(0);
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  for (int st = 0; st < stages; ++st) {
    load_x(st + 1);
    if (st + 1 < stages) {
      load_w(2 * st + 2, n0);
      load_w(2 * st + 3, n1);
    }
    mul(st & 1, 0, b0);
    mul(st & 1, 1, b1);
    b0 = n0;
    b1 = n1;
    stage_x((st + 1) & 1);
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
  }
  float* stg = reinterpret_cast<float*>(s_lds);
  constexpr int kP = 260;
  const uint32_t s_tok = tid / 32, s_col = (tid % 32) * 8;
#pragma unroll
  for (int f = 0; f < NA; ++f) {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int j = 0; j < 2; ++j) {
      const uint32_t lc = tid ^ (16u * (uint32_t)j);
#pragma unroll
      for (int e = 0; e < 8; ++e)
        stg[(2 * e + half) * kP + lc] = acc[f][j][e];
    }
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#pragma unroll
    for (int r = 0; r < 2; ++r) {
      const uint32_t tt = t0 + f * 16 + s_tok + r * 8;
      if ((kFull || tt < n) && r0 + s_col < m) {
        const float4 lo = *reinterpret_cast<const float4*>(
            stg + (s_tok + r * 8) * kP + s_col);
        const float4 hi = *reinterpret_cast<const float4*>(
            stg + (s_tok + r * 8) * kP + s_col + 4);
        Y* o = out + (uint64_t)tt * m + r0 + s_col;
        if constexpr (sizeof(Y) == 2) {
          half8 hv = {(_Float16)finite_or_zero(lo.x), (_Float16)finite_or_zero(lo.y),
                      (_Float16)finite_or_zero(lo.z), (_Float16)finite_or_zero(lo.w),
                      (_Float16)finite_or_zero(hi.x), (_Float16)finite_or_zero(hi.y),
                      (_Float16)finite_or_zero(hi.z), (_Float16)finite_or_zero(hi.w)};
          *reinterpret_cast<half8*>(o) = hv;
        } else {
          *reinterpret_cast<float4*>(o) =
              float4{finite_or_zero(lo.x), finite_or_zero(lo.y),
                     finite_or_zero(lo.z), finite_or_zero(lo.w)};
          *reinterpret_cast<float4*>(o + 4) =
              float4{finite_or_zero(hi.x), finite_or_zero(hi.y),
                     finite_or_zero(hi.z), finite_or_zero(hi.w)};
        }
      }
    }
  }
}

/* A barrier that waits only for LDS traffic: __syncthreads also waits for
 * every outstanding global load, which would wait for the weight and
 * activation prefetches at once. */
__device__ __forceinline__ void lds_barrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}



/* The shared K loop: rows of `wr` (this lane's weight row) against `kTiles`
 * 16-token tiles of activations staged through LDS. Thread `tid` stages
 * kPer values of token row `st` at offset kPer sh of each stage from xs
 * (null: the row is past the batch and stays unstaged). */
template<typename F, int kTiles, typename X, int kBlockThreads = kThreads>
struct KLoop {
  static constexpr int kTok = 16 * kTiles;
  static constexpr int kPer = kStageK * kTok / kBlockThreads;
  static constexpr int kVec = kPer * sizeof(X) / 16;  // 16-byte loads per stage
  /* Wide formats hold more weight bytes per lane; a shorter ring keeps the
   * register count down. */
  static constexpr int kAhead = 1;

  static __device__ __forceinline__ void run(_Float16* act, const uint8_t* wr,
                                             const X* xs, uint32_t k, int live,
                                             float8 (&acc)[kTiles]) {
    const int tid = threadIdx.x, lane = tid % 32, h = lane / 16;
    const uint32_t st = tid % kTok, sh = tid / kTok;
    static_assert(kPer == 16, "XOR swizzle expects 16 halves (2 chunks)/thread");
    const uint32_t sw_c0 = ((2u * sh) ^ (st & 7u)) * 8u;
    const uint32_t sw_c1 = ((2u * sh + 1u) ^ (st & 7u)) * 8u;
    _Float16* as0_0 = act + st * kPitch + sw_c0;
    _Float16* as0_1 = act + st * kPitch + sw_c1;
    _Float16* as1_0 = as0_0 + kTok * kPitch;
    _Float16* as1_1 = as0_1 + kTok * kPitch;
    u32x4 ring[kAhead][kVec];
    const auto fetch = [&](u32x4(&slot)[kVec], uint32_t k0) {
      if (xs) {
#pragma unroll
        for (int c = 0; c < kVec; ++c)
          slot[c] = reinterpret_cast<const u32x4*>(xs + k0)[c];
      }
    };
    int g = 0;
    const auto store = [&](const u32x4(&slot)[kVec]) {
      if (xs) {
        _Float16* d0 = (g & 1) ? as1_0 : as0_0;
        _Float16* d1 = (g & 1) ? as1_1 : as0_1;
        if constexpr (sizeof(X) == 2) {
          *reinterpret_cast<u32x4*>(d0) = slot[0];
          *reinterpret_cast<u32x4*>(d1) = slot[1];
        } else {
          const float4 a0 = __builtin_bit_cast(float4, slot[0]),
                       b0 = __builtin_bit_cast(float4, slot[1]);
          *reinterpret_cast<half8*>(d0) = half8{
              (_Float16)a0.x, (_Float16)a0.y, (_Float16)a0.z, (_Float16)a0.w,
              (_Float16)b0.x, (_Float16)b0.y, (_Float16)b0.z, (_Float16)b0.w};
          const float4 a1 = __builtin_bit_cast(float4, slot[2]),
                       b1 = __builtin_bit_cast(float4, slot[3]);
          *reinterpret_cast<half8*>(d1) = half8{
              (_Float16)a1.x, (_Float16)a1.y, (_Float16)a1.z, (_Float16)a1.w,
              (_Float16)b1.x, (_Float16)b1.y, (_Float16)b1.z, (_Float16)b1.w};
        }
      }
    };

    const uint32_t blocks = k / 256;
    typename F::Lane next = F::load(wr, h);
#pragma unroll
    for (int a = 0; a < kAhead; ++a)
      if (a * kStageK < k)
        fetch(ring[a], a * kStageK);
    for (uint32_t sb = 0; sb < blocks; ++sb) {
      const typename F::Lane q = next;
      if (sb + 1 < blocks)
        next = F::load(wr + (uint64_t)(sb + 1) * F::kBlockBytes, h);
#pragma unroll
      for (int stage = 0; stage < 4; ++stage) {
        const uint32_t k0 = sb * 256 + stage * kStageK;
        store(ring[stage % kAhead]);
        /* Stage g stores into buffer g & 1 while stage g-1 still reads the
         * other one: one barrier per stage instead of two. */
        lds_barrier();
        if (k0 + kAhead * kStageK < k)
          fetch(ring[stage % kAhead], k0 + kAhead * kStageK);
        const _Float16* cur = act + (g & 1) * kTok * kPitch;
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
          const int j = stage * 2 + jj;
          const uint32_t affine = F::affine(q, j);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            uint32_t words[8];
            F::decode8(q, j, e, affine, words);
#pragma unroll
            for (int i = 0; i < 4; ++i)
              words[4 + i] = other_half(words[i]);
            const half16 b = __builtin_bit_cast(half16, words);
            const int ch = jj * 4 + e * 2 + h;
            const int lrow = lane % 16;
            const uint32_t col = ((uint32_t)ch ^ (uint32_t)(lrow & 7)) * 8u;
            /* Half h reads values 8 h .. 8 h + 7 of its token row and takes
             * the other eight from the opposite half. */
            const auto frag = [&](int t) {
              const uint4 own = *reinterpret_cast<const uint4*>(
                  cur + (t * 16 + lrow) * kPitch + col);
              uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
              for (int i = 0; i < 4; ++i)
                v[4 + i] = other_half(v[i]);
              return __builtin_bit_cast(half16, v);
            };
#pragma unroll
            for (int t = 0; t < kTiles; ++t)
              if (t < live)
                acc[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(b, frag(t),
                                                                    acc[t]);
          }
        }
        ++g;
      }
    }
  }
};

/* ---- Dense: a workgroup takes 256 weight rows and 128 tokens. ---- */

constexpr int kRows = 256;
constexpr int kTile = 128;

/* out[t, z m + r] = sum_c W_z[r, c] x[t, z k + c] for group z; x rows are
 * groups * k values of X, out rows groups * m of Y. Row blocks past the first
 * matrix's row blocks take a second [m2][k] matrix w2 of one group on the same
 * rows of x, into out2. Rows past m (m a multiple of 16) are computed from the
 * last row and not stored. With `gate` (FP32, the layout of out), each output
 * is multiplied by sigmoid(gate) before it is stored. */
template<typename F, bool kFull, typename X, typename Y>
__global__ __launch_bounds__(kThreads, 2) void dense_f16_kernel(
    const uint8_t* __restrict__ w, const X* __restrict__ x, Y* __restrict__ out,
    uint32_t m, uint32_t n, uint32_t k, uint32_t groups, uint32_t tile0,
    const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
    uint32_t row_blocks, uint32_t tiles, uint32_t chunk_rows,
    uint32_t chunk_tiles, const void* __restrict__ gate, bool gate_half) {
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTile * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  /* Workgroups run in index order: chunks of chunk_tiles token tiles, chunks
   * of chunk_rows row blocks, tiles, row blocks, and the group fastest, so
   * that the workgroups in flight read and write neighbouring parts of the
   * same token rows. */
  const uint32_t z = blockIdx.x % groups;
  uint32_t index = blockIdx.x / groups;
  const uint32_t tile_chunk = index / (row_blocks * chunk_tiles);
  index -= tile_chunk * row_blocks * chunk_tiles;
  const uint32_t tiles_here =
      min(chunk_tiles, tiles - tile_chunk * chunk_tiles);
  const uint32_t row_chunk = index / (chunk_rows * tiles_here);
  index -= row_chunk * chunk_rows * tiles_here;
  const uint32_t rows_here =
      min(chunk_rows, row_blocks - row_chunk * chunk_rows);
  const uint32_t tile = tile_chunk * chunk_tiles + index / rows_here;
  uint32_t block = row_chunk * chunk_rows + index % rows_here;
  const uint32_t blocks1 = (m + kRows - 1) / kRows;
  if (block >= blocks1) {
    block -= blocks1;
    w = w2;
    out = out2;
    m = m2;
  }
  const uint32_t row0 = block * kRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + ((uint64_t)z * m + row) * row_bytes;
  const uint32_t t0 = (tile0 + tile) * kTile;
  /* Live 16-token tiles; a runtime count even for full tiles, since a
   * constant one makes the compiler hoist every fragment load and spill. */
  const uint32_t rows16 = (n - t0 + 15) / 16;
  const int live = (int)(rows16 < 8 ? rows16 : 8);
  const uint64_t x_stride = (uint64_t)groups * k;
  using L = KLoop<F, 8, X>;
  const uint32_t st = tid % kTile, sh = tid / kTile;
  const X* xs = kFull || t0 + st < n
                    ? x + (t0 + st) * x_stride + (uint64_t)z * k + L::kPer * sh
                    : nullptr;

  float8 acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t)
    acc[t] = float8{};
  L::run(act, wr, xs, k, live, acc);

  /* Accumulator element e of a lane is (row 2 e + lane / 16, token lane % 16).
   * Each 16-token tile goes through LDS, so that a token's 256 rows leave as
   * contiguous 16-byte stores rather than 2 floats per token per store. */
  float* stage = reinterpret_cast<float*>(act);  // [16 tokens][kRows + 4]
  constexpr int kStagePitch = kRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kRows, m - block * kRows);
  const uint64_t out_stride = (uint64_t)groups * m;
  const uint32_t s_token = tid / 32, s_col = (tid % 32) * 8;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live)  // uniform; a runtime-bounded loop sent acc to scratch
      break;
    __syncthreads();  // the K loop's or the previous tile's reads are done
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
    __syncthreads();
    const uint32_t token = t0 + t * 16 + s_token;
    if ((kFull || token < n) && s_col < valid) {
      const float4 lo = *reinterpret_cast<const float4*>(
          stage + s_token * kStagePitch + s_col);
      const float4 hi = *reinterpret_cast<const float4*>(
          stage + s_token * kStagePitch + s_col + 4);
      const uint64_t at =
          token * out_stride + (uint64_t)z * m + block * kRows + s_col;
      Y* o = out + at;
      float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      if (gate) {
        float g[8];
        if (gate_half) {
          const half8 gh = *reinterpret_cast<const half8*>(
              static_cast<const _Float16*>(gate) + at);
#pragma unroll
          for (int i = 0; i < 8; ++i) g[i] = (float)gh[i];
        } else {
          const float* gf = static_cast<const float*>(gate) + at;
          const float4 g0 = *reinterpret_cast<const float4*>(gf);
          const float4 g1 = *reinterpret_cast<const float4*>(gf + 4);
          g[0] = g0.x; g[1] = g0.y; g[2] = g0.z; g[3] = g0.w;
          g[4] = g1.x; g[5] = g1.y; g[6] = g1.z; g[7] = g1.w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
          v[i] *= 1.0f / (1.0f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * g[i]));
      }
      if constexpr (sizeof(Y) == 4) {
        *reinterpret_cast<float4*>(o) =
            float4{finite_or_zero(v[0]), finite_or_zero(v[1]),
                   finite_or_zero(v[2]), finite_or_zero(v[3])};
        *reinterpret_cast<float4*>(o + 4) =
            float4{finite_or_zero(v[4]), finite_or_zero(v[5]),
                   finite_or_zero(v[6]), finite_or_zero(v[7])};
      } else {
        half8 hv;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          hv[i] = (_Float16)finite_or_zero(v[i]);
        *reinterpret_cast<half8*>(o) = hv;
      }
    }
  }
}

struct DenseArgs {
  const uint8_t* w;
  const void* x;
  void* out;
  uint32_t m, n, k, groups;
  const uint8_t* w2;
  void* out2;
  uint32_t m2;
  const void* gate = nullptr;
  bool gate_half = false;
};

struct DenseChunks {
  uint32_t rows, tiles;
};

/* gfx1151 reads its 32 MiB last-level cache about four times faster than
 * DRAM. A batch sweeps the weights once per token tile, so a matrix larger
 * than the cache is taken in row chunks that stay cached across the tiles,
 * each with the activations it rereads (DS41's measured rule). The order does
 * not change any result. */
DenseChunks dense_chunks(uint64_t block_bytes, uint64_t tile_bytes,
                         uint32_t blocks, uint32_t tiles) {
  constexpr uint64_t kCache = 32ull << 20, kRowChunk = 5ull << 20,
                     kTileChunk = 12ull << 20;
  const uint64_t weights = block_bytes * blocks;
  const auto fit = [](uint64_t budget, uint64_t unit, uint32_t count) {
    return (uint32_t)std::min<uint64_t>(count,
                                        std::max<uint64_t>(1, budget / unit));
  };
  if (weights <= kCache)
    return {blocks, 1};
  if (tile_bytes * tiles <= kCache / 4 && block_bytes * 8 <= kRowChunk)
    return {fit(kRowChunk, block_bytes, blocks), tiles};
  if (weights >= 2 * kCache)
    return {fit(kRowChunk, block_bytes, blocks),
            fit(kTileChunk, tile_bytes, tiles)};
  return {blocks, 1};
}

/* Narrow-N dense kernel for 1..32 remaining tokens: 4 waves (64 weight rows)
 * per block for 4x more workgroups across the CUs, smaller LDS activation
 * staging, and two 16-token accumulator tiles instead of 8. With four tiles
 * it spilled and took 3-4 times the wide kernel's time at 33..64 tokens. */
constexpr int kNarrowWaves = 4;
constexpr int kNarrowThreads = kNarrowWaves * 32;  // 128
constexpr int kNarrowRows = kNarrowWaves * 16;     // 64
constexpr int kNarrowTiles = 2;

template<typename F, typename X, typename Y>
__global__ __launch_bounds__(kNarrowThreads) void dense_f16_narrow_kernel(
    const uint8_t* __restrict__ w, const X* __restrict__ x, Y* __restrict__ out,
    uint32_t m, uint32_t n, uint32_t k, uint32_t groups, uint32_t t0,
    const uint8_t* __restrict__ w2, Y* __restrict__ out2, uint32_t m2,
    const void* __restrict__ gate, bool gate_half) {
  constexpr int kTok = 16 * kNarrowTiles;
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTok * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint64_t row_bytes = (uint64_t)k / 256 * F::kBlockBytes;
  const uint32_t z = blockIdx.x % groups;
  uint32_t block = blockIdx.x / groups;
  const uint32_t blocks1 = (m + kNarrowRows - 1) / kNarrowRows;
  if (block >= blocks1) {
    block -= blocks1;
    w = w2;
    out = out2;
    m = m2;
  }
  const uint32_t row0 = block * kNarrowRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + ((uint64_t)z * m + row) * row_bytes;
  const uint32_t rows16 = (n - t0 + 15) / 16;
  const int live = (int)(rows16 < kNarrowTiles ? rows16 : kNarrowTiles);
  const uint64_t x_stride = (uint64_t)groups * k;
  using L = KLoop<F, kNarrowTiles, X, kNarrowThreads>;
  const uint32_t st = tid % kTok, sh = tid / kTok;
  const X* xs = t0 + st < n
                    ? x + (t0 + st) * x_stride + (uint64_t)z * k + L::kPer * sh
                    : nullptr;

  float8 acc[kNarrowTiles];
#pragma unroll
  for (int t = 0; t < kNarrowTiles; ++t)
    acc[t] = float8{};
  L::run(act, wr, xs, k, live, acc);

  float* stage = reinterpret_cast<float*>(act);  // [16 tokens][kNarrowRows + 4]
  constexpr int kStagePitch = kNarrowRows + 4;
  static_assert(16 * kStagePitch * 4 <= sizeof(act));
  const uint32_t valid = min((uint32_t)kNarrowRows, m - block * kNarrowRows);
  const uint64_t out_stride = (uint64_t)groups * m;
  const uint32_t s_token = tid / 8, s_col = (tid % 8) * 8;
#pragma unroll
  for (int t = 0; t < kNarrowTiles; ++t) {
    if (t >= live)
      break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
    __syncthreads();
    const uint32_t token = t0 + t * 16 + s_token;
    if (token < n && s_col < valid) {
      const float4 lo = *reinterpret_cast<const float4*>(
          stage + s_token * kStagePitch + s_col);
      const float4 hi = *reinterpret_cast<const float4*>(
          stage + s_token * kStagePitch + s_col + 4);
      const uint64_t at =
          token * out_stride + (uint64_t)z * m + block * kNarrowRows + s_col;
      Y* o = out + at;
      float v[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
      if (gate) {
        float g[8];
        if (gate_half) {
          const half8 gh = *reinterpret_cast<const half8*>(
              static_cast<const _Float16*>(gate) + at);
#pragma unroll
          for (int i = 0; i < 8; ++i) g[i] = (float)gh[i];
        } else {
          const float* gf = static_cast<const float*>(gate) + at;
          const float4 g0 = *reinterpret_cast<const float4*>(gf);
          const float4 g1 = *reinterpret_cast<const float4*>(gf + 4);
          g[0] = g0.x; g[1] = g0.y; g[2] = g0.z; g[3] = g0.w;
          g[4] = g1.x; g[5] = g1.y; g[6] = g1.z; g[7] = g1.w;
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
          v[i] *= 1.0f / (1.0f + __builtin_amdgcn_exp2f(-0x1.715476p+0f * g[i]));
      }
      if constexpr (sizeof(Y) == 4) {
        *reinterpret_cast<float4*>(o) =
            float4{finite_or_zero(v[0]), finite_or_zero(v[1]),
                   finite_or_zero(v[2]), finite_or_zero(v[3])};
        *reinterpret_cast<float4*>(o + 4) =
            float4{finite_or_zero(v[4]), finite_or_zero(v[5]),
                   finite_or_zero(v[6]), finite_or_zero(v[7])};
      } else {
        half8 hv;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          hv[i] = (_Float16)finite_or_zero(v[i]);
        *reinterpret_cast<half8*>(o) = hv;
      }
    }
  }
}


template<typename Y>
__global__ __launch_bounds__(kThreads)
void dense_q8_wo_kernel(const uint8_t* __restrict__ w,
                        const _Float16* __restrict__ x,
                        Y* __restrict__ out,
                        uint32_t m, uint32_t n, uint32_t k) {
  __shared__ __attribute__((aligned(16))) _Float16 act[2 * kTile * kPitch];
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  const uint64_t rb = (uint64_t)k / 256 * Q8::kBlockBytes;
  const uint32_t block = blockIdx.x;
  const uint32_t tile = blockIdx.y;
  const uint32_t row0 = block * kRows + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint8_t* wr = w + row * rb;
  const uint32_t t0 = tile * kTile;
  const uint32_t rows16 = (n - t0 + 15) / 16;
  const int live = (int)(rows16 < 8 ? rows16 : 8);
  const uint32_t st = tid % kTile, sh = tid / kTile;
  const _Float16* xs = x + (uint64_t)(t0 + st) * k + 16 * sh;
  using L = KLoop<Q8, 8, _Float16>;
  float8 acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t) acc[t] = float8{};
  L::run(act, wr, xs, k, live, acc);

  float* stg = reinterpret_cast<float*>(act);
  constexpr int kP = kRows + 4;
  const uint32_t s_tok = tid / 32, s_col = (tid % 32) * 8;
#pragma unroll
  for (int t = 0; t < 8; ++t) {
    if (t >= live) break;
    __syncthreads();
#pragma unroll
    for (int e = 0; e < 8; ++e)
      stg[(lane % 16) * kP + wave * 16 + 2 * e + h] = acc[t][e];
    __syncthreads();
    const float4 lo = *reinterpret_cast<const float4*>(stg + s_tok * kP + s_col);
    const float4 hi = *reinterpret_cast<const float4*>(stg + s_tok * kP + s_col + 4);
    Y* o = out + (uint64_t)(t0 + t * 16 + s_tok) * m + block * kRows + s_col;
    if constexpr (sizeof(Y) == 2) {
      *reinterpret_cast<half8*>(o) = half8{
          (_Float16)finite_or_zero(lo.x), (_Float16)finite_or_zero(lo.y),
          (_Float16)finite_or_zero(lo.z), (_Float16)finite_or_zero(lo.w),
          (_Float16)finite_or_zero(hi.x), (_Float16)finite_or_zero(hi.y),
          (_Float16)finite_or_zero(hi.z), (_Float16)finite_or_zero(hi.w)};
    } else {
      *reinterpret_cast<float4*>(o) =
          float4{finite_or_zero(lo.x), finite_or_zero(lo.y),
                 finite_or_zero(lo.z), finite_or_zero(lo.w)};
      *reinterpret_cast<float4*>(o + 4) =
          float4{finite_or_zero(hi.x), finite_or_zero(hi.y),
                 finite_or_zero(hi.z), finite_or_zero(hi.w)};
    }
  }
}

template<typename F, typename X, typename Y>
int dense_launch(const DenseArgs& a, hipStream_t stream) {
  const auto* xt = static_cast<const X*>(a.x);
  auto* yt = static_cast<Y*>(a.out);
  auto* y2 = static_cast<Y*>(a.out2);
  const uint32_t full = a.n / kTile, blocks = (a.m + kRows - 1) / kRows +
                                              (a.m2 + kRows - 1) / kRows;
  const bool use_regw =
      std::is_same_v<F, Q8> && sizeof(X) == 2 && a.groups == 1 &&
      a.gate == nullptr && a.k <= 3072 && !(a.m >= 16384 && a.k >= 3072) &&
      (uint64_t)std::max(a.m, a.m2) * (a.k / 32) * 34 < (1ull << 32) &&
      (uint64_t)a.n * a.k * 2 < (1ull << 32);
  if (full) {
    const uint64_t row_bytes = (uint64_t)a.k / 256 * F::kBlockBytes;
    const DenseChunks c = dense_chunks(
        kRows * row_bytes, (uint64_t)kTile * a.k * sizeof(X), blocks, full);
    if constexpr (std::is_same_v<F, Q8> && sizeof(X) == 2) {
      if (a.groups == 1 && a.w2 == nullptr && a.gate == nullptr &&
          a.m % 256 == 0 &&
          ((a.m >= 8192 && a.k == 3072) || (a.m >= 16384 && a.k == 1024)) &&
          (uint64_t)a.n * a.k * 2 < (1ull << 32)) {
        regw_q8_ag_kernel<true, Y>
            <<<dim3(blocks * full), kRegWThreads, 0, stream>>>(
                a.w, xt, yt, a.m, a.n, a.k, blocks, full,
                std::min(2u, blocks), std::min(8u, full));
      } else if (use_regw) {
        regw_q8_kernel<true, 8, Y>
            <<<dim3(blocks * full), kRegWThreads, 0, stream>>>(
                a.w, xt, yt, a.m, a.n, a.k, 0, a.w2, y2, a.m2, blocks, full,
                std::min(c.rows, blocks), std::min(c.tiles, full));
      } else if (a.groups == 1 && a.w2 == nullptr && a.gate == nullptr &&
                 a.m % kRows == 0 && a.k >= 8192) {
        dense_q8_wo_kernel<Y><<<dim3(blocks, full), kThreads, 0, stream>>>(
            a.w, xt, yt, a.m, a.n, a.k);
      } else {
        dense_f16_kernel<F, true, X, Y>
            <<<dim3(blocks * full * a.groups), kThreads, 0, stream>>>(
                a.w, xt, yt, a.m, a.n, a.k, a.groups, 0, a.w2, y2, a.m2, blocks,
                full, std::min(c.rows, blocks), std::min(c.tiles, full),
                a.gate, a.gate_half);
      }
    } else {
      dense_f16_kernel<F, true, X, Y>
          <<<dim3(blocks * full * a.groups), kThreads, 0, stream>>>(
              a.w, xt, yt, a.m, a.n, a.k, a.groups, 0, a.w2, y2, a.m2, blocks,
              full, std::min(c.rows, blocks), std::min(c.tiles, full), a.gate, a.gate_half);
    }
  }
  const uint32_t rem = a.n % kTile;
  if (rem > 0) {
    const uint32_t t0 = full * kTile;
    if constexpr (std::is_same_v<F, Q8> && sizeof(X) == 2) {
      if (use_regw) {
        if (rem > 64)
          regw_q8_kernel<false, 8, Y>
              <<<dim3(blocks), kRegWThreads, 0, stream>>>(
                  a.w, xt, yt, a.m, a.n, a.k, full, a.w2, y2, a.m2, blocks, 1,
                  blocks, 1);
        else if (rem > 32)
          regw_q8_kernel<false, 4, Y>
              <<<dim3(blocks), kRegWThreads, 0, stream>>>(
                  a.w, xt, yt, a.m, a.n, a.k, full, a.w2, y2, a.m2, blocks, 1,
                  blocks, 1);
        else
          regw_q8_kernel<false, 2, Y>
              <<<dim3(blocks), kRegWThreads, 0, stream>>>(
                  a.w, xt, yt, a.m, a.n, a.k, full, a.w2, y2, a.m2, blocks, 1,
                  blocks, 1);
        return hipGetLastError() == hipSuccess ? 0 : 1;
      }
    }
    const uint32_t nblocks = (a.m + kNarrowRows - 1) / kNarrowRows +
                             (a.m2 + kNarrowRows - 1) / kNarrowRows;
    if (rem <= 16 * kNarrowTiles) {
      dense_f16_narrow_kernel<F, X, Y>
          <<<dim3(nblocks * a.groups), kNarrowThreads, 0, stream>>>(
              a.w, xt, yt, a.m, a.n, a.k, a.groups, t0, a.w2, y2, a.m2, a.gate, a.gate_half);
    } else {
      dense_f16_kernel<F, false, X, Y>
          <<<dim3(blocks * a.groups), kThreads, 0, stream>>>(
              a.w, xt, yt, a.m, a.n, a.k, a.groups, full, a.w2, y2, a.m2,
              blocks, 1, blocks, 1, a.gate, a.gate_half);
    }
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

template<typename F>
int dense_io(const DenseArgs& a, uint32_t io, hipStream_t stream) {
  switch (io & (HY4_F16_X_HALF | HY4_F16_OUT_HALF)) {
    case 0:
      return dense_launch<F, float, float>(a, stream);
    case HY4_F16_X_HALF:
      return dense_launch<F, _Float16, float>(a, stream);
    case HY4_F16_OUT_HALF:
      return dense_launch<F, float, _Float16>(a, stream);
    default:
      return dense_launch<F, _Float16, _Float16>(a, stream);
  }
}

int dense_run(int type, const DenseArgs& a, uint32_t io, hipStream_t stream) {
  if (a.m == 0 || a.m % 16 != 0 || a.m2 % 16 != 0 || a.k % 256 != 0 ||
      a.n == 0 || a.groups == 0 || (a.m2 && a.groups != 1) ||
      (io & ~(HY4_F16_X_HALF | HY4_F16_OUT_HALF | HY4_F16_GATE_HALF)))
    return 1;
  switch (type) {
    case HY4_TYPE_Q8_0:
      return dense_io<Q8>(a, io, stream);
    case HY4_TYPE_Q4_K:
      return dense_io<Q4K>(a, io, stream);
    case HY4_TYPE_Q5_K:
      return dense_io<Q5K>(a, io, stream);
    case HY4_TYPE_Q6_K:
      return dense_io<Q6K>(a, io, stream);
    default:
      return 1;
  }
}

/* ---- Routed experts: a workgroup takes one 128-slot tile of one expert. ----
 *
 * `rows` holds the slots grouped by expert (expert e owns rows[bounds[e] ..
 * bounds[e + 1])), and each tile entry (expert | index << 16) names 128 of
 * them (16-slot tiles past the bucket are skipped, so a wide tile pads no
 * more than a narrow one, and with four tiles the compiler hoists every
 * fragment load and spills). Slot s reads x row s / x_div. Without a pair the
 * 16 waves take 256 weight rows and store y[s, r] (FP32). With a pair, waves
 * 0-7 take 128 gate rows and waves 8-15 the same up rows; the up waves pass
 * their sums through LDS and the gate waves store y[s, r] = route_w[s]
 * silu(min(g, limit)) clamp(u, +-limit) as FP16 (no clamp for limit <= 0). */
constexpr int kSlots = 128;

template<typename F, typename FUp, typename X, bool kPair, bool kOutHalf = false>
__global__ __launch_bounds__(kThreads) void routed_f16_kernel(
    const uint8_t* __restrict__ w0, uint64_t expert_bytes,
    const uint8_t* __restrict__ w1, uint64_t up_expert_bytes,
    const X* __restrict__ x, uint32_t x_div, const int32_t* __restrict__ rows,
    const int32_t* __restrict__ bounds, const int32_t* __restrict__ tiles,
    const float* __restrict__ route_w, float limit, void* __restrict__ y,
    uint32_t m, uint32_t k) {
  /* The activation stages (2 x 128 x kPitch halves) and, after the K loop,
   * half the up sums (8 waves x 4 tiles x 8 x 32 floats) share one buffer. */
  constexpr int kActBytes = 2 * kSlots * kPitch * 2,
                kUpBytes = 8 * 4 * 8 * 32 * 4;
  __shared__ __attribute__((aligned(16))) uint8_t
      smem[kPair ? (kActBytes > kUpBytes ? kActBytes : kUpBytes) : kActBytes];
  __shared__ int32_t slot_of[kSlots];
  const int tile = tiles[blockIdx.y];
  if (tile < 0)
    return;
  const int expert = tile & 0xffff;
  const int begin = bounds[expert] + (tile >> 16) * kSlots;
  const int count = min(kSlots, bounds[expert + 1] - begin);
  const int live = (count + 15) / 16;
  const int tid = threadIdx.x, wave = tid / 32, lane = tid % 32, h = lane / 16;
  if (tid < kSlots)
    slot_of[tid] = tid < count ? rows[begin + tid] : -1;
  __syncthreads();

  const int mat = kPair ? wave / 8 : 0;
  const uint32_t row0 =
      kPair ? blockIdx.x * 128 + (wave % 8) * 16 : blockIdx.x * 256 + wave * 16;
  const uint32_t row = min(row0 + lane % 16, m - 1);
  const uint64_t row_bytes0 = (uint64_t)k / 256 * F::kBlockBytes;
  const uint64_t row_bytes1 = (uint64_t)k / 256 * FUp::kBlockBytes;
  const uint8_t* wr =
      mat ? (w1 + (uint64_t)expert * up_expert_bytes + row * row_bytes1)
          : (w0 + (uint64_t)expert * expert_bytes + row * row_bytes0);

  using L0 = KLoop<F, 8, X>;
  using L1 = KLoop<FUp, 8, X>;
  static_assert(L0::kPer == L1::kPer, "matching activation staging");
  const uint32_t st = tid % kSlots, sh = tid / kSlots;
  const int32_t s_slot = slot_of[st];
  const X* xs = s_slot >= 0
                    ? x + (uint64_t)(s_slot / (int)x_div) * k + L0::kPer * sh
                    : nullptr;

  float8 acc[8];
#pragma unroll
  for (int t = 0; t < 8; ++t)
    acc[t] = float8{};
  if constexpr (!kPair || std::is_same_v<F, FUp>) {
    L0::run(reinterpret_cast<_Float16*>(smem), wr, xs, k, live, acc);
  } else {
    if (mat)
      L1::run(reinterpret_cast<_Float16*>(smem), wr, xs, k, live, acc);
    else
      L0::run(reinterpret_cast<_Float16*>(smem), wr, xs, k, live, acc);
  }

  if constexpr (kPair) {
    float* up = reinterpret_cast<float*>(smem);
    /* Tiles 0-3, then 4-7: each round's up sums fill the buffer. */
#pragma unroll
    for (int half = 0; half < 2; ++half) {
      __syncthreads();  // the activation stages or the previous round are read
      if (mat) {
#pragma unroll
        for (int t = 0; t < 4; ++t)
#pragma unroll
          for (int e = 0; e < 8; ++e)
            up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane] =
                acc[4 * half + t][e];
      }
      __syncthreads();
      if (mat || row0 >= m)
        continue;
#pragma unroll
      for (int t = 0; t < 4; ++t) {
        if (4 * half + t >= live)
          continue;
        const int32_t slot = slot_of[(4 * half + t) * 16 + lane % 16];
        if (slot < 0)
          continue;
        const float rw = route_w[slot];
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          float g = finite_or_zero(acc[4 * half + t][e]);
          float u =
              finite_or_zero(up[(((wave % 8) * 4 + t) * 8 + e) * 32 + lane]);
          if (limit > 0.0f) {
            g = __builtin_fminf(g, limit);
            u = __builtin_fminf(__builtin_fmaxf(u, -limit), limit);
          }
          const float v =
              g / (1.0f + __builtin_amdgcn_exp2f(0x1.715476p+0f * -g)) * u * rw;
          static_cast<_Float16*>(y)[(uint64_t)slot * m + row0 + 2 * e + h] =
              static_cast<_Float16>(v);
        }
      }
    }
  } else {
    // Stage each 16-slot tile through LDS so every slot leaves as two
    // coalesced 16-byte float4 stores instead of scattered 4-byte writes.
    float* stage = reinterpret_cast<float*>(smem);  // [16 slots][256 + 4]
    constexpr int kStagePitch = kRows + 4;
    static_assert(16 * kStagePitch * 4 <= kActBytes);
    const uint32_t valid = min((uint32_t)kRows, m - blockIdx.x * kRows);
    const uint32_t s_tok = tid / 32, s_col = (tid % 32) * 8;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      if (t >= live)
        break;
      __syncthreads();
#pragma unroll
      for (int e = 0; e < 8; ++e)
        stage[(lane % 16) * kStagePitch + wave * 16 + 2 * e + h] = acc[t][e];
      __syncthreads();
      const int32_t slot = slot_of[t * 16 + s_tok];
      if (slot >= 0 && s_col < valid) {
        const float4 lo = *reinterpret_cast<const float4*>(
            stage + s_tok * kStagePitch + s_col);
        const float4 hi = *reinterpret_cast<const float4*>(
            stage + s_tok * kStagePitch + s_col + 4);
        if constexpr (kOutHalf) {
          _Float16* o = static_cast<_Float16*>(y) + (uint64_t)slot * m +
                        blockIdx.x * kRows + s_col;
          half8 hv = {(_Float16)finite_or_zero(lo.x), (_Float16)finite_or_zero(lo.y),
                      (_Float16)finite_or_zero(lo.z), (_Float16)finite_or_zero(lo.w),
                      (_Float16)finite_or_zero(hi.x), (_Float16)finite_or_zero(hi.y),
                      (_Float16)finite_or_zero(hi.z), (_Float16)finite_or_zero(hi.w)};
          *reinterpret_cast<half8*>(o) = hv;
        } else {
          float* o = static_cast<float*>(y) + (uint64_t)slot * m +
                     blockIdx.x * kRows + s_col;
          *reinterpret_cast<float4*>(o) =
              float4{finite_or_zero(lo.x), finite_or_zero(lo.y),
                     finite_or_zero(lo.z), finite_or_zero(lo.w)};
          *reinterpret_cast<float4*>(o + 4) =
              float4{finite_or_zero(hi.x), finite_or_zero(hi.y),
                     finite_or_zero(hi.z), finite_or_zero(hi.w)};
        }
      }
    }
  }
}

template<typename F, typename FUp>
int routed_launch(const void* w, uint64_t expert_bytes, const void* w_up,
                  uint64_t up_expert_bytes, const void* x, uint32_t x_div,
                  const int32_t* rows, const int32_t* bounds,
                  const int32_t* tiles, uint32_t n_tiles, const float* route_w,
                  float limit, void* y, uint32_t m, uint32_t k,
                  hipStream_t stream) {
  const auto* a = static_cast<const uint8_t*>(w);
  const auto* b = static_cast<const uint8_t*>(w_up);
  if (w_up)
    routed_f16_kernel<F, FUp, _Float16, true>
        <<<dim3((m + 127) / 128, n_tiles), kThreads, 0, stream>>>(
            a, expert_bytes, b, up_expert_bytes,
            static_cast<const _Float16*>(x), x_div, rows, bounds, tiles,
            route_w, limit, y, m, k);
  else
    routed_f16_kernel<F, F, _Float16, false>
        <<<dim3((m + 255) / 256, n_tiles), kThreads, 0, stream>>>(
            a, expert_bytes, nullptr, 0, static_cast<const _Float16*>(x), x_div,
            rows, bounds, tiles, nullptr, 0.0f, y, m, k);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

constexpr int kMaxPlanExperts = 1024;

__global__ void __launch_bounds__(512)
    routed_plan_kernel(const int32_t* __restrict__ ids, uint32_t slots,
                       uint32_t n_experts, int32_t* __restrict__ rows,
                       int32_t* __restrict__ bounds,
                       int32_t* __restrict__ tiles, uint32_t max_tiles) {
  __shared__ uint32_t counts[kMaxPlanExperts];
  __shared__ uint32_t offsets[kMaxPlanExperts + 1];
  __shared__ uint32_t tile_off[kMaxPlanExperts + 1];
  const uint32_t tid = threadIdx.x;
  for (uint32_t e = tid; e < n_experts; e += blockDim.x)
    counts[e] = 0;
  __syncthreads();
  for (uint32_t s = tid; s < slots; s += blockDim.x) {
    const int32_t e = ids[s];
    if (e >= 0 && (uint32_t)e < n_experts)
      atomicAdd(&counts[e], 1u);
  }
  __syncthreads();
  // Prefix sums for row bounds and tile offsets (n_experts <= 1024).
  if (tid == 0) {
    uint32_t rsum = 0, tsum = 0;
    for (uint32_t e = 0; e < n_experts; ++e) {
      offsets[e] = rsum;
      tile_off[e] = tsum;
      const uint32_t c = counts[e];
      rsum += c;
      tsum += (c + kSlots - 1) / kSlots;
    }
    offsets[n_experts] = rsum;
    tile_off[n_experts] = tsum;
  }
  __syncthreads();
  for (uint32_t e = tid; e <= n_experts; e += blockDim.x)
    bounds[e] = (int32_t)offsets[e];
  for (uint32_t e = tid; e < n_experts; e += blockDim.x) {
    const uint32_t c = counts[e];
    const uint32_t nt = (c + kSlots - 1) / kSlots;
    const uint32_t t0 = tile_off[e];
    for (uint32_t k = 0; k < nt; ++k)
      tiles[t0 + k] = (int32_t)(e | (k << 16));
    counts[e] = offsets[e];
  }
  const uint32_t total_tiles = tile_off[n_experts];
  for (uint32_t t = total_tiles + tid; t < max_tiles; t += blockDim.x)
    tiles[t] = -1;
  __syncthreads();
  for (uint32_t s = tid; s < slots; s += blockDim.x) {
    const int32_t e = ids[s];
    if (e >= 0 && (uint32_t)e < n_experts) {
      const uint32_t pos = atomicAdd(&counts[e], 1u);
      rows[pos] = (int32_t)s;
    }
  }
}

}  // namespace

int hy4_f16_dense(int type, const void* w, const void* x, void* out, uint32_t m,
                  uint32_t n, uint32_t k, uint32_t groups, uint32_t io,
                  hipStream_t stream) {
  return dense_run(type,
                   {static_cast<const uint8_t*>(w), x, out, m, n, k, groups,
                    nullptr, nullptr, 0},
                   io, stream);
}

int hy4_f16_dense_gated(int type, const void* w, const void* x, void* out,
                        uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                        uint32_t io, const float* gate, hipStream_t stream) {
  if (m % 16 != 0)
    return 1;
  return dense_run(type,
                   {static_cast<const uint8_t*>(w), x, out, m, n, k, groups,
                    nullptr, nullptr, 0, gate, (io & HY4_F16_GATE_HALF) != 0},
                   io, stream);
}

int hy4_f16_dense_pair(int type, const void* w1, void* out1, uint32_t m1,
                       const void* w2, void* out2, uint32_t m2, const void* x,
                       uint32_t n, uint32_t k, uint32_t io,
                       hipStream_t stream) {
  return dense_run(type,
                   {static_cast<const uint8_t*>(w1), x, out1, m1, n, k, 1,
                    static_cast<const uint8_t*>(w2), out2, m2},
                   io, stream);
}

int hy4_f16_routed_mixed(int type, const void* w, uint64_t expert_bytes,
                         int up_type, const void* w_up,
                         uint64_t up_expert_bytes, const void* x,
                         uint32_t x_div, const int32_t* rows,
                         const int32_t* bounds, const int32_t* tiles,
                         uint32_t n_tiles, const float* route_w, float limit,
                         void* y, uint32_t m, uint32_t k, hipStream_t stream) {
  if (k % 256 != 0 || m == 0 || m % 16 != 0 || n_tiles == 0 || x_div == 0)
    return 1;
  const int eff_up = w_up ? up_type : type;
  if (type == eff_up) {
    switch (type) {
      case HY4_TYPE_Q8_0:
        return routed_launch<Q8, Q8>(w, expert_bytes, w_up, up_expert_bytes, x,
                                     x_div, rows, bounds, tiles, n_tiles,
                                     route_w, limit, y, m, k, stream);
      case HY4_TYPE_Q4_K:
        return routed_launch<Q4K, Q4K>(w, expert_bytes, w_up, up_expert_bytes,
                                       x, x_div, rows, bounds, tiles, n_tiles,
                                       route_w, limit, y, m, k, stream);
      case HY4_TYPE_Q5_K:
        return routed_launch<Q5K, Q5K>(w, expert_bytes, w_up, up_expert_bytes,
                                       x, x_div, rows, bounds, tiles, n_tiles,
                                       route_w, limit, y, m, k, stream);
      case HY4_TYPE_Q6_K:
        return routed_launch<Q6K, Q6K>(w, expert_bytes, w_up, up_expert_bytes,
                                       x, x_div, rows, bounds, tiles, n_tiles,
                                       route_w, limit, y, m, k, stream);
      default:
        return 1;
    }
  }
  if (type == HY4_TYPE_Q4_K && eff_up == HY4_TYPE_Q6_K)
    return routed_launch<Q4K, Q6K>(w, expert_bytes, w_up, up_expert_bytes, x,
                                   x_div, rows, bounds, tiles, n_tiles, route_w,
                                   limit, y, m, k, stream);
  if (type == HY4_TYPE_Q4_K && eff_up == HY4_TYPE_Q5_K)
    return routed_launch<Q4K, Q5K>(w, expert_bytes, w_up, up_expert_bytes, x,
                                   x_div, rows, bounds, tiles, n_tiles, route_w,
                                   limit, y, m, k, stream);
  if (type == HY4_TYPE_Q5_K && eff_up == HY4_TYPE_Q6_K)
    return routed_launch<Q5K, Q6K>(w, expert_bytes, w_up, up_expert_bytes, x,
                                   x_div, rows, bounds, tiles, n_tiles, route_w,
                                   limit, y, m, k, stream);
  if (type == HY4_TYPE_Q6_K && eff_up == HY4_TYPE_Q4_K)
    return routed_launch<Q6K, Q4K>(w, expert_bytes, w_up, up_expert_bytes, x,
                                   x_div, rows, bounds, tiles, n_tiles, route_w,
                                   limit, y, m, k, stream);
  return 1;
}

int hy4_f16_routed(int type, const void* w, const void* w_up,
                   uint64_t expert_bytes, const void* x, uint32_t x_div,
                   const int32_t* rows, const int32_t* bounds,
                   const int32_t* tiles, uint32_t n_tiles, const float* route_w,
                   float limit, void* y, uint32_t m, uint32_t k,
                   hipStream_t stream) {
  return hy4_f16_routed_mixed(type, w, expert_bytes, type, w_up, expert_bytes,
                              x, x_div, rows, bounds, tiles, n_tiles, route_w,
                              limit, y, m, k, stream);
}

uint32_t hy4_f16_routed_plan(const int32_t* ids, uint32_t slots,
                             uint32_t n_experts, int32_t* rows, int32_t* bounds,
                             int32_t* tiles) {
  for (uint32_t e = 0; e <= n_experts; ++e)
    bounds[e] = 0;
  for (uint32_t s = 0; s < slots; ++s)
    if (ids[s] >= 0 && (uint32_t)ids[s] < n_experts)
      ++bounds[ids[s] + 1];
  for (uint32_t e = 0; e < n_experts; ++e)
    bounds[e + 1] += bounds[e];
  uint32_t n_tiles = 0;
  for (uint32_t e = 0; e < n_experts; ++e)
    for (int32_t t = 0; t * kSlots < bounds[e + 1] - bounds[e]; ++t)
      tiles[n_tiles++] = (int32_t)(e | (uint32_t)t << 16);
  /* Fill each bucket in slot order, using the next bucket's start as a cursor.
   */
  for (uint32_t s = 0; s < slots; ++s)
    if (ids[s] >= 0 && (uint32_t)ids[s] < n_experts)
      rows[bounds[ids[s]]++] = (int32_t)s;
  for (uint32_t e = n_experts; e > 0; --e)
    bounds[e] = bounds[e - 1];
  bounds[0] = 0;
  return n_tiles;
}

uint32_t hy4_f16_routed_max_tiles(uint32_t slots, uint32_t n_experts) {
  const uint32_t bound = slots / kSlots + n_experts;
  return slots < bound ? slots : bound;
}

int hy4_f16_routed_plan_gpu(const int32_t* ids, uint32_t slots,
                            uint32_t n_experts, int32_t* rows, int32_t* bounds,
                            int32_t* tiles, uint32_t max_tiles,
                            hipStream_t stream) {
  if (n_experts == 0 || n_experts > (uint32_t)kMaxPlanExperts)
    return 1;
  if (slots == 0) {
    if (hipMemsetAsync(bounds, 0, (size_t)(n_experts + 1) * sizeof(int32_t),
                       stream) != hipSuccess)
      return 1;
    return 0;
  }
  if (max_tiles < hy4_f16_routed_max_tiles(slots, n_experts))
    return 1;
  routed_plan_kernel<<<1, 512, 0, stream>>>(ids, slots, n_experts, rows, bounds,
                                            tiles, max_tiles);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}



int hy4_sgemm_nt_f16_f16x(const uint16_t* x_half, const uint16_t* w_half,
                          float* y, uint32_t n, uint32_t m, uint32_t k,
                          hipStream_t stream) {
  if (n == 0 || m == 0) return 0;
  if (k % 64 != 0 || m % 16 != 0) return 1;
  const uint32_t rb = (m + 255) / 256;
  const uint32_t full = n / 128;
  const auto* xh = reinterpret_cast<const _Float16*>(x_half);
  const auto* wh = reinterpret_cast<const _Float16*>(w_half);
  if (full)
    regw_f16_kernel<true><<<dim3(rb, full), 256, 0, stream>>>(wh, xh, y, m, n, k);
  if (n % 128)
    regw_f16_kernel<false><<<dim3(rb, 1), 256, 0, stream>>>(
        wh, xh + (uint64_t)full * 128 * k, y + (uint64_t)full * 128 * m,
        m, n - full * 128, k);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_sgemm_nt_bf16_f16x(const uint16_t* x_half, const uint16_t* w,
                           float* y, uint32_t n, uint32_t m, uint32_t k,
                           hipStream_t stream) {
  if (n == 0 || m == 0) return 0;
  if (k % 64 != 0 || m % 16 != 0) return 1;
  const uint32_t rb = (m + 255) / 256;
  const uint32_t full = n / 128;
  const auto* xh = reinterpret_cast<const _Float16*>(x_half);
  if (full)
    regw_bf16_kernel<true><<<dim3(rb, full), 256, 0, stream>>>(w, xh, y, m, n, k);
  if (n % 128)
    regw_bf16_kernel<false><<<dim3(rb, 1), 256, 0, stream>>>(
        w, xh + (uint64_t)full * 128 * k, y + (uint64_t)full * 128 * m,
        m, n - full * 128, k);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

int hy4_f16_routed_half(int type, const void* w, uint64_t expert_bytes,
                        const void* x, uint32_t x_div, const int32_t* rows,
                        const int32_t* bounds, const int32_t* tiles,
                        uint32_t n_tiles, void* y_half, uint32_t m, uint32_t k,
                        hipStream_t stream) {
  if (k % 256 != 0 || m == 0 || m % 16 != 0 || n_tiles == 0 || x_div == 0)
    return 1;
  const auto* a = static_cast<const uint8_t*>(w);
  const auto* xh = static_cast<const _Float16*>(x);
  dim3 grid((m + 255) / 256, n_tiles);
  switch (type) {
    case HY4_TYPE_Q8_0:
      routed_f16_kernel<Q8, Q8, _Float16, false, true><<<grid, kThreads, 0, stream>>>(
          a, expert_bytes, nullptr, 0, xh, x_div, rows, bounds, tiles, nullptr, 0.0f, y_half, m, k);
      break;
    case HY4_TYPE_Q4_K:
      routed_f16_kernel<Q4K, Q4K, _Float16, false, true><<<grid, kThreads, 0, stream>>>(
          a, expert_bytes, nullptr, 0, xh, x_div, rows, bounds, tiles, nullptr, 0.0f, y_half, m, k);
      break;
    case HY4_TYPE_Q5_K:
      routed_f16_kernel<Q5K, Q5K, _Float16, false, true><<<grid, kThreads, 0, stream>>>(
          a, expert_bytes, nullptr, 0, xh, x_div, rows, bounds, tiles, nullptr, 0.0f, y_half, m, k);
      break;
    case HY4_TYPE_Q6_K:
      routed_f16_kernel<Q6K, Q6K, _Float16, false, true><<<grid, kThreads, 0, stream>>>(
          a, expert_bytes, nullptr, 0, xh, x_div, rows, bounds, tiles, nullptr, 0.0f, y_half, m, k);
      break;
    default:
      return 1;
  }
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
