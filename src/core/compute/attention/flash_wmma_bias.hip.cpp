#if defined(ENGINE_ENABLE_HIP)
#include "src/core/compute/attention/flash_wmma_bias.hpp"

#include <type_traits>

#include "src/core/compute/attention/flash_wmma_kernel.hpp"

namespace mbufo::core::compute::flash_wmma_gqa {
namespace {

__device__ __forceinline__ std::uint32_t RingSlot(std::uint32_t ring,
                                                  std::uint32_t key) {
  return ring != 0u ? key % ring : key;
}

struct F16RingKv {
  F16DenseKv rows;
  std::uint32_t ring;
  using Raw = uint4;
  __device__ __forceinline__ uint4 RawK(std::uint32_t slot, std::uint32_t h,
                                        std::uint32_t c8) const {
    return rows.RawK(slot, h, c8);
  }
  __device__ __forceinline__ uint4 RawV(std::uint32_t slot, std::uint32_t h,
                                        std::uint32_t c8) const {
    return rows.RawV(slot, h, c8);
  }
  static __device__ __forceinline__ uint4 UnpackK(uint4 raw) { return raw; }
  static __device__ __forceinline__ uint4 UnpackV(uint4 raw) { return raw; }
  __device__ __forceinline__ std::uint32_t Base(std::uint32_t key) const {
    return RingSlot(ring, key);
  }
  __device__ __forceinline__ uint4 K(std::uint32_t slot, std::uint32_t h,
                                     std::uint32_t c8) const {
    return rows.K(slot, h, c8);
  }
  __device__ __forceinline__ uint4 V(std::uint32_t slot, std::uint32_t h,
                                     std::uint32_t c8) const {
    return rows.V(slot, h, c8);
  }
};

/// Eight consecutive elements (c8 is a multiple of 8) of a blocked row as F16.
template<typename Codec>
__device__ __forceinline__ uint4 Dequant8(const std::uint8_t* row,
                                          std::uint32_t c8) {
  const std::uint8_t* block = row + (c8 / 32u) * Codec::kBlockBytes;
  const std::uint32_t off = c8 % 32u;
  const float scale = blocked_kv::LoadScaleF16(block + Codec::kBlockBytes - 2u);
  float x[8];
  if constexpr (std::is_same_v<Codec, blocked_kv::KvCodecQ4>) {
    const std::uint16_t* p =
        reinterpret_cast<const std::uint16_t*>(block + off / 2u);
    const std::uint32_t bits = p[0] | (static_cast<std::uint32_t>(p[1]) << 16);
#pragma unroll
    for (std::uint32_t e = 0; e < 8; ++e)
      x[e] =
          static_cast<float>(Codec::DecodeNibble((bits >> (4u * e)) & 0xFu)) *
          scale;
  } else {
    const auto* p = reinterpret_cast<const typename Codec::Elem*>(block + off);
#pragma unroll
    for (std::uint32_t e = 0; e < 8; ++e)
      x[e] = Codec::Decode(p[e]) * scale;
  }
  return make_uint4(PackHalves(x[0], x[1]), PackHalves(x[2], x[3]),
                    PackHalves(x[4], x[5]), PackHalves(x[6], x[7]));
}

/// The bytes behind Dequant8, still encoded: fetched early, decoded late.
struct BlockedRaw {
  std::uint32_t lo, hi, scale;
};
template<typename Codec>
__device__ __forceinline__ BlockedRaw LoadRaw8(const std::uint8_t* row,
                                               std::uint32_t c8) {
  const std::uint8_t* block = row + (c8 / 32u) * Codec::kBlockBytes;
  const std::uint32_t off = c8 % 32u;
  BlockedRaw raw{};
  raw.scale = *reinterpret_cast<const std::uint16_t*>(
      block + Codec::kBlockBytes - 2u);
  if constexpr (std::is_same_v<Codec, blocked_kv::KvCodecQ4>) {
    const auto* p = reinterpret_cast<const std::uint16_t*>(block + off / 2u);
    raw.lo = p[0] | (static_cast<std::uint32_t>(p[1]) << 16);
  } else {
    const auto* p = reinterpret_cast<const std::uint16_t*>(block + off);
    raw.lo = p[0] | (static_cast<std::uint32_t>(p[1]) << 16);
    raw.hi = p[2] | (static_cast<std::uint32_t>(p[3]) << 16);
  }
  return raw;
}
template<typename Codec>
__device__ __forceinline__ uint4 Decode8(BlockedRaw raw) {
  // One block's worth of layout: eight elements, then the scale.
  const float scale =
      blocked_kv::LoadScaleF16(reinterpret_cast<const std::uint8_t*>(&raw.scale));
  float x[8];
#pragma unroll
  for (std::uint32_t e = 0; e < 8; ++e) {
    if constexpr (std::is_same_v<Codec, blocked_kv::KvCodecQ4>) {
      x[e] = static_cast<float>(
                 Codec::DecodeNibble((raw.lo >> (4u * e)) & 0xFu)) *
             scale;
    } else {
      const std::uint32_t word = e < 4u ? raw.lo : raw.hi;
      x[e] = Codec::Decode(static_cast<typename Codec::Elem>(
                 (word >> (8u * (e & 3u))) & 0xFFu)) *
             scale;
    }
  }
  return make_uint4(PackHalves(x[0], x[1]), PackHalves(x[2], x[3]),
                    PackHalves(x[4], x[5]), PackHalves(x[6], x[7]));
}
template<typename KCodec, typename VCodec>
struct BlockedRingKv {
  using Raw = BlockedRaw;
  __device__ __forceinline__ Raw RawK(std::uint32_t slot, std::uint32_t h,
                                      std::uint32_t c8) const {
    return LoadRaw8<KCodec>(
        k.data + static_cast<std::size_t>(slot) * k.row_stride +
            static_cast<std::size_t>(h) * k.head_stride,
        c8);
  }
  __device__ __forceinline__ Raw RawV(std::uint32_t slot, std::uint32_t h,
                                      std::uint32_t c8) const {
    return LoadRaw8<VCodec>(
        v.data + static_cast<std::size_t>(slot) * v.row_stride +
            static_cast<std::size_t>(h) * v.head_stride,
        c8);
  }
  static __device__ __forceinline__ uint4 UnpackK(Raw raw) {
    return Decode8<KCodec>(raw);
  }
  static __device__ __forceinline__ uint4 UnpackV(Raw raw) {
    return Decode8<VCodec>(raw);
  }
  blocked_kv::BlockedKvView<KCodec> k;
  blocked_kv::BlockedKvView<VCodec> v;
  std::uint32_t ring;
  __device__ __forceinline__ std::uint32_t Base(std::uint32_t key) const {
    return RingSlot(ring, key);
  }
  __device__ __forceinline__ uint4 K(std::uint32_t slot, std::uint32_t h,
                                     std::uint32_t c8) const {
    return Dequant8<KCodec>(
        k.data + static_cast<std::size_t>(slot) * k.row_stride +
            static_cast<std::size_t>(h) * k.head_stride,
        c8);
  }
  __device__ __forceinline__ uint4 V(std::uint32_t slot, std::uint32_t h,
                                     std::uint32_t c8) const {
    return Dequant8<VCodec>(v.data +
                                static_cast<std::size_t>(slot) * v.row_stride +
                                static_cast<std::size_t>(h) * v.head_stride,
                            c8);
  }
};

template<std::uint32_t kQBlocks, typename Kv>
void LaunchBias(const BiasPrefillInput& in, const Kv& kv) {
  constexpr std::uint32_t kHeadWaves = 3;
  const dim3 grid((in.n_tokens + kRows * kQBlocks - 1) / (kRows * kQBlocks),
                  in.heads / kHeadWaves);
  hipLaunchKernelGGL((FlashWmmaKernel<128, kHeadWaves, kQBlocks, Kv, true>),
                     grid, dim3(32 * kHeadWaves * kQBlocks), 0, in.stream, in.q,
                     kv, in.sinks, in.out, in.start_pos, in.n_tokens, in.heads,
                     in.kv_heads, in.window, in.score_scale,
                     RelBias{in.rel, in.rel_bank, in.rel_extent});
}

template<typename Kv>
bool Run(const BiasPrefillInput& in, const Kv& kv) {
  if (!IsFlashWmmaBiasSupported(in) || in.n_tokens == 0 || in.q == nullptr ||
      in.out == nullptr || in.rel == nullptr || in.rel_bank == nullptr)
    return false;
  // With three heads per block, wide query tiles win as soon as the second half
  // holds any query: the KV tile read is shared by twice as many rows.
  if (in.n_tokens > 32)
    LaunchBias<5>(in, kv);
  else
    LaunchBias<2>(in, kv);
  return true;
}

}  // namespace

bool FlashWmmaPrefillBias(const BiasPrefillInput& in, const __half* k,
                          const __half* v) {
  if (k == nullptr || v == nullptr)
    return false;
  const std::size_t head = in.head_dim;
  return Run(in, F16RingKv{{k, v, head * in.kv_heads, head}, in.ring});
}

bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& v) {
  if (k.data == nullptr || v.data == nullptr)
    return false;
  return Run(in, BlockedRingKv<blocked_kv::KvCodecQ8, blocked_kv::KvCodecQ8>{k, v, in.ring});
}

bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& v) {
  if (k.data == nullptr || v.data == nullptr)
    return false;
  return Run(in, BlockedRingKv<blocked_kv::KvCodecQ8, blocked_kv::KvCodecQ4>{k, v, in.ring});
}

bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ8>& v) {
  if (k.data == nullptr || v.data == nullptr)
    return false;
  return Run(in, BlockedRingKv<blocked_kv::KvCodecQ4, blocked_kv::KvCodecQ8>{k, v, in.ring});
}

bool FlashWmmaPrefillBias(
    const BiasPrefillInput& in,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& k,
    const blocked_kv::BlockedKvView<blocked_kv::KvCodecQ4>& v) {
  if (k.data == nullptr || v.data == nullptr)
    return false;
  return Run(in, BlockedRingKv<blocked_kv::KvCodecQ4, blocked_kv::KvCodecQ4>{k, v, in.ring});
}

}  // namespace mbufo::core::compute::flash_wmma_gqa

#endif  // defined(ENGINE_ENABLE_HIP)
