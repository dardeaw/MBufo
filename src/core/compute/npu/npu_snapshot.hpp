#pragma once
// Compact, HIP-free snapshot for NPU decoder state (KV cache + GDN recurrent
// state + LFM3 short-conv state + boundary last_hidden).
//
// KV compression reuses the repository's single blocked-KV codec definition
// (`src/core/compute/attention/blocked_kv_codec.hpp`: KvCodecQ8, KvCodecQ4,
// ScaleFromAmax, StoreScaleF16, LoadScaleF16, BlockedRowBytes,
// MakeBlockedKvView, RequireKvView, KvMaybeRotateBlock, KvInverseRotate32).
// Rotated blocks (adaptive mode=2: peak/RMS > 3.5) are flagged by negating
// the stored f16 block scale — zero extra metadata bytes, identical wire
// format to GPU `blocked_kv.hip.cpp`.
//
// Recurrent and short-conv states stay FP32 because they are tiny relative to
// KV and sensitive to quantization drift.
//
// Serialization layout ("MNPS" v1):
//   [4B magic "MNPS"] [u32 version=1] [u32 kv_format] [u32 compat_len]
//   [compat bytes]
//   [u64 pos] [u64 layers] [u64 kv_heads] [u64 head_dim]
//   [u64 k_bytes] [k payload] [u64 v_bytes] [v payload]
//   [u64 gdn_state_elems] [f32*] [u64 gdn_conv_elems] [f32*]
//   [u64 lfm_conv_elems] [f32*] [u64 last_hidden_elems] [f32*]
//   [64B ASCII hex SHA-256 over all preceding bytes]

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/attention/blocked_kv_codec.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/crypto/sha256.hpp"

namespace mbufo::core::npu {

namespace bkv = mbufo::core::compute::blocked_kv;

enum class SnapshotKvFormat : std::uint8_t {
  kF32 = 0,
  kQ8Blocked = 1,
  kQ8RotBlocked = 2,
  kK8V4Blocked = 3,
  kK8V4RotBlocked = 4,
  kQ4Blocked = 5,
  kQ4RotBlocked = 6,
};

[[nodiscard]] inline const char* SnapshotKvFormatName(
    SnapshotKvFormat fmt) noexcept {
  switch (fmt) {
    case SnapshotKvFormat::kF32:
      return "f32";
    case SnapshotKvFormat::kQ8Blocked:
      return "q8_blocked";
    case SnapshotKvFormat::kQ8RotBlocked:
      return "q8_rot";
    case SnapshotKvFormat::kK8V4Blocked:
      return "k8v4";
    case SnapshotKvFormat::kK8V4RotBlocked:
      return "k8v4_rot";
    case SnapshotKvFormat::kQ4Blocked:
      return "q4_blocked";
    case SnapshotKvFormat::kQ4RotBlocked:
      return "q4_rot";
  }
  return "f32";
}

[[nodiscard]] inline bool SnapshotKvIsQ4K(SnapshotKvFormat fmt) noexcept {
  return fmt == SnapshotKvFormat::kQ4Blocked ||
         fmt == SnapshotKvFormat::kQ4RotBlocked;
}

[[nodiscard]] inline bool SnapshotKvIsQ4V(SnapshotKvFormat fmt) noexcept {
  return fmt == SnapshotKvFormat::kK8V4Blocked ||
         fmt == SnapshotKvFormat::kK8V4RotBlocked ||
         fmt == SnapshotKvFormat::kQ4Blocked ||
         fmt == SnapshotKvFormat::kQ4RotBlocked;
}

[[nodiscard]] inline int SnapshotKvRotMode(SnapshotKvFormat fmt) noexcept {
  if (fmt == SnapshotKvFormat::kQ8RotBlocked ||
      fmt == SnapshotKvFormat::kK8V4RotBlocked ||
      fmt == SnapshotKvFormat::kQ4RotBlocked) {
    return 2;  // adaptive peak/RMS > 3.5 (matches GPU blocked_kv.hip.cpp)
  }
  return 0;
}

[[nodiscard]] inline std::uint32_t SnapshotKvKBlockBytes(
    SnapshotKvFormat fmt) noexcept {
  return SnapshotKvIsQ4K(fmt) ? bkv::KvCodecQ4::kBlockBytes
                              : bkv::KvCodecQ8::kBlockBytes;
}

[[nodiscard]] inline std::uint32_t SnapshotKvVBlockBytes(
    SnapshotKvFormat fmt) noexcept {
  return SnapshotKvIsQ4V(fmt) ? bkv::KvCodecQ4::kBlockBytes
                              : bkv::KvCodecQ8::kBlockBytes;
}

/// Encodes one FP32 KV row [kv_dim] into canonical blocked-Q8 bytes
/// (34 B per 32-element block). When `rot_mode > 0`, applies canonical
/// Hadamard+sign rotation and negates the stored f16 scale as the flag.
inline void EncodeKvRowQ8(const float* src, std::size_t kv_dim,
                          std::uint8_t* dst, int rot_mode = 0) noexcept {
  constexpr std::size_t kBe = bkv::KvCodecQ8::kBlockElems;
  constexpr std::size_t kBb = bkv::KvCodecQ8::kBlockBytes;
  const std::size_t nblk = (kv_dim + kBe - 1u) / kBe;
  for (std::size_t b = 0; b < nblk; ++b) {
    const std::size_t off = b * kBe;
    const std::size_t n = std::min(kBe, kv_dim - off);
    float vals[kBe] = {};
    float amax = 0.0F;
    float sumsq = 0.0F;
    for (std::size_t i = 0; i < n; ++i) {
      const float v = src[off + i];
      vals[i] = v;
      const float a = std::fabs(v);
      if (a > amax) amax = a;
      sumsq += v * v;
    }
    const bool rotated = bkv::KvMaybeRotateBlock(
        vals, static_cast<std::uint32_t>(n), amax, sumsq, rot_mode);
    float sc_mx = amax;
    if (rotated) {
      sc_mx = 0.0F;
      for (std::size_t i = 0; i < kBe; ++i) {
        const float a = std::fabs(vals[i]);
        if (a > sc_mx) sc_mx = a;
      }
    }
    const float sc = bkv::ScaleFromAmax(sc_mx, bkv::KvCodecQ8::kRange);
    const float inv = sc > 0.0F ? (1.0F / sc) : 0.0F;
    std::uint8_t* blk = dst + b * kBb;
    for (std::size_t i = 0; i < n; ++i) {
      blk[i] = bkv::KvCodecQ8::Encode(vals[i] * inv);
    }
    for (std::size_t i = n; i < kBe; ++i) blk[i] = 0u;
    bkv::StoreScaleF16(blk + kBe, rotated ? -sc : sc);
  }
}

/// Decodes one canonical blocked-Q8 KV row (rotated or unrotated) to FP32.
inline void DecodeKvRowQ8(const std::uint8_t* src, std::size_t kv_dim,
                          float* dst) noexcept {
  constexpr std::size_t kBe = bkv::KvCodecQ8::kBlockElems;
  constexpr std::size_t kBb = bkv::KvCodecQ8::kBlockBytes;
  const std::size_t nblk = (kv_dim + kBe - 1u) / kBe;
  for (std::size_t b = 0; b < nblk; ++b) {
    const std::size_t off = b * kBe;
    const std::size_t n = std::min(kBe, kv_dim - off);
    const std::uint8_t* blk = src + b * kBb;
    const float raw_sc = bkv::LoadScaleF16(blk + kBe);
    const bool rotated = raw_sc < 0.0F;
    const float sc = rotated ? -raw_sc : raw_sc;
    if (!rotated) {
      for (std::size_t i = 0; i < n; ++i) {
        dst[off + i] = bkv::KvCodecQ8::Decode(blk[i]) * sc;
      }
    } else {
      float vals[kBe];
      for (std::size_t i = 0; i < kBe; ++i) {
        vals[i] = bkv::KvCodecQ8::Decode(blk[i]) * sc;
      }
      bkv::KvInverseRotate32(vals);
      for (std::size_t i = 0; i < n; ++i) dst[off + i] = vals[i];
    }
  }
}

/// Encodes one FP32 KV row [kv_dim] into canonical packed-nibble blocked-Q4
/// bytes (16B payload + 2B f16 scale = 18 B per 32-element block).
inline void EncodeKvRowQ4(const float* src, std::size_t kv_dim,
                          std::uint8_t* dst, int rot_mode = 0) noexcept {
  constexpr std::size_t kBe = bkv::KvCodecQ4::kBlockElems;
  constexpr std::size_t kBb = bkv::KvCodecQ4::kBlockBytes;
  const std::size_t nblk = (kv_dim + kBe - 1u) / kBe;
  for (std::size_t b = 0; b < nblk; ++b) {
    const std::size_t off = b * kBe;
    const std::size_t n = std::min(kBe, kv_dim - off);
    float vals[kBe] = {};
    float amax = 0.0F;
    float sumsq = 0.0F;
    for (std::size_t i = 0; i < n; ++i) {
      const float v = src[off + i];
      vals[i] = v;
      const float a = std::fabs(v);
      if (a > amax) amax = a;
      sumsq += v * v;
    }
    const bool rotated = bkv::KvMaybeRotateBlock(
        vals, static_cast<std::uint32_t>(n), amax, sumsq, rot_mode);
    float sc_mx = amax;
    if (rotated) {
      sc_mx = 0.0F;
      for (std::size_t i = 0; i < kBe; ++i) {
        const float a = std::fabs(vals[i]);
        if (a > sc_mx) sc_mx = a;
      }
    }
    const float sc = bkv::ScaleFromAmax(sc_mx, bkv::KvCodecQ4::kRange);
    const float inv = sc > 0.0F ? (1.0F / sc) : 0.0F;
    std::uint8_t* blk = dst + b * kBb;
    for (std::size_t e = 0; e < 16u; ++e) {
      const std::uint32_t lo =
          (e * 2u < n) ? bkv::KvCodecQ4::EncodeNibble(vals[e * 2u] * inv) : 0u;
      const std::uint32_t hi =
          (e * 2u + 1u < n)
              ? bkv::KvCodecQ4::EncodeNibble(vals[e * 2u + 1u] * inv)
              : 0u;
      blk[e] = static_cast<std::uint8_t>(lo | (hi << 4u));
    }
    bkv::StoreScaleF16(blk + 16u, rotated ? -sc : sc);
  }
}

/// Decodes one canonical packed-nibble blocked-Q4 KV row (rotated or
/// unrotated) back to FP32.
inline void DecodeKvRowQ4(const std::uint8_t* src, std::size_t kv_dim,
                          float* dst) noexcept {
  constexpr std::size_t kBe = bkv::KvCodecQ4::kBlockElems;
  constexpr std::size_t kBb = bkv::KvCodecQ4::kBlockBytes;
  const std::size_t nblk = (kv_dim + kBe - 1u) / kBe;
  for (std::size_t b = 0; b < nblk; ++b) {
    const std::size_t off = b * kBe;
    const std::size_t n = std::min(kBe, kv_dim - off);
    const std::uint8_t* blk = src + b * kBb;
    const float raw_sc = bkv::LoadScaleF16(blk + 16u);
    const bool rotated = raw_sc < 0.0F;
    const float sc = rotated ? -raw_sc : raw_sc;
    if (!rotated) {
      for (std::size_t e = 0; e < 16u; ++e) {
        const std::uint8_t byte = blk[e];
        const std::size_t i0 = e * 2u;
        const std::size_t i1 = i0 + 1u;
        if (i0 < n) {
          dst[off + i0] =
              static_cast<float>(bkv::KvCodecQ4::DecodeNibble(byte & 0xFu)) * sc;
        }
        if (i1 < n) {
          dst[off + i1] =
              static_cast<float>(bkv::KvCodecQ4::DecodeNibble(byte >> 4u)) * sc;
        }
      }
    } else {
      float vals[kBe];
      for (std::size_t e = 0; e < 16u; ++e) {
        const std::uint8_t byte = blk[e];
        vals[e * 2u] =
            static_cast<float>(bkv::KvCodecQ4::DecodeNibble(byte & 0xFu)) * sc;
        vals[e * 2u + 1u] =
            static_cast<float>(bkv::KvCodecQ4::DecodeNibble(byte >> 4u)) * sc;
      }
      bkv::KvInverseRotate32(vals);
      for (std::size_t i = 0; i < n; ++i) dst[off + i] = vals[i];
    }
  }
}

struct Qwen3NpuSnapshot {
  static constexpr std::array<char, 4> kMagic = {'M', 'N', 'P', 'S'};
  static constexpr std::uint32_t kVersion = 1u;

  std::string compat_id;  ///< Canonical compatibility digest / key
  std::size_t pos{0};
  std::size_t layers{0};
  std::size_t kv_heads{0};
  std::size_t head_dim{0};
  SnapshotKvFormat kv_format{SnapshotKvFormat::kF32};

  // Packed KV payload for rows [0, pos) across [layers].
  // Each side uses BlockedRowBytes(kv_dim, block_bytes) for blocked formats
  // (34 B/block Q8, 18 B/block Q4), or kv_dim * sizeof(float) for kF32.
  std::vector<std::uint8_t> kv_k;
  std::vector<std::uint8_t> kv_v;

  // Recurrent / short-conv states (kept exact FP32).
  std::vector<float> gdn_state;
  std::vector<float> gdn_conv;
  std::vector<float> lfm_conv_state;

  // Optional final-layer hidden row at boundary `pos - 1` so exact-repeat
  // hits can skip 100% of prefill.
  std::vector<float> last_hidden;

  [[nodiscard]] std::size_t kv_k_row_bytes() const noexcept {
    const std::size_t kv_dim = kv_heads * head_dim;
    if (kv_format == SnapshotKvFormat::kF32) return kv_dim * sizeof(float);
    return bkv::BlockedRowBytes(static_cast<std::uint32_t>(kv_dim),
                                SnapshotKvKBlockBytes(kv_format));
  }

  [[nodiscard]] std::size_t kv_v_row_bytes() const noexcept {
    const std::size_t kv_dim = kv_heads * head_dim;
    if (kv_format == SnapshotKvFormat::kF32) return kv_dim * sizeof(float);
    return bkv::BlockedRowBytes(static_cast<std::uint32_t>(kv_dim),
                                SnapshotKvVBlockBytes(kv_format));
  }

  [[nodiscard]] std::size_t kv_row_bytes() const noexcept {
    return kv_k_row_bytes();
  }

  [[nodiscard]] std::size_t bytes() const noexcept {
    return compat_id.size() + kv_k.size() + kv_v.size() +
           (gdn_state.size() + gdn_conv.size() + lfm_conv_state.size() +
            last_hidden.size()) *
               sizeof(float);
  }

  [[nodiscard]] std::size_t uncompressed_kv_bytes() const noexcept {
    return 2u * layers * pos * kv_heads * head_dim * sizeof(float);
  }

  [[nodiscard]] bool valid_layout() const noexcept {
    return kv_k.size() == layers * pos * kv_k_row_bytes() &&
           kv_v.size() == layers * pos * kv_v_row_bytes();
  }

  /// Packs one layer's [0, pos) FP32 K/V rows into this snapshot (parallelized
  /// via PoolFor when pos is large enough to amortize dispatch).
  void PackKvLayer(std::size_t layer, const float* k_src,
                   const float* v_src) noexcept {
    const std::size_t kv_dim = kv_heads * head_dim;
    const std::size_t rbk = kv_k_row_bytes();
    const std::size_t rbv = kv_v_row_bytes();
    std::uint8_t* kd = kv_k.data() + layer * pos * rbk;
    std::uint8_t* vd = kv_v.data() + layer * pos * rbv;
    if (kv_format == SnapshotKvFormat::kF32) {
      for (std::size_t t = 0; t < pos; ++t) {
        std::memcpy(kd + t * rbk, k_src + t * kv_dim, rbk);
        std::memcpy(vd + t * rbv, v_src + t * kv_dim, rbv);
      }
      return;
    }
    const int rot = SnapshotKvRotMode(kv_format);
    const bool k_q4 = SnapshotKvIsQ4K(kv_format);
    const bool v_q4 = SnapshotKvIsQ4V(kv_format);
    auto pack_rows = [&](std::size_t t0, std::size_t t1) {
      for (std::size_t t = t0; t < t1; ++t) {
        if (k_q4) {
          EncodeKvRowQ4(k_src + t * kv_dim, kv_dim, kd + t * rbk, rot);
        } else {
          EncodeKvRowQ8(k_src + t * kv_dim, kv_dim, kd + t * rbk, rot);
        }
        if (v_q4) {
          EncodeKvRowQ4(v_src + t * kv_dim, kv_dim, vd + t * rbv, rot);
        } else {
          EncodeKvRowQ8(v_src + t * kv_dim, kv_dim, vd + t * rbv, rot);
        }
      }
    };
    if (pos >= 64u) {
      PoolFor(pos, pack_rows, 32u);
    } else {
      pack_rows(0u, pos);
    }
  }

  /// Unpacks one layer's [0, pos) K/V rows back to FP32.
  void UnpackKvLayer(std::size_t layer, float* k_dst,
                     float* v_dst) const noexcept {
    const std::size_t kv_dim = kv_heads * head_dim;
    const std::size_t rbk = kv_k_row_bytes();
    const std::size_t rbv = kv_v_row_bytes();
    const std::uint8_t* ks = kv_k.data() + layer * pos * rbk;
    const std::uint8_t* vs = kv_v.data() + layer * pos * rbv;
    if (kv_format == SnapshotKvFormat::kF32) {
      for (std::size_t t = 0; t < pos; ++t) {
        std::memcpy(k_dst + t * kv_dim, ks + t * rbk, rbk);
        std::memcpy(v_dst + t * kv_dim, vs + t * rbv, rbv);
      }
      return;
    }
    const bool k_q4 = SnapshotKvIsQ4K(kv_format);
    const bool v_q4 = SnapshotKvIsQ4V(kv_format);
    auto unpack_rows = [&](std::size_t t0, std::size_t t1) {
      for (std::size_t t = t0; t < t1; ++t) {
        if (k_q4) {
          DecodeKvRowQ4(ks + t * rbk, kv_dim, k_dst + t * kv_dim);
        } else {
          DecodeKvRowQ8(ks + t * rbk, kv_dim, k_dst + t * kv_dim);
        }
        if (v_q4) {
          DecodeKvRowQ4(vs + t * rbv, kv_dim, v_dst + t * kv_dim);
        } else {
          DecodeKvRowQ8(vs + t * rbv, kv_dim, v_dst + t * kv_dim);
        }
      }
    };
    if (pos >= 64u) {
      PoolFor(pos, unpack_rows, 32u);
    } else {
      unpack_rows(0u, pos);
    }
  }

  [[nodiscard]] std::vector<std::uint8_t> Serialize() const {
    std::vector<std::uint8_t> buf;
    auto push_bytes = [&](const void* p, std::size_t n) {
      const auto* b = static_cast<const std::uint8_t*>(p);
      buf.insert(buf.end(), b, b + n);
    };
    auto push_u32 = [&](std::uint32_t v) { push_bytes(&v, sizeof(v)); };
    auto push_u64 = [&](std::uint64_t v) { push_bytes(&v, sizeof(v)); };
    auto push_fvec = [&](const std::vector<float>& fv) {
      push_u64(static_cast<std::uint64_t>(fv.size()));
      if (!fv.empty()) push_bytes(fv.data(), fv.size() * sizeof(float));
    };

    const std::size_t est = 128u + bytes();
    buf.reserve(est);
    push_bytes(kMagic.data(), kMagic.size());
    push_u32(kVersion);
    push_u32(static_cast<std::uint32_t>(kv_format));
    push_u32(static_cast<std::uint32_t>(compat_id.size()));
    if (!compat_id.empty()) push_bytes(compat_id.data(), compat_id.size());
    push_u64(static_cast<std::uint64_t>(pos));
    push_u64(static_cast<std::uint64_t>(layers));
    push_u64(static_cast<std::uint64_t>(kv_heads));
    push_u64(static_cast<std::uint64_t>(head_dim));
    push_u64(static_cast<std::uint64_t>(kv_k.size()));
    if (!kv_k.empty()) push_bytes(kv_k.data(), kv_k.size());
    push_u64(static_cast<std::uint64_t>(kv_v.size()));
    if (!kv_v.empty()) push_bytes(kv_v.data(), kv_v.size());
    push_fvec(gdn_state);
    push_fvec(gdn_conv);
    push_fvec(lfm_conv_state);
    push_fvec(last_hidden);

    const std::string hex =
        mbufo::crypto::Sha256Hex(std::span<const std::uint8_t>(buf));
    buf.insert(buf.end(), hex.begin(), hex.end());  // 64 ASCII hex bytes
    return buf;
  }

  [[nodiscard]] static bool Deserialize(std::span<const std::uint8_t> raw,
                                        const std::string& expected_compat,
                                        Qwen3NpuSnapshot* out,
                                        std::string* error) {
    if (out == nullptr) return false;
    constexpr std::size_t kDigestBytes = 64u;
    if (raw.size() < 4u + 12u + kDigestBytes) {
      if (error != nullptr) *error = "snapshot truncated";
      return false;
    }
    const auto payload = raw.subspan(0, raw.size() - kDigestBytes);
    const auto digest = raw.subspan(raw.size() - kDigestBytes, kDigestBytes);
    const std::string computed = mbufo::crypto::Sha256Hex(payload);
    if (computed.size() != kDigestBytes ||
        std::memcmp(computed.data(), digest.data(), kDigestBytes) != 0) {
      if (error != nullptr) *error = "snapshot checksum mismatch";
      return false;
    }

    std::size_t cur = 0;
    auto take = [&](void* dst, std::size_t n) -> bool {
      if (cur + n > payload.size()) return false;
      if (n > 0) std::memcpy(dst, payload.data() + cur, n);
      cur += n;
      return true;
    };
    auto take_u32 = [&](std::uint32_t* v) { return take(v, sizeof(*v)); };
    auto take_u64 = [&](std::uint64_t* v) { return take(v, sizeof(*v)); };
    auto take_fvec = [&](std::vector<float>* fv) -> bool {
      std::uint64_t n = 0;
      if (!take_u64(&n)) return false;
      if (n > (payload.size() - cur) / sizeof(float)) return false;
      fv->resize(static_cast<std::size_t>(n));
      return take(fv->data(), static_cast<std::size_t>(n) * sizeof(float));
    };

    std::array<char, 4> magic{};
    std::uint32_t ver = 0, fmt = 0, cid_len = 0;
    if (!take(magic.data(), magic.size()) || magic != kMagic) {
      if (error != nullptr) *error = "snapshot bad magic";
      return false;
    }
    if (!take_u32(&ver) || ver != kVersion) {
      if (error != nullptr) *error = "snapshot unsupported version";
      return false;
    }
    if (!take_u32(&fmt) || fmt > static_cast<std::uint32_t>(
                                       SnapshotKvFormat::kQ4RotBlocked)) {
      if (error != nullptr) *error = "snapshot invalid kv_format";
      return false;
    }
    if (!take_u32(&cid_len) || cur + cid_len > payload.size()) {
      if (error != nullptr) *error = "snapshot bad compat length";
      return false;
    }

    Qwen3NpuSnapshot snap;
    snap.kv_format = static_cast<SnapshotKvFormat>(fmt);
    snap.compat_id.resize(cid_len);
    if (!take(snap.compat_id.data(), cid_len)) return false;
    if (!expected_compat.empty() && snap.compat_id != expected_compat) {
      if (error != nullptr) *error = "snapshot compatibility mismatch";
      return false;
    }

    std::uint64_t pos = 0, layers = 0, kvh = 0, hd = 0, kb = 0, vb = 0;
    if (!take_u64(&pos) || !take_u64(&layers) || !take_u64(&kvh) ||
        !take_u64(&hd)) {
      if (error != nullptr) *error = "snapshot truncated header";
      return false;
    }
    snap.pos = static_cast<std::size_t>(pos);
    snap.layers = static_cast<std::size_t>(layers);
    snap.kv_heads = static_cast<std::size_t>(kvh);
    snap.head_dim = static_cast<std::size_t>(hd);

    if (!take_u64(&kb) || kb > payload.size() - cur) {
      if (error != nullptr) *error = "snapshot truncated K payload";
      return false;
    }
    snap.kv_k.resize(static_cast<std::size_t>(kb));
    if (!take(snap.kv_k.data(), snap.kv_k.size())) return false;

    if (!take_u64(&vb) || vb > payload.size() - cur) {
      if (error != nullptr) *error = "snapshot truncated V payload";
      return false;
    }
    snap.kv_v.resize(static_cast<std::size_t>(vb));
    if (!take(snap.kv_v.data(), snap.kv_v.size())) return false;

    if (!snap.valid_layout()) {
      if (error != nullptr) *error = "snapshot KV layout mismatch";
      return false;
    }
    if (!take_fvec(&snap.gdn_state) || !take_fvec(&snap.gdn_conv) ||
        !take_fvec(&snap.lfm_conv_state) || !take_fvec(&snap.last_hidden)) {
      if (error != nullptr) *error = "snapshot truncated state";
      return false;
    }
    if (cur != payload.size()) {
      if (error != nullptr) *error = "snapshot trailing bytes";
      return false;
    }
    *out = std::move(snap);
    return true;
  }
};

}  // namespace mbufo::core::npu
