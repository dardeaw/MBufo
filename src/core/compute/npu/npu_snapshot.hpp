#pragma once
// Compact, HIP-free snapshot for NPU decoder state (KV cache + GDN recurrent
// state + LFM3 short-conv state + boundary last_hidden).
//
// KV compression reuses the repository's single blocked-KV codec definition
// (`src/core/compute/attention/blocked_kv_codec.hpp`: KvCodecQ8,
// ScaleFromAmax, StoreScaleF16, LoadScaleF16, BlockedRowBytes,
// MakeBlockedKvView). Recurrent and short-conv states stay FP32 because they
// are tiny relative to KV and sensitive to quantization drift.
//
// Serialization layout ("MNPS" v1):
//   [4B magic "MNPS"] [u32 version=1] [u32 kv_format] [u32 compat_len]
//   [compat bytes]
//   [u64 pos] [u64 layers] [u64 kv_heads] [u64 head_dim]
//   [u64 k_bytes] [k payload] [u64 v_bytes] [v payload]
//   [u64 gdn_state_elems] [f32*] [u64 gdn_conv_elems] [f32*]
//   [u64 lfm_conv_elems] [f32*] [u64 last_hidden_elems] [f32*]
//   [32B raw SHA-256 over all preceding bytes]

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
#include "src/core/crypto/sha256.hpp"

namespace mbufo::core::npu {

namespace bkv = mbufo::core::compute::blocked_kv;

enum class SnapshotKvFormat : std::uint8_t {
  kF32 = 0,
  kQ8Blocked = 1,
};

[[nodiscard]] inline const char* SnapshotKvFormatName(
    SnapshotKvFormat fmt) noexcept {
  return fmt == SnapshotKvFormat::kQ8Blocked ? "q8_blocked" : "f32";
}

/// Encodes one FP32 KV row [kv_dim] into canonical blocked-Q8 bytes
/// (BlockedRowBytes(kv_dim, KvCodecQ8::kBlockBytes)).
inline void EncodeKvRowQ8(const float* src, std::size_t kv_dim,
                          std::uint8_t* dst) noexcept {
  constexpr std::size_t kBe = bkv::KvCodecQ8::kBlockElems;
  constexpr std::size_t kBb = bkv::KvCodecQ8::kBlockBytes;
  const std::size_t nblk = (kv_dim + kBe - 1u) / kBe;
  for (std::size_t b = 0; b < nblk; ++b) {
    const std::size_t off = b * kBe;
    const std::size_t n = std::min(kBe, kv_dim - off);
    float amax = 0.0F;
    for (std::size_t i = 0; i < n; ++i) {
      const float a = std::fabs(src[off + i]);
      if (a > amax) amax = a;
    }
    const float sc = bkv::ScaleFromAmax(amax, bkv::KvCodecQ8::kRange);
    const float inv = sc > 0.0F ? (1.0F / sc) : 0.0F;
    std::uint8_t* blk = dst + b * kBb;
    for (std::size_t i = 0; i < n; ++i) {
      blk[i] = bkv::KvCodecQ8::Encode(src[off + i] * inv);
    }
    for (std::size_t i = n; i < kBe; ++i) blk[i] = 0u;
    bkv::StoreScaleF16(blk + kBe, sc);
  }
}

/// Decodes one canonical blocked-Q8 KV row back to FP32 [kv_dim].
inline void DecodeKvRowQ8(const std::uint8_t* src, std::size_t kv_dim,
                          float* dst) noexcept {
  constexpr std::size_t kBe = bkv::KvCodecQ8::kBlockElems;
  constexpr std::size_t kBb = bkv::KvCodecQ8::kBlockBytes;
  const std::size_t nblk = (kv_dim + kBe - 1u) / kBe;
  for (std::size_t b = 0; b < nblk; ++b) {
    const std::size_t off = b * kBe;
    const std::size_t n = std::min(kBe, kv_dim - off);
    const std::uint8_t* blk = src + b * kBb;
    const float sc = bkv::LoadScaleF16(blk + kBe);
    for (std::size_t i = 0; i < n; ++i) {
      dst[off + i] = bkv::KvCodecQ8::Decode(blk[i]) * sc;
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
  SnapshotKvFormat kv_format{SnapshotKvFormat::kQ8Blocked};

  // Packed KV payload for rows [0, pos) across [layers].
  // When kQ8Blocked, each row uses BlockedRowBytes(kv_dim, KvCodecQ8::kBlockBytes).
  // When kF32, each row uses kv_dim * sizeof(float).
  std::vector<std::uint8_t> kv_k;
  std::vector<std::uint8_t> kv_v;

  // Recurrent / short-conv states (kept exact FP32).
  std::vector<float> gdn_state;
  std::vector<float> gdn_conv;
  std::vector<float> lfm_conv_state;

  // Optional final-layer hidden row at boundary `pos - 1` so exact-repeat
  // hits can skip 100% of prefill.
  std::vector<float> last_hidden;

  [[nodiscard]] std::size_t kv_row_bytes() const noexcept {
    const std::size_t kv_dim = kv_heads * head_dim;
    if (kv_format == SnapshotKvFormat::kQ8Blocked) {
      return bkv::BlockedRowBytes(static_cast<std::uint32_t>(kv_dim),
                                  bkv::KvCodecQ8::kBlockBytes);
    }
    return kv_dim * sizeof(float);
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
    const std::size_t expected = layers * pos * kv_row_bytes();
    return kv_k.size() == expected && kv_v.size() == expected;
  }

  /// Packs one layer's [0, pos) FP32 K/V rows into this snapshot.
  void PackKvLayer(std::size_t layer, const float* k_src,
                   const float* v_src) noexcept {
    const std::size_t kv_dim = kv_heads * head_dim;
    const std::size_t rb = kv_row_bytes();
    std::uint8_t* kd = kv_k.data() + layer * pos * rb;
    std::uint8_t* vd = kv_v.data() + layer * pos * rb;
    if (kv_format == SnapshotKvFormat::kQ8Blocked) {
      auto kv_view = bkv::MakeBlockedKvView<bkv::KvCodecQ8>(
          kd, static_cast<std::uint32_t>(kv_dim),
          static_cast<std::uint32_t>(head_dim));
      auto vv_view = bkv::MakeBlockedKvView<bkv::KvCodecQ8>(
          vd, static_cast<std::uint32_t>(kv_dim),
          static_cast<std::uint32_t>(head_dim));
      bkv::RequireKvView(kv_view);
      bkv::RequireKvView(vv_view);
      for (std::size_t t = 0; t < pos; ++t) {
        EncodeKvRowQ8(k_src + t * kv_dim, kv_dim,
                      kv_view.data + t * kv_view.row_stride);
        EncodeKvRowQ8(v_src + t * kv_dim, kv_dim,
                      vv_view.data + t * vv_view.row_stride);
      }
    } else {
      for (std::size_t t = 0; t < pos; ++t) {
        std::memcpy(kd + t * rb, k_src + t * kv_dim, rb);
        std::memcpy(vd + t * rb, v_src + t * kv_dim, rb);
      }
    }
  }

  /// Unpacks one layer's [0, pos) K/V rows back to FP32.
  void UnpackKvLayer(std::size_t layer, float* k_dst,
                     float* v_dst) const noexcept {
    const std::size_t kv_dim = kv_heads * head_dim;
    const std::size_t rb = kv_row_bytes();
    const std::uint8_t* ks = kv_k.data() + layer * pos * rb;
    const std::uint8_t* vs = kv_v.data() + layer * pos * rb;
    if (kv_format == SnapshotKvFormat::kQ8Blocked) {
      auto kv_view = bkv::MakeBlockedKvView<bkv::KvCodecQ8>(
          const_cast<std::uint8_t*>(ks), static_cast<std::uint32_t>(kv_dim),
          static_cast<std::uint32_t>(head_dim));
      auto vv_view = bkv::MakeBlockedKvView<bkv::KvCodecQ8>(
          const_cast<std::uint8_t*>(vs), static_cast<std::uint32_t>(kv_dim),
          static_cast<std::uint32_t>(head_dim));
      bkv::RequireKvView(kv_view);
      bkv::RequireKvView(vv_view);
      for (std::size_t t = 0; t < pos; ++t) {
        DecodeKvRowQ8(kv_view.data + t * kv_view.row_stride, kv_dim,
                      k_dst + t * kv_dim);
        DecodeKvRowQ8(vv_view.data + t * vv_view.row_stride, kv_dim,
                      v_dst + t * kv_dim);
      }
    } else {
      for (std::size_t t = 0; t < pos; ++t) {
        std::memcpy(k_dst + t * kv_dim, ks + t * rb, rb);
        std::memcpy(v_dst + t * kv_dim, vs + t * rb, rb);
      }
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
    if (!take_u32(&fmt) || (fmt != 0u && fmt != 1u)) {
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
