#include "src/core/quant/ggml_dequant.hpp"

#include <array>
#include <cmath>
#include <cstring>
#include <limits>

namespace mbufo::quant {

// Standard half-precision float to single-precision float conversion
float Fp16ToFloat(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000) << 16;
  const std::uint32_t exp = (h >> 10) & 0x1F;
  const std::uint32_t mant = h & 0x3FF;

  if (exp == 0) {
    if (mant == 0) {
      float zero = 0.0f;
      std::memcpy(&zero, &sign, sizeof(float));
      return zero;
    }
    const float f =
        (static_cast<float>(mant) / 1024.0f) * std::ldexp(1.0f, -14);
    return (h & 0x8000) ? -f : f;
  }
  if (exp == 31) {
    const std::uint32_t val = sign | 0x7F800000U | (mant << 13);
    float f = 0.0f;
    std::memcpy(&f, &val, sizeof(float));
    return f;
  }

  const std::uint32_t val = sign | ((exp + 112) << 23) | (mant << 13);
  float f = 0.0f;
  std::memcpy(&f, &val, sizeof(float));
  return f;
}

// Block layouts (block_q4_K, block_q5_K, block_q6_K, block_q3_K,
// block_q8_K, block_q8_0) now live in the header; they are the canonical
// layout source. Definitions removed here to avoid ODR redefinition.

namespace {

void GetQ4ScaleMin(std::size_t index, const std::uint8_t* packed,
                   std::uint8_t& scale, std::uint8_t& minimum) noexcept {
  if (index < 4) {
    scale = packed[index] & 0x3FU;
    minimum = packed[index + 4] & 0x3FU;
    return;
  }
  scale = static_cast<std::uint8_t>((packed[index + 4] & 0x0FU) |
                                    ((packed[index - 4] >> 6U) << 4U));
  minimum = static_cast<std::uint8_t>((packed[index + 4] >> 4U) |
                                      ((packed[index] >> 6U) << 4U));
}

std::array<std::int8_t, 16> UnpackQ3Scales(
    const std::uint8_t* packed) noexcept {
  std::array<std::int8_t, 16> scales{};
  for (std::size_t index = 0; index < scales.size(); ++index) {
    const auto low =
        index < 8 ? packed[index] & 0x0FU : (packed[index - 8] >> 4U) & 0x0FU;
    const auto high = (packed[8 + (index % 4)] >> (2U * (index / 4))) & 0x03U;
    scales[index] =
        static_cast<std::int8_t>(static_cast<int>(low | (high << 4U)) - 32);
  }
  return scales;
}

float Q4Value(const block_q4_K& block, std::size_t index) noexcept {
  const std::size_t group = index / 32;
  const std::size_t pair = group / 2;
  const bool high_nibble = (group & 1U) != 0;
  const std::size_t lane = index % 32;
  const std::uint8_t packed = block.qs[(pair * 32) + lane];
  const std::uint8_t quant = high_nibble ? packed >> 4U : packed & 0x0FU;
  std::uint8_t scale = 0;
  std::uint8_t minimum = 0;
  GetQ4ScaleMin(group, block.scales, scale, minimum);
  return Fp16ToFloat(block.d) * static_cast<float>(scale) *
             static_cast<float>(quant) -
         Fp16ToFloat(block.dmin) * static_cast<float>(minimum);
}

float Q5Value(const block_q5_K& block, std::size_t index) noexcept {
  const std::size_t gg = index / 64;  // 0..3
  const std::size_t wv = index % 64;  // 0..63
  const std::size_t lane = wv % 32;   // 0..31
  const bool lohalf = (wv < 32);
  const std::uint8_t qb = block.qs[(gg * 32) + lane];
  const std::uint8_t quant4 = lohalf ? (qb & 0x0FU) : (qb >> 4U);
  const std::uint8_t qhb = block.qh[lane];
  const int bit = static_cast<int>(2 * gg) + (lohalf ? 0 : 1);  // 0..7
  const std::uint8_t quant = static_cast<std::uint8_t>(
      quant4 + (((qhb >> bit) & 1U) ? 16U : 0U));       // 0..31
  const std::size_t sis = (2 * gg) + (lohalf ? 0 : 1);  // 0..7
  std::uint8_t sc = 0;
  std::uint8_t m = 0;
  GetQ4ScaleMin(sis, block.scales, sc, m);
  return Fp16ToFloat(block.d) * static_cast<float>(sc) *
             static_cast<float>(quant) -
         Fp16ToFloat(block.dmin) * static_cast<float>(m);
}

float Q6Value(const block_q6_K& block, std::size_t index) noexcept {
  const std::size_t half = index / 128;
  const std::size_t within_half = index % 128;
  const std::size_t segment = within_half / 32;
  const std::size_t lane = within_half % 32;
  const std::size_t ql_base = half * 64;
  const std::uint8_t qh = block.qh[(half * 32) + lane];

  std::uint8_t low = 0;
  std::uint8_t high = 0;
  switch (segment) {
    case 0:
      low = block.ql[ql_base + lane] & 0x0FU;
      high = qh & 0x03U;
      break;
    case 1:
      low = block.ql[ql_base + 32 + lane] & 0x0FU;
      high = (qh >> 2U) & 0x03U;
      break;
    case 2:
      low = block.ql[ql_base + lane] >> 4U;
      high = (qh >> 4U) & 0x03U;
      break;
    default:
      low = block.ql[ql_base + 32 + lane] >> 4U;
      high = (qh >> 6U) & 0x03U;
      break;
  }

  const std::size_t scale_index = (half * 8) + (lane / 16) + (segment * 2);
  const auto quant =
      static_cast<std::int8_t>(static_cast<int>((high << 4U) | low) - 32);
  return Fp16ToFloat(block.d) * static_cast<float>(block.scales[scale_index]) *
         static_cast<float>(quant);
}

float Q3Value(const block_q3_K& block,
              const std::array<std::int8_t, 16>& scales,
              std::size_t index) noexcept {
  const std::size_t half = index / 128;
  const std::size_t within_half = index % 128;
  const std::size_t scale_pair = within_half / 32;
  const std::size_t lane = within_half % 32;
  const std::size_t quant_index = (half * 32) + lane;
  const std::uint8_t shift = static_cast<std::uint8_t>(2U * scale_pair);
  const std::uint8_t high_mask =
      static_cast<std::uint8_t>(1U << ((half * 4) + scale_pair));
  const auto low =
      static_cast<std::int8_t>((block.qs[quant_index] >> shift) & 0x03U);
  const auto quant = static_cast<std::int8_t>(
      static_cast<int>(low) - ((block.hmask[lane] & high_mask) != 0 ? 0 : 4));
  const std::size_t scale_index = (half * 8) + (scale_pair * 2) + (lane / 16);
  return Fp16ToFloat(block.d) * static_cast<float>(scales[scale_index]) *
         static_cast<float>(quant);
}

}  // namespace

std::size_t QuantizedRowBytes(core::GgmlType type,
                              std::size_t elements) noexcept {
  const std::size_t block_qk = QuantizedBlockElements(type);
  std::size_t block_bytes = 0;
  switch (type) {
    // GGML storage layouts also used by the DeepSeek runtime. Storage support
    // here does not imply that every model has a compute kernel for the type.
    case core::GgmlType::kQ4_0:
      block_bytes = 18;
      break;
    case core::GgmlType::kQ4_1:
      block_bytes = 20;
      break;
    case core::GgmlType::kQ5_0:
      block_bytes = 22;
      break;
    case core::GgmlType::kQ5_1:
      block_bytes = 24;
      break;
    case core::GgmlType::kQ8_1:
      block_bytes = 36;
      break;
    case core::GgmlType::kQ2_K:
      block_bytes = 84;
      break;
    case core::GgmlType::kIQ2_XXS:
      block_bytes = 66;
      break;
    case core::GgmlType::kIQ2_XS:
      block_bytes = 74;
      break;
    case core::GgmlType::kIQ3_XXS:
      block_bytes = 98;
      break;
    case core::GgmlType::kIQ1_S:
      block_bytes = 50;
      break;
    case core::GgmlType::kIQ2_S:
      block_bytes = 82;
      break;
    case core::GgmlType::kIQ1_M:
      block_bytes = 56;
      break;
    case core::GgmlType::kQ3_K:
      block_bytes = sizeof(block_q3_K);
      break;
    case core::GgmlType::kQ4_K:
      block_bytes = sizeof(block_q4_K);
      break;
    case core::GgmlType::kQ5_K:
      block_bytes = sizeof(block_q5_K);
      break;
    case core::GgmlType::kQ6_K:
      block_bytes = sizeof(block_q6_K);
      break;
    case core::GgmlType::kQ8_K:
      block_bytes = sizeof(block_q8_K);
      break;
    case core::GgmlType::kQ8_0:
      block_bytes = sizeof(block_q8_0);
      break;
    case core::GgmlType::kIQ4_NL:
      block_bytes = sizeof(block_iq4_nl);
      break;
    case core::GgmlType::kIQ4_XS:
      block_bytes = sizeof(block_iq4_xs);
      break;
    case core::GgmlType::kIQ3_S:
      block_bytes = sizeof(block_iq3_s);
      break;
    case core::GgmlType::kQ4_0_ROCMFP4:
      block_bytes = sizeof(block_q4_0_rocmfp4);
      break;
    case core::GgmlType::kQ4_0_ROCMFP4_FAST:
      block_bytes = sizeof(block_q4_0_rocmfp4_fast);
      break;
    case core::GgmlType::kQ3_0_ROCMFPX:
      block_bytes = sizeof(block_q3_0_rocmfpx);
      break;
    case core::GgmlType::kMXFP4:
      block_bytes = sizeof(block_mxfp4);
      break;
    case core::GgmlType::kNVFP4:
      // 4 UE4M3 scales + 32 packed E2M1 nibbles per 64-element block.
      block_bytes = 36;
      break;
    default:
      return 0;
  }
  if ((elements % block_qk) != 0) {
    return 0;
  }
  const std::size_t blocks = elements / block_qk;
  if (blocks > std::numeric_limits<std::size_t>::max() / block_bytes) {
    return 0;
  }
  return blocks * block_bytes;
}

std::size_t EncodedSizeBytes(core::GgmlType type,
                             std::size_t elements) noexcept {
  switch (type) {
    case core::GgmlType::kI32:
      if (elements >
          std::numeric_limits<std::size_t>::max() / sizeof(std::int32_t)) {
        return 0;
      }
      return elements * sizeof(std::int32_t);
    case core::GgmlType::kF32:
      if (elements > std::numeric_limits<std::size_t>::max() / sizeof(float)) {
        return 0;
      }
      return elements * sizeof(float);
    case core::GgmlType::kI8:
      return elements;
    case core::GgmlType::kI16:
      if (elements >
          std::numeric_limits<std::size_t>::max() / sizeof(std::int16_t)) {
        return 0;
      }
      return elements * sizeof(std::int16_t);
    case core::GgmlType::kI64:
    case core::GgmlType::kF64:
      if (elements >
          std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t)) {
        return 0;
      }
      return elements * sizeof(std::int64_t);
    case core::GgmlType::kF16:
    case core::GgmlType::kBF16:
      if (elements >
          std::numeric_limits<std::size_t>::max() / sizeof(std::uint16_t)) {
        return 0;
      }
      return elements * sizeof(std::uint16_t);
    default:
      return QuantizedRowBytes(type, elements);
  }
}

void DequantizeQ4_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q4_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q4Value(blocks[b], i);
    }
  }
}

void DequantizeQ5_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q5_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q5Value(blocks[b], i);
    }
  }
}

void DequantizeQ6_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q6_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q6Value(blocks[b], i);
    }
  }
}

void DequantizeQ3_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q3_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    const auto scales = UnpackQ3Scales(blocks[b].scales);
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Q3Value(blocks[b], scales, i);
    }
  }
}

void DequantizeQ8_K(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q8_K*>(src);
  const std::size_t nb = k / 256;

  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = blocks[b].d * static_cast<float>(blocks[b].qs[i]);
    }
  }
}

float DotProductQ4_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q4_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q4Value(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductQ5_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q5_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q5Value(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductQ6_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q6_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q6Value(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductQ3_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q3_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const auto scales = UnpackQ3Scales(blocks[b].scales);
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += Q3Value(blocks[b], scales, i) * v[i];
    }
  }
  return sum;
}

float DotProductQ8_K(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q8_K*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + b * 256;

    for (std::size_t i = 0; i < 256; ++i) {
      sum += blocks[b].d * static_cast<float>(blocks[b].qs[i]) * v[i];
    }
  }
  return sum;
}

void DequantizeQ8_0(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q8_0*>(src);
  const std::size_t nb = k / 32;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    for (std::size_t i = 0; i < 32; ++i) {
      dst[(b * 32) + i] = d * static_cast<float>(blocks[b].qs[i]);
    }
  }
}

namespace {
// Round-to-nearest-even float -> f16 bits (normals, subnormals, Inf clamp).
std::uint16_t FloatToFp16Bits(float v) noexcept {
  std::uint32_t b = 0;
  std::memcpy(&b, &v, sizeof(b));
  const std::uint32_t sign = (b >> 16) & 0x8000U;
  const std::int32_t exp =
      static_cast<std::int32_t>((b >> 23) & 0xFFU) - 112;
  const std::uint32_t mant = b & 0x7FFFFFU;
  if (exp >= 31) {
    return static_cast<std::uint16_t>(sign | 0x7BFFU);
  }
  if (exp <= 0) {
    // Subnormal f16: total right shift is 13 (f32->f16 mantissa) plus the
    // extra (1 - exp) for the missing exponent range. Round to nearest even.
    if (exp < -10) {
      return static_cast<std::uint16_t>(sign);
    }
    const int shift = 14 - exp;  // 15..24
    const std::uint32_t full = mant | 0x800000U;
    std::uint32_t r = full >> shift;
    const std::uint32_t mask =
        shift >= 32 ? 0xFFFFFFFFU : ((1U << shift) - 1U);
    const std::uint32_t rem = full & mask;
    const std::uint32_t half = 1U << (shift - 1);
    if (rem > half || (rem == half && (r & 1U) != 0)) {
      r += 1;
    }
    // Rounding can carry past the 10-bit subnormal mantissa: that is the
    // smallest normal (0x0400), not zero.
    if (r > 0x3FFU) {
      return static_cast<std::uint16_t>(sign | 0x0400U);
    }
    return static_cast<std::uint16_t>(sign | r);
  }
  std::uint32_t h = sign | (static_cast<std::uint32_t>(exp) << 10) |
                    (mant >> 13);
  // Round to nearest even.
  const std::uint32_t rest = mant & 0x1FFFU;
  if (rest > 0x1000U || (rest == 0x1000U && (h & 1U) != 0)) {
    h += 1;
  }
  return static_cast<std::uint16_t>(h);
}
}  // namespace

void QuantizeQ8_0(const float* src, void* dst, std::size_t k) {
  auto* blocks = static_cast<block_q8_0*>(dst);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    float amax = 0.0F;
    for (std::size_t i = 0; i < 32; ++i) {
      const float v = std::fabs(src[b * 32 + i]);
      if (v > amax) {
        amax = v;
      }
    }
    if (!(amax > 0.0F)) {
      blocks[b].d = 0;
      std::memset(blocks[b].qs, 0, sizeof(blocks[b].qs));
      continue;
    }
    const float d = amax / 127.0F;
    const float id = 1.0F / d;
    blocks[b].d = FloatToFp16Bits(d);
    for (std::size_t i = 0; i < 32; ++i) {
      int q = static_cast<int>(std::lround(src[b * 32 + i] * id));
      if (q > 127) q = 127;
      if (q < -127) q = -127;
      blocks[b].qs[i] = static_cast<std::int8_t>(q);
    }
  }
}

void DequantizeMxfp4(const void* src, float* dst, std::size_t k) {
  // OCP E2M1: {0, .5, 1, 1.5, 2, 3, 4, 6} with the top bit as sign.
  // Index 8 (-0) decodes to +0 to match the device Q8_0 presentation.
  static constexpr float kCodebook[16] = {
      0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F,
      0.0F, -0.5F, -1.0F, -1.5F, -2.0F, -3.0F, -4.0F, -6.0F};
  const auto* blocks = static_cast<const block_mxfp4*>(src);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float d = std::exp2(static_cast<int>(blocks[b].e) - 127);
    for (std::size_t i = 0; i < 16; ++i) {
      dst[b * 32 + i] = kCodebook[blocks[b].qs[i] & 0xF] * d;
      dst[b * 32 + 16 + i] = kCodebook[blocks[b].qs[i] >> 4] * d;
    }
  }
}


float DotProductQ8_0(const void* row_data, std::span<const float> vec,
                     std::size_t k) {
  const auto* blocks = static_cast<const block_q8_0*>(row_data);
  const std::size_t nb = k / 32;
  float sum = 0.0F;

  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Fp16ToFloat(blocks[b].d);
    const float* v = vec.data() + b * 32;

    for (std::size_t i = 0; i < 32; ++i) {
      sum += d * static_cast<float>(blocks[b].qs[i]) * v[i];
    }
  }
  return sum;
}

// ---------------------------------------------------------------------------
// IQ4_NL / IQ4_XS / IQ3_S (opt-q4kxl): the Unsloth UD-Q4_K_XL Qwen3.8-27B shard
// mixes these three with Q3_K/Q4_K/Q5_K/Q6_K/Q8_0, so every one of them needs a
// CPU oracle here before the HIP path can be validated against it. All three
// mirror ggml-quants.c (dequantize_row_iq4_nl / _iq4_xs / _iq3_s) element for
// element.
// ---------------------------------------------------------------------------

namespace {

// 512-entry IQ3_S grid, verbatim from ggml-common.h. Each entry packs four
// uint8 magnitudes for one group of four elements.
constexpr std::uint32_t kIq3sGrid[512] = {
    0x01010101U, 0x01010103U, 0x01010105U, 0x0101010bU, 0x0101010fU,
    0x01010301U, 0x01010303U, 0x01010305U, 0x01010309U, 0x0101030dU,
    0x01010501U, 0x01010503U, 0x0101050bU, 0x01010707U, 0x01010901U,
    0x01010905U, 0x0101090bU, 0x0101090fU, 0x01010b03U, 0x01010b07U,
    0x01010d01U, 0x01010d05U, 0x01010f03U, 0x01010f09U, 0x01010f0fU,
    0x01030101U, 0x01030103U, 0x01030105U, 0x01030109U, 0x01030301U,
    0x01030303U, 0x0103030bU, 0x01030501U, 0x01030507U, 0x0103050fU,
    0x01030703U, 0x0103070bU, 0x01030909U, 0x01030d03U, 0x01030d0bU,
    0x01030f05U, 0x01050101U, 0x01050103U, 0x0105010bU, 0x0105010fU,
    0x01050301U, 0x01050307U, 0x0105030dU, 0x01050503U, 0x0105050bU,
    0x01050701U, 0x01050709U, 0x01050905U, 0x0105090bU, 0x0105090fU,
    0x01050b03U, 0x01050b07U, 0x01050f01U, 0x01050f07U, 0x01070107U,
    0x01070303U, 0x0107030bU, 0x01070501U, 0x01070505U, 0x01070703U,
    0x01070707U, 0x0107070dU, 0x01070909U, 0x01070b01U, 0x01070b05U,
    0x01070d0fU, 0x01070f03U, 0x01070f0bU, 0x01090101U, 0x01090307U,
    0x0109030fU, 0x01090503U, 0x01090509U, 0x01090705U, 0x01090901U,
    0x01090907U, 0x01090b03U, 0x01090f01U, 0x010b0105U, 0x010b0109U,
    0x010b0501U, 0x010b0505U, 0x010b050dU, 0x010b0707U, 0x010b0903U,
    0x010b090bU, 0x010b090fU, 0x010b0d0dU, 0x010b0f07U, 0x010d010dU,
    0x010d0303U, 0x010d0307U, 0x010d0703U, 0x010d0b05U, 0x010d0f03U,
    0x010f0101U, 0x010f0105U, 0x010f0109U, 0x010f0501U, 0x010f0505U,
    0x010f050dU, 0x010f0707U, 0x010f0b01U, 0x010f0b09U, 0x03010101U,
    0x03010103U, 0x03010105U, 0x03010109U, 0x03010301U, 0x03010303U,
    0x03010307U, 0x0301030bU, 0x0301030fU, 0x03010501U, 0x03010505U,
    0x03010703U, 0x03010709U, 0x0301070dU, 0x03010b09U, 0x03010b0dU,
    0x03010d03U, 0x03010f05U, 0x03030101U, 0x03030103U, 0x03030107U,
    0x0303010dU, 0x03030301U, 0x03030309U, 0x03030503U, 0x03030701U,
    0x03030707U, 0x03030903U, 0x03030b01U, 0x03030b05U, 0x03030f01U,
    0x03030f0dU, 0x03050101U, 0x03050305U, 0x0305030bU, 0x0305030fU,
    0x03050501U, 0x03050509U, 0x03050705U, 0x03050901U, 0x03050907U,
    0x03050b0bU, 0x03050d01U, 0x03050f05U, 0x03070103U, 0x03070109U,
    0x0307010fU, 0x03070301U, 0x03070307U, 0x03070503U, 0x0307050fU,
    0x03070701U, 0x03070709U, 0x03070903U, 0x03070d05U, 0x03070f01U,
    0x03090107U, 0x0309010bU, 0x03090305U, 0x03090309U, 0x03090703U,
    0x03090707U, 0x03090905U, 0x0309090dU, 0x03090b01U, 0x03090b09U,
    0x030b0103U, 0x030b0301U, 0x030b0307U, 0x030b0503U, 0x030b0701U,
    0x030b0705U, 0x030b0b03U, 0x030d0501U, 0x030d0509U, 0x030d050fU,
    0x030d0909U, 0x030d090dU, 0x030f0103U, 0x030f0107U, 0x030f0301U,
    0x030f0305U, 0x030f0503U, 0x030f070bU, 0x030f0903U, 0x030f0d05U,
    0x030f0f01U, 0x05010101U, 0x05010103U, 0x05010107U, 0x0501010bU,
    0x0501010fU, 0x05010301U, 0x05010305U, 0x05010309U, 0x0501030dU,
    0x05010503U, 0x05010507U, 0x0501050fU, 0x05010701U, 0x05010705U,
    0x05010903U, 0x05010907U, 0x0501090bU, 0x05010b01U, 0x05010b05U,
    0x05010d0fU, 0x05010f01U, 0x05010f07U, 0x05010f0bU, 0x05030101U,
    0x05030105U, 0x05030301U, 0x05030307U, 0x0503030fU, 0x05030505U,
    0x0503050bU, 0x05030703U, 0x05030709U, 0x05030905U, 0x05030b03U,
    0x05050103U, 0x05050109U, 0x0505010fU, 0x05050503U, 0x05050507U,
    0x05050701U, 0x0505070fU, 0x05050903U, 0x05050b07U, 0x05050b0fU,
    0x05050f03U, 0x05050f09U, 0x05070101U, 0x05070105U, 0x0507010bU,
    0x05070303U, 0x05070505U, 0x05070509U, 0x05070703U, 0x05070707U,
    0x05070905U, 0x05070b01U, 0x05070d0dU, 0x05090103U, 0x0509010fU,
    0x05090501U, 0x05090507U, 0x05090705U, 0x0509070bU, 0x05090903U,
    0x05090f05U, 0x05090f0bU, 0x050b0109U, 0x050b0303U, 0x050b0505U,
    0x050b070fU, 0x050b0901U, 0x050b0b07U, 0x050b0f01U, 0x050d0101U,
    0x050d0105U, 0x050d010fU, 0x050d0503U, 0x050d0b0bU, 0x050d0d03U,
    0x050f010bU, 0x050f0303U, 0x050f050dU, 0x050f0701U, 0x050f0907U,
    0x050f0b01U, 0x07010105U, 0x07010303U, 0x07010307U, 0x0701030bU,
    0x0701030fU, 0x07010505U, 0x07010703U, 0x07010707U, 0x0701070bU,
    0x07010905U, 0x07010909U, 0x0701090fU, 0x07010b03U, 0x07010d07U,
    0x07010f03U, 0x07030103U, 0x07030107U, 0x0703010bU, 0x07030309U,
    0x07030503U, 0x07030507U, 0x07030901U, 0x07030d01U, 0x07030f05U,
    0x07030f0dU, 0x07050101U, 0x07050305U, 0x07050501U, 0x07050705U,
    0x07050709U, 0x07050b01U, 0x07070103U, 0x07070301U, 0x07070309U,
    0x07070503U, 0x07070507U, 0x0707050fU, 0x07070701U, 0x07070903U,
    0x07070907U, 0x0707090fU, 0x07070b0bU, 0x07070f07U, 0x07090107U,
    0x07090303U, 0x0709030dU, 0x07090505U, 0x07090703U, 0x07090b05U,
    0x07090d01U, 0x07090d09U, 0x070b0103U, 0x070b0301U, 0x070b0305U,
    0x070b050bU, 0x070b0705U, 0x070b0909U, 0x070b0b0dU, 0x070b0f07U,
    0x070d030dU, 0x070d0903U, 0x070f0103U, 0x070f0107U, 0x070f0501U,
    0x070f0505U, 0x070f070bU, 0x09010101U, 0x09010109U, 0x09010305U,
    0x09010501U, 0x09010509U, 0x0901050fU, 0x09010705U, 0x09010903U,
    0x09010b01U, 0x09010f01U, 0x09030105U, 0x0903010fU, 0x09030303U,
    0x09030307U, 0x09030505U, 0x09030701U, 0x0903070bU, 0x09030907U,
    0x09030b03U, 0x09030b0bU, 0x09050103U, 0x09050107U, 0x09050301U,
    0x0905030bU, 0x09050503U, 0x09050707U, 0x09050901U, 0x09050b0fU,
    0x09050d05U, 0x09050f01U, 0x09070109U, 0x09070303U, 0x09070307U,
    0x09070501U, 0x09070505U, 0x09070703U, 0x0907070bU, 0x09090101U,
    0x09090105U, 0x09090509U, 0x0909070fU, 0x09090901U, 0x09090f03U,
    0x090b010bU, 0x090b010fU, 0x090b0503U, 0x090b0d05U, 0x090d0307U,
    0x090d0709U, 0x090d0d01U, 0x090f0301U, 0x090f030bU, 0x090f0701U,
    0x090f0907U, 0x090f0b03U, 0x0b010105U, 0x0b010301U, 0x0b010309U,
    0x0b010505U, 0x0b010901U, 0x0b010909U, 0x0b01090fU, 0x0b010b05U,
    0x0b010d0dU, 0x0b010f09U, 0x0b030103U, 0x0b030107U, 0x0b03010bU,
    0x0b030305U, 0x0b030503U, 0x0b030705U, 0x0b030f05U, 0x0b050101U,
    0x0b050303U, 0x0b050507U, 0x0b050701U, 0x0b05070dU, 0x0b050b07U,
    0x0b070105U, 0x0b07010fU, 0x0b070301U, 0x0b07050fU, 0x0b070909U,
    0x0b070b03U, 0x0b070d0bU, 0x0b070f07U, 0x0b090103U, 0x0b090109U,
    0x0b090501U, 0x0b090705U, 0x0b09090dU, 0x0b0b0305U, 0x0b0b050dU,
    0x0b0b0b03U, 0x0b0b0b07U, 0x0b0d0905U, 0x0b0f0105U, 0x0b0f0109U,
    0x0b0f0505U, 0x0d010303U, 0x0d010307U, 0x0d01030bU, 0x0d010703U,
    0x0d010707U, 0x0d010d01U, 0x0d030101U, 0x0d030501U, 0x0d03050fU,
    0x0d030d09U, 0x0d050305U, 0x0d050709U, 0x0d050905U, 0x0d050b0bU,
    0x0d050d05U, 0x0d050f01U, 0x0d070101U, 0x0d070309U, 0x0d070503U,
    0x0d070901U, 0x0d09050bU, 0x0d090907U, 0x0d090d05U, 0x0d0b0101U,
    0x0d0b0107U, 0x0d0b0709U, 0x0d0b0d01U, 0x0d0d010bU, 0x0d0d0901U,
    0x0d0f0303U, 0x0d0f0307U, 0x0f010101U, 0x0f010109U, 0x0f01010fU,
    0x0f010501U, 0x0f010505U, 0x0f01070dU, 0x0f010901U, 0x0f010b09U,
    0x0f010d05U, 0x0f030105U, 0x0f030303U, 0x0f030509U, 0x0f030907U,
    0x0f03090bU, 0x0f050103U, 0x0f050109U, 0x0f050301U, 0x0f05030dU,
    0x0f050503U, 0x0f050701U, 0x0f050b03U, 0x0f070105U, 0x0f070705U,
    0x0f07070bU, 0x0f070b07U, 0x0f090103U, 0x0f09010bU, 0x0f090307U,
    0x0f090501U, 0x0f090b01U, 0x0f0b0505U, 0x0f0b0905U, 0x0f0d0105U,
    0x0f0d0703U, 0x0f0f0101U,
};

constexpr std::uint8_t kSignMaskIq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};

float Iq4NlValue(const block_iq4_nl& block, std::size_t index) noexcept {
  const std::size_t lane = index % 16;
  const bool high_nibble = index >= 16;
  const std::uint8_t packed = block.qs[lane];
  const std::uint8_t code = high_nibble ? (packed >> 4U) : (packed & 0x0FU);
  return Fp16ToFloat(block.d) * static_cast<float>(kValuesIq4Nl[code]);
}

float Iq4XsValue(const block_iq4_xs& block, std::size_t index) noexcept {
  const std::size_t ib = index / 32;  // 0..7 sub-block
  const std::size_t within = index % 32;
  const std::size_t lane = within % 16;
  const bool high_nibble = within >= 16;
  const std::uint8_t packed = block.qs[(ib * 16) + lane];
  const std::uint8_t code = high_nibble ? (packed >> 4U) : (packed & 0x0FU);
  const int ls =
      static_cast<int>((block.scales_l[ib / 2] >> (4U * (ib % 2))) & 0x0FU) |
      static_cast<int>(((block.scales_h >> (2U * ib)) & 0x03U) << 4U);
  return Fp16ToFloat(block.d) * static_cast<float>(ls - 32) *
         static_cast<float>(kValuesIq4Nl[code]);
}

float Iq3sValue(const block_iq3_s& block, std::size_t index) noexcept {
  const std::size_t ib32 = index / 32;    // 0..7 sub-block
  const std::size_t within = index % 32;  // 0..31
  const std::size_t l = within / 8;       // 0..3 group of eight
  const std::size_t j = within % 8;       // 0..7 element in the group
  // Each group of eight is two grid lookups of four values each.
  const std::size_t half = j / 4;  // 0 -> grid1, 1 -> grid2
  const std::size_t jj = j % 4;

  const std::uint8_t qh_byte = block.qh[ib32];
  const std::size_t qs_index = (ib32 * 8) + (2 * l) + half;
  const int shift = static_cast<int>(8 - (2 * l) - half);
  const std::uint32_t grid_index =
      static_cast<std::uint32_t>(block.qs[qs_index]) |
      ((static_cast<std::uint32_t>(qh_byte) << shift) & 256U);
  const auto* grid =
      reinterpret_cast<const std::uint8_t*>(&kIq3sGrid[grid_index]);

  const std::uint8_t sign_byte = block.signs[(ib32 * 4) + l];
  const bool negate = (sign_byte & kSignMaskIq2xs[j]) != 0;

  const std::uint8_t scale_byte = block.scales[ib32 / 2];
  const int scale_nibble = static_cast<int>(
      (ib32 % 2 == 0) ? (scale_byte & 0x0FU)
                      : static_cast<unsigned>(scale_byte >> 4U));
  const float db =
      Fp16ToFloat(block.d) * static_cast<float>(1 + (2 * scale_nibble));

  const float magnitude = static_cast<float>(grid[jj]);
  return negate ? -db * magnitude : db * magnitude;
}

}  // namespace

const std::uint32_t* Iq3sGrid() noexcept {
  return kIq3sGrid;
}

void DequantizeIQ4_NL(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_nl*>(src);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 32; ++i) {
      dst[(b * 32) + i] = Iq4NlValue(blocks[b], i);
    }
  }
}

void DequantizeIQ4_XS(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_xs*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq4XsValue(blocks[b], i);
    }
  }
}

void DequantizeIQ3_S(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_iq3_s*>(src);
  const std::size_t nb = k / 256;
  for (std::size_t b = 0; b < nb; ++b) {
    for (std::size_t i = 0; i < 256; ++i) {
      dst[(b * 256) + i] = Iq3sValue(blocks[b], i);
    }
  }
}

float DotProductIQ4_NL(const void* row_data, std::span<const float> vec,
                       std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_nl*>(row_data);
  const std::size_t nb = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 32);
    for (std::size_t i = 0; i < 32; ++i) {
      sum += Iq4NlValue(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductIQ4_XS(const void* row_data, std::span<const float> vec,
                       std::size_t k) {
  const auto* blocks = static_cast<const block_iq4_xs*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 256);
    for (std::size_t i = 0; i < 256; ++i) {
      sum += Iq4XsValue(blocks[b], i) * v[i];
    }
  }
  return sum;
}

float DotProductIQ3_S(const void* row_data, std::span<const float> vec,
                      std::size_t k) {
  const auto* blocks = static_cast<const block_iq3_s*>(row_data);
  const std::size_t nb = k / 256;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 256);
    for (std::size_t i = 0; i < 256; ++i) {
      sum += Iq3sValue(blocks[b], i) * v[i];
    }
  }
  return sum;
}

// ROCmFPx family (agentionai/llama.cpp, MIT). Semantics transcribed from
// rocmfp4.c/rocmfpx.c: codebook values, UE4M3 scale decode and nibble/
// bit-packing order must match the reference bit for bit.

namespace {

// E2M1-derived grid with the top step clamped 12 -> 10 (AMD tuning).
// Index 8 encodes -0 and decodes to 0 like the reference table.
constexpr std::int8_t kRocmFp4Codebook[16] = {0, 1,  2,  3,  4,  6,  8,  10,
                                              0, -1, -2, -3, -4, -6, -8, -10};

constexpr std::int8_t kRocmFp3Magnitudes[4] = {0, 1, 2, 4};

// Unpacks 8 three-bit codes from 3 bytes (little-endian bit order,
// reference rocmfpx_fp3_unpack8).
void UnpackRocmFp3(const std::uint8_t* src, std::uint8_t* codes) noexcept {
  codes[0] = src[0] & 7U;
  codes[1] = (src[0] >> 3) & 7U;
  codes[2] = ((src[0] >> 6) & 3U) | ((src[1] & 1U) << 2);
  codes[3] = (src[1] >> 1) & 7U;
  codes[4] = (src[1] >> 4) & 7U;
  codes[5] = ((src[1] >> 7) & 1U) | ((src[2] & 3U) << 1);
  codes[6] = (src[2] >> 2) & 7U;
  codes[7] = (src[2] >> 5) & 7U;
}

}  // namespace

float Ue4m3ScaleToFloat(std::uint8_t e) noexcept {
  if (e > 0x7EU)
    return 0.0F;
  const int exp = e >> 3;
  const int mant = e & 0x07;
  if (exp == 0)
    return static_cast<float>(mant) * 0x1p-10f;
  return static_cast<float>(8 + mant) * std::ldexp(1.0F, exp - 11);
}

std::int8_t RocmFp4Value(std::uint8_t code) noexcept {
  return kRocmFp4Codebook[code & 0x0FU];
}

float RocmFp3Value(std::uint8_t code) noexcept {
  const float mag = static_cast<float>(kRocmFp3Magnitudes[code & 3U]);
  return (code & 4U) ? -mag : mag;
}

void DequantizeQ4_0_ROCMFP4(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q4_0_rocmfp4*>(src);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float d0 = Ue4m3ScaleToFloat(blocks[b].e[0]);
    const float d1 = Ue4m3ScaleToFloat(blocks[b].e[1]);
    for (std::size_t i = 0; i < 16; ++i) {
      dst[b * 32 + i] =
          static_cast<float>(RocmFp4Value(blocks[b].qs[i] & 0x0FU)) * d0;
      dst[b * 32 + i + 16] =
          static_cast<float>(RocmFp4Value(blocks[b].qs[i] >> 4)) * d1;
    }
  }
}

void DequantizeQ4_0_ROCMFP4_FAST(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q4_0_rocmfp4_fast*>(src);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float d = Ue4m3ScaleToFloat(blocks[b].e);
    for (std::size_t i = 0; i < 16; ++i) {
      dst[b * 32 + i] =
          static_cast<float>(RocmFp4Value(blocks[b].qs[i] & 0x0FU)) * d;
      dst[b * 32 + i + 16] =
          static_cast<float>(RocmFp4Value(blocks[b].qs[i] >> 4)) * d;
    }
  }
}

void DequantizeQ3_0_ROCMFPX(const void* src, float* dst, std::size_t k) {
  const auto* blocks = static_cast<const block_q3_0_rocmfpx*>(src);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    std::uint8_t codes[32];
    UnpackRocmFp3(blocks[b].qs, codes);
    UnpackRocmFp3(blocks[b].qs + 3, codes + 8);
    UnpackRocmFp3(blocks[b].qs + 6, codes + 16);
    UnpackRocmFp3(blocks[b].qs + 9, codes + 24);
    for (std::size_t half = 0; half < 2; ++half) {
      const float scale = Ue4m3ScaleToFloat(blocks[b].e[half]);
      for (std::size_t j = 0; j < 16; ++j) {
        dst[b * 32 + half * 16 + j] =
            RocmFp3Value(codes[half * 16 + j]) * scale;
      }
    }
  }
}

float DotProductQ4_0_ROCMFP4(const void* row_data, std::span<const float> vec,
                             std::size_t k) {
  const auto* blocks = static_cast<const block_q4_0_rocmfp4*>(row_data);
  const std::size_t nb = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 32);
    const float d0 = Ue4m3ScaleToFloat(blocks[b].e[0]);
    const float d1 = Ue4m3ScaleToFloat(blocks[b].e[1]);
    for (std::size_t i = 0; i < 16; ++i) {
      sum +=
          static_cast<float>(RocmFp4Value(blocks[b].qs[i] & 0x0FU)) * d0 * v[i];
      sum += static_cast<float>(RocmFp4Value(blocks[b].qs[i] >> 4)) * d1 *
             v[i + 16];
    }
  }
  return sum;
}

float DotProductQ4_0_ROCMFP4_FAST(const void* row_data,
                                  std::span<const float> vec, std::size_t k) {
  const auto* blocks = static_cast<const block_q4_0_rocmfp4_fast*>(row_data);
  const std::size_t nb = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 32);
    const float d = Ue4m3ScaleToFloat(blocks[b].e);
    for (std::size_t i = 0; i < 16; ++i) {
      sum +=
          static_cast<float>(RocmFp4Value(blocks[b].qs[i] & 0x0FU)) * d * v[i];
      sum += static_cast<float>(RocmFp4Value(blocks[b].qs[i] >> 4)) * d *
             v[i + 16];
    }
  }
  return sum;
}

float DotProductQ3_0_ROCMFPX(const void* row_data, std::span<const float> vec,
                             std::size_t k) {
  const auto* blocks = static_cast<const block_q3_0_rocmfpx*>(row_data);
  const std::size_t nb = k / 32;
  float sum = 0.0F;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* v = vec.data() + (b * 32);
    std::uint8_t codes[32];
    UnpackRocmFp3(blocks[b].qs, codes);
    UnpackRocmFp3(blocks[b].qs + 3, codes + 8);
    UnpackRocmFp3(blocks[b].qs + 6, codes + 16);
    UnpackRocmFp3(blocks[b].qs + 9, codes + 24);
    for (std::size_t half = 0; half < 2; ++half) {
      const float scale = Ue4m3ScaleToFloat(blocks[b].e[half]);
      for (std::size_t j = 0; j < 16; ++j) {
        sum += RocmFp3Value(codes[half * 16 + j]) * scale * v[half * 16 + j];
      }
    }
  }
  return sum;
}

bool ValidateQ4_0_ROCMFP4(const void* data, std::size_t nbytes) {
  if (nbytes % sizeof(block_q4_0_rocmfp4) != 0)
    return false;
  const auto* blocks = static_cast<const block_q4_0_rocmfp4*>(data);
  const std::size_t nb = nbytes / sizeof(block_q4_0_rocmfp4);
  for (std::size_t i = 0; i < nb; ++i) {
    if (blocks[i].e[0] > 0x7EU || blocks[i].e[1] > 0x7EU)
      return false;
  }
  return true;
}

bool ValidateQ4_0_ROCMFP4_FAST(const void* data, std::size_t nbytes) {
  if (nbytes % sizeof(block_q4_0_rocmfp4_fast) != 0)
    return false;
  const auto* blocks = static_cast<const block_q4_0_rocmfp4_fast*>(data);
  const std::size_t nb = nbytes / sizeof(block_q4_0_rocmfp4_fast);
  for (std::size_t i = 0; i < nb; ++i) {
    if (blocks[i].e > 0x7EU)
      return false;
  }
  return true;
}

bool ValidateQ3_0_ROCMFPX(const void* data, std::size_t nbytes) {
  if (nbytes % sizeof(block_q3_0_rocmfpx) != 0)
    return false;
  const auto* blocks = static_cast<const block_q3_0_rocmfpx*>(data);
  const std::size_t nb = nbytes / sizeof(block_q3_0_rocmfpx);
  for (std::size_t i = 0; i < nb; ++i) {
    if (blocks[i].e[0] > 0x7EU || blocks[i].e[1] > 0x7EU)
      return false;
  }
  return true;
}


namespace {
constexpr std::size_t kNvfp4BlockElems = 64;
constexpr std::size_t kNvfp4SubElems = 16;
constexpr std::size_t kNvfp4BlockBytes = 4 + kNvfp4BlockElems / 2;

constexpr float kNvfp4E2M1Doubled[16] = {
    0.0F,   1.0F,  2.0F,  3.0F,  4.0F,   6.0F,   8.0F,   12.0F,
    0.0F,  -1.0F, -2.0F, -3.0F, -4.0F,  -6.0F,  -8.0F,  -12.0F,
};

// NVFP4 UE4M3: unsigned, 4 exponent bits (bias 7), 3 mantissa bits.
// Returns value * 0.5 to match the doubled E2M1 codebook above.
float Nvfp4Ue4m3ToFp32(std::uint8_t x) noexcept {
  if (x == 0 || x == 0x7F) {
    return 0.0F;
  }
  const int exp = (x >> 3) & 0xF;
  const int man = x & 0x7;
  const float raw =
      (exp == 0) ? std::ldexp(static_cast<float>(man), -9)
                 : std::ldexp(1.0F + static_cast<float>(man) / 8.0F, exp - 7);
  return raw * 0.5F;
}
}  // namespace

void QuantizeQ4_0(const float* src, void* dst, std::size_t k) {
  auto* out = static_cast<std::uint8_t*>(dst);
  const std::size_t nb = k / 32;
  for (std::size_t b = 0; b < nb; ++b) {
    const float* x = src + b * 32;
    float amax = 0.0F;
    float vmax = 0.0F;
    for (int i = 0; i < 32; ++i) {
      const float v = x[i];
      const float av = std::fabs(v);
      if (av > amax) {
        amax = av;
        vmax = v;
      }
    }
    const float d = vmax / -8.0F;
    const float id = (d != 0.0F) ? (1.0F / d) : 0.0F;
    std::uint8_t* blk = out + b * 18;
    const std::uint16_t d16 = FloatToFp16Bits(d);
    std::memcpy(blk, &d16, 2);
    for (int j = 0; j < 16; ++j) {
      int q0 = static_cast<int>(std::lround(x[j] * id)) + 8;
      int q1 = static_cast<int>(std::lround(x[j + 16] * id)) + 8;
      if (q0 < 0) q0 = 0;
      if (q0 > 15) q0 = 15;
      if (q1 < 0) q1 = 0;
      if (q1 > 15) q1 = 15;
      blk[2 + j] = static_cast<std::uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
    }
  }
}

bool DequantizeNvfp4ToF16(const void* nvfp4, const float* expert_scales_or_null,
                          std::uint16_t* f16_out, std::size_t n_elems,
                          std::uint32_t n_experts) {
  if (nvfp4 == nullptr || f16_out == nullptr || n_experts == 0) return false;
  if (n_elems == 0 ||
      n_elems % (static_cast<std::size_t>(n_experts) * kNvfp4BlockElems) != 0) {
    return false;
  }
  const auto* src = static_cast<const std::uint8_t*>(nvfp4);
  const std::size_t expert_elems = n_elems / n_experts;
  const std::size_t expert_blocks = expert_elems / kNvfp4BlockElems;
  const std::size_t expert_bytes = expert_blocks * kNvfp4BlockBytes;

  for (std::uint32_t expert = 0; expert < n_experts; ++expert) {
    const std::uint8_t* e_src = src + expert * expert_bytes;
    std::uint16_t* e_dst = f16_out + expert * expert_elems;
    const float outer =
        (expert_scales_or_null != nullptr) ? expert_scales_or_null[expert] : 1.0F;
    for (std::size_t b = 0; b < expert_blocks; ++b) {
      const std::uint8_t* blk = e_src + b * kNvfp4BlockBytes;
      const std::uint8_t* scales = blk;
      const std::uint8_t* quants = blk + 4;
      std::uint16_t* dst = e_dst + b * kNvfp4BlockElems;
      for (std::size_t s = 0; s < 4; ++s) {
        const float d = Nvfp4Ue4m3ToFp32(scales[s]) * outer;
        const std::uint8_t* q = quants + s * (kNvfp4SubElems / 2);
        for (std::size_t j = 0; j < kNvfp4SubElems / 2; ++j) {
          const std::uint8_t byte = q[j];
          dst[s * kNvfp4SubElems + j] =
              FloatToFp16Bits(d * kNvfp4E2M1Doubled[byte & 0xFU]);
          dst[s * kNvfp4SubElems + j + kNvfp4SubElems / 2] =
              FloatToFp16Bits(d * kNvfp4E2M1Doubled[byte >> 4U]);
        }
      }
    }
  }
  return true;
}

bool DequantizeNvfp4ToF32(const void* nvfp4, const float* expert_scales_or_null,
                          float* f32_out, std::size_t n_elems,
                          std::uint32_t n_experts) {
  if (nvfp4 == nullptr || f32_out == nullptr || n_experts == 0) return false;
  if (n_elems == 0 ||
      n_elems % (static_cast<std::size_t>(n_experts) * kNvfp4BlockElems) != 0) {
    return false;
  }
  const auto* src = static_cast<const std::uint8_t*>(nvfp4);
  const std::size_t expert_elems = n_elems / n_experts;
  const std::size_t expert_blocks = expert_elems / kNvfp4BlockElems;
  const std::size_t expert_bytes = expert_blocks * kNvfp4BlockBytes;

  for (std::uint32_t expert = 0; expert < n_experts; ++expert) {
    const std::uint8_t* e_src = src + expert * expert_bytes;
    float* e_dst = f32_out + expert * expert_elems;
    const float outer =
        (expert_scales_or_null != nullptr) ? expert_scales_or_null[expert] : 1.0F;
    for (std::size_t b = 0; b < expert_blocks; ++b) {
      const std::uint8_t* blk = e_src + b * kNvfp4BlockBytes;
      const std::uint8_t* scales = blk;
      const std::uint8_t* quants = blk + 4;
      float* dst = e_dst + b * kNvfp4BlockElems;
      for (std::size_t s = 0; s < 4; ++s) {
        const float d = Nvfp4Ue4m3ToFp32(scales[s]) * outer;
        const std::uint8_t* q = quants + s * (kNvfp4SubElems / 2);
        for (std::size_t j = 0; j < kNvfp4SubElems / 2; ++j) {
          const std::uint8_t byte = q[j];
          dst[s * kNvfp4SubElems + j] = d * kNvfp4E2M1Doubled[byte & 0xFU];
          dst[s * kNvfp4SubElems + j + kNvfp4SubElems / 2] =
              d * kNvfp4E2M1Doubled[byte >> 4U];
        }
      }
    }
  }
  return true;
}

bool ConvertNvfp4ToQ4_0(const void* nvfp4, const float* expert_scales_or_null,
                        std::uint8_t* dst_q40, std::size_t n_elems,
                        std::uint32_t n_experts) {
  if (nvfp4 == nullptr || dst_q40 == nullptr || n_experts == 0) return false;
  const std::size_t expert_elems = n_elems / n_experts;
  if (n_elems == 0 || n_elems % n_experts != 0 || (expert_elems % 32) != 0 ||
      (expert_elems % kNvfp4BlockElems) != 0) {
    return false;
  }
  const auto* src = static_cast<const std::uint8_t*>(nvfp4);
  const std::size_t expert_src_bytes =
      (expert_elems / kNvfp4BlockElems) * kNvfp4BlockBytes;
  const std::size_t expert_dst_bytes = (expert_elems / 32) * 18ULL;
  std::vector<float> tmp(expert_elems);
  for (std::uint32_t e = 0; e < n_experts; ++e) {
    const float* escale =
        (expert_scales_or_null != nullptr) ? expert_scales_or_null + e : nullptr;
    if (!DequantizeNvfp4ToF32(src + e * expert_src_bytes, escale, tmp.data(),
                              expert_elems, 1)) {
      return false;
    }
    QuantizeQ4_0(tmp.data(), dst_q40 + e * expert_dst_bytes, expert_elems);
  }
  return true;
}

bool ConvertNvfp4ToQ8_0(const void* nvfp4, const float* expert_scales_or_null,
                        std::uint8_t* dst_q80, std::size_t n_elems,
                        std::uint32_t n_experts) {
  if (nvfp4 == nullptr || dst_q80 == nullptr || n_experts == 0) return false;
  const std::size_t expert_elems = n_elems / n_experts;
  if (n_elems == 0 || n_elems % n_experts != 0 || (expert_elems % 32) != 0 ||
      (expert_elems % kNvfp4BlockElems) != 0) {
    return false;
  }
  const auto* src = static_cast<const std::uint8_t*>(nvfp4);
  const std::size_t expert_src_bytes =
      (expert_elems / kNvfp4BlockElems) * kNvfp4BlockBytes;
  const std::size_t expert_dst_bytes =
      (expert_elems / 32) * sizeof(block_q8_0);
  std::vector<float> tmp(expert_elems);
  for (std::uint32_t e = 0; e < n_experts; ++e) {
    const float* escale =
        (expert_scales_or_null != nullptr) ? expert_scales_or_null + e : nullptr;
    if (!DequantizeNvfp4ToF32(src + e * expert_src_bytes, escale, tmp.data(),
                              expert_elems, 1)) {
      return false;
    }
    QuantizeQ8_0(tmp.data(), dst_q80 + e * expert_dst_bytes, expert_elems);
  }
  return true;
}

bool ConvertKQuantToQ8_0(KQuantKind kind, const void* src,
                         std::size_t src_row_bytes, std::uint8_t* dst_q80,
                         std::size_t rows, std::size_t cols) {
  if (src == nullptr || dst_q80 == nullptr || cols == 0 || (cols % 32) != 0) {
    return false;
  }
  const std::size_t dst_row_bytes = (cols / 32) * sizeof(block_q8_0);
  std::vector<float> tmp(cols);
  const auto* sbytes = static_cast<const std::uint8_t*>(src);
  for (std::size_t r = 0; r < rows; ++r) {
    const void* srow = sbytes + r * src_row_bytes;
    switch (kind) {
      case KQuantKind::kQ4_K:
        DequantizeQ4_K(srow, tmp.data(), cols);
        break;
      case KQuantKind::kQ5_K:
        DequantizeQ5_K(srow, tmp.data(), cols);
        break;
      case KQuantKind::kQ6_K:
        DequantizeQ6_K(srow, tmp.data(), cols);
        break;
    }
    QuantizeQ8_0(tmp.data(), dst_q80 + r * dst_row_bytes, cols);
  }
  return true;
}

bool ConvertKQuantToF16(KQuantKind kind, const void* src,
                        std::uint16_t* dst_f16, std::size_t n_elems) {
  if (src == nullptr || dst_f16 == nullptr) return false;
  std::size_t blk_bytes = 0;
  switch (kind) {
    case KQuantKind::kQ4_K:
      blk_bytes = sizeof(block_q4_K);
      break;
    case KQuantKind::kQ5_K:
      blk_bytes = sizeof(block_q5_K);
      break;
    case KQuantKind::kQ6_K:
      blk_bytes = sizeof(block_q6_K);
      break;
  }
  constexpr std::size_t kDeqChunkElems = 1ULL << 20;
  std::vector<float> tmp(std::min(kDeqChunkElems, n_elems));
  std::size_t done = 0;
  const std::size_t full = (n_elems / 256ULL) * 256ULL;
  while (done < full) {
    const std::size_t n = std::min(kDeqChunkElems, full - done);
    const auto* blk =
        static_cast<const std::uint8_t*>(src) + (done / 256ULL) * blk_bytes;
    switch (kind) {
      case KQuantKind::kQ4_K:
        DequantizeQ4_K(blk, tmp.data(), n);
        break;
      case KQuantKind::kQ5_K:
        DequantizeQ5_K(blk, tmp.data(), n);
        break;
      case KQuantKind::kQ6_K:
        DequantizeQ6_K(blk, tmp.data(), n);
        break;
    }
    for (std::size_t i = 0; i < n; ++i) {
      dst_f16[done + i] = FloatToFp16Bits(tmp[i]);
    }
    done += n;
  }
  for (; done < n_elems; ++done) {
    dst_f16[done] = FloatToFp16Bits(0.0F);
  }
  return true;
}

}  // namespace mbufo::quant
