#ifndef MBUFO_CORE_QUANT_TRELLIS_CODEC_HPP_
#define MBUFO_CORE_QUANT_TRELLIS_CODEC_HPP_

// Shared trellis-code weight layout (Neutrino-2 / Fermion packed experts).
//
// This header is the single definition of the trellis tile geometry and
// the state scramble; kernels in core/compute/gemm/trellis_moe.hip consume
// it, and the host converter mirrors the same constants. Keeping the codec
// here (not in a model directory) is deliberate: a weight format is a
// compute-layer concern, and model code only holds pointers to it.
//
// Layout (see converter pack_tiles / FORMAT notes):
//  - A tile holds kTileWeights=576 consecutive weights of one row: 144
//    steps of `rate` bits (rate 4..8 bits per 4 weights), MSB-first in
//    32-bit words. Odd rates carry the last 16 bits repeated in front
//    (lead=16), even rates wrap around to the tile end.
//  - Words of 32 consecutive rows are interleaved: the word at offset
//    ((row/32)*n_tiles + tile)*words_per_tile + k, row%32 within the
//    32-word stride.
//  - The 16 bits ending at a step are its state; ScrambleState16 maps it
//    into a codebook entry: low 10 bits pick the entry, bits 14-15 rotate
//    the 4 values, bits 10-13 flip signs. Codebook words pack 4 int8
//    values; the /36 dequant divisor is folded into the row scales
//    (tb_scale), so kernels read plain int8s.
//  - Matrices are stored rotated: W_stored = W * R with
//    R = diag(sign) * (Q (x) H). Kernels rotate the activation instead:
//    W x = W_stored * (R^T x) with R^T = (Q x H)(sign * .), matching the
//    rotation direction used by the reference shaders.

#include <cstdint>

namespace mbufo::core::quant::trellis {

inline constexpr std::uint32_t kTileWeights = 576;
inline constexpr std::uint32_t kStepsPerTile = 144;
inline constexpr std::uint32_t kWeightsPerStep = 4;
inline constexpr std::uint32_t kCodebookEntries = 1024;

/// Words per tile at a given rate (4..8 bits per step).
[[nodiscard]] inline constexpr std::uint32_t TileWords(std::uint32_t rate) {
  return (kStepsPerTile * rate + 31) / 32;
}

/// 16-bit state scramble (all arithmetic modulo 2^16).
[[nodiscard]] inline constexpr std::uint32_t ScrambleState16(
    std::uint32_t m) {
  m &= 0xFFFFu;
  m ^= m >> 8;
  m = (m * 0x88B5u) & 0xFFFFu;
  m ^= m >> 7;
  m = (m * 0xDB2Du) & 0xFFFFu;
  m ^= m >> 9;
  return m & 0xFFFFu;
}

/// Extract one step's 16-bit state from a tile's words. `words` points at
/// the tile's first word for this row (already interleaved-strided by the
/// caller is NOT handled here; callers pass a word accessor).
template <typename WordAt>
[[nodiscard]] inline constexpr std::uint32_t ExtractState16(
    WordAt&& word_at, std::uint32_t n_words, std::uint32_t rate,
    std::uint32_t step) {
  const std::uint32_t lead = (rate & 1u) ? 16u : 0u;
  const std::uint32_t end = lead + (step + 1) * rate;
  const std::uint32_t k = (end - 1) / 32;
  const std::uint32_t lo = word_at(k);
  const std::uint32_t hi = (k == 0) ? word_at(n_words - 1) : word_at(k - 1);
  const std::uint32_t shift = 32 * (k + 1) - end;
  const std::uint64_t window =
      (static_cast<std::uint64_t>(hi) << 32) | lo;
  return static_cast<std::uint32_t>((window >> shift) & 0xFFFFu);
}

/// One packed codebook word -> the i-th signed byte (rotation applied by
/// the caller via the scramble bits).
[[nodiscard]] inline constexpr std::int32_t CodebookByte(
    std::uint32_t packed, std::uint32_t i) {
  const std::uint32_t b = (packed >> (8 * i)) & 0xFFu;
  return static_cast<std::int32_t>(static_cast<std::int8_t>(b));
}

/// Device-visible view of one trellis-coded expert matrix (all experts of
/// a layer share one view; per-expert offset/rate live in `index`).
struct TrellisExpertView {
  const std::uint32_t* tiles{nullptr};    // tb_data words
  const std::int32_t* index{nullptr};     // [2*experts] first_word, rate
  const float* scale{nullptr};            // [experts*rows] alpha/36
  const std::int32_t* codebook{nullptr};  // [1024] packed int8 quads
  std::uint32_t rows{0};
  std::uint32_t cols{0};

  [[nodiscard]] bool empty() const noexcept {
    return tiles == nullptr || index == nullptr || scale == nullptr ||
           codebook == nullptr || rows == 0 || cols == 0 ||
           (cols % kTileWeights) != 0;
  }
  [[nodiscard]] std::uint32_t tiles_per_row() const noexcept {
    return cols / kTileWeights;
  }
};

/// Device-visible staging of one MoE visit split between GPU and NPU. "Hot"
/// rows run on the NPU, "cold" rows stay on the routed GPU kernels. Positions
/// index the compacted expert buckets; -1 marks padding.
struct TrellisHotRows {
  std::uint32_t rows{0};
  std::uint32_t cold_rows{0};
  std::uint32_t dn_stride{0};                   // padded down-projection K
  const std::int32_t* positions{nullptr};       // [rows]
  const std::int32_t* experts{nullptr};         // [rows]
  const std::int32_t* cold_positions{nullptr};  // [cold_rows]
  // Cold outputs, F16, follow the hot rows in the output staging. Both phases
  // write `cold_out`; `cold_row` maps a bucket position to its row there.
  const std::int32_t* cold_row{nullptr};
  std::uint16_t* cold_out{nullptr};          // [rows + cold_rows, hidden]
  const std::uint32_t* gpu_counts{nullptr};  // [experts] rows left on GPU
  std::int32_t* slot_row{nullptr};           // [slots] output row
  std::int8_t* gu_in{nullptr};               // [rows, hidden]
  float* gu_scale{nullptr};                  // [rows]
  const std::uint16_t* gu_out{nullptr};      // [rows, 2*ff] bf16
  std::int8_t* dn_in{nullptr};               // [rows, dn_stride]
  float* dn_scale{nullptr};                  // [rows]
  const std::uint16_t* dn_out{nullptr};      // [rows, hidden] bf16
};

}  // namespace mbufo::core::quant::trellis

#endif  // MBUFO_CORE_QUANT_TRELLIS_CODEC_HPP_
