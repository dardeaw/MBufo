#ifndef MBUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_
#define MBUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mbufo::models::qwen38_flash_next {

// gfx1151, pinned Flash-Next Q4 target/Q8 MTP, 2026-09-20. Milliseconds per
// cohort, including catch-up, recursive proposals and target verification.
// Rows are widths 1..8 (width 1 is headless MTP catch-up plus ordinary decode).
// Reproduce with qwen38_flash_next_gpu_probe --cost-audit 0. Allocation and C1
// graph capture are warmed outside the measurement; each row is the median
// of three complete cycles. Use --depth N to audit one depth. See benchmarks.
// C1/d0 was remeasured with invariant MTP cache projections for issue #300.
inline constexpr float kMtpCycleMilliseconds[3][5][8] = {
    {
        // Context 0
        {38.5F, 47.3F, 56.1F, 65.7F, 74.1F, 82.2F, 89.7F, 96.8F},         // C1
        {46.1F, 59.6F, 74.0F, 90.5F, 109.0F, 121.2F, 135.9F, 145.8F},     // C2
        {57.6F, 80.6F, 108.6F, 131.4F, 161.9F, 183.5F, 213.5F, 234.3F},   // C4
        {68.4F, 104.7F, 140.2F, 175.5F, 211.6F, 254.2F, 293.7F, 325.8F},  // C6
        {78.7F, 121.9F, 167.4F, 215.7F, 264.7F, 311.2F, 364.1F, 411.1F},  // C8
    },
    {
        // Context 4096
        {39.7F, 49.3F, 59.8F, 69.7F, 79.1F, 89.1F, 98.6F, 108.8F},        // C1
        {49.1F, 64.3F, 80.5F, 97.1F, 116.6F, 130.9F, 145.3F, 157.2F},     // C2
        {62.3F, 87.7F, 118.6F, 142.4F, 173.0F, 197.9F, 228.4F, 255.4F},   // C4
        {75.1F, 115.4F, 156.5F, 193.1F, 233.5F, 278.9F, 320.1F, 358.1F},  // C6
        {87.9F, 134.3F, 189.7F, 238.6F, 296.0F, 342.8F, 402.1F, 456.0F},  // C8
    },
    {
        // Context 32768
        {42.5F, 51.9F, 61.5F, 71.1F, 82.5F, 92.5F, 103.6F, 112.6F},        // C1
        {54.9F, 69.0F, 83.2F, 99.6F, 120.5F, 135.3F, 151.4F, 163.7F},      // C2
        {73.6F, 96.9F, 125.9F, 150.1F, 185.3F, 212.3F, 243.9F, 266.5F},    // C4
        {92.0F, 128.6F, 167.0F, 206.3F, 249.5F, 298.3F, 339.1F, 370.7F},   // C6
        {110.1F, 152.5F, 201.8F, 256.0F, 321.9F, 376.1F, 432.0F, 490.9F},  // C8
    },
};


// Qwen4-35B-A3B UD-Q4_K_M target + Q8_0 MTP, gfx1151, 2026-12-06, blocked-Q8
// KV. Same layout as the table above (rows = cohort C1/C2/C4/C6/C8, columns =
// number of drafts, column 0 = plain decode). Derived from a forced-width
// sweep (MBUFO_MTP_FORCE_WIDTH) over greedy code prompts, short contexts:
// cost_ms = occupancy * (1 + accepted_per_cycle) / tokens_per_second, so it
// includes catch-up, proposals and verification. Widths 5..7 extend the last
// measured marginal. Qwen4 decode is almost flat in context (AR 62.6 tok/s at
// 2K, 61.0 at 62K), so the longer-context rows only add a few percent.
inline constexpr float kQwen4CycleMilliseconds[5][8] = {
    {16.1F, 21.3F, 26.5F, 30.8F, 35.1F, 39.4F, 43.7F, 48.0F},        // C1
    {22.2F, 30.8F, 42.7F, 52.3F, 65.8F, 76.0F, 86.0F, 96.0F},        // C2
    {31.0F, 46.9F, 74.6F, 90.4F, 104.3F, 118.0F, 132.0F, 146.0F},    // C4
    {39.7F, 74.3F, 102.0F, 128.6F, 150.0F, 172.0F, 194.0F, 216.0F},  // C6
    {48.5F, 88.2F, 129.7F, 162.8F, 186.9F, 211.0F, 235.0F, 259.0F},  // C8
};

enum class MtpCostProfile : std::uint8_t { kFlashNext, kQwen4 };

/// The hidden size picks the profile, as for the DFlash2 policy.
[[nodiscard]] constexpr MtpCostProfile MtpCostProfileFor(
    std::uint32_t hidden_size) noexcept {
  return hidden_size == 2048 ? MtpCostProfile::kQwen4
                             : MtpCostProfile::kFlashNext;
}

// Seeded sampled policy uses fixed configured capacity for reproducibility;
// greedy batch policy uses these curves to bootstrap each physical occupancy,
// and a greedy or unseeded sampled request uses the row for the requests
// decoding with it (MtpPolicyConcurrency).
// Intermediate capacities use the next measured cohort. Context costs
// interpolate, then extrapolate the measured QSA slope to the native limit.
[[nodiscard]] inline std::array<float, 8> MtpCycleCosts(
    std::uint32_t context, std::uint32_t concurrency,
    MtpCostProfile profile = MtpCostProfile::kFlashNext) noexcept {
  const auto cohort = concurrency <= 1   ? 0
                      : concurrency <= 2 ? 1
                      : concurrency <= 4 ? 2
                      : concurrency <= 6 ? 3
                                         : 4;
  if (profile == MtpCostProfile::kQwen4) {
    // Context adds ~1 % at 4K and ~4 % at 32K (see the table above).
    const float slope =
        context <= 4096
            ? 0.01F * static_cast<float>(context) / 4096.0F
            : 0.01F + 0.03F * static_cast<float>(std::min(context, 32768U) -
                                                 4096) / 28672.0F;
    std::array<float, 8> q{};
    for (std::size_t i = 0; i < q.size(); ++i)
      q[i] = kQwen4CycleMilliseconds[cohort][i] * (1.0F + slope);
    return q;
  }
  const auto interval = context <= 4096 ? 0 : 1;
  const float fraction =
      interval == 0
          ? static_cast<float>(context) / 4096.0F
          : static_cast<float>(std::min(context, 262144U) - 4096) / 28672.0F;
  std::array<float, 8> costs{};
  for (std::size_t i = 0; i < costs.size(); ++i) {
    const auto low = kMtpCycleMilliseconds[interval][cohort][i];
    const auto high = kMtpCycleMilliseconds[interval + 1][cohort][i];
    costs[i] = low + fraction * std::max(high - low, 0.0F);
    if (fraction > 1.0F && i != 0) {
      // Independently extrapolated noisy slopes can cross at long contexts.
      // Preserve at least the last measured marginal cost of another draft.
      const auto marginal =
          high - kMtpCycleMilliseconds[interval + 1][cohort][i - 1];
      costs[i] = std::max(costs[i], costs[i - 1] + marginal);
    }
  }
  return costs;
}

/// Measured milliseconds of one joint verification of `rows` rows from
/// `lanes` requests at `context` tokens; the projections step every eight
/// rows.
[[nodiscard]] inline float MtpVerifyMs(std::size_t rows, std::size_t lanes,
                                       std::uint32_t context,
                                       MtpCostProfile profile) noexcept {
  const auto r = static_cast<float>(rows);
  const float narrow = std::min(r, 8.0F);
  const float tiles = std::ceil((r - narrow) / 8.0F);
  if (profile == MtpCostProfile::kQwen4)
    return 19.0F + 2.7F * narrow + 2.5F * (r - narrow) +
           (rows > 8 ? 1.0F + 5.0F * tiles : 0.0F);
  const auto l = static_cast<float>(lanes);
  const float depth = static_cast<float>(context) / 32768.0F;
  return 26.0F + 5.0F * narrow + 4.4F * (r - narrow) + 5.0F * tiles +
         depth * (4.0F * l + 0.9F * std::max(r - l, 0.0F));
}

/// What drafting is worth in a batch of `lanes` requests that each get about
/// two rows verified: the chance of acceptance at which one more draft pays
/// for its verification row, and the expected tokens one more round of the
/// draft head must bring.
struct MtpDraftPrice {
  float row;
  float round;
};
[[nodiscard]] inline MtpDraftPrice MtpPrice(std::size_t lanes,
                                            std::uint32_t context,
                                            MtpCostProfile profile) noexcept {
  const float base = MtpVerifyMs(2 * lanes, lanes, context, profile);
  const float more = MtpVerifyMs(2 * lanes + 8, lanes, context, profile);
  const auto l = static_cast<float>(lanes);
  const float rate = 1.7F * l / base;
  const float round =
      profile == MtpCostProfile::kQwen4 ? 1.3F + 0.05F * l : 2.8F + 0.2F * l;
  return {rate * (more - base) / 8.0F, rate * round};
}

}  // namespace mbufo::models::qwen38_flash_next

#endif  // MBUFO_MODELS_QWEN38_FLASH_NEXT_MTP_COSTS_HPP_
