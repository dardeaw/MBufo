#ifndef MBUFO_MODELS_QWEN_DFLASH_POLICY_HPP_
#define MBUFO_MODELS_QWEN_DFLASH_POLICY_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>

namespace mbufo::speculative {

enum class DFlashDraftPolicy : std::uint32_t { kFixed, kAdaptive };

[[nodiscard]] inline DFlashDraftPolicy ParseDFlashDraftPolicy(
    std::string_view value) {
  if (value == "fixed")
    return DFlashDraftPolicy::kFixed;
  if (value.empty() || value == "adaptive")
    return DFlashDraftPolicy::kAdaptive;
  throw std::invalid_argument("DFlash2 draft policy must be fixed or adaptive");
}

[[nodiscard]] inline std::string_view DFlashDraftPolicyName(
    DFlashDraftPolicy policy) {
  return policy == DFlashDraftPolicy::kFixed ? "fixed" : "adaptive";
}

// Select the whole block before drawing any proposals. Sampled decisions use
// private acceptance history and position, preserving RNG consumption on
// replay.
// Full acceptance is censored: probe upward instead of treating the block limit
// as the true stopping point.
class DFlashLengthController {
public:
  static constexpr std::uint32_t kMaxDraftTokens = 7;

  DFlashLengthController(DFlashDraftPolicy policy, std::uint32_t limit,
                         bool q8_target = false)
      : policy_(policy),
        limit_(std::clamp(limit, 1U, kMaxDraftTokens)),
        q8_target_(q8_target) {
    Reset();
  }

  [[nodiscard]] std::uint32_t Choose(
      std::uint32_t budget, std::uint32_t position = 0) const noexcept {
    const auto cap = std::min(budget, limit_);
    if (policy_ == DFlashDraftPolicy::kFixed || cap == 0)
      return cap;
    // Weight reads impose a substantial cost even on a short verification.
    // gfx1151 profiles estimate draft-plus-verification cost at each width.
    // Use that offline estimate, never request timings, and maximize expected
    // emitted tokens (including the target correction) per unit of work.
    // At the cap, full acceptance is still censored: the actual accepted run
    // can be longer than our limit. Probe the wider profitable block instead
    // of imposing an artificial rejection probability (1/8 at limit seven).
    const float probability =
        mean_ == static_cast<float>(limit_) ? 1.0F : mean_ / (mean_ + 1.0F);
    float survival = 1.0F;
    float expected_tokens = 1.0F;
    float best_score = 0.0F;
    std::uint32_t best_length = 1;
    const float context_scale =
        static_cast<float>(position > 2048 ? position - 2048 : 0) / 30720.0F;
    for (std::uint32_t length = 1; length <= cap; ++length) {
      survival *= probability;
      expected_tokens += survival;
      const float cost = q8_target_
                             ? 1.0F + 0.02F * static_cast<float>(length)
                             : kQ4RelativeCost[length - 1] +
                                   context_scale * kQ4ContextCost[length - 1];
      const float score = expected_tokens / cost;
      if (score > best_score) {
        best_score = score;
        best_length = length;
      }
    }
    return best_length;
  }

  /// Drafts of one of several greedy sessions that draft together, `shared`
  /// wide at most; what is verified is planned from the drafts' confidence.
  [[nodiscard]] std::uint32_t JointWidth(std::uint32_t budget,
                                         std::uint32_t shared) const noexcept {
    const auto cap = std::min(budget, limit_);
    return Adaptive() ? std::min(cap, shared) : cap;
  }
  [[nodiscard]] bool Adaptive() const noexcept {
    return policy_ == DFlashDraftPolicy::kAdaptive;
  }
  [[nodiscard]] bool Q8Target() const noexcept { return q8_target_; }

  /// Measured milliseconds of a joint verification of `rows` rows at a mean
  /// position of `context` tokens. The projections step at 8 rows, then at
  /// every group of 16 or 32.
  [[nodiscard]] static float VerifyMs(std::size_t rows, bool q8_target,
                                      float context) noexcept {
    const auto r = static_cast<float>(rows);
    const float attention =
        r * 4.0F * std::max(0.0F, context - 2048.0F) / 30720.0F;
    if (q8_target)
      return attention + (rows <= 8    ? 136.0F
                          : rows <= 16 ? 175.0F
                          : rows <= 32 ? 300.0F
                          : rows <= 48 ? 430.0F
                                       : 560.0F);
    return attention + (rows <= 8    ? 85.0F + 3.0F * r
                        : rows <= 16 ? 105.0F + 2.0F * r
                        : rows <= 32 ? 150.0F + 3.0F * r
                                     : 210.0F + 4.0F * r);
  }

  void Observe(std::size_t accepted, std::size_t drafted) noexcept {
    if (policy_ == DFlashDraftPolicy::kFixed || drafted == 0)
      return;
    drafted = std::min<std::size_t>(drafted, limit_);
    accepted = std::min(accepted, drafted);
    last_full_width_ =
        accepted == drafted ? static_cast<std::uint32_t>(drafted) : 0U;
    // For a geometric accepted run with mean m, censoring at any block width
    // preserves E[accepted - m * rejected] == 0. Weight a completed block by
    // its accepted tokens too; a fixed increment biases short blocks upward
    // and long blocks downward.
    mean_ = accepted == drafted
                ? std::min(mean_ + 0.25F * static_cast<float>(accepted),
                           static_cast<float>(limit_))
                : 0.75F * mean_ + 0.25F * static_cast<float>(accepted);
  }

  void Reset() noexcept {
    mean_ = std::min(3.0F, static_cast<float>(limit_));
    last_full_width_ = 0;
  }
  [[nodiscard]] float State() const noexcept { return mean_; }
  [[nodiscard]] std::uint32_t LastFullWidth() const noexcept {
    return last_full_width_;
  }
  void Restore(float mean, std::uint32_t last_full_width = 0) {
    if (!std::isfinite(mean) || mean < 0.0F ||
        mean > static_cast<float>(limit_) || last_full_width > limit_)
      throw std::invalid_argument("DFlash2 controller state is invalid");
    mean_ = mean;
    last_full_width_ = last_full_width;
  }

private:
  static constexpr std::array<float, kMaxDraftTokens> kQ4RelativeCost{
      1.0F, 1.02F, 1.045F, 1.08F, 1.14F, 1.20F, 1.29F};
  // Extra cost from 2K to 32K for the target's 16 full-attention layers,
  // relative to the roughly 100 ms shallow draft/verification cycle. These
  // cold-KV measurements include the anchor plus 1–7 proposals and preserve
  // the actual row-tile boundaries. Position is deterministic on replay;
  // request timings and sampled proposals never enter the decision.
  static constexpr std::array<float, kMaxDraftTokens> kQ4ContextCost{
      0.11F, 0.14F, 0.21F, 0.23F, 0.25F, 0.31F, 0.35F};
  DFlashDraftPolicy policy_;
  std::uint32_t limit_;
  bool q8_target_;
  float mean_{0.0F};
  std::uint32_t last_full_width_{0};
};

}  // namespace mbufo::speculative

#endif  // MBUFO_MODELS_QWEN_DFLASH_POLICY_HPP_
