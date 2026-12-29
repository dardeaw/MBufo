#ifndef MBUFO_CORE_SPECULATIVE_DRAFT_PLAN_HPP_
#define MBUFO_CORE_SPECULATIVE_DRAFT_PLAN_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace mbufo::speculative {

/// How many of each session's drafts a joint verification should take: those
/// most likely to be accepted, as many as give the most expected tokens per
/// millisecond. reach[i][d] is the chance that drafts 0..d of session i are all
/// accepted (never rising with d), so what is kept is a prefix. `fixed` further
/// drafts are verified in any case. verify_ms(rows) is the measured cost of a
/// verification of `rows` rows (each session's anchor included), at most
/// `max_rows`.
template<typename VerifyMs>
[[nodiscard]] std::vector<std::size_t> PlanDrafts(
    std::span<const std::vector<float>> reach, std::size_t fixed,
    std::size_t max_rows, VerifyMs&& verify_ms) {
  std::vector<std::pair<float, std::size_t>> order;
  for (std::size_t i = 0; i < reach.size(); ++i)
    for (const float p : reach[i])
      order.emplace_back(p, i);
  std::ranges::stable_sort(order, std::ranges::greater{},
                           &std::pair<float, std::size_t>::first);
  const std::size_t base = reach.size() + fixed;
  order.resize(std::min(order.size(), max_rows - std::min(max_rows, base)));
  float tokens = static_cast<float>(base);
  float best = tokens / verify_ms(base);
  std::size_t count = 0;
  for (std::size_t n = 1; n <= order.size(); ++n) {
    tokens += order[n - 1].first;
    const float rate = tokens / verify_ms(base + n);
    if (rate > best) {
      best = rate;
      count = n;
    }
  }
  std::vector<std::size_t> keep(reach.size(), 0);
  for (std::size_t n = 0; n < count; ++n)
    ++keep[order[n].second];
  return keep;
}

/// Joint draft planner that also accounts for per-round drafting cost.
/// `limits[i]` caps session i's kept drafts (clamped to `reach[i].size()`).
/// When `fixed_drafted != 0`, draft cost is already paid for `fixed_drafted`
/// lanes (second plan after drafting); when `fixed_drafted == 0`, each lane
/// promoted from 0 to >= 1 draft adds one lane to `draft_ms(drafting)`.
template<typename ReachSpan, typename VerifyMs, typename DraftMs>
[[nodiscard]] std::vector<std::size_t> PlanDraftsWithDraftCost(
    std::span<const ReachSpan> reach, std::span<const std::uint32_t> limits,
    std::size_t fixed_drafted, std::size_t max_rows, VerifyMs&& verify_ms,
    DraftMs&& draft_ms) {
  const std::size_t n = reach.size();
  std::vector<std::size_t> best_keep(n, 0);
  if (n == 0)
    return best_keep;
  std::vector<std::size_t> length(n, 0);
  std::size_t rows = n;
  std::size_t drafting = 0;
  double tokens = static_cast<double>(n);
  const auto cost = [&](std::size_t r, std::size_t d) {
    const double v = static_cast<double>(verify_ms(r));
    const double dr = static_cast<double>(draft_ms(d));
    return std::max(v + dr, 1e-6);
  };
  double best = tokens / cost(rows, fixed_drafted);
  while (rows < max_rows) {
    std::size_t pick = n;
    double gain = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
      const std::size_t cap = std::min<std::size_t>(
          i < limits.size() ? limits[i] : reach[i].size(), reach[i].size());
      if (length[i] < cap) {
        const double p =
            std::clamp(static_cast<double>(reach[i][length[i]]), 0.0, 1.0);
        if (p > gain) {
          pick = i;
          gain = p;
        }
      }
    }
    if (pick == n)
      break;
    if (length[pick]++ == 0)
      ++drafting;
    ++rows;
    tokens += gain;
    const std::size_t charged = fixed_drafted != 0 ? fixed_drafted : drafting;
    const double rate = tokens / cost(rows, charged);
    if (rate > best) {
      best = rate;
      best_keep = length;
    }
  }
  return best_keep;
}

/// Censored per-step acceptance and drafter-calibration model.
/// Tracks decayed `(reached, accepted)` counts per draft offset `k` so short
/// drafts never corrupt estimates for deeper positions, plus a live calibration
/// ratio comparing actual accepted drafts against drafter-predicted reach.
class MeasuredAcceptModel {
public:
  static constexpr std::size_t kMaxSteps = 16;

  explicit MeasuredAcceptModel(double decay = 0.90,
                               double prior_step_accept = 0.50,
                               double prior_weight = 2.0) noexcept
      : decay_(std::clamp(decay, 0.50, 0.995)),
        prior_step_accept_(std::clamp(prior_step_accept, 0.0, 1.0)),
        prior_weight_(std::max(prior_weight, 0.1)) {
    Reset();
  }

  void Reset() noexcept {
    reached_.fill(prior_weight_);
    accepted_.fill(prior_weight_ * prior_step_accept_);
    pred_ema_ = 0.0;
    acc_ema_ = 0.0;
    rounds_ = 0;
  }

  /// Updates censored per-step survival estimates from one verified round.
  void Observe(std::size_t drafted, std::size_t accepted) noexcept {
    const std::size_t limit = std::min(drafted, kMaxSteps);
    const std::size_t acc = std::min(accepted, limit);
    for (std::size_t k = 0; k < limit; ++k) {
      if (k < acc) {
        reached_[k] = decay_ * reached_[k] + 1.0;
        accepted_[k] = decay_ * accepted_[k] + 1.0;
      } else if (k == acc && acc < drafted) {
        reached_[k] = decay_ * reached_[k] + 1.0;
        accepted_[k] = decay_ * accepted_[k];
      } else {
        break;  // later positions were not reached (censored)
      }
    }
  }

  /// Updates both per-step survival and the drafter probability calibration
  /// ratio comparing actual accepted count with expected sum of `predicted`.
  void ObservePredicted(std::span<const float> predicted_reach,
                        std::size_t accepted) noexcept {
    Observe(predicted_reach.size(), accepted);
    if (predicted_reach.empty())
      return;
    double pred_expected = 0.0;
    for (const float p : predicted_reach)
      pred_expected += std::clamp(static_cast<double>(p), 0.0, 1.0);
    const double acc = static_cast<double>(
        std::min<std::size_t>(accepted, predicted_reach.size()));
    pred_ema_ = decay_ * pred_ema_ + pred_expected;
    acc_ema_ = decay_ * acc_ema_ + acc;
    ++rounds_;
  }

  [[nodiscard]] double StepAccept(std::size_t k) const noexcept {
    if (k >= kMaxSteps)
      return 0.0;
    const double r = reached_[k];
    return r > 0.0 ? std::clamp(accepted_[k] / r, 0.0, 1.0) : 0.0;
  }

  /// Multiplicative correction for drafter conditional probabilities.
  /// Stays neutral (1.0) until enough rounds have been observed.
  [[nodiscard]] double CalibrationRatio() const noexcept {
    if (rounds_ < 4 || pred_ema_ < 0.5)
      return 1.0;
    return std::clamp(acc_ema_ / pred_ema_, 0.25, 1.50);
  }

  [[nodiscard]] std::uint64_t CalibrationRounds() const noexcept {
    return rounds_;
  }

  /// Writes monotone non-increasing cumulative survival probabilities.
  void FillReach(std::span<float> out) const noexcept {
    double cum = 1.0;
    for (std::size_t k = 0; k < out.size(); ++k) {
      cum *= StepAccept(k);
      out[k] = static_cast<float>(cum);
    }
  }

  /// Scales each conditional step of `predicted` by `CalibrationRatio()` and
  /// writes the resulting monotone non-increasing cumulative reach chain.
  void CalibrateReach(std::span<const float> predicted,
                      std::span<float> out) const noexcept {
    const std::size_t count = std::min(predicted.size(), out.size());
    const double ratio = CalibrationRatio();
    double prev_pred = 1.0;
    double cum = 1.0;
    for (std::size_t k = 0; k < count; ++k) {
      const double cur_pred =
          std::min(prev_pred, std::clamp(static_cast<double>(predicted[k]),
                                         0.0, 1.0));
      const double cond =
          prev_pred > 1e-6 ? std::clamp(cur_pred / prev_pred, 0.0, 1.0) : 0.0;
      const double adj = std::clamp(cond * ratio, 0.0, 1.0);
      cum *= adj;
      out[k] = static_cast<float>(cum);
      prev_pred = cur_pred;
    }
    for (std::size_t k = count; k < out.size(); ++k)
      out[k] = 0.0F;
  }

private:
  double decay_{0.90};
  double prior_step_accept_{0.50};
  double prior_weight_{2.0};
  std::array<double, kMaxSteps> reached_{};
  std::array<double, kMaxSteps> accepted_{};
  double pred_ema_{0.0};
  double acc_ema_{0.0};
  std::uint64_t rounds_{0};
};

/// Lightweight online calibrator for verification pass and draft latency.
/// Tracks a smoothed ratio `measured_ms / prior_ms` per execution regime
/// (`rows <= 8` narrow vs `rows > 8` wide, plus draft latency) so cost
/// estimates remain strictly monotone in `rows` with zero bucket cliffs while
/// adapting to actual hardware, quantization, and KV layout.
class PassCostCalibrator {
public:
  static constexpr std::size_t kVerifyRegimes = 2;  // 0: <= 8 rows, 1: > 8 rows

  explicit PassCostCalibrator(double alpha = 0.25) noexcept
      : alpha_(std::clamp(alpha, 0.05, 0.60)) {}

  void Reset() noexcept {
    verify_ratio_.fill(1.0);
    verify_count_.fill(0);
    draft_ratio_ = 1.0;
    draft_count_ = 0;
  }

  void ObserveVerifyMs(std::size_t rows, double ms,
                       double prior_ms = 0.0) noexcept {
    if (rows == 0 || !std::isfinite(ms) || ms <= 0.0)
      return;
    const std::size_t r = rows <= 8 ? 0 : 1;
    if (std::isfinite(prior_ms) && prior_ms > 0.0) {
      UpdateRatio(verify_ratio_[r], verify_count_[r], ms / prior_ms);
    } else {
      UpdateRatio(verify_ratio_[r], verify_count_[r], 1.0);
    }
  }

  void ObserveDraftMs(std::size_t lanes, double ms,
                      double prior_ms = 0.0) noexcept {
    if (lanes == 0 || !std::isfinite(ms) || ms <= 0.0)
      return;
    if (std::isfinite(prior_ms) && prior_ms > 0.0)
      UpdateRatio(draft_ratio_, draft_count_, ms / prior_ms);
  }

  [[nodiscard]] double EstimateVerifyMs(std::size_t rows,
                                        double prior_ms) const noexcept {
    if (rows == 0 || prior_ms <= 0.0)
      return prior_ms;
    const std::size_t r = rows <= 8 ? 0 : 1;
    return prior_ms * BlendRatio(verify_ratio_[r], verify_count_[r]);
  }

  [[nodiscard]] double EstimateDraftMs(std::size_t lanes,
                                       double prior_ms) const noexcept {
    if (lanes == 0 || prior_ms <= 0.0)
      return 0.0;
    return prior_ms * BlendRatio(draft_ratio_, draft_count_);
  }

  [[nodiscard]] std::uint32_t VerifySamples(std::size_t rows) const noexcept {
    return rows == 0 ? 0U : verify_count_[rows <= 8 ? 0 : 1];
  }

  [[nodiscard]] std::uint32_t DraftSamples(std::size_t lanes) const noexcept {
    return lanes == 0 ? 0U : draft_count_;
  }

private:
  void UpdateRatio(double& ema, std::uint32_t& count,
                   double raw_ratio) const noexcept {
    // Reject extreme transient spikes once warmed up so OS pauses do not skew
    // planning decisions.
    if (count >= 4 && raw_ratio > ema * 3.0)
      return;
    const double ratio = std::clamp(raw_ratio, 0.25, 4.0);
    ema = count == 0 ? ratio : (1.0 - alpha_) * ema + alpha_ * ratio;
    if (count < UINT32_MAX)
      ++count;
  }

  static double BlendRatio(double ema, std::uint32_t count) noexcept {
    if (count == 0)
      return 1.0;
    const double w = std::min(static_cast<double>(count) / 4.0, 1.0);
    return w * ema + (1.0 - w) * 1.0;
  }

  double alpha_{0.25};
  std::array<double, kVerifyRegimes> verify_ratio_{1.0, 1.0};
  std::array<std::uint32_t, kVerifyRegimes> verify_count_{};
  double draft_ratio_{1.0};
  std::uint32_t draft_count_{0};
};

}  // namespace mbufo::speculative

#endif  // MBUFO_CORE_SPECULATIVE_DRAFT_PLAN_HPP_
