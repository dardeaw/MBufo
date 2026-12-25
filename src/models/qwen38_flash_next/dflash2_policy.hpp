// Adaptive DFlash2 verification width (host only).
//
// A cycle proposes up to seven tokens in one drafter pass (a fixed cost, about
// a tenth of a decode step), then verifies the anchor plus the first W of
// them in one target pass whose cost grows with W. The width maximises the
// expected emitted tokens per cost (ChooseDflash2Width), or the session's
// long-run rate (ChooseDflash2WidthAtRate; the model's choice,
// Dflash2PolicyTable::long_run_rate): the drafter's probability of its top
// candidate at each position, mapped through an acceptance calibration that
// keeps learning from the outcomes, gives the chance that a prefix survives.
// The costs are the model's fixed table (ModelTraits::dflash2_policy), never
// request timings, so a seeded sampled request replays the same widths
// (MtpLengthController's rule). None of this
// changes a greedy token: verification is exact. A sampled width must also
// leave the distribution exact: whether a draft is verified may depend only
// on what was known before it was drawn (the earlier drafts and its
// position's distribution). Choosing by the drawn token's own probability,
// or looking past a draft at later positions (whose distributions follow
// from it), favours the drafter's likely tokens (exact enumeration: up to 5%
// total variation on a three-token toy), so sampled widths stop at the first
// width that does not pay.
#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

#include "src/models/qwen38_flash_next/dflash2.hpp"
#include "src/models/qwen38_flash_next/config.hpp"

namespace mbufo::models::qwen38_flash_next {

/// P(accepted | the drafter's probability), as running counts that start
/// from a measured prior. Tenths below 0.9, then bins by how close to 1.
/// MBUFO_D2_FORCE_WIDTH=n verifies exactly min(n, drafted) drafts per session
/// (0 = plain decoding after drafting). Calibration only: it bypasses the cost
/// model so a width/occupancy sweep measures the real cycle costs.
[[nodiscard]] inline int Dflash2ForcedWidth() noexcept {
  static const int forced = [] {
    const char* e = std::getenv("MBUFO_D2_FORCE_WIDTH");
    return e != nullptr && e[0] != '\0' ? std::atoi(e) : -1;
  }();
  return forced;
}

struct Dflash2PolicyTable {
  std::array<double, 9> one;
  std::array<double, 9> base;
  std::array<double, 3> slope;
  double draft;
  double draft_per_session;
  std::array<double, 14> greedy_prior;
  std::array<double, 14> sampled_prior;
  bool long_run_rate = false;
  /// Batches past eight rows: a step, then their own per-row slope (0: the
  /// batch slope holds at any width).
  double wide_step = 0;
  double wide_slope = 0;
};

inline const Dflash2PolicyTable& Dflash2PolicyForConfig(const Config& c) noexcept {
  static constexpr Dflash2PolicyTable kQwen4Policy{
      .one = {0.0, 17.52, 20.46, 23.37, 26.10, 28.74, 31.19, 34.11, 37.99},
      .base = {0.0, 17.52, 24.6, 27.5, 30.5, 33.7, 36.9, 40.2, 43.4},
      .slope = {2.55, 2.55, 2.55},
      .draft = 1.80,
      .draft_per_session = 0.49,
      .greedy_prior = {0.05, 0.08, 0.08, 0.21, 0.26, 0.35, 0.46, 0.55, 0.66,
                       0.80, 0.84, 0.92, 0.97, 0.994},
      .sampled_prior = {0.03, 0.03, 0.03, 0.08, 0.18, 0.27, 0.30, 0.34, 0.34,
                        0.34, 0.45, 0.55, 0.65, 0.79},
      .long_run_rate = true,
      .wide_step = 2.0,
      .wide_slope = 3.05,
  };
  static constexpr Dflash2PolicyTable kFlashNextPolicy{
      .one = {0.0, 31.6, 37.0, 41.7, 45.9, 50.0, 53.5, 58.3, 63.0},
      .base = {0.0, 31.6, 46.8, 53.4, 65.0, 76.7, 85.6, 94.5, 95.5},
      .slope = {4.8, 4.5, 4.15},
      .draft = 2.2,
      .draft_per_session = 0.6,
      .greedy_prior = {0.10, 0.34, 0.19, 0.30, 0.39, 0.50, 0.54, 0.62, 0.71,
                       0.85, 0.89, 0.93, 0.96, 0.99},
      .sampled_prior = {0.26, 0.26, 0.38, 0.43, 0.47, 0.49, 0.55, 0.60, 0.64,
                        0.68, 0.69, 0.70, 0.80, 0.96},
      .long_run_rate = false,
  };
  return c.hidden_size == 2048 ? kQwen4Policy : kFlashNextPolicy;
}

class Dflash2Calibration {
public:
  static constexpr std::size_t kBins = 14;
  /// The model's measured priors (Dflash2PolicyTable): greedy or sampled.
  /// Sampled positions are binned by their top candidate's probability.
  Dflash2Calibration(const Dflash2PolicyTable& table, bool sampled)
      : Dflash2Calibration(sampled ? table.sampled_prior : table.greedy_prior) {
  }
  explicit Dflash2Calibration(const std::array<double, kBins>& prior) {
    for (std::size_t b = 0; b < kBins; ++b) {
      seen_[b] = kPriorWeight;
      hit_[b] = kPriorWeight * prior[b];
    }
  }
  [[nodiscard]] double Estimate(float p) const {
    const std::size_t b = Bin(p);
    return hit_[b] / seen_[b];
  }
  void Observe(float p, bool accepted) {
    const std::size_t b = Bin(p);
    seen_[b] += 1;
    hit_[b] += accepted ? 1 : 0;
    if (seen_[b] > kWindow) {  // forget slowly
      seen_[b] *= 0.5;
      hit_[b] *= 0.5;
    }
  }

private:
  static constexpr double kPriorWeight = 16, kWindow = 1024;
  static std::size_t Bin(float p) {
    if (p != p)  // NaN: the lowest bin
      p = 0.f;
    if (p < 0.9f)
      return static_cast<std::size_t>(std::clamp(p * 10.f, 0.f, 8.f));
    constexpr std::array<float, 4> edge{0.95f, 0.98f, 0.99f, 0.998f};
    std::size_t b = 9;
    for (const float e : edge)
      b += p >= e ? 1 : 0;
    return b;
  }
  std::array<double, kBins> seen_{}, hit_{};
};

/// Cycle costs in milliseconds: the model's table (Dflash2PolicyTable), a
/// verification pass over `rows` rows of `sessions` sessions and the
/// drafter's pass over the sessions' blocks. Context costs little (GDN layers
/// and sparse attention): at 30K tokens one session's pass takes about 1 ms
/// more at any width, four sessions' a few ms (Flash-Next's term, every
/// model's).
class Dflash2Costs {
public:
  static constexpr int kMaxRows = 64;
  explicit Dflash2Costs(const Dflash2PolicyTable& table) : t_(&table) {}
  [[nodiscard]] double Verify(int rows, std::uint32_t context = 0,
                              int sessions = 1) const {
    sessions = std::clamp(sessions, 1, 8);
    rows = std::max(rows, sessions);
    double ms;
    if (sessions == 1 && rows <= 8) {
      ms = t_->one[rows];  // one session: measured per width
    } else {
      // sessions x one row, then the per-row slope of a batch
      const double slope = t_->slope[sessions <= 3 ? 0 : sessions == 4 ? 1 : 2];
      const int narrow = t_->wide_slope > 0 ? std::min(rows, 8) : rows;
      ms = t_->base[sessions] + slope * (narrow - sessions);
      if (rows > narrow)
        ms += t_->wide_step + t_->wide_slope * (rows - narrow);
    }
    const double k = std::min<double>(context, 262144) / 4096.0;
    ms += k * (0.1 * sessions + 0.02 * (rows - sessions));
    return ms;
  }
  [[nodiscard]] double Draft(int sessions) const {
    return t_->draft + t_->draft_per_session * (std::max(sessions, 1) - 1);
  }
  /// Whether a session's width maximises its long-run rate.
  [[nodiscard]] bool long_run_rate() const { return t_->long_run_rate; }

private:
  const Dflash2PolicyTable* t_;
};

/// P(accepted) of an MTP draft from its top candidate's probability among the
/// head's candidates, measured for greedy requests drafting together.
[[nodiscard]] inline const std::array<double, Dflash2Calibration::kBins>&
MtpDraftPrior(const Config& c) noexcept {
  static constexpr std::array<double, Dflash2Calibration::kBins> kQwen4{
      0.05, 0.14, 0.29, 0.45, 0.55, 0.56, 0.61,
      0.70, 0.80, 0.86, 0.92, 0.95, 0.97, 0.99};
  static constexpr std::array<double, Dflash2Calibration::kBins> kFlashNext{
      0.05, 0.05, 0.15, 0.15, 0.33, 0.55, 0.64,
      0.61, 0.66, 0.75, 0.82, 0.88, 0.93, 0.98};
  return c.hidden_size == 2048 ? kQwen4 : kFlashNext;
}

/// The number of a sampled request's drafts to verify in a batch of `sessions`
/// requests: up to the first whose chance to survive does not pay for its row
/// at the batch's rate.
[[nodiscard]] inline int ChooseDflash2SampledBatchWidth(
    const float* p, int n, const Dflash2Calibration& cal,
    const Dflash2Costs& costs, std::uint32_t context, int sessions) {
  const int rows = 2 * sessions;
  const double base = costs.Verify(rows, context, sessions);
  const double price = 1.7 * sessions / (costs.Draft(sessions) + base) *
                       (costs.Verify(rows + 8, context, sessions) - base) / 8;
  double survive = 1;
  for (int w = 0; w < n; ++w) {
    survive *= cal.Estimate(p[w]);
    if (survive < price)
      return w;
  }
  return n;
}

/// The number of drafts (0 .. n) to verify after drafting n, given each
/// position's top-candidate probability: argmax over W of E[emitted] / cost,
/// with E = 1 + the survival of each prefix and cost = the drafting already
/// spent + Verify(W + 1). Without `lookahead` (sampled drafts) the first W
/// whose successor does not raise the rate ends the search, so draft W + 1
/// is kept or dropped by p[0..W] alone.
[[nodiscard]] inline int ChooseDflash2Width(const float* p, int n,
                                            const Dflash2Calibration& cal,
                                            const Dflash2Costs& costs,
                                            std::uint32_t context,
                                            double draft_ms, bool lookahead) {
  double survive = 1, expect = 1;
  int best = 0;
  double best_rate = 1 / (draft_ms + costs.Verify(1, context));
  for (int w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    expect += survive;
    const double rate = expect / (draft_ms + costs.Verify(w + 1, context));
    if (rate > best_rate) {
      best_rate = rate;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// A running estimate of a session's long-run rate (emitted tokens per
/// modeled millisecond): an exponential average over its past cycles of their
/// emitted tokens over the cost table's price of the cycle. Never request
/// timings: a seeded sampled request replays the same widths.
class Dflash2Rate {
public:
  explicit Dflash2Rate(const Dflash2Costs& costs)
      : costs_(costs), rate_(2.0 / (costs.Draft(1) + costs.Verify(2))) {}
  [[nodiscard]] double rate() const { return rate_; }
  void Observe(std::uint32_t emitted, std::uint32_t verified,
               std::uint32_t context) {
    const double ms = costs_.Draft(1) +
                      costs_.Verify(1 + static_cast<int>(verified), context);
    rate_ += kAlpha * (static_cast<double>(emitted) / ms - rate_);
  }

private:
  static constexpr double kAlpha = 0.05;
  Dflash2Costs costs_;
  double rate_;
};

/// The number of drafts (0 .. n) to verify that maximises E[emitted] - rate x
/// cost, `rate` the session's long-run rate (Dflash2Rate): draft w pays when
/// the chance that it survives exceeds rate x its row's price. This
/// maximises the long-run rate (Dinkelbach's rule); ChooseDflash2Width's
/// per-cycle ratio verifies too much in weak cycles and too little in strong
/// ones. Without `lookahead` (sampled drafts) the first draft that does not
/// pay ends the search.
[[nodiscard]] inline int ChooseDflash2WidthAtRate(const float* p, int n,
                                                  const Dflash2Calibration& cal,
                                                  const Dflash2Costs& costs,
                                                  std::uint32_t context,
                                                  double rate, bool lookahead) {
  double survive = 1, gain = 0, best_gain = 0;
  int best = 0;
  for (int w = 1; w <= n; ++w) {
    survive *= cal.Estimate(p[w - 1]);
    gain += survive -
            rate * (costs.Verify(w + 1, context) - costs.Verify(w, context));
    if (gain > best_gain) {
      best_gain = gain;
      best = w;
    } else if (!lookahead) {
      break;
    }
  }
  return best;
}

/// A session's width when it verifies alone (or as a sampled session of a
/// batch): the model's rule (Dflash2Costs::long_run_rate).
[[nodiscard]] inline int ChooseDflash2SessionWidth(
    const float* p, int n, const Dflash2Calibration& cal,
    const Dflash2Costs& costs, const Dflash2Rate& rate, std::uint32_t context,
    bool lookahead) {
  return costs.long_run_rate()
             ? ChooseDflash2WidthAtRate(p, n, cal, costs, context, rate.rate(),
                                        lookahead)
             : ChooseDflash2Width(p, n, cal, costs, context, costs.Draft(1),
                                  lookahead);
}

/// Widths of a batched cycle (several sessions in one verification pass):
/// rows go one at a time to the session whose next draft is the most likely
/// to survive, and the row count that maximises E[emitted] / (draft +
/// Verify(rows)) is kept. `fixed_rows` rows of `fixed_sessions` other
/// sessions share the pass (each counted as one emitted token). Without
/// `lookahead` (a sampled session takes part) the first row that does not
/// raise the rate ends the search, as in ChooseDflash2Width.
inline void ChooseDflash2BatchWidths(int sessions, const float* const* p,
                                     const int* n,
                                     const Dflash2Calibration* const* cal,
                                     const Dflash2Costs& costs,
                                     std::uint32_t context, double draft_ms,
                                     bool lookahead, int* w, int fixed_rows = 0,
                                     int fixed_sessions = 0) {
  const int all = sessions + fixed_sessions;
  std::array<double, 8> survive{};
  std::array<int, 8> at{};
  std::array<int, Dflash2Costs::kMaxRows + 1> order{};
  for (int i = 0; i < sessions; ++i) {
    survive[i] = 1;
    w[i] = 0;
  }
  int rows = sessions + fixed_rows;
  double expect = sessions + fixed_rows;
  double best_rate = expect / (draft_ms + costs.Verify(rows, context, all));
  int best_rows = rows;
  while (rows < Dflash2Costs::kMaxRows) {
    int pick = -1;
    double gain = 0;
    for (int i = 0; i < sessions; ++i) {
      if (at[i] >= n[i])
        continue;
      const double g = survive[i] * cal[i]->Estimate(p[i][at[i]]);
      if (pick < 0 || g > gain) {
        pick = i;
        gain = g;
      }
    }
    if (pick < 0)
      break;
    survive[pick] *= cal[pick]->Estimate(p[pick][at[pick]]);
    ++at[pick];
    order[rows] = pick;
    ++rows;
    expect += gain;
    const double rate = expect / (draft_ms + costs.Verify(rows, context, all));
    if (rate > best_rate) {
      best_rate = rate;
      best_rows = rows;
    } else if (!lookahead) {
      break;
    }
  }
  for (int r = sessions + fixed_rows; r < best_rows; ++r)
    ++w[order[r]];
}

/// Fits a DFlash2 block to a grammar (tool calls, JSON): the target only
/// emits tokens the grammar admits, so a refused draft is a certain
/// rejection. `grammar` (Allows(token), Accept(token)) is in its state after
/// the anchor. Each position's proposal becomes the drafter's candidates the
/// grammar admits, renormalized; the block ends before a position that admits
/// none.
///
/// Greedy: a refused draft becomes the most likely admitted candidate, and
/// each draft's confidence is its share of the admitted mass (what the width
/// policy prices). The later drafts keep their picks; the target verifies
/// every one.
/// Sampled: a draft the grammar admits stays (its proposal is the admitted
/// mass, renormalized). A refused draft is redrawn from that proposal with an
/// independent uniform, and the block ends after it: the drafter chose the
/// later positions after the refused candidate. The draft then follows the
/// renormalized proposal exactly, and the block ends with probability equal
/// to the refused mass, whichever draft is drawn: widths stay a stopping
/// rule. A draft's top probability, which the width uses, is the
/// renormalized proposal's, known before the draw.
template<typename Grammar>
void FitDflash2Block(Dflash2::Request& rq, Grammar& grammar) {
  constexpr std::uint32_t kUnits = 1U << 24;
  for (int j = 0; j < rq.n; ++j) {
    const auto& ids = rq.ids[j];
    auto& mass = rq.mass[j];
    std::array<bool, Dflash2::kTopK> admitted{};
    std::uint64_t kept = 0;
    bool refused = false;
    int drawn = -1;
    // Most likely candidates first. Greedy only prices its drafts: once its
    // draft is admitted and the checked candidates hold 63/64 of the mass,
    // the rest count as admitted, unchecked and never drafted (a lazy grammar
    // that admits everything costs one check). A refused draft checks them
    // all: its replacement must be one the grammar admits.
    std::array<int, Dflash2::kTopK> order{};
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      order[c] = c;
      if (ids[c] == rq.tokens[j] && drawn < 0)
        drawn = c;
    }
    std::stable_sort(order.begin(), order.end(),
                     [&](int a, int b) { return mass[a] > mass[b]; });
    std::uint64_t checked = 0;
    bool drawn_checked = false;
    for (const int c : order) {
      if (mass[c] == 0)
        break;
      if (!rq.sampled && drawn_checked && checked >= kUnits - kUnits / 64) {
        admitted[c] = true;
      } else {
        admitted[c] = grammar.Allows(ids[c]);
        checked += mass[c];
        drawn_checked = drawn_checked || (c == drawn && admitted[c]);
      }
      if (admitted[c])
        kept += mass[c];
      else
        refused = true;
    }
    const bool drawn_admitted =
        drawn >= 0 ? admitted[drawn] ||
                         (mass[drawn] == 0 && grammar.Allows(rq.tokens[j]))
                   : grammar.Allows(rq.tokens[j]);
    if (!refused && drawn_admitted) {
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    if (kept == 0) {
      rq.n = j;
      return;
    }
    // the admitted mass as a proposal: the kernel's rule (floored shares,
    // the remainder to the best candidate)
    std::array<std::uint32_t, Dflash2::kTopK> share{};
    std::uint32_t total = 0;
    int best = -1;
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      if (!admitted[c])
        continue;
      share[c] =
          static_cast<std::uint32_t>(std::uint64_t{mass[c]} * kUnits / kept);
      total += share[c];
      if (best < 0 || mass[c] > mass[best])
        best = c;
    }
    share[best] += kUnits - total;
    const float top =
        static_cast<float>(*std::max_element(share.begin(), share.end())) /
        static_cast<float>(kUnits);
    if (!rq.sampled) {
      const int pick = drawn_admitted && drawn >= 0 ? drawn : best;
      if (!drawn_admitted)
        rq.tokens[j] = ids[pick];
      rq.confidence[j] = rq.top[j] =
          static_cast<float>(share[pick]) / static_cast<float>(kUnits);
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    mass = share;
    rq.top[j] = top;
    if (drawn_admitted && drawn >= 0) {
      rq.confidence[j] =
          static_cast<float>(share[drawn]) / static_cast<float>(kUnits);
      grammar.Accept(rq.tokens[j]);
      continue;
    }
    const std::uint32_t draw = std::min(
        static_cast<std::uint32_t>(rq.redraw[j] * static_cast<float>(kUnits)),
        kUnits - 1);
    std::uint32_t run = 0;
    int pick = best;
    for (int c = 0; c < Dflash2::kTopK; ++c) {
      run += share[c];
      if (draw < run) {
        pick = c;
        break;
      }
    }
    rq.tokens[j] = ids[pick];
    rq.confidence[j] =
        static_cast<float>(share[pick]) / static_cast<float>(kUnits);
    rq.n = j + 1;
    return;
  }
}

}  // namespace mbufo::models::qwen38_flash_next
