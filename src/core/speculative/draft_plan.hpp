#ifndef MBUFO_CORE_SPECULATIVE_DRAFT_PLAN_HPP_
#define MBUFO_CORE_SPECULATIVE_DRAFT_PLAN_HPP_

#include <algorithm>
#include <cstddef>
#include <functional>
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

}  // namespace mbufo::speculative

#endif  // MBUFO_CORE_SPECULATIVE_DRAFT_PLAN_HPP_