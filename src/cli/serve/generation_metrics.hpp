#ifndef MBUFO_SERVER_GENERATION_METRICS_HPP_
#define MBUFO_SERVER_GENERATION_METRICS_HPP_

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <iomanip>
#include <memory>
#include <mutex>
#include <sstream>
#include <vector>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/core/json.hpp"

namespace mbufo::server {

// Process-wide `/metrics` values. Token counters advance per prefill chunk and
// per generated token, so scrapes see work while requests are still running.
namespace detail {
inline std::atomic<std::uint64_t>& DeviceLostTotal() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalPromptTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalGenTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
// Request totals below are added once per request when it finishes.
inline std::atomic<std::uint64_t>& TotalCachedPromptTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<double>& TotalPromptSeconds() {
  static std::atomic<double> seconds{0.0};
  return seconds;
}
inline std::atomic<double>& TotalGenSeconds() {
  static std::atomic<double> seconds{0.0};
  return seconds;
}
inline std::atomic<std::uint64_t>& MaxSequenceTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalDraftRounds() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalDraftTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalDraftAcceptedTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalLookupTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& TotalLookupAcceptedTokens() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<double>& LastPromptSpeed() {
  static std::atomic<double> val{0.0};
  return val;
}
inline std::atomic<double>& LastGenSpeed() {
  static std::atomic<double> val{0.0};
  return val;
}
// Schedulers add their own deltas, so a draining scheduler and its
// replacement can both contribute during a model reload.
inline std::atomic<std::int64_t>& RequestsProcessing() {
  static std::atomic<std::int64_t> count{0};
  return count;
}
inline std::atomic<std::int64_t>& RequestsDeferred() {
  static std::atomic<std::int64_t> count{0};
  return count;
}

// Latency histograms (Prometheus buckets, seconds). Buckets run from 1 ms
// to 1,200 s; observations are cumulative counts per bucket edge.
inline constexpr double kLatencyBuckets[] = {
    0.001, 0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10,
    30,    60,   120,  300, 600,  1200};

struct LatencyHistogram {
  std::atomic<std::uint64_t> buckets[18]{};
  std::atomic<double> sum{0.0};
  std::atomic<std::uint64_t> count{0};
  void Observe(double seconds) {
    const double value = seconds < 0.0 ? 0.0 : seconds;
    count.fetch_add(1, std::memory_order_relaxed);
    double current = sum.load(std::memory_order_relaxed);
    while (!sum.compare_exchange_weak(current, current + value,
                                      std::memory_order_relaxed)) {
    }
    for (std::size_t i = 0; i < 16; ++i)
      if (value <= kLatencyBuckets[i])
        buckets[i].fetch_add(1, std::memory_order_relaxed);
    buckets[16].fetch_add(1, std::memory_order_relaxed);  // +Inf
  }
};

inline LatencyHistogram& QueueSeconds() {
  static LatencyHistogram histogram;
  return histogram;
}
inline LatencyHistogram& FirstTokenSeconds() {
  static LatencyHistogram histogram;
  return histogram;
}
inline LatencyHistogram& InterTokenSeconds() {
  static LatencyHistogram histogram;
  return histogram;
}
inline LatencyHistogram& RequestPrefillSeconds() {
  static LatencyHistogram histogram;
  return histogram;
}
inline LatencyHistogram& RequestDecodeSeconds() {
  static LatencyHistogram histogram;
  return histogram;
}

// Per-request success/failure and cache accounting.
inline std::atomic<std::uint64_t>& RequestSuccessTotal() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& RequestFailureTotal() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& PrefixCacheQueriesTotal() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}
inline std::atomic<std::uint64_t>& PrefixCacheHitsTotal() {
  static std::atomic<std::uint64_t> count{0};
  return count;
}

// Per-session (slot) throughput counters, labelled by slot index. Series
// are created on first use; slot 0 is the first session in the pool, the
// same index `/slots` reports. Sums over slots equal the process totals.
struct SlotCounters {
  std::atomic<std::uint64_t> prompt_tokens{0};
  std::atomic<double> prefill_seconds{0.0};
  std::atomic<std::uint64_t> generated_tokens{0};
  std::atomic<double> decode_seconds{0.0};
};

inline std::vector<std::unique_ptr<SlotCounters>>* SlotTableStorage() {
  static auto* table = new std::vector<std::unique_ptr<SlotCounters>>();
  return table;
}

inline SlotCounters& SlotCountersFor(std::size_t slot) {
  auto* table = SlotTableStorage();
  static std::mutex mutex;
  std::lock_guard lock(mutex);
  if (table->size() <= slot)
    table->resize(slot + 1);
  if (!(*table)[slot])
    (*table)[slot] = std::make_unique<SlotCounters>();
  return *(*table)[slot];
}

inline std::size_t SlotCountersCount() {
  auto* table = SlotTableStorage();
  static std::mutex mutex;
  std::lock_guard lock(mutex);
  return table->size();
}

inline SlotCounters& SlotCountersAt(std::size_t slot) {
  return SlotCountersFor(slot);
}
}  // namespace detail

inline double PrefillTokensPerSecond(
    const TextGenerationBackend::Result& result) {
  return result.prefill_ms > 0.0 ? static_cast<double>(result.prefill_tokens) *
                                       1000.0 / result.prefill_ms
                                 : 0.0;
}

inline void AddSeconds(std::atomic<double>& total, double ms) {
  double current = total.load(std::memory_order_relaxed);
  while (!total.compare_exchange_weak(current, current + ms / 1000.0,
                                      std::memory_order_relaxed)) {
  }
}

/// Records a finished successful request into the latency histograms and
/// the success counter. The scheduler calls this on completion and
/// cancellation paths; requests that end before admission (no queue time)
/// or before a first token are skipped for the matching histogram.
inline void RecordLatencyMetrics(const TextGenerationBackend::Result& result) {
  detail::RequestSuccessTotal().fetch_add(1, std::memory_order_relaxed);
  if (result.queue_ms > 0.0)
    detail::QueueSeconds().Observe(result.queue_ms / 1000.0);
  if (result.ttft_ms > 0.0)
    detail::FirstTokenSeconds().Observe(result.ttft_ms / 1000.0);
  if (result.completion_tokens > 1 && result.mean_inter_token_ms > 0.0)
    detail::InterTokenSeconds().Observe(result.mean_inter_token_ms / 1000.0);
  if (result.prefill_ms > 0.0)
    detail::RequestPrefillSeconds().Observe(result.prefill_ms / 1000.0);
  if (result.decode_ms > 0.0)
    detail::RequestDecodeSeconds().Observe(result.decode_ms / 1000.0);
  detail::PrefixCacheQueriesTotal().fetch_add(1, std::memory_order_relaxed);
  if (result.cached_prompt_tokens > 0)
    detail::PrefixCacheHitsTotal().fetch_add(1, std::memory_order_relaxed);
}

/// Adds one slot's finished-request counters. Called by the scheduler with
/// the session index the request ran on; slot 0 is the first session.
inline void RecordSlotMetrics(std::size_t slot,
                              const TextGenerationBackend::Result& result) {
  auto& counters = detail::SlotCountersFor(slot);
  counters.prompt_tokens.fetch_add(
      result.prefill_tokens == 0
          ? result.prompt_tokens - std::min(result.cached_prompt_tokens,
                                            result.prompt_tokens)
          : result.prefill_tokens,
      std::memory_order_relaxed);
  AddSeconds(counters.prefill_seconds, result.prefill_ms);
  counters.generated_tokens.fetch_add(result.completion_tokens,
                                      std::memory_order_relaxed);
  AddSeconds(counters.decode_seconds, result.decode_ms);
}

/// Adds one finished request to the request totals and speed gauges. The
/// scheduler calls this when a request ends, whether or not its client reads
/// the result; failed requests are not added.
inline void RecordRequestMetrics(const TextGenerationBackend::Result& result) {
  const auto& add_seconds = AddSeconds;
  detail::TotalCachedPromptTokens().fetch_add(
      std::min(result.cached_prompt_tokens, result.prompt_tokens),
      std::memory_order_relaxed);
  add_seconds(detail::TotalPromptSeconds(), result.prefill_ms);
  add_seconds(detail::TotalGenSeconds(), result.decode_ms);
  const std::uint64_t sequence_tokens =
      result.prompt_tokens + result.completion_tokens;
  std::uint64_t max_tokens =
      detail::MaxSequenceTokens().load(std::memory_order_relaxed);
  while (max_tokens < sequence_tokens &&
         !detail::MaxSequenceTokens().compare_exchange_weak(
             max_tokens, sequence_tokens, std::memory_order_relaxed)) {
  }
  detail::TotalDraftRounds().fetch_add(result.draft_rounds,
                                       std::memory_order_relaxed);
  detail::TotalDraftTokens().fetch_add(result.draft_tokens,
                                       std::memory_order_relaxed);
  detail::TotalDraftAcceptedTokens().fetch_add(result.draft_accepted_tokens,
                                               std::memory_order_relaxed);
  detail::TotalLookupTokens().fetch_add(result.lookup_tokens,
                                        std::memory_order_relaxed);
  detail::TotalLookupAcceptedTokens().fetch_add(result.lookup_accepted_tokens,
                                                std::memory_order_relaxed);
  const double prompt_per_second = PrefillTokensPerSecond(result);
  const double tok_per_sec =
      (result.decode_ms > 0.0 && result.completion_tokens > 0)
          ? (static_cast<double>(result.completion_tokens) /
             (result.decode_ms / 1000.0))
          : 0.0;

  if (prompt_per_second > 0.0) {
    detail::LastPromptSpeed().store(prompt_per_second,
                                    std::memory_order_relaxed);
  }
  if (tok_per_sec > 0.0) {
    detail::LastGenSpeed().store(tok_per_sec, std::memory_order_relaxed);
  }
}

inline std::string GenerationLogDetails(
    const TextGenerationBackend::Result& result) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(1)
      << "prompt_tokens=" << result.prompt_tokens
      << " prefill_tokens=" << result.prefill_tokens
      << " generated_tokens=" << result.completion_tokens << " finish="
      << (result.cancelled ? "cancelled"
          : result.finish_reason == TextGenerationBackend::FinishReason::kLength
              ? "length"
          : result.finish_reason ==
                  TextGenerationBackend::FinishReason::kStopSequence
              ? "stop_sequence"
              : "stop")
      << " cache="
      << (result.cache_disk_hit ? "disk"
          : result.cache_hit    ? "memory"
                                : "miss")
      << " cached_tokens=" << result.cached_prompt_tokens
      << " cache_restore_ms=" << result.cache_restore_ms
      << " queue_depth=" << result.queue_depth_at_submit
      << " resident_at_admission=" << result.resident_requests_at_admission
      << " queue_ms=" << result.queue_ms
      << " shared_prefix_wait_ms=" << result.shared_prefix_wait_ms
      << " ttft_ms=" << result.ttft_ms
      << " prefill_tps=" << PrefillTokensPerSecond(result) << " decode_tps="
      << (result.decode_ms > 0
              ? 1000.0 * result.completion_tokens / result.decode_ms
              : 0.0)
      << " batch_width=" << result.physical_execution_width
      << " plan=" << result.execution_plan
      << " draft_accepted=" << result.draft_accepted_tokens
      << " draft_proposed=" << result.draft_tokens
      << " draft_rounds=" << result.draft_rounds;
  if (result.component_cache)
    out << " cache_schema=component-cache-v1 cache_reuse="
        << result.component_cache->reuse
        << " cache_captures=" << result.component_cache->captures
        << " cache_captured_capacity_bytes="
        << result.component_cache->captured_bytes
        << " cache_global_ledger_bytes="
        << result.component_cache->ledger.total_bytes;
  if (result.mixed_step_attempts > 0)
    out << " mixed_attempts=" << result.mixed_step_attempts
        << " mixed_hits=" << result.mixed_step_hits
        << " mixed_refusals=" << result.mixed_step_refusals
        << " mixed_hit_pct="
        << 100.0 * result.mixed_step_hits / result.mixed_step_attempts;
  if (result.max_draft_batch_width > 0)
    out << " draft_batch_max_width=" << result.max_draft_batch_width;
  if (result.draft_tokens > 0)
    out << " acceptance_pct="
        << 100.0 * result.draft_accepted_tokens / result.draft_tokens;
  if (result.lookup_tokens > 0)
    out << " lookup_accepted=" << result.lookup_accepted_tokens
        << " lookup_proposed=" << result.lookup_tokens;
  if (result.ngram_rows > 0)
    out << " ngram_rows=" << result.ngram_rows
        << " ngram_dedup_rows=" << result.ngram_dedup_rows
        << " ngram_cache_hits=" << result.ngram_cache_hits
        << " ngram_disk_reads=" << result.ngram_disk_reads;
  if (result.cache_snapshot_bytes > 0)
    out << " cache_snapshot_bytes=" << result.cache_snapshot_bytes;
  if (result.cache_disk_queued_bytes > 0)
    out << " cache_disk_queued_bytes=" << result.cache_disk_queued_bytes;
  if (!result.cache_hit && !result.cache_miss_reason.empty())
    out << " cache_miss_reason=" << result.cache_miss_reason
        << " common_prefix_tokens=" << result.cache_common_prefix_tokens
        << " nearest_checkpoint_tokens=" << result.cache_checkpoint_tokens;
  return out.str();
}

/// Timed prefill counts work actually executed; usage counts the full prompt.
inline json::Value GenerationTimings(
    const TextGenerationBackend::Result& result) {
  json::Value timings = json::Value::object();
  timings["prompt_n"] = result.prefill_tokens;
  timings["prompt_ms"] = result.prefill_ms;
  timings["prompt_per_token_ms"] =
      result.prefill_tokens > 0
          ? result.prefill_ms / static_cast<double>(result.prefill_tokens)
          : 0.0;
  timings["prompt_per_second"] = PrefillTokensPerSecond(result);
  timings["predicted_n"] = result.completion_tokens;
  timings["predicted_ms"] = result.decode_ms;
  timings["predicted_per_token_ms"] =
      result.completion_tokens > 0
          ? result.decode_ms / static_cast<double>(result.completion_tokens)
          : 0.0;
  timings["predicted_per_second"] =
      result.decode_ms > 0.0 ? static_cast<double>(result.completion_tokens) *
                                   1000.0 / result.decode_ms
                             : 0.0;
  timings["cache_n"] = result.cached_prompt_tokens;
  timings["cache_restore_ms"] = result.cache_restore_ms;
  timings["cache_snapshot_ms"] = result.cache_snapshot_ms;
  timings["cache_disk_enqueue_ms"] = result.cache_disk_enqueue_ms;
  timings["draft_rounds"] = result.draft_rounds;
  timings["draft_n"] = result.draft_tokens;
  timings["draft_n_accepted"] = result.draft_accepted_tokens;
  if (result.component_cache)
    timings["component_cache"] = ComponentCacheJson(*result.component_cache);
  if (result.lookup_tokens > 0) {
    timings["lookup_n"] = result.lookup_tokens;
    timings["lookup_n_accepted"] = result.lookup_accepted_tokens;
  }
  return timings;
}

/// llama-server `prompt_progress` object for streamed `return_progress`.
inline json::Value PromptProgressJson(
    const TextGenerationBackend::PromptProgress& progress) {
  json::Value value = json::Value::object();
  value["total"] = progress.total;
  value["cache"] = progress.cache;
  value["processed"] = progress.processed;
  value["time_ms"] = progress.time_ms;
  return value;
}

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_GENERATION_METRICS_HPP_
