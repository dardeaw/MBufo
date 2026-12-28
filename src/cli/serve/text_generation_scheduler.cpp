#include "src/cli/serve/text_generation_scheduler.hpp"

#include "src/core/admission_queue.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

#include "src/cli/serve/generation_metrics.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/core/engine/runtime_config.hpp"

namespace mbufo::server {

// MBUFO_MIXED_TRACE=1 prints one stderr line per merged prefill+decode step,
// so a deployment can verify that merging fires.
static bool MixedTraceEnabled() {
  static const bool enabled = [] {
    const char* e = std::getenv("MBUFO_MIXED_TRACE");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
  }();
  return enabled;
}

namespace {

constexpr std::size_t kDecodeProgressInterval = 50;
constexpr std::size_t kNoSession = std::numeric_limits<std::size_t>::max();

// Prefill step size when only other prefills are waiting (no decoder is runnable). Configured via RuntimeConfig (MBUFO_PEER_PREFILL_TOKENS).
inline std::size_t PeerPrefillTokens() {
  return core::engine::ProcessRuntimeConfig().scheduler.peer_prefill_tokens;
}

struct OutputBudget {
  explicit OutputBudget(std::size_t byte_limit) : limit(byte_limit) {}

  [[nodiscard]] bool TryReserve(std::size_t bytes) noexcept {
    std::size_t current = buffered_bytes.load(std::memory_order_relaxed);
    while (current <= limit && bytes <= limit - current) {
      const std::size_t updated = current + bytes;
      if (buffered_bytes.compare_exchange_weak(current, updated,
                                               std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) {
        std::size_t high_water =
            max_buffered_bytes.load(std::memory_order_relaxed);
        while (high_water < updated &&
               !max_buffered_bytes.compare_exchange_weak(
                   high_water, updated, std::memory_order_relaxed,
                   std::memory_order_relaxed)) {
        }
        return true;
      }
    }
    return false;
  }

  void Release(std::size_t bytes) noexcept {
    if (bytes > 0) {
      buffered_bytes.fetch_sub(bytes, std::memory_order_acq_rel);
    }
  }

  const std::size_t limit;
  std::atomic<std::size_t> buffered_bytes{0};
  std::atomic<std::size_t> max_buffered_bytes{0};
};

struct ScheduledRequest;

/// Requests holding each execution session, for `/slots`. No other mutex is
/// acquired while this table's mutex is held.
struct SessionTable {
  explicit SessionTable(std::size_t count) : requests(count) {}

  std::mutex mutex;
  std::vector<std::shared_ptr<const ScheduledRequest>> requests;
};

struct OutputPiece {
  std::string text;
  std::optional<DecodedLogprobs> logprobs;
};

struct ScheduledRequest {
  std::uint64_t id{0};
  std::uint64_t admission_ticket{0};
  std::string client_id{"anonymous"};
  std::vector<TextRunnerToken> prompt;
  std::shared_ptr<const TextPromptContext> prompt_context;
  bool cache_prompt{true};
  bool cache_capture{true};
  std::size_t cache_prefix_tokens{0};
  bool stop_at_eos{true};
  std::size_t token_limit{1};
  sampling::SamplingConfig sampling;
  TextGenerationScheduler::CancellationCheck external_cancellation;
  bool publish_token_pieces{false};
  bool publish_prompt_progress{false};
  TextGenerationScheduler::Clock::time_point request_start;
  TextGenerationScheduler::Clock::time_point stream_start_deadline;
  std::optional<TextGenerationScheduler::Clock::time_point> deadline;
  std::size_t max_output_bytes{0};
  std::size_t max_buffered_output_bytes{0};
  std::shared_ptr<OutputBudget> output_budget;
  std::shared_ptr<SessionTable> sessions;
  RunnerPlan runner_plan;

  std::atomic<bool> cancellation_requested{false};
  std::atomic<TextRequestPhase> phase{TextRequestPhase::kQueued};

  TextRunnerPool::Request runner_request;
  TextGenerationScheduler::Result result;
  std::optional<TextGenerationScheduler::Clock::time_point> previous_token;
  std::chrono::duration<double, std::milli> inter_token_total{0};
  std::size_t inter_token_samples{0};
  std::size_t last_decode_progress_tokens{0};
  double last_decode_progress_ms{0.0};
  std::optional<TextGenerationScheduler::Clock::time_point> prefill_start;
  // The scheduler's prefilled token count when it was admitted (aging).
  std::size_t prefill_mark{0};
  bool decode_due{false};
  std::optional<TextRunnerToken> preview_token;
  bool advance_pending{false};
  bool preview_stops{false};
  std::size_t generated_output_bytes{0};
  StopSequenceFilter stop_filter;

  std::mutex output_mutex;
  std::condition_variable output_condition;
  LogprobDecoder logprob_decoder;
  std::deque<OutputPiece> output_pieces;
  std::optional<TextGenerationBackend::PromptProgress> pending_progress;
  // Set at admission for streams; the consumer reports its start at most once.
  bool admitted{false};
  std::size_t buffered_output_bytes{0};
  // A stalled consumer trips backpressure on every token, so the debug line is
  // written once per request. Only the scheduler thread touches this.
  bool backpressure_logged{false};
  // Only the scheduler worker changes this, from admission through cleanup.
  bool counted_processing{false};
  // Admission waits at most once for a resident request to publish the
  // prompt prefix both share. Only the scheduler thread touches these.
  std::shared_ptr<ScheduledRequest> prefix_leader;
  std::size_t prefix_position{0};
  bool prefix_considered{false};
  std::optional<TextGenerationScheduler::Clock::time_point> prefix_wait_start;
  // Admission also waits, once and bounded, for a disk job writing a much
  // deeper prefix of the prompt (a conversation larger than the RAM budget).
  std::optional<TextGenerationScheduler::Clock::time_point>
      publication_wait_start;
  bool publication_waiting{false};
  TextPendingPublication publication;
  detail::PublicationWaitEstimate::Milliseconds publication_wait_limit{};
  // The held `/slots` session while counted_processing is set. Only the
  // scheduler worker changes it.
  std::size_t session{kNoSession};
  // Copies of result counters for `/slots`, which reads them from another
  // thread while the scheduler worker updates `result`.
  std::atomic<std::size_t> live_cached_prompt_tokens{0};
  std::atomic<std::size_t> live_prefill_tokens{0};
  std::atomic<std::size_t> live_generated_tokens{0};
  std::exception_ptr failure;
  bool terminal{false};

  ~ScheduledRequest() {
    // A completed stream may be discarded without ever consuming its output.
    // Return any remaining charge when the last request owner releases it.
    if (output_budget != nullptr)
      output_budget->Release(buffered_output_bytes);
  }
};

// Client round-robin admission lives in core::AdmissionQueue.

void LogPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view stage, std::string_view release = {}) {
  if (!Logger::Enabled(LogLevel::kInfo))
    return;
  std::ostringstream line;
  line << "event=publication_wait request=" << request->id << " stage=" << stage
       << " checkpoint_id=" << request->publication.checkpoint_id
       << " pending_tokens=" << request->publication.pending_tokens
       << " available_tokens=" << request->publication.available_tokens
       << " limit_ms=" << request->publication_wait_limit.count();
  if (request->publication_wait_start)
    line << " wait_ms="
         << std::chrono::duration<double, std::milli>(
                TextGenerationScheduler::Clock::now() -
                *request->publication_wait_start)
                .count();
  if (!release.empty())
    line << " release=" << release;
  Logger::Info("cache", line.str());
}

void EndPublicationWait(const std::shared_ptr<ScheduledRequest>& request,
                        std::string_view reason) noexcept {
  if (!std::exchange(request->publication_waiting, false))
    return;
  try {
    LogPublicationWait(request, "release", reason);
  } catch (...) {
    // Observability cannot prevent cancellation or failure completion.
  }
}

bool IsTerminal(const std::shared_ptr<ScheduledRequest>& request) noexcept {
  return request->phase.load(std::memory_order_acquire) ==
         TextRequestPhase::kTerminal;
}

void ReleaseBufferedOutputLocked(
    const std::shared_ptr<ScheduledRequest>& request) noexcept {
  request->output_pieces.clear();
  request->output_budget->Release(request->buffered_output_bytes);
  request->buffered_output_bytes = 0;
}

void PublishTerminal(const std::shared_ptr<ScheduledRequest>& request,
                     std::exception_ptr failure = {},
                     bool discard_pending_output = false) noexcept {
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    if (discard_pending_output) {
      ReleaseBufferedOutputLocked(request);
    }
    request->failure = std::move(failure);
    request->terminal = true;
    if (std::exchange(request->counted_processing, false)) {
      if (request->session != kNoSession) {
        const std::lock_guard<std::mutex> sessions_lock(
            request->sessions->mutex);
        request->sessions->requests[std::exchange(request->session, kNoSession)]
            .reset();
      }
      detail::RequestsProcessing().fetch_sub(1, std::memory_order_relaxed);
    }
    request->phase.store(TextRequestPhase::kTerminal,
                         std::memory_order_release);
  }
  request->output_condition.notify_all();
}

/// Queue cost of one streamed piece. A token whose decoded text is empty still
/// occupies a queue slot, so it is charged one byte: a zero cost would let an
/// unbounded number of them accumulate behind a slow consumer.
[[nodiscard]] std::size_t QueuedPieceCost(const OutputPiece& piece) noexcept {
  return std::max<std::size_t>(piece.text.size(), 1) +
         (piece.logprobs ? piece.logprobs->StorageBytes() : 0);
}

// Debug-only backpressure line, extracted from the publish path: the fast
// path needs the `reason.empty()` branch, not fifteen lines of formatting.
// The once-per-request flag lives on the request; the budgets read here are
// only ever loaded, never taken, so this runs unlocked after PublishPiece
// releases output_mutex.
void LogBackpressure(const std::shared_ptr<ScheduledRequest>& request,
                     std::string_view reason, std::size_t buffered_bytes,
                     std::size_t piece_bytes) {
  if (!Logger::Enabled(LogLevel::kDebug) || request->backpressure_logged) {
    return;
  }
  request->backpressure_logged = true;
  Logger::Debug("scheduler",
                "event=backpressure request=" + std::to_string(request->id) +
                    " reason=" + std::string(reason) +
                    " buffered_bytes=" + std::to_string(buffered_bytes) +
                    " piece_bytes=" + std::to_string(piece_bytes) +
                    " request_limit_bytes=" +
                    std::to_string(request->max_buffered_output_bytes) +
                    " total_bytes=" +
                    std::to_string(request->output_budget->buffered_bytes.load(
                        std::memory_order_relaxed)) +
                    " total_limit_bytes=" +
                    std::to_string(request->output_budget->limit));
}

[[nodiscard]] bool PublishPiece(
    const std::shared_ptr<ScheduledRequest>& request, std::string text,
    const DecodedLogprobs* logprobs = nullptr) {
  if (!request->publish_token_pieces) {
    return true;
  }
  OutputPiece piece{std::move(text),
                    logprobs ? std::optional(*logprobs) : std::nullopt};
  const std::size_t piece_bytes = QueuedPieceCost(piece);
  std::string_view reason;
  std::size_t buffered = 0;
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    if (request->buffered_output_bytes > request->max_buffered_output_bytes ||
        piece_bytes > request->max_buffered_output_bytes -
                          request->buffered_output_bytes) {
      reason = "request_buffer";
      buffered = request->buffered_output_bytes;
    } else if (!request->output_budget->TryReserve(piece_bytes)) {
      reason = "total_buffer";
      buffered = request->buffered_output_bytes;
    } else {
      try {
        request->buffered_output_bytes += piece_bytes;
        request->result.max_buffered_output_bytes =
            std::max(request->result.max_buffered_output_bytes,
                     request->buffered_output_bytes);
        request->output_pieces.push_back(std::move(piece));
      } catch (...) {
        request->output_budget->Release(piece_bytes);
        request->buffered_output_bytes -= piece_bytes;
        throw;
      }
    }
  }
  if (reason.empty()) {
    request->output_condition.notify_one();
    return true;
  }
  // Reported after releasing output_mutex: the line names which budget refused
  // the piece, which is the question an operator asks when a stream stalls.
  LogBackpressure(request, reason, buffered, piece_bytes);
  return false;
}

/// Lets a streaming consumer commit its response before prompt processing.
void PublishAdmission(const std::shared_ptr<ScheduledRequest>& request) {
  if (!request->publish_token_pieces) {
    return;
  }
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->admitted = true;
  }
  request->output_condition.notify_one();
}

/// Replaces unread progress, so a slow consumer holds at most one update.
void PublishPromptProgress(const std::shared_ptr<ScheduledRequest>& request,
                           std::size_t in_flight = 0) {
  if (!request->publish_prompt_progress) {
    return;
  }
  const auto now = TextGenerationScheduler::Clock::now();
  if (!request->prefill_start.has_value()) {
    request->prefill_start = now;
  }
  const std::size_t total = request->result.prompt_tokens;
  const std::size_t cache =
      std::min(request->result.cached_prompt_tokens, total);
  const TextGenerationBackend::PromptProgress progress{
      .total = total,
      .cache = cache,
      .processed =
          std::min(cache + request->result.prefill_tokens + in_flight, total),
      .time_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                     now - *request->prefill_start)
                     .count(),
  };
  {
    const std::lock_guard<std::mutex> lock(request->output_mutex);
    request->pending_progress = progress;
  }
  request->output_condition.notify_one();
}

bool CancellationRequested(const std::shared_ptr<ScheduledRequest>& request) {
  if (request->cancellation_requested.load(std::memory_order_acquire)) {
    return true;
  }
  return request->external_cancellation && request->external_cancellation();
}

bool DeadlineExceeded(const std::shared_ptr<ScheduledRequest>& request) {
  return request->deadline.has_value() &&
         TextGenerationScheduler::Clock::now() >= *request->deadline;
}

/// The `--trace` generation record as known at submission: the effective
/// limits and sampling, and the prompt as the model reads it. Captured on the
/// submitting thread before the scheduler takes the prompt over.
struct GenerationTrace {
  json::Value record;
  std::string prompt;
};

// The shortest decimal that round-trips the float, so a configured 0.7 reads
// 0.7 rather than its widened 0.699999988.
double TraceFloat(float value) {
  std::array<char, 32> buffer{};
  const auto [end, error] =
      std::to_chars(buffer.data(), buffer.data() + buffer.size(), value);
  if (error != std::errc{}) {
    return value;
  }
  return std::strtod(std::string(buffer.data(), end).c_str(), nullptr);
}

GenerationTrace StartGenerationTrace(const ScheduledRequest& request,
                                     const TextModelRunner& runner) {
  GenerationTrace trace{
      .record = Trace::Record("generation", Trace::CurrentRequest()),
      // Special tokens decode to their spelling, so this is the rendered
      // template for every model without a per-model hook.
      .prompt = Trace::Text(runner.Decode(request.prompt)),
  };
  trace.record["generation"] = request.id;
  trace.record["max_tokens"] = request.token_limit;
  json::Value sampling = json::Value::object();
  sampling["temperature"] = TraceFloat(request.sampling.temperature);
  sampling["top_k"] = request.sampling.top_k;
  sampling["top_p"] = TraceFloat(request.sampling.top_p);
  sampling["min_p"] = TraceFloat(request.sampling.min_p);
  sampling["seed"] = request.sampling.seed;
  sampling["repeat_penalty"] = TraceFloat(request.sampling.repeat_penalty);
  sampling["repeat_last_n"] = request.sampling.repeat_last_n;
  sampling["frequency_penalty"] =
      TraceFloat(request.sampling.frequency_penalty);
  sampling["presence_penalty"] = TraceFloat(request.sampling.presence_penalty);
  sampling["constrained"] = request.sampling.constraint != nullptr;
  trace.record["sampling"] = std::move(sampling);
  return trace;
}

const char* FinishName(const TextGenerationScheduler::Result& result) {
  if (result.cancelled) {
    return "cancelled";
  }
  switch (result.finish_reason) {
    case TextGenerationBackend::FinishReason::kStop:
      return "stop";
    case TextGenerationBackend::FinishReason::kStopSequence:
      return "stop_sequence";
    case TextGenerationBackend::FinishReason::kLength:
      return "length";
    case TextGenerationBackend::FinishReason::kCancelled:
      return "cancelled";
  }
  return "stop";
}

void WriteGenerationTrace(GenerationTrace trace,
                          const TextGenerationScheduler::Result& result,
                          const std::exception_ptr& failure) {
  auto& record = trace.record;
  if (result.component_cache)
    record["component_cache"] = ComponentCacheJson(*result.component_cache);
  record["prompt_tokens"] = result.prompt_tokens;
  record["cache"] = result.cache_disk_hit ? "disk"
                    : result.cache_hit    ? "memory"
                                          : "miss";
  record["cached_tokens"] = result.cached_prompt_tokens;
  if (!result.cache_hit && !result.cache_miss_reason.empty()) {
    record["cache_miss_reason"] = result.cache_miss_reason;
    record["common_prefix_tokens"] = result.cache_common_prefix_tokens;
    record["nearest_checkpoint_tokens"] = result.cache_checkpoint_tokens;
  }
  record["generated_tokens"] = result.tokens.size();
  record["finish"] = FinishName(result);
  if (!result.stop_sequence.empty()) {
    record["stop_sequence"] = Trace::Text(result.stop_sequence);
  }
  if (failure != nullptr) {
    try {
      std::rethrow_exception(failure);
    } catch (const std::exception& error) {
      record["error"] = Trace::Text(error.what());
    } catch (...) {
      record["error"] = "unknown";
    }
  }
  record["prompt"] = std::move(trace.prompt);
  record["output"] = Trace::Text(result.text);
  Trace::Write(record);
}

std::size_t ResidentKiB() {
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.starts_with("VmRSS:")) {
      std::istringstream value(line.substr(6));
      std::size_t kib = 0;
      if (value >> kib)
        return kib;
    }
  }
  return 0;
}

// The first constrained request would otherwise build the vocabulary inside
// its queue time (about 30 ms for Flash-Next's 248,320 tokens).
void PrepareStructuredOutput(const TextModelRunner& runner) {
  const auto resident = ResidentKiB();
  const auto started = std::chrono::steady_clock::now();
  const auto tokens = runner.PrepareConstraintVocabulary();
  if (tokens == 0)
    return;
  const std::chrono::duration<double, std::milli> elapsed =
      std::chrono::steady_clock::now() - started;
  std::ostringstream line;
  line << "event=structured_output_prepared vocabulary_tokens=" << tokens
       << " prepare_ms=" << std::fixed << std::setprecision(1)
       << elapsed.count() << " rss_delta_kib="
       << static_cast<long long>(ResidentKiB()) -
              static_cast<long long>(resident)
       << ' ' << Logger::MemoryStatus();
  Logger::Info("loader", line.str());
}

}  // namespace

struct TextGenerationScheduler::Request::Impl {
  explicit Impl(std::shared_ptr<ScheduledRequest> scheduled_request)
      : request(std::move(scheduled_request)) {}

  std::shared_ptr<ScheduledRequest> request;
  bool waited{false};
  /// Present only while `--trace` is armed; touched only by the consumer.
  std::optional<GenerationTrace> trace;
};

struct TextGenerationScheduler::Impl {
  Impl(std::shared_ptr<TextRunnerPool> model_runner_pool,
       TextPrefillPolicy model_prefill_policy,
       TextSchedulerPolicy model_scheduler_policy)
      : runner_pool(std::move(model_runner_pool)),
        prefill_policy(model_prefill_policy),
        scheduler_policy(model_scheduler_policy),
        output_budget(std::make_shared<OutputBudget>(
            model_scheduler_policy.max_buffered_output_bytes_total)),
        admission_queue(core::AdmissionPolicy{
            .max_pending = model_scheduler_policy.max_pending_requests,
            .max_pending_per_client =
                model_scheduler_policy.max_pending_requests_per_client,
            .request_timeout = model_scheduler_policy.request_timeout}) {
    if (runner_pool == nullptr) {
      throw std::invalid_argument(
          "text generation scheduler runner pool must not be null");
    }
    sessions = std::make_shared<SessionTable>(runner_pool->capacity());
    if (prefill_policy.decode_active_tokens == 0) {
      throw std::invalid_argument(
          "active-decode prefill budget must be at least one token");
    }
    if (scheduler_policy.max_pending_requests == 0 ||
        scheduler_policy.max_pending_requests_per_client == 0 ||
        scheduler_policy.max_pending_requests_per_client >
            scheduler_policy.max_pending_requests ||
        scheduler_policy.max_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_per_request == 0 ||
        scheduler_policy.max_buffered_output_bytes_total == 0 ||
        scheduler_policy.request_timeout.count() < 0 ||
        scheduler_policy.stall_timeout.count() < 0) {
      throw std::invalid_argument("invalid text scheduler limits");
    }
    runner_plan = runner_pool->plan();
    incremental_prefill_supported =
        runner_pool->runner().Descriptor().capabilities.incremental_prefill;
    final_token_advance_required =
        runner_pool->runner()
            .Descriptor()
            .capabilities.final_token_advance_required;
    incremental_text_is_exact = runner_pool->runner()
                                    .Descriptor()
                                    .capabilities.incremental_text_is_exact;
    multi_token_decode =
        runner_pool->runner().Descriptor().capabilities.multi_token_decode;
    batched_multi_token_decode = runner_plan.batched_decode != nullptr;
    batched_multi_token_decode_max_width =
        runner_pool->runner()
            .Descriptor()
            .capabilities.batched_multi_token_decode_max_width;
    mixed_prefill_decode_supported = runner_plan.mixed != nullptr;
    device_lost_requests.reserve(runner_pool->capacity());
    admission_queue.SetQueuedDeltaCallback([](std::int64_t delta) {
      detail::RequestsDeferred().fetch_add(delta, std::memory_order_relaxed);
    });
    PrepareStructuredOutput(runner_pool->runner());
    worker = std::jthread(
        [this](const std::stop_token& stop_token) { Run(stop_token); });
    if (scheduler_policy.stall_timeout.count() > 0) {
      stall_monitor = std::jthread([this](const std::stop_token& stop_token) {
        MonitorStalls(stop_token);
      });
    }
  }

  void Stop() {
    if (stopped_.exchange(true, std::memory_order_acq_rel))
      return;
    stall_monitor.request_stop();
    if (stall_monitor.joinable() &&
        stall_monitor.get_id() != std::this_thread::get_id())
      stall_monitor.join();
    admission_queue.Stop();
    worker.request_stop();
    if (worker.joinable() &&
        worker.get_id() != std::this_thread::get_id())
      worker.join();
  }

  ~Impl() { Stop(); }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  static double TokensPerSecond(std::size_t tokens, double elapsed_ms) {
    return elapsed_ms > 0.0 ? static_cast<double>(tokens) * 1000.0 / elapsed_ms
                            : 0.0;
  }

  void LogPrefillProgress(const std::shared_ptr<ScheduledRequest>& request,
                          std::size_t chunk_tokens,
                          double chunk_ms) const noexcept {
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    try {
      const std::size_t cached = std::min(request->result.cached_prompt_tokens,
                                          request->result.prompt_tokens);
      const std::size_t total = request->result.prompt_tokens - cached;
      const std::size_t processed =
          std::min(request->result.prefill_tokens, total);
      const double percentage =
          total > 0 ? static_cast<double>(processed) * 100.0 / total : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=prefill tokens=" << processed << '/' << total
              << " percentage=" << std::fixed << std::setprecision(1)
              << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(request->result.prefill_tokens,
                                 request->result.prefill_ms);
      Logger::Info("progress", message.str());
    } catch (...) {
    }
  }

  void LogDecodeProgress(const std::shared_ptr<ScheduledRequest>& request,
                         bool final = false) const noexcept {
    if (!scheduler_policy.log_progress || !Logger::Enabled(LogLevel::kInfo)) {
      return;
    }
    const std::size_t generated = request->result.tokens.size();
    if (generated == 0 || generated == request->last_decode_progress_tokens ||
        (!final &&
         generated / kDecodeProgressInterval ==
             request->last_decode_progress_tokens / kDecodeProgressInterval)) {
      return;
    }
    try {
      const std::size_t chunk_tokens =
          generated - request->last_decode_progress_tokens;
      const double chunk_ms =
          request->result.decode_ms - request->last_decode_progress_ms;
      const double percentage =
          request->token_limit > 0
              ? static_cast<double>(generated) * 100.0 / request->token_limit
              : 100.0;
      std::ostringstream message;
      message << "request=" << request->id
              << " phase=decode tokens=" << generated << '/'
              << request->token_limit << " percentage=" << std::fixed
              << std::setprecision(1) << percentage
              << " chunk_tps=" << TokensPerSecond(chunk_tokens, chunk_ms)
              << " avg_tps="
              << TokensPerSecond(generated, request->result.decode_ms);
      if (request->result.draft_tokens > 0) {
        message << " draft_accepted=" << request->result.draft_accepted_tokens
                << " draft_proposed=" << request->result.draft_tokens
                << " acceptance_percentage="
                << static_cast<double>(request->result.draft_accepted_tokens) *
                       100.0 / request->result.draft_tokens;
      }
      Logger::Info("progress", message.str());
      request->last_decode_progress_tokens = generated;
      request->last_decode_progress_ms = request->result.decode_ms;
    } catch (...) {
    }
  }

  [[nodiscard]] std::shared_ptr<ScheduledRequest> PopQueued() {
    auto popped = admission_queue.AdmitNextPayload(
        [this](const std::shared_ptr<ScheduledRequest>& request) {
          // Admission reserves a session before potentially slow cache
          // preparation and increments processing before deferred decrements.
          {
            const std::lock_guard<std::mutex> sessions_lock(sessions->mutex);
            const auto free = std::find(sessions->requests.begin(),
                                        sessions->requests.end(), nullptr);
            if (free != sessions->requests.end()) {
              request->session =
                  static_cast<std::size_t>(free - sessions->requests.begin());
              *free = request;
            }
          }
          request->counted_processing = true;
          detail::RequestsProcessing().fetch_add(1, std::memory_order_relaxed);
        },
        /*skip_cancelled_or_expired=*/false);
    return popped.has_value() ? std::move(popped->second)
                              : std::shared_ptr<ScheduledRequest>{};
  }

  [[nodiscard]] bool RemoveQueued(
      const std::shared_ptr<ScheduledRequest>& request) {
    return request != nullptr && request->admission_ticket != 0 &&
           admission_queue.RemoveQueued(request->admission_ticket).has_value();
  }

  [[nodiscard]] std::vector<TextGenerationBackend::SessionState>
  SessionSnapshot() const {
    std::vector<TextGenerationBackend::SessionState> states(
        runner_pool->capacity());
    const std::lock_guard<std::mutex> lock(sessions->mutex);
    for (std::size_t index = 0; index < states.size(); ++index) {
      auto& state = states[index];
      state.speculative = multi_token_decode;
      const auto& request = sessions->requests[index];
      if (request == nullptr) {
        continue;
      }
      // Identity, prompt size and limit are fixed before admission.
      const std::size_t generated =
          request->live_generated_tokens.load(std::memory_order_relaxed);
      state.processing = true;
      state.request_id = request->id;
      state.prompt_tokens = request->result.prompt_tokens;
      state.cached_prompt_tokens =
          request->live_cached_prompt_tokens.load(std::memory_order_relaxed);
      state.processed_prompt_tokens =
          request->live_prefill_tokens.load(std::memory_order_relaxed);
      state.generated_tokens = generated;
      state.remaining_tokens =
          request->token_limit - std::min(generated, request->token_limit);
    }
    return states;
  }

  [[nodiscard]] std::vector<std::shared_ptr<ScheduledRequest>> QueuedSnapshot()
      const {
    auto raw = admission_queue.QueuedSnapshot();
    std::vector<std::shared_ptr<ScheduledRequest>> snapshot;
    snapshot.reserve(raw.size());
    for (auto& [ticket, request] : raw) {
      (void)ticket;
      snapshot.push_back(std::move(request));
    }
    return snapshot;
  }

  void FinishAdmissionTicket(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    if (request != nullptr && request->admission_ticket != 0) {
      admission_queue.Finish(request->admission_ticket);
    }
  }

  void FinalizeResult(const std::shared_ptr<ScheduledRequest>& request,
                      TextGenerationBackend::FinishReason finish_reason) {
    request->result.completion_tokens = request->result.tokens.size();
    request->result.finish_reason = finish_reason;
    if (request->inter_token_samples > 0) {
      request->result.mean_inter_token_ms =
          request->inter_token_total.count() /
          static_cast<double>(request->inter_token_samples);
    }
    if (!incremental_text_is_exact) {
      request->result.text =
          runner_pool->runner().Decode(request->result.tokens);
    }
  }

  void CompleteCancelled(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    EndPublicationWait(request, "cancelled");
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return;
    }
    try {
      if (request->runner_request) {
        const auto retained = request->runner_request.Cancel();
        request->result.component_cache = retained.component_cache;
        request->result.cache_snapshot_bytes = retained.snapshot_bytes;
        request->result.cache_snapshot_ms = retained.snapshot_ms;
        request->result.cache_disk_queued_bytes = retained.disk_queued_bytes;
        request->result.cache_disk_enqueue_ms = retained.disk_enqueue_ms;
      }
      request->result.cancelled = true;
      FinalizeResult(request, TextGenerationBackend::FinishReason::kCancelled);
      LogDecodeProgress(request, true);
      RecordRequestMetrics(request->result);
      RecordLatencyMetrics(request->result);
      if (request->session != kNoSession)
        RecordSlotMetrics(request->session, request->result);
      FinishAdmissionTicket(request);
      PublishTerminal(request, {}, true);
    } catch (...) {
      FinishAdmissionTicket(request);
      PublishTerminal(request, std::current_exception(), true);
    }
  }

  void CompleteFailure(const std::shared_ptr<ScheduledRequest>& request,
                       std::exception_ptr failure,
                       bool classified = false) noexcept {
    EndPublicationWait(request, "failed");
    if (IsTerminal(request))
      return;
    if (!classified)
      failure = ClassifyFailure(std::move(failure));
    if (request->runner_request) {
      if (device_lost.load(std::memory_order_acquire)) {
        // Retain the lease, snapshots and their workers until process exit.
        // Resetting state, freeing snapshots or joining transfers on the dead
        // context can block or crash before the supervisor can restart us.
        device_lost_requests.push_back(request);
      } else {
        request->runner_request.Invalidate();
      }
    }
    request->result.completion_tokens = request->result.tokens.size();
    LogDecodeProgress(request, true);
    FinishAdmissionTicket(request);
    PublishTerminal(request, std::move(failure), true);
  }

  void MarkDeviceLost(std::string_view reason) noexcept {
    if (device_lost.exchange(true, std::memory_order_acq_rel))
      return;
    admission_queue.SetDeviceLost();
    detail::DeviceLostTotal().fetch_add(1, std::memory_order_relaxed);
    try {
      Logger::Error("scheduler", "event=device_lost remedy=restart reason=" +
                                     std::string(reason));
    } catch (...) {
      // Loss remains observable even if logging fails.
    }
  }

  // A device call that never returns blocks its thread, so nothing on that
  // thread can report it. This thread only reads atomics; it never touches
  // the device or the scheduler's queues.
  void MonitorStalls(const std::stop_token& stop_token) noexcept {
    const auto timeout = scheduler_policy.stall_timeout;
    const auto interval = std::clamp<std::chrono::milliseconds>(
        timeout / 4, std::chrono::milliseconds(1), std::chrono::minutes(1));
    std::mutex mutex;
    std::condition_variable_any condition;
    std::unique_lock<std::mutex> lock(mutex);
    std::uint64_t seen = progress.load(std::memory_order_relaxed);
    // Stalled time is counted in wake-ups, not read from the clock, so a
    // process paused as a whole (SIGSTOP, a cgroup freeze) is credited one
    // interval for the pause however long it lasted.
    std::chrono::milliseconds stalled{0};
    while (!stop_token.stop_requested()) {
      condition.wait_for(lock, stop_token, interval, [] { return false; });
      if (stop_token.stop_requested() ||
          device_lost.load(std::memory_order_acquire))
        return;
      const std::uint64_t now = progress.load(std::memory_order_relaxed);
      if (now != seen || !loop_working.load(std::memory_order_relaxed)) {
        seen = now;
        stalled = std::chrono::milliseconds(0);
        continue;
      }
      stalled += interval;
      if (stalled < timeout)
        continue;
      try {
        MarkDeviceLost("scheduler made no progress for " +
                       std::to_string(timeout.count()) + " ms");
      } catch (...) {
        MarkDeviceLost("scheduler made no progress");
      }
      return;
    }
  }

  // A GPU reset leaves this process's device context permanently unusable,
  // and every later work unit then fails with a raw driver message. Probe the
  // device only after a model failure, on this thread between work units, so
  // the probe never overlaps this scheduler's own GPU work.
  [[nodiscard]] std::exception_ptr ClassifyFailure(
      std::exception_ptr failure) noexcept {
    if (failure == nullptr)
      return failure;
    if (device_lost.load(std::memory_order_acquire))
      return device_lost_failure;
    try {
      std::string reason = "unknown failure";
      try {
        std::rethrow_exception(failure);
      } catch (const TextGenerationError&) {
        return failure;
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        // A non-standard exception keeps the generic reason.
      }
      if (!device_lost.load(std::memory_order_acquire)) {
        if (runner_pool->runner().DeviceUsable())
          return failure;
        MarkDeviceLost(reason);
      }
      return device_lost_failure;
    } catch (...) {
      return failure;
    }
  }

  void CompleteDeadline(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    EndPublicationWait(request, "deadline");
    CompleteFailure(request, std::make_exception_ptr(TextGenerationError(
                                 TextGenerationErrorCode::kDeadlineExceeded,
                                 "text generation request deadline exceeded")));
  }

  [[nodiscard]] bool CompleteIfStopped(
      const std::shared_ptr<ScheduledRequest>& request) noexcept {
    if (IsTerminal(request))
      return true;
    if (device_lost.load(std::memory_order_acquire)) {
      CompleteFailure(request, device_lost_failure);
      return true;
    }
    try {
      if (DeadlineExceeded(request)) {
        CompleteDeadline(request);
        return true;
      }
      if (CancellationRequested(request)) {
        CompleteCancelled(request);
        return true;
      }
      return false;
    } catch (...) {
      CompleteFailure(request, std::current_exception());
      return true;
    }
  }

  void CompleteSuccess(const std::shared_ptr<ScheduledRequest>& request,
                       TextGenerationBackend::FinishReason finish_reason) {
    if (request->stop_filter.enabled()) {
      auto tail = request->stop_filter.Finish();
      request->result.text += tail;
      if (!tail.empty() && !PublishPiece(request, std::move(tail)))
        throw TextGenerationError(
            TextGenerationErrorCode::kOutputBackpressure,
            "text generation buffered output limit exceeded");
    }
    // A stop may land on a preview, an unadvanced AR token, or inside an
    // accepted speculative block. Retain only correctly labelled executed
    // state, using the same cache reconciliation as an interrupted request.
    // Read before the commit returns the leased state.
    const auto ngram = request->runner_request.ngram_rows();
    request->result.ngram_rows = ngram.rows;
    request->result.ngram_dedup_rows = ngram.dedup_rows;
    request->result.ngram_cache_hits = ngram.cache_hits;
    request->result.ngram_disk_reads = ngram.disk_reads;
    const auto cache_commit =
        finish_reason == TextGenerationBackend::FinishReason::kStopSequence
            ? request->runner_request.Cancel()
            : request->runner_request.Commit();
    request->result.component_cache = cache_commit.component_cache;
    request->result.cache_snapshot_bytes = cache_commit.snapshot_bytes;
    request->result.cache_snapshot_ms = cache_commit.snapshot_ms;
    request->result.cache_disk_queued_bytes = cache_commit.disk_queued_bytes;
    request->result.cache_disk_enqueue_ms = cache_commit.disk_enqueue_ms;
    request->result.cache_shared_prefix_snapshots =
        cache_commit.shared_prefix_snapshots;
    request->result.cache_shared_prefix_bytes =
        cache_commit.shared_prefix_bytes;
    request->result.cache_shared_prefix_ms = cache_commit.shared_prefix_ms;
    FinalizeResult(request, finish_reason);
    LogDecodeProgress(request, true);
    // Recorded here rather than by the HTTP adapter, so a client that leaves
    // before reading the result still counts.
    RecordRequestMetrics(request->result);
    RecordLatencyMetrics(request->result);
    if (request->session != kNoSession)
      RecordSlotMetrics(request->session, request->result);
    FinishAdmissionTicket(request);
    PublishTerminal(request);
  }

  void ProcessQueuedCancellations() {
    for (const auto& request : QueuedSnapshot()) {
      try {
        const bool deadline_exceeded = DeadlineExceeded(request);
        const bool cancelled =
            !deadline_exceeded && CancellationRequested(request);
        if (!(deadline_exceeded || cancelled) || !RemoveQueued(request)) {
          continue;
        }
        if (deadline_exceeded) {
          CompleteDeadline(request);
        } else {
          CompleteCancelled(request);
        }
      } catch (...) {
        if (RemoveQueued(request)) {
          CompleteFailure(request, std::current_exception());
        }
      }
    }
  }

  /// Parks a cold request behind a resident one that is still prefilling the
  /// longest prefix both prompts share. That request publishes a checkpoint
  /// there, so this one restores it instead of prefilling the same tokens in
  /// lockstep. Prefill runs one request at a time, so waiting costs nothing.
  [[nodiscard]] bool WaitForSharedPrefix(
      const std::shared_ptr<ScheduledRequest>& request,
      std::span<const std::deque<std::shared_ptr<ScheduledRequest>>* const>
          residents,
      std::size_t waiting) {
    if (std::exchange(request->prefix_considered, true) ||
        !request->cache_prompt ||
        // Parked requests hold no runner lease; bound their reservations like
        // admitted ones.
        waiting + 1 >= runner_pool->capacity())
      return false;
    std::shared_ptr<ScheduledRequest> leader;
    std::size_t common = 0;
    const std::span<const TextRunnerToken> prompt(request->prompt);
    for (const auto* list : residents) {
      for (const auto& resident : *list) {
        if (IsTerminal(resident) || !resident->cache_capture ||
            !resident->runner_request ||
            resident->runner_request.prefill_complete())
          continue;
        const auto other = resident->runner_request.prompt();
        const auto shared = static_cast<std::size_t>(
            std::ranges::mismatch(prompt, other).in1 - prompt.begin());
        if (shared <= common ||
            shared <= resident->runner_request.prefill_position())
          continue;
        const auto identity =
            request->prompt_context
                ? request->prompt_context->CacheIdentity(shared)
                : std::span<const std::uint8_t>{};
        if (!std::ranges::equal(
                identity, resident->runner_request.input_identity(shared)))
          continue;
        leader = resident;
        common = shared;
      }
    }
    if (leader == nullptr)
      return false;
    // A longer retained prefix, such as this conversation's previous turn,
    // already beats waiting for a peer.
    const auto cached =
        runner_pool->CachedPrefixTokens(prompt, request->prompt_context.get());
    // A leader may have leased a deeper native frontier than a sibling can
    // restore. Share its next planned checkpoint even for a short suffix:
    // replaying generated tokens through prefill can change recurrent state.
    // Ordinary cold-prefix sharing retains its minimum-work threshold.
    const auto minimum_gain =
        leader->runner_request.cached_prompt_tokens() > cached
            ? std::size_t{1}
            : TextRunnerPool::Request::SharedPrefixMinTokens();
    if (common < cached + minimum_gain)
      return false;
    const auto position = leader->runner_request.ShareCheckpoint(common);
    if (position < cached + minimum_gain)
      return false;
    request->prefix_leader = std::move(leader);
    request->prefix_position = position;
    request->prefix_wait_start = Clock::now();
    if (Logger::Enabled(LogLevel::kDebug)) {
      std::ostringstream line;
      line << "event=shared_prefix_wait id=" << request->id
           << " leader=" << request->prefix_leader->id << " tokens=" << position
           << " cached=" << cached << " prompt_tokens=" << prompt.size();
      Logger::Debug("cache", line.str());
    }
    return true;
  }

  /// A parked request resumes once its leader's checkpoint is retained, or
  /// once the leader can no longer publish it.
  [[nodiscard]] bool SharedPrefixSettled(
      const std::shared_ptr<ScheduledRequest>& request) const {
    const auto& leader = request->prefix_leader;
    if (IsTerminal(leader) || !leader->runner_request ||
        leader->runner_request.prefill_complete() ||
        leader->runner_request.prefill_position() > request->prefix_position)
      return true;
    return leader->runner_request.prefill_position() ==
               request->prefix_position &&
           runner_pool->CachedPrefixTokens(request->prompt,
                                           request->prompt_context.get()) >=
               request->prefix_position;
  }

  /// Drops stopped parked requests and releases settled ones in arrival
  /// order. Released requests are admitted before newer queued ones.
  void UpdateWaiting(std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    for (auto it = waiting.begin(); it != waiting.end();) {
      const auto& request = *it;
      if (CompleteIfStopped(request)) {
        it = waiting.erase(it);
        continue;
      }
      if (request->prefix_leader && SharedPrefixSettled(request)) {
        const double wait_ms = std::chrono::duration<double, std::milli>(
                                   Clock::now() - *request->prefix_wait_start)
                                   .count();
        request->result.shared_prefix_wait_ms = wait_ms;
        if (Logger::Enabled(LogLevel::kDebug)) {
          std::ostringstream line;
          line << "event=shared_prefix_ready id=" << request->id
               << " leader=" << request->prefix_leader->id
               << " tokens=" << request->prefix_position
               << " wait_ms=" << wait_ms;
          Logger::Debug("cache", line.str());
        }
        request->prefix_leader.reset();
      }
      if (request->publication_waiting) {
        const auto pending = runner_pool->PendingPublication(
            request->prompt, request->prompt_context.get(),
            request->publication.checkpoint_id);
        if (!pending) {
          // Published, failed or superseded: the matching job is no longer
          // pending. Its completion log carries this same checkpoint ID.
          EndPublicationWait(request, "not_pending");
        } else {
          request->publication = *pending;
          if (pending->Gain() <= TextPendingPublication::kMinimumGainTokens) {
            EndPublicationWait(request, "available");
          } else if (const auto limit =
                         publication_prefill.Limit(pending->Gain())) {
            // Better usable cache or faster recent prefill may shorten the
            // original deadline. Neither slower samples nor a new disk job
            // may extend it or restart this request's one publication wait.
            request->publication_wait_limit =
                std::min(request->publication_wait_limit, *limit);
            if (Clock::now() - *request->publication_wait_start >=
                request->publication_wait_limit)
              EndPublicationWait(
                  request, request->publication_wait_limit ==
                                   detail::PublicationWaitEstimate::kMaximumWait
                               ? "cap"
                               : "cost_bound");
          } else {
            EndPublicationWait(request, "no_estimate");
          }
        }
      }
      ++it;
    }
  }

  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopReleased(
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) {
    const auto released =
        std::ranges::find_if(waiting, [](const auto& request) {
          return request->prefix_leader == nullptr &&
                 !request->publication_waiting;
        });
    if (released == waiting.end())
      return {};
    auto request = std::move(*released);
    waiting.erase(released);
    return request;
  }

  void Admit(std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
             std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
             std::deque<std::shared_ptr<ScheduledRequest>>& capturing,
             std::deque<std::shared_ptr<ScheduledRequest>>& waiting,
             const std::stop_token& stop_token) {
    UpdateWaiting(waiting);
    const std::array<const std::deque<std::shared_ptr<ScheduledRequest>>*, 2>
        residents{&prefilling, &capturing};
    // Captures retain their runner lease until decoding resumes.
    //
    // Do not re-implement an admission nest here (letting a short arrival
    // overcommit the resident pool by one lease so its first chunk rides a
    // decode round). Measured dead on this engine, three ways:
    //   - cache::LeasedSlot::Acquire throws SlotBusy on an already-leased
    //     slot, so an over-capacity admission cannot obtain a session at
    //     all (the request dies as 'slot busy' instead of queueing);
    //   - borrowing a busy cache entry evicts the live conversation that
    //     owns it, corrupting a running stream's output;
    //   - the merged mixed step refuses MTP-speculative batches, so the
    //     nested chunk never runs while speculation is on.
    // The starvation this was meant to fix is a capacity problem: raise
    // --sessions (4 measured: fairness-A degradation 2950 -> ~15 with no
    // decode/prefill regression).
    while (!stop_token.stop_requested() &&
           prefilling.size() + decoding.size() + capturing.size() <
               runner_pool->capacity()) {
      auto request = PopReleased(waiting);
      if (request == nullptr) {
        // Parked followers already reserve a visible admission session. They
        // may resume in place, but new arrivals must respect those
        // reservations.
        if (prefilling.size() + decoding.size() + capturing.size() +
                waiting.size() >=
            runner_pool->capacity())
          return;
        request = PopQueued();
      }
      if (request == nullptr) {
        return;
      }
      try {
        if (CompleteIfStopped(request)) {
          continue;
        }
        if (WaitForSharedPrefix(request, residents, waiting.size())) {
          waiting.push_back(std::move(request));
          continue;
        }
        if (request->cache_prompt && !request->publication_wait_start) {
          if (const auto pending = runner_pool->PendingPublication(
                  request->prompt, request->prompt_context.get())) {
            request->publication = *pending;
            if (const auto limit = publication_prefill.Limit(pending->Gain())) {
              request->publication_wait_limit = *limit;
              request->publication_wait_start = Clock::now();
              request->publication_waiting = true;
              LogPublicationWait(request, "start");
              waiting.push_back(std::move(request));
              continue;
            }
            LogPublicationWait(request, "skip", "no_estimate");
          }
        }

        const std::weak_ptr<ScheduledRequest> weak_request = request;
        request->runner_request = runner_pool->Acquire(
            std::move(request->prompt), request->sampling,
            [weak_request, stop_token] {
              const auto request = weak_request.lock();
              return stop_token.stop_requested() || request == nullptr ||
                     CancellationRequested(request) ||
                     DeadlineExceeded(request);
            },
            std::move(request->prompt_context), request->cache_prompt,
            request->cache_prefix_tokens, request->stop_at_eos,
            request->cache_capture);
        // Each admission may restore or capture a checkpoint of its own.
        progress.fetch_add(1, std::memory_order_relaxed);
        if (!request->runner_request) {
          CompleteCancelled(request);
          continue;
        }

        request->result.component_cache =
            request->runner_request.component_cache_metrics();
        request->result.cache_hit = request->runner_request.cache_hit();
        const auto lookup = request->runner_request.cache_lookup();
        request->result.cache_miss_reason = lookup.miss_reason;
        request->result.cache_common_prefix_tokens =
            lookup.common_prefix_tokens;
        request->result.cache_checkpoint_tokens = lookup.checkpoint_tokens;
        request->result.cached_prompt_tokens =
            request->runner_request.cached_prompt_tokens();
        request->live_cached_prompt_tokens.store(
            request->result.cached_prompt_tokens, std::memory_order_relaxed);
        request->result.cache_restore_bytes =
            request->runner_request.cache_restore_bytes();
        request->result.cache_restore_ms =
            request->runner_request.cache_restore_ms();
        request->result.cache_disk_hit =
            request->runner_request.cache_disk_hit();
        request->result.incremental_prefill_supported =
            incremental_prefill_supported;
        request->result.queue_ms = std::chrono::duration<double, std::milli>(
                                       Clock::now() - request->request_start)
                                       .count();
        request->result.resident_requests_at_admission =
            prefilling.size() + decoding.size() + capturing.size() + 1;
        PublishAdmission(request);
        PublishPromptProgress(request);
        request->phase.store(TextRequestPhase::kAdmitted,
                             std::memory_order_release);
        request->phase.store(request->runner_request.prefill_complete()
                                 ? TextRequestPhase::kDecodeReady
                                 : TextRequestPhase::kPrefilling,
                             std::memory_order_release);
        if (request->runner_request.prefill_complete()) {
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          // PickPrefill orders by remaining/aging; it ages from here.
          request->prefill_mark = prefilled_tokens;
          prefilling.push_back(std::move(request));
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
  }

  // Post-Prefill publish shared by StepPrefill and the mixed step: metrics,
  // progress, phase and requeue routing. The execution (single or merged)
  // already ran; step carries its consumed/decoded outcome.
  void FinishPrefillStep(const std::shared_ptr<ScheduledRequest>& request,
                         const TextPrefillStep& step, double step_ms,
                         bool decoder_runnable, bool peer_waiting = false) {
    request->result.prefill_ms += step_ms;
    request->result.prefill_tokens += step.consumed_tokens;
    if (!decoder_runnable && !peer_waiting)
      publication_prefill.Observe(step.consumed_tokens, step_ms);
    request->live_prefill_tokens.store(request->result.prefill_tokens,
                                       std::memory_order_relaxed);
    last_prefill_request_id = request->id;
    if (step_ms > 50.0 && step.consumed_tokens >= 1024) {
      const double tps = static_cast<double>(step.consumed_tokens) * 1000.0 / step_ms;
      solo_prefill_tps = solo_prefill_tps <= 0.0 ? tps : 0.7 * solo_prefill_tps + 0.3 * tps;
    }
    prefilled_tokens += step.consumed_tokens;
    detail::TotalPromptTokens().fetch_add(step.consumed_tokens,
                                          std::memory_order_relaxed);
    ++request->result.prefill_chunks;
    request->result.max_prefill_chunk_tokens = std::max(
        request->result.max_prefill_chunk_tokens, step.consumed_tokens);
    LogPrefillProgress(request, step.consumed_tokens, step_ms);
    PublishPromptProgress(request);

    if (decoder_runnable) {
      ++request->result.active_decode_prefill_chunks;
      ++consecutive_active_prefill_chunks;
      request->result.max_consecutive_active_prefill_chunks =
          std::max(request->result.max_consecutive_active_prefill_chunks,
                   consecutive_active_prefill_chunks);
    } else {
      consecutive_active_prefill_chunks = 0;
    }

    if (CompleteIfStopped(request)) {
      return;
    }

    request->phase.store(step.decode_ready ? TextRequestPhase::kDecodeReady
                                           : TextRequestPhase::kPrefilling,
                         std::memory_order_release);
  }

  // One decode round for sessions other than `prefilling`'s: each due
  // decoder steps once (in batches per the decode plan). Runs inside the
  // prefilling request's pass, between layer groups; the pass's own state
  // is untouched because decoders use their own executors.
  void YieldDecodeRound(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing) {
    if (decoding.empty() || device_lost.load(std::memory_order_acquire))
      return;
    const bool due = HasDueDecoder(decoding);
    while (!decoding.empty()) {
      const std::size_t candidate_count =
          due ? static_cast<std::size_t>(
                    std::count_if(decoding.begin(), decoding.end(),
                                  [](const auto& r) { return r->decode_due; }))
              : decoding.size();
      if (due && candidate_count == 0)
        break;
      const auto plan = runner_pool->SelectDecodePlan(candidate_count);
      const std::size_t batch_size =
          plan.kind == TextExecutionPlanKind::kBatched
              ? std::min(candidate_count, plan.physical_width)
              : 1;
      std::vector<std::shared_ptr<ScheduledRequest>> batch;
      batch.reserve(batch_size);
      for (std::size_t i = 0; i < batch_size; ++i) {
        auto next = PopDecoder(decoding, due);
        next->decode_due = false;
        batch.push_back(std::move(next));
      }
      StepDecodeBatch(batch);
      for (auto& next : batch) {
        if (IsTerminal(next))
          continue;
        if (next->runner_request.SnapshotPending())
          capturing.push_back(std::move(next));
        else
          decoding.push_back(std::move(next));
      }
      if (!due)
        break;
      // Each due decoder stepped once; stop so one long pass cannot starve
      // the prefiller's remaining groups.
      if (std::none_of(decoding.begin(), decoding.end(),
                       [](const auto& r) { return r->decode_due; }))
        break;
    }
  }

  void StepPrefill(
      const std::shared_ptr<ScheduledRequest>& request, bool decoder_runnable,
      bool peer_waiting = false,
      std::deque<std::shared_ptr<ScheduledRequest>>* decoding = nullptr,
      std::deque<std::shared_ptr<ScheduledRequest>>* capturing = nullptr,
      bool alone = false) {
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kPrefilling,
                           std::memory_order_release);
      // Bound work for short waiting prefills and captures as well as decoders.
      // Long prefills alone retain the model's efficient chunk size.
      const bool bounded_prefill =
          incremental_prefill_supported && (decoder_runnable || peer_waiting);
      // A decoder needs a round every decode_active_tokens; peers that only wait on another prefill can
      // take a bigger step (small passes starve MoE GEMMs: 4 concurrent ~1K prompts ran 18% below a single
      // stream on Mistral 5 Nano at 512-row steps).
      const std::size_t peer_budget = std::max(prefill_policy.decode_active_tokens, PeerPrefillTokens());
      // A pass that can end early on request needs no bound while nobody else
      // is resident: it stops within one chunk when a request arrives.
      const bool polled =
          alone && !bounded_prefill && incremental_prefill_supported &&
          runner_plan.cooperative != nullptr &&
          runner_plan.cooperative->SupportsPoll();
      const std::size_t budget =
          polled ? request->runner_request.prompt_tokens()
          : bounded_prefill
              ? (decoder_runnable ? prefill_policy.decode_active_tokens
                                  : peer_budget)
          // A lone prefill on a multi-session server still goes in bounded
          // steps: a single call over a 12K-25K prompt blocked admission and
          // cancellation for the whole prefill, so a request arriving meanwhile
          // queued for seconds (measured on Glimmer: a 10-token request
          // waited 11.5 s behind a 6K prompt). Slow-prefill models only
          // (measured < 1000 tok/s): a fast model's single pass ends sooner
          // than the wait is felt, and splitting it costs 3-9% on Mistral 5
          // Nano. The first step (rate unknown) is bounded too, which is how
          // the rate gets learned.
          : (incremental_prefill_supported && runner_pool->capacity() > 1 &&
             solo_prefill_tps < 1000.0)
              ? std::clamp(static_cast<std::size_t>(solo_prefill_tps * 3.0),
                           peer_budget, std::size_t{16384})
              : request->runner_request.prompt_tokens();
      if ((decoder_runnable || runner_pool->capacity() > 1) &&
          !incremental_prefill_supported) {
        request->result.prefill_fallback_reason =
            "incremental_prefill_unavailable";
      }
      // Beside decoders, split a long pass into layer groups so the other
      // sessions keep decoding between groups instead of waiting out the
      // whole pass. Only the unmerged path reaches here; mixed batches
      // already decode inside their chunk.
      const bool layered =
          decoder_runnable && decoding != nullptr && capturing != nullptr &&
          !decoding->empty() &&
          runner_plan.cooperative != nullptr &&
          runner_plan.cooperative->SupportsYield();
      double yield_ms = 0.0;
      if (layered) {
        request->runner_request.SetPrefillYield(
            8, [this, decoding, capturing, &yield_ms] {
              const auto yield_start = Clock::now();
              YieldDecodeRound(*decoding, *capturing);
              yield_ms += std::chrono::duration<double, std::milli>(
                              Clock::now() - yield_start)
                              .count();
            });
      }
      const auto start = Clock::now();
      if (polled) {
        const std::size_t pending = request->runner_request.prompt_tokens() -
                                    request->runner_request.prefill_position();
        request->runner_request.SetPrefillPoll(
            [this, request, pending, published = start](double done) mutable {
              progress.fetch_add(1, std::memory_order_relaxed);
              if (const auto now = Clock::now();
                  now - published >= std::chrono::seconds(1)) {
                published = now;
                PublishPromptProgress(request,
                                      static_cast<std::size_t>(
                                          done * static_cast<double>(pending)));
              }
              return (runner_pool->capacity() > 1 &&
                      admission_queue.queued() != 0) ||
                     admission_queue.stopping() || DeadlineExceeded(request) ||
                     CancellationRequested(request);
            });
      }
      TextPrefillStep step;
      try {
        step = request->runner_request.Prefill(budget);
      } catch (...) {
        if (layered)
          request->runner_request.SetPrefillYield(1, {});
        if (polled)
          request->runner_request.SetPrefillPoll({});
        throw;
      }
      if (layered)
        request->runner_request.SetPrefillYield(1, {});
      if (polled)
        request->runner_request.SetPrefillPoll({});
      const double wall_ms =
          std::chrono::duration<double, std::milli>(Clock::now() - start)
              .count();
      const double step_ms = std::max(0.0, wall_ms - yield_ms);
      FinishPrefillStep(request, step, step_ms, decoder_runnable, peer_waiting);
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  [[nodiscard]] std::optional<Clock::time_point> PrepareDecode(
      const std::shared_ptr<ScheduledRequest>& request) {
    if (CompleteIfStopped(request)) {
      return std::nullopt;
    }

    if (request->advance_pending) {
      if (!request->runner_request.PreparePromptSnapshot())
        return std::nullopt;
      request->advance_pending = false;
      if (!final_token_advance_required &&
          request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
        return std::nullopt;
      }
      // Snapshot capture and work for other requests are outside this step.
      return Clock::now();
    }
    request->phase.store(TextRequestPhase::kDecoding,
                         std::memory_order_release);
    const auto decode_start = Clock::now();
    const auto selection = request->runner_request.SelectNext();
    if (selection.stop) {
      PublishTerminalLogprobs(request, selection.logprobs);
      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return std::nullopt;
    }

    if (!PublishSelection(request, selection)) {
      return std::nullopt;
    }
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    if (request->stop_filter.stopped()) {
      CompleteSuccess(request,
                      TextGenerationBackend::FinishReason::kStopSequence);
      return std::nullopt;
    }
    request->advance_pending = true;
    return PrepareDecode(request);
  }

  const DecodedLogprobs* RetainLogprobs(
      const std::shared_ptr<ScheduledRequest>& request,
      const std::optional<sampling::TokenLogprobs>& values) {
    if (!values)
      return nullptr;
    auto decoded =
        request->logprob_decoder.DecodeToken(*values, [&](auto token) {
          return runner_pool->runner().Decode(std::span(&token, 1));
        });
    request->result.logprobs.push_back(std::move(decoded));
    return &request->result.logprobs.back();
  }

  void PublishTerminalLogprobs(
      const std::shared_ptr<ScheduledRequest>& request,
      const std::optional<sampling::TokenLogprobs>& values) {
    if (const auto* decoded = RetainLogprobs(request, values))
      if (!PublishPiece(request, {}, decoded))
        throw TextGenerationError(TextGenerationErrorCode::kOutputBackpressure,
                                  "logprobs exceed buffered output limit");
  }

  [[nodiscard]] bool PublishSelection(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeSelection& selection) {
    const auto now = Clock::now();
    if (!request->previous_token.has_value()) {
      request->result.ttft_ms = std::chrono::duration<double, std::milli>(
                                    now - request->request_start)
                                    .count();
    } else {
      const auto inter_token = now - *request->previous_token;
      request->inter_token_total += inter_token;
      request->result.max_inter_token_ms = std::max(
          request->result.max_inter_token_ms,
          std::chrono::duration<double, std::milli>(inter_token).count());
      ++request->inter_token_samples;
    }
    request->previous_token = now;
    if (selection.piece.size() >
        request->max_output_bytes - request->generated_output_bytes) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputLimit,
                          "text generation output byte limit exceeded")));
      return false;
    }
    request->generated_output_bytes += selection.piece.size();
    const auto* logprobs = RetainLogprobs(request, selection.logprobs);
    request->result.tokens.push_back(selection.token);
    request->live_generated_tokens.store(request->result.tokens.size(),
                                         std::memory_order_relaxed);
    detail::TotalGenTokens().fetch_add(1, std::memory_order_relaxed);
    const auto piece = request->stop_filter.enabled()
                           ? request->stop_filter.Push(selection.piece)
                           : selection.piece;
    if ((!piece.empty() || !request->stop_filter.enabled() || logprobs) &&
        !PublishPiece(request, piece, logprobs)) {
      CompleteFailure(request,
                      std::make_exception_ptr(TextGenerationError(
                          TextGenerationErrorCode::kOutputBackpressure,
                          "text generation buffered output limit exceeded")));
      return false;
    }
    if (incremental_text_is_exact) {
      request->result.text += piece;
    }
    if (request->stop_filter.stopped())
      request->result.stop_sequence = request->stop_filter.matched_sequence();
    if (CompleteIfStopped(request)) {
      return false;
    }
    return true;
  }

  void FinishAdvanced(const std::shared_ptr<ScheduledRequest>& request,
                      Clock::time_point decode_start) {
    request->result.decode_ms +=
        std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
            .count();
    LogDecodeProgress(request);
    if (CompleteIfStopped(request)) {
      return;
    }
    if (request->result.tokens.size() >= request->token_limit) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
    }
  }

  void StepDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    if (multi_token_decode) {
      StepMultiTokenDecode(request);
      return;
    }
    try {
      const auto decode_start = PrepareDecode(request);
      if (!decode_start.has_value()) {
        return;
      }
      request->runner_request.Advance();
      FinishAdvanced(request, *decode_start);
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  void StepMultiTokenDecode(const std::shared_ptr<ScheduledRequest>& request) {
    consecutive_active_prefill_chunks = 0;
    try {
      if (CompleteIfStopped(request)) {
        return;
      }

      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      if (!PrepareFirstSnapshot(request))
        return;
      const auto decode_start = Clock::now();
      const std::size_t remaining =
          request->token_limit - request->result.tokens.size() +
          (request->preview_token.has_value() ? 1 : 0);
      const auto step = request->runner_request.DecodeStep(remaining);
      request->result.draft_rounds += step.draft_rounds;
      request->result.draft_tokens += step.draft_tokens;
      request->result.draft_accepted_tokens += step.draft_accepted_tokens;
      request->result.lookup_tokens += step.lookup_tokens;
      request->result.lookup_accepted_tokens += step.lookup_accepted_tokens;

      CheckPreviewResult(request, step);
      for (const auto& selection : step.selections) {
        if (!PublishDecodedSelection(request, selection)) {
          return;
        }
        if (request->stop_filter.stopped())
          break;
      }

      request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - decode_start)
              .count();
      LogDecodeProgress(request);
      if (request->stop_filter.stopped()) {
        CompleteSuccess(request,
                        TextGenerationBackend::FinishReason::kStopSequence);
        return;
      }
      if (step.stop) {
        PublishTerminalLogprobs(request, step.terminal_logprobs);
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
        return;
      }
      if (request->result.tokens.size() >= request->token_limit) {
        CompleteSuccess(request, TextGenerationBackend::FinishReason::kLength);
      }
    } catch (...) {
      const auto failure = std::current_exception();
      if (!CompleteIfStopped(request)) {
        CompleteFailure(request, failure);
      }
    }
  }

  bool PrepareFirstSnapshot(const std::shared_ptr<ScheduledRequest>& request) {
    if (request->result.tokens.empty() && !request->preview_stops) {
      const auto preview_start = Clock::now();
      const auto preview = request->runner_request.PreviewFirstToken();
      if (preview && !preview->stop) {
        if (!PublishSelection(request, *preview))
          return false;
        request->preview_token = preview->token;
      }
      if (preview && preview->stop)
        PublishTerminalLogprobs(request, preview->logprobs);
      request->preview_stops = preview && preview->stop;
      request->result.decode_ms += std::chrono::duration<double, std::milli>(
                                       Clock::now() - preview_start)
                                       .count();
      LogDecodeProgress(request);
    }
    if (request->stop_filter.stopped()) {
      CompleteSuccess(request,
                      TextGenerationBackend::FinishReason::kStopSequence);
      return false;
    }
    if (!request->runner_request.PreparePromptSnapshot())
      return false;
    if (request->preview_stops) {
      CompleteSuccess(request, TextGenerationBackend::FinishReason::kStop);
      return false;
    }
    return !CompleteIfStopped(request);
  }

  static void CheckPreviewResult(
      const std::shared_ptr<ScheduledRequest>& request,
      const TextDecodeStep& step) {
    if (request->preview_token &&
        (step.selections.empty() ||
         step.selections.front().token != *request->preview_token)) {
      throw std::runtime_error("first-token preview disagrees with decoding");
    }
  }

  bool PublishDecodedSelection(const std::shared_ptr<ScheduledRequest>& request,
                               const TextDecodeSelection& selection) {
    if (request->preview_token) {
      request->preview_token.reset();
      return true;
    }
    return PublishSelection(request, selection);
  }

  struct PreparedDecode {
    std::shared_ptr<ScheduledRequest> request;
    Clock::time_point decode_start;
  };
  // Plain-decode tail shared by StepDecodeBatch and the mixed prefill+decode
  // step: single advance, non-batched fan-out, or one runner AdvanceBatch,
  // then per-lane publish. Callers prepare via PrepareDecode first.
  void ExecutePreparedDecodeBatch(std::vector<PreparedDecode>& prepared) {
    if (prepared.size() == 1) {
      try {
        prepared.front().request->runner_request.Advance();
        FinishAdvanced(prepared.front().request, prepared.front().decode_start);
      } catch (...) {
        CompleteFailure(prepared.front().request, std::current_exception());
      }
      return;
    }

    // A plain batch can exceed the widest validated plan (e.g. the mixed
    // prefill+decode path prepares every resident decoder). AdvanceBatch
    // rejects oversized batches, so step in plan-sized chunks instead of
    // failing the whole batch (generation_failed for every request).
    {
      const auto initial_plan = runner_pool->SelectDecodePlan(prepared.size());
      if (initial_plan.kind == TextExecutionPlanKind::kBatched &&
          initial_plan.physical_width > 1 &&
          prepared.size() > initial_plan.physical_width) {
        for (std::size_t begin = 0; begin < prepared.size();) {
          const std::size_t chunk_size = std::min<std::size_t>(
              initial_plan.physical_width, prepared.size() - begin);
          std::vector<PreparedDecode> chunk(
              prepared.begin() + begin,
              prepared.begin() + begin + chunk_size);
          ExecutePreparedDecodeBatch(chunk);
          begin += chunk_size;
        }
        return;
      }
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched ||
        runner_plan.batched_advance == nullptr) {
      for (const auto& item : prepared) {
        if (CompleteIfStopped(item.request))
          continue;
        try {
          item.request->runner_request.Advance();
          FinishAdvanced(item.request, item.decode_start);
        } catch (...) {
          CompleteFailure(item.request, std::current_exception());
        }
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    runner_requests.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
    }
    std::vector<std::exception_ptr> failures;
    try {
      failures = runner_pool->AdvanceBatch(runner_requests, plan);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure);
      }
      return;
    }

    // Classify every failed lane before committing a successful peer: its
    // snapshot/commit may also touch the context that just failed.
    for (auto& failure : failures) {
      if (failure)
        failure = ClassifyFailure(std::move(failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    const std::string execution_plan =
        "batched-w" + std::to_string(plan.physical_width);
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      const auto& item = prepared[i];
      if (failures[i]) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failures[i], true);
        continue;
      }
      item.request->result.physical_execution_width = std::max(
          item.request->result.physical_execution_width, plan.physical_width);
      item.request->result.execution_plan = execution_plan;
      FinishAdvanced(item.request, item.decode_start);
    }
  }

  void StepDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests) {
    const auto selected_plan = runner_pool->SelectDecodePlan(requests.size());
    if (batched_multi_token_decode &&
        (batched_multi_token_decode_max_width == 0 ||
         selected_plan.physical_width <=
             batched_multi_token_decode_max_width)) {
      StepMultiTokenDecodeBatch(requests);
      return;
    }
    if (requests.size() == 1) {
      StepDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      try {
        const auto decode_start = PrepareDecode(request);
        if (decode_start.has_value()) {
          prepared.push_back({
              .request = request,
              .decode_start = *decode_start,
          });
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    std::vector<PreparedDecode> converted;
    converted.reserve(prepared.size());
    for (auto& item : prepared) {
      converted.push_back({std::move(item.request), item.decode_start});
    }
    ExecutePreparedDecodeBatch(converted);
  }

  void StepMultiTokenDecodeBatch(
      const std::vector<std::shared_ptr<ScheduledRequest>>& requests) {
    if (requests.size() == 1) {
      StepMultiTokenDecode(requests.front());
      return;
    }

    consecutive_active_prefill_chunks = 0;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
      std::size_t remaining;
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(requests.size());
    for (const auto& request : requests) {
      if (CompleteIfStopped(request)) {
        continue;
      }
      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      try {
        if (!PrepareFirstSnapshot(request))
          continue;
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        continue;
      }
      prepared.push_back({
          .request = request,
          .decode_start = Clock::now(),
          .remaining = request->token_limit - request->result.tokens.size() +
                       (request->preview_token.has_value() ? 1 : 0),
      });
    }
    if (prepared.empty()) {
      return;
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      return;
    }
    if (prepared.size() == 1) {
      StepMultiTokenDecode(prepared.front().request);
      return;
    }

    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    if (plan.kind != TextExecutionPlanKind::kBatched ||
        runner_plan.batched_decode == nullptr) {
      for (const auto& item : prepared) {
        StepMultiTokenDecode(item.request);
      }
      return;
    }

    std::vector<TextRunnerPool::Request*> runner_requests;
    std::vector<std::size_t> max_tokens;
    runner_requests.reserve(prepared.size());
    max_tokens.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
      max_tokens.push_back(item.remaining);
    }

    std::vector<TextDecodeStep> steps;
    try {
      steps = runner_pool->DecodeBatch(runner_requests, max_tokens, plan);
    } catch (...) {
      const auto failure = std::current_exception();
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure);
      }
      return;
    }

    for (auto& step : steps) {
      if (step.failure)
        step.failure = ClassifyFailure(std::move(step.failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        return;
      }
    }
    for (std::size_t index = 0; index < prepared.size(); ++index) {
      const auto& item = prepared[index];
      if (CompleteIfStopped(item.request))
        continue;
      const auto& step = steps[index];
      if (step.failure) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, step.failure, true);
        continue;
      }
      if (step.execution_plan.physical_width >=
          item.request->result.physical_execution_width) {
        item.request->result.physical_execution_width =
            step.execution_plan.physical_width;
        item.request->result.execution_plan =
            step.execution_plan.kind == TextExecutionPlanKind::kBatched
                ? "batched-w" +
                      std::to_string(step.execution_plan.physical_width)
                : (runner_pool->capacity() == 1 ? "serial-c1"
                                                : "serial-fallback");
      }
      item.request->result.draft_rounds += step.draft_rounds;
      item.request->result.draft_tokens += step.draft_tokens;
      item.request->result.draft_accepted_tokens += step.draft_accepted_tokens;
      item.request->result.lookup_tokens += step.lookup_tokens;
      item.request->result.lookup_accepted_tokens +=
          step.lookup_accepted_tokens;

      bool published = true;
      try {
        CheckPreviewResult(item.request, step);
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
        continue;
      }
      for (const auto& selection : step.selections) {
        if (!PublishDecodedSelection(item.request, selection)) {
          published = false;
          break;
        }
        if (item.request->stop_filter.stopped())
          break;
      }
      item.request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() -
                                                    item.decode_start)
              .count();
      LogDecodeProgress(item.request);
      if (!published || IsTerminal(item.request)) {
        continue;
      }
      try {
        if (item.request->stop_filter.stopped()) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStopSequence);
        } else if (step.stop) {
          PublishTerminalLogprobs(item.request, step.terminal_logprobs);
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStop);
        } else if (item.request->result.tokens.size() >=
                   item.request->token_limit) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kLength);
        }
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
      }
    }
  }

  [[nodiscard]] static bool HasDueDecoder(
      const std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    return std::any_of(decoding.begin(), decoding.end(),
                       [](const auto& request) { return request->decode_due; });
  }

  static void MarkAllDecodersDue(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding) {
    for (const auto& request : decoding) {
      request->decode_due = true;
    }
  }

  [[nodiscard]] static std::shared_ptr<ScheduledRequest> PopDecoder(
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      bool require_due) {
    const std::size_t candidates = decoding.size();
    for (std::size_t index = 0; index < candidates; ++index) {
      auto request = std::move(decoding.front());
      decoding.pop_front();
      if (!require_due || request->decode_due) {
        return request;
      }
      decoding.push_back(std::move(request));
    }
    auto request = std::move(decoding.front());
    decoding.pop_front();
    return request;
  }

  void CancelRemaining(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& waiting) noexcept {
    for (auto& [ticket, request] : admission_queue.CancelAll()) {
      (void)ticket;
      CompleteCancelled(request);
    }
    for (const auto& request : prefilling) {
      CompleteCancelled(request);
    }
    for (const auto& request : decoding) {
      CompleteCancelled(request);
    }
    for (const auto& request : waiting) {
      CompleteCancelled(request);
    }
    prefilling.clear();
    decoding.clear();
    waiting.clear();
  }

  // Merged MTP step: every resident decoder runs one multi-token (MTP)
  // decode step and the front prefill request's next chunk rides the same
  // verify pass (pool PrefillWithDecoders). Replaces the alternating
  // prefill-chunk / decode-step pair while a prefill and decoders coexist.
  // Returns false, with the decoders back in `decoding` untouched, when the
  // merge is refused; the caller then runs the ordinary pair.
  // On by default; MBUFO_MIXED_MTP=0 restores the alternating pair. The chunk
  // runs ForwardBatch's wide mode (fused prefill arithmetic), so a 512-token
  // chunk with three decoders takes ~523 ms against ~530 ms for the chunk
  // alone plus a decode step: during another request's prefill, decoders
  // emit ~33% more tokens and their mean inter-token gap falls ~20%; the
  // prefilling request's first token comes 2-5% later.
  bool TryStepMixedMtp(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing) {
    const bool enabled =
        core::engine::ProcessRuntimeConfig().scheduler.mixed_mtp;
    if (!enabled || prefilling.empty() || decoding.empty())
      return false;
    // Same service order as the unmerged path: a prefill that finishes in
    // one chunk goes ahead of a long prompt's later chunks.
    const auto chosen = PickPrefill(prefilling);
    auto prefill_req = *chosen;
    // Removes the chosen request from `prefilling` (its position may have
    // moved only through this function's own erase).
    const auto drop_prefill = [&] {
      const auto it =
          std::find(prefilling.begin(), prefilling.end(), prefill_req);
      if (it != prefilling.end())
        prefilling.erase(it);
    };
    if (!prefill_req->runner_request ||
        prefill_req->runner_request.SnapshotPending() ||
        CompleteIfStopped(prefill_req))
      return false;
    struct PreparedRequest {
      std::shared_ptr<ScheduledRequest> request;
      Clock::time_point decode_start;
      std::size_t remaining;
    };
    const std::size_t width = std::min<std::size_t>(decoding.size(), 8);
    std::vector<std::shared_ptr<ScheduledRequest>> taken;
    taken.reserve(width);
    for (std::size_t index = 0; index < width; ++index) {
      auto request = PopDecoder(decoding, false);
      request->decode_due = false;
      taken.push_back(std::move(request));
    }
    const auto requeue = [&](std::shared_ptr<ScheduledRequest> request) {
      if (IsTerminal(request))
        return;
      if (request->runner_request.SnapshotPending())
        capturing.push_back(std::move(request));
      else
        decoding.push_back(std::move(request));
    };
    std::vector<PreparedRequest> prepared;
    prepared.reserve(taken.size());
    for (const auto& request : taken) {
      if (CompleteIfStopped(request))
        continue;
      request->phase.store(TextRequestPhase::kDecoding,
                           std::memory_order_release);
      try {
        if (!PrepareFirstSnapshot(request))
          continue;
      } catch (...) {
        CompleteFailure(request, std::current_exception());
        continue;
      }
      prepared.push_back({
          .request = request,
          .decode_start = Clock::now(),
          .remaining = request->token_limit - request->result.tokens.size() +
                       (request->preview_token.has_value() ? 1 : 0),
      });
    }
    if (prepared.empty() || device_lost.load(std::memory_order_acquire)) {
      for (auto& request : taken)
        requeue(std::move(request));
      return false;
    }
    std::vector<TextRunnerPool::Request*> runner_requests;
    std::vector<std::size_t> max_tokens;
    runner_requests.reserve(prepared.size());
    max_tokens.reserve(prepared.size());
    for (const auto& item : prepared) {
      runner_requests.push_back(&item.request->runner_request);
      max_tokens.push_back(item.remaining);
    }
    const std::size_t budget =
        incremental_prefill_supported
            ? prefill_policy.decode_active_tokens
            : prefill_req->runner_request.prompt_tokens();
    if (!incremental_prefill_supported) {
      prefill_req->result.prefill_fallback_reason =
          "incremental_prefill_unavailable";
    }
    prefill_req->phase.store(TextRequestPhase::kPrefilling,
                             std::memory_order_release);
    const auto start = Clock::now();
    std::vector<TextDecodeStep> steps;
    std::optional<TextPrefillStep> chunk;
    ++prefill_req->result.mixed_step_attempts;
    for (const auto& item : prepared)
      ++item.request->result.mixed_step_attempts;
    try {
      chunk = prefill_req->runner_request.PrefillWithDecoders(
          budget, runner_requests, max_tokens, steps);
    } catch (...) {
      const auto failure = ClassifyFailure(std::current_exception());
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure);
      }
      drop_prefill();
      if (!CompleteIfStopped(prefill_req))
        CompleteFailure(prefill_req, failure);
      for (auto& request : taken)
        requeue(std::move(request));
      return true;
    }
    if (!chunk.has_value()) {
      ++prefill_req->result.mixed_step_refusals;
      for (const auto& item : prepared)
        ++item.request->result.mixed_step_refusals;
      for (auto& request : taken)
        requeue(std::move(request));
      return false;
    }
    ++prefill_req->result.mixed_step_hits;
    for (const auto& item : prepared) {
      ++item.request->result.mixed_step_hits;
      item.request->result.max_draft_batch_width = std::max(
          item.request->result.max_draft_batch_width, prepared.size());
    }
    for (auto& step : steps) {
      if (step.failure)
        step.failure = ClassifyFailure(std::move(step.failure));
    }
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      drop_prefill();
      CompleteFailure(prefill_req, device_lost_failure);
      return true;
    }
    // Decoders: StepMultiTokenDecodeBatch's per-lane settlement.
    const std::string execution_plan =
        "mixed-mtp-w" + std::to_string(prepared.size() + 1);
    if (MixedTraceEnabled())
      std::fprintf(stderr, "[mixed] mtp decodes=%zu chunk=%zu\n",
                   prepared.size(), chunk->consumed_tokens);
    for (std::size_t index = 0; index < prepared.size(); ++index) {
      const auto& item = prepared[index];
      if (CompleteIfStopped(item.request))
        continue;
      const auto& step = steps[index];
      if (step.failure) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, step.failure, true);
        continue;
      }
      item.request->result.physical_execution_width =
          std::max(item.request->result.physical_execution_width,
                   step.execution_plan.physical_width);
      item.request->result.execution_plan = execution_plan;
      item.request->result.draft_rounds += step.draft_rounds;
      item.request->result.draft_tokens += step.draft_tokens;
      item.request->result.draft_accepted_tokens += step.draft_accepted_tokens;
      item.request->result.lookup_tokens += step.lookup_tokens;
      item.request->result.lookup_accepted_tokens +=
          step.lookup_accepted_tokens;
      bool published = true;
      try {
        CheckPreviewResult(item.request, step);
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
        continue;
      }
      for (const auto& selection : step.selections) {
        if (!PublishDecodedSelection(item.request, selection)) {
          published = false;
          break;
        }
        if (item.request->stop_filter.stopped())
          break;
      }
      item.request->result.decode_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() -
                                                    item.decode_start)
              .count();
      LogDecodeProgress(item.request);
      if (!published || IsTerminal(item.request))
        continue;
      try {
        if (item.request->stop_filter.stopped()) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStopSequence);
        } else if (step.stop) {
          PublishTerminalLogprobs(item.request, step.terminal_logprobs);
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kStop);
        } else if (item.request->result.tokens.size() >=
                   item.request->token_limit) {
          CompleteSuccess(item.request,
                          TextGenerationBackend::FinishReason::kLength);
        }
      } catch (...) {
        CompleteFailure(item.request, std::current_exception());
      }
    }
    for (auto& request : taken)
      requeue(std::move(request));
    // Chunk: a prefill step. Attribute wall time by rows.
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    drop_prefill();
    if (chunk->interrupted) {
      if (!CompleteIfStopped(prefill_req))
        CompleteFailure(prefill_req,
                        std::make_exception_ptr(std::runtime_error(
                            "merged MTP prefill chunk failed")));
      return true;
    }
    const double chunk_ms =
        elapsed_ms * static_cast<double>(chunk->consumed_tokens) /
        static_cast<double>(chunk->consumed_tokens + prepared.size());
    FinishPrefillStep(prefill_req, *chunk, chunk_ms, true);
    if (!IsTerminal(prefill_req)) {
      if (prefill_req->runner_request.SnapshotPending())
        capturing.push_back(prefill_req);
      else if (prefill_req->runner_request.prefill_complete()) {
        prefill_req->decode_due = true;
        decoding.push_back(prefill_req);
      } else {
        prefilling.push_back(prefill_req);
      }
    }
    return true;
  }

  // Several prefilling requests (no decoder has emitted yet) advance one chunk
  // each in ONE backend pass; the rows are concatenated so every weight is read
  // once instead of once per request. Returns false (nothing consumed) when the
  // runner refuses or fewer than two requests can join: the caller then runs
  // the ordinary single-prefill step.
  bool TryStepMultiPrefill(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing) {
    if (runner_plan.joint_prefill == nullptr || prefilling.size() < 2 ||
        !incremental_prefill_supported)
      return false;
    constexpr std::size_t kMaxJoin = 8;
    std::vector<std::shared_ptr<ScheduledRequest>> picked;
    std::vector<TextRunnerPool::Request*> reqs;
    std::size_t budget = 0;
    for (const auto& r : prefilling) {
      if (picked.size() == kMaxJoin)
        break;
      if (!r->runner_request || r->runner_request.SnapshotPending() ||
          IsTerminal(r) || CancellationRequested(r))
        continue;
      picked.push_back(r);
      reqs.push_back(&r->runner_request);
      budget = std::max(budget, r->runner_request.prompt_tokens());
    }
    if (picked.size() < 2)
      return false;
    if (device_lost.load(std::memory_order_acquire))
      return false;
    for (const auto& r : picked)
      r->phase.store(TextRequestPhase::kPrefilling, std::memory_order_release);
    const auto start = Clock::now();
    std::vector<std::optional<TextPrefillStep>> steps;
    try {
      steps = TextRunnerPool::Request::PrefillMany(reqs, budget);
    } catch (...) {
      const auto failure = ClassifyFailure(std::current_exception());
      for (const auto& r : picked) {
        prefilling.erase(std::find(prefilling.begin(), prefilling.end(), r));
        if (!CompleteIfStopped(r))
          CompleteFailure(r, failure);
      }
      return true;
    }
    std::size_t consumed_total = 0;
    for (const auto& s : steps)
      if (s.has_value())
        consumed_total += s->consumed_tokens;
    if (consumed_total == 0)
      return false;
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    if (MixedTraceEnabled())
      std::fprintf(stderr, "[multi-prefill] lanes=%zu rows=%zu ms=%.0f\n",
                   picked.size(), consumed_total, elapsed_ms);
    for (std::size_t i = 0; i < picked.size(); ++i) {
      if (!steps[i].has_value())
        continue;
      auto request = picked[i];
      prefilling.erase(std::find(prefilling.begin(), prefilling.end(), request));
      const double share = elapsed_ms *
                           static_cast<double>(steps[i]->consumed_tokens) /
                           static_cast<double>(consumed_total);
      FinishPrefillStep(request, *steps[i], share, false, false);
      if (!IsTerminal(request)) {
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
        } else if (request->runner_request.prefill_complete()) {
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          prefilling.push_back(std::move(request));
        }
      }
    }
    return true;
  }
  // Mixed prefill+decode step (P3): one prefill chunk rides the same batch
  // as plain decodes via pool PrefillWithCoworkers. Returns true when handled
  // (merged, or legacy-fallback completed inline); false runs the legacy
  // StepPrefill alone. Gated by MBUFO_MIXED_BATCH; MTP-speculative batches and
  // snapshot/checkpoint states fall through untouched. Prepared decodes are
  // never resampled: refusal reuses them through ExecutePreparedDecodeBatch.
  bool TryStepMixedBatch(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling,
      std::deque<std::shared_ptr<ScheduledRequest>>& decoding,
      std::deque<std::shared_ptr<ScheduledRequest>>& capturing) {
    if (!mixed_prefill_decode_supported || runner_plan.mixed == nullptr)
      return false;
    const bool mixed_batches =
        core::engine::ProcessRuntimeConfig().scheduler.mixed_batch;
    if (!mixed_batches)
      return false;
    auto& prefill_req = prefilling.front();
    if (prefill_req->runner_request.SnapshotPending())
      return false;
    // Mirror StepDecodeBatch routing: speculative multi-token batches keep
    // their own path; only plain-routed decodes merge.
    {
      const auto plan = runner_pool->SelectDecodePlan(decoding.size());
      if (batched_multi_token_decode &&
          (batched_multi_token_decode_max_width == 0 ||
           plan.physical_width <= batched_multi_token_decode_max_width))
        return TryStepMixedMtp(prefilling, decoding, capturing);
    }
    // Prepare plain decodes (same loop as StepDecodeBatch; sampling runs once
    // and is never redone on fallback).
    std::vector<PreparedDecode> prepared;
    prepared.reserve(decoding.size());
    for (const auto& request : decoding) {
      try {
        const auto decode_start = PrepareDecode(request);
        if (decode_start.has_value()) {
          prepared.push_back({request, *decode_start});
        }
      } catch (...) {
        CompleteFailure(request, std::current_exception());
      }
    }
    if (prepared.empty())
      return false;
    if (device_lost.load(std::memory_order_acquire)) {
      for (const auto& item : prepared)
        CompleteFailure(item.request, device_lost_failure);
      CompleteFailure(prefill_req, device_lost_failure);
      return true;
    }
    std::vector<TextRunnerPool::Request*> decode_reqs;
    decode_reqs.reserve(prepared.size());
    for (const auto& item : prepared) {
      decode_reqs.push_back(&item.request->runner_request);
    }
    std::vector<std::exception_ptr> failures(decode_reqs.size());
    // Budget mirrors StepPrefill with decoder_runnable=true.
    const bool bounded_prefill = incremental_prefill_supported;
    const std::size_t budget =
        bounded_prefill ? prefill_policy.decode_active_tokens
                        : prefill_req->runner_request.prompt_tokens();
    if ((runner_pool->capacity() > 1) && !incremental_prefill_supported) {
      prefill_req->result.prefill_fallback_reason =
          "incremental_prefill_unavailable";
    }
    const auto start = Clock::now();
    std::optional<TextPrefillStep> step;
    ++prefill_req->result.mixed_step_attempts;
    for (const auto& item : prepared)
      ++item.request->result.mixed_step_attempts;
    try {
      step = prefill_req->runner_request.PrefillWithCoworkers(
          budget, decode_reqs, failures);
    } catch (...) {
      const auto failure = ClassifyFailure(std::current_exception());
      for (const auto& item : prepared) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failure);
      }
      CompleteFailure(prefill_req, failure);
      MarkAllDecodersDue(decoding);
      return true;
    }
    if (!step.has_value()) {
      ++prefill_req->result.mixed_step_refusals;
      for (const auto& item : prepared)
        ++item.request->result.mixed_step_refusals;
      // Legacy fallback on the same prepared list (no re-sampling), then the
      // prefill chunk alone: today's tick-tock for one round.
      ExecutePreparedDecodeBatch(prepared);
      auto request = std::move(prefilling.front());
      prefilling.pop_front();
      StepPrefill(request, true);
      if (!IsTerminal(request)) {
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
        } else if (request->runner_request.prefill_complete()) {
          decoding.push_back(std::move(request));
        } else {
          prefilling.push_back(std::move(request));
        }
      }
      MarkAllDecodersDue(decoding);
      return true;
    }
    // Merged post: decodes like a decode batch (mixed label), chunk like a
    // prefill step. Per-lane failures split exactly like StepDecodeBatch.
    const auto plan = runner_pool->SelectDecodePlan(prepared.size());
    for (auto& failure : failures) {
      if (failure)
        failure = ClassifyFailure(std::move(failure));
      if (device_lost.load(std::memory_order_acquire)) {
        for (const auto& item : prepared)
          CompleteFailure(item.request, device_lost_failure);
        CompleteFailure(prefill_req, device_lost_failure);
        return true;
      }
    }
    ++prefill_req->result.mixed_step_hits;
    for (const auto& item : prepared)
      ++item.request->result.mixed_step_hits;
    const std::string execution_plan =
        "mixed-w" + std::to_string(plan.physical_width);
    if (MixedTraceEnabled())
      std::fprintf(stderr, "[mixed] plain decodes=%zu chunk=%zu\n",
                   prepared.size(), step->consumed_tokens);
    for (std::size_t i = 0; i < prepared.size(); ++i) {
      const auto& item = prepared[i];
      if (failures[i]) {
        if (!CompleteIfStopped(item.request))
          CompleteFailure(item.request, failures[i], true);
        continue;
      }
      item.request->result.physical_execution_width = std::max(
          item.request->result.physical_execution_width, plan.physical_width);
      item.request->result.execution_plan = execution_plan;
      FinishAdvanced(item.request, item.decode_start);
    }
    // Attribute wall time by rows (chunk share vs decode rows); the legacy
    // StepPrefill records pure-chunk time.
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    const double chunk_ms =
        elapsed_ms * static_cast<double>(step->consumed_tokens) /
        static_cast<double>(step->consumed_tokens + prepared.size());
    {
      auto request = std::move(prefilling.front());
      prefilling.pop_front();
      FinishPrefillStep(request, *step, chunk_ms, true);
      if (!IsTerminal(request)) {
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
        } else if (request->runner_request.prefill_complete()) {
          decoding.push_back(std::move(request));
        } else {
          prefilling.push_back(std::move(request));
        }
      }
    }
    MarkAllDecodersDue(decoding);
    return true;
  }

  // Pick the next resident prefill to advance. Shorter remaining work goes
  // first, except for a bounded round-robin turn: after a request receives a
  // chunk, the next different request gets one turn before it may continue.
  // That preserves the newcomers' first slice without letting a stream of
  // arrivals starve a long prompt; aging then promotes it outright. Only the
  // service order between independent requests changes (each request's own
  // token sequence is untouched, so greedy output is byte-identical). Touches
  // no lease, cache entry, or the mixed/speculative step (avoids the three
  // measured admission-nest death causes).
  std::deque<std::shared_ptr<ScheduledRequest>>::iterator PickPrefill(
      std::deque<std::shared_ptr<ScheduledRequest>>& prefilling) {
    // Shortest remaining first (minimises mean time to first token), with
    // aging: a prompt that waited while others prefilled kPrefillAging times
    // its own remaining tokens goes before every shorter non-unit peer, so a
    // stream of shorter prompts delays it by at most that much work. A prompt
    // one bounded unit finishes goes first even ahead of an aged one, which
    // would otherwise take every unit in unit-sized passes while short peers
    // wait. Only the service order between independent requests changes (each
    // request's own token sequence is untouched, so output is byte-identical).
    constexpr std::size_t kPrefillAging = 2;
    const std::size_t budget = prefill_policy.decode_active_tokens;
    const auto rank = [&](const std::shared_ptr<ScheduledRequest>& r) {
      const std::size_t remaining = r->runner_request.prompt_tokens() -
                                    r->runner_request.prefill_position();
      const std::size_t waited = prefilled_tokens - r->prefill_mark -
                                 r->result.prefill_tokens;
      if (waited >= kPrefillAging * remaining && remaining > budget)
        return std::tuple(0, std::size_t{0}, r->id);
      if (remaining <= budget)
        return std::tuple(1, remaining, r->id);
      // The last-served long prefill yields one turn to a peer. This matches
      // the pre-SPF round-robin behavior for equal long prompts while still
      // letting the aged request above win outright.
      if (r->id == last_prefill_request_id)
        return std::tuple(3, remaining, r->id);
      return std::tuple(2, remaining, r->id);
    };
    auto best = prefilling.begin();
    while (best != prefilling.end() &&
           (!*best || !(*best)->runner_request))
      ++best;
    if (best == prefilling.end())
      return prefilling.begin();
    auto best_rank = rank(*best);
    for (auto it = std::next(best); it != prefilling.end(); ++it) {
      if (!*it || !(*it)->runner_request)
        continue;
      const auto candidate = rank(*it);
      if (candidate < best_rank) {
        best = it;
        best_rank = candidate;
      }
    }
    return best;
  }

  void Run(const std::stop_token& stop_token) noexcept {
    std::deque<std::shared_ptr<ScheduledRequest>> prefilling;
    std::deque<std::shared_ptr<ScheduledRequest>> decoding;
    std::deque<std::shared_ptr<ScheduledRequest>> capturing;
    // Cold requests waiting for a resident prefill of their shared prefix.
    std::deque<std::shared_ptr<ScheduledRequest>> waiting;
    while (!stop_token.stop_requested()) {
      if (device_lost.load(std::memory_order_acquire))
        break;
      loop_working.store(true, std::memory_order_relaxed);
      if (admission_queue.queued() == 0)
        starved_decode_deferrals = 0;
      ProcessQueuedCancellations();

      for (std::size_t count = capturing.size(); count != 0; --count) {
        auto request = std::move(capturing.front());
        capturing.pop_front();
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
          continue;
        }
        progress.fetch_add(1, std::memory_order_relaxed);
        if (!CompleteIfStopped(request)) {
          if (request->runner_request.prefill_complete()) {
            // Its capture already waited through peer prefill. Resume it
            // before another bounded chunk, as for any due decoder.
            request->decode_due = true;
            decoding.push_back(std::move(request));
          } else {
            prefilling.push_back(std::move(request));
          }
        }
      }
      Admit(prefilling, decoding, capturing, waiting, stop_token);
      if (device_lost.load(std::memory_order_acquire))
        break;
      if (prefilling.empty() && decoding.empty()) {
        const auto wake = [&] {
          return stop_token.stop_requested() || admission_queue.stopping() ||
                 admission_queue.device_lost() ||
                 (admission_queue.queued() != 0 &&
                  capturing.size() + waiting.size() < runner_pool->capacity());
        };
        if (capturing.empty() && waiting.empty()) {
          // Only the idle wait has a timer. Arrival interrupts it immediately;
          // no clock checks or device polling are added to active work units.
          while (!wake()) {
            const bool woken = admission_queue.WaitIdleFor(
                scheduler_policy.device_probe_interval, wake,
                [&] { loop_working.store(false, std::memory_order_relaxed); },
                [&] {
                  progress.fetch_add(1, std::memory_order_relaxed);
                  loop_working.store(true, std::memory_order_relaxed);
                });
            if (woken || wake())
              break;
            try {
              runner_pool->runner().Idle();
              if (runner_pool->runner().PollDevice() ==
                  TextModelRunner::DeviceProbeStatus::kLost)
                MarkDeviceLost("idle device probe failed");
            } catch (...) {
              // An inconclusive probe must not kill a usable model.
            }
            if (device_lost.load(std::memory_order_acquire))
              break;
          }
        } else {
          admission_queue.WaitIdleFor(std::chrono::milliseconds(1), wake);
        }
        continue;
      }

      progress.fetch_add(1, std::memory_order_relaxed);
      const bool due_decoder = HasDueDecoder(decoding);
      const std::size_t resident_count = prefilling.size() + decoding.size();
      const bool preparing_multi_token_batch =
          multi_token_decode && resident_count > 1 && !prefilling.empty() &&
          runner_pool->SelectDecodePlan(resident_count).kind ==
              TextExecutionPlanKind::kBatched;
      if (preparing_multi_token_batch) {
        for (const auto& pending : prefilling) {
          pending->runner_request.PrepareBatchExecution();
        }
        for (const auto& ready : decoding) {
          ready->runner_request.PrepareBatchExecution();
        }
      }
      // Give simultaneous new requests one bounded chunk to form their first
      // batch. Once decoding starts, every due decoder runs before more
      // prefill.
      const bool assemble_initial_batch =
          preparing_multi_token_batch &&
          consecutive_active_prefill_chunks == 0 &&
          prefilling.front()->runner_request.prompt_tokens() -
                  prefilling.front()->runner_request.prefill_position() <=
              prefill_policy.decode_active_tokens &&
          std::all_of(decoding.begin(), decoding.end(),
                      [](const auto& request) {
                        return request->result.tokens.empty();
                      });
      // Anti-starvation preemption: while a request waits for a session
      // slot, drain the resident decoders (each frees its session on
      // completion) ahead of advancing a long prefill chunk, so the waiting
      // request is admitted as soon as any resident finishes. Bounded so a
      // long prefill is never starved; touches no lease, cache entry, or the
      // mixed/speculative step, so greedy output stays byte-identical.
      // Only drain when some resident decoder is within 64 tokens of its
      // limit, so a session will actually free soon; otherwise (e.g. all
      // residents are long-output) deferring the prefill would only add
      // latency without releasing a slot.
      const bool near_done_decoder = std::any_of(
          decoding.begin(), decoding.end(), [](const auto& request) {
            return request->result.tokens.size() + 64 >= request->token_limit;
          });
      if (admission_queue.queued() != 0 && !decoding.empty() && !due_decoder &&
          near_done_decoder && starved_decode_deferrals < 32) {
        ++starved_decode_deferrals;
        MarkAllDecodersDue(decoding);
        continue;
      }
      if (!prefilling.empty() && !decoding.empty() &&
          (!due_decoder || assemble_initial_batch)) {
        if (assemble_initial_batch
                ? runner_plan.joint_prefill != nullptr &&
                      runner_pool->runner()
                          .Descriptor()
                          .capabilities.shared_prefill_chunks &&
                      TryStepMultiPrefill(prefilling, decoding, capturing)
                : TryStepMixedBatch(prefilling, decoding, capturing)) {
          continue;
        }
        auto chosen = PickPrefill(prefilling);
        auto request = std::move(*chosen);
        prefilling.erase(chosen);
        StepPrefill(request, true, false, &decoding, &capturing);
        if (!IsTerminal(request)) {
          if (request->runner_request.SnapshotPending()) {
            capturing.push_back(std::move(request));
          } else if (request->runner_request.prefill_complete()) {
            decoding.push_back(std::move(request));
          } else {
            prefilling.push_back(std::move(request));
          }
        }
        MarkAllDecodersDue(decoding);
        continue;
      }

      if (!decoding.empty()) {
        const std::size_t candidate_count =
            due_decoder
                ? static_cast<std::size_t>(std::count_if(
                      decoding.begin(), decoding.end(),
                      [](const auto& request) { return request->decode_due; }))
                : decoding.size();
        const auto plan = runner_pool->SelectDecodePlan(candidate_count);
        const std::size_t batch_size =
            plan.kind == TextExecutionPlanKind::kBatched
                ? std::min(candidate_count, plan.physical_width)
                : 1;
        std::vector<std::shared_ptr<ScheduledRequest>> batch;
        batch.reserve(batch_size);
        for (std::size_t index = 0; index < batch_size; ++index) {
          auto request = PopDecoder(decoding, due_decoder);
          request->decode_due = false;
          batch.push_back(std::move(request));
        }
        StepDecodeBatch(batch);
        for (auto& request : batch) {
          if (!IsTerminal(request)) {
            if (request->runner_request.SnapshotPending())
              capturing.push_back(std::move(request));
            else
              decoding.push_back(std::move(request));
          }
        }
        continue;
      }

      if (TryStepMultiPrefill(prefilling, decoding, capturing))
        continue;
      auto chosen = PickPrefill(prefilling);
      auto request = std::move(*chosen);
      prefilling.erase(chosen);
      const bool short_peer_waiting = std::any_of(
          prefilling.begin(), prefilling.end(), [&](const auto& peer) {
            return peer->runner_request.prompt_tokens() -
                       peer->runner_request.prefill_position() <=
                   prefill_policy.decode_active_tokens;
          });
      StepPrefill(request, false, !capturing.empty() || short_peer_waiting,
                  nullptr, nullptr, prefilling.empty() && waiting.empty());
      if (!IsTerminal(request)) {
        if (request->runner_request.SnapshotPending()) {
          capturing.push_back(std::move(request));
        } else if (request->runner_request.prefill_complete()) {
          request->decode_due = true;
          decoding.push_back(std::move(request));
        } else {
          prefilling.push_back(std::move(request));
        }
      }
    }
    for (auto& request : capturing)
      decoding.push_back(std::move(request));
    CancelRemaining(prefilling, decoding, waiting);
  }

  std::shared_ptr<TextRunnerPool> runner_pool;
  TextPrefillPolicy prefill_policy;
  TextSchedulerPolicy scheduler_policy;
  detail::PublicationWaitEstimate publication_prefill;
  std::shared_ptr<OutputBudget> output_budget;
  std::shared_ptr<SessionTable> sessions;
  RunnerPlan runner_plan;
  bool incremental_prefill_supported{false};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  bool batched_multi_token_decode{false};
  bool mixed_prefill_decode_supported{false};
  std::size_t batched_multi_token_decode_max_width{0};
  core::AdmissionQueue<std::shared_ptr<ScheduledRequest>> admission_queue;
  std::atomic<bool> device_lost{false};
  const std::exception_ptr device_lost_failure =
      std::make_exception_ptr(TextGenerationError(
          TextGenerationErrorCode::kDeviceLost, kDeviceLostMessage));
  std::vector<std::shared_ptr<ScheduledRequest>> device_lost_requests;
  std::size_t consecutive_active_prefill_chunks{0};
  std::size_t starved_decode_deferrals{0};
  // Prompt tokens prefilled since startup; prompts age by others' share.
  std::size_t prefilled_tokens{0};
  std::uint64_t last_prefill_request_id{0};
  // Smoothed prefill rate (tokens/s) of this model, learned from bounded steps; sizes a lone prefill's step to ~3 s.
  double solo_prefill_tps{0.0};
  std::atomic<std::uint64_t> next_request_id{1};
  // Written by the scheduler thread and read by the stall monitor. `progress`
  // advances when a request is admitted, a work unit starts, a pending
  // capture completes or an idle wait returns; `loop_working` is false only
  // inside that idle wait. A loop that only polls a capture which never
  // completes makes no progress.
  std::atomic<std::uint64_t> progress{0};
  std::atomic<bool> loop_working{false};
  std::jthread worker;
  std::jthread stall_monitor;
  std::atomic<bool> stopped_{false};
};

TextGenerationScheduler::Request::Request() = default;

TextGenerationScheduler::Request::Request(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TextGenerationScheduler::Request::~Request() {
  Cancel();
}

TextGenerationScheduler::Request::Request(Request&&) noexcept = default;

TextGenerationScheduler::Request& TextGenerationScheduler::Request::operator=(
    Request&& other) noexcept {
  if (this != &other) {
    Cancel();
    impl_ = std::move(other.impl_);
  }
  return *this;
}

TextGenerationScheduler::Request::operator bool() const noexcept {
  return impl_ != nullptr && impl_->request != nullptr;
}

std::uint64_t TextGenerationScheduler::Request::id() const noexcept {
  return *this ? impl_->request->id : 0;
}

TextRequestPhase TextGenerationScheduler::Request::phase() const noexcept {
  return *this ? impl_->request->phase.load(std::memory_order_acquire)
               : TextRequestPhase::kTerminal;
}

TextGenerationScheduler::Result TextGenerationScheduler::Request::Wait(
    const TokenCallback& on_token, const ProgressCallback& on_progress,
    const StartCallback& on_start) {
  if (!*this) {
    throw std::logic_error("text scheduler request is empty");
  }
  if (impl_->waited) {
    throw std::logic_error("text scheduler request was already consumed");
  }
  impl_->waited = true;

  bool deliver_pieces = true;
  // Only streams with a start consumer use the queue deadline.
  bool started = !on_start || !impl_->request->publish_token_pieces;
  bool consumer_cancelled = false;
  std::exception_ptr callback_failure;
  Result result;
  std::exception_ptr scheduler_failure;

  while (true) {
    OutputPiece piece;
    std::optional<TextGenerationBackend::PromptProgress> progress;
    bool start = false;
    bool has_piece = false;
    bool terminal = false;
    {
      std::unique_lock<std::mutex> lock(impl_->request->output_mutex);
      const auto ready = [&] {
        return impl_->request->terminal ||
               (!started && impl_->request->admitted) ||
               impl_->request->pending_progress.has_value() ||
               !impl_->request->output_pieces.empty();
      };
      if (started) {
        impl_->request->output_condition.wait(lock, ready);
      } else {
        // A request still queued at the deadline also starts, so transport
        // keepalives can run while it waits.
        const bool woke = impl_->request->output_condition.wait_until(
            lock, impl_->request->stream_start_deadline, ready);
        // Admission precedes this request's progress and output, even when
        // it also failed before the consumer woke.
        start = !woke || impl_->request->admitted;
      }
      if (start) {
        // Delivered below, before any progress or output.
      } else if (impl_->request->pending_progress.has_value()) {
        progress = std::exchange(impl_->request->pending_progress, {});
      } else if (!impl_->request->output_pieces.empty()) {
        has_piece = true;
        const std::size_t piece_bytes =
            QueuedPieceCost(impl_->request->output_pieces.front());
        piece = std::move(impl_->request->output_pieces.front());
        impl_->request->output_pieces.pop_front();
        impl_->request->buffered_output_bytes -= piece_bytes;
        impl_->request->output_budget->Release(piece_bytes);
      } else if (impl_->request->terminal) {
        result = impl_->request->result;
        scheduler_failure = impl_->request->failure;
        terminal = true;
      }
    }

    const auto deliver = [&](const auto& callback, const auto& value) {
      try {
        if (!callback(value)) {
          consumer_cancelled = true;
          deliver_pieces = false;
          Cancel();
        }
      } catch (...) {
        callback_failure = std::current_exception();
        deliver_pieces = false;
        Cancel();
      }
    };
    if (start) {
      started = true;
      if (deliver_pieces)
        deliver([&](bool) { return on_start(); }, true);
      continue;
    }
    if (progress.has_value() && deliver_pieces && on_progress) {
      deliver(on_progress, *progress);
    }
    if (has_piece && deliver_pieces && on_token) {
      deliver([&](const TokenPiece& p) { return on_token->OnPiece(p); },
              TokenPiece(piece.text,
                         piece.logprobs ? &*piece.logprobs : nullptr));
    }
    if (terminal) {
      break;
    }
  }

  if (consumer_cancelled) {
    result.cancelled = true;
    result.finish_reason = TextGenerationBackend::FinishReason::kCancelled;
  }
  if (impl_->trace.has_value()) {
    WriteGenerationTrace(
        *std::exchange(impl_->trace, std::nullopt), result,
        callback_failure != nullptr ? callback_failure : scheduler_failure);
  }
  if (callback_failure != nullptr) {
    std::rethrow_exception(callback_failure);
  }
  if (scheduler_failure != nullptr) {
    std::rethrow_exception(scheduler_failure);
  }
  return result;
}

void TextGenerationScheduler::Request::Cancel() noexcept {
  if (*this && !IsTerminal(impl_->request)) {
    impl_->request->cancellation_requested.store(true,
                                                 std::memory_order_release);
  }
}

TextGenerationScheduler::TextGenerationScheduler(
    std::shared_ptr<TextRunnerPool> runner_pool,
    TextPrefillPolicy prefill_policy, TextSchedulerPolicy scheduler_policy)
    : impl_(std::make_unique<Impl>(std::move(runner_pool), prefill_policy,
                                   scheduler_policy)) {}

TextGenerationScheduler::~TextGenerationScheduler() = default;

void TextGenerationScheduler::Stop() { impl_->Stop(); }

TextRunnerPool& TextGenerationScheduler::runner_pool() noexcept {
  return *impl_->runner_pool;
}

const TextModelRunner& TextGenerationScheduler::runner() const noexcept {
  return impl_->runner_pool->runner();
}

std::size_t TextGenerationScheduler::capacity() const noexcept {
  return impl_->runner_pool->capacity();
}

bool TextGenerationScheduler::device_lost() const noexcept {
  return impl_->device_lost.load(std::memory_order_acquire);
}

std::vector<TextGenerationScheduler::SessionState>
TextGenerationScheduler::SessionStates() const {
  return impl_->SessionSnapshot();
}

std::optional<DiskCacheSnapshot> TextGenerationScheduler::ListDiskCache() const {
  return impl_->runner_pool ? impl_->runner_pool->ListDiskCache()
                            : std::nullopt;
}

DiskCacheDeleteResult TextGenerationScheduler::RetireDiskCache(
    const std::vector<std::uint64_t>& ids, bool delete_all,
    bool delete_incompatible) {
  return impl_->runner_pool
             ? impl_->runner_pool->RetireDiskCache(ids, delete_all,
                                                   delete_incompatible)
             : DiskCacheDeleteResult{};
}

std::size_t TextGenerationScheduler::buffered_output_bytes() const noexcept {
  return impl_->output_budget->buffered_bytes.load(std::memory_order_relaxed);
}

std::size_t TextGenerationScheduler::max_buffered_output_bytes()
    const noexcept {
  return impl_->output_budget->max_buffered_bytes.load(
      std::memory_order_relaxed);
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces) {
  return Submit(std::move(prompt), max_tokens, sampling, is_cancelled,
                publish_token_pieces, RequestMetadata{});
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    const sampling::SamplingConfig& sampling,
    const CancellationCheck& is_cancelled, bool publish_token_pieces,
    RequestMetadata metadata) {
  if (prompt.empty()) {
    throw std::invalid_argument("text scheduler prompt must not be empty");
  }
  const auto context = impl_->runner_pool->runner().Descriptor().max_context;
  if (prompt.size() >= context) {
    throw std::length_error("prompt has " + std::to_string(prompt.size()) +
                            " tokens but the context is " +
                            std::to_string(context) +
                            "; increase --context or shorten the conversation");
  }
  const std::size_t available = context - prompt.size();
  sampling.Validate();
  ValidateStopSequences(metadata.stop_sequences);
  if (!metadata.stop_sequences.empty() && !impl_->incremental_text_is_exact)
    throw std::invalid_argument(
        "stop sequences require exact incremental token decoding");

  auto request = std::make_shared<ScheduledRequest>();
  if (metadata.stop_at_eos && impl_->incremental_text_is_exact) {
    for (const char* marker :
         {"<|im_start|>user", "<|im_start|>assistant", "<|im_start|>system"}) {
      if (metadata.stop_sequences.size() >= kMaxStopSequences) break;
      if (std::ranges::find(metadata.stop_sequences, marker) ==
          metadata.stop_sequences.end()) {
        metadata.stop_sequences.emplace_back(marker);
      }
    }
  }
  request->stop_filter = StopSequenceFilter(std::move(metadata.stop_sequences));
  request->id = impl_->next_request_id.fetch_add(1, std::memory_order_relaxed);
  request->client_id =
      metadata.client_id.empty() ? "anonymous" : std::move(metadata.client_id);
  request->result.prompt_tokens = prompt.size();
  request->result.token_metrics_recorded = true;
  request->result.client_id = request->client_id;
  request->result.configured_active_prefill_tokens =
      impl_->prefill_policy.decode_active_tokens;
  request->result.requested_logical_concurrency =
      impl_->runner_pool->capacity();
  request->result.execution_plan =
      impl_->runner_pool->capacity() == 1 ? "serial-c1" : "serial-fallback";
  request->prompt = std::move(prompt);
  request->prompt_context = std::move(metadata.prompt_context);
  request->cache_prompt = metadata.cache_prompt;
  request->cache_capture = metadata.cache_capture;
  request->cache_prefix_tokens = metadata.cache_prefix_tokens;
  request->stop_at_eos = metadata.stop_at_eos;
  request->token_limit =
      max_tokens > 0 ? std::min(max_tokens, available) : available;
  request->sampling = sampling;
  request->external_cancellation = is_cancelled;
  request->publish_token_pieces = publish_token_pieces;
  request->publish_prompt_progress =
      publish_token_pieces && metadata.return_progress;
  request->request_start = metadata.request_start;
  request->stream_start_deadline =
      request->request_start + impl_->scheduler_policy.stream_start_delay;
  request->deadline = metadata.deadline;
  if (!request->deadline.has_value() &&
      impl_->scheduler_policy.request_timeout.count() > 0) {
    request->deadline =
        request->request_start + impl_->scheduler_policy.request_timeout;
  }
  request->max_output_bytes =
      impl_->scheduler_policy.max_output_bytes_per_request;
  request->max_buffered_output_bytes =
      impl_->scheduler_policy.max_buffered_output_bytes_per_request;
  request->output_budget = impl_->output_budget;
  request->sessions = impl_->sessions;

  // Decoded before the enqueue below hands the prompt to the scheduler thread.
  std::optional<GenerationTrace> trace;
  if (Trace::Enabled()) {
    trace = StartGenerationTrace(*request, impl_->runner_pool->runner());
  }

  // A refusal is reported and thrown after the lock below is released.
  // Admission-line inputs are snapshotted under the queue mutex and the
  // messages are assembled after the unlock: the timestamp and stderr write
  // behind Logger::Debug must not serialize every other Submit() behind this
  // one. The counters are the only mutable state read; `client_id`, the
  // limits and the submit depths written below are never rewritten by the
  // worker thread, and the refused request was never enqueued, so nothing
  // else can observe them in between.
  bool refused = false;
  TextGenerationErrorCode refusal_code = TextGenerationErrorCode::kQueueFull;
  std::string refusal_message;
  std::string_view refusal_reason;  // empty when the request was admitted
  std::size_t decision_queued = 0;
  std::size_t decision_client_queued = 0;
  // Snapshot for the admission log: once the block below unlocks, the
  // scheduler thread owns the request and moves `prompt` out of it, so any
  // later read of the vector would race even though the shared_ptr survives.
  const std::size_t admitted_prompt_tokens = request->prompt.size();
  const auto submit_res = impl_->admission_queue.SubmitPayload(
      request->client_id, request, request->deadline,
      [&](std::uint64_t ticket, std::size_t q_depth, std::size_t cq_depth) {
        request->admission_ticket = ticket;
        request->result.queue_depth_at_submit = q_depth;
        request->result.client_queue_depth_at_submit = cq_depth;
      });
  if (submit_res.ticket == 0) {
    if (submit_res.reject == core::AdmissionRejectReason::kStopping) {
      throw TextGenerationError(TextGenerationErrorCode::kSchedulerStopping,
                                "text generation scheduler is stopping");
    }
    if (submit_res.reject == core::AdmissionRejectReason::kDeviceLost ||
        impl_->device_lost.load(std::memory_order_acquire)) {
      throw TextGenerationError(TextGenerationErrorCode::kDeviceLost,
                                kDeviceLostMessage);
    }
    refused = true;
    decision_queued = submit_res.queued_depth;
    decision_client_queued = submit_res.client_queued_depth;
    if (submit_res.reject == core::AdmissionRejectReason::kClientQueueFull) {
      refusal_code = TextGenerationErrorCode::kClientQueueFull;
      refusal_message = "text generation client pending queue is full";
      refusal_reason = "client_quota";
    } else {
      refusal_code = TextGenerationErrorCode::kQueueFull;
      refusal_message = "text generation pending queue is full";
      refusal_reason = "queue_full";
    }
  } else {
    decision_queued = submit_res.queued_depth;
    decision_client_queued = submit_res.client_queued_depth;
  }
  if (refused) {
    if (Logger::Enabled(LogLevel::kDebug)) {
      const bool quota = refusal_reason == "client_quota";
      std::string detail =
          "event=admission_refused reason=" + std::string(refusal_reason) +
          " queued=" + std::to_string(decision_queued);
      if (quota) {
        detail += " client_queued=" + std::to_string(decision_client_queued);
      }
      detail +=
          " limit=" +
          std::to_string(
              quota ? impl_->scheduler_policy.max_pending_requests_per_client
                    : impl_->scheduler_policy.max_pending_requests) +
          " client_id=" + request->client_id;
      Logger::Debug("scheduler", detail);
    }
    throw TextGenerationError(refusal_code, refusal_message);
  }
  // Emitted after the notification, not between the enqueue and it: these
  // lines allocate, and a failure there would throw out of Submit for a
  // request the scheduler is already running. The counters are the locals
  // snapshotted above; every other value read here is immutable after Submit
  // set it up, so the worker thread cannot interleave with this line's reads.
  if (Logger::Enabled(LogLevel::kDebug)) {
    Logger::Debug(
        "scheduler",
        "event=admitted request=" + std::to_string(request->id) +
            " client_id=" + request->client_id +
            " queued=" + std::to_string(decision_queued) +
            " client_queued=" + std::to_string(decision_client_queued) +
            " prompt_tokens=" + std::to_string(admitted_prompt_tokens) +
            " max_tokens=" + std::to_string(request->token_limit));
  }
  auto handle = std::make_unique<Request::Impl>(std::move(request));
  handle->trace = std::move(trace);
  return Request(std::move(handle));
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces);
}

TextGenerationScheduler::Request TextGenerationScheduler::Submit(
    std::vector<TextRunnerToken> prompt, std::size_t max_tokens,
    float temperature, const CancellationCheck& is_cancelled,
    bool publish_token_pieces, RequestMetadata metadata) {
  sampling::SamplingConfig config;
  config.temperature = temperature;
  return Submit(std::move(prompt), max_tokens, config, is_cancelled,
                publish_token_pieces, std::move(metadata));
}

}  // namespace mbufo::server
