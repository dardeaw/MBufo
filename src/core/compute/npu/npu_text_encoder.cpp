#include "src/core/compute/npu/npu_text_encoder.hpp"

#include <algorithm>
#include <cstdlib>
#include <iterator>
#include <memory>
#include <utility>

namespace mbufo::core::npu {

namespace {
// Rows per batch. The NPU works on 256 rows at a time; beyond a few of those a
// larger batch only pushes the host buffers out of the cache.
constexpr std::size_t kBatchRows = 1024;
// A shorter common start is not worth a separate pass.
constexpr std::size_t kMinPrefix = 16;

std::size_t CommonStart(std::span<const std::uint32_t> a,
                        std::span<const std::uint32_t> b) {
  const std::size_t n = std::min(a.size(), b.size());
  return static_cast<std::size_t>(
      std::mismatch(a.begin(), a.begin() + n, b.begin()).first - a.begin());
}

void Add(const graph::RunStats& s, graph::RunStats* sum) {
  sum->total_ms += s.total_ms;
  sum->npu_ms += s.npu_ms;
  sum->linear_ms += s.linear_ms;
  sum->attention_ms += s.attention_ms;
  sum->other_host_ms += s.other_host_ms;
}
}  // namespace

bool NpuTextEncoder::Prepare(graph::LinearBackend backend, std::string* error) {
  const bool uses_npu = graph::UsesEngine(backend);
  std::shared_ptr<NpuQuantGemmEngine> engine;
  if (uses_npu) {
    engine = graph::SharedQuantEngine(error);
    if (engine == nullptr)
      return false;
  }
  graph::Graph g = BuildGraph();
  causal_ = std::all_of(g.ops.begin(), g.ops.end(), [](const graph::Op& op) {
    return op.kind != graph::OpKind::kAttention || op.causal;
  });
  npu_.set_resident_weights(ResidentWeights());
  if (!npu_.Prepare(g, &store_, engine, backend, error))
    return false;
  cpu_max_tokens_ = uses_npu ? HostCrossover() : 0;
  if (const char* e = std::getenv("MBUFO_EMB_CPU_MAX_TOKENS");
      uses_npu && e != nullptr && e[0] != '\0')
    cpu_max_tokens_ = std::strtoul(e, nullptr, 10);
  if (cpu_max_tokens_ == 0)
    return true;
  {
    CpuPackScope scope(true);
    if (!host_.Prepare(std::move(g), &store_, engine, backend, error))
      return false;
  }
  return KeepFasterRoute(error);
}

// Which side wins on short inputs depends on the machine, so time both once at
// load and free the host twin when the NPU is at least as fast. An explicit
// MBUFO_EMB_CPU_MAX_TOKENS is kept as given.
bool NpuTextEncoder::KeepFasterRoute(std::string* error) {
  if (std::getenv("MBUFO_EMB_CPU_MAX_TOKENS") != nullptr)
    return true;
  const Ids ids(std::max<std::size_t>(2, cpu_max_tokens_ / 2), 5U);
  double best[2] = {1e300, 1e300};
  for (int round = 0; round < 3; ++round) {  // the first run uploads weights
    for (int side = 0; side < 2; ++side) {
      std::vector<float> out;
      graph::RunStats st;
      if (!(side == 0 ? npu_ : host_).Run(ids, &out, &st, error))
        return false;
      best[side] = std::min(best[side], st.total_ms);
    }
  }
  if (best[0] <= best[1]) {
    host_.Release();
    cpu_max_tokens_ = 0;
  }
  return true;
}

bool NpuTextEncoder::ForwardBatch(std::span<const Ids> texts,
                                  std::vector<std::vector<float>>* rows,
                                  double* ms, std::string* error,
                                  std::size_t keep) {
  const std::lock_guard<std::mutex> lock(run_mu_);
  const auto fail = [&](const std::string& message) {
    if (error != nullptr)
      *error = message;
    return false;
  };
  if (texts.empty())
    return fail("no input");
  std::size_t total = 0, shortest = MaxTokens();
  for (const Ids& t : texts) {
    if (t.empty() || t.size() > MaxTokens())
      return fail("input of " + std::to_string(t.size()) +
                  " tokens; the model takes 1 to " +
                  std::to_string(MaxTokens()));
    total += t.size();
    shortest = std::min(shortest, t.size());
  }

  // Every text keeps at least one row of its own.
  std::size_t shared = 0;
  if (causal_) {
    shared = shortest - 1;
    for (const Ids& t : texts)
      shared = std::min(shared, CommonStart(texts[0], t));
    if (texts.size() == 1)
      shared =
          std::min(shared, std::max(keep, CommonStart(texts[0], last_prefix_)));
    if (shared < kMinPrefix)
      shared = 0;
  }
  const std::span<const std::uint32_t> prefix(texts[0].data(), shared);

  const bool on_host = host_.prepared() && total <= cpu_max_tokens_;
  rows->assign(texts.size(), {});
  graph::RunStats sum;
  for (std::size_t first = 0; first < texts.size();) {
    std::vector<std::span<const std::uint32_t>> batch;
    std::size_t used = 0, last = first;
    while (
        last < texts.size() &&
        (last == first || used + texts[last].size() - shared <= kBatchRows)) {
      batch.push_back(std::span(texts[last]).subspan(shared));
      used += batch.back().size();
      ++last;
    }
    std::vector<float> out;
    graph::RunStats st;
    if (!(on_host ? host_ : npu_).RunBatch(batch, prefix, &out, &st, error))
      return false;
    Add(st, &sum);
    const std::size_t width = out.size() / batch.size();
    for (std::size_t i = first; i < last; ++i)
      (*rows)[i].assign(out.begin() + (i - first) * width,
                        out.begin() + (i - first + 1) * width);
    first = last;
  }
  if (shared > 0)
    last_prefix_.assign(prefix.begin(), prefix.end());
  stats_ = sum;
  if (ms != nullptr)
    *ms = sum.total_ms;
  return true;
}

// The texts of one request. They live in the submitter, which waits.
class NpuTextEncoder::Job final : public NpuBatchJob {
public:
  Job(NpuTextEncoder* encoder, std::span<const Ids> texts, std::size_t keep)
      : encoder_(encoder), texts_(texts), keep_(keep) {
    for (const Ids& t : texts)
      tokens_ += t.size();
  }
  [[nodiscard]] const void* Group() const noexcept override { return encoder_; }
  [[nodiscard]] std::size_t Rows() const noexcept override { return tokens_; }

  void RunBatch(std::span<NpuBatchJob* const> jobs) override {
    if (jobs.size() == 1) {
      RunAlone();
      return;
    }
    std::vector<Ids> all;
    std::size_t tokens = 0, keep = keep_;
    for (NpuBatchJob* j : jobs) {
      const Job& job = static_cast<const Job&>(*j);
      all.insert(all.end(), job.texts_.begin(), job.texts_.end());
      tokens += job.tokens_;
      keep = std::min(keep, job.keep_);
    }
    std::vector<std::vector<float>> all_rows;
    double all_ms = 0.0;
    std::string error;
    if (!encoder_->ForwardBatch(all, &all_rows, &all_ms, &error, keep)) {
      // One bad request must not fail the others.
      for (NpuBatchJob* j : jobs)
        static_cast<Job&>(*j).RunAlone();
      return;
    }
    auto next = all_rows.begin();
    for (NpuBatchJob* j : jobs) {
      Job& job = static_cast<Job&>(*j);
      const auto end = next + static_cast<std::ptrdiff_t>(job.texts_.size());
      job.rows.assign(std::make_move_iterator(next),
                      std::make_move_iterator(end));
      next = end;
      job.ms = all_ms * static_cast<double>(job.tokens_) /
               static_cast<double>(tokens);
      job.result.ok = true;
    }
  }

  std::vector<std::vector<float>> rows;
  double ms{0.0};

private:
  void RunAlone() {
    result.ok =
        encoder_->ForwardBatch(texts_, &rows, &ms, &result.error, keep_);
  }

  NpuTextEncoder* encoder_;
  std::span<const Ids> texts_;
  std::size_t keep_;
  std::size_t tokens_{0};
};

bool NpuTextEncoder::Submit(NpuScheduler& scheduler, NpuWorkLane lane,
                            std::span<const Ids> texts,
                            std::vector<std::vector<float>>* rows, double* ms,
                            std::string* error, std::size_t keep) {
  const auto job = std::make_shared<Job>(this, texts, keep);
  const NpuWorkResult done = scheduler.Submit(
      NpuWorkDesc{.lane = lane, .seq_len = job->Rows(), .client = "encoder"},
      job);
  if (!done.ok) {
    if (error != nullptr)
      *error = done.error;
    return false;
  }
  *rows = std::move(job->rows);
  if (ms != nullptr)
    *ms = job->ms;
  return true;
}

bool NpuTextEncoder::Forward(std::span<const std::uint32_t> ids,
                             std::vector<float>* row, double* ms,
                             std::string* error) {
  const Ids one(ids.begin(), ids.end());
  std::vector<std::vector<float>> rows;
  if (!ForwardBatch({&one, 1}, &rows, ms, error))
    return false;
  *row = std::move(rows.front());
  return true;
}

}  // namespace mbufo::core::npu
