#include "src/core/compute/npu/npu_text_batch.hpp"

#include <algorithm>
#include <iterator>
#include <memory>
#include <utility>

namespace mbufo::core::npu {

// The texts of one request. They live in the submitter, which waits.
class NpuTextBatchModel::Job final : public NpuBatchJob {
public:
  Job(NpuTextBatchModel* model, std::span<const Ids> texts, std::size_t keep)
      : model_(model), texts_(texts), keep_(keep) {
    for (const Ids& t : texts)
      tokens_ += t.size();
  }
  [[nodiscard]] const void* Group() const noexcept override { return model_; }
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
    if (!model_->ForwardBatch(all, &all_rows, &all_ms, &error, keep)) {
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
    result.ok = model_->ForwardBatch(texts_, &rows, &ms, &result.error, keep_);
  }

  NpuTextBatchModel* model_;
  std::span<const Ids> texts_;
  std::size_t keep_;
  std::size_t tokens_{0};
};

bool NpuTextBatchModel::Submit(NpuScheduler& scheduler, NpuWorkLane lane,
                               std::span<const Ids> texts,
                               std::vector<std::vector<float>>* rows,
                               double* ms, std::string* error,
                               std::size_t keep) {
  const auto job = std::make_shared<Job>(this, texts, keep);
  const NpuWorkResult done = scheduler.Submit(
      NpuWorkDesc{.lane = lane, .seq_len = job->Rows(), .client = "text"}, job);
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

}  // namespace mbufo::core::npu
