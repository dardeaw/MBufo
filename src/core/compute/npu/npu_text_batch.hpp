#pragma once
// Base of every NPU model that turns each text into one row of numbers: the
// text encoders (NpuTextEncoder) and the decision model (NpuD3).
//
// A model implements one batched forward. Submit, which is not virtual, puts
// the requests that wait at the same time into one such forward, so no model
// has batching code of its own.
//
// Compiled only when MBUFO_ENABLE_NPU=ON.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_scheduler.hpp"

namespace mbufo::core::npu {

class NpuTextBatchModel {
public:
  using Ids = std::vector<std::uint32_t>;

  virtual ~NpuTextBatchModel() = default;
  NpuTextBatchModel(const NpuTextBatchModel&) = delete;
  NpuTextBatchModel& operator=(const NpuTextBatchModel&) = delete;

  /// One output row per text, in input order. All or nothing: false carries a
  /// reason in `error`. `keep` tokens at the start of every text are worth
  /// remembering for the next call, for example a prompt template; a model
  /// whose texts cannot share a start ignores it.
  [[nodiscard]] virtual bool ForwardBatch(std::span<const Ids> texts,
                                          std::vector<std::vector<float>>* rows,
                                          double* ms, std::string* error,
                                          std::size_t keep) = 0;

  /// ForwardBatch through the scheduler, together with other waiting requests
  /// for this model. The way to serve; `ms` is this request's share of the
  /// batch. Not from the scheduler's own thread.
  [[nodiscard]] bool Submit(NpuScheduler& scheduler, NpuWorkLane lane,
                            std::span<const Ids> texts,
                            std::vector<std::vector<float>>* rows, double* ms,
                            std::string* error, std::size_t keep = 0);

protected:
  NpuTextBatchModel() = default;

private:
  class Job;
};

}  // namespace mbufo::core::npu
