#pragma once
// The one flow of every text encoder on the NPU (embedding and reranking).
//
// NpuTextEncoder owns the forward: it stacks the texts of a request, and of the
// requests that wait at the same time (Submit), into batches, runs a start that
// texts share only once, and sends short inputs to the host when the host is
// faster. A model says what its graph, limits and crossover are and has no
// forward of its own, so it cannot opt out of any of this and gains from every
// later speed-up here.
//
// Compiled only when MBUFO_ENABLE_NPU=ON.

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_scheduler.hpp"

namespace mbufo::core::npu {

class NpuTextEncoder {
public:
  using Ids = std::vector<std::uint32_t>;

  virtual ~NpuTextEncoder() = default;
  NpuTextEncoder(const NpuTextEncoder&) = delete;
  NpuTextEncoder& operator=(const NpuTextEncoder&) = delete;

  /// Longest text the model accepts.
  [[nodiscard]] virtual std::size_t MaxTokens() const noexcept = 0;

  /// ForwardBatch through the scheduler, together with other waiting requests
  /// for this model. The way to serve; `ms` is this request's share of the
  /// batch. Not from the scheduler's own thread.
  [[nodiscard]] bool Submit(NpuScheduler& scheduler, NpuWorkLane lane,
                            std::span<const Ids> texts,
                            std::vector<std::vector<float>>* rows, double* ms,
                            std::string* error, std::size_t keep = 0);

  /// One output row (pooled vector or logits) per text, in input order. All or
  /// nothing: false carries a reason in `error`. `keep` tokens at the start of
  /// every text are worth remembering for the next call, for example a prompt
  /// template; causal models only.
  [[nodiscard]] bool ForwardBatch(std::span<const Ids> texts,
                                  std::vector<std::vector<float>>* rows,
                                  double* ms, std::string* error,
                                  std::size_t keep = 0);
  /// A batch of one.
  [[nodiscard]] bool Forward(std::span<const std::uint32_t> ids,
                             std::vector<float>* row, double* ms,
                             std::string* error);

  [[nodiscard]] bool resident() const noexcept { return npu_.prepared(); }
  /// Eject: free the packed weights (waits for an in-flight run).
  void Release() {
    npu_.Release();
    host_.Release();
  }
  /// Of the last call, summed over its batches.
  [[nodiscard]] const graph::RunStats& last_stats() const noexcept {
    return stats_;
  }
  /// Calls of at most this many tokens in all run on a host fp32 twin of the
  /// graph: the NPU pays a fixed cost per dispatch that they cannot amortise.
  /// 0 = always the NPU. MBUFO_EMB_CPU_MAX_TOKENS overrides the default.
  void set_cpu_max_tokens(std::size_t n) noexcept { cpu_max_tokens_ = n; }
  [[nodiscard]] std::size_t cpu_max_tokens() const noexcept {
    return cpu_max_tokens_;
  }

protected:
  NpuTextEncoder() = default;

  /// The model, with one output row per text. Its weights are in `store_`.
  [[nodiscard]] virtual graph::Graph BuildGraph() const = 0;
  /// Measured token count up to which the host may be faster; 0 = never.
  [[nodiscard]] virtual std::size_t HostCrossover() const noexcept = 0;
  /// False when the packed weights do not fit the NPU's buffer pool.
  [[nodiscard]] virtual bool ResidentWeights() const noexcept = 0;

  /// Packs the graph. Call once `store_` is complete.
  [[nodiscard]] bool Prepare(graph::LinearBackend backend, std::string* error);

  graph::WeightStore store_;

private:
  class Job;
  [[nodiscard]] bool KeepFasterRoute(std::string* error);

  graph::GraphExecutor npu_, host_;
  std::size_t cpu_max_tokens_{0};
  bool causal_{false};
  std::mutex run_mu_;
  Ids last_prefix_;
  graph::RunStats stats_;
};

}  // namespace mbufo::core::npu
