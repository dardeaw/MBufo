#ifndef MBUFO_CORE_COMPUTE_NPU_FUSION_EXPERT_OFFLOAD_HPP_
#define MBUFO_CORE_COMPUTE_NPU_FUSION_EXPERT_OFFLOAD_HPP_

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "src/core/engine/fusion_contract.hpp"
#include "src/core/quant/trellis_codec.hpp"

struct GufoNpuXrt;

namespace mbufo::core::npu {

/// Trellis experts one model can serve from the NPU.
struct ExpertOffloadDesc {
  struct Layer {
    core::quant::trellis::TrellisExpertView gate_up;  // [2*ff, hidden] device
    core::quant::trellis::TrellisExpertView down;     // [hidden, ff] device
    std::vector<std::int32_t> gate_up_index;  // host [first, rate] pairs
    std::vector<std::int32_t> down_index;
  };
  std::vector<Layer> layers;
  std::uint32_t hidden{0};
  std::uint32_t ff{0};
  std::uint32_t experts{0};
  std::uint32_t top_k{0};
  std::uint32_t max_tokens{0};  // of one visit
  std::uint32_t lanes{1};       // visits in flight at a time
};

/// Runs `job` on the backend's NPU worker once `stream` reaches this point.
using ExpertJobSubmit = std::function<bool(
    std::function<bool(std::string*)> job, hipStream_t stream,
    core::engine::FusionTicket* ticket, std::string* error)>;

/// Expert offload on an opened XRT program (int8 weights, bf16 output). The
/// program and the submitter belong to the caller and must outlive it.
[[nodiscard]] std::unique_ptr<core::engine::IFusionExpertOffload>
CreateXrtExpertOffload(const GufoNpuXrt* api, void* program,
                       const std::string& kernel_dir, ExpertOffloadDesc desc,
                       ExpertJobSubmit submit, std::string* error);

/// Gives `backend` (from CreateXrt3BoFusionBackend) an expert offload, served
/// through IFusionPrefillBackend::ExpertOffload().
[[nodiscard]] bool EnableExpertOffload(
    core::engine::IFusionPrefillBackend* backend, ExpertOffloadDesc desc,
    std::string* error);

/// Which experts the NPU takes, each with all of its rows, next to `gpu_ms` of
/// other work on the GPU.
/// Exposed for tests: pure host logic.
struct ExpertSplit {
  struct Run {
    std::uint32_t expert{0};
    std::uint32_t rows{0};     // valid rows
    std::uint32_t staging{0};  // first staging row (multiple of 256)
  };
  std::vector<Run> runs;
  std::vector<std::uint32_t> gpu_counts;  // rows left to the GPU, per expert
  std::uint32_t staging_rows{0};
};
[[nodiscard]] ExpertSplit SplitExperts(const std::uint32_t* counts,
                                       std::uint32_t experts,
                                       std::uint32_t max_staging_rows,
                                       std::uint32_t max_experts,
                                       double gpu_ms = 0.0);

}  // namespace mbufo::core::npu

#endif  // MBUFO_CORE_COMPUTE_NPU_FUSION_EXPERT_OFFLOAD_HPP_
