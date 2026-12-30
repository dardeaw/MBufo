#ifndef MBUFO_CORE_ENGINE_FUSION_CONTRACT_HPP_
#define MBUFO_CORE_ENGINE_FUSION_CONTRACT_HPP_

// Fusion LLM engine contract: shared OOP & workflow contract for hybrid
// GPU + NPU (+ CPU) prefill execution on small APUs (e.g. Krackan / Strix).
//
// Why: each LLM architecture keeps its own layer topology, state layout, and
// speculative verifier (engines are NOT merged into one giant generic engine).
// Instead, an engine that supports Fusion mode implements FusionCapable and
// delegates fixed-shape prefill projection groups (and optionally disjoint MoE
// expert subsets) through an IFusionPrefillBackend owned by the loaded Model
// instance (never a process-global static singleton, so eject/reload frees all
// XRT buffers cleanly).
//
// Runtime rules:
//  - Load time (device="fusion"): preflight checks backend availability and
//    required kernel assets; missing assets MUST fail load loudly rather than
//    silently claiming "fusion" while running pure GPU.
//  - Resident memory: extra_resident_bytes (pre-packed NPU weights + staging)
//    is accounted for in Model::ResidentBytes() so ResourceLedger stays exact.
//  - Windows submit limit: each group submit uses <= 6 BOs (typically 3 BOs:
//    activation A, contiguous packed weights W, contiguous packed outputs C).
//  - Runtime calls: batches smaller than min_tokens run pure GPU by contract.

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/quant/trellis_codec.hpp"

namespace mbufo::core::engine {

/// Execution backend selected at model load time (maps to Admin `device`).
enum class FusionDeviceMode {
  kGpu,     ///< pure GPU path (zero extra NPU memory or overhead)
  kFusion,  ///< hybrid GPU + NPU (+ CPU) prefill path
};

/// One fixed-shape prefill projection group (e.g. q/k/v/gate sharing an input,
/// or o projection, or future dense FFN gate/up/down).
struct FusionGroupShape {
  std::string name;  ///< logical group name, e.g. "qkv_gate", "attn_o"
  std::uint32_t tokens{2048};  ///< aligned prefill chunk width
  std::uint32_t k{0};          ///< shared input dimension
  std::uint32_t n_tile{1024};  ///< NPU tile width
  std::uint32_t total_n{
      0};  ///< sum of output cols packed into 1 contiguous W/C BO
  std::uint32_t member_count{1};  ///< number of projections fused in this group
  std::uint32_t layers{0};  ///< number of physical layers carrying this group
  bool packed_3bo{true};  ///< true = 1xA + 1xW + 1xC BO (Windows <= 6 BO safe)
};

/// Declarative Fusion specification exposed by a model (checked at load time
/// and by contract audits without requiring a GPU or NPU).
struct FusionSpec {
  std::vector<FusionGroupShape> groups;
  std::uint32_t min_tokens{1536};
  bool supports_bank{false};  ///< supports front/back chunk interleaving
  bool supports_split_experts{false};  ///< supports disjoint MoE expert offload
  std::uint64_t extra_resident_bytes{
      0};                     ///< estimated NPU packed W + staging bytes
  std::string kernel_family;  ///< required IRON/XRT asset family name
};

/// Opaque ticket returned by SubmitGroupAsync / IFusionExpertOffload and
/// drained at the engine's operator dependency boundary (e.g. before conv /
/// clip / gate multiply / MoE epilogue).
struct FusionTicket {
  std::uint64_t id{0};
  std::uint32_t group_id{0};
  std::uint32_t layer{0};
  [[nodiscard]] bool valid() const noexcept { return id != 0; }
};

enum class FusionExpertPhase { kGateUp, kDown };

/// Hot-expert MoE offload. The experts that carry most routed rows of a visit
/// run on the NPU in large batches while the long tail stays on the GPU. Per
/// visit the engine calls Plan, fills the gate/up input, submits kGateUp,
/// drains it, fills the down input, submits kDown and drains it. Each lane has
/// one visit in flight; lanes may run from different host threads. How rows are
/// split depends on the routing and the caller's `gpu_ms` alone, so a request
/// repeats exactly.
class IFusionExpertOffload {
public:
  virtual ~IFusionExpertOffload() = default;

  [[nodiscard]] virtual std::uint64_t ResidentBytes() const noexcept = 0;

  /// Splits one visit from the compacted buckets on the device (`counts`
  /// [experts], `bounds` [experts + 1]). Waits for `stream`; unpacks weights
  /// that are not cached on it. `gpu_ms` is the other GPU work that will run
  /// beside this visit; the NPU takes more experts to match it. The staging in
  /// `out` holds until the lane's next call.
  [[nodiscard]] virtual bool Plan(std::uint32_t lane, double gpu_ms,
                                  std::uint32_t layer,
                                  const std::uint32_t* counts,
                                  const std::int32_t* bounds,
                                  std::uint32_t n_tokens, hipStream_t stream,
                                  quant::trellis::TrellisHotRows* out,
                                  std::string* error) = 0;

  /// Runs one phase's matmuls once `stream` reaches this point. The ticket is
  /// drained with IFusionPrefillBackend::DrainGroup and is invalid (nothing to
  /// drain) when the visit has no hot rows.
  [[nodiscard]] virtual bool SubmitAsync(std::uint32_t lane,
                                         FusionExpertPhase phase,
                                         hipStream_t stream,
                                         FusionTicket* ticket,
                                         std::string* error) = 0;
};

/// Runtime interface for one Model-owned Fusion backend (typically XRT 3-BO
/// userptr zero-copy on Windows/Linux). Implemented in src/core/compute/npu/.
class IFusionPrefillBackend {
public:
  virtual ~IFusionPrefillBackend() = default;

  /// Human-readable backend name (e.g. "xrt-3bo").
  [[nodiscard]] virtual std::string_view Name() const noexcept = 0;

  /// Exact resident bytes held by this backend (packed W + staging BOs).
  [[nodiscard]] virtual std::uint64_t ResidentBytes() const noexcept = 0;

  /// Pre-pack one layer's contiguous weight group into a single NPU BO.
  [[nodiscard]] virtual bool PackGroup(std::uint32_t group_id,
                                       std::uint32_t layer,
                                       std::span<const void* const> weights,
                                       std::string* error) = 0;

  /// Lets `group_id` run on weights `from_group` already packed for this layer:
  /// the members from `first_member` on, which must be the group's own.
  [[nodiscard]] virtual bool ShareGroup(std::uint32_t group_id,
                                        std::uint32_t layer,
                                        std::uint32_t from_group,
                                        std::uint32_t first_member,
                                        std::string* error) = 0;

  /// Encode shared input once and submit the projection group asynchronously.
  /// Two host threads may submit at the same time, each with one undrained
  /// ticket per group.
  /// Returns true and fills `out_ticket` on success; on failure returns false
  /// without mutating `outs`.
  [[nodiscard]] virtual bool SubmitGroupAsync(
      std::uint32_t group_id, std::uint32_t layer, const void* x16,
      std::span<float* const> outs, std::uint32_t batch, hipStream_t stream,
      FusionTicket* out_ticket, std::string* error) = 0;

  /// Hot-expert MoE offload of this backend, or nullptr when it has none.
  [[nodiscard]] virtual IFusionExpertOffload* ExpertOffload() noexcept {
    return nullptr;
  }

  /// Wait for a previously submitted ticket, invalidate/sync outputs, and
  /// decode results into the caller's destination buffers on the stream.
  [[nodiscard]] virtual bool DrainGroup(const FusionTicket& ticket,
                                        std::string* error) = 0;
};

/// Implemented by models that expose Fusion mode in Admin/CLI.
class FusionCapable {
public:
  virtual ~FusionCapable() = default;
  [[nodiscard]] virtual FusionSpec FusionSpecInfo() const = 0;
};

struct FusionContractReport {
  std::vector<std::string> problems;
  [[nodiscard]] bool ok() const noexcept { return problems.empty(); }
};

/// Structural validation of a declared FusionSpec (no GPU/NPU required).
[[nodiscard]] inline FusionContractReport ValidateFusionSpec(
    const FusionSpec& spec) {
  FusionContractReport r;
  if (spec.kernel_family.empty()) {
    r.problems.push_back("fusion: kernel_family must not be empty");
  }
  if (spec.groups.empty()) {
    r.problems.push_back("fusion: at least one FusionGroupShape is required");
  }
  for (const auto& g : spec.groups) {
    if (g.name.empty()) {
      r.problems.push_back("fusion: group name must not be empty");
    }
    if (g.tokens == 0 || g.k == 0 || g.n_tile == 0 || g.total_n == 0) {
      r.problems.push_back("fusion: group '" + g.name + "' has zero dimension");
    }
    if (g.member_count == 0 || g.layers == 0) {
      r.problems.push_back("fusion: group '" + g.name +
                           "' must have member_count > 0 and layers > 0");
    }
    if (!g.packed_3bo && g.member_count > 2) {
      r.problems.push_back(
          "fusion: group '" + g.name +
          "' with >2 members must use packed_3bo (Windows 6-BO limit)");
    }
  }
  return r;
}

}  // namespace mbufo::core::engine

#endif  // MBUFO_CORE_ENGINE_FUSION_CONTRACT_HPP_
