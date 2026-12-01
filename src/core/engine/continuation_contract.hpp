#ifndef MBUFO_CORE_ENGINE_CONTINUATION_CONTRACT_HPP_
#define MBUFO_CORE_ENGINE_CONTINUATION_CONTRACT_HPP_

// Continuation contract: what every engine must declare about reusing computed state across requests.
//
// Three separate capabilities, because they live at different layers and cost very different amounts to build:
//   * snapshot            - an engine session can serialize/restore its whole live state (core::engine::SnapshotCapable).
//   * runner_prefix_reuse - the serve-layer TextModelRunner advertises TextRunnerCapabilities::prefix_reuse and
//                           implements Snapshot / RestoreOrFork (a retained in-memory snapshot per prompt prefix).
//   * component_cache     - the engine ships a cache::Adapter (src/cache/adapter.hpp): component-level checkpoints,
//                           shared prefix reuse across requests and the disk cache (--cache-disk).
//
// EngineModel::Continuation() is pure virtual: a new engine does not compile until its author answers all three. The
// contract does not pretend every architecture can do it (sliding-window ring KV, SSM state and draft mirrors are real
// obstacles). An engine that cannot says so with ContinuationFeature::No(reason); the reason is mandatory and the
// registry refuses a declaration without one. That keeps the debt greppable instead of silently absent. The declaration
// must match what the runner's Descriptor() advertises; the GPU round-trip test checks the claimed ones bit-exactly.

#include <string>
#include <string_view>
#include <vector>

namespace mbufo::core::engine {

enum class ContinuationSupport { kUnsupported, kSupported };

struct ContinuationFeature {
  ContinuationSupport support{ContinuationSupport::kUnsupported};
  std::string reason;  ///< mandatory when unsupported: why, and what is missing

  [[nodiscard]] bool supported() const noexcept { return support == ContinuationSupport::kSupported; }
  [[nodiscard]] static ContinuationFeature Yes() { return {ContinuationSupport::kSupported, {}}; }
  [[nodiscard]] static ContinuationFeature No(std::string_view why) {
    return {ContinuationSupport::kUnsupported, std::string(why)};
  }
};

struct ContinuationDeclaration {
  ContinuationFeature snapshot;
  ContinuationFeature runner_prefix_reuse;
  ContinuationFeature component_cache;
};

struct ContinuationContractReport {
  std::vector<std::string> problems;
  [[nodiscard]] bool ok() const noexcept { return problems.empty(); }
};

/// Structural validation (no GPU): every unsupported feature carries a reason; a component cache checkpoints
/// snapshotable state, so component_cache == Supported requires snapshot == Supported.
[[nodiscard]] ContinuationContractReport ValidateContinuationContract(const ContinuationDeclaration& declaration);

[[nodiscard]] const char* ContinuationSupportName(ContinuationSupport support) noexcept;

}  // namespace mbufo::core::engine

#endif  // MBUFO_CORE_ENGINE_CONTINUATION_CONTRACT_HPP_
