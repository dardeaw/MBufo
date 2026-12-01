#ifndef MBUFO_CORE_ENGINE_CONTINUATION_CONTRACT_HPP_
#define MBUFO_CORE_ENGINE_CONTINUATION_CONTRACT_HPP_

// Continuation contract: what every engine must declare about reusing computed state across requests.
//
// Two separate capabilities, because they cost very different amounts to build:
//   * snapshot     - a session can serialize/restore its whole live state (core::engine::SnapshotCapable).
//   * prefix_cache - the engine ships a cache::Adapter (src/cache/adapter.hpp), so the serve layer can capture
//                    checkpoints, reuse a shared prefix across requests and spill it to the disk cache.
//
// EngineModel::Continuation() is pure virtual: a new engine does not compile until its author answers both questions.
// The contract does not pretend every architecture can do it (sliding-window ring KV, SSM state and draft mirrors are
// real obstacles). An engine that cannot says so with ContinuationFeature::No(reason); the reason is mandatory and the
// registry refuses a declaration without one. That keeps the debt greppable instead of silently absent, and the
// parameterized contract test (tests/core/continuation_contract_test.cpp) fails any engine that claims Supported but
// does not round-trip bit-exactly.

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
  ContinuationFeature prefix_cache;
};

struct ContinuationContractReport {
  std::vector<std::string> problems;
  [[nodiscard]] bool ok() const noexcept { return problems.empty(); }
};

/// Structural validation (no GPU): every unsupported feature carries a reason; a prefix cache is built on snapshotable
/// state, so prefix_cache == Supported requires snapshot == Supported.
[[nodiscard]] ContinuationContractReport ValidateContinuationContract(const ContinuationDeclaration& declaration);

[[nodiscard]] const char* ContinuationSupportName(ContinuationSupport support) noexcept;

}  // namespace mbufo::core::engine

#endif  // MBUFO_CORE_ENGINE_CONTINUATION_CONTRACT_HPP_
