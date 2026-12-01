#include "src/core/engine/continuation_contract.hpp"

namespace mbufo::core::engine {

const char* ContinuationSupportName(ContinuationSupport support) noexcept {
  return support == ContinuationSupport::kSupported ? "supported" : "unsupported";
}

ContinuationContractReport ValidateContinuationContract(const ContinuationDeclaration& d) {
  ContinuationContractReport r;
  const auto need_reason = [&](const ContinuationFeature& f, const char* name) {
    if (!f.supported() && f.reason.empty()) r.problems.push_back(std::string(name) + " is unsupported but gives no reason");
  };
  need_reason(d.snapshot, "snapshot");
  need_reason(d.runner_prefix_reuse, "runner_prefix_reuse");
  need_reason(d.component_cache, "component_cache");
  if (d.component_cache.supported() && !d.snapshot.supported())
    r.problems.push_back("component_cache is supported but snapshot is not (a component cache checkpoints snapshotable state)");
  return r;
}

}  // namespace mbufo::core::engine
