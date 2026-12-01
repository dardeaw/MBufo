#include "src/core/engine/continuation_contract.hpp"

namespace mbufo::core::engine {

const char* ContinuationSupportName(ContinuationSupport support) noexcept {
  return support == ContinuationSupport::kSupported ? "supported" : "unsupported";
}

ContinuationContractReport ValidateContinuationContract(const ContinuationDeclaration& d) {
  ContinuationContractReport r;
  if (!d.snapshot.supported() && d.snapshot.reason.empty())
    r.problems.push_back("snapshot is unsupported but gives no reason");
  if (!d.prefix_cache.supported() && d.prefix_cache.reason.empty())
    r.problems.push_back("prefix_cache is unsupported but gives no reason");
  if (d.prefix_cache.supported() && !d.snapshot.supported())
    r.problems.push_back("prefix_cache is supported but snapshot is not (a prefix cache is built on snapshotable state)");
  return r;
}

}  // namespace mbufo::core::engine
