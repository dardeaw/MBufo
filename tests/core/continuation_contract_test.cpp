// Structural (CPU-only) tests for the continuation contract. The bit-exact snapshot/prefix round trip against a real
// model is a separate GPU test; this one pins the declaration rules the registry enforces at EngineRegistry::Create.
#include <cstdio>
#include <string>

#include "src/core/engine/continuation_contract.hpp"

namespace {

using mbufo::core::engine::ContinuationDeclaration;
using mbufo::core::engine::ContinuationFeature;
using mbufo::core::engine::ValidateContinuationContract;

int failures = 0;
const auto Y = [] { return ContinuationFeature::Yes(); };
const auto N = [](const char* why) { return ContinuationFeature::No(why); };

void Expect(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main() {
  Expect(ValidateContinuationContract({Y(), Y(), Y()}).ok(), "fully supported declaration is valid");
  Expect(ValidateContinuationContract({N("ring KV"), N("no snapshot"), N("no adapter")}).ok(),
         "unsupported with reasons is valid");
  Expect(ValidateContinuationContract({Y(), Y(), N("no adapter")}).ok(), "runner-level reuse without component cache is valid");
  Expect(ValidateContinuationContract({N("x"), Y(), N("y")}).ok(), "runner-level reuse without session snapshot is valid");
  Expect(!ValidateContinuationContract({N(""), Y(), Y()}).ok(), "unsupported snapshot without a reason is rejected");
  Expect(!ValidateContinuationContract({Y(), N(""), N("y")}).ok(), "unsupported runner reuse without a reason is rejected");
  Expect(!ValidateContinuationContract({Y(), Y(), N("")}).ok(), "unsupported component cache without a reason is rejected");
  Expect(!ValidateContinuationContract({N("x"), Y(), Y()}).ok(), "component cache without snapshot is rejected");
  Expect(!ValidateContinuationContract(ContinuationDeclaration{}).ok(), "default declaration (no answer given) is rejected");
  if (failures == 0) std::puts("continuation_contract_test: all passed");
  return failures == 0 ? 0 : 1;
}
