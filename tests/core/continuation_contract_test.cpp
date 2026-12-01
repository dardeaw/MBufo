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

void Expect(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

}  // namespace

int main() {
  {
    ContinuationDeclaration d{ContinuationFeature::Yes(), ContinuationFeature::Yes()};
    Expect(ValidateContinuationContract(d).ok(), "fully supported declaration is valid");
  }
  {
    ContinuationDeclaration d{ContinuationFeature::No("ring KV"), ContinuationFeature::No("no adapter")};
    Expect(ValidateContinuationContract(d).ok(), "unsupported with reasons is valid");
  }
  {
    ContinuationDeclaration d{ContinuationFeature::Yes(), ContinuationFeature::No("no adapter")};
    Expect(ValidateContinuationContract(d).ok(), "snapshot without prefix cache is valid");
  }
  {
    ContinuationDeclaration d{ContinuationFeature::No(""), ContinuationFeature::No("x")};
    const auto r = ValidateContinuationContract(d);
    Expect(!r.ok(), "unsupported snapshot without a reason is rejected");
  }
  {
    ContinuationDeclaration d{ContinuationFeature::Yes(), ContinuationFeature::No("")};
    Expect(!ValidateContinuationContract(d).ok(), "unsupported prefix_cache without a reason is rejected");
  }
  {
    ContinuationDeclaration d{ContinuationFeature::No("x"), ContinuationFeature::Yes()};
    Expect(!ValidateContinuationContract(d).ok(), "prefix_cache without snapshot is rejected");
  }
  {
    ContinuationDeclaration d;  // default-constructed = unsupported, no reason
    Expect(!ValidateContinuationContract(d).ok(), "default declaration (no answer given) is rejected");
  }
  if (failures == 0) std::puts("continuation_contract_test: all passed");
  return failures == 0 ? 0 : 1;
}
