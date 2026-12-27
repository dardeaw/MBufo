// Golden test for the frozen default KV quantization.
// Baseline change (2026-12-13): default q4 -> k8v4 (see docs/KV-V4.md).
// Changing kDefaultKvQuant requires updating this expectation, declaring a new
// baseline tag, and re-running the affected matrix rows.

#include "src/cli/serve/kv_defaults.hpp"

#include <cstdlib>
#include <iostream>
#include <string>
#include <string_view>

#include "src/core/compute/attention/kv_rotate_mode.hpp"

namespace {

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

}  // namespace

int main() {
  using namespace mbufo::server;
  Expect(kDefaultKvQuant == "k8v4", "frozen default KV must be k8v4");
  Expect(kDefaultKvKeyRotation == "adaptive",
         "frozen default K4 rotation must be adaptive");
  {
    using mbufo::core::compute::blocked_kv::KvKeyRotateModeFor;
    // Shipped default: unset/empty env means adaptive, never off.
    Expect(KvKeyRotateModeFor("") == 2, "unset rotation -> adaptive");
    Expect(KvKeyRotateModeFor("adaptive") == 2, "adaptive -> 2");
    Expect(KvKeyRotateModeFor("Adaptive") == 2, "Adaptive -> 2");
    Expect(KvKeyRotateModeFor("1") == 1, "1 -> rotate every block");
    Expect(KvKeyRotateModeFor("on") == 1, "on -> 1");
    Expect(KvKeyRotateModeFor("0") == 0, "0 -> off");
    Expect(KvKeyRotateModeFor("off") == 0, "off -> 0");
    Expect(KvKeyRotateModeFor("false") == 0, "false -> 0");
  }

  // MLA compressed-latent architectures fall back to their native mode ("f16");
  // every other GPU chat engine uses the frozen default.
  Expect(DefaultKvQuantForArchitecture("deepseek4") == "f16",
         "deepseek4 falls back to f16");
  Expect(DefaultKvQuantForArchitecture("deepseek4-dspark") == "f16",
         "deepseek4-dspark falls back to f16");
  Expect(DefaultKvQuantForArchitecture("deepseek41") == "f16",
         "deepseek41 falls back to f16");
  Expect(DefaultKvQuantForArchitecture("deepseek41-dspark") == "f16",
         "deepseek41-dspark falls back to f16");
  Expect(DefaultKvQuantForArchitecture("hy_v4_flash") == kDefaultKvQuant,
         "hy_v4_flash uses frozen default");
  Expect(DefaultKvQuantForArchitecture("laguna") == kDefaultKvQuant,
         "laguna uses frozen default");
  Expect(DefaultKvQuantForArchitecture("lfm3") == kDefaultKvQuant,
         "lfm3 uses frozen default");
  Expect(DefaultKvQuantForArchitecture("nemochonk") == kDefaultKvQuant,
         "nemochonk uses frozen default");
  Expect(DefaultKvQuantForArchitecture("qwen4exp") == kDefaultKvQuant,
         "qwen4exp uses frozen default");
  Expect(DefaultKvQuantForArchitecture("gemma4") == kDefaultKvQuant,
         "gemma4 uses frozen default");
  Expect(DefaultKvQuantForArchitecture("inkling2") == kDefaultKvQuant,
         "inkling2 uses frozen default");
  Expect(DefaultKvQuantForArchitecture("gptoss") == kDefaultKvQuant,
         "gptoss uses frozen default");
  Expect(DefaultKvQuantForArchitecture("") == kDefaultKvQuant,
         "unknown arch uses frozen default");

  if (failures != 0) {
    std::cerr << failures << " kv-default failure(s)\n";
    return 1;
  }
  std::cout << "kv defaults golden: PASS\n";
  return 0;
}
