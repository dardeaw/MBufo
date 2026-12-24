// Golden test for frozen sampling defaults (baseline change guard).
// Any edit to these expected values is a baseline change: it requires a
// new docs/baselines/<tag> and a re-run of the affected matrix rows.
// CPU-only: ResolveTextSampling is a pure function, no model needed.

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <string_view>

#include "src/core/text_sampling_defaults.hpp"

namespace {

using namespace mbufo::sampling;

int failures = 0;

void Expect(bool condition, std::string_view message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << '\n';
    ++failures;
  }
}

void ExpectNear(float actual, float expected, std::string_view message) {
  if (std::fabs(actual - expected) > 1e-6F) {
    std::cerr << "FAIL: " << message << " actual=" << actual
              << " expected=" << expected << '\n';
    ++failures;
  }
}

void TestQwenThinking() {
  const SamplingConfig configured;
  const auto result =
      ResolveTextSampling(TextModelPreset::kQwen38, true, configured, {});
  ExpectNear(result.temperature, 1.0F, "qwen thinking temp");
  ExpectNear(result.top_p, 0.95F, "qwen thinking top_p");
  Expect(result.top_k == 20, "qwen thinking top_k=20");
  ExpectNear(result.min_p, 0.0F, "qwen thinking min_p");
  // Aligned with Qwen official model card: repetition_penalty stays 1.0 (no stacking with presence_penalty).
  ExpectNear(result.repeat_penalty, 1.0F, "qwen thinking repeat_penalty");
}

void TestQwenNonThinking() {
  const SamplingConfig configured;
  const auto result =
      ResolveTextSampling(TextModelPreset::kQwen38, false, configured, {});
  ExpectNear(result.temperature, 0.7F, "qwen non-thinking temp");
  ExpectNear(result.top_p, 0.8F, "qwen non-thinking top_p");
  Expect(result.top_k == 20, "qwen non-thinking top_k=20");
  ExpectNear(result.presence_penalty, 1.5F, "qwen non-thinking presence");
  ExpectNear(result.repeat_penalty, 1.0F, "qwen non-thinking repeat");
}

void TestQwenThinkingUnspecified() {
  // thinking unset defaults to true for Qwen presets.
  const SamplingConfig configured;
  const auto result = ResolveTextSampling(TextModelPreset::kQwen38,
                                          std::nullopt, configured, {});
  ExpectNear(result.temperature, 1.0F, "qwen unset-thinking temp");
  ExpectNear(result.repeat_penalty, 1.0F, "qwen unset-thinking repeat");
}

void TestGemma4() {
  const SamplingConfig configured;
  const auto result =
      ResolveTextSampling(TextModelPreset::kGemma4, true, configured, {});
  ExpectNear(result.temperature, 1.0F, "gemma4 temp");
  ExpectNear(result.top_p, 0.95F, "gemma4 top_p");
  Expect(result.top_k == 64, "gemma4 top_k=64");
  ExpectNear(result.repeat_penalty, 1.0F, "gemma4 repeat");
}

void TestGptOss() {
  const SamplingConfig configured;
  const auto result =
      ResolveTextSampling(TextModelPreset::kGptOss, false, configured, {});
  ExpectNear(result.temperature, 1.0F, "gptoss temp");
  ExpectNear(result.top_p, 1.0F, "gptoss top_p");
  Expect(result.top_k == 0, "gptoss top_k=0");
  ExpectNear(result.repeat_penalty, 1.0F, "gptoss repeat");
}

void TestOfficialCards() {
  const struct {
    TextModelPreset preset;
    float top_p;
    std::size_t top_k;
    float min_p;
  } cards[] = {{TextModelPreset::kGlimmer, 0.95F, 64, 0.0F},
               {TextModelPreset::kInkling, 1.0F, 0, 0.0F},
               {TextModelPreset::kMistralNano, 1.0F, 0, 0.005F}};
  for (const auto& card : cards)
    for (const bool thinking : {false, true}) {
      const auto result = ResolveTextSampling(card.preset, thinking, {}, {});
      ExpectNear(result.temperature, 1.0F, "card temp");
      ExpectNear(result.top_p, card.top_p, "card top_p");
      Expect(static_cast<std::size_t>(result.top_k) == card.top_k,
             "card top_k");
      ExpectNear(result.min_p, card.min_p, "card min_p");
      ExpectNear(result.repeat_penalty, 1.0F, "card repeat");
    }
}

void TestDeepSeekSharedBranch() {
  // DeepSeek uses the shared (non-Gemma/GPT-OSS) branch: temp 1.0, top_p .95,
  // but no Qwen-specific top_k/repeat_penalty forcing.
  const SamplingConfig configured;
  const auto result = ResolveTextSampling(TextModelPreset::kDeepSeekV4Flash,
                                          false, configured, {});
  ExpectNear(result.temperature, 1.0F, "deepseek temp");
  ExpectNear(result.top_p, 0.95F, "deepseek top_p");
  ExpectNear(result.repeat_penalty, 1.0F, "deepseek repeat (no forcing)");
}

void TestUnspecifiedPassthrough() {
  SamplingConfig configured;
  configured.temperature = 0.33F;
  configured.top_k = 7;
  const auto result =
      ResolveTextSampling(TextModelPreset::kUnspecified, false, configured, {});
  ExpectNear(result.temperature, 0.33F, "unspecified temp passthrough");
  Expect(result.top_k == 7, "unspecified top_k passthrough");
}

void TestClientOverridesWin() {
  SamplingConfig configured;
  configured.temperature = 0.2F;
  configured.top_k = 3;
  configured.repeat_penalty = 1.15F;
  SamplingOverrides supplied;
  supplied.temperature = true;
  supplied.top_k = true;
  supplied.repeat_penalty = true;
  const auto result =
      ResolveTextSampling(TextModelPreset::kQwen38, true, configured, supplied);
  ExpectNear(result.temperature, 0.2F, "override temp wins");
  Expect(result.top_k == 3, "override top_k wins");
  // Explicit repeat_penalty wins over the Qwen 1.0 default.
  ExpectNear(result.repeat_penalty, 1.15F, "override repeat wins over default");
}

void TestZeroTemperatureNoRepeatForcing() {
  SamplingConfig configured;
  configured.temperature = 0.0F;
  SamplingOverrides supplied;
  supplied.temperature = true;
  const auto result =
      ResolveTextSampling(TextModelPreset::kQwen38, true, configured, supplied);
  ExpectNear(result.repeat_penalty, 1.0F, "temp=0 keeps repeat 1.0");
}

}  // namespace

int main() {
  TestQwenThinking();
  TestQwenNonThinking();
  TestQwenThinkingUnspecified();
  TestGemma4();
  TestGptOss();
  TestOfficialCards();
  TestDeepSeekSharedBranch();
  TestUnspecifiedPassthrough();
  TestClientOverridesWin();
  TestZeroTemperatureNoRepeatForcing();
  if (failures != 0) {
    std::cerr << failures << " sampling-default failure(s)\n";
    return 1;
  }
  std::cout << "sampling defaults golden: PASS\n";
  return 0;
}
