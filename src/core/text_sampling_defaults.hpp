#ifndef MBUFO_CORE_TEXT_SAMPLING_DEFAULTS_HPP_
#define MBUFO_CORE_TEXT_SAMPLING_DEFAULTS_HPP_

#include <optional>

#include "src/core/model_config.hpp"
#include "src/core/sampling.hpp"

namespace mbufo::sampling {

enum class TextModelPreset {
  kUnspecified,
  kQwen38,
  kQwen35,
  kLfm3,
  kDeepSeekV4Flash,
  kGemma4,
  kGptOss,
  kGlimmer,
  kInkling,
  kMistralNano,
};

// Presence is independent of value: an explicit zero must override a preset.
struct SamplingOverrides {
  bool temperature{false};
  bool top_k{false};
  bool top_p{false};
  bool min_p{false};
  bool min_keep{false};
  bool seed{false};
  bool repeat_penalty{false};
  bool repeat_last_n{false};
  bool frequency_penalty{false};
  bool presence_penalty{false};

  static constexpr SamplingOverrides All() noexcept {
    return {true, true, true, true, true, true, true, true, true, true};
  }
};

inline TextModelPreset TextPreset(const core::ModelConfig& config) {
  if (config.architecture == "deepseek4")
    return TextModelPreset::kDeepSeekV4Flash;
  if (config.architecture == "qwen4exp" ||
      (config.num_layers == 64 && config.hidden_size == 5120 &&
       config.vocab_size == 248320))
    return TextModelPreset::kQwen38;
  // qwen35 shares the Qwen3.8 official sampling (thinking 1.0/0.95/20,
  // non-thinking 0.7/0.95/40/min_p 0.05 + presence 1.5) but is its own preset
  // so the 64-layer/5120 Flash-Next fingerprint above stays the only
  // kQwen38 trigger. Default arch in ModelConfig is already "qwen35".
  if (config.architecture == "qwen35" ||
      config.architecture == "qwen35moe")
    return TextModelPreset::kQwen35;
  if (config.architecture == "lfm3")
    return TextModelPreset::kLfm3;
  if (config.architecture == "gemma4")
    return TextModelPreset::kGemma4;
  if (config.architecture == "gpt-oss" || config.architecture == "gptoss")
    return TextModelPreset::kGptOss;
  return TextModelPreset::kUnspecified;
}

inline SamplingConfig ResolveTextSampling(TextModelPreset model,
                                          std::optional<bool> thinking,
                                          const SamplingConfig& configured,
                                          const SamplingOverrides& supplied) {
  if (model == TextModelPreset::kUnspecified)
    return configured;
  SamplingConfig result;
  // Presets change sampling controls, never the caller's output grammar.
  result.constraint = configured.constraint;
  if (model == TextModelPreset::kGemma4) {
    result.temperature = 1.0F;
    result.top_p = 0.95F;
    result.top_k = 64;
    result.min_p = 0.0F;
    result.repeat_penalty = 1.0F;
  } else if (model == TextModelPreset::kGlimmer) {
    // Official: temperature 1.0, top_p 0.95, top_k 64.
    result.temperature = 1.0F;
    result.top_p = 0.95F;
    result.top_k = 64;
    result.min_p = 0.0F;
  } else if (model == TextModelPreset::kInkling) {
    // Official: temperature 1.0, no filters.
    result.temperature = 1.0F;
    result.top_p = 1.0F;
    result.top_k = 0;
    result.min_p = 0.0F;
  } else if (model == TextModelPreset::kMistralNano) {
    // Official: temperature 1.0, top_p 1.0, min_p 0.005.
    result.temperature = 1.0F;
    result.top_p = 1.0F;
    result.top_k = 0;
    result.min_p = 0.005F;
  } else if (model == TextModelPreset::kGptOss) {
    result.temperature = 1.0F;
    result.top_p = 1.0F;
    result.top_k = 0;
    result.min_p = 0.0F;
    result.repeat_penalty = 1.0F;
  } else if (model == TextModelPreset::kLfm3) {
    // LiquidAI official LFM3 sampling: temperature=0.1, top_p=1.0,
    // top_k=50, min_p=0.0, repetition_penalty=1.1 (all modes).
    result.temperature = 0.1F;
    result.top_p = 1.0F;
    result.top_k = 50;
    result.min_p = 0.0F;
    result.repeat_penalty = 1.1F;
  } else {
    result.temperature = 1.0F;
    result.top_p = 0.95F;
    if (model == TextModelPreset::kQwen38 ||
        model == TextModelPreset::kQwen35) {
      result.top_k = 20;
      result.min_p = 0.0F;
      if (!thinking.value_or(true)) {
        result.temperature = 0.7F;
        result.top_p = 0.95F;
        result.top_k = 40;
        result.min_p = 0.05F;
        result.presence_penalty = 1.5F;
      }
    }
  }
  if (supplied.temperature)
    result.temperature = configured.temperature;
  if (supplied.top_k)
    result.top_k = configured.top_k;
  if (supplied.top_p)
    result.top_p = configured.top_p;
  if (supplied.min_p)
    result.min_p = configured.min_p;
  if (supplied.min_keep)
    result.min_keep = configured.min_keep;
  if (supplied.seed)
    result.seed = configured.seed;
  if (supplied.repeat_penalty)
    result.repeat_penalty = configured.repeat_penalty;
  if (supplied.repeat_last_n)
    result.repeat_last_n = configured.repeat_last_n;
  if (supplied.frequency_penalty)
    result.frequency_penalty = configured.frequency_penalty;
  if (supplied.presence_penalty)
    result.presence_penalty = configured.presence_penalty;
  return result;
}

}  // namespace mbufo::sampling

#endif
