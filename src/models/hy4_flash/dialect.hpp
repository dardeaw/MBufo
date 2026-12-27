#ifndef MBUFO_MODELS_HY4_FLASH_DIALECT_HPP_
#define MBUFO_MODELS_HY4_FLASH_DIALECT_HPP_

// Pure C++ contract rules for Tencent Hy4-Flash (:opensource chat_template.jinja):
//   - reasoning_effort only accepts "no_think" or "high" (default "high").
//   - preserved_thinking defaults to true when tools are present, else false.
//   - system messages must not contain images.
//   - XML-like tool call / thinking markers carry the :opensource suffix.

#include <string>
#include <string_view>

#include "src/models/hy4_flash/config.hpp"

namespace mbufo::models::hy4_flash {

enum class Hy4ReasoningEffort {
  kNoThink,
  kHigh,
};

struct Hy4RequestPolicy {
  Hy4ReasoningEffort reasoning_effort{Hy4ReasoningEffort::kHigh};
  bool preserved_thinking{false};
  bool has_tools{false};
};

/// Validates and maps `reasoning_effort` strictly to Hy4's supported values.
/// Empty defaults to "high"; anything outside {"no_think", "high"} fails.
[[nodiscard]] inline bool ParseHy4ReasoningEffort(std::string_view raw,
                                                  Hy4ReasoningEffort* out,
                                                  std::string* error_msg = nullptr) {
  if (out == nullptr) return false;
  if (raw.empty() || raw == Hy4Dialect::kEffortHigh) {
    *out = Hy4ReasoningEffort::kHigh;
    return true;
  }
  if (raw == Hy4Dialect::kEffortOff) {
    *out = Hy4ReasoningEffort::kNoThink;
    return true;
  }
  if (error_msg != nullptr) {
    *error_msg = "hy4_flash: invalid reasoning_effort (expected 'no_think' or 'high')";
  }
  return false;
}

[[nodiscard]] inline bool BuildHy4RequestPolicy(std::string_view reasoning_effort,
                                                bool has_tools,
                                                bool preserved_thinking_set,
                                                bool preserved_thinking_val,
                                                Hy4RequestPolicy* out,
                                                std::string* error_msg = nullptr) {
  if (out == nullptr) return false;
  if (!ParseHy4ReasoningEffort(reasoning_effort, &out->reasoning_effort, error_msg)) {
    return false;
  }
  out->has_tools = has_tools;
  out->preserved_thinking = preserved_thinking_set ? preserved_thinking_val : has_tools;
  return true;
}

[[nodiscard]] inline bool ValidateHy4MessageVision(bool is_system_message,
                                                   bool has_image,
                                                   std::string* error_msg = nullptr) {
  if (is_system_message && has_image) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash: system messages cannot contain images";
    }
    return false;
  }
  return true;
}

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_DIALECT_HPP_
