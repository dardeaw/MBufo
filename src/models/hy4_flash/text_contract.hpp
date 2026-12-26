#ifndef HY4FLASH_TEXT_CONTRACT_HPP_
#define HY4FLASH_TEXT_CONTRACT_HPP_

#include <optional>
#include <string_view>

#include <gufo/ext/gguf_reader.hpp>
#include "ext_compat.hpp"

namespace mbufo::models::hy4_flash {

/// Identity of the registered Hy4 tool dialect.
inline constexpr std::string_view kToolDialectId = "hy4flash";

/// The native call grammar the dialect constrains generation with.
[[nodiscard]] const ext::ToolSyntax& ToolGrammarSyntax();

/// The dialect the extension registers.
[[nodiscard]] ext::ToolDialect ToolDialect();

struct TextSamplingValues {
  float temperature{0.9F};
  float top_p{1.0F};
};
struct TextSamplingDefaults {
  TextSamplingValues chat;
  TextSamplingValues reasoning;
  TextSamplingValues coding;
};

/// The GGUF's generation defaults: temperature 0.9, top-p 1.
[[nodiscard]] TextSamplingDefaults SamplingDefaults();
/// `TextProvider::sampling_defaults`.
[[nodiscard]] std::optional<TextSamplingDefaults> ProbeSamplingDefaults(const core::GgufReader& reader);

}  // namespace mbufo::models::hy4_flash

#endif  // HY4FLASH_TEXT_CONTRACT_HPP_
