#include "src/cli/serve/chat_dialect.hpp"

#include <array>

#include "src/models/deepseek_v4_flash/tool_calls.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace mbufo::server {
namespace {

// Mirrors openai_chat.cpp's former kToolMarkers: the JSON fallback has no
// native counterpart, so its grammar leaves text before the marker
// unconstrained and models still write their native call syntax. Admit
// every known opener here (moved verbatim).
constexpr std::array<std::string_view, 7> kJsonOpeners{
    "<tool_call",
    "<｜DSML｜",
    "<｜DSML｜",
    "<DSML｜tool_calls｜",
    "<DSML｜tool_calls",
    "<tool_calls｜",
    "<tool_calls",
};

// Mirrors openai_chat.cpp's former kToolClosers (moved verbatim).
constexpr std::array<std::string_view, 9> kJsonClosers{
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    "</invoke>",
    "</function_results>",
    "</tool_calls>",
    models::deepseek_v4_flash::DeepSeekToolSyntax::kParameterCloses[0],
    models::deepseek_v4_flash::DeepSeekToolSyntax::kInvokeCloses[0],
    models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsClose,
};

}  // namespace

DialectMarkers JsonDialect::Markers() const noexcept {
  return {
      .openers = kJsonOpeners,
      .closers = kJsonClosers,
      .reasoning_envelope = {},
  };
}

const IChatDialect& JsonDialectInstance() noexcept {
  static const JsonDialect kInstance;
  return kInstance;
}

DialectMarkers HarmonyDialect::Markers() const noexcept {
  return {
      .openers = kJsonOpeners,
      .closers = kJsonClosers,
      .reasoning_envelope = {},
  };
}

const IChatDialect& HarmonyDialectInstance() noexcept {
  static const HarmonyDialect kInstance;
  return kInstance;
}

// Mirrors openai_chat.cpp's former LlamaToolSyntax::kCallOpen + kLlamaClosers.
constexpr std::string_view kLlamaCallOpen = "{\"name\":";
constexpr std::array<std::string_view, 1> kLlamaOpeners{"{\"name\""};
constexpr std::array<std::string_view, 2> kLlamaDialectClosers{
    "<|eot_id|>",
    "</invoke>",
};

DialectMarkers LlamaDialect::Markers() const noexcept {
  return {
      .openers = kLlamaOpeners,
      .closers = kLlamaDialectClosers,
      .reasoning_envelope = {},
  };
}

const IChatDialect& LlamaDialectInstance() noexcept {
  static const LlamaDialect kInstance;
  return kInstance;
}

// Mirrors openai_chat.cpp's former qwen opener + kQwenClosers + native
// function header envelope (ReasoningToolMarkers' qwen branch).
constexpr std::array<std::string_view, 1> kQwenOpeners{"<tool_call"};
constexpr std::array<std::string_view, 4> kQwenDialectClosers{
    tokenization::QwenToolSyntax::kParameterClose,
    tokenization::QwenToolSyntax::kFunctionClose,
    tokenization::QwenToolSyntax::kCallClose,
    "</invoke>",
};
constexpr std::array<std::string_view, 1> kQwenReasoningEnvelope{
    tokenization::QwenToolSyntax::kNativeCallOpen};

DialectMarkers QwenDialect::Markers() const noexcept {
  return {
      .openers = kQwenOpeners,
      .closers = kQwenDialectClosers,
      .reasoning_envelope = kQwenReasoningEnvelope,
  };
}

const IChatDialect& QwenDialectInstance() noexcept {
  static const QwenDialect kInstance;
  return kInstance;
}

// Mirrors openai_chat.cpp's former deepseek opener pair + envelope pair.
// Closers are an empty set: DeepSeek content is everything outside its
// native call block (no echo to strip).
constexpr std::array<std::string_view, 2> kDeepSeekOpeners{
    models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpenWithSeparator,
    models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpen};
constexpr std::array<std::string_view, 2> kDeepSeekReasoningEnvelope{
    models::deepseek_v4_flash::DeepSeekToolSyntax::kNativeCallOpenWithSeparator,
    models::deepseek_v4_flash::DeepSeekToolSyntax::kNativeCallOpen};

DialectMarkers DeepSeekDialect::Markers() const noexcept {
  return {
      .openers = kDeepSeekOpeners,
      .closers = {},
      .reasoning_envelope = kDeepSeekReasoningEnvelope,
  };
}

const IChatDialect& DeepSeekDialectInstance() noexcept {
  static const DeepSeekDialect kInstance;
  return kInstance;
}

// Mirrors openai_chat.cpp's former GemmaToolSyntax::kCallOpen + kGemmaClosers.
// No reasoning envelope (see ReasoningToolMarkers' Gemma comment).
constexpr std::array<std::string_view, 1> kGemmaOpeners{"<|tool_call"};
constexpr std::array<std::string_view, 2> kGemmaDialectClosers{
    "<tool_call|>",
    "</invoke>",
};

DialectMarkers GemmaDialect::Markers() const noexcept {
  return {
      .openers = kGemmaOpeners,
      .closers = kGemmaDialectClosers,
      .reasoning_envelope = {},
  };
}

const IChatDialect& GemmaDialectInstance() noexcept {
  static const GemmaDialect kInstance;
  return kInstance;
}

// Mirrors openai_chat.cpp's former AtemToolSyntax::kCallsOpen + kAtemClosers.
// No reasoning envelope.
constexpr std::array<std::string_view, 1> kAtemOpeners{
    "<atem:function_calls"};
constexpr std::array<std::string_view, 2> kAtemDialectClosers{
    "</atem:function_calls>",
    "</invoke>",
};

DialectMarkers AtemDialect::Markers() const noexcept {
  return {
      .openers = kAtemOpeners,
      .closers = kAtemDialectClosers,
      .reasoning_envelope = {},
  };
}

const IChatDialect& AtemDialectInstance() noexcept {
  static const AtemDialect kInstance;
  return kInstance;
}

constexpr std::array<std::string_view, 1> kMistralOpeners{"[TOOL_CALLS"};

DialectMarkers MistralDialect::Markers() const noexcept {
  return {
      .openers = kMistralOpeners,
      .closers = {},
      .reasoning_envelope = {},
  };
}

const IChatDialect& MistralDialectInstance() noexcept {
  static const MistralDialect kInstance;
  return kInstance;
}

// Mirrors openai_chat.cpp's former inkling opener. No closers, no envelope.
constexpr std::array<std::string_view, 1> kInklingOpeners{"<|message_model|>"};

DialectMarkers InklingDialect::Markers() const noexcept {
  return {
      .openers = kInklingOpeners,
      .closers = {},
      .reasoning_envelope = {},
  };
}

const IChatDialect& InklingDialectInstance() noexcept {
  static const InklingDialect kInstance;
  return kInstance;
}

}  // namespace mbufo::server
