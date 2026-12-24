#include "src/cli/serve/chat_dialect.hpp"

#include <array>

#include "src/cli/serve/chat_internal.hpp"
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


namespace {

std::string_view TrimLocal(std::string_view v) {
  while (!v.empty() && (v.front() == ' ' || v.front() == '\t' ||
                       v.front() == '\r' || v.front() == '\n'))
    v.remove_prefix(1);
  while (!v.empty() && (v.back() == ' ' || v.back() == '\t' ||
                       v.back() == '\r' || v.back() == '\n'))
    v.remove_suffix(1);
  return v;
}

// Mirrors chat_generation's AfterReasoningSeparator rule: Qwen skips all
// whitespace after the envelope, other dialects only line breaks.
std::string_view SkipAfterEnvelope(std::string_view v, bool qwen) {
  const auto first = v.find_first_not_of(qwen ? " \t\r\n\f\v" : "\r\n");
  return first == std::string_view::npos ? std::string_view{} : v.substr(first);
}

std::size_t EarliestPlainMarker(std::string_view text,
                                std::span<const std::string_view> markers) {
  std::size_t best = std::string_view::npos;
  for (const auto m : markers) {
    if (m.empty()) continue;
    const std::size_t pos = text.find(m);
    if (pos != std::string_view::npos && pos < best) best = pos;
  }
  return best;
}

// Shared leading-envelope split behind every dialect's SplitReasoning.
// Only the initial phase has reasoning markup semantics: a literal opener
// inside ordinary content is never stripped.
}  // namespace

ReasoningParts IChatDialect::SplitWithEnvelope(
    std::string_view text, bool initial_inside,
    std::span<const std::string_view> tool_markers,
    ReasoningEnvelope env) const {
  ReasoningParts out;
  if (env.opener.empty() || env.closer.empty()) return out;
  std::string_view body = text;
  std::size_t prefix_len = 0;
  if (initial_inside) {
    if (body.starts_with(env.opener)) body.remove_prefix(env.opener.size());
    out.found = true;
  } else {
    const std::size_t leading = body.find_first_not_of(" \t\r\n");
    if (leading == std::string_view::npos ||
        !body.substr(leading).starts_with(env.opener))
      return out;
    prefix_len = leading;
    body = body.substr(leading + env.opener.size());
    out.found = true;
  }
  const std::size_t body_off = text.size() - body.size();
  const std::size_t closer_pos = body.find(env.closer);
  std::size_t marker_pos = std::string_view::npos;
  if (!tool_markers.empty()) {
    // Quote-aware, like the former hard-coded think split: a literal
    // opener inside quoted reasoning text does not terminate the envelope.
    QuoteTracker quotes;
    quotes.Reset(body);
    marker_pos = chat_internal::EarliestMarker(body, tool_markers, quotes);
  }
  if (marker_pos != std::string_view::npos &&
      (closer_pos == std::string_view::npos || marker_pos < closer_pos)) {
    out.tool_inside = true;
    out.reasoning = std::string(TrimLocal(body.substr(0, marker_pos)));
    out.content = std::string(text.substr(0, prefix_len)) +
                  std::string(body.substr(marker_pos));
    out.tool_context = std::string(body);
    out.marker_offset = body_off + marker_pos;
    return out;
  }
  if (closer_pos == std::string_view::npos) {
    out.unterminated = true;
    out.reasoning = std::string(TrimLocal(body));
    out.content = std::string(text.substr(0, prefix_len));
    return out;
  }
  out.reasoning = std::string(TrimLocal(body.substr(0, closer_pos)));
  out.content = std::string(text.substr(0, prefix_len)) +
                std::string(SkipAfterEnvelope(
                    body.substr(closer_pos + env.closer.size()),
                    GrammarFormat() ==
                        sampling::JsonConstraint::ToolFormat::kQwen));
  return out;
}

namespace {

// Per-dialect envelope declarations. Empty opener = explicitly none.
constexpr ReasoningEnvelope kNoEnvelope{};
constexpr ReasoningEnvelope kThinkEnvelope{"<think>", "</think>"};
constexpr ReasoningEnvelope kGemmaThoughtEnvelope{"<|channel>thought",
                                                  "<channel|>"};
constexpr ReasoningEnvelope kInklingEnvelope{"<|content_thinking|>",
                                            "<|end_message|>"};

}  // namespace

#define MBUFO_DIALECT_REASONING(Class, Env)                                \
  ReasoningEnvelope Class::GetReasoningEnvelope() const noexcept {            \
    return Env;                                                            \
  }                                                                        \
  ReasoningParts Class::SplitReasoning(                                    \
      std::string_view text, bool initial_inside,                          \
      std::span<const std::string_view> tool_markers) const {              \
    return SplitWithEnvelope(text, initial_inside, tool_markers, Env); \
  }

MBUFO_DIALECT_REASONING(JsonDialect, kThinkEnvelope)  // Laguna (its only kJson user) emits <think>
MBUFO_DIALECT_REASONING(LlamaDialect, kNoEnvelope)
MBUFO_DIALECT_REASONING(QwenDialect, kThinkEnvelope)
MBUFO_DIALECT_REASONING(DeepSeekDialect, kThinkEnvelope)
ReasoningEnvelope GemmaDialect::GetReasoningEnvelope() const noexcept {
  return kGemmaThoughtEnvelope;
}
ReasoningParts GemmaDialect::SplitReasoning(
    std::string_view text, bool initial_inside,
    std::span<const std::string_view> tool_markers) const {
  auto out = SplitWithEnvelope(text, initial_inside, tool_markers,
                               kGemmaThoughtEnvelope);
  // Subsequent thought pairs (and stray closers, and the alt opener
  // spelling "<|channel|>thought") must never surface as prose: strip
  // them from content and keep the enclosed text with the reasoning.
  // Channel markers are control tokens; legitimate Gemma content never
  // contains them.
  std::string content =
      (out.found || out.unterminated) ? out.content : std::string(text);
  std::string extra;
  constexpr std::string_view kAltOpen = "<|channel|>thought";
  const auto& env = kGemmaThoughtEnvelope;
  while (true) {
    const std::size_t open_pos =
        std::min(content.find(env.opener), content.find(kAltOpen));
    const std::size_t close_pos = content.find(env.closer);
    if (close_pos != std::string::npos &&
        (open_pos == std::string::npos || close_pos < open_pos)) {
      content.erase(close_pos, env.closer.size());
      continue;
    }
    if (open_pos == std::string::npos) break;
    const std::size_t oplen =
        (std::string_view(content).substr(open_pos).starts_with(kAltOpen) &&
         !std::string_view(content).substr(open_pos).starts_with(env.opener))
            ? kAltOpen.size()
            : env.opener.size();
    const std::size_t end = content.find(env.closer, open_pos + oplen);
    if (end == std::string::npos) {
      extra += content.substr(open_pos + oplen);
      content.erase(open_pos);
      break;
    }
    extra += content.substr(open_pos + oplen, end - (open_pos + oplen));
    content.erase(open_pos, end + env.closer.size() - open_pos);
  }
  out.content = content;
  // Same byte-map repair as the streaming filter: Gemma occasionally
  // samples U+010A/U+0120 pieces where '\n'/' ' byte pieces belong.
  const auto fix_byte_map_chars = [](std::string& text) {
    std::string clean;
    clean.reserve(text.size());
    for (std::size_t i = 0; i < text.size();) {
      const auto b0 = static_cast<unsigned char>(text[i]);
      const auto b1 = i + 1 < text.size()
                          ? static_cast<unsigned char>(text[i + 1])
                          : 0;
      if (b0 == 0xC4 && b1 == 0x8A) {
        clean += '\n';
        i += 2;
      } else if (b0 == 0xC4 && b1 == 0xA0) {
        clean += ' ';
        i += 2;
      } else {
        clean += text[i++];
      }
    }
    text = std::move(clean);
  };
  fix_byte_map_chars(out.content);
  fix_byte_map_chars(out.reasoning);
  const std::string_view extra_trim = TrimLocal(extra);
  if (!extra_trim.empty()) {
    out.found = true;
    if (!out.reasoning.empty()) out.reasoning += "\n";
    out.reasoning += std::string(extra_trim);
  }
  return out;
}
MBUFO_DIALECT_REASONING(MistralDialect, kThinkEnvelope)  // NemoChonk budget tags are <think>
MBUFO_DIALECT_REASONING(AtemDialect, kThinkEnvelope)  // Glimmer 1.5 translates output to <think>
MBUFO_DIALECT_REASONING(InklingDialect, kInklingEnvelope)

#undef MBUFO_DIALECT_REASONING

// Harmony: the analysis channel is normally consumed wholesale by
// ParseHarmonyGeneration; this covers shared-splitter fallbacks.
ReasoningEnvelope HarmonyDialect::GetReasoningEnvelope() const noexcept {
  return {"<|channel|>analysis<|message|>", "<|end|>"};
}

ReasoningParts HarmonyDialect::SplitReasoning(
    std::string_view text, bool initial_inside,
    std::span<const std::string_view> tool_markers) const {
  constexpr std::string_view kOpen = "<|channel|>analysis<|message|>";
  constexpr std::string_view kClose = "<|end|>";
  ReasoningParts out;
  std::size_t body_off = 0;
  std::size_t prefix_end = 0;
  if (initial_inside) {
    if (text.starts_with(kOpen)) body_off = kOpen.size();
    out.found = true;
  } else {
    const std::size_t pos = text.find(kOpen);
    if (pos == std::string_view::npos) return out;
    const std::size_t start = text.rfind("<|start|>", pos);
    prefix_end = start == std::string_view::npos ? pos : start;
    body_off = pos + kOpen.size();
    out.found = true;
  }
  const std::string_view body = text.substr(body_off);
  const std::size_t closer_pos = body.find(kClose);
  const std::size_t marker_pos = EarliestPlainMarker(body, tool_markers);
  if (marker_pos != std::string_view::npos &&
      (closer_pos == std::string_view::npos || marker_pos < closer_pos)) {
    out.tool_inside = true;
    out.reasoning = std::string(TrimLocal(body.substr(0, marker_pos)));
    out.content = std::string(text.substr(0, prefix_end)) +
                  std::string(body.substr(marker_pos));
    out.tool_context = std::string(body);
    out.marker_offset = body_off + marker_pos;
    return out;
  }
  if (closer_pos == std::string_view::npos) {
    out.unterminated = true;
    out.reasoning = std::string(TrimLocal(body));
    out.content = std::string(text.substr(0, prefix_end));
    return out;
  }
  out.reasoning = std::string(TrimLocal(body.substr(0, closer_pos)));
  out.content = std::string(text.substr(0, prefix_end)) +
                std::string(body.substr(closer_pos + kClose.size()));
  return out;
}

const IChatDialect& DialectForMarkers(
    std::span<const std::string_view> markers) {
  const std::string_view single =
      markers.size() == 1 ? markers.front() : std::string_view{};
  if (single == kGemmaOpeners.front()) return GemmaDialectInstance();
  if (single == kQwenOpeners.front()) return QwenDialectInstance();
  if (single == kAtemOpeners.front()) return AtemDialectInstance();
  if (single == kMistralOpeners.front()) return MistralDialectInstance();
  if (single == kInklingOpeners.front()) return InklingDialectInstance();
  if (markers.size() == kDeepSeekOpeners.size() &&
      markers.front() == kDeepSeekOpeners.front())
    return DeepSeekDialectInstance();
  // Ambiguous marker sets (JSON fallback grammar): the shared dispatch
  // historically applied the <think> envelope there, and both native
  // defaults (Qwen/DeepSeek) agree on it, so keep that behavior.
  return QwenDialectInstance();
}

}  // namespace mbufo::server
