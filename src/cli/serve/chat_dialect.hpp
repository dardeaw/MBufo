#ifndef MBUFO_SERVER_CHAT_DIALECT_HPP_
#define MBUFO_SERVER_CHAT_DIALECT_HPP_

// Phase 2: IChatDialect (per-model chat dialect).
//
// Why: prompt rendering (inference_backend.cpp), tool grammar
// (text_model_runner.cpp ConstrainChatRequest), streaming segmentation
// (openai_chat.cpp ToolMarkers/ToolClosers/ReasoningToolMarkers) and
// completion parsing (Parse*Generation) currently branch on ToolFormat
// enums scattered across three files. A new model easily migrates only
// half of them (e.g. tool names leaking into reasoning_content).
//
// Migration order (one dialect per commit, independently verified):
// Json -> Llama -> Qwen -> DeepSeek -> Gemma4 -> ATEM -> Inkling.
// Each step replaces one `if (format == ...)` branch with a dialect call.

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/json_constraint.hpp"

namespace mbufo::tokenization {
struct ChatTool;
}

namespace mbufo::server {

namespace chat_internal {
struct ParsedGeneration;
struct ParsedToolCall;
}  // namespace chat_internal

// Everything a dialect parser needs beyond the generation text itself.
// The shared dispatch (grammar organization, validation, salvage policy)
// lives in chat_generation.cpp; dialects only declare their native form.
struct ToolCallParseContext {
  std::span<const tokenization::ChatTool> tools;
  bool partial{false};
  bool unfinished_reasoning_quote{false};
  bool marker_in_quote{false};
  std::span<const std::string_view> markers;
  // Text starting at the first tool marker (DSML-family entry point).
  std::string_view text_from_marker;
  // ParseGeneration only records spans for the DSML envelope; other
  // dialects historically received a null span sink there.
  bool record_spans{false};
};

// Native reasoning envelope markers (empty opener = no envelope).
struct ReasoningEnvelope {
  std::string_view opener;
  std::string_view closer;
};

// Result of IChatDialect::SplitReasoning.
struct ReasoningParts {
  bool found{false};
  bool unterminated{false};   // envelope never closed (and no tool marker)
  bool tool_inside{false};    // a tool marker ended the envelope early
  std::string reasoning;      // trimmed envelope body
  std::string content;        // text with the envelope removed
  std::string tool_context;   // valid when tool_inside: envelope body from
                              // its start (ParseCalls context source)
  std::size_t marker_offset{std::string_view::npos};  // in the original text
};

// Canonical opener/closer tables for one dialect's tool-call framing.
struct DialectMarkers {
  std::span<const std::string_view> openers;
  std::span<const std::string_view> closers;
  // Native reasoning envelope opener, if the dialect has one (used to
  // detect the implicit reasoning boundary, e.g. Qwen/DeepSeek native
  // function headers). Empty when the dialect has no envelope.
  std::span<const std::string_view> reasoning_envelope;
};

class IChatDialect {
 public:
  virtual ~IChatDialect() = default;

  // Tool-call framing markers for this dialect (replaces ToolMarkers /
  // ToolClosers / ReasoningToolMarkers branches in openai_chat.cpp).
  [[nodiscard]] virtual DialectMarkers Markers() const noexcept = 0;

  // The grammar format this dialect constrains with (replaces
  // ConstrainChatRequest's `if (format == ...)` instruction branches).
  [[nodiscard]] virtual sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept = 0;

  // Whether a raw text span starting at `pos` opens a tool call in this
  // dialect. The default compares against Markers().openers; dialects with
  // envelope-qualified openers (Qwen native header, DeepSeek separator)
  // override. Pure function, unit-testable, no parser state.
  // Parse native-form tool calls out of generation text. PURE VIRTUAL on
  // purpose: a new dialect cannot compile until its parser (including any
  // salvage) is implemented and reachable through the shared dispatch in
  // ParseGeneration / ParseStructuredGeneration. The model only has to
  // emit the call; framing, spans, salvage policy and validation are
  // organized by the shared layer around this hook.
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans) const = 0;

  // Whole-generation formats (channel/message-model envelopes) override
  // this hook; the default declines so marker-selected dialects never
  // take the special path.

  // Native reasoning envelope (opener/closer) for this dialect.
  [[nodiscard]] virtual ReasoningEnvelope GetReasoningEnvelope() const noexcept = 0;
  // Split a leading native reasoning envelope out of generation text.
  // PURE VIRTUAL on purpose: a new dialect cannot compile until it declares
  // how its reasoning markup is recognized (or explicitly has none), so
  // thought markup can never leak into content by omission. Dialects with
  // an envelope delegate to the shared SplitReasoningEnvelope helper;
  // envelope-less dialects return ReasoningParts{} (not found).
  // initial_inside: generation begins inside the envelope (the prompt
  // opened it); otherwise only a leading envelope is recognized.
  virtual ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const = 0;

 protected:
  // Shared leading-envelope split behind every dialect's SplitReasoning.
  [[nodiscard]] ReasoningParts SplitWithEnvelope(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers,
      ReasoningEnvelope env) const;

 public:

  [[nodiscard]] virtual bool ParseSpecialGeneration(
      std::string_view /*raw*/,
      std::span<const tokenization::ChatTool> /*tools*/,
      bool /*recognize_tools*/, bool /*required*/, bool /*enforce_required*/,
      chat_internal::ParsedGeneration* /*out*/) const {
    return false;
  }

  [[nodiscard]] virtual bool OpensToolCall(std::string_view text,
                                           std::size_t pos) const noexcept {
    const auto openers = Markers().openers;
    for (const auto opener : openers) {
      if (text.size() >= pos + opener.size() &&
          text.compare(pos, opener.size(), opener) == 0) {
        return true;
      }
    }
    return false;
  }

  // NOTE (Phase 2 next step): ParseToolCalls virtual dispatch over the
  // file-static Parse*Calls parsers requires moving them out of
  // openai_chat.cpp's anonymous namespace first. Markers migration
  // (7/7 dialects) is complete; parser migration is a separate commit
  // with full GPU verification.
};

// Resolve the dialect for a tool-marker set (shared dispatch for the
// reasoning split and the streaming envelope). Unknown sets resolve to
// the JSON fallback dialect (no reasoning envelope).
[[nodiscard]] const IChatDialect& DialectForMarkers(
    std::span<const std::string_view> markers);

// JSON fallback dialect: no native counterpart in llama.cpp; admits every
// known opener (models still write their native call syntax under an
// unconstrained grammar prefix).
class JsonDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kJson;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& JsonDialectInstance() noexcept;

// GPT-OSS harmony: tool calls are commentary-channel messages addressed
// to functions.<name> with a JSON arguments body. The channel envelope is
// parsed by ParseHarmonyGeneration (see TryParseSpecialGeneration); the
// marker set mirrors the JSON fallback because the grammar leaves harmony
// text unconstrained.
class HarmonyDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] bool ParseSpecialGeneration(
      std::string_view raw,
      std::span<const tokenization::ChatTool> tools, bool recognize_tools,
      bool required, bool enforce_required,
      chat_internal::ParsedGeneration* out) const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kHarmony;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& HarmonyDialectInstance() noexcept;

// Llama-3.1 custom tool calls (canonical template): the model emits a
// bare JSON object {"name": "fn", "parameters": {...}} per call.
class LlamaDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kLlama;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& LlamaDialectInstance() noexcept;

// Qwen family: <tool_call> opener, four closers, and a native function
// header envelope for the implicit reasoning boundary.
class QwenDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& QwenDialectInstance() noexcept;

// DeepSeek: two-element opener (with/without template separator), no
// closers (content is everything outside the native call block), and a
// two-element native header envelope.
class DeepSeekDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kDeepSeek;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& DeepSeekDialectInstance() noexcept;

// Gemma 4 native framing (<|tool_call>call:NAME{args}<tool_call|>).
// No reasoning envelope: no thought tags means no implicit boundary.
class GemmaDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kGemma;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& GemmaDialectInstance() noexcept;

// Mistral v15 framing ([TOOL_CALLS]name[ARGS]{json}, one marker per call).
// No closers, no reasoning envelope.
class MistralDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kMistral;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& MistralDialectInstance() noexcept;

// Muse Glimmer (ATEM) framing (<atem:function_calls> ... </atem:function_calls>).
// No reasoning envelope.
class AtemDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kAtem;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& AtemDialectInstance() noexcept;

// Inkling: the tool-call message model tag as opener, no closers
// (structure guard steers at message ends), no reasoning envelope.
class InklingDialect final : public IChatDialect {
 public:
  virtual void ParseCalls(
      std::string_view text, const ToolCallParseContext& ctx,
      std::vector<chat_internal::ParsedToolCall>* out,
      std::vector<std::pair<std::size_t, std::size_t>>* spans)
      const override;
  [[nodiscard]] bool ParseSpecialGeneration(
      std::string_view raw,
      std::span<const tokenization::ChatTool> tools, bool recognize_tools,
      bool required, bool enforce_required,
      chat_internal::ParsedGeneration* out) const override;
  [[nodiscard]] DialectMarkers Markers() const noexcept override;
  [[nodiscard]] sampling::JsonConstraint::ToolFormat GrammarFormat()
      const noexcept override {
    return sampling::JsonConstraint::ToolFormat::kInkling;
  }
  [[nodiscard]] ReasoningEnvelope GetReasoningEnvelope() const noexcept override;
  ReasoningParts SplitReasoning(
      std::string_view text, bool initial_inside,
      std::span<const std::string_view> tool_markers) const override;
};

[[nodiscard]] const IChatDialect& InklingDialectInstance() noexcept;

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_CHAT_DIALECT_HPP_
