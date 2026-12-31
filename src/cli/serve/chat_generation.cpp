#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iomanip>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/chat_dialect.hpp"
#include "src/cli/serve/chat_internal.hpp"
#include "src/cli/serve/gemma_channels.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/quote_tracker.hpp"
#include "src/cli/serve/response_format.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/core/image.hpp"
#include "src/core/json.hpp"
#include "src/core/utf8.hpp"
#include "src/models/deepseek_v4_flash/chat_template.hpp"
#include "src/models/deepseek_v4_flash/tool_calls.hpp"
#include "src/models/qwen/chat_template.hpp"

namespace mbufo::server::chat_internal {
using ToolMarkerSet = std::span<const std::string_view>;

// Gemma 4 native tool-call framing from its canonical chat template: the
// model emits <|tool_call>call:NAME{args}<tool_call|> where args use
// unquoted keys and <|"|>-quoted strings.
struct GemmaToolSyntax {
  static constexpr std::string_view kCallOpen = "<|tool_call>";
  static constexpr std::string_view kCallPrefix = "call:";
  static constexpr std::string_view kCallClose = "<tool_call|>";
  static constexpr std::string_view kQuote = "<|\"|>";
};

// Muse Glimmer native tool-call framing (canonical chat template).
// Mistral v15: [TOOL_CALLS]name[ARGS]{json object}, one marker per call.
struct MistralToolSyntax {
  static constexpr std::string_view kCallsOpen = "[TOOL_CALLS]";
  static constexpr std::string_view kArgs = "[ARGS]";
};

constexpr std::string_view kQwenCallPrefix = "<tool_call";
constexpr std::string_view kGemmaCallPrefix = "<|tool_call";
constexpr std::string_view kMistralCallPrefix = "[TOOL_CALLS";
constexpr std::string_view kLlamaCallPrefix = "{\"name\"";

struct AtemToolSyntax {
  static constexpr std::string_view kCallsOpen = "<atem:function_calls>";
  // Prefix form used for dialect marker matching: malformed envelopes
  // (fused name, pythonic kwargs) still route to the atem parser, whose
  // strict scan + salvage decides what is a real call.
  static constexpr std::string_view kCallsPrefix = "<atem:function_calls";
  static constexpr std::string_view kInvokeOpen = "<atem:invoke";
  static constexpr std::string_view kInvokeClose = "</atem:invoke>";
  static constexpr std::string_view kParamOpen = "<atem:parameter";
  static constexpr std::string_view kParamClose = "</atem:parameter>";
  static constexpr std::string_view kCallsClose = "</atem:function_calls>";
};

// Llama-3.1 custom tool calls (canonical template): the model emits a
// bare JSON object {"name": "fn", "parameters": {...}} per call.
struct LlamaToolSyntax {
  static constexpr std::string_view kCallOpen = "{\"name\":";
};

ToolMarkerSet ToolMarkers(
    std::optional<sampling::JsonConstraint::ToolFormat> format) {
  using Format = sampling::JsonConstraint::ToolFormat;
  // The JSON fallback has no native counterpart in llama.cpp. Its grammar
  // leaves text before <tool_call> unconstrained, where models still write
  // their native call syntax; keep recognizing every opener there.
  // (Phase 2: served by JsonDialect.)
  if (*format == Format::kHarmony)
    return HarmonyDialectInstance().Markers().openers;
  if (!format || *format == Format::kJson)
    return JsonDialectInstance().Markers().openers;
  // Match the canonical opener selected by JsonConstraint::WithTools. Other
  // dialects are ordinary prose under that grammar, not additional calls.
  if (*format == Format::kDeepSeek)
    // (Phase 2: served by DeepSeekDialect.)
    return DeepSeekDialectInstance().Markers().openers;
  if (*format == Format::kGemma)
    // (Phase 2: served by GemmaDialect.)
    return GemmaDialectInstance().Markers().openers;
  if (*format == Format::kAtem)
    // (Phase 2: served by AtemDialect.)
    return AtemDialectInstance().Markers().openers;
  if (*format == Format::kMistral)
    return MistralDialectInstance().Markers().openers;
  if (*format == Format::kLlama)
    return LlamaDialectInstance().Markers().openers;
  if (*format == Format::kInkling)
    // (Phase 2: served by InklingDialect.)
    return InklingDialectInstance().Markers().openers;
  if (*format == Format::kFlint)
    return QwenDialectInstance().Markers().openers;
  // (Phase 2: served by QwenDialect.)
  return QwenDialectInstance().Markers().openers;
}

// A native function header, rather than a bare marker mentioned in prose,
// permits the implicit reasoning boundary used by llama.cpp's native parsers.
ToolMarkerSet ReasoningToolMarkers(ToolMarkerSet markers) {
  if (markers.size() == 1 &&
      markers.front() == kQwenCallPrefix)
    // (Phase 2: served by QwenDialect.)
    return QwenDialectInstance().Markers().reasoning_envelope;
  if (markers.size() == 2 &&
      markers.back() ==
          models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpen)
    // (Phase 2: served by DeepSeekDialect.)
    return DeepSeekDialectInstance().Markers().reasoning_envelope;
  // ATEM and Mistral headers are self-identifying: a reasoning block that ends
  // (EOS) with the call written inside it still carries that call.
  if (markers.size() == 1 &&
      (markers.front() == AtemToolSyntax::kCallsPrefix ||
       markers.front() == kMistralCallPrefix))
    return markers;
  // Gemma never emits a reasoning envelope: no thought tags means no
  // implicit reasoning boundary to detect, constrained or not.
  return {};
}

// Closers eligible for removal immediately after an accepted call. Standalone
// closers and XML remain literal; the declared-tool envelope rule is separate.
// (Phase 2: closer tables now live in chat_dialect.cpp per-dialect.)
using ToolCloserSet = std::span<const std::string_view>;

ToolCloserSet ToolClosers(
    std::optional<sampling::JsonConstraint::ToolFormat> format) {
  using Format = sampling::JsonConstraint::ToolFormat;
  // (Phase 2: served by JsonDialect.)
  if (!format)
    return JsonDialectInstance().Markers().closers;
  // As in llama.cpp, DeepSeek content is everything outside its native call
  // block, which ends the output: there is no echo to strip, and client
  // envelope syntax the model writes stays visible text.
  if (*format == Format::kDeepSeek)
    // (Phase 2: served by DeepSeekDialect — empty: no echo to strip.)
    return DeepSeekDialectInstance().Markers().closers;
  // Mirror ToolMarkers: stripping follows the dialect the request admitted,
  // and another dialect's closing tags are ordinary prose like its openers —
  // the client's envelope excepted, which no dialect admits and every one of
  // them parses.
  if (*format == Format::kGemma)
    // (Phase 2: served by GemmaDialect.)
    return GemmaDialectInstance().Markers().closers;
  if (*format == Format::kAtem)
    // (Phase 2: served by AtemDialect.)
    return AtemDialectInstance().Markers().closers;
  if (*format == Format::kMistral)
    return MistralDialectInstance().Markers().closers;
  if (*format == Format::kLlama)
    return LlamaDialectInstance().Markers().closers;
  if (*format == Format::kInkling)
    // (Phase 2: served by InklingDialect — empty.)
    return InklingDialectInstance().Markers().closers;
  if (*format == Format::kFlint)
    return QwenDialectInstance().Markers().closers;
  // (Phase 2: served by QwenDialect.)
  return QwenDialectInstance().Markers().closers;
}

std::string_view TrimTrailing(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back())) != 0) {
    value.remove_suffix(1);
  }
  return value;
}

std::string_view Trim(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front())) != 0) {
    value.remove_prefix(1);
  }
  return TrimTrailing(value);
}

std::string_view AfterReasoningSeparator(std::string_view value,
                                         ToolMarkerSet markers) {
  // Qwen's llama.cpp PEG uses `reasoning << content`: `<<` consumes space().
  // Keep other dialects' existing line-break rule. Only the boundary after an
  // explicit </think> is framing; answer and argument interiors are untouched.
  const bool qwen = markers.size() == 1 &&
                    markers.front() == kQwenCallPrefix;
  const auto first = value.find_first_not_of(qwen ? " \t\r\n\f\v" : "\r\n");
  return first == std::string_view::npos ? std::string_view{}
                                         : value.substr(first);
}

// Qwen's XML-like calls look like Python keyword arguments, and the models
// sometimes write Python's True, False and None where the schema asks for a
// JSON boolean or null. Rewrites those words outside JSON string literals.
std::string PythonLiteralsToJson(std::string_view value) {
  std::string out;
  out.reserve(value.size());
  bool in_string = false;
  for (std::size_t i = 0; i < value.size();) {
    const char c = value[i];
    if (in_string) {
      const std::size_t length = c == '\\' && i + 1 < value.size() ? 2 : 1;
      out += value.substr(i, length);
      in_string = c != '"';
      i += length;
      continue;
    }
    if (std::isalpha(static_cast<unsigned char>(c)) == 0) {
      out += c;
      in_string = c == '"';
      ++i;
      continue;
    }
    std::size_t word_end = i;
    while (word_end < value.size() &&
           (std::isalnum(static_cast<unsigned char>(value[word_end])) != 0 ||
            value[word_end] == '_')) {
      ++word_end;
    }
    const auto word = value.substr(i, word_end - i);
    out += word == "True"    ? std::string_view{"true"}
           : word == "False" ? std::string_view{"false"}
           : word == "None"  ? std::string_view{"null"}
                             : word;
    i = word_end;
  }
  return out;
}

std::optional<json::Value> TryParseJson(std::string_view value) noexcept {
  try {
    return json::parse(value);
  } catch (...) {
    return std::nullopt;
  }
}

// Earliest call marker at or after `from` that is not quoted prose. A marker
// the model writes inside a backtick span or a code fence is the model
// *explaining* the format; an answer that names its tags must not be parsed
// or cut at them (#383). `full` is the whole response so the surrounding
// lines are visible.
std::size_t EarliestAngleMarker(std::string_view full, ToolMarkerSet markers,
                                QuoteTracker& quotes, std::size_t from);

// Markers without a '<' (Mistral's [TOOL_CALLS]) are searched for directly.
std::size_t EarliestMarker(std::string_view full, ToolMarkerSet markers,
                           QuoteTracker& quotes, std::size_t from) {
  std::size_t best = EarliestAngleMarker(full, markers, quotes, from);
  for (const auto marker : markers) {
    if (marker.find('<') != std::string_view::npos)
      continue;
    for (auto at = full.find(marker, from); at != std::string_view::npos;
         at = full.find(marker, at + 1)) {
      if (quotes.QuotedAt(at))
        continue;
      best = std::min(best, at);
      break;
    }
  }
  return best;
}

// True when the longest marker matching at `pos` carries a complete tag
// opener (terminator present). Prefix-only matches are prose fragments in
// auto mode: a partial marker at the end, or a bare invoke example.
bool MarkerCompleteAt(std::string_view full, std::size_t pos,
                      ToolMarkerSet markers) {
  std::size_t best = 0;
  for (const auto marker : markers)
    if (full.substr(pos).starts_with(marker))
      best = std::max(best, marker.size());
  if (!best)
    return false;
  const auto matched = full.substr(pos, best);
  if (matched.ends_with('>') || matched.ends_with(']'))
    return true;
  const auto next = pos + best;
  if (next < full.size() && (full[next] == '>' || full[next] == ']'))
    return true;
  // Prefix-only match: complete only when the tag it opens is an envelope
  // tag. A bare invoke tag or an unterminated partial marker is prose.
  const auto gt = full.find('>', pos);
  if (gt == std::string_view::npos)
    return false;
  const auto tag = full.substr(pos, gt - pos + 1);
  return tag.find("tool_calls") != std::string_view::npos ||
         tag.find("tool_call") != std::string_view::npos;
}

std::size_t EarliestAngleMarker(std::string_view full, ToolMarkerSet markers,
                                QuoteTracker& quotes, std::size_t from) {
  for (std::size_t position = from; position < full.size();) {
    const std::size_t next = full.find('<', position);
    if (next == std::string_view::npos) {
      break;
    }
    // The cheap question first: only a position that carries a marker is worth
    // asking about quoting, which is what keeps a line full of '<' linear.
    for (const auto marker : markers) {
      const auto tag_offset = marker.find('<');
      if (tag_offset != std::string_view::npos && next - from >= tag_offset &&
          full.substr(next - tag_offset).starts_with(marker) &&
          !quotes.QuotedAt(next)) {
        return next - tag_offset;
      }
    }
    position = next + 1;
  }
  return std::string_view::npos;
}

std::size_t ReasoningToolMarker(std::string_view full, ToolMarkerSet markers,
                                QuoteTracker& quotes, std::size_t from) {
  auto found = EarliestMarker(full, markers, quotes, from);
  while (found != std::string_view::npos && quotes.UnclosedAt(found))
    found = EarliestMarker(full, markers, quotes, found + 1);
  return found;
}

// Bytes at the end of [0, end) that could still open a call marker. A marker
// that would open inside quoted prose is prose, so it is not held back.
std::size_t HeldMarkerPrefix(std::string_view full, std::size_t end,
                             ToolMarkerSet markers, QuoteTracker& quotes) {
  std::size_t maximum_marker = 0;
  for (const auto marker : markers) {
    maximum_marker = std::max(maximum_marker, marker.size());
  }
  const std::size_t maximum =
      std::min(end, maximum_marker > 0 ? maximum_marker - 1 : 0);
  for (std::size_t length = maximum; length > 0; --length) {
    const std::string_view suffix = full.substr(end - length, length);
    if (std::ranges::any_of(markers,
                            [&](std::string_view marker) {
                              return marker.starts_with(suffix);
                            }) &&
        !quotes.QuotedAt(end - length)) {
      return length;
    }
  }
  return 0;
}

bool ToolMarkerPrefix(std::string_view text, ToolMarkerSet markers) {
  return std::ranges::any_of(
      markers, [&](auto marker) { return marker.starts_with(text); });
}

// Client envelope syntax is removed only when it names a declared tool, or
// immediately echoes a call the parser accepted. Other XML stays content.
constexpr std::array<std::string_view, 1> kEnvelopeHeads{"<invoke name="};
constexpr std::array<std::string_view, 1> kEnvelopeParameters{
    "<parameter name="};
constexpr std::array<std::string_view, 2> kEnvelopeClosers{"</invoke>",
                                                           "</parameter>"};
// The last of `tags` at or before `stop`, or npos when there is none or the
// last one sits in quoted prose.
template<std::size_t N>
std::size_t LastUnquotedTag(std::string_view full, std::size_t stop,
                            std::size_t floor,
                            const std::array<std::string_view, N>& tags,
                            QuoteTracker& quotes) {
  if (stop <= floor) {
    return std::string_view::npos;
  }
  // Search only what the caller can use: a tag starting before `floor` is
  // discarded there, and these tags hold no `<`, so none can straddle a marker
  // or a closer and be missed.
  const std::string_view window = full.substr(floor, stop - floor);
  std::size_t last = std::string_view::npos;
  for (const auto tag : tags) {
    const auto found = window.rfind(tag);
    if (found == std::string_view::npos) {
      continue;
    }
    if (last == std::string_view::npos || found > last) {
      last = found;
    }
  }
  if (last == std::string_view::npos || quotes.QuotedAt(floor + last)) {
    return std::string_view::npos;
  }
  return floor + last;
}

bool DeclaredEnvelope(std::string_view tag,
                      std::span<const tokenization::ChatTool> tools) {
  const auto value = tag.substr(kEnvelopeHeads.front().size());
  if (value.empty() || (value.front() != '\"' && value.front() != '\''))
    return false;
  const auto end = value.find(value.front(), 1);
  return end != std::string_view::npos &&
         std::ranges::any_of(tools, [&](const auto& tool) {
           return tool.name == value.substr(1, end - 1);
         });
}

// Find a closed or truncated client envelope whose request context identifies
// a tool attempt. A bare parameter block is not enough evidence.
std::size_t EnvelopeBlockStart(std::string_view full, std::size_t stop,
                               std::size_t floor, ToolCloserSet closers,
                               std::span<const tokenization::ChatTool> tools,
                               bool after_call, QuoteTracker& quotes) {
  const auto opening =
      LastUnquotedTag(full, stop, floor, kEnvelopeHeads, quotes);
  if (opening == std::string_view::npos) {
    return std::string_view::npos;
  }
  const auto tag_end = full.find('>', opening);
  if (!after_call) {
    if (tag_end == std::string_view::npos || tag_end >= stop) {
      return std::string_view::npos;
    }
    if (!DeclaredEnvelope(full.substr(opening, tag_end - opening), tools)) {
      return std::string_view::npos;
    }
  }
  const auto region = TrimTrailing(full.substr(opening, stop - opening));
  for (const auto closer : kEnvelopeClosers) {
    if (region.ends_with(closer)) {
      return opening;
    }
  }
  if (region.find(kEnvelopeParameters.front()) == std::string_view::npos) {
    return std::string_view::npos;
  }
  for (const auto closer : closers) {
    if (region.find(closer) != std::string_view::npos) {
      return std::string_view::npos;
    }
  }
  return opening;
}

// Remove framing only with request context: a closer echo directly after a
// parsed call, or a client envelope naming a declared tool. Other XML is data.
// A dialect without closers removes nothing.
std::string_view ContentBefore(std::string_view full, std::size_t begin,
                               std::size_t end, ToolCloserSet closers,
                               QuoteTracker& quotes,
                               std::span<const tokenization::ChatTool> tools,
                               bool after_call) {
  const auto stop = std::min(end, full.size());
  if (stop <= begin)
    return {};
  if (closers.empty())
    return full.substr(begin, stop - begin);
  if (after_call) {
    auto cursor = begin;
    bool removed = false;
    while (cursor < stop) {
      while (cursor < stop &&
             std::isspace(static_cast<unsigned char>(full[cursor])))
        ++cursor;
      const auto tag = std::ranges::find_if(closers, [&](auto closer) {
        return full.substr(cursor, stop - cursor).starts_with(closer);
      });
      if (tag == closers.end() || quotes.QuotedAt(cursor))
        break;
      cursor += tag->size();
      removed = true;
    }
    if (removed)
      begin = cursor;
  }
  const auto slice = full.substr(begin, stop - begin);
  // The newline a model writes between or after its calls is layout, not a
  // reply: a turn of parallel calls would otherwise carry content "\n" (#673).
  if (after_call && Trim(slice).empty())
    return {};
  const bool adjacent_envelope =
      after_call && Trim(slice).starts_with(kEnvelopeHeads.front());
  if (const auto block = EnvelopeBlockStart(full, stop, begin, closers, tools,
                                            adjacent_envelope, quotes);
      block != std::string_view::npos) {
    return TrimTrailing(full.substr(begin, block - begin));
  }
  return slice;
}

// Hold only a possible client envelope. A declared-tool head must stay pending
// until final parsing decides whether it is quoted documentation or framing.
std::size_t FramingHold(std::string_view full, std::size_t end,
                        std::size_t floor, ToolCloserSet closers,
                        QuoteTracker& quotes,
                        std::span<const tokenization::ChatTool> tools) {
  if (closers.empty())
    return 0;
  std::size_t hold = 0;
  if (end > 0) {
    // Hold only a suffix that can still become admitted framing. A bare
    // comparison such as "3 < 5" is already prose once the space arrives.
    const auto open = full.find_last_of('<', end - 1);
    if (open != std::string_view::npos && open >= floor &&
        !quotes.QuotedAt(open)) {
      const auto suffix = full.substr(open, end - open);
      const auto prefix = [&](auto tags) {
        return std::ranges::any_of(
            tags, [&](auto tag) { return tag.starts_with(suffix); });
      };
      if (prefix(kEnvelopeHeads)) {
        hold = suffix.size();
      }
    }
  }
  if (const auto opening =
          LastUnquotedTag(full, end, floor, kEnvelopeHeads, quotes);
      opening != std::string_view::npos) {
    const auto tag_end = full.find('>', opening);
    if (tag_end == std::string_view::npos || tag_end >= end ||
        DeclaredEnvelope(full.substr(opening, tag_end - opening), tools)) {
      hold = std::max(hold, end - opening);
    }
  }
  // The separator before framing is removed with it. Keep trailing whitespace
  // undecided until the next piece establishes whether it introduces prose or
  // a held tag, rather than streaming a separator we cannot retract later.
  const auto ready = full.substr(floor, end - hold - floor);
  hold += ready.size() - TrimTrailing(ready).size();
  return hold;
}

std::string ArgumentsJson(
    std::span<const tokenization::ChatMessage::ToolArgument> arguments) {
  json::Value object = json::Value::object();
  for (const auto& argument : arguments) {
    if (argument.is_string) {
      object[argument.name] = argument.value;
      continue;
    }
    try {
      object[argument.name] = json::parse(argument.value);
    } catch (...) {
      object[argument.name] = argument.value;
    }
  }
  return object.dump();
}

// Qwen's XML-like arguments carry no type marker. The advertised schema is
// needed to distinguish a string such as 42 from the JSON number 42.
const json::Value* ResolveToolSchema(const json::Value& root,
                                     const json::Value& schema) {
  const auto* target = &schema;
  std::vector<const json::Value*> seen;
  while (const auto* reference = target->find("$ref")) {
    if (std::ranges::find(seen, target) != seen.end())
      return nullptr;
    seen.push_back(target);
    try {
      target = sampling::JsonConstraint::ResolveReference(root, *reference);
      // A parameter pointing to its containing tool schema is recursive.
      // Native best-effort grammar cannot enforce that recursion; do not
      // infer a definite scalar type from the outer parameter container.
      if (target == &root)
        return nullptr;
    } catch (const std::invalid_argument&) {
      return nullptr;  // Non-strict schemas may not be compilable.
    }
  }
  return target;
}

bool SchemaAccepts(const json::Value& root, const json::Value& original,
                   const json::Value& value, std::size_t depth = 0) {
  const auto* resolved = ResolveToolSchema(root, original);
  if (!resolved || depth > 16)
    return true;  // Retain text for unknown non-strict argument types.
  const auto& schema = *resolved;
  // Match value kinds, as llama.cpp's value_types(), rather than guessing
  // from the lexeme. {"const":"42"} is text even without an explicit type.
  const auto same_kind = [&](const json::Value& candidate) {
    return (candidate.is_string() && value.is_string()) ||
           (candidate.is_number() && value.is_number()) ||
           (candidate.is_bool() && value.is_bool()) ||
           (candidate.is_null() && value.is_null()) ||
           (candidate.is_array() && value.is_array()) ||
           (candidate.is_object() && value.is_object());
  };
  if (const auto* constant = schema.find("const"))
    return same_kind(*constant);
  if (const auto* values = schema.find("enum"); values && values->is_array())
    return std::ranges::any_of(values->items(), same_kind);
  const auto matches = [&](std::string_view type) {
    return (type == "string" && value.is_string()) ||
           (type == "number" && value.is_number()) ||
           (type == "integer" && value.is_number() &&
            std::floor(value.as_double()) == value.as_double()) ||
           (type == "boolean" && value.is_bool()) ||
           (type == "null" && value.is_null()) ||
           (type == "array" && value.is_array()) ||
           (type == "object" && value.is_object());
  };
  if (const auto* type = schema.find("type")) {
    if (type->is_string())
      return matches(type->get_str());
    if (type->is_array())
      return std::ranges::any_of(type->items(), [&](const auto& item) {
        return item.is_string() && matches(item.get_str());
      });
    return false;
  }
  for (const auto* name : {"anyOf", "oneOf"}) {
    if (const auto* choices = schema.find(name); choices && choices->is_array())
      return std::ranges::any_of(choices->items(), [&](const auto& item) {
        return SchemaAccepts(root, item, value, depth + 1);
      });
  }
  if (schema.contains("properties") ||
      (schema.contains("additionalProperties") &&
       !(schema.find("additionalProperties")->is_bool() &&
         schema.find("additionalProperties")->as_bool())))
    return value.is_object();
  if (const auto* parts = schema.find("allOf"); parts && parts->is_array())
    return std::ranges::all_of(parts->items(), [&](const auto& item) {
      return SchemaAccepts(root, item, value, depth + 1);
    });
  if (schema.contains("items") || schema.contains("prefixItems"))
    return value.is_array();
  if (schema.contains("pattern") || schema.contains("minLength") ||
      schema.contains("maxLength"))
    return value.is_string();
  return true;
}

bool StringOnly(const json::Value& root, const json::Value& schema,
                unsigned depth = 0) {
  if (depth > 32)
    return false;
  const auto* resolved = ResolveToolSchema(root, schema);
  if (!resolved)
    return false;
  if (resolved != &schema)
    return StringOnly(root, *resolved, depth + 1);
  if (const auto* type = schema.find("type"); type && type->is_string())
    return type->get_str() == "string";
  if (const auto* value = schema.find("const"))
    return value->is_string();
  if (const auto* values = schema.find("enum"); values && values->is_array())
    return !values->items().empty() &&
           std::ranges::all_of(values->items(), [](const auto& value) {
             return value.is_string();
           });
  for (const auto* key : {"anyOf", "oneOf"})
    if (const auto* values = schema.find(key); values && values->is_array())
      return !values->items().empty() &&
             std::ranges::all_of(values->items(), [&](const auto& value) {
               return StringOnly(root, value, depth + 1);
             });
  return false;
}

std::string ArgumentsPrefix(const ParsedToolCall& call) {
  auto prefix = ArgumentsJson(call.arguments);
  prefix.pop_back();
  return prefix;
}

void PartialStringArgument(ParsedToolCall& call, std::string_view name,
                           std::string_view value) {
  if (std::ranges::any_of(call.arguments, [&](const auto& argument) {
        return argument.name == name;
      }))
    return;  // Identical repeated parameters are discarded by the full parser.
  auto prefix = ArgumentsPrefix(call);
  if (!call.arguments.empty())
    prefix += ',';
  prefix += json::Value(std::string(name)).dump() + ":";
  auto quoted = json::Value(std::string(value)).dump();
  quoted.pop_back();
  call.partial_arguments = prefix + quoted;
}

// Resolves the schema's exact key. A declared key with surrounding spaces is
// preserved; otherwise the spelled name is trimmed, as llama.cpp's mapper
// does.
std::string QwenParameterName(const json::Value* properties,
                              std::string_view spelled) {
  return properties && properties->is_object() &&
                 properties->contains(std::string(spelled))
             ? std::string(spelled)
             : std::string(Trim(spelled));
}

// Interprets one scanned Qwen parameter against the advertised schema. Qwen's
// XML-like arguments carry no type marker, so the schema decides whether the
// value is a string or JSON; without one the raw text is kept.
bool InterpretQwenParameter(
    const std::optional<json::Value>& schema, const json::Value* properties,
    const tokenization::QwenToolCallParameter& parameter,
    tokenization::ChatMessage::ToolArgument* argument) {
  const std::string name = QwenParameterName(properties, parameter.name);
  if (name.empty())
    return false;
  const auto* property = properties ? properties->find(name) : nullptr;
  const bool string_allowed =
      !property || SchemaAccepts(*schema, *property,
                                 json::Value(std::string(parameter.value)));
  // Prefer text if the schema permits it; parsing ambiguous scalars as JSON
  // would silently change a caller's declared string type. A union also
  // admitting other types tries those first, as llama.cpp's qwen3-coder
  // parser does.
  std::optional<json::Value> typed;
  if (string_allowed && property) {
    typed = TryParseJson(Trim(parameter.value));
    if (!typed || typed->is_string() ||
        !SchemaAccepts(*schema, *property, *typed))
      typed.reset();
  }
  const bool is_string = string_allowed && !typed;
  std::string raw(is_string ? parameter.value : Trim(parameter.value));
  if (!is_string && !typed) {
    auto parsed = TryParseJson(raw);
    if (parsed && !SchemaAccepts(*schema, *property, *parsed))
      parsed.reset();
    if (!parsed) {
      auto converted = PythonLiteralsToJson(raw);
      auto alternative = TryParseJson(converted);
      if (alternative && SchemaAccepts(*schema, *property, *alternative)) {
        raw = std::move(converted);
        parsed = std::move(alternative);
      }
    }
    // As in llama.cpp, a value the grammar admitted is kept when its schema
    // cannot be enforced natively (e.g. a recursive or empty one). Recovery
    // without a grammar checks the whole call below.
    if (!parsed)
      return false;
  }
  *argument = {.name = name, .value = std::move(raw), .is_string = is_string};
  return true;
}

void ParseQwenCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr,
    bool require_schema = false, bool partial = false) {
  QuoteTracker call_quotes;
  call_quotes.Reset(text);
  std::size_t cursor = 0;
  while ((cursor = text.find(tokenization::QwenToolSyntax::kCallOpen,
                             cursor)) != std::string_view::npos) {
    if (call_quotes.QuotedAt(cursor) ||
        (partial && call_quotes.UnclosedAt(cursor))) {
      cursor += tokenization::QwenToolSyntax::kCallOpen.size();
      continue;
    }
    const auto marker_begin = cursor;
    const auto scan = tokenization::ScanQwenToolCall(text.substr(marker_begin));
    if (!scan.matched || !scan.call) {
      cursor = marker_begin + scan.progress;
      if (cursor == marker_begin)
        cursor += tokenization::QwenToolSyntax::kCallOpen.size();
      continue;
    }
    cursor = marker_begin + scan.progress;
    const auto& syntax = *scan.call;
    ParsedToolCall call;
    call.name = syntax.name;
    std::optional<json::Value> schema;
    for (const auto& tool : tools) {
      if (tool.name == call.name) {
        schema = TryParseJson(tool.parameters_json);
        break;
      }
    }
    const auto* object = schema ? ResolveToolSchema(*schema, *schema) : nullptr;
    const auto* properties = object ? object->find("properties") : nullptr;
    bool valid = true;
    bool complete = false;
    // An implicit end of reasoning is only tentative while the call is
    // unfinished: a declared call under the native grammar may still complete.
    const bool tentative = partial && syntax.canonical_header && schema &&
                           !require_schema &&
                           !call_quotes.UnclosedAt(marker_begin);
    if (syntax.native) {
      for (const auto& parameter : syntax.parameters) {
        // Recovery resumes after the rejected parameter, not after the call.
        tokenization::ChatMessage::ToolArgument argument;
        if (!InterpretQwenParameter(schema, properties, parameter, &argument)) {
          cursor = marker_begin + parameter.progress;
          valid = false;
          break;
        }
        // Models sometimes repeat a parameter. An identical copy is harmless;
        // conflicting copies leave no safe choice.
        const auto previous =
            std::ranges::find(call.arguments, argument.name,
                              [](const auto& arg) { return arg.name; });
        if (previous == call.arguments.end()) {
          call.arguments.push_back(std::move(argument));
        } else if (previous->value != argument.value ||
                   previous->is_string != argument.is_string) {
          cursor = marker_begin + parameter.progress;
          valid = false;
          break;
        }
      }
      if (valid && syntax.complete)
        complete = true;
      // Arguments after a rejected parameter are never streamed.
      if (!complete && tentative && valid && syntax.unfinished) {
        const std::string name =
            QwenParameterName(properties, syntax.unfinished->name);
        const auto* property = properties ? properties->find(name) : nullptr;
        if (syntax.unfinished->framed && !name.empty() &&
            (!property || StringOnly(*schema, *property)))
          PartialStringArgument(call, name, syntax.unfinished->value);
      }
    } else if (syntax.complete) {
      const auto parsed = TryParseJson(syntax.json_payload);
      if (parsed && parsed->is_object()) {
        call.name = parsed->member_str("name");
        const auto* arguments = parsed->find("arguments");
        if (!call.name.empty() && arguments && arguments->is_object()) {
          for (const auto& [name, value] : arguments->members())
            call.arguments.push_back(
                {.name = name,
                 .value = value.is_string() ? value.get_str() : value.dump(),
                 .is_string = value.is_string()});
          complete = true;
        }
      }
    }
    if (complete && !tools.empty() &&
        std::ranges::none_of(
            tools, [&](const auto& tool) { return tool.name == call.name; }))
      complete = false;
    if (complete && (require_schema || call_quotes.UnclosedAt(marker_begin))) {
      // An unfinished quotation is ambiguous. Restore the legacy fallback only
      // for a declared call whose complete arguments satisfy its schema.
      const auto tool =
          std::ranges::find(tools, call.name, &tokenization::ChatTool::name);
      if (tool == tools.end()) {
        complete = false;
      } else {
        try {
          const auto grammar = sampling::JsonConstraint::Compile(
              json::parse(tool->parameters_json), false);
          auto state = grammar->Start();
          for (const unsigned char byte : ArgumentsJson(call.arguments))
            state = grammar->Advance(state, byte);
          complete = grammar->Complete(state);
        } catch (const std::exception&) {
          complete = false;
        }
      }
    }
    if (complete || tentative) {
      call.id = RandomId("call_");
      if (!complete && !call.partial_arguments)
        call.partial_arguments = ArgumentsPrefix(call);
      calls->push_back(std::move(call));
      if (!complete)
        break;
      cursor = marker_begin + scan.end;
      // Parameter bytes belong to the call, not to prose quotation state.
      // An unmatched backtick in a file write must not quote the next call.
      call_quotes.Reset(text, cursor);
      if (spans)
        spans->emplace_back(marker_begin, cursor);
    }
  }
}

// Counts the argument prefix accepted by the advertised schema. A
// `string="false"` value that fails its declared type rejects the call, as for
// Qwen. Streaming keeps only the arguments before that rejection; strings and
// unknown parameters stay as the dialect wrote them.
std::size_t DeepSeekAcceptedArgumentCount(
    std::span<const tokenization::ChatTool> tools, std::string_view name,
    std::span<const models::deepseek_v4_flash::ChatMessage::ToolArgument>
        arguments) {
  const auto tool =
      std::ranges::find(tools, name, &tokenization::ChatTool::name);
  if (tool == tools.end())
    return arguments.size();
  const auto schema = TryParseJson(tool->parameters_json);
  if (!schema)
    return arguments.size();
  const auto* object = ResolveToolSchema(*schema, *schema);
  const auto* properties = object ? object->find("properties") : nullptr;
  if (!properties || !properties->is_object())
    return arguments.size();
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const auto& argument = arguments[index];
    if (argument.is_string)
      continue;
    const auto* property = properties->find(argument.name);
    if (!property)
      continue;
    const auto parsed = TryParseJson(Trim(argument.value));
    if (!parsed || !SchemaAccepts(*schema, *property, *parsed))
      return index;
  }
  return arguments.size();
}

// Converts a scanned DeepSeek argument list to the shared API form.
std::vector<tokenization::ChatMessage::ToolArgument> DeepSeekArguments(
    std::span<const models::deepseek_v4_flash::ChatMessage::ToolArgument>
        arguments) {
  std::vector<tokenization::ChatMessage::ToolArgument> converted;
  converted.reserve(arguments.size());
  for (const auto& argument : arguments)
    converted.push_back({.name = argument.name,
                         .value = argument.value,
                         .is_string = argument.is_string});
  return converted;
}

std::string NormalizeAtemToolName(std::string_view name,
                                  std::span<const tokenization::ChatTool> tools);
bool ParseAtemArgs(
    const std::vector<std::pair<std::string, std::string>>& params,
    std::vector<tokenization::ChatMessage::ToolArgument>* arguments);

void ParseDsmlCalls(
    std::string_view text, ToolMarkerSet markers,
    std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr,
    bool partial = false) {
  // The Qwen opener is not an envelope for this dialect even when the JSON
  // fallback grammar admits both.
  std::vector<std::string_view> dialect_markers;
  dialect_markers.reserve(markers.size() + 2);
  // Envelope openers only: a bare DSML prefix would turn a bare invoke
  // example into a false envelope for the span scanner. The canonical
  // full forms cover the JSON fallback, whose marker list carries only
  // the prefix.
  dialect_markers.push_back(
      models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpenWithSeparator);
  dialect_markers.push_back(
      models::deepseek_v4_flash::DeepSeekToolSyntax::kCallsOpen);
  dialect_markers.push_back("<｜DSML｜tool_calls｜>");
  for (const auto marker : markers) {
    if (marker != kQwenCallPrefix &&
        marker.find("tool_calls") != std::string_view::npos)
      dialect_markers.push_back(marker);
  }
  std::vector<models::deepseek_v4_flash::ScannedToolCall> scanned;
  models::deepseek_v4_flash::ScanDeepSeekToolCalls(text, dialect_markers,
                                                   &scanned, spans, partial);
  // Salvage only when no strict invoke opener exists: if one is present
  // the scanner already adjudicated it (valid, rejected, or truncated),
  // and resurrecting it leniently would execute incomplete calls.
  const bool strict_invoke_present =
      std::ranges::any_of(
          models::deepseek_v4_flash::DeepSeekToolSyntax::kInvokeOpens,
          [&](std::string_view open) { return text.find(open) != std::string_view::npos; });
  if (scanned.empty() && !partial && !strict_invoke_present) {
    // Lenient DSML: tags with whitespace after the pipe separators
    // (`<｜DSML｜ invoke name="...">`) miss every strict variant.
    const auto tag_at = [&](std::size_t invoke_pos) {
      if (invoke_pos == std::string_view::npos || invoke_pos < 1) return false;
      const std::size_t lt = text.rfind('<', invoke_pos);
      return lt != std::string_view::npos && invoke_pos - lt <= 16;
    };
    const auto read_attr = [&](std::size_t from, std::string_view attr,
                               std::string* value) {
      const std::size_t p = text.find(attr, from);
      if (p == std::string_view::npos) return std::string_view::npos;
      std::size_t i = p + attr.size();
      while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
      if (i >= text.size() || text[i] != '=') return std::string_view::npos;
      ++i;
      while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
      if (i >= text.size() || (text[i] != '"' && text[i] != '\'')) return std::string_view::npos;
      const char q = text[i++];
      const std::size_t begin = i;
      while (i < text.size() && text[i] != q) ++i;
      if (i >= text.size()) return std::string_view::npos;
      *value = std::string(text.substr(begin, i - begin));
      return i + 1;
    };
    std::size_t cursor = 0;
    while ((cursor = text.find("invoke", cursor)) != std::string_view::npos) {
      const std::size_t inv = cursor;
      cursor += 6;
      if (!tag_at(inv)) continue;
      std::string raw_name;
      std::size_t after_name = read_attr(inv + 6, "name", &raw_name);
      if (after_name == std::string_view::npos || raw_name.empty()) continue;
      const std::string name = NormalizeAtemToolName(raw_name, tools);
      const bool known =
          tools.empty() ||
          std::ranges::any_of(tools, [&](const auto& tool) { return tool.name == name; });
      if (!known) continue;
      std::size_t cur = after_name;
      std::vector<std::pair<std::string, std::string>> params;
      bool closed = false;
      while (cur < text.size()) {
        const std::size_t p_at = text.find("parameter", cur);
        const std::size_t c_at = text.find("invoke", cur);
        if (c_at != std::string_view::npos && (p_at == std::string_view::npos || c_at < p_at)) {
          const std::size_t gt = text.find('>', c_at);
          cur = gt == std::string_view::npos ? text.size() : gt + 1;
          closed = true;
          break;
        }
        if (p_at == std::string_view::npos) break;
        std::string pname;
        std::size_t after_pname = read_attr(p_at + 9, "name", &pname);
        if (after_pname == std::string_view::npos || pname.empty()) break;
        const std::size_t gt = text.find('>', after_pname);
        if (gt == std::string_view::npos) break;
        const std::size_t v_begin = gt + 1;
        const std::size_t v_end = text.find('<', v_begin);
        if (v_end == std::string_view::npos) break;
        params.emplace_back(pname, std::string(text.substr(v_begin, v_end - v_begin)));
        const std::size_t close_gt = text.find('>', v_end);
        if (close_gt == std::string_view::npos) break;
        cur = close_gt + 1;
      }
      if (!closed || params.empty()) continue;
      // A conflicting duplicate parameter is rejected by the strict
      // scanner; the lenient path must not resurrect it first-wins.
      bool conflict = false;
      for (std::size_t i = 0; i < params.size() && !conflict; ++i)
        for (std::size_t j = i + 1; j < params.size(); ++j)
          if (params[i].first == params[j].first &&
              params[i].second != params[j].second) {
            conflict = true;
            break;
          }
      if (conflict) continue;
      ParsedToolCall call;
      call.name = name;
      if (!ParseAtemArgs(params, &call.arguments)) continue;
      call.id = RandomId("call_");
      const std::size_t span_begin = text.rfind('<', inv);
      calls->push_back(std::move(call));
      if (spans)
        spans->emplace_back(span_begin == std::string_view::npos ? inv : span_begin, cur);
    }
  }

  for (auto& invocation : scanned) {
    const auto accepted = DeepSeekAcceptedArgumentCount(tools, invocation.name,
                                                        invocation.arguments);
    const auto arguments = std::span(invocation.arguments).first(accepted);
    const bool schema_valid = accepted == invocation.arguments.size();
    const bool valid = invocation.valid && schema_valid;
    if (valid && invocation.complete) {
      ParsedToolCall call;
      call.id = RandomId("call_");
      call.name = std::move(invocation.name);
      call.arguments = DeepSeekArguments(arguments);
      calls->push_back(std::move(call));
      continue;
    }
    if (!partial || invocation.name.empty())
      continue;
    ParsedToolCall call;
    call.id = RandomId("call_");
    call.name = std::move(invocation.name);
    call.arguments = DeepSeekArguments(arguments);
    if (invocation.unfinished && schema_valid)
      PartialStringArgument(call, invocation.unfinished->name,
                            invocation.unfinished->value);
    if (!call.partial_arguments)
      call.partial_arguments = ArgumentsPrefix(call);
    calls->push_back(std::move(call));
    break;
  }
}

// Scans one <|tool_call>call:NAME{...}<tool_call|> envelope at the start of
// `text`. The argument payload keeps its outer braces; quote-aware brace
// matching skips <|"|> and "..." strings so values may nest objects or carry
// braces in text.
struct GemmaCallScan {
  bool matched{false};
  std::string name;
  std::string args_text;
  // Bytes consumed before scanning resumes when the envelope is rejected;
  // bytes through the closer on success.
  std::size_t progress{0};
  std::size_t end{0};
};

GemmaCallScan ScanGemmaToolCall(std::string_view text) {
  GemmaCallScan scan;
  using Syntax = GemmaToolSyntax;
  if (!text.starts_with(Syntax::kCallOpen))
    return scan;
  std::size_t cursor = Syntax::kCallOpen.size();
  if (!text.substr(cursor).starts_with(Syntax::kCallPrefix)) {
    scan.progress = cursor;
    return scan;
  }
  cursor += Syntax::kCallPrefix.size();
  const std::size_t name_begin = cursor;
  while (cursor < text.size() &&
         ((text[cursor] >= 'a' && text[cursor] <= 'z') ||
          (text[cursor] >= 'A' && text[cursor] <= 'Z') ||
          (text[cursor] >= '0' && text[cursor] <= '9') || text[cursor] == '_' ||
          text[cursor] == '-' || text[cursor] == '.')) {
    ++cursor;
  }
  if (cursor == name_begin || cursor >= text.size() || text[cursor] != '{') {
    scan.progress = cursor > 0 ? cursor : Syntax::kCallOpen.size();
    return scan;
  }
  scan.name = std::string(text.substr(name_begin, cursor - name_begin));
  std::size_t depth = 0;
  std::size_t i = cursor;
  bool template_quote = false;
  bool in_string = false;
  for (; i < text.size();) {
    if (template_quote) {
      if (text.substr(i).starts_with(Syntax::kQuote)) {
        template_quote = false;
        i += Syntax::kQuote.size();
        continue;
      }
      ++i;
      continue;
    }
    if (in_string) {
      if (text[i] == '\\' && i + 1 < text.size()) {
        i += 2;
        continue;
      }
      if (text[i] == '"')
        in_string = false;
      ++i;
      continue;
    }
    if (text.substr(i).starts_with(Syntax::kQuote)) {
      template_quote = true;
      i += Syntax::kQuote.size();
      continue;
    }
    if (text[i] == '"') {
      in_string = true;
      ++i;
      continue;
    }
    if (text[i] == '{') {
      ++depth;
      ++i;
      continue;
    }
    if (text[i] == '}') {
      --depth;
      ++i;
      if (depth == 0)
        break;
      continue;
    }
    ++i;
  }
  if (depth != 0) {
    scan.progress = i;
    return scan;
  }
  scan.args_text = std::string(text.substr(cursor, i - cursor));
  if (!text.substr(i).starts_with(Syntax::kCallClose)) {
    scan.progress = i;
    return scan;
  }
  scan.end = i + Syntax::kCallClose.size();
  scan.matched = true;
  return scan;
}

// Splits on top-level `separator`, respecting "..." strings (with backslash
// escapes) and nested [] {}.
std::vector<std::string_view> GemmaSplitTopLevel(std::string_view text,
                                                 char separator) {
  std::vector<std::string_view> parts;
  std::size_t depth = 0;
  bool in_string = false;
  std::size_t begin = 0;
  for (std::size_t i = 0; i < text.size();) {
    const char c = text[i];
    if (in_string) {
      if (c == '\\' && i + 1 < text.size()) {
        i += 2;
        continue;
      }
      if (c == '"')
        in_string = false;
      ++i;
      continue;
    }
    if (c == '"') {
      in_string = true;
      ++i;
      continue;
    }
    if (c == '{' || c == '[') {
      ++depth;
      ++i;
      continue;
    }
    if (c == '}' || c == ']') {
      if (depth > 0)
        --depth;
      ++i;
      continue;
    }
    if (c == separator && depth == 0) {
      parts.push_back(text.substr(begin, i - begin));
      begin = i + 1;
    }
    ++i;
  }
  parts.push_back(text.substr(begin));
  return parts;
}

// Converts the raw {...} payload to shared API arguments. Template quotes
// become JSON quotes first; keys may be bare or quoted, values follow the
// JSON kinds with lenient bare-word strings (a model that skips quotes).
struct AtemRawCall {
  std::string name;
  std::vector<std::pair<std::string, std::string>> params;
};

struct AtemCallScan {
  bool matched{false};
  std::vector<AtemRawCall> calls;
  // Bytes consumed before scanning resumes when the envelope is rejected;
  // bytes through the envelope closer on success.
  std::size_t progress{0};
  std::size_t end{0};
};

// Scans one <atem:function_calls> envelope starting at text[0]. Parameter
// values run raw until their closer (the template emits scalars as-is);
// only ASCII whitespace is tolerated between elements, mirroring the
// template newline layout.
AtemCallScan ScanAtemToolCall(std::string_view text) {
  AtemCallScan scan;
  using Syntax = AtemToolSyntax;
  if (!text.starts_with(Syntax::kCallsOpen))
    return scan;
  std::size_t cursor = Syntax::kCallsOpen.size();
  const auto skip_ws = [&] {
    while (cursor < text.size() &&
           (text[cursor] == ' ' || text[cursor] == '\t' ||
            text[cursor] == '\r' || text[cursor] == '\n'))
      ++cursor;
  };
  const auto expect = [&](std::string_view token) {
    if (!text.substr(cursor).starts_with(token))
      return false;
    cursor += token.size();
    return true;
  };
  const auto read_quoted = [&](std::string* out) {
    if (!expect("\""))
      return false;
    const std::size_t begin = cursor;
    while (cursor < text.size() && text[cursor] != '"')
      ++cursor;
    if (cursor >= text.size() || cursor == begin)
      return false;
    *out = std::string(text.substr(begin, cursor - begin));
    ++cursor;
    return true;
  };
  skip_ws();
  bool any_invoke = false;
  while (text.substr(cursor).starts_with(Syntax::kInvokeOpen)) {
    cursor += Syntax::kInvokeOpen.size();
    skip_ws();
    std::string invoke_name;
    if (!expect("name=") || !read_quoted(&invoke_name)) {
      scan.progress = cursor > 0 ? cursor : Syntax::kCallsOpen.size();
      return scan;
    }
    skip_ws();
    if (!expect(">")) {
      scan.progress = cursor;
      return scan;
    }
    AtemRawCall call;
    call.name = std::move(invoke_name);
    for (;;) {
      skip_ws();
      if (text.substr(cursor).starts_with(Syntax::kInvokeClose)) {
        cursor += Syntax::kInvokeClose.size();
        break;
      }
      if (!text.substr(cursor).starts_with(Syntax::kParamOpen)) {
        scan.progress = cursor;
        return scan;
      }
      cursor += Syntax::kParamOpen.size();
      skip_ws();
      std::string param_name;
      if (!expect("name=") || !read_quoted(&param_name)) {
        scan.progress = cursor;
        return scan;
      }
      skip_ws();
      if (!expect(">")) {
        scan.progress = cursor;
        return scan;
      }
      const std::size_t value_begin = cursor;
      const std::size_t value_end = text.find(Syntax::kParamClose, cursor);
      if (value_end == std::string_view::npos) {
        scan.progress = cursor;
        return scan;
      }
      cursor = value_end + Syntax::kParamClose.size();
      call.params.emplace_back(
          std::move(param_name),
          std::string(text.substr(value_begin, value_end - value_begin)));
    }
    scan.calls.push_back(std::move(call));
    any_invoke = true;
    skip_ws();
  }
  if (!any_invoke) {
    scan.progress = cursor > 0 ? cursor : Syntax::kCallsOpen.size();
    return scan;
  }
  if (!expect(Syntax::kCallsClose)) {
    scan.progress = cursor;
    return scan;
  }
  scan.end = cursor;
  scan.matched = true;
  return scan;
}

// Converts one scanned invoke's raw parameters to shared API arguments,
// mirroring ParseGemmaArgs: values try JSON first (numbers, booleans, null,
// lists, objects), falling back to lenient bare strings.
bool ParseAtemArgs(
    const std::vector<std::pair<std::string, std::string>>& params,
    std::vector<tokenization::ChatMessage::ToolArgument>* arguments) {
  for (const auto& [key, raw] : params) {
    const std::string name = std::string(Trim(key));
    std::string value = std::string(Trim(raw));
    if (name.empty())
      return false;
    tokenization::ChatMessage::ToolArgument argument;
    argument.name = name;
    if (value.empty()) {
      argument.value = {};
      argument.is_string = true;
    } else if (const auto parsed = TryParseJson(value)) {
      if (parsed->is_string()) {
        argument.value = parsed->get_str();
        argument.is_string = true;
      } else {
        argument.value = std::move(value);
        argument.is_string = false;
      }
    } else {
      argument.value = std::move(value);
      argument.is_string = true;
    }
    const auto duplicate = std::ranges::find_if(
        *arguments,
        [&](const auto& existing) { return existing.name == argument.name; });
    if (duplicate == arguments->end())
      arguments->push_back(std::move(argument));
  }
  return true;
}

// Salvage forms the strict envelope scanner rejects but models emit in
// practice: pythonic kwargs `<atem:function_calls(name="v", ...)>` and
// malformed XML (missing <atem:invoke> opener, name fused onto the
// envelope tag). A salvage converts only when it unambiguously names
// one known tool (pythonic: inferred from the parameter set), so prose
// that merely mentions the markup stays plain text.
// Models also emit namespaced invoke names (`shell.shell`, from the
// template's `namespace.function` example) for tools registered bare.
std::string NormalizeAtemToolName(
    std::string_view name, std::span<const tokenization::ChatTool> tools) {
  if (tools.empty() ||
      std::ranges::any_of(tools, [&](const auto& tool) {
        return tool.name == name;
      }))
    return std::string(name);
  for (const std::size_t dot :
       {name.find('.'), name.rfind('.')}) {
    if (dot == std::string_view::npos || dot + 1 >= name.size()) continue;
    const std::string_view suffix = name.substr(dot + 1);
    if (std::ranges::any_of(tools, [&](const auto& tool) {
          return tool.name == suffix;
        }))
      return std::string(suffix);
  }
  return std::string(name);
}

std::optional<std::size_t> SalvagePythonicCall(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    ParsedToolCall* call) {
  std::size_t cursor = AtemToolSyntax::kCallsPrefix.size();
  const auto skip_ws = [&] {
    while (cursor < text.size() &&
           (text[cursor] == ' ' || text[cursor] == '\t' ||
            text[cursor] == '\r' || text[cursor] == '\n'))
      ++cursor;
  };
  skip_ws();
  if (cursor >= text.size() || text[cursor] != '(') return std::nullopt;
  ++cursor;
  std::vector<std::pair<std::string, std::string>> params;
  for (;;) {
    skip_ws();
    if (cursor < text.size() && text[cursor] == ')') {
      ++cursor;
      break;
    }
    const std::size_t name_begin = cursor;
    while (cursor < text.size() &&
           (std::isalnum(static_cast<unsigned char>(text[cursor])) ||
            text[cursor] == '_'))
      ++cursor;
    if (cursor == name_begin) return std::nullopt;
    const std::string name(text.substr(name_begin, cursor - name_begin));
    skip_ws();
    if (cursor >= text.size() || text[cursor] != '=') return std::nullopt;
    ++cursor;
    skip_ws();
    if (cursor >= text.size()) return std::nullopt;
    std::string raw;
    if (text[cursor] == '"' || text[cursor] == '\'') {
      const char quote = text[cursor];
      const std::size_t tok_begin = cursor;
      ++cursor;
      bool closed = false;
      while (cursor < text.size()) {
        if (text[cursor] == '\\') {
          cursor += 2;
          continue;
        }
        if (text[cursor] == quote) {
          ++cursor;
          closed = true;
          break;
        }
        ++cursor;
      }
      if (!closed) return std::nullopt;
      if (quote == '"') {
        raw = std::string(text.substr(tok_begin, cursor - tok_begin));
      } else {
        std::string decoded;
        for (std::size_t i = tok_begin + 1; i + 1 < cursor; ++i) {
          if (text[i] == '\\' && i + 1 < cursor - 1) {
            const char n = text[i + 1];
            if (n == 'n') {
              decoded += '\n';
              ++i;
              continue;
            }
            if (n == 't') {
              decoded += '\t';
              ++i;
              continue;
            }
            if (n == '\'' || n == '\\' || n == '"') {
              decoded += n;
              ++i;
              continue;
            }
          }
          decoded += text[i];
        }
        raw = json::Value(decoded).dump();
      }
    } else {
      const std::size_t val_begin = cursor;
      while (cursor < text.size() && text[cursor] != ',' &&
             text[cursor] != ')')
        ++cursor;
      std::string_view lit = text.substr(val_begin, cursor - val_begin);
      while (!lit.empty() &&
             std::isspace(static_cast<unsigned char>(lit.back())))
        lit.remove_suffix(1);
      if (lit.empty()) return std::nullopt;
      raw = std::string(lit);
    }
    params.emplace_back(name, std::move(raw));
    skip_ws();
    if (cursor < text.size() && text[cursor] == ',') {
      ++cursor;
      continue;
    }
    if (cursor < text.size() && text[cursor] == ')') {
      ++cursor;
      break;
    }
    return std::nullopt;
  }
  if (params.empty()) return std::nullopt;
  std::string inferred;
  for (const auto& tool : tools) {
    const auto schema = TryParseJson(tool.parameters_json);
    const auto* object = schema ? ResolveToolSchema(*schema, *schema) : nullptr;
    const auto* properties = object ? object->find("properties") : nullptr;
    if (properties == nullptr) continue;
    bool covers = true;
    for (const auto& param : params)
      if (!properties->contains(param.first)) {
        covers = false;
        break;
      }
    if (!covers) continue;
    if (!inferred.empty()) return std::nullopt;  // ambiguous inference
    inferred = tool.name;
  }
  if (inferred.empty()) return std::nullopt;
  call->name = inferred;
  if (!ParseAtemArgs(params, &call->arguments)) return std::nullopt;
  return cursor;
}

std::optional<std::size_t> SalvageMalformedXmlCall(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    ParsedToolCall* call) {
  using Syntax = AtemToolSyntax;
  std::size_t cursor = AtemToolSyntax::kCallsPrefix.size();
  const auto skip_ws = [&] {
    while (cursor < text.size() &&
           (text[cursor] == ' ' || text[cursor] == '\t' ||
            text[cursor] == '\r' || text[cursor] == '\n'))
      ++cursor;
  };
  skip_ws();
  if (cursor < text.size() && text[cursor] != '<') {
    // A lost/replaced envelope close (replacement char for '>') sits
    // between the prefix and the invoke opener.
    const std::size_t lt = text.find('<', cursor);
    if (lt != std::string_view::npos && lt - cursor <= 4) cursor = lt;
  }
  std::string name;
  if (text.substr(cursor).starts_with(Syntax::kInvokeOpen)) {
    // Envelope close lost/replaced: `<atem:function_calls�<atem:invoke ...>`.
    cursor += Syntax::kInvokeOpen.size();
    skip_ws();
    if (!text.substr(cursor).starts_with("name=")) return std::nullopt;
    cursor += 5;
    skip_ws();
    if (cursor >= text.size() || text[cursor] != '"') return std::nullopt;
    ++cursor;
    const std::size_t begin = cursor;
    while (cursor < text.size() && text[cursor] != '"') ++cursor;
    if (cursor >= text.size() || cursor == begin) return std::nullopt;
    name = std::string(text.substr(begin, cursor - begin));
    ++cursor;
    skip_ws();
    if (cursor >= text.size() || text[cursor] != '>') return std::nullopt;
    ++cursor;
  } else if (text.substr(cursor).starts_with("name=")) {
    cursor += 5;
    if (cursor >= text.size() || text[cursor] != '"') return std::nullopt;
    ++cursor;
    const std::size_t begin = cursor;
    while (cursor < text.size() && text[cursor] != '"') ++cursor;
    if (cursor >= text.size() || cursor == begin) return std::nullopt;
    name = std::string(text.substr(begin, cursor - begin));
    ++cursor;
    skip_ws();
    if (cursor >= text.size() || text[cursor] != '>') return std::nullopt;
    ++cursor;
  } else {
    const std::size_t begin = cursor;
    while (cursor < text.size() &&
           (std::isalnum(static_cast<unsigned char>(text[cursor])) ||
            text[cursor] == '_' || text[cursor] == '.' ||
            text[cursor] == '-' || text[cursor] == '/'))
      ++cursor;
    if (cursor == begin) return std::nullopt;
    std::string_view raw = text.substr(begin, cursor - begin);
    const std::size_t slash = raw.rfind('/');
    name = std::string(slash == std::string_view::npos ? raw
                                                      : raw.substr(slash + 1));
    skip_ws();
    if (cursor < text.size() && text[cursor] == '"') ++cursor;
    skip_ws();
    if (cursor >= text.size() || text[cursor] != '>') return std::nullopt;
    ++cursor;
  }
  if (name.empty()) return std::nullopt;
  {
    const std::string normalized = NormalizeAtemToolName(name, tools);
    const bool name_is_tool =
        tools.empty() || normalized != name ||
        std::ranges::any_of(tools, [&](const auto& tool) {
          return tool.name == name;
        });
    if (!name_is_tool) {
      // Bare-parameter envelope: the token just read is a parameter
      // name and its raw value runs to the parameter closer.
      const std::size_t ve = text.find(Syntax::kParamClose, cursor);
      if (ve == std::string_view::npos) return std::nullopt;
      std::vector<std::pair<std::string, std::string>> bare_params;
      bare_params.emplace_back(
          name, std::string(text.substr(cursor, ve - cursor)));
      cursor = ve + Syntax::kParamClose.size();
      skip_ws();
      if (text.substr(cursor).starts_with(Syntax::kInvokeClose))
        cursor += Syntax::kInvokeClose.size();
      skip_ws();
      if (text.substr(cursor).starts_with(Syntax::kCallsClose))
        cursor += Syntax::kCallsClose.size();
      std::string inferred;
      for (const auto& tool : tools) {
        const auto schema = TryParseJson(tool.parameters_json);
        const auto* object =
            schema ? ResolveToolSchema(*schema, *schema) : nullptr;
        const auto* properties =
            object ? object->find("properties") : nullptr;
        if (properties == nullptr) continue;
        if (!properties->contains(bare_params[0].first)) continue;
        if (!inferred.empty()) return std::nullopt;
        inferred = tool.name;
      }
      if (inferred.empty()) return std::nullopt;
      call->name = inferred;
      if (!ParseAtemArgs(bare_params, &call->arguments)) return std::nullopt;
      return cursor;
    }
  }
  std::vector<std::pair<std::string, std::string>> params;
  for (;;) {
    skip_ws();
    if (text.substr(cursor).starts_with(Syntax::kInvokeClose)) {
      cursor += Syntax::kInvokeClose.size();
      break;
    }
    if (text.substr(cursor).starts_with(Syntax::kCallsClose)) break;
    if (!text.substr(cursor).starts_with(Syntax::kParamOpen))
      return std::nullopt;
    cursor += Syntax::kParamOpen.size();
    skip_ws();
    if (!text.substr(cursor).starts_with("name=")) return std::nullopt;
    cursor += 5;
    skip_ws();
    if (cursor >= text.size() || text[cursor] != '"') return std::nullopt;
    ++cursor;
    const std::size_t name_begin = cursor;
    while (cursor < text.size() && text[cursor] != '"') ++cursor;
    if (cursor >= text.size() || cursor == name_begin) return std::nullopt;
    std::string param_name(text.substr(name_begin, cursor - name_begin));
    ++cursor;
    skip_ws();
    if (cursor >= text.size() || text[cursor] != '>') return std::nullopt;
    ++cursor;
    const std::size_t value_begin = cursor;
    const std::size_t value_end = text.find(Syntax::kParamClose, cursor);
    if (value_end == std::string_view::npos) return std::nullopt;
    params.emplace_back(
        std::move(param_name),
        std::string(text.substr(value_begin, value_end - value_begin)));
    cursor = value_end + Syntax::kParamClose.size();
  }
  if (params.empty()) return std::nullopt;
  skip_ws();
  if (text.substr(cursor).starts_with(Syntax::kCallsClose))
    cursor += Syntax::kCallsClose.size();
  name = NormalizeAtemToolName(name, tools);
  const bool known =
      tools.empty() || std::ranges::any_of(tools, [&](const auto& tool) {
        return tool.name == name;
      });
  if (!known) return std::nullopt;
  call->name = name;
  if (!ParseAtemArgs(params, &call->arguments)) return std::nullopt;
  return cursor;
}

std::optional<std::size_t> TrySalvageAtemCall(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans,
    std::size_t marker_begin) {
  ParsedToolCall call;
  auto consumed = SalvagePythonicCall(text, tools, &call);
  if (!consumed) consumed = SalvageMalformedXmlCall(text, tools, &call);
  if (!consumed) return std::nullopt;
  call.id = RandomId("call_");
  calls->push_back(std::move(call));
  if (spans) spans->emplace_back(marker_begin, marker_begin + *consumed);
  return consumed;
}

void ParseAtemCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  std::size_t cursor = 0;
  while ((cursor = text.find(AtemToolSyntax::kCallsPrefix, cursor)) !=
         std::string_view::npos) {
    const auto marker_begin = cursor;
    const auto rest = text.substr(marker_begin);
    if (!rest.starts_with(AtemToolSyntax::kCallsOpen)) {
      if (const auto salvaged =
              TrySalvageAtemCall(rest, tools, calls, spans, marker_begin)) {
        cursor = marker_begin + *salvaged;
        continue;
      }
      cursor = marker_begin + AtemToolSyntax::kCallsPrefix.size();
      continue;
    }
    const auto scan = ScanAtemToolCall(rest);
    if (!scan.matched) {
      if (const auto salvaged =
              TrySalvageAtemCall(rest, tools, calls, spans, marker_begin)) {
        cursor = marker_begin + *salvaged;
        continue;
      }
      cursor = marker_begin + (scan.progress > 0
                                   ? scan.progress
                                   : AtemToolSyntax::kCallsOpen.size());
      continue;
    }
    cursor = marker_begin + scan.end;
    for (const auto& raw : scan.calls) {
      ParsedToolCall call;
      call.name = NormalizeAtemToolName(raw.name, tools);
      const bool known =
          tools.empty() || std::ranges::any_of(tools, [&](const auto& tool) {
            return tool.name == call.name;
          });
      if (known && ParseAtemArgs(raw.params, &call.arguments)) {
        call.id = RandomId("call_");
        calls->push_back(std::move(call));
        if (spans)
          spans->emplace_back(marker_begin, cursor);
      }
    }
  }
}

// End (exclusive) of the JSON object that starts at text[0] == '{', or npos
// while it is unfinished.
std::size_t MistralObjectEnd(std::string_view text) {
  int depth = 0;
  bool in_string = false, escaped = false;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (in_string) {
      if (escaped)
        escaped = false;
      else if (c == '\\')
        escaped = true;
      else if (c == '"')
        in_string = false;
      continue;
    }
    if (c == '"')
      in_string = true;
    else if (c == '{')
      ++depth;
    else if (c == '}' && --depth == 0)
      return i + 1;
  }
  return std::string_view::npos;
}

// Splits a JSON object's top level into (key, raw value text) pairs.
bool SplitMistralObject(
    std::string_view object,
    std::vector<std::pair<std::string, std::string>>* params) {
  std::size_t i = 1;
  const auto skip = [&] {
    while (i < object.size() &&
           std::isspace(static_cast<unsigned char>(object[i])))
      ++i;
  };
  const auto scan_value = [&](std::size_t from) {
    int depth = 0;
    bool in_string = false, escaped = false;
    std::size_t j = from;
    for (; j < object.size(); ++j) {
      const char c = object[j];
      if (in_string) {
        if (escaped)
          escaped = false;
        else if (c == '\\')
          escaped = true;
        else if (c == '"')
          in_string = false;
        continue;
      }
      if (c == '"')
        in_string = true;
      else if (c == '{' || c == '[')
        ++depth;
      else if ((c == '}' || c == ']') && depth > 0)
        --depth;
      else if (depth == 0 && (c == ',' || c == '}'))
        break;
    }
    return j;
  };
  skip();
  if (i < object.size() && object[i] == '}')
    return true;
  while (i < object.size()) {
    skip();
    if (i >= object.size() || object[i] != '"')
      return false;
    std::size_t key_end = i + 1;
    bool escaped = false;
    for (; key_end < object.size(); ++key_end) {
      if (escaped)
        escaped = false;
      else if (object[key_end] == '\\')
        escaped = true;
      else if (object[key_end] == '"')
        break;
    }
    if (key_end >= object.size())
      return false;
    const auto key_json = object.substr(i, key_end - i + 1);
    std::string key(key_json.substr(1, key_json.size() - 2));
    if (const auto parsed = TryParseJson(key_json); parsed && parsed->is_string())
      key = parsed->get_str();
    i = key_end + 1;
    skip();
    if (i >= object.size() || object[i] != ':')
      return false;
    ++i;
    skip();
    const std::size_t end = scan_value(i);
    if (end > object.size())
      return false;
    params->emplace_back(std::move(key), std::string(object.substr(i, end - i)));
    i = end;
    if (i < object.size() && object[i] == ',') {
      ++i;
      continue;
    }
    break;
  }
  return true;
}

void ParseMistralCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  std::size_t cursor = 0;
  while ((cursor = text.find(MistralToolSyntax::kCallsOpen, cursor)) !=
         std::string_view::npos) {
    const std::size_t marker_begin = cursor;
    std::size_t at = cursor + MistralToolSyntax::kCallsOpen.size();
    const std::size_t args = text.find(MistralToolSyntax::kArgs, at);
    cursor = at;
    if (args == std::string_view::npos)
      break;
    const std::string name(Trim(text.substr(at, args - at)));
    const std::size_t body = args + MistralToolSyntax::kArgs.size();
    if (body >= text.size() || text[body] != '{')
      continue;
    const std::size_t len = MistralObjectEnd(text.substr(body));
    if (len == std::string_view::npos)
      break;
    cursor = body + len;
    const bool known =
        tools.empty() || std::ranges::any_of(tools, [&](const auto& tool) {
          return tool.name == name;
        });
    std::vector<std::pair<std::string, std::string>> params;
    ParsedToolCall call;
    call.name = name;
    if (known && !name.empty() &&
        SplitMistralObject(text.substr(body, len), &params) &&
        ParseAtemArgs(params, &call.arguments)) {
      call.id = RandomId("call_");
      calls->push_back(std::move(call));
      if (spans)
        spans->emplace_back(marker_begin, cursor);
    }
  }
}

bool ParseGemmaArgs(
    std::string_view args_text,
    std::vector<tokenization::ChatMessage::ToolArgument>* arguments) {
  std::string normalized;
  normalized.reserve(args_text.size());
  for (std::size_t i = 0; i < args_text.size();) {
    if (args_text.substr(i).starts_with(GemmaToolSyntax::kQuote)) {
      normalized += '"';
      i += GemmaToolSyntax::kQuote.size();
    } else {
      normalized += args_text[i];
      ++i;
    }
  }
  const std::string_view body = normalized;
  if (body.size() < 2 || body.front() != '{' || body.back() != '}')
    return false;
  const std::string_view inner = body.substr(1, body.size() - 2);
  if (Trim(inner).empty())
    return true;
  for (const auto entry : GemmaSplitTopLevel(inner, ',')) {
    const auto fields = GemmaSplitTopLevel(entry, ':');
    if (fields.empty())
      return false;
    // A value may itself contain top-level colons (nested objects); only
    // the first colon separates the key.
    std::string_view key = fields.front();
    std::string_view value;
    if (fields.size() == 1) {
      value = {};
    } else {
      const auto value_begin =
          static_cast<std::size_t>(fields[1].data() - entry.data());
      value = entry.substr(value_begin);
    }
    key = Trim(key);
    value = Trim(value);
    if (key.size() >= 2 && key.front() == '"' && key.back() == '"')
      key = Trim(key.substr(1, key.size() - 2));
    if (key.empty())
      return false;
    tokenization::ChatMessage::ToolArgument argument;
    argument.name = std::string(key);
    if (value.empty()) {
      argument.value = {};
      argument.is_string = true;
    } else if (const auto parsed = TryParseJson(value)) {
      if (parsed->is_string()) {
        argument.value = parsed->get_str();
        argument.is_string = true;
      } else {
        argument.value = std::string(value);
        argument.is_string = false;
      }
    } else {
      argument.value = std::string(value);
      argument.is_string = true;
    }
    const auto duplicate = std::ranges::find_if(
        *arguments,
        [&](const auto& existing) { return existing.name == argument.name; });
    if (duplicate == arguments->end())
      arguments->push_back(std::move(argument));
  }
  return true;
}

// Llama-3.1 custom tool calls: a bare JSON object
// {"name": "fn", "parameters": {...}} anywhere in the assistant text.
// Only complete objects match; an unterminated object reports progress.
struct LlamaCallScan {
  bool matched{false};
  std::size_t progress{0};
  std::size_t end{0};
  std::string name;
  std::vector<std::pair<std::string, std::string>> args;
  std::vector<bool> arg_is_string;
};

static bool LlamaJsonEnd(std::string_view text, std::size_t* end) {
  int depth = 0;
  bool in_str = false;
  bool escaped = false;
  for (std::size_t i = 0; i < text.size(); ++i) {
    const char c = text[i];
    if (in_str) {
      if (escaped) {
        escaped = false;
      } else if (c == '\\') {
        escaped = true;
      } else if (c == '"') {
        in_str = false;
      }
    } else if (c == '"') {
      in_str = true;
    } else if (c == '{') {
      ++depth;
    } else if (c == '}') {
      if (--depth == 0) {
        *end = i + 1;
        return true;
      }
    }
  }
  return false;
}

LlamaCallScan ScanLlamaToolCall(std::string_view text) {
  LlamaCallScan scan;
  constexpr std::string_view kOpen = LlamaToolSyntax::kCallOpen;
  if (!text.starts_with(kOpen))
    return scan;
  std::size_t end = 0;
  if (!LlamaJsonEnd(text, &end))
    return scan;
  scan.progress = end;
  const auto parsed = TryParseJson(text.substr(0, end));
  if (!parsed || !parsed->is_object())
    return scan;
  const std::string name = parsed->member_str("name");
  const auto* params = parsed->find("parameters");
  if (name.empty() || params == nullptr || !params->is_object())
    return scan;
  scan.name = name;
  for (const auto& [arg_name, arg_value] : params->members()) {
    scan.args.emplace_back(arg_name, arg_value.is_string() ? arg_value.get_str()
                                                           : arg_value.dump());
    scan.arg_is_string.push_back(arg_value.is_string());
  }
  scan.end = end;
  scan.matched = true;
  return scan;
}

void ParseLlamaCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  QuoteTracker call_quotes;
  call_quotes.Reset(text);
  std::size_t cursor = 0;
  while ((cursor = text.find(LlamaToolSyntax::kCallOpen, cursor)) !=
         std::string_view::npos) {
    if (call_quotes.QuotedAt(cursor)) {
      cursor += LlamaToolSyntax::kCallOpen.size();
      continue;
    }
    const auto marker_begin = cursor;
    const auto scan = ScanLlamaToolCall(text.substr(marker_begin));
    if (!scan.matched) {
      cursor = marker_begin + 1;
      continue;
    }
    cursor = marker_begin + scan.end;
    const bool known =
        tools.empty() || std::ranges::any_of(tools, [&](const auto& tool) {
          return tool.name == scan.name;
        });
    if (!known)
      continue;
    ParsedToolCall call;
    call.name = scan.name;
    for (std::size_t k = 0; k < scan.args.size(); ++k) {
      tokenization::ChatMessage::ToolArgument argument;
      argument.name = scan.args[k].first;
      argument.value = scan.args[k].second;
      argument.is_string = scan.arg_is_string[k];
      call.arguments.push_back(std::move(argument));
    }
    call.id = RandomId("call_");
    calls->push_back(std::move(call));
    call_quotes.Reset(text, cursor);
    if (spans)
      spans->emplace_back(marker_begin, cursor);
  }
}

void ParseGemmaCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  QuoteTracker call_quotes;
  call_quotes.Reset(text);
  std::size_t cursor = 0;
  while ((cursor = text.find(GemmaToolSyntax::kCallOpen, cursor)) !=
         std::string_view::npos) {
    if (call_quotes.QuotedAt(cursor)) {
      cursor += GemmaToolSyntax::kCallOpen.size();
      continue;
    }
    const auto marker_begin = cursor;
    const auto scan = ScanGemmaToolCall(text.substr(marker_begin));
    if (!scan.matched) {
      cursor = marker_begin + (scan.progress > 0
                                   ? scan.progress
                                   : GemmaToolSyntax::kCallOpen.size());
      continue;
    }
    cursor = marker_begin + scan.end;
    ParsedToolCall call;
    call.name = scan.name;
    const bool known =
        tools.empty() || std::ranges::any_of(tools, [&](const auto& tool) {
          return tool.name == call.name;
        });
    if (known && ParseGemmaArgs(scan.args_text, &call.arguments)) {
      call.id = RandomId("call_");
      calls->push_back(std::move(call));
      call_quotes.Reset(text, cursor);
      if (spans)
        spans->emplace_back(marker_begin, cursor);
    }
  }
}

// Repair path for the deterministic garble Inkling produces at low
// thinking effort: {"name"":"shell","":"df -h"}} instead of
// {"name":"shell","args":{"command":"df -h"}}. The string literals
// survive in order; recover the call by taking the function name from
// the pre-marker head text (or the first literal matching a declared
// tool) and assigning the remaining non-empty string values, in
// order, to the tool's required parameters.
bool TryRepairInklingInvoke(std::string_view head, std::string_view json_text,
                            std::span<const tokenization::ChatTool> tools,
                            ParsedToolCall* call) {
  std::vector<std::string> strs;
  for (std::size_t i = 0; i < json_text.size();) {
    if (json_text[i] != '"') {
      ++i;
      continue;
    }
    ++i;
    std::string cur;
    bool esc = false;
    for (; i < json_text.size(); ++i) {
      const char c = json_text[i];
      if (esc) {
        cur += (c == 'n' ? '\n' : c == 't' ? '\t' : c == 'r' ? '\r' : c);
        esc = false;
        continue;
      }
      if (c == '\\') {
        esc = true;
        continue;
      }
      if (c == '"') {
        ++i;
        break;
      }
      cur += c;
    }
    strs.push_back(std::move(cur));
  }
  const auto find_tool = [&](std::string_view name) -> const tokenization::ChatTool* {
    for (const auto& tool : tools) {
      if (std::string_view(tool.name) == name) return &tool;
    }
    return nullptr;
  };
  std::string name = std::string(Trim(head));
  std::size_t idx = 0;
  const tokenization::ChatTool* tool = name.empty() ? nullptr : find_tool(name);
  if (tool == nullptr) {
    for (std::size_t i = 0; i < strs.size(); ++i) {
      if (const auto* t = find_tool(strs[i])) {
        name = strs[i];
        tool = t;
        idx = i + 1;
        break;
      }
    }
    if (tool == nullptr) return false;
  }
  if (idx < strs.size() && strs[idx] == "name") ++idx;
  if (idx < strs.size() && strs[idx] == name) ++idx;
  std::vector<std::string> values;
  for (std::size_t i = idx; i < strs.size(); ++i) {
    if (!strs[i].empty()) values.push_back(strs[i]);
  }
  std::vector<std::string> params;
  try {
    const auto schema = json::parse(tool->parameters_json);
    if (const auto* req = schema.find("required"); req && req->is_array()) {
      for (const auto& v : req->items()) {
        if (v.is_string()) params.push_back(v.get_str());
      }
    }
    if (params.empty()) {
      if (const auto* props = schema.find("properties");
          props && props->is_object()) {
        for (const auto& [k, v] : props->members()) params.push_back(k);
      }
    }
  } catch (const std::exception&) {
    return false;
  }
  if (params.empty() || values.size() != params.size()) return false;
  call->id = RandomId("call_");
  call->name = name;
  call->arguments.clear();
  for (std::size_t i = 0; i < params.size(); ++i) {
    tokenization::ChatMessage::ToolArgument arg;
    arg.name = params[i];
    arg.is_string = true;
    arg.value = values[i];
    call->arguments.push_back(std::move(arg));
  }
  return true;
}

ParsedGeneration ParseInklingGeneration(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required) {
  constexpr std::string_view kMsgOpen = "<|message_model|>";
  constexpr std::string_view kMsgClose = "<|end_message|>";
  constexpr std::string_view kThinkOpen = "<|content_thinking|>";
  constexpr std::string_view kTextOpen = "<|content_text|>";
  constexpr std::string_view kToolJsonOpen = "<|content_invoke_tool_json|>";
  constexpr std::string_view kEndSampling = "<|content_model_end_sampling|>";

  ParsedGeneration parsed;
  const bool allow_tools =
      !tools.empty() && choice != ChatRequest::ToolChoice::kNone;
  std::size_t pos = 0;

  auto strip_end_sampling = [&](std::string_view sv) {
    if (const auto end = sv.find(kEndSampling); end != std::string_view::npos) {
      sv = sv.substr(0, end);
    }
    while (sv.starts_with(kMsgClose))
      sv.remove_prefix(kMsgClose.size());
    while (sv.ends_with(kMsgClose))
      sv.remove_suffix(kMsgClose.size());
    return sv;
  };

  while (pos < raw.size()) {
    const auto msg_pos = raw.find(kMsgOpen, pos);
    const auto end_pos = raw.find(kMsgClose, pos);
    const bool has_implicit_body =
        (msg_pos == std::string_view::npos || end_pos < msg_pos) &&
        (raw.substr(pos).find(kThinkOpen) != std::string_view::npos ||
         raw.substr(pos).find(kTextOpen) != std::string_view::npos ||
         raw.substr(pos).find(kToolJsonOpen) != std::string_view::npos ||
         end_pos != std::string_view::npos);
    std::size_t body_start = 0;
    std::size_t msg_end = std::string_view::npos;
    if (has_implicit_body) {
      body_start = pos;
      msg_end = end_pos;
    } else if (msg_pos == std::string_view::npos) {
      const auto tail = strip_end_sampling(raw.substr(pos));
      if (!tail.empty())
        parsed.text += tail;
      break;
    } else {
      if (msg_pos > pos) {
        const auto prefix = strip_end_sampling(raw.substr(pos, msg_pos - pos));
        if (!prefix.empty())
          parsed.text += prefix;
      }
      body_start = msg_pos + kMsgOpen.size();
      msg_end = raw.find(kMsgClose, body_start);
    }
    const std::string_view body =
        msg_end == std::string_view::npos
            ? strip_end_sampling(raw.substr(body_start))
            : raw.substr(body_start, msg_end - body_start);
    pos = msg_end == std::string_view::npos ? raw.size()
                                            : msg_end + kMsgClose.size();

    if (body.starts_with(kThinkOpen)) {
      const auto think = Trim(body.substr(kThinkOpen.size()));
      if (!think.empty()) {
        if (!parsed.reasoning_content.empty())
          parsed.reasoning_content += "\n";
        parsed.reasoning_content += think;
      }
    } else if (body.starts_with(kTextOpen)) {
      const std::string_view inner = body.substr(kTextOpen.size());
      // Models sometimes wrap the invoke form inside a text message
      // (`<|content_text|>name<|content_invoke_tool_json|>{...}`).
      // When the text body opens with exactly that shape for a declared
      // tool, recover the call instead of leaking the markup as prose.
      const auto json_tag = inner.find(kToolJsonOpen);
      bool recovered = false;
      if (allow_tools && json_tag != std::string_view::npos) {
        const std::string_view head = Trim(inner.substr(0, json_tag));
        const bool head_declared =
            std::ranges::any_of(tools, [&](const tokenization::ChatTool& tool) {
              return std::string_view(tool.name) == head;
            });
        if (head_declared) {
          try {
            const auto obj = json::parse(std::string(
                Trim(inner.substr(json_tag + kToolJsonOpen.size()))));
            const auto* name_val = obj.find("name");
            const auto* args_val = obj.find("args");
            if (name_val && name_val->is_string() &&
                std::string_view(name_val->get_str()) == head) {
              ParsedToolCall call;
              call.id = RandomId("call_");
              call.name = std::string(head);
              if (args_val && args_val->is_object()) {
                for (const auto& [k, v] : args_val->members()) {
                  tokenization::ChatMessage::ToolArgument arg;
                  arg.name = k;
                  arg.is_string = v.is_string();
                  arg.value = v.is_string() ? v.get_str() : v.dump();
                  call.arguments.push_back(std::move(arg));
                }
              }
              parsed.tool_calls.push_back(std::move(call));
              parsed.hide_tool_markup = true;
              recovered = true;
            }
          } catch (const std::exception&) {
          }
        }
        if (!recovered && msg_end != std::string_view::npos) {
          // Repair only at segment end: during streaming a partial
          // invoke JSON would be mis-repaired from its key literals
          // (e.g. "args" taken as the first argument value) and emitted
          // as a bogus complete call that final validation rejects.
          ParsedToolCall repaired;
          if (TryRepairInklingInvoke(
                  head, inner.substr(json_tag + kToolJsonOpen.size()), tools,
                  &repaired)) {
            parsed.tool_calls.push_back(std::move(repaired));
            parsed.hide_tool_markup = true;
            recovered = true;
          }
        }
      }
      if (!recovered)
        parsed.text += inner;
    } else if (const auto json_tag = body.find(kToolJsonOpen);
               json_tag != std::string_view::npos && allow_tools) {
      const auto json_str = Trim(body.substr(json_tag + kToolJsonOpen.size()));
      if (msg_end != std::string_view::npos || !json_str.empty()) {
        try {
          const auto obj = json::parse(std::string(json_str));
          const auto* name_val = obj.find("name");
          const auto* args_val = obj.find("args");
          if (name_val && name_val->is_string()) {
            const std::string name = name_val->get_str();
            const bool known =
                tools.empty() ||
                std::ranges::any_of(
                    tools, [&](const auto& tool) { return tool.name == name; });
            if (known) {
              ParsedToolCall call;
              call.id = RandomId("call_");
              call.name = name;
              if (args_val && args_val->is_object()) {
                for (const auto& [k, v] : args_val->members()) {
                  tokenization::ChatMessage::ToolArgument arg;
                  arg.name = k;
                  arg.is_string = v.is_string();
                  arg.value = v.is_string() ? v.get_str() : v.dump();
                  call.arguments.push_back(std::move(arg));
                }
              }
              parsed.tool_calls.push_back(std::move(call));
              parsed.hide_tool_markup = true;
            }
          }
        } catch (const std::exception&) {
          // Incomplete or malformed JSON during streaming; wait for
          // </end_message>. At segment end (msg_end set) a strict parse
          // failure is final: try the garbled-shape repair before
          // dropping the call. The msg_end gate is load-bearing: this
          // catch also runs for every partial parse while streaming,
          // where repairing a prefix like {"name":"shell","args"
          // assigns the "args" key literal as the first argument value
          // and emits a complete-but-wrong call, which then fails
          // StreamingToolCalls::Finish prefix validation.
          ParsedToolCall repaired;
          if (msg_end != std::string_view::npos &&
              TryRepairInklingInvoke(Trim(body.substr(0, json_tag)), json_str,
                                     tools, &repaired)) {
            parsed.tool_calls.push_back(std::move(repaired));
            parsed.hide_tool_markup = true;
          }
        }
      }
    } else if (body.starts_with(kEndSampling)) {
      break;
    } else if (!body.empty() &&
               body.find(kToolJsonOpen) == std::string_view::npos) {
      parsed.text += body;
    }
  }
  parsed.text = std::string(Trim(parsed.text));
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

ParsedGeneration ParseHarmonyGeneration(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required) {
  ParsedGeneration parsed;
  std::size_t cursor = 0;
  constexpr std::string_view kChan = "<|channel|>";
  constexpr std::string_view kMsg = "<|message|>";
  constexpr std::string_view kEnd = "<|end|>";
  constexpr std::string_view kCall = "<|call|>";
  constexpr std::string_view kRet = "<|return|>";
  constexpr std::string_view kStart = "<|start|>";

  while (cursor < raw.size()) {
    const std::size_t ch = raw.find(kChan, cursor);
    if (ch == std::string_view::npos)
      break;
    const std::size_t msg = raw.find(kMsg, ch + kChan.size());
    if (msg == std::string_view::npos) {
      // Unclosed channel header
      break;
    }
    const std::string_view header =
        raw.substr(ch + kChan.size(), msg - (ch + kChan.size()));
    const std::size_t body_start = msg + kMsg.size();
    std::size_t body_end = raw.size();
    for (std::string_view term : {kEnd, kCall, kRet, kStart, kChan}) {
      const std::size_t pos = raw.find(term, body_start);
      if (pos != std::string_view::npos && pos < body_end)
        body_end = pos;
    }
    const std::string_view body = raw.substr(body_start, body_end - body_start);
    if (header.starts_with("analysis")) {
      if (!parsed.reasoning_content.empty() && !body.empty())
        parsed.reasoning_content += "\n";
      parsed.reasoning_content += std::string(Trim(body));
    } else if (header.starts_with("commentary")) {
      // The recipient follows either the role or the channel name.
      const std::string_view route =
          header.find("to=functions.") != std::string_view::npos
              ? header
              : raw.substr(cursor, ch - cursor);
      const std::size_t fn_pos = route.find("to=functions.");
      if (fn_pos != std::string_view::npos &&
          (!tools.empty() && choice != ChatRequest::ToolChoice::kNone)) {
        std::string_view name_view = route.substr(fn_pos + 13);
        const std::size_t name_end = name_view.find_first_of(" <\t\r\n");
        if (name_end != std::string_view::npos)
          name_view = name_view.substr(0, name_end);
        const auto args_json = TryParseJson(Trim(body));
        const bool declared =
            std::ranges::any_of(tools, [&](const tokenization::ChatTool& tool) {
              return std::string_view(tool.name) == name_view;
            });
        if (declared && args_json && args_json->is_object()) {
          ParsedToolCall call;
          call.id = RandomId("call_");
          call.name = std::string(name_view);
          for (const auto& [k, v] : args_json->members()) {
            tokenization::ChatMessage::ToolArgument arg;
            arg.name = k;
            arg.is_string = v.is_string();
            arg.value = v.is_string() ? v.get_str() : v.dump();
            call.arguments.push_back(std::move(arg));
          }
          parsed.tool_calls.push_back(std::move(call));
        }
      }
    } else if (header.starts_with("final")) {
      // The model occasionally echoes the constrain token into final
      // text after tool-call history; it is framing, never content.
      std::string cleaned(body);
      for (std::string_view tok : {"<|constrain|>"}) {
        std::size_t at = 0;
        while ((at = cleaned.find(tok, at)) != std::string::npos)
          cleaned.erase(at, tok.size());
      }
      parsed.text += std::string(Trim(cleaned));
    }
    cursor = body_end;
    for (std::string_view term : {kEnd, kCall, kRet}) {
      if (raw.substr(cursor).starts_with(term)) {
        cursor += term.size();
        break;
      }
    }
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty()) {
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  }
  return parsed;
}

// Lenient salvage scans for dialects whose strict parsers reject
// malformed envelopes the model emits in practice (pythonic kwargs,
// missing tags, namespaced names). A salvage converts only when it
// names exactly one known tool, so prose stays prose.
bool SalvageNameInRegion(std::string_view region, std::string* name,
                         std::size_t* name_end) {
  const auto ident_at = [&](std::size_t from, std::string* out,
                            std::size_t* next) {
    std::size_t i = from;
    while (i < region.size() &&
           (std::isalnum(static_cast<unsigned char>(region[i])) ||
            region[i] == '_' || region[i] == '.' || region[i] == '-'))
      ++i;
    if (i == from) return false;
    *out = std::string(region.substr(from, i - from));
    *next = i;
    return true;
  };
  const auto quoted_at = [&](std::size_t from, std::string* out,
                             std::size_t* next) {
    if (from >= region.size() || region[from] != '"') return false;
    const std::size_t close = region.find('"', from + 1);
    if (close == std::string_view::npos || close == from + 1) return false;
    *out = std::string(region.substr(from + 1, close - from - 1));
    *next = close + 1;
    return true;
  };
  std::size_t at = 0;
  if (const std::size_t p = region.find("<function="); p != std::string_view::npos) {
    std::size_t i = p + 10;
    while (i < region.size() && std::isspace(static_cast<unsigned char>(region[i]))) ++i;
    if (ident_at(i, name, name_end)) return true;
  }
  if (const std::size_t p = region.find("\"name\""); p != std::string_view::npos) {
    std::size_t i = p + 6;
    while (i < region.size() && (region[i] == ' ' || region[i] == '\t' || region[i] == ':' || region[i] == '\r' || region[i] == '\n')) ++i;
    if (quoted_at(i, name, name_end)) return true;
  }
  if (const std::size_t p = region.find("name="); p != std::string_view::npos) {
    std::size_t i = p + 5;
    while (i < region.size() && std::isspace(static_cast<unsigned char>(region[i]))) ++i;
    if (quoted_at(i, name, name_end) || ident_at(i, name, name_end)) return true;
  }
  (void)at;
  return false;
}

void SalvageQwenCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  constexpr std::string_view kClose = "</tool_call>";
  std::size_t cursor = 0;
  while ((cursor = text.find(kQwenCallPrefix, cursor)) != std::string_view::npos) {
    const std::size_t marker_begin = cursor;
    // A native <function=...> envelope owns everything through its
    // </function> closer, including literal markers inside parameter
    // values. An unfinished native envelope occupies the rest of the
    // text: never recover a nested example from inside its values
    // (mirrors ScanQwenToolCall's framed-progress rule).
    bool native_outer = false;
    {
      std::size_t i = marker_begin + kQwenCallPrefix.size();
      while (i < text.size() &&
             std::isspace(static_cast<unsigned char>(text[i])))
        ++i;
      if (i < text.size() && text[i] == '>') ++i;
      while (i < text.size() &&
             std::isspace(static_cast<unsigned char>(text[i])))
        ++i;
      native_outer = text.substr(i).starts_with("<function=");
      if (native_outer) {
        const auto function_close = text.find("</function>", i);
        const auto native_close =
            function_close == std::string_view::npos
                ? std::string_view::npos
                : text.find(kClose, function_close);
        if (native_close == std::string_view::npos)
          return;
      }
    }
    const std::size_t close_at =
        native_outer ? text.find(kClose, text.find("</function>", marker_begin))
                     : text.find(kClose, cursor);
    const std::size_t region_end =
        close_at == std::string_view::npos ? text.size() : close_at;
    const std::string_view region =
        text.substr(marker_begin, region_end - marker_begin);
    const std::size_t consumed =
        close_at == std::string_view::npos ? region_end : close_at + kClose.size();
    std::string raw_name;
    std::size_t name_end = 0;
    bool have_name = SalvageNameInRegion(region, &raw_name, &name_end);
    if (!have_name) {
      std::size_t i = kQwenCallPrefix.size();
      while (i < region.size() && std::isspace(static_cast<unsigned char>(region[i]))) ++i;
      if (i < region.size() && region[i] != '<') {
        const std::size_t lt = region.find('<', i);
        if (lt != std::string_view::npos && lt - i <= 4) i = lt;
      }
      if (i < region.size() && region[i] == '>') ++i;
      while (i < region.size() && std::isspace(static_cast<unsigned char>(region[i]))) ++i;
      const std::size_t begin = i;
      while (i < region.size() &&
             (std::isalnum(static_cast<unsigned char>(region[i])) ||
              region[i] == '_' || region[i] == '.' || region[i] == '-'))
        ++i;
      if (i > begin) {
        raw_name = std::string(region.substr(begin, i - begin));
        name_end = i;
        have_name = true;
      }
    }
    bool pushed = false;
    if (have_name && !raw_name.empty()) {
      const std::string name = NormalizeAtemToolName(raw_name, tools);
      const bool known =
          tools.empty() ||
          std::ranges::any_of(tools, [&](const auto& tool) {
            return tool.name == name;
          });
      if (known) {
        std::vector<std::pair<std::string, std::string>> params;
        bool ok = false;
        std::size_t content_begin = kQwenCallPrefix.size();
        while (content_begin < region.size() &&
               std::isspace(static_cast<unsigned char>(region[content_begin])))
          ++content_begin;
        if (content_begin < region.size() && region[content_begin] == '>')
          ++content_begin;
        if (const std::size_t obj = region.find('{', name_end);
            obj != std::string_view::npos &&
            region.find('<', content_begin) >= obj) {
          // Genuine JSON/bare envelopes reach their object directly; a '<'
          // before it means the name/object came from nested markup inside
          // an argument (a literal example), not from this envelope.
          const std::size_t len = MistralObjectEnd(region.substr(obj));
          if (len != std::string_view::npos)
            ok = SplitMistralObject(region.substr(obj, len), &params);
        }
        if (!ok) {
          std::size_t i = name_end;
          while (i < region.size()) {
            while (i < region.size() &&
                   (std::isspace(static_cast<unsigned char>(region[i])) ||
                    region[i] == ','))
              ++i;
            const std::size_t nb = i;
            while (i < region.size() &&
                   (std::isalnum(static_cast<unsigned char>(region[i])) ||
                    region[i] == '_'))
              ++i;
            if (i == nb) break;
            std::string key(region.substr(nb, i - nb));
            while (i < region.size() && std::isspace(static_cast<unsigned char>(region[i]))) ++i;
            if (i >= region.size() || region[i] != '=') break;
            ++i;
            while (i < region.size() && std::isspace(static_cast<unsigned char>(region[i]))) ++i;
            const std::size_t vb = i;
            if (i < region.size() && region[i] == '"') {
              ++i;
              while (i < region.size() && region[i] != '"') {
                if (region[i] == '\\' && i + 1 < region.size()) ++i;
                ++i;
              }
              if (i < region.size()) ++i;
            } else {
              while (i < region.size() && region[i] != ',' && region[i] != '\n') ++i;
            }
            std::string_view val = region.substr(vb, i - vb);
            while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) val.remove_suffix(1);
            if (!val.empty()) params.emplace_back(std::move(key), std::string(val));
          }
          ok = !params.empty();
        }
        // An envelope interrupted before its closer (e.g. length stop
        // after a balanced JSON object) is not a complete call.
        if (ok && close_at != std::string_view::npos) {
          ParsedToolCall call;
          call.name = name;
          if (ParseAtemArgs(params, &call.arguments)) {
            call.id = RandomId("call_");
            calls->push_back(std::move(call));
            if (spans) spans->emplace_back(marker_begin, consumed);
            pushed = true;
          }
        }
      }
    }
    cursor = (pushed || native_outer) ? consumed
                                       : marker_begin + kQwenCallPrefix.size();
  }
}

void SalvageMistralCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  std::size_t cursor = 0;
  while ((cursor = text.find(kMistralCallPrefix, cursor)) != std::string_view::npos) {
    const std::size_t marker_begin = cursor;
    std::size_t i = cursor + kMistralCallPrefix.size();
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    if (i < text.size() && (text[i] == ']' || text[i] == '>')) ++i;
    while (i < text.size() && std::isspace(static_cast<unsigned char>(text[i]))) ++i;
    const std::size_t nb = i;
    while (i < text.size() &&
           (std::isalnum(static_cast<unsigned char>(text[i])) ||
            text[i] == '_' || text[i] == '.' || text[i] == '-'))
      ++i;
    bool pushed = false;
    if (i > nb) {
      const std::string raw_name(text.substr(nb, i - nb));
      const std::string name = NormalizeAtemToolName(raw_name, tools);
      const bool known =
          tools.empty() ||
          std::ranges::any_of(tools, [&](const auto& tool) {
            return tool.name == name;
          });
      const std::size_t obj = text.find('{', i);
      if (known && obj != std::string_view::npos) {
        const std::size_t len = MistralObjectEnd(text.substr(obj));
        if (len != std::string_view::npos) {
          std::vector<std::pair<std::string, std::string>> params;
          if (SplitMistralObject(text.substr(obj, len), &params)) {
            ParsedToolCall call;
            call.name = name;
            if (ParseAtemArgs(params, &call.arguments)) {
              call.id = RandomId("call_");
              calls->push_back(std::move(call));
              if (spans) spans->emplace_back(marker_begin, obj + len);
              pushed = true;
              cursor = obj + len;
            }
          }
        }
      }
    }
    if (!pushed) cursor = marker_begin + kMistralCallPrefix.size();
  }
}

void SalvageLlamaCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans = nullptr) {
  std::size_t cursor = 0;
  while ((cursor = text.find(kLlamaCallPrefix, cursor)) !=
         std::string_view::npos) {
    const std::size_t marker_begin = cursor;
    std::size_t obj_end = 0;
    bool pushed = false;
    if (LlamaJsonEnd(text.substr(marker_begin), &obj_end)) {
      const std::string_view obj = text.substr(marker_begin, obj_end);
      std::string raw_name;
      std::size_t name_end = 0;
      if (SalvageNameInRegion(obj, &raw_name, &name_end)) {
        const std::string name = NormalizeAtemToolName(raw_name, tools);
        const bool known =
            tools.empty() ||
            std::ranges::any_of(tools, [&](const auto& tool) {
              return tool.name == name;
            });
        std::vector<std::pair<std::string, std::string>> outer;
        if (known && SplitMistralObject(obj, &outer)) {
          std::vector<std::pair<std::string, std::string>> params;
          for (const auto& [key, value] : outer) {
            if (key == "name") continue;
            if ((key == "parameters" || key == "arguments") &&
                !value.empty() && value.front() == '{') {
              SplitMistralObject(value, &params);
            } else {
              params.emplace_back(key, value);
            }
          }
          ParsedToolCall call;
          call.name = name;
          if (ParseAtemArgs(params, &call.arguments)) {
            call.id = RandomId("call_");
            calls->push_back(std::move(call));
            if (spans) spans->emplace_back(marker_begin, marker_begin + obj_end);
            pushed = true;
          }
        }
      }
    }
    cursor = pushed ? marker_begin + obj_end
                    : marker_begin + kLlamaCallPrefix.size();
  }
}

}  // namespace chat_internal

namespace mbufo::server {

// ---------------------------------------------------------------------------
// Dialect parser implementations. Each dialect declares only its native
// call form; ParseCalls is pure virtual in IChatDialect, so a new dialect
// cannot compile until its parser (+ salvage) exists here. Both
// ParseGeneration (unconstrained recovery) and ParseStructuredGeneration
// (grammar-constrained) dispatch through SelectToolDialect -> ParseCalls,
// so wiring a format into one path wires it into both.
// ---------------------------------------------------------------------------
void JsonDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) const {
  // JSON fallback: no native counterpart; models write native syntax
  // under the unconstrained prose grammar. The Qwen-envelope parser
  // (JSON and XML function forms) is the shared recovery reader.
  chat_internal::ParseQwenCalls(text, ctx.tools, out, spans, ctx.unfinished_reasoning_quote,
                 ctx.partial);
  if (out->empty() && !ctx.partial)
    chat_internal::SalvageQwenCalls(text, ctx.tools, out, spans);
}

void QwenDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) const {
  chat_internal::ParseQwenCalls(text, ctx.tools, out, spans, ctx.unfinished_reasoning_quote,
                 ctx.partial);
  if (out->empty() && !ctx.partial)
    chat_internal::SalvageQwenCalls(text, ctx.tools, out, spans);
}

// Tolerant DSML recovery: heavily quantized checkpoints emit spaced
// variants (`<｜DSML｜ calls>`, `<｜DSML｜ invoke ...>`) that the strict
// parser rejects and that otherwise leak into content as prose. Only
// declared tool names convert, mirroring the other dialects' salvage.
void SalvageDsmlCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<chat_internal::ParsedToolCall>* calls,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) {
  std::size_t cursor = 0;
  while (true) {
    const std::size_t inv = text.find("invoke", cursor);
    if (inv == std::string_view::npos)
      break;
    const std::size_t name_key = text.find("name=\"", inv);
    if (name_key == std::string_view::npos)
      break;
    const std::size_t name_begin = name_key + 6;
    const std::size_t name_end = text.find('"', name_begin);
    if (name_end == std::string_view::npos)
      break;
    const std::string_view name = text.substr(name_begin, name_end - name_begin);
    const tokenization::ChatTool* tool_def = nullptr;
    for (const auto& tool : tools) {
      if (std::string_view(tool.name) == name) {
        tool_def = &tool;
        break;
      }
    }
    const bool declared = tool_def != nullptr;
    const std::size_t region_begin = text.find('>', name_end);
    if (region_begin == std::string_view::npos)
      break;
    std::size_t region_end = text.find("invoke", region_begin + 1);
    if (region_end == std::string_view::npos)
      region_end = text.size();
    if (declared) {
      chat_internal::ParsedToolCall call;
      bool complete = true;
      std::size_t parsed_params = 0;
      std::vector<std::pair<std::string, std::string>> seen_params;
      json::Value schema_root;
      bool have_schema = false;
      if (!tool_def->parameters_json.empty()) {
        try {
          schema_root = json::parse(tool_def->parameters_json);
          have_schema = schema_root.is_object();
        } catch (...) {
        }
      }
      call.id = chat_internal::RandomId("call_");
      call.name = std::string(name);
      std::size_t pcursor = region_begin + 1;
      while (true) {
        const std::size_t param = text.find("parameter", pcursor);
        if (param == std::string_view::npos || param >= region_end)
          break;
        const std::size_t pkey = text.find("name=\"", param);
        if (pkey == std::string_view::npos || pkey >= region_end)
          break;
        const std::size_t pbegin = pkey + 6;
        const std::size_t pend = text.find('"', pbegin);
        if (pend == std::string_view::npos || pend >= region_end)
          break;
        const std::string_view pname =
            text.substr(pbegin, pend - pbegin);
        const std::size_t ptag_end = text.find('>', pend);
        if (ptag_end == std::string_view::npos || ptag_end >= region_end)
          break;
        const bool as_string =
            text.substr(pend, ptag_end - pend).find("string=\"true\"") !=
            std::string_view::npos;
        // The value ends only at its parameter close tag; nested markup
        // or a truncated prefix must not terminate it early.
        std::size_t value_end = std::string_view::npos;
        for (std::size_t probe = text.find('<', ptag_end + 1);
             probe != std::string_view::npos && probe < region_end;
             probe = text.find('<', probe + 1)) {
          if (!text.substr(probe).starts_with("</"))
            continue;
          const std::size_t close_end = text.find('>', probe);
          if (close_end == std::string_view::npos || close_end >= region_end)
            break;
          if (text.substr(probe, close_end - probe).find("parameter") !=
              std::string_view::npos) {
            value_end = probe;
            break;
          }
        }
        if (value_end == std::string_view::npos) {
          complete = false;
          break;
        }
        const std::string_view raw_value =
            chat_internal::Trim(text.substr(ptag_end + 1, value_end - ptag_end - 1));
        // Repeated parameters follow the strict parser's policy:
        // identical raw values are dropped, any difference (including
        // surrounding whitespace) rejects the whole call.
        const std::string_view raw_untrimmed =
            text.substr(ptag_end + 1, value_end - ptag_end - 1);
        bool duplicate = false;
        for (const auto& seen : seen_params) {
          if (seen.first == pname) {
            if (seen.second != raw_untrimmed)
              complete = false;
            duplicate = true;
            break;
          }
        }
        if (!complete)
          break;
        if (duplicate) {
          pcursor = value_end;
          continue;
        }
        seen_params.emplace_back(std::string(pname),
                                 std::string(raw_untrimmed));
        tokenization::ChatMessage::ToolArgument arg;
        arg.name = std::string(pname);
        const auto parsed_value =
            as_string ? std::nullopt : chat_internal::TryParseJson(raw_value);
        // The dialect's JSON claim is authoritative: a typed parameter
        // that does not parse (or fails its declared schema) rejects
        // the call, exactly as the strict parser decides.
        if (!as_string) {
          if (!parsed_value)
            complete = false;
          else if (have_schema) {
            const auto* props = schema_root.find("properties");
            const auto* prop = props ? props->find(std::string(pname)) : nullptr;
            if (prop &&
                !chat_internal::SchemaAccepts(schema_root, *prop,
                                              *parsed_value))
              complete = false;
          }
          if (!complete)
            break;
        }
        arg.is_string = as_string || !parsed_value;
        arg.value = arg.is_string ? std::string(raw_value)
                                  : parsed_value->dump();
        call.arguments.push_back(std::move(arg));
        ++parsed_params;
        pcursor = value_end;
      }
      if (complete && parsed_params > 0) {
        if (spans)
          spans->emplace_back(inv, region_end);
        calls->push_back(std::move(call));
      }
    }
    cursor = region_end;
  }
}

void DeepSeekDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) const {
  chat_internal::ParseDsmlCalls(ctx.text_from_marker.empty() ? text : ctx.text_from_marker,
                 ctx.markers, ctx.tools, out, spans,
                 ctx.partial && !ctx.unfinished_reasoning_quote &&
                     !ctx.marker_in_quote);
  if (out->empty() && !ctx.partial)
    SalvageDsmlCalls(text, ctx.tools, out, spans);
}

// Bare `call:name{...}<tool_call|>` recovery: the E4B q4_0 checkpoint
// omits the `<|tool_call>` opener. Re-wrap the span and reuse the strict
// parser; only declared names convert.
void SalvageGemmaCalls(
    std::string_view text, std::span<const tokenization::ChatTool> tools,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) {
  constexpr std::string_view kOpen = "<|tool_call>";
  constexpr std::string_view kClose = "<tool_call|>";
  std::size_t cursor = 0;
  while (true) {
    const std::size_t call_pos = text.find("call:", cursor);
    if (call_pos == std::string_view::npos)
      break;
    const std::size_t name_begin = call_pos + 5;
    const std::size_t brace = text.find('{', name_begin);
    if (brace == std::string_view::npos)
      break;
    const std::string_view name = text.substr(name_begin, brace - name_begin);
    const bool declared =
        std::ranges::any_of(tools, [&](const tokenization::ChatTool& tool) {
          return std::string_view(tool.name) == name;
        });
    const std::size_t close_pos = text.find(kClose, brace);
    if (close_pos == std::string_view::npos)
      break;
    const std::size_t end = close_pos + kClose.size();
    if (declared) {
      const std::string synthetic =
          std::string(kOpen) +
          std::string(text.substr(call_pos, end - call_pos));
      std::vector<std::pair<std::size_t, std::size_t>> tmp_spans;
      const std::size_t before = out->size();
      chat_internal::ParseGemmaCalls(synthetic, tools, out,
                                     spans ? &tmp_spans : nullptr);
      if (out->size() > before && spans) {
        for (const auto& [begin, finish] : tmp_spans)
          spans->emplace_back(begin - kOpen.size() + call_pos,
                              finish - kOpen.size() + call_pos);
      }
    }
    cursor = end;
  }
}

void GemmaDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) const {
  chat_internal::ParseGemmaCalls(text, ctx.tools, out, spans);
  if (out->empty() && !ctx.partial)
    SalvageGemmaCalls(text, ctx.tools, out, spans);
}

void AtemDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) const {
  chat_internal::ParseAtemCalls(text, ctx.tools, out, spans);
}

void MistralDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) const {
  chat_internal::ParseMistralCalls(text, ctx.tools, out, spans);
  if (out->empty() && !ctx.partial)
    chat_internal::SalvageMistralCalls(text, ctx.tools, out, spans);
}

void LlamaDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans) const {
  chat_internal::ParseLlamaCalls(text, ctx.tools, out, spans);
  if (out->empty() && !ctx.partial)
    chat_internal::SalvageLlamaCalls(text, ctx.tools, out, spans);
}

// Harmony/Inkling are whole-generation envelopes: ParseCalls exists to
// satisfy the interface (and as a fallback if ever reached outside the
// special path); the special hook below is the real entry point.
void HarmonyDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* /*spans*/) const {
  auto parsed = chat_internal::ParseHarmonyGeneration(
      text, ctx.tools,
      ctx.tools.empty() ? ChatRequest::ToolChoice::kNone
                        : ChatRequest::ToolChoice::kAuto,
      false);
  out->insert(out->end(), std::make_move_iterator(parsed.tool_calls.begin()),
              std::make_move_iterator(parsed.tool_calls.end()));
}

bool HarmonyDialect::ParseSpecialGeneration(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    bool recognize_tools, bool required, bool enforce_required,
    chat_internal::ParsedGeneration* out) const {
  *out = chat_internal::ParseHarmonyGeneration(
      raw, tools,
      recognize_tools
          ? (required ? ChatRequest::ToolChoice::kRequired
                      : ChatRequest::ToolChoice::kAuto)
          : ChatRequest::ToolChoice::kNone,
      enforce_required);
  return true;
}

void InklingDialect::ParseCalls(
    std::string_view text, const ToolCallParseContext& ctx,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* /*spans*/) const {
  auto parsed = chat_internal::ParseInklingGeneration(
      text, ctx.tools,
      ctx.tools.empty() ? ChatRequest::ToolChoice::kNone
                        : ChatRequest::ToolChoice::kAuto,
      false);
  const std::size_t before = out->size();
  out->insert(out->end(), std::make_move_iterator(parsed.tool_calls.begin()),
              std::make_move_iterator(parsed.tool_calls.end()));
  // The model also emits Qwen-style <tool_call> XML when the prompt
  // presents tools that way (and at effort 0 under the native
  // rendering it may emit nothing parseable). Accept the XML form as
  // a fallback so a produced call is never dropped.
  if (out->size() == before &&
      text.find("<tool_call>") != std::string_view::npos) {
    QwenDialectInstance().ParseCalls(text, ctx, out, nullptr);
  }
}

bool InklingDialect::ParseSpecialGeneration(
    std::string_view raw, std::span<const tokenization::ChatTool> tools,
    bool recognize_tools, bool required, bool enforce_required,
    chat_internal::ParsedGeneration* out) const {
  *out = chat_internal::ParseInklingGeneration(
      raw, tools,
      recognize_tools
          ? (required ? ChatRequest::ToolChoice::kRequired
                      : ChatRequest::ToolChoice::kAuto)
          : ChatRequest::ToolChoice::kNone,
      enforce_required);
  if (out->tool_calls.empty() &&
      raw.find("<tool_call>") != std::string_view::npos) {
    chat_internal::ParsedGeneration qwen;
    if (QwenDialectInstance().ParseSpecialGeneration(
            raw, tools, recognize_tools, required, enforce_required, &qwen) &&
        !qwen.tool_calls.empty()) {
      *out = std::move(qwen);
    }
  }
  return true;
}

}  // namespace mbufo::server

namespace mbufo::server::chat_internal {

// Marker-selected dialect for one call region. The DSML fallback differs
// by path: unconstrained recovery parses the DSML envelope, while the
// structured path already delegated non-Qwen envelopes to ParseGeneration
// and reaches here only for the Qwen-envelope form.

// Hy4-Flash / Hy4.1-Flash native `:opensource` XML tool-call parser:
// <tool_calls:opensource>
//   <tool_call:opensource>NAME
//     <arg_key:opensource>KEY</arg_key:opensource>
//     <arg_value:opensource>VAL</arg_value:opensource>
//   </tool_call:opensource>
// </tool_calls:opensource>
// Also tolerates missing `</arg_key:opensource>` before `<arg_value:opensource>`
// and (when !partial) missing trailing closing tags.
struct XmlArgCallTags {
  std::string_view calls_open;
  std::string_view calls_close;
  std::string_view call_open;
  std::string_view call_close;
  std::string_view key_open;
  std::string_view key_close;
  std::string_view val_open;
  std::string_view val_close;
};

void ParseXmlArgCalls(
    std::string_view text_from_marker,
    std::span<const tokenization::ChatTool> tools,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans,
    bool partial, const XmlArgCallTags& tags) {
  const auto kCallsOpen = tags.calls_open;
  const auto kCallsClose = tags.calls_close;
  const auto kCallOpen = tags.call_open;
  const auto kCallClose = tags.call_close;
  const auto kKeyOpen = tags.key_open;
  const auto kKeyClose = tags.key_close;
  const auto kValOpen = tags.val_open;
  const auto kValClose = tags.val_close;

  auto trim = [](std::string_view v) -> std::string_view {
    while (!v.empty() && (v.front() == ' ' || v.front() == '\t' ||
                          v.front() == '\r' || v.front() == '\n'))
      v.remove_prefix(1);
    while (!v.empty() && (v.back() == ' ' || v.back() == '\t' ||
                          v.back() == '\r' || v.back() == '\n'))
      v.remove_suffix(1);
    return v;
  };

  std::size_t pos = 0;
  while (pos < text_from_marker.size()) {
    const std::size_t next_call = text_from_marker.find(kCallOpen, pos);
    const std::size_t next_calls =
        kCallsOpen.empty() ? std::string_view::npos
                           : text_from_marker.find(kCallsOpen, pos);
    if (next_call == std::string_view::npos) break;

    const std::size_t span_begin =
        (next_calls != std::string_view::npos && next_calls < next_call)
            ? next_calls
            : next_call;
    std::size_t body_pos = next_call + kCallOpen.size();
    std::size_t call_end = text_from_marker.find(kCallClose, body_pos);
    const bool closed = call_end != std::string_view::npos;
    if (!closed && partial) break;
    const std::size_t body_end =
        closed ? call_end : text_from_marker.size();
    const std::string_view body =
        text_from_marker.substr(body_pos, body_end - body_pos);

    const std::size_t first_key = body.find(kKeyOpen);
    const std::string_view name =
        trim(first_key == std::string_view::npos ? body
                                                 : body.substr(0, first_key));
    if (!name.empty()) {
      chat_internal::ParsedToolCall call;
      call.id = chat_internal::RandomId("call_");
      call.name = std::string(name);
      std::size_t kp = first_key;
      while (kp != std::string_view::npos) {
        const std::size_t kstart = kp + kKeyOpen.size();
        const std::size_t vopen = body.find(kValOpen, kstart);
        if (vopen == std::string_view::npos) break;
        const std::size_t kclose = body.find(kKeyClose, kstart);
        const std::size_t kend =
            (kclose != std::string_view::npos && kclose < vopen) ? kclose
                                                                 : vopen;
        const std::string_view key = trim(body.substr(kstart, kend - kstart));
        const std::size_t vstart = vopen + kValOpen.size();
        const std::size_t vclose = body.find(kValClose, vstart);
        const std::size_t next_k = body.find(kKeyOpen, vstart);
        std::size_t vend = body.size();
        if (vclose != std::string_view::npos) {
          vend = vclose;
        } else if (next_k != std::string_view::npos) {
          vend = next_k;
        }
        const std::string_view val_raw = body.substr(vstart, vend - vstart);
        if (!key.empty()) {
          bool as_string = true;
          for (const auto& tool : tools) {
            if (tool.name == name) {
              if (const auto schema = chat_internal::TryParseJson(tool.parameters_json);
                  schema && schema->is_object()) {
                if (const auto* props = schema->find("properties");
                    props && props->is_object()) {
                  if (const auto* ps = props->find(std::string(key));
                      ps && ps->is_object()) {
                    if (const auto* ty = ps->find("type");
                        ty && ty->is_string() && ty->str() != "string") {
                      as_string = false;
                    }
                  }
                }
              }
              break;
            }
          }
          if (!as_string) {
            if (const auto parsed = chat_internal::TryParseJson(trim(val_raw))) {
              call.arguments.push_back({std::string(key), parsed->dump()});
            } else {
              call.arguments.push_back({std::string(key), std::string(val_raw)});
            }
          } else {
            call.arguments.push_back({std::string(key), std::string(val_raw)});
          }
        }
        kp = body.find(kKeyOpen,
                       vclose != std::string_view::npos ? vclose + kValClose.size()
                                                        : vend);
      }
      out->push_back(std::move(call));
    }

    std::size_t span_end = closed ? (call_end + kCallClose.size()) : body_end;
    if (!kCallsClose.empty()) {
      const std::size_t calls_close = text_from_marker.find(kCallsClose, span_end);
      if (calls_close != std::string_view::npos &&
          trim(text_from_marker.substr(span_end, calls_close - span_end)).empty()) {
        span_end = calls_close + kCallsClose.size();
      }
    }
    if (spans != nullptr) {
      spans->emplace_back(span_begin, span_end);
    }
    pos = span_end;
  }
}

void ParseHy4Calls(
    std::string_view text_from_marker,
    std::span<const tokenization::ChatTool> tools,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans,
    bool partial) {
  ParseXmlArgCalls(text_from_marker, tools, out, spans, partial,
                   {"<tool_calls:opensource>", "</tool_calls:opensource>",
                    "<tool_call:opensource>", "</tool_call:opensource>",
                    "<arg_key:opensource>", "</arg_key:opensource>",
                    "<arg_value:opensource>", "</arg_value:opensource>"});
}

void ParseFlintCalls(
    std::string_view text_from_marker,
    std::span<const tokenization::ChatTool> tools,
    std::vector<chat_internal::ParsedToolCall>* out,
    std::vector<std::pair<std::size_t, std::size_t>>* spans,
    bool partial) {
  ParseXmlArgCalls(text_from_marker, tools, out, spans, partial,
                   {"", "",
                    "<tool_call>", "</tool_call>",
                    "<arg_key>", "</arg_key>",
                    "<arg_value>", "</arg_value>"});
}

const IChatDialect& SelectToolDialect(ToolMarkerSet markers,
                                      std::string_view text_from_tools,
                                      bool structured) {
  const auto single = markers.size() == 1 ? markers.front() : std::string_view{};
  if (text_from_tools.starts_with(kQwenCallPrefix))
    return QwenDialectInstance();
  if (single == kGemmaCallPrefix &&
      text_from_tools.starts_with(kGemmaCallPrefix))
    return GemmaDialectInstance();
  if (single == AtemToolSyntax::kCallsPrefix &&
      text_from_tools.starts_with(AtemToolSyntax::kCallsPrefix))
    return AtemDialectInstance();
  if (single == kMistralCallPrefix &&
      text_from_tools.starts_with(kMistralCallPrefix))
    return MistralDialectInstance();
  if (single == kLlamaCallPrefix &&
      text_from_tools.starts_with(kLlamaCallPrefix))
    return LlamaDialectInstance();
  if (text_from_tools.find("<｜DSML｜") != std::string_view::npos)
    return DeepSeekDialectInstance();
  if (single == kGemmaCallPrefix &&
      text_from_tools.find("call:") != std::string_view::npos)
    return GemmaDialectInstance();
  return structured ? QwenDialectInstance() : DeepSeekDialectInstance();
}

GemmaChannelNormalizer::Start GemmaStart(
    TextGenerationBackend::InitialOutputState initial) {
  using Initial = TextGenerationBackend::InitialOutputState;
  using Start = GemmaChannelNormalizer::Start;
  return initial == Initial::kReasoning ? Start::kThought
         : initial == Initial::kContent ? Start::kContent
                                        : Start::kAuto;
}

namespace {

bool IsGemma(ToolMarkerSet markers) {
  return markers.size() == 1 && markers.front() == kGemmaCallPrefix;
}

// Empty when the text carries no re-opened Gemma channel. Streams arrive here
// already normalized by StreamingTextFilter.
std::optional<GemmaChannelNormalizer::Output> NormalizeGemma(
    std::string_view raw, TextGenerationBackend::InitialOutputState initial,
    ToolMarkerSet markers) {
  if (!IsGemma(markers))
    return std::nullopt;
  GemmaChannelNormalizer normalizer(GemmaStart(initial));
  auto output = normalizer.Push(raw, true);
  if (output.text == raw)
    return std::nullopt;
  return output;
}

void AppendReasoning(std::string_view thought, ParsedGeneration* parsed) {
  thought = Trim(thought);
  if (thought.empty())
    return;
  if (!parsed->reasoning_content.empty())
    parsed->reasoning_content += "\n";
  parsed->reasoning_content += thought;
}

}  // namespace

bool TryParseSpecialGeneration(std::string_view raw,
                               std::span<const tokenization::ChatTool> tools,
                               ChatRequest::ToolChoice choice,
                               bool enforce_required, ToolMarkerSet markers,
                               ParsedGeneration* out) {
  const IChatDialect* dialect = nullptr;
  if (markers.size() == 1 && markers.front() == "<|message_model|>")
    dialect = &InklingDialectInstance();
  else if (!IsGemma(markers) &&
           raw.find("<|channel|>") != std::string_view::npos)
    dialect = &HarmonyDialectInstance();
  if (dialect == nullptr)
    return false;
  const bool recognize_tools =
      !tools.empty() && choice != ChatRequest::ToolChoice::kNone;
  return dialect->ParseSpecialGeneration(
      raw, tools, recognize_tools,
      choice == ChatRequest::ToolChoice::kRequired, enforce_required, out);
}

ParsedGeneration ParseGeneration(
    std::string_view raw,
    TextGenerationBackend::InitialOutputState initial_output_state,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial) {
  if (auto normalized = NormalizeGemma(raw, initial_output_state, markers)) {
    auto parsed = ParseGeneration(normalized->text, initial_output_state, tools,
                                  choice, enforce_required, markers, closers,
                                  quotes, partial);
    AppendReasoning(normalized->thought, &parsed);
    return parsed;
  }
  {
    ParsedGeneration special;
    if (TryParseSpecialGeneration(raw, tools, choice, enforce_required, markers,
                                  &special))
      return special;
  }
  quotes.Reset(raw);
  ParsedGeneration parsed;
  std::string_view content = raw;
  std::string reasoning_call_context;  // owning: may reference a temporary ReasoningParts
  bool unfinished_reasoning_quote = false;
  const bool recognize_tools =
      !tools.empty() && choice != ChatRequest::ToolChoice::kNone;
  const auto tool_marker = [recognize_tools, markers,
                            &quotes](std::string_view text) {
    quotes.Reset(text);
    return recognize_tools ? EarliestMarker(text, markers, quotes)
                           : std::string_view::npos;
  };

  const IChatDialect& dialect = DialectForMarkers(markers);
  if (initial_output_state ==
      TextGenerationBackend::InitialOutputState::kReasoning) {
    auto parts = dialect.SplitReasoning(
        content, true, recognize_tools ? markers : ToolMarkerSet{});
    if (parts.found) {
      parsed.reasoning_content = std::move(parts.reasoning);
      if (parts.tool_inside) {
        reasoning_call_context = parts.tool_context;
        quotes.Reset(content);
        unfinished_reasoning_quote = quotes.UnclosedAt(parts.marker_offset);
        parsed.text = std::move(parts.content);
      } else if (parts.unterminated) {
        if (enforce_required && choice == ChatRequest::ToolChoice::kRequired)
          throw TextGenerationError(
              TextGenerationErrorCode::kToolChoiceUnsatisfied,
              "model did not produce a declared tool call");
        return parsed;
      } else {
        parsed.text = std::move(parts.content);
      }
    } else {
      parsed.text = std::string(content);
    }
  } else if (initial_output_state ==
             TextGenerationBackend::InitialOutputState::kAuto) {
    auto parts = dialect.SplitReasoning(
        content, false, recognize_tools ? markers : ToolMarkerSet{});
    if (parts.found) {
      parsed.reasoning_content = std::move(parts.reasoning);
      parsed.text = std::move(parts.content);
      if (parts.tool_inside) {
        reasoning_call_context = parts.tool_context;
        quotes.Reset(content);
        unfinished_reasoning_quote = quotes.UnclosedAt(parts.marker_offset);
      }
    } else {
      parsed.text = std::string(content);
    }
  } else {
    parsed.text = std::string(content);
  }

  quotes.Reset(parsed.text);
  std::size_t marker = EarliestMarker(parsed.text, markers, quotes);
  if (marker == std::string_view::npos && markers.size() == 1 &&
      markers.front() == kGemmaCallPrefix) {
    const std::size_t bare = parsed.text.find("call:");
    if (bare != std::string_view::npos &&
        parsed.text.find("<tool_call|>", bare) != std::string_view::npos)
      marker = bare;
  }
  if (marker == std::string_view::npos && markers.size() == 2 &&
      markers.front() ==
          models::deepseek_v4_flash::DeepSeekToolSyntax::
              kCallsOpenWithSeparator) {
    // Spaced DSML variants from heavily quantized checkpoints carry no
    // canonical opener; locate the block so DeepSeekDialect salvage can
    // recover the declared call instead of leaking markup as prose.
    const std::size_t dsml = parsed.text.find("<｜DSML｜");
    if (dsml != std::string_view::npos &&
        parsed.text.find("invoke", dsml) != std::string_view::npos)
      marker = dsml;
  }
  if (choice != ChatRequest::ToolChoice::kNone && !tools.empty() &&
      marker != std::string_view::npos) {
    if (partial && (unfinished_reasoning_quote || quotes.UnclosedAt(marker)))
      return parsed;
    const auto text_from_tools = std::string_view(parsed.text).substr(marker);
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    // The outer envelope selects the format, as in llama.cpp's model parsers.
    // Scanning both dialects would turn a literal call inside an argument into
    // an additional API invocation.
    {
      ToolCallParseContext ctx;
      ctx.tools = tools;
      ctx.partial = partial;
      ctx.unfinished_reasoning_quote = unfinished_reasoning_quote;
      ctx.marker_in_quote = quotes.UnclosedAt(marker);
      ctx.markers = markers;
      ctx.text_from_marker = text_from_tools;
      if (text_from_tools.find("<tool_call:opensource>") !=
              std::string_view::npos ||
          text_from_tools.find("<tool_calls:opensource>") !=
              std::string_view::npos) {
        ctx.record_spans = true;
        ParseHy4Calls(text_from_tools, tools, &parsed.tool_calls, &spans,
                      partial);
      } else if (text_from_tools.find("<tool_call>") !=
                     std::string_view::npos &&
                 text_from_tools.find("<arg_key>") !=
                     std::string_view::npos) {
        ctx.record_spans = true;
        ParseFlintCalls(text_from_tools, tools, &parsed.tool_calls, &spans,
                        partial);
      } else {
        const IChatDialect& dialect =
            SelectToolDialect(markers, text_from_tools, false);
        ctx.record_spans = &dialect == &DeepSeekDialectInstance();
        dialect.ParseCalls(parsed.text, ctx, &parsed.tool_calls,
                           ctx.record_spans ? &spans : nullptr);
      }
    }
    std::erase_if(parsed.tool_calls, [&](const auto& call) {
      return std::ranges::none_of(
          tools, [&](const auto& tool) { return tool.name == call.name; });
    });
    if (parsed.tool_calls.empty() && unfinished_reasoning_quote &&
        choice != ChatRequest::ToolChoice::kRequired) {
      // The tentative implicit end of reasoning was an invalid quoted example.
      // Preserve it in its original phase, including a later explicit boundary.
      const auto end = reasoning_call_context.find(kThinkEnd);
      if (end != std::string_view::npos) {
        parsed = ParseGeneration(
            reasoning_call_context.substr(end + kThinkEnd.size()),
            TextGenerationBackend::InitialOutputState::kContent, tools, choice,
            enforce_required, markers, closers, quotes, partial);
      } else {
        parsed.text.clear();
      }
      parsed.reasoning_content =
          std::string(reasoning_call_context.substr(0, end));
      return parsed;
    }
    if (parsed.tool_calls.empty() && quotes.UnclosedAt(marker) &&
        choice != ChatRequest::ToolChoice::kRequired) {
      return parsed;
    }
    // An explicit stop can interrupt a call before its closing tags. Keep
    // complete calls, but do not expose an unfinished call as ordinary text.
    if (!parsed.tool_calls.empty() || !enforce_required) {
      // Text outside complete envelopes is content. Framing echoed directly
      // after a call is removed, as for Qwen calls (#383).
      const std::string full = std::move(parsed.text);
      std::string text(ContentBefore(full, 0, marker, closers, quotes, tools));
      std::size_t cursor = marker;
      for (const auto& [begin, end] : spans) {
        text += ContentBefore(full, cursor, marker + begin, closers, quotes,
                              tools, cursor > marker);
        cursor = marker + end;
      }
      if (!spans.empty()) {
        auto unfinished = EarliestMarker(full, markers, quotes, cursor);
        if (unfinished == std::string_view::npos && !enforce_required &&
            choice == ChatRequest::ToolChoice::kRequired)
          if (const auto held =
                  HeldMarkerPrefix(full, full.size(), markers, quotes))
            unfinished = full.size() - held;
        if (unfinished != std::string_view::npos &&
            choice != ChatRequest::ToolChoice::kRequired &&
            !MarkerCompleteAt(full, unfinished, markers))
          unfinished = std::string_view::npos;
        text += ContentBefore(full, cursor, unfinished, closers, quotes, tools,
                              true);
      }
      parsed.text = std::move(text);
      parsed.hide_tool_markup = true;
    }
  } else if (recognize_tools) {
    // No marker: the text is content, but the framing it carries still goes.
    // The streamed response drops it as the turn ends, and both transports
    // must report the same content.
    parsed.text = std::string(ContentBefore(parsed.text, 0, parsed.text.size(),
                                            closers, quotes, tools));
  }
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired &&
      parsed.tool_calls.empty())
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not produce a declared tool call");
  return parsed;
}

ParsedGeneration ParseStructuredGeneration(
    std::string_view raw, TextGenerationBackend::InitialOutputState initial,
    std::span<const tokenization::ChatTool> tools,
    ChatRequest::ToolChoice choice, bool enforce_required, bool tool_only,
    ToolMarkerSet markers, ToolCloserSet closers, QuoteTracker& quotes,
    bool partial) {
  if (auto normalized = NormalizeGemma(raw, initial, markers)) {
    auto parsed = ParseStructuredGeneration(
        normalized->text, initial, tools, choice, enforce_required, tool_only,
        markers, closers, quotes, partial);
    AppendReasoning(normalized->thought, &parsed);
    return parsed;
  }
  {
    ParsedGeneration special;
    if (TryParseSpecialGeneration(raw, tools, choice, enforce_required, markers,
                                  &special))
      return special;
  }
  ParsedGeneration parsed;
  const auto env = DialectForMarkers(markers).GetReasoningEnvelope();
  if (initial == TextGenerationBackend::InitialOutputState::kAuto &&
      !env.opener.empty()) {
    const auto leading = raw.find_first_not_of(" \t\r\n");
    if (leading != std::string_view::npos &&
        raw.substr(leading).starts_with(env.opener)) {
      raw.remove_prefix(leading);
      initial = TextGenerationBackend::InitialOutputState::kReasoning;
    }
  }
  if (initial == TextGenerationBackend::InitialOutputState::kReasoning &&
      !env.opener.empty()) {
    if (raw.starts_with(env.opener)) raw.remove_prefix(env.opener.size());
    const auto end = raw.find(env.closer);
    quotes.Reset(raw);
    const auto call =
        !tools.empty() && choice != ChatRequest::ToolChoice::kNone
            ? ReasoningToolMarker(raw, ReasoningToolMarkers(markers), quotes)
            : std::string_view::npos;
    // A call written inside the envelope is a draft when the envelope still
    // closes and the model then issues a call after it.
    bool drafted = false;
    if (end != std::string_view::npos && call < end) {
      const auto after = raw.substr(end + env.closer.size());
      QuoteTracker after_quotes;
      after_quotes.Reset(after);
      drafted = EarliestMarker(after, markers, after_quotes) != std::string_view::npos;
    }
    if (call < end && !drafted) {
      if (partial && quotes.UnclosedAt(call))
        return parsed;
      parsed.reasoning_content = std::string(raw.substr(0, call));
      raw.remove_prefix(call);
      // The matched envelope may carry its reasoning separator (DeepSeek
      // TC_SEPARATOR); it belongs to the boundary, not to the content.
      raw = AfterReasoningSeparator(raw, markers);
    } else {
      // The draft's markup must not surface as reasoning text.
      parsed.reasoning_content = std::string(raw.substr(0, drafted ? call : end));
      if (end == std::string_view::npos)
        return parsed;
      raw.remove_prefix(end + env.closer.size());
      raw = AfterReasoningSeparator(raw, markers);
    }
  }
  const auto content = tool_only ? raw : Trim(raw);
  quotes.Reset(content);
  if (const auto marker = EarliestMarker(content, markers, quotes);
      !tools.empty() && choice != ChatRequest::ToolChoice::kNone &&
      (tool_only || marker == 0) && marker != std::string_view::npos &&
      !content.substr(marker).starts_with(
          tokenization::QwenToolSyntax::kCallOpen)) {
    auto native = ParseGeneration(
        content, TextGenerationBackend::InitialOutputState::kContent, tools,
        choice, enforce_required, markers, closers, quotes, partial);
    native.reasoning_content = std::move(parsed.reasoning_content);
    return native;
  }
  constexpr std::string_view tool_start =
      tokenization::QwenToolSyntax::kCallOpen;
  auto marker = tool_only ? EarliestMarker(content, markers, quotes) : 0;
  if (tool_only && marker == std::string_view::npos && markers.size() == 1 &&
      markers.front() == kGemmaCallPrefix) {
    const std::size_t bare = content.find("call:");
    if (bare != std::string_view::npos &&
        content.find("<tool_call|>", bare) != std::string_view::npos)
      marker = bare;
  }
  if (tool_only && marker == std::string_view::npos && markers.size() == 2 &&
      markers.front() ==
          models::deepseek_v4_flash::DeepSeekToolSyntax::
              kCallsOpenWithSeparator) {
    const std::size_t dsml = content.find("<｜DSML｜");
    if (dsml != std::string_view::npos &&
        content.find("invoke", dsml) != std::string_view::npos)
      marker = dsml;
  }
  if (tool_only && choice == ChatRequest::ToolChoice::kRequired &&
      marker == std::string_view::npos) {
    if (const auto held =
            HeldMarkerPrefix(content, content.size(), markers, quotes)) {
      marker = content.size() - held;
    }
  }
  if (!tools.empty() && choice != ChatRequest::ToolChoice::kNone &&
      !content.empty() && marker != std::string_view::npos &&
      (tool_only || content.starts_with(tool_start) ||
       ToolMarkerPrefix(content, markers))) {
    ParsedGeneration call;
    std::vector<std::pair<std::size_t, std::size_t>> spans;
    const std::string_view dialect_text =
        tool_only ? content.substr(marker) : content;
    {
      ToolCallParseContext ctx;
      ctx.tools = tools;
      ctx.partial = partial;
      ctx.markers = markers;
      ctx.text_from_marker = content;
      if (dialect_text.find("<tool_call>") != std::string_view::npos &&
          dialect_text.find("<arg_key>") != std::string_view::npos) {
        std::vector<std::pair<std::size_t, std::size_t>> rel_spans;
        ParseFlintCalls(dialect_text, tools, &call.tool_calls,
                        tool_only ? &rel_spans : nullptr, partial);
        if (tool_only) {
          const std::size_t base_off =
              static_cast<std::size_t>(dialect_text.data() - content.data());
          for (const auto& [b, e] : rel_spans)
            spans.emplace_back(base_off + b, base_off + e);
        }
      } else {
        SelectToolDialect(markers, dialect_text, true)
            .ParseCalls(content, ctx, &call.tool_calls,
                        tool_only ? &spans : nullptr);
      }
    }
    if (tool_only) {
      std::size_t cursor = 0;
      for (const auto& [begin, end] : spans) {
        call.text += ContentBefore(content, cursor, begin, closers, quotes,
                                   tools, cursor > 0);
        cursor = end;
      }
      const auto tail = content.substr(cursor);
      auto unfinished = EarliestMarker(content, markers, quotes, cursor);
      if (unfinished != std::string_view::npos) {
        unfinished -= cursor;
      } else if (!enforce_required &&
                 choice == ChatRequest::ToolChoice::kRequired) {
        if (const auto held =
                HeldMarkerPrefix(content, content.size(), markers, quotes)) {
          unfinished = tail.size() - held;
        }
      }
      if (unfinished != std::string_view::npos &&
          choice != ChatRequest::ToolChoice::kRequired &&
          !MarkerCompleteAt(content, cursor + unfinished, markers))
        unfinished = std::string_view::npos;
      const std::size_t limit = spans.empty() ? marker : unfinished;
      const std::size_t stop = limit == std::string_view::npos
                                   ? content.size()
                                   : std::min(cursor + limit, content.size());
      // The model repeats the framing of the call it just made; that echo is
      // markup, not prose the client should replay on the next turn (#383).
      call.text += ContentBefore(content, cursor, stop, closers, quotes, tools,
                                 cursor > 0);
    }
    if (call.tool_calls.empty() && marker != std::string_view::npos &&
        quotes.UnclosedAt(marker) &&
        choice != ChatRequest::ToolChoice::kRequired) {
      parsed.text = std::string(raw);
      return parsed;
    }
    call.hide_tool_markup = true;
    if (call.tool_calls.empty() && enforce_required &&
        choice == ChatRequest::ToolChoice::kRequired)
      throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                                "model did not complete a declared tool call");
    call.reasoning_content = std::move(parsed.reasoning_content);
    return call;
  }
  // Markers in JSON strings are data. Only the initial reasoning phase has
  // markup semantics; ordinary tool/reasoning parsing must not run here.
  if (enforce_required && choice == ChatRequest::ToolChoice::kRequired)
    throw TextGenerationError(TextGenerationErrorCode::kToolChoiceUnsatisfied,
                              "model did not complete a declared tool call");
  // A constrained turn that produced no call is still reported without
  // framing: the streamed response drops it as the turn ends, and both
  // transports must report the same content.
  parsed.text = tool_only ? std::string(ContentBefore(raw, 0, raw.size(),
                                                      closers, quotes, tools))
                          : std::string(raw);
  return parsed;
}

const char* FinishReason(const TextGenerationBackend::Result& result,
                         bool has_tool_calls) {
  if (result.finish_reason ==
      TextGenerationBackend::FinishReason::kStopSequence)
    return "stop";
  if (result.finish_reason == TextGenerationBackend::FinishReason::kLength) {
    return "length";
  }
  if (has_tool_calls) {
    return "tool_calls";
  }
  return "stop";
}

}  // namespace mbufo::server::chat_internal
