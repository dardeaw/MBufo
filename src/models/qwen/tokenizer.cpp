#include "src/models/qwen/tokenizer.hpp"

#include <unicode/bytestream.h>
#include <unicode/normalizer2.h>
#include <unicode/uchar.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/control_tokens.hpp"

namespace mbufo::tokenization {

namespace {

std::string FormatHexByteToken(std::uint8_t byte_val) {
  char buf[8];
  static_cast<void>(std::snprintf(buf, sizeof(buf), "<0x%02X>", byte_val));
  return {buf};
}

constexpr int HexCharToInt(char c) noexcept {
  if (c >= '0' && c <= '9') {
    return c - '0';
  }
  if (c >= 'a' && c <= 'f') {
    return c - 'a' + 10;
  }
  if (c >= 'A' && c <= 'F') {
    return c - 'A' + 10;
  }
  return -1;
}

std::string ByteToGpt2Utf8(std::uint8_t b) {
  static const auto b2u_map = []() {
    std::array<std::string, 256> table;
    for (int i = '!'; i <= '~'; ++i) {
      table[i] = std::string(1, static_cast<char>(i));
    }
    for (int i = 161; i <= 172; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    for (int i = 174; i <= 255; ++i) {
      char buf[3] = {static_cast<char>(0xC0 | (i >> 6)),
                     static_cast<char>(0x80 | (i & 0x3F)), 0};
      table[i] = buf;
    }
    int n = 0;
    for (int i = 0; i < 256; ++i) {
      if ((i < '!' || i > '~') && (i < 161 || i > 172) &&
          (i < 174 || i > 255)) {
        const int cp = 256 + n;
        char buf[3] = {static_cast<char>(0xC0 | (cp >> 6)),
                       static_cast<char>(0x80 | (cp & 0x3F)), 0};
        table[i] = buf;
        ++n;
      }
    }
    return table;
  }();
  return b2u_map[b];
}

std::string UnescapeGpt2Bytes(std::string_view text) {
  static const auto u2b_map = []() {
    std::unordered_map<char32_t, std::uint8_t> m;
    for (int b = '!'; b <= '~'; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 161; b <= 172; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    for (int b = 174; b <= 255; ++b) {
      m[static_cast<char32_t>(b)] = static_cast<std::uint8_t>(b);
    }
    int n = 0;
    for (int b = 0; b < 256; ++b) {
      if ((b < '!' || b > '~') && (b < 161 || b > 172) &&
          (b < 174 || b > 255)) {
        m[static_cast<char32_t>(256 + n)] = static_cast<std::uint8_t>(b);
        ++n;
      }
    }
    return m;
  }();

  std::string result;
  result.reserve(text.size());

  std::size_t i = 0;
  while (i < text.size()) {
    const auto b0 = static_cast<unsigned char>(text[i]);
    char32_t cp = b0;
    std::size_t len = 1;

    if ((b0 & 0xE0) == 0xC0 && i + 1 < text.size()) {
      cp =
          ((b0 & 0x1F) << 6) | (static_cast<unsigned char>(text[i + 1]) & 0x3F);
      len = 2;
    } else if ((b0 & 0xF0) == 0xE0 && i + 2 < text.size()) {
      cp = ((b0 & 0x0F) << 12) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 2]) & 0x3F);
      len = 3;
    } else if ((b0 & 0xF8) == 0xF0 && i + 3 < text.size()) {
      cp = ((b0 & 0x07) << 18) |
           ((static_cast<unsigned char>(text[i + 1]) & 0x3F) << 12) |
           ((static_cast<unsigned char>(text[i + 2]) & 0x3F) << 6) |
           (static_cast<unsigned char>(text[i + 3]) & 0x3F);
      len = 4;
    }

    auto it = u2b_map.find(cp);
    if (it != u2b_map.end()) {
      result.push_back(static_cast<char>(it->second));
    } else {
      result.append(text.substr(i, len));
    }
    i += len;
  }

  return result;
}

struct Utf8CodePoint {
  UChar32 value{0};
  std::size_t length{1};
};

Utf8CodePoint DecodeUtf8(std::string_view text, std::size_t offset) noexcept {
  const auto first = static_cast<std::uint8_t>(text[offset]);
  if (first < 0x80U) {
    return {.value = first, .length = 1};
  }

  std::size_t length = 0;
  UChar32 value = 0;
  if ((first & 0xE0U) == 0xC0U) {
    length = 2;
    value = static_cast<UChar32>(first & 0x1FU);
  } else if ((first & 0xF0U) == 0xE0U) {
    length = 3;
    value = static_cast<UChar32>(first & 0x0FU);
  } else if ((first & 0xF8U) == 0xF0U) {
    length = 4;
    value = static_cast<UChar32>(first & 0x07U);
  } else {
    return {.value = first, .length = 1};
  }
  if (offset + length > text.size()) {
    return {.value = first, .length = 1};
  }
  for (std::size_t index = 1; index < length; ++index) {
    const auto byte = static_cast<std::uint8_t>(text[offset + index]);
    if ((byte & 0xC0U) != 0x80U) {
      return {.value = first, .length = 1};
    }
    value = static_cast<UChar32>((value << 6U) | (byte & 0x3FU));
  }
  return {.value = value, .length = length};
}

bool IsUnicodeLetter(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & U_GC_L_MASK) != 0;
}

bool IsUnicodeLetterOrMark(UChar32 value) noexcept {
  return (U_GET_GC_MASK(value) & (U_GC_L_MASK | U_GC_M_MASK)) != 0;
}

bool IsUnicodeNumber(UChar32 value) noexcept {
  const auto category = static_cast<UCharCategory>(u_charType(value));
  return category == U_DECIMAL_DIGIT_NUMBER || category == U_LETTER_NUMBER ||
         category == U_OTHER_NUMBER;
}

bool IsUnicodeWhitespace(UChar32 value) noexcept {
  return u_isUWhiteSpace(value) != 0;
}

bool IsNewline(UChar32 value) noexcept {
  return value == '\r' || value == '\n';
}

std::size_t Qwen35ContractionEnd(std::string_view text,
                                 std::size_t offset) noexcept {
  if (text[offset] != '\'') {
    return offset;
  }
  constexpr std::array<std::string_view, 7> kSuffixes = {
      "s", "t", "re", "ve", "m", "ll", "d",
  };
  for (const std::string_view suffix : kSuffixes) {
    std::size_t end = offset + 1;
    bool matches = true;
    for (const char letter : suffix) {
      if (end == text.size()) {
        matches = false;
        break;
      }
      const auto next = DecodeUtf8(text, end);
      if (u_foldCase(next.value, U_FOLD_CASE_DEFAULT) != letter) {
        matches = false;
        break;
      }
      end += next.length;
    }
    if (matches) {
      return end;
    }
  }
  return offset;
}

std::size_t Qwen35PieceEnd(std::string_view text, std::size_t offset) {
  if (const std::size_t contraction = Qwen35ContractionEnd(text, offset);
      contraction != offset) {
    return contraction;
  }

  const Utf8CodePoint first = DecodeUtf8(text, offset);
  if (IsUnicodeLetterOrMark(first.value)) {
    std::size_t end = offset + first.length;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeLetterOrMark(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (!IsNewline(first.value) && !IsUnicodeLetter(first.value) &&
      !IsUnicodeNumber(first.value) && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (IsUnicodeLetterOrMark(next.value)) {
      std::size_t end = offset + first.length + next.length;
      while (end < text.size()) {
        const Utf8CodePoint letter = DecodeUtf8(text, end);
        if (!IsUnicodeLetterOrMark(letter.value)) {
          break;
        }
        end += letter.length;
      }
      return end;
    }
  }

  if (IsUnicodeNumber(first.value)) {
    return offset + first.length;
  }

  std::size_t punctuation_start = offset;
  if (first.value == ' ' && offset + first.length < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, offset + first.length);
    if (!IsUnicodeWhitespace(next.value) &&
        !IsUnicodeLetterOrMark(next.value) && !IsUnicodeNumber(next.value)) {
      punctuation_start += first.length;
    }
  }
  const Utf8CodePoint punctuation = DecodeUtf8(text, punctuation_start);
  if (!IsUnicodeWhitespace(punctuation.value) &&
      !IsUnicodeLetterOrMark(punctuation.value) &&
      !IsUnicodeNumber(punctuation.value)) {
    std::size_t end = punctuation_start;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (IsUnicodeWhitespace(next.value) ||
          IsUnicodeLetterOrMark(next.value) || IsUnicodeNumber(next.value)) {
        break;
      }
      end += next.length;
    }
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsNewline(next.value)) {
        break;
      }
      end += next.length;
    }
    return end;
  }

  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_start = offset;
    std::size_t last_newline_end = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      last_start = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_newline_end = end;
      }
    }
    if (last_newline_end != offset) {
      return last_newline_end;
    }
    // \s+(?!\S) consumes all trailing whitespace, but backtracks one
    // codepoint before non-whitespace so the next piece can own its prefix.
    return end < text.size() && last_start > offset ? last_start : end;
  }

  return offset + first.length;
}

}  // namespace

// Gemma 4 uses sentencepiece-style BPE: the vocabulary is raw UTF-8 (no
// GPT-2 byte-escape round-trip), spaces become the U+2581 word symbol, and
// merges run over whole newline-delimited chunks without word splitting.
bool IsGemma4Vocabulary(std::string_view architecture) {
  return architecture == "gemma4" || architecture == "embedding_gemma2";
}

// llama-bpe (tiktoken) ordered split, mirroring the reference regex:
// '(?:[sdmt]|ll|ve|re) | [^\r\n\p{L}\p{N}]?\p{L}+ | \p{N}{1,3}
// | ?[^\s\p{L}\p{N}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// ICU categories stand in for \p{}/\s; contraction folding matches
// Qwen35ContractionEnd (u_foldCase, same 7 suffixes).
std::size_t LlamaPieceEnd(std::string_view text, std::size_t offset) {
  if (const std::size_t contraction = Qwen35ContractionEnd(text, offset);
      contraction != offset) {
    return contraction;
  }
  const Utf8CodePoint first = DecodeUtf8(text, offset);
  // [^\r\n\p{L}\p{N}]?\p{L}+
  std::size_t probe = offset;
  if (!IsNewline(first.value) && !IsUnicodeLetter(first.value) &&
      !IsUnicodeNumber(first.value)) {
    probe += first.length;
  }
  if (probe < text.size()) {
    const Utf8CodePoint letter = DecodeUtf8(text, probe);
    if (IsUnicodeLetterOrMark(letter.value)) {
      std::size_t end = probe + letter.length;
      while (end < text.size()) {
        const Utf8CodePoint next = DecodeUtf8(text, end);
        if (!IsUnicodeLetterOrMark(next.value)) {
          break;
        }
        end += next.length;
      }
      return end;
    }
  }
  // \p{N}{1,3}
  if (IsUnicodeNumber(first.value)) {
    std::size_t end = offset + first.length;
    for (int k = 1; k < 3 && end < text.size(); ++k) {
      const Utf8CodePoint digit = DecodeUtf8(text, end);
      if (!IsUnicodeNumber(digit.value)) {
        break;
      }
      end += digit.length;
    }
    return end;
  }
  // ?[^\s\p{L}\p{N}]+[\r\n]*
  std::size_t punct = offset;
  if (first.value == ' ') {
    punct += first.length;
  }
  if (punct < text.size()) {
    const Utf8CodePoint p0 = DecodeUtf8(text, punct);
    if (!IsUnicodeWhitespace(p0.value) && !IsUnicodeLetterOrMark(p0.value) &&
        !IsUnicodeNumber(p0.value)) {
      std::size_t end = punct;
      while (end < text.size()) {
        const Utf8CodePoint next = DecodeUtf8(text, end);
        if (IsUnicodeWhitespace(next.value) ||
            IsUnicodeLetterOrMark(next.value) ||
            IsUnicodeNumber(next.value)) {
          break;
        }
        end += next.length;
      }
      while (end < text.size() && IsNewline(DecodeUtf8(text, end).value)) {
        end += DecodeUtf8(text, end).length;
      }
      return end;
    }
  }
  // \s*[\r\n]+ | \s+(?!\S) | \s+
  if (IsUnicodeWhitespace(first.value)) {
    std::size_t end = offset;
    std::size_t last_nl = offset;
    std::size_t before_last = offset;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if (!IsUnicodeWhitespace(next.value)) {
        break;
      }
      before_last = end;
      end += next.length;
      if (IsNewline(next.value)) {
        last_nl = end;
      }
    }
    if (last_nl != offset) {
      return last_nl;
    }
    if (end < text.size() && before_last > offset) {
      return before_last;
    }
    return end;
  }
  return offset + first.length;
}

// o200k (GPT-4o / gpt-oss, also llama4 and inkling2) ordered
// split:
// X?U*W+(contraction)? | X?U+W*(contraction)? | \p{N}{1,3}
// | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
// with X = [^\r\n\p{L}\p{N}], U = [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}] and
// W = [\p{Ll}\p{Lm}\p{Lo}\p{M}].
std::size_t O200kPieceEnd(std::string_view text, std::size_t offset) {
  constexpr std::uint32_t kUncased = U_GC_LM_MASK | U_GC_LO_MASK | U_GC_M_MASK;
  constexpr std::uint32_t kUpper = U_GC_LU_MASK | U_GC_LT_MASK | kUncased;
  constexpr std::uint32_t kLower = U_GC_LL_MASK | kUncased;
  const Utf8CodePoint first = DecodeUtf8(text, offset);
  const bool has_prefix = !IsNewline(first.value) &&
                          !IsUnicodeLetter(first.value) &&
                          !IsUnicodeNumber(first.value);

  // Returns the end of the word at `start`, or `start` when none matches.
  const auto word_end = [&](std::size_t start, bool needs_lower) {
    std::size_t end = start;
    std::size_t last_lower_end = start;  // U* backtracks to here for W+.
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      const std::uint32_t mask = U_GET_GC_MASK(next.value);
      if ((mask & kUpper) == 0)
        break;
      end += next.length;
      if ((mask & kLower) != 0)
        last_lower_end = end;
    }
    const std::size_t upper_end = end;
    while (end < text.size()) {
      const Utf8CodePoint next = DecodeUtf8(text, end);
      if ((U_GET_GC_MASK(next.value) & kLower) == 0)
        break;
      end += next.length;
    }
    if (needs_lower && end == upper_end)
      return last_lower_end;
    return end;
  };
  for (const bool needs_lower : {true, false}) {
    for (const bool prefix : {true, false}) {
      if (prefix && !has_prefix)
        continue;
      const std::size_t start = prefix ? offset + first.length : offset;
      const std::size_t end = word_end(start, needs_lower);
      if (end != start)
        return end < text.size() ? Qwen35ContractionEnd(text, end) : end;
    }
  }

  if (IsUnicodeNumber(first.value)) {
    std::size_t end = offset + first.length;
    for (int k = 1; k < 3 && end < text.size(); ++k) {
      const Utf8CodePoint digit = DecodeUtf8(text, end);
      if (!IsUnicodeNumber(digit.value))
        break;
      end += digit.length;
    }
    return end;
  }

  const std::size_t punctuation =
      first.value == ' ' ? offset + first.length : offset;
  std::size_t end = punctuation;
  while (end < text.size()) {
    const Utf8CodePoint next = DecodeUtf8(text, end);
    if (IsUnicodeWhitespace(next.value) || IsUnicodeLetter(next.value) ||
        IsUnicodeNumber(next.value))
      break;
    end += next.length;
  }
  if (end != punctuation) {
    while (end < text.size() && (text[end] == '\r' || text[end] == '\n' ||
                                 text[end] == '/'))
      ++end;
    return end;
  }
  // Only whitespace is left; the llama-bpe rules for it are identical.
  return LlamaPieceEnd(text, offset);
}

// The reference normalizer maps every space to U+2581. Multi-space pieces are
// spelled with repeated markers, so a run with literal spaces never merges.
std::string Gemma4NormalizeSpaces(std::string_view text) {
  static constexpr std::string_view kWordMarker = "\xe2\x96\x81";
  std::string out;
  out.reserve(text.size() + text.size() / 2);
  for (const char c : text) {
    if (c == ' ')
      out += kWordMarker;
    else
      out.push_back(c);
  }
  return out;
}

std::unique_ptr<QwenTokenizer> QwenTokenizer::CreateFromGguf(
    const core::GgufReader& reader, std::string* error_msg) {
  const auto token_views =
      reader.GetMetadataStringArray("tokenizer.ggml.tokens");
  if (token_views.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "GGUF metadata missing 'tokenizer.ggml.tokens'";
    }
    return nullptr;
  }

  std::vector<std::string> tokens;
  tokens.reserve(token_views.size());
  for (const auto& tv : token_views) {
    tokens.emplace_back(tv);
  }

  const auto merge_views =
      reader.GetMetadataStringArray("tokenizer.ggml.merges");
  std::vector<std::string> merges;
  merges.reserve(merge_views.size());
  for (const auto& mv : merge_views) {
    merges.emplace_back(mv);
  }

  const auto architecture =
      reader.GetMetadataString("general.architecture").value_or("");
  const bool gemma4_vocab = IsGemma4Vocabulary(architecture);
  std::unordered_map<std::string, TokenId> special_tokens;
  if (gemma4_vocab) {
    // Gemma 4 specials are the exact vocabulary strings; the generic "<|"
    // scan below would never match them.
    for (std::size_t i = 0; i < tokens.size(); ++i) {
      const auto& t = tokens[i];
      if (t == "<pad>" || t == "<eos>" || t == "<bos>" || t == "<unk>" ||
          t == "<mask>" || t == "<turn|>" || t == "<|turn>" ||
          t == "<|tool_response>" || t == "<tool_response|>" ||
          t == "<|tool_response" ||
          t == "<|tool_call>" || t == "<tool_call|>" || t == "<|tool>" ||
          t == "<tool|>" || t == "<|think|>" || t == "<|channel>" ||
          t == "<channel|>" || t == "<|image|>" || t == "<|audio|>" ||
          t == "<|video|>" || t == "<|channel>") {
        special_tokens[t] = static_cast<TokenId>(i);
      }
    }
  }
  // Dynamic lookup of special tokens from GGUF vocabulary table
  for (std::size_t i = 0; i < tokens.size(); ++i) {
    const auto& t = tokens[i];
    if (t == kEndOfText || t == kImStart || t == kImEnd || t == "<tool_call>" ||
        t == "</tool_call>" || t == "<tool_response>" ||
        t == "</tool_response>" || t == "<think>" || t == "</think>" ||
        t == "<tts_pad>" || t == "<tts_text_bos>" || t == "<tts_text_eod>" ||
        t == "<tts_text_bos_single>" || t == kObjectRefStart ||
        t == kObjectRefEnd || t == kVisionStart || t == kVisionEnd ||
        t == kImagePad || t == kVideoPad || t == kQuadStart || t == kQuadEnd ||
        (!gemma4_vocab && t.size() >= 4 && t.starts_with("<|") &&
         t.ends_with("|>")) ||
        t == "<assistant>" || t == "</assistant>" ||
        (t.starts_with("〈|") && t.ends_with("|〉"))) {
      special_tokens[t] = static_cast<TokenId>(i);
    }
  }

  VocabularyLoadOptions load_options;
  if (IsGemma4Vocabulary(architecture)) load_options.eager_decoded_tokens = false;
  auto tokenizer = CreateFromVocabulary(tokens, merges, special_tokens,
                                        error_msg, load_options);
  if (tokenizer == nullptr) {
    return nullptr;
  }
  if (gemma4_vocab) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kGemma4;
    tokenizer->InitializeByteTokens(load_options.eager_decoded_tokens);
    tokenizer->bos_token_id_ =
        reader.GetMetadataUint32("tokenizer.ggml.bos_token_id")
            .value_or(kInvalidTokenId);
    const auto eos =
        reader.GetMetadataUint32("tokenizer.ggml.eos_token_id");
    if (eos.has_value())
      tokenizer->eos_token_id_ = static_cast<TokenId>(*eos);
    tokenizer->endoftext_token_id_ = tokenizer->eos_token_id_;
    // The end of a model turn is its own token (<turn|>); generation must stop there too (the GGUF only names <eos>).
    if (const auto turn_end = special_tokens.find("<turn|>"); turn_end != special_tokens.end())
      tokenizer->endoftext_token_id_ = turn_end->second;
    tokenizer->pad_token_id_ =
        reader.GetMetadataUint32("tokenizer.ggml.padding_token_id")
            .value_or(kInvalidTokenId);
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"qwen35"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kQwen35;
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"qwen4"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kQwen35;
    tokenizer->ignore_merges_ = true;
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"llama-bpe"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kLlama;
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"llama4"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kLlama4;
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"laguna"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kLaguna;
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"inkling2"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kInkling;
    tokenizer->ignore_merges_ = true;
  }
  if (reader.GetMetadataString("tokenizer.ggml.pre") ==
      std::optional<std::string_view>{"gpt-4o"}) {
    tokenizer->pre_tokenizer_ = PreTokenizer::kO200k;
  }
  if (const auto pre = reader.GetMetadataString("tokenizer.ggml.pre");
      pre.has_value() && tokenizer->pre_tokenizer_ == PreTokenizer::kNone) {
    std::cerr << "warning: unsupported tokenizer.ggml.pre '" << *pre
              << "'; text is merged without pre-splitting and token IDs may "
                 "differ from the reference\n";
  }

  if (auto eos = reader.GetMetadataUint32("tokenizer.ggml.eos_token_id")) {
    tokenizer->eos_token_id_ = *eos;
  } else if (auto it = special_tokens.find(std::string(kImEnd));
             it != special_tokens.end()) {
    tokenizer->eos_token_id_ = it->second;
  } else if (auto it = special_tokens.find(std::string(kEndOfText));
             it != special_tokens.end()) {
    tokenizer->eos_token_id_ = it->second;
  }

  if (auto bos = reader.GetMetadataUint32("tokenizer.ggml.bos_token_id")) {
    tokenizer->bos_token_id_ = *bos;
  } else if (auto it = special_tokens.find(std::string(kImStart));
             it != special_tokens.end()) {
    tokenizer->bos_token_id_ = it->second;
  }

  if (auto pad = reader.GetMetadataUint32("tokenizer.ggml.padding_token_id")) {
    tokenizer->pad_token_id_ = *pad;
  } else if (auto it = special_tokens.find(std::string(kEndOfText));
             it != special_tokens.end()) {
    tokenizer->pad_token_id_ = it->second;
  }

  return tokenizer;
}

std::unique_ptr<QwenTokenizer> QwenTokenizer::CreateFromVocabulary(
    std::span<const std::string> tokens, std::span<const std::string> merges,
    const std::unordered_map<std::string, TokenId>& special_tokens,
    std::string* error_msg, VocabularyLoadOptions load_options) {
  if (tokens.empty()) {
    if (error_msg != nullptr) {
      *error_msg = "Vocabulary cannot be empty";
    }
    return nullptr;
  }

  auto tokenizer = std::unique_ptr<QwenTokenizer>(new QwenTokenizer());
  tokenizer->id_to_token_.reserve(tokens.size());
  tokenizer->token_to_id_.reserve(tokens.size());

  for (std::size_t i = 0; i < tokens.size(); ++i) {
    tokenizer->id_to_token_.push_back(tokens[i]);
    tokenizer->token_to_id_[tokens[i]] = static_cast<TokenId>(i);
  }

  // Parse BPE merges
  tokenizer->merge_ranks_.reserve(merges.size());
  for (std::uint32_t rank = 0; rank < merges.size(); ++rank) {
    const auto& merge = merges[rank];
    const auto space_pos = merge.find(' ');
    if (space_pos == std::string::npos) {
      continue;
    }
    const std::string part1 = merge.substr(0, space_pos);
    const std::string part2 = merge.substr(space_pos + 1);

    auto it1 = tokenizer->token_to_id_.find(part1);
    auto it2 = tokenizer->token_to_id_.find(part2);
    if (it1 != tokenizer->token_to_id_.end() &&
        it2 != tokenizer->token_to_id_.end()) {
      // The merged token is fixed by the pair, so resolve it once here
      // instead of rebuilding the string on every merge.
      const auto merged = tokenizer->token_to_id_.find(part1 + part2);
      tokenizer->merge_ranks_[{it1->second, it2->second}] = {
          .rank = rank,
          .token = merged != tokenizer->token_to_id_.end() ? merged->second
                                                           : kInvalidTokenId,
      };
    }
  }

  // Register special tokens
  tokenizer->special_token_list_.reserve(special_tokens.size());
  for (const auto& [name, id] : special_tokens) {
    tokenizer->special_token_list_.emplace_back(name, id);
    tokenizer->special_token_to_id_[name] = id;
    tokenizer->is_special_token_[id] = true;
    if (id < tokenizer->id_to_token_.size()) {
      tokenizer->id_to_token_[id] = name;
      tokenizer->token_to_id_[name] = id;
    }
  }

  tokenizer->endoftext_token_id_ =
      tokenizer->FindSpecialToken(kEndOfText).value_or(kInvalidTokenId);
  tokenizer->eos_token_id_ = tokenizer->FindSpecialToken(kImEnd).value_or(
      tokenizer->endoftext_token_id_);
  tokenizer->bos_token_id_ =
      tokenizer->FindSpecialToken(kImStart).value_or(kInvalidTokenId);
  tokenizer->pad_token_id_ = tokenizer->endoftext_token_id_;
  tokenizer->InitializeByteTokens(load_options.eager_decoded_tokens);
  return tokenizer;
}

void QwenTokenizer::InitializeByteTokens(bool eager_decoded_tokens) {
  if (eager_decoded_tokens) {
    id_to_decoded_token_.resize(id_to_token_.size());
    for (std::size_t i = 0; i < id_to_token_.size(); ++i) {
      if (is_special_token_.contains(static_cast<TokenId>(i))) {
        id_to_decoded_token_[i] = id_to_token_[i];
      } else {
        const auto& tok = id_to_token_[i];
        if (tok.size() == 6 && tok.starts_with("<0x") && tok.ends_with('>')) {
          const int h1 = HexCharToInt(tok[3]);
          const int h2 = HexCharToInt(tok[4]);
          if (h1 >= 0 && h2 >= 0) {
            const auto byte_val = static_cast<std::uint8_t>((h1 << 4) | h2);
            id_to_decoded_token_[i] =
                std::string(1, static_cast<char>(byte_val));
            continue;
          }
        }
        id_to_decoded_token_[i] = UnescapeGpt2Bytes(tok);
      }
    }
  }

  if (pre_tokenizer_ == PreTokenizer::kGemma4) {
    // Sentencepiece vocabularies spell a byte as itself or as <0xXX>. The GPT-2
    // byte-escape map must not be used: its stand-ins (tab is U+0109) are
    // ordinary letters here.
    for (std::size_t b = 0; b < 256; ++b) {
      const std::string direct_char(1, static_cast<char>(b));
      auto it = token_to_id_.find(direct_char);
      if (it == token_to_id_.end())
        it = token_to_id_.find(FormatHexByteToken(static_cast<std::uint8_t>(b)));
      byte_tokens_[b] = it != token_to_id_.end() ? it->second
                                                 : kInvalidTokenId;
    }
    return;
  }

  for (std::size_t b = 0; b < 256; ++b) {
    const auto byte_val = static_cast<std::uint8_t>(b);
    const std::string gpt2_utf8 = ByteToGpt2Utf8(byte_val);
    auto it = token_to_id_.find(gpt2_utf8);
    if (it != token_to_id_.end()) {
      byte_tokens_[b] = it->second;
    } else {
      const std::string direct_char(1, static_cast<char>(byte_val));
      auto direct_it = token_to_id_.find(direct_char);
      if (direct_it != token_to_id_.end()) {
        byte_tokens_[b] = direct_it->second;
      } else {
        const std::string hex_token = FormatHexByteToken(byte_val);
        auto hex_it = token_to_id_.find(hex_token);
        if (hex_it != token_to_id_.end()) {
          byte_tokens_[b] = hex_it->second;
        } else {
          byte_tokens_[b] = kInvalidTokenId;
        }
      }
    }
  }
}

std::vector<TokenId> QwenTokenizer::BpeMergeChunk(
    std::string_view chunk) const {
  if (chunk.empty()) {
    return {};
  }

  if (ignore_merges_ && pre_tokenizer_ != PreTokenizer::kGemma4 &&
      chunk.size() > 1) {
    std::string escaped;
    escaped.reserve(chunk.size() * 2);
    for (const unsigned char c : chunk) {
      escaped += ByteToGpt2Utf8(c);
    }
    if (const auto it = token_to_id_.find(escaped);
        it != token_to_id_.end() && !is_special_token_.contains(it->second)) {
      return {it->second};
    }
  }

  // Initial tokenization at byte level
  std::vector<TokenId> word_tokens;
  word_tokens.reserve(chunk.size());

  if (pre_tokenizer_ == PreTokenizer::kGemma4) {
    // SentencePiece BPE starts from Unicode characters, not bytes: try the
    // whole code point first so U+2581 fuses with following text through
    // merges such as "U+2581 w". Code points the vocabulary does not carry
    // fall back to single bytes below.
    std::size_t i = 0;
    while (i < chunk.size()) {
      const Utf8CodePoint cp = DecodeUtf8(chunk, i);
      bool consumed = false;
      if (cp.length > 1) {
        const auto it =
            token_to_id_.find(std::string(chunk.substr(i, cp.length)));
        if (it != token_to_id_.end()) {
          word_tokens.push_back(it->second);
          i += cp.length;
          consumed = true;
        }
      }
      if (!consumed) {
        const TokenId tid =
            byte_tokens_[static_cast<unsigned char>(chunk[i])];
        if (tid != kInvalidTokenId) {
          word_tokens.push_back(tid);
        }
        i += 1;
      }
    }
  } else {
    for (const unsigned char c : chunk) {
      const TokenId tid = byte_tokens_[c];
      if (tid != kInvalidTokenId) {
        word_tokens.push_back(tid);
      }
    }
  }

  if (word_tokens.size() <= 1) {
    return word_tokens;
  }

  // Merge the lowest-ranked adjacent pair repeatedly, leftmost first on a
  // tie. Rescanning the whole word per merge is quadratic in the piece, and
  // pre-tokenizer pieces are unbounded (a run of letters or of spaces is one
  // piece), so hold the symbols in a linked list and the candidate pairs in a
  // heap. Stale entries are discarded when popped.
  constexpr std::size_t kNoSymbol = std::numeric_limits<std::size_t>::max();
  const std::size_t count = word_tokens.size();
  std::vector<std::size_t> previous(count);
  std::vector<std::size_t> following(count);
  for (std::size_t i = 0; i < count; ++i) {
    previous[i] = i == 0 ? kNoSymbol : i - 1;
    following[i] = i + 1 < count ? i + 1 : kNoSymbol;
  }

  struct Candidate {
    std::uint32_t rank;
    std::size_t index;  ///< Left symbol; also the left-to-right tie-break.
    TokenId left;
    TokenId right;
  };
  const auto later = [](const Candidate& a, const Candidate& b) {
    return a.rank != b.rank ? a.rank > b.rank : a.index > b.index;
  };
  std::priority_queue<Candidate, std::vector<Candidate>, decltype(later)>
      candidates(later);

  const auto offer = [&](std::size_t index, std::size_t right) {
    const auto merge =
        merge_ranks_.find({word_tokens[index], word_tokens[right]});
    if (merge != merge_ranks_.end()) {
      candidates.push({
          .rank = merge->second.rank,
          .index = index,
          .left = word_tokens[index],
          .right = word_tokens[right],
      });
    }
  };

  for (std::size_t i = 0; i + 1 < count; ++i) {
    offer(i, i + 1);
  }

  while (!candidates.empty()) {
    const Candidate best = candidates.top();
    candidates.pop();
    const std::size_t right = following[best.index];
    if (word_tokens[best.index] != best.left || right == kNoSymbol ||
        word_tokens[right] != best.right) {
      continue;  // A neighbouring merge already replaced this pair.
    }

    const auto merge = merge_ranks_.find({best.left, best.right});
    if (merge == merge_ranks_.end() || merge->second.token == kInvalidTokenId) {
      break;  // Ranked pair with no vocabulary entry: stop merging.
    }

    word_tokens[best.index] = merge->second.token;
    const std::size_t after = following[right];
    following[best.index] = after;
    if (after != kNoSymbol) {
      previous[after] = best.index;
    }
    word_tokens[right] = kInvalidTokenId;

    if (previous[best.index] != kNoSymbol) {
      offer(previous[best.index], best.index);
    }
    if (after != kNoSymbol) {
      offer(best.index, after);
    }
  }

  std::vector<TokenId> merged;
  merged.reserve(count);
  for (std::size_t i = 0; i != kNoSymbol; i = following[i]) {
    merged.push_back(word_tokens[i]);
  }
  return merged;
}

std::vector<TokenId> QwenTokenizer::BpeEncodeText(std::string_view text) const {
  // llama-bpe, llama4 and o200k (tiktoken) do not NFC-normalize; skip the Qwen
  // conversion for them.
  const bool normalize = pre_tokenizer_ != PreTokenizer::kLlama &&
                         pre_tokenizer_ != PreTokenizer::kLlama4 &&
                         pre_tokenizer_ != PreTokenizer::kO200k;
  if (pre_tokenizer_ == PreTokenizer::kGemma4) {
    // Sentencepiece-style BPE: normalize spaces to U+2581, then merge whole
    // newline-delimited chunks without word splitting (newline-only chunks
    // resolve through the vocabulary directly).
    const std::string normalized = Gemma4NormalizeSpaces(text);
    std::vector<TokenId> tokens;
    std::size_t offset = 0;
    while (offset < normalized.size()) {
      const unsigned char c = static_cast<unsigned char>(normalized[offset]);
      const std::size_t run_len =
          c == '\n'
              ? normalized.find_first_not_of('\n', offset) - offset
              : normalized.find('\n', offset) - offset;
      const auto piece = normalized.substr(offset, run_len);
      offset += piece.size();
      // Newline runs are vocabulary entries without merges of their own.
      if (c == '\n') {
        if (const auto it = token_to_id_.find(piece);
            it != token_to_id_.end()) {
          tokens.push_back(it->second);
          continue;
        }
      }
      auto piece_tokens = BpeMergeChunk(piece);
      tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
    }
    return tokens;
  }
  if (pre_tokenizer_ != PreTokenizer::kQwen35 &&
      pre_tokenizer_ != PreTokenizer::kLlama &&
      pre_tokenizer_ != PreTokenizer::kLlama4 &&
      pre_tokenizer_ != PreTokenizer::kLaguna &&
      pre_tokenizer_ != PreTokenizer::kInkling &&
      pre_tokenizer_ != PreTokenizer::kO200k) {
    return BpeMergeChunk(text);
  }

  // Qwen's tokenizer.json normalizes each non-special span before applying
  // its Unicode split regex. ASCII needs neither conversion nor allocation.
  std::string normalized;
  if (normalize &&
      std::ranges::any_of(text,
                          [](unsigned char byte) { return byte >= 0x80; })) {
    UErrorCode status = U_ZERO_ERROR;
    const auto* nfc = icu::Normalizer2::getNFCInstance(status);
    if (U_FAILURE(status))
      throw std::runtime_error("could not initialize Qwen NFC normalization");
    icu::StringByteSink<std::string> sink(&normalized);
    nfc->normalizeUTF8(0, icu::StringPiece(text), sink, nullptr, status);
    if (U_FAILURE(status))
      throw std::runtime_error("Qwen NFC normalization failed");
    text = normalized;
  }

  std::vector<TokenId> tokens;
  // Repeated words have identical BPE merges within this normalized span.
  // Keep a small request-local memo: no cross-request state or lock, and no
  // retained copies of long/unbounded pieces.
  std::unordered_map<std::string_view, std::vector<TokenId>> pieces;
  if (text.size() >= 1024)
    pieces.reserve(128);
  std::size_t offset = 0;
  while (offset < text.size()) {
    std::size_t end = 0;
    switch (pre_tokenizer_) {
      case PreTokenizer::kO200k:
      case PreTokenizer::kInkling:
      case PreTokenizer::kLlama4:
        end = O200kPieceEnd(text, offset);
        break;
      case PreTokenizer::kLlama:
        end = LlamaPieceEnd(text, offset);
        break;
      case PreTokenizer::kLaguna: {
        // The reference first splits [^\n]+|[\n]+, so no piece crosses a
        // boundary between newlines and other text ("\r\n" is two pieces).
        const std::size_t limit = text[offset] == '\n'
                                      ? text.find_first_not_of('\n', offset)
                                      : text.find('\n', offset);
        end = Qwen35PieceEnd(text.substr(0, limit), offset);
        break;
      }
      default:
        end = Qwen35PieceEnd(text, offset);
        break;
    }
    const auto piece = text.substr(offset, end - offset);
    if (text.size() >= 1024 && piece.size() > 1 && piece.size() <= 64) {
      if (const auto found = pieces.find(piece); found != pieces.end()) {
        tokens.insert(tokens.end(), found->second.begin(), found->second.end());
        offset = end;
        continue;
      }
    }
    auto piece_tokens = BpeMergeChunk(piece);
    tokens.insert(tokens.end(), piece_tokens.begin(), piece_tokens.end());
    if (text.size() >= 1024 && piece.size() > 1 && piece.size() <= 64 &&
        pieces.size() < 128)
      pieces.emplace(piece, std::move(piece_tokens));
    offset = end;
  }
  return tokens;
}

struct QwenTokenizer::MemoCacheImpl {
  std::mutex mutex;
  std::unordered_map<std::string, std::vector<TokenId>> entries;
  std::unordered_map<std::string, std::uint64_t> last_used;
  std::uint64_t clock{0};
  static constexpr std::size_t kCapacity = 64;
};

QwenTokenizer::QwenTokenizer()
    : memo_cache_(std::make_unique<MemoCacheImpl>()) {}

QwenTokenizer::~QwenTokenizer() = default;

QwenTokenizer::QwenTokenizer(QwenTokenizer&& other) noexcept = default;

QwenTokenizer& QwenTokenizer::operator=(QwenTokenizer&& other) noexcept =
    default;

std::optional<std::vector<TokenId>> QwenTokenizer::MemoLookup(
    std::string_view key) const {
  if (!memo_cache_)
    return std::nullopt;
  std::lock_guard<std::mutex> lock(memo_cache_->mutex);
  auto it = memo_cache_->entries.find(std::string(key));
  if (it == memo_cache_->entries.end())
    return std::nullopt;
  memo_cache_->last_used[it->first] = ++memo_cache_->clock;
  return it->second;
}

void QwenTokenizer::MemoStore(
    std::string key, const std::vector<TokenId>& tokens) const {
  if (!memo_cache_)
    return;
  std::lock_guard<std::mutex> lock(memo_cache_->mutex);
  auto& impl = *memo_cache_;
  if (!impl.entries.contains(key)) {
    while (impl.entries.size() >= MemoCacheImpl::kCapacity) {
      auto victim = std::min_element(
          impl.last_used.begin(), impl.last_used.end(),
          [](const auto& lhs, const auto& rhs) {
            return lhs.second < rhs.second;
          });
      if (victim == impl.last_used.end())
        break;
      impl.entries.erase(victim->first);
      impl.last_used.erase(victim);
    }
  }
  impl.entries[key] = tokens;
  impl.last_used[std::move(key)] = ++impl.clock;
}

std::vector<TokenId> QwenTokenizer::Encode(
    std::string_view text, const TokenizerOptions& options) const {
  std::vector<TokenId> tokens;
  if (text.empty()) {
    if (options.add_bos && bos_token_id_ != kInvalidTokenId) {
      tokens.push_back(bos_token_id_);
    }
    if (options.add_eos && eos_token_id_ != kInvalidTokenId) {
      tokens.push_back(eos_token_id_);
    }
    return tokens;
  }

  if (options.add_bos && bos_token_id_ != kInvalidTokenId) {
    tokens.push_back(bos_token_id_);
  }

  if (!options.parse_special_tokens || special_token_to_id_.empty()) {
    const auto chunk_tokens = BpeEncodeText(text);
    tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
  } else {
    // Scan text for special token delimiters. Searching every special from
    // the cursor on each turn costs a full pass per delimiter, so a long
    // conversation pays for its own length once per turn. Each special keeps
    // its next occurrence instead and only re-searches once the cursor has
    // passed it, which walks the text once overall.
    std::vector<std::size_t> occurrence(special_token_list_.size());
    for (std::size_t i = 0; i < special_token_list_.size(); ++i) {
      occurrence[i] = text.find(special_token_list_[i].first);
    }

    std::size_t pos = 0;
    while (pos < text.size()) {
      std::size_t next_special_pos = std::string_view::npos;
      std::string_view matched_special;
      TokenId matched_id = kInvalidTokenId;

      for (std::size_t i = 0; i < special_token_list_.size(); ++i) {
        const auto& [special_str, id] = special_token_list_[i];
        if (occurrence[i] != std::string_view::npos && occurrence[i] < pos) {
          occurrence[i] = text.find(special_str, pos);
        }
        const auto found = occurrence[i];
        if (found == std::string_view::npos) {
          continue;
        }
        // Prefer the earliest match, and the longest where two specials
        // start together.
        if (next_special_pos == std::string_view::npos ||
            found < next_special_pos ||
            (found == next_special_pos &&
             special_str.size() > matched_special.size())) {
          next_special_pos = found;
          matched_special = special_str;
          matched_id = id;
        }
      }

      if (next_special_pos == std::string_view::npos) {
        // No more special tokens; encode remainder
        const auto chunk = text.substr(pos);
        const auto chunk_tokens = BpeEncodeText(chunk);
        tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
        break;
      }

      if (next_special_pos > pos) {
        const auto chunk = text.substr(pos, next_special_pos - pos);
        const auto chunk_tokens = BpeEncodeText(chunk);
        tokens.insert(tokens.end(), chunk_tokens.begin(), chunk_tokens.end());
      }

      tokens.push_back(matched_id);
      pos = next_special_pos + matched_special.size();
    }
  }

  if (options.add_eos && eos_token_id_ != kInvalidTokenId) {
    tokens.push_back(eos_token_id_);
  }

  return tokens;
}

std::string QwenTokenizer::Decode(std::span<const TokenId> tokens) const {
  std::string result;
  for (const TokenId id : tokens) {
    result.append(DecodeTokenCopy(id));
  }
  return result;
}

std::string_view QwenTokenizer::DecodeToken(TokenId token_id) const noexcept {
  if (token_id < id_to_decoded_token_.size()) {
    return id_to_decoded_token_[token_id];
  }
  if (token_id < id_to_token_.size()) {
    return id_to_token_[token_id];
  }
  return "";
}

std::string QwenTokenizer::DecodeTokenCopy(TokenId token_id) const {
  if (token_id >= id_to_token_.size()) {
    return {};
  }
  if (!id_to_decoded_token_.empty()) {
    return id_to_decoded_token_[token_id];
  }
  if (is_special_token_.contains(token_id)) {
    return id_to_token_[token_id];
  }
  if (pre_tokenizer_ == PreTokenizer::kGemma4) {
    // SentencePiece detokenize (llama.cpp llama_unescape_whitespace):
    // EVERY U+2581 in the piece becomes a space. Replacing only the
    // leading marker leaked literal ▁ characters whenever the model
    // emitted multi-marker pieces (e.g. "▁▁Add" after a list number).
    // Byte-fallback pieces <0xXX> decode to the raw byte (llama BYTE
    // attr), not the literal angle-bracket text.
    const std::string& token = id_to_token_[token_id];
    if (token.size() == 6 && token.starts_with("<0x") && token.ends_with('>')) {
      const int high = HexCharToInt(token[3]);
      const int low = HexCharToInt(token[4]);
      if (high >= 0 && low >= 0) {
        return std::string(
            1, static_cast<char>(static_cast<std::uint8_t>((high << 4) | low)));
      }
    }
    std::string out;
    out.reserve(token.size());
    for (std::size_t i = 0; i < token.size();) {
      if (token.size() - i >= 3 &&
          static_cast<unsigned char>(token[i]) == 0xE2 &&
          static_cast<unsigned char>(token[i + 1]) == 0x96 &&
          static_cast<unsigned char>(token[i + 2]) == 0x81) {
        out.push_back(' ');
        i += 3;
      } else {
        out.push_back(token[i++]);
      }
    }
    return out;
  }
  const std::string& token = id_to_token_[token_id];
  if (token.size() == 6 && token.starts_with("<0x") && token.ends_with('>')) {
    const int high = HexCharToInt(token[3]);
    const int low = HexCharToInt(token[4]);
    if (high >= 0 && low >= 0) {
      return std::string(
          1, static_cast<char>(static_cast<std::uint8_t>((high << 4) | low)));
    }
  }
  return UnescapeGpt2Bytes(token);
}

std::optional<TokenId> QwenTokenizer::FindSpecialToken(
    std::string_view token_str) const noexcept {
  auto it = special_token_to_id_.find(std::string(token_str));
  if (it != special_token_to_id_.end()) {
    return it->second;
  }
  return std::nullopt;
}

bool QwenTokenizer::IsSpecialToken(TokenId id) const noexcept {
  return is_special_token_.contains(id);
}

}  // namespace mbufo::tokenization
