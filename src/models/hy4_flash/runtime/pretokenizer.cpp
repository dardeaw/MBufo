// tokenizer.json's pre-tokenizer: three Split stages with "Isolated" behavior,
// each applied to every piece of the one before, then ByteLevel without its
// own regex:
//
//   1. \p{N}{1,3}
//   2. [一-龥぀-ゟ゠-ヿ]+
//   3. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
//      | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
//      |  ?[\p{P}\p{S}]+[\r\n]*
//      | \s*[\r\n]+
//      | \s+(?!\S)
//      | \s+
//
// Text between matches is a piece too. The first alternative that matches
// wins, \s is the White_Space property and the classes are Unicode general
// categories. Ported from Gufo's DeepSeek V4.1 Flash runtime/tokenizer.cpp.

#include "runtime/pretokenizer.hpp"

#include <unicode/uchar.h>

#include <cstddef>
#include <cstdint>
#include <utility>

namespace mbufo::models::hy4_flash {

namespace {

enum : std::uint8_t {
  kLetter = 1 << 0,
  kMark = 1 << 1,
  kNumber = 1 << 2,
  kPunctSymbol = 1 << 3,
  kSpace = 1 << 4,
  kNewline = 1 << 5,  // \r or \n
  kCjk = 1 << 6,      // the second split's ranges
  kAsciiPunct = 1 << 7,
};

struct Char {
  std::size_t offset;  // bytes into the text
  std::uint8_t cls;
  bool ascii_letter;
  bool ascii_space;  // U+0020, a punctuation run's optional prefix
};

bool AsciiLetter(UChar32 cp) {
  return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
}

// One UTF-8 character at `pos`, or one byte without a class (-1) where the
// bytes are not valid UTF-8. Returns its length.
std::size_t DecodeChar(std::string_view s, std::size_t pos, UChar32* cp) {
  const auto c = static_cast<std::uint8_t>(s[pos]);
  *cp = -1;
  if (c < 0x80) {
    *cp = c;
    return 1;
  }
  const std::size_t n = (c & 0xe0) == 0xc0   ? 2
                        : (c & 0xf0) == 0xe0 ? 3
                        : (c & 0xf8) == 0xf0 ? 4
                                             : 1;
  if (n == 1 || pos + n > s.size())
    return 1;
  UChar32 value = c & (0x7f >> n);
  for (std::size_t i = 1; i < n; ++i) {
    const auto b = static_cast<std::uint8_t>(s[pos + i]);
    if ((b & 0xc0) != 0x80)
      return 1;
    value = (value << 6) | (b & 0x3f);
  }
  constexpr UChar32 kMin[] = {0, 0, 0x80, 0x800, 0x10000};
  if (value < kMin[n] || value > 0x10ffff ||
      (value >= 0xd800 && value <= 0xdfff))
    return 1;
  *cp = value;
  return n;
}

std::uint8_t Classify(UChar32 cp) {
  if (cp < 0)
    return 0;
  if (cp < 0x80) {
    if (AsciiLetter(cp))
      return kLetter;
    if (cp >= '0' && cp <= '9')
      return kNumber;
    if (cp == '\r' || cp == '\n')
      return kSpace | kNewline;
    if (cp == ' ' || (cp >= '\t' && cp <= '\f'))
      return kSpace;
    return cp > ' ' && cp < 0x7f ? kPunctSymbol | kAsciiPunct : 0;
  }
  const std::uint32_t category = U_GET_GC_MASK(cp);
  std::uint8_t cls = 0;
  if (category & U_GC_L_MASK)
    cls |= kLetter;
  if (category & U_GC_M_MASK)
    cls |= kMark;
  if (category & U_GC_N_MASK)
    cls |= kNumber;
  if (category & (U_GC_P_MASK | U_GC_S_MASK))
    cls |= kPunctSymbol;
  if (u_isUWhiteSpace(cp))
    cls |= kSpace;
  if ((cp >= 0x4e00 && cp <= 0x9fa5) || (cp >= 0x3040 && cp <= 0x30ff))
    cls |= kCjk;
  return cls;
}

class Splitter {
public:
  explicit Splitter(std::string_view text) : text_(text) {
    chars_.reserve(text.size() + 1);
    for (std::size_t pos = 0; pos < text.size();) {
      UChar32 cp = -1;
      const std::size_t n = DecodeChar(text, pos, &cp);
      chars_.push_back({pos, Classify(cp), AsciiLetter(cp), cp == ' '});
      pos += n;
    }
    chars_.push_back({text.size(), 0, false, false});  // the end
  }

  std::vector<std::string_view> Run() {
    Split(0, chars_.size() - 1, 0);
    return std::move(pieces_);
  }

private:
  // Splits chars [begin, end) by `stage` (0 to 2) and the stages after it.
  void Split(std::size_t begin, std::size_t end, int stage) {
    std::size_t gap = begin;
    for (std::size_t i = begin; i < end;) {
      std::size_t next = i;
      if (stage == 0) {
        while (next < end && next - i < 3 && (chars_[next].cls & kNumber))
          ++next;
      } else if (stage == 1) {
        while (next < end && (chars_[next].cls & kCjk))
          ++next;
      } else {
        next = MainMatchEnd(i, end);
      }
      if (next == i) {
        ++i;
        continue;
      }
      Piece(gap, i, stage);
      Piece(i, next, stage);
      i = gap = next;
    }
    Piece(gap, end, stage);
  }

  void Piece(std::size_t from, std::size_t to, int stage) {
    if (from == to)
      return;
    if (stage < 2) {
      Split(from, to, stage + 1);
      return;
    }
    const std::size_t first = chars_[from].offset;
    pieces_.push_back(text_.substr(first, chars_[to].offset - first));
  }

  // The end of the third stage's match at char i within [i, end), or i
  // without one.
  std::size_t MainMatchEnd(std::size_t i, std::size_t end) const {
    const auto has = [&](std::size_t k, unsigned cls) {
      return k < end && (chars_[k].cls & cls) != 0;
    };
    const auto run = [&](std::size_t k, unsigned cls) {
      while (has(k, cls))
        ++k;
      return k;
    };
    // [ASCII punctuation][A-Za-z]+
    if (has(i, kAsciiPunct) && i + 1 < end && chars_[i + 1].ascii_letter) {
      std::size_t k = i + 1;
      while (k < end && chars_[k].ascii_letter)
        ++k;
      return k;
    }
    // [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    if (!has(i, kNewline | kLetter | kPunctSymbol) &&
        has(i + 1, kLetter | kMark))
      return run(i + 1, kLetter | kMark);
    if (has(i, kLetter | kMark))
      return run(i, kLetter | kMark);
    //  ?[\p{P}\p{S}]+[\r\n]*
    const std::size_t symbols =
        chars_[i].ascii_space && has(i + 1, kPunctSymbol) ? i + 1 : i;
    if (has(symbols, kPunctSymbol))
      return run(run(symbols, kPunctSymbol), kNewline);
    if (!has(i, kSpace))
      return i;
    // \s*[\r\n]+ ends after the run's last newline.
    const std::size_t spaces = run(i, kSpace);
    for (std::size_t k = spaces; k > i; --k)
      if (chars_[k - 1].cls & kNewline)
        return k;
    // \s+(?!\S), then \s+
    return spaces == end || spaces - i == 1 ? spaces : spaces - 1;
  }

  std::string_view text_;
  std::vector<Char> chars_;
  std::vector<std::string_view> pieces_;
};

}  // namespace

std::vector<std::string_view> PreTokenize(std::string_view text) {
  return Splitter(text).Run();
}

}  // namespace mbufo::models::hy4_flash
