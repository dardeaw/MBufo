#ifndef MBUFO_SERVER_GEMMA_CHANNELS_HPP_
#define MBUFO_SERVER_GEMMA_CHANNELS_HPP_

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace mbufo::server {

/// Removes the Gemma thought channels a model re-opens after its answer has
/// started. The channel that may open the response is passed through: the
/// shared reasoning split owns it. Everything downstream (tool parser,
/// streaming filter, final parse) then reads the same marker-free text, so no
/// path needs its own stripping. Quoted tool-call strings are data and are
/// never touched.
class GemmaChannelNormalizer {
public:
  enum class Start : std::uint8_t { kAuto, kThought, kContent };
  struct Output {
    std::string text;     // response text without re-opened channels
    std::string thought;  // what those channels enclosed
  };

  explicit GemmaChannelNormalizer(Start start)
      : phase_(start == Start::kAuto      ? Phase::kLead
               : start == Start::kThought ? Phase::kLeadThought
                                          : Phase::kBody) {}

  Output Push(std::string_view bytes, bool final = false) {
    buffer_.append(bytes);
    Output out;
    std::size_t at = 0;
    while (at < buffer_.size()) {
      const std::string_view rest = std::string_view(buffer_).substr(at);
      if (rest.front() != '<') {
        const std::size_t length = std::min(rest.find('<'), rest.size());
        Append(rest.substr(0, length), out);
        at += length;
        continue;
      }
      const Tag* match = nullptr;
      bool partial = false;
      for (const Tag& tag : kTags) {
        if (match == nullptr && rest.starts_with(tag.text))
          match = &tag;
        else if (rest.size() < tag.text.size() && tag.text.starts_with(rest))
          partial = true;
      }
      if (partial && !final)
        break;  // a longer tag may still complete
      if (match != nullptr) {
        Handle(*match, out);
        at += match->text.size();
        continue;
      }
      // A response cut inside a channel opener is still a control token.
      if (partial && phase_ == Phase::kBody && !quoted_ &&
          rest.starts_with("<|channel")) {
        at = buffer_.size();
        break;
      }
      Append(rest.substr(0, 1), out);
      ++at;
    }
    buffer_.erase(0, at);
    return out;
  }

private:
  enum class Phase : std::uint8_t { kLead, kLeadThought, kBody, kThought };
  enum class Kind : std::uint8_t {
    kOpen,
    kClose,
    kDrop,
    kCall,
    kCallEnd,
    kQuote
  };
  struct Tag {
    std::string_view text;
    Kind kind;
  };
  static constexpr std::string_view kOpener = "<|channel>thought";
  // Longest spelling first where one tag is a prefix of another.
  static constexpr std::array<Tag, 8> kTags{{
      {"<|tool_response>thought", Kind::kOpen},
      {"<|channel|>thought", Kind::kOpen},
      {kOpener, Kind::kOpen},
      {"<channel|>", Kind::kClose},
      {"<|tool_response>", Kind::kDrop},
      {"<|tool_call>", Kind::kCall},
      {"<tool_call|>", Kind::kCallEnd},
      {"<|\"|>", Kind::kQuote},
  }};

  void Append(std::string_view text, Output& out) {
    if (phase_ == Phase::kThought) {
      if (thought_start_) {
        const auto first = text.find_first_not_of(" \t\r\n");
        if (first == std::string_view::npos)
          return;
        text.remove_prefix(first);
        thought_start_ = false;
      }
      out.thought += text;
      return;
    }
    if (phase_ == Phase::kLead &&
        text.find_first_not_of(" \t\r\n") != std::string_view::npos)
      phase_ = Phase::kBody;
    out.text += text;
  }

  void Handle(const Tag& tag, Output& out) {
    if (phase_ == Phase::kLeadThought) {
      out.text += tag.text;
      if (tag.kind == Kind::kClose)
        phase_ = Phase::kBody;
      return;
    }
    if (quoted_) {
      out.text += tag.text;
      if (tag.kind == Kind::kQuote)
        quoted_ = false;
      return;
    }
    switch (tag.kind) {
      case Kind::kOpen:
        if (phase_ == Phase::kLead) {
          out.text += kOpener;  // one spelling for the shared split
          phase_ = Phase::kLeadThought;
        } else {
          phase_ = Phase::kThought;
          thought_start_ = true;
        }
        return;
      case Kind::kClose:
        phase_ = Phase::kBody;
        return;
      case Kind::kDrop:
        return;
      case Kind::kCall:
        phase_ = Phase::kBody;  // a call ends an unterminated thought
        in_call_ = true;
        out.text += tag.text;
        return;
      case Kind::kCallEnd:
        in_call_ = false;
        break;
      case Kind::kQuote:
        if (phase_ != Phase::kThought)
          quoted_ = in_call_;
        break;
    }
    Append(tag.text, out);
  }

  Phase phase_;
  std::string buffer_;
  bool in_call_{false};
  bool quoted_{false};
  bool thought_start_{false};
};

/// Detects a Gemma model that only opens and closes empty thought channels.
/// Greedy decoding never leaves that cycle, so after `kLimit` of them in a row
/// the runner withholds the opener until the model produces something else.
class GemmaEmptyThoughtGuard {
public:
  static constexpr unsigned kLimit = 2;

  void Reset() noexcept { *this = {}; }
  [[nodiscard]] bool WithholdOpener() const noexcept {
    return !open_ && empty_ >= kLimit;
  }
  void Observe(std::string_view piece) noexcept {
    if (piece == "<|channel>") {
      open_ = true;
      used_ = false;
      return;
    }
    if (piece == "<channel|>") {
      if (open_ && !used_)
        ++empty_;
      open_ = false;
      return;
    }
    if (piece.find_first_not_of(" \t\r\n") == std::string_view::npos ||
        (open_ && piece == "thought"))
      return;
    used_ = true;
    empty_ = 0;
  }

private:
  bool open_{false};
  bool used_{false};
  unsigned empty_{0};
};

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_GEMMA_CHANNELS_HPP_
