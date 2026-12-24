#ifndef MBUFO_SERVER_CHAT_STREAMING_HPP_
#define MBUFO_SERVER_CHAT_STREAMING_HPP_

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/cli/serve/chat_internal.hpp"
#include "src/core/utf8.hpp"

namespace mbufo::server::chat_internal {

class StreamingTextFilter {
public:
  using EmitCallback =
      std::function<bool(std::string_view piece, bool is_reasoning)>;

  StreamingTextFilter(
      TextGenerationBackend::InitialOutputState initial_output_state,
      EmitCallback emit_piece, bool structured, bool tool_only,
      bool recognize_tools, ToolMarkerSet markers, ToolCloserSet closers,
      std::span<const tokenization::ChatTool> tools,
      std::string_view reasoning_open = "<think>",
      std::string_view reasoning_close = "</think>")
      : emit_piece_(std::move(emit_piece)),
        raw_content_(structured || tool_only),
        tool_only_(tool_only),
        recognize_tools_(recognize_tools),
        markers_(markers),
        closers_(closers),
        tools_(tools), reasoning_open_(reasoning_open),
        reasoning_close_(reasoning_close) {
    if (initial_output_state ==
        TextGenerationBackend::InitialOutputState::kReasoning) {
      state_ = State::kThinking;
      reasoning_start_ = true;
    } else if (initial_output_state ==
               TextGenerationBackend::InitialOutputState::kContent) {
      state_ = State::kContent;
    }
    // Harmony (GPT-OSS) is the only dialect whose envelope opener carries
    // <|message|>. Gemma's thought opener is <|channel>thought (no pipe
    // before '>'), but a stream that happens to start with the token
    // text "<|channel|>" must never latch the Harmony parser: it would
    // hold the whole response waiting for a <|message|> that never
    // comes, then dump raw control markup as content. Gate on dialect.
    harmony_dialect_ =
        reasoning_open_.find("<|message|>") != std::string_view::npos;
    // Gemma channel envelopes can re-open mid-turn (after tool results
    // in plain streams, or in degenerate open/close loops). Watch for
    // them in kContent too (see Push) so control tokens never surface
    // as prose.
    watch_envelope_ = !harmony_dialect_ &&
                      reasoning_open_.find("channel") != std::string_view::npos;
  }

  bool Push(std::string_view bytes, bool final = false) {
    const auto piece = decoder_.Push(bytes, final);
    raw_.append(piece);
    quotes_.Append(piece);
    if (tool_mode_) {
      hidden_.append(piece);
      return true;
    }
    pending_.append(piece);
    if (is_inkling_stream()) {
      return PushInkling(final);
    }
    // Harmony latch by SHAPE, not dialect: GPT-OSS headers look like
    // <|channel|>analysis<|message|>, while Gemma thought channels are
    // <|channel>thought...<channel|> (alt spelling <|channel|>thought
    // also occurs). DialectForMarkers cannot distinguish Harmony from
    // Json (identical tool markers), so the <|message|> tag before any
    // <channel|> closer is the only reliable signal. While a header may
    // still be forming (short raw prefix, neither tag seen yet), hold
    // the verdict instead of latching or leaking.
    if (raw_.starts_with("<|channel|>")) {
      const auto msg_pos = raw_.find("<|message|>");
      const auto close_pos = raw_.find("<channel|>");
      if (msg_pos != std::string::npos &&
          (close_pos == std::string::npos || msg_pos < close_pos))
        harmony_stream_ = true;
      else if (!final && msg_pos == std::string::npos &&
               close_pos == std::string::npos && raw_.size() < 64)
        return true;
    }
    if (harmony_stream_)
      return PushHarmony(final);
    // A bare "<" (or "<|ch...") may still turn into a Harmony channel opener:
    // hold it, but do NOT latch harmony mode on a mere prefix. Latching made
    // every stream whose first token was "<" (the start of "<think>") run
    // through the Harmony parser, which leaked the thinking text and dropped
    // the tail on Finish().
    if (!final && std::string_view("<|channel|>").starts_with(raw_) &&
        raw_.size() < 11)
      return true;
    if (reasoning_start_) {
      // A prompt-opened reasoning phase may still emit its opening tag.
      // Match the buffered parser without exposing a split opener as thought.
      if (!final && reasoning_open_.starts_with(pending_) &&
          pending_.size() < reasoning_open_.size())
        return true;
      if (pending_.starts_with(reasoning_open_))
        pending_.erase(0, reasoning_open_.size());
      reasoning_start_ = false;
    }
    if (raw_content_ && state_ == State::kContent && !trim_reasoning_separator_)
      return StructuredContent();

    if (state_ == State::kInitial) {
      const std::string_view kThinkStart = reasoning_open_;
      std::string_view view = pending_;
      while (!view.empty() &&
             std::isspace(static_cast<unsigned char>(view.front())) != 0) {
        view.remove_prefix(1);
      }
      if (view.empty()) {
        return true;
      }
      if (kThinkStart.starts_with(view)) {
        if (view == kThinkStart) {
          state_ = State::kThinking;
          pending_.clear();
        }
        return true;
      }
      if (view.starts_with(kThinkStart)) {
        // A buffered result arrives as one piece: the opening tag together
        // with the reasoning after it.
        state_ = State::kThinking;
        pending_.erase(0, pending_.size() - view.size() + kThinkStart.size());
      } else {
        state_ = State::kContent;
      }
    }

    if (state_ == State::kThinking) {
      const std::string_view kThinkEnd = reasoning_close_;
      const auto offset = pending_offset();
      const auto think_found = raw_.find(kThinkEnd, offset);
      const std::size_t end_pos = think_found == std::string::npos
                                      ? std::string::npos
                                      : think_found - offset;
      const auto thinking_markers =
          raw_content_ ? ReasoningToolMarkers(markers_) : markers_;
      const auto found =
          !recognize_tools_ ? std::string::npos
          : raw_content_
              ? ReasoningToolMarker(raw_, thinking_markers, quotes_, offset)
              : EarliestMarker(raw_, thinking_markers, quotes_, offset);
      const std::size_t marker =
          found == std::string::npos ? std::string::npos : found - offset;
      if (marker < end_pos) {
        if (marker > 0 && !Emit(pending_.substr(0, marker), true))
          return false;
        hidden_ = pending_.substr(marker);
        pending_.clear();
        tool_mode_ = true;
        return true;
      }
      if (end_pos != std::string::npos) {
        if (end_pos > 0 && !Emit(pending_.substr(0, end_pos), true)) {
          return false;
        }
        std::string_view remaining = pending_;
        remaining.remove_prefix(end_pos + kThinkEnd.size());
        pending_ = std::string(remaining);
        state_ = State::kContent;
        quotes_.Reset(raw_, offset + end_pos + kThinkEnd.size());
        trim_reasoning_separator_ = true;
      } else {
        std::size_t held = !recognize_tools_
                               ? 0
                               : HeldMarkerPrefix(raw_, raw_.size(),
                                                  thinking_markers, quotes_);
        held = std::min(held, pending_.size());
        for (std::size_t len = std::min(pending_.size(), kThinkEnd.size() - 1);
             len > 0; --len) {
          if (kThinkEnd.starts_with(pending_.substr(pending_.size() - len))) {
            held = std::max(held, len);
            break;
          }
        }
        const std::size_t ready = pending_.size() - held;
        if (ready > 0 && !Emit(pending_.substr(0, ready), true)) {
          return false;
        }
        pending_.erase(0, ready);
        return true;
      }
    }

    if (state_ == State::kContent) {
      if (trim_reasoning_separator_) {
        const auto content = AfterReasoningSeparator(pending_, markers_);
        if (content.empty()) {
          pending_.clear();
          return true;
        }
        pending_.erase(0, pending_.size() - content.size());
        trim_reasoning_separator_ = false;
      }
      if (watch_envelope_) {
        // Mid-turn Gemma thought channels: swallow opener/closer control
        // tokens, route enclosed text to reasoning. Accept the alt
        // opener spelling "<|channel|>thought" as the same opener.
        constexpr std::string_view kAltOpen = "<|channel|>thought";
        while (true) {
          // A stray <|tool_response> control token (model hallucinating
          // tool markup when no tools are declared) is dropped like a
          // stray closer; it is never legitimate prose.
          const std::size_t toolresp_pos = pending_.find("<|tool_response>");
          if (toolresp_pos != std::string::npos) {
            if (toolresp_pos > 0 &&
                !Emit(pending_.substr(0, toolresp_pos), false))
              return false;
            pending_.erase(0, toolresp_pos + 17);  // strlen("<|tool_response>")
            continue;
          }
          const std::size_t open_pos =
              std::min(pending_.find(reasoning_open_), pending_.find(kAltOpen));
          const std::size_t close_pos = pending_.find(reasoning_close_);
          if (close_pos != std::string_view::npos &&
              (open_pos == std::string_view::npos || close_pos < open_pos)) {
            if (close_pos > 0 &&
                !Emit(pending_.substr(0, close_pos), false))
              return false;
            pending_.erase(0, close_pos + reasoning_close_.size());
            continue;
          }
          if (open_pos != std::string_view::npos) {
            if (open_pos > 0 && !Emit(pending_.substr(0, open_pos), false))
              return false;
            const std::size_t oplen =
                (pending_.substr(open_pos).starts_with(kAltOpen) &&
                 !pending_.substr(open_pos).starts_with(reasoning_open_))
                    ? kAltOpen.size()
                    : reasoning_open_.size();
            pending_.erase(0, open_pos + oplen);
            state_ = State::kThinking;
            reasoning_start_ = false;
            return Push("", final);
          }
          break;
        }
      }
      if (raw_content_) {
        return StructuredContent();
      }
      const auto offset = pending_offset();
      const auto found = recognize_tools_
                             ? EarliestMarker(raw_, markers_, quotes_, offset)
                             : std::string_view::npos;
      const std::size_t marker =
          found == std::string::npos ? std::string::npos : found - offset;
      if (marker != std::string::npos) {
        const auto prose =
            recognize_tools_
                ? ContentBefore(raw_, offset, found, closers_, quotes_, tools_)
                : std::string_view(pending_).substr(0, marker);
        if (!prose.empty() && !Emit(prose, false)) {
          return false;
        }
        hidden_ = pending_.substr(marker);
        pending_.clear();
        tool_mode_ = true;
        return true;
      }

      std::size_t held =
          recognize_tools_
              ? std::min(std::max(HeldMarkerPrefix(raw_, raw_.size(), markers_,
                                                   quotes_),
                                  FramingHold(raw_, raw_.size(), offset,
                                              closers_, quotes_, tools_)),
                         pending_.size())
              : 0;
      if (watch_envelope_) {
        // Hold back a trailing partial opener/closer so a marker split
        // across pieces is never emitted as content.
        constexpr std::string_view kAltOpen = "<|channel|>thought";
        for (const std::string_view pat :
             {std::string_view(reasoning_open_), std::string_view(kAltOpen),
              std::string_view(reasoning_close_),
              std::string_view("<|tool_response>")}) {
          for (std::size_t len =
                   std::min(pending_.size(), pat.size() > 0 ? pat.size() - 1 : 0);
               len > 0; --len) {
            if (pat.starts_with(pending_.substr(pending_.size() - len))) {
              held = std::max(held, len);
              break;
            }
          }
        }
        held = std::min(held, pending_.size());
      }
      const std::size_t ready = pending_.size() - held;
      if (ready > 0 && !Emit(pending_.substr(0, ready), false)) {
        return false;
      }
      pending_.erase(0, ready);
      return true;
    }

    return true;
  }

  bool Finish(bool hide_tool_markup, std::string_view content = {},
              std::string_view reasoning = {}) {
    if (is_inkling_stream() || harmony_stream_) {
      pending_.clear();
      return true;
    }
    if (tool_mode_ && state_ == State::kThinking) {
      const auto tail = reasoning.substr(
          std::min(emitted_reasoning_bytes_, reasoning.size()));
      return (tail.empty() || Emit(tail, true)) &&
             (content.empty() || Emit(content, false));
    }
    if (tool_only_ && tool_mode_ && hide_tool_markup) {
      // The prefix was streamed before the first call. Preserve prose between
      // or after complete calls without exposing their markup or partial calls.
      const auto offset = std::min(emitted_content_bytes_, content.size());
      const auto tail = content.substr(offset);
      return tail.empty() || Emit(tail, false);
    }
    if (raw_content_ && !structured_started_ && hide_tool_markup) {
      pending_.clear();
      return true;
    }
    if (!tool_mode_) {
      if (!pending_.empty()) {
        // With tools declared, the closing tags the model repeats after a call
        // are markup; a client must never store them as assistant prose (#383).
        const auto offset = pending_offset();
        const auto text = recognize_tools_ && state_ == State::kContent
                              ? ContentBefore(raw_, offset, raw_.size(),
                                              closers_, quotes_, tools_)
                              : std::string_view(pending_);
        const bool is_reasoning = (state_ == State::kThinking);
        const bool emitted = Emit(text, is_reasoning);
        pending_.clear();
        if (!emitted) {
          return false;
        }
      }
      return true;
    }
    if (!hide_tool_markup && !hidden_.empty()) {
      return Emit(hidden_, false);
    }
    return true;
  }

  [[nodiscard]] std::string_view raw() const noexcept { return raw_; }
  [[nodiscard]] bool in_tools() const noexcept { return tool_mode_; }

  // `pending_` always holds a suffix of what the model generated, so the
  // context of a marker inside it is decided against the whole response.
  [[nodiscard]] std::size_t pending_offset() const noexcept {
    return raw_.size() - pending_.size();
  }

private:
  bool harmony_stream_{false};
  bool harmony_dialect_{false};
  bool watch_envelope_{false};
  enum class HarmonyChan { kNone, kAnalysis, kCommentary, kFinal };
  HarmonyChan harmony_chan_{HarmonyChan::kNone};
  bool harmony_in_body_{false};

  bool PushHarmony(bool final) {
    constexpr std::string_view kChan = "<|channel|>";
    constexpr std::string_view kMsg = "<|message|>";
    constexpr std::string_view kEnd = "<|end|>";
    constexpr std::string_view kCall = "<|call|>";
    constexpr std::string_view kRet = "<|return|>";
    constexpr std::string_view kStart = "<|start|>";
    auto is_prefix_of_any = [](std::string_view tail) {
      for (std::string_view tag : {"<|channel|>", "<|message|>", "<|end|>",
                                   "<|call|>", "<|return|>", "<|start|>"}) {
        if (tag.starts_with(tail) && tail.size() < tag.size())
          return true;
      }
      return false;
    };
    while (!pending_.empty()) {
      if (!harmony_in_body_) {
        // Strip <|start|>assistant or whitespace before <|channel|>
        while (!pending_.empty() &&
               std::isspace(static_cast<unsigned char>(pending_.front()))) {
          pending_.erase(0, 1);
        }
        if (pending_.starts_with("<|start|>assistant")) {
          pending_.erase(0, 18);
          continue;
        }
        if (pending_.starts_with(kEnd)) {
          pending_.erase(0, kEnd.size());
          continue;
        }
        if (pending_.starts_with(kCall)) {
          pending_.erase(0, kCall.size());
          continue;
        }
        if (pending_.starts_with(kRet)) {
          pending_.erase(0, kRet.size());
          continue;
        }
        if (!final && is_prefix_of_any(pending_))
          return true;
        const std::size_t ch = pending_.find(kChan);
        if (ch == std::string_view::npos) {
          if (!final && pending_.size() < 32)
            return true;
          pending_.clear();
          return true;
        }
        if (ch > 0)
          pending_.erase(0, ch);
        const std::size_t msg = pending_.find(kMsg);
        if (msg == std::string_view::npos) {
          return true;
        }
        const std::string_view hdr =
            std::string_view(pending_).substr(kChan.size(), msg - kChan.size());
        if (hdr.starts_with("analysis"))
          harmony_chan_ = HarmonyChan::kAnalysis;
        else if (hdr.starts_with("commentary"))
          harmony_chan_ = HarmonyChan::kCommentary;
        else if (hdr.starts_with("final"))
          harmony_chan_ = HarmonyChan::kFinal;
        else
          harmony_chan_ = HarmonyChan::kNone;
        pending_.erase(0, msg + kMsg.size());
        harmony_in_body_ = true;
        continue;
      }
      std::size_t stop_pos = std::string_view::npos;
      for (std::string_view term : {kEnd, kCall, kRet, kStart, kChan}) {
        const std::size_t p = pending_.find(term);
        if (p != std::string_view::npos &&
            (stop_pos == std::string_view::npos || p < stop_pos)) {
          stop_pos = p;
        }
      }
      if (stop_pos != std::string_view::npos) {
        const std::string_view chunk =
            std::string_view(pending_).substr(0, stop_pos);
        if (!chunk.empty()) {
          if (harmony_chan_ == HarmonyChan::kAnalysis &&
              !emit_piece_(chunk, true))
            return false;
          if (harmony_chan_ == HarmonyChan::kFinal &&
              !emit_piece_(chunk, false))
            return false;
        }
        pending_.erase(0, stop_pos);
        harmony_in_body_ = false;
        harmony_chan_ = HarmonyChan::kNone;
        continue;
      }
      // Hold back potential partial tag suffix
      std::size_t hold = 0;
      if (!final) {
        const std::size_t lt = pending_.rfind('<');
        if (lt != std::string_view::npos &&
            is_prefix_of_any(std::string_view(pending_).substr(lt))) {
          hold = pending_.size() - lt;
        }
      }
      const std::size_t emit_len = pending_.size() - hold;
      if (emit_len > 0) {
        const std::string_view chunk =
            std::string_view(pending_).substr(0, emit_len);
        if (harmony_chan_ == HarmonyChan::kAnalysis &&
            !emit_piece_(chunk, true))
          return false;
        if (harmony_chan_ == HarmonyChan::kFinal && !emit_piece_(chunk, false))
          return false;
        pending_.erase(0, emit_len);
      }
      if (hold > 0)
        return true;
    }
    return true;
  }

  [[nodiscard]] bool is_inkling_stream() const noexcept {
    return markers_.size() == 1 && markers_.front() == "<|message_model|>";
  }

  bool PushInkling(bool final) {
    static constexpr std::array<std::string_view, 6> kTags = {
        "<|message_model|>",
        "<|end_message|>",
        "<|content_model_end_sampling|>",
        "<|content_thinking|>",
        "<|content_text|>",
        "<|content_invoke_tool_json|>",
    };
    while (!pending_.empty()) {
      std::size_t best_pos = std::string::npos;
      std::size_t best_idx = 0;
      for (std::size_t i = 0; i < kTags.size(); ++i) {
        const std::size_t pos = pending_.find(kTags[i]);
        if (pos < best_pos) {
          best_pos = pos;
          best_idx = i;
        }
      }
      if (best_pos != std::string::npos) {
        if (best_pos > 0 &&
            (inkling_part_ != InklingPart::kNone || best_idx == 1 ||
             best_idx == 2) &&
            !Emit(std::string_view(pending_).substr(0, best_pos),
                  inkling_part_ == InklingPart::kThinking)) {
          return false;
        }
        if (best_idx == 5) {
          hidden_ = pending_.substr(best_pos);
          pending_.clear();
          tool_mode_ = true;
          return true;
        }
        if (best_idx == 3) {
          inkling_part_ = InklingPart::kThinking;
        } else if (best_idx == 4) {
          inkling_part_ = InklingPart::kText;
        } else {
          inkling_part_ = InklingPart::kNone;
        }
        pending_.erase(0, best_pos + kTags[best_idx].size());
        continue;
      }
      if (inkling_part_ == InklingPart::kNone && !final) {
        break;
      }
      std::size_t hold = 0;
      if (!final) {
        const std::size_t lt = pending_.rfind('<');
        if (lt != std::string::npos) {
          const std::string_view tail = std::string_view(pending_).substr(lt);
          for (const auto tag : kTags) {
            if (tag.starts_with(tail)) {
              hold = tail.size();
              break;
            }
          }
        }
      }
      const std::size_t ready = pending_.size() - hold;
      if (ready > 0 && !Emit(std::string_view(pending_).substr(0, ready),
                             inkling_part_ == InklingPart::kThinking)) {
        return false;
      }
      pending_.erase(0, ready);
      break;
    }
    return true;
  }

  bool Emit(std::string_view piece, bool reasoning) {
    // Gemma sometimes samples the Unicode byte-map chars U+010A (Ċ)
    // and U+0120 (Ġ) where the byte pieces for '\n' / ' ' belong
    // (long-context degradation: outputs arrive with literal ĊĊ
    // before headings instead of blank lines). Render them back to the
    // whitespace they were sampled in place of. Byte accounting stays
    // in raw-piece bytes so Finish() tail slicing remains aligned.
    if (watch_envelope_ &&
        (piece.find(std::string_view("\xC4\x8A", 2)) !=
             std::string_view::npos ||
         piece.find(std::string_view("\xC4\xA0", 2)) !=
             std::string_view::npos)) {
      std::string clean;
      clean.reserve(piece.size());
      for (std::size_t i = 0; i < piece.size();) {
        const auto b0 = static_cast<unsigned char>(piece[i]);
        const auto b1 = i + 1 < piece.size()
                            ? static_cast<unsigned char>(piece[i + 1])
                            : 0;
        if (b0 == 0xC4 && b1 == 0x8A) {
          clean += '\n';
          i += 2;
        } else if (b0 == 0xC4 && b1 == 0xA0) {
          clean += ' ';
          i += 2;
        } else {
          clean += piece[i++];
        }
      }
      if (!emit_piece_(clean, reasoning))
        return false;
    } else if (!emit_piece_(piece, reasoning)) {
      return false;
    }
    if (reasoning)
      emitted_reasoning_bytes_ += piece.size();
    return true;
  }

  bool StructuredContent() {
    if (tool_only_) {
      const auto offset = pending_offset();
      const auto found = EarliestMarker(raw_, markers_, quotes_, offset);
      const auto start =
          found == std::string::npos ? std::string::npos : found - offset;
      if (start != std::string::npos) {
        const auto prose =
            ContentBefore(raw_, offset, found, closers_, quotes_, tools_);
        if (!prose.empty() && !Emit(prose, false)) {
          return false;
        }
        emitted_content_bytes_ += prose.size();
        hidden_ = pending_.substr(start);
        pending_.clear();
        tool_mode_ = true;
        return true;
      }
      const auto held = std::min(
          std::max(HeldMarkerPrefix(raw_, raw_.size(), markers_, quotes_),
                   FramingHold(raw_, raw_.size(), offset, closers_, quotes_,
                               tools_)),
          pending_.size());
      const auto ready = pending_.size() - held;
      if (ready) {
        const auto text = ContentBefore(raw_, offset, offset + ready, closers_,
                                        quotes_, tools_);
        if (!text.empty() && !Emit(text, false)) {
          return false;
        }
        emitted_content_bytes_ += text.size();
      }
      pending_.erase(0, ready);
      return true;
    }
    if (!structured_started_) {
      const auto content = Trim(pending_);
      if (content.empty() || (ToolMarkerPrefix(content, markers_) &&
                              EarliestMarker(content, markers_, quotes_) != 0))
        return true;
      structured_started_ = true;
      if (EarliestMarker(content, markers_, quotes_) == 0) {
        tool_mode_ = true;
        hidden_ = std::exchange(pending_, {});
        return true;
      }
    }
    auto text = std::exchange(pending_, {});
    return text.empty() || Emit(text, false);
  }
  enum class State : std::uint8_t {
    kInitial,
    kThinking,
    kContent,
  };

  EmitCallback emit_piece_;
  bool structured_started_{false};
  core::Utf8Decoder decoder_;
  std::string raw_;
  std::string pending_;
  std::string hidden_;
  State state_{State::kInitial};
  bool tool_mode_{false};
  bool raw_content_{false};
  bool tool_only_{false};
  bool recognize_tools_{false};
  ToolMarkerSet markers_;
  QuoteTracker quotes_;
  ToolCloserSet closers_;
  std::span<const tokenization::ChatTool> tools_;
  std::string reasoning_open_;
  std::string reasoning_close_;
  std::size_t emitted_content_bytes_{0};
  std::size_t emitted_reasoning_bytes_{0};
  bool trim_reasoning_separator_{false};
  bool reasoning_start_{false};
  enum class InklingPart : std::uint8_t { kNone, kThinking, kText };
  InklingPart inkling_part_{InklingPart::kNone};
};

class StreamingToolCalls {
public:
  using Emit = std::function<bool(const ToolDelta&)>;
  explicit StreamingToolCalls(Emit emit) : emit_(std::move(emit)) {}

  bool Update(const std::vector<ParsedToolCall>& calls) {
    for (std::size_t index = 0; index < calls.size(); ++index) {
      const auto& call = calls[index];
      const auto arguments =
          call.partial_arguments.value_or(ArgumentsJson(call.arguments));
      const bool added = index == calls_.size();
      if (added)
        calls_.push_back({call.id, call.name, {}, false});
      auto& previous = calls_[index];
      if (previous.name != call.name ||
          !arguments.starts_with(previous.arguments)) {
        // A still-unfinished quotation or value can make a partial parse
        // temporarily disappear. Only the final parse may accept the turn.
        continue;
      }
      const bool complete = !call.partial_arguments.has_value();
      const auto delta = arguments.substr(previous.arguments.size());
      if (added || !delta.empty() || (complete && !previous.complete)) {
        if (!emit_({index, added ? previous.id : "", added ? previous.name : "",
                    delta, complete}))
          return false;
      }
      previous.arguments = arguments;
      previous.complete = complete;
    }
    return true;
  }

  bool Finish(const std::vector<ParsedToolCall>& calls, bool interrupted) {
    if (!Update(calls))
      return false;
    for (std::size_t index = 0; index < calls_.size(); ++index) {
      const auto& sent = calls_[index];
      if (index >= calls.size()) {
        if (interrupted && !sent.complete)
          continue;
      } else if (sent.name == calls[index].name &&
                 sent.arguments == ArgumentsJson(calls[index].arguments) &&
                 sent.complete) {
        continue;
      }
      throw std::runtime_error("streamed tool call did not complete safely");
    }
    return true;
  }

private:
  struct Call {
    std::string id;
    std::string name;
    std::string arguments;
    bool complete;
  };
  Emit emit_;
  std::vector<Call> calls_;
};

ParsedGeneration StreamingGeneration(
    const StreamingTextFilter& filter, const ChatRequest& chat,
    TextGenerationBackend::InitialOutputState initial, ToolMarkerSet markers,
    ToolCloserSet closers, QuoteTracker& quotes, bool enforce_required,
    bool partial = false);

}  // namespace mbufo::server::chat_internal

#endif  // MBUFO_SERVER_CHAT_STREAMING_HPP_
