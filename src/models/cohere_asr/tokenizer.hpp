#ifndef MBUFO_MODELS_COHERE_ASR_TOKENIZER_HPP_
#define MBUFO_MODELS_COHERE_ASR_TOKENIZER_HPP_

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace mbufo::models::cohere_asr {

/// Ids to text for the SentencePiece-style BPE vocabulary of tokenizer.json.
/// Transcription never turns text into ids: the prompt is special tokens only.
class Tokenizer {
public:
  [[nodiscard]] bool Open(const std::string& path, std::string* error);
  /// Id of a special token such as "<|en|>"; -1 when there is none.
  [[nodiscard]] int Special(std::string_view token) const;
  /// UTF-8 without special tokens and outer spaces. A character whose bytes
  /// are not complete yet stays incomplete at the end.
  [[nodiscard]] std::string Decode(std::span<const std::uint32_t> ids) const;

private:
  std::vector<std::string> pieces_;  ///< by id; empty for special tokens
  std::unordered_map<std::string, int> special_;
};

/// True for text written mostly in Chinese characters or kana, whose chunks
/// are joined without a space.
[[nodiscard]] bool IsChineseOrJapanese(std::string_view utf8);

}  // namespace mbufo::models::cohere_asr

#endif  // MBUFO_MODELS_COHERE_ASR_TOKENIZER_HPP_