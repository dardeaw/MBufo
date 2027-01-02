#include "src/models/cohere_asr/tokenizer.hpp"

#include <exception>
#include <fstream>
#include <iterator>

#include "src/core/json.hpp"

namespace mbufo::models::cohere_asr {

bool Tokenizer::Open(const std::string& path, std::string* error) {
  const auto fail = [&](const std::string& why) {
    if (error != nullptr)
      *error = path + ": " + why;
    return false;
  };
  std::ifstream file(path, std::ios::binary);
  if (!file)
    return fail("cannot open");
  const std::string text{std::istreambuf_iterator<char>(file), {}};
  pieces_.clear();
  special_.clear();
  try {
    const json::Value root = json::parse(text);
    const json::Value* model = root.find("model");
    const json::Value* vocab =
        model == nullptr ? nullptr : model->find("vocab");
    const json::Value* added = root.find("added_tokens");
    if (vocab == nullptr || !vocab->is_object() || added == nullptr ||
        !added->is_array())
      return fail("no vocabulary");
    const auto& entries = vocab->members();
    pieces_.resize(entries.size());
    for (const auto& [piece, value] : entries) {
      const std::size_t id = value.as_size();
      if (id >= pieces_.size())
        return fail("token id out of range");
      std::string& out = pieces_[id];
      if (piece.size() == 6 && piece.starts_with("<0x") && piece[5] == '>') {
        out = std::string(1, char(std::stoi(piece.substr(3, 2), nullptr, 16)));
        continue;
      }
      constexpr std::string_view kSpace = "\xE2\x96\x81";
      for (std::size_t i = 0; i < piece.size();) {
        if (std::string_view(piece).substr(i).starts_with(kSpace)) {
          out += ' ';
          i += kSpace.size();
        } else {
          out += piece[i++];
        }
      }
    }
    for (const json::Value& token : added->items()) {
      const std::size_t id = token.find("id")->as_size();
      if (id >= pieces_.size())
        return fail("token id out of range");
      pieces_[id].clear();
      special_[token.member_str("content")] = int(id);
    }
  } catch (const std::exception& e) {
    return fail(e.what());
  }
  return true;
}

int Tokenizer::Special(std::string_view token) const {
  const auto it = special_.find(std::string(token));
  return it == special_.end() ? -1 : it->second;
}

std::string Tokenizer::Decode(std::span<const std::uint32_t> ids) const {
  std::string text;
  for (const std::uint32_t id : ids)
    if (id < pieces_.size())
      text += pieces_[id];
  const std::size_t first = text.find_first_not_of(" \n\t");
  if (first == std::string::npos)
    return {};
  return text.substr(first, text.find_last_not_of(" \n\t") - first + 1);
}

bool IsChineseOrJapanese(std::string_view text) {
  std::size_t east = 0, letters = 0;
  for (std::size_t i = 0; i < text.size();) {
    const auto lead = static_cast<unsigned char>(text[i]);
    const std::size_t n = lead < 0x80   ? 1
                          : lead < 0xE0 ? 2
                          : lead < 0xF0 ? 3
                                        : 4;
    if (i + n > text.size())
      break;
    std::uint32_t c = n == 1 ? lead : lead & (0x7FU >> n);
    for (std::size_t k = 1; k < n; ++k)
      c = (c << 6) | (static_cast<unsigned char>(text[i + k]) & 0x3F);
    i += n;
    const bool cjk =
        (c >= 0x3040 && c <= 0x30FF) || (c >= 0x31F0 && c <= 0x31FF) ||
        (c >= 0x3400 && c <= 0x4DBF) || (c >= 0x4E00 && c <= 0x9FFF) ||
        (c >= 0xF900 && c <= 0xFAFF) || (c >= 0xFF66 && c <= 0xFF9F) ||
        (c >= 0x20000 && c <= 0x2FA1F);
    const bool letter = ((c | 0x20) >= 'a' && (c | 0x20) <= 'z') ||
                        (c >= 0xC0 && c < 0x2000) ||
                        (c >= 0xAC00 && c <= 0xD7A3);
    east += cjk;
    letters += cjk || letter;
  }
  return 2 * east > letters;
}

}  // namespace mbufo::models::cohere_asr