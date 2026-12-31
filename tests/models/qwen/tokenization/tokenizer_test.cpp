#include "src/models/qwen/tokenizer.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/control_tokens.hpp"

using mbufo::tokenization::kEndOfText;
using mbufo::tokenization::kImagePad;
using mbufo::tokenization::kImEnd;
using mbufo::tokenization::kImStart;

namespace {

void Expect(bool condition, std::string_view msg) {
  if (!condition) {
    std::cerr << "Assertion failed: " << msg << "\n";
    std::exit(1);
  }
}

// Simple in-memory GGUF builder for tokenizer tests
class GgufTokenizerBuilder {
public:
  GgufTokenizerBuilder() {
    const char magic[4] = {'G', 'G', 'U', 'F'};
    AppendBytes(magic, 4);
    AppendPod(static_cast<std::uint32_t>(3));
    tensor_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
    metadata_count_pos_ = buffer_.size();
    AppendPod(static_cast<std::uint64_t>(0));
  }

  void AddMetadataString(std::string_view key, std::string_view val) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(mbufo::core::GgufValueType::kString));
    AppendString(val);
    metadata_count_++;
  }

  void AddMetadataUint32(std::string_view key, std::uint32_t val) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(mbufo::core::GgufValueType::kUint32));
    AppendPod(val);
    metadata_count_++;
  }

  void AddMetadataStringArray(std::string_view key,
                              const std::vector<std::string>& arr) {
    AppendString(key);
    AppendPod(static_cast<std::uint32_t>(mbufo::core::GgufValueType::kArray));
    AppendPod(static_cast<std::uint32_t>(mbufo::core::GgufValueType::kString));
    AppendPod(static_cast<std::uint64_t>(arr.size()));
    for (const auto& s : arr) {
      AppendString(s);
    }
    metadata_count_++;
  }

  std::vector<std::uint8_t> Build() {
    std::memcpy(buffer_.data() + metadata_count_pos_, &metadata_count_,
                sizeof(metadata_count_));
    // Align to 32
    std::size_t rem = buffer_.size() % 32;
    if (rem != 0) {
      buffer_.resize(buffer_.size() + (32 - rem), 0);
    }
    return buffer_;
  }

private:
  void AppendBytes(const void* data, std::size_t len) {
    const auto* p = static_cast<const std::uint8_t*>(data);
    buffer_.insert(buffer_.end(), p, p + len);
  }

  template<typename T>
  void AppendPod(T val) {
    AppendBytes(&val, sizeof(T));
  }

  void AppendString(std::string_view s) {
    std::uint64_t len = s.size();
    AppendPod(len);
    AppendBytes(s.data(), len);
  }

  std::vector<std::uint8_t> buffer_;
  std::size_t tensor_count_pos_{0};
  std::size_t metadata_count_pos_{0};
  std::uint64_t metadata_count_{0};
};

void TestDirectVocabularyTokenizer() {
  std::vector<std::string> tokens = {
      std::string(kEndOfText),  // 0
      std::string(kImStart),    // 1
      std::string(kImEnd),      // 2
      "H",
      "e",
      "l",
      "o",
      "W",
      "r",
      "d",
      " ",  // 3..10
      "He",
      "ll",
      "llo",
      "Hello",
      "World"  // 11..15
  };

  std::vector<std::string> merges = {
      "H e",     // -> He (11)
      "l l",     // -> ll (12)
      "ll o",    // -> llo (13)
      "He llo",  // -> Hello (14)
      "W o",    "r d", "Wo r", "Wor d", "W orld",
  };

  std::unordered_map<std::string, mbufo::tokenization::TokenId> specials = {
      {std::string(kEndOfText), 0},
      {std::string(kImStart), 1},
      {std::string(kImEnd), 2},
  };

  std::string err;
  auto tok = mbufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      tokens, merges, specials, &err);
  Expect(tok != nullptr, "CreateFromVocabulary succeeds: " + err);
  Expect(tok->GetVocabSize() == tokens.size(), "Vocab size matches");

  // Test special token recognition
  Expect(tok->IsSpecialToken(0), "Token 0 is special");
  Expect(tok->IsSpecialToken(1), "Token 1 is special");
  Expect(tok->IsSpecialToken(2), "Token 2 is special");
  Expect(!tok->IsSpecialToken(3), "Token 3 is not special");

  // Encode with special tokens
  mbufo::tokenization::TokenizerOptions opts;
  opts.parse_special_tokens = true;

  auto encoded = tok->Encode("<|im_start|>Hello World<|im_end|>", opts);
  Expect(!encoded.empty(), "Encoded not empty");
  Expect(encoded.front() == 1, "First token is <|im_start|>");
  Expect(encoded.back() == 2, "Last token is <|im_end|>");

  // Decode back
  auto decoded = tok->Decode(encoded);
  Expect(decoded == "<|im_start|>Hello World<|im_end|>",
         "Decoded text matches original");
}

void TestGgufTokenizerLoading() {
  GgufTokenizerBuilder builder;
  builder.AddMetadataString("tokenizer.ggml.model", "gpt2");
  builder.AddMetadataString("tokenizer.ggml.pre", "qwen35");
  builder.AddMetadataUint32("tokenizer.ggml.eos_token_id", 151645U);
  builder.AddMetadataUint32("tokenizer.ggml.padding_token_id", 151643U);

  std::vector<std::string> vocab;
  vocab.reserve(256 + 10);
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back("th");
  vocab.emplace_back("the");
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  const auto tool_call_start =
      static_cast<mbufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("<tool_call>");
  const auto tool_call_end =
      static_cast<mbufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("</tool_call>");
  const auto tool_response_start =
      static_cast<mbufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("<tool_response>");
  const auto tool_response_end =
      static_cast<mbufo::tokenization::TokenId>(vocab.size());
  vocab.emplace_back("</tool_response>");

  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataStringArray("tokenizer.ggml.merges", {"t h", "th e"});

  auto binary = builder.Build();

  std::string err;
  auto reader =
      mbufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &err);
  Expect(reader != nullptr, "Reader open succeeds: " + err);

  auto tok = mbufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &err);
  Expect(tok != nullptr, "Tokenizer created from GGUF: " + err);
  Expect(tok->GetEosTokenId() == 151645U, "EOS token ID matches");
  Expect(tok->GetPadTokenId() == 151643U, "PAD token ID matches");

  // Encode "the"
  auto encoded = tok->Encode("the");
  Expect(!encoded.empty(), "Encoded 'the' is not empty");
  auto decoded = tok->Decode(encoded);
  Expect(decoded == "the", "Roundtrip decoding of 'the' matches");

  encoded = tok->Encode("<tool_call>x</tool_call>");
  Expect(encoded.size() == 3 && encoded.front() == tool_call_start &&
             encoded.back() == tool_call_end,
         "Qwen tool-call markers are parsed as special tokens");
  encoded = tok->Encode("<tool_response>x</tool_response>");
  Expect(encoded.size() == 3 && encoded.front() == tool_response_start &&
             encoded.back() == tool_response_end,
         "Qwen tool-response markers are parsed as special tokens");

  // Independent short encodes provide exact token IDs at known regex
  // boundaries. Exercise repetition, memo saturation and unbounded pieces.
  std::string paragraph;
  std::vector<mbufo::tokenization::TokenId> expected;
  for (std::size_t i = 0; i < 768; ++i) {
    const auto line =
        (i % 3 == 0 ? std::string("the the e\u0301")
         : i % 3 == 1
             ? std::string(i % 150 + 2, 't')
             : "the " + std::string{static_cast<char>('a' + i % 26),
                                    static_cast<char>('a' + i / 26 % 26)}) +
        "\n";
    paragraph += line;
    const auto part = tok->Encode(line);
    expected.insert(expected.end(), part.begin(), part.end());
  }
  Expect(tok->Encode(paragraph) == expected,
         "long normalized spans preserve exact per-piece BPE tokens");
  Expect(tok->Encode(paragraph) == expected,
         "BPE memo does not retain request state");
}

void TestStopTokensFollowVocabulary() {
  const std::vector<std::string> vocab{
      "text", std::string(kEndOfText), std::string(kImStart),
      std::string(kImEnd), std::string(kImagePad)};
  const std::unordered_map<std::string, mbufo::tokenization::TokenId> specials{
      {std::string(kEndOfText), 1},
      {std::string(kImStart), 2},
      {std::string(kImEnd), 3},
      {std::string(kImagePad), 4}};
  auto direct = mbufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials);
  Expect(direct && direct->IsStopToken(1) && direct->IsStopToken(3),
         "direct vocabulary derives both generation terminators");
  Expect(!direct->IsStopToken(0) && !direct->IsStopToken(4) &&
             !direct->IsStopToken(151643) && !direct->IsStopToken(248044) &&
             !direct->IsStopToken(248046) &&
             !direct->IsStopToken(mbufo::tokenization::kInvalidTokenId),
         "ordinary, image and foreign-vocabulary IDs do not end generation");

  GgufTokenizerBuilder builder;
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataUint32("tokenizer.ggml.eos_token_id", 3);
  builder.AddMetadataUint32("tokenizer.ggml.padding_token_id", 4);
  auto bytes = builder.Build();
  auto reader = mbufo::core::GgufReader::OpenMemory(bytes.data(), bytes.size());
  Expect(reader != nullptr, "stop-token GGUF opens");
  auto gguf = mbufo::tokenization::QwenTokenizer::CreateFromGguf(*reader);
  Expect(gguf && gguf->IsStopToken(1) && gguf->IsStopToken(3) &&
             !gguf->IsStopToken(gguf->GetPadTokenId()),
         "GGUF padding is not a generation terminator");
}

void TestUnicodeContractionBoundary() {
  GgufTokenizerBuilder builder;
  builder.AddMetadataString("tokenizer.ggml.model", "gpt2");
  builder.AddMetadataString("tokenizer.ggml.pre", "qwen35");
  // Byte-level spellings for U+017F, with a merge across the boundary that
  // the official case-insensitive 's contraction must prevent.
  builder.AddMetadataStringArray("tokenizer.ggml.tokens",
                                 {"'", "Å", "¿", "a", "Å¿", "Å¿a"});
  builder.AddMetadataStringArray("tokenizer.ggml.merges", {"Å ¿", "Å¿ a"});
  auto binary = builder.Build();
  std::string error;
  auto reader =
      mbufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, error);
  auto tokenizer =
      mbufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  Expect(tokenizer != nullptr, error);
  Expect(tokenizer->Encode("'ſa") ==
             std::vector<mbufo::tokenization::TokenId>({0, 4, 3}),
         "Unicode contraction prevents a merge into the following word");
}

std::vector<std::string> EncodePieces(
    std::string_view architecture, std::string_view pre,
    const std::vector<std::string>& vocab,
    const std::vector<std::string>& merges, std::string_view text) {
  GgufTokenizerBuilder builder;
  builder.AddMetadataString("general.architecture", architecture);
  if (!pre.empty())
    builder.AddMetadataString("tokenizer.ggml.pre", pre);
  builder.AddMetadataStringArray("tokenizer.ggml.tokens", vocab);
  builder.AddMetadataStringArray("tokenizer.ggml.merges", merges);
  auto binary = builder.Build();
  std::string error;
  auto reader =
      mbufo::core::GgufReader::OpenMemory(binary.data(), binary.size(), &error);
  Expect(reader != nullptr, error);
  auto tokenizer =
      mbufo::tokenization::QwenTokenizer::CreateFromGguf(*reader, &error);
  Expect(tokenizer != nullptr, error);
  std::vector<std::string> pieces;
  for (const auto id : tokenizer->Encode(text))
    pieces.push_back(vocab.at(id));
  return pieces;
}

// Digits group in threes from the left even when a merge across the group
// boundary ranks first, and a contraction stays with its word.
void TestO200kSplit() {
  using Pieces = std::vector<std::string>;
  const Pieces vocab{"1", "2", "3", "4",  "a",  "s",  "'",
                     "B", "34", "12", "123", "'s", "a's"};
  const Pieces merges{"3 4", "1 2", "12 3", "' s", "a 's"};
  for (const std::string_view pre : {"gpt-4o", "llama4", "inkling2"}) {
    Expect(EncodePieces("gpt-oss", pre, vocab, merges, "1234") ==
               Pieces({"123", "4"}),
           "o200k splits numbers into groups of three");
    Expect(EncodePieces("gpt-oss", pre, vocab, merges, "a's") ==
               Pieces({"a's"}),
           "o200k keeps a contraction with its word");
    Expect(EncodePieces("gpt-oss", pre, vocab, merges, "aB's") ==
               Pieces({"a", "B", "'s"}),
           "o200k starts a new word at an upper-case letter");
  }
}

void TestGemma4Whitespace() {
  using Pieces = std::vector<std::string>;
  const std::string mark = "\xe2\x96\x81";
  const Pieces vocab{"a",    " ",      mark,     mark + mark, mark + "a",
                     "\n",  "\n\n", "\t",    "\xc4\x89", "<0xF0>",
                     "<0xA0>", "<0xAE>", "<0xB7>"};
  const Pieces merges{mark + " " + mark, mark + " a"};
  const auto encode = [&](std::string_view text) {
    return EncodePieces("gemma4", "", vocab, merges, text);
  };
  Expect(encode("a  a") == Pieces({"a", mark + mark, "a"}),
         "a run of spaces merges into one token");
  Expect(encode("a\n\na") == Pieces({"a", "\n\n", "a"}),
         "a run of newlines is one token");
  Expect(encode("\t") == Pieces({"\t"}),
         "a tab is not spelled with its GPT-2 stand-in letter");
  Expect(encode("\xf0\xa0\xae\xb7") ==
             Pieces({"<0xF0>", "<0xA0>", "<0xAE>", "<0xB7>"}),
         "characters outside the vocabulary fall back to byte tokens");
}

void TestLagunaSplitsCrLf() {
  using Pieces = std::vector<std::string>;
  // GPT-2 spellings of "\r" and "\n".
  const Pieces vocab{"\xc4\x8d", "\xc4\x8a", "\xc4\x8d\xc4\x8a"};
  Expect(EncodePieces("laguna", "laguna", vocab, {vocab[0] + " " + vocab[1]},
                      "\r\n") == Pieces({vocab[0], vocab[1]}),
         "no Laguna piece crosses into a newline run");
}

void TestEmptyAndSpecialEdgeCases() {
  std::vector<std::string> tokens = {std::string(kEndOfText), "a", "b", "c"};
  std::vector<std::string> merges = {};
  std::string err;
  auto tok = mbufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      tokens, merges, {{std::string(kEndOfText), 0}}, &err);
  Expect(tok != nullptr, "Tokenizer initialized");

  mbufo::tokenization::TokenizerOptions opts;
  opts.add_bos = false;
  opts.add_eos = false;
  auto empty_encoded = tok->Encode("", opts);
  Expect(empty_encoded.empty(), "Empty input encodes to empty vector");

  auto empty_decoded = tok->Decode({});
  Expect(empty_decoded.empty(), "Empty vector decodes to empty string");
}

void TestCorpusConformance() {
  std::vector<std::string> vocab;
  vocab.reserve(256 + 20);
  for (int i = 0; i < 256; ++i) {
    vocab.emplace_back(1, static_cast<char>(i));
  }
  vocab.emplace_back(kImStart);
  vocab.emplace_back(kImEnd);
  vocab.emplace_back(kEndOfText);
  vocab.emplace_back("<think>");
  vocab.emplace_back("</think>");

  std::unordered_map<std::string, mbufo::tokenization::TokenId> specials = {
      {std::string(kImStart), 256},
      {std::string(kImEnd), 257},
      {std::string(kEndOfText), 258},
      {"<think>", 259},
      {"</think>", 260},
  };

  std::string err;
  auto tok = mbufo::tokenization::QwenTokenizer::CreateFromVocabulary(
      vocab, {}, specials, &err);
  Expect(tok != nullptr, "Tokenizer initialized for corpus conformance");

  const std::vector<std::string> test_strings = {
      "",
      "Hello, world! Welcome to Strix Halo.",
      "  Leading spaces\n\nDouble newline\tTab\r\nCRLF",
      "你好世界！ Привет мир! Γειά σου κόσμε! مرحبا بالعالم! 🚀✨🔥",
      "<|im_start|>system\nYou are a helpful assistant.<|im_end|>",
      "<think>\nLet's analyze the hardware "
      "architecture.\n</think><|endoftext|>",
      "template <typename T>\nconstexpr T Square(T x) noexcept {\n  return x "
      "* "
      "x;\n}\n",
      "3.1415926535 0xDEADBEEF 128*1024=131072",
  };

  mbufo::tokenization::TokenizerOptions opts;
  opts.parse_special_tokens = true;

  for (const auto& text : test_strings) {
    auto encoded = tok->Encode(text, opts);
    auto decoded = tok->Decode(encoded);
    Expect(decoded == text, "Corpus roundtrip matches exactly: " + text);
  }
}

}  // namespace

int main() {
  std::cout << "Running QwenTokenizer unit tests...\n";
  TestDirectVocabularyTokenizer();
  TestGgufTokenizerLoading();
  TestStopTokensFollowVocabulary();
  TestUnicodeContractionBoundary();
  TestO200kSplit();
  TestGemma4Whitespace();
  TestLagunaSplitsCrLf();
  TestEmptyAndSpecialEdgeCases();
  TestCorpusConformance();
  std::cout << "All QwenTokenizer tests passed successfully!\n";
  return 0;
}
