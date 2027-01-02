// The host side of Cohere Transcribe 2: dither, features, chunks, tokenizer.
#undef NDEBUG
#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "src/models/cohere_asr/features.hpp"
#include "src/models/cohere_asr/tokenizer.hpp"

namespace {
using namespace mbufo::models::cohere_asr;

bool Near(float a, double b) {
  return std::fabs(a - b) < 2e-5;
}

// Values of torch 2.13 on the CPU; 40 is no multiple of 16.
void TestNoise() {
  const std::vector<float> a = TorchRandn(16, 0), b = TorchRandn(40, 400);
  assert(a.size() == 16 && b.size() == 40);
  assert(Near(a[0], -1.12584) && Near(a[1], -1.15236) && Near(a[7], -2.11522));
  assert(Near(a[8], 0.32227) && Near(a[15], -0.24728));
  assert(Near(b[0], 0.61652) && Near(b[1], -1.18979) && Near(b[7], 0.46425));
  assert(Near(b[8], -0.22964) && Near(b[39], -0.02129));
}

void TestFeatures() {
  std::vector<float> tone(16000);
  for (std::size_t i = 0; i < tone.size(); ++i)
    tone[i] = 0.3F * std::sin(float(i) * 0.05F * (1.0F + float(i) / 16000.0F));
  const auto f = ComputeFeatures(tone);
  assert(f.frames == 100 && f.values.size() == 128 * 100);
  for (std::size_t m = 0; m < 128; ++m) {
    double mean = 0, square = 0;
    for (std::size_t t = 0; t < 100; ++t)
      mean += f.values[m * 100 + t] / 100.0;
    for (std::size_t t = 0; t < 100; ++t)
      square += std::pow(f.values[m * 100 + t] - mean, 2) / 99.0;
    assert(std::fabs(mean) < 1e-4 && std::fabs(square - 1.0) < 1e-2);
  }
  assert(ComputeFeatures(tone).values == f.values);  // the dither is fixed
  assert(ComputeFeatures(std::span(tone).first(300)).frames == 0);
}

void TestChunks() {
  constexpr std::size_t kSecond = 16000;
  std::vector<float> wave(80 * kSecond, 0.5F);
  assert(SplitAudio(std::span(wave).first(35 * kSecond)).size() == 1);
  // A pause in the last 5 s of the first chunk is where it ends.
  std::fill_n(wave.begin() + 32 * kSecond, 1600, 0.0F);
  const auto chunks = SplitAudio(wave);
  assert(chunks.size() == 3 && chunks[0].samples == 32 * kSecond);
  std::size_t at = 0;
  for (const auto& c : chunks) {
    assert(c.offset == at && c.samples > 0 && c.samples <= 35 * kSecond);
    at += c.samples;
  }
  assert(at == wave.size());
}

void TestTokenizer() {
  const auto path =
      std::filesystem::temp_directory_path() / "mbufo_cohere_asr_test.json";
  const auto open = [&](const std::string& text, Tokenizer* t) {
    std::ofstream(path, std::ios::binary) << text;
    std::string error;
    const bool ok = t->Open(path.string(), &error);
    assert(ok == error.empty());
    return ok;
  };
  Tokenizer t;
  assert(open(R"({"model":{"vocab":{"<|en|>":0,"\u2581he":1,"llo":2,
      "<0xC3>":3,"<0xA9>":4,"\u2581":5}},
      "added_tokens":[{"id":0,"content":"<|en|>"}]})",
              &t));
  assert(t.Special("<|en|>") == 0 && t.Special("<|xx|>") == -1);
  const std::vector<std::uint32_t> ids{0, 1, 2, 1, 3, 4, 5, 99};
  assert(t.Decode(ids) == "hello he\xC3\xA9");
  assert(t.Decode(std::vector<std::uint32_t>{5, 0}).empty());
  assert(!open("{", &t) && !open("{}", &t));
  assert(!open(R"({"model":{"vocab":{"a":7}},"added_tokens":[]})", &t));
  std::filesystem::remove(path);
  std::string error;
  assert(!t.Open(path.string(), &error));
}

void TestScript() {
  assert(IsChineseOrJapanese("\xE4\xBD\xA0\xE5\xA5\xBD\xE5\x97\x8E MP3"));
  assert(IsChineseOrJapanese("\xE3\x81\x93\xE3\x82\x93"));
  assert(!IsChineseOrJapanese("\xEC\x95\x88\xEB\x85\x95"));  // Korean
  assert(!IsChineseOrJapanese("hello \xE4\xBD\xA0"));
  assert(!IsChineseOrJapanese("") && !IsChineseOrJapanese("12 \xE4"));
}
}  // namespace

int main() {
  TestNoise();
  TestFeatures();
  TestChunks();
  TestTokenizer();
  TestScript();
  std::cout << "COHERE_ASR_TESTS_PASS\n";
  return 0;
}
