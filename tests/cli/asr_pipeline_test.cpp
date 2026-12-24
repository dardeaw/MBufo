// The flow shared by the ASR engines, driven by a recording engine.
#undef NDEBUG
#include "src/cli/serve/asr_pipeline.hpp"

#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {
using mbufo::server::AsrPipeline;

// Splits every 1600 samples; chunk n says "w<n>".
class FakeEngine final : public AsrPipeline {
public:
  std::string log;
  std::string fail_at;
  std::string separator{" "};

protected:
  bool Stage(const std::string& stage, std::string* error) {
    log += stage + " ";
    if (stage != fail_at)
      return true;
    *error = stage + " failed";
    return false;
  }
  bool Begin(const Request&, std::span<const float>,
             std::string* error) override {
    chunk_ = 0;
    return Stage("begin", error);
  }
  std::vector<Chunk> Split(std::span<const float> wave) const override {
    std::vector<Chunk> chunks;
    for (std::size_t off = 0; off < wave.size(); off += 1600)
      chunks.push_back({off, std::min<std::size_t>(1600, wave.size() - off)});
    return chunks;
  }
  std::size_t MinimumSamples(std::size_t) const override { return 1600; }
  std::string_view Separator() const override { return separator; }
  bool EncodeAudio(const Features& features, Embeddings* audio,
                   std::string* error) override {
    assert(features.frames == 10);  // short chunks are padded
    audio->tokens = 3;
    return Stage("encode", error);
  }
  bool DecodeText(const Request&, const Embeddings& audio,
                  const CancellationCheck&, const Publish& publish,
                  ChunkText* out, std::string* error) override {
    out->text = "w" + std::to_string(chunk_);
    out->raw = "<" + out->text + ">";
    out->ids = {std::uint32_t(chunk_)};
    out->language = "en";
    out->audio_tokens = audio.tokens;
    ++chunk_;
    if (!publish("w")) {
      *error = "cancelled";
      return false;
    }
    return Stage("decode", error);
  }

private:
  int chunk_{0};
};
}  // namespace

int main() {
  const std::vector<float> audio(1600 + 100, 0.1F);
  FakeEngine engine;
  AsrPipeline::Request request;
  request.pcm16k = audio;
  AsrPipeline::Result result;
  std::string error;

  std::vector<std::string> live;
  request.on_text = [&](std::string_view text) {
    live.emplace_back(text);
    return true;
  };
  assert(engine.Transcribe(request, {}, &result, &error));
  assert(engine.log == "begin encode decode encode decode ");
  assert(result.text == "w0 w1" && result.decoded == "<w0> <w1>");
  assert(result.language == "en" && result.chunks == 2);
  assert(result.audio_samples == 1700 && result.audio_tokens == 6);
  assert(result.generated_ids.size() == 2 && result.mel_frames == 20);
  assert((live == std::vector<std::string>{"w", "w0", "w0 w", "w0 w1"}));

  // The caller can stop from the live text or between chunks.
  request.on_text = [](std::string_view) { return false; };
  assert(!engine.Transcribe(request, {}, &result, &error));
  assert(error == "cancelled");
  request.on_text = {};
  int checks = 0;
  engine.log.clear();
  assert(!engine.Transcribe(
      request, [&] { return ++checks > 1; }, &result, &error));
  assert(error == "cancelled" && engine.log == "begin encode decode ");

  // A failing stage ends the request with its message; the next one works.
  for (const char* stage : {"begin", "encode", "decode"}) {
    engine.fail_at = stage;
    assert(!engine.Transcribe(request, {}, &result, &error));
    assert(error == std::string(stage) + " failed");
  }
  engine.fail_at.clear();
  engine.separator.clear();
  assert(engine.Transcribe(request, {}, &result, &error));
  assert(result.text == "w0w1");

  // Audio must come from exactly one readable source.
  const std::byte junk[4]{};
  request.wav = junk;
  assert(!engine.Transcribe(request, {}, &result, &error));
  request.pcm16k = {};
  assert(!engine.Transcribe(request, {}, &result, &error));
  assert(result.invalid_audio);
  request.wav = {};
  assert(!engine.Transcribe(request, {}, &result, &error));

  // A runner exists only for an engine whose every stage ran once.
  auto warm = std::make_shared<FakeEngine>();
  assert(AsrPipeline::AsRunner(warm, &error));
  assert(warm->log.starts_with("begin encode decode "));
  for (const char* stage : {"begin", "encode", "decode"}) {
    auto broken = std::make_shared<FakeEngine>();
    broken->fail_at = stage;
    assert(!AsrPipeline::AsRunner(broken, &error));
    assert(error == "warm-up failed: " + std::string(stage) + " failed");
  }
  std::cout << "ASR_PIPELINE_TESTS_PASS\n";
  return 0;
}
