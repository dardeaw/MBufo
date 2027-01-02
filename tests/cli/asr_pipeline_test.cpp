// The flow shared by the ASR engines, driven by a recording engine.
#undef NDEBUG
#include "src/cli/serve/asr_pipeline.hpp"

#include <atomic>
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

// The same chunks through two encoder lanes. Embeddings carry the chunk's
// first sample, so mixed-up chunks would show in the text.
class LaneEngine final : public AsrPipeline {
public:
  std::atomic<int> encoded{0};
  bool fail_encoder{false}, fail_decoder{false};

protected:
  bool Begin(const Request&, std::span<const float>, std::string*) override {
    return true;
  }
  std::vector<Chunk> Split(std::span<const float> wave) const override {
    std::vector<Chunk> chunks;
    for (std::size_t off = 0; off < wave.size(); off += 1600)
      chunks.push_back({off, std::min<std::size_t>(1600, wave.size() - off)});
    return chunks;
  }
  std::size_t MinimumSamples(std::size_t) const override { return 1600; }
  std::string_view Separator() const override { return " "; }
  Features ExtractFeatures(std::span<const float> samples) const override {
    Features f;
    f.frames = 1;
    f.values = {samples[0]};
    return f;
  }
  bool EncodeAudio(const Features&, Embeddings*, std::string*) override {
    return false;
  }
  bool DecodeText(const Request&, const Embeddings&, const CancellationCheck&,
                  const Publish&, ChunkText*, std::string*) override {
    return false;
  }
  std::size_t EncoderLanes() const override { return 2; }
  std::size_t LaneChunks() const override { return 3; }
  bool EncodeGroup(std::size_t lane, std::span<const Features> features,
                   std::vector<Embeddings>* audio,
                   std::string* error) override {
    assert(lane < 2 && !features.empty() && features.size() <= 3);
    for (const Features& f : features) {
      audio->push_back({f.values, 1});
      ++encoded;
    }
    *error = "encoder failed";
    return !fail_encoder;
  }
  bool DecodeStream(const Request&, const Source& next,
                    const CancellationCheck& cancelled,
                    const PublishChunk& publish, std::vector<ChunkText>* out,
                    std::string* error) override {
    while (std::optional<Encoded> e = next(true)) {
      if (fail_decoder) {
        *error = "decoder failed";
        return false;
      }
      ChunkText& part = (*out)[e->chunk];
      part.text = std::to_string(int(e->audio.values[0]));
      part.ids = {std::uint32_t(e->chunk)};
      part.audio_tokens = e->audio.tokens;
      if ((cancelled && cancelled()) || !publish(e->chunk, part.text)) {
        *error = "cancelled";
        return false;
      }
    }
    return true;
  }
};

void TestLanes() {
  for (const std::size_t count : {1U, 2U, 3U, 17U}) {
    std::vector<float> audio(count * 1600);
    std::string want;
    for (std::size_t i = 0; i < audio.size(); ++i)
      audio[i] = float(i / 1600);
    for (std::size_t i = 0; i < count; ++i)
      want += (i == 0 ? "" : " ") + std::to_string(i);
    LaneEngine engine;
    AsrPipeline::Request request;
    request.pcm16k = audio;
    std::string live, error;
    request.on_text = [&](std::string_view text) {
      assert(text.starts_with(live));  // live text only grows
      live = text;
      return true;
    };
    AsrPipeline::Result result;
    for (int round = 0; round < 50; ++round) {
      live.clear();
      engine.encoded = 0;
      assert(engine.Transcribe(request, {}, &result, &error));
      assert(result.text == want && live == want);
      assert(result.chunks == count && result.generated_ids.size() == count);
      assert(result.audio_tokens == count && result.mel_frames == count);
      assert(std::size_t(engine.encoded) == count);
    }
    // A failure or a stop ends the request and leaves the engine usable.
    engine.fail_encoder = true;
    assert(!engine.Transcribe(request, {}, &result, &error));
    assert(error == "encoder failed");
    engine.fail_encoder = false;
    engine.fail_decoder = true;
    assert(!engine.Transcribe(request, {}, &result, &error));
    assert(error == "decoder failed");
    engine.fail_decoder = false;
    request.on_text = [](std::string_view) { return false; };
    assert(!engine.Transcribe(request, {}, &result, &error));
    assert(error == "cancelled");
    request.on_text = {};
    assert(engine.Transcribe(request, {}, &result, &error));
    assert(result.text == want);
  }
}
}  // namespace

int main() {
  TestLanes();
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
