// The flow shared by the TTS engines, driven by a recording engine.
#undef NDEBUG
#include "src/cli/serve/tts_pipeline.hpp"

#include <atomic>
#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {
using mbufo::server::TtsPipeline;

// Two code groups; a frame decodes to one sample holding its first code.
class FakeEngine final : public TtsPipeline {
public:
  std::string log;
  std::string fail_at;

protected:
  bool Stage(const std::string& stage, std::string* error) {
    log += stage + " ";
    if (stage != fail_at)
      return true;
    *error = stage + " failed";
    return false;
  }
  std::uint32_t SampleRate() const override { return 8000; }
  std::uint32_t CodeGroups() const override { return 2; }
  bool Begin(const Request&, std::string* error) override {
    return Stage("begin", error);
  }
  bool EncodeSpeaker(const std::vector<float>& wave,
                     std::vector<float>* embedding,
                     std::string* error) override {
    *embedding = {wave.front()};
    return Stage("speaker", error);
  }
  bool EncodeSpeech(const std::vector<float>&, Speech* speech,
                    std::string* error) override {
    speech->codes = {.ids = {90, 91}, .frames = 1};
    return Stage("speech", error);
  }
  bool BuildPrompt(const Request&, const Voice& voice,
                   std::string* error) override {
    assert(voice.speaker.size() == 1);
    return Stage(voice.speech != nullptr ? "prompt+speech" : "prompt", error);
  }
  bool GenerateCodes(const Request&, const CancellationCheck&,
                     const EmitFrame& emit, std::string* error) override {
    if (!Stage("generate", error))
      return false;
    for (std::uint32_t f = 0; f < frames; ++f) {
      const std::uint32_t frame[2] = {2 * f + 1, 2 * f + 2};
      if (!emit(frame))
        return false;
    }
    return true;
  }
  bool DecodeAudio(const Codes& codes, std::size_t skip, bool first,
                   std::vector<float>* wave, std::string* error) override {
    assert(codes.ids.size() == codes.frames * 2);
    assert(first ? skip < codes.frames : skip == 0);
    assert(first || codes.ids[0] == next_code);
    next_code = codes.ids[codes.ids.size() - 2] + 2;
    ++chunks;
    for (std::size_t f = skip; f < codes.frames; ++f)
      wave->push_back(static_cast<float>(codes.ids[f * 2]));
    if (fail_at == "decode") {
      *error = "decode failed";
      return false;
    }
    return true;
  }

public:
  std::uint32_t frames{2};
  std::atomic<int> chunks{0};

private:
  std::uint32_t next_code{0};
};

TtsPipeline::Request MakeRequest(float level) {
  TtsPipeline::Request request;
  request.text = "hi";
  request.reference_text = "ref";
  request.reference_audio = {
      .sample_rate = 8000, .channels = 1, .samples = {level, level}};
  return request;
}
}  // namespace

int main() {
  FakeEngine engine;
  TtsPipeline::Result result;
  std::string error;
  const auto run = [&](const TtsPipeline::Request& request) {
    engine.log.clear();
    return engine.Synthesize(request, {}, &result, &error);
  };

  // The audio of the reference codes is left out; the codes are not reported.
  auto request = MakeRequest(0.5F);
  assert(run(request));
  assert(engine.log == "begin speaker speech prompt+speech generate ");
  assert((result.samples == std::vector<float>{1, 3}));
  assert((result.codes == std::vector<std::int32_t>{1, 2, 3, 4}));
  assert(result.sample_rate == 8000 && result.code_groups == 2);
  assert(result.sample_count == 2);

  // A known voice skips the encoders; each encoding is made when first needed.
  assert(run(request));
  assert(engine.log == "begin prompt+speech generate ");
  request = MakeRequest(0.25F);
  request.speaker_embedding_only = true;
  assert(run(request));
  assert(engine.log == "begin speaker prompt generate ");
  request.speaker_embedding_only = false;
  assert(run(request));
  assert(engine.log == "begin speech prompt+speech generate ");
  for (int i = 1; i <= 8; ++i)  // eight newer voices push the first one out
    assert(run(MakeRequest(static_cast<float>(i))));
  assert(run(MakeRequest(0.5F)));
  assert(engine.log.find("speaker") != std::string::npos);

  // Streaming delivers the audio instead of returning it, and can stop.
  std::vector<float> heard;
  request.on_audio = [&](std::span<const float> wave) {
    heard.assign(wave.begin(), wave.end());
    return true;
  };
  assert(run(request) && heard.size() == 2);
  assert(result.samples.empty() && result.sample_count == 2);
  request.on_audio = [](std::span<const float>) { return false; };
  assert(!run(request) && error == "cancelled");
  request.on_audio = {};
  for (int allowed = 0; allowed < 3; ++allowed) {
    int checks = 0;
    assert(!engine.Synthesize(
        request, [&] { return ++checks > allowed; }, &result, &error));
    assert(error == "cancelled");
  }

  // Long speech is decoded in pieces, in order and without a gap, and handed
  // out on the caller's thread.
  engine.frames = 100;
  assert(run(request) && result.samples.size() == 100);
  for (std::size_t f = 0; f < 100; ++f)
    assert(result.samples[f] == static_cast<float>(2 * f + 1));
  heard.clear();
  const auto caller = std::this_thread::get_id();
  request.on_audio = [&](std::span<const float> wave) {
    assert(std::this_thread::get_id() == caller);
    heard.insert(heard.end(), wave.begin(), wave.end());
    return true;
  };
  assert(run(request) && heard.size() == 100 && heard.back() == 199);
  request.on_audio = {};
  engine.fail_at = "decode";
  assert(!run(request) && error == "decode failed");
  engine.fail_at.clear();
  engine.frames = 2;

  // A failing stage ends the request with its message and caches nothing.
  float level = 100;
  for (const char* stage :
       {"begin", "speaker", "speech", "prompt+speech", "generate", "decode"}) {
    const auto fresh = MakeRequest(level++);
    engine.fail_at = stage;
    assert(!run(fresh) && error == std::string(stage) + " failed");
    engine.fail_at.clear();
    assert(run(fresh));
    if (std::string(stage) == "speaker" || std::string(stage) == "speech")
      assert(engine.log.find(std::string(stage) + " ") != std::string::npos);
  }

  auto missing = MakeRequest(1);
  missing.reference_text.clear();
  assert(!run(missing) && engine.log.empty());
  missing.reference_audio.samples.clear();
  assert(!run(missing) && engine.log.empty());

  // A runner exists only for an engine whose every stage ran once.
  auto warm = std::make_shared<FakeEngine>();
  assert(TtsPipeline::AsRunner(warm, &error));
  assert(warm->log == "begin speaker speech prompt+speech generate ");
  auto broken = std::make_shared<FakeEngine>();
  broken->fail_at = "decode";
  assert(!TtsPipeline::AsRunner(broken, &error));
  assert(error == "warm-up failed: decode failed");
  std::cout << "TTS_PIPELINE_TESTS_PASS\n";
  return 0;
}
