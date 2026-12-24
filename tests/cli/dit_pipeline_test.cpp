// The flow shared by the DiT image engines, driven by a recording engine.
#undef NDEBUG
#include "src/cli/serve/dit_pipeline.hpp"

#include <atomic>
#include <cassert>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using mbufo::server::DitPipeline;

class FakeEngine final : public DitPipeline {
public:
  const char* name() const noexcept override { return "fake"; }
  int default_steps() const noexcept override { return 3; }

  std::string log;
  std::vector<float> noise;
  bool fail_encode{false};
  std::string fail_step;

protected:
  const char* family() const noexcept override { return "Fake"; }
  MemoryBudget memory_budget() const noexcept override { return {1, 1}; }
  std::size_t token_channels() const noexcept override { return 4; }
  void KeepTextEncoder(bool) override {}
  void EncodePrompt(const std::string& prompt) override {
    log += "encode(" + prompt + ") ";
    if (fail_encode)
      throw std::runtime_error("encoder");
  }
  void PrepareGrid(const Grid& grid) override {
    log += "grid(" + std::to_string(grid.rows) + "x" +
           std::to_string(grid.cols) + ") ";
  }
  std::vector<double> Sigmas(int steps, const Grid&) const override {
    std::vector<double> sigmas;
    for (int i = steps; i >= 0; --i)
      sigmas.push_back(double(i) / steps);
    return sigmas;
  }
  void Step(std::vector<float>* latents, const Grid& grid, int index, double,
            double) override {
    assert(latents->size() == grid.tokens() * 4);
    if (index == 0)
      noise = *latents;
    log += "step" + std::to_string(index) + " ";
    if (!fail_step.empty())
      throw std::runtime_error(fail_step);
  }
  void ReleaseScratch() override { log += "release "; }
  std::vector<float> UnpackLatents(const std::vector<float>& latents,
                                   const Grid&) const override {
    return latents;
  }
  std::vector<float> DecodeLatents(const std::vector<float>&,
                                   std::size_t height,
                                   std::size_t width) override {
    log += "decode ";
    return std::vector<float>(3 * height * 8 * width * 8, 1.0F);
  }
};

DitPipeline::Request Request(const char* prompt, std::uint64_t seed = 1) {
  DitPipeline::Request request;
  request.prompt = prompt;
  request.width = 32;
  request.height = 48;
  request.steps = 2;
  request.seed = seed;
  return request;
}

template<typename Error, typename Call>
void Throws(Call&& call) {
  bool thrown = false;
  try {
    call();
  } catch (const Error&) {
    thrown = true;
  }
  assert(thrown);
}
}  // namespace

int main() {
  const std::string tail = "grid(3x2) step0 step1 release decode ";
  FakeEngine engine;
  const auto result = engine.Generate(Request("a"), {});
  assert(engine.log == "encode(a) " + tail);
  assert(result.image.width == 32 && result.image.height == 48);
  assert(result.image.rgba.size() == 32 * 48 * 4);
  assert(result.image.rgba[0] == 255);

  // Another seed reuses the encoding; the same seed gives the same noise.
  const auto first = engine.noise;
  engine.log.clear();
  (void)engine.Generate(Request("a", 2), {});
  assert(engine.log == tail && engine.noise != first);
  (void)engine.Generate(Request("a", 1), {});
  assert(engine.noise == first);

  // A failed encoding is not reused.
  engine.fail_encode = true;
  Throws<std::runtime_error>([&] { (void)engine.Generate(Request("b"), {}); });
  engine.fail_encode = false;
  engine.log.clear();
  (void)engine.Generate(Request("b"), {});
  assert(engine.log == "encode(b) " + tail);

  // Work buffers are released after a failure and after a cancellation.
  engine.log.clear();
  engine.fail_step = "device";
  Throws<std::runtime_error>([&] { (void)engine.Generate(Request("b"), {}); });
  assert(engine.log == "grid(3x2) step0 release ");
  engine.fail_step.clear();
  engine.log.clear();
  int checks = 0;
  Throws<std::runtime_error>([&] {
    (void)engine.Generate(Request("b"), [&] { return ++checks > 2; });
  });
  assert(engine.log == "grid(3x2) step0 release ");

  // Bad requests stop before any work.
  engine.log.clear();
  auto bad = Request("a");
  bad.width = 40;
  Throws<std::invalid_argument>([&] { (void)engine.Generate(bad, {}); });
  bad = Request("a");
  bad.images.resize(1);
  Throws<std::invalid_argument>([&] { (void)engine.Generate(bad, {}); });
  assert(engine.log.empty());

  engine.Warmup({});
  assert(engine.log.starts_with("encode(warmup) grid(16x16) "));
  std::cout << "DIT_PIPELINE_TESTS_PASS\n";
  return 0;
}
