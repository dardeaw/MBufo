// Contract of ImageBackend::Warmup and of the sidecar warm-up definitions.
#undef NDEBUG
#include <atomic>
#include <cassert>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>

#include "src/cli/serve/image_api.hpp"
#include "src/cli/serve/npu_sidecar_proxy.hpp"

namespace {
using namespace mbufo::server;

/// Smallest backend; it compiles only because it implements Warmup().
class FakeImageBackend final : public ImageBackend {
public:
  explicit FakeImageBackend(bool fail) : fail_(fail) {}
  const char* name() const noexcept override { return "fake"; }
  int default_steps() const noexcept override { return 4; }
  Result Generate(const Request&, const CancellationCheck&) override {
    return {};
  }
  void Warmup(const CancellationCheck& cancelled) override {
    while (!release && !cancelled())
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (fail_)
      throw std::runtime_error("no memory");
  }
  std::atomic<bool> release{false};

private:
  bool fail_;
};

void TestImageServiceWarmup() {
  static_assert(std::is_abstract_v<ImageBackend>);
  using State = ImageService::WarmupState;
  for (const bool fail : {false, true}) {
    auto backend = std::make_shared<FakeImageBackend>(fail);
    ImageService service(backend, "fake");
    assert(service.warmup_state() == State::kRunning);
    backend->release = true;
    while (service.warmup_state() == State::kRunning)
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(service.warmup_state() == (fail ? State::kFailed : State::kReady));
    assert(!fail || service.warmup_error() == "no memory");
  }
  // Destroying a service that is still warming up must not hang.
  ImageService abandoned(std::make_shared<FakeImageBackend>(false), "fake");
}

void TestEverySidecarWarmsUp() {
  for (const auto& spec : KnownSidecars()) {
    const auto request = WarmupRequestFor(spec);
    assert(request.wait_ready ? request.path == "/ready"
                              : !request.path.empty() && !request.body.empty());
  }
}
}  // namespace

int main() {
  TestImageServiceWarmup();
  TestEverySidecarWarmsUp();
  std::cout << "IMAGE_WARMUP_TESTS_PASS\n";
  return 0;
}
