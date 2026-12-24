// Pure state-machine test for INpuServable (no NPU hardware needed).
#include <cstdlib>
#include <iostream>
#include <string>

#include "src/core/compute/npu/npu_servable.hpp"

using namespace mbufo::core::npu;

namespace {

int g_failures = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    if (!(cond)) {                                                     \
      std::cerr << "FAIL " << __FILE__ << ":" << __LINE__ << " " #cond \
                << "\n";                                               \
      ++g_failures;                                                    \
    }                                                                  \
  } while (0)

struct Fake final : INpuServable {
  bool open_ok{true};
  bool warm_ok{true};
  int opens{0}, warms{0}, closes{0};
  std::string_view id() const noexcept override { return "fake"; }

protected:
  bool Open(const NpuLoadArgs&, std::string* e) override {
    ++opens;
    if (!open_ok) {
      *e = "no weights";
      return false;
    }
    return true;
  }
  bool Warm(std::string* e) override {
    ++warms;
    if (!warm_ok) {
      *e = "kernel timeout";
      return false;
    }
    return true;
  }
  void Close() override { ++closes; }
};

}  // namespace

int main() {
  {  // happy path: Ready only after warmup, warmed flag set
    Fake f;
    CHECK(f.Status().state == NpuServableState::kUnloaded);
    std::string err;
    CHECK(f.Load({}, &err));
    CHECK(f.Ready());
    CHECK(f.Status().warmed);
    CHECK(f.opens == 1 && f.warms == 1);
  }
  {  // idempotent: second Load is a no-op
    Fake f;
    std::string err;
    CHECK(f.Load({}, &err));
    CHECK(f.Load({}, &err));
    CHECK(f.opens == 1 && f.warms == 1);
  }
  {  // open failure -> Failed with error, no warmup attempted
    Fake f;
    f.open_ok = false;
    std::string err;
    CHECK(!f.Load({}, &err));
    CHECK(f.Status().state == NpuServableState::kFailed);
    CHECK(err == "no weights");
    CHECK(f.warms == 0 && !f.Ready());
  }
  {  // required warmup failure -> closed + Failed, never Ready
    Fake f;
    f.warm_ok = false;
    std::string err;
    CHECK(!f.Load({}, &err));
    CHECK(f.Status().state == NpuServableState::kFailed);
    CHECK(f.closes == 1);
    CHECK(err.find("kernel timeout") != std::string::npos);
  }
  {  // a failed rewarm keeps the model Ready and reports the error
    Fake f;
    std::string err;
    CHECK(f.Load({}, &err));
    f.warm_ok = false;
    CHECK(!f.Rewarm(&err));
    CHECK(f.Ready() && !f.Status().last_error.empty());
  }
  {  // none of the three hooks can be left out
    const auto open = [](const NpuLoadArgs&, std::string*) { return true; };
    const auto warm = [](std::string*) { return true; };
    const auto close = [] {};
    const auto rejected = [](auto make) {
      try {
        make();
      } catch (const std::invalid_argument&) {
        return true;
      }
      return false;
    };
    CHECK(rejected([&] { NpuFnServable s("x", nullptr, warm, close); }));
    CHECK(rejected([&] { NpuFnServable s("x", open, nullptr, close); }));
    CHECK(rejected([&] { NpuFnServable s("x", open, warm, nullptr); }));
  }
  {  // retry after failure works; Unload resets
    Fake f;
    f.open_ok = false;
    std::string err;
    CHECK(!f.Load({}, &err));
    f.open_ok = true;
    CHECK(f.Load({}, &err));
    CHECK(f.Ready());
    f.Unload();
    CHECK(f.Status().state == NpuServableState::kUnloaded);
    CHECK(!f.Rewarm(&err));
  }
  {  // FnServable + registry
    int closed = 0;
    auto s = std::make_shared<NpuFnServable>(
        "fn", [](const NpuLoadArgs&, std::string*) { return true; },
        [](std::string*) { return true; }, [&] { ++closed; });
    std::string err;
    CHECK(s->Load({}, &err));
    NpuServableRegistry::Global().Put("fn", s);
    const auto snap = NpuServableRegistry::Global().Snapshot();
    CHECK(snap.size() == 1 && snap[0].first == "fn" &&
          snap[0].second.state == NpuServableState::kReady);
    s->Unload();
    CHECK(closed == 1);
    NpuServableRegistry::Global().Remove("fn");
    CHECK(NpuServableRegistry::Global().Snapshot().empty());
  }
  {  // detached hooks: Rewarm fails cleanly, Unload still runs Close + resets
    int closed = 0;
    NpuFnServable s(
        "det", [](const NpuLoadArgs&, std::string*) { return true; },
        [](std::string*) { return true; }, [&] { ++closed; });
    std::string err;
    CHECK(s.Load({}, &err));
    s.DetachLoadHooks();
    CHECK(!s.Rewarm(&err));
    CHECK(!err.empty());
    s.Unload();
    CHECK(closed == 1);
    CHECK(s.Status().state == NpuServableState::kUnloaded);
  }
  if (g_failures == 0)
    std::cout << "NPU_SERVABLE_CONTRACT_TESTS_PASS\n";
  return g_failures == 0 ? 0 : 1;
}
