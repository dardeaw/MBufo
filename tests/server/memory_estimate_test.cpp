// The admin memory estimate: KV layout, device extras, and the record of
// measured loads that survives a restart.
#include "src/cli/serve/memory_estimate.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <string_view>

namespace {
int failures = 0;
void Expect(bool c, std::string_view m) {
  if (!c) {
    std::cerr << "FAIL: " << m << '\n';
    ++failures;
  }
}
constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;

std::uint64_t Part(const mbufo::server::MemoryEstimate& e,
                   std::string_view key) {
  for (const auto& part : e.parts)
    if (part.key == key)
      return part.bytes;
  return 0;
}
}  // namespace

int main() {
  using namespace mbufo::server;

  Expect(NormalizeComputeDevice("fusion") == "fusion", "fusion is kept");
  Expect(NormalizeComputeDevice("npu") == "npu", "npu is kept");
  Expect(NormalizeComputeDevice("") == "gpu", "missing device is gpu");
  Expect(NormalizeComputeDevice("cuda") == "gpu", "unknown device is gpu");

  // Neutrino-2 packed: 8 planes grow with the context, 40 are 1024-row rings.
  ModelMemoryFacts n2;
  n2.architecture = "inkling2";
  n2.weight_bytes = 5724 * kMiB;
  n2.exact = true;
  for (int i = 0; i < 8; ++i)
    n2.kv.push_back({2048, 0});
  for (int i = 0; i < 40; ++i)
    n2.kv.push_back({2048, 1024});

  MemoryRequest q;
  q.max_context = 16384;
  const auto gpu = EstimateLoadMemory(n2, q);
  Expect(gpu.exact, "Neutrino-2 estimate is exact");
  Expect(Part(gpu, "kv") == 357 * kMiB, "16k q8 KV is 357 MiB");
  Expect(Part(gpu, "fusion_exchange") == 0, "GPU load has no fusion parts");

  q.device = "fusion";
  const auto fusion = EstimateLoadMemory(n2, q);
  Expect(Part(fusion, "kv") == Part(gpu, "kv"), "KV does not depend on fusion");
  Expect(fusion.Total() > gpu.Total() + 3000 * kMiB, "fusion costs more");
  // Committed memory on the device: 10206 MiB.
  Expect(fusion.Total() > 10000 * kMiB && fusion.Total() < 10400 * kMiB,
         "fusion total matches the device");

  q.max_context = 65536;
  // Committed memory on the device: 11025 MiB.
  Expect(EstimateLoadMemory(n2, q).Total() > 10800 * kMiB &&
             EstimateLoadMemory(n2, q).Total() < 11200 * kMiB,
         "a 64k fusion total matches the device");
  q.draft_bytes = 245 * kMiB;
  Expect(EstimateLoadMemory(n2, q).Total() < 11400 * kMiB,
         "a 64k fusion context with a draft fits");
  const auto draft_kv = Part(EstimateLoadMemory(n2, q), "draft_kv");
  Expect(draft_kv > 0 && draft_kv < 90 * kMiB, "the draft KV is a ring");
  q.max_context = 131072;
  Expect(Part(EstimateLoadMemory(n2, q), "draft_kv") == draft_kv,
         "the draft KV does not grow with a long context");
  q.device = "gpu";
  Expect(Part(EstimateLoadMemory(n2, q), "draft_kv") == draft_kv,
         "a GPU load counts the draft KV too");
  q.device = "npu";
  const auto npu = EstimateLoadMemory(n2, q);
  Expect(!npu.exact && Part(npu, "kv") == 0 && Part(npu, "fusion_scratch") == 0,
         "the NPU has its own, uncalibrated estimate");
  q.draft_bytes = 0;

  q.device = "gpu";
  q.max_context = 65536;
  const auto large = EstimateLoadMemory(n2, q);
  Expect(Part(large, "kv") == 1173 * kMiB, "only global planes grow");
  q.kv_quant = "k8v4";
  Expect(Part(EstimateLoadMemory(n2, q), "kv") < Part(large, "kv"),
         "k8v4 is smaller than q8");
  q.kv_quant = "fp16";
  Expect(Part(EstimateLoadMemory(n2, q), "kv") == 2208 * kMiB,
         "fp16 stores two bytes per value");
  q.sessions = 2;
  const auto two = EstimateLoadMemory(n2, q);
  Expect(Part(two, "kv") == 4416 * kMiB, "KV scales with sessions");
  Expect(!two.exact, "several sessions are not calibrated");

  ModelMemoryFacts other;
  other.architecture = "qwen3";
  other.weight_bytes = 1000 * kMiB;
  Expect(!EstimateLoadMemory(other, MemoryRequest{}).exact,
         "an uncalibrated model never refuses a load");

  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / "mbufo_memory_estimate_test";
  fs::remove_all(dir);
  const auto file = dir / "observed.json";
  const auto key = ObservedMemoryStore::Key("model.gguf", q);
  {
    ObservedMemoryStore store(file);
    Expect(!store.Find(key).has_value(), "nothing measured yet");
    Expect(store.Record(key, 700 * kMiB), "record is written");
  }
  Expect(ObservedMemoryStore(file).Find(key) == 700 * kMiB,
         "a measurement survives a restart");
  auto fused = q;
  fused.device = "fusion";
  Expect(ObservedMemoryStore::Key("model.gguf", fused) != key,
         "each device has its own measurement");
  std::ofstream(file) << "{broken";
  Expect(!ObservedMemoryStore(file).Find(key).has_value(),
         "a damaged record is ignored");
  fs::remove_all(dir);

  if (failures == 0)
    std::cout << "memory_estimate_test: ok\n";
  return failures == 0 ? 0 : 1;
}
