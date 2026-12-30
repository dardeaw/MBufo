#include "src/cli/serve/memory_estimate.hpp"

#include <algorithm>
#include <fstream>
#include <iterator>
#include <system_error>
#include <utility>
#include <variant>

#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"

namespace mbufo::server {
namespace {

constexpr std::uint64_t kMiB = 1024ULL * 1024ULL;
constexpr std::size_t kMaxObservedEntries = 256;

// Neutrino-2, measured on the device: what remains of the committed memory
// after weights and KV.
constexpr std::uint64_t kInklingRuntimeBytes = 900 * kMiB;
// Fusion adds second copies of the projection weights, the GPU/NPU exchange
// buffers, and the scratch of the second prefill chunk (Model::kGroupChunks).
constexpr std::uint64_t kFusionWeightCopyBytes = 560 * kMiB;
constexpr std::uint64_t kFusionExchangeBytes = 900 * kMiB;
constexpr std::uint64_t kFusionScratchBytes = 1765 * kMiB;
// Draft context rows per layer (DsparkSession): the window plus a margin.
constexpr std::uint64_t kInklingDraftRings[] = {1088, 8256, 1088};
constexpr std::uint64_t kInklingDraftRowBytes = 4096;

std::vector<std::uint64_t> ReadUintArray(const core::GgufReader& reader,
                                         const std::string& key) {
  std::vector<std::uint64_t> out;
  if (const auto* meta = reader.FindMetadata(key)) {
    if (const auto* u = std::get_if<std::vector<std::uint64_t>>(&meta->value))
      return *u;
    if (const auto* s = std::get_if<std::vector<std::int64_t>>(&meta->value)) {
      for (const auto v : *s)
        out.push_back(v > 0 ? static_cast<std::uint64_t>(v) : 0);
      return out;
    }
  }
  if (const auto scalar = reader.GetMetadataUint64(key))
    out.push_back(*scalar);
  return out;
}

// Bytes per 32 stored elements.
std::uint64_t BlockBytes(std::string_view plane) {
  if (plane == "q4")
    return 18;
  if (plane == "q8")
    return 34;
  return 64;
}

std::uint64_t KvBytes(std::uint64_t elements, std::string_view quant) {
  std::string_view k = "f16", v = "f16";
  if (quant == "q8")
    k = v = "q8";
  else if (quant == "q4")
    k = v = "q4";
  else if (quant == "k8v4")
    k = "q8", v = "q4";
  else if (quant == "k4v8")
    k = "q4", v = "q8";
  return elements / 64 * (BlockBytes(k) + BlockBytes(v));
}

}  // namespace

std::uint64_t MemoryEstimate::Total() const noexcept {
  std::uint64_t total = 0;
  for (const auto& part : parts)
    total += part.bytes;
  return total;
}

ModelMemoryFacts ReadModelMemoryFacts(const core::GgufReader& reader,
                                      std::uint64_t weight_bytes) {
  ModelMemoryFacts facts;
  facts.weight_bytes = weight_bytes;
  facts.architecture = std::string(
      reader.GetMetadataString("general.architecture").value_or(""));
  const std::string& a = facts.architecture;
  if (a.empty())
    return facts;
  facts.native_context =
      reader.GetMetadataUint32(a + ".context_length").value_or(0);
  // Compressed (MLA) KV is not described by head counts.
  if (a.starts_with("deepseek"))
    return facts;

  const auto blocks = reader.GetMetadataUint32(a + ".block_count").value_or(0);
  const auto heads = ReadUintArray(reader, a + ".attention.head_count");
  auto kv_heads = ReadUintArray(reader, a + ".attention.head_count_kv");
  if (kv_heads.empty())
    kv_heads = heads;
  if (blocks == 0 || blocks > 1024 || kv_heads.empty())
    return facts;
  std::uint64_t head_dim =
      reader.GetMetadataUint32(a + ".attention.key_length").value_or(0);
  if (head_dim == 0 && !heads.empty() && heads.front() != 0)
    head_dim = reader.GetMetadataUint32(a + ".embedding_length").value_or(0) /
               heads.front();
  if (head_dim == 0)
    return facts;
  const std::uint64_t value_dim =
      reader.GetMetadataUint32(a + ".attention.value_length")
          .value_or(static_cast<std::uint32_t>(head_dim));
  const auto row = [&](std::size_t layer) {
    return kv_heads[std::min(layer, kv_heads.size() - 1)] *
           (head_dim + value_dim);
  };

  if (a != "inkling2") {
    for (std::size_t layer = 0; layer < blocks; ++layer) {
      if (const auto values = row(layer); values != 0)
        facts.kv.push_back({values, 0});
    }
    return facts;
  }

  // Looped core layers keep one KV plane per pass; windowed layers keep a ring.
  const auto window =
      reader.GetMetadataUint32(a + ".attention.sliding_window").value_or(1024);
  const auto passes = std::max<std::uint32_t>(
      1, reader.GetMetadataUint32(a + ".num_loops").value_or(3));
  const auto start =
      reader.GetMetadataUint32(a + ".loop.core_start").value_or(6);
  const auto end = reader.GetMetadataUint32(a + ".loop.core_end").value_or(18);
  const auto span = end > start ? end - start : 0U;
  const auto repeats = span * (passes - 1);
  const auto layers = blocks > repeats ? blocks - repeats : blocks;
  const auto pattern =
      ReadUintArray(reader, a + ".attention.sliding_window_pattern");
  if (pattern.size() < layers)
    return facts;
  for (std::uint32_t layer = 0; layer < layers; ++layer) {
    const std::uint32_t planes = layer >= start && layer < end ? passes : 1U;
    for (std::uint32_t pass = 0; pass < planes; ++pass)
      facts.kv.push_back({row(layer), pattern[layer] == 0 ? 0U : window});
  }
  facts.exact =
      reader.GetMetadataBool("neutrino2.packed_experts").value_or(false);
  return facts;
}

namespace {

void AddPart(MemoryEstimate* out, std::string key, std::string label,
             std::uint64_t bytes) {
  if (bytes != 0)
    out->parts.push_back({std::move(key), std::move(label), bytes});
}

// What every device holds: the model files.
MemoryEstimate EstimateFiles(const ModelMemoryFacts& facts,
                             const MemoryRequest& request) {
  MemoryEstimate out;
  AddPart(&out, "weights", "Weights", facts.weight_bytes);
  AddPart(&out, "draft", "Draft model", request.draft_bytes);
  AddPart(&out, "vision", "Vision model", request.vision_bytes);
  return out;
}

std::uint64_t ContextRows(const ModelMemoryFacts& facts,
                          const MemoryRequest& request) {
  return request.max_context != 0 ? request.max_context : facts.native_context;
}

// The Neutrino-2 drafter keeps a ring of F16 rows per layer, and a second copy
// at the prompt frontier once a ring is shorter than the context.
std::uint64_t InklingDraftKvBytes(std::uint64_t context) {
  std::uint64_t rows = 0;
  for (const std::uint64_t ring : kInklingDraftRings)
    rows += context > ring ? 2 * ring : context;
  return rows * kInklingDraftRowBytes;
}

MemoryEstimate EstimateGpu(const ModelMemoryFacts& facts,
                           const MemoryRequest& request) {
  MemoryEstimate out = EstimateFiles(facts, request);
  const std::uint64_t context = ContextRows(facts, request);
  const std::uint64_t sessions = std::max<std::size_t>(1, request.sessions);
  std::uint64_t kv = 0;
  for (const auto& plane : facts.kv) {
    const std::uint64_t rows =
        plane.max_rows != 0 ? std::min(plane.max_rows, context) : context;
    kv += KvBytes(rows * plane.values_per_row, request.kv_quant);
  }
  AddPart(&out, "kv", "KV cache", kv * sessions);
  const bool inkling = facts.architecture == "inkling2";
  if (inkling && request.draft_bytes != 0)
    AddPart(&out, "draft_kv", "Draft KV cache",
            InklingDraftKvBytes(context) * sessions);
  AddPart(
      &out, "runtime", "Runtime buffers",
      inkling ? kInklingRuntimeBytes : facts.weight_bytes / 16 + 512 * kMiB);
  out.exact = facts.exact && !facts.kv.empty() && request.sessions <= 1;
  return out;
}

// The GPU's share plus what the NPU cooperation adds.
MemoryEstimate EstimateFusion(const ModelMemoryFacts& facts,
                              const MemoryRequest& request) {
  MemoryEstimate out = EstimateGpu(facts, request);
  AddPart(&out, "fusion_weights", "Fusion weight copies",
          kFusionWeightCopyBytes);
  AddPart(&out, "fusion_exchange", "GPU-NPU exchange", kFusionExchangeBytes);
  AddPart(&out, "fusion_scratch", "Fusion prefill buffers",
          kFusionScratchBytes);
  return out;
}

// NPU engines keep fixed-size buffers; not calibrated, so never exact.
MemoryEstimate EstimateNpu(const ModelMemoryFacts& facts,
                           const MemoryRequest& request) {
  MemoryEstimate out = EstimateFiles(facts, request);
  AddPart(&out, "runtime", "Runtime buffers",
          facts.weight_bytes / 16 + 512 * kMiB);
  return out;
}

}  // namespace

MemoryEstimate EstimateLoadMemory(const ModelMemoryFacts& facts,
                                  const MemoryRequest& request) {
  if (request.device == "npu")
    return EstimateNpu(facts, request);
  if (request.device == "fusion")
    return EstimateFusion(facts, request);
  return EstimateGpu(facts, request);
}

std::string NormalizeComputeDevice(std::string_view device) {
  if (device == "npu" || device == "fusion")
    return std::string(device);
  return "gpu";
}

ObservedMemoryStore::ObservedMemoryStore(std::filesystem::path file)
    : file_(std::move(file)) {
  std::ifstream in(file_, std::ios::binary);
  if (!in)
    return;
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  try {
    const auto root = json::parse(text);
    if (!root.is_object())
      return;
    for (const auto& [key, value] : root.members()) {
      if (value.is_number() && value.as_size() != 0)
        entries_[key] = value.as_size() * kMiB;
    }
  } catch (const std::exception&) {
    // An unreadable record only costs the measured numbers.
    entries_.clear();
  }
}

std::string ObservedMemoryStore::Key(const std::string& path,
                                     const MemoryRequest& request) {
  std::error_code ec;
  const auto size = std::filesystem::file_size(path, ec);
  return path + "|" + std::to_string(ec ? 0 : size) + "|" + request.device +
         "|ctx=" + std::to_string(request.max_context) +
         "|n=" + std::to_string(request.sessions) + "|kv=" + request.kv_quant +
         "|draft=" + std::to_string(request.draft_bytes) +
         "|vision=" + std::to_string(request.vision_bytes);
}

std::optional<std::uint64_t> ObservedMemoryStore::Find(
    const std::string& key) const {
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto it = entries_.find(key);
  if (it == entries_.end())
    return std::nullopt;
  return it->second;
}

bool ObservedMemoryStore::Record(const std::string& key, std::uint64_t bytes) {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (entries_.size() >= kMaxObservedEntries && !entries_.contains(key))
    entries_.erase(entries_.begin());
  entries_[key] = bytes;
  json::Value root = json::Value::object();
  for (const auto& [name, value] : entries_)
    root[name] = static_cast<std::size_t>(value / kMiB);
  std::error_code ec;
  if (file_.has_parent_path())
    std::filesystem::create_directories(file_.parent_path(), ec);
  auto temp = file_;
  temp += ".tmp";
  {
    std::ofstream file(temp, std::ios::binary | std::ios::trunc);
    file << root.dump();
    if (!file)
      return false;
  }
  std::filesystem::rename(temp, file_, ec);
  return !ec;
}

}  // namespace mbufo::server
