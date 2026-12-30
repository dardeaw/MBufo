// Memory a model load is expected to take, itemised by what uses it. The admin
// load gate and the load dialog both read this one estimate.
#ifndef MBUFO_SERVER_MEMORY_ESTIMATE_HPP_
#define MBUFO_SERVER_MEMORY_ESTIMATE_HPP_

#include <cstdint>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace mbufo::core {
class GgufReader;
}  // namespace mbufo::core

namespace mbufo::server {

/// KV rows of one attention layer pass.
struct KvPlane {
  std::uint64_t values_per_row{0};  // key plus value elements
  std::uint64_t max_rows{0};        // 0: one row per context token
};

/// What the estimate needs from a model file.
struct ModelMemoryFacts {
  std::string architecture;
  std::uint64_t weight_bytes{0};
  std::uint32_t native_context{0};
  std::vector<KvPlane> kv;
  /// Every plane is known exactly and the runtime constants were measured on
  /// this architecture, so a load may be refused on this estimate.
  bool exact{false};
};

struct MemoryRequest {
  std::string device{"gpu"};  // "gpu", "npu" or "fusion"
  std::uint32_t max_context{0};
  std::size_t sessions{1};
  std::string kv_quant{"q8"};
  std::uint64_t draft_bytes{0};
  std::uint64_t vision_bytes{0};
};

struct MemoryPart {
  std::string key;
  std::string label;
  std::uint64_t bytes{0};
};

struct MemoryEstimate {
  std::vector<MemoryPart> parts;
  bool exact{false};
  [[nodiscard]] std::uint64_t Total() const noexcept;
};

/// Reads the KV layout from GGUF metadata. Layers whose layout is not
/// described leave `kv` empty.
[[nodiscard]] ModelMemoryFacts ReadModelMemoryFacts(
    const core::GgufReader& reader, std::uint64_t weight_bytes);

[[nodiscard]] MemoryEstimate EstimateLoadMemory(const ModelMemoryFacts& facts,
                                                const MemoryRequest& request);

/// Canonical compute device: "gpu", "npu" or "fusion". Anything else is "gpu".
[[nodiscard]] std::string NormalizeComputeDevice(std::string_view device);

/// Device memory measured by earlier loads, kept across restarts in a JSON
/// file. A key names the artifact and every setting that changes its size.
class ObservedMemoryStore final {
public:
  explicit ObservedMemoryStore(std::filesystem::path file);
  [[nodiscard]] static std::string Key(const std::string& path,
                                       const MemoryRequest& request);
  [[nodiscard]] std::optional<std::uint64_t> Find(const std::string& key) const;
  bool Record(const std::string& key, std::uint64_t bytes);

private:
  std::filesystem::path file_;
  mutable std::mutex mutex_;
  std::map<std::string, std::uint64_t> entries_;
};

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_MEMORY_ESTIMATE_HPP_
