// Admin API for the multi-model registry: list, load, eject, set-default,
// catalog discovery, and embedded web dashboard at runtime on the same HTTP
// port that serves inference.
#ifndef MBUFO_SERVER_MODEL_ADMIN_API_HPP_
#define MBUFO_SERVER_MODEL_ADMIN_API_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/memory_estimate.hpp"
#include "src/cli/serve/model_registry.hpp"
#include "src/core/compute/npu/npu_model_registry.hpp"
#include "src/core/platform/device_memory.hpp"

namespace mbufo::server {

/// Parameters parsed from a POST /admin/load body.
struct AdminLoadRequest {
  std::string id;              // primary served name; empty = derive from path
  std::vector<std::string> aliases;
  std::string path;            // GGUF file path (required)
  std::uint32_t max_context{0};
  std::size_t session_count{1};
  std::string kv_cache_quant{"q8"};
  bool kv_cache_quant_supplied{false};
  std::string vision_model_path;
  bool enable_yarn{false};
  std::string speculative{"off"};  // "off", "mtp", "dflash2", "dspark"
  std::string draft_model_path;
  std::size_t max_draft_tokens{0};
  bool enable_disk_cache{false};
  // Compute target: "gpu" (default), "npu" (XDNA2 encoders) or "fusion"
  // (GPU and NPU together). A model that lacks the target refuses the load.
  std::string device{"gpu"};
  std::string npu_quant;
  /// Cooperative load-cancellation token. The admin service creates one per
  /// load/reload and flips it from /admin/load/cancel; the loader checks it
  /// between load phases and aborts with a "load cancelled" error instead of
  /// requiring a process restart to break a stuck load. Null = never cancel.
  std::shared_ptr<std::atomic<bool>> cancel;
};

/// Resolves an empty `speculative`: the draft found beside the model on GPU,
/// otherwise "off". An explicit mode is kept.
void ApplyCompanionDraft(AdminLoadRequest* request);

/// Loads a model file into a fresh backend and returns it ready for the
/// registry. Runs on a worker thread; may block for minutes. Sets *error and
/// returns null on failure. Injected by serve.cpp so the HTTP layer does not
/// depend on InferenceBackend.
using ModelLoader = std::function<std::shared_ptr<TextGenerationBackend>(
    const AdminLoadRequest& request, std::string* error)>;

/// Reports currently-free device memory in bytes, or nullopt when unknown.
/// Injected by serve.cpp (hipMemGetInfo) so this module stays HIP-free. Used
/// to gate a load and drive LRU eviction under memory pressure.
using MemoryProbe = std::function<std::optional<std::size_t>()>;

/// Reports the device memory budget and use of this process, or nullopt where
/// the OS cannot tell. Loads are measured with it.
using DeviceUsageProbe =
    std::function<std::optional<platform::DeviceMemoryInfo>()>;

/// Serializes load/eject so two concurrent admin calls cannot race the
/// registry or over-commit GPU memory.
class ModelAdminService final {
public:
  ModelAdminService(std::shared_ptr<ModelRegistry> registry, ModelLoader loader,
                    MemoryProbe probe = {}, DeviceUsageProbe usage = {},
                    std::filesystem::path observed_file = {});
  ~ModelAdminService();

  /// Dispatches an /admin/* request. `req` is the parsed HTTP request.
  HttpResponse Handle(const HttpRequest& req);

  /// M6 status plane: attach the NPU registry for /admin/npu/status.
  void SetNpuRegistry(
      std::shared_ptr<mbufo::core::npu::NpuModelRegistry> reg) {
    npu_registry_ = std::move(reg);
  }

private:
  HttpResponse HandleUi(const HttpRequest& req);
  HttpResponse HandleList(const HttpRequest& req);
  HttpResponse HandleCatalog(const HttpRequest& req);
  HttpResponse HandleLoad(const HttpRequest& req);
  HttpResponse HandleEstimate(const HttpRequest& req);
  HttpResponse HandleLoadCancel(const HttpRequest& req);
  HttpResponse HandleReload(const HttpRequest& req);
  HttpResponse HandleEject(const HttpRequest& req);
  HttpResponse HandleSetDefault(const HttpRequest& req);
  HttpResponse HandleDiskCacheList(const HttpRequest& req);
  HttpResponse HandleDiskCacheDelete(const HttpRequest& req);
  HttpResponse HandleNpuStatus(const HttpRequest& req);
  HttpResponse HandleReasoningList(const HttpRequest& req);
  HttpResponse HandleReasoningSet(const HttpRequest& req);

  struct NpuHolderStorage;

  /// Expected device memory of one load.
  struct LoadMemory {
    MemoryEstimate estimate;
    std::string key;
    std::uint64_t total_bytes{0};
    /// What the load gate requires free: only a measured or exact number may
    /// refuse a load, otherwise the plain file-size rule applies.
    std::uint64_t gate_bytes{0};
    bool measured{false};
  };
  /// Memory facts of a model file, re-read only when the file changes.
  [[nodiscard]] ModelMemoryFacts CachedFacts(const std::string& path) const;
  [[nodiscard]] LoadMemory PlanMemory(const AdminLoadRequest& request) const;
  /// Why the load can never fit, or empty. Checked before anything is ejected.
  [[nodiscard]] std::string ExceedsDevice(const LoadMemory& memory) const;
  /// Device memory a loaded model holds; 0 when nothing is known.
  [[nodiscard]] std::uint64_t ResidentBytesOf(
      const ModelRegistry::Info& info) const;
  [[nodiscard]] std::uint64_t DeviceUsageBytes() const;
  void RecordLoad(const std::string& key, std::uint64_t usage_before,
                  bool others_loaded);

  std::shared_ptr<ModelRegistry> registry_;
  std::shared_ptr<mbufo::core::npu::NpuModelRegistry> npu_registry_;
  std::unique_ptr<NpuHolderStorage> npu_holder_;
  ModelLoader loader_;
  MemoryProbe probe_;
  DeviceUsageProbe usage_;
  std::unique_ptr<ObservedMemoryStore> observed_;
  /// A failed load can leave memory behind, so later before/after differences
  /// no longer measure one model.
  std::atomic<bool> failed_load_{false};
  struct FactsEntry {
    std::filesystem::file_time_type written;
    ModelMemoryFacts facts;
  };
  mutable std::mutex facts_mutex_;
  mutable std::map<std::string, FactsEntry> facts_;
  std::mutex load_mutex_;  // one load/eject at a time

  mutable std::mutex loading_state_mutex_;
  std::string loading_id_;
  std::string loading_path_;
  std::uint64_t loading_started_ms_{0};
  std::shared_ptr<std::atomic<bool>> loading_cancel_;
  bool loading_cancel_requested_{false};
};

struct ModelCapabilityProfile {
  std::string task{"chat"};
  bool has_vision{false};
  bool has_audio{false};
  bool has_tools{false};
  std::vector<std::string> badges;
};

/// Classifies a model or sidecar into task (`chat`, `decide`, `embedding`,
/// `reranker`, `audio`, `tts`) and UI badges. LLM chat models (e.g. Qwen3.8)
/// map to `chat` + `TOOLS`; D3 sidecars map to `decide` (`DECIDE`).
[[nodiscard]] ModelCapabilityProfile ClassifyModelCapabilities(
    std::string_view id_or_name, std::string_view family, std::string_view path,
    bool has_mmproj, std::string_view spec_kind);

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_MODEL_ADMIN_API_HPP_
