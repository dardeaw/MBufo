#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/core/compute/npu/npu_prefix_cache.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"

namespace mbufo::server {

struct NpuVisionCatalogEntry {
  std::string id;
  std::string display_name;
  std::string task;        // "ocr" or "vision"
  std::string capability;  // "OCR" or "VISION"
  std::string path;        // primary artifact path
  std::string note;
  std::size_t resident_mib{0};
  std::size_t disk_mib{0};
  /// Thinking contract of the model family (CapabilityForFamily).
  ReasoningCapability reasoning{};
};

struct NpuVisionRequestOptions {
  std::size_t max_tokens{512};
  mbufo::sampling::SamplingConfig sampling{};
  /// Optional streaming sink: receives each generated piece as it is
  /// produced (before the full reply is assembled).
  TextGenerationBackend::ITokenSink* token_sink{nullptr};
  /// Optional reasoning streaming sink (dialect envelope split).
  TextGenerationBackend::ITokenSink* reasoning_sink{nullptr};
  /// Optional out-param for the extracted reasoning text (non-streaming).
  std::string* reasoning_text{nullptr};
  /// Thinking controls, already resolved against reasoning_capability() with
  /// ResolveEffectiveReasoning. Unset = the capability default.
  ReasoningOptions reasoning{};
  /// Polled once per generated token; true stops the generation.
  std::function<bool()> is_cancelled{};
  /// Optional OpenAI-style response_format object (`json_object` / `json_schema`).
  json::Value response_format{};
  /// Enable NPU image-prefix / full-prefix snapshot cache (default: true).
  bool use_cache{true};
};

struct NpuVisionTelemetry {
  bool cache_hit{false};
  std::string cache_kind{"miss"};  // "miss" | "image_prefix" | "full_prefix"
  std::size_t cached_prefix_tokens{0};
  std::string kv_format{"q8_blocked"};
  double vision_ms{0.0};
  double prefill_ms{0.0};
  double decode_ms{0.0};
  double npu_ms{0.0};
  double cache_restore_ms{0.0};
  /// The reply stopped at the token limit instead of an end token.
  bool hit_token_limit{false};
};

class NpuVisionService {
public:
  NpuVisionService() = default;
  ~NpuVisionService();

  NpuVisionService(const NpuVisionService&) = delete;
  NpuVisionService& operator=(const NpuVisionService&) = delete;

  /// Returns all 5 Vision/OCR model families (6 entries) present on disk.
  [[nodiscard]] std::vector<NpuVisionCatalogEntry> DiscoverModels() const;

  [[nodiscard]] bool IsKnown(const std::string& id) const;
  [[nodiscard]] bool IsLoaded(const std::string& id) const;
  [[nodiscard]] std::vector<NpuVisionCatalogEntry> LoadedModels() const;

  /// Thinking contract of a loaded chat model ("" = the default one).
  [[nodiscard]] ReasoningCapability reasoning_capability(
      const std::string& id) const;

  [[nodiscard]] bool Load(const std::string& id, std::string* error);
  [[nodiscard]] bool Unload(const std::string& id, std::string* error);

  /// Decodes image bytes from data: URL, http(s) URL, local path, or raw base64.
  [[nodiscard]] static bool LoadImageSpec(std::string_view spec,
                                          std::vector<std::uint8_t>* bytes,
                                          std::string* error);

  [[nodiscard]] bool RunOcr(const std::string& requested_model,
                            std::span<const std::uint8_t> image_bytes,
                            std::string_view prompt,
                            std::string* used_model,
                            json::Value* result_json,
                            std::string* error);

  [[nodiscard]] bool RunVisionChat(const std::string& requested_model,
                                   std::span<const std::uint8_t> image_bytes,
                                   std::string_view prompt,
                                   std::size_t max_tokens,
                                   std::string* used_model,
                                   std::string* reply_text,
                                   std::size_t* prompt_tokens,
                                   std::size_t* completion_tokens,
                                   std::string* error);

  [[nodiscard]] bool RunVisionChatWithOptions(
      const std::string& requested_model,
      std::span<const std::uint8_t> image_bytes,
      std::string_view prompt,
      const NpuVisionRequestOptions& options,
      std::string* used_model,
      std::string* reply_text,
      std::size_t* prompt_tokens,
      std::size_t* completion_tokens,
      NpuVisionTelemetry* telemetry,
      std::string* error);

  /// Optional disk persistence directory for NPU prefix snapshots.
  void SetPrefixCacheDiskDir(const std::string& dir,
                             std::size_t budget_bytes = 0);
  [[nodiscard]] mbufo::core::npu::NpuPrefixCacheStats PrefixCacheStats() const;

  [[nodiscard]] bool RunVisionEmbed(const std::string& requested_model,
                                    std::span<const std::uint8_t> image_bytes,
                                    std::string* used_model,
                                    std::vector<float>* embedding,
                                    std::string* error);

private:
  struct Impl;
  Impl* impl() const;
};

NpuVisionService& GlobalNpuVisionService();

}  // namespace mbufo::server
