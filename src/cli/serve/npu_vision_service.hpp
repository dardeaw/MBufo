#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"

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
