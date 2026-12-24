#ifndef MBUFO_SERVER_IMAGE_JOBS_HPP_
#define MBUFO_SERVER_IMAGE_JOBS_HPP_

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "src/cli/serve/image_api.hpp"

namespace mbufo::server {

enum class ImageJobStatus {
  kQueued,
  kInProgress,
  kCompleted,
  kFailed,
  kCancelled
};

[[nodiscard]] std::string_view ToString(ImageJobStatus status) noexcept;

struct ImageJobRequest {
  std::string model;
  std::string prompt;
  int width{0};  // 0 x 0 = the model default size
  int height{0};
  int steps{0};  // 0 = backend default
  std::uint64_t seed{0};
  bool has_seed{false};
};

struct ImageJobSnapshot {
  std::string id;
  ImageJobStatus status{ImageJobStatus::kQueued};
  int progress{0};
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  std::int64_t expires_at{0};
  std::string model;
  std::string error_code;
  std::string error_message;
};

struct ImageJobContent {
  std::filesystem::path path;
  std::string media_type{"image/png"};
  std::uint64_t bytes{0};
};

enum class ImageJobResult {
  kOk,
  kInvalid,
  kQueueFull,
  kNotFound,
  kNotReady,
  kExpired,
  kIoError,
};

struct ImageJobCreateOutcome {
  ImageJobResult result{ImageJobResult::kIoError};
  std::optional<ImageJobSnapshot> job;
  std::string error;
};

struct ImageJobLookupOutcome {
  ImageJobResult result{ImageJobResult::kNotFound};
  std::optional<ImageJobSnapshot> job;
  std::string error;
};

struct ImageJobContentOutcome {
  ImageJobResult result{ImageJobResult::kNotFound};
  std::optional<ImageJobContent> content;
  std::string error;
};

struct ImageJobServiceOptions {
  std::filesystem::path storage_root{"image-jobs"};
  std::size_t queue_capacity{1};
  std::chrono::seconds artifact_ttl{3600};
  std::function<std::string()> id_factory;
  std::function<std::int64_t()> now;
  /// Test seam: generate into `directory` (must write output.png there).
  /// Empty = use the bound ImageService.
  std::function<bool(const ImageJobRequest&, const std::filesystem::path&,
                     const std::function<bool()>&, std::string*)>
      runner;
};

class ImageJobService {
public:
  ImageJobService(ImageJobServiceOptions options,
                  std::shared_ptr<ImageService> service);
  ~ImageJobService();
  ImageJobService(const ImageJobService&) = delete;
  ImageJobService& operator=(const ImageJobService&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] std::string initialization_error() const;
  [[nodiscard]] std::string model_id() const;

  [[nodiscard]] ImageJobCreateOutcome Create(const ImageJobRequest& request);
  [[nodiscard]] ImageJobLookupOutcome Get(std::string_view id);
  [[nodiscard]] ImageJobContentOutcome Content(std::string_view id);
  [[nodiscard]] ImageJobLookupOutcome Delete(std::string_view id);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_IMAGE_JOBS_HPP_
