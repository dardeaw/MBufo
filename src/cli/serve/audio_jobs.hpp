#ifndef MBUFO_SERVER_AUDIO_JOBS_HPP_
#define MBUFO_SERVER_AUDIO_JOBS_HPP_

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include "src/cli/serve/yue2_service.hpp"

namespace mbufo::server {

enum class AudioJobStatus : std::uint8_t {
  kQueued,
  kInProgress,
  kCompleted,
  kFailed,
  kCancelled,
};

[[nodiscard]] std::string_view ToString(AudioJobStatus status) noexcept;

enum class AudioJobResult : std::uint8_t {
  kOk,
  kInvalid,
  kQueueFull,
  kNotFound,
  kNotReady,
  kExpired,
  kIoError,
};

struct AudioJobRequest {
  std::string model{"YuE2-3B"};
  std::string prompt;
  std::string lyrics;
  std::string score;
  bool plan_only{false};
  std::optional<float> guidance;
  std::optional<std::uint64_t> seed;
  std::optional<int> steps;
  std::optional<double> duration_seconds;
  models::yue2::Planning planning{models::yue2::Planning::kFull};
  models::yue2::Sampling abc;
  models::yue2::Sampling semantic;
};

struct AudioJobSnapshot {
  std::string id;
  AudioJobStatus status{AudioJobStatus::kQueued};
  int progress{0};
  std::int64_t created_at{0};
  std::int64_t completed_at{0};
  std::int64_t expires_at{0};
  std::string model;
  std::string output_format{"wav"};
  std::string error_code;
  std::string error_message;
  // Completed plan-only jobs carry the score instead of audio.
  bool plan_only{false};
  std::string stage;
};

struct AudioJobContent {
  std::filesystem::path path;
  std::string media_type;
  std::uint64_t bytes{0};
};

struct AudioJobServiceOptions {
  std::filesystem::path storage_root;
  std::size_t queue_capacity{1};
  std::chrono::seconds artifact_ttl{std::chrono::hours(1)};
  std::function<std::string()> id_factory;
  std::function<std::int64_t()> now;
  /// Runs one generation. `progress(stage, done, total)` reports stages;
  /// `is_cancelled()` aborts between stages. Writes the WAV (or, for
  /// plan-only, returns via `score_out`) and returns false with `error`
  /// on failure. Tests substitute a fake.
  std::function<bool(const AudioJobRequest&, const std::filesystem::path&,
                     const std::function<bool()>&,
                     const std::function<void(std::string_view, std::uint64_t,
                                              std::uint64_t)>&,
                     std::string*, std::string*)>
      runner;
};

struct AudioJobCreateResult {
  AudioJobResult result{AudioJobResult::kInvalid};
  std::optional<AudioJobSnapshot> job;
  std::string error;
};

struct AudioJobLookupResult {
  AudioJobResult result{AudioJobResult::kNotFound};
  std::optional<AudioJobSnapshot> job;
  std::string error;
};

struct AudioJobContentResult {
  AudioJobResult result{AudioJobResult::kNotFound};
  std::optional<AudioJobContent> content;
  std::optional<std::string> score;
  std::string error;
};

class AudioJobService {
public:
  explicit AudioJobService(AudioJobServiceOptions options,
                           std::shared_ptr<Yue2Service> service);
  ~AudioJobService();

  AudioJobService(const AudioJobService&) = delete;
  AudioJobService& operator=(const AudioJobService&) = delete;
  AudioJobService(AudioJobService&&) = delete;
  AudioJobService& operator=(AudioJobService&&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] std::string initialization_error() const;
  [[nodiscard]] std::string model_id() const;
  [[nodiscard]] AudioJobCreateResult Create(const AudioJobRequest& request);
  [[nodiscard]] AudioJobLookupResult Get(std::string_view id);
  [[nodiscard]] AudioJobContentResult Content(std::string_view id);
  [[nodiscard]] AudioJobLookupResult Delete(std::string_view id);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_AUDIO_JOBS_HPP_
