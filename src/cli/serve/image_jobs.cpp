#include "src/cli/serve/image_jobs.hpp"

#include "src/core/platform/os_info.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <fstream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <ranges>
#include <sstream>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/logging.hpp"
#include "src/core/json.hpp"

namespace mbufo::server {
namespace {

std::string RandomImageId() {
  std::array<unsigned char, 12> bytes{};
  std::random_device random;
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(random());
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "img_";
  id.reserve(4 + bytes.size() * 2U);
  for (const unsigned char byte : bytes) {
    id.push_back(kHex[byte >> 4U]);
    id.push_back(kHex[byte & 0xFU]);
  }
  return id;
}

std::int64_t UnixNow() {
  return std::chrono::duration_cast<std::chrono::seconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

bool IsImageId(std::string_view id) {
  if (!id.starts_with("img_") || id.size() != 28) {
    return false;
  }
  return std::ranges::all_of(id.substr(4), [](char value) {
    return (value >= '0' && value <= '9') || (value >= 'a' && value <= 'f');
  });
}

bool IsStrictDescendant(const std::filesystem::path& root,
                        const std::filesystem::path& candidate) {
  auto root_iterator = root.begin();
  auto candidate_iterator = candidate.begin();
  for (; root_iterator != root.end() && candidate_iterator != candidate.end();
       ++root_iterator, ++candidate_iterator) {
    if (*root_iterator != *candidate_iterator) {
      return false;
    }
  }
  return root_iterator == root.end() && candidate_iterator != candidate.end();
}

bool IsSafeRegularContent(const std::filesystem::path& storage_root,
                          const std::filesystem::path& candidate,
                          std::uint64_t* bytes = nullptr) {
  std::error_code filesystem_error;
  const std::filesystem::file_status content_status =
      std::filesystem::symlink_status(candidate, filesystem_error);
  if (filesystem_error || std::filesystem::is_symlink(content_status) ||
      !std::filesystem::is_regular_file(content_status)) {
    return false;
  }
  const std::filesystem::path canonical_content =
      std::filesystem::canonical(candidate, filesystem_error);
  if (filesystem_error ||
      !IsStrictDescendant(storage_root, canonical_content)) {
    return false;
  }
  if (bytes != nullptr) {
    *bytes = std::filesystem::file_size(candidate, filesystem_error);
    if (filesystem_error) {
      return false;
    }
  }
  return true;
}

std::uint64_t NextFileNonce() {
  static std::atomic_uint64_t nonce{0};
  return nonce.fetch_add(1, std::memory_order_relaxed);
}

bool WriteAtomicBytes(const std::filesystem::path& path,
                      const std::vector<std::uint8_t>& contents,
                      std::string* error) {
  std::error_code filesystem_error;
  std::filesystem::create_directories(path.parent_path(), filesystem_error);
  if (filesystem_error) {
    if (error != nullptr) {
      *error =
          "cannot create image job directory: " + filesystem_error.message();
    }
    return false;
  }
  const std::filesystem::path partial = path.string() + ".mbufo-partial-" +
                                        std::to_string(platform::ProcessId()) + "-" +
                                        std::to_string(NextFileNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(contents.data()),
                 static_cast<std::streamsize>(contents.size()));
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      if (error != nullptr) {
        *error = "cannot write image job artifact";
      }
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    if (error != nullptr) {
      *error =
          "cannot publish image job artifact: " + filesystem_error.message();
    }
    return false;
  }
  return true;
}

std::string SnapshotJson(const ImageJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["schema"] = "mbufo.image-job.v1";
  root["id"] = snapshot.id;
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  root["model"] = snapshot.model;
  if (!snapshot.error_code.empty()) {
    json::Value error = json::Value::object();
    error["code"] = snapshot.error_code;
    error["message"] = snapshot.error_message;
    root["error"] = std::move(error);
  } else {
    root["error"] = json::Value();
  }
  return root.dump() + "\n";
}

}  // namespace

std::string_view ToString(ImageJobStatus status) noexcept {
  switch (status) {
    case ImageJobStatus::kQueued:
      return "queued";
    case ImageJobStatus::kInProgress:
      return "in_progress";
    case ImageJobStatus::kCompleted:
      return "completed";
    case ImageJobStatus::kFailed:
      return "failed";
    case ImageJobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

struct ImageJobService::Impl {
  struct Job {
    ImageJobSnapshot snapshot;
    ImageJobRequest request;
    std::filesystem::path directory;
    std::filesystem::path content_path;
    std::atomic<bool> cancelled{false};
    bool deleted{false};
  };

  Impl(ImageJobServiceOptions supplied, std::shared_ptr<ImageService> service)
      : options(std::move(supplied)), image_service(std::move(service)) {
    if (!options.id_factory) {
      options.id_factory = RandomImageId;
    }
    if (!options.now) {
      options.now = UnixNow;
    }
    if (options.storage_root.empty() || options.queue_capacity == 0 ||
        options.artifact_ttl <= std::chrono::seconds::zero()) {
      initialization_error = "invalid image job configuration";
      return;
    }
    if (!options.runner && image_service == nullptr) {
      initialization_error = "image service is unavailable";
      return;
    }
    std::error_code filesystem_error;
    std::filesystem::create_directories(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot create image job storage: " + filesystem_error.message();
      return;
    }
    canonical_storage_root =
        std::filesystem::canonical(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot resolve image job storage: " + filesystem_error.message();
      return;
    }
    options.storage_root = canonical_storage_root;
    RecoverJobs();
    if (!initialization_error.empty()) {
      return;
    }
    worker = std::jthread([this](const std::stop_token& stop) { Run(stop); });
    ready = true;
  }

  Impl(const Impl&) = delete;
  Impl& operator=(const Impl&) = delete;
  Impl(Impl&&) = delete;
  Impl& operator=(Impl&&) = delete;

  ~Impl() {
    if (worker.joinable()) {
      worker.request_stop();
      {
        const std::lock_guard<std::mutex> lock(mutex);
        if (active != nullptr) {
          active->cancelled.store(true);
        }
        for (const auto& job : queue) {
          job->cancelled.store(true);
        }
      }
      condition.notify_all();
      worker.join();
    }
  }

  bool Persist(const ImageJobSnapshot& snapshot, std::string* error = nullptr) {
    const std::string json = SnapshotJson(snapshot);
    const std::vector<std::uint8_t> bytes(json.begin(), json.end());
    return WriteAtomicBytes(options.storage_root / snapshot.id / "job.json",
                            bytes, error);
  }

  void RecoverJobs() {
    std::error_code filesystem_error;
    const std::int64_t now_value = options.now();
    for (const auto& entry : std::filesystem::directory_iterator(
             options.storage_root, filesystem_error)) {
      if (filesystem_error) {
        initialization_error =
            "cannot inspect image job storage: " + filesystem_error.message();
        return;
      }
      const std::filesystem::file_status entry_status =
          entry.symlink_status(filesystem_error);
      if (filesystem_error) {
        initialization_error =
            "cannot inspect image job entry: " + filesystem_error.message();
        return;
      }
      const std::string directory_id = entry.path().filename().string();
      if (std::filesystem::is_symlink(entry_status) ||
          !std::filesystem::is_directory(entry_status) ||
          !IsImageId(directory_id)) {
        continue;
      }
      for (const auto& child : std::filesystem::directory_iterator(
               entry.path(), filesystem_error)) {
        if (filesystem_error) {
          break;
        }
        if (child.path().filename().string().find(".mbufo-partial-") !=
            std::string::npos) {
          std::filesystem::remove_all(child.path(), filesystem_error);
          filesystem_error.clear();
        }
      }
      const std::filesystem::path metadata = entry.path() / "job.json";
      std::ifstream input(metadata, std::ios::binary);
      const std::string text((std::istreambuf_iterator<char>(input)),
                             std::istreambuf_iterator<char>());
      if (text.empty()) {
        std::filesystem::remove_all(entry.path(), filesystem_error);
        filesystem_error.clear();
        continue;
      }
      try {
        const json::Value value = json::parse(text);
        auto job = std::make_shared<Job>();
        job->snapshot.id = value.member_str("id");
        job->snapshot.model = value.member_str("model");
        const double progress = value.member_double("progress", -1);
        const double created_at = value.member_double("created_at", -1);
        const double completed_at = value.member_double("completed_at", -1);
        const double expires_at = value.member_double("expires_at", -1);
        job->directory = entry.path();
        const bool valid_numbers =
            std::isfinite(progress) && std::floor(progress) == progress &&
            progress == 100.0 && std::isfinite(created_at) &&
            std::floor(created_at) == created_at && created_at > 0.0 &&
            created_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max()) &&
            std::isfinite(completed_at) &&
            std::floor(completed_at) == completed_at &&
            completed_at >= created_at &&
            completed_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max()) &&
            std::isfinite(expires_at) && std::floor(expires_at) == expires_at &&
            expires_at > completed_at &&
            expires_at <=
                static_cast<double>(std::numeric_limits<std::int64_t>::max());
        if (value.member_str("schema") != "mbufo.image-job.v1" ||
            !IsImageId(job->snapshot.id) || job->snapshot.id != directory_id ||
            !valid_numbers || expires_at <= static_cast<double>(now_value) ||
            value.member_str("status") != "completed") {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.progress = static_cast<int>(progress);
        job->snapshot.created_at = static_cast<std::int64_t>(created_at);
        job->snapshot.completed_at = static_cast<std::int64_t>(completed_at);
        job->snapshot.expires_at = static_cast<std::int64_t>(expires_at);
        job->content_path = entry.path() / "output.png";
        if (!IsSafeRegularContent(canonical_storage_root, job->content_path)) {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.status = ImageJobStatus::kCompleted;
        jobs.emplace(job->snapshot.id, std::move(job));
      } catch (...) {
        std::filesystem::remove_all(entry.path(), filesystem_error);
        filesystem_error.clear();
      }
    }
  }

  void SweepExpiredLocked() {
    const std::int64_t now_value = options.now();
    for (auto iterator = jobs.begin(); iterator != jobs.end();) {
      const auto& job = iterator->second;
      if (job->snapshot.expires_at > 0 &&
          job->snapshot.expires_at <= now_value &&
          job->snapshot.status != ImageJobStatus::kInProgress &&
          job->snapshot.status != ImageJobStatus::kQueued) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
        iterator = jobs.erase(iterator);
      } else {
        ++iterator;
      }
    }
  }

  bool RunGeneration(const ImageJobRequest& request,
                     const std::filesystem::path& directory,
                     const std::function<bool()>& is_cancelled,
                     std::string* error) {
    ImageService::Request generation;
    generation.prompt = request.prompt;
    const bool default_size = request.width == 0 && request.height == 0;
    generation.width =
        default_size ? image_service->default_width() : request.width;
    generation.height =
        default_size ? image_service->default_height() : request.height;
    generation.steps =
        request.steps > 0 ? request.steps : image_service->default_steps();
    generation.seed = request.seed;
    ImageService::Result result;
    try {
      result = image_service->Generate(generation, is_cancelled);
    } catch (const std::exception& exception) {
      *error = exception.what();
      return false;
    }
    const std::vector<std::uint8_t> png =
        models::qwen_image_21::EncodePng(result.image);
    if (png.empty()) {
      *error = "image backend produced an empty PNG";
      return false;
    }
    return WriteAtomicBytes(directory / "output.png", png, error);
  }

  void Run(const std::stop_token& stop) {
    while (!stop.stop_requested()) {
      std::shared_ptr<Job> job;
      {
        std::unique_lock<std::mutex> lock(mutex);
        condition.wait(lock,
                       [&] { return stop.stop_requested() || !queue.empty(); });
        if (stop.stop_requested()) {
          break;
        }
        job = queue.front();
        queue.pop_front();
        if (job->deleted) {
          continue;
        }
        active = job;
        job->snapshot.status = ImageJobStatus::kInProgress;
        job->snapshot.progress = 1;
        std::string persist_error;
        if (!Persist(job->snapshot, &persist_error)) {
          active.reset();
          job->snapshot.status = ImageJobStatus::kFailed;
          job->snapshot.completed_at = options.now();
          job->snapshot.expires_at =
              job->snapshot.completed_at + options.artifact_ttl.count();
          job->snapshot.error_code = "storage_error";
          job->snapshot.error_message = "cannot persist image job transition";
          (void)Persist(job->snapshot);
          condition.notify_all();
          continue;
        }
      }

      const auto start_time = std::chrono::steady_clock::now();
      Logger::Info("image", "job=" + job->snapshot.id + " event=started " +
                                Logger::MemoryStatus());
      std::string error;
      bool success = false;
      try {
        if (options.runner) {
          success = options.runner(
              job->request, job->directory,
              [job] { return job->cancelled.load(); }, &error);
        } else {
          success = RunGeneration(
              job->request, job->directory,
              [job] { return job->cancelled.load(); }, &error);
        }
      } catch (const std::exception& exception) {
        error = exception.what();
      } catch (...) {
        error = "image backend failed unexpectedly";
      }
      const bool cancelled = job->cancelled.load();
      if (!success && !cancelled) {
        Logger::Error("image", "job=" + job->snapshot.id +
                                   " event=backend_failed detail=" + error);
      }

      bool output_ready = success && !cancelled;
      std::filesystem::path content_path;
      if (output_ready) {
        content_path = job->directory / "output.png";
        output_ready =
            IsSafeRegularContent(canonical_storage_root, content_path);
      }

      ImageJobSnapshot snapshot;
      bool deleted = false;
      {
        const std::lock_guard<std::mutex> lock(mutex);
        active.reset();
        deleted = job->deleted;
        if (!deleted) {
          const std::int64_t completed_at = options.now();
          snapshot = job->snapshot;
          snapshot.completed_at = completed_at;
          snapshot.expires_at = completed_at + options.artifact_ttl.count();
          if (output_ready) {
            snapshot.status = ImageJobStatus::kCompleted;
            snapshot.progress = 100;
          } else if (cancelled) {
            snapshot.status = ImageJobStatus::kCancelled;
            snapshot.error_code = "cancelled";
            snapshot.error_message = "image generation was cancelled";
          } else {
            snapshot.status = ImageJobStatus::kFailed;
            snapshot.error_code = "generation_failed";
            snapshot.error_message =
                error.empty() ? "image generation failed" : error;
          }
          std::string persist_error;
          if (!Persist(snapshot, &persist_error)) {
            snapshot.status = ImageJobStatus::kFailed;
            snapshot.progress = std::min(snapshot.progress, 99);
            snapshot.error_code = "storage_error";
            snapshot.error_message = "cannot persist image job completion";
            (void)Persist(snapshot);
          }
          job->snapshot = snapshot;
          if (snapshot.status == ImageJobStatus::kCompleted) {
            job->content_path = std::move(content_path);
          }
        }
      }
      Logger::Log(snapshot.status == ImageJobStatus::kFailed ? LogLevel::kError
                                                             : LogLevel::kInfo,
                  "image",
                  "job=" + job->snapshot.id + " event=finished state=" +
                      (deleted ? std::string("deleted")
                               : std::string(ToString(snapshot.status))) +
                      " elapsed_ms=" +
                      std::to_string(
                          std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - start_time)
                              .count()) +
                      " error_code=" + snapshot.error_code + " " +
                      Logger::MemoryStatus());
      if (deleted) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
      } else if (snapshot.status != ImageJobStatus::kCompleted) {
        std::error_code ignored;
        std::filesystem::remove(job->directory / "output.png", ignored);
      }
      condition.notify_all();
    }
  }

  ImageJobServiceOptions options;
  std::shared_ptr<ImageService> image_service;
  bool ready{false};
  std::string initialization_error;
  std::filesystem::path canonical_storage_root;
  std::mutex mutex;
  std::condition_variable condition;
  std::map<std::string, std::shared_ptr<Job>, std::less<>> jobs;
  std::deque<std::shared_ptr<Job>> queue;
  std::shared_ptr<Job> active;
  std::jthread worker;
};

ImageJobService::ImageJobService(ImageJobServiceOptions options,
                                 std::shared_ptr<ImageService> service)
    : impl_(std::make_unique<Impl>(std::move(options), std::move(service))) {}

ImageJobService::~ImageJobService() = default;

bool ImageJobService::ready() const noexcept {
  return impl_ != nullptr && impl_->ready;
}

std::string ImageJobService::initialization_error() const {
  return impl_ == nullptr ? "image job service is unavailable"
                          : impl_->initialization_error;
}

std::string ImageJobService::model_id() const {
  return impl_ && impl_->image_service ? impl_->image_service->model_id()
                                       : std::string{};
}

ImageJobCreateOutcome ImageJobService::Create(const ImageJobRequest& request) {
  if (!ready()) {
    return {.result = ImageJobResult::kIoError,
            .job = std::nullopt,
            .error = initialization_error()};
  }
  if (request.model != model_id() || request.prompt.empty() ||
      request.prompt.find('\0') != std::string::npos || request.width < 0 ||
      request.height < 0 || (request.width == 0) != (request.height == 0) ||
      request.width % 16 != 0 || request.height % 16 != 0 ||
      request.steps < 0 || request.steps > 100) {
    return {.result = ImageJobResult::kInvalid,
            .job = std::nullopt,
            .error = "invalid image job request"};
  }

  auto job = std::make_shared<Impl::Job>();
  job->request = request;
  job->snapshot.id = impl_->options.id_factory();
  job->snapshot.status = ImageJobStatus::kQueued;
  job->snapshot.created_at = impl_->options.now();
  job->snapshot.model = request.model;
  if (!IsImageId(job->snapshot.id)) {
    return {.result = ImageJobResult::kInvalid,
            .job = std::nullopt,
            .error = "image job ID factory returned an invalid ID"};
  }
  job->directory = impl_->options.storage_root / job->snapshot.id;

  ImageJobSnapshot admitted;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    if (impl_->queue.size() >= impl_->options.queue_capacity) {
      return {.result = ImageJobResult::kQueueFull,
              .job = std::nullopt,
              .error = "image queue is full"};
    }
    if (impl_->jobs.contains(job->snapshot.id)) {
      return {.result = ImageJobResult::kInvalid,
              .job = std::nullopt,
              .error = "duplicate image job ID"};
    }
    std::error_code filesystem_error;
    const bool directory_exists =
        std::filesystem::exists(job->directory, filesystem_error);
    if (filesystem_error) {
      return {.result = ImageJobResult::kIoError,
              .job = std::nullopt,
              .error = "cannot inspect image job destination"};
    }
    if (directory_exists) {
      return {.result = ImageJobResult::kInvalid,
              .job = std::nullopt,
              .error = "image job destination already exists"};
    }
    impl_->jobs.emplace(job->snapshot.id, job);
    impl_->queue.push_back(job);
    std::string persist_error;
    if (!impl_->Persist(job->snapshot, &persist_error)) {
      impl_->queue.pop_back();
      impl_->jobs.erase(job->snapshot.id);
      std::error_code ignored;
      std::filesystem::remove_all(job->directory, ignored);
      return {.result = ImageJobResult::kIoError,
              .job = std::nullopt,
              .error = std::move(persist_error)};
    }
    admitted = job->snapshot;
  }
  Logger::Info("image", "job=" + admitted.id + " event=queued");
  impl_->condition.notify_one();
  return {
      .result = ImageJobResult::kOk, .job = std::move(admitted), .error = {}};
}

ImageJobLookupOutcome ImageJobService::Get(std::string_view id) {
  if (!IsImageId(id)) {
    return {.result = ImageJobResult::kNotFound,
            .job = std::nullopt,
            .error = "image job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  const auto iterator = impl_->jobs.find(id);
  if (iterator == impl_->jobs.end()) {
    return {.result = ImageJobResult::kNotFound,
            .job = std::nullopt,
            .error = "image job not found"};
  }
  return {.result = ImageJobResult::kOk,
          .job = iterator->second->snapshot,
          .error = {}};
}

ImageJobContentOutcome ImageJobService::Content(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = ImageJobResult::kNotFound,
              .content = std::nullopt,
              .error = "image job not found"};
    }
    job = iterator->second;
    if (job->snapshot.status != ImageJobStatus::kCompleted) {
      return {.result = ImageJobResult::kNotReady,
              .content = std::nullopt,
              .error = "image content is not ready"};
    }
  }
  std::uint64_t bytes = 0;
  if (!IsSafeRegularContent(impl_->canonical_storage_root, job->content_path,
                            &bytes)) {
    return {.result = ImageJobResult::kIoError,
            .content = std::nullopt,
            .error = "image content is unavailable"};
  }
  return {.result = ImageJobResult::kOk,
          .content = ImageJobContent{.path = job->content_path,
                                     .media_type = "image/png",
                                     .bytes = bytes},
          .error = {}};
}

ImageJobLookupOutcome ImageJobService::Delete(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  ImageJobSnapshot snapshot;
  bool was_active = false;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = ImageJobResult::kNotFound,
              .job = std::nullopt,
              .error = "image job not found"};
    }
    job = iterator->second;
    snapshot = job->snapshot;
    job->deleted = true;
    job->cancelled.store(true);
    was_active = impl_->active == job;
    std::erase(impl_->queue, job);
    impl_->jobs.erase(iterator);
  }
  if (!was_active) {
    std::error_code ignored;
    std::filesystem::remove_all(job->directory, ignored);
  }
  impl_->condition.notify_all();
  return {
      .result = ImageJobResult::kOk, .job = std::move(snapshot), .error = {}};
}

}  // namespace mbufo::server
