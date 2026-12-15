#include "src/cli/serve/audio_jobs.hpp"

#include <unistd.h>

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

#include "src/cli/serve/audio_stream.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/core/json.hpp"

namespace mbufo::server {
namespace {

std::string RandomAudioId() {
  std::array<unsigned char, 12> bytes{};
  std::random_device random;
  for (unsigned char& byte : bytes) {
    byte = static_cast<unsigned char>(random());
  }
  static constexpr char kHex[] = "0123456789abcdef";
  std::string id = "audio_";
  id.reserve(6 + bytes.size() * 2U);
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

bool IsAudioId(std::string_view id) {
  if (!id.starts_with("audio_") || id.size() != 30) {
    return false;
  }
  return std::ranges::all_of(id.substr(6), [](char value) {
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

bool WriteAtomic(const std::filesystem::path& path, std::string_view contents,
                 std::string* error) {
  std::error_code filesystem_error;
  std::filesystem::create_directories(path.parent_path(), filesystem_error);
  if (filesystem_error) {
    if (error != nullptr) {
      *error =
          "cannot create audio job directory: " + filesystem_error.message();
    }
    return false;
  }
  const std::filesystem::path partial = path.string() + ".mbufo-partial-" +
                                        std::to_string(getpid()) + "-" +
                                        std::to_string(NextFileNonce());
  {
    std::ofstream output(partial, std::ios::binary | std::ios::trunc);
    output.write(contents.data(),
                 static_cast<std::streamsize>(contents.size()));
    if (!output) {
      std::filesystem::remove(partial, filesystem_error);
      if (error != nullptr) {
        *error = "cannot write audio job metadata";
      }
      return false;
    }
  }
  std::filesystem::rename(partial, path, filesystem_error);
  if (filesystem_error) {
    std::filesystem::remove(partial, filesystem_error);
    if (error != nullptr) {
      *error =
          "cannot publish audio job metadata: " + filesystem_error.message();
    }
    return false;
  }
  return true;
}

std::string SnapshotJson(const AudioJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["schema"] = "mbufo.audio-job.v1";
  root["id"] = snapshot.id;
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  root["model"] = snapshot.model;
  root["output_format"] = snapshot.output_format;
  root["plan_only"] = snapshot.plan_only;
  root["stage"] = snapshot.stage;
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

int StageProgress(std::string_view stage, std::uint64_t done,
                  std::uint64_t total) {
  const auto scaled = [](int begin, int end, std::uint64_t done,
                        std::uint64_t total) {
    if (total <= 0) {
      return begin;
    }
    const std::uint64_t bounded = std::min(done, total);
    return begin +
           static_cast<int>((end - begin) * bounded / total);
  };
  if (stage == "plan") {
    // Token counts are open-ended; report a slow ramp to the band top.
    return total > 0 ? scaled(2, 25, done, total) : 10;
  }
  if (stage == "semantic") {
    return total > 0 ? scaled(25, 40, done, total) : 32;
  }
  if (stage == "acoustic") {
    return scaled(40, 90, done, total);
  }
  if (stage == "decode") {
    return scaled(90, 98, done, total);
  }
  return 1;
}

// PCM16 WAV (44-byte header), same encoding as the one-shot CLI.
bool EncodeWav(const Yue2Result& result, std::string* wav) {
  if (result.sample_rate == 0 || result.samples.empty()) {
    return false;
  }
  const std::uint32_t channels = result.channels == 0 ? 2 : result.channels;
  const std::string pcm = EncodePcm16(result.samples);
  if (pcm.empty()) {
    return false;
  }
  const std::uint16_t block_align = static_cast<std::uint16_t>(channels * 2);
  const auto data_bytes = static_cast<std::uint32_t>(pcm.size());
  wav->clear();
  wav->reserve(44U + data_bytes);
  const auto put32 = [wav](std::uint32_t v) {
    wav->push_back(static_cast<char>(v & 0xFF));
    wav->push_back(static_cast<char>((v >> 8) & 0xFF));
    wav->push_back(static_cast<char>((v >> 16) & 0xFF));
    wav->push_back(static_cast<char>((v >> 24) & 0xFF));
  };
  const auto put16 = [wav](std::uint16_t v) {
    wav->push_back(static_cast<char>(v & 0xFF));
    wav->push_back(static_cast<char>((v >> 8) & 0xFF));
  };
  wav->append("RIFF", 4);
  put32(36U + data_bytes);
  wav->append("WAVEfmt ", 8);
  put32(16);
  put16(1);
  put16(static_cast<std::uint16_t>(channels));
  put32(result.sample_rate);
  put32(result.sample_rate * block_align);
  put16(block_align);
  put16(16);
  wav->append("data", 4);
  put32(data_bytes);
  *wav += pcm;
  return true;
}

}  // namespace

std::string_view ToString(AudioJobStatus status) noexcept {
  switch (status) {
    case AudioJobStatus::kQueued:
      return "queued";
    case AudioJobStatus::kInProgress:
      return "in_progress";
    case AudioJobStatus::kCompleted:
      return "completed";
    case AudioJobStatus::kFailed:
      return "failed";
    case AudioJobStatus::kCancelled:
      return "cancelled";
  }
  return "failed";
}

struct AudioJobService::Impl {
  struct Job {
    AudioJobSnapshot snapshot;
    AudioJobRequest request;
    std::filesystem::path directory;
    std::filesystem::path content_path;
    std::atomic<bool> cancelled{false};
    bool deleted{false};
    std::string logged_stage;
    int logged_bucket{-1};
  };

  Impl(AudioJobServiceOptions supplied, std::shared_ptr<Yue2Service> service)
      : options(std::move(supplied)), yue2(std::move(service)) {
    if (!options.id_factory) {
      options.id_factory = RandomAudioId;
    }
    if (!options.now) {
      options.now = UnixNow;
    }
    if (options.storage_root.empty() || options.queue_capacity == 0 ||
        options.artifact_ttl <= std::chrono::seconds::zero()) {
      initialization_error = "invalid YuE2 audio job configuration";
      return;
    }
    if (!options.runner && (yue2 == nullptr || !yue2->ready())) {
      initialization_error = yue2 == nullptr
                                 ? "YuE2 audio service is unavailable"
                                 : yue2->initialization_error();
      return;
    }
    std::error_code filesystem_error;
    std::filesystem::create_directories(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot create audio job storage: " + filesystem_error.message();
      return;
    }
    canonical_storage_root =
        std::filesystem::canonical(options.storage_root, filesystem_error);
    if (filesystem_error) {
      initialization_error =
          "cannot resolve audio job storage: " + filesystem_error.message();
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

  bool Persist(const AudioJobSnapshot& snapshot, std::string* error = nullptr) {
    return WriteAtomic(options.storage_root / snapshot.id / "job.json",
                       SnapshotJson(snapshot), error);
  }

  void RecoverJobs() {
    std::error_code filesystem_error;
    const std::int64_t now_value = options.now();
    for (const auto& entry : std::filesystem::directory_iterator(
             options.storage_root, filesystem_error)) {
      if (filesystem_error) {
        initialization_error =
            "cannot inspect audio job storage: " + filesystem_error.message();
        return;
      }
      const std::filesystem::file_status entry_status =
          entry.symlink_status(filesystem_error);
      if (filesystem_error) {
        initialization_error =
            "cannot inspect audio job entry: " + filesystem_error.message();
        return;
      }
      const std::string directory_id = entry.path().filename().string();
      if (std::filesystem::is_symlink(entry_status) ||
          !std::filesystem::is_directory(entry_status) ||
          !IsAudioId(directory_id)) {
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
        job->snapshot.output_format = value.member_str("output_format");
        job->snapshot.plan_only =
            value.find("plan_only") != nullptr
                ? value.find("plan_only")->as_bool(false)
                : false;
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
        if (value.member_str("schema") != "mbufo.audio-job.v1" ||
            !IsAudioId(job->snapshot.id) || job->snapshot.id != directory_id ||
            job->snapshot.output_format != "wav" || !valid_numbers ||
            expires_at <= static_cast<double>(now_value) ||
            value.member_str("status") != "completed") {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.progress = static_cast<int>(progress);
        job->snapshot.created_at = static_cast<std::int64_t>(created_at);
        job->snapshot.completed_at = static_cast<std::int64_t>(completed_at);
        job->snapshot.expires_at = static_cast<std::int64_t>(expires_at);
        job->content_path = entry.path() /
                            (job->snapshot.plan_only ? "score.txt" : "output.wav");
        if (!IsSafeRegularContent(canonical_storage_root, job->content_path)) {
          std::filesystem::remove_all(entry.path(), filesystem_error);
          filesystem_error.clear();
          continue;
        }
        job->snapshot.status = AudioJobStatus::kCompleted;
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
          job->snapshot.status != AudioJobStatus::kInProgress &&
          job->snapshot.status != AudioJobStatus::kQueued) {
        std::error_code ignored;
        std::filesystem::remove_all(job->directory, ignored);
        iterator = jobs.erase(iterator);
      } else {
        ++iterator;
      }
    }
  }

  void UpdateProgress(const std::shared_ptr<Job>& job, std::string_view stage,
                      std::uint64_t done, std::uint64_t total) {
    const std::lock_guard<std::mutex> lock(mutex);
    if (job->deleted || job->snapshot.status != AudioJobStatus::kInProgress) {
      return;
    }
    job->snapshot.stage = std::string(stage);
    job->snapshot.progress =
        std::max(job->snapshot.progress,
                 std::clamp(StageProgress(stage, done, total), 1, 99));
    const int bucket =
        total > 0 ? static_cast<int>(10LL * static_cast<long long>(done) /
                                       static_cast<long long>(total))
                  : 0;
    if (job->logged_stage != stage || bucket > job->logged_bucket) {
      job->logged_stage = stage;
      job->logged_bucket = bucket;
      Logger::Info("audio", "job=" + job->snapshot.id +
                                " event=progress stage=" + std::string(stage) +
                                " completed=" + std::to_string(done) +
                                " total=" + std::to_string(total) + " " +
                                Logger::MemoryStatus());
    }
  }

  // Default runner: Yue2Service::Generate + WAV encode to disk.
  bool RunGeneration(const AudioJobRequest& request,
                     const std::filesystem::path& directory,
                     const std::function<bool()>& is_cancelled,
                     const std::function<void(std::string_view, std::uint64_t,
                                              std::uint64_t)>& progress,
                     std::string* score_out, std::string* error) {
    const models::yue2::GenerationDefaults defaults =
        yue2->generation_defaults();
    Yue2Request yue2_request;
    yue2_request.prompt = request.prompt;
    yue2_request.lyrics = request.lyrics;
    yue2_request.score = request.score;
    yue2_request.plan_only = request.plan_only;
    yue2_request.planning = request.planning;
    yue2_request.guidance = request.guidance;
    yue2_request.seed = request.seed;
    yue2_request.steps = request.steps;
    yue2_request.duration_seconds = request.duration_seconds;
    // An untouched Sampling{} means "model defaults", matching the CLI.
    const auto is_default_sampling = [](const models::yue2::Sampling& s) {
      return s.temperature == models::yue2::Sampling{}.temperature &&
             s.top_p == models::yue2::Sampling{}.top_p &&
             s.top_k == models::yue2::Sampling{}.top_k &&
             s.repetition_penalty ==
                 models::yue2::Sampling{}.repetition_penalty &&
             s.penalty_window == models::yue2::Sampling{}.penalty_window &&
             s.min_tokens == models::yue2::Sampling{}.min_tokens &&
             s.max_tokens == models::yue2::Sampling{}.max_tokens;
    };
    yue2_request.abc =
        is_default_sampling(request.abc) ? defaults.abc : request.abc;
    yue2_request.semantic = is_default_sampling(request.semantic)
                                ? defaults.semantic
                                : request.semantic;
    Yue2Result result;
    const bool ok = yue2->Generate(
        yue2_request, is_cancelled,
        [&progress](std::string_view stage, std::uint64_t done,
                    std::uint64_t total) {
          progress(stage, done, total);
          return true;
        },
        &result, error);
    if (!ok) {
      return false;
    }
    if (request.plan_only) {
      *score_out = result.score;
      return true;
    }
    std::string wav;
    if (!EncodeWav(result, &wav)) {
      *error = "YuE2 produced invalid audio";
      return false;
    }
    return WriteAtomic(directory / "output.wav", wav, error);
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
        job->snapshot.status = AudioJobStatus::kInProgress;
        job->snapshot.progress = 1;
        std::string persist_error;
        if (!Persist(job->snapshot, &persist_error)) {
          active.reset();
          job->snapshot.status = AudioJobStatus::kFailed;
          job->snapshot.completed_at = options.now();
          job->snapshot.expires_at =
              job->snapshot.completed_at + options.artifact_ttl.count();
          job->snapshot.error_code = "storage_error";
          job->snapshot.error_message = "cannot persist audio job transition";
          (void)Persist(job->snapshot);
          condition.notify_all();
          continue;
        }
      }

      const auto start_time = std::chrono::steady_clock::now();
      Logger::Info("audio", "job=" + job->snapshot.id +
                                " event=started plan_only=" +
                                std::string(job->snapshot.plan_only ? "1" : "0") +
                                " " + Logger::MemoryStatus());
      std::string score;
      std::string error;
      bool success = false;
      try {
        if (options.runner) {
          success = options.runner(
              job->request, job->directory,
              [job] { return job->cancelled.load(); },
              [this, job](std::string_view stage, std::uint64_t done,
                          std::uint64_t total) {
                UpdateProgress(job, stage, done, total);
              },
              &score, &error);
        } else {
          success = RunGeneration(
              job->request, job->directory,
              [job] { return job->cancelled.load(); },
              [this, job](std::string_view stage, std::uint64_t done,
                          std::uint64_t total) {
                UpdateProgress(job, stage, done, total);
              },
              &score, &error);
        }
      } catch (const std::exception& exception) {
        error = exception.what();
      } catch (...) {
        error = "YuE2 generation backend failed unexpectedly";
      }
      const bool cancelled = job->cancelled.load();
      if (!success && !cancelled) {
        Logger::Error("audio", "job=" + job->snapshot.id +
                                   " event=backend_failed detail=" + error);
      }

      bool output_ready = success && !cancelled;
      if (output_ready && job->snapshot.plan_only &&
          !WriteAtomic(job->directory / "score.txt", score, &error)) {
        output_ready = false;
      }
      std::filesystem::path content_path;
      if (output_ready) {
        content_path = job->directory /
                       (job->snapshot.plan_only ? "score.txt" : "output.wav");
        output_ready = IsSafeRegularContent(canonical_storage_root, content_path);
      }

      AudioJobSnapshot snapshot;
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
          snapshot.stage.clear();
          if (output_ready) {
            snapshot.status = AudioJobStatus::kCompleted;
            snapshot.progress = 100;
          } else if (cancelled) {
            snapshot.status = AudioJobStatus::kCancelled;
            snapshot.error_code = "cancelled";
            snapshot.error_message = "audio generation was cancelled";
          } else {
            snapshot.status = AudioJobStatus::kFailed;
            snapshot.error_code = "generation_failed";
            snapshot.error_message =
                error.empty() ? "audio generation failed" : error;
          }
          std::string persist_error;
          if (!Persist(snapshot, &persist_error)) {
            snapshot.status = AudioJobStatus::kFailed;
            snapshot.progress = std::min(snapshot.progress, 99);
            snapshot.error_code = "storage_error";
            snapshot.error_message = "cannot persist audio job completion";
            (void)Persist(snapshot);
          }
          job->snapshot = snapshot;
          if (snapshot.status == AudioJobStatus::kCompleted) {
            job->content_path = std::move(content_path);
          }
        }
      }
      Logger::Log(snapshot.status == AudioJobStatus::kFailed ? LogLevel::kError
                                                             : LogLevel::kInfo,
                  "audio",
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
      } else if (snapshot.status != AudioJobStatus::kCompleted) {
        std::error_code ignored;
        std::filesystem::remove(job->directory / "output.wav", ignored);
        std::filesystem::remove(job->directory / "score.txt", ignored);
      }
      condition.notify_all();
    }
  }

  AudioJobServiceOptions options;
  std::shared_ptr<Yue2Service> yue2;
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

AudioJobService::AudioJobService(AudioJobServiceOptions options,
                                 std::shared_ptr<Yue2Service> service)
    : impl_(std::make_unique<Impl>(std::move(options), std::move(service))) {}

AudioJobService::~AudioJobService() = default;

bool AudioJobService::ready() const noexcept {
  return impl_ != nullptr && impl_->ready;
}

std::string AudioJobService::initialization_error() const {
  return impl_ == nullptr ? "audio job service is unavailable"
                          : impl_->initialization_error;
}

std::string AudioJobService::model_id() const {
  return impl_ && impl_->yue2 ? impl_->yue2->model_id() : "YuE2-3B";
}

AudioJobCreateResult AudioJobService::Create(const AudioJobRequest& request) {
  if (!ready()) {
    return {.result = AudioJobResult::kIoError,
            .job = std::nullopt,
            .error = initialization_error()};
  }
  if (request.model != model_id() || request.prompt.empty() ||
      request.prompt.find('\0') != std::string::npos ||
      request.lyrics.find('\0') != std::string::npos ||
      request.score.find('\0') != std::string::npos ||
      (request.guidance.has_value() &&
       (!std::isfinite(*request.guidance) || *request.guidance < 0)) ||
      (request.duration_seconds.has_value() &&
       (!std::isfinite(*request.duration_seconds) ||
        *request.duration_seconds <= 0)) ||
      (request.steps.has_value() && *request.steps <= 0)) {
    return {.result = AudioJobResult::kInvalid,
            .job = std::nullopt,
            .error = "invalid YuE2 audio job request"};
  }
  std::string sampling_error;
  if (!models::yue2::ValidateSampling(request.abc, &sampling_error) ||
      !models::yue2::ValidateSampling(request.semantic, &sampling_error)) {
    return {.result = AudioJobResult::kInvalid,
            .job = std::nullopt,
            .error = sampling_error};
  }

  auto job = std::make_shared<Impl::Job>();
  job->request = request;
  job->snapshot.id = impl_->options.id_factory();
  job->snapshot.status = AudioJobStatus::kQueued;
  job->snapshot.created_at = impl_->options.now();
  job->snapshot.model = request.model;
  job->snapshot.plan_only = request.plan_only;
  if (!IsAudioId(job->snapshot.id)) {
    return {.result = AudioJobResult::kInvalid,
            .job = std::nullopt,
            .error = "audio job ID factory returned an invalid ID"};
  }
  job->directory = impl_->options.storage_root / job->snapshot.id;

  AudioJobSnapshot admitted;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    if (impl_->queue.size() >= impl_->options.queue_capacity) {
      return {.result = AudioJobResult::kQueueFull,
              .job = std::nullopt,
              .error = "YuE2 audio queue is full"};
    }
    if (impl_->jobs.contains(job->snapshot.id)) {
      return {.result = AudioJobResult::kInvalid,
              .job = std::nullopt,
              .error = "duplicate audio job ID"};
    }
    std::error_code filesystem_error;
    const bool directory_exists =
        std::filesystem::exists(job->directory, filesystem_error);
    if (filesystem_error) {
      return {.result = AudioJobResult::kIoError,
              .job = std::nullopt,
              .error = "cannot inspect audio job destination"};
    }
    if (directory_exists) {
      return {.result = AudioJobResult::kInvalid,
              .job = std::nullopt,
              .error = "audio job destination already exists"};
    }
    impl_->jobs.emplace(job->snapshot.id, job);
    impl_->queue.push_back(job);
    std::string persist_error;
    if (!impl_->Persist(job->snapshot, &persist_error)) {
      impl_->queue.pop_back();
      impl_->jobs.erase(job->snapshot.id);
      std::error_code ignored;
      std::filesystem::remove_all(job->directory, ignored);
      return {.result = AudioJobResult::kIoError,
              .job = std::nullopt,
              .error = std::move(persist_error)};
    }
    admitted = job->snapshot;
  }
  Logger::Info("audio", "job=" + admitted.id + " event=queued");
  impl_->condition.notify_one();
  return {
      .result = AudioJobResult::kOk, .job = std::move(admitted), .error = {}};
}

AudioJobLookupResult AudioJobService::Get(std::string_view id) {
  if (!IsAudioId(id)) {
    return {.result = AudioJobResult::kNotFound,
            .job = std::nullopt,
            .error = "audio job not found"};
  }
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->SweepExpiredLocked();
  const auto iterator = impl_->jobs.find(id);
  if (iterator == impl_->jobs.end()) {
    return {.result = AudioJobResult::kNotFound,
            .job = std::nullopt,
            .error = "audio job not found"};
  }
  return {.result = AudioJobResult::kOk,
          .job = iterator->second->snapshot,
          .error = {}};
}

AudioJobContentResult AudioJobService::Content(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = AudioJobResult::kNotFound,
              .content = std::nullopt,
              .error = "audio job not found"};
    }
    job = iterator->second;
    if (job->snapshot.status != AudioJobStatus::kCompleted) {
      return {.result = AudioJobResult::kNotReady,
              .content = std::nullopt,
              .error = "audio content is not ready"};
    }
  }
  std::uint64_t bytes = 0;
  if (!IsSafeRegularContent(impl_->canonical_storage_root, job->content_path,
                            &bytes)) {
    return {.result = AudioJobResult::kIoError,
            .content = std::nullopt,
            .error = "audio content is unavailable"};
  }
  AudioJobContentResult result;
  result.result = AudioJobResult::kOk;
  result.content = AudioJobContent{
      .path = job->content_path,
      .media_type = job->snapshot.plan_only ? "text/plain; charset=utf-8"
                                             : "audio/wav",
      .bytes = bytes,
  };
  if (job->snapshot.plan_only) {
    std::ifstream input(job->content_path, std::ios::binary);
    std::string score((std::istreambuf_iterator<char>(input)),
                      std::istreambuf_iterator<char>());
    if (input.bad()) {
      return {.result = AudioJobResult::kIoError,
              .content = std::nullopt,
              .error = "audio content is unavailable"};
    }
    result.score = std::move(score);
  }
  return result;
}

AudioJobLookupResult AudioJobService::Delete(std::string_view id) {
  std::shared_ptr<Impl::Job> job;
  AudioJobSnapshot snapshot;
  bool was_active = false;
  {
    const std::lock_guard<std::mutex> lock(impl_->mutex);
    impl_->SweepExpiredLocked();
    const auto iterator = impl_->jobs.find(id);
    if (iterator == impl_->jobs.end()) {
      return {.result = AudioJobResult::kNotFound,
              .job = std::nullopt,
              .error = "audio job not found"};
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
      .result = AudioJobResult::kOk, .job = std::move(snapshot), .error = {}};
}

}  // namespace mbufo::server
