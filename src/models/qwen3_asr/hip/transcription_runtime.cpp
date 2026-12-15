#include "src/models/qwen3_asr/hip/transcription_runtime.hpp"

#include <utility>


#if defined(ENGINE_ENABLE_HIP)

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include "src/core/cancellable_gate.hpp"
#include "src/core/utf8.hpp"
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/config.hpp"
#include "src/models/qwen3_asr/hip/audio_encoder_runtime.hpp"
#include "src/models/qwen3_asr/hip/text_decoder_runtime.hpp"
#include "src/models/qwen3_asr/live_text.hpp"
#include "src/models/qwen3_asr/prompt.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

#include <hip/hip_runtime.h>

namespace mbufo::models::qwen3_asr::hip {
namespace {
std::mutex& FactoryMutex() {
  static std::mutex m;
  return m;
}
ExternalAudioEncoderFactory& FactorySlot() {
  static ExternalAudioEncoderFactory f;
  return f;
}
}  // namespace

void SetExternalAudioEncoderFactory(ExternalAudioEncoderFactory factory) {
  const std::lock_guard lock(FactoryMutex());
  FactorySlot() = std::move(factory);
}

namespace detail {
ExternalAudioEncoderFactory GetExternalAudioEncoderFactory() {
  const std::lock_guard lock(FactoryMutex());
  return FactorySlot();
}
}  // namespace detail
}  // namespace mbufo::models::qwen3_asr::hip

namespace mbufo::models::qwen3_asr::hip {
namespace {

using Clock = std::chrono::steady_clock;

constexpr std::uint32_t kEndOfTextToken = 151643;
constexpr std::uint32_t kImEndToken = 151645;
constexpr std::size_t kLiveMinInitialSamples16k = 8000U;
constexpr std::size_t kLiveStepSamples16k = 9600U;
// Waveform bytes that concurrent requests may hold while they wait for and use
// decode slots. Each request's log-mel features stay below its waveform (128
// floats per 160 samples), so the cap also bounds their mel buffers. A request
// reserves once, before its first wave, so a request that already streams text
// never fails because peers arrived; live pieces are bounded by
// kMaxLiveSessions instead.
constexpr std::size_t kMaxQueuedAudioBytes = 256U << 20U;

bool IsStopToken(std::uint32_t token) {
  return token == kEndOfTextToken || token == kImEndToken;
}

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

double Milliseconds(Clock::time_point begin, Clock::time_point end) {
  return std::chrono::duration<double, std::milli>(end - begin).count();
}

std::string Lower(std::string_view value) {
  std::string result(value);
  std::ranges::transform(result, result.begin(), [](unsigned char character) {
    return static_cast<char>(std::tolower(character));
  });
  return result;
}

std::optional<std::string> NormalizeLanguage(
    const std::optional<std::string>& requested,
    const std::vector<std::string>& supported) {
  if (!requested.has_value() || requested->empty() ||
      Lower(*requested) == "auto") {
    return std::nullopt;
  }
  const std::string lower = Lower(*requested);
  static constexpr std::pair<std::string_view, std::string_view> kIsoNames[] = {
      {"zh", "Chinese"},   {"en", "English"},    {"yue", "Cantonese"},
      {"ar", "Arabic"},    {"de", "German"},     {"fr", "French"},
      {"es", "Spanish"},   {"pt", "Portuguese"}, {"id", "Indonesian"},
      {"it", "Italian"},   {"ko", "Korean"},     {"ru", "Russian"},
      {"th", "Thai"},      {"vi", "Vietnamese"}, {"ja", "Japanese"},
      {"tr", "Turkish"},   {"hi", "Hindi"},      {"ms", "Malay"},
      {"nl", "Dutch"},     {"sv", "Swedish"},    {"da", "Danish"},
      {"fi", "Finnish"},   {"pl", "Polish"},     {"cs", "Czech"},
      {"fil", "Filipino"}, {"fa", "Persian"},    {"el", "Greek"},
      {"ro", "Romanian"},  {"hu", "Hungarian"},  {"mk", "Macedonian"},
  };
  for (const auto& [code, name] : kIsoNames) {
    if (lower == code) {
      return std::string(name);
    }
  }
  for (const std::string& language : supported) {
    if (lower == Lower(language)) {
      return language;
    }
  }
  throw std::invalid_argument("Qwen3-ASR language is unsupported: " +
                              *requested);
}

void CheckCancellation(const CancellationCheck& is_cancelled) {
  if (is_cancelled && is_cancelled()) {
    throw std::runtime_error("Qwen3-ASR transcription cancelled");
  }
}

/// Shared synchronization primitive between a caller wave and the GPU worker.
/// Held by shared_ptr so early caller cancellation can never leave dangling
/// references in the worker thread.
struct WaveSync {
  std::mutex mutex;
  std::condition_variable cv;
};

struct ChunkJob {
  LogMelFeatures features;
  std::vector<std::uint32_t> prompt;
  std::size_t expected_audio_tokens{0U};
  std::size_t max_new_tokens{0U};
  std::vector<std::uint32_t> draft_ids;

  Clock::time_point submitted_at;
  bool notify_on_token{false};
  std::atomic<bool> cancel_requested{false};
  std::shared_ptr<WaveSync> sync;

  // Guarded by sync->mutex.
  std::vector<std::uint32_t> generated_ids;
  std::size_t audio_tokens{0U};
  double encoder_ms{0.0};
  bool started{false};
  Clock::time_point started_at;
  Clock::time_point decode_started_at;
  Clock::time_point finished_at;
  bool finished{false};
  bool ok{false};
  std::string error;
};

}  // namespace

struct TranscriptionHipRuntime::Impl {
  Impl(std::string model_root, std::size_t token_capacity, bool /*use_npu*/)
      : frontend_gate(4U) {
    if (token_capacity < 32U) {
      throw std::invalid_argument(
          "Qwen3-ASR context capacity must be at least 32 tokens");
    }
    const std::optional<ModelConfig> loaded_config =
        LoadModelConfigFromPath(model_root);
    if (!loaded_config.has_value() || !IsSupportedModelConfig(*loaded_config)) {
      throw std::invalid_argument(
          "Qwen3-ASR runtime requires the supported 1.7B checkpoint");
    }
    config = *loaded_config;
    root = std::move(model_root);
    maximum_context_tokens = token_capacity;

    auto audio_future = std::async(std::launch::async, [model_root = root] {
      std::string error;
      auto runtime = AudioEncoderHipRuntime::Create(model_root, &error);
      return std::pair(std::move(runtime), std::move(error));
    });
    auto text_future =
        std::async(std::launch::async, [model_root = root, token_capacity] {
          std::string error;
          auto runtime =
              TextDecoderHipRuntime::Create(model_root, token_capacity, &error);
          return std::pair(std::move(runtime), std::move(error));
        });

    std::string load_error;
    if (!Tokenizer::Load(root, &tokenizer, &load_error)) {
      throw std::runtime_error(load_error);
    }
    auto [loaded_audio, audio_error] = audio_future.get();
    if (loaded_audio == nullptr) {
      throw std::runtime_error(audio_error);
    }
    auto [loaded_text, text_error] = text_future.get();
    if (loaded_text == nullptr) {
      throw std::runtime_error(text_error);
    }
    audio_encoder = std::move(loaded_audio);
    text_decoder = std::move(loaded_text);
    {
      if (const auto factory_fn = detail::GetExternalAudioEncoderFactory()) {
        std::string external_error;
        try {
          external_encoder = factory_fn(root, &external_error);
        } catch (const std::exception& exception) {
          external_error = exception.what();
        }
        if (!external_encoder)
          std::fprintf(stderr,
                       "[qwen3-asr] external audio encoder unavailable (%s); "
                       "using the HIP encoder\n",
                       external_error.c_str());
      }
    }
    worker_thread = std::thread([this] { WorkerLoop(); });
  }

  void StopWorker() {
    if (worker_thread.joinable()) {
      {
        const std::lock_guard lock(worker_mutex);
        stopping = true;
      }
      worker_cv.notify_all();
      worker_thread.join();
    }
  }

  /// RAII reservation against `kMaxQueuedAudioBytes` so concurrent queued
  /// waveforms and their mel buffers cannot grow without bound. A single
  /// lone caller (`current == 0`) is always admitted so valid large recordings
  /// never fail on their own.
  class AudioMemoryLease {
  public:
    AudioMemoryLease() = default;
    AudioMemoryLease(Impl* owner, std::size_t bytes)
        : owner_(owner), bytes_(bytes) {}
    ~AudioMemoryLease() { Release(); }
    AudioMemoryLease(const AudioMemoryLease&) = delete;
    AudioMemoryLease& operator=(const AudioMemoryLease&) = delete;
    AudioMemoryLease(AudioMemoryLease&& other) noexcept
        : owner_(std::exchange(other.owner_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0U)) {}
    AudioMemoryLease& operator=(AudioMemoryLease&& other) noexcept {
      if (this != &other) {
        Release();
        owner_ = std::exchange(other.owner_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0U);
      }
      return *this;
    }

  private:
    void Release() noexcept {
      if (owner_ != nullptr && bytes_ != 0U) {
        owner_->queued_audio_bytes.fetch_sub(bytes_, std::memory_order_acq_rel);
        owner_ = nullptr;
        bytes_ = 0U;
      }
    }

    Impl* owner_{nullptr};
    std::size_t bytes_{0U};
  };

  AudioMemoryLease ReserveAudioMemory(std::size_t bytes) {
    if (bytes == 0U) {
      return {};
    }
    std::size_t current = queued_audio_bytes.load(std::memory_order_acquire);
    for (;;) {
      if (current != 0U && (bytes > kMaxQueuedAudioBytes ||
                            current > kMaxQueuedAudioBytes - bytes)) {
        throw std::runtime_error(
            "Qwen3-ASR queued audio memory limit exceeded");
      }
      if (queued_audio_bytes.compare_exchange_weak(current, current + bytes,
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
        return AudioMemoryLease(this, bytes);
      }
    }
  }

  void RecordDecodeBatchSize(std::size_t batch_size) noexcept {
    std::size_t current = peak_decode_batch.load(std::memory_order_relaxed);
    while (batch_size > current &&
           !peak_decode_batch.compare_exchange_weak(
               current, batch_size, std::memory_order_relaxed,
               std::memory_order_relaxed)) {
    }
  }

  std::vector<std::uint32_t> BuildPromptLocked(
      const std::string& context, const std::optional<std::string>& language,
      std::size_t audio_tokens) {
    const std::lock_guard lock(tokenizer_mutex);
    return BuildPrompt(tokenizer,
                       PromptOptions{.context = context,
                                     .language = language,
                                     .audio_embedding_tokens = audio_tokens});
  }

  std::string DecodeTokensLocked(std::span<const std::uint32_t> ids) {
    const std::lock_guard lock(tokenizer_mutex);
    return tokenizer.Decode(ids, true);
  }

  void EnqueueWave(const std::vector<std::shared_ptr<ChunkJob>>& jobs) {
    {
      const std::lock_guard lock(worker_mutex);
      for (const auto& job : jobs) {
        pending_jobs.push_back(job);
      }
    }
    worker_cv.notify_one();
  }

  void CancelWave(const std::vector<std::shared_ptr<ChunkJob>>& jobs) {
    for (const auto& job : jobs) {
      job->cancel_requested.store(true, std::memory_order_release);
    }
    std::vector<std::shared_ptr<ChunkJob>> dequeued;
    {
      const std::lock_guard lock(worker_mutex);
      for (const auto& job : jobs) {
        const auto found =
            std::find(pending_jobs.begin(), pending_jobs.end(), job);
        if (found != pending_jobs.end()) {
          dequeued.push_back(std::move(*found));
          pending_jobs.erase(found);
        }
      }
    }
    for (const auto& job : dequeued) {
      FinishJob(job, false, "Qwen3-ASR transcription cancelled");
    }
    worker_cv.notify_one();
  }

  static void FinishJob(const std::shared_ptr<ChunkJob>& job, bool ok,
                        std::string error_message) {
    {
      const std::lock_guard lock(job->sync->mutex);
      job->finished = true;
      job->ok = ok;
      job->finished_at = Clock::now();
      if (!ok) {
        job->error = std::move(error_message);
      }
    }
    job->sync->cv.notify_one();
  }

  struct ActiveSlot {
    std::shared_ptr<ChunkJob> job;
    std::uint32_t last_token{0U};
  };

  /// Runs the batch loop. Any exception that escapes (for example an allocation
  /// failure) fails all currently held jobs, releases extra GPU buffers, and
  /// restarts cleanly instead of terminating the process.
  void WorkerLoop() {
    std::array<ActiveSlot, TextDecoderHipRuntime::kMaxBatchSlots> active{};
    std::size_t active_count = 0U;
    for (;;) {
      std::string failure;
      try {
        RunWorkerBatches(&active, &active_count);
        return;
      } catch (const std::exception& exception) {
        failure = exception.what();
      } catch (...) {
        failure = "Qwen3-ASR batch worker failed";
      }
      for (auto& entry : active) {
        if (entry.job != nullptr) {
          FinishJob(entry.job, false, failure);
          entry = {};
        }
      }
      active_count = 0U;
      try {
        text_decoder->ReleaseExtraSlots();
      } catch (...) {
        // The device failed: leave the slots for the next idle release, and
        // keep the worker alive to fail the requests that follow.
      }
    }
  }

  void RunWorkerBatches(
      std::array<ActiveSlot, TextDecoderHipRuntime::kMaxBatchSlots>* active_ptr,
      std::size_t* active_count_ptr) {
    auto& active = *active_ptr;
    auto& active_count = *active_count_ptr;
    const std::size_t vocab_size = text_decoder->VocabSize();

    auto admit_pending = [&]() {
      std::vector<std::pair<std::size_t, std::shared_ptr<ChunkJob>>> admitted;
      {
        const std::lock_guard lock(worker_mutex);
        while (active_count < TextDecoderHipRuntime::kMaxBatchSlots &&
               !pending_jobs.empty()) {
          auto job = std::move(pending_jobs.front());
          pending_jobs.pop_front();
          if (job->cancel_requested.load(std::memory_order_acquire)) {
            FinishJob(job, false, "Qwen3-ASR transcription cancelled");
            continue;
          }
          std::size_t slot = 0U;
          while (slot < TextDecoderHipRuntime::kMaxBatchSlots &&
                 active[slot].job != nullptr) {
            ++slot;
          }
          active[slot].job = job;
          ++active_count;
          admitted.emplace_back(slot, std::move(job));
        }
      }
      // Each admitted job prefills its own slot. Prefilling several prompts in
      // one pass changes the GEMM shapes and with them the rounding, so a
      // chunk's text would depend on its batch peers.
      auto run_direct = [&](std::size_t slot, std::shared_ptr<ChunkJob>& job) {
        if (job->cancel_requested.load(std::memory_order_acquire)) {
          FinishJob(job, false, "Qwen3-ASR transcription cancelled");
          active[slot] = {};
          --active_count;
          return;
        }
        const auto cancel_fn = [raw = job.get()] {
          return raw->cancel_requested.load(std::memory_order_acquire);
        };
        const Clock::time_point started_at = Clock::now();
        {
          const std::lock_guard lock(job->sync->mutex);
          job->started = true;
          job->started_at = started_at;
        }
        AudioEncoderDeviceOutput encoded;
        const float* embedding_values = nullptr;
        std::size_t embedding_tokens = 0U;
        std::string phase_error;
        const Clock::time_point enc_begin = Clock::now();
        if (external_encoder) {
          std::string external_error;
          std::vector<float> host_embeddings;
          std::size_t external_tokens = 0U;
          bool ok = false;
          try {
            ok = external_encoder(job->features.values, job->features.frames,
                                  &host_embeddings, &external_tokens,
                                  &external_error) &&
                 external_tokens == job->expected_audio_tokens &&
                 host_embeddings.size() ==
                     external_tokens * kEmbeddingWidth;
          } catch (const std::exception& exception) {
            external_error = exception.what();
          }
          if (ok)
            ok = UploadEmbeddings(host_embeddings, &external_error);
          if (ok) {
            embedding_values = device_embeddings;
            embedding_tokens = external_tokens;
          } else {
            std::fprintf(stderr,
                         "[qwen3-asr] external audio encoder failed (%s); "
                         "falling back to the HIP encoder for this request\n",
                         external_error.c_str());
          }
        }
        if (embedding_values == nullptr) {
          if (!audio_encoder->EncodeDevice(job->features.values,
                                           job->features.frames, &encoded,
                                           &phase_error, cancel_fn)) {
            FinishJob(job, false, std::move(phase_error));
            active[slot] = {};
            --active_count;
            return;
          }
          embedding_values = encoded.values;
          embedding_tokens = encoded.tokens;
        }
        const double enc_ms = Milliseconds(enc_begin, Clock::now());
        if (embedding_tokens != job->expected_audio_tokens) {
          FinishJob(job, false,
                    "Qwen3-ASR audio frontend token count is inconsistent");
          active[slot] = {};
          --active_count;
          return;
        }
        if (cancel_fn()) {
          FinishJob(job, false, "Qwen3-ASR transcription cancelled");
          active[slot] = {};
          --active_count;
          return;
        }
        const Clock::time_point dec_begin = Clock::now();
        std::vector<std::uint32_t> initial_tokens;
        if (!job->draft_ids.empty()) {
          TextDecoderHipRuntime::PrefixVerifyResult verified;
          if (!text_decoder->PrefillAndVerifyPrefixDevice(
                  slot, job->prompt, embedding_values, embedding_tokens,
                  job->draft_ids, &verified, &phase_error, cancel_fn)) {
            FinishJob(job, false, std::move(phase_error));
            active[slot] = {};
            --active_count;
            return;
          }
          const std::size_t take_verified =
              std::min(verified.accepted, job->max_new_tokens);
          initial_tokens.reserve(take_verified + 1U);
          initial_tokens.insert(initial_tokens.end(), job->draft_ids.begin(),
                                job->draft_ids.begin() + take_verified);
          if (initial_tokens.size() < job->max_new_tokens) {
            initial_tokens.push_back(verified.next_token);
          }
        } else {
          std::uint32_t first_token = 0U;
          if (!text_decoder->PrefillSlotDevice(
                  slot, job->prompt, embedding_values, embedding_tokens,
                  &first_token, &phase_error, cancel_fn)) {
            FinishJob(job, false, std::move(phase_error));
            active[slot] = {};
            --active_count;
            return;
          }
          initial_tokens.push_back(first_token);
        }
        const std::uint32_t last_token = initial_tokens.back();
        const bool done = IsStopToken(last_token) ||
                          initial_tokens.size() >= job->max_new_tokens;
        {
          const std::lock_guard lock(job->sync->mutex);
          job->audio_tokens = embedding_tokens;
          job->encoder_ms = enc_ms;
          job->decode_started_at = dec_begin;
          job->generated_ids.insert(job->generated_ids.end(),
                                    initial_tokens.begin(),
                                    initial_tokens.end());
          if (done) {
            job->finished = true;
            job->ok = true;
            job->finished_at = Clock::now();
          }
        }
        if (done || job->notify_on_token) {
          job->sync->cv.notify_one();
        }
        if (done) {
          active[slot] = {};
          --active_count;
        } else {
          active[slot].last_token = last_token;
        }
      };

      for (auto& [slot, job] : admitted) {
        run_direct(slot, job);
      }
      return !admitted.empty();
    };

    for (;;) {
      if (active_count == 0U) {
        bool idle = false;
        {
          const std::lock_guard lock(worker_mutex);
          idle = pending_jobs.empty() && !stopping;
        }
        if (idle) {
          text_decoder->ReleaseExtraSlots(
              true);
        }
      }
      {
        std::unique_lock lock(worker_mutex);
        worker_cv.wait(lock, [&] {
          return stopping || !pending_jobs.empty() || active_count > 0U;
        });
        if (stopping && pending_jobs.empty() && active_count == 0U) {
          break;
        }
      }

      // Admit any pending jobs into free slots; re-check once after prefill so
      // peers that arrived during encode/prefill join the same decode batch.
      while (active_count < TextDecoderHipRuntime::kMaxBatchSlots &&
             admit_pending()) {
      }

      if (active_count == 0U) {
        continue;
      }

      std::array<std::size_t, TextDecoderHipRuntime::kMaxBatchSlots>
          step_slots{};
      std::array<std::uint32_t, TextDecoderHipRuntime::kMaxBatchSlots>
          step_inputs{};
      std::array<std::uint32_t, TextDecoderHipRuntime::kMaxBatchSlots>
          step_outputs{};
      std::size_t step_count = 0U;

      for (std::size_t slot = 0U; slot < TextDecoderHipRuntime::kMaxBatchSlots;
           ++slot) {
        auto& entry = active[slot];
        if (entry.job == nullptr) {
          continue;
        }
        if (entry.job->cancel_requested.load(std::memory_order_acquire)) {
          FinishJob(entry.job, false, "Qwen3-ASR transcription cancelled");
          entry = {};
          --active_count;
          continue;
        }
        std::string reserve_error;
        if (!text_decoder->ReserveDecodeSlot(slot, &reserve_error)) {
          FinishJob(entry.job, false, reserve_error);
          entry = {};
          --active_count;
          continue;
        }
        step_slots[step_count] = slot;
        step_inputs[step_count] = entry.last_token;
        ++step_count;
      }
      if (step_count == 0U) {
        continue;
      }

      RecordDecodeBatchSize(step_count);
      std::string step_error;
      const bool stepped = text_decoder->DecodeStepBatch(
          std::span<const std::size_t>(step_slots.data(), step_count),
          std::span<const std::uint32_t>(step_inputs.data(), step_count),
          std::span<std::uint32_t>(step_outputs.data(), step_count),
          &step_error);
      if (!stepped) {
        for (std::size_t i = 0U; i < step_count; ++i) {
          const std::size_t slot = step_slots[i];
          FinishJob(active[slot].job, false, step_error);
          active[slot] = {};
          --active_count;
        }
        continue;
      }

      for (std::size_t i = 0U; i < step_count; ++i) {
        const std::size_t slot = step_slots[i];
        auto& entry = active[slot];
        const std::uint32_t token = step_outputs[i];
        if (token >= vocab_size) {
          FinishJob(entry.job, false,
                    "Qwen3-ASR decoder produced non-finite logits");
          entry = {};
          --active_count;
          continue;
        }
        bool done = false;
        {
          const std::lock_guard lock(entry.job->sync->mutex);
          entry.job->generated_ids.push_back(token);
          done = IsStopToken(token) ||
                 entry.job->generated_ids.size() >= entry.job->max_new_tokens;
          if (done) {
            entry.job->finished = true;
            entry.job->ok = true;
            entry.job->finished_at = Clock::now();
          }
        }
        if (done || entry.job->notify_on_token) {
          entry.job->sync->cv.notify_one();
        }
        if (done) {
          entry = {};
          --active_count;
        } else {
          entry.last_token = token;
        }
      }
    }
  }

  bool Transcribe(const TranscriptionRequest& request,
                  const CancellationCheck& is_cancelled,
                  TranscriptionResult* result, std::string* error) {
    if (result == nullptr) {
      SetError(error, "Qwen3-ASR transcription result must not be null");
      return false;
    }
    *result = {};
    const Clock::time_point total_begin = Clock::now();
    bool invalid_audio = false;
    double queue_ms = 0.0;
    try {
      if (request.wav.empty() == request.pcm16k.empty()) {
        throw std::invalid_argument(
            "Qwen3-ASR requires exactly one audio source");
      }
      if (request.max_new_tokens == 0U) {
        throw std::invalid_argument(
            "Qwen3-ASR max_new_tokens must be positive");
      }
      const std::optional<std::string> language =
          NormalizeLanguage(request.language, config.supported_languages);
      CheckCancellation(is_cancelled);

      std::vector<float> decoded_waveform;
      std::span<const float> waveform = request.pcm16k;
      {
        const auto admission_begin = Clock::now();
        auto admission = frontend_gate.Acquire(is_cancelled, error);
        queue_ms += Milliseconds(admission_begin, Clock::now());
        if (!admission) {
          result->timings.queue_ms = queue_ms;
          return false;
        }
        const Clock::time_point decode_begin = Clock::now();
        std::string phase_error;
        if (!request.wav.empty()) {
          AudioBuffer decoded_audio;
          if (!DecodeWav(request.wav, &decoded_audio, &phase_error)) {
            invalid_audio = true;
            throw std::invalid_argument(phase_error);
          }
          decoded_waveform = ResampleMono16k(decoded_audio);
          waveform = decoded_waveform;
        }
        for (const float sample : waveform) {
          if (!std::isfinite(sample)) {
            throw std::invalid_argument("Qwen3-ASR PCM must be finite");
          }
        }
        result->timings.decode_audio_ms =
            Milliseconds(decode_begin, Clock::now());
      }
      result->audio_samples = waveform.size();
      auto waveform_lease = ReserveAudioMemory(waveform.size() * sizeof(float));
      CheckCancellation(is_cancelled);

      const auto base = BuildPromptLocked(request.context, language, 1U);
      const std::size_t overhead = base.size() - 1U;
      if (overhead >= maximum_context_tokens ||
          request.max_new_tokens >= maximum_context_tokens - overhead) {
        throw std::length_error("Qwen3-ASR context and output exceed capacity");
      }
      const std::size_t budget =
          maximum_context_tokens - overhead - request.max_new_tokens;
      const auto chunks =
          SplitAudio(waveform, AudioSamplesForTokenBudget(budget));
      result->chunks = chunks.size();
      std::string previous_language;
      std::string published;

      const auto emit_partial = [&](std::span<const std::uint32_t> ids) {
        if (!request.on_text) {
          return true;
        }
        const std::string raw = DecodeTokensLocked(ids);
        // Automatic language metadata is not user-visible transcript text.
        if (!language && raw.find("<asr_text>") == std::string::npos) {
          return true;
        }
        auto partial = ParseTranscription(raw, language);
        const std::string current =
            core::Utf8Decoder{}.Push(result->text + partial.text);
        if (current == published) {
          return true;
        }
        published = current;
        return request.on_text(published);
      };

      // Submit chunks in waves of up to `kMaxBatchSlots` so long single-user
      // recordings self-batch across GPU slots while keeping strict in-order
      // streaming and fair admission for concurrent peers.
      for (std::size_t wave_begin = 0U; wave_begin < chunks.size();
           wave_begin += TextDecoderHipRuntime::kMaxBatchSlots) {
        CheckCancellation(is_cancelled);
        const std::size_t wave_end = std::min(
            chunks.size(), wave_begin + TextDecoderHipRuntime::kMaxBatchSlots);
        const std::size_t wave_size = wave_end - wave_begin;
        auto sync = std::make_shared<WaveSync>();
        std::vector<std::shared_ptr<ChunkJob>> wave_jobs;
        wave_jobs.reserve(wave_size);

        {
          const auto admission_begin = Clock::now();
          auto admission = frontend_gate.Acquire(is_cancelled, error);
          queue_ms += Milliseconds(admission_begin, Clock::now());
          if (!admission) {
            result->timings.queue_ms = queue_ms;
            return false;
          }
          for (std::size_t idx = wave_begin; idx < wave_end; ++idx) {
            CheckCancellation(is_cancelled);
            const AudioChunk& chunk = chunks[idx];
            std::span<const float> chunk_waveform =
                waveform.subspan(chunk.offset, chunk.samples);
            std::vector<float> padded;
            if (chunks.size() > 1U && chunk.samples < kAudioSampleRate / 2U) {
              padded.assign(chunk_waveform.begin(), chunk_waveform.end());
              padded.resize(kAudioSampleRate / 2U, 0.0F);
              chunk_waveform = padded;
            }
            const auto features_begin = Clock::now();
            LogMelFeatures features = ComputeLogMelFeatures(chunk_waveform);
            result->timings.feature_extraction_ms +=
                Milliseconds(features_begin, Clock::now());
            result->mel_frames += features.frames;
            const auto expected = AudioEmbeddingTokenCount(features.frames);
            auto prompt =
                BuildPromptLocked(request.context, language, expected);
            if (prompt.size() > maximum_context_tokens ||
                request.max_new_tokens >
                    maximum_context_tokens - prompt.size()) {
              throw std::length_error(
                  "Qwen3-ASR audio chunk exceeds context capacity");
            }
            result->prompt_tokens += prompt.size();
            auto job = std::make_shared<ChunkJob>();
            job->features = std::move(features);
            job->prompt = std::move(prompt);
            job->expected_audio_tokens = expected;
            job->max_new_tokens = request.max_new_tokens;
            job->notify_on_token = static_cast<bool>(request.on_text);
            job->sync = sync;
            wave_jobs.push_back(std::move(job));
          }
        }

        const Clock::time_point wave_submitted = Clock::now();
        for (const auto& job : wave_jobs) {
          job->submitted_at = wave_submitted;
        }
        EnqueueWave(wave_jobs);
        // Any exit before the wave completes (a throwing on_text or decode)
        // stops its jobs so they do not hold decode slots.
        struct WaveGuard {
          Impl* impl;
          const std::vector<std::shared_ptr<ChunkJob>>* jobs;
          bool completed{false};
          ~WaveGuard() {
            if (!completed) {
              try {
                impl->CancelWave(*jobs);
              } catch (...) {
              }
            }
          }
        } wave_guard{this, &wave_jobs};

        bool recorded_wave_queue = false;
        bool has_decode_window = false;
        Clock::time_point wave_decode_begin{};
        Clock::time_point wave_decode_end{};

        std::size_t stream_idx = 0U;
        std::size_t seen_tokens = 0U;
        while (stream_idx < wave_jobs.size()) {
          const auto& current_job = wave_jobs[stream_idx];
          std::vector<std::uint32_t> snapshot;
          bool is_finished = false;
          bool is_ok = false;
          std::string job_error;
          std::size_t job_audio_tokens = 0U;
          double job_encoder_ms = 0.0;
          Clock::time_point job_decode_begin{};
          Clock::time_point job_finished_at{};

          {
            std::unique_lock lock(sync->mutex);
            const auto ready = [&] {
              if (!recorded_wave_queue && wave_jobs.front()->started) {
                recorded_wave_queue = true;
                queue_ms +=
                    Milliseconds(wave_submitted, wave_jobs.front()->started_at);
              }
              return current_job->finished ||
                     (request.on_text &&
                      current_job->generated_ids.size() > seen_tokens);
            };
            while (!ready()) {
              if (is_cancelled && is_cancelled()) {
                if (!recorded_wave_queue) {
                  recorded_wave_queue = true;
                  queue_ms += Milliseconds(wave_submitted, Clock::now());
                }
                lock.unlock();
                CancelWave(wave_jobs);
                throw std::runtime_error("Qwen3-ASR transcription cancelled");
              }
              if (is_cancelled) {
                sync->cv.wait_for(lock, std::chrono::milliseconds(5), ready);
              } else {
                sync->cv.wait(lock, ready);
              }
            }
            if (request.on_text &&
                current_job->generated_ids.size() > seen_tokens) {
              snapshot = current_job->generated_ids;
            }
            is_finished = current_job->finished;
            if (is_finished) {
              is_ok = current_job->ok;
              job_error = current_job->error;
              if (is_ok && snapshot.empty()) {
                snapshot = current_job->generated_ids;
              }
              job_audio_tokens = current_job->audio_tokens;
              job_encoder_ms = current_job->encoder_ms;
              job_decode_begin = current_job->decode_started_at;
              job_finished_at = current_job->finished_at;
            }
          }

          if (request.on_text && snapshot.size() > seen_tokens) {
            for (std::size_t len = seen_tokens + 1U; len <= snapshot.size();
                 ++len) {
              if (is_cancelled && is_cancelled()) {
                CancelWave(wave_jobs);
                throw std::runtime_error("Qwen3-ASR transcription cancelled");
              }
              if (!emit_partial(
                      std::span<const std::uint32_t>(snapshot.data(), len))) {
                CancelWave(wave_jobs);
                throw std::runtime_error("Qwen3-ASR transcription cancelled");
              }
            }
            seen_tokens = snapshot.size();
          }

          if (is_finished) {
            if (!is_ok) {
              CancelWave(wave_jobs);
              throw std::runtime_error(job_error.empty()
                                           ? "Qwen3-ASR transcription failed"
                                           : job_error);
            }
            result->audio_tokens += job_audio_tokens;
            result->timings.audio_encoder_ms += job_encoder_ms;
            if (!has_decode_window) {
              has_decode_window = true;
              wave_decode_begin = job_decode_begin;
              wave_decode_end = job_finished_at;
            } else {
              wave_decode_begin = std::min(wave_decode_begin, job_decode_begin);
              wave_decode_end = std::max(wave_decode_end, job_finished_at);
            }
            const std::string raw = DecodeTokensLocked(snapshot);
            const auto parsed = ParseTranscription(raw, language);
            result->text += parsed.text;
            result->decoded += raw;
            result->generated_ids.insert(result->generated_ids.end(),
                                         snapshot.begin(), snapshot.end());
            if (!parsed.language.empty() &&
                parsed.language != previous_language) {
              if (!result->language.empty())
                result->language += ",";
              result->language += parsed.language;
              previous_language = parsed.language;
            }
            ++stream_idx;
            seen_tokens = 0U;
          }
        }
        wave_guard.completed = true;
        if (has_decode_window) {
          result->timings.text_decoder_ms +=
              Milliseconds(wave_decode_begin, wave_decode_end);
        }
      }

      result->text = core::Utf8Decoder{}.Push(result->text, true);
      if (request.on_text && result->text != published &&
          !request.on_text(result->text)) {
        throw std::runtime_error("Qwen3-ASR transcription cancelled");
      }
      result->sample_rate = kAudioSampleRate;
      result->timings.total_ms = Milliseconds(total_begin, Clock::now());
      result->timings.queue_ms = queue_ms;
      return true;
    } catch (const std::exception& exception) {
      *result = {};
      result->invalid_audio = invalid_audio;
      result->timings.queue_ms = queue_ms;
      SetError(error, exception.what());
      return false;
    }
  }

  ModelConfig config;
  std::string root;
  std::size_t maximum_context_tokens{0};
  Tokenizer tokenizer;
  std::mutex tokenizer_mutex;
  core::CancellableGate frontend_gate;
  std::unique_ptr<AudioEncoderHipRuntime> audio_encoder;
  std::unique_ptr<TextDecoderHipRuntime> text_decoder;
  ExternalAudioEncoder external_encoder;
  float* device_embeddings{nullptr};
  std::size_t device_capacity{0};

  static constexpr std::size_t kEmbeddingWidth = 2048;

  ~Impl() {
    StopWorker();
    if (device_embeddings != nullptr)
      (void)hipFree(device_embeddings);
  }

  /// Copies encoder output computed elsewhere into a persistent device buffer
  /// that the text decoder reads like the HIP encoder's own output.
  bool UploadEmbeddings(const std::vector<float>& host, std::string* error) {
    if (host.size() > device_capacity) {
      if (device_embeddings != nullptr) {
        (void)hipFree(device_embeddings);
        device_embeddings = nullptr;
        device_capacity = 0;
      }
      void* ptr = nullptr;
      if (hipMalloc(&ptr, host.size() * sizeof(float)) != hipSuccess) {
        SetError(error, "hipMalloc for external audio embeddings failed");
        return false;
      }
      device_embeddings = static_cast<float*>(ptr);
      device_capacity = host.size();
    }
    if (hipMemcpy(device_embeddings, host.data(),
                  host.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
      SetError(error, "hipMemcpy of external audio embeddings failed");
      return false;
    }
    return true;
  }

  std::mutex worker_mutex;
  std::condition_variable worker_cv;
  std::deque<std::shared_ptr<ChunkJob>> pending_jobs;
  bool stopping{false};
  std::atomic<std::size_t> queued_audio_bytes{0U};
  std::atomic<std::size_t> peak_decode_batch{0U};
  std::thread worker_thread;

};

TranscriptionHipRuntime::TranscriptionHipRuntime(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TranscriptionHipRuntime::~TranscriptionHipRuntime() = default;

std::unique_ptr<TranscriptionHipRuntime> TranscriptionHipRuntime::Create(
    const std::string& model_root, std::size_t maximum_context_tokens,
    std::string* error, bool use_npu) {
  try {
    return std::unique_ptr<TranscriptionHipRuntime>(new TranscriptionHipRuntime(
        std::make_shared<Impl>(model_root, maximum_context_tokens, use_npu)));
  } catch (const std::exception& exception) {
    SetError(error, exception.what());
    return nullptr;
  }
}

bool TranscriptionHipRuntime::Transcribe(const TranscriptionRequest& request,
                                         const CancellationCheck& is_cancelled,
                                         TranscriptionResult* result,
                                         std::string* error) {
  return impl_->Transcribe(request, is_cancelled, result, error);
}

std::size_t TranscriptionHipRuntime::PeakDecodeBatchSize() const noexcept {
  return impl_ != nullptr
             ? impl_->peak_decode_batch.load(std::memory_order_relaxed)
             : 0U;
}

}  // namespace mbufo::models::qwen3_asr::hip

#else

namespace mbufo::models::qwen3_asr::hip {

struct TranscriptionHipRuntime::Impl {};

void SetExternalAudioEncoderFactory(ExternalAudioEncoderFactory) {}

TranscriptionHipRuntime::TranscriptionHipRuntime(std::shared_ptr<Impl> impl)
    : impl_(std::move(impl)) {}

TranscriptionHipRuntime::~TranscriptionHipRuntime() = default;

std::unique_ptr<TranscriptionHipRuntime> TranscriptionHipRuntime::Create(
    const std::string&, std::size_t, std::string* error, bool) {
  if (error != nullptr) {
    *error = "Qwen3-ASR native transcription requires a HIP build";
  }
  return nullptr;
}

bool TranscriptionHipRuntime::Transcribe(const TranscriptionRequest&,
                                         const CancellationCheck&,
                                         TranscriptionResult* result,
                                         std::string* error) {
  if (result != nullptr) {
    *result = {};
  }
  if (error != nullptr) {
    *error = "Qwen3-ASR native transcription requires a HIP build";
  }
  return false;
}

std::size_t TranscriptionHipRuntime::PeakDecodeBatchSize() const noexcept {
  return 0U;
}

}  // namespace mbufo::models::qwen3_asr::hip

#endif
