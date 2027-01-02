#include "src/cli/serve/serve.hpp"

#if !defined(_WIN32)
#include <unistd.h>
#else
#include <io.h>
#endif

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/arg_parser.hpp"
#include "src/cli/sampling_options.hpp"
#include "src/cli/serve/admin_ops.hpp"
#include "src/cli/serve/asr_service.hpp"
#ifdef MBUFO_HAVE_D3_NPU
#include "src/cli/serve/cohere_asr_runner.hpp"
#include "src/cli/serve/whisper_runner.hpp"
#endif
#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/image_api.hpp"
#include "src/cli/serve/image_backend.hpp"
#include "src/cli/serve/image_jobs.hpp"
#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/companion_defaults.hpp"
#include "src/cli/serve/kv_defaults.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/memory_estimate.hpp"
#include "src/cli/serve/model_admin_api.hpp"
#include "src/cli/serve/npu_vision_service.hpp"
#include "src/cli/serve/model_registry.hpp"
#include "src/cli/serve/npu_serve_wire.hpp"
#include "src/cli/serve/npu_sidecar_proxy.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/core/diagnostics/gpu_queues.h"
#include "src/core/platform/device_memory.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_runtime_api.h>
#endif
#include "src/cli/serve/trace.hpp"
#include "src/cli/serve/tts_service.hpp"
#include "src/cli/serve/audio_stream.hpp"
#include "src/cli/serve/audio_jobs.hpp"
#include "src/cli/serve/yue2_service.hpp"
#include "src/models/yue2/config.hpp"
#ifdef MBUFO_HAVE_D3_NPU
#include "src/cli/serve/d3_service.hpp"
#endif
#include "src/cli/serve/video_jobs.hpp"
#include "src/cli/video/video.hpp"
#include "src/models/qwen3_tts/audio.hpp"

namespace mbufo::cli {
namespace {

class ModelLoadLog {
public:
  ModelLoadLog(std::string kind, const std::filesystem::path& artifact)
      : kind_(std::move(kind)), start_(std::chrono::steady_clock::now()) {
    server::Logger::Info("loader", "event=load_started kind=" + kind_ +
                                       " artifact=" + artifact.string() + " " +
                                       server::Logger::MemoryStatus());
  }
  ~ModelLoadLog() {
    if (!completed_) {
      try {
        server::Logger::Error("loader", "event=load_failed kind=" + kind_ +
                                            " " +
                                            server::Logger::MemoryStatus());
      } catch (...) {
      }
    }
  }
  void Complete(std::string_view details, bool gpu_loaded = true) {
    completed_ = true;
    std::ostringstream out;
    out << "event=load_completed kind=" << kind_ << " elapsed_ms="
        << std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now() - start_)
               .count()
        << ' ' << details << ' ' << server::Logger::MemoryStatus();
#if defined(ENGINE_ENABLE_HIP)
    std::size_t free = 0, total = 0;
    if (gpu_loaded && hipMemGetInfo(&free, &total) == hipSuccess) {
      out << " gpu_device_used_mib=" << (total - free) / (1024 * 1024)
          << " gpu_device_total_mib=" << total / (1024 * 1024);
    }
#else
    (void)gpu_loaded;
#endif
    server::Logger::Info("loader", out.str());
  }

private:
  std::string kind_;
  std::chrono::steady_clock::time_point start_;
  bool completed_{false};
};

// Reports a fatal signal on the way out. A driver or runtime failure during a
// load can abort the process outright, which runs no destructor and no
// terminate handler, leaving a log that stops at event=load_started. Only
// async-signal-safe calls are allowed here, so the line is assembled by hand
// and written straight to the descriptor.
extern "C" void ReportFatalSignal(int number) {
  static constexpr char kPrefix[] =
      "[ERROR] [server] event=fatal_signal signal=";
  char digits[8];
  std::size_t length = 0;
  int value = number;
  if (value <= 0) {
    digits[length++] = '0';
  } else {
    char reversed[8];
    std::size_t count = 0;
    while (value > 0 && count < sizeof(reversed)) {
      reversed[count++] = static_cast<char>('0' + (value % 10));
      value /= 10;
    }
    while (count > 0) {
      digits[length++] = reversed[--count];
    }
  }
#if defined(_WIN32)
  (void)_write(2, kPrefix, sizeof(kPrefix) - 1);
  (void)_write(2, digits, length);
  (void)_write(2, "\n", 1);
  (void)std::signal(number, SIG_DFL);
  (void)std::raise(number);
#else
  (void)::write(STDERR_FILENO, kPrefix, sizeof(kPrefix) - 1);
  (void)::write(STDERR_FILENO, digits, length);
  (void)::write(STDERR_FILENO, "\n", 1);
  // Restore the default action and re-raise, so the exit status and any core
  // dump still describe the original fault.
  struct sigaction restore{};
  restore.sa_handler = SIG_DFL;
  (void)::sigemptyset(&restore.sa_mask);
  (void)::sigaction(number, &restore, nullptr);
  (void)::raise(number);
#endif
}

void InstallFatalSignalReporter() {
#if defined(_WIN32)
  // No SIGBUS (or SA_RESETHAND) on Windows; std::signal coverage is
  // best-effort there — a hard fault still terminates via the OS handler.
  for (const int number : {SIGABRT, SIGSEGV, SIGILL, SIGFPE}) {
    (void)std::signal(number, ReportFatalSignal);
  }
#else
  struct sigaction action{};
  action.sa_handler = ReportFatalSignal;
  (void)::sigemptyset(&action.sa_mask);
  action.sa_flags = SA_RESETHAND;
  for (const int number : {SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE}) {
    (void)::sigaction(number, &action, nullptr);
  }
#endif
}

// Installs a terminate handler that names the reason before the process dies.
// A HIP or driver failure during a load throws, and an exception that reaches
// the top of main terminates without unwinding the stack, so ModelLoadLog's
// destructor never runs and the log ends at event=load_started.
void ReportTerminationReason() {
  static std::terminate_handler previous = nullptr;
  previous = std::set_terminate([] {
    std::string reason = "unknown";
    if (std::current_exception() != nullptr) {
      try {
        std::rethrow_exception(std::current_exception());
      } catch (const std::exception& error) {
        reason = error.what();
      } catch (...) {
        reason = "non-standard exception";
      }
    }
    try {
      server::Logger::Error("server", "event=terminated reason=" + reason);
    } catch (...) {
      // The handler must not throw on its way out.
    }
    if (previous != nullptr) {
      previous();
    }
    std::abort();
  });
}

// Exit status after the GPU context is lost (EX_TEMPFAIL). Only a new process
// recovers, so a supervisor must restart it.
constexpr int kDeviceLostExitStatus = 75;
// Deep snapshot captures and post-failure device probes legitimately hold
// progress for tens of seconds.
constexpr std::uint64_t kMinStallTimeoutMs = 60000;

// A lost GPU context cannot recover in-process. Leave through the SIGTERM
// shutdown path so a supervisor restarts the server, and bound that teardown:
// joining requests or freeing device memory may block on the dead device.
void ShutdownAfterDeviceLoss() {
  constexpr auto kShutdownTimeout = std::chrono::seconds(10);
  // Arm the watchdog before logging or shutdown: neither a blocked log sink
  // nor a dead-device join may prevent the forced exit.
  try {
    std::thread([kShutdownTimeout] {
      std::this_thread::sleep_for(kShutdownTimeout);
      ::_exit(kDeviceLostExitStatus);
    }).detach();
  } catch (...) {
    ::_exit(kDeviceLostExitStatus);
  }
  server::Logger::Error(
      "server", "event=device_lost_shutdown exit_status=" +
                    std::to_string(kDeviceLostExitStatus) +
                    " timeout_s=" + std::to_string(kShutdownTimeout.count()));
  (void)std::raise(SIGTERM);
}

std::optional<ReasoningEffort> ParseReasoningEffort(std::string_view value) {
  if (value == "minimal") {
    return ReasoningEffort::kMinimal;
  }
  if (value == "low") {
    return ReasoningEffort::kLow;
  }
  if (value == "medium") {
    return ReasoningEffort::kMedium;
  }
  if (value == "high") {
    return ReasoningEffort::kHigh;
  }
  if (value == "xhigh") {
    return ReasoningEffort::kXHigh;
  }
  if (value == "max") {
    return ReasoningEffort::kMax;
  }
  return std::nullopt;
}

// Server-level options are accepted on either side of the modality
// subcommand. Registering them from one place keeps `mbufo serve --help`, every
// `mbufo serve <modality> --help`, and the parser that actually consumes them
// from drifting apart.

/// `--log-level` and its `-v/--verbose` shorthand share one sink. `level`
/// holds the canonical spelling when given and stays empty otherwise; the two
/// spellings together are a conflict, reported where the level is armed.
struct ServerLogOptions {
  bool verbose = false;
  std::optional<server::LogLevel> level;
};

// Verbosity help text. `mbufo serve --help` lists these options by hand while
// every modality help registers them through the parser, so both readings share
// one source for the wording.
constexpr std::string_view kLogLevelHelp =
    "Log verbosity: error, warn, info or debug (default: info)";
constexpr std::string_view kVerboseHelp = "Shorthand for --log-level=debug";
constexpr std::string_view kTraceHelp =
    "Append text request bodies, rendered prompts, generated text and replies "
    "to PATH as JSON Lines; the file holds client content";

void AddServerOptions(mbufo::cli::ArgParser& parser, std::string* host,
                      int* port, std::size_t* session_count,
                      std::size_t* max_connections,
                      std::size_t* max_request_body_bytes, std::string* api_key,
                      ServerLogOptions* log) {
  parser.AddOption("-i", "--host", "IP", "Bind address", "Server", host);
  parser.AddOption("-p", "--port", "N", "Port to listen on", "Server", port);
  if (session_count != nullptr)
    parser.AddOption("-j", "--sessions", "N",
                     "Preallocated GPU request sessions", "Server",
                     session_count);
  parser.AddOption("", "--max-connections", "N",
                   "Maximum simultaneous HTTP connections", "Server",
                   max_connections);
  parser.AddOption("", "--max-request-bytes", "N",
                   "Maximum HTTP request body bytes", "Server",
                   max_request_body_bytes);
  parser.AddOption("", "--api-key", "KEY", "API key", "Server", api_key);
  parser.AddCustomOption(
      "", "--log-level", "LEVEL", kLogLevelHelp, "Logging",
      [log](std::string_view flag, std::string_view value, std::string* error) {
        const auto level = server::LogLevelFromName(value);
        if (!level.has_value()) {
          *error = std::string(flag) + " must be error, warn, info or debug";
          return false;
        }
        log->level = *level;
        return true;
      });
  parser.AddFlag("-v", "--verbose", kVerboseHelp, "Logging", &log->verbose);
}

// Help-only sinks for AddServerOptions, so subcommand help can list the
// server options it shares with `mbufo serve` without parsing into them.
struct ServerOptionHelpTargets {
  std::string host = "127.0.0.1";
  int port = 8080;
  std::size_t session_count = 1;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(128) * 1024 * 1024;
  std::string api_key;
  ServerLogOptions log;
};

void AddServerOptionsForHelp(mbufo::cli::ArgParser& parser,
                             ServerOptionHelpTargets* targets,
                             bool include_sessions = true) {
  AddServerOptions(parser, &targets->host, &targets->port,
                   include_sessions ? &targets->session_count : nullptr,
                   &targets->max_connections, &targets->max_request_body_bytes,
                   &targets->api_key, &targets->log);
}

// Split a `NAME=VALUE` CLI spec. Returns false when either side is empty.
bool SplitNameValue(std::string_view spec, std::string_view flag,
                    std::string* name, std::string* value, std::string* error) {
  const std::size_t separator = spec.find('=');
  if (separator == std::string_view::npos || separator == 0 ||
      separator + 1 >= spec.size()) {
    *error = std::string(flag) + " expects NAME=VALUE";
    return false;
  }
  *name = std::string(spec.substr(0, separator));
  *value = std::string(spec.substr(separator + 1));
  return true;
}

std::optional<std::string> ReadTextFile(const std::filesystem::path& path) {
  std::ifstream file(path);
  if (!file) {
    return std::nullopt;
  }
  std::string text{std::istreambuf_iterator<char>(file),
                   std::istreambuf_iterator<char>()};
  while (!text.empty() && (text.back() == '\n' || text.back() == '\r')) {
    text.pop_back();
  }
  return text;
}

// Resolve a `--voice-text` value: an existing file is read for its contents,
// anything else is taken as the transcript itself.
std::string ResolveReferenceText(const std::string& value) {
  std::error_code ec;
  if (std::filesystem::is_regular_file(std::filesystem::path(value), ec)) {
    if (const auto text = ReadTextFile(std::filesystem::path(value))) {
      return *text;
    }
  }
  return value;
}

// Build the registered voices from `--voice NAME=WAV` and the optional
// `--voice-text NAME=<text|path>` overrides. Resolution happens after parsing
// so the two flags may appear in any order.
bool BuildVoicePresets(
    const std::vector<std::pair<std::string, std::string>>& voice_specs,
    const std::map<std::string, std::string>& text_specs,
    const std::map<std::string, std::string>& language_specs,
    std::map<std::string, server::TtsVoicePreset>* presets,
    std::string* error) {
  for (const auto& [name, wav] : voice_specs) {
    if (presets->contains(name)) {
      *error = "duplicate --voice name '" + name + "'";
      return false;
    }
    const std::filesystem::path wav_path(wav);
    std::ifstream wav_file(wav_path, std::ios::binary);
    if (!wav_file) {
      *error = "cannot open voice reference " + wav_path.string();
      return false;
    }
    const std::vector<char> wav_bytes{std::istreambuf_iterator<char>(wav_file),
                                      std::istreambuf_iterator<char>()};

    server::TtsVoicePreset preset;
    std::string decode_error;
    if (!models::qwen3_tts::DecodeWav(
            std::as_bytes(std::span<const char>(wav_bytes)),
            &preset.reference_audio, &decode_error)) {
      *error = wav_path.string() + ": " + decode_error;
      return false;
    }

    // An explicit --voice-text wins; otherwise fall back to a `.txt` sidecar
    // beside the WAV. With neither, the voice clones from the speaker
    // embedding alone, which needs no transcript.
    if (const auto override_text = text_specs.find(name);
        override_text != text_specs.end()) {
      preset.reference_text = ResolveReferenceText(override_text->second);
    } else {
      std::filesystem::path sidecar = wav_path;
      sidecar.replace_extension(".txt");
      if (const auto text = ReadTextFile(sidecar)) {
        preset.reference_text = *text;
      }
    }
    preset.speaker_embedding_only = preset.reference_text.empty();
    if (const auto language = language_specs.find(name);
        language != language_specs.end()) {
      preset.language = language->second;
    }
    presets->emplace(name, std::move(preset));
  }

  for (const auto& [name, unused] : text_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-text names unknown voice '" + name + "'";
      return false;
    }
  }
  for (const auto& [name, unused] : language_specs) {
    (void)unused;
    if (!presets->contains(name)) {
      *error = "--voice-lang names unknown voice '" + name + "'";
      return false;
    }
  }
  return true;
}

std::optional<ReasoningOptions> ResolveReasoningDefaults(
    std::string_view mode, std::string_view effort, std::string_view preserve,
    std::string* error) {
  ReasoningOptions options;
  if (mode == "on") {
    options.enabled = true;
  } else if (mode == "off") {
    options.enabled = false;
  } else if (mode != "auto") {
    *error = "--think must be on, off, or auto";
    return std::nullopt;
  }

  if (effort != "auto") {
    const auto parsed = ParseReasoningEffort(effort);
    if (!parsed.has_value()) {
      *error =
          "--reasoning-effort must be auto, minimal, low, medium, high, "
          "xhigh, or max";
      return std::nullopt;
    }
    if (options.enabled == false) {
      *error = "--reasoning-effort cannot be set while --think is off";
      return std::nullopt;
    }
    options.enabled = true;
    options.effort = parsed;
  }

  if (preserve == "on") {
    options.preserve_thinking = true;
  } else if (preserve == "off") {
    options.preserve_thinking = false;
  } else if (preserve != "auto") {
    *error = "--preserve-thinking must be on, off, or auto";
    return std::nullopt;
  }
  return options;
}

struct SpeechOptions {
  std::filesystem::path model;
  std::size_t context;
  std::string served_model_name;
  std::string backend;
  std::vector<std::pair<std::string, std::string>> voice_specs;
  std::map<std::string, std::string> voice_text_specs;
  std::map<std::string, std::string> voice_lang_specs;
};

void AddSpeechOptions(ArgParser& parser, bool tts, SpeechOptions* options) {
  parser.AddOption("-m", "--model", "DIR",
                   tts ? "Qwen3-TTS 12Hz 1.7B model directory"
                       : "Qwen3-ASR 1.7B model directory",
                   "Model", &options->model);
  parser.AddOption("-c", "--context", "N",
                   tts ? "Context capacity (default: 4096)"
                       : "Context capacity per audio chunk (default: 1024)",
                   "Model", &options->context);
  parser.AddOption("", "--served-model-name", "NAME", "Public API model ID",
                   "Model", &options->served_model_name);
  parser.AddOption("", "--backend", "gpu|npu",
                   tts ? "TTS backend override (default: auto / npu when built with NPU)"
                       : "ASR backend override (default: auto / npu when built with NPU)",
                   "Model", &options->backend);
  if (!tts)
    return;
  parser.AddCustomOption(
      "", "--voice", "NAME=PATH",
      "Register a named Qwen3-TTS Base voice from a reference WAV "
      "(repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string path;
        if (!SplitNameValue(value, "--voice", &name, &path, err)) {
          return false;
        }
        options->voice_specs.emplace_back(std::move(name), std::move(path));
        return true;
      });
  parser.AddCustomOption(
      "", "--voice-lang", "NAME=LANGUAGE",
      "Language a --voice speaks; used when a request omits 'language' "
      "(repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string language;
        if (!SplitNameValue(value, "--voice-lang", &name, &language, err)) {
          return false;
        }
        if (!options->voice_lang_specs
                 .emplace(std::move(name), std::move(language))
                 .second) {
          *err = "duplicate --voice-lang name";
          return false;
        }
        return true;
      });
  parser.AddCustomOption(
      "", "--voice-text", "NAME=TEXT|PATH",
      "Reference transcript for a --voice, given inline or as a file path; "
      "defaults to a .txt sidecar beside the WAV (repeatable)",
      "Model",
      [options](std::string_view, std::string_view value, std::string* err) {
        std::string name;
        std::string text;
        if (!SplitNameValue(value, "--voice-text", &name, &text, err)) {
          return false;
        }
        if (!options->voice_text_specs.emplace(std::move(name), std::move(text))
                 .second) {
          *err = "duplicate --voice-text name";
          return false;
        }
        return true;
      });
}

}  // namespace

void PrintServeHelp(std::string_view program_name,
                    std::string_view subcommand) {
  if (subcommand == "audio-generation") {
    std::filesystem::path model;
    std::filesystem::path vae_model;
    std::string prompt;
    std::string lyrics;
    std::string out_path;
    std::uint64_t seed = 831001;
    double seconds = 0;
    bool plan_only = false;
    ArgParser parser(std::string(program_name) + " serve audio-generation",
                     "Generate YuE2 music to a WAV file (one-shot).");
    parser.AddOption("-m", "--model", "DIR", "YuE2-3B model directory",
                     "Model", &model);
    parser.AddOption("", "--vae-model", "DIR",
                     "YuE2-Vae directory (default: beside --model)", "Model",
                     &vae_model);
    parser.AddOption("", "--prompt", "TEXT", "Style prompt", "Request",
                     &prompt);
    parser.AddOption("", "--lyrics", "TEXT", "Lyrics text", "Request",
                     &lyrics);
    parser.AddOption("", "--out", "PATH", "Output WAV path", "Request",
                     &out_path);
    parser.AddOption("", "--seed", "N", "Generation seed", "Request", &seed);
    parser.AddOption("", "--seconds", "N",
                     "Maximum duration in seconds (0 = model default)",
                     "Request", &seconds);
    parser.AddFlag("", "--plan-only", "Only generate the ABC score plan",
                   "Request", &plan_only);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "image") {
    std::filesystem::path model;
    std::string name = "Qwen-Image-2.1";
    ArgParser parser(std::string(program_name) + " serve image",
                     "Serve Qwen-Image-2.1 generation and editing.");
    parser.AddOption("-m", "--model", "DIR",
                     "Qwen-Image-2.1 safetensors directory", "Model", &model);
    parser.AddOption("", "--served-model-name", "NAME", "Public API model ID",
                     "Model", &name);
    std::string image_backend_flag;
    parser.AddOption("", "--backend", "gpu|npu",
                     "Image backend override (default: auto from model_index.json). "
                     "Qwen-Image -> GPU; Z-Image / FLUX / MOSS -> NPU",
                     "Model", &image_backend_flag);
    std::size_t steps_default = 0;
    parser.AddOption("", "--steps-default", "N",
                     "Denoising steps for requests that omit 'steps' (2-100)",
                     "Model", &steps_default);
    std::string default_size;
    parser.AddOption(
        "", "--default-size", "WxH",
        "Output size for requests that omit 'size' (default: 512x512 "
        "on the NPU, 1024x1024 on the GPU)",
        "Model", &default_size);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    parser.PrintHelp();
    return;
  }
  if (subcommand == "video") {
    std::filesystem::path video_model;
    std::filesystem::path video_root = "video-jobs";
    std::filesystem::path video_manifest = DefaultH3SourceManifest();
    std::uint64_t video_ttl_seconds = 3600;

    mbufo::cli::ArgParser parser(
        std::string(program_name) + " serve video",
        "Start the MiniMax H3 text-to-video HTTP generation server.");
    parser.AddOption("-m", "--model", "DIR",
                     "Operator-supplied MiniMax H3 directory", "Model",
                     &video_model);
    parser.AddOption(
        "", "--root", "DIR",
        "Storage root for persistent video jobs (default: video-jobs)",
        "Storage", &video_root);
    parser.AddOption("", "--manifest", "PATH", "Pinned H3 manifest override",
                     "Storage", &video_manifest);
    parser.AddOption("", "--ttl", "SEC",
                     "Completed-artifact TTL in seconds (default: 3600)",
                     "Storage", &video_ttl_seconds);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help);
    parser.PrintHelp();
    return;
  }

  if (subcommand == "tts" || subcommand == "asr") {
    const bool tts = subcommand == "tts";
    SpeechOptions options{.context = tts ? 4096U : 1024U};
    ArgParser parser(
        std::string(program_name) + " serve " + std::string(subcommand),
        tts ? "Serve Qwen3-TTS speech synthesis."
            : "Serve Qwen3-ASR transcription.");
    AddSpeechOptions(parser, tts, &options);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help, false);
    parser.PrintHelp();
    return;
  }

  if (subcommand == "llm") {
    std::string model;
    std::string served_model_name;
    std::uint32_t max_context = 0;
    std::int64_t max_tokens = -1;
    sampling::SamplingConfig sampling_config;
    std::string reasoning_mode = "auto";
    std::string reasoning_effort = "auto";
    std::string preserve_thinking = "auto";
    std::int64_t reasoning_budget = -1;
    std::string speculative_backend;
    std::string dflash_model_path;
    std::string draft_policy;
    std::string dspark_model_path;
    std::string mtp_model_path;
    std::string vision_model_path;
    std::size_t draft_tokens = 5;
    std::size_t min_draft_tokens = 1;
    std::size_t prefill_chunk_tokens =
        server::kDefaultDecodeActivePrefillTokens;
    std::size_t max_pending_requests = 16;
    std::size_t max_pending_requests_per_client = 0;
    std::uint64_t request_timeout_ms = 0;
    std::uint64_t stall_timeout_ms = 0;
    std::size_t max_output_bytes = server::kDefaultMaxOutputBytes;
    std::size_t max_buffered_output_bytes =
        server::kDefaultMaxBufferedOutputBytes;
    std::size_t max_buffered_output_bytes_total =
        server::kDefaultMaxBufferedOutputBytesTotal;
    std::size_t cache_ram_bytes = 0;
    std::size_t cache_ram_reserve_bytes = 0;
    std::filesystem::path cache_disk_directory;
    std::size_t cache_disk_bytes =
        server::TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
    std::size_t cache_disk_staging_bytes = 0;
    bool log_progress = false;
    bool enable_yarn = false;
    std::string trace_path;

    mbufo::cli::ArgParser parser(
        std::string(program_name) + " serve llm",
        "Start the OpenAI/Anthropic-compatible text LLM HTTP server.");

    // Model & Context
    parser.AddOption("-m", "--model", "PATH",
                     "Path to GGUF model file (required)", "Model", &model);
    parser.AddOption("", "--mmproj", "PATH",
                     "Qwen BF16 vision sidecar (auto-discovered beside model)",
                     "Model", &vision_model_path);
    parser.AddOption("", "--served-model-name", "ID",
                     "Model identifier exposed by the OpenAI API (repeatable; "
                     "the first is primary)",
                     "Model", &served_model_name);
    parser.AddOption(
        "-c", "--context", "N",
        "Context tokens per session (default: 0 = model native context)",
        "Model", &max_context);
    parser.AddFlag(
        "", "--enable-yarn",
        "Flash-Next / Qwen4: static YaRN, required for --context above "
        "the model's native context (262144 for Flash-Next, "
        "1048576 for Qwen4); it applies to every request",
        "Model", &enable_yarn);

    // Sampling Defaults
    parser.AddOption(
        "-n", "--max-tokens", "N",
        "Default new-token limit (default: -1 = until EOS or context full)",
        "Sampling Defaults", &max_tokens);
    RegisterSamplingOptions(parser, &sampling_config, "Sampling Defaults", true,
                            true);

    // Reasoning Defaults
    parser.AddOption(
        "", "--think", "MODE",
        "Default reasoning mode: on, off, or auto (default: model)",
        "Reasoning Defaults", &reasoning_mode);
    parser.AddOption(
        "", "--reasoning-effort", "LEVEL",
        "Default effort: auto, minimal, low, medium, high, xhigh, or max",
        "Reasoning Defaults", &reasoning_effort);
    parser.AddOption("", "--preserve-thinking", "MODE",
                     "Replay prior reasoning: on, off, or auto",
                     "Reasoning Defaults", &preserve_thinking);
    parser.AddOption(
        "", "--reasoning-budget", "N",
        "Reasoning tokens before </think> is forced: -1 unlimited, 0 none "
        "(default: -1)",
        "Reasoning Defaults", &reasoning_budget);

    // Speculative & Hardware
    parser.AddOption("", "--speculative", "MODE",
                     "HTTP draft backend: dspark, dflash2, mtp, or off",
                     "Speculative", &speculative_backend);
    parser.AddOption("", "--dflash-model", "PATH",
                     "Path to Qwen DFlash2 GGUF file", "Speculative",
                     &dflash_model_path);
    parser.AddOption(
        "", "--draft-policy", "POLICY",
        "DFlash2 block length: fixed or adaptive (default: adaptive)",
        "Speculative", &draft_policy);
    parser.AddOption("", "--dspark-model", "PATH",
                     "Path to DeepSeek V4 Flash DSpark support GGUF file",
                     "Speculative", &dspark_model_path);
    parser.AddOption("", "--mtp-model", "PATH",
                     "Path to the MTP draft GGUF (Qwen3.8-Flash-Next: the "
                     "mtp-...-shared-*.gguf sidecar; Gemma 4: the "
                     "mtp-gemma-... sidecar)",
                     "Speculative", &mtp_model_path);
    parser.AddOption(
        "-d", "--draft-tokens", "N",
        "Maximum speculative draft tokens evaluated per step (default: 5)",
        "Speculative", &draft_tokens);

    parser.AddOption("", "--min-draft-tokens", "N",
                     "Adaptive draft floor (default: 1)", "Speculative",
                     &min_draft_tokens);
    parser.AddOption(
        "", "--prefill-chunk", "N",
        "Maximum prompt tokens between active decode rounds (default: 512)",
        "Scheduling", &prefill_chunk_tokens);
    parser.AddOption("", "--max-pending", "N",
                     "Maximum queued generation requests (default: 16)",
                     "Scheduling", &max_pending_requests);
    parser.AddOption(
        "", "--max-pending-per-client", "N",
        "Maximum queued requests per client IP (default: --max-pending)",
        "Scheduling", &max_pending_requests_per_client);
    parser.AddOption(
        "", "--request-timeout-ms", "MS",
        "Queue plus generation timeout; 0 disables it (default: 0)",
        "Scheduling", &request_timeout_ms);
    parser.AddOption(
        "", "--stall-timeout-ms", "MS",
        "Exit as device_lost when generation makes no progress for this "
        "long; at least 60000, 0 disables it (default: 0)",
        "Scheduling", &stall_timeout_ms);
    parser.AddOption("", "--max-output-bytes", "N",
                     "Maximum generated bytes per request (default: 1048576)",
                     "Scheduling", &max_output_bytes);
    parser.AddOption("", "--max-buffered-output-bytes", "N",
                     "Maximum queued stream bytes per request (default: 65536)",
                     "Scheduling", &max_buffered_output_bytes);
    parser.AddOption(
        "", "--max-buffered-output-total", "N",
        "Maximum queued stream bytes across requests (default: 262144)",
        "Scheduling", &max_buffered_output_bytes_total);
    parser.AddOption(
        "", "--cache-ram-bytes", "N",
        "Retained RAM-cache byte budget (default: 0 = auto: half of free "
        "RAM, at most 32 GiB; explicit values may use free RAM minus 4 GiB). "
        "Flash-Next pins it about 1 GiB at a time as captures need it",
        "Cache", &cache_ram_bytes);
    parser.AddOption("", "--cache-ram-reserve-bytes", "N",
                     "RAM left to the OS and other processes (default: 0 = "
                     "4 GiB). With a reserve set, the automatic RAM-cache "
                     "budget is free RAM minus the reserve, without the "
                     "32 GiB cap",
                     "Cache", &cache_ram_reserve_bytes);
    parser.AddOption("", "--cache-disk", "DIR",
                     "Opt-in restart-safe continuation cache directory "
                     "(Flash-Next: owned by one process)",
                     "Cache", &cache_disk_directory);
    parser.AddOption("", "--cache-disk-bytes", "N",
                     "Retained disk-cache byte budget (default: " +
                         std::to_string(cache_disk_bytes) + ")",
                     "Cache", &cache_disk_bytes);
    parser.AddOption(
        "", "--cache-disk-staging-bytes", "N",
        "Flash-Next: pinned disk transfer buffer allocated at startup within "
        "the RAM ceiling, not a checkpoint size limit (default: 0 = 1 MiB). "
        "Other models: RAM limit for queued snapshots and each disk read "
        "(default: 0 = auto, at most the disk budget and 1/8 available RAM)",
        "Cache", &cache_disk_staging_bytes);
    parser.AddFlag("", "--log-progress",
                   "Log live prefill and decode progress (needs "
                   "--log-level=info or debug)",
                   "Logging", &log_progress);
    parser.AddOption("", "--trace", "PATH", kTraceHelp, "Logging", &trace_path);
    ServerOptionHelpTargets server_help;
    AddServerOptionsForHelp(parser, &server_help);
    parser.PrintHelp();
    return;
  }

  std::cout
      << "Usage: " << program_name
      << " serve [SERVER_OPTIONS] [COMMAND] [OPTIONS]\n\n"
      << "Start the OpenAI-compatible HTTP server for a specific model "
         "modality.\n\n"
      << "Commands:\n"
      << "  llm       Serve text LLM endpoints (/v1/chat/completions, "
         "/v1/completions) [default]\n"
      << "  video     Serve MiniMax H3 video generation endpoint "
         "(/v1/video/generations)\n"
      << "  image     Serve Qwen-Image-2.1 (/v1/images/generations, "
         "/v1/images/edits)\n"
      << "  tts       Serve Qwen3-TTS speech synthesis (/v1/audio/speech)\n"
      << "  asr       Serve Qwen3-ASR transcription "
         "(/v1/audio/transcriptions)\n\n"
      << "Server:\n"
      << "  -i, --host <IP>        Bind address (default: 127.0.0.1)\n"
      << "  -p, --port <N>         Port to listen on (default: 8080)\n"
      << "  -j, --sessions <N>     Preallocated GPU request sessions "
         "(default: 4 for llm, 1 otherwise)\n"
      << "      --max-connections <N>\n"
      << "                         Maximum simultaneous HTTP connections "
         "(default: 16)\n"
      << "      --max-request-bytes <N>\n"
      << "                         Maximum HTTP request body bytes (default: "
         "8388608)\n"
      << "      --api-key <KEY>    Require Bearer authorization for requests\n"
      << "\nLogging:\n"
      << "      --log-level <LEVEL>\n"
      << "                         " << kLogLevelHelp << "\n"
      << "  -v, --verbose          " << kVerboseHelp << "\n"
      << "\nGeneral:\n"
      << "  -h, --help             Print help\n";
}

int RunServe(std::span<const char* const> args) {
  (void)std::setvbuf(stdout, nullptr, _IONBF, 0);
  (void)std::setvbuf(stderr, nullptr, _IONBF, 0);
  std::cout.setf(std::ios::unitbuf);
  std::cerr.setf(std::ios::unitbuf);
  // An exception that escapes a load path terminates without unwinding, so no
  // destructor reports it and the process exits with an empty log. Naming the
  // reason here is the difference between a diagnosable failure and a server
  // that simply vanished after event=load_started.
  ReportTerminationReason();
  InstallFatalSignalReporter();

  std::string host = "127.0.0.1";
  if (const char* env_host = std::getenv("HOST");
      env_host != nullptr && *env_host != '\0') {
    host = env_host;
  } else if (const char* env_strix_host = std::getenv("MBUFO_HOST");
             env_strix_host != nullptr && *env_strix_host != '\0') {
    host = env_strix_host;
  }

  int port = 8080;
  if (const char* env_port = std::getenv("PORT");
      env_port != nullptr && *env_port != '\0') {
    const std::string_view sv(env_port);
    int parsed_port = 0;
    auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), parsed_port);
    if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
      port = parsed_port;
    }
  } else if (const char* env_strix_port = std::getenv("MBUFO_PORT");
             env_strix_port != nullptr && *env_strix_port != '\0') {
    const std::string_view sv(env_strix_port);
    int parsed_port = 0;
    auto [ptr, ec] =
        std::from_chars(sv.data(), sv.data() + sv.size(), parsed_port);
    if (ec == std::errc{} && ptr == sv.data() + sv.size()) {
      port = parsed_port;
    }
  }

  std::size_t session_count = 1;
  std::size_t max_connections = 16;
  std::size_t max_request_body_bytes =
      static_cast<std::size_t>(128) * 1024 * 1024;
  std::string api_key;
  ServerLogOptions log_options;

  // Identify the modality only after leading server options. The selected
  // parser consumes every option together, so --served-model-name -v and
  // --model audio cannot be mistaken for server flags or subcommands.
  ArgParser server_parser("mbufo serve");
  const auto add_server_options = [&](ArgParser& parser,
                                      bool include_sessions = true) {
    AddServerOptions(
        parser, &host, &port, include_sessions ? &session_count : nullptr,
        &max_connections, &max_request_body_bytes, &api_key, &log_options);
  };
  add_server_options(server_parser);
  std::string subcommand = "llm";
  std::vector<const char*> sub_args(args.begin(), args.end());
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string_view arg = args[i];
    const auto equals = arg.find('=');
    const auto* option = server_parser.FindOption(arg.substr(0, equals));
    if (option != nullptr) {
      if (!option->is_flag && equals == std::string_view::npos) {
        ++i;
      }
      continue;
    }
    if (arg == "llm" || arg == "video" || (arg == "tts" || arg == "asr") ||
        arg == "image" || arg == "d3" || arg == "whisper" ||
        arg == "cohere-asr" || arg == "audio-generation") {
      subcommand = arg;
      sub_args.erase(sub_args.begin() + static_cast<std::ptrdiff_t>(i));
    } else if (arg == "--help" || arg == "-h" || arg == "help") {
      const std::string_view topic =
          arg == "help" && i + 1 < args.size() ? args[i + 1] : "";
      if (!topic.empty() && topic != "llm" && topic != "video" &&
          topic != "tts" && topic != "asr" && topic != "image" &&
          topic != "d3" && topic != "whisper" && topic != "cohere-asr" &&
          topic != "audio-generation") {
        std::cerr << "Error: unknown serve command '" << topic << "'\n";
        return 2;
      }
      PrintServeHelp("mbufo", topic);
      return 0;
    }
    break;
  }
  // Hardware queues are claimed on the first HIP dispatch and held for the
  // lifetime of the process, so the budget is decided once per invocation,
  // after the modality parser has armed the log threshold and before any
  // model loads. It lives in `prepare_server_options` so the emitted
  // `queue_budget` line already obeys `--log-level`. Help output loads nothing
  // and returns before that point.

  const auto prepare_server_options = [&] {
    if (!mbufo::server::IsListenAddress(host)) {
      std::cerr << "Error: --host must be an IPv4 or IPv6 address\n";
      return false;
    }
    if (port < 0 || port > 65535) {
      std::cerr << "Error: --port must be between 0 and 65535\n";
      return false;
    }
    if (session_count == 0 || max_connections == 0 ||
        max_request_body_bytes == 0) {
      std::cerr << "Error: server limits must be positive\n";
      return false;
    }
    // Arm verbosity here: this runs after every server option is parsed and
    // before the first loader, cache or HTTP line is written, so one call sets
    // the level for all modalities. `-v/--verbose` is shorthand for
    // `--log-level=debug`, so the two spellings together are a conflict to
    // report, not a precedence to resolve silently.
    if (log_options.verbose && log_options.level.has_value()) {
      std::cerr << "Error: --verbose is shorthand for --log-level=debug, so "
                   "it cannot combine with --log-level\n";
      return false;
    }
    const server::LogLevel resolved =
        log_options.verbose
            ? server::LogLevel::kDebug
            : log_options.level.value_or(server::LogLevel::kInfo);
    server::Logger::SetLevel(resolved);
    // The queue plan is applied only after a valid invocation is established,
    // and the `queue_budget` line is emitted now so an absolute threshold
    // (`--log-level=error`) suppresses this INFO startup diagnostic with the
    // rest of the boot sequence instead of leaking it before SetLevel ran.
    const auto profile =
        subcommand == "llm" ? diagnostics::QueueProfile::kText
        : (subcommand == "tts" || subcommand == "asr" ||
           subcommand == "whisper" || subcommand == "cohere-asr")
            ? diagnostics::QueueProfile::kAudio
            : diagnostics::QueueProfile::kUnmeasured;
    const auto plan =
        diagnostics::PlanQueues(profile, diagnostics::QueryQueueCensus(),
                                std::getenv("GPU_MAX_HW_QUEUES"));
    diagnostics::ApplyQueuePlan(plan);
    server::Logger::Info("gpu",
                         diagnostics::DescribeQueuePlan(subcommand, plan));
    if (plan.may_exceed_budget) {
      server::Logger::Warn("gpu", diagnostics::DescribeQueuePressure(plan));
    }
    // Deliberately emitted before the model opens: a load that fails or hangs
    // never reaches the INFO `event=listening` banner in HttpServer::run, so
    // this is the only record of the resolved options and the armed threshold.
    // The overlap on the listener limits is intentional: the two lines mark
    // different points in the lifecycle at different tiers, so neither can
    // replace the other.
    const std::string options_line =
        "event=options host=" + host + " port=" + std::to_string(port) +
        " max_connections=" + std::to_string(max_connections) +
        " max_request_bytes=" + std::to_string(max_request_body_bytes) +
        " api_key=" + (api_key.empty() ? "unset" : "set") +
        " log_level=" + std::string(server::LogLevelName(resolved));
    server::Logger::Debug("server", options_line);
    return true;
  };
  std::string parse_err;

  std::shared_ptr<server::InferenceBackend> backend;
  std::shared_ptr<server::ModelRegistry> registry;
  std::shared_ptr<server::ModelAdminService> admin;
  // Assigned inside the llm block (before the multi-model branch) so both
  // multi-model and single-model admin services share the same loader.
  server::ModelLoader admin_loader;
  server::MemoryProbe admin_probe;
  std::shared_ptr<server::VideoJobService> video_jobs;
  std::shared_ptr<server::AudioJobService> audio_jobs;
  std::shared_ptr<server::TtsService> tts;
  std::shared_ptr<server::AsrService> asr;
  std::shared_ptr<server::ImageService> images;
  std::shared_ptr<server::ImageJobService> image_jobs;
#ifdef MBUFO_HAVE_D3_NPU
  std::shared_ptr<server::D3Service> d3;
#endif

  if (subcommand == "image") {
    std::filesystem::path model;
    std::string name = "Qwen-Image-2.1";
    ArgParser parser("mbufo serve image",
                     "Serve Qwen-Image-2.1 generation and editing.");
    parser.AddOption("-m", "--model", "DIR",
                     "Qwen-Image-2.1 safetensors directory", "Model", &model);
    parser.AddOption("", "--served-model-name", "NAME", "Public API model ID",
                     "Model", &name);
    std::string image_backend_flag;
    parser.AddOption("", "--backend", "gpu|npu",
                     "Image backend override (default: auto from model_index.json). "
                     "Qwen-Image -> GPU; Z-Image / FLUX / MOSS -> NPU",
                     "Model", &image_backend_flag);
    std::size_t steps_default = 0;
    parser.AddOption("", "--steps-default", "N",
                     "Denoising steps for requests that omit 'steps' (2-100)",
                     "Model", &steps_default);
    std::string default_size;
    parser.AddOption(
        "", "--default-size", "WxH",
        "Output size for requests that omit 'size' (default: 512x512 "
        "on the NPU, 1024x1024 on the GPU)",
        "Model", &default_size);
    std::filesystem::path jobs_root = "image-jobs";
    parser.AddOption("", "--jobs-root", "DIR",
                     "Image job storage directory", "Storage", &jobs_root);
    std::uint64_t jobs_ttl_seconds = 3600;
    parser.AddOption("", "--jobs-ttl", "SECONDS",
                     "Completed image artifact lifetime", "Storage",
                     &jobs_ttl_seconds);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("mbufo", "image");
      return 0;
    }
    if (!prepare_server_options())
      return 2;
    if (steps_default != 0 && (steps_default < 2 || steps_default > 100)) {
      std::cerr << "Error: --steps-default must be an integer from 2 to 100\n";
      return 2;
    }
    int default_width = 0;
    int default_height = 0;
    if (!default_size.empty()) {
      char tail = 0;
      if (std::sscanf(default_size.c_str(), "%dx%d%c", &default_width,
                      &default_height, &tail) != 2 ||
          default_width < 32 || default_height < 32 || default_width > 4096 ||
          default_height > 4096 || default_width % 32 != 0 ||
          default_height % 32 != 0) {
        std::cerr << "Error: --default-size must be WIDTHxHEIGHT with sides "
                     "that are multiples of 32, at most 4096\n";
        return 2;
      }
    }
    if (model.empty()) {
      std::cerr << "Error: --model <DIR> is required for image server\n";
      return 2;
    }
    ModelLoadLog load_log("qwen_image_21", model);
    const server::ImageFamily family = server::DetectImageFamily(model);
    server::ImageBackendKind backend_kind =
        (family == server::ImageFamily::kQwenImage)
            ? server::ImageBackendKind::kGpu
            : server::ImageBackendKind::kNpu;
    if (!image_backend_flag.empty() &&
        !server::ParseImageBackendKind(image_backend_flag, &backend_kind)) {
      std::cerr << "Error: --backend must be gpu or npu\n";
      return 2;
    }
    try {
      std::string backend_error;
      std::shared_ptr<server::ImageBackend> backend =
          server::MakeImageBackend(backend_kind, family, model, &backend_error);
      if (!backend) {
        std::cerr << "Error loading image backend: " << backend_error << '\n';
        return 1;
      }
      images = std::make_shared<server::ImageService>(
          std::move(backend), name, static_cast<int>(steps_default));
      if (default_width > 0)
        images->SetDefaultSize(default_width, default_height);
    } catch (const std::exception& error) {
      std::cerr << "Error loading Qwen-Image-2.1: " << error.what() << '\n';
      return 1;
    }
    load_log.Complete("model=" + name + " weights=mapped warmup=running");
    image_jobs = std::make_shared<server::ImageJobService>(
        server::ImageJobServiceOptions{
            .storage_root = jobs_root,
            .queue_capacity = 1,
            .artifact_ttl = std::chrono::seconds(
                static_cast<std::chrono::seconds::rep>(jobs_ttl_seconds)),
            .id_factory = {},
            .now = {},
            .runner = {},
        },
        images);
    if (!image_jobs->ready()) {
      std::cerr << "Error enabling image job service: "
                << image_jobs->initialization_error() << '\n';
      return 1;
    }
#ifdef MBUFO_HAVE_D3_NPU
  } else if (subcommand == "d3") {
    std::filesystem::path model;
    std::string name = "d3-lite";
    std::string quant = "q8";
    ArgParser parser(
        "mbufo serve d3",
        "Serve D3 System One decisions on the NPU (/v1/systemone).");
    parser.AddOption("-m", "--model", "DIR",
                     "D3 HF checkpoint directory (d3-lite)", "Model", &model);
    parser.AddOption("", "--served-model-name", "NAME", "Public model ID",
                     "Model", &name);
    parser.AddOption("", "--quant", "q8|q4",
                     "NPU weight quantization (default q8)", "Model", &quant);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty()) {
      std::cerr << "Error: --model <DIR> is required for d3 server\n";
      return 2;
    }
    ModelLoadLog load_log("d3", model);
    d3 = std::make_shared<server::D3Service>(model.string(), name, quant);
    if (!d3->ready()) {
      std::cerr << "Error loading D3: " << d3->initialization_error() << '\n';
      return 1;
    }
    load_log.Complete("model=" + name + " quant=" + quant + " device=npu");
  } else if (subcommand == "whisper") {
    std::filesystem::path model;
    std::string name = "whisper-v3-turbo";
    ArgParser parser("mbufo serve whisper",
                     "Serve Whisper-V3-Turbo transcription on the NPU "
                     "(/v1/audio/transcriptions).");
    parser.AddOption("-m", "--model", "FILE",
                     "whisper.cpp ggml-large-v3-turbo.bin", "Model", &model);
    parser.AddOption("", "--served-model-name", "NAME", "Public model ID",
                     "Model", &name);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty()) {
      std::cerr << "Error: --model <FILE> is required for whisper server\n";
      return 2;
    }
    ModelLoadLog load_log("whisper", model);
    std::string werr;
    auto runner = server::MakeWhisperNpuRunner(model.string(), &werr);
    if (!runner) {
      std::cerr << "Error loading Whisper: " << werr << '\n';
      return 1;
    }
    asr = std::make_shared<server::AsrService>(server::AsrServiceOptions{
        .model_root = model,
        .native_context_tokens = 0,
        .validate_model = false,
        .model_id = name,
        .runner = std::move(runner),
    });
    load_log.Complete("model=" + name + " device=npu");
  } else if (subcommand == "cohere-asr") {
    std::filesystem::path model;
    std::string name = "cohere-transcribe-2.0-nano";
    ArgParser parser("mbufo serve cohere-asr",
                     "Serve Cohere Transcribe 2 Nano on the NPU "
                     "(/v1/audio/transcriptions).");
    parser.AddOption("-m", "--model", "DIR",
                     "Directory of model.safetensors and tokenizer.json",
                     "Model", &model);
    parser.AddOption("", "--served-model-name", "NAME", "Public model ID",
                     "Model", &name);
    std::string backend = "npu";
    parser.AddOption("", "--backend", "npu|cpu",
                     "cpu = fp32 on the host, slow, for quality checks",
                     "Model", &backend);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty()) {
      std::cerr << "Error: --model <DIR> is required for cohere-asr server\n";
      return 2;
    }
    if (backend != "npu" && backend != "cpu") {
      std::cerr << "Error: --backend must be npu or cpu\n";
      return 2;
    }
    ModelLoadLog load_log("cohere-asr", model);
    std::string open_error;
    auto runner = server::MakeCohereAsrNpuRunner(model.string(),
                                                 backend == "cpu", &open_error);
    if (!runner) {
      std::cerr << "Error loading Cohere Transcribe: " << open_error << '\n';
      return 1;
    }
    asr = std::make_shared<server::AsrService>(server::AsrServiceOptions{
        .model_root = model,
        .native_context_tokens = 0,
        .validate_model = false,
        .model_id = name,
        .runner = std::move(runner),
    });
    load_log.Complete("model=" + name + " device=" + backend);
#endif
  } else if (subcommand == "video") {
    std::filesystem::path video_model;
    std::filesystem::path video_root = "video-jobs";
    std::filesystem::path video_manifest = DefaultH3SourceManifest();
    std::uint64_t video_ttl_seconds = 3600;

    mbufo::cli::ArgParser video_parser(
        "mbufo serve video", "Start the MiniMax H3 video generation server.");
    video_parser.AddOption("-m", "--model", "DIR",
                           "Operator-supplied MiniMax H3 directory", "Model",
                           &video_model);
    video_parser.AddOption("", "--root", "DIR",
                           "Storage root for persistent video jobs", "Storage",
                           &video_root);
    video_parser.AddOption("", "--manifest", "PATH",
                           "Pinned H3 manifest override", "Storage",
                           &video_manifest);
    video_parser.AddOption("", "--ttl", "SEC",
                           "Completed-artifact TTL in seconds", "Storage",
                           &video_ttl_seconds);

    add_server_options(video_parser);
    if (!video_parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintServeHelp("mbufo", "video");
      return 2;
    }
    if (video_parser.IsHelpRequested()) {
      PrintServeHelp("mbufo", "video");
      return 0;
    }
    if (!prepare_server_options()) {
      return 2;
    }

    if (video_ttl_seconds == 0 ||
        video_ttl_seconds >
            static_cast<std::uint64_t>(std::chrono::seconds::max().count())) {
      std::cerr << "Error: --ttl must be a positive duration\n";
      return 2;
    }

    if (video_model.empty()) {
      std::cerr << "Error: --model <DIR> is required for video server\n";
      PrintServeHelp("mbufo", "video");
      return 2;
    }

    ModelLoadLog load_log("video_inventory", video_model);
    video_jobs = std::make_shared<server::VideoJobService>(
        server::VideoJobServiceOptions{
            .model_root = video_model,
            .source_manifest = video_manifest,
            .storage_root = video_root,
            .queue_capacity = 1,
            .artifact_ttl = std::chrono::seconds(
                static_cast<std::chrono::seconds::rep>(video_ttl_seconds)),
            .validate_model_inventory = true,
            .id_factory = {},
            .now = {},
            .runner = {},
        });
    if (!video_jobs->ready()) {
      std::cerr << "Error enabling MiniMax H3 video service: "
                << video_jobs->initialization_error() << '\n';
      return 1;
    }
    load_log.Complete(
        "model=minimax-h3 sessions=1 queue_capacity=1 weights=lazy", false);
  } else if (subcommand == "audio-generation") {
    std::filesystem::path model;
    std::filesystem::path vae_model;
    std::string prompt;
    std::string lyrics;
    std::string out_path;
    std::uint64_t seed = 831001;
    double seconds = 0;
    bool plan_only = false;
    ArgParser parser("mbufo serve audio-generation",
                     "Generate YuE2 music to a WAV file (one-shot).");
    parser.AddOption("-m", "--model", "DIR", "YuE2-3B model directory",
                     "Model", &model);
    parser.AddOption("", "--vae-model", "DIR",
                     "YuE2-Vae directory (default: beside --model)", "Model",
                     &vae_model);
    parser.AddOption("", "--prompt", "TEXT", "Style prompt", "Request",
                     &prompt);
    parser.AddOption("", "--lyrics", "TEXT", "Lyrics text", "Request",
                     &lyrics);
    parser.AddOption("", "--out", "PATH", "Output WAV path", "Request",
                     &out_path);
    parser.AddOption("", "--seed", "N", "Generation seed", "Request", &seed);
    parser.AddOption("", "--seconds", "N",
                     "Maximum duration in seconds (0 = model default)",
                     "Request", &seconds);
    parser.AddFlag("", "--plan-only", "Only generate the ABC score plan",
                   "Request", &plan_only);
    std::filesystem::path storage_root = "audio-jobs";
    parser.AddOption("", "--jobs-root", "DIR",
                     "Audio job storage directory (server mode)", "Storage",
                     &storage_root);
    std::uint64_t ttl_seconds = 3600;
    parser.AddOption("", "--ttl", "SECONDS",
                     "Completed audio artifact lifetime (server mode)",
                     "Storage", &ttl_seconds);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("mbufo", "audio-generation");
      return 0;
    }
    if (!prepare_server_options())
      return 2;
    if (model.empty()) {
      std::cerr << "Error: --model <DIR> is required\n";
      return 2;
    }
    if (!out_path.empty()) {
      // One-shot mode: --out writes the WAV (or the plan) and exits.
    server::Yue2Service service(server::Yue2ServiceOptions{
        .model_root = model, .vae_root = vae_model});
    if (!service.ready()) {
      std::cerr << "Error loading YuE2: " << service.initialization_error()
                << '\n';
      return 1;
    }
    server::Yue2Request request;
    request.prompt = prompt;
    request.lyrics = lyrics;
    request.plan_only = plan_only;
    request.seed = seed;
    if (seconds > 0)
      request.duration_seconds = seconds;
    {
      std::string cfg_error;
      models::yue2::GenerationDefaults defaults;
      models::yue2::BackboneConfig config;
      if (!models::yue2::LoadBackboneConfig(model, &config, &defaults,
                                            &cfg_error)) {
        std::cerr << "Error: " << cfg_error << '\n';
        return 1;
      }
      request.abc = defaults.abc;
      request.semantic = defaults.semantic;
    }
    server::Yue2Result result;
    std::string gen_error;
    const auto started = std::chrono::steady_clock::now();
    const bool ok = service.Generate(
        request, [] { return false; },
        [](std::string_view stage, std::uint64_t done, std::uint64_t total) {
          std::cerr << "yue2 stage=" << stage << " done=" << done;
          if (total)
            std::cerr << " total=" << total;
          std::cerr << '\n';
          return true;
        },
        &result, &gen_error);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started)
            .count();
    if (!ok) {
      std::cerr << "Error generating YuE2 music: " << gen_error << '\n';
      return 1;
    }
    std::cerr << "yue2 telemetry=" << result.telemetry_json << '\n';
    std::cerr << "yue2 wall_ms=" << elapsed_ms
              << " truncated=" << (result.truncated ? 1 : 0) << '\n';
    if (!result.score_format.empty()) {
      std::cerr << "yue2 score_format=" << result.score_format << '\n';
    }
    if (plan_only) {
      std::cout << result.score << '\n';
      return 0;
    }
    if (result.sample_rate == 0 || result.samples.empty()) {
      std::cerr << "Error: YuE2 produced no audio\n";
      return 1;
    }
    const std::uint32_t channels = result.channels == 0 ? 2 : result.channels;
    const std::string pcm = server::EncodePcm16(result.samples);
    if (pcm.empty()) {
      std::cerr << "Error: YuE2 produced invalid audio\n";
      return 1;
    }
    const std::uint16_t block_align =
        static_cast<std::uint16_t>(channels * 2);
    const auto data_bytes = static_cast<std::uint32_t>(pcm.size());
    std::string wav;
    wav.reserve(44U + data_bytes);
    const auto put32 = [&wav](std::uint32_t v) {
      wav.push_back(static_cast<char>(v & 0xFF));
      wav.push_back(static_cast<char>((v >> 8) & 0xFF));
      wav.push_back(static_cast<char>((v >> 16) & 0xFF));
      wav.push_back(static_cast<char>((v >> 24) & 0xFF));
    };
    const auto put16 = [&wav](std::uint16_t v) {
      wav.push_back(static_cast<char>(v & 0xFF));
      wav.push_back(static_cast<char>((v >> 8) & 0xFF));
    };
    wav.append("RIFF", 4);
    put32(36U + data_bytes);
    wav.append("WAVEfmt ", 8);
    put32(16);
    put16(1);
    put16(static_cast<std::uint16_t>(channels));
    put32(result.sample_rate);
    put32(result.sample_rate * block_align);
    put16(block_align);
    put16(16);
    wav.append("data", 4);
    put32(data_bytes);
    wav += pcm;
    {
      std::ofstream out(out_path, std::ios::binary);
      if (!out) {
        std::cerr << "Error: cannot write " << out_path << '\n';
        return 1;
      }
      out.write(wav.data(), static_cast<std::streamsize>(wav.size()));
      if (!out) {
        std::cerr << "Error: failed writing " << out_path << '\n';
        return 1;
      }
    }
    std::cout << "wrote " << out_path << " rate=" << result.sample_rate
              << " channels=" << channels
              << " frames=" << (result.samples.size() / channels) << '\n';
    return 0;
    }
    // Server mode: POST /v1/audio/generations creates jobs on this process.
    if (ttl_seconds == 0 ||
        ttl_seconds >
            static_cast<std::uint64_t>(std::chrono::seconds::max().count())) {
      std::cerr << "Error: --ttl must be a positive duration\n";
      return 2;
    }
    ModelLoadLog load_log("yue2", model);
    auto yue2_service = std::make_shared<server::Yue2Service>(
        server::Yue2ServiceOptions{.model_root = model,
                                   .vae_root = vae_model});
    if (!yue2_service->ready()) {
      std::cerr << "Error loading YuE2: "
                << yue2_service->initialization_error() << '\n';
      return 1;
    }
    audio_jobs = std::make_shared<server::AudioJobService>(
        server::AudioJobServiceOptions{
            .storage_root = storage_root,
            .queue_capacity = 1,
            .artifact_ttl = std::chrono::seconds(
                static_cast<std::chrono::seconds::rep>(ttl_seconds)),
            .id_factory = {},
            .now = {},
            .runner = {},
        },
        yue2_service);
    if (!audio_jobs->ready()) {
      std::cerr << "Error enabling YuE2 audio service: "
                << audio_jobs->initialization_error() << '\n';
      return 1;
    }
    load_log.Complete(
        "model=YuE2-3B sessions=1 queue_capacity=1 weights=loaded", false);
  } else if (subcommand == "tts" || subcommand == "asr") {
    const bool is_tts = subcommand == "tts";
    SpeechOptions options{.context = is_tts ? 4096U : 1024U};
    ArgParser parser("mbufo serve " + subcommand,
                     is_tts ? "Serve Qwen3-TTS speech synthesis."
                            : "Serve Qwen3-ASR transcription.");
    AddSpeechOptions(parser, is_tts, &options);
    add_server_options(parser, false);
    if (!parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << '\n';
      return 2;
    }
    if (parser.IsHelpRequested()) {
      PrintServeHelp("mbufo", subcommand);
      return 0;
    }
    if (!prepare_server_options())
      return 2;
    if (options.model.empty()) {
      std::cerr << "Error: --model <DIR> is required for " << subcommand
                << " server\n";
      return 2;
    }
    if (options.context < (is_tts ? 1U : 32U)) {
      std::cerr << "Error: --context must be at least " << (is_tts ? 1 : 32)
                << '\n';
      return 2;
    }
    if (!options.backend.empty() && options.backend != "gpu" &&
        options.backend != "npu") {
      std::cerr << "Error: --backend must be gpu or npu\n";
      return 2;
    }
    ModelLoadLog load_log(subcommand, options.model);
    if (is_tts) {
      std::map<std::string, server::TtsVoicePreset> voice_presets;
      if (!BuildVoicePresets(options.voice_specs, options.voice_text_specs,
                             options.voice_lang_specs, &voice_presets,
                             &parse_err)) {
        std::cerr << "Error: " << parse_err << '\n';
        return 2;
      }
      try {
        tts = std::make_shared<server::TtsService>(server::TtsServiceOptions{
            .model_root = options.model,
            .native_context_tokens = options.context,
            .validate_model = true,
            .model_id = options.served_model_name,
            .backend = options.backend,
            .voices = {},
            .voice_presets = std::move(voice_presets),
            .runner = {},
        });
      } catch (const std::exception& error) {
        std::cerr << "Error loading Qwen3-TTS: " << error.what() << '\n';
        return 1;
      }
      if (!tts->ready()) {
        std::cerr << "Error enabling Qwen3-TTS service: "
                  << tts->initialization_error() << '\n';
        return 1;
      }
      load_log.Complete(
          "model=" + tts->model_id() +
          " sessions=1 context_tokens=" + std::to_string(options.context));
    } else {
      try {
        asr = std::make_shared<server::AsrService>(server::AsrServiceOptions{
            .model_root = options.model,
            .native_context_tokens = options.context,
            .validate_model = true,
            .model_id = options.served_model_name,
            .backend = options.backend,
            .runner = {},
        });
      } catch (const std::exception& error) {
        std::cerr << "Error loading Qwen3-ASR: " << error.what() << '\n';
        return 1;
      }
      if (!asr->ready()) {
        std::cerr << "Error enabling Qwen3-ASR service: "
                  << asr->initialization_error() << '\n';
        return 1;
      }
      load_log.Complete(
          "model=" + asr->model_id() +
          " sessions=1 context_tokens=" + std::to_string(options.context));
    }
  } else {
    // Default to LLM server
    std::string model;
    std::vector<std::string> served_model_names;
    std::uint32_t max_context = 0;
    std::int64_t max_tokens = -1;
    sampling::SamplingConfig sampling_config;
    std::string reasoning_mode = "auto";
    std::string reasoning_effort = "auto";
    std::string preserve_thinking = "auto";
    std::int64_t reasoning_budget = -1;
    std::string speculative_backend;
    std::string dflash_model_path;
    std::string draft_policy;
    std::string dspark_model_path;
    std::string mtp_model_path;
    std::string vision_model_path;
    std::size_t draft_tokens = 5;
    std::size_t min_draft_tokens = 1;
    // q8 KV is the recommended default: it halves KV bytes with quality
    // held (measured on gfx1151 unified memory). f16 remains for hosts
    // that need exact KV arithmetic.
    std::string kv_cache_quant = std::string(server::kDefaultKvQuant);
    std::size_t prefill_chunk_tokens =
        server::kDefaultDecodeActivePrefillTokens;
    std::size_t max_pending_requests = 16;
    // Defaults to --max-pending after parsing unless supplied.
    std::size_t max_pending_requests_per_client = 0;
    std::uint64_t request_timeout_ms = 0;
    std::uint64_t stall_timeout_ms = 0;
    std::size_t max_output_bytes = server::kDefaultMaxOutputBytes;
    std::size_t max_buffered_output_bytes =
        server::kDefaultMaxBufferedOutputBytes;
    std::size_t max_buffered_output_bytes_total =
        server::kDefaultMaxBufferedOutputBytesTotal;
    std::size_t cache_ram_bytes = 0;
    std::size_t cache_ram_reserve_bytes = 0;
    std::filesystem::path cache_disk_directory;
    std::size_t cache_disk_bytes =
        server::TextRunnerDiskCacheOptions::kDefaultCapacityBytes;
    std::size_t cache_disk_staging_bytes = 0;
    bool log_progress = false;
    bool enable_yarn = false;
    // --multi-model is accepted for compatibility; the registry + admin
    // loader are always on for serve llm (there is no single-model mode).
    bool multi_model = false;
    std::string trace_path;
    std::filesystem::path config_file;

    mbufo::cli::ArgParser llm_parser(
        "mbufo serve llm",
        "Start the OpenAI/Anthropic-compatible text LLM HTTP server.");
    llm_parser.AddOption("-m", "--model", "PATH",
                         "Path to GGUF model file (required)", "Model", &model);
    llm_parser.AddOption(
        "", "--mmproj", "PATH",
        "Qwen BF16 vision sidecar (auto-discovered beside model)", "Model",
        &vision_model_path);
    llm_parser.AddCustomOption(
        "", "--served-model-name", "ID",
        "Model identifier exposed by the OpenAI API (repeatable; the first "
        "is primary)",
        "Model",
        [&served_model_names](std::string_view, std::string_view value,
                              std::string* err) {
          if (std::ranges::find(served_model_names, value) !=
              served_model_names.end()) {
            *err = "duplicate --served-model-name";
            return false;
          }
          if (!value.empty())
            served_model_names.emplace_back(value);
          return true;
        });
    llm_parser.AddOption(
        "-c", "--context", "N",
        "Context tokens per session (default: 0 = model native context)",
        "Model", &max_context);
    llm_parser.AddFlag(
        "", "--enable-yarn",
        "Flash-Next / Qwen4: static YaRN, required for --context "
        "above the model's native context (262144 for "
        "Flash-Next, 1048576 for Qwen4); it applies to every "
        "request",
        "Model", &enable_yarn);
    llm_parser.AddFlag(
        "", "--multi-model",
        "Compatibility no-op: the model registry is always enabled. The "
        "startup model (if any) is the default, and POST "
        "/admin/load|eject add/remove more models at runtime. Requests "
        "route by their `model` field.",
        "Model", &multi_model);
    llm_parser.AddOption(
        "-n", "--max-tokens", "N",
        "Default new-token limit (default: -1 = until EOS or context full)",
        "Sampling Defaults", &max_tokens);
    RegisterSamplingOptions(llm_parser, &sampling_config, "Sampling Defaults",
                            true, true);
    llm_parser.AddOption(
        "", "--think", "MODE",
        "Default reasoning mode: on, off, or auto (default: model)",
        "Reasoning Defaults", &reasoning_mode);
    llm_parser.AddOption(
        "", "--reasoning-effort", "LEVEL",
        "Default effort: auto, minimal, low, medium, high, xhigh, or max",
        "Reasoning Defaults", &reasoning_effort);
    llm_parser.AddOption("", "--preserve-thinking", "MODE",
                         "Replay prior reasoning: on, off, or auto",
                         "Reasoning Defaults", &preserve_thinking);
    llm_parser.AddOption(
        "", "--reasoning-budget", "N",
        "Reasoning tokens before </think> is forced: -1 unlimited, 0 none "
        "(default: -1)",
        "Reasoning Defaults", &reasoning_budget);
    llm_parser.AddOption("", "--speculative", "MODE",
                         "HTTP draft backend: dspark, dflash2, mtp, or off",
                         "Speculative", &speculative_backend);
    llm_parser.AddOption("", "--dflash-model", "PATH",
                         "Path to Qwen DFlash2 GGUF file", "Speculative",
                         &dflash_model_path);
    llm_parser.AddOption(
        "", "--draft-policy", "POLICY",
        "DFlash2 block length: fixed or adaptive (default: adaptive)",
        "Speculative", &draft_policy);
    llm_parser.AddOption("", "--dspark-model", "PATH",
                         "Path to DeepSeek V4 Flash DSpark support GGUF file",
                         "Speculative", &dspark_model_path);
    llm_parser.AddOption(
        "", "--mtp-model", "PATH",
        "Path to the MTP draft GGUF (Qwen3.8-Flash-Next: the "
        "mtp-...-shared-*.gguf sidecar; Gemma 4: the mtp-gemma-... sidecar)",
        "Speculative", &mtp_model_path);
    llm_parser.AddOption(
        "-d", "--draft-tokens", "N",
        "Maximum speculative draft tokens evaluated per step (default: 5)",
        "Speculative", &draft_tokens);

    llm_parser.AddOption("", "--min-draft-tokens", "N",
                         "Adaptive draft floor (default: 1)", "Speculative",
                         &min_draft_tokens);
    llm_parser.AddOption(
        "", "--kv-quant", "MODE",
        "KV cache precision: f16 | q8 | q4 (K4V4) | k8v4 | "
        "k4v8 (default: k8v4). q4/k8v4/k4v8 ride the blocked-Q8 "
        "codec with packed 4-bit key/value grids "
        "(process-global via MBUFO_KV_Q4/V4)",
        "Model", &kv_cache_quant);
    llm_parser.AddOption(
        "", "--prefill-chunk", "N",
        "Maximum prompt tokens between active decode rounds (default: 512)",
        "Scheduling", &prefill_chunk_tokens);
    llm_parser.AddOption("", "--max-pending", "N",
                         "Maximum queued generation requests (default: 16)",
                         "Scheduling", &max_pending_requests);
    llm_parser.AddOption(
        "", "--max-pending-per-client", "N",
        "Maximum queued requests per client IP (default: --max-pending)",
        "Scheduling", &max_pending_requests_per_client);
    llm_parser.AddOption(
        "", "--request-timeout-ms", "MS",
        "Queue plus generation timeout; 0 disables it (default: 0)",
        "Scheduling", &request_timeout_ms);
    llm_parser.AddOption(
        "", "--stall-timeout-ms", "MS",
        "Exit as device_lost when generation makes no progress for this "
        "long; at least 60000, 0 disables it (default: 0)",
        "Scheduling", &stall_timeout_ms);
    llm_parser.AddOption(
        "", "--max-output-bytes", "N",
        "Maximum generated bytes per request (default: 1048576)", "Scheduling",
        &max_output_bytes);
    llm_parser.AddOption(
        "", "--max-buffered-output-bytes", "N",
        "Maximum queued stream bytes per request (default: 65536)",
        "Scheduling", &max_buffered_output_bytes);
    llm_parser.AddOption(
        "", "--max-buffered-output-total", "N",
        "Maximum queued stream bytes across requests (default: 262144)",
        "Scheduling", &max_buffered_output_bytes_total);
    llm_parser.AddOption(
        "", "--cache-ram-bytes", "N",
        "Retained RAM-cache byte budget (default: 0 = auto: half of free "
        "RAM, at most 32 GiB; explicit values may use free RAM minus 4 GiB). "
        "Flash-Next pins it about 1 GiB at a time as captures need it",
        "Cache", &cache_ram_bytes);
    llm_parser.AddOption("", "--cache-ram-reserve-bytes", "N",
                         "RAM left to the OS and other processes (default: 0 "
                         "= 4 GiB). With a reserve set, the automatic "
                         "RAM-cache budget is free RAM minus the reserve, "
                         "without the 32 GiB cap",
                         "Cache", &cache_ram_reserve_bytes);
    llm_parser.AddOption("", "--cache-disk", "DIR",
                         "Opt-in restart-safe continuation cache directory "
                         "(Flash-Next: owned by one process)",
                         "Cache", &cache_disk_directory);
    llm_parser.AddOption("", "--cache-disk-bytes", "N",
                         "Retained disk-cache byte budget (default: " +
                             std::to_string(cache_disk_bytes) + ")",
                         "Cache", &cache_disk_bytes);
    llm_parser.AddOption(
        "", "--cache-disk-staging-bytes", "N",
        "Flash-Next: pinned disk transfer buffer allocated at startup within "
        "the RAM ceiling, not a checkpoint size limit (default: 0 = 1 MiB). "
        "Other models: RAM limit for queued snapshots and each disk read "
        "(default: 0 = auto, at most the disk budget and 1/8 available RAM)",
        "Cache", &cache_disk_staging_bytes);
    llm_parser.AddFlag("", "--log-progress",
                       "Log live prefill and decode progress (needs "
                       "--log-level=info or debug)",
                       "Logging", &log_progress);
    llm_parser.AddOption("", "--trace", "PATH", kTraceHelp, "Logging",
                         &trace_path);
    llm_parser.AddOption(
        "", "--config", "PATH",
        "Persistent server_config.json path (default: $MBUFO_CONFIG_FILE)",
        "Server", &config_file);

    add_server_options(llm_parser);
    if (!llm_parser.Parse(sub_args, &parse_err)) {
      std::cerr << "Error: " << parse_err << "\n";
      PrintServeHelp("mbufo", "llm");
      return 2;
    }
    if (llm_parser.IsHelpRequested()) {
      PrintServeHelp("mbufo", "llm");
      return 0;
    }
    if (!llm_parser.WasSupplied("--max-pending-per-client")) {
      max_pending_requests_per_client = max_pending_requests;
    }
    // LLM default sessions: 4. A single shared session starves short
    // requests behind resident long prefills (fairness-A degradation
    // measured 2950 at sessions 1-2); 4 sessions on a 124G unified host
    // measured ~15 with no decode/prefill regression. Other modalities
    // keep the shared default of 1.
    if (!llm_parser.WasSupplied("--sessions") &&
        !llm_parser.WasSupplied("-j")) {
      session_count = 4;
    }
    if (!prepare_server_options()) {
      return 2;
    }
    // Set before any runner reads the budget (LoadTextModel below).
    server::SetHostReserveBytes(cache_ram_reserve_bytes);

    if (config_file.empty()) {
      if (const char* env_cfg = std::getenv("MBUFO_CONFIG_FILE");
          env_cfg != nullptr && *env_cfg != '\0') {
        config_file = env_cfg;
      }
    }

    std::string startup_device = "gpu";
    std::string startup_npu_quant;
    bool startup_kv_overridden = false;
    std::string startup_kv_raw = kv_cache_quant;
    bool startup_enable_disk_cache = !cache_disk_directory.empty();
    std::vector<server::admin_ops::DefaultModelConfig> extra_startup_models;

    if (!config_file.empty()) {
      server::admin_ops::ServerConfig seed_cfg;
      seed_cfg.port = port;
      seed_cfg.default_model.configured = !model.empty();
      seed_cfg.default_model.primary = !model.empty();
      if (!served_model_names.empty()) {
        seed_cfg.default_model.id = served_model_names.front();
        seed_cfg.default_model.aliases.assign(served_model_names.begin() + 1,
                                              served_model_names.end());
      } else if (!model.empty()) {
        seed_cfg.default_model.id =
            std::filesystem::path(model).stem().string();
      }
      seed_cfg.default_model.path = model;
      seed_cfg.default_model.max_context = max_context;
      seed_cfg.default_model.session_count = session_count;
      seed_cfg.default_model.kv_cache_quant = kv_cache_quant;
      seed_cfg.default_model.device = "gpu";
      seed_cfg.default_model.speculative = speculative_backend;
      seed_cfg.default_model.draft_model_path =
          seed_cfg.default_model.speculative == "dspark" ? dspark_model_path
          : seed_cfg.default_model.speculative == "mtp"  ? mtp_model_path
                                                         : dflash_model_path;
      seed_cfg.default_model.vision_model_path = vision_model_path;
      seed_cfg.default_model.enable_yarn = enable_yarn;
      seed_cfg.default_model.enable_disk_cache = !cache_disk_directory.empty();
      if (seed_cfg.default_model.configured) {
        seed_cfg.startup_models.push_back(seed_cfg.default_model);
      }
      (void)server::admin_ops::SeedServerConfigIfMissing(config_file, seed_cfg);

      server::admin_ops::ServerConfig loaded_cfg;
      if (server::admin_ops::LoadServerConfigFile(config_file, &loaded_cfg)) {
        if (loaded_cfg.port >= 1 && loaded_cfg.port <= 65535) {
          port = loaded_cfg.port;
        }
        std::size_t primary_idx = loaded_cfg.startup_models.size();
        for (std::size_t i = 0; i < loaded_cfg.startup_models.size(); ++i) {
          const auto& sm = loaded_cfg.startup_models[i];
          std::error_code m_ec;
          if (sm.configured && !sm.sidecar && !sm.path.empty() && sm.primary &&
              std::filesystem::exists(sm.path, m_ec)) {
            primary_idx = i;
            break;
          }
        }
        if (primary_idx == loaded_cfg.startup_models.size()) {
          for (std::size_t i = 0; i < loaded_cfg.startup_models.size(); ++i) {
            const auto& sm = loaded_cfg.startup_models[i];
            std::error_code m_ec;
            if (sm.configured && !sm.sidecar && !sm.path.empty() &&
                std::filesystem::exists(sm.path, m_ec)) {
              primary_idx = i;
              break;
            }
          }
        }
        if (primary_idx < loaded_cfg.startup_models.size()) {
          const auto& dm = loaded_cfg.startup_models[primary_idx];
          model = dm.path;
          served_model_names.clear();
          if (!dm.id.empty())
            served_model_names.push_back(dm.id);
          for (const auto& a : dm.aliases) {
            if (!a.empty() && a != dm.id)
              served_model_names.push_back(a);
          }
          max_context = dm.max_context;
          session_count = std::max<std::size_t>(1, dm.session_count);
          if (!dm.kv_cache_quant.empty()) {
            startup_kv_raw = dm.kv_cache_quant;
            kv_cache_quant =
                (dm.kv_cache_quant == "fp16" || dm.kv_cache_quant == "FP16")
                    ? "f16"
                    : dm.kv_cache_quant;
            startup_kv_overridden = true;
          }
          startup_device = server::NormalizeComputeDevice(dm.device);
          startup_npu_quant = (startup_device == "npu") ? dm.npu_quant : "";
          speculative_backend = dm.speculative;
          if (speculative_backend == "mtp") {
            mtp_model_path = dm.draft_model_path;
          } else if (speculative_backend == "dflash2") {
            dflash_model_path = dm.draft_model_path;
          } else if (speculative_backend == "dspark") {
            dspark_model_path = dm.draft_model_path;
          }
          vision_model_path = dm.vision_model_path;
          enable_yarn = dm.enable_yarn;
          startup_enable_disk_cache = dm.enable_disk_cache;
          server::Logger::Info(
              "config",
              "event=startup_override config=" + config_file.string() +
                  " port=" + std::to_string(port) + " model=" + model +
                  " device=" + startup_device);
        } else if (loaded_cfg.default_model.configured &&
                   !loaded_cfg.default_model.path.empty()) {
          server::Logger::Warn("config", "event=default_model_missing path=" +
                                             loaded_cfg.default_model.path +
                                             " fallback=" + model);
        }

        for (std::size_t i = 0; i < loaded_cfg.startup_models.size(); ++i) {
          if (i == primary_idx)
            continue;
          if (loaded_cfg.startup_models[i].configured) {
            extra_startup_models.push_back(loaded_cfg.startup_models[i]);
          }
        }
      }
    }
    // Progress lines are INFO-tier. Under a quieter threshold `--log-progress`
    // would be accepted and then silently discarded, so reject the combination
    // instead of ignoring an option the caller asked for.
    if (log_progress && !server::Logger::Enabled(server::LogLevel::kInfo)) {
      std::cerr << "Error: --log-progress needs --log-level=info or "
                   "--log-level=debug\n";
      return 2;
    }
    // Opened before the model loads, so an unwritable path fails at once
    // instead of after the weights are resident.
    if (!trace_path.empty()) {
      if (const auto error = server::Trace::Open(trace_path)) {
        std::cerr << "Error: cannot open --trace file '" << trace_path
                  << "': " << *error << "\n";
        return 2;
      }
      server::Logger::Warn("trace",
                           "event=trace_enabled path=" + trace_path +
                               " content=prompts,generated_text,replies");
    }
    sampling::SamplingConfig validated_sampling;
    const bool sampling_valid = !server::ParseSamplingConfig(
        json::Value::object(), sampling_config, &validated_sampling);
    if (max_tokens < -1 || max_tokens == 0 ||
        max_tokens > std::numeric_limits<std::uint32_t>::max() ||
        prefill_chunk_tokens == 0 || max_pending_requests == 0 ||
        max_pending_requests_per_client == 0 ||
        max_pending_requests_per_client > max_pending_requests ||
        max_output_bytes == 0 || max_buffered_output_bytes == 0 ||
        max_buffered_output_bytes_total == 0 ||
        (!cache_disk_directory.empty() && cache_disk_bytes == 0) ||
        request_timeout_ms > static_cast<std::uint64_t>(
                                 std::chrono::milliseconds::max().count()) ||
        stall_timeout_ms > static_cast<std::uint64_t>(
                               std::chrono::milliseconds::max().count()) ||
        (stall_timeout_ms != 0 && stall_timeout_ms < kMinStallTimeoutMs) ||
        !sampling_valid) {
      std::cerr << "Error: sampling and scheduling limits are invalid\n";
      return 2;
    }
    if (draft_tokens == 0 || min_draft_tokens == 0 ||
        min_draft_tokens > draft_tokens ||
        draft_tokens > std::numeric_limits<std::uint32_t>::max()) {
      std::cerr << "Error: speculative draft limits are invalid\n";
      return 2;
    }
    auto reasoning_defaults = ResolveReasoningDefaults(
        reasoning_mode, reasoning_effort, preserve_thinking, &parse_err);
    if (!reasoning_defaults.has_value()) {
      std::cerr << "Error: " << parse_err << "\n";
      return 2;
    }
    if (reasoning_budget < -1) {
      std::cerr << "Error: --reasoning-budget must be -1 or nonnegative\n";
      return 2;
    }
    if (reasoning_budget >= 0)
      reasoning_defaults->budget_tokens =
          static_cast<std::size_t>(reasoning_budget);

    server::TextSpeculativeConfig speculative_config;
    if (speculative_backend.empty() && !dspark_model_path.empty()) {
      speculative_backend = "dspark";
    }
    // No --mmproj: use the vision projector beside the model.
    if (vision_model_path.empty() && !model.empty()) {
      std::string arch_error;
      if (const auto reader = core::GgufReader::OpenFile(model, &arch_error)) {
        const auto arch = reader->GetMetadataString("general.architecture");
        vision_model_path =
            server::CompanionDefaultsFor(
                arch.has_value() ? std::string_view(*arch) : std::string_view{},
                model)
                .vision_model_path;
      }
    }
    // No speculative flag and no draft named: use the companion draft beside
    // the model (explicit --speculative off still wins).
    if (!llm_parser.WasSupplied("--speculative") && speculative_backend.empty() &&
        dflash_model_path.empty() && mtp_model_path.empty() &&
        dspark_model_path.empty() && !model.empty()) {
      std::string arch_error;
      if (const auto reader = core::GgufReader::OpenFile(model, &arch_error)) {
        const auto arch = reader->GetMetadataString("general.architecture");
        const auto companions = server::CompanionDefaultsFor(
            arch.has_value() ? std::string_view(*arch) : std::string_view{}, model);
        if (companions.speculative == "dflash2") {
          speculative_backend = "dflash2";
          dflash_model_path = companions.draft_model_path;
        } else if (companions.speculative == "mtp") {
          speculative_backend = "mtp";
          mtp_model_path = companions.draft_model_path;
        } else if (companions.speculative == "dspark") {
          speculative_backend = "dspark";
          dspark_model_path = companions.draft_model_path;
        }
      }
    }
    if (speculative_backend.empty() || speculative_backend == "off") {
      speculative_config.backend = server::TextSpeculativeBackend::kDisabled;
    } else if (speculative_backend == "dflash2") {
      speculative_config.backend = server::TextSpeculativeBackend::kDFlash;
    } else if (speculative_backend == "dspark") {
      speculative_config.backend = server::TextSpeculativeBackend::kDSpark;
    } else if (speculative_backend == "mtp") {
      speculative_config.backend = server::TextSpeculativeBackend::kMtp;
    } else {
      std::cerr << "Error: speculative backend '" << speculative_backend
                << "' is not supported by the HTTP server\n";
      return 2;
    }
    try {
      if (!draft_policy.empty() &&
          speculative_config.backend != server::TextSpeculativeBackend::kDFlash)
        throw std::invalid_argument("--draft-policy requires DFlash2");
      speculative_config.dflash_policy =
          speculative::ParseDFlashDraftPolicy(draft_policy);
    } catch (const std::invalid_argument& exception) {
      std::cerr << "Error: " << exception.what() << '\n';
      return 2;
    }
    if (kv_cache_quant != "f16" && kv_cache_quant != "q8" &&
        kv_cache_quant != "q4" && kv_cache_quant != "k8v4" &&
        kv_cache_quant != "k4v8") {
      std::cerr << "Error: --kv-quant must be f16, q8, q4, k8v4 or k4v8\n";
      return 2;
    }
    if (speculative_config.backend == server::TextSpeculativeBackend::kDFlash &&
        (dflash_model_path.empty() || min_draft_tokens != 1)) {
      std::cerr << "Error: DFlash2 requires --dflash-model and "
                   "--min-draft-tokens 1; bound blocks with --draft-tokens\n";
      return 2;
    }
    speculative_config.draft_model_path =
        speculative_config.backend == server::TextSpeculativeBackend::kDSpark
            ? dspark_model_path
        : speculative_config.backend == server::TextSpeculativeBackend::kMtp
            ? mtp_model_path
            : dflash_model_path;
    speculative_config.max_draft_tokens =
        static_cast<std::uint32_t>(draft_tokens);
    speculative_config.min_draft_tokens =
        static_cast<std::uint32_t>(min_draft_tokens);
    // No --model: start with an empty registry; models are loaded via
    // /admin/load (the Admin UI catalog) at runtime.
    if (!model.empty()) {
      std::string err;
      ModelLoadLog load_log("text", model);
      backend = std::make_shared<server::InferenceBackend>();
      // The disk snapshot tier is walked during load, which can take minutes.
      // Answer 503 `Loading model` on the port meanwhile, as llama-server does,
      // so supervisors see a loading server rather than a refused connection.
      server::LoadingResponder loading(host, port);
      const bool load_ok = backend->load(
          model, &err, max_context, session_count,
          server::TextPrefillPolicy{
              .decode_active_tokens = prefill_chunk_tokens,
          },
          server::TextSchedulerPolicy{
              .max_pending_requests = max_pending_requests,
              .max_pending_requests_per_client =
                  max_pending_requests_per_client,
              .max_output_bytes_per_request = max_output_bytes,
              .max_buffered_output_bytes_per_request =
                  max_buffered_output_bytes,
              .max_buffered_output_bytes_total =
                  max_buffered_output_bytes_total,
              .request_timeout =
                  std::chrono::milliseconds{
                      static_cast<std::chrono::milliseconds::rep>(
                          request_timeout_ms)},
              .stall_timeout =
                  std::chrono::milliseconds{
                      static_cast<std::chrono::milliseconds::rep>(
                          stall_timeout_ms)},
              .log_progress = log_progress,
          },
          speculative_config,
          server::TextDiskCacheConfig{
              .directory = cache_disk_directory,
              .capacity_bytes = cache_disk_bytes,
              .staging_capacity_bytes = cache_disk_staging_bytes,
              .model_artifact_fingerprint = {},
          },
          vision_model_path,
          server::TextRunnerRamCacheOptions{.capacity_bytes = cache_ram_bytes, .reserve_bytes = cache_ram_reserve_bytes},
          kv_cache_quant, enable_yarn,
          llm_parser.WasSupplied("--kv-quant") || startup_kv_overridden,
          startup_device, startup_npu_quant);
      loading.stop();
      if (!load_ok) {
        std::cerr << "Error loading model '" << model << "': " << err << "\n";
        return 1;
      }
      backend->set_model_ids(std::move(served_model_names));
      // As `mbufo --version` prints it; CMake defines both for this target.
      backend->set_served_artifact(
          model, MBUFO_RELEASE_VERSION " (" MBUFO_REVISION ")");
      backend->set_sampling_defaults(
          max_tokens < 0 ? 0 : static_cast<std::size_t>(max_tokens),
          sampling_config, SamplingOptionsSupplied(llm_parser));
      backend->set_reasoning_defaults(*reasoning_defaults);
      const auto effective_sampling =
          backend->sampling_defaults().Resolve(reasoning_defaults->enabled);
      server::ChatRequest default_request;
      default_request.reasoning = *reasoning_defaults;
      const auto initial_output =
          backend->initial_output_state(default_request);
      std::ostringstream sampling_log;
      sampling_log << "event=defaults thinking="
                   << (initial_output == server::TextGenerationBackend::
                                             InitialOutputState::kReasoning
                           ? "on"
                       : initial_output == server::TextGenerationBackend::
                                               InitialOutputState::kContent
                           ? "off"
                           : "auto")
                   << " temperature=" << effective_sampling.temperature
                   << " top_k=" << effective_sampling.top_k
                   << " top_p=" << effective_sampling.top_p
                   << " min_p=" << effective_sampling.min_p
                   << " min_keep=" << effective_sampling.min_keep
                   << " seed=" << effective_sampling.seed
                   << " repeat_penalty=" << effective_sampling.repeat_penalty
                   << " repeat_last_n=" << effective_sampling.repeat_last_n
                   << " frequency_penalty="
                   << effective_sampling.frequency_penalty
                   << " presence_penalty="
                   << effective_sampling.presence_penalty;
      server::Logger::Info("sampling", sampling_log.str());
      const char* speculation =
          speculative_config.backend == server::TextSpeculativeBackend::kDFlash
              ? "dflash2"
          : speculative_config.backend ==
                  server::TextSpeculativeBackend::kDSpark
              ? "dspark"
          : speculative_config.backend == server::TextSpeculativeBackend::kMtp
              ? "mtp"
              : "off";
      std::string served_names;
      if (const auto ids = backend->model_ids(); ids.size() > 1) {
        served_names = " served_names=" + ids.front();
        for (std::size_t i = 1; i < ids.size(); ++i)
          served_names += "," + ids[i];
      }
      load_log.Complete(
          "model=" + backend->model_id() +
          " sessions=" + std::to_string(session_count) +
          " context_tokens=" + std::to_string(backend->max_context()) +
          " speculative=" + speculation + " draft_limit=" +
          std::to_string(speculative_config.max_draft_tokens) + " disk_cache=" +
          (cache_disk_directory.empty() ? "off" : "enabled") + served_names);

      if (backend->ready()) {
        const auto warm_start = std::chrono::steady_clock::now();
        try {
          sampling::SamplingConfig warm_sampling;
          warm_sampling.temperature = 0.0f;
          (void)backend->complete("Hi", 2, warm_sampling, {}, {}, "warmup", {},
                                  /*cache_prompt=*/false);
          const double warm_ms =
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - warm_start)
                  .count();
          std::ostringstream warm_log;
          warm_log << "event=gpu_warmup_completed model=" << backend->model_id()
                   << " elapsed_ms=" << std::fixed << std::setprecision(1)
                   << warm_ms;
          server::Logger::Info("loader", warm_log.str());
        } catch (const std::exception& e) {
          server::Logger::Warn(
              "loader",
              std::string("event=gpu_warmup_failed error=") + e.what());
        }
      }
    }

    // Wire optional --cache-disk into the NPU prefix snapshot cache as well.
    if (!cache_disk_directory.empty()) {
      server::GlobalNpuVisionService().SetPrefixCacheDiskDir(
          (cache_disk_directory / "npu-prefix").string(), cache_disk_bytes);
    }
    // Loader/probe for the admin service. The registry path below is
    // unconditional for serve llm (there is no single-model mode), so
    // this is built once here and shared by every llm server shape.
    admin_loader =
        [prefill_chunk_tokens, max_pending_requests,
         max_pending_requests_per_client, max_output_bytes,
         max_buffered_output_bytes, max_buffered_output_bytes_total,
         request_timeout_ms, stall_timeout_ms, log_progress,
         cache_disk_directory, cache_disk_bytes, cache_disk_staging_bytes,
         cache_ram_bytes, cache_ram_reserve_bytes, max_tokens,
         sampling_config, reasoning_defaults,
         draft_tokens,
         build_artifact =
             std::string(MBUFO_RELEASE_VERSION " (" MBUFO_REVISION ")"),
        sampling_overrides = SamplingOptionsSupplied(llm_parser)](
            const server::AdminLoadRequest& spec, std::string* error)
        -> std::shared_ptr<server::TextGenerationBackend> {
      server::TextSpeculativeConfig req_spec{};
      // An omitted/zero max_draft_tokens means "the serve default"
      // (--draft-tokens), not "propose nothing": a zero limit made a dflash2
      // /admin/load run every round with an empty draft and no speedup.
      const std::uint32_t draft_limit =
          spec.max_draft_tokens != 0
              ? static_cast<std::uint32_t>(spec.max_draft_tokens)
              : static_cast<std::uint32_t>(draft_tokens);
      if (spec.speculative == "mtp") {
        req_spec.backend = server::TextSpeculativeBackend::kMtp;
        req_spec.draft_model_path = spec.draft_model_path;
        req_spec.max_draft_tokens = draft_limit;
      } else if (spec.speculative == "dflash2") {
        req_spec.backend = server::TextSpeculativeBackend::kDFlash;
        req_spec.draft_model_path = spec.draft_model_path;
        req_spec.max_draft_tokens = draft_limit;
      } else if (spec.speculative == "dspark") {
        req_spec.backend = server::TextSpeculativeBackend::kDSpark;
        req_spec.draft_model_path = spec.draft_model_path;
        req_spec.max_draft_tokens = draft_limit;
      } else {
        req_spec.backend = server::TextSpeculativeBackend::kDisabled;
      }

      server::TextDiskCacheConfig req_disk{};
      if (spec.enable_disk_cache && !cache_disk_directory.empty()) {
        req_disk.directory = cache_disk_directory;
        req_disk.capacity_bytes = cache_disk_bytes;
        req_disk.staging_capacity_bytes = cache_disk_staging_bytes;
      }

      auto fresh = std::make_shared<server::InferenceBackend>();
      if (!fresh->load(
              spec.path, error, spec.max_context, spec.session_count,
              server::TextPrefillPolicy{.decode_active_tokens =
                                            prefill_chunk_tokens},
              server::TextSchedulerPolicy{
                  .max_pending_requests = max_pending_requests,
                  .max_pending_requests_per_client =
                      max_pending_requests_per_client,
                  .max_output_bytes_per_request = max_output_bytes,
                  .max_buffered_output_bytes_per_request =
                      max_buffered_output_bytes,
                  .max_buffered_output_bytes_total =
                      max_buffered_output_bytes_total,
                  .request_timeout =
                      std::chrono::milliseconds{
                          static_cast<std::chrono::milliseconds::rep>(
                              request_timeout_ms)},
                  .stall_timeout =
                      std::chrono::milliseconds{
                          static_cast<std::chrono::milliseconds::rep>(
                              stall_timeout_ms)},
                  .log_progress = log_progress},
              req_spec, req_disk, spec.vision_model_path,
              server::TextRunnerRamCacheOptions{.capacity_bytes = cache_ram_bytes, .reserve_bytes = cache_ram_reserve_bytes},
              spec.kv_cache_quant, spec.enable_yarn,
              spec.kv_cache_quant_supplied, spec.device,
              spec.npu_quant, spec.cancel)) {
        return nullptr;
      }
      // Advertise the registry id + aliases so serves_model() accepts them.
      std::vector<std::string> ids{spec.id};
      for (const auto& a : spec.aliases) {
        if (!a.empty() && a != spec.id)
          ids.push_back(a);
      }
      fresh->set_model_ids(std::move(ids));
      fresh->set_served_artifact(spec.path, build_artifact);
      fresh->set_sampling_defaults(
          max_tokens < 0 ? 0 : static_cast<std::size_t>(max_tokens),
          sampling_config, sampling_overrides);
      if (reasoning_defaults.has_value()) {
        fresh->set_reasoning_defaults(*reasoning_defaults);
      }
      return fresh;
    };
    // Free-memory probe for the load gate + LRU eviction. Combine
    // hipMemGetInfo with /proc/meminfo MemAvailable so unified-memory APUs
    // (Strix Halo) accurately reflect host+GTT memory pressure.
    // Windows: what the OS still lets this process commit.
    admin_probe = []() -> std::optional<std::size_t> {
      if (const auto device = platform::QueryDeviceMemory()) {
        return static_cast<std::size_t>(
            device->budget_bytes -
            std::min(device->usage_bytes, device->budget_bytes));
      }
      std::optional<std::size_t> best;
#if defined(ENGINE_ENABLE_HIP)
      std::size_t free_bytes = 0, total_bytes = 0;
      if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
        best = free_bytes;
#endif
      std::ifstream meminfo("/proc/meminfo");
      std::string line;
      while (std::getline(meminfo, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) {
          std::istringstream iss(line.substr(13));
          std::size_t kib = 0;
          if (iss >> kib) {
            const std::size_t host_avail = kib * 1024ULL;
            best =
                best.has_value() ? std::min(*best, host_avail) : host_avail;
          }
          break;
        }
      }
      return best;
    };
    server::admin_ops::InitServerRuntime(config_file, port,
                                         cache_disk_directory,
                                         cache_disk_bytes, !api_key.empty());

    {  // registry + admin loader: always on for serve llm
      registry = std::make_shared<server::ModelRegistry>();
      std::string primary = "none";
      if (backend != nullptr) {
        std::string reg_err;
        const auto ids = backend->model_ids();
        primary = ids.empty() ? backend->model_id() : ids.front();
        std::vector<std::string> aliases(ids.begin() + (ids.empty() ? 0 : 1),
                                         ids.end());
        server::LoadedModelConfig startup_loaded_cfg;
        startup_loaded_cfg.kv_cache_quant = startup_kv_raw;
        startup_loaded_cfg.speculative =
            speculative_backend.empty() ? "off" : speculative_backend;
        startup_loaded_cfg.draft_model_path =
            speculative_config.draft_model_path;
        startup_loaded_cfg.vision_model_path = vision_model_path;
        startup_loaded_cfg.enable_yarn = enable_yarn;
        startup_loaded_cfg.enable_disk_cache = startup_enable_disk_cache;
        startup_loaded_cfg.device = startup_device;
        startup_loaded_cfg.npu_quant = startup_npu_quant;
        // The process-start primary model is the explicit default.
        startup_loaded_cfg.is_default = true;
        if (!registry->Add(primary, std::move(aliases), std::move(backend),
                           &reg_err, std::move(startup_loaded_cfg))) {
          std::cerr << "Error: registry add failed: " << reg_err << "\n";
          return 1;
        }
        backend.reset();  // Registry is sole owner so /admin/eject frees all
                          // VRAM/RAM.
      }
      admin =
          std::make_shared<server::ModelAdminService>(
              registry, admin_loader, admin_probe, platform::QueryDeviceMemory,
              server::admin_ops::ActiveConfigPath().parent_path() /
                  "observed_memory.json");
      {
        // M6 status plane: NPU descriptors only, no weights loaded.
        auto npu_reg_llm =
            std::make_shared<mbufo::core::npu::NpuModelRegistry>();
        server::npu_wire::PopulateNpuRegistry(npu_reg_llm.get(), nullptr);
        server::npu_wire::RefreshNpuReady(npu_reg_llm.get());
        admin->SetNpuRegistry(std::move(npu_reg_llm));
      }
      std::vector<std::string> cold_sidecars;
      for (const auto& extra : extra_startup_models) {
        if (extra.sidecar || server::FindSidecarSpec(extra.id) != nullptr) {
          std::string sc_err;
          server::SidecarStartOptions sc_opts;
          sc_opts.dtype = extra.image_dtype;
          sc_opts.steps = extra.image_steps;
          sc_opts.default_size = extra.image_size;
          sc_opts.cpu_offload = extra.image_cpu_offload;
          if (server::GlobalSidecarManager().Start(extra.id, &sc_err, 120000,
                                                   sc_opts, false)) {
            cold_sidecars.push_back(extra.id);
            server::Logger::Info("config",
                                 "event=startup_sidecar_loaded id=" + extra.id);
          } else {
            server::Logger::Warn("config", "event=startup_sidecar_failed id=" +
                                               extra.id + " error=" + sc_err);
          }
          continue;
        }
        std::error_code ex_ec;
        if (!std::filesystem::exists(extra.path, ex_ec)) {
          server::Logger::Warn("config", "event=startup_extra_missing id=" +
                                             extra.id + " path=" + extra.path);
          continue;
        }
        if (registry->HasName(extra.id))
          continue;
        server::AdminLoadRequest req;
        req.id = extra.id;
        req.aliases = extra.aliases;
        req.path = extra.path;
        req.max_context = extra.max_context;
        req.session_count = std::max<std::size_t>(1, extra.session_count);
        req.kv_cache_quant = extra.kv_cache_quant.empty()
                                 ? std::string(server::kDefaultKvQuant)
                                 : extra.kv_cache_quant;
        req.kv_cache_quant_supplied = !extra.kv_cache_quant.empty();
        req.device = server::NormalizeComputeDevice(extra.device);
        req.npu_quant = (req.device == "npu") ? extra.npu_quant : "";
        req.speculative = extra.speculative;
        req.draft_model_path = extra.draft_model_path;
        req.vision_model_path = extra.vision_model_path;
        server::ApplyCompanionDraft(&req);
        req.enable_yarn = extra.enable_yarn;
        req.enable_disk_cache = extra.enable_disk_cache;
        std::string ex_err;
        auto extra_backend = admin_loader(req, &ex_err);
        if (extra_backend == nullptr) {
          server::Logger::Warn("config", "event=startup_extra_load_failed id=" +
                                             extra.id + " error=" + ex_err);
          continue;
        }
        server::LoadedModelConfig extra_cfg;
        extra_cfg.kv_cache_quant = req.kv_cache_quant;
        extra_cfg.speculative = req.speculative;
        extra_cfg.draft_model_path = req.draft_model_path;
        extra_cfg.vision_model_path = req.vision_model_path;
        extra_cfg.enable_yarn = req.enable_yarn;
        extra_cfg.enable_disk_cache = req.enable_disk_cache;
        extra_cfg.device = req.device;
        extra_cfg.npu_quant = req.npu_quant;
        if (registry->Add(extra.id, extra.aliases, std::move(extra_backend),
                          &ex_err, std::move(extra_cfg))) {
          server::Logger::Info("config",
                               "event=startup_extra_loaded id=" + extra.id +
                                   " device=" + req.device);
        } else {
          server::Logger::Warn(
              "config", "event=startup_extra_register_failed id=" + extra.id +
                            " error=" + ex_err);
        }
      }
      // Packing weights takes minutes; do not hold back the port for it.
      if (!cold_sidecars.empty())
        std::thread([ids = std::move(cold_sidecars)] {
          for (const auto& id : ids) {
            std::string warm_err;
            if (!server::GlobalSidecarManager().Warmup(id, &warm_err))
              server::Logger::Warn(
                  "config", "event=startup_sidecar_warmup_failed id=" + id +
                                " error=" + warm_err);
          }
        }).detach();
      server::Logger::Info("server",
                           "event=multi_model primary=" + primary +
                               " admin=/admin/models,/admin/load,/admin/eject");
    }
  }


  // M6 status plane (all subcommands): NPU descriptors only, no weights.
  auto npu_reg = std::make_shared<mbufo::core::npu::NpuModelRegistry>();
  server::npu_wire::PopulateNpuRegistry(npu_reg.get(), nullptr);
  server::npu_wire::RefreshNpuReady(npu_reg.get());
  if (admin == nullptr) {
    // asr/tts/image/video: read-only admin (catalog + mapping +
    // NPU status + NPU load/eject). No GPU registry/loader here.
    admin =
        std::make_shared<server::ModelAdminService>(nullptr, nullptr, nullptr);
  }
  // NOTE: overwrites the llm-block registry with an identical fresh
  // copy; both are populated + probed, no loads yet at this point.
  admin->SetNpuRegistry(npu_reg);
  // run() joins every request thread, so no hook call outlives it.
  std::atomic<bool> device_lost{false};
  server::HttpServer server(
      host, port, backend, video_jobs, audio_jobs, tts, asr,
      server::HttpServerOptions{
          .max_request_body_bytes = max_request_body_bytes,
          .max_connections = max_connections,
          .api_key = std::move(api_key),
          .on_device_lost =
              [&device_lost] {
                device_lost.store(true);
                ShutdownAfterDeviceLoss();
              },
          .sidecar_proxy =
              server::SidecarProxyConfig::FromEnvironment(subcommand == "llm"),
      },
      images, registry, admin, npu_reg, image_jobs);
#ifdef MBUFO_HAVE_D3_NPU
  server.SetD3Service(d3);
#endif
  std::string err;
  if (!server.start(&err)) {
    std::cerr << "Error starting HTTP server: " << err << "\n";
    return 1;
  }
  // Releasing model state on a lost device crashes; the kernel reclaims it.
  // The backend is checked as well: an external SIGTERM can stop the server
  // after the scheduler records the loss but before a request fires the hook.
  const auto exit_if_device_lost = [&device_lost, &backend, &registry] {
    if (device_lost.load() || (backend != nullptr && backend->device_lost()) ||
        (registry != nullptr && registry->AnyDeviceLost())) {
      ::_exit(kDeviceLostExitStatus);
    }
  };
  try {
    server.run(/*handle_signals=*/true);
  } catch (...) {
    exit_if_device_lost();
    throw;
  }
  exit_if_device_lost();
  return 0;
}

}  // namespace mbufo::cli
