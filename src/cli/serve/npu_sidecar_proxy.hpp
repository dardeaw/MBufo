// HTTP reverse proxy forwarding to NPU/GPU sidecar processes
// (/v1/systemone -> D3, /v1/audio/transcriptions -> Whisper ASR,
//  /v1/audio/speech & /v1/audio/voices -> Qwen3-TTS).
#ifndef MBUFO_SERVER_NPU_SIDECAR_PROXY_HPP_
#define MBUFO_SERVER_NPU_SIDECAR_PROXY_HPP_

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include "src/cli/serve/npu_sidecar_routes.hpp"

namespace mbufo::server {

struct HttpRequest;
struct HttpResponse;

struct SidecarProxyConfig {
  bool enabled{false};
  std::string decide_base_url{std::string(npu::DecideSidecarDefault())};
  std::string asr_base_url{std::string(npu::AsrSidecarDefault())};
  std::string tts_base_url{std::string(npu::TtsSidecarDefault())};
  std::string flux2_image_base_url{std::string(npu::Flux2ImageSidecarDefault())};
  std::string zimage_base_url{std::string(npu::ZImageSidecarDefault())};
  long connect_timeout_ms{2000};
  long request_timeout_ms{120000};

  /// Reads `MBUFO_SIDECAR_PROXY`, `MBUFO_DECIDE_UPSTREAM`,
  /// `MBUFO_ASR_UPSTREAM`, and `MBUFO_TTS_UPSTREAM`.
  [[nodiscard]] static SidecarProxyConfig FromEnvironment(
      bool default_enabled = false);
};

/// Forwards `req` synchronously to `upstream_base_url` preserving method,
/// query string, safe headers, raw request bytes, response status, content-type,
/// and binary/JSON response payload. Returns 502 Bad Gateway on transport
/// failure or 400 on invalid upstream URL scheme.
[[nodiscard]] HttpResponse ForwardSidecarRequest(
    const HttpRequest& req, std::string_view upstream_base_url,
    long connect_timeout_ms = 2000, long request_timeout_ms = 120000);

// ---------------------------------------------------------------------------
// Sidecar lifecycle: spawn / probe / kill sidecar processes from /admin.
// A sidecar is NOT a GGUF in the registry — it is an independent OS process
// (flm, or gufo itself for TTS) managed here. The admin UI renders the same
// Load / Eject buttons as GPU models; Load spawns, Eject SIGTERMs.
// Never auto-started at boot; on-demand only, like everything else here.
// ---------------------------------------------------------------------------

/// Static launch descriptor. argv is executed directly (no shell).
struct SidecarStartOptions {
  std::string dtype{"bf16"};
  int steps{0};
  std::string default_size;  // empty = the model default
  std::string cpu_offload{"none"};
};

struct SidecarLaunchSpec {
  std::string id;                     // catalog id, e.g. "whisper-turbo-npu"
  std::string display_name;         // card title, e.g. "D3-Lite-NPU2 (flm sidecar)"
  std::string backend;              // "npu" or "gpu" (UI badge)
  std::string task;                 // "decide" | "asr" | "tts" | "image_generation"
  std::string capability;           // badge: "DECIDE" | "AUDIO" | "IMAGE"
  int port{0};                      // loopback port
  std::string base_url;             // e.g. http://127.0.0.1:8764
  std::string health_path;          // readiness probe path
  std::string endpoint;             // main API path (UI hint)
  std::size_t estimated_resident_mib{0};  // memory bar + UI size
  // argv builders need runtime env (flm path, TTS model dir), so the
  // table stores a kind tag and argv is materialized per Start() call.
  enum class Kind {
    kMbufoDecide,  // mbufo serve d3 (own NPU engine, replaces flm sidecar)
    kGufoTts,
    kGufoAsr,
    kPyImageSidecar,
    kNpuImage,    // mbufo serve image --backend npu (in-process XDNA2 pipeline)
    kNpuAsr,      // mbufo serve asr --backend npu
    kNpuTts,      // mbufo serve tts --backend npu
    kNpuWhisper,  // mbufo serve whisper (own NPU engine, replaces flm)
    kNpuCohereAsr  // mbufo serve cohere-asr (own NPU engine)
  } kind;
  std::string flm_model;  // e.g. "llama3.2:1b" or model subdir for image sidecars
  std::string flm_flag;   // e.g. "d3:lite" / "whisper-v3:turbo"
  int default_steps{0};
  std::string default_size{"1024x1024"};
  [[nodiscard]] bool is_image() const noexcept {
    return kind == Kind::kPyImageSidecar || kind == Kind::kNpuImage;
  }
};

/// The 7 known sidecars. Single source of truth for the admin catalog
/// entries, the loader, and the UI.
[[nodiscard]] const std::vector<SidecarLaunchSpec>& KnownSidecars() noexcept;
[[nodiscard]] const SidecarLaunchSpec* FindSidecarSpec(
    std::string_view id) noexcept;
/// True when the spec's model files are present on this host (flm home
/// models dir for flm sidecars, model dirs/files for the rest). The admin
/// catalog only lists available sidecars; a running sidecar is always
/// listed regardless.
[[nodiscard]] bool SidecarModelAvailable(const SidecarLaunchSpec& spec);

/// Base URL of the running sidecar that should serve a request of `task`
/// ("asr" | "tts" | "image_generation") for model name `requested` (may be
/// empty): exact id match, else same model family, else the first running
/// sidecar of that task. Empty string when none is running.
[[nodiscard]] std::string ResolveRunningSidecarBase(std::string_view task,
                                                    std::string_view requested);
/// `model` form field of a multipart body (empty when absent).
[[nodiscard]] std::string MultipartModelField(std::string_view body);

/// How a sidecar gets warm. Every SidecarLaunchSpec::Kind has one; there is no
/// "nothing to do" (WarmupRequestFor is an exhaustive switch).
struct SidecarWarmupRequest {
  /// The sidecar warms itself: poll GET `path` until it reports ready.
  /// Otherwise POST `body` to `path` once.
  bool wait_ready{false};
  std::string path;
  std::string content_type;
  std::string body;
};
[[nodiscard]] SidecarWarmupRequest WarmupRequestFor(
    const SidecarLaunchSpec& spec);

/// Human-readable launch command for display/copy (same argv Start uses).
[[nodiscard]] std::string SidecarLaunchDisplay(const SidecarLaunchSpec& spec);

class SidecarManager {
 public:
  struct Status {
    std::string id;
    bool running{false};
    bool external{false};  // alive but not our child (adopted or untracked)
    long pid{-1};          // -1 when unknown
    std::string base_url;
    SidecarStartOptions options;
    // Warmup (M1 servable contract): `warm` is true once one dummy request
    // completed. A sidecar is "ready" for dispatch when running && warm, or
    // running && warmup_skipped (adopted external).
    bool warm{false};
    bool warmup_skipped{false};
    double warmup_ms{0.0};
    std::string warmup_error;
  };

  SidecarManager() = default;
  SidecarManager(const SidecarManager&) = delete;
  SidecarManager& operator=(const SidecarManager&) = delete;

  // Spawn (or adopt, if already listening) the sidecar. Blocks until the
  // health endpoint answers or timeout_ms elapses. Idempotent.
  // Specs sharing one port (the five d3 tiers on 8766) are mutually
  // exclusive: starting one stops whichever sibling currently owns the
  // port, so the table never holds two live claimants for one listener.
  // Also blocks for Warmup() unless `warmup` is false (the caller then runs
  // it).
  [[nodiscard]] bool Start(const std::string& id, std::string* error,
                           long timeout_ms = 180000,
                           const SidecarStartOptions& options = {},
                           bool warmup = true);
  // SIGTERM, then SIGKILL after a grace period. Refuses untracked
  // externals (no pid) with an explanatory error.
  [[nodiscard]] bool Stop(const std::string& id, std::string* error);
  // Send one dummy inference to a running sidecar so its first real request
  // does not pay the cold-start cost. Safe to call repeatedly. Returns true
  // when the sidecar is warm.
  [[nodiscard]] bool Warmup(const std::string& id, std::string* error);
  // Runs the NPU sidecar whose model lives in `model_dir` once (start, warm-up,
  // stop), so its converted weights are on disk before the first real load.
  // Skipped while another sidecar runs or memory is short. A Start() of the
  // same id meanwhile keeps it running. Returns a line for the log, empty when
  // no NPU sidecar uses the directory.
  [[nodiscard]] std::string PrepareModel(const std::string& model_dir);
  [[nodiscard]] bool IsRunning(const std::string& id);
  [[nodiscard]] std::vector<Status> ListRunning();
  [[nodiscard]] Status GetStatus(const std::string& id);

 private:
  struct Entry {
    long pid{-1};
    bool external{false};
    std::string base_url;
    SidecarStartOptions options;
    bool warm{false};
    bool warmup_skipped{false};
    double warmup_ms{0.0};
    std::string warmup_error;
    bool preparing{false};  // PrepareModel() stops it unless someone wants it
  };
  std::mutex mu_;
  std::unordered_map<std::string, Entry> table_;
};

/// Process-wide manager used by the admin handlers.
SidecarManager& GlobalSidecarManager();

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_NPU_SIDECAR_PROXY_HPP_
