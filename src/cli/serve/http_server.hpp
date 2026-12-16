#ifndef MBUFO_SERVER_HTTP_SERVER_HPP_
#define MBUFO_SERVER_HTTP_SERVER_HPP_

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "src/cli/serve/generation_metrics.hpp"
#include "src/core/image.hpp"
#include "src/cli/serve/model_registry.hpp"
#include "src/cli/serve/npu_sidecar_proxy.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/core/platform/net.hpp"

namespace mbufo {
namespace core {
namespace npu {
class NpuModelRegistry;
}  // namespace npu
}  // namespace core
}  // namespace mbufo

namespace mbufo::server {

#if defined(_WIN32)
inline constexpr net::Socket kInvalidSocket = INVALID_SOCKET;
#else
inline constexpr net::Socket kInvalidSocket = -1;
#endif

class ModelAdminService;
class AudioJobService;
class VideoJobService;
class TtsService;
class AsrService;
class D3Service;
class ImageService;
class ImageJobService;
class WebSocket;

struct HttpRequest {
  std::string method;  // "GET" / "POST" / ...
  std::string path;    // "/v1/chat/completions" (no query)
  std::string query;   // raw query string (no leading '?')
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  TextGenerationBackend::CancellationCheck is_cancelled;
  std::string request_id{};
  /// Transport-derived peer address, never read from client headers.
  std::string client_id{"anonymous"};
  /// Encoded bytes all of this request's images may read; the server sets
  /// RequestImageBudgetBytes of its body limit before dispatch.
  std::size_t image_budget_bytes{core::kMaxEncodedImageBytes};

  /// URL-decoded value of a query param, or "" if absent.
  std::string query_param(const std::string& key) const;
  /// Case-insensitive request-header lookup, or "" if absent.
  std::string header(std::string_view name) const {
    const auto equal_case_insensitive = [](std::string_view lhs,
                                           std::string_view rhs) {
      if (lhs.size() != rhs.size()) {
        return false;
      }
      for (std::size_t index = 0; index < lhs.size(); ++index) {
        if (std::tolower(static_cast<unsigned char>(lhs[index])) !=
            std::tolower(static_cast<unsigned char>(rhs[index]))) {
          return false;
        }
      }
      return true;
    };
    for (const auto& [header_name, value] : headers) {
      if (equal_case_insensitive(header_name, name)) {
        return value;
      }
    }
    return "";
  }
};

struct HttpResponse {
  using BodyWriter = std::function<bool(std::string_view)>;
  using StreamingBody = std::function<void(const BodyWriter&)>;

  int status = 200;
  std::string reason = "OK";
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
  StreamingBody streaming_body;
  std::string log_details;
  struct StreamLog {
    std::string details;
    std::string error_code;
    /// A terminal error was successfully written in the stream's protocol.
    bool error_event_sent{false};
  };
  std::shared_ptr<StreamLog> stream_log{};
  std::function<void(WebSocket&)> websocket{};
  /// Text streams commit headers when generation starts or has queued for a
  /// bounded time, so failures before that return a real 5xx while
  /// keepalives still cover prefill and queue waits.
  bool defer_stream_headers{false};
};

using Handler =
    std::function<HttpResponse(const HttpRequest&, TextGenerationBackend&)>;

/// Encoded bytes all images of one request may read under a request-body
/// limit: 3/4 of it, at least core::kMaxEncodedImageBytes, which also bounds
/// each image.
[[nodiscard]] constexpr std::size_t RequestImageBudgetBytes(
    std::size_t max_body_bytes) {
  return std::max(core::kMaxEncodedImageBytes, max_body_bytes / 4 * 3);
}

struct HttpServerOptions {
  std::size_t max_request_body_bytes{static_cast<std::size_t>(128) * 1024 *
                                     1024};
  std::size_t max_connections{16};
  std::string api_key;
  std::chrono::milliseconds sse_heartbeat_interval{std::chrono::seconds(15)};
  /// Called once, on the listener or a request thread, when the backend reports
  /// a lost device. Health, readiness and generation answer 503 `device_lost`
  /// from then on; the hook decides how the process exits.
  std::function<void()> on_device_lost{};
  SidecarProxyConfig sidecar_proxy{};
};

/// True for a numeric IPv4 or IPv6 literal `HttpServer` can bind. Host names
/// are not resolved; IPv6 link-local literals may carry a `%<interface>` scope.
bool IsListenAddress(const std::string& host);

/// Minimal bounded HTTP/1.1 server for trusted-LAN model serving.
class HttpServer {
public:
  /// `registry` (multi-model mode) routes each request to the model named by
  /// its `model` field; when null the single `backend` serves everything and
  /// behavior is unchanged. `admin` (with a registry) serves the /admin/* load
  /// and eject API. backend_ is seeded from the registry default in that mode.
  HttpServer(std::string host, int port,
             std::shared_ptr<TextGenerationBackend> backend,
             std::shared_ptr<VideoJobService> video_jobs = nullptr,
             std::shared_ptr<AudioJobService> audio_jobs = nullptr,
             std::shared_ptr<TtsService> tts = nullptr,
             std::shared_ptr<AsrService> asr = nullptr,
             HttpServerOptions options = {},
             std::shared_ptr<ImageService> images = nullptr,
             std::shared_ptr<ModelRegistry> registry = nullptr,
             std::shared_ptr<ModelAdminService> admin = nullptr,
             std::shared_ptr<mbufo::core::npu::NpuModelRegistry>
                 npu_registry = nullptr,
             std::shared_ptr<ImageJobService> image_jobs = nullptr);
  ~HttpServer();
  /// In-process NPU D3 (served at /v1/systemone instead of the flm sidecar).
  void SetD3Service(std::shared_ptr<D3Service> d3) { d3_ = std::move(d3); }

  HttpServer(const HttpServer&) = delete;
  HttpServer& operator=(const HttpServer&) = delete;
  HttpServer(HttpServer&&) = delete;
  HttpServer& operator=(HttpServer&&) = delete;

  void add(const std::string& method, const std::string& path, Handler handler);

  /// Bind + listen. Returns false and sets *error on failure.
  bool start(std::string* error);

  /// Blocking accept loop. The CLI handles SIGINT/SIGTERM; embedded callers
  /// retain their own process signal handlers and call stop() explicitly.
  void run(bool handle_signals = false);

  void stop();

  [[nodiscard]] int port() const noexcept { return port_; }

private:
  struct ConnectionWorker;

  HttpResponse handle_request(const HttpRequest& req);
  bool device_lost();
  void handle_connection(int client_fd);
  void reap_workers();
  void register_routes();

  std::string host_;
  int port_;
  std::shared_ptr<TextGenerationBackend> backend_;
  std::shared_ptr<ModelRegistry> registry_;
  std::shared_ptr<ModelAdminService> admin_;
  std::shared_ptr<mbufo::core::npu::NpuModelRegistry> npu_registry_;
  std::shared_ptr<VideoJobService> video_jobs_;
  std::shared_ptr<AudioJobService> audio_jobs_;
  std::shared_ptr<TtsService> tts_;
  std::shared_ptr<AsrService> asr_;
  std::shared_ptr<D3Service> d3_;
  std::shared_ptr<ImageService> images_;
  std::shared_ptr<ImageJobService> image_jobs_;
  HttpServerOptions options_;
  std::string api_key_hash_;
  net::Socket listen_fd_ = kInvalidSocket;
  std::atomic<bool> stopped_{false};
  std::atomic<bool> device_lost_reported_{false};
  std::mutex workers_mutex_;
  std::vector<std::unique_ptr<ConnectionWorker>> workers_;
  std::vector<std::pair<std::pair<std::string, std::string>, Handler>> routes_;
};

/// Holds the listen port while a model loads and answers every request with
/// llama-server's loading reply: 503 `Loading model`, `/health` included. A
/// poller can tell a loading server from a dead one, and a client that treats
/// a 200 health check as readiness (llama-swap, the functional runner) keeps
/// waiting instead of sending work to a server that cannot serve it.
///
/// Best effort: when the address cannot be bound, or for port 0, nothing
/// listens and the caller proceeds exactly as without it. stop() closes the
/// socket so `HttpServer::start` can bind the same address.
class LoadingResponder {
public:
  LoadingResponder(const std::string& host, int port);
  ~LoadingResponder();

  LoadingResponder(const LoadingResponder&) = delete;
  LoadingResponder& operator=(const LoadingResponder&) = delete;
  LoadingResponder(LoadingResponder&&) = delete;
  LoadingResponder& operator=(LoadingResponder&&) = delete;

  /// True while the responder owns the listen socket.
  [[nodiscard]] bool listening() const noexcept {
    return listen_fd_ != kInvalidSocket;
  }

  /// Stops answering and releases the port. Returns within one poll interval
  /// plus the bounded wait for a request that is still arriving.
  void stop();

private:
  void serve();

  net::Socket listen_fd_ = kInvalidSocket;
  std::atomic<bool> stopped_{false};
  std::thread thread_;
};

/// Scheduled requests are recorded by the scheduler when they finish. Other
/// backends contribute here, at completion.
inline void RecordServerMetrics(const TextGenerationBackend::Result& result) {
  if (result.token_metrics_recorded)
    return;
  // Older backends may only report prompt/cache totals. Infer their completed
  // uncached prompt, but never infer work for a partially cancelled request.
  const auto prompt_tokens =
      result.prefill_tokens > 0 || result.cancelled
          ? result.prefill_tokens
          : result.prompt_tokens -
                std::min(result.prompt_tokens, result.cached_prompt_tokens);
  detail::TotalPromptTokens().fetch_add(prompt_tokens,
                                        std::memory_order_relaxed);
  detail::TotalGenTokens().fetch_add(result.completion_tokens,
                                     std::memory_order_relaxed);
  RecordRequestMetrics(result);
}

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_HTTP_SERVER_HPP_
