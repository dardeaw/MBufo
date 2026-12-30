#include "src/cli/serve/http_server.hpp"
#include "src/cli/serve/npu_vision_service.hpp"
#include "src/cli/serve/model_admin_ui.hpp"

#include "src/core/platform/net.hpp"  // sockets/poll/inet per platform

#if defined(_WIN32)
using pollfd = WSAPOLLFD;
using ssize_t = SSIZE_T;  // MSVC headers provide no POSIX ssize_t
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <limits>
#include <optional>
#include <random>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>

#include "src/cli/serve/asr_service.hpp"
#include "src/cli/serve/audio_asr_api.hpp"
#include "src/cli/serve/audio_tts_api.hpp"
#include "src/cli/serve/audio_websocket.hpp"
#include "src/cli/serve/admin_ops.hpp"
#include "src/cli/serve/image_api.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/model_admin_api.hpp"
#include "src/cli/serve/npu_serve_wire.hpp"
#include "src/cli/serve/npu_sidecar_proxy.hpp"
#include "src/cli/serve/npu_sidecar_routes.hpp"
#include "src/cli/serve/openai_chat.hpp"
#include "src/cli/serve/chat_dialect.hpp"
#include "src/cli/serve/chat_internal.hpp"
#include "src/cli/serve/chat_streaming.hpp"
#include "src/cli/serve/sampling_request.hpp"
#include "src/cli/serve/stop_sequences.hpp"
#include "src/cli/serve/trace.hpp"
#include "src/cli/serve/tts_service.hpp"
#ifdef MBUFO_HAVE_D3_NPU
#include "src/cli/serve/d3_service.hpp"
#endif
#include "src/cli/serve/audio_api.hpp"
#include "src/cli/serve/image_jobs_api.hpp"
#include "src/cli/serve/video_api.hpp"
#include "src/cli/serve/video_jobs.hpp"
#include "src/cli/serve/websocket.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/json.hpp"
#include "src/core/platform/net.hpp"
#include "src/core/platform/shutdown_signal.hpp"
#include "src/core/utf8.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/core/rerank_score.hpp"

namespace mbufo::server {
namespace {

std::atomic<int> shutdown_signal{0};
static_assert(std::atomic<int>::is_always_lock_free);

void RequestShutdown(int signal) noexcept {
  // A signal may arrive on any model/HTTP worker. Only a lock-free atomic
  // operation belongs here; socket shutdown and joins run in the accept loop.
  shutdown_signal.store(signal, std::memory_order_relaxed);
}

class ShutdownSignals {
public:
  ShutdownSignals() {
    // Reset before installation: a signal landing between the previous
    // guard's uninstall and this store must not be erased afterwards.
    shutdown_signal.store(0, std::memory_order_relaxed);
    guard_ = platform::ShutdownSignalGuard(&RequestShutdown);
  }

private:
  platform::ShutdownSignalGuard guard_;
};

// ---------------------------------------------------------------------------
// Socket I/O helpers
// ---------------------------------------------------------------------------

bool ReadUntil(std::string& out, net::Socket fd, std::string_view delim) {
  char buf[4096];
  while (out.find(delim) == std::string::npos) {
    const ssize_t n = static_cast<ssize_t>(::recv(fd, buf, sizeof(buf), 0));
    if (n <= 0)
      return false;
    out.append(buf, static_cast<std::size_t>(n));
    if (out.size() > (static_cast<std::size_t>(16) * 1024 * 1024))
      return false;
  }
  return true;
}

bool ReadN(std::string& out, net::Socket fd, std::size_t n) {
  out.reserve(n);
  std::size_t got = 0;
  char buf[4096];
  while (got < n) {
    const std::size_t want = std::min(sizeof(buf), n - got);
    const ssize_t r = static_cast<ssize_t>(::recv(fd, buf, want, 0));
    if (r <= 0)
      return false;
    out.append(buf, static_cast<std::size_t>(r));
    got += static_cast<std::size_t>(r);
  }
  return true;
}

bool SendAll(net::Socket fd, std::string_view data) {
  std::size_t sent = 0;
  while (sent < data.size()) {
    const ssize_t n = static_cast<ssize_t>(
        net::SendNoSignal(fd, data.data() + sent, data.size() - sent));
    if (n <= 0)
      return false;
    sent += static_cast<std::size_t>(n);
  }
  return true;
}

bool SendChunk(net::Socket fd, std::string_view data,
               std::string_view prefix = {}) {
  if (data.empty())
    return prefix.empty() || SendAll(fd, prefix);
  char header[2 * sizeof(std::size_t) + 2];
  const auto length =
      std::to_chars(header, header + sizeof(header) - 2, data.size(), 16);
  *length.ptr = '\r';
  *(length.ptr + 1) = '\n';
  if (!prefix.empty()) {
    // Deferred headers and the first event travel in one send, avoiding a
    // separate small packet before the client can start parsing the stream.
    std::string first;
    first.reserve(prefix.size() + data.size() + sizeof(header) + 2);
    first.append(prefix);
    first.append(header, length.ptr + 2);
    first.append(data);
    first.append("\r\n");
    return SendAll(fd, first);
  }
  return SendAll(fd, std::string_view(header, length.ptr + 2 - header)) &&
         SendAll(fd, data) && SendAll(fd, "\r\n");
}

bool IsPeerDisconnected(net::Socket fd) noexcept {
  // Errors and hang-ups are always reported in revents. Asking for them in
  // events makes WSAPoll fail, so no disconnect was ever seen on Windows.
  pollfd descriptor{
      .fd = fd,
      .events = POLLIN,
      .revents = 0,
  };
#ifdef POLLRDHUP
  descriptor.events |= POLLRDHUP;
#endif
  const int ready = net::PollSocket(&descriptor, 1, 0);
  if (ready <= 0)
    return false;
  if ((descriptor.revents & (POLLERR | POLLHUP | POLLNVAL)) != 0)
    return true;
#ifdef POLLRDHUP
  if ((descriptor.revents & POLLRDHUP) != 0)
    return true;
#endif
  if ((descriptor.revents & POLLIN) == 0)
    return false;
  char byte;
#if defined(_WIN32)
  // Accepted sockets inherit the listener's non-blocking mode on Windows,
  // so a plain peek recv already fails fast instead of blocking.
  const auto count = ::recv(fd, &byte, 1, MSG_PEEK);
  const int code = net::LastSocketError();
  return count == 0 ||
         (count < 0 && code != WSAEWOULDBLOCK && code != WSAEINTR);
#else
  const auto count = ::recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
  return count == 0 || (count < 0 && errno != EAGAIN && errno != EWOULDBLOCK &&
                        errno != EINTR);
#endif
}

// ---------------------------------------------------------------------------
// Request / response helpers
// ---------------------------------------------------------------------------

std::string ToLower(std::string_view s) {
  std::string out(s);
  for (auto& c : out) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return out;
}

std::string UrlDecode(std::string_view s) {
  std::string out;
  out.reserve(s.size());
  for (std::size_t i = 0; i < s.size(); ++i) {
    const char c = s[i];
    if (c == '+') {
      out += ' ';
    } else if (c == '%' && i + 2 < s.size()) {
      auto hexval = [](char h) {
        if (h >= '0' && h <= '9')
          return h - '0';
        if (h >= 'a' && h <= 'f')
          return h - 'a' + 10;
        if (h >= 'A' && h <= 'F')
          return h - 'A' + 10;
        return -1;
      };
      const int high = hexval(s[i + 1]);
      const int low = hexval(s[i + 2]);
      if (high >= 0 && low >= 0) {
        out += static_cast<char>((high << 4) | low);
        i += 2;
      } else {
        out += c;
      }
    } else {
      out += c;
    }
  }
  return out;
}

std::optional<std::size_t> ParseContentLength(const HttpRequest& request) {
  std::optional<std::size_t> length;
  for (const auto& [name, value] : request.headers) {
    const auto lowered = ToLower(name);
    // Chunked transfer is not implemented. Never interpret its encoded bytes
    // as an empty or partial inference request.
    if (lowered == "transfer-encoding") {
      return std::nullopt;
    }
    if (lowered != "content-length") {
      continue;
    }
    std::size_t parsed = 0;
    const auto [end, error] =
        std::from_chars(value.data(), value.data() + value.size(), parsed);
    if (error != std::errc{} || end != value.data() + value.size() ||
        (length.has_value() && *length != parsed)) {
      return std::nullopt;
    }
    length = parsed;
  }
  return length.value_or(0);
}

/// RFC 9110 10.1.1: a client that sends "Expect: 100-continue" (curl does for
/// bodies over 1 MiB) waits for an interim 100 response before the body.
bool ExpectsContinue(const HttpRequest& request) {
  return std::ranges::any_of(request.headers, [](const auto& header) {
    return ToLower(header.first) == "expect" &&
           ToLower(header.second) == "100-continue";
  });
}

std::string CredentialHash(std::string_view value) {
  return crypto::Sha256Hex(std::span(
      reinterpret_cast<const std::uint8_t*>(value.data()), value.size()));
}

bool IsAuthorized(const HttpRequest& request, const std::string& key_hash) {
  if (key_hash.empty()) {
    return true;
  }
  std::string_view credential;
  bool found = false;
  for (const auto& [name, value] : request.headers) {
    if (ToLower(name) == "authorization") {
      if (found) {
        return false;
      }
      found = true;
      credential = value;
    }
  }
  const auto space = credential.find(' ');
  if (space == std::string_view::npos ||
      ToLower(credential.substr(0, space)) != "bearer") {
    return false;
  }
  credential.remove_prefix(space + 1);
  while (credential.starts_with(' ')) {
    credential.remove_prefix(1);
  }
  // Comparing digests does not disclose matching prefixes of the API key.
  return CredentialHash(credential) == key_hash;
}

bool HasHeader(const HttpResponse& response, std::string_view name) {
  const std::string lowered = ToLower(name);
  return std::ranges::any_of(response.headers, [&](const auto& header) {
    return ToLower(header.first) == lowered;
  });
}

// Text generation routes, whose bodies and replies `--trace` records. Media
// routes carry audio, image and video payloads the trace does not explain.
bool IsTracedRoute(const HttpRequest& req) {
  return req.method == "POST" &&
         (req.path == "/v1/completions" || req.path == "/v1/chat/completions" ||
          req.path == "/v1/responses" || req.path == "/v1/messages" ||
          req.path == "/completion");
}

void TraceRequest(const HttpRequest& req) {
  auto record = Trace::Record("request", req.request_id);
  record["method"] = req.method;
  record["path"] = req.path;
  record["body"] = Trace::Text(req.body);
  Trace::Write(record);
}

void TraceResponse(std::string_view request_id, int status,
                   std::string_view outcome, bool stream,
                   std::string_view body) {
  auto record = Trace::Record("response", request_id);
  record["status"] = status;
  record["outcome"] = std::string(outcome);
  record["stream"] = stream;
  record["body"] = Trace::Text(body);
  Trace::Write(record);
}

bool IsEventStream(const HttpResponse& response) {
  return std::ranges::any_of(response.headers, [](const auto& header) {
    return ToLower(header.first) == "content-type" &&
           ToLower(header.second).starts_with("text/event-stream");
  });
}

std::string BuildResponseHead(const HttpResponse& resp,
                              std::optional<std::size_t> content_length) {
  std::string out;
  out.reserve(256);
  out += "HTTP/1.1 ";
  out += std::to_string(resp.status);
  out += ' ';
  out += resp.reason;
  out += "\r\n";
  if (resp.status != 101 && !HasHeader(resp, "content-type")) {
    out += "Content-Type: application/json\r\n";
  }
  if (content_length.has_value()) {
    out += "Content-Length: " + std::to_string(*content_length) + "\r\n";
  }
  out += "Access-Control-Allow-Origin: *\r\n";
  out += "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n";
  out += "Access-Control-Allow-Headers: Content-Type, Authorization, Range\r\n";
  for (const auto& [name, value] : resp.headers) {
    out += name;
    out += ": ";
    out += value;
    out += "\r\n";
  }
  if (!HasHeader(resp, "connection"))
    out += "Connection: close\r\n";
  out += "\r\n";
  return out;
}

std::string BuildResponse(const HttpResponse& resp) {
  std::string out = BuildResponseHead(resp, resp.body.size());
  out += resp.body;
  return out;
}

// ---------------------------------------------------------------------------
// Response constructors
// ---------------------------------------------------------------------------

long long Now() {
  return static_cast<long long>(std::time(nullptr));
}

std::string RandomId() {
  static constexpr char kChars[] = "abcdefghijklmnopqrstuvwxyz0123456789";
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<std::size_t> dist(0, 35);
  std::string out;
  out.reserve(12);
  for (int i = 0; i < 12; ++i) {
    out += kChars[dist(gen)];
  }
  return out;
}

HttpResponse Ok(const json::Value& v) {
  return {.status = 200, .reason = "OK", .body = v.dump()};
}

json::Value UsageJson(const TextGenerationBackend::Result& result) {
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = result.prompt_tokens;
  usage["completion_tokens"] = result.completion_tokens;
  usage["total_tokens"] = result.prompt_tokens + result.completion_tokens;
  json::Value prompt_details = json::Value::object();
  prompt_details["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_details"] = std::move(prompt_details);
  json::Value completion_details = json::Value::object();
  completion_details["reasoning_tokens"] = result.reasoning_tokens;
  usage["completion_tokens_details"] = std::move(completion_details);

  const double prompt_per_second = PrefillTokensPerSecond(result);
  const double predicted_per_second =
      (result.decode_ms > 0.0 && result.completion_tokens > 0)
          ? (static_cast<double>(result.completion_tokens) /
             (result.decode_ms / 1000.0))
          : 0.0;

  usage["cached_tokens"] = result.cached_prompt_tokens;
  usage["prompt_tokens_per_second"] = prompt_per_second;
  usage["completion_tokens_per_second"] = predicted_per_second;
  usage["draft_tokens"] = result.draft_tokens;
  usage["draft_tokens_accepted"] = result.draft_accepted_tokens;
  return usage;
}

HttpResponse WithTiming(HttpResponse response,
                        const TextGenerationBackend::Result& result) {
  RecordServerMetrics(result);

  std::ostringstream value;
  value << std::fixed << std::setprecision(3) << "ttft;dur=" << result.ttft_ms
        << ", inter_token;dur=" << result.mean_inter_token_ms
        << ", max_inter_token;dur=" << result.max_inter_token_ms;
  response.headers.emplace_back("Server-Timing", value.str());

  response.log_details = GenerationLogDetails(result);
  return response;
}

HttpResponse Err(int status, const char* reason, const char* message,
                 const char* type, const char* code) {
  json::Value e = json::Value::object();
  json::Value obj = json::Value::object();
  obj["message"] = message;
  obj["type"] = type;
  obj["code"] = code;
  e["error"] = std::move(obj);
  return {.status = status, .reason = reason, .body = e.dump()};
}

// Health, readiness and generation share one body once the device is lost:
// `status` matches the health/readiness shape and `error` the API error shape.
HttpResponse DeviceLost() {
  json::Value error = json::Value::object();
  error["message"] = kDeviceLostMessage;
  error["type"] = "server_error";
  error["code"] = "device_lost";
  json::Value body = json::Value::object();
  body["status"] = "device_lost";
  body["error"] = std::move(error);
  return {.status = 503, .reason = "Service Unavailable", .body = body.dump()};
}

HttpResponse NotImplemented(const HttpRequest&, TextGenerationBackend&) {
  return Err(501, "Not Implemented",
             "endpoint not implemented on this text model", "server_error",
             "not_implemented");
}

// Parse a role string into a ChatRole.
tokenization::ChatRole RoleFrom(const std::string& r) {
  if (r == "system")
    return tokenization::ChatRole::kSystem;
  if (r == "developer")
    return tokenization::ChatRole::kDeveloper;
  if (r == "assistant")
    return tokenization::ChatRole::kAssistant;
  if (r == "tool")
    return tokenization::ChatRole::kTool;
  return tokenization::ChatRole::kUser;
}

// Messages replays assistant reasoning as thinking blocks. Restore it as the
// turn's thought so the prompt reproduces the generated tokens.
bool ReadTextContent(const json::Value* content, std::string* out,
                     std::string* thought = nullptr,
                     tokenization::ChatMessage* image_message = nullptr,
                     core::ImageReadBudget* image_budget = nullptr,
                     std::string* error = nullptr) {
  if (content == nullptr)
    return false;
  if (content->is_string()) {
    *out = content->get_str();
  } else if (content->is_array()) {
    for (const auto& part : content->items()) {
      if (thought != nullptr && part.is_object() &&
          part.member_str("type") == "thinking") {
        const auto* thinking = part.find("thinking");
        if (thinking == nullptr || !thinking->is_string())
          return false;
        *thought += thinking->str();
        continue;
      }
      // Messages images ride along with the text of a user turn; `out` is
      // that message's content, so the image lands at its current end.
      if (image_message != nullptr && part.is_object() &&
          part.member_str("type") == "image") {
        std::string ignored;
        if (!ParseAnthropicImage(part, image_message, *image_budget,
                                 error != nullptr ? error : &ignored))
          return false;
        continue;
      }
      const auto* text = part.find("text");
      const auto type = part.member_str("type");
      if (!part.is_object() || text == nullptr || !text->is_string() ||
          (type != "text" && type != "input_text" && type != "output_text")) {
        return false;
      }
      *out += text->str();
    }
  } else {
    return false;
  }
  return true;
}

bool ReadTextMessages(
    const json::Value* input, std::vector<tokenization::ChatMessage>* messages,
    bool images_supported, bool responses = false,
    std::string* parse_error = nullptr,
    std::size_t image_budget_bytes = core::kMaxEncodedImageBytes) {
  core::ImageReadBudget image_budget;
  image_budget.remaining_bytes = image_budget_bytes;
  image_budget.accepts_images = images_supported;
  if (input == nullptr || !input->is_array() || input->empty())
    return false;
  // Responses replays one assistant turn as several reasoning, message and
  // function_call items. A system/developer item between them would split
  // that turn, so it waits until the next item that starts a new message.
  std::vector<tokenization::ChatMessage> deferred;
  const auto push = [&](tokenization::ChatMessage message) {
    for (auto& system : deferred)
      messages->push_back(std::move(system));
    deferred.clear();
    messages->push_back(std::move(message));
  };
  for (const auto& item : input->items()) {
    if (!responses && item.is_object() && item.find("content") &&
        item.find("content")->is_array() &&
        std::ranges::any_of(item.find("content")->items(),
                            [](const auto& part) {
                              return part.is_object() &&
                                     (part.member_str("type") == "tool_use" ||
                                      part.member_str("type") == "tool_result");
                            })) {
      std::string error;
      if (!ParseAnthropicToolMessage(item, messages, image_budget, &error)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
      continue;
    }
    if (responses && (item.member_str("type") == "function_call" ||
                      item.member_str("type") == "function_call_output" ||
                      item.member_str("type") == "custom_tool_call" ||
                      item.member_str("type") == "custom_tool_call_output")) {
      tokenization::ChatMessage message;
      std::string error;
      if (!ParseOpenAiResponseMessage(item, &message, image_budget, &error)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
      if (message.role == tokenization::ChatRole::kAssistant &&
          !messages->empty() &&
          messages->back().role == tokenization::ChatRole::kAssistant) {
        auto& calls = messages->back().tool_calls;
        calls.insert(calls.end(), message.tool_calls.begin(),
                     message.tool_calls.end());
      } else {
        push(std::move(message));
      }
      continue;
    }
    if (responses && item.member_str("type") == "reasoning") {
      const auto* summary = item.find("summary");
      const auto* encrypted = item.find("encrypted_content");
      const auto* content = item.find("content");
      // Codex replays null-valued content and encrypted_content echoed by
      // OpenAI; only non-null payload carries reasoning we cannot restore.
      if (summary == nullptr || !summary->is_array() ||
          (encrypted != nullptr && !encrypted->is_null()) ||
          (content != nullptr && !content->is_null()))
        return false;
      tokenization::ChatMessage reasoning;
      reasoning.role = tokenization::ChatRole::kAssistant;
      for (const auto& part : summary->items()) {
        const auto* text = part.find("text");
        if (part.member_str("type") != "summary_text" || text == nullptr ||
            !text->is_string())
          return false;
        reasoning.thought += text->str();
      }
      push(std::move(reasoning));
      continue;
    }
    const auto role = item.member_str("role");
    if (!item.is_object() ||
        (role != "user" && role != "assistant" && role != "system" &&
         role != "developer") ||
        item.member_str("type", "message") != "message" ||
        item.contains("tool_calls")) {
      return false;
    }
    tokenization::ChatMessage message;
    message.role = RoleFrom(role);
    if (responses) {
      std::string error;
      if (!ParseOpenAiResponseMessage(item, &message, image_budget, &error)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
    } else {
      std::string error;
      if (!ReadTextContent(item.find("content"), &message.content,
                           message.role == tokenization::ChatRole::kAssistant
                               ? &message.thought
                               : nullptr,
                           message.role == tokenization::ChatRole::kUser
                               ? &message
                               : nullptr,
                           &image_budget, &error)) {
        if (parse_error && !error.empty())
          *parse_error = std::move(error);
        return false;
      }
    }
    if (responses &&
        (message.role == tokenization::ChatRole::kSystem ||
         message.role == tokenization::ChatRole::kDeveloper) &&
        !messages->empty() &&
        messages->back().role == tokenization::ChatRole::kAssistant) {
      deferred.push_back(std::move(message));
      continue;
    }
    if (responses && message.role == tokenization::ChatRole::kAssistant &&
        !messages->empty() &&
        messages->back().role == tokenization::ChatRole::kAssistant &&
        messages->back().content.empty() && !messages->back().thought.empty()) {
      messages->back().content = std::move(message.content);
    } else {
      push(std::move(message));
    }
  }
  for (auto& system : deferred)
    messages->push_back(std::move(system));
  return true;
}

HttpResponse InvalidCompatibilityRequest(std::string_view message) {
  return Err(400, "Bad Request", std::string(message).c_str(),
             "invalid_request_error", "invalid_request");
}

// Per-endpoint allowances for the shared compatibility validator. Every field
// left false rejects its request field on that endpoint.
struct CompatibilityAllowances {
  /// Request field carrying stop sequences, empty when the endpoint has none.
  std::string_view stop_field;
  bool stream{false};
  bool stream_options{false};
  bool ignore_eos{false};
  bool response_controls{false};
  bool thinking{false};
  bool output_config{false};
  /// Messages tools and tool_choice; Responses uses response_controls.
  bool tools{false};
  bool logprobs{false};
  bool int_logprobs{false};
};

// The served name a validated request selected; responses echo it. A request
// without one is answered under the primary name.
std::string RequestedModel(const json::Value& body,
                           const TextGenerationBackend& backend) {
  const auto* model = body.find("model");
  return model != nullptr && model->is_string() ? model->str()
                                                : backend.model_id();
}

// Validate the text subset before dispatch so a client never gets an answer
// to a different request. Responses also supports streamed output.
std::optional<HttpResponse> ReadCompatibilityOptions(
    const json::Value& body, TextGenerationBackend& backend,
    std::string_view token_field, std::size_t* max_tokens,
    sampling::SamplingConfig* sampling_config, std::optional<bool> thinking,
    const CompatibilityAllowances& allowances = {}) {
  if (!body.is_object())
    return InvalidCompatibilityRequest("request body must be an object");
  if (const auto* model = body.find("model"); model != nullptr) {
    if (!model->is_string())
      return InvalidCompatibilityRequest("'model' must be a string");
    if (!model->str().empty() && !backend.serves_model(model->str()))
      return Err(404, "Not Found", "requested model is not loaded",
                 "invalid_request_error", "model_not_found");
  }
  for (const std::string field : {"stream", "echo", "store", "background"}) {
    const auto* value = body.find(field);
    if (value == nullptr)
      continue;
    if (field == "stream" && allowances.stream) {
      // As on Chat Completions, null leaves streaming off.
      if (!value->is_null() && !value->is_bool())
        return InvalidCompatibilityRequest("'stream' must be a boolean");
      continue;
    }
    if (!value->is_bool() || value->as_bool())
      return InvalidCompatibilityRequest("'" + field + "' must be false");
  }
  for (const std::string field : {"n", "best_of"}) {
    if (const auto* value = body.find(field);
        value != nullptr &&
        (!value->is_number() || value->as_double() != 1.0)) {
      return InvalidCompatibilityRequest("only '" + field + "=1' is supported");
    }
  }
  for (const std::string field : {"stream_options",
                                  "ignore_eos",
                                  "stop",
                                  "stop_sequences",
                                  "logprobs",
                                  "top_logprobs",
                                  "suffix",
                                  "tools",
                                  "tool_choice",
                                  "parallel_tool_calls",
                                  "response_format",
                                  "output_config",
                                  "text",
                                  "reasoning",
                                  "reasoning_effort",
                                  "thinking",
                                  "chat_template_kwargs",
                                  "previous_response_id",
                                  "conversation",
                                  "include",
                                  "truncation",
                                  "modalities",
                                  "audio"}) {
    if (field != allowances.stop_field &&
        !(field == "stream_options" && allowances.stream_options) &&
        !(field == "ignore_eos" && allowances.ignore_eos) &&
        !(field == "thinking" && allowances.thinking) &&
        !(field == "output_config" && allowances.output_config) &&
        !((field == "tools" || field == "tool_choice") && allowances.tools) &&
        !((field == "logprobs" || field == "top_logprobs") &&
          allowances.logprobs) &&
        body.contains(field) &&
        !(allowances.response_controls &&
          (field == "text" || field == "reasoning" || field == "tools" ||
           field == "tool_choice" || field == "parallel_tool_calls" ||
           // include is a standard Responses field (for example encrypted
           // reasoning); mbufo keeps no server-side conversation, so its value
           // is accepted and ignored.
           field == "include"))) {
      return InvalidCompatibilityRequest("request field '" + field +
                                         "' is not supported on this endpoint");
    }
  }
  for (const std::string field : {"max_tokens", "max_completion_tokens",
                                  "max_output_tokens", "n_predict"}) {
    if (field != token_field && body.contains(field)) {
      return InvalidCompatibilityRequest("use '" + std::string(token_field) +
                                         "' on this endpoint");
    }
  }
  const auto defaults = backend.sampling_defaults();
  *max_tokens = defaults.max_tokens;
  if (const auto error = detail::ReadSamplingInteger(
          body, token_field, std::size_t{1},
          std::size_t{std::numeric_limits<std::uint32_t>::max()}, max_tokens)) {
    return InvalidCompatibilityRequest(error->message);
  }
  if (const auto error = ParseSamplingConfig(body, defaults.Resolve(thinking),
                                             sampling_config)) {
    return Err(400, "Bad Request", error->message.c_str(),
               "invalid_request_error", error->code.c_str());
  }
  if (allowances.int_logprobs) {
    if (auto error = ParseLogprobs(body, false, sampling_config))
      return Err(400, "Bad Request", error->message.c_str(),
                 "invalid_request_error", error->code.c_str());
  } else if (allowances.logprobs) {
    if (auto error = ParseLogprobs(body, true, sampling_config))
      return Err(400, "Bad Request", error->message.c_str(),
                 "invalid_request_error", error->code.c_str());
  }
  return std::nullopt;
}

// ---------------------------------------------------------------------------
// Endpoint handlers
// ---------------------------------------------------------------------------

HttpResponse ListModels(TextGenerationBackend* backend,
                        const VideoJobService* video_jobs,
                        const AudioJobService* audio_jobs,
                        const TtsService* tts, const AsrService* asr,
                        const ImageService* images) {
  json::Value resp = json::Value::object();
  resp["object"] = "list";
  json::Value data = json::Value::array();
  for (const auto& id :
       backend != nullptr ? backend->model_ids() : std::vector<std::string>{}) {
    json::Value model = json::Value::object();
    model["id"] = id;
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "mbufo";
    if (backend->max_context() > 0)
      model["context_length"] =
          static_cast<std::size_t>(backend->max_context());
    json::Value input_modalities = json::Value::array();
    input_modalities.push_back("text");
    if (backend->supports_images())
      input_modalities.push_back("image");
    auto reasoning_cap = backend->reasoning_capability();
    model["reasoning"] = ReasoningCapabilityJson(reasoning_cap);
    model["reasoning_options"] = ReasoningOptionsJson(reasoning_cap);
    json::Value architecture = json::Value::object();
    architecture["input_modalities"] = std::move(input_modalities);
    model["architecture"] = std::move(architecture);
    data.push_back(std::move(model));
  }
  if (video_jobs != nullptr && video_jobs->ready()) {
    json::Value root_model = json::Value::object();
    root_model["id"] = "minimax-h3";
    root_model["object"] = "model";
    root_model["created"] = Now();
    root_model["owned_by"] = "operator-supplied-minimax";
    root_model["capability"] = "video";
    data.push_back(std::move(root_model));
    for (const std::string_view preset :
         {"minimax-h3-exact", "minimax-h3-fast", "minimax-h3-aggressive",
          "minimax-h3-dev", "minimax-h3-fullres"}) {
      json::Value model = json::Value::object();
      model["id"] = std::string(preset);
      model["object"] = "model";
      model["created"] = Now();
      model["owned_by"] = "operator-supplied-minimax";
      model["root"] = "minimax-h3";
      model["capability"] = "video";
      data.push_back(std::move(model));
    }
  }
  if (audio_jobs != nullptr && audio_jobs->ready()) {
    json::Value model = json::Value::object();
    model["id"] = audio_jobs->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-yue2";
    model["capability"] = "audio_generation";
    data.push_back(std::move(model));
  }
  if (tts != nullptr && tts->ready()) {
    json::Value model = json::Value::object();
    model["id"] = tts->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-qwen";
    model["capability"] = "audio_tts";
    data.push_back(std::move(model));
  }
  if (asr != nullptr && asr->ready()) {
    json::Value model = json::Value::object();
    model["id"] = asr->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-qwen";
    model["capability"] = "audio_asr";
    data.push_back(std::move(model));
  }
  if (images != nullptr) {
    auto model = json::Value::object();
    model["id"] = images->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-qwen";
    model["capability"] = "image";
    data.push_back(std::move(model));
  }
  for (const auto& v : GlobalNpuVisionService().LoadedModels()) {
    json::Value m = json::Value::object();
    m["id"] = v.id;
    m["object"] = "model";
    m["created"] = Now();
    m["owned_by"] = "mbufo-npu-vision";
    m["capability"] = v.task;
    m["reasoning"] = ReasoningCapabilityJson(v.reasoning);
    m["reasoning_options"] = ReasoningOptionsJson(v.reasoning);
    data.push_back(std::move(m));
  }
  resp["data"] = std::move(data);
  return Ok(resp);
}

/// Sampling, response_format and thinking controls shared by the NPU vision
/// endpoints, resolved against the model's reasoning capability.
std::optional<HttpResponse> ParseNpuVisionControls(
    const json::Value& body, const std::string& model,
    const ReasoningOptions& defaults, NpuVisionRequestOptions* options,
    ReasoningApplied* applied) {
  if (const auto error = ParseSamplingConfig(body, sampling::SamplingConfig{},
                                             &options->sampling))
    return Err(400, "Bad Request", error->message.c_str(),
               "invalid_request_error", error->code.c_str());
  if (const auto* rf = body.find("response_format"); rf && rf->is_object())
    options->response_format = *rf;
  if (auto bad = chat_internal::ParseReasoningBudget(body, &options->reasoning))
    return bad;
  std::string error;
  if (!chat_internal::ParseReasoningOptions(body, &options->reasoning,
                                            &error) ||
      !ResolveEffectiveReasoning(
          GlobalNpuVisionService().reasoning_capability(model),
          &options->reasoning, defaults, applied, &error))
    return Err(400, "Bad Request", error.c_str(), "invalid_request_error",
               "invalid_reasoning");
  return std::nullopt;
}

/// Extracts the requested model name for routing: the JSON body `model` field
/// for POST inference routes, else the `model` query param, else "" (default).
/// Cheap best-effort parse; the handler parses the body again for real.
std::string RequestedModelName(const HttpRequest& req) {
  if (const auto q = req.query_param("model"); !q.empty()) return q;
  if (req.method != "POST" || req.body.empty()) return {};
  try {
    const auto parsed = json::parse(req.body);
    if (parsed.is_object()) return parsed.member_str("model");
  } catch (const std::exception&) {
    // Malformed bodies fall through to the default model; the handler reports
    // the parse error with the correct status.
  }
  return {};
}

/// /v1/models for a multi-model registry: one entry per loaded model id.
HttpResponse RegistryModels(const ModelRegistry& registry,
                            const VideoJobService* video_jobs,
                            const AudioJobService* audio_jobs,
                            const TtsService* tts, const AsrService* asr,
                            const ImageService* images) {
  json::Value resp = json::Value::object();
  resp["object"] = "list";
  json::Value data = json::Value::array();
  for (const auto& info : registry.List()) {
    json::Value model = json::Value::object();
    model["id"] = info.id;
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "mbufo";
    if (info.max_context > 0)
      model["context_length"] = static_cast<std::size_t>(info.max_context);
    json::Value input_modalities = json::Value::array();
    input_modalities.push_back("text");
    if (info.supports_images) input_modalities.push_back("image");
    model["reasoning"] = ReasoningCapabilityJson(info.reasoning);
    model["reasoning_options"] = ReasoningOptionsJson(info.reasoning);
    json::Value architecture = json::Value::object();
    architecture["input_modalities"] = std::move(input_modalities);
    model["architecture"] = std::move(architecture);
    data.push_back(std::move(model));
  }
  if (video_jobs != nullptr && video_jobs->ready()) {
    json::Value m = json::Value::object();
    m["id"] = "minimax-h3"; m["object"] = "model"; m["created"] = Now();
    m["owned_by"] = "operator-supplied-minimax"; m["capability"] = "video";
    data.push_back(std::move(m));
  }
  if (audio_jobs != nullptr && audio_jobs->ready()) {
    json::Value model = json::Value::object();
    model["id"] = audio_jobs->model_id();
    model["object"] = "model";
    model["created"] = Now();
    model["owned_by"] = "operator-supplied-yue2";
    model["capability"] = "audio_generation";
    data.push_back(std::move(model));
  }
  if (tts != nullptr && tts->ready()) {
    json::Value m = json::Value::object();
    m["id"] = tts->model_id(); m["object"] = "model"; m["created"] = Now();
    m["owned_by"] = "operator-supplied-qwen"; m["capability"] = "audio_tts";
    data.push_back(std::move(m));
  }
  if (asr != nullptr && asr->ready()) {
    json::Value m = json::Value::object();
    m["id"] = asr->model_id(); m["object"] = "model"; m["created"] = Now();
    m["owned_by"] = "operator-supplied-qwen"; m["capability"] = "audio_asr";
    data.push_back(std::move(m));
  }
  if (images != nullptr) {
    json::Value m = json::Value::object();
    m["id"] = images->model_id(); m["object"] = "model"; m["created"] = Now();
    m["owned_by"] = "operator-supplied-qwen"; m["capability"] = "image";
    data.push_back(std::move(m));
  }
  for (const auto& st : GlobalSidecarManager().ListRunning()) {
    const auto* spec = FindSidecarSpec(st.id);
    if (spec != nullptr &&
        spec->task == "image_generation") {
      json::Value m = json::Value::object();
      m["id"] = spec->id;
      m["object"] = "model";
      m["created"] = Now();
      m["owned_by"] = "mbufo-image-sidecar";
      m["capability"] = "image_generation";
      data.push_back(std::move(m));
    }
  }
  for (const auto& v : GlobalNpuVisionService().LoadedModels()) {
    json::Value m = json::Value::object();
    m["id"] = v.id;
    m["object"] = "model";
    m["created"] = Now();
    m["owned_by"] = "mbufo-npu-vision";
    m["capability"] = v.task;
    m["reasoning"] = ReasoningCapabilityJson(v.reasoning);
    m["reasoning_options"] = ReasoningOptionsJson(v.reasoning);
    data.push_back(std::move(m));
  }
  resp["data"] = std::move(data);
  return Ok(resp);
}

HttpResponse OpenAiCompletions(const HttpRequest& req,
                               TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadCompatibilityOptions(body, b, "max_tokens", &max_tokens,
                                            &sampling_config,
                                            b.reasoning_defaults().enabled,
                                            {
                                                .stop_field = "stop",
                                                .stream = true,
                                                .stream_options = true,
                                                .ignore_eos = true,
                                                .logprobs = true,
                                                .int_logprobs = true,
                                            })) {
    return std::move(*error);
  }
  const auto* stream_field = body.find("stream");
  const bool stream = stream_field != nullptr && stream_field->as_bool();
  bool include_usage = false;
  if (const auto* options = body.find("stream_options")) {
    if (!stream || !options->is_object())
      return InvalidCompatibilityRequest(
          "'stream_options' requires streaming and must be an object");
    for (const auto& [key, value] : options->members()) {
      if (key != "include_usage" || !value.is_bool())
        return InvalidCompatibilityRequest(
            "only boolean 'stream_options.include_usage' is supported");
      include_usage = value.as_bool();
    }
  }
  bool ignore_eos = false;
  if (const auto* value = body.find("ignore_eos")) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'ignore_eos' must be a boolean");
    ignore_eos = value->as_bool();
  }
  bool return_progress = false;
  if (const auto* value = body.find("return_progress");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'return_progress' must be a boolean");
    return_progress = value->as_bool();
  }
  bool cache_prompt = true;
  if (const auto* value = body.find("cache_prompt");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'cache_prompt' must be a boolean");
    cache_prompt = value->as_bool();
  }
  bool cache_capture = true;
  if (const auto* value = body.find("cache_capture");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'cache_capture' must be a boolean");
    cache_capture = value->as_bool();
  }
  std::vector<std::string> stop_sequences;
  if (const auto error = ParseStopSequences(
          body.find("stop"), StopSequenceFormat::kOpenAi, &stop_sequences))
    return InvalidCompatibilityRequest(*error);

  const auto* input = body.find("prompt");
  if (input == nullptr || !input->is_string()) {
    return InvalidCompatibilityRequest("'prompt' must be a single string");
  }
  const std::string prompt = input->str();
  if (prompt.empty()) {
    return Err(400, "Bad Request", "'prompt' is required",
               "invalid_request_error", "missing_prompt");
  }

  auto generation = b.start_complete(
      prompt, max_tokens, sampling_config, req.is_cancelled, stream, ignore_eos,
      req.client_id, stop_sequences, return_progress, cache_prompt,
      cache_capture);
  const std::string id = "cmpl-" + RandomId();
  const long long created = Now();
  const std::string model = RequestedModel(body, b);
  // Forced reasoning split for the legacy endpoint too: the dialect
  // envelope comes from the runner's tool format, and a prompt that ends
  // inside a reasoning block starts the filter in kReasoning. Reasoning
  // text is dropped (legacy completions has no reasoning field); markup
  // must never leak into `text`.
  const auto comp_format = generation->ToolFormat();
  const auto comp_markers = chat_internal::ToolMarkers(comp_format);
  const IChatDialect& comp_dialect = DialectForMarkers(comp_markers);
  const auto comp_env = comp_dialect.GetReasoningEnvelope();
  bool comp_prompt_inside = false;
  if (!comp_env.opener.empty()) {
    const auto last_open = prompt.rfind(std::string(comp_env.opener));
    const auto last_close = prompt.rfind(std::string(comp_env.closer));
    comp_prompt_inside =
        last_open != std::string::npos &&
        (last_close == std::string::npos || last_open > last_close);
  }
  const auto comp_initial =
      comp_prompt_inside
          ? TextGenerationBackend::InitialOutputState::kReasoning
          : TextGenerationBackend::InitialOutputState::kAuto;
  if (stream) {
    auto stream_log = std::make_shared<HttpResponse::StreamLog>();
    return {
        .status = 200,
        .reason = "OK",
        .body = {},
        .headers = {{"Content-Type", "text/event-stream"},
                    {"Cache-Control", "no-cache"},
                    {"X-Accel-Buffering", "no"}},
        .streaming_body =
            [generation = std::move(generation), id, created, model,
             comp_env, comp_initial, include_usage, return_progress,
             want_logprobs = sampling_config.logprobs.has_value(),
             stream_log](const HttpResponse::BodyWriter& writer) {
              bool started = return_progress;
              std::vector<DecodedLogprobs> streamed_logprobs;
              std::size_t streamed_offset = 0;
              const auto write_chunk =
                  [&](std::string_view piece, std::string_view finish_reason,
                      const json::Value* usage = nullptr,
                      const json::Value* timings = nullptr,
                      const json::Value* progress = nullptr,
                      const json::Value* logprobs = nullptr) {
                    json::Value chunk = json::Value::object();
                    chunk["id"] = id;
                    chunk["object"] = "text_completion";
                    chunk["created"] = created;
                    chunk["model"] = model;
                    json::Value choices = json::Value::array();
                    if (usage == nullptr) {
                      json::Value choice = json::Value::object();
                      choice["text"] = std::string(piece);
                      choice["index"] = 0;
                      choice["logprobs"] = logprobs && !logprobs->is_null()
                                               ? *logprobs
                                               : json::Value();
                      choice["finish_reason"] =
                          finish_reason.empty()
                              ? json::Value()
                              : json::Value(std::string(finish_reason));
                      choices.push_back(std::move(choice));
                    }
                    chunk["choices"] = std::move(choices);
                    if (usage != nullptr)
                      chunk["usage"] = *usage;
                    if (timings != nullptr)
                      chunk["timings"] = *timings;
                    if (progress != nullptr)
                      chunk["prompt_progress"] = *progress;
                    started = true;
                    return writer("data: " + chunk.dump() + "\n\n");
                  };
              core::Utf8Decoder decoder;
              bool connected = true;
              TextGenerationBackend::ProgressCallback on_progress;
              if (return_progress) {
                on_progress =
                    [&](const TextGenerationBackend::PromptProgress& value) {
                      const auto progress = PromptProgressJson(value);
                      connected =
                          write_chunk({}, {}, nullptr, nullptr, &progress);
                      return connected;
                    };
              }
              try {
                std::optional<json::Value> pending_lp;
                chat_internal::StreamingTextFilter comp_filter(
                    comp_initial,
                    [&](std::string_view piece, bool is_reasoning) {
                      if (is_reasoning) return true;  // dropped: legacy API
                      // Raw prompts can make the model open further
                      // reasoning envelopes mid-completion; the legacy
                      // surface drops those markers too.
                      std::string clean(piece);
                      for (const std::string_view mark :
                           {comp_env.opener, comp_env.closer}) {
                        if (mark.empty()) continue;
                        std::size_t at = 0;
                        while ((at = clean.find(mark, at)) !=
                               std::string::npos)
                          clean.erase(at, mark.size());
                      }
                      const json::Value* lp =
                          pending_lp ? &*pending_lp : nullptr;
                      const bool ok = write_chunk(clean, {}, nullptr,
                                                  nullptr, nullptr, lp);
                      pending_lp.reset();
                      return ok;
                    },
                    false, false, false, {}, {}, {}, comp_env.opener,
                    comp_env.closer);
                TextGenerationBackend::FunctionTokenSink token_sink(
                    [&](const TokenPiece& piece) {
                      const auto text = decoder.Push(piece.text, false);
                      if (want_logprobs && piece.logprobs) {
                        DecodedLogprobs one = *piece.logprobs;
                        const std::span<const DecodedLogprobs> span(&one, 1);
                        pending_lp =
                            CompletionLogprobs(span, streamed_offset);
                        streamed_offset += UnicodeLength(
                            one.entries.at(0).token);
                        if (comp_env.opener.empty()) {
                          connected = write_chunk(text, {}, nullptr, nullptr,
                                                  nullptr, &*pending_lp);
                          pending_lp.reset();
                          return connected;
                        }
                        return comp_filter.Push(text);
                      }
                      if (comp_env.opener.empty()) {
                        connected = write_chunk(text, {});
                        return connected;
                      }
                      return comp_filter.Push(text);
                    });
                const auto result = generation->Wait(
                    &token_sink, on_progress,
                    [&] {
                      // Admitted or long-queued: later failures are SSE.
                      started = true;
                      connected = writer({});
                      return connected;
                    });
                stream_log->details = GenerationLogDetails(result);
                RecordServerMetrics(result);
                if (!connected || result.cancelled)
                  return;
                std::string trailing = decoder.Push({}, true);
                if (!comp_env.opener.empty()) {
                  if (!trailing.empty() && !comp_filter.Push(trailing))
                    return;
                  if (!comp_filter.Finish(false)) return;
                  trailing.clear();
                }
                const auto timings = GenerationTimings(result);
                if (!write_chunk(
                        trailing,
                        result.finish_reason ==
                                TextGenerationBackend::FinishReason::kLength
                            ? "length"
                            : "stop",
                        nullptr, &timings))
                  return;
                if (include_usage) {
                  const auto usage = UsageJson(result);
                  if (!write_chunk({}, {}, &usage))
                    return;
                }
                (void)writer("data: [DONE]\n\n");
              } catch (const TextGenerationError& error) {
                if (!started)
                  throw;
                stream_log->error_code = error.stable_code();
                json::Value detail = json::Value::object();
                detail["message"] = error.what();
                detail["type"] = "server_error";
                detail["code"] = error.stable_code();
                json::Value event = json::Value::object();
                event["error"] = std::move(detail);
                stream_log->error_event_sent =
                    writer("data: " + event.dump() + "\n\n");
                (void)writer("data: [DONE]\n\n");
              } catch (const std::exception& error) {
                if (!started)
                  throw;
                // Retain the cause in logs alongside the client's stable code.
                Logger::Error("chat", error.what());
                stream_log->error_code = "generation_failed";
                json::Value detail = json::Value::object();
                const char* message = error.what();
                detail["message"] =
                    message && *message ? message : "generation failed";
                detail["type"] = "server_error";
                detail["code"] = "generation_failed";
                json::Value event = json::Value::object();
                event["error"] = std::move(detail);
                stream_log->error_event_sent =
                    writer("data: " + event.dump() + "\n\n");
                (void)writer("data: [DONE]\n\n");
              }
            },
        .stream_log = std::move(stream_log),
        .defer_stream_headers = !return_progress,
    };
  }

  const auto res = generation->Wait();

  json::Value resp = json::Value::object();
  resp["id"] = id;
  resp["object"] = "text_completion";
  resp["created"] = created;
  resp["model"] = model;
  json::Value choices = json::Value::array();
  json::Value c = json::Value::object();
  {
    std::string completion_text = core::Utf8Decoder{}.Push(res.text, true);
    if (!comp_env.opener.empty()) {
      bool inside = comp_prompt_inside;
      for (int iter = 0; iter < 8; ++iter) {
        auto parts =
            comp_dialect.SplitReasoning(completion_text, inside, {});
        if (!parts.found) break;
        completion_text = std::move(parts.content);
        inside = false;
      }
      for (const std::string_view mark : {comp_env.opener, comp_env.closer}) {
        if (mark.empty()) continue;
        std::size_t at = 0;
        while ((at = completion_text.find(mark, at)) != std::string::npos)
          completion_text.erase(at, mark.size());
      }
    }
    c["text"] = std::move(completion_text);
  }
  c["index"] = 0;
  c["logprobs"] = sampling_config.logprobs
                      ? CompletionLogprobs(res.logprobs)
                      : json::Value();
  c["finish_reason"] =
      res.finish_reason == TextGenerationBackend::FinishReason::kLength
          ? "length"
          : "stop";
  choices.push_back(std::move(c));
  resp["choices"] = std::move(choices);
  resp["usage"] = UsageJson(res);
  resp["timings"] = GenerationTimings(res);
  return WithTiming(Ok(resp), res);
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

// OpenAI-compatible embeddings: one prefill per input, pooled and
// L2-normalized by the backend. Model resolution, the load gate, and LRU
// accounting all ride the shared dispatch in HandleConnection; this handler
// only validates the embedding request shape.
HttpResponse HandleOpenAiEmbeddings(const HttpRequest& req,
                                    TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }
  if (!body.is_object())
    return InvalidCompatibilityRequest("request body must be an object");
  if (const auto* format = body.find("encoding_format")) {
    if (!format->is_string() || format->str() != "float") {
      return Err(400, "Bad Request",
                 "only encoding_format \"float\" is supported",
                 "invalid_request_error", "invalid_encoding_format");
    }
  }
  if (const auto* dimensions = body.find("dimensions");
      dimensions != nullptr && !dimensions->is_null()) {
    return Err(400, "Bad Request",
               "dimensions (Matryoshka truncation) is not supported",
               "invalid_request_error", "invalid_dimensions");
  }
  const auto* input = body.find("input");
  if (input == nullptr)
    return InvalidCompatibilityRequest("'input' is required");
  std::vector<std::string> inputs;
  if (input->is_string()) {
    inputs.push_back(input->str());
  } else if (input->is_array()) {
    for (const auto& item : input->items()) {
      if (!item.is_string()) {
        return InvalidCompatibilityRequest(
            "'input' must be a string or an array of strings");
      }
      inputs.push_back(item.str());
    }
  } else {
    return InvalidCompatibilityRequest(
        "'input' must be a string or an array of strings");
  }
  if (inputs.empty())
    return InvalidCompatibilityRequest("'input' must not be empty");
  for (const auto& text : inputs) {
    if (text.empty()) {
      return InvalidCompatibilityRequest(
          "'input' entries must not be empty");
    }
  }

  json::Value data = json::Value::array();
  std::size_t prompt_tokens = 0;
  std::string embed_error;
  auto embeddings = b.EmbedBatch(inputs, &embed_error);
  if (!embeddings.has_value() || embeddings->size() != inputs.size()) {
    return Err(400, "Bad Request",
               embed_error.empty() ? "embedding failed" : embed_error.c_str(),
               "invalid_request_error", "embedding_failed");
  }
  for (std::size_t i = 0; i < inputs.size(); ++i) {
    const auto* embedding = &(*embeddings)[i];
    json::Value item = json::Value::object();
    item["object"] = "embedding";
    json::Value values = json::Value::array();
    for (const float v : embedding->values)
      values.push_back(json::Value(static_cast<double>(v)));
    item["embedding"] = std::move(values);
    item["index"] = i;
    prompt_tokens += embedding->prompt_tokens;
    data.push_back(std::move(item));
  }
  json::Value resp = json::Value::object();
  resp["object"] = "list";
  resp["data"] = std::move(data);
  resp["model"] = RequestedModel(body, b);
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = prompt_tokens;
  usage["total_tokens"] = prompt_tokens;
  resp["usage"] = std::move(usage);
  return Ok(resp);
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

// OpenAI-compatible reranking: one query against N documents, scored by the
// loaded reranker model (BERT cross-encoder or Qwen yes/no head). Scores are
// normalized to (0, 1); `top_n` keeps the top documents sorted by descending
// score, otherwise input order is preserved. Shape mirrors llama-server:
// {object:"list", results:[{index, relevance_score}], ...}.
HttpResponse HandleOpenAiReranking(const HttpRequest& req,
                                   TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }
  if (!body.is_object())
    return InvalidCompatibilityRequest("request body must be an object");
  const auto* query = body.find("query");
  if (query == nullptr || !query->is_string() || query->str().empty()) {
    return InvalidCompatibilityRequest("'query' must be a non-empty string");
  }
  const auto* documents = body.find("documents");
  if (documents == nullptr || !documents->is_array()) {
    return InvalidCompatibilityRequest(
        "'documents' must be an array of strings");
  }
  std::vector<std::string> docs;
  for (const auto& item : documents->items()) {
    if (!item.is_string() || item.str().empty()) {
      return InvalidCompatibilityRequest(
          "'documents' must contain non-empty strings");
    }
    docs.push_back(item.str());
  }
  if (docs.empty()) {
    return InvalidCompatibilityRequest("'documents' must not be empty");
  }
  std::size_t top_n = 0;
  if (const auto* top = body.find("top_n");
      top != nullptr && !top->is_null()) {
    if (!top->is_number()) {
      return InvalidCompatibilityRequest("'top_n' must be a number");
    }
    const double top_value = top->as_double(0.0);
    if (!(top_value >= 1.0)) {
      return InvalidCompatibilityRequest(
          "'top_n' must be a positive integer");
    }
    top_n = static_cast<std::size_t>(top_value);
  }
  std::string rerank_error;
  auto result = b.Rerank(query->str(), docs, &rerank_error);
  if (!result.has_value()) {
    return Err(400, "Bad Request", rerank_error.c_str(),
               "invalid_request_error", "rerank_failed");
  }
  const std::vector<std::size_t> order =
      core::rerank::RankIndices(result->scores, top_n);
  // Without top_n the input order is preserved; top_n returns the top
  // documents sorted by descending score.
  const bool ranked = top_n != 0 && top_n < docs.size();
  json::Value results = json::Value::array();
  const auto emit = [&](std::size_t index) {
    json::Value item = json::Value::object();
    item["index"] = index;
    item["relevance_score"] =
        json::Value(static_cast<double>(result->scores[index]));
    results.push_back(std::move(item));
  };
  if (ranked) {
    for (const std::size_t index : order) emit(index);
  } else {
    for (std::size_t i = 0; i < docs.size(); ++i) emit(i);
  }
  json::Value resp = json::Value::object();
  resp["object"] = "list";
  resp["results"] = std::move(results);
  resp["model"] = RequestedModel(body, b);
  json::Value usage = json::Value::object();
  usage["prompt_tokens"] = result->prompt_tokens;
  usage["total_tokens"] = result->prompt_tokens;
  resp["usage"] = std::move(usage);
  return Ok(resp);
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

HttpResponse OpenAiResponses(const HttpRequest& req,
                             TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  ChatRequest chat;
  chat.reasoning = b.reasoning_defaults();
  if (auto error = ParseOpenAiResponseControls(body, &chat))
    return std::move(*error);
  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadCompatibilityOptions(
          body, b, "max_output_tokens", &max_tokens, &sampling_config,
          chat.reasoning.enabled,
          {.stream = true,
           .response_controls = true,
           .logprobs = true,
           .int_logprobs = true})) {
    return std::move(*error);
  }

  std::vector<tokenization::ChatMessage> messages;
  if (const auto* instructions = body.find("instructions")) {
    if (!instructions->is_string()) {
      return InvalidCompatibilityRequest("'instructions' must be a string");
    }
    messages.push_back(
        {tokenization::ChatRole::kSystem, instructions->str(), "", ""});
  }
  const auto* input = body.find("input");
  std::string input_error =
      "'input' must contain text, message items with text/images, reasoning "
      "items, function calls or function outputs";
  if (input != nullptr && input->is_string() && !input->str().empty()) {
    messages.push_back({tokenization::ChatRole::kUser, input->str(), "", ""});
  } else if (!ReadTextMessages(input, &messages, b.supports_images(), true,
                               &input_error, req.image_budget_bytes)) {
    return InvalidCompatibilityRequest(input_error);
  }

  chat.messages = std::move(messages);
  chat.client_id = req.client_id;
  return CreateOpenAiResponse(
      req, b, chat, max_tokens, sampling_config,
      body.find("stream") != nullptr && body.find("stream")->as_bool(),
      RequestedModel(body, b));
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

// Messages selects reasoning with thinking.type; adaptive leaves the choice to
// the server's default. With enabled thinking, budget_tokens caps the
// reasoning tokens, as llama.cpp does; enabled thinking keeps the server's
// effort unless output_config.effort sets it.
// Reasoning is returned for every display, because replayed thinking blocks
// restore the cached thought.
std::optional<HttpResponse> ReadThinking(const json::Value& body,
                                         ReasoningOptions* reasoning) {
  const auto* thinking = body.find("thinking");
  if (thinking == nullptr)
    return {};
  const auto* type = thinking->is_object() ? thinking->find("type") : nullptr;
  if (type == nullptr || !type->is_string() ||
      (type->str() != "enabled" && type->str() != "adaptive" &&
       type->str() != "disabled"))
    return InvalidCompatibilityRequest(
        "'thinking.type' must be enabled, adaptive, or disabled");
  if (const auto* budget = thinking->find("budget_tokens");
      budget != nullptr &&
      (!budget->is_number() || !std::isfinite(budget->as_double()) ||
       budget->as_double() < 1 ||
       budget->as_double() > std::numeric_limits<std::int32_t>::max() ||
       std::floor(budget->as_double()) != budget->as_double()))
    return InvalidCompatibilityRequest(
        "'thinking.budget_tokens' must be a positive integer at most "
        "2147483647");
  else if (budget != nullptr && type->str() == "enabled")
    reasoning->budget_tokens = static_cast<std::size_t>(budget->as_double());
  if (const auto* display = thinking->find("display");
      display != nullptr &&
      (!display->is_string() ||
       (display->str() != "summarized" && display->str() != "omitted" &&
        display->str() != "updates")))
    return InvalidCompatibilityRequest(
        "'thinking.display' must be summarized, omitted, or updates");
  if (type->str() != "adaptive")
    reasoning->enabled = type->str() == "enabled";
  return {};
}

std::optional<HttpResponse> ReadMessagesOutputConfig(
    const json::Value& body, ReasoningOptions* options) {
  const auto* config = body.find("output_config");
  if (config == nullptr || config->is_null())
    return {};
  if (!config->is_object())
    return InvalidCompatibilityRequest("'output_config' must be an object");
  for (const auto& [key, value] : config->members()) {
    if (key != "effort")
      return InvalidCompatibilityRequest("unsupported output_config member: " +
                                         key);
    if (value.is_null())
      continue;
    // Anthropic effort does not select thinking, so it never enables it;
    // formatters apply it only while thinking is on. Anthropic has no minimal
    // effort.
    const auto effort = value.is_string() && value.str() != "minimal"
                            ? ParseReasoningEffortName(value.str())
                            : std::nullopt;
    if (!effort.has_value())
      return InvalidCompatibilityRequest(
          "'output_config.effort' must be low, medium, high, xhigh, or max");
    options->effort = effort;
  }
  return {};
}

// The request fields Messages and count_tokens share: sampling and reasoning
// controls, tools, system text and the turns.
std::optional<HttpResponse> ReadAnthropicChat(
    const json::Value& body, TextGenerationBackend& b, ChatRequest* chat,
    std::size_t* max_tokens, sampling::SamplingConfig* sampling_config,
    std::size_t image_budget_bytes = core::kMaxEncodedImageBytes) {
  chat->reasoning = b.reasoning_defaults();
  if (body.is_object()) {
    if (auto error = ReadThinking(body, &chat->reasoning))
      return error;
    if (auto error = ReadMessagesOutputConfig(body, &chat->reasoning))
      return error;
  }
  if (auto error =
          ReadCompatibilityOptions(body, b, "max_tokens", max_tokens,
                                   sampling_config, chat->reasoning.enabled,
                                   {.stop_field = "stop_sequences",
                                    .stream = true,
                                    .thinking = true,
                                    .output_config = true,
                                    .tools = true})) {
    return error;
  }
  if (auto error = ParseAnthropicToolControls(body, chat))
    return error;

  std::vector<tokenization::ChatMessage> messages;
  if (const auto* system = body.find("system")) {
    std::string text;
    if (!ReadTextContent(system, &text)) {
      return InvalidCompatibilityRequest("'system' must contain only text");
    }
    messages.push_back(
        {tokenization::ChatRole::kSystem, std::move(text), "", ""});
  }
  std::string messages_error =
      "'messages' must contain text, image, thinking, tool_use or tool_result "
      "blocks";
  if (!ReadTextMessages(body.find("messages"), &messages, b.supports_images(),
                        false, &messages_error, image_budget_bytes)) {
    return InvalidCompatibilityRequest(messages_error);
  }

  chat->messages = std::move(messages);
  if (const auto error = ParseStopSequences(body.find("stop_sequences"),
                                            StopSequenceFormat::kAnthropic,
                                            &chat->stop_sequences))
    return InvalidCompatibilityRequest(*error);
  return std::nullopt;
}

HttpResponse AnthropicMessages(const HttpRequest& req,
                               TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  ChatRequest chat;
  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadAnthropicChat(body, b, &chat, &max_tokens,
                                     &sampling_config, req.image_budget_bytes))
    return std::move(*error);
  chat.client_id = req.client_id;
  return CreateAnthropicMessage(
      req, b, chat, max_tokens, sampling_config,
      body.find("stream") != nullptr && body.find("stream")->as_bool(),
      RequestedModel(body, b));
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

// The prompt size a Messages request would have, without generating.
HttpResponse AnthropicCountTokens(const HttpRequest& req,
                                  TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  ChatRequest chat;
  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadAnthropicChat(body, b, &chat, &max_tokens,
                                     &sampling_config, req.image_budget_bytes))
    return std::move(*error);
  {
    // Same family contract as the generation paths: token counting renders
    // the same prompt, so contradictory reasoning controls fail here too.
    ReasoningApplied ignored;
    std::string resolve_error;
    if (!ResolveEffectiveReasoning(b.reasoning_capability(), &chat.reasoning,
                                   b.reasoning_defaults(), &ignored,
                                   &resolve_error))
      return InvalidCompatibilityRequest(resolve_error);
  }
  if (body.find("stream") != nullptr && body.find("stream")->as_bool())
    return InvalidCompatibilityRequest("'stream' must be false");
  const auto tokens = b.count_chat_tokens(chat);
  if (!tokens)
    return NotImplemented(req, b);
  json::Value resp = json::Value::object();
  resp["input_tokens"] = *tokens;
  return Ok(resp);
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

// llama-server's /tokenize at its defaults: raw text, control-token spellings
// parsed and nothing prepended, as /completion tokenizes a prompt. The options
// that would change that are refused rather than ignored.
HttpResponse LlamaTokenize(const HttpRequest& req, TextGenerationBackend& b) {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }
  const auto* content = body.find("content");
  if (content == nullptr || !content->is_string()) {
    return InvalidCompatibilityRequest("'content' must be a string");
  }
  for (const auto& [field, supported] :
       {std::pair{"add_special", false}, std::pair{"parse_special", true},
        std::pair{"with_pieces", false}}) {
    const auto* value = body.find(field);
    if (value == nullptr || value->is_null())
      continue;
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'" + std::string(field) +
                                         "' must be a boolean");
    if (value->as_bool() != supported)
      return InvalidCompatibilityRequest("'" + std::string(field) +
                                         "' is supported only as " +
                                         (supported ? "true" : "false"));
  }
  const auto tokens = b.tokenize(content->str());
  if (!tokens)
    return NotImplemented(req, b);
  json::Value ids = json::Value::array();
  for (const auto token : *tokens)
    ids.push_back(static_cast<std::size_t>(token));
  json::Value resp = json::Value::object();
  resp["tokens"] = std::move(ids);
  return Ok(resp);
}

HttpResponse LlamaCompletion(const HttpRequest& req,
                             TextGenerationBackend& b) try {
  json::Value body;
  try {
    body = json::parse(req.body);
  } catch (const std::exception& e) {
    return Err(400, "Bad Request", e.what(), "invalid_request_error",
               "parse_error");
  }

  std::size_t max_tokens = 0;
  sampling::SamplingConfig sampling_config;
  if (auto error = ReadCompatibilityOptions(
          body, b, "n_predict", &max_tokens, &sampling_config,
          b.reasoning_defaults().enabled, {.stop_field = "stop"})) {
    return std::move(*error);
  }

  const auto* input = body.find("prompt");
  if (input == nullptr || !input->is_string() || input->str().empty()) {
    return InvalidCompatibilityRequest("'prompt' must be a nonempty string");
  }
  const std::string prompt = input->str();
  std::vector<std::string> stop_sequences;
  if (const auto error = ParseStopSequences(
          body.find("stop"), StopSequenceFormat::kOpenAi, &stop_sequences))
    return InvalidCompatibilityRequest(*error);
  bool cache_prompt = true;
  if (const auto* value = body.find("cache_prompt");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'cache_prompt' must be a boolean");
    cache_prompt = value->as_bool();
  }
  bool cache_capture = true;
  if (const auto* value = body.find("cache_capture");
      value != nullptr && !value->is_null()) {
    if (!value->is_bool())
      return InvalidCompatibilityRequest("'cache_capture' must be a boolean");
    cache_capture = value->as_bool();
  }

  const auto res =
      b.complete(prompt, max_tokens, sampling_config, req.is_cancelled, {},
                 req.client_id, stop_sequences, cache_prompt, cache_capture);

  json::Value resp = json::Value::object();
  resp["content"] = core::Utf8Decoder{}.Push(res.text, true);
  resp["stop"] = true;
  const bool limited =
      res.finish_reason == TextGenerationBackend::FinishReason::kLength;
  const bool matched =
      res.finish_reason == TextGenerationBackend::FinishReason::kStopSequence;
  resp["stopped_eos"] = !limited && !res.cancelled && !matched;
  resp["stopped_length"] = limited;
  resp["stopped_word"] = matched;
  resp["stopped_limit"] = limited;
  resp["stopping_word"] = res.stop_sequence;
  resp["tokens_predicted"] = res.completion_tokens;
  resp["tokens_evaluated"] = res.prompt_tokens;
  resp["tokens_cached"] = res.cached_prompt_tokens;
  resp["timings"] = GenerationTimings(res);
  resp["usage"] = UsageJson(res);
  return WithTiming(Ok(resp), res);
} catch (const std::length_error& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "context_length_exceeded");
} catch (const std::invalid_argument& error) {
  return Err(400, "Bad Request", error.what(), "invalid_request_error",
             "invalid_prompt");
}

/// llama-server props for a single-model server: what it runs, so a client
/// can record which model, build and settings answered it. `?model=` is
/// accepted and not required, as in llama-server outside router mode. Fields
/// the backend does not report are omitted rather than sent as zero.
HttpResponse LlamaProps(const HttpRequest& req, TextGenerationBackend& b) {
  const std::string requested = req.query_param("model");
  json::Value resp = json::Value::object();
  resp["model"] = requested.empty() ? b.model_id() : requested;
  resp["model_alias"] = b.model_id();
  resp["template"] = "";
  resp["model_info"] = json::Value::object();
  if (auto path = b.model_path(); !path.empty()) {
    resp["model_path"] = std::move(path);
  }
  if (auto build = b.build_info(); !build.empty()) {
    resp["build_info"] = std::move(build);
  }
  if (const auto sessions = b.session_states().size(); sessions > 0) {
    resp["total_slots"] = sessions;
  }

  // What a request without sampling fields gets.
  const auto defaults = b.sampling_defaults();
  const auto sampling = defaults.Resolve(b.reasoning_defaults().enabled);
  json::Value params = json::Value::object();
  params["temperature"] = static_cast<double>(sampling.temperature);
  params["top_k"] = static_cast<int>(sampling.top_k);
  params["top_p"] = static_cast<double>(sampling.top_p);
  params["min_p"] = static_cast<double>(sampling.min_p);
  params["seed"] = static_cast<long long>(sampling.seed);
  params["repeat_penalty"] = static_cast<double>(sampling.repeat_penalty);
  params["repeat_last_n"] = sampling.repeat_last_n;
  params["frequency_penalty"] = static_cast<double>(sampling.frequency_penalty);
  params["presence_penalty"] = static_cast<double>(sampling.presence_penalty);
  // -1 means no default limit, as in llama-server, which reports both keys.
  const auto n_predict = defaults.max_tokens > 0
                             ? static_cast<std::int64_t>(defaults.max_tokens)
                             : std::int64_t{-1};
  params["max_tokens"] = n_predict;
  params["n_predict"] = n_predict;
  json::Value generation = json::Value::object();
  if (const std::size_t context = b.max_context(); context > 0) {
    generation["n_ctx"] = context;
  }
  generation["params"] = std::move(params);
  resp["default_generation_settings"] = std::move(generation);

  json::Value modalities = json::Value::object();
  modalities["vision"] = b.supports_images();
  modalities["video"] = false;
  modalities["audio"] = false;
  resp["modalities"] = std::move(modalities);
  return Ok(resp);
}

/// llama-server slots, one per execution session. `task_id`, `state` and an
/// always-empty `prompt` remain for older clients; prompt text is not exposed.
HttpResponse LlamaSlots(const HttpRequest&, TextGenerationBackend& b) {
  auto sessions = b.session_states();
  if (sessions.empty()) {
    sessions.emplace_back();
  }
  const std::size_t context = b.max_context();
  const std::string model = b.model_id();
  json::Value resp = json::Value::array();
  for (std::size_t index = 0; index < sessions.size(); ++index) {
    const auto& session = sessions[index];
    const std::int64_t task =
        session.processing ? static_cast<std::int64_t>(session.request_id) : -1;
    json::Value next_token = json::Value::object();
    next_token["has_next_token"] = session.processing;
    next_token["has_new_line"] = false;
    next_token["n_remain"] =
        session.processing ? static_cast<std::int64_t>(session.remaining_tokens)
                           : std::int64_t{-1};
    next_token["n_decoded"] = session.generated_tokens;
    json::Value slot = json::Value::object();
    slot["id"] = index;
    slot["n_ctx"] = context;
    slot["speculative"] = session.speculative;
    slot["is_processing"] = session.processing;
    slot["id_task"] = task;
    slot["task_id"] = task;
    slot["state"] = session.processing ? 1 : 0;
    slot["n_prompt_tokens"] = session.prompt_tokens;
    slot["n_prompt_tokens_cache"] = session.cached_prompt_tokens;
    slot["n_prompt_tokens_processed"] = session.processed_prompt_tokens;
    slot["prompt"] = "";
    slot["next_token"] = json::Value::array();
    slot["next_token"].push_back(std::move(next_token));
    slot["model"] = model;
    resp.push_back(std::move(slot));
  }
  return Ok(resp);
}

/// Context held by in-flight requests across all sessions.
double KvCacheUsageRatio(const TextGenerationBackend& b) {
  const auto sessions = b.session_states();
  const std::size_t capacity = sessions.size() * b.max_context();
  if (capacity == 0) {
    return 0.0;
  }
  std::size_t used = 0;
  for (const auto& session : sessions) {
    used += session.prompt_tokens + session.generated_tokens;
  }
  return static_cast<double>(used) / static_cast<double>(capacity);
}

HttpResponse LlamaMetrics(const HttpRequest&, TextGenerationBackend& b) {
  std::ostringstream out;
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  out << "# HELP mbufo_device_lost_total Confirmed GPU context losses\n"
      << "# TYPE mbufo_device_lost_total counter\n"
      << "mbufo_device_lost_total "
      << detail::DeviceLostTotal().load(std::memory_order_relaxed) << "\n";
  out << "# HELP llamacpp:prompt_tokens_total Total prompt tokens processed, "
         "excluding cache hits\n"
      << "# TYPE llamacpp:prompt_tokens_total counter\n"
      << "llamacpp:prompt_tokens_total "
      << detail::TotalPromptTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:prompt_tokens_cached_total Total prompt tokens "
         "reused from cache\n"
      << "# TYPE llamacpp:prompt_tokens_cached_total counter\n"
      << "llamacpp:prompt_tokens_cached_total "
      << detail::TotalCachedPromptTokens().load(std::memory_order_relaxed)
      << "\n"
      << "# HELP llamacpp:prompt_seconds_total Prompt process time\n"
      << "# TYPE llamacpp:prompt_seconds_total counter\n"
      << "llamacpp:prompt_seconds_total "
      << detail::TotalPromptSeconds().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:tokens_predicted_total Total tokens generated\n"
      << "# TYPE llamacpp:tokens_predicted_total counter\n"
      << "llamacpp:tokens_predicted_total "
      << detail::TotalGenTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:tokens_predicted_seconds_total Predict process "
         "time\n"
      << "# TYPE llamacpp:tokens_predicted_seconds_total counter\n"
      << "llamacpp:tokens_predicted_seconds_total "
      << detail::TotalGenSeconds().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:n_tokens_max Largest observed n_tokens.\n"
      << "# TYPE llamacpp:n_tokens_max counter\n"
      << "llamacpp:n_tokens_max "
      << detail::MaxSequenceTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:spec_decode_num_drafts_total Total speculative "
         "verification rounds\n"
      << "# TYPE llamacpp:spec_decode_num_drafts_total counter\n"
      << "llamacpp:spec_decode_num_drafts_total "
      << detail::TotalDraftRounds().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:spec_decode_num_draft_tokens_total Total draft "
         "tokens proposed\n"
      << "# TYPE llamacpp:spec_decode_num_draft_tokens_total counter\n"
      << "llamacpp:spec_decode_num_draft_tokens_total "
      << detail::TotalDraftTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:spec_decode_num_accepted_tokens_total Total draft "
         "tokens accepted\n"
      << "# TYPE llamacpp:spec_decode_num_accepted_tokens_total counter\n"
      << "llamacpp:spec_decode_num_accepted_tokens_total "
      << detail::TotalDraftAcceptedTokens().load(std::memory_order_relaxed)
      << "\n"
      << "# HELP mbufo_spec_lookup_tokens_total Total prompt-lookup copies "
         "proposed\n"
      << "# TYPE mbufo_spec_lookup_tokens_total counter\n"
      << "mbufo_spec_lookup_tokens_total "
      << detail::TotalLookupTokens().load(std::memory_order_relaxed) << "\n"
      << "# HELP mbufo_spec_lookup_accepted_tokens_total Total prompt-lookup "
         "copies accepted\n"
      << "# TYPE mbufo_spec_lookup_accepted_tokens_total counter\n"
      << "mbufo_spec_lookup_accepted_tokens_total "
      << detail::TotalLookupAcceptedTokens().load(std::memory_order_relaxed)
      << "\n"
      << "# HELP llamacpp:prompt_tokens_seconds Prompt processing speed in "
         "tokens per second\n"
      << "# TYPE llamacpp:prompt_tokens_seconds gauge\n"
      << "llamacpp:prompt_tokens_seconds "
      << detail::LastPromptSpeed().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:predicted_tokens_seconds Generation speed in tokens "
         "per second\n"
      << "# TYPE llamacpp:predicted_tokens_seconds gauge\n"
      << "llamacpp:predicted_tokens_seconds "
      << detail::LastGenSpeed().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:requests_processing Number of admitted requests, "
         "including cache preparation\n"
      << "# TYPE llamacpp:requests_processing gauge\n"
      << "llamacpp:requests_processing "
      << detail::RequestsProcessing().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:requests_deferred Number of requests waiting for a "
         "session\n"
      << "# TYPE llamacpp:requests_deferred gauge\n"
      << "llamacpp:requests_deferred "
      << detail::RequestsDeferred().load(std::memory_order_relaxed) << "\n"
      << "# HELP llamacpp:kv_cache_usage_ratio In-flight prompt and generated "
         "tokens over sessions times context; excludes retained cache\n"
      << "# TYPE llamacpp:kv_cache_usage_ratio gauge\n"
      << "llamacpp:kv_cache_usage_ratio " << KvCacheUsageRatio(b) << "\n";
  const auto histogram = [&out](const char* name, const char* help,
                                const detail::LatencyHistogram& h) {
    out << "# HELP " << name << " " << help << "\n"
        << "# TYPE " << name << " histogram\n";
    for (std::size_t i = 0; i < 16; ++i) {
      out << name << "_bucket{le=\"" << detail::kLatencyBuckets[i]
          << "\"} " << h.buckets[i].load(std::memory_order_relaxed) << "\n";
    }
    out << name << "_bucket{le=\"+Inf\"} "
        << h.buckets[16].load(std::memory_order_relaxed) << "\n"
        << name << "_sum " << h.sum.load(std::memory_order_relaxed) << "\n"
        << name << "_count " << h.count.load(std::memory_order_relaxed)
        << "\n";
  };
  histogram(
      "mbufo_request_queue_seconds",
      "Time from request arrival until a session admits it, including cache "
      "preparation; requests that end before admission are not counted",
      detail::QueueSeconds());
  histogram(
      "mbufo_time_to_first_token_seconds",
      "Time from request arrival until the first generated token; requests "
      "that end before one are not counted",
      detail::FirstTokenSeconds());
  histogram(
      "mbufo_inter_token_latency_seconds",
      "Mean inter-token latency of finished requests with more than one "
      "generated token",
      detail::InterTokenSeconds());
  histogram(
      "mbufo_request_prefill_seconds",
      "Timed prefill work of finished requests",
      detail::RequestPrefillSeconds());
  histogram(
      "mbufo_request_decode_seconds",
      "Timed decode work of finished requests",
      detail::RequestDecodeSeconds());
  out << "# HELP mbufo_request_success_total Finished successful requests\n"
      << "# TYPE mbufo_request_success_total counter\n"
      << "mbufo_request_success_total "
      << detail::RequestSuccessTotal().load(std::memory_order_relaxed) << "\n"
      << "# HELP mbufo_prefix_cache_queries_total Finished requests checked "
         "against the prefix cache\n"
      << "# TYPE mbufo_prefix_cache_queries_total counter\n"
      << "mbufo_prefix_cache_queries_total "
      << detail::PrefixCacheQueriesTotal().load(std::memory_order_relaxed)
      << "\n"
      << "# HELP mbufo_prefix_cache_hits_total Finished requests that reused "
         "cached prompt tokens\n"
      << "# TYPE mbufo_prefix_cache_hits_total counter\n"
      << "mbufo_prefix_cache_hits_total "
      << detail::PrefixCacheHitsTotal().load(std::memory_order_relaxed) << "\n";
  // Per-slot throughput: rate(generated)/rate(decode_seconds) is each
  // session's decode speed; sums over slots equal the process totals.
  const std::size_t slots = detail::SlotCountersCount();
  if (slots > 0) {
    out << "# HELP mbufo_slot_prompt_tokens_total Uncached prompt tokens "
           "prefilled by the session's requests\n"
        << "# TYPE mbufo_slot_prompt_tokens_total counter\n"
        << "# HELP mbufo_slot_prefill_seconds_total Timed prefill work of "
           "the session's requests\n"
        << "# TYPE mbufo_slot_prefill_seconds_total counter\n"
        << "# HELP mbufo_slot_generated_tokens_total Tokens generated by "
           "the session's requests\n"
        << "# TYPE mbufo_slot_generated_tokens_total counter\n"
        << "# HELP mbufo_slot_decode_seconds_total Timed decode work of "
           "the session's requests\n"
        << "# TYPE mbufo_slot_decode_seconds_total counter\n";
    for (std::size_t slot = 0; slot < slots; ++slot) {
      const auto& counters = detail::SlotCountersAt(slot);
      out << "mbufo_slot_prompt_tokens_total{slot=\"" << slot << "\"} "
          << counters.prompt_tokens.load(std::memory_order_relaxed) << "\n"
          << "mbufo_slot_prefill_seconds_total{slot=\"" << slot << "\"} "
          << counters.prefill_seconds.load(std::memory_order_relaxed) << "\n"
          << "mbufo_slot_generated_tokens_total{slot=\"" << slot << "\"} "
          << counters.generated_tokens.load(std::memory_order_relaxed)
          << "\n"
          << "mbufo_slot_decode_seconds_total{slot=\"" << slot << "\"} "
          << counters.decode_seconds.load(std::memory_order_relaxed) << "\n";
    }
  }
  return {.status = 200,
          .reason = "OK",
          .body = out.str(),
          .headers = {{"Content-Type", "text/plain; version=0.0.4"}}};
}

// Numeric literals only, so the listener never depends on name resolution.
// IPv4 is parsed strictly, without inet_aton shorthand such as `127.1`; IPv6
// goes through getaddrinfo so link-local scopes (`fe80::1%eth0`) resolve.
bool ParseListenAddress(const std::string& host, int port,
                        sockaddr_storage* address, socklen_t* length) {
  *address = {};
  const auto network_port = htons(static_cast<std::uint16_t>(port));
  auto* ipv4 = reinterpret_cast<sockaddr_in*>(address);
  if (::inet_pton(AF_INET, host.c_str(), &ipv4->sin_addr) == 1) {
    ipv4->sin_family = AF_INET;
    ipv4->sin_port = network_port;
    *length = sizeof(sockaddr_in);
    return true;
  }
  addrinfo hints{};
  hints.ai_family = AF_INET6;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICHOST;
  addrinfo* result = nullptr;
  if (::getaddrinfo(host.c_str(), nullptr, &hints, &result) != 0)
    return false;
  const bool parsed = result != nullptr && result->ai_family == AF_INET6 &&
                      result->ai_addrlen <= sizeof(sockaddr_storage);
  if (parsed) {
    std::memcpy(address, result->ai_addr, result->ai_addrlen);
    reinterpret_cast<sockaddr_in6*>(address)->sin6_port = network_port;
    *length = static_cast<socklen_t>(result->ai_addrlen);
  }
  ::freeaddrinfo(result);
  return parsed;
}

// Client IDs key per-client scheduling, so one client keeps one ID whichever
// listener it reaches: an IPv4 peer of a dual-stack `::` listener arrives as
// `::ffff:a.b.c.d` and is reported as `a.b.c.d`. Empty when unavailable.
std::string PeerAddress(int client_fd) {
  sockaddr_storage peer{};
  socklen_t length = sizeof(peer);
  if (::getpeername(client_fd, reinterpret_cast<sockaddr*>(&peer), &length) !=
      0)
    return {};
  if (peer.ss_family == AF_INET6) {
    const auto& ipv6 = reinterpret_cast<const sockaddr_in6&>(peer);
    if (IN6_IS_ADDR_V4MAPPED(&ipv6.sin6_addr)) {
      sockaddr_in ipv4{};
      ipv4.sin_family = AF_INET;
      ipv4.sin_port = ipv6.sin6_port;
      std::memcpy(&ipv4.sin_addr, &ipv6.sin6_addr.s6_addr[12],
                  sizeof(ipv4.sin_addr));
      std::memcpy(&peer, &ipv4, sizeof(ipv4));
      length = sizeof(ipv4);
    }
  }
  char text[NI_MAXHOST]{};
  if (::getnameinfo(reinterpret_cast<const sockaddr*>(&peer), length, text,
                    sizeof(text), nullptr, 0, NI_NUMERICHOST) != 0)
    return {};
  return text;
}

}  // namespace

LoadingResponder::LoadingResponder(const std::string& host, int port) {
  sockaddr_storage addr{};
  socklen_t addr_length = 0;
  if (port <= 0 || port > 65535 ||
      !ParseListenAddress(host, port, &addr, &addr_length))
    return;
  net::EnsureSocketRuntimeStarted();
  const int fd = ::socket(addr.ss_family, SOCK_STREAM, 0);
  if (fd < 0)
    return;
  // Match HttpServer::start, which binds the same address after stop().
  const int yes = 1;
  const int no = 0;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
  if ((addr.ss_family == AF_INET6 &&
       ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&no), sizeof(no)) != 0) ||
      ::bind(fd, reinterpret_cast<sockaddr*>(&addr), addr_length) < 0 ||
      ::listen(fd, 16) < 0) {
    const int error = errno;
    Logger::Debug("server", "event=loading_listener_unavailable host=" + host +
                                " port=" + std::to_string(port) +
                                " errno=" + std::to_string(error));
    net::CloseSocket(fd);
    return;
  }
  listen_fd_ = fd;
  thread_ = std::thread([this] { serve(); });
}

LoadingResponder::~LoadingResponder() {
  stop();
}

void LoadingResponder::stop() {
  stopped_.store(true, std::memory_order_release);
  if (thread_.joinable())
    thread_.join();
  if (listen_fd_ != kInvalidSocket) {
    net::CloseSocket(listen_fd_);
    listen_fd_ = kInvalidSocket;
  }
}

void LoadingResponder::serve() {
  HttpResponse loading = Err(503, "Service Unavailable", "Loading model",
                             "unavailable_error", "loading");
  loading.headers.emplace_back("Retry-After", "1");
  const std::string reply = BuildResponse(loading);
  HttpResponse admin_ui;
  admin_ui.status = 200;
  admin_ui.reason = "OK";
  admin_ui.headers.emplace_back("Content-Type", "text/html; charset=utf-8");
  admin_ui.headers.emplace_back("Cache-Control", "no-store");
  admin_ui.body = std::string(kModelAdminUiHtml);
  const std::string admin_reply = BuildResponse(admin_ui);
  // One connection at a time is enough for probes. Read the request head
  // before replying so closing does not reset an unread request, but bound
  // the wait: a client that connects and sends nothing must not delay stop().
  constexpr auto kRequestWait = std::chrono::milliseconds(500);
  while (!stopped_.load(std::memory_order_acquire)) {
    pollfd listener{.fd = listen_fd_, .events = POLLIN, .revents = 0};
    if (net::PollSocket(&listener, 1, 100) <= 0)
      continue;
    const net::Socket client_fd = ::accept(listen_fd_, nullptr, nullptr);
    if (client_fd == kInvalidSocket)
      continue;
    std::string head;
    const auto deadline = std::chrono::steady_clock::now() + kRequestWait;
    while (head.find("\r\n\r\n") == std::string::npos && head.size() < 8192 &&
           !stopped_.load(std::memory_order_acquire)) {
      const auto remaining =
          std::chrono::duration_cast<std::chrono::milliseconds>(
              deadline - std::chrono::steady_clock::now())
              .count();
      pollfd client{.fd = client_fd, .events = POLLIN, .revents = 0};
      if (remaining <= 0 ||
          net::PollSocket(&client, 1, static_cast<int>(remaining)) <= 0)
        break;
      char buffer[2048];
      const ssize_t received = ::recv(client_fd, buffer, sizeof(buffer), 0);
      if (received <= 0)
        break;
      head.append(buffer, static_cast<std::size_t>(received));
    }
    const bool is_admin_html =
        head.rfind("GET /admin ", 0) == 0 ||
        head.rfind("GET /admin/ ", 0) == 0 ||
        head.rfind("GET /admin/ui ", 0) == 0 ||
        head.rfind("GET /admin?", 0) == 0;
    (void)SendAll(client_fd, is_admin_html ? admin_reply : reply);
    ::shutdown(client_fd, SHUT_WR);
    net::CloseSocket(client_fd);
  }
}

bool IsListenAddress(const std::string& host) {
  sockaddr_storage address{};
  socklen_t length = 0;
  return ParseListenAddress(host, 0, &address, &length);
}

// ---------------------------------------------------------------------------
// HttpRequest
// ---------------------------------------------------------------------------

std::string HttpRequest::query_param(const std::string& key) const {
  std::string_view remaining = query;
  while (!remaining.empty()) {
    const auto end = remaining.find('&');
    const auto parameter = remaining.substr(0, end);
    const auto equals = parameter.find('=');
    if (UrlDecode(parameter.substr(0, equals)) == key) {
      return equals == std::string_view::npos
                 ? ""
                 : UrlDecode(parameter.substr(equals + 1));
    }
    if (end == std::string_view::npos) {
      break;
    }
    remaining.remove_prefix(end + 1);
  }
  return "";
}

// ---------------------------------------------------------------------------
// HttpServer
// ---------------------------------------------------------------------------

struct HttpServer::ConnectionWorker {
  net::Socket fd{kInvalidSocket};  // Protected by workers_mutex_, incl. shutdown/close.
  std::atomic<bool> done{false};
  std::jthread thread;
};

HttpServer::HttpServer(std::string host, int port,
                       std::shared_ptr<TextGenerationBackend> backend,
                       std::shared_ptr<VideoJobService> video_jobs,
                       std::shared_ptr<AudioJobService> audio_jobs,
                       std::shared_ptr<TtsService> tts,
                       std::shared_ptr<AsrService> asr,
                       HttpServerOptions options,
                       std::shared_ptr<ImageService> images,
                       std::shared_ptr<ModelRegistry> registry,
                       std::shared_ptr<ModelAdminService> admin,
                       std::shared_ptr<mbufo::core::npu::NpuModelRegistry>
                           npu_registry,
                       std::shared_ptr<ImageJobService> image_jobs)
    : host_(std::move(host)),
      port_(port),
      backend_(std::move(backend)),
      registry_(std::move(registry)),
      admin_(std::move(admin)),
      npu_registry_(std::move(npu_registry)),
      video_jobs_(std::move(video_jobs)),
      audio_jobs_(std::move(audio_jobs)),
      tts_(std::move(tts)),
      asr_(std::move(asr)),
      images_(std::move(images)),
      image_jobs_(std::move(image_jobs)),
      options_(std::move(options)) {
  if (options_.max_request_body_bytes == 0 || options_.max_connections == 0) {
    throw std::invalid_argument("HTTP server limits must be positive");
  }
  if (!options_.api_key.empty()) {
    api_key_hash_ = CredentialHash(options_.api_key);
  }
  // In multi-model mode the registry owns all model lifetimes so /admin/eject
  // drops the last shared_ptr reference and frees GPU/UMA memory immediately.
  register_routes();
}

HttpServer::~HttpServer() {
  stop();
  if (listen_fd_ != kInvalidSocket) {
    net::CloseSocket(listen_fd_);
  }
}

void HttpServer::add(const std::string& method, const std::string& path,
                     Handler handler) {
  routes_.emplace_back(std::make_pair(method, path), std::move(handler));
}

void HttpServer::register_routes() {
  if (backend_ == nullptr && registry_ == nullptr) {
    return;
  }
  // ---- OpenAI ----
  add("POST", "/v1/completions", OpenAiCompletions);
  add("POST", "/v1/chat/completions", HandleOpenAiChat);
  add("POST", "/v1/responses", OpenAiResponses);
  add("POST", "/v1/embeddings", HandleOpenAiEmbeddings);

  // ---- Anthropic ----
  add("POST", "/v1/messages", AnthropicMessages);
  add("POST", "/v1/messages/count_tokens", AnthropicCountTokens);

  // ---- llama-server ----
  add("POST", "/v1/rerank", NotImplemented);
  add("POST", "/v1/reranking", HandleOpenAiReranking);
  add("POST", "/rerank", NotImplemented);
  add("POST", "/infill", NotImplemented);
  add("POST", "/completion", LlamaCompletion);
  add("POST", "/apply-template", HandleApplyTemplate);
  add("POST", "/tokenize", LlamaTokenize);
  add("GET", "/props", LlamaProps);
  add("GET", "/slots", LlamaSlots);
  add("GET", "/v1/slots", LlamaSlots);
  add("GET", "/metrics", LlamaMetrics);
  add("GET", "/v1/metrics", LlamaMetrics);

  // ---- sdapi ----
  add("POST", "/sdapi/v1/txt2img", NotImplemented);
  add("POST", "/sdapi/v1/img2img", NotImplemented);
  add("GET", "/sdapi/v1/loras", NotImplemented);
}

bool HttpServer::start(std::string* error) {
  net::EnsureSocketRuntimeStarted();
  if (listen_fd_ != kInvalidSocket || stopped_.load(std::memory_order_acquire)) {
    if (error != nullptr) {
      *error = "HTTP server has already been started or stopped";
    }
    return false;
  }
  sockaddr_storage addr{};
  socklen_t addr_length = 0;
  if (port_ < 0 || port_ > 65535 ||
      !ParseListenAddress(host_, port_, &addr, &addr_length)) {
    if (error != nullptr) {
      *error =
          "host must be an IPv4 or IPv6 address and port must be between "
          "0 and 65535";
    }
    return false;
  }
  platform::IgnoreSocketPipeSignal();
  listen_fd_ = ::socket(addr.ss_family, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    if (error != nullptr)
      *error = "socket() failed";
    return false;
  }
  const int yes = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
  // `::` serves IPv4 clients too. Set it explicitly: the kernel default
  // follows net.ipv6.bindv6only, which differs between hosts.
  const int no = 0;
  if (addr.ss_family == AF_INET6 &&
      ::setsockopt(listen_fd_, IPPROTO_IPV6, IPV6_V6ONLY, reinterpret_cast<const char*>(&no), sizeof(no)) !=
          0) {
    if (error != nullptr)
      *error = "setsockopt(IPV6_V6ONLY) failed";
    net::CloseSocket(listen_fd_);
    listen_fd_ = kInvalidSocket;
    return false;
  }

  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), addr_length) < 0) {
    const int code = net::LastSocketError();
    if (error != nullptr) {
      *error = "bind() failed on " + host_ + ":" + std::to_string(port_) +
               " (error " + std::to_string(code) + ")";
      if (net::IsAddressInUseError(code))
        *error +=
            ": the port is already in use, another server (mbufo?) "
            "listens on it";
    }
    net::CloseSocket(listen_fd_);
    listen_fd_ = kInvalidSocket;
    return false;
  }
  if (::listen(listen_fd_, 16) < 0) {
    if (error != nullptr)
      *error = "listen() failed";
    net::CloseSocket(listen_fd_);
    listen_fd_ = kInvalidSocket;
    return false;
  }
  if (port_ == 0) {
    sockaddr_storage bound{};
    socklen_t length = sizeof(bound);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&bound),
                      &length) != 0) {
      if (error != nullptr) {
        *error = "getsockname() failed";
      }
      net::CloseSocket(listen_fd_);
      listen_fd_ = kInvalidSocket;
      return false;
    }
    port_ = ntohs(bound.ss_family == AF_INET6
                      ? reinterpret_cast<sockaddr_in6&>(bound).sin6_port
                      : reinterpret_cast<sockaddr_in&>(bound).sin_port);
  }
  return true;
}

void HttpServer::run(bool handle_signals) {
  std::optional<ShutdownSignals> signals;
  if (handle_signals) {
    signals.emplace();
  }
  // Poll even without signal handling so device loss is observed while a
  // request worker is blocked writing to a slow client. Nonblocking accept
  // also keeps a vanished connection from wedging this observation loop.
  if (!net::SetNonBlocking(listen_fd_))
    throw std::system_error(errno, std::generic_category(),
                            "configure HTTP listener");
  Logger::Info(
      "server",
      "event=listening address=http://" +
          (host_.find(':') == std::string::npos ? host_ : "[" + host_ + "]") +
          ":" + std::to_string(port_) +
          " auth=" + (options_.api_key.empty() ? "off" : "bearer") +
          " max_connections=" + std::to_string(options_.max_connections) +
          " max_body_bytes=" + std::to_string(options_.max_request_body_bytes));
  while (!stopped_.load(std::memory_order_acquire)) {
    (void)device_lost();
    if (handle_signals) {
      const int signal = shutdown_signal.load(std::memory_order_relaxed);
      if (signal != 0) {
        Logger::Info("server", "event=shutdown_requested signal=" +
                                   std::to_string(signal));
        stop();
        platform::NotifyShutdownHandled();
        break;
      }
    }
    pollfd descriptor{.fd = listen_fd_, .events = POLLIN, .revents = 0};
    const int ready = net::PollSocket(&descriptor, 1, 100);
    if (ready < 0) {
#if defined(_WIN32)
      const int code = net::LastSocketError();
      if (code != WSAEINTR) {
        throw std::system_error(code, std::system_category(),
                                "poll HTTP listener");
      }
#else
      if (errno != EINTR) {
        throw std::system_error(errno, std::generic_category(),
                                "poll HTTP listener");
      }
#endif
    }
    if (ready <= 0)
      continue;
    const net::Socket client_fd = ::accept(listen_fd_, nullptr, nullptr);
    if (client_fd == kInvalidSocket) {
      if (stopped_.load(std::memory_order_acquire)) {
        break;
      }
      continue;
    }
    if (stopped_.load(std::memory_order_acquire)) {
      net::CloseSocket(client_fd);
      break;
    }
    // Accepted sockets inherit the listener's non-blocking mode on Windows
    // (POSIX never inherits O_NONBLOCK); connection workers block in recv.
    (void)net::SetBlocking(client_fd);

    reap_workers();
    // A client that reconnects as soon as it has its answer can be faster than
    // the worker that sent it; requests answered as one batch all do so at
    // once.
    for (int wait = 0; wait < 20 && !stopped_.load(std::memory_order_acquire);
         ++wait) {
      {
        const std::lock_guard<std::mutex> lock(workers_mutex_);
        if (workers_.size() < options_.max_connections)
          break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds{2});
      reap_workers();
    }
    auto worker = std::make_unique<ConnectionWorker>();
    ConnectionWorker* const worker_ptr = worker.get();
    bool overloaded = false;
    {
      const std::lock_guard<std::mutex> lock(workers_mutex_);
      overloaded = stopped_.load(std::memory_order_acquire) ||
                   workers_.size() >= options_.max_connections;
      if (!overloaded) {
        worker_ptr->fd = client_fd;
        worker_ptr->thread = std::jthread([this, worker_ptr, client_fd] {
          handle_connection(client_fd);
          {
            const std::lock_guard<std::mutex> lock(workers_mutex_);
            net::CloseSocket(worker_ptr->fd);
            worker_ptr->fd = kInvalidSocket;
          }
          worker_ptr->done.store(true, std::memory_order_release);
        });
        workers_.push_back(std::move(worker));
      }
    }
    if (overloaded) {
      HttpResponse response =
          Err(503, "Service Unavailable", "connection limit reached",
              "server_error", "overloaded");
      response.headers.emplace_back("Retry-After", "1");
      (void)SendAll(client_fd, BuildResponse(response));
      net::CloseSocket(client_fd);
    }
  }
  reap_workers();
}

void HttpServer::stop() {
  const bool was_stopped = stopped_.exchange(true, std::memory_order_acq_rel);
  if (!was_stopped && listen_fd_ != kInvalidSocket) {
    // Keep the descriptor owned until destruction: run() may still be inside
    // accept(). Closing here allows it to observe a reused descriptor.
    (void)::shutdown(listen_fd_, SHUT_RDWR);
  }

  std::vector<std::unique_ptr<ConnectionWorker>> workers;
  {
    const std::lock_guard<std::mutex> lock(workers_mutex_);
    workers = std::move(workers_);
    for (const auto& worker : workers) {
      if (worker->fd >= 0) {
        (void)::shutdown(worker->fd, SHUT_RDWR);
      }
    }
  }
}

void HttpServer::reap_workers() {
  std::vector<std::unique_ptr<ConnectionWorker>> finished;
  {
    const std::lock_guard<std::mutex> lock(workers_mutex_);
    auto iterator = workers_.begin();
    while (iterator != workers_.end()) {
      if ((*iterator)->done.load(std::memory_order_acquire)) {
        finished.push_back(std::move(*iterator));
        iterator = workers_.erase(iterator);
      } else {
        ++iterator;
      }
    }
  }
}

HttpResponse HttpServer::handle_request(const HttpRequest& req) {
  if (!IsAuthorized(req, api_key_hash_)) {
    auto response = Err(401, "Unauthorized", "missing or invalid API key",
                        "authentication_error", "invalid_api_key");
    response.headers.emplace_back("WWW-Authenticate", "Bearer");
    return response;
  }
  if (req.method == "GET" && req.path == "/admin/npu/status" &&
      npu_registry_ != nullptr) {
    HttpResponse response;
    response.status = 200;
    response.reason = "OK";
    response.headers.emplace_back("Content-Type", "application/json");
    response.body = npu_wire::NpuStatusJson(npu_registry_.get());
    return response;
  }
  const bool is_admin_path =
      admin_ != nullptr &&
      (req.path == "/admin" || req.path.rfind("/admin/", 0) == 0 ||
       (req.method == "GET" && req.path == "/"));
  if (is_admin_path) {
    const bool is_public_ui_or_auth =
        (req.method == "GET" &&
         (req.path == "/" || req.path == "/admin" || req.path == "/admin/" ||
          req.path == "/admin/ui")) ||
        req.path == "/admin/auth/status" || req.path == "/admin/auth/login" ||
        req.path == "/admin/auth/logout";
    if (!is_public_ui_or_auth && admin_ops::IsWebAuthEnabled() &&
        !admin_ops::CheckWebAuth(req)) {
      return Err(401, "Unauthorized", "Web UI authentication required",
                 "authentication_error", "web_auth_required");
    }
    return admin_->Handle(req);
  }
  const bool is_health_probe =
      req.method == "GET" &&
      (req.path == "/health" || req.path == "/v1/health" ||
       req.path == "/healthz" || req.path == "/ready" ||
       req.path == "/v1/ready" || req.path == "/readyz");
  if (!is_health_probe && admin_ops::IsApiAuthEnabled() &&
      !admin_ops::CheckApiAuth(req)) {
    auto response = Err(401, "Unauthorized", "missing or invalid API key",
                        "authentication_error", "invalid_api_key");
    response.headers.emplace_back("WWW-Authenticate", "Bearer");
    return response;
  }
  // `/health` and `/ready` are the native spelling and match llama-server's
  // `/health`. `/healthz` and `/readyz` are aliases so Kubernetes-style probe
  // configuration works unmodified.
  if (req.method == "GET" &&
      (req.path == "/health" || req.path == "/v1/health" ||
       req.path == "/healthz")) {
    if (device_lost())
      return DeviceLost();
    json::Value body = json::Value::object();
    body["status"] = "ok";
    return Ok(body);
  }
  if (req.method == "GET" && (req.path == "/ready" || req.path == "/v1/ready" ||
                              req.path == "/readyz")) {
    if (device_lost())
      return DeviceLost();
    const auto active_backend =
        registry_ != nullptr ? registry_->Default() : backend_;
    const bool ready =
        (active_backend != nullptr && active_backend->ready()) ||
        (video_jobs_ != nullptr && video_jobs_->ready()) ||
        (audio_jobs_ != nullptr && audio_jobs_->ready()) ||
        (tts_ != nullptr && tts_->ready()) ||
        (asr_ != nullptr && asr_->ready()) ||
#ifdef MBUFO_HAVE_D3_NPU
        (d3_ != nullptr && d3_->ready()) ||
#endif
        (images_ != nullptr &&
         images_->warmup_state() == ImageService::WarmupState::kReady);
    if (!ready) {
      if (images_ != nullptr &&
          images_->warmup_state() == ImageService::WarmupState::kFailed)
        return Err(503, "Service Unavailable", images_->warmup_error().c_str(),
                   "server_error", "warmup_failed");
      return Err(503, "Service Unavailable", "model service is not ready",
                 "server_error", "not_ready");
    }
    json::Value body = json::Value::object();
    body["status"] = "ready";
    if (active_backend != nullptr && active_backend->ready()) {
      body["model"] = active_backend->model_id();
    } else if (asr_ != nullptr && asr_->ready()) {
      body["model"] = asr_->model_id();
    } else if (audio_jobs_ != nullptr && audio_jobs_->ready()) {
      body["model"] = audio_jobs_->model_id();
    } else if (tts_ != nullptr && tts_->ready()) {
      body["model"] = tts_->model_id();
    } else if (images_ != nullptr) {
      body["model"] = images_->model_id();
    } else {
      body["model"] = "minimax-h3";
    }
    return Ok(body);
  }
  if (req.method == "GET" &&
      (req.path == "/v1/models" || req.path == "/models")) {
    if (registry_ != nullptr)
      return RegistryModels(*registry_, video_jobs_.get(),
                            audio_jobs_.get(), tts_.get(), asr_.get(),
                            images_.get());
    return ListModels(backend_.get(), video_jobs_.get(), audio_jobs_.get(),
                      tts_.get(), asr_.get(), images_.get());
  }
  if (IsImageJobsApiPath(req.path)) {
    if (image_jobs_ == nullptr || !image_jobs_->ready()) {
      return Err(503, "Service Unavailable",
                 "image job service is not configured", "server_error",
                 "image_service_unavailable");
    }
    return HandleImageJobsApiRequest(req, *image_jobs_);
  }
  if (req.path == "/v1/images/generations" || req.path == "/v1/images/edits") {
    if (images_ != nullptr) {
      return HandleImageApiRequest(req, *images_);
    }
    {
      std::string req_model = RequestedModelName(req);
      if (req_model.empty() && req.body.find("name=\"model\"") != std::string::npos)
        req_model = MultipartModelField(req.body);
      const std::string target_base = ResolveRunningSidecarBase("image_generation", req_model);
      if (!target_base.empty()) {
        return ForwardSidecarRequest(req, target_base,
                                     options_.sidecar_proxy.connect_timeout_ms, 600000L);
      }
      std::string low = req_model;
      for (char& c : low) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
      if (!low.empty() && low.find("flux") == std::string::npos &&
          low.find("z-image") == std::string::npos && low.find("zimage") == std::string::npos) {
        return Err(404, "Not Found", ("image model '" + req_model + "' is not loaded").c_str(),
                   "invalid_request_error", "model_not_found");
      }
      return Err(503, "Service Unavailable",
                 "no matching image model is loaded (Load flux2-klein-4b[-npu] or z-image-turbo[-npu] in /admin)",
                 "server_error", "image_service_unavailable");
    }
    return Err(503, "Service Unavailable", "image service is not configured",
               "server_error", "image_service_unavailable");
  }
  if (req.path == "/v1/audio/speech/stream") {
    if (!tts_ || !tts_->ready())
      return Err(503, "Service Unavailable", "TTS is not configured",
                 "server_error", "tts_service_unavailable");
    return HandleTtsWebSocket(req, *tts_);
  }
  if (req.path == "/v1/realtime") {
    if (!asr_ || !asr_->ready())
      return Err(503, "Service Unavailable", "ASR is not configured",
                 "server_error", "asr_service_unavailable");
    return HandleAsrWebSocket(req, *asr_);
  }
  if (IsAudioApiPath(req.path)) {
    if (audio_jobs_ == nullptr || !audio_jobs_->ready()) {
      return Err(503, "Service Unavailable",
                 "YuE2 audio service is not configured", "server_error",
                 "audio_service_unavailable");
    }
    return HandleAudioApiRequest(req, *audio_jobs_);
  }
  if (IsVideoApiPath(req.path)) {
    if (video_jobs_ == nullptr || !video_jobs_->ready()) {
      return Err(503, "Service Unavailable",
                 "MiniMax H3 video service is not configured", "server_error",
                 "video_service_unavailable");
    }
    return HandleVideoApiRequest(req, *video_jobs_);
  }
  if (req.path == npu::SystemOnePath()) {
#ifdef MBUFO_HAVE_D3_NPU
    if (d3_ != nullptr && d3_->ready()) {
      if (req.method != "POST")
        return Err(405, "Method Not Allowed", "POST required", "invalid_request_error",
                   "method_not_allowed");
      json::Value body;
      const auto D3Detail = [](const std::string& m) {
        json::Value e = json::Value::object();
        e["detail"] = m;
        HttpResponse r;
        r.status = 422;
        r.reason = "Unprocessable Entity";
        r.body = e.dump();
        r.headers.emplace_back("Content-Type", "application/json");
        return r;
      };
      try {
        body = json::parse(req.body);
      } catch (const std::exception&) {
        return D3Detail("invalid JSON body");
      }
      json::Value out;
      std::string message;
      if (!d3_->Decide(body, &out, &message))
        return D3Detail(message);
      HttpResponse ok;
      ok.status = 200;
      ok.reason = "OK";
      ok.body = out.dump();
      ok.headers.emplace_back("Content-Type", "application/json");
      return ok;
    }
#endif
    if (options_.sidecar_proxy.enabled &&
        !options_.sidecar_proxy.decide_base_url.empty()) {
      return ForwardSidecarRequest(req, options_.sidecar_proxy.decide_base_url,
                                   options_.sidecar_proxy.connect_timeout_ms,
                                   options_.sidecar_proxy.request_timeout_ms);
    }
    return Err(503, "Service Unavailable",
               "D3 decide sidecar is not configured", "server_error",
               "decide_service_unavailable");
  }
  if (IsAudioTtsApiPath(req.path)) {
    if (tts_ != nullptr && tts_->ready()) {
      return HandleAudioTtsApiRequest(req, *tts_);
    }
    {
      std::string m = RequestedModelName(req);
      const std::string t = ResolveRunningSidecarBase("tts", m);
      // Voice-clone synthesis on the NPU runs for minutes, far past the 120 s
      // proxy default; match the image-generation sidecar route (600 s).
      if (!t.empty())
        return ForwardSidecarRequest(req, t, options_.sidecar_proxy.connect_timeout_ms,
                                     600000L);
    }
    if (options_.sidecar_proxy.enabled &&
        !options_.sidecar_proxy.tts_base_url.empty()) {
      return ForwardSidecarRequest(req, options_.sidecar_proxy.tts_base_url,
                                   options_.sidecar_proxy.connect_timeout_ms, 600000L);
    }
    return Err(503, "Service Unavailable",
               "Qwen3-TTS audio service is not configured", "server_error",
               "tts_service_unavailable");
  }
  if (IsAudioAsrApiPath(req.path)) {
    if (asr_ != nullptr && asr_->ready()) {
      return HandleAudioAsrApiRequest(req, *asr_);
    }
    {
      std::string m = RequestedModelName(req);
      if (m.empty() && req.body.find("name=\"model\"") != std::string::npos)
        m = MultipartModelField(req.body);
      const std::string t = ResolveRunningSidecarBase("asr", m);
      if (!t.empty())
        return ForwardSidecarRequest(req, t, options_.sidecar_proxy.connect_timeout_ms,
                                     options_.sidecar_proxy.request_timeout_ms);
    }
    if (options_.sidecar_proxy.enabled &&
        !options_.sidecar_proxy.asr_base_url.empty()) {
      return ForwardSidecarRequest(req, options_.sidecar_proxy.asr_base_url,
                                   options_.sidecar_proxy.connect_timeout_ms,
                                   options_.sidecar_proxy.request_timeout_ms);
    }
    return Err(503, "Service Unavailable",
               "Qwen3-ASR service is not configured", "server_error",
               "asr_service_unavailable");
  }
  if (req.path == "/v1/ocr") {
    if (req.method != "POST")
      return Err(405, "Method Not Allowed", "POST required", "invalid_request_error", "method_not_allowed");
    json::Value body;
    try { body = json::parse(req.body); } catch (const std::exception& e) {
      return Err(400, "Bad Request", e.what(), "invalid_request_error", "parse_error");
    }
    if (!body.is_object())
      return Err(400, "Bad Request", "request body must be an object", "invalid_request_error", "invalid_request");
    std::string img_spec = body.member_str("image", body.member_str("image_url", ""));
    if (img_spec.empty())
      return Err(400, "Bad Request", "'image' is required", "invalid_request_error", "missing_image");
    std::vector<std::uint8_t> img_bytes;
    std::string lerr;
    if (!NpuVisionService::LoadImageSpec(img_spec, &img_bytes, &lerr))
      return Err(400, "Bad Request", lerr.c_str(), "invalid_request_error", "invalid_image");
    json::Value out;
    std::string used, rerr;
    if (!GlobalNpuVisionService().RunOcr(body.member_str("model"), img_bytes,
                                         body.member_str("prompt"), &used, &out, &rerr)) {
      return Err(503, "Service Unavailable", rerr.c_str(), "server_error", "ocr_unavailable");
    }
    return Ok(out);
  }
  if (req.path == "/v1/vision") {
    if (req.method != "POST")
      return Err(405, "Method Not Allowed", "POST required", "invalid_request_error", "method_not_allowed");
    json::Value body;
    try { body = json::parse(req.body); } catch (const std::exception& e) {
      return Err(400, "Bad Request", e.what(), "invalid_request_error", "parse_error");
    }
    if (!body.is_object())
      return Err(400, "Bad Request", "request body must be an object", "invalid_request_error", "invalid_request");
    std::string img_spec = body.member_str("image", body.member_str("image_url", ""));
    if (img_spec.empty())
      return Err(400, "Bad Request", "'image' is required", "invalid_request_error", "missing_image");
    std::vector<std::uint8_t> img_bytes;
    std::string lerr;
    if (!NpuVisionService::LoadImageSpec(img_spec, &img_bytes, &lerr))
      return Err(400, "Bad Request", lerr.c_str(), "invalid_request_error", "invalid_image");
    std::string reply, used, rerr;
    std::size_t p_tok = 0, c_tok = 0;
    NpuVisionRequestOptions vopt;
    vopt.max_tokens = body.member_size("max_tokens", 512);
    if (const auto* cv = body.find("cache"); cv && cv->is_bool())
      vopt.use_cache = cv->as_bool(true);
    std::string reasoning_text;
    vopt.reasoning_text = &reasoning_text;
    vopt.is_cancelled = req.is_cancelled;
    ReasoningApplied reasoning_applied;
    // This endpoint returns an answer about an image; thinking is opt-in.
    if (auto bad = ParseNpuVisionControls(body, body.member_str("model"),
                                          ReasoningOptions{.enabled = false},
                                          &vopt, &reasoning_applied))
      return *bad;
    NpuVisionTelemetry tel;
    if (!GlobalNpuVisionService().RunVisionChatWithOptions(
            body.member_str("model"), img_bytes, body.member_str("prompt"),
            vopt, &used, &reply, &p_tok, &c_tok, &tel, &rerr)) {
      return Err(503, "Service Unavailable", rerr.c_str(), "server_error", "vision_unavailable");
    }
    json::Value out = json::Value::object();
    out["model"] = used;
    out["text"] = std::move(reply);
    if (!reasoning_text.empty())
      out["reasoning_content"] = std::move(reasoning_text);
    out["finish_reason"] = tel.hit_token_limit ? "length" : "stop";
    json::Value metadata = json::Value::object();
    metadata["reasoning_applied"] = ReasoningAppliedJson(reasoning_applied);
    out["metadata"] = std::move(metadata);
    json::Value usage = json::Value::object();
    usage["prompt_tokens"] = static_cast<std::uint64_t>(p_tok);
    usage["completion_tokens"] = static_cast<std::uint64_t>(c_tok);
    usage["total_tokens"] = static_cast<std::uint64_t>(p_tok + c_tok);
    out["usage"] = std::move(usage);
    json::Value cache_info = json::Value::object();
    cache_info["hit"] = tel.cache_hit;
    cache_info["kind"] = tel.cache_kind;
    cache_info["cached_prefix_tokens"] = static_cast<std::uint64_t>(tel.cached_prefix_tokens);
    cache_info["kv_format"] = tel.kv_format;
    out["cache"] = std::move(cache_info);
    json::Value timings = json::Value::object();
    timings["vision_ms"] = tel.vision_ms;
    timings["cache_restore_ms"] = tel.cache_restore_ms;
    timings["prefill_ms"] = tel.prefill_ms;
    timings["decode_ms"] = tel.decode_ms;
    timings["npu_ms"] = tel.npu_ms;
    out["timings"] = std::move(timings);
    return Ok(out);
  }
  if (req.method == "POST" && req.path == "/v1/embeddings") {
    const std::string req_model = RequestedModelName(req);
    if (!req_model.empty() && GlobalNpuVisionService().IsLoaded(req_model)) {
      json::Value body;
      try { body = json::parse(req.body); } catch (const std::exception& e) {
        return Err(400, "Bad Request", e.what(), "invalid_request_error", "parse_error");
      }
      std::string img_spec = body.member_str("image", "");
      if (img_spec.empty()) {
        const auto* inp = body.find("input");
        if (inp != nullptr && inp->is_string()) img_spec = inp->str();
        else if (inp != nullptr && inp->is_array() && !inp->items().empty() && inp->items()[0].is_string())
          img_spec = inp->items()[0].str();
      }
      if (img_spec.empty())
        return Err(400, "Bad Request", "'input' or 'image' is required", "invalid_request_error", "missing_image");
      std::vector<std::uint8_t> img_bytes;
      std::string lerr, used, rerr;
      if (!NpuVisionService::LoadImageSpec(img_spec, &img_bytes, &lerr))
        return Err(400, "Bad Request", lerr.c_str(), "invalid_request_error", "invalid_image");
      std::vector<float> emb;
      if (!GlobalNpuVisionService().RunVisionEmbed(req_model, img_bytes, &used, &emb, &rerr))
        return Err(400, "Bad Request", rerr.c_str(), "invalid_request_error", "vision_embed_failed");
      json::Value vals = json::Value::array();
      for (float v : emb) vals.push_back(json::Value(static_cast<double>(v)));
      json::Value item = json::Value::object();
      item["object"] = "embedding";
      item["index"] = 0;
      item["embedding"] = std::move(vals);
      json::Value data = json::Value::array();
      data.push_back(std::move(item));
      json::Value out = json::Value::object();
      out["object"] = "list";
      out["model"] = used;
      out["data"] = std::move(data);
      json::Value usage = json::Value::object();
      usage["prompt_tokens"] = 0;
      usage["total_tokens"] = 0;
      out["usage"] = std::move(usage);
      return Ok(out);
    }
  }
  if (req.method == "POST" && req.path == "/v1/chat/completions") {
    const std::string req_model = RequestedModelName(req);
    if (!req_model.empty() && GlobalNpuVisionService().IsLoaded(req_model)) {
      json::Value body;
      try { body = json::parse(req.body); } catch (const std::exception& e) {
        return Err(400, "Bad Request", e.what(), "invalid_request_error", "parse_error");
      }
      std::string prompt;
      std::string img_spec;
      if (const auto* msgs = body.find("messages"); msgs != nullptr && msgs->is_array()) {
        for (const auto& msg : msgs->items()) {
          if (!msg.is_object()) continue;
          const auto* content = msg.find("content");
          if (content == nullptr) continue;
          if (content->is_string()) {
            if (msg.member_str("role") == "user") prompt = content->str();
          } else if (content->is_array()) {
            std::string acc_text;
            for (const auto& part : content->items()) {
              if (!part.is_object()) continue;
              const std::string pt = part.member_str("type");
              if (pt == "text") {
                if (!acc_text.empty()) acc_text.push_back(' ');
                acc_text += part.member_str("text");
              } else if (pt == "image_url") {
                if (const auto* iu = part.find("image_url"); iu != nullptr) {
                  if (iu->is_string()) img_spec = iu->str();
                  else if (iu->is_object()) img_spec = iu->member_str("url");
                }
              } else if (pt == "image") {
                img_spec = part.member_str("image", part.member_str("url"));
              }
            }
            if (msg.member_str("role") == "user" && !acc_text.empty()) prompt = acc_text;
          }
        }
      }
      if (img_spec.empty())
        return Err(400, "Bad Request", "image_url or image is required for NPU vision model", "invalid_request_error", "missing_image");
      std::vector<std::uint8_t> img_bytes;
      std::string lerr, used, reply, rerr;
      if (!NpuVisionService::LoadImageSpec(img_spec, &img_bytes, &lerr))
        return Err(400, "Bad Request", lerr.c_str(), "invalid_request_error", "invalid_image");
      std::size_t p_tok = 0, c_tok = 0;
      const std::size_t max_tok = body.member_size("max_completion_tokens", body.member_size("max_tokens", 512));
      const bool stream = body.find("stream") != nullptr && body.find("stream")->is_bool() && body.find("stream")->as_bool();
      const auto now_s = static_cast<std::uint64_t>(Now());
      NpuVisionRequestOptions chat_opt;
      chat_opt.max_tokens = max_tok;
      chat_opt.is_cancelled = req.is_cancelled;
      ReasoningApplied reasoning_applied;
      if (auto bad = ParseNpuVisionControls(body, req_model, ReasoningOptions{},
                                            &chat_opt, &reasoning_applied))
        return *bad;
      if (stream) {
        struct NpuVisionSseSink final : public TextGenerationBackend::ITokenSink {
          NpuVisionSseSink(const HttpResponse::BodyWriter& w, std::string m)
              : writer(w), model(std::move(m)) {}
          const HttpResponse::BodyWriter& writer;
          std::string model;
          bool first{true};
          bool OnPiece(const TokenPiece& piece) override {
            json::Value chunk = json::Value::object();
            chunk["id"] = "chatcmpl-npu-vision";
            chunk["object"] = "chat.completion.chunk";
            chunk["created"] = static_cast<std::uint64_t>(Now());
            chunk["model"] = model;
            json::Value delta = json::Value::object();
            if (first) {
              delta["role"] = "assistant";
              first = false;
            }
            delta["content"] = std::string(piece.text);
            json::Value ch = json::Value::object();
            ch["index"] = 0;
            ch["delta"] = std::move(delta);
            json::Value choices = json::Value::array();
            choices.push_back(std::move(ch));
            chunk["choices"] = std::move(choices);
            return writer("data: " + chunk.dump() + "\n\n");
          }
        };
        HttpResponse resp;
        resp.status = 200;
        resp.reason = "OK";
        resp.headers.emplace_back("Content-Type", "text/event-stream");
        struct NpuVisionReasoningSseSink final
            : public TextGenerationBackend::ITokenSink {
          NpuVisionReasoningSseSink(const HttpResponse::BodyWriter& w,
                                    std::string m)
              : writer(w), model(std::move(m)) {}
          const HttpResponse::BodyWriter& writer;
          std::string model;
          bool OnPiece(const TokenPiece& piece) override {
            json::Value chunk = json::Value::object();
            chunk["id"] = "chatcmpl-npu-vision";
            chunk["object"] = "chat.completion.chunk";
            chunk["created"] = static_cast<std::uint64_t>(Now());
            chunk["model"] = model;
            json::Value delta = json::Value::object();
            delta["reasoning_content"] = std::string(piece.text);
            json::Value ch = json::Value::object();
            ch["index"] = 0;
            ch["delta"] = std::move(delta);
            json::Value choices = json::Value::array();
            choices.push_back(std::move(ch));
            chunk["choices"] = std::move(choices);
            return writer("data: " + chunk.dump() + "\n\n");
          }
        };
        const json::Value* stream_options = body.find("stream_options");
        const json::Value* usage_option =
            stream_options != nullptr && stream_options->is_object()
                ? stream_options->find("include_usage")
                : nullptr;
        const bool include_usage = usage_option != nullptr &&
                                   usage_option->is_bool() &&
                                   usage_option->as_bool();
        resp.streaming_body = [req_model, img_bytes = std::move(img_bytes),
                               prompt, chat_opt, include_usage,
                               now_s](const HttpResponse::BodyWriter& writer) {
          NpuVisionSseSink sink(writer, req_model);
          NpuVisionReasoningSseSink reasoning_sink(writer, req_model);
          NpuVisionRequestOptions opt = chat_opt;
          opt.token_sink = &sink;
          opt.reasoning_sink = &reasoning_sink;
          std::string used2, reply2, rerr2;
          std::size_t pt2 = 0, ct2 = 0;
          NpuVisionTelemetry tel2;
          const bool ok = GlobalNpuVisionService().RunVisionChatWithOptions(
              req_model, img_bytes, prompt, opt, &used2, &reply2, &pt2, &ct2,
              &tel2, &rerr2);
          json::Value chunk = json::Value::object();
          chunk["id"] = "chatcmpl-npu-vision";
          chunk["object"] = "chat.completion.chunk";
          chunk["created"] = now_s;
          chunk["model"] = used2.empty() ? req_model : used2;
          json::Value ch = json::Value::object();
          ch["index"] = 0;
          ch["delta"] = json::Value::object();
          ch["finish_reason"] = !ok                    ? "error"
                                : tel2.hit_token_limit ? "length"
                                                       : "stop";
          json::Value choices = json::Value::array();
          choices.push_back(std::move(ch));
          chunk["choices"] = std::move(choices);
          (void)writer("data: " + chunk.dump() + "\n\n");
          if (include_usage && ok) {
            json::Value usage = json::Value::object();
            usage["prompt_tokens"] = static_cast<std::uint64_t>(pt2);
            usage["completion_tokens"] = static_cast<std::uint64_t>(ct2);
            usage["total_tokens"] = static_cast<std::uint64_t>(pt2 + ct2);
            chunk["choices"] = json::Value::array();
            chunk["usage"] = std::move(usage);
            (void)writer("data: " + chunk.dump() + "\n\n");
          }
          (void)writer("data: [DONE]\n\n");
        };
        return resp;
      }
      std::string reasoning_text;
      chat_opt.reasoning_text = &reasoning_text;
      NpuVisionTelemetry tel;
      if (!GlobalNpuVisionService().RunVisionChatWithOptions(
              req_model, img_bytes, prompt, chat_opt, &used, &reply, &p_tok,
              &c_tok, &tel, &rerr)) {
        return Err(500, "Internal Server Error", rerr.c_str(), "server_error", "vision_failed");
      }
      json::Value out = json::Value::object();
      out["id"] = "chatcmpl-npu-vision";
      out["object"] = "chat.completion";
      out["created"] = now_s;
      out["model"] = used;
      json::Value msg_obj = json::Value::object();
      msg_obj["role"] = "assistant";
      msg_obj["content"] = std::move(reply);
      if (!reasoning_text.empty())
        msg_obj["reasoning_content"] = std::move(reasoning_text);
      json::Value ch = json::Value::object();
      ch["index"] = 0;
      ch["message"] = std::move(msg_obj);
      ch["finish_reason"] = tel.hit_token_limit ? "length" : "stop";
      json::Value choices = json::Value::array();
      choices.push_back(std::move(ch));
      out["choices"] = std::move(choices);
      json::Value metadata = json::Value::object();
      metadata["reasoning_applied"] = ReasoningAppliedJson(reasoning_applied);
      out["metadata"] = std::move(metadata);
      json::Value usage = json::Value::object();
      usage["prompt_tokens"] = static_cast<std::uint64_t>(p_tok);
      usage["completion_tokens"] = static_cast<std::uint64_t>(c_tok);
      usage["total_tokens"] = static_cast<std::uint64_t>(p_tok + c_tok);
      out["usage"] = std::move(usage);
      return Ok(out);
    }
  }
  for (const auto& entry : routes_) {
    if (entry.first.first == req.method && entry.first.second == req.path) {
      if (req.method == "POST" && device_lost())
        return DeviceLost();
      if (registry_ != nullptr) {
        const std::string requested = RequestedModelName(req);
        auto target = registry_->Resolve(requested);
        if (target == nullptr) {
          if (requested.empty())
            return Err(503, "Service Unavailable", "no model is loaded",
                       "server_error", "no_model_loaded");
          return Err(404, "Not Found",
                     ("model '" + requested +
                      "' is not served by this process").c_str(),
                     "invalid_request_error", "model_not_found");
        }
        return entry.second(req, *target);
      }
      return entry.second(req, *backend_);
    }
  }
  return Err(404, "Not Found", "no route for this path",
             "invalid_request_error", "not_found");
}

bool HttpServer::device_lost() {
  const bool lost =
      (backend_ != nullptr && backend_->device_lost()) ||
      (registry_ != nullptr && registry_->AnyDeviceLost());
  if (!lost)
    return false;
  if (options_.on_device_lost &&
      !device_lost_reported_.exchange(true, std::memory_order_acq_rel)) {
    try {
      options_.on_device_lost();
    } catch (const std::exception& error) {
      Logger::Error("server", "event=device_lost_hook_failed reason=" +
                                  std::string(error.what()));
    }
  }
  return true;
}

void HttpServer::handle_connection(int client_fd) {
  (void)net::SetSocketTimeouts(client_fd, 120'000);

  const auto start_time = std::chrono::steady_clock::now();
  HttpRequest req;
  req.image_budget_bytes =
      RequestImageBudgetBytes(options_.max_request_body_bytes);
  static std::atomic<std::uint64_t> next_request{0};
  if (auto peer = PeerAddress(client_fd); !peer.empty())
    req.client_id = std::move(peer);
  req.request_id = "r" + std::to_string(next_request.fetch_add(1) + 1);
  // Set for routes `--trace` records; `traced_stream` collects the body bytes
  // a streaming reply delivered.
  bool traced = false;
  std::string traced_stream;
  bool response_started = false;
  bool http11 = false;
  int response_status = 0;
  const auto elapsed_ms = [&] {
    return std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - start_time)
        .count();
  };
  // A failure after a stream started keeps the bytes it already delivered.
  const auto trace_failure = [&](const HttpResponse& error) {
    if (traced)
      TraceResponse(
          req.request_id, response_started ? response_status : error.status,
          response_started ? "stream_error" : "failed", response_started,
          response_started ? traced_stream : error.body);
  };
  // Generation submitted on this thread, by the handler or by a stream body
  // that defers it, names this request in its trace record.
  const Trace::RequestScope trace_scope(req.request_id);
  try {
    bool ok = false;
    bool payload_too_large = false;
    {
      std::string buffer;
      if (ReadUntil(buffer, client_fd, "\r\n\r\n")) {
        // ReadUntil over-reads: `buffer` holds the headers, the blank line, and
        // possibly some body bytes already. Split at the blank line and carry
        // the over-read body bytes forward so we only read the remainder from
        // the socket.
        const auto delim_pos = buffer.find("\r\n\r\n");
        const std::string headers = buffer.substr(0, delim_pos);
        std::string body = buffer.substr(delim_pos + 4);

        const auto eol = headers.find("\r\n");
        const std::string line =
            (eol == std::string::npos) ? headers : headers.substr(0, eol);
        std::istringstream ls(line);
        std::string target;
        std::string version;
        std::string extra;
        ls >> req.method >> target >> version;
        http11 = version == "HTTP/1.1";
        bool valid_headers = !req.method.empty() && target.starts_with('/') &&
                             (version == "HTTP/1.0" || version == "HTTP/1.1") &&
                             !(ls >> extra);
        const auto qpos = target.find('?');
        if (qpos != std::string::npos) {
          req.query = target.substr(qpos + 1);
          req.path = target.substr(0, qpos);
        } else {
          req.path = target;
        }

        std::size_t cursor =
            eol == std::string::npos ? headers.size() : eol + 2;
        while (cursor < headers.size()) {
          const std::size_t next = headers.find("\r\n", cursor);
          const std::size_t line_end =
              next == std::string::npos ? headers.size() : next;
          const std::string_view header_line(headers.data() + cursor,
                                             line_end - cursor);
          const std::size_t colon = header_line.find(':');
          // RFC 9112 5.1: reject whitespace before the colon and obsolete
          // line folding instead of storing a name no lookup would match.
          const auto token = [](char c) {
            return std::isalnum(static_cast<unsigned char>(c)) != 0 ||
                   std::string_view("!#$%&'*+-.^_`|~").find(c) !=
                       std::string_view::npos;
          };
          if (colon != std::string_view::npos && colon > 0 &&
              std::ranges::all_of(header_line.substr(0, colon), token)) {
            std::string name(header_line.substr(0, colon));
            std::string_view raw_value = header_line.substr(colon + 1);
            while (!raw_value.empty() &&
                   std::isspace(
                       static_cast<unsigned char>(raw_value.front())) != 0) {
              raw_value.remove_prefix(1);
            }
            while (!raw_value.empty() &&
                   std::isspace(static_cast<unsigned char>(raw_value.back())) !=
                       0) {
              raw_value.remove_suffix(1);
            }
            req.headers.emplace_back(std::move(name), std::string(raw_value));
          } else {
            valid_headers = false;
          }
          if (next == std::string::npos) {
            break;
          }
          cursor = next + 2;
        }

        const auto parsed_length = ParseContentLength(req);
        const std::size_t content_length = parsed_length.value_or(0);
        const std::size_t remaining =
            content_length > body.size() ? content_length - body.size() : 0;
        if (!valid_headers || !parsed_length.has_value()) {
          ok = false;
        } else if (content_length > options_.max_request_body_bytes) {
          payload_too_large = true;
        } else if (content_length > 0) {
          if (remaining > 0) {
            // A HTTP/1.0 request's expectation is ignored (RFC 9110 10.1.1).
            ok = (!http11 || !ExpectsContinue(req) ||
                  SendAll(client_fd, "HTTP/1.1 100 Continue\r\n\r\n")) &&
                 ReadN(body, client_fd, remaining);
          } else {
            ok = true;
          }
          if (body.size() > content_length) {
            body.resize(content_length);
          }
        } else {
          ok = true;
          if (!IsWebSocketUpgrade(req))
            body.clear();
        }
        if (ok) {
          req.body = std::move(body);
          req.is_cancelled = [client_fd] {
            return IsPeerDisconnected(client_fd);
          };
        }
      }
    }

    // Successful health/metrics, load-estimate and video status polling stay quiet at
    // the default level. Under --log-level=debug they become visible, because
    // "is anything actually arriving?" is the first question an operator asks
    // when a client reports a hang.
    const bool log_request =
        (req.method == "POST" && req.path != "/admin/estimate") ||
        req.method == "DELETE" ||
        req.path == "/v1/models" || req.path.ends_with("/content") ||
        req.path == "/v1/realtime" || req.path == "/v1/audio/speech/stream";
    const LogLevel request_level =
        log_request ? LogLevel::kInfo : LogLevel::kDebug;
    // The tier check subsumes the method test: receipt lines are kInfo for
    // the methods above and kDebug otherwise, so a quiet tier that discards
    // the line also skips the concatenation that would build it.
    if (ok && Logger::Enabled(request_level)) {
      Logger::Log(request_level, "http",
                  "request=" + req.request_id + " event=received method=" +
                      req.method + " path=" + req.path +
                      " body_bytes=" + std::to_string(req.body.size()));
    }

    HttpResponse resp;
    if (payload_too_large) {
      resp = Err(413, "Payload Too Large", "request body is too large",
                 "invalid_request_error", "payload_too_large");
    } else if (!ok) {
      resp = Err(400, "Bad Request", "malformed request",
                 "invalid_request_error", "bad_request");
    } else if (req.method == "OPTIONS") {
      resp = {.status = 204, .reason = "No Content"};
    } else {
      // A client without the API key cannot write into the trace.
      traced = Trace::Enabled() && IsTracedRoute(req) &&
               IsAuthorized(req, api_key_hash_) &&
               (!admin_ops::IsApiAuthEnabled() || admin_ops::CheckApiAuth(req));
      if (traced) {
        TraceRequest(req);
      }
      resp = handle_request(req);
    }

    resp.headers.emplace_back("X-Request-ID", req.request_id);
    response_status = resp.status;
    bool connected = true;
    if (resp.websocket) {
      response_started = true;
      connected = SendAll(client_fd, BuildResponseHead(resp, std::nullopt));
      if (connected) {
        WebSocket socket(client_fd, std::move(req.body));
        resp.websocket(socket);
      }
    } else if (resp.streaming_body) {
      const bool chunked = http11 && !HasHeader(resp, "content-length");
      if (chunked)
        resp.headers.emplace_back("Transfer-Encoding", "chunked");
      const auto head = BuildResponseHead(resp, std::nullopt);
      if (!resp.defer_stream_headers) {
        response_started = true;
        connected = SendAll(client_fd, head);
      }
      if (connected) {
        std::mutex write_mutex;
        std::condition_variable_any write_cv;
        auto last_write = std::chrono::steady_clock::now();
        const auto send_body = [&](std::string_view chunk) {
          const std::lock_guard lock(write_mutex);
          if (!connected)
            return false;
          if (!response_started) {
            response_started = true;
            connected = chunked ? SendChunk(client_fd, chunk, head)
                                : SendAll(client_fd, head + std::string(chunk));
            write_cv.notify_all();
          } else {
            connected = chunked ? SendChunk(client_fd, chunk)
                                : SendAll(client_fd, chunk);
          }
          if (connected && !chunk.empty()) {
            last_write = std::chrono::steady_clock::now();
            if (traced)
              traced_stream.append(chunk);
          }
          return connected;
        };
        std::jthread heartbeat;
        if (IsEventStream(resp) &&
            options_.sse_heartbeat_interval.count() > 0) {
          heartbeat = std::jthread([&](std::stop_token stop) {
            std::unique_lock lock(write_mutex);
            write_cv.wait(lock, stop,
                          [&] { return response_started || !connected; });
            while (!stop.stop_requested() && connected) {
              const auto deadline =
                  last_write + options_.sse_heartbeat_interval;
              // Stop-aware waiting cannot miss a stop requested just before
              // sleeping. Ordinary writes only move the deadline; they need
              // not wake a second thread for every generated token.
              write_cv.wait_until(lock, stop, deadline,
                                  [&] { return !connected; });
              if (!stop.stop_requested() && connected &&
                  std::chrono::steady_clock::now() >=
                      last_write + options_.sse_heartbeat_interval) {
                // SSE comments carry bytes without changing the API event
                // stream.
                connected = chunked ? SendChunk(client_fd, ": ping\n\n")
                                    : SendAll(client_fd, ": ping\n\n");
                last_write = std::chrono::steady_clock::now();
                if (traced && connected)
                  traced_stream.append(": ping\n\n");
              }
            }
          });
        }
        resp.streaming_body(send_body);
        heartbeat.request_stop();
        if (heartbeat.joinable())
          heartbeat.join();
        // An SSE error is a complete protocol response. A failed raw PCM
        // stream must remain incomplete, or it looks like valid shorter audio.
        if (connected && response_started && chunked &&
            (!resp.stream_log || resp.stream_log->error_code.empty() ||
             resp.stream_log->error_event_sent))
          connected = SendAll(client_fd, "0\r\n\r\n");
      }
    } else {
      const auto payload = BuildResponse(resp);
      response_started = true;
      connected = SendAll(client_fd, payload);
    }
    std::string outcome = connected ? "completed" : "disconnected";
    if (resp.stream_log) {
      resp.log_details = resp.stream_log->details;
      if (!resp.stream_log->error_code.empty()) {
        outcome = "stream_error";
        resp.log_details += " error_code=" + resp.stream_log->error_code;
      }
    }
    if (resp.status >= 400) {
      try {
        const auto body = json::parse(resp.body);
        if (const auto* error = body.find("error"))
          resp.log_details += " error_code=" + error->member_str("code");
      } catch (const std::exception&) {
        // The status remains useful for an endpoint returning a non-JSON error.
      }
    }
    if (Logger::Enabled(request_level) || resp.status >= 400 || !connected) {
      Logger::LogRequest(req.request_id, req.method, req.path, resp.status,
                         elapsed_ms(), resp.log_details, outcome,
                         request_level);
    }
    if (traced) {
      const bool stream = static_cast<bool>(resp.streaming_body);
      TraceResponse(req.request_id, resp.status, outcome, stream,
                    stream ? traced_stream : resp.body);
    }
  } catch (const TextGenerationError& exception) {
    const auto duration_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();
    const char* reason = "Service Unavailable";
    if (exception.http_status() == 408) {
      reason = "Request Timeout";
    } else if (exception.http_status() == 429) {
      reason = "Too Many Requests";
    }
    HttpResponse resp = Err(exception.http_status(), reason, exception.what(),
                            "server_error", exception.stable_code());
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    if (exception.retryable()) {
      resp.headers.emplace_back("Retry-After", "1");
    }
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms,
                       std::string("error_code=") + exception.stable_code(),
                       response_started ? "stream_error" : "failed");
    trace_failure(resp);
    if (!response_started)
      (void)SendAll(client_fd, BuildResponse(resp));
  } catch (const std::exception& e) {
    const auto duration_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();
    const char* message = *e.what() ? e.what() : "generation failed";
    // Retain the cause in logs alongside the client's stable code.
    Logger::Error("http", "request=" + req.request_id +
                              " event=server_exception reason=" + message);
    HttpResponse resp = Err(500, "Internal Server Error", message,
                            "internal_error", "server_exception");
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms, "error_code=server_exception",
                       response_started ? "stream_error" : "failed");
    trace_failure(resp);
    if (!response_started)
      (void)SendAll(client_fd, BuildResponse(resp));
  } catch (...) {
    const auto duration_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - start_time)
                                 .count();
    HttpResponse resp =
        Err(500, "Internal Server Error", "unknown server error",
            "internal_error", "server_exception");
    resp.headers.emplace_back("X-Request-ID", req.request_id);
    Logger::LogRequest(req.request_id, req.method, req.path,
                       response_started ? response_status : resp.status,
                       duration_ms, "error_code=server_exception",
                       response_started ? "stream_error" : "failed");
    trace_failure(resp);
    if (!response_started)
      (void)SendAll(client_fd, BuildResponse(resp));
  }
  // Act on a loss found by this request now, not at the next health probe.
  (void)device_lost();
}

}  // namespace mbufo::server
