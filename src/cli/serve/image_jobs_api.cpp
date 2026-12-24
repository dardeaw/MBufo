#include "src/cli/serve/image_jobs_api.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <ranges>
#include <string>
#include <utility>

#include "src/core/json.hpp"

namespace mbufo::server {
namespace {

constexpr std::string_view kJobsPath = "/v1/images/jobs";
constexpr double kMaximumExactJsonInteger = 9007199254740991.0;

HttpResponse Error(int status, std::string reason, std::string message,
                   std::string code) {
  json::Value root = json::Value::object();
  json::Value error = json::Value::object();
  error["message"] = std::move(message);
  error["type"] = "invalid_request_error";
  error["code"] = std::move(code);
  root["error"] = std::move(error);
  return {
      .status = status,
      .reason = std::move(reason),
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

json::Value SnapshotValue(const ImageJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["id"] = snapshot.id;
  root["object"] = "image.generation";
  root["schema"] = std::string(kImageJobsApiSchema);
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["model"] = snapshot.model;
  if (snapshot.completed_at > 0) {
    root["completed_at"] = static_cast<long long>(snapshot.completed_at);
  } else {
    root["completed_at"] = json::Value();
  }
  if (snapshot.expires_at > 0) {
    root["expires_at"] = static_cast<long long>(snapshot.expires_at);
  } else {
    root["expires_at"] = json::Value();
  }
  if (snapshot.error_code.empty()) {
    root["error"] = json::Value();
  } else {
    json::Value error = json::Value::object();
    error["code"] = snapshot.error_code;
    error["message"] = snapshot.error_message;
    root["error"] = std::move(error);
  }
  return root;
}

HttpResponse SnapshotResponse(int status, std::string reason,
                              const ImageJobSnapshot& snapshot) {
  return {
      .status = status,
      .reason = std::move(reason),
      .body = SnapshotValue(snapshot).dump(),
      .headers = {},
      .streaming_body = {},
      .log_details = "job=" + snapshot.id +
                     " state=" + std::string(ToString(snapshot.status)) +
                     " model=" + snapshot.model,
  };
}

bool HasOnlyMembers(const json::Value& value,
                    std::initializer_list<std::string_view> allowed) {
  return std::ranges::all_of(value.members(), [&](const auto& member) {
    return std::ranges::find(allowed, member.first) != allowed.end();
  });
}

std::optional<std::uint64_t> JsonUnsigned(const json::Value* value) {
  if (value == nullptr || !value->is_number()) {
    return std::nullopt;
  }
  const double number = value->as_double(-1.0);
  if (!std::isfinite(number) || number < 0.0 ||
      number > kMaximumExactJsonInteger || std::floor(number) != number) {
    return std::nullopt;
  }
  return static_cast<std::uint64_t>(number);
}

bool ParseSize(const std::string& text, int* width, int* height) {
  const std::size_t sep = text.find('x');
  if (sep == std::string::npos || sep == 0 || sep + 1 >= text.size()) {
    return false;
  }
  std::uint64_t w = 0, h = 0;
  const auto parse = [](std::string_view s, std::uint64_t* out) {
    const char* begin = s.data();
    const char* end = begin + s.size();
    const auto result = std::from_chars(begin, end, *out);
    return result.ec == std::errc() && result.ptr == end;
  };
  if (!parse(std::string_view(text).substr(0, sep), &w) ||
      !parse(std::string_view(text).substr(sep + 1), &h)) {
    return false;
  }
  if (w == 0 || h == 0 || w > 8192 || h > 8192) {
    return false;
  }
  *width = static_cast<int>(w);
  *height = static_cast<int>(h);
  return true;
}

HttpResponse CreateJob(const HttpRequest& request, ImageJobService& service) {
  json::Value body;
  try {
    body = json::parse(request.body);
  } catch (const std::exception&) {
    return Error(400, "Bad Request", "request body must be valid JSON",
                 "parse_error");
  }
  if (!body.is_object()) {
    return Error(400, "Bad Request", "request body must be a JSON object",
                 "invalid_body");
  }
  if (!HasOnlyMembers(body, {"model", "prompt", "size", "steps",
                             "num_inference_steps", "seed"})) {
    return Error(400, "Bad Request",
                 "request contains an unsupported image job field",
                 "unsupported_field");
  }
  const json::Value* model_value = body.find("model");
  const json::Value* prompt_value = body.find("prompt");
  if (model_value == nullptr || !model_value->is_string() ||
      prompt_value == nullptr || !prompt_value->is_string()) {
    return Error(400, "Bad Request", "'model' and 'prompt' must be strings",
                 "invalid_parameter_type");
  }

  ImageJobRequest job_request;
  job_request.model = model_value->str();
  job_request.prompt = prompt_value->str();
  const std::string size = body.member_str("size", "auto");
  if (size != "auto" &&
      !ParseSize(size, &job_request.width, &job_request.height)) {
    return Error(400, "Bad Request",
                 "'size' must be auto or WIDTHxHEIGHT with positive sides",
                 "invalid_size");
  }
  if (const json::Value* value = body.find("seed")) {
    const auto seed = JsonUnsigned(value);
    if (!seed.has_value()) {
      return Error(400, "Bad Request",
                   "'seed' must be a non-negative exact integer",
                   "invalid_seed");
    }
    job_request.seed = *seed;
    job_request.has_seed = true;
  }
  const json::Value* steps_value = body.find("steps");
  if (steps_value == nullptr) {
    steps_value = body.find("num_inference_steps");
  }
  if (steps_value != nullptr) {
    const auto steps = JsonUnsigned(steps_value);
    if (!steps.has_value() || *steps > 100) {
      return Error(400, "Bad Request", "'steps' must be an integer in [0, 100]",
                   "invalid_steps");
    }
    job_request.steps = static_cast<int>(*steps);
  }

  const ImageJobCreateOutcome created = service.Create(job_request);
  if (created.result == ImageJobResult::kQueueFull) {
    HttpResponse response =
        Error(429, "Too Many Requests", created.error, "image_queue_full");
    response.headers.emplace_back("Retry-After", "1");
    return response;
  }
  if (created.result != ImageJobResult::kOk || !created.job.has_value()) {
    const int status = created.result == ImageJobResult::kIoError ? 503 : 400;
    return Error(
        status, status == 503 ? "Service Unavailable" : "Bad Request",
        created.error,
        status == 503 ? "image_service_unavailable" : "invalid_image_request");
  }
  HttpResponse response = SnapshotResponse(202, "Accepted", *created.job);
  response.headers.emplace_back("Location",
                                "/v1/images/jobs/" + created.job->id);
  return response;
}

HttpResponse LookupJob(std::string_view id, ImageJobService& service) {
  const ImageJobLookupOutcome lookup = service.Get(id);
  if (lookup.result != ImageJobResult::kOk || !lookup.job.has_value()) {
    return Error(404, "Not Found", "image job not found", "image_not_found");
  }
  return SnapshotResponse(200, "OK", *lookup.job);
}

struct ByteRange {
  std::uint64_t first{0};
  std::uint64_t last{0};
};

bool ParseUnsignedPart(std::string_view text, std::uint64_t* result) {
  if (text.empty() || result == nullptr) {
    return false;
  }
  const char* begin = text.data();
  const char* end = begin + text.size();
  const auto parsed = std::from_chars(begin, end, *result);
  return parsed.ec == std::errc() && parsed.ptr == end;
}

std::optional<ByteRange> ParseRange(std::string_view header,
                                    std::uint64_t bytes) {
  if (!header.starts_with("bytes=") || bytes == 0) {
    return std::nullopt;
  }
  const std::string_view value = header.substr(6);
  if (value.find(',') != std::string_view::npos) {
    return std::nullopt;
  }
  const std::size_t dash = value.find('-');
  if (dash == std::string_view::npos) {
    return std::nullopt;
  }
  const std::string_view first_text = value.substr(0, dash);
  const std::string_view last_text = value.substr(dash + 1);
  if (first_text.empty()) {
    std::uint64_t suffix = 0;
    if (!ParseUnsignedPart(last_text, &suffix) || suffix == 0) {
      return std::nullopt;
    }
    suffix = std::min(suffix, bytes);
    return ByteRange{.first = bytes - suffix, .last = bytes - 1};
  }
  std::uint64_t first = 0;
  if (!ParseUnsignedPart(first_text, &first) || first >= bytes) {
    return std::nullopt;
  }
  std::uint64_t last = bytes - 1;
  if (!last_text.empty() &&
      (!ParseUnsignedPart(last_text, &last) || last < first)) {
    return std::nullopt;
  }
  return ByteRange{.first = first, .last = std::min(last, bytes - 1)};
}

HttpResponse JobContent(std::string_view id, const HttpRequest& request,
                        ImageJobService& service) {
  const ImageJobContentOutcome result = service.Content(id);
  if (result.result == ImageJobResult::kNotFound) {
    return Error(404, "Not Found", "image job not found", "image_not_found");
  }
  if (result.result == ImageJobResult::kNotReady) {
    return Error(409, "Conflict", "image content is not ready",
                 "image_not_ready");
  }
  if (result.result != ImageJobResult::kOk || !result.content.has_value()) {
    return Error(503, "Service Unavailable", "image content is unavailable",
                 "image_content_unavailable");
  }
  const ImageJobContent& content = *result.content;
  const std::string range_header = request.header("range");
  ByteRange range{.first = 0,
                  .last = content.bytes == 0 ? 0 : content.bytes - 1};
  bool partial = false;
  if (!range_header.empty()) {
    const auto parsed = ParseRange(range_header, content.bytes);
    if (!parsed.has_value()) {
      HttpResponse response = Error(416, "Range Not Satisfiable",
                                    "invalid byte range", "invalid_range");
      response.headers.emplace_back("Content-Range",
                                    "bytes */" + std::to_string(content.bytes));
      response.headers.emplace_back("Accept-Ranges", "bytes");
      return response;
    }
    range = *parsed;
    partial = true;
  }
  const std::uint64_t count =
      content.bytes == 0 ? 0 : range.last - range.first + 1;
  if (count >
      static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max())) {
    return Error(503, "Service Unavailable", "image content is too large",
                 "image_content_unavailable");
  }
  std::ifstream input(content.path, std::ios::binary);
  input.seekg(static_cast<std::streamoff>(range.first));
  std::string body(static_cast<std::size_t>(count), '\0');
  input.read(body.data(), static_cast<std::streamsize>(count));
  if (!input && input.gcount() != static_cast<std::streamsize>(count)) {
    return Error(503, "Service Unavailable", "image content is unavailable",
                 "image_content_unavailable");
  }
  HttpResponse response{
      .status = partial ? 206 : 200,
      .reason = partial ? "Partial Content" : "OK",
      .body = std::move(body),
      .headers =
          {
              {"Content-Type", content.media_type},
              {"Accept-Ranges", "bytes"},
              {"Content-Disposition",
               "attachment; filename=\"" + std::string(id) + ".png\""},
          },
      .streaming_body = {},
  };
  if (partial) {
    response.headers.emplace_back("Content-Range",
                                  "bytes " + std::to_string(range.first) + "-" +
                                      std::to_string(range.last) + "/" +
                                      std::to_string(content.bytes));
  }
  return response;
}

HttpResponse DeleteJob(std::string_view id, ImageJobService& service) {
  const ImageJobLookupOutcome deleted = service.Delete(id);
  if (deleted.result != ImageJobResult::kOk || !deleted.job.has_value()) {
    return Error(404, "Not Found", "image job not found", "image_not_found");
  }
  json::Value root = json::Value::object();
  root["id"] = deleted.job->id;
  root["object"] = "image.generation.deleted";
  root["deleted"] = true;
  return {
      .status = 200,
      .reason = "OK",
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

std::optional<std::pair<std::string_view, bool>> ParseJobPath(
    std::string_view path) {
  constexpr std::string_view prefix = "/v1/images/jobs/";
  if (!path.starts_with(prefix)) {
    return std::nullopt;
  }
  std::string_view remainder = path.substr(prefix.size());
  bool content = false;
  constexpr std::string_view kContentSuffix = "/content";
  if (remainder.ends_with(kContentSuffix)) {
    remainder.remove_suffix(kContentSuffix.size());
    content = true;
  }
  if (remainder.empty() || remainder.find('/') != std::string_view::npos) {
    return std::nullopt;
  }
  return std::pair{remainder, content};
}

}  // namespace

bool IsImageJobsApiPath(std::string_view path) noexcept {
  return path == kJobsPath || path.starts_with("/v1/images/jobs/");
}

HttpResponse HandleImageJobsApiRequest(const HttpRequest& request,
                                       ImageJobService& service) {
  if (request.path == kJobsPath) {
    if (request.method == "POST") {
      return CreateJob(request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  const auto parsed = ParseJobPath(request.path);
  if (!parsed.has_value()) {
    return Error(404, "Not Found", "image job not found", "image_not_found");
  }
  const auto [id, content] = *parsed;
  if (content) {
    if (request.method == "GET") {
      return JobContent(id, request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (request.method == "GET") {
    return LookupJob(id, service);
  }
  if (request.method == "DELETE") {
    return DeleteJob(id, service);
  }
  return Error(405, "Method Not Allowed", "method is not allowed",
               "method_not_allowed");
}

}  // namespace mbufo::server
