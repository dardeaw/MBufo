#include "src/cli/serve/audio_api.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cctype>
#include <fstream>
#include <initializer_list>
#include <limits>
#include <optional>
#include <ranges>
#include <string>
#include <utility>

#include "src/core/json.hpp"
#include "src/models/yue2/protocol.hpp"

namespace mbufo::server {
namespace {

constexpr std::string_view kGenerationsPath = "/v1/audio/generations";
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

json::Value SnapshotValue(const AudioJobSnapshot& snapshot) {
  json::Value root = json::Value::object();
  root["id"] = snapshot.id;
  root["object"] = "audio.generation";
  root["schema"] = std::string(kAudioApiSchema);
  root["created_at"] = static_cast<long long>(snapshot.created_at);
  root["status"] = std::string(ToString(snapshot.status));
  root["progress"] = snapshot.progress;
  root["model"] = snapshot.model;
  root["output_format"] = snapshot.output_format;
  root["plan_only"] = snapshot.plan_only;
  if (!snapshot.stage.empty()) {
    root["stage"] = snapshot.stage;
  }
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
                              const AudioJobSnapshot& snapshot) {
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

std::string_view TrimAscii(std::string_view value) {
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.front())) != 0) {
    value.remove_prefix(1);
  }
  while (!value.empty() &&
         std::isspace(static_cast<unsigned char>(value.back())) != 0) {
    value.remove_suffix(1);
  }
  return value;
}

bool EqualCaseInsensitive(std::string_view left, std::string_view right) {
  if (left.size() != right.size()) {
    return false;
  }
  for (std::size_t index = 0; index < left.size(); ++index) {
    if (std::tolower(static_cast<unsigned char>(left[index])) !=
        std::tolower(static_cast<unsigned char>(right[index]))) {
      return false;
    }
  }
  return true;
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

bool ParseSampling(const json::Value* value, models::yue2::Sampling* out,
                   std::string* error) {
  if (value == nullptr) {
    return true;
  }
  if (!value->is_object() ||
      !HasOnlyMembers(*value, {"temperature", "top_p", "top_k",
                               "repetition_penalty", "penalty_window",
                               "min_tokens", "max_tokens"})) {
    *error = "sampling must be an object with only supported fields";
    return false;
  }
  const auto number = [value](std::string_view key, float* slot) {
    const json::Value* member = value->find(std::string(key));
    if (member == nullptr) {
      return true;
    }
    if (!member->is_number()) {
      return false;
    }
    *slot = static_cast<float>(member->as_double(0.0));
    return true;
  };
  const auto count = [value](std::string_view key, std::uint32_t* slot) {
    const json::Value* member = value->find(std::string(key));
    if (member == nullptr) {
      return true;
    }
    const auto parsed = JsonUnsigned(member);
    if (!parsed.has_value() ||
        *parsed > std::numeric_limits<std::uint32_t>::max()) {
      return false;
    }
    *slot = static_cast<std::uint32_t>(*parsed);
    return true;
  };
  if (!number("temperature", &out->temperature) ||
      !number("top_p", &out->top_p) ||
      !number("repetition_penalty", &out->repetition_penalty) ||
      !count("top_k", &out->top_k) ||
      !count("penalty_window", &out->penalty_window) ||
      !count("min_tokens", &out->min_tokens) ||
      !count("max_tokens", &out->max_tokens)) {
    *error = "sampling fields have invalid types";
    return false;
  }
  return models::yue2::ValidateSampling(*out, error);
}

HttpResponse CreateGeneration(const HttpRequest& request,
                              AudioJobService& service) {
  const std::string content_type = request.header("content-type");
  if (!content_type.empty() &&
      !EqualCaseInsensitive(
          TrimAscii(content_type.substr(0, content_type.find(';'))),
          "application/json")) {
    return Error(415, "Unsupported Media Type",
                 "audio generation requests must use application/json",
                 "unsupported_media_type");
  }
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
  if (!HasOnlyMembers(body,
                      {"model", "prompt", "lyrics", "score", "plan_only",
                       "planning", "guidance", "seed", "steps",
                       "duration_seconds", "sampling", "output_format"})) {
    return Error(400, "Bad Request",
                 "request contains an unsupported audio generation field",
                 "unsupported_field");
  }
  const json::Value* model_value = body.find("model");
  const json::Value* prompt_value = body.find("prompt");
  if (model_value == nullptr || !model_value->is_string() ||
      prompt_value == nullptr || !prompt_value->is_string()) {
    return Error(400, "Bad Request",
                 "'model' and 'prompt' must be strings",
                 "invalid_parameter_type");
  }

  AudioJobRequest job_request;
  job_request.model = model_value->str();
  job_request.prompt = prompt_value->str();
  job_request.lyrics = body.member_str("lyrics");
  job_request.score = body.member_str("score");
  if ((body.find("lyrics") != nullptr && !body.find("lyrics")->is_string()) ||
      (body.find("score") != nullptr && !body.find("score")->is_string())) {
    return Error(400, "Bad Request", "'lyrics' and 'score' must be strings",
                 "invalid_parameter_type");
  }
  if (body.member_str("output_format", "wav") != "wav") {
    return Error(400, "Bad Request", "only 'wav' output is supported",
                 "invalid_output_format");
  }
  if (const json::Value* value = body.find("plan_only")) {
    if (!value->is_bool()) {
      return Error(400, "Bad Request", "'plan_only' must be a boolean",
                   "invalid_parameter_type");
    }
    job_request.plan_only = value->as_bool(false);
  }
  if (const json::Value* value = body.find("planning")) {
    if (!value->is_string()) {
      return Error(400, "Bad Request", "'planning' must be a string",
                   "invalid_parameter_type");
    }
    const auto planning = models::yue2::ParsePlanning(value->str());
    if (!planning.has_value()) {
      return Error(400, "Bad Request",
                   "'planning' must be one of 'off', 'melody', 'full'",
                   "invalid_planning");
    }
    job_request.planning = *planning;
  }
  if (const json::Value* value = body.find("seed")) {
    const auto seed = JsonUnsigned(value);
    if (!seed.has_value()) {
      return Error(400, "Bad Request",
                   "'seed' must be a non-negative exact integer",
                   "invalid_seed");
    }
    job_request.seed = *seed;
  }
  if (const json::Value* value = body.find("steps")) {
    const auto steps = JsonUnsigned(value);
    if (!steps.has_value() ||
        *steps > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      return Error(400, "Bad Request", "'steps' must be a positive integer",
                   "invalid_steps");
    }
    job_request.steps = static_cast<int>(*steps);
  }
  if (const json::Value* value = body.find("guidance")) {
    if (!value->is_number()) {
      return Error(400, "Bad Request", "'guidance' must be a number",
                   "invalid_guidance");
    }
    job_request.guidance =
        static_cast<float>(value->as_double(0.0));
  }
  if (const json::Value* value = body.find("duration_seconds")) {
    if (!value->is_number()) {
      return Error(400, "Bad Request",
                   "'duration_seconds' must be a number",
                   "invalid_duration_seconds");
    }
    job_request.duration_seconds = value->as_double(0.0);
  }
  if (const json::Value* value = body.find("sampling")) {
    if (!value->is_object() ||
        !HasOnlyMembers(*value, {"abc", "semantic"})) {
      return Error(400, "Bad Request",
                   "'sampling' must contain only 'abc' and 'semantic'",
                   "invalid_sampling");
    }
    std::string sampling_error;
    if (!ParseSampling(value->find("abc"), &job_request.abc,
                       &sampling_error) ||
        !ParseSampling(value->find("semantic"), &job_request.semantic,
                       &sampling_error)) {
      return Error(400, "Bad Request", sampling_error, "invalid_sampling");
    }
  }

  const AudioJobCreateResult created = service.Create(job_request);
  if (created.result == AudioJobResult::kQueueFull) {
    HttpResponse response =
        Error(429, "Too Many Requests", created.error, "audio_queue_full");
    response.headers.emplace_back("Retry-After", "1");
    return response;
  }
  if (created.result != AudioJobResult::kOk || !created.job.has_value()) {
    const int status = created.result == AudioJobResult::kIoError ? 503 : 400;
    return Error(
        status, status == 503 ? "Service Unavailable" : "Bad Request",
        created.error,
        status == 503 ? "audio_service_unavailable"
                      : "invalid_audio_request");
  }
  HttpResponse response = SnapshotResponse(202, "Accepted", *created.job);
  response.headers.emplace_back("Location",
                                "/v1/audio/generations/" + created.job->id);
  return response;
}

HttpResponse LookupGeneration(std::string_view id, AudioJobService& service) {
  const AudioJobLookupResult lookup = service.Get(id);
  if (lookup.result != AudioJobResult::kOk || !lookup.job.has_value()) {
    return Error(404, "Not Found", "audio job not found", "audio_not_found");
  }
  return SnapshotResponse(200, "OK", *lookup.job);
}

struct ByteRange {
  std::uint64_t first{0};
  std::uint64_t last{0};
};

bool ParseUnsigned(std::string_view text, std::uint64_t* result) {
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
    if (!ParseUnsigned(last_text, &suffix) || suffix == 0) {
      return std::nullopt;
    }
    suffix = std::min(suffix, bytes);
    return ByteRange{.first = bytes - suffix, .last = bytes - 1};
  }
  std::uint64_t first = 0;
  if (!ParseUnsigned(first_text, &first) || first >= bytes) {
    return std::nullopt;
  }
  std::uint64_t last = bytes - 1;
  if (!last_text.empty() &&
      (!ParseUnsigned(last_text, &last) || last < first)) {
    return std::nullopt;
  }
  return ByteRange{.first = first, .last = std::min(last, bytes - 1)};
}

HttpResponse GenerationContent(std::string_view id, const HttpRequest& request,
                               AudioJobService& service) {
  const AudioJobContentResult result = service.Content(id);
  if (result.result == AudioJobResult::kNotFound) {
    return Error(404, "Not Found", "audio job not found", "audio_not_found");
  }
  if (result.result == AudioJobResult::kNotReady) {
    return Error(409, "Conflict", "audio content is not ready",
                 "audio_not_ready");
  }
  if (result.result != AudioJobResult::kOk || !result.content.has_value()) {
    return Error(503, "Service Unavailable", "audio content is unavailable",
                 "audio_content_unavailable");
  }

  const AudioJobContent& content = *result.content;
  if (result.score.has_value()) {
    return {
        .status = 200,
        .reason = "OK",
        .body = *result.score,
        .headers =
            {
                {"Content-Type", content.media_type},
                {"Content-Disposition",
                 "attachment; filename=\"" + std::string(id) + ".txt\""},
            },
        .streaming_body = {},
    };
  }

  const std::string range_header = request.header("range");
  ByteRange range{
      .first = 0,
      .last = content.bytes == 0 ? 0 : content.bytes - 1,
  };
  bool partial = false;
  if (!range_header.empty()) {
    const auto parsed = ParseRange(range_header, content.bytes);
    if (!parsed.has_value()) {
      HttpResponse response = Error(416, "Range Not Satisfiable",
                                    "invalid byte range", "invalid_range");
      response.headers.emplace_back("Content-Range",
                                    "bytes */" +
                                        std::to_string(content.bytes));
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
    return Error(503, "Service Unavailable", "audio content is too large",
                 "audio_content_unavailable");
  }
  std::ifstream input(content.path, std::ios::binary);
  input.seekg(static_cast<std::streamoff>(range.first));
  std::string body(static_cast<std::size_t>(count), '\0');
  input.read(body.data(), static_cast<std::streamsize>(count));
  if (!input && input.gcount() != static_cast<std::streamsize>(count)) {
    return Error(503, "Service Unavailable", "audio content is unavailable",
                 "audio_content_unavailable");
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
               "attachment; filename=\"" + std::string(id) + ".wav\""},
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

HttpResponse DeleteGeneration(std::string_view id, AudioJobService& service) {
  const AudioJobLookupResult deleted = service.Delete(id);
  if (deleted.result != AudioJobResult::kOk || !deleted.job.has_value()) {
    return Error(404, "Not Found", "audio job not found", "audio_not_found");
  }
  json::Value root = json::Value::object();
  root["id"] = deleted.job->id;
  root["object"] = "audio.generation.deleted";
  root["deleted"] = true;
  return {
      .status = 200,
      .reason = "OK",
      .body = root.dump(),
      .headers = {},
      .streaming_body = {},
  };
}

std::optional<std::pair<std::string_view, bool>> ParseGenerationPath(
    std::string_view path) {
  constexpr std::string_view prefix = "/v1/audio/generations/";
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

bool IsAudioApiPath(std::string_view path) noexcept {
  return path == kGenerationsPath ||
         path.starts_with("/v1/audio/generations/");
}

HttpResponse HandleAudioApiRequest(const HttpRequest& request,
                                   AudioJobService& service) {
  if (request.path == kGenerationsPath) {
    if (request.method == "POST") {
      return CreateGeneration(request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }

  const auto parsed = ParseGenerationPath(request.path);
  if (!parsed.has_value()) {
    return Error(404, "Not Found", "audio job not found", "audio_not_found");
  }
  const auto [id, content] = *parsed;
  if (content) {
    if (request.method == "GET") {
      return GenerationContent(id, request, service);
    }
    return Error(405, "Method Not Allowed", "method is not allowed",
                 "method_not_allowed");
  }
  if (request.method == "GET") {
    return LookupGeneration(id, service);
  }
  if (request.method == "DELETE") {
    return DeleteGeneration(id, service);
  }
  return Error(405, "Method Not Allowed", "method is not allowed",
               "method_not_allowed");
}

}  // namespace mbufo::server
