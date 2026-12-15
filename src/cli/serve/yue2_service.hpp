#ifndef MBUFO_SERVER_YUE2_SERVICE_HPP_
#define MBUFO_SERVER_YUE2_SERVICE_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "src/models/yue2/config.hpp"
#include "src/models/yue2/protocol.hpp"

namespace mbufo::server {

struct Yue2Request {
  std::string prompt;
  std::string lyrics;
  std::string score;
  bool plan_only{false};
  models::yue2::Planning planning{models::yue2::Planning::kFull};
  std::optional<float> guidance;
  std::optional<std::uint64_t> seed;
  std::optional<int> steps;
  std::optional<double> duration_seconds;
  models::yue2::Sampling abc;
  models::yue2::Sampling semantic;
};

struct Yue2Result {
  std::uint32_t sample_rate{0};
  std::uint32_t channels{2};
  std::vector<float> samples;
  std::string score;
  std::string score_format;
  bool truncated{false};
  std::uint64_t seed{0};
  std::string telemetry_json;
};

struct Yue2ServiceOptions {
  std::filesystem::path model_root;
  std::filesystem::path vae_root;
  bool use_npu{false};
};

class Yue2Service {
public:
  explicit Yue2Service(Yue2ServiceOptions options);
  ~Yue2Service();

  Yue2Service(const Yue2Service&) = delete;
  Yue2Service& operator=(const Yue2Service&) = delete;

  [[nodiscard]] bool ready() const noexcept;
  [[nodiscard]] const std::string& initialization_error() const noexcept;
  [[nodiscard]] std::string model_id() const;
  [[nodiscard]] std::uint32_t sample_rate() const;
  /// The loaded model's generation defaults (sampling + ODE steps), so
  /// job runners can fill unset request fields exactly like the CLI.
  [[nodiscard]] models::yue2::GenerationDefaults generation_defaults() const;

  /// Synchronous generation (one request at a time). `is_cancelled`, when
  /// set, aborts between stages/steps. On failure returns false and sets
  /// `error`.
  [[nodiscard]] bool Generate(
      const Yue2Request& request, const std::function<bool()>& is_cancelled,
      const std::function<bool(std::string_view, std::uint64_t, std::uint64_t)>&
          progress,
      Yue2Result* result, std::string* error);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_YUE2_SERVICE_HPP_
