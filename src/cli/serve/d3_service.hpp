#pragma once
// D3 "System One" decision service on our own NPU engine (replaces the flm sidecar).
//   POST /v1/systemone  {"questions": {id: {type: choice|noul, criteria, instructions}}, "state": any}
//   -> {"model", "answers": {id: {type, choice, probabilities | noul}}, "usage"}
#include <memory>
#include <string>

#include "src/core/json.hpp"

namespace mbufo::server {

class D3Service {
 public:
  /// dir: HF checkpoint dir (d3-lite). quant: "q8" (default) or "q4".
  D3Service(const std::string& dir, const std::string& model_id, const std::string& quant);
  ~D3Service();
  [[nodiscard]] bool ready() const noexcept { return ready_; }
  [[nodiscard]] const std::string& initialization_error() const noexcept { return error_; }
  [[nodiscard]] const std::string& model_id() const noexcept { return model_id_; }

  /// Returns false with *message for a bad request (HTTP 422). May be called
  /// from several threads: requests that wait at the same time run as one NPU
  /// batch.
  [[nodiscard]] bool Decide(const json::Value& body, json::Value* out, std::string* message);

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
  std::string model_id_, error_;
  bool ready_{false};
};

}  // namespace mbufo::server
