#pragma once
// Qwen3-ASR-1.7B fully on our NPU engine: audio tower (NpuAsrEncoder) + 28-layer thinker (Qwen3NpuDecoder, resident
// Q8 weights, full-vocabulary LM head). Used as the AsrService runner in place of the HIP runtime.
#include <string>

#include "src/cli/serve/asr_service.hpp"

namespace mbufo::server {

[[nodiscard]] AsrServiceOptions::Runner MakeQwenAsrNpuRunner(const std::string& model_root, std::string* error);

/// Same service, thinker on the device-resident decoder engine (device KV cache, overlay ops, device argmax).
[[nodiscard]] AsrServiceOptions::Runner MakeQwenAsrNpuResidentRunner(const std::string& model_root, std::string* error);

}  // namespace mbufo::server
