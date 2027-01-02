#pragma once
// Cohere Transcribe 2 Nano on the NPU (encoder) and the CPU (decoder), exposed
// as the AsrService runner behind POST /v1/audio/transcriptions.
#include <string>

#include "src/cli/serve/asr_service.hpp"

namespace mbufo::server {

/// `model_dir`: the official checkpoint directory (model.safetensors and
/// tokenizer.json). Returns an empty function (and *error) when the NPU engine
/// or the weights cannot be opened.
/// `reference` runs the same graph in fp32 on the host, for quality checks.
[[nodiscard]] AsrServiceOptions::Runner MakeCohereAsrNpuRunner(
    const std::string& model_dir, bool reference, std::string* error);

}  // namespace mbufo::server