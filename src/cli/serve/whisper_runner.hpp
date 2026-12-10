#pragma once
// Whisper-V3-Turbo transcription on our own NPU engine (NpuWhisperEncoder + WhisperDecoderCpu), exposed as the
// AsrService runner so POST /v1/audio/transcriptions is answered in-process instead of by the flm sidecar.
#include <string>

#include "src/cli/serve/asr_service.hpp"

namespace mbufo::server {

/// ggml_path: whisper.cpp ggml-large-v3-turbo.bin. Returns an empty function (and *error) when the NPU engine or the
/// weights cannot be opened.
[[nodiscard]] AsrServiceOptions::Runner MakeWhisperNpuRunner(const std::string& ggml_path, std::string* error);

}  // namespace mbufo::server
