#pragma once
// Qwen3-TTS (Base, speaker-embedding clone mode) on our NPU engine: text projection, 28-layer talker, 5-layer code
// predictor and the speech-tokenizer vocoder all on the XDNA2 NPU. The ECAPA speaker encoder still runs on HIP.
#include <string>

#include "src/cli/serve/tts_service.hpp"

namespace mbufo::server {

[[nodiscard]] TtsServiceOptions::Runner MakeQwenTtsNpuRunner(const std::string& model_root, std::string* error);

}  // namespace mbufo::server
