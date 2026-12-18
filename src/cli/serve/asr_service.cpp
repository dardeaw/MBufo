#include "src/cli/serve/asr_service.hpp"

#include <optional>
#include <utility>

#include "src/core/cancellable_gate.hpp"
#include "src/models/qwen3_asr/config.hpp"
#include "src/models/qwen3_asr/hip/transcription_runtime.hpp"
#ifdef MBUFO_HAVE_D3_NPU
#include <cstdlib>
#include <cstring>

#include "src/cli/serve/qwen_asr_npu_runner.hpp"
#endif

#ifdef MBUFO_ENABLE_NPU
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>

#include "src/core/compute/npu/npu_asr_encoder.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#endif

namespace mbufo::server {

#ifdef MBUFO_ENABLE_NPU
namespace {
// Opt-in: MBUFO_ASR_ENCODER=npu runs the Qwen3-ASR audio tower on the XDNA2 NPU
// (frees the GPU; measured ~12x slower than the HIP encoder on 18 s of audio, so
// it is not the default). If the NPU is unavailable or an encode fails the
// runtime falls back to the HIP encoder.
void RegisterNpuAsrEncoder() {
  static std::once_flag once;
  std::call_once(once, [] {
    const char* selected = std::getenv("MBUFO_ASR_ENCODER");
    if (selected == nullptr || std::strcmp(selected, "npu") != 0)
      return;
    models::qwen3_asr::hip::SetExternalAudioEncoderFactory(
        [](const std::string& model_root, std::string* error)
            -> models::qwen3_asr::hip::ExternalAudioEncoder {
          auto engine = core::npu::graph::SharedQuantEngine(error);
          if (engine == nullptr)
            return {};
          auto encoder = std::make_shared<core::npu::NpuAsrEncoder>();
          core::npu::NpuAsrEncoder::Config config;
          config.model_dir = model_root;
          config.device_linear = false;  // measured faster than the device path
          if (!encoder->Init(config, std::move(engine), error))
            return {};
          auto mutex = std::make_shared<std::mutex>();
          return [encoder, mutex](std::span<const float> log_mel,
                                  std::size_t frames,
                                  std::vector<float>* embeddings,
                                  std::size_t* tokens, std::string* err) {
            const std::lock_guard lock(*mutex);
            return encoder->Encode(log_mel, frames, embeddings, tokens, nullptr,
                                   err);
          };
        });
  });
}
}  // namespace
#endif

struct AsrService::Impl {
  explicit Impl(AsrServiceOptions supplied) : options(std::move(supplied)) {
    if (options.validate_model) {
      const std::optional<models::qwen3_asr::ModelConfig> config =
          models::qwen3_asr::LoadModelConfigFromPath(
              options.model_root.string());
      if (!config.has_value() ||
          !models::qwen3_asr::IsSupportedModelConfig(*config)) {
        initialization_error =
            "Qwen3-ASR service requires the supported 1.7B model";
        return;
      }
    }
    if (options.model_id.empty()) {
      options.model_id = "qwen3-asr-1.7b";
    }
    const char* backend_env = std::getenv("MBUFO_ASR_BACKEND");
    const std::string backend = !options.backend.empty()
                                    ? options.backend
                                    : (backend_env != nullptr ? backend_env : "");
    if (!backend.empty() && backend != "npu" && backend != "gpu") {
      initialization_error = "invalid ASR backend (expected gpu or npu): " + backend;
      return;
    }
#if defined(ENGINE_ENABLE_HIP)
    const bool want_npu = (backend == "npu");
#else
    if (backend == "gpu") {
      initialization_error =
          "GPU backend requested for ASR, but this binary was built without HIP";
      return;
    }
    const bool want_npu = (backend.empty() || backend == "npu");
#endif
#ifdef MBUFO_HAVE_D3_NPU
    if (!options.runner && want_npu) {
      options.runner = MakeQwenAsrNpuRunner(options.model_root.string(), &initialization_error);
      if (!options.runner) return;
    }
#else
    if (want_npu) {
      initialization_error =
          "NPU backend requested for ASR, but NPU support is not compiled in";
      return;
    }
#endif
    if (!options.runner) {
#ifdef MBUFO_ENABLE_NPU
      RegisterNpuAsrEncoder();
#endif
      native_runtime = models::qwen3_asr::hip::TranscriptionHipRuntime::Create(
          options.model_root.string(), options.native_context_tokens,
          &initialization_error);
      if (native_runtime == nullptr) {
        return;
      }
      options.runner =
          [this](const models::qwen3_asr::TranscriptionRequest& request,
                 const models::qwen3_asr::CancellationCheck& is_cancelled,
                 models::qwen3_asr::TranscriptionResult* result,
                 std::string* error) {
            return native_runtime->Transcribe(request, is_cancelled, result,
                                              error);
          };
    }
    ready = true;
  }

  AsrServiceOptions options;
  std::unique_ptr<models::qwen3_asr::hip::TranscriptionHipRuntime>
      native_runtime;
  std::string initialization_error;
  core::CancellableGate transcription_gate;
  bool ready{false};
};

AsrService::AsrService(AsrServiceOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}

AsrService::~AsrService() = default;

bool AsrService::ready() const noexcept {
  return impl_->ready;
}

std::string AsrService::initialization_error() const {
  return impl_->initialization_error;
}

std::string AsrService::model_id() const {
  return impl_->options.model_id;
}

std::string AsrService::backend_name() const {
  return "native-hip";
}

bool AsrService::Transcribe(
    const models::qwen3_asr::TranscriptionRequest& request,
    const models::qwen3_asr::CancellationCheck& is_cancelled,
    models::qwen3_asr::TranscriptionResult* result, std::string* error) {
  if (!impl_->ready) {
    if (error != nullptr) {
      *error = impl_->initialization_error;
    }
    return false;
  }
  // Native inference manages admission per chunk, allowing other requests'
  // frontend work to proceed while the GPU is occupied.
  if (impl_->native_runtime)
    return impl_->options.runner(request, is_cancelled, result, error);
  auto lease = impl_->transcription_gate.Acquire(is_cancelled, error);
  if (!lease) {
    if (result)
      *result = {};
    return false;
  }
  return impl_->options.runner(request, is_cancelled, result, error);
}

}  // namespace mbufo::server
