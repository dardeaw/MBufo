#pragma once
// Image-generation backend abstraction. ImageService (image_api.*) owns request
// parsing, the gate and PNG/base64 output; a backend turns one
// qwen_image_21::Request into one Result. Backends:
//   gpu : the in-process HIP model (Qwen-Image-2.1). Z-Image / FLUX on the GPU
//   are served by the diffusers sidecar the
//         admin launches, so they have no in-process GPU backend here.
//   npu : the XDNA2 pipeline (text encoder -> DiT steps -> VAE decode, every
//   GEMM/conv on the NPU), Z-Image-Turbo and
//         FLUX.2-klein.
// Selection: auto-detected from model_index.json (Qwen-Image -> GPU, others ->
// NPU), overridable by --backend gpu|npu.
#include <filesystem>
#include <functional>
#include <memory>
#include <string>

#include "src/models/qwen_image_21/model.hpp"

namespace mbufo::server {

enum class ImageBackendKind { kGpu, kNpu };
enum class ImageFamily { kQwenImage, kZImageTurbo, kFlux2Klein, kMossImage };

class ImageBackend {
public:
  using Request = models::qwen_image_21::Request;
  using Result = models::qwen_image_21::Result;
  using CancellationCheck = models::qwen_image_21::CancellationCheck;
  virtual ~ImageBackend() = default;
  [[nodiscard]] virtual const char* name() const noexcept = 0;
  /// Default number of denoising steps for this model (API `steps` default).
  [[nodiscard]] virtual int default_steps() const noexcept = 0;
  /// Side of the default square output (API `size` omitted or "auto").
  [[nodiscard]] virtual int default_side() const noexcept { return 1024; }
  /// One image. Throws std::invalid_argument for a bad request,
  /// std::runtime_error otherwise.
  virtual Result Generate(const Request& request,
                          const CancellationCheck& cancelled) = 0;
  /// Makes the model ready to serve: reads, converts and uploads the weights of
  /// every stage, so the first real request costs the same as later ones.
  /// ImageService runs it once when it is created and reports ready only after
  /// it returns. Deliberately pure: a new backend has to say how it warms up.
  /// Throws std::runtime_error on failure.
  virtual void Warmup(const CancellationCheck& cancelled) = 0;

protected:
  /// Smallest useful image. Generating it touches all weights.
  [[nodiscard]] static Request WarmupRequest() {
    Request request;
    request.prompt = "warmup";
    request.width = request.height = 256;
    request.steps = 2;
    return request;
  }
};

/// "gpu" / "npu" (case-insensitive); empty defaults to gpu (callers auto-detect
/// by family when empty). False for anything else.
[[nodiscard]] bool ParseImageBackendKind(const std::string& flag,
                                         ImageBackendKind* out);
/// Family from <dir>/model_index.json `_class_name` (ZImagePipeline,
/// Flux2KleinPipeline, otherwise Qwen-Image).
[[nodiscard]] ImageFamily DetectImageFamily(const std::filesystem::path& dir);
/// Returns nullptr and sets *error when the combination is unavailable.
[[nodiscard]] std::unique_ptr<ImageBackend> MakeImageBackend(
    ImageBackendKind kind, ImageFamily family, const std::filesystem::path& dir,
    std::string* error);

}  // namespace mbufo::server