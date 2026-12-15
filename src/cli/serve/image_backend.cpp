#include "src/cli/serve/image_backend.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <sstream>

#ifdef MBUFO_HAVE_D3_NPU
#include "src/cli/serve/npu_image_backend.hpp"
#endif

namespace mbufo::server {
namespace {

#if defined(ENGINE_ENABLE_HIP)
class GpuQwenImageBackend final : public ImageBackend {
 public:
  explicit GpuQwenImageBackend(const std::filesystem::path& dir) : model_(dir) {}
  const char* name() const noexcept override { return "gpu"; }
  int default_steps() const noexcept override { return 40; }
  Result Generate(const Request& r, const CancellationCheck& c) override { return model_.Generate(r, c); }

 private:
  models::qwen_image_21::Model model_;
};
#endif

}  // namespace

bool ParseImageBackendKind(const std::string& flag, ImageBackendKind* out) {
  std::string v = flag;
  if (v.empty()) {
    const char* env = std::getenv("MBUFO_IMAGE_BACKEND");
    v = env != nullptr ? env : "gpu";
  }
  std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  if (v.empty() || v == "gpu") { *out = ImageBackendKind::kGpu; return true; }
  if (v == "npu") { *out = ImageBackendKind::kNpu; return true; }
  return false;
}

ImageFamily DetectImageFamily(const std::filesystem::path& dir) {
  std::ifstream in(dir / "model_index.json");
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string s = ss.str();
  if (s.find("ZImagePipeline") != std::string::npos) return ImageFamily::kZImageTurbo;
  if (s.find("Flux2KleinPipeline") != std::string::npos) return ImageFamily::kFlux2Klein;
  if (s.find("MOSSImagePipeline") != std::string::npos) return ImageFamily::kMossImage;
  return ImageFamily::kQwenImage;
}

std::unique_ptr<ImageBackend> MakeImageBackend(ImageBackendKind kind, ImageFamily family,
                                               const std::filesystem::path& dir, std::string* error) {
  if (kind == ImageBackendKind::kNpu) {
#ifdef MBUFO_HAVE_D3_NPU
    return MakeNpuImageBackend(family, dir, error);
#else
    if (error != nullptr) *error = "this build has no NPU support";
    return nullptr;
#endif
  }
  if (family != ImageFamily::kQwenImage) {
    if (error != nullptr)
      *error = "Z-Image / FLUX on the GPU are served by the diffusers sidecar (load them from /admin); use "
               "--backend npu to run them in-process on the NPU";
    return nullptr;
  }
#if defined(ENGINE_ENABLE_HIP)
  try {
    return std::make_unique<GpuQwenImageBackend>(dir);
  } catch (const std::exception& e) {
    if (error != nullptr) *error = e.what();
    return nullptr;
  }
#else
  if (error != nullptr) *error = "Qwen-Image requires the HIP build";
  return nullptr;
#endif
}

}  // namespace mbufo::server