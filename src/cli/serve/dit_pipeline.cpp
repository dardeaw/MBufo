#include "src/cli/serve/dit_pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <random>
#include <stdexcept>

#include "src/core/platform/os_info.hpp"

namespace mbufo::server {
namespace {

using Clock = std::chrono::steady_clock;

double Ms(Clock::time_point start) {
  return std::chrono::duration<double, std::milli>(Clock::now() - start)
      .count();
}

bool HostFits(std::uint64_t mib) {
  const auto memory = platform::QueryHostMemory();
  return !memory.has_value() || memory->available_bytes >= (mib << 20U);
}

/// Windows lets a device map at most half of the host memory. Past that a
/// submission fails and the NPU stays unusable until the process restarts, so
/// this has to be decided up front. 2.5 GiB is left for staging, attention and
/// VAE buffers: on a 22 GB host a 2300 MiB encoder next to the 6800 MiB
/// Z-Image DiT failed.
bool DeviceFits(std::uint64_t mib) {
#if defined(_WIN32)
  const auto memory = platform::QueryHostMemory();
  return !memory.has_value() ||
         memory->total_bytes / 2U >= ((mib + 2560U) << 20U);
#else
  (void)mib;
  return true;
#endif
}

void CheckCancelled(const ImageBackend::CancellationCheck& cancelled) {
  if (cancelled && cancelled())
    throw std::runtime_error("image request cancelled");
}

std::vector<float> Noise(std::uint64_t seed, std::size_t count) {
  std::mt19937_64 rng(seed);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<float> values(count);
  for (float& value : values)
    value = normal(rng);
  return values;
}

/// Replaces the noise by <debug dir>/z0.f32 when it holds enough values.
void LoadDebugNoise(const char* dir, std::vector<float>* values) {
  if (dir == nullptr)
    return;
  std::ifstream in(std::string(dir) + "/z0.f32", std::ios::binary);
  std::vector<float> loaded(values->size());
  const auto bytes = std::streamsize(loaded.size() * sizeof(float));
  if (in.read(reinterpret_cast<char*>(loaded.data()), bytes))
    *values = std::move(loaded);
}

}  // namespace

const char* DitPipeline::DebugDir() {
  return std::getenv("MBUFO_IMAGE_DEBUG_DIR");
}

void DitPipeline::Dump(const char* name, const std::vector<float>& values) {
  const char* dir = DebugDir();
  if (dir == nullptr)
    return;
  std::ofstream out(std::string(dir) + "/" + name + ".f32", std::ios::binary);
  out.write(reinterpret_cast<const char*>(values.data()),
            std::streamsize(values.size() * sizeof(float)));
}

void DitPipeline::Fail(const std::string& what, const std::string& error) {
  throw std::runtime_error(what + (error.empty() ? "" : ": " + error));
}

// The packed text encoder idles while the DiT denoises, so it is held during
// encoding if it fits and kept for the next prompt only when that leaves the
// DiT and the host enough memory. Otherwise the two alternate.
void DitPipeline::BeforeEncode() {
  const MemoryBudget budget = memory_budget();
  if (!encoder_kept_)
    encoder_kept_ =
        HostFits(budget.text_encoder + 1024U) &&
        (!dit_packed_ || DeviceFits(budget.text_encoder + budget.dit));
  KeepTextEncoder(encoder_kept_);
}

void DitPipeline::AfterEncode() {
  const MemoryBudget budget = memory_budget();
  if (!encoder_kept_ || (DeviceFits(budget.text_encoder + budget.dit) &&
                         HostFits((dit_packed_ ? 0U : budget.dit) + 2048U)))
    return;
  KeepTextEncoder(false);
  encoder_kept_ = false;
}

void DitPipeline::Warmup(const CancellationCheck& cancelled) {
  (void)Generate(WarmupRequest(), cancelled);
}

DitPipeline::Result DitPipeline::Generate(const Request& request,
                                          const CancellationCheck& cancelled) {
  if (!request.images.empty())
    throw std::invalid_argument(std::string(family()) +
                                " does not support image editing on the NPU");
  if (request.width <= 0 || request.height <= 0 || request.width % 16 != 0 ||
      request.height % 16 != 0)
    throw std::invalid_argument(std::string(family()) +
                                " size must be a multiple of 16");
  const std::lock_guard<std::mutex> lock(mutex_);
  const auto start = Clock::now();
  Result result;
  const Grid grid{std::size_t(request.height) / 16,
                  std::size_t(request.width) / 16};

  // Seed and size sweeps reuse the last encoding.
  auto stage = Clock::now();
  if (!prompt_ready_ || prompt_ != request.prompt || DebugDir() != nullptr) {
    prompt_ready_ = false;
    BeforeEncode();
    EncodePrompt(request.prompt);
    prompt_ = request.prompt;
    prompt_ready_ = true;
  }
  AfterEncode();
  PrepareGrid(grid);
  result.metrics.prompt_ms = Ms(stage);
  CheckCancelled(cancelled);

  std::vector<float> latents =
      Noise(request.seed, grid.tokens() * token_channels());
  LoadDebugNoise(DebugDir(), &latents);
  const std::vector<double> sigmas = Sigmas(request.steps, grid);
  Dump("sigmas", std::vector<float>(sigmas.begin(), sigmas.end()));

  stage = Clock::now();
  {
    // Also runs when a step throws or the request is cancelled.
    struct ScratchGuard {
      DitPipeline* pipeline;
      ~ScratchGuard() { pipeline->ReleaseScratch(); }
    } const guard{this};
    BeginDenoise();
    for (std::size_t i = 0; i + 1 < sigmas.size(); ++i) {
      CheckCancelled(cancelled);
      Step(&latents, grid, int(i), sigmas[i], sigmas[i + 1]);
    }
    result.metrics.denoise_ms = Ms(stage);
    EndDenoise();
  }
  dit_packed_ = true;
  Dump("zfinal", latents);

  stage = Clock::now();
  const std::vector<float> unpacked = UnpackLatents(latents, grid);
  Dump("lat", unpacked);
  const std::vector<float> rgb =
      DecodeLatents(unpacked, grid.rows * 2, grid.cols * 2);
  Dump("img", rgb);
  const std::size_t pixels =
      std::size_t(request.height) * std::size_t(request.width);
  result.image.width = request.width;
  result.image.height = request.height;
  result.image.rgba.assign(pixels * 4, 255);
  for (std::size_t p = 0; p < pixels; ++p)
    for (std::size_t c = 0; c < 3; ++c) {
      const float value =
          std::clamp(rgb[c * pixels + p] * 0.5F + 0.5F, 0.0F, 1.0F);
      result.image.rgba[p * 4 + c] =
          static_cast<std::uint8_t>(std::lround(value * 255.0F));
    }
  result.metrics.vae_ms = Ms(stage);
  result.metrics.total_ms = Ms(start);
  return result;
}

}  // namespace mbufo::server
