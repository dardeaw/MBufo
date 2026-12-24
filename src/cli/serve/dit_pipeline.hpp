#pragma once
// The one image-generation flow of every DiT engine:
//
//   validate -> encode prompt (cached) -> noise -> denoising steps
//            -> unpack latents -> VAE decode -> RGBA
//
// Generate() and Warmup() are final. An engine supplies only what depends on
// its model through the pure virtual stages below, so locking, cancellation,
// prompt caching, text-encoder memory, timing and scratch release behave the
// same everywhere, and an improvement here reaches every engine.
//
// Debug: MBUFO_IMAGE_DEBUG_DIR=<dir> dumps intermediates as <name>.f32, turns
// the prompt cache off, and starts from <dir>/z0.f32 ([tokens, channels]) when
// that file exists.
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

#include "src/cli/serve/image_backend.hpp"

namespace mbufo::server {

class DitPipeline : public ImageBackend {
public:
  Result Generate(const Request& request,
                  const CancellationCheck& cancelled) final;
  void Warmup(const CancellationCheck& cancelled) final;

protected:
  /// Latent tokens of one image; a token covers 16x16 pixels.
  struct Grid {
    std::size_t rows{0};
    std::size_t cols{0};
    [[nodiscard]] std::size_t tokens() const { return rows * cols; }
  };
  /// Packed weight sizes in MiB.
  struct MemoryBudget {
    std::uint64_t text_encoder{0};
    std::uint64_t dit{0};
  };

  // --- Stages every engine must implement. They throw on failure.
  /// Name for messages and profiles, e.g. "FLUX.2-klein".
  [[nodiscard]] virtual const char* family() const noexcept = 0;
  [[nodiscard]] virtual MemoryBudget memory_budget() const noexcept = 0;
  /// Channels of one latent token.
  [[nodiscard]] virtual std::size_t token_channels() const noexcept = 0;
  /// Keep (true) or stream and drop (false) the packed text encoder.
  virtual void KeepTextEncoder(bool keep) = 0;
  /// Encodes `prompt` and stores the conditioning in the engine. Called only
  /// when the prompt changed.
  virtual void EncodePrompt(const std::string& prompt) = 0;
  /// Makes the stored conditioning ready for this image size.
  virtual void PrepareGrid(const Grid& grid) = 0;
  /// Noise levels, ending with the terminal 0: one more than there are steps.
  [[nodiscard]] virtual std::vector<double> Sigmas(int steps,
                                                   const Grid& grid) const = 0;
  /// One denoising step from `sigma` to `next`, in place over
  /// `latents` [tokens, channels].
  virtual void Step(std::vector<float>* latents, const Grid& grid, int index,
                    double sigma, double next) = 0;
  /// Returns the DiT work buffers to the host.
  virtual void ReleaseScratch() = 0;
  /// Token latents -> VAE input [channels, 2 * rows, 2 * cols].
  [[nodiscard]] virtual std::vector<float> UnpackLatents(
      const std::vector<float>& latents, const Grid& grid) const = 0;
  /// VAE decode: `height` x `width` are latent sizes, the result is planar RGB
  /// in [-1, 1] at eight times that size.
  [[nodiscard]] virtual std::vector<float> DecodeLatents(
      const std::vector<float>& latents, std::size_t height,
      std::size_t width) = 0;

  // --- Optional profiling hooks around the denoising loop.
  virtual void BeginDenoise() {}
  virtual void EndDenoise() {}

  /// Debug directory, or nullptr.
  [[nodiscard]] static const char* DebugDir();
  static void Dump(const char* name, const std::vector<float>& values);
  [[noreturn]] static void Fail(const std::string& what,
                                const std::string& error);

private:
  void BeforeEncode();
  void AfterEncode();

  std::mutex mutex_;
  std::string prompt_;
  bool prompt_ready_{false};
  bool encoder_kept_{false};
  bool dit_packed_{false};
};

}  // namespace mbufo::server
