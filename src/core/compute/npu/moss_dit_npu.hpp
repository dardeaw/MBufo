#pragma once
// MOSS-Image DiT NPU path, true port of pipeline_moss_image.py math.
//
// - RMSNorm (affine, eps 1e-6) everywhere; AdaLN modulation from ONE shared
//   modulation linear (6*dim), gated residuals on both branches.
// - Joint attention over concat [img; txt] (image first), MOSS 4-axis RoPE
//   (r, f, h, w) adjacent-pair with per-axis thirds of head_dim/2 bands.
// - SiTU activation: (4*tanh(gate/4)*sigmoid(gate)) * (25*tanh(hidden/25)).
// - Text conditioning: _TextProjection (proj + 2 blocks with their own
//   causal? no—full attention over the text segment with text rope rows).
// - Negative branch may skip layer 22 (uncond_skip_layers).
//
// All GEMMs run on the NPU quant engine (kQ8Bfp16 / kQ4Q4nx) via
// DitNpuLinear with the shared packed-weight cache; norms, RoPE,
// activations and softmax stay host FP32. Token layout: img tokens
// row-major (py*W+px), txt tokens after them.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/dit_npu_common.hpp"

namespace mbufo::core::npu::dit {

struct MossDitConfig {
  std::size_t d = 3072;
  std::size_t ffn = 8192;
  std::size_t heads = 24;
  std::size_t head_dim = 128;
  std::size_t layers = 42;
  std::size_t text_dim = 4096;
  std::size_t freq_dim = 256;
  std::size_t latent_channels = 128;
  float rope_base = 10000.0F;
  float eps = 1.0e-6F;
};

class MossDitNpu {
public:
  MossDitNpu() = default;

  [[nodiscard]] bool Open(const std::string& transformer_dir,
                          NpuQuantGemmEngine* engine, NpuQuantMode mode,
                          const MossDitConfig& config = {},
                          std::string* error = nullptr);

  /// cond [St, text_dim] -> text [St, d] through _TextProjection.
  /// rope_cos/sin are the text rows only ([St, head_dim]).
  [[nodiscard]] bool EncodeContext(std::span<const float> cond,
                                   std::size_t tokens, std::size_t grid_h,
                                   std::size_t grid_w, std::vector<float>* txt,
                                   double* npu_ms, std::string* error);

  /// Image patch embed: z [Si, latent_channels] -> img [Si, d].
  [[nodiscard]] bool XEmbed(std::span<const float> z, std::size_t patches,
                            std::vector<float>* img, double* npu_ms,
                            std::string* error);

  /// MOSS 4-axis RoPE tables for joint [img; txt]: img rows
  /// (0, St, h-cy, w-cx) centred, txt rows (0, l, 0, 0). Adjacent-pair
  /// layout [cos|sin] over head_dim with bands base^(-i/(head_dim/8)),
  /// axes split into thirds (head_dim/2 is split across 4 axes by the
  /// reference chunking of the concatenated phase).
  void BuildRopeTables(std::size_t Si, std::size_t St, std::size_t grid_h,
                       std::size_t grid_w, std::vector<float>* cos_t,
                       std::vector<float>* sin_t) const;

  /// One joint block over x [Si+St, d] (img rows first). `mod` is the shared
  /// [6*d] modulation. Layers in `skip` are identity (SKIP guidance).
  [[nodiscard]] bool Block(std::vector<float>* x, std::size_t Si,
                           std::size_t St, std::size_t bi, const float* mod,
                           std::span<const float> rope_cos,
                           std::span<const float> rope_sin, double* npu_ms,
                           std::string* error);

  /// Final head: RMSNorm -> (1+head_scale)*x + head_shift -> proj_out.
  [[nodiscard]] bool VelocityHead(std::span<const float> img, std::size_t Si,
                                  std::span<const float> head_mod,
                                  std::vector<float>* v, double* npu_ms,
                                  std::string* error);

  /// Timestep sinusoid (float64 freqs, float32 values) -> time MLP.
  [[nodiscard]] bool TimestepEmbed(double timestep, std::vector<float>* temb,
                                   double* npu_ms, std::string* error);

  /// temb -> shared block modulation [6d] and head modulation [2d].
  [[nodiscard]] bool Modulations(std::span<const float> temb,
                                 std::vector<float>* mod,
                                 std::vector<float>* head_mod, double* npu_ms,
                                 std::string* error);

  /// One Euler step in place over latents z [Si * latent_channels].
  /// `txt` is the projected context [St, d]; `skip` lists block indices to
  /// skip (negative branch with uncond_skip_layers).
  [[nodiscard]] bool FullStep(std::vector<float>* z, std::size_t Si,
                              std::size_t grid_h, std::size_t grid_w,
                              std::span<const float> txt, std::size_t St,
                              double timestep, float dt,
                              const std::vector<std::uint32_t>& skip = {},
                              double* npu_ms = nullptr,
                              std::string* error = nullptr);

  /// Returns the block work buffers to the host once denoising ends.
  void ReleaseScratch() { scratch_ = {}; }

  [[nodiscard]] const MossDitConfig& config() const noexcept { return cfg_; }

private:
  MossDitConfig cfg_;
  NpuShardReader reader_;
  NpuQuantGemmEngine* engine_ = nullptr;
  NpuQuantMode mode_ = NpuQuantMode::kQ8Bfp16;
  DitNpuLinear lin_;

  struct BlockNorms {
    std::vector<float> n1, n2, q, k;
  };
  struct RopeTables {
    std::size_t Si{0}, St{0}, grid_h{0}, grid_w{0};
    std::vector<float> cos, sin;
  };
  std::vector<BlockNorms> norms_;
  std::array<RopeTables, 2> rope_;
  std::size_t rope_next_ = 0;
  double mod_timestep_ = 0.0;
  std::vector<float> mod_, head_mod_;
  /// Block-sized work buffers, reused so blocks do not fault in fresh pages.
  struct Scratch {
    std::vector<float> y, q, k, v, ctx, o, ug, act, down;
  };
  Scratch scratch_;
};

}  // namespace mbufo::core::npu::dit
