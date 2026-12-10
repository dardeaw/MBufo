#include "src/cli/serve/npu_image_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <stdexcept>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"
#include "src/core/compute/npu/npu_vae_decoder.hpp"
#include "src/core/compute/npu/qwen3_te_decode.hpp"
#include "src/core/compute/npu/zimage_dit_npu.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace mbufo::server {
namespace {

using namespace core::npu;
using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] void Fail(const std::string& what, const std::string& err) {
  throw std::runtime_error(what + (err.empty() ? "" : ": " + err));
}

// Z-Image-Turbo: Qwen3-4B text encoder (hidden_states[-2], tap after layer 34) -> S3-DiT (2 refiners + 30 layers,
// flow-matching Euler, shift 3.0, no CFG) -> AutoencoderKL decoder. Mirrors diffusers' ZImagePipeline.
class ZImageNpuBackend final : public ImageBackend {
 public:
  static std::unique_ptr<ZImageNpuBackend> Create(const std::filesystem::path& dir, std::string* err) {
    auto b = std::unique_ptr<ZImageNpuBackend>(new ZImageNpuBackend());
    b->engine_ = graph::SharedQuantEngine(err);
    if (b->engine_ == nullptr) return nullptr;
    const std::string d = dir.string();
    if (!qwen3_asr_tok::Load(dir / "tokenizer", &b->tok_, err)) return nullptr;
    if (!b->te_.Open(d + "/text_encoder", b->engine_.get(), NpuQuantMode::kQ8Bfp16, {}, err)) return nullptr;
    if (!NpuShardReader::OpenDir(d + "/text_encoder", &b->te_rd_, err)) return nullptr;
    if (!b->dit_.Open(d + "/transformer", b->engine_.get(), NpuQuantMode::kQ8Bfp16, {}, err)) return nullptr;
    if (!b->vae_.Open(d + "/vae", b->engine_.get(), err)) return nullptr;
    return b;
  }

  const char* name() const noexcept override { return "npu"; }
  int default_steps() const noexcept override { return 9; }

  Result Generate(const Request& req, const CancellationCheck& cancelled) override {
    if (!req.images.empty()) throw std::invalid_argument("Z-Image-Turbo does not support image editing");
    if (req.width % 16 != 0 || req.height % 16 != 0)
      throw std::invalid_argument("Z-Image size must be a multiple of 16");
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_all = Clock::now();
    std::string err;
    Result res;
    // --- text encoder
    auto t0 = Clock::now();
    const std::string text = "<|im_start|>user\n" + req.prompt + "<|im_end|>\n<|im_start|>assistant\n";
    std::vector<std::uint32_t> ids = tok_.Encode(text);
    if (ids.size() > 512) ids.resize(512);
    if (ids.empty()) throw std::invalid_argument("empty prompt");
    std::vector<float> erows;
    if (!te_rd_.GatherRowsF32("model.embed_tokens.weight", ids, 2560, &erows, &err)) Fail("embedding gather", err);
    const std::vector<std::size_t> tap34 = {34};
    std::vector<std::vector<float>> taps;
    std::vector<float> te_final;
    if (!te_.EncodeTaps(erows, ids.size(), tap34, &taps, &te_final, nullptr, &err)) Fail("text encoder", err);
    std::vector<float> cap;
    if (!dit_.CapEmbed(taps[0], ids.size(), &cap, nullptr, &err)) Fail("caption embed", err);
    res.metrics.prompt_ms = Ms(t0);
    if (cancelled && cancelled()) throw std::runtime_error("image request cancelled");
    // --- latents (patchified [Si, 64]; token (ht, wt), feature (ph, pw, c))
    const std::size_t Ht = std::size_t(req.height) / 16, Wt = std::size_t(req.width) / 16, Si = Ht * Wt;
    std::mt19937_64 rng(req.seed);
    std::normal_distribution<float> nd(0.0F, 1.0F);
    std::vector<float> z(Si * 64);
    for (float& v : z) v = nd(rng);
    // --- sigmas: linspace(1, 1/steps) -> shift 3.0 -> terminal 0
    const int steps = req.steps;
    std::vector<float> sig(std::size_t(steps) + 1, 0.0F);
    for (int i = 0; i < steps; ++i) {
      const float s = steps == 1 ? 1.0F : 1.0F - float(i) * (1.0F - 1.0F / float(steps)) / float(steps - 1);
      sig[std::size_t(i)] = 3.0F * s / (1.0F + 2.0F * s);
    }
    t0 = Clock::now();
    for (int i = 0; i < steps; ++i) {
      if (cancelled && cancelled()) throw std::runtime_error("image request cancelled");
      if (!dit_.FullStep(&z, Si, cap, ids.size(), sig[std::size_t(i)], sig[std::size_t(i)] - sig[std::size_t(i) + 1],
                         2, 30, nullptr, &err))
        Fail("DiT step " + std::to_string(i), err);
    }
    res.metrics.denoise_ms = Ms(t0);
    // --- unpatchify, un-scale, VAE decode
    t0 = Clock::now();
    const std::size_t Hl = Ht * 2, Wl = Wt * 2;
    std::vector<float> lat(16 * Hl * Wl);
    for (std::size_t ht = 0; ht < Ht; ++ht)
      for (std::size_t wt = 0; wt < Wt; ++wt)
        for (std::size_t ph = 0; ph < 2; ++ph)
          for (std::size_t pw = 0; pw < 2; ++pw)
            for (std::size_t c = 0; c < 16; ++c)
              lat[(c * Hl + ht * 2 + ph) * Wl + wt * 2 + pw] =
                  z[(ht * Wt + wt) * 64 + (ph * 2 + pw) * 16 + c] / 0.3611F + 0.1159F;
    std::vector<float> img;
    if (!vae_.Decode(lat, Hl, Wl, &img, nullptr, &err)) Fail("VAE decode", err);
    const std::size_t H = Hl * 8, W = Wl * 8;
    res.image.width = int(W);
    res.image.height = int(H);
    res.image.rgba.assign(H * W * 4, 255);
    for (std::size_t p = 0; p < H * W; ++p)
      for (std::size_t c = 0; c < 3; ++c) {
        const float v = std::clamp(img[c * H * W + p] * 0.5F + 0.5F, 0.0F, 1.0F);
        res.image.rgba[p * 4 + c] = static_cast<std::uint8_t>(std::lround(v * 255.0F));
      }
    res.metrics.vae_ms = Ms(t0);
    res.metrics.total_ms = Ms(t_all);
    return res;
  }

 private:
  ZImageNpuBackend() = default;
  struct Tok {
    models::qwen3_asr::Tokenizer t;
    std::vector<std::uint32_t> Encode(const std::string& s) const { return t.Encode(s); }
  };
  struct qwen3_asr_tok {
    static bool Load(const std::filesystem::path& p, Tok* out, std::string* e) {
      return models::qwen3_asr::Tokenizer::Load(p, &out->t, e);
    }
  };
  std::shared_ptr<NpuQuantGemmEngine> engine_;
  Tok tok_;
  TeNpuDecoder te_;
  NpuShardReader te_rd_;
  dit::ZImageDitNpu dit_;
  NpuVaeDecoder vae_;
  std::mutex mu_;
};

}  // namespace

std::unique_ptr<ImageBackend> MakeNpuImageBackend(ImageFamily family, const std::filesystem::path& dir,
                                                  std::string* error) {
  std::string err;
  switch (family) {
    case ImageFamily::kZImageTurbo: {
      auto b = ZImageNpuBackend::Create(dir, &err);
      if (!b && error != nullptr) *error = err;
      return b;
    }
    case ImageFamily::kFlux2Klein:
      if (error != nullptr) *error = "FLUX.2-klein NPU pipeline is not wired yet";
      return nullptr;
    case ImageFamily::kQwenImage:
      break;
  }
  if (error != nullptr) *error = "Qwen-Image has no NPU backend";
  return nullptr;
}

}  // namespace mbufo::server