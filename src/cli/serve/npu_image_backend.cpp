#include "src/cli/serve/npu_image_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <stdexcept>

#include "src/cli/serve/dit_pipeline.hpp"
#include "src/core/compute/npu/flux_dit_npu.hpp"
#include "src/core/compute/npu/moss_dit_npu.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"
#include "src/core/compute/npu/npu_vae_decoder.hpp"
#include "src/core/compute/npu/qwen3_decoder_npu.hpp"
#include "src/core/compute/npu/zimage_dit_npu.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace mbufo::server {
namespace {

using namespace core::npu;

// The components every engine here shares: tokenizer, text encoder and VAE.
// The flow itself is in DitPipeline.
class NpuDitBackend : public DitPipeline {
public:
  const char* name() const noexcept final { return "npu"; }
  int default_side() const noexcept override { return 512; }

protected:
  bool OpenShared(const std::filesystem::path& dir, NpuQuantMode te_mode,
                  const Qwen3NpuDecoderConfig& te_config, std::string* err) {
    engine_ = graph::SharedQuantEngine(err);
    const std::string d = dir.string();
    return engine_ != nullptr &&
           models::qwen3_asr::Tokenizer::Load(dir / "tokenizer", &tok_, err) &&
           te_.Open(d + "/text_encoder", engine_.get(), te_mode, te_config,
                    err) &&
           NpuShardReader::OpenDir(d + "/text_encoder", &te_rd_, err) &&
           vae_.Open(d + "/vae", engine_.get(), err);
  }

  /// Token ids of `text`, cut to `limit`. Throws when there are none.
  std::vector<std::uint32_t> Tokenize(const std::string& text,
                                      std::size_t limit) const {
    std::vector<std::uint32_t> ids = tok_.Encode(text);
    if (ids.size() > limit)
      ids.resize(limit);
    if (ids.empty())
      throw std::invalid_argument("empty prompt");
    return ids;
  }
  std::vector<float> Embed(const char* key,
                           const std::vector<std::uint32_t>& ids,
                           std::size_t hidden) {
    std::string err;
    std::vector<float> rows;
    if (!te_rd_.GatherRowsF32(key, ids, hidden, &rows, &err))
      Fail("embedding gather", err);
    return rows;
  }

  void KeepTextEncoder(bool keep) final { te_.SetCacheWeights(keep); }
  std::vector<float> DecodeLatents(const std::vector<float>& latents,
                                   std::size_t height,
                                   std::size_t width) final {
    std::string err;
    std::vector<float> rgb;
    if (!vae_.Decode(latents, height, width, &rgb, nullptr, &err))
      Fail("VAE decode", err);
    return rgb;
  }
  void BeginDenoise() final { dit::DitProfReset(); }
  void EndDenoise() final {
    if (std::getenv("NPU_DIT_PROF") != nullptr)
      dit::DitProfPrint(family());
  }

  std::shared_ptr<NpuQuantGemmEngine> engine_;
  models::qwen3_asr::Tokenizer tok_;
  Qwen3NpuDecoder te_;
  NpuShardReader te_rd_;
  NpuVaeDecoder vae_;
};

// Latents of the 32-channel FLUX.2 VAE: batch-norm de-normalisation of the
// 128-channel patchified token, then unpatchify (c = c' * 4 + ph * 2 + pw).
class Flux2Latents {
public:
  bool Open(const std::string& vae_dir, const NpuVaeDecoder& vae,
            std::string* err) {
    if (vae.latent_channels() != 32) {
      if (err)
        *err = "the FLUX.2 VAE must have 32 latent channels";
      return false;
    }
    NpuShardReader reader;
    std::vector<float> var;
    if (!NpuShardReader::OpenDir(vae_dir, &reader, err) ||
        !reader.ReadF32("bn.running_mean", 128, &mean_, err) ||
        !reader.ReadF32("bn.running_var", 128, &var, err))
      return false;
    std_.resize(128);
    for (std::size_t i = 0; i < 128; ++i)
      std_[i] = std::sqrt(var[i] + 1.0e-4F);  // batch_norm_eps
    return true;
  }
  std::vector<float> Unpack(const std::vector<float>& z, std::size_t rows,
                            std::size_t cols) const {
    const std::size_t Hl = rows * 2, Wl = cols * 2;
    std::vector<float> lat(32 * Hl * Wl);
    for (std::size_t ht = 0; ht < rows; ++ht)
      for (std::size_t wt = 0; wt < cols; ++wt)
        for (std::size_t c = 0; c < 128; ++c) {
          const std::size_t cp = c / 4, ph = (c / 2) % 2, pw = c % 2;
          lat[(cp * Hl + ht * 2 + ph) * Wl + wt * 2 + pw] =
              z[(ht * cols + wt) * 128 + c] * std_[c] + mean_[c];
        }
    return lat;
  }

private:
  std::vector<float> mean_, std_;
};

// Z-Image-Turbo: Qwen3-4B text encoder (hidden_states[-2], tap after layer 34)
// -> S3-DiT (2 refiners + 30 layers, flow-matching Euler, shift 3.0, no CFG) ->
// AutoencoderKL decoder. Mirrors diffusers' ZImagePipeline.
class ZImageNpuBackend final : public NpuDitBackend {
public:
  bool Open(const std::filesystem::path& dir, std::string* err) {
    return OpenShared(dir, NpuQuantMode::kQ4Q4nx, Qwen3TextEncoderConfig(),
                      err) &&
           dit_.Open(dir.string() + "/transformer", engine_.get(),
                     NpuQuantMode::kQ8Bfp16, {}, err);
  }

  // Ladder test at 512px (two prompts, same seed, 9..2 steps): 5 steps match
  // the 9-step reference, 4 shows a faint grid, 3 and below degrade visibly.
  int default_steps() const noexcept override { return 5; }

protected:
  const char* family() const noexcept override { return "Z-Image-Turbo"; }
  MemoryBudget memory_budget() const noexcept override { return {2300, 6800}; }
  std::size_t token_channels() const noexcept override { return 64; }

  void EncodePrompt(const std::string& prompt) override {
    const std::vector<std::uint32_t> ids = Tokenize(
        "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n",
        512);
    const std::vector<float> rows =
        Embed("model.embed_tokens.weight", ids, 2560);
    const std::vector<std::size_t> tap34 = {34};
    std::vector<std::vector<float>> taps;
    std::vector<float> te_final, cap;
    std::string err;
    if (!te_.PrefillFullTaps(rows, ids.size(), tap34, &taps, &te_final, nullptr,
                             &err))
      Fail("text encoder", err);
    if (!dit_.CapEmbed(taps[0], ids.size(), &cap, nullptr, &err))
      Fail("caption embed", err);
    cap_ = std::move(cap);
    cap_tokens_ = ids.size();
  }
  void PrepareGrid(const Grid& grid) override { dit_.SetGridWidth(grid.cols); }

  // linspace(1, 1/steps) -> shift 3.0 -> terminal 0
  std::vector<double> Sigmas(int steps, const Grid&) const override {
    std::vector<double> sig(std::size_t(steps) + 1, 0.0);
    for (int i = 0; i < steps; ++i) {
      const float s = steps == 1
                          ? 1.0F
                          : 1.0F - float(i) * (1.0F - 1.0F / float(steps)) /
                                       float(steps - 1);
      sig[std::size_t(i)] = 3.0F * s / (1.0F + 2.0F * s);
    }
    return sig;
  }
  void Step(std::vector<float>* latents, const Grid& grid, int index,
            double sigma, double next) override {
    std::string err;
    if (!dit_.FullStep(latents, grid.tokens(), cap_, cap_tokens_, float(sigma),
                       float(sigma) - float(next), 2, 30, nullptr, &err))
      Fail("DiT step " + std::to_string(index), err);
  }
  void ReleaseScratch() override { dit_.ReleaseScratch(); }

  // token (ht, wt), feature (ph, pw, c); un-scale
  std::vector<float> UnpackLatents(const std::vector<float>& z,
                                   const Grid& grid) const override {
    const std::size_t Hl = grid.rows * 2, Wl = grid.cols * 2;
    std::vector<float> lat(16 * Hl * Wl);
    for (std::size_t ht = 0; ht < grid.rows; ++ht)
      for (std::size_t wt = 0; wt < grid.cols; ++wt)
        for (std::size_t ph = 0; ph < 2; ++ph)
          for (std::size_t pw = 0; pw < 2; ++pw)
            for (std::size_t c = 0; c < 16; ++c)
              lat[(c * Hl + ht * 2 + ph) * Wl + wt * 2 + pw] =
                  z[(ht * grid.cols + wt) * 64 + (ph * 2 + pw) * 16 + c] /
                      0.3611F +
                  0.1159F;
    return lat;
  }

private:
  dit::ZImageDitNpu dit_;
  std::vector<float> cap_;
  std::size_t cap_tokens_ = 0;
};

// FLUX.2-klein: Qwen3-4B text encoder (hidden states 9/18/27 concatenated to
// 7680, 512 padded tokens + key mask) -> Flux2 DiT (5 double + 20 single
// blocks, flow-matching Euler with empirical-mu exponential shift, distilled:
// no CFG) -> 32-channel AutoencoderKLFlux2 decoder. Mirrors diffusers'
// Flux2KleinPipeline. Debug: <debug dir>/cond_override.f32 replaces the
// conditioning.
class FluxNpuBackend final : public NpuDitBackend {
public:
  bool Open(const std::filesystem::path& dir, std::string* err) {
    const std::string d = dir.string();
    return OpenShared(dir, NpuQuantMode::kQ4Q4nx, Qwen3TextEncoderConfig(),
                      err) &&
           dit_.Open(d + "/transformer", engine_.get(), NpuQuantMode::kQ8Bfp16,
                     {}, err) &&
           latents_.Open(d + "/vae", vae_, err);
  }

  int default_steps() const noexcept override { return 4; }

protected:
  const char* family() const noexcept override { return "FLUX.2-klein"; }
  MemoryBudget memory_budget() const noexcept override { return {2300, 4300}; }
  std::size_t token_channels() const noexcept override { return 128; }

  // Chat template (enable_thinking=False), padded to 512 with <|endoftext|>.
  void EncodePrompt(const std::string& prompt) override {
    std::vector<std::uint32_t> ids = Tokenize(
        "<|im_start|>user\n" + prompt +
            "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        kTxt);
    const std::size_t n_real = ids.size();
    ids.resize(kTxt, 151643U);
    std::vector<std::uint8_t> keep(kTxt, 0);
    std::fill(keep.begin(), keep.begin() + std::ptrdiff_t(n_real),
              std::uint8_t{1});
    const std::vector<float> rows =
        Embed("model.embed_tokens.weight", ids, 2560);
    const std::vector<std::size_t> taps_idx = {kTap0, kTap0 + 9, kTap0 + 18};
    std::vector<std::vector<float>> taps;
    std::vector<float> te_final;
    std::string err;
    if (!te_.PrefillFullTaps(rows, kTxt, taps_idx, &taps, &te_final, nullptr,
                             &err, &keep))
      Fail("text encoder", err);
    std::vector<float> cond(kTxt * 7680);
    for (std::size_t t = 0; t < kTxt; ++t)
      for (std::size_t k = 0; k < 3; ++k)
        std::copy(taps[k].begin() + std::ptrdiff_t(t * 2560),
                  taps[k].begin() + std::ptrdiff_t((t + 1) * 2560),
                  cond.begin() + std::ptrdiff_t(t * 7680 + k * 2560));
    Dump("cond", cond);
    if (const char* dir = DebugDir(); dir != nullptr) {
      std::ifstream in(std::string(dir) + "/cond_override.f32",
                       std::ios::binary);
      if (in.good())
        in.read(reinterpret_cast<char*>(cond.data()),
                std::streamsize(cond.size() * sizeof(float)));
    }
    std::vector<float> embedded;
    if (!dit_.EncodeContext(cond, kTxt, &embedded, nullptr, &err))
      Fail("context embed", err);
    txt_ = std::move(embedded);
  }
  void PrepareGrid(const Grid& grid) override { dit_.SetGridWidth(grid.cols); }

  // linspace(1, 1/N, N), exponential time shift with the empirical mu
  std::vector<double> Sigmas(int steps, const Grid& grid) const override {
    const double mu = EmpiricalMu(double(grid.tokens()), steps);
    std::vector<double> sig(std::size_t(steps) + 1, 0.0);
    for (int i = 0; i < steps; ++i) {
      const double s = steps == 1 ? 1.0
                                  : 1.0 - double(i) * (1.0 - 1.0 / steps) /
                                              double(steps - 1);
      sig[std::size_t(i)] =
          float(std::exp(mu) / (std::exp(mu) + (1.0 / s - 1.0)));
    }
    return sig;
  }
  void Step(std::vector<float>* latents, const Grid& grid, int index,
            double sigma, double next) override {
    std::string err;
    if (!dit_.FullStep(latents, grid.tokens(), txt_, kTxt, float(sigma),
                       float(sigma) - float(next), 5, 20, nullptr, &err))
      Fail("DiT step " + std::to_string(index), err);
  }
  void ReleaseScratch() override { dit_.ReleaseScratch(); }
  std::vector<float> UnpackLatents(const std::vector<float>& z,
                                   const Grid& grid) const override {
    return latents_.Unpack(z, grid.rows, grid.cols);
  }

private:
  static constexpr std::size_t kTxt = 512;
  // tap(k) = output of decoder layer k = HF hidden_states[k+1]; the pipeline
  // takes hidden_states[9,18,27].
  static constexpr std::size_t kTap0 = 8;
  // diffusers compute_empirical_mu
  static double EmpiricalMu(double seq, int steps) {
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927,
                 b2 = 0.45666666;
    if (seq > 4300)
      return a2 * seq + b2;
    const double m200 = a2 * seq + b2, m10 = a1 * seq + b1;
    const double a = (m200 - m10) / 190.0, b = m200 - 200.0 * a;
    return a * steps + b;
  }
  dit::FluxDitNpu dit_;
  Flux2Latents latents_;
  std::vector<float> txt_;
};

// MOSS-Image-SFT: Qwen3.5 text encoder (final normed hidden) ->
// _TextProjection -> 42-layer joint DiT (CFG 3.0, negative branch skips
// layer 22) -> FLUX.2 VAE. Mirrors pipeline_moss_image.py including the
// training-grid-snapped scheduler.
class MossNpuBackend final : public NpuDitBackend {
public:
  bool Open(const std::filesystem::path& dir, std::string* err) {
    const char* mode_env = std::getenv("MBUFO_MOSS_QUANT");
    mode_ = (mode_env != nullptr && std::string(mode_env) == "q8")
                ? NpuQuantMode::kQ8Bfp16
                : NpuQuantMode::kQ4Q4nx;
    Qwen3NpuDecoderConfig tc;
    tc.decodes = false;
    tc.layers_prefix = "language_model.layers";
    tc.norm_key = "language_model.norm.weight";
    tc.layers = 32;
    tc.hidden = 4096;
    tc.inter = 12288;
    tc.n_heads = 16;
    tc.n_kv_heads = 4;
    tc.head_dim = 256;
    tc.rms_eps = 1.0e-6F;
    tc.rope_theta = 10000000.0F;
    tc.max_seq = 4096;
    tc.layer_types.clear();  // every fourth layer is full attention
    for (int i = 0; i < 32; ++i)
      tc.layer_types.emplace_back(i % 4 == 3 ? "full_attention"
                                             : "linear_attention");
    tc.gdn_num_k_heads = 16;
    tc.gdn_num_v_heads = 32;
    tc.gdn_key_dim = 128;
    tc.gdn_val_dim = 128;
    tc.gdn_conv_kernel = 4;
    tc.rotary_factor = 0.25F;
    tc.attn_output_gate = true;
    tc.rms_zero_centered = true;
    const std::string d = dir.string();
    return OpenShared(dir, mode_, tc, err) &&
           dit_.Open(d + "/transformer", engine_.get(), mode_, {}, err) &&
           latents_.Open(d + "/vae", vae_, err);
  }

  // Operator-chosen default: 9 steps. Ladder test at 512px (same
  // prompt/seed, 50..2 steps): 12 and 10 steps are visually lossless
  // vs the 50-step reference (sharpness stats within ~10%), 8 steps
  // is still acceptable with mild softening, <=6 degrades visibly.
  // A second ladder (two prompts, 12..8 steps) found 9 on par with 12.
  // Upstream pipeline default is 50; callers can pass steps explicitly.
  int default_steps() const noexcept override { return 9; }

protected:
  const char* family() const noexcept override { return "MOSS-Image"; }
  MemoryBudget memory_budget() const noexcept override {
    return mode_ == NpuQuantMode::kQ4Q4nx ? MemoryBudget{4600, 3000}
                                          : MemoryBudget{8300, 5400};
  }
  std::size_t token_channels() const noexcept override { return 128; }

  void EncodePrompt(const std::string& prompt) override {
    // The negative branch always encodes the empty prompt.
    if (negative_.hidden.empty())
      negative_ = Encode("");
    positive_ = Encode(prompt);
    Dump("cond", positive_.hidden);
  }
  // The text projection depends on the grid.
  void PrepareGrid(const Grid& grid) override {
    Project(&positive_, grid, "context embed");
    Project(&negative_, grid, "neg context embed");
  }

  // shift=5 grid snapped to the training (shift=1) grid
  std::vector<double> Sigmas(int steps, const Grid&) const override {
    return MossSigmas(steps);
  }
  void Step(std::vector<float>* latents, const Grid& grid, int index,
            double sigma, double next) override {
    constexpr float kGuidance = 3.0F;
    std::vector<float>& z = *latents;
    const float dt = float(sigma - next);
    std::vector<float> vpos, vneg;
    // The branches are independent. Alternating their order keeps the
    // attention kernel, patched per sequence length, across step borders.
    const auto pos = [&] {
      vpos = Velocity(z, grid, positive_, sigma, dt, {});
    };
    const auto neg = [&] {
      vneg = Velocity(z, grid, negative_, sigma, dt, {22});
    };
    if (index % 2 == 0) {
      pos();
      neg();
    } else {
      neg();
      pos();
    }
    for (std::size_t k = 0; k < z.size(); ++k)
      z[k] -= dt * (vneg[k] + kGuidance * (vpos[k] - vneg[k]));
  }
  void ReleaseScratch() override { dit_.ReleaseScratch(); }
  std::vector<float> UnpackLatents(const std::vector<float>& z,
                                   const Grid& grid) const override {
    return latents_.Unpack(z, grid.rows, grid.cols);
  }

private:
  struct Conditioning {
    std::vector<float> hidden;     // text encoder output
    std::vector<float> projected;  // for the current grid
    std::size_t tokens{0};
  };
  // Chat template (enable_thinking=True), unpadded.
  Conditioning Encode(const std::string& prompt) {
    const std::vector<std::uint32_t> ids =
        Tokenize("<|im_start|>user\n" + prompt +
                     "<|im_end|>\n<|im_start|>assistant\n<think>\n",
                 4096);
    const std::vector<float> rows =
        Embed("language_model.embed_tokens.weight", ids, 4096);
    Conditioning out;
    out.tokens = ids.size();
    std::string err;
    if (!te_.Encode(rows, ids.size(), &out.hidden, nullptr, &err))
      Fail("text encoder", err);
    return out;
  }
  void Project(Conditioning* c, const Grid& grid, const char* what) {
    std::string err;
    if (!dit_.EncodeContext(c->hidden, c->tokens, grid.rows, grid.cols,
                            &c->projected, nullptr, &err))
      Fail(what, err);
  }
  // FullStep integrates in place; run it on a copy to read the velocity.
  // The timestep fed to the DiT is sigma * 1000.
  std::vector<float> Velocity(const std::vector<float>& z, const Grid& grid,
                              const Conditioning& c, double sigma, float dt,
                              const std::vector<std::uint32_t>& skip) {
    std::string err;
    std::vector<float> v = z;
    if (!dit_.FullStep(&v, grid.tokens(), grid.rows, grid.cols, c.projected,
                       c.tokens, sigma * 1000.0, dt, skip, nullptr, &err))
      Fail("DiT step", err);
    for (std::size_t i = 0; i < v.size(); ++i)
      v[i] = (z[i] - v[i]) / dt;
    return v;
  }
  // MOSSImageScheduler: linspace grid at shift 5, each sigma snapped to the
  // nearest training-grid (shift 1) value, unique-consecutive, terminal 0.
  static std::vector<double> MossSigmas(int steps) {
    constexpr double kTotal = 1000.0;
    const auto grid = [](int count, double shift) {
      std::vector<double> out;
      const double lower = shift / (kTotal + shift - 1.0);
      for (int i = 0; i < count; ++i) {
        const double v =
            count == 1 ? 1.0
                       : 1.0 + (lower - 1.0) * double(i) / double(count - 1);
        out.push_back(shift * v / (1.0 + (shift - 1.0) * v));
      }
      return out;
    };
    std::vector<double> training = grid(1000, 1.0);
    std::reverse(training.begin(), training.end());
    std::vector<double> snapped;
    for (const double s : grid(steps, 5.0)) {
      std::size_t best = 0;
      double best_diff = std::abs(s - training[0]);
      for (std::size_t i = 1; i < training.size(); ++i) {
        const double diff = std::abs(s - training[i]);
        if (diff < best_diff) {
          best_diff = diff;
          best = i;
        }
      }
      if (snapped.empty() || snapped.back() != training[best])
        snapped.push_back(training[best]);
    }
    snapped.push_back(0.0);
    return snapped;
  }

  NpuQuantMode mode_ = NpuQuantMode::kQ4Q4nx;
  dit::MossDitNpu dit_;
  Flux2Latents latents_;
  Conditioning positive_, negative_;
};

template<typename Backend>
std::unique_ptr<ImageBackend> OpenBackend(const std::filesystem::path& dir,
                                          std::string* error) {
  std::string err;
  auto backend = std::make_unique<Backend>();
  if (backend->Open(dir, &err))
    return backend;
  if (error != nullptr)
    *error = err;
  return nullptr;
}
}  // namespace

std::unique_ptr<ImageBackend> MakeNpuImageBackend(
    ImageFamily family, const std::filesystem::path& dir, std::string* error) {
  switch (family) {
    case ImageFamily::kZImageTurbo:
      return OpenBackend<ZImageNpuBackend>(dir, error);
    case ImageFamily::kMossImage:
      return OpenBackend<MossNpuBackend>(dir, error);
    case ImageFamily::kFlux2Klein:
      return OpenBackend<FluxNpuBackend>(dir, error);
    case ImageFamily::kQwenImage:
      break;
  }
  if (error != nullptr)
    *error = "Qwen-Image has no NPU backend";
  return nullptr;
}

}  // namespace mbufo::server
