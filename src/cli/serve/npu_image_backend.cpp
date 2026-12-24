#include "src/cli/serve/npu_image_backend.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <random>
#include <stdexcept>

#include "src/core/compute/npu/flux_dit_npu.hpp"
#include "src/core/compute/npu/moss_dit_npu.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"
#include "src/core/compute/npu/npu_vae_decoder.hpp"
#include "src/core/compute/npu/qwen3_te_decode.hpp"
#include "src/core/compute/npu/zimage_dit_npu.hpp"
#include "src/core/platform/os_info.hpp"
#include "src/models/qwen3_asr/tokenizer.hpp"

namespace mbufo::server {
namespace {

using namespace core::npu;
using Clock = std::chrono::steady_clock;
double Ms(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

[[noreturn]] void Fail(const std::string& what, const std::string& err) {
  throw std::runtime_error(what + (err.empty() ? "" : ": " + err));
}

// Decides whether the packed text encoder stays in memory. It idles while the
// DiT denoises, so it is held during encoding if it fits and kept for the next
// prompt only when that leaves the DiT and the host enough memory.
class TeRetention {
public:
  /// Packed sizes in MiB.
  void SetSizes(std::uint64_t te_mib, std::uint64_t dit_mib) {
    te_mib_ = te_mib;
    dit_mib_ = dit_mib;
  }
  void BeforeEncode(TeNpuDecoder* te) {
    if (!cached_)
      cached_ = Fits(te_mib_ + 1024U) && (!dit_packed_ || BothFitDevice());
    te->SetCacheWeights(cached_);
  }
  void AfterEncode(TeNpuDecoder* te) {
    if (!cached_ ||
        (BothFitDevice() && Fits((dit_packed_ ? 0U : dit_mib_) + 2048U)))
      return;
    te->SetCacheWeights(false);
    cached_ = false;
  }
  void DitPacked() { dit_packed_ = true; }
private:
  static bool Fits(std::uint64_t mib) {
    const auto mem = platform::QueryHostMemory();
    return !mem.has_value() || mem->available_bytes >= (mib << 20U);
  }
  /// Windows lets a device map at most half of the host memory. Past that a
  /// submission fails and the NPU stays unusable until the process restarts,
  /// so this has to be decided up front. 2.5 GiB is left for staging,
  /// attention and VAE buffers: on a 22 GB host a 2300 MiB encoder next to
  /// the 6800 MiB Z-Image DiT failed.
  bool BothFitDevice() const {
#if defined(_WIN32)
    const auto mem = platform::QueryHostMemory();
    return !mem.has_value() ||
           mem->total_bytes / 2U >= ((te_mib_ + dit_mib_ + 2560U) << 20U);
#else
    return true;
#endif
  }
  std::uint64_t te_mib_ = 0, dit_mib_ = 0;
  bool cached_ = false, dit_packed_ = false;
};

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
    {
      TeDecodeConfig tc;
      if (!b->te_.Open(d + "/text_encoder", b->engine_.get(),
                       NpuQuantMode::kQ4Q4nx, tc, err))
        return nullptr;
    }
    if (!NpuShardReader::OpenDir(d + "/text_encoder", &b->te_rd_, err)) return nullptr;
    if (!b->dit_.Open(d + "/transformer", b->engine_.get(), NpuQuantMode::kQ8Bfp16, {}, err)) return nullptr;
    b->retention_.SetSizes(2300, 6800);
    if (!b->vae_.Open(d + "/vae", b->engine_.get(), err)) return nullptr;
    return b;
  }

  const char* name() const noexcept override { return "npu"; }
  // Ladder test at 512px (two prompts, same seed, 9..2 steps): 5 steps match
  // the 9-step reference, 4 shows a faint grid, 3 and below degrade visibly.
  int default_steps() const noexcept override { return 5; }
  int default_side() const noexcept override { return 512; }
  void Warmup(const CancellationCheck& cancelled) override {
    (void)Generate(WarmupRequest(), cancelled);
  }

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
    if (cap_.empty() || cap_ids_ != ids) {  // seed / size sweeps reuse it
      std::vector<float> erows;
      if (!te_rd_.GatherRowsF32("model.embed_tokens.weight", ids, 2560, &erows,
                                &err))
        Fail("embedding gather", err);
      const std::vector<std::size_t> tap34 = {34};
      std::vector<std::vector<float>> taps;
      std::vector<float> te_final;
      retention_.BeforeEncode(&te_);
      if (!te_.EncodeTaps(erows, ids.size(), tap34, &taps, &te_final, nullptr,
                          &err))
        Fail("text encoder", err);
      cap_.clear();
      std::vector<float> cap;
      if (!dit_.CapEmbed(taps[0], ids.size(), &cap, nullptr, &err))
        Fail("caption embed", err);
      cap_ = std::move(cap);
      cap_ids_ = ids;
    }
    retention_.AfterEncode(&te_);
    const std::vector<float>& cap = cap_;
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
    dit_.SetGridWidth(Wt);
    t0 = Clock::now();
    dit::DitProfReset();
    for (int i = 0; i < steps; ++i) {
      if (cancelled && cancelled()) throw std::runtime_error("image request cancelled");
      if (!dit_.FullStep(&z, Si, cap, ids.size(), sig[std::size_t(i)],
                         sig[std::size_t(i)] - sig[std::size_t(i) + 1], 2, 30,
                         nullptr, &err))
        Fail("DiT step " + std::to_string(i), err);
    }
    res.metrics.denoise_ms = Ms(t0);
    if (std::getenv("NPU_DIT_PROF") != nullptr)
      dit::DitProfPrint("z-image-denoise");
    dit_.ReleaseScratch();
    retention_.DitPacked();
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
  TeRetention retention_;
  std::vector<std::uint32_t> cap_ids_;
  std::vector<float> cap_;
  NpuVaeDecoder vae_;
  std::mutex mu_;
};

// FLUX.2-klein: Qwen3-4B text encoder (hidden states 9/18/27 concatenated to 7680, 512 padded tokens + key mask) ->
// Flux2 DiT (5 double + 20 single blocks, flow-matching Euler with empirical-mu exponential shift, distilled: no CFG)
// -> 32-channel AutoencoderKLFlux2 decoder (BN de-normalisation of the 128-channel patchified latent, post_quant_conv).
// Mirrors diffusers' Flux2KleinPipeline. Debug: MBUFO_IMAGE_DEBUG_DIR=<dir> dumps intermediates and, when <dir>/z0.f32
// exists, uses it as the initial packed latent [Si,128].
class FluxNpuBackend final : public ImageBackend {
 public:
  static std::unique_ptr<FluxNpuBackend> Create(const std::filesystem::path& dir, std::string* err) {
    auto b = std::unique_ptr<FluxNpuBackend>(new FluxNpuBackend());
    b->engine_ = graph::SharedQuantEngine(err);
    if (b->engine_ == nullptr) return nullptr;
    const std::string d = dir.string();
    if (!models::qwen3_asr::Tokenizer::Load(dir / "tokenizer", &b->tok_, err)) return nullptr;
    {
      TeDecodeConfig tc;
      if (!b->te_.Open(d + "/text_encoder", b->engine_.get(),
                       NpuQuantMode::kQ4Q4nx, tc, err))
        return nullptr;
    }
    if (!NpuShardReader::OpenDir(d + "/text_encoder", &b->te_rd_, err)) return nullptr;
    if (!b->dit_.Open(d + "/transformer", b->engine_.get(), NpuQuantMode::kQ8Bfp16, {}, err)) return nullptr;
    b->retention_.SetSizes(2300, 4300);
    if (!b->vae_.Open(d + "/vae", b->engine_.get(), err)) return nullptr;
    if (b->vae_.latent_channels() != 32) { if (err) *err = "FLUX.2 VAE must have 32 latent channels"; return nullptr; }
    NpuShardReader vr;
    if (!NpuShardReader::OpenDir(d + "/vae", &vr, err)) return nullptr;
    std::vector<float> var;
    if (!vr.ReadF32("bn.running_mean", 128, &b->bn_mean_, err) || !vr.ReadF32("bn.running_var", 128, &var, err))
      return nullptr;
    b->bn_std_.resize(128);
    for (std::size_t i = 0; i < 128; ++i) b->bn_std_[i] = std::sqrt(var[i] + 1.0e-4F);  // batch_norm_eps
    return b;
  }

  const char* name() const noexcept override { return "npu"; }
  int default_steps() const noexcept override { return 4; }
  int default_side() const noexcept override { return 512; }
  void Warmup(const CancellationCheck& cancelled) override {
    (void)Generate(WarmupRequest(), cancelled);
  }

  Result Generate(const Request& req, const CancellationCheck& cancelled) override {
    if (!req.images.empty())
      throw std::invalid_argument("FLUX.2-klein image editing is not available on the NPU backend");
    if (req.width % 16 != 0 || req.height % 16 != 0)
      throw std::invalid_argument("FLUX size must be a multiple of 16");
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_all = Clock::now();
    const char* dbg = std::getenv("MBUFO_IMAGE_DEBUG_DIR");
    auto dump = [&](const char* n, const std::vector<float>& v) {
      if (dbg == nullptr) return;
      std::ofstream o(std::string(dbg) + "/" + n + ".f32", std::ios::binary);
      o.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
    };
    std::string err;
    Result res;
    // --- text encoder: chat template (enable_thinking=False), pad to 512 with <|endoftext|>, key mask
    auto t0 = Clock::now();
    const std::string text = "<|im_start|>user\n" + req.prompt +
                             "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
    std::vector<std::uint32_t> ids = tok_.Encode(text);
    if (ids.size() > kTxt) ids.resize(kTxt);
    if (ids.empty()) throw std::invalid_argument("empty prompt");
    const std::size_t n_real = ids.size();
    ids.resize(kTxt, 151643U);
    std::vector<std::uint8_t> keep(kTxt, 0);
    std::fill(keep.begin(), keep.begin() + std::ptrdiff_t(n_real), std::uint8_t{1});
    if (txt_.empty() || txt_ids_ != ids ||
        dbg != nullptr) {  // seed / size sweeps reuse it
      std::vector<float> erows;
      if (!te_rd_.GatherRowsF32("model.embed_tokens.weight", ids, 2560, &erows,
                                &err))
        Fail("embedding gather", err);
      const std::vector<std::size_t> taps_idx = {kTap0, kTap0 + 9, kTap0 + 18};
      std::vector<std::vector<float>> taps;
      std::vector<float> te_final;
      retention_.BeforeEncode(&te_);
      if (!te_.EncodeTaps(erows, kTxt, taps_idx, &taps, &te_final, nullptr,
                          &err, &keep))
        Fail("text encoder", err);
      std::vector<float> cond(kTxt * 7680);
      for (std::size_t t = 0; t < kTxt; ++t)
        for (std::size_t k = 0; k < 3; ++k)
          std::copy(taps[k].begin() + std::ptrdiff_t(t * 2560),
                    taps[k].begin() + std::ptrdiff_t((t + 1) * 2560),
                    cond.begin() + std::ptrdiff_t(t * 7680 + k * 2560));
      dump("cond", cond);
      if (dbg != nullptr) {  // debug: substitute a reference conditioning
                             // tensor (diffusers prompt_embeds)
        std::ifstream ci(std::string(dbg) + "/cond_override.f32",
                         std::ios::binary);
        if (ci.good())
          ci.read(reinterpret_cast<char*>(cond.data()),
                  std::streamsize(cond.size() * sizeof(float)));
      }
      txt_.clear();
      std::vector<float> embedded;
      if (!dit_.EncodeContext(cond, kTxt, &embedded, nullptr, &err))
        Fail("context embed", err);
      txt_ = std::move(embedded);
      txt_ids_ = ids;
    }
    retention_.AfterEncode(&te_);
    const std::vector<float>& txt = txt_;
    res.metrics.prompt_ms = Ms(t0);
    if (cancelled && cancelled()) throw std::runtime_error("image request cancelled");
    // --- latents: packed [Si,128], token = h*Wt+w, feature = patchified channel
    const std::size_t Ht = std::size_t(req.height) / 16, Wt = std::size_t(req.width) / 16, Si = Ht * Wt;
    std::vector<float> z(Si * 128);
    bool loaded = false;
    if (dbg != nullptr) {
      std::ifstream zi(std::string(dbg) + "/z0.f32", std::ios::binary);
      if (zi.good()) {
        zi.read(reinterpret_cast<char*>(z.data()), std::streamsize(z.size() * sizeof(float)));
        loaded = zi.gcount() == std::streamsize(z.size() * sizeof(float));
      }
    }
    if (!loaded) {
      std::mt19937_64 rng(req.seed);
      std::normal_distribution<float> nd(0.0F, 1.0F);
      for (float& v : z) v = nd(rng);
    }
    // --- sigmas: linspace(1, 1/N, N), exponential time shift with the empirical mu, terminal 0
    const int steps = req.steps;
    const double mu = EmpiricalMu(double(Si), steps);
    std::vector<float> sig(std::size_t(steps) + 1, 0.0F);
    for (int i = 0; i < steps; ++i) {
      const double s = steps == 1 ? 1.0 : 1.0 - double(i) * (1.0 - 1.0 / steps) / double(steps - 1);
      sig[std::size_t(i)] = float(std::exp(mu) / (std::exp(mu) + (1.0 / s - 1.0)));
    }
    dump("sigmas", sig);
    dit_.SetGridWidth(Wt);
    t0 = Clock::now();
    dit::DitProfReset();
    for (int i = 0; i < steps; ++i) {
      if (cancelled && cancelled()) throw std::runtime_error("image request cancelled");
      if (!dit_.FullStep(&z, Si, txt, kTxt, sig[std::size_t(i)],
                         sig[std::size_t(i)] - sig[std::size_t(i) + 1], 5, 20,
                         nullptr, &err))
        Fail("DiT step " + std::to_string(i), err);
    }
    res.metrics.denoise_ms = Ms(t0);
    if (std::getenv("NPU_DIT_PROF") != nullptr)
      dit::DitProfPrint("flux-denoise");
    dit_.ReleaseScratch();
    retention_.DitPacked();
    dump("zfinal", z);
    // --- BN de-normalise, unpatchify (c = c'*4 + ph*2 + pw), VAE decode
    t0 = Clock::now();
    const std::size_t Hl = Ht * 2, Wl = Wt * 2;
    std::vector<float> lat(32 * Hl * Wl);
    for (std::size_t ht = 0; ht < Ht; ++ht)
      for (std::size_t wt = 0; wt < Wt; ++wt)
        for (std::size_t c = 0; c < 128; ++c) {
          const std::size_t cp = c / 4, ph = (c / 2) % 2, pw = c % 2;
          lat[(cp * Hl + ht * 2 + ph) * Wl + wt * 2 + pw] = z[(ht * Wt + wt) * 128 + c] * bn_std_[c] + bn_mean_[c];
        }
    dump("lat", lat);
    std::vector<float> img;
    if (!vae_.Decode(lat, Hl, Wl, &img, nullptr, &err)) Fail("VAE decode", err);
    dump("img", img);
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
  FluxNpuBackend() = default;
  static constexpr std::size_t kTxt = 512;
  // tap(k) = output of decoder layer k = HF hidden_states[k+1]; the pipeline takes hidden_states[9,18,27].
  static constexpr std::size_t kTap0 = 8;
  static double EmpiricalMu(double seq, int steps) {  // diffusers compute_empirical_mu
    const double a1 = 8.73809524e-05, b1 = 1.89833333, a2 = 0.00016927, b2 = 0.45666666;
    if (seq > 4300) return a2 * seq + b2;
    const double m200 = a2 * seq + b2, m10 = a1 * seq + b1;
    const double a = (m200 - m10) / 190.0, b = m200 - 200.0 * a;
    return a * steps + b;
  }
  std::shared_ptr<NpuQuantGemmEngine> engine_;
  models::qwen3_asr::Tokenizer tok_;
  TeNpuDecoder te_;
  NpuShardReader te_rd_;
  dit::FluxDitNpu dit_;
  TeRetention retention_;
  std::vector<std::uint32_t> txt_ids_;
  std::vector<float> txt_;
  NpuVaeDecoder vae_;
  std::vector<float> bn_mean_, bn_std_;
  std::mutex mu_;
};

// MOSS-Image-SFT: Qwen3.5 text encoder (final normed hidden) ->
// _TextProjection -> 42-layer joint DiT (CFG 3.0, negative branch skips
// layer 22) -> FLUX.2 VAE (bn denorm + 2x2 unpack). Mirrors
// pipeline_moss_image.py including the training-grid-snapped scheduler.
class MossNpuBackend final : public ImageBackend {
 public:
  static std::unique_ptr<MossNpuBackend> Create(const std::filesystem::path& dir, std::string* err) {
    auto b = std::unique_ptr<MossNpuBackend>(new MossNpuBackend());
    b->engine_ = graph::SharedQuantEngine(err);
    if (b->engine_ == nullptr) return nullptr;
    const std::string d = dir.string();
    const char* mode_env = std::getenv("MBUFO_MOSS_QUANT");
    b->mode_ = (mode_env != nullptr && std::string(mode_env) == "q8")
                   ? NpuQuantMode::kQ8Bfp16
                   : NpuQuantMode::kQ4Q4nx;
    if (b->mode_ == NpuQuantMode::kQ4Q4nx)
      b->retention_.SetSizes(4600, 3000);
    else
      b->retention_.SetSizes(8300, 5400);
    if (!models::qwen3_asr::Tokenizer::Load(dir / "tokenizer", &b->tok_, err)) return nullptr;
    TeDecodeConfig tc;
    tc.layers_prefix = "language_model.layers";
    tc.norm_key = "language_model.norm.weight";
    tc.embed_key = "language_model.embed_tokens.weight";
    tc.layers = 32;
    tc.hidden = 4096;
    tc.inter = 12288;
    tc.n_heads = 16;
    tc.n_kv_heads = 4;
    tc.head_dim = 256;
    tc.rms_eps = 1.0e-6F;
    tc.rope_theta = 10000000.0F;
    tc.max_seq = 4096;
    tc.layer_types = {"linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention",
                      "linear_attention", "linear_attention", "linear_attention", "full_attention"};
    tc.gdn_num_k_heads = 16;
    tc.gdn_num_v_heads = 32;
    tc.gdn_key_dim = 128;
    tc.gdn_val_dim = 128;
    tc.gdn_conv_kernel = 4;
    tc.rotary_factor = 0.25F;
    tc.attn_output_gate = true;
    tc.rms_zero_centered = true;
    if (!b->te_.Open(d + "/text_encoder", b->engine_.get(), b->mode_, tc, err)) return nullptr;
    if (!NpuShardReader::OpenDir(d + "/text_encoder", &b->te_rd_, err)) return nullptr;
    if (!b->dit_.Open(d + "/transformer", b->engine_.get(), b->mode_, {}, err)) return nullptr;
    if (!b->vae_.Open(d + "/vae", b->engine_.get(), err)) return nullptr;
    if (b->vae_.latent_channels() != 32) { if (err) *err = "MOSS VAE must have 32 latent channels"; return nullptr; }
    NpuShardReader vr;
    if (!NpuShardReader::OpenDir(d + "/vae", &vr, err)) return nullptr;
    std::vector<float> var;
    if (!vr.ReadF32("bn.running_mean", 128, &b->bn_mean_, err) || !vr.ReadF32("bn.running_var", 128, &var, err))
      return nullptr;
    b->bn_std_.resize(128);
    for (std::size_t i = 0; i < 128; ++i) b->bn_std_[i] = std::sqrt(var[i] + 1.0e-4F);
    return b;
  }

  const char* name() const noexcept override { return "npu"; }
  // Operator-chosen default: 9 steps. Ladder test at 512px (same
  // prompt/seed, 50..2 steps): 12 and 10 steps are visually lossless
  // vs the 50-step reference (sharpness stats within ~10%), 8 steps
  // is still acceptable with mild softening, <=6 degrades visibly.
  // A second ladder (two prompts, 12..8 steps) found 9 on par with 12.
  // Upstream pipeline default is 50; callers can pass steps explicitly.
  int default_steps() const noexcept override { return 9; }
  int default_side() const noexcept override { return 512; }
  void Warmup(const CancellationCheck& cancelled) override {
    (void)Generate(WarmupRequest(), cancelled);
  }

  Result Generate(const Request& req, const CancellationCheck& cancelled) override {
    if (!req.images.empty())
      throw std::invalid_argument("MOSS-Image image editing is not supported");
    if (req.width % 16 != 0 || req.height % 16 != 0)
      throw std::invalid_argument("MOSS-Image size must be a multiple of 16");
    std::lock_guard<std::mutex> lock(mu_);
    const auto t_all = Clock::now();
    std::string err;
    Result res;
    const char* dbg = std::getenv("MBUFO_IMAGE_DEBUG_DIR");
    auto dump = [&](const char* n, const std::vector<float>& v) {
      if (dbg == nullptr) return;
      std::ofstream o(std::string(dbg) + "/" + n + ".f32", std::ios::binary);
      o.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
    };
    // --- text encoder: chat template (enable_thinking=True), unpadded
    auto t0 = Clock::now();
    auto encode = [&](const std::string& prompt, std::vector<float>* cond) {
      const std::string text = "<|im_start|>user\n" + prompt +
                               "<|im_end|>\n<|im_start|>assistant\n<think>\n";
      std::vector<std::uint32_t> ids = tok_.Encode(text);
      if (ids.size() > 4096) ids.resize(4096);
      if (ids.empty()) throw std::invalid_argument("empty prompt");
      std::vector<float> erows;
      if (!te_rd_.GatherRowsF32("language_model.embed_tokens.weight", ids, 4096, &erows, &err))
        Fail("embedding gather", err);
      if (!te_.Encode(erows, ids.size(), cond, nullptr, &err)) Fail("text encoder", err);
      return ids.size();
    };
    if (neg_cond_.empty() || cond_.empty() || cond_prompt_ != req.prompt)
      retention_.BeforeEncode(&te_);
    // The negative branch always encodes the empty prompt, and repeated
    // prompts (seed / size sweeps) reuse the last encoding.
    if (neg_cond_.empty()) {
      std::vector<float> c;
      n_neg_ = encode("", &c);
      neg_cond_ = std::move(c);
    }
    if (cond_.empty() || cond_prompt_ != req.prompt) {
      std::vector<float> c;
      const std::size_t n = encode(req.prompt, &c);
      cond_ = std::move(c);
      cond_prompt_ = req.prompt;
      n_cond_ = n;
    }
    retention_.AfterEncode(&te_);
    const std::vector<float>&cond = cond_, &neg_cond = neg_cond_;
    const std::size_t n_cond = n_cond_, n_neg = n_neg_;
    dump("cond", cond);
    const std::size_t Ht = std::size_t(req.height) / 16, Wt = std::size_t(req.width) / 16, Si = Ht * Wt;
    std::vector<float> txt_pos, txt_neg;
    if (!dit_.EncodeContext(cond, n_cond, Ht, Wt, &txt_pos, nullptr, &err)) Fail("context embed", err);
    if (!dit_.EncodeContext(neg_cond, n_neg, Ht, Wt, &txt_neg, nullptr, &err)) Fail("neg context embed", err);
    res.metrics.prompt_ms = Ms(t0);
    if (cancelled && cancelled()) throw std::runtime_error("image request cancelled");
    // --- latents [Si, 128] fp32
    std::vector<float> z(Si * 128);
    bool loaded = false;
    if (dbg != nullptr) {
      std::ifstream zi(std::string(dbg) + "/z0_moss.f32", std::ios::binary);
      if (zi.good()) {
        zi.read(reinterpret_cast<char*>(z.data()), std::streamsize(z.size() * sizeof(float)));
        loaded = zi.gcount() == std::streamsize(z.size() * sizeof(float));
      }
    }
    if (!loaded) {
      std::mt19937_64 rng(req.seed);
      std::normal_distribution<float> nd(0.0F, 1.0F);
      for (float& v : z) v = nd(rng);
    }
    // --- scheduler: shift=5 grid snapped to the training (shift=1) grid
    const int steps = req.steps;
    const std::vector<double> sig = MossSigmas(steps);
    auto step_once = [&](const std::vector<float>& txt, std::size_t st, double t, float dt,
                         const std::vector<std::uint32_t>& skip, std::vector<float>* vel) {
      // FullStep integrates in place; run on a copy to read the velocity.
      std::vector<float> tmp = z;
      if (!dit_.FullStep(&tmp, Si, Ht, Wt, txt, st, t * 1000.0, dt, skip,
                         nullptr, &err))
        Fail("DiT step", err);
      vel->assign(tmp.size(), 0.0F);
      for (std::size_t i = 0; i < tmp.size(); ++i)
        (*vel)[i] = (z[i] - tmp[i]) / dt;
    };
    t0 = Clock::now();
    dit::DitProfReset();
    const float guidance = 3.0F;
    const std::vector<std::uint32_t> uncond_skip = {22};
    for (int i = 0; i < steps; ++i) {
      if (cancelled && cancelled()) throw std::runtime_error("image request cancelled");
      const double t = sig[std::size_t(i)];
      const float dt = float(sig[std::size_t(i)] - sig[std::size_t(i) + 1]);
      // timestep fed to the DiT is sigma*1000 (scheduler timesteps), below.
      std::vector<float> vpos, vneg;
      // The branches are independent. Alternating their order keeps the
      // attention kernel, patched per sequence length, across step borders.
      const auto pos = [&] { step_once(txt_pos, n_cond, t, dt, {}, &vpos); };
      const auto neg = [&] {
        step_once(txt_neg, n_neg, t, dt, uncond_skip, &vneg);
      };
      if (i % 2 == 0) {
        pos();
        neg();
      } else {
        neg();
        pos();
      }
      for (std::size_t k = 0; k < z.size(); ++k) {
        const float v = vneg[k] + guidance * (vpos[k] - vneg[k]);
        z[k] -= dt * v;
      }
    }
    res.metrics.denoise_ms = Ms(t0);
    if (std::getenv("NPU_DIT_PROF") != nullptr)
      dit::DitProfPrint("moss-denoise");
    dit_.ReleaseScratch();
    retention_.DitPacked();
    dump("zfinal", z);
    // --- BN denorm + 2x2 unpack -> VAE decode ([32, 2Ht, 2Wt])
    t0 = Clock::now();
    const std::size_t Hl = Ht * 2, Wl = Wt * 2;
    std::vector<float> lat(32 * Hl * Wl);
    for (std::size_t ht = 0; ht < Ht; ++ht)
      for (std::size_t wt = 0; wt < Wt; ++wt)
        for (std::size_t c = 0; c < 128; ++c) {
          const std::size_t cp = c / 4, ph = (c / 2) % 2, pw = c % 2;
          lat[(cp * Hl + ht * 2 + ph) * Wl + wt * 2 + pw] = z[(ht * Wt + wt) * 128 + c] * bn_std_[c] + bn_mean_[c];
        }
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
  MossNpuBackend() = default;
  // MOSSImageScheduler: linspace grid at shift 5, each sigma snapped to the
  // nearest training-grid (shift 1) value, unique-consecutive, terminal 0.
  static std::vector<double> MossSigmas(int steps) {
    constexpr double kTotal = 1000.0;
    const auto grid = [](int count, double shift) {
      std::vector<double> out;
      const double lower = shift / (kTotal + shift - 1.0);
      for (int i = 0; i < count; ++i) {
        const double v = count == 1 ? 1.0 : 1.0 + (lower - 1.0) * double(i) / double(count - 1);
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
        if (diff < best_diff) { best_diff = diff; best = i; }
      }
      if (snapped.empty() || snapped.back() != training[best]) snapped.push_back(training[best]);
    }
    snapped.push_back(0.0);
    return snapped;
  }
  std::shared_ptr<NpuQuantGemmEngine> engine_;
  NpuQuantMode mode_ = NpuQuantMode::kQ8Bfp16;
  models::qwen3_asr::Tokenizer tok_;
  TeNpuDecoder te_;
  NpuShardReader te_rd_;
  dit::MossDitNpu dit_;
  TeRetention retention_;
  std::string cond_prompt_;
  std::vector<float> cond_, neg_cond_;
  std::size_t n_cond_ = 0, n_neg_ = 0;
  NpuVaeDecoder vae_;
  std::vector<float> bn_mean_, bn_std_;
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
    case ImageFamily::kMossImage: {
      auto b = MossNpuBackend::Create(dir, &err);
      if (!b && error != nullptr) *error = err;
      return b;
    }
    case ImageFamily::kFlux2Klein: {
      auto b = FluxNpuBackend::Create(dir, &err);
      if (!b && error != nullptr) *error = err;
      return b;
    }
    case ImageFamily::kQwenImage:
      break;
  }
  if (error != nullptr) *error = "Qwen-Image has no NPU backend";
  return nullptr;
}

}  // namespace mbufo::server