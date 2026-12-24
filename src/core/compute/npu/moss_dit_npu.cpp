// MOSS-Image DiT NPU path. True port of pipeline_moss_image.py:
// RMSNorm blocks with one shared AdaLN modulation, joint [img; txt]
// attention with MOSS 4-axis rotate-half RoPE, SiTU FFN, and the
// negative-branch layer-skip option. All GEMMs on the NPU quant engine;
// norms/RoPE/activations/softmax on the host in FP32.

#include "src/core/compute/npu/moss_dit_npu.hpp"

#include <cmath>
#include <cstdlib>

#include "src/core/compute/npu/npu_host_adaln.hpp"

namespace mbufo::core::npu::dit {
namespace {

// _situ(hidden, gate) = (4*tanh(gate/4)*sigmoid(gate)) * (25*tanh(hidden/25))
inline float Situ(float hidden, float gate) {
  const float g = 4.0F * std::tanh(gate / 4.0F) / (1.0F + std::exp(-gate));
  return g * (25.0F * std::tanh(hidden / 25.0F));
}

// NOTE: no SituRows helper: applying Situ in place then resize() would
// keep whole [hidden|gate] row pairs instead of compacting hidden halves.

// Per-head-dim RMSNorm (q_norm/k_norm): weight [head_dim] broadcast per head.
void HeadRmsNorm(std::vector<float>* qkv, std::size_t rows, std::size_t dim,
                 std::size_t heads, std::size_t head_dim, const float* weight,
                 float eps) {
  PoolFor(
      rows,
      [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
          float* base = qkv->data() + r * dim;
          for (std::size_t h = 0; h < heads; ++h) {
            float* row = base + h * head_dim;
            double ss = 0.0;
            for (std::size_t c = 0; c < head_dim; ++c) {
              ss += static_cast<double>(row[c]) * static_cast<double>(row[c]);
            }
            const float inv =
                static_cast<float>(1.0 / std::sqrt(ss / head_dim + eps));
            for (std::size_t c = 0; c < head_dim; ++c) {
              row[c] = row[c] * inv * weight[c];
            }
          }
        }
      },
      16);
}

// MOSS _rotate: rotate-half (NeoX) form. Tables hold [sin|cos] each of
// length head_dim/2; x[a|b] -> x*cos + [-b|a]*sin.
void RotateHalfApply(std::vector<float>* qkv, std::size_t rows, std::size_t dim,
                     std::size_t heads, std::size_t head_dim,
                     const float* sin_t, const float* cos_t) {
  const std::size_t half = head_dim / 2u;
  PoolFor(
      rows,
      [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
          float* base = qkv->data() + r * dim;
          const float* sn = sin_t + r * half;
          const float* cs = cos_t + r * half;
          for (std::size_t h = 0; h < heads; ++h) {
            float* row = base + h * head_dim;
            for (std::size_t c = 0; c < half; ++c) {
              const float a = row[c];
              const float b = row[half + c];
              row[c] = a * cs[c] - b * sn[c];
              row[half + c] = b * cs[c] + a * sn[c];
            }
          }
        }
      },
      16);
}

// AdaLN modulate + gated residual, MOSS order/sign conventions kept local.
void Modulate(std::vector<float>* x, std::size_t rows, std::size_t dim,
              const float* scale, const float* shift) {
  AdaLnModulate(x->data(), rows, dim, scale, shift);
}

void GatedAdd(std::vector<float>* h, const std::vector<float>& y,
              std::size_t rows, std::size_t dim, const float* gate) {
  GatedResidualAdd(h->data(), y.data(), rows, dim, gate, false);
}

}  // namespace

bool MossDitNpu::Open(const std::string& transformer_dir,
                      NpuQuantGemmEngine* engine, NpuQuantMode mode,
                      const MossDitConfig& config, std::string* error) {
  if (engine == nullptr || !engine->ready()) {
    if (error != nullptr)
      *error = "NPU engine not ready";
    return false;
  }
  if (!NpuShardReader::OpenDir(transformer_dir, &reader_, error))
    return false;
  engine_ = engine;
  mode_ = mode;
  cfg_ = config;
  lin_.Bind(&reader_, engine_, mode_);
  return true;
}

bool MossDitNpu::TimestepEmbed(double timestep, std::vector<float>* temb,
                               double* npu_ms, std::string* error) {
  // Sinusoid in float64, frequencies 10000^(-i/half), [cos|sin] concat.
  const std::size_t half = cfg_.freq_dim / 2u;
  std::vector<float> emb(cfg_.freq_dim);
  for (std::size_t i = 0; i < half; ++i) {
    const double freq =
        std::pow(10000.0, -static_cast<double>(i) / (double)half);
    const double phase = timestep * freq;
    emb[i] = static_cast<float>(std::cos(phase));
    emb[half + i] = static_cast<float>(std::sin(phase));
  }
  std::vector<float> t1;
  if (!lin_.Run("time_embedding.0.weight", "time_embedding.0.bias", emb, 1,
                cfg_.d, cfg_.freq_dim, &t1, npu_ms, error)) {
    return false;
  }
  SiluInPlace(t1);
  return lin_.Run("time_embedding.2.weight", "time_embedding.2.bias", t1, 1,
                  cfg_.d, cfg_.d, temb, npu_ms, error);
}

bool MossDitNpu::Modulations(std::span<const float> temb,
                             std::vector<float>* mod,
                             std::vector<float>* head_mod, double* npu_ms,
                             std::string* error) {
  if (temb.size() < cfg_.d) {
    if (error != nullptr)
      *error = "bad temb";
    return false;
  }
  if (!lin_.Run("shared_block_modulation.weight",
                "shared_block_modulation.bias", temb, 1, 6 * cfg_.d, cfg_.d,
                mod, npu_ms, error)) {
    return false;
  }
  return lin_.Run("video_head_modulation.weight", "video_head_modulation.bias",
                  temb, 1, 2 * cfg_.d, cfg_.d, head_mod, npu_ms, error);
}

bool MossDitNpu::XEmbed(std::span<const float> z, std::size_t patches,
                        std::vector<float>* img, double* npu_ms,
                        std::string* error) {
  return lin_.Run("video_embedder.weight", "video_embedder.bias", z, patches,
                  cfg_.d, cfg_.latent_channels, img, npu_ms, error);
}

void MossDitNpu::BuildRopeTables(std::size_t Si, std::size_t St,
                                 std::size_t grid_h, std::size_t grid_w,
                                 std::vector<float>* cos_t,
                                 std::vector<float>* sin_t) const {
  const std::size_t S = Si + St;
  const std::size_t half = cfg_.head_dim / 2u;
  const std::size_t bands = half / 4u;  // head_dim/8
  cos_t->assign(S * half, 0.0F);
  sin_t->assign(S * half, 0.0F);
  std::vector<double> freq(bands);
  for (std::size_t i = 0; i < bands; ++i) {
    const double exponent = static_cast<double>(i) / static_cast<double>(bands);
    freq[i] = 1.0 / std::pow((double)cfg_.rope_base, exponent);
  }
  const auto fill = [&](std::size_t row, const double coords[4]) {
    float* co = cos_t->data() + row * half;
    float* sn = sin_t->data() + row * half;
    for (std::size_t axis = 0; axis < 4; ++axis) {
      ++axis;  // placeholder no-op to keep structure clear
      break;
    }
    std::size_t k = 0;
    for (std::size_t axis = 0; axis < 4; ++axis) {
      for (std::size_t b = 0; b < bands; ++b, ++k) {
        const double phase = coords[axis] * freq[b];
        sn[k] = static_cast<float>(std::sin(phase));
        co[k] = static_cast<float>(std::cos(phase));
      }
    }
  };
  for (std::size_t t = 0; t < Si; ++t) {
    const double h = (double)(t / grid_w) - ((double)grid_h - 1.0) / 2.0;
    const double w = (double)(t % grid_w) - ((double)grid_w - 1.0) / 2.0;
    const double coords[4] = {0.0, (double)St, h, w};
    fill(t, coords);
  }
  for (std::size_t l = 0; l < St; ++l) {
    const double coords[4] = {0.0, (double)l, 0.0, 0.0};
    fill(Si + l, coords);
  }
}

bool MossDitNpu::EncodeContext(std::span<const float> cond, std::size_t tokens,
                               std::size_t grid_h, std::size_t grid_w,
                               std::vector<float>* txt, double* npu_ms,
                               std::string* error) {
  const std::size_t D = cfg_.d;
  if (!lin_.Run("text_embedder.proj.weight", "text_embedder.proj.bias", cond,
                tokens, D, cfg_.text_dim, txt, npu_ms, error)) {
    return false;
  }
  // Text rope rows: coords (0, l, 0, 0) for l in [0, tokens).
  std::vector<float> full_cos, full_sin;
  {
    std::vector<float> cos_full, sin_full;
    // Si=0 grid gives txt rows only, but BuildRopeTables needs Si for the
    // f-coordinate (= St); with Si=0 the txt rows are fill(0+l) = (0,l,0,0).
    BuildRopeTables(0, tokens, grid_h, grid_w, &cos_full, &sin_full);
    full_cos = std::move(cos_full);
    full_sin = std::move(sin_full);
  }
  const std::size_t half = cfg_.head_dim / 2u;
  for (std::size_t bi = 0; bi < 2; ++bi) {
    const std::string p = "text_embedder.blocks." + std::to_string(bi) + ".";
    std::vector<float> n1_w, n2_w, qn_w, kn_w;
    if (!reader_.ReadF32(p + "norm1.weight", D, &n1_w, error) ||
        !reader_.ReadF32(p + "norm2.weight", D, &n2_w, error) ||
        !reader_.ReadF32(p + "q_norm.weight", cfg_.head_dim, &qn_w, error) ||
        !reader_.ReadF32(p + "k_norm.weight", cfg_.head_dim, &kn_w, error)) {
      return false;
    }
    std::vector<float> normed;
    RmsNormRows(txt->data(), n1_w.data(), tokens, D, cfg_.eps, &normed);
    std::vector<float> q, k, v;
    if (!lin_.Run(p + "qkv.weight", p + "qkv.bias", normed, tokens, 3 * D, D,
                  &q, npu_ms, error)) {
      return false;
    }
    // qkv output is token-major [t][q|k|v]: deinterleave per token.
    std::vector<float> qq(tokens * D), kk(tokens * D), vv(tokens * D);
    for (std::size_t t = 0; t < tokens; ++t) {
      const float* src = q.data() + t * 3 * D;
      std::copy(src, src + D, qq.begin() + t * D);
      std::copy(src + D, src + 2 * D, kk.begin() + t * D);
      std::copy(src + 2 * D, src + 3 * D, vv.begin() + t * D);
    }
    HeadRmsNorm(&qq, tokens, D, cfg_.heads, cfg_.head_dim, qn_w.data(),
                cfg_.eps);
    HeadRmsNorm(&kk, tokens, D, cfg_.heads, cfg_.head_dim, kn_w.data(),
                cfg_.eps);
    RotateHalfApply(&qq, tokens, D, cfg_.heads, cfg_.head_dim, full_sin.data(),
                    full_cos.data());
    RotateHalfApply(&kk, tokens, D, cfg_.heads, cfg_.head_dim, full_sin.data(),
                    full_cos.data());
    std::vector<float> ctx;
    ctx.resize(tokens * D);
    {
      HostAttentionParams hp;
      hp.n = tokens;
      hp.heads = cfg_.heads;
      hp.kv_heads = cfg_.heads;
      hp.head_dim = cfg_.head_dim;
      hp.scale = 1.0F / std::sqrt((float)cfg_.head_dim);
      HostAttention(qq.data(), kk.data(), vv.data(), hp, ctx.data());
    }
    std::vector<float> proj;
    if (!lin_.Run(p + "proj.weight", p + "proj.bias", ctx, tokens, D, D, &proj,
                  npu_ms, error)) {
      return false;
    }
    for (std::size_t i = 0; i < txt->size(); ++i) {
      (*txt)[i] += proj[i];
    }
    std::vector<float> y;
    RmsNormRows(txt->data(), n2_w.data(), tokens, D, cfg_.eps, &y);
    std::vector<float> up, gate;
    if (!lin_.Run(p + "ffn_up.weight", p + "ffn_up.bias", y, tokens, cfg_.ffn,
                  D, &up, npu_ms, error) ||
        !lin_.Run(p + "ffn_gate.weight", p + "ffn_gate.bias", y, tokens,
                  cfg_.ffn, D, &gate, npu_ms, error)) {
      return false;
    }
    PoolFor(
        tokens,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            for (std::size_t c = 0; c < cfg_.ffn; ++c) {
              up[r * cfg_.ffn + c] =
                  Situ(up[r * cfg_.ffn + c], gate[r * cfg_.ffn + c]);
            }
          }
        },
        16);
    std::vector<float> down;
    if (!lin_.Run(p + "ffn_down.weight", p + "ffn_down.bias", up, tokens, D,
                  cfg_.ffn, &down, npu_ms, error)) {
      return false;
    }
    for (std::size_t i = 0; i < txt->size(); ++i) {
      (*txt)[i] += down[i];
    }
    (void)half;
  }
  return true;
}

bool MossDitNpu::Block(std::vector<float>* x, std::size_t Si, std::size_t St,
                       std::size_t bi, const float* mod,
                       std::span<const float> rope_cos,
                       std::span<const float> rope_sin, double* npu_ms,
                       std::string* error) {
  const std::size_t D = cfg_.d;
  const std::size_t S = Si + St;
  const std::string p = "layers." + std::to_string(bi) + ".";
  const float* shift_a = mod;
  const float* scale_a = mod + D;
  const float* gate_a = mod + 2 * D;
  const float* shift_f = mod + 3 * D;
  const float* scale_f = mod + 4 * D;
  const float* gate_f = mod + 5 * D;

  std::vector<float> n1_w, n2_w, qn_w, kn_w;
  if (!reader_.ReadF32(p + "norm1.weight", D, &n1_w, error) ||
      !reader_.ReadF32(p + "norm2.weight", D, &n2_w, error) ||
      !reader_.ReadF32(p + "q_norm.weight", cfg_.head_dim, &qn_w, error) ||
      !reader_.ReadF32(p + "k_norm.weight", cfg_.head_dim, &kn_w, error)) {
    return false;
  }

  std::vector<float> y;
  RmsNormRows(x->data(), n1_w.data(), S, D, cfg_.eps, &y);
  Modulate(&y, S, D, scale_a, shift_a);
  std::vector<float> q, k, v;
  if (!lin_.Run(p + "proj.q.weight", "", y, S, D, D, &q, npu_ms, error) ||
      !lin_.Run(p + "proj.k.weight", "", y, S, D, D, &k, npu_ms, error) ||
      !lin_.Run(p + "proj.v.weight", "", y, S, D, D, &v, npu_ms, error)) {
    return false;
  }
  HeadRmsNorm(&q, S, D, cfg_.heads, cfg_.head_dim, qn_w.data(), cfg_.eps);
  HeadRmsNorm(&k, S, D, cfg_.heads, cfg_.head_dim, kn_w.data(), cfg_.eps);
  RotateHalfApply(&q, S, D, cfg_.heads, cfg_.head_dim, rope_sin.data(),
                  rope_cos.data());
  RotateHalfApply(&k, S, D, cfg_.heads, cfg_.head_dim, rope_sin.data(),
                  rope_cos.data());

  std::vector<float> ctx(S * D);
  bool attn_done = false;
  if (engine_ != nullptr && S >= 1024) {
    std::string flash_error;
    const auto t_flash = std::chrono::steady_clock::now();
    attn_done = engine_->FlashAttention(q.data(), k.data(), v.data(), S,
                                        cfg_.heads, ctx.data(), &flash_error);
    if (attn_done) {
      Prof().flash_ms += ProfMs(t_flash);
      ++Prof().flash_calls;
    } else if (std::getenv("NPU_DIT_PROF") != nullptr) {
      static thread_local bool reported = false;
      if (!reported) {
        reported = true;
        std::fprintf(stderr,
                     "[moss-attn] flash failed S=%zu heads=%zu err=%s sup=%d\n",
                     S, cfg_.heads, flash_error.c_str(),
                     int(engine_->FlashAttentionSupports(S, cfg_.heads)));
      }
    }
  }
  if (!attn_done) {
    HostAttentionParams hp;
    hp.n = S;
    hp.heads = cfg_.heads;
    hp.kv_heads = cfg_.heads;
    hp.head_dim = cfg_.head_dim;
    hp.scale = 1.0F / std::sqrt((float)cfg_.head_dim);
    const auto t_host = std::chrono::steady_clock::now();
    HostAttention(q.data(), k.data(), v.data(), hp, ctx.data());
    Prof().host_attn_ms += ProfMs(t_host);
  }
  std::vector<float> o;
  if (!lin_.Run(p + "proj.o.weight", "", ctx, S, D, D, &o, npu_ms, error)) {
    return false;
  }
  GatedAdd(x, o, S, D, gate_a);

  RmsNormRows(x->data(), n2_w.data(), S, D, cfg_.eps, &y);
  Modulate(&y, S, D, scale_f, shift_f);
  std::vector<float> ug;
  if (!lin_.Run(p + "proj.ffn_up_gate.weight", "", y, S, 2 * cfg_.ffn, D, &ug,
                npu_ms, error)) {
    return false;
  }
  // SiTU + compaction are pure per-row host work (3 transcendentals per
  // element); run them on the shared PoolFor pool like the text embedder
  // and the other DiT backends do. Serial, this loop alone was roughly
  // half of every block's wall time (S*ffn tanh/exp evaluations).
  {
    const auto t_swiglu = std::chrono::steady_clock::now();
    PoolFor(
        S,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            float* row = ug.data() + r * 2 * cfg_.ffn;
            for (std::size_t c = 0; c < cfg_.ffn; ++c) {
              row[c] = Situ(row[c], row[cfg_.ffn + c]);
            }
          }
        },
        16);
    Prof().h_swiglu_ms += ProfMs(t_swiglu);
  }
  // Compact the hidden halves to the front (resize would keep row pairs).
  {
    std::vector<float> compact(S * cfg_.ffn);
    PoolFor(
        S,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            std::copy_n(ug.data() + r * 2 * cfg_.ffn, cfg_.ffn,
                        compact.data() + r * cfg_.ffn);
          }
        },
        16);
    ug = std::move(compact);
  }
  std::vector<float> down;
  if (!lin_.Run(p + "proj.ffn_down.weight", "", ug, S, D, cfg_.ffn, &down,
                npu_ms, error)) {
    return false;
  }
  GatedAdd(x, down, S, D, gate_f);
  return true;
}

bool MossDitNpu::VelocityHead(std::span<const float> img, std::size_t Si,
                              std::span<const float> head_mod,
                              std::vector<float>* v, double* npu_ms,
                              std::string* error) {
  std::vector<float> w;
  if (!reader_.ReadF32("final_norm_video.weight", cfg_.d, &w, error)) {
    return false;
  }
  std::vector<float> y;
  RmsNormRows(img.data(), w.data(), Si, cfg_.d, cfg_.eps, &y);
  if (head_mod.size() >= 2 * cfg_.d) {
    const float* shift = head_mod.data();
    const float* scale = head_mod.data() + cfg_.d;
    AdaLnModulate(y.data(), Si, cfg_.d, scale, shift);
  }
  return lin_.Run("final_linear_video.weight", "", y, Si, cfg_.latent_channels,
                  cfg_.d, v, npu_ms, error);
}

bool MossDitNpu::FullStep(std::vector<float>* z, std::size_t Si,
                          std::size_t grid_h, std::size_t grid_w,
                          std::span<const float> txt, std::size_t St,
                          double timestep, float dt,
                          const std::vector<std::uint32_t>& skip,
                          double* npu_ms, std::string* error) {
  std::vector<float> temb;
  if (!TimestepEmbed(timestep, &temb, npu_ms, error)) {
    return false;
  }
  std::vector<float> mod, head_mod;
  if (!Modulations(temb, &mod, &head_mod, npu_ms, error)) {
    return false;
  }
  std::vector<float> img;
  if (!XEmbed(*z, Si, &img, npu_ms, error)) {
    return false;
  }
  std::vector<float> x(Si * cfg_.d + txt.size());
  std::copy(img.begin(), img.end(), x.begin());
  std::copy(txt.begin(), txt.end(), x.begin() + Si * cfg_.d);

  std::vector<float> rope_cos, rope_sin;
  BuildRopeTables(Si, St, grid_h, grid_w, &rope_cos, &rope_sin);
  for (std::size_t bi = 0; bi < cfg_.layers; ++bi) {
    bool skipped = false;
    for (const std::uint32_t s : skip) {
      if (s == bi)
        skipped = true;
    }
    if (skipped) {
      continue;
    }
    if (!Block(&x, Si, St, bi, mod.data(), rope_cos, rope_sin, npu_ms, error)) {
      return false;
    }
  }
  std::span<const float> img_rows(x.data(), Si * cfg_.d);
  std::vector<float> v;
  if (!VelocityHead(img_rows, Si, head_mod, &v, npu_ms, error)) {
    return false;
  }
  if (v.size() != Si * cfg_.latent_channels) {
    if (error != nullptr)
      *error = "velocity shape mismatch";
    return false;
  }
  for (std::size_t i = 0; i < v.size(); ++i) {
    (*z)[i] = static_cast<float>((double)(*z)[i] - (double)dt * (double)v[i]);
  }
  return true;
}

}  // namespace mbufo::core::npu::dit
