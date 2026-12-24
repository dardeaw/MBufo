// FLUX.2-klein DiT TRUE PORT of the diffusers pipeline math (P8a).
//
// Deltas vs the v1 shell-faithful port: LayerNorm (no affine), joint
// [txt;img] attention in every block, txt FFN, SiLU(temb) before modulation
// linears with [shift,scale,gate]x2 split, 4-axis adjacent-pair RoPE, raw
// gates, single-block plain-SiLU MLP, AdaLayerNormContinuous norm_out.

#include "src/core/compute/npu/flux_dit_npu.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>

#include "src/core/compute/npu/npu_host_adaln.hpp"

namespace mbufo::core::npu::dit {

bool FluxDitNpu::Open(const std::string& transformer_dir,
                      NpuQuantGemmEngine* engine, NpuQuantMode mode,
                      const FluxDitConfig& config, std::string* error) {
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

bool FluxDitNpu::TimestepEmbed(float sigma, std::vector<float>* temb,
                               double* npu_ms, std::string* error) {
  std::vector<float> t_sin;
  TimestepSinusoid(sigma, &t_sin);
  std::vector<float> t1;
  if (!lin_.Run("time_guidance_embed.timestep_embedder.linear_1.weight", "",
                t_sin, 1, cfg_.d, 256, &t1, npu_ms, error)) {
    return false;
  }
  SiluInPlace(t1);
  // NOTE: no trailing SiLU (TimestepEmbedding post_act=None).
  return lin_.Run("time_guidance_embed.timestep_embedder.linear_2.weight", "",
                  t1, 1, cfg_.d, cfg_.d, temb, npu_ms, error);
}

bool FluxDitNpu::Modulations(std::span<const float> temb, FluxModulations* mod,
                             double* npu_ms, std::string* error) {
  if (temb.size() < cfg_.d) {
    if (error != nullptr)
      *error = "bad temb";
    return false;
  }
  // Flux2Modulation.forward: SiLU(temb) BEFORE the linear.
  std::vector<float> act(temb.begin(), temb.end());
  SiluInPlace(act);
  return lin_.Run("double_stream_modulation_img.linear.weight", "", act, 1,
                  6 * cfg_.d, cfg_.d, &mod->img, npu_ms, error) &&
         lin_.Run("double_stream_modulation_txt.linear.weight", "", act, 1,
                  6 * cfg_.d, cfg_.d, &mod->txt, npu_ms, error) &&
         lin_.Run("single_stream_modulation.linear.weight", "", act, 1,
                  3 * cfg_.d, cfg_.d, &mod->sgl, npu_ms, error);
}

bool FluxDitNpu::EncodeContext(std::span<const float> cond7680,
                               std::size_t tokens, std::vector<float>* txt,
                               double* npu_ms, std::string* error) {
  return lin_.Run("context_embedder.weight", "", cond7680, tokens, cfg_.d, 7680,
                  txt, npu_ms, error);
}

bool FluxDitNpu::XEmbed(std::span<const float> z, std::size_t patches,
                        std::vector<float>* img, double* npu_ms,
                        std::string* error) {
  return lin_.Run("x_embedder.weight", "", z, patches, cfg_.d, 128, img, npu_ms,
                  error);
}

void FluxDitNpu::BuildRopeTables(std::size_t St, std::size_t Si,
                                 std::vector<float>* cos_t,
                                 std::vector<float>* sin_t) const {
  const std::size_t S = St + Si;
  std::vector<std::int32_t> ids(S * 4u, 0);
  for (std::size_t l = 0; l < St; ++l) {
    ids[l * 4u + 3u] = static_cast<std::int32_t>(l);
  }
  // Row-major patch grid: a square grid of side sqrt(Si) (8 for the 8x8 gate,
  // 64 for 1024x1024); anything else keeps the historical width of 8.
  std::size_t gw = 8;
  for (std::size_t s = 1; s * s <= Si; ++s)
    if (s * s == Si)
      gw = s;
  if (grid_w_ != 0)
    gw = grid_w_;
  for (std::size_t t = 0; t < Si; ++t) {
    const std::size_t h = t / gw;
    const std::size_t w = t % gw;
    std::int32_t* row = ids.data() + (St + t) * 4u;
    row[1] = static_cast<std::int32_t>(h);
    row[2] = static_cast<std::int32_t>(w);
  }
  FluxRopeTables(ids, S, cfg_.rope_axes, 4u, (double)cfg_.rope_theta, cos_t,
                 sin_t);
}

bool FluxDitNpu::DoubleBlock(std::vector<float>* img, std::vector<float>* txt,
                             std::size_t Si, std::size_t St, std::size_t bi,
                             std::span<const float> mod_img,
                             std::span<const float> mod_txt,
                             std::span<const float> rope_cos,
                             std::span<const float> rope_sin, double* npu_ms,
                             std::string* error) {
  const std::size_t D = cfg_.d;
  const std::size_t S = St + Si;
  const std::string p = "transformer_blocks." + std::to_string(bi) + ".";
  const std::size_t hd = cfg_.head_dim;
  const float* nq_w = small_.Get(reader_, p + "attn.norm_q.weight", hd, error);
  const float* nk_w = small_.Get(reader_, p + "attn.norm_k.weight", hd, error);
  const float* naq_w =
      small_.Get(reader_, p + "attn.norm_added_q.weight", hd, error);
  const float* nak_w =
      small_.Get(reader_, p + "attn.norm_added_k.weight", hd, error);
  if (nq_w == nullptr || nk_w == nullptr || naq_w == nullptr ||
      nak_w == nullptr) {
    return false;
  }
  // mod split: [shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp]
  const float* ish = mod_img.data();
  const float* isc = mod_img.data() + D;
  const float* imgate = mod_img.data() + 2u * D;
  const float* fsh = mod_img.data() + 3u * D;
  const float* fsc = mod_img.data() + 4u * D;
  const float* fgate = mod_img.data() + 5u * D;
  const float* tsh = mod_txt.data();
  const float* tsc = mod_txt.data() + D;
  const float* tgate = mod_txt.data() + 2u * D;
  const float* tfsh = mod_txt.data() + 3u * D;
  const float* tfsc = mod_txt.data() + 4u * D;
  const float* tfgate = mod_txt.data() + 5u * D;

  Scratch& s = scratch_;
  // Joint [txt; img] attention.
  s.q.resize(S * D);
  s.k.resize(S * D);
  s.v.resize(S * D);
  const auto project = [&](const char* name, const std::vector<float>& in,
                           std::size_t rows, std::size_t off,
                           std::vector<float>* dst) {
    if (!lin_.Run(p + name, "", in, rows, D, D, &s.out, npu_ms, error))
      return false;
    CopyRows(s.out.data(), D, dst->data() + off * D, D, rows, D);
    return true;
  };
  LayerNormRows(img->data(), Si, D, cfg_.eps, &s.in);
  AdaLnModulate(s.in.data(), Si, D, isc, ish);
  if (!project("attn.to_q.weight", s.in, Si, St, &s.q) ||
      !project("attn.to_k.weight", s.in, Si, St, &s.k) ||
      !project("attn.to_v.weight", s.in, Si, St, &s.v)) {
    return false;
  }
  LayerNormRows(txt->data(), St, D, cfg_.eps, &s.in);
  AdaLnModulate(s.in.data(), St, D, tsc, tsh);
  if (!project("attn.add_q_proj.weight", s.in, St, 0, &s.q) ||
      !project("attn.add_k_proj.weight", s.in, St, 0, &s.k) ||
      !project("attn.add_v_proj.weight", s.in, St, 0, &s.v)) {
    return false;
  }
  const auto t_pre = std::chrono::steady_clock::now();
  const float* cs = rope_cos.data();
  const float* sn = rope_sin.data();
  HeadNormRope(s.q.data(), St, cfg_.heads, hd, naq_w, cs, sn, cfg_.eps);
  HeadNormRope(s.k.data(), St, cfg_.heads, hd, nak_w, cs, sn, cfg_.eps);
  HeadNormRope(s.q.data() + St * D, Si, cfg_.heads, hd, nq_w, cs + St * hd,
               sn + St * hd, cfg_.eps);
  HeadNormRope(s.k.data() + St * D, Si, cfg_.heads, hd, nk_w, cs + St * hd,
               sn + St * hd, cfg_.eps);
  Prof().attn_pre_ms += ProfMs(t_pre);
  SquareAttention(s.q.data(), s.k.data(), s.v.data(), S, cfg_.heads, hd, &s.ctx,
                  engine_);
  const std::span<const float> ctx(s.ctx);
  if (!lin_.Run(p + "attn.to_out.0.weight", "", ctx.subspan(St * D, Si * D), Si,
                D, D, &s.out, npu_ms, error)) {
    return false;
  }
  GatedResidualAdd(img->data(), s.out.data(), Si, D, imgate, false);
  if (!lin_.Run(p + "attn.to_add_out.weight", "", ctx.first(St * D), St, D, D,
                &s.out, npu_ms, error)) {
    return false;
  }
  GatedResidualAdd(txt->data(), s.out.data(), St, D, tgate, false);

  // SwiGLU FFN of one stream.
  const auto feed_forward = [&](const char* name, std::vector<float>* x,
                                std::size_t rows, const float* scale,
                                const float* shift, const float* gate) {
    LayerNormRows(x->data(), rows, D, cfg_.eps, &s.in);
    AdaLnModulate(s.in.data(), rows, D, scale, shift);
    if (!lin_.Run(p + name + ".linear_in.weight", "", s.in, rows, 6 * D, D,
                  &s.wide, npu_ms, error)) {
      return false;
    }
    const auto t_act = std::chrono::steady_clock::now();
    s.act.resize(rows * 3 * D);
    PoolFor(
        rows,
        [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            const float* row = s.wide.data() + r * 6 * D;
            SwigluRow(row, row + 3 * D, s.act.data() + r * 3 * D, 3 * D);
          }
        },
        16);
    Prof().h_swiglu_ms += ProfMs(t_act);
    if (!lin_.Run(p + name + ".linear_out.weight", "", s.act, rows, D, 3 * D,
                  &s.out, npu_ms, error)) {
      return false;
    }
    GatedResidualAdd(x->data(), s.out.data(), rows, D, gate, false);
    return true;
  };
  return feed_forward("ff", img, Si, fsc, fsh, fgate) &&
         feed_forward("ff_context", txt, St, tfsc, tfsh, tfgate);
}

bool FluxDitNpu::SingleBlock(std::vector<float>* joint, std::size_t Sj,
                             std::size_t bi, std::span<const float> mod_sgl,
                             std::span<const float> rope_cos,
                             std::span<const float> rope_sin, double* npu_ms,
                             std::string* error) {
  const std::size_t D = cfg_.d;
  const std::string p =
      "single_transformer_blocks." + std::to_string(bi) + ".attn.";
  const std::size_t hd = cfg_.head_dim;
  const float* nq_w = small_.Get(reader_, p + "norm_q.weight", hd, error);
  const float* nk_w = small_.Get(reader_, p + "norm_k.weight", hd, error);
  if (nq_w == nullptr || nk_w == nullptr)
    return false;
  const float* shift = mod_sgl.data();
  const float* scale = mod_sgl.data() + D;
  const float* gate = mod_sgl.data() + 2u * D;
  Scratch& s = scratch_;
  LayerNormRows(joint->data(), Sj, D, cfg_.eps, &s.in);
  AdaLnModulate(s.in.data(), Sj, D, scale, shift);
  if (!lin_.Run(p + "to_qkv_mlp_proj.weight", "", s.in, Sj, 9 * D, D, &s.wide,
                npu_ms, error)) {
    return false;
  }
  const auto t_pre = std::chrono::steady_clock::now();
  s.q.resize(Sj * D);
  s.k.resize(Sj * D);
  s.v.resize(Sj * D);
  CopyRows(s.wide.data(), 9 * D, s.q.data(), D, Sj, D);
  CopyRows(s.wide.data() + D, 9 * D, s.k.data(), D, Sj, D);
  CopyRows(s.wide.data() + 2 * D, 9 * D, s.v.data(), D, Sj, D);
  HeadNormRope(s.q.data(), Sj, cfg_.heads, hd, nq_w, rope_cos.data(),
               rope_sin.data(), cfg_.eps);
  HeadNormRope(s.k.data(), Sj, cfg_.heads, hd, nk_w, rope_cos.data(),
               rope_sin.data(), cfg_.eps);
  Prof().attn_pre_ms += ProfMs(t_pre);
  SquareAttention(s.q.data(), s.k.data(), s.v.data(), Sj, cfg_.heads, hd,
                  &s.ctx, engine_);
  // MLP: SwiGLU over the fused halves (gate=r[9216:18432], up=r[18432:27648]).
  const auto t_act = std::chrono::steady_clock::now();
  s.act.resize(Sj * 4 * D);
  PoolFor(
      Sj,
      [&](std::size_t t0, std::size_t t1) {
        for (std::size_t t = t0; t < t1; ++t) {
          const float* r = s.wide.data() + t * 9 * D;
          float* dst = s.act.data() + t * 4 * D;
          std::copy(s.ctx.data() + t * D, s.ctx.data() + (t + 1) * D, dst);
          SwigluRow(r + 3 * D, r + 6 * D, dst + D, 3 * D);
        }
      },
      16);
  Prof().h_swiglu_ms += ProfMs(t_act);
  if (!lin_.Run(p + "to_out.weight", "", s.act, Sj, D, 4 * D, &s.out, npu_ms,
                error)) {
    return false;
  }
  GatedResidualAdd(joint->data(), s.out.data(), Sj, D, gate, false);
  return true;
}

bool FluxDitNpu::DenoiseBlocks(std::vector<float>* img, std::vector<float>* txt,
                               std::size_t Si, std::size_t St,
                               const FluxModulations& mod,
                               const std::vector<float>& rope_cos,
                               const std::vector<float>& rope_sin,
                               std::size_t n_double, std::size_t n_single,
                               double* npu_ms, std::string* error) {
  for (std::size_t bi = 0; bi < n_double; ++bi) {
    if (!DoubleBlock(img, txt, Si, St, bi, mod.img, mod.txt, rope_cos, rope_sin,
                     npu_ms, error)) {
      return false;
    }
  }
  // Joint [txt; img] stream for single blocks.
  std::vector<float> joint((St + Si) * cfg_.d);
  std::copy(txt->begin(), txt->end(), joint.begin());
  std::copy(img->begin(), img->end(), joint.begin() + St * cfg_.d);
  for (std::size_t bi = 0; bi < n_single; ++bi) {
    if (!SingleBlock(&joint, St + Si, bi, mod.sgl, rope_cos, rope_sin, npu_ms,
                     error)) {
      return false;
    }
  }
  std::copy(joint.begin(), joint.begin() + St * cfg_.d, txt->begin());
  std::copy(joint.begin() + St * cfg_.d, joint.end(), img->begin());
  return true;
}

bool FluxDitNpu::VelocityHead(std::span<const float> img, std::size_t Si,
                              std::span<const float> temb,
                              std::vector<float>* v, double* npu_ms,
                              std::string* error) {
  const std::size_t D = cfg_.d;
  // AdaLayerNormContinuous: SiLU(temb) -> linear -> chunk(shift, scale).
  std::vector<float> act(temb.begin(), temb.end());
  SiluInPlace(act);
  std::vector<float> nout_mod;
  if (!lin_.Run("norm_out.linear.weight", "", act, 1, 2 * D, D, &nout_mod,
                npu_ms, error)) {
    return false;
  }
  // AdaLayerNormContinuous: chunk is (scale, shift), NOT (shift, scale).
  std::vector<float> n_img;
  LayerNormRows(img.data(), Si, D, cfg_.eps, &n_img);
  AdaLnModulate(n_img.data(), Si, D, nout_mod.data(), nout_mod.data() + D);
  return lin_.Run("proj_out.weight", "", n_img, Si, 128, D, v, npu_ms, error);
}

bool FluxDitNpu::FullStep(std::vector<float>* z, std::size_t Si,
                          std::span<const float> txt, std::size_t St,
                          float sigma, float dt, std::size_t n_double,
                          std::size_t n_single, double* npu_ms,
                          std::string* error) {
  std::vector<float> temb;
  if (!TimestepEmbed(sigma, &temb, npu_ms, error))
    return false;
  FluxModulations mod;
  if (!Modulations(temb, &mod, npu_ms, error))
    return false;
  std::vector<float> rope_cos, rope_sin;
  BuildRopeTables(St, Si, &rope_cos, &rope_sin);
  std::vector<float> img;
  if (!XEmbed(*z, Si, &img, npu_ms, error))
    return false;
  if (const char* dp0 = std::getenv("NPU_DUMP_MID")) {
    const std::string pre0 = dp0;
    std::ofstream oi(pre0 + "_in_img.f32", std::ios::binary);
    if (oi.good()) {
      oi.write(reinterpret_cast<const char*>(img.data()),
               static_cast<std::streamsize>(img.size() * sizeof(float)));
    }
    std::ofstream ot(pre0 + "_in_txt.f32", std::ios::binary);
    std::vector<float> txt_in(txt.begin(), txt.end());
    if (ot.good()) {
      ot.write(reinterpret_cast<const char*>(txt_in.data()),
               static_cast<std::streamsize>(txt_in.size() * sizeof(float)));
    }
  }
  std::vector<float> txt_w(txt.begin(), txt.end());
  if (!DenoiseBlocks(&img, &txt_w, Si, St, mod, rope_cos, rope_sin, n_double,
                     n_single, npu_ms, error)) {
    return false;
  }
  std::vector<float> v;
  if (!VelocityHead(img, Si, temb, &v, npu_ms, error))
    return false;
  if (const char* dp = std::getenv("NPU_DUMP_MID")) {
    const std::string pre = dp;
    auto dump = [&](const char* n, const std::vector<float>& x) {
      std::ofstream ofs(pre + "_" + n + ".f32", std::ios::binary);
      if (ofs.good()) {
        ofs.write(reinterpret_cast<const char*>(x.data()),
                  static_cast<std::streamsize>(x.size() * sizeof(float)));
      }
    };
    dump("temb", temb);
    dump("mod_img", mod.img);
    dump("rope_cos", rope_cos);
    dump("img", img);
    dump("txt", txt_w);
    dump("v", v);
  }
  for (std::size_t i = 0; i < Si * 128; ++i)
    (*z)[i] -= dt * v[i];
  return true;
}

}  // namespace mbufo::core::npu::dit
