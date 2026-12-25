#pragma once
// 1-xclbin 2-phase Fused Gated DeltaNet (linear_attention) Decode Layer (`IDecodeLayerOp`).
// 4 BOs per dispatch (x, proj, rms, gdn_io) <= 6 Windows limit.
// Phase 0: RMSNorm(in_w) + Q4NX in_proj (qkv, z, a, b) -> gdn_io_bo
// Host   : L2/L3 AVX-512 conv1d + GdnRecurrent + Gated RMSNorm -> gdn_io_bo
// Phase 1: Q4NX out_proj + residual + RMSNorm(post_w) + SwiGLU MLP + residual -> x_bo

#include <algorithm>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/compute/npu/npu_decode_layer.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_2b_hybrid_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_4b_hybrid_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_2b_gdn_1d_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_4b_gdn_1d_txn_gen.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f"))) inline void GdnBf16ToF32Avx512(
    const std::uint16_t* src, float* dst, std::size_t n) {
  std::size_t ii = 0;
  for (; ii + 16u <= n; ii += 16u) {
    __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + ii));
    __m512i vi = _mm512_slli_epi32(_mm512_cvtepu16_epi32(vh), 16);
    _mm512_storeu_ps(dst + ii, _mm512_castsi512_ps(vi));
  }
  for (; ii < n; ++ii) {
    dst[ii] = fused_detail::Bf16ToF32(src[ii]);
  }
}
#endif

__attribute__((target("avx512f,fma"))) static inline void GdnConv1dK4Avx512(
    const float* __restrict qkv_all, float* __restrict cs,
    const float* __restrict cw0, const float* __restrict cw1,
    const float* __restrict cw2, const float* __restrict cw3,
    float* __restrict qkv_conv, std::size_t n) {
  const __m512 v_log2e = _mm512_set1_ps(1.4426950408889634F);
  const __m512 v_ln2_hi = _mm512_set1_ps(0.693145751953125F);
  const __m512 v_ln2_lo = _mm512_set1_ps(1.4286068203094172e-6F);
  const __m512 v_one = _mm512_set1_ps(1.0F);
  const __m512 v_min = _mm512_set1_ps(-88.0F);
  const __m512 v_max = _mm512_set1_ps(88.0F);
  const __m512i v_idx0 = _mm512_set_epi32(45,42,39,36,33,30,27,24,21,18,15,12,9,6,3,0);
  const __m512i v_idx1 = _mm512_set_epi32(46,43,40,37,34,31,28,25,22,19,16,13,10,7,4,1);
  const __m512i v_idx2 = _mm512_set_epi32(47,44,41,38,35,32,29,26,23,20,17,14,11,8,5,2);
  for (std::size_t c = 0; c < n; c += 16) {
    float* __restrict cs_c = cs + c * 3u;
    const __m512 vs0 = _mm512_i32gather_ps(v_idx0, cs_c, 4);
    const __m512 vs1 = _mm512_i32gather_ps(v_idx1, cs_c, 4);
    const __m512 vs2 = _mm512_i32gather_ps(v_idx2, cs_c, 4);
    const __m512 vx = _mm512_loadu_ps(qkv_all + c);
    __m512 dot = _mm512_mul_ps(vs0, _mm512_loadu_ps(cw0 + c));
    dot = _mm512_fmadd_ps(vs1, _mm512_loadu_ps(cw1 + c), dot);
    dot = _mm512_fmadd_ps(vs2, _mm512_loadu_ps(cw2 + c), dot);
    dot = _mm512_fmadd_ps(vx, _mm512_loadu_ps(cw3 + c), dot);
    // Fast SiLU(dot) = dot / (1 + exp(-dot))
    const __m512 v_neg = _mm512_sub_ps(_mm512_setzero_ps(), dot);
    const __m512 v_cl = _mm512_min_ps(_mm512_max_ps(v_neg, v_min), v_max);
    const __m512 v_k = _mm512_roundscale_ps(_mm512_mul_ps(v_cl, v_log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(v_k, v_ln2_hi, v_cl);
    r = _mm512_fnmadd_ps(v_k, v_ln2_lo, r);
    __m512 p = _mm512_set1_ps(0.008333333767950535F);
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.0416666679084301F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.1666666716337204F));
    p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5F));
    p = _mm512_fmadd_ps(p, r, v_one);
    p = _mm512_fmadd_ps(p, r, v_one);
    const __m512i ki = _mm512_cvtps_epi32(v_k);
    const __m512i pow2k = _mm512_slli_epi32(_mm512_add_epi32(ki, _mm512_set1_epi32(127)), 23);
    const __m512 en = _mm512_mul_ps(p, _mm512_castsi512_ps(pow2k));
    _mm512_storeu_ps(qkv_conv + c, _mm512_div_ps(dot, _mm512_add_ps(v_one, en)));
    // Scatter updated state [vs1, vs2, vx]
    _mm512_i32scatter_ps(cs_c, v_idx0, vs1, 4);
    _mm512_i32scatter_ps(cs_c, v_idx1, vs2, 4);
    _mm512_i32scatter_ps(cs_c, v_idx2, vx, 4);
  }
}

__attribute__((target("avx512f,avx512bf16,fma"))) inline void GdnGatedNormBf16Avx512(
    const float* __restrict row, const float* __restrict zrow,
    const float* __restrict norm_w, std::uint16_t* __restrict dst,
    std::size_t n, float eps) {
  __m512 acc = _mm512_setzero_ps();
  for (std::size_t c = 0; c < n; c += 16) {
    __m512 vr = _mm512_loadu_ps(row + c);
    acc = _mm512_fmadd_ps(vr, vr, acc);
  }
  const float inv = 1.0F / std::sqrt(_mm512_reduce_add_ps(acc) / static_cast<float>(n) + eps);
  const __m512 vinv = _mm512_set1_ps(inv);
  for (std::size_t c = 0; c < n; c += 16) {
    __m512 vr = _mm512_loadu_ps(row + c);
    __m512 vw = _mm512_loadu_ps(norm_w + c);
    alignas(64) float zbuf[16], sbuf[16];
    _mm512_storeu_ps(zbuf, _mm512_loadu_ps(zrow + c));
    for (int k = 0; k < 16; ++k) {
      const float z = zbuf[k];
      sbuf[k] = z / (1.0F + std::exp(-z));
    }
    __m512 vs = _mm512_load_ps(sbuf);
    __m512 out = _mm512_mul_ps(_mm512_mul_ps(vr, vinv), _mm512_mul_ps(vw, vs));
    __m256bh vb = _mm512_cvtneps_pbh(out);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + c), (__m256i)vb);
  }
}

class FusedGdnDecodeLayerOp final : public IDecodeLayerOp {
 public:
  FusedGdnDecodeLayerOp(DecodeLayerSpec spec, NpuQuantGemmEngine* engine,
                        const NpuShardReader* reader)
      : spec_(std::move(spec)), engine_(engine), reader_(reader) {}

  [[nodiscard]] DecodeLayerKind kind() const noexcept override {
    return DecodeLayerKind::kFusedGdn;
  }
  [[nodiscard]] std::string_view name() const noexcept override {
    return kernel_stem_;
  }
  [[nodiscard]] std::size_t bo_bindings_per_dispatch() const noexcept override {
    return 4u;
  }

  [[nodiscard]] static std::string KernelStem(const DecodeLayerSpec& s) {
    if (s.hidden == 2048 && s.inter == 6144 && s.gdn_nkh == 16 &&
        s.gdn_nvh == 16 && s.gdn_kd == 128 && s.gdn_vd == 128) {
      return "qwen35_2b_gdn";
    }
    if (s.hidden == 2560 && s.inter == 9216 && s.gdn_nkh == 16 &&
        s.gdn_nvh == 32 && s.gdn_kd == 128 && s.gdn_vd == 128) {
      return "qwen35_4b_gdn";
    }
    return "";
  }

  [[nodiscard]] static bool HasCompiledKernel(const DecodeLayerSpec& s,
                                              const std::string& kernels_dir,
                                              std::string* xclbin_out = nullptr,
                                              std::string* p0_out = nullptr,
                                              std::string* p1_out = nullptr) {
    if (kernels_dir.empty() || s.layer_type != "linear_attention") return false;
    const std::string stem = KernelStem(s);
    if (stem.empty()) return false;
    const std::filesystem::path dir =
        std::filesystem::path(kernels_dir) / "fused_layer";
    const auto xclbin = dir / (stem + "_p0.xclbin");
    const auto xclbin1 = dir / (stem + "_p1.xclbin");
    const auto p0 = dir / (stem + "_p0.insts.bin");
    const auto p1 = dir / (stem + "_p1.insts.bin");
    std::error_code ec;
    if (std::filesystem::exists(xclbin, ec) &&
        std::filesystem::exists(xclbin1, ec)) {
      if (xclbin_out != nullptr) *xclbin_out = xclbin.string();
      if (p0_out != nullptr) *p0_out = p0.string();
      if (p1_out != nullptr) *p1_out = p1.string();
      return true;
    }
    return false;
  }

  [[nodiscard]] bool Prepare(std::string* error) override {
    if (prepared_) return true;
    if (engine_ == nullptr || !engine_->ready() ||
        engine_->session() == nullptr || reader_ == nullptr) {
      if (error != nullptr) *error = "FusedGdnDecodeLayerOp: not ready";
      return false;
    }
    const char* kdir_env = std::getenv("MBUFO_NPU_KERNELS_DIR");
#if defined(_WIN32)
    const std::string kdir = (kdir_env != nullptr && kdir_env[0] != '\0')
                                 ? std::string(kdir_env)
                                 : std::string("C:/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm");
#else
    const std::string kdir = (kdir_env != nullptr && kdir_env[0] != '\0')
                                 ? std::string(kdir_env)
                                 : std::string("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm");
#endif
    std::string xclbin_path, p0_path, p1_path;
    if (!HasCompiledKernel(spec_, kdir, &xclbin_path, &p0_path, &p1_path)) {
      if (error != nullptr) *error = "FusedGdnDecodeLayerOp: missing kernel";
      return false;
    }
    kernel_stem_ = KernelStem(spec_);
    key_p0_ = kernel_stem_ + "_p0";
    key_p1_ = kernel_stem_ + "_p1";

    HrxSession* sess = engine_->session();
    const std::filesystem::path dir_parent =
        std::filesystem::path(kdir) / "fused_layer";
    const std::string stem_base = KernelStem(spec_);
    const std::string gdn_1d_stem = stem_base + "_1d";
    const auto gdn_1d_xcl = dir_parent / (gdn_1d_stem + ".xclbin");
    use_1disp_ = (std::getenv("MBUFO_NPU_GDN_1DISP") != nullptr) &&
                 std::filesystem::exists(gdn_1d_xcl);
    if (use_1disp_) {
      key_1d_ = gdn_1d_stem;
      if (!sess->HasIronKernel(key_1d_)) {
        std::optional<std::vector<std::uint32_t>> words =
            (spec_.hidden == 2048) ? generate_txn_qwen35_2b_gdn_1d(0, 0)
                                   : generate_txn_qwen35_4b_gdn_1d(0, 0);
        if (!words) {
          if (error != nullptr) *error = "FusedGdn: 1d txn gen failed";
          return false;
        }
        if (!sess->LoadIronKernelWords(key_1d_, gdn_1d_xcl.string(), *words, error)) {
          return false;
        }
      }
    }
    const bool use_hybrid = std::getenv("MBUFO_NPU_NO_HYBRID") == nullptr;
    const std::string hyb_stem = (spec_.hidden == 2048) ? "qwen35_2b_hybrid" : "qwen35_4b_hybrid";
    const auto hyb_xcl = dir_parent / (hyb_stem + ".xclbin");
    const bool has_hyb = use_hybrid && std::filesystem::exists(hyb_xcl);
    if (has_hyb) {
      key_p0_ = hyb_stem + "_p0";
      key_p1_ = hyb_stem + "_p1";
    }
    auto load_phase = [&](const std::string& key, int phase) {
      if (sess->HasIronKernel(key)) return true;
      std::optional<std::vector<std::uint32_t>> words;
      if (has_hyb) {
        if (spec_.hidden == 2048) {
          words = (phase == 0) ? generate_txn_qwen35_2b_hybrid_p0(0, 0)
                               : generate_txn_qwen35_2b_hybrid_p1(0, 0);
        } else {
          words = (phase == 0) ? generate_txn_qwen35_4b_hybrid_p0(0, 0)
                               : generate_txn_qwen35_4b_hybrid_p1(0, 0);
        }
      } else {
        if (spec_.hidden == 2048) {
          words = (phase == 0) ? generate_txn_qwen35_2b_gdn_p0(0, 0)
                               : generate_txn_qwen35_2b_gdn_p1(0, 0);
        } else {
          words = (phase == 0) ? generate_txn_qwen35_4b_gdn_p0(0, 0)
                               : generate_txn_qwen35_4b_gdn_p1(0, 0);
        }
      }
      if (!words) {
        if (error != nullptr) *error = "FusedGdn: txn gen failed";
        return false;
      }
      const std::string phase_xclbin = has_hyb
          ? hyb_xcl.string()
          : (dir_parent / (stem_base + ((phase == 0 || std::getenv("MBUFO_NPU_SHARE_GDN_XCLBIN") != nullptr) ? "_p0.xclbin" : "_p1.xclbin"))).string();
      return sess->LoadIronKernelWords(key, phase_xclbin, *words, error);
    };
    if (!use_1disp_) {
      if (!load_phase(key_p0_, 0) || !load_phase(key_p1_, 1)) {
        return false;
      }
    }

    const std::size_t D = spec_.hidden;
    const std::size_t I = spec_.inter;
    const std::size_t nkh = spec_.gdn_nkh;
    const std::size_t nvh = spec_.gdn_nvh;
    const std::size_t kd_g = spec_.gdn_kd;
    const std::size_t vd_g = spec_.gdn_vd;
    qkv_dim_ = 2u * nkh * kd_g + nvh * vd_g;
    gate_dim_ = nvh * vd_g;
    m_in_ = qkv_dim_ + gate_dim_ + 2u * nvh;
    in_proj_pad_ = ((m_in_ + 511u) / 512u) * 512u;

    auto q4_bytes = [](std::size_t m, std::size_t k) {
      return (m / 32u) * (k / 256u) * 5120u;
    };
    const std::size_t proj_bytes = q4_bytes(in_proj_pad_, D) +
                                   q4_bytes(D, gate_dim_) +
                                   q4_bytes(2u * I, D) + q4_bytes(D, I);
    x_bo_ = sess->AllocBo(D * sizeof(std::uint16_t), error);
    proj_bo_ = sess->AllocBo(proj_bytes, error);
    rms_bo_ = sess->AllocBo(2u * D * sizeof(std::uint16_t), error);
    rope_dummy_bo_ = sess->AllocBo(3u * 256u * sizeof(std::uint16_t), error);
    const std::size_t n_conv = qkv_dim_ / 1024u;
    const std::size_t n_gate = gate_dim_ / 1024u;
    const std::size_t gdn_io_elems = use_1disp_
        ? (n_conv + n_gate + 1u) * 1024u
        : std::max(in_proj_pad_, gate_dim_);
    gdn_io_bo_ = sess->AllocBo(gdn_io_elems * sizeof(std::uint16_t), error);
    if (use_1disp_) {
      off_params_1d_ = n_conv * 7u * 1024u;
      off_S_1d_ = (n_conv * 7u + 1u) * 1024u;
      const std::size_t st_elems = off_S_1d_ + nvh * 4u * 128u * 32u;
      gdn_state_bo_ = sess->AllocBo(st_elems * sizeof(std::uint16_t), error);
      if (!gdn_state_bo_) return false;
    }
    if (!x_bo_ || !proj_bo_ || !rms_bo_ || !rope_dummy_bo_ || !gdn_io_bo_) return false;

    const std::string p = spec_.layers_prefix + "." + std::to_string(spec_.layer_idx);
    std::vector<float> in_w, post_w;
    if (!reader_->ReadF32(p + ".input_layernorm.weight", D, &in_w, error) ||
        !reader_->ReadF32(p + ".post_attention_layernorm.weight", D, &post_w, error)) {
      return false;
    }
    if (spec_.rms_zero_centered) {
      for (float& v : in_w) v += 1.0F;
      for (float& v : post_w) v += 1.0F;
    }
    auto* rms_dst = rms_bo_->map<std::uint16_t*>();
    for (std::size_t i = 0; i < D; ++i) {
      rms_dst[i] = fused_detail::F32ToBf16Rne(in_w[i]);
      rms_dst[D + i] = fused_detail::F32ToBf16Rne(post_w[i]);
    }
    rms_bo_->flush();

    if (!reader_->ReadF32(p + ".linear_attn.conv1d.weight",
                          qkv_dim_ * spec_.gdn_conv_kernel, &conv_w_, error) ||
        !reader_->ReadF32(p + ".linear_attn.A_log", nvh, &a_log_, error) ||
        !reader_->ReadF32(p + ".linear_attn.dt_bias", nvh, &dt_bias_, error) ||
        !reader_->ReadF32(p + ".linear_attn.norm.weight", vd_g, &gdn_norm_w_, error)) {
      return false;
    }
    if (spec_.gdn_conv_kernel == 4u) {
      cw0_.resize(qkv_dim_);
      cw1_.resize(qkv_dim_);
      cw2_.resize(qkv_dim_);
      cw3_.resize(qkv_dim_);
      for (std::size_t c = 0; c < qkv_dim_; ++c) {
        cw0_[c] = conv_w_[c * 4u + 0u];
        cw1_[c] = conv_w_[c * 4u + 1u];
        cw2_[c] = conv_w_[c * 4u + 2u];
        cw3_[c] = conv_w_[c * 4u + 3u];
      }
    }
    if (use_1disp_ && gdn_state_bo_) {
      auto* st_dst = gdn_state_bo_->map<std::uint16_t*>();
      for (std::size_t ch = 0; ch < n_conv; ++ch) {
        for (std::size_t tap = 0; tap < 4u; ++tap) {
          for (std::size_t i = 0; i < 1024u; ++i) {
            const std::size_t c = ch * 1024u + i;
            st_dst[ch * 7u * 1024u + tap * 1024u + i] =
                fused_detail::F32ToBf16Rne(conv_w_[c * 4u + tap]);
          }
        }
      }
      auto* dt_dst = reinterpret_cast<float*>(st_dst + off_params_1d_);
      auto* al_dst = reinterpret_cast<float*>(st_dst + off_params_1d_ + 2u * nvh);
      for (std::size_t h = 0; h < nvh; ++h) {
        dt_dst[h] = dt_bias_[h];
        al_dst[h] = -std::exp(a_log_[h]);
      }
      std::uint16_t* nw_dst = st_dst + off_params_1d_ + 4u * nvh;
      for (std::size_t i = 0; i < vd_g; ++i) {
        nw_dst[i] = fused_detail::F32ToBf16Rne(gdn_norm_w_[i]);
      }
      gdn_state_bo_->flush();
    }

    auto* proj_dst = proj_bo_->map<std::uint8_t*>();
    std::size_t off = 0;

    std::vector<float> w_qkv, w_z, w_a, w_b;
    if (!reader_->ReadF32(p + ".linear_attn.in_proj_qkv.weight", qkv_dim_ * D, &w_qkv, error) ||
        !reader_->ReadF32(p + ".linear_attn.in_proj_z.weight", gate_dim_ * D, &w_z, error) ||
        !reader_->ReadF32(p + ".linear_attn.in_proj_a.weight", nvh * D, &w_a, error) ||
        !reader_->ReadF32(p + ".linear_attn.in_proj_b.weight", nvh * D, &w_b, error)) {
      return false;
    }
    std::vector<float> w_in(in_proj_pad_ * D, 0.0F);
    std::copy(w_qkv.begin(), w_qkv.end(), w_in.begin());
    std::copy(w_z.begin(), w_z.end(), w_in.begin() + qkv_dim_ * D);
    std::copy(w_a.begin(), w_a.end(), w_in.begin() + (qkv_dim_ + gate_dim_) * D);
    std::copy(w_b.begin(), w_b.end(), w_in.begin() + (qkv_dim_ + gate_dim_ + nvh) * D);
    fused_detail::PackQ4nxStream(w_in.data(), in_proj_pad_, D, proj_dst + off);
    off += q4_bytes(in_proj_pad_, D);

    std::vector<float> w_out;
    if (!reader_->ReadF32(p + ".linear_attn.out_proj.weight", D * gate_dim_, &w_out, error)) {
      return false;
    }
    fused_detail::PackQ4nxStream(w_out.data(), D, gate_dim_, proj_dst + off);
    off += q4_bytes(D, gate_dim_);

    std::vector<float> upw, gatew;
    if (!reader_->ReadF32(p + ".mlp.up_proj.weight", I * D, &upw, error) ||
        !reader_->ReadF32(p + ".mlp.gate_proj.weight", I * D, &gatew, error)) {
      return false;
    }
    std::vector<float> ug(2u * I * D);
    for (std::size_t pr = 0; pr < I / 512u; ++pr) {
      std::copy_n(upw.data() + pr * 512u * D, 512u * D,
                  ug.data() + (2u * pr) * 512u * D);
      std::copy_n(gatew.data() + pr * 512u * D, 512u * D,
                  ug.data() + (2u * pr + 1u) * 512u * D);
    }
    fused_detail::PackQ4nxStream(ug.data(), 2u * I, D, proj_dst + off);
    off += q4_bytes(2u * I, D);

    std::vector<float> dw;
    if (!reader_->ReadF32(p + ".mlp.down_proj.weight", D * I, &dw, error)) {
      return false;
    }
    fused_detail::PackQ4nxStream(dw.data(), D, I, proj_dst + off);
    proj_bo_->flush();

    in_buf_.resize(m_in_);
    qkv_conv_.resize(qkv_dim_);
    gdn_out_.resize(gate_dim_);

    prepared_ = true;
    return true;
  }

  [[nodiscard]] bool SyncKvFromHost(const kv::GqaKvCache& /*kv*/,
                                    std::size_t /*filled*/,
                                    std::string* /*error*/) override {
    // A new prefill may end exactly where the last sequence stopped, so the
    // position check in Step() cannot tell that the state changed.
    InvalidateDeviceState();
    return true;
  }

  /// The one-dispatch kernel keeps conv and recurrent state on the device.
  [[nodiscard]] bool SyncToHost(kv::GqaKvCache* /*kv*/, std::size_t begin,
                                std::size_t end, float* gdn_state,
                                float* gdn_conv_state,
                                std::string* /*error*/) override {
    if (!prepared_ || !use_1disp_ || begin >= end)
      return true;
    gdn_state_bo_->invalidate();
    const auto* src = gdn_state_bo_->map<const std::uint16_t*>();
    for (std::size_t c = 0; c < qkv_dim_; ++c)
      for (std::size_t t = 0; t < 3u; ++t)
        gdn_conv_state[c * 3u + t] = fused_detail::Bf16ToF32(
            src[(c / 1024u * 7u + 4u + t) * 1024u + c % 1024u]);
    for (std::size_t h = 0; h < spec_.gdn_nvh; ++h) {
      const std::uint16_t* from = src + off_S_1d_ + h * 4u * 128u * 32u;
      float* to = gdn_state + h * 128u * 128u;
      for (std::size_t j = 0; j < 128u; ++j)
        for (std::size_t i = 0; i < 128u; ++i)
          to[j * 128u + i] = fused_detail::Bf16ToF32(
              from[j / 32u * 128u * 32u + i * 32u + j % 32u]);
    }
    return true;
  }

  /// Forces the next 1-dispatch step (if enabled) to re-upload host GDN
  /// conv/recurrent state after a snapshot restore or sequence reset.
  void InvalidateDeviceState() noexcept {
    last_decode_pos_ = static_cast<std::size_t>(-10);
  }

  [[nodiscard]] bool Step(std::span<float> hidden_io,
                          const DecodeStepContext& ctx,
                          std::string* error) override {
    if (!prepared_ || ctx.gdn_state == nullptr || ctx.gdn_conv_state == nullptr) {
      if (error != nullptr) *error = "FusedGdnDecodeLayerOp: not prepared or null state";
      return false;
    }
    const std::size_t D = spec_.hidden;
    const std::size_t nkh = spec_.gdn_nkh;
    const std::size_t nvh = spec_.gdn_nvh;
    const std::size_t kd_g = spec_.gdn_kd;
    const std::size_t vd_g = spec_.gdn_vd;
    const std::size_t kk = spec_.gdn_conv_kernel;

    hrx::bo* x_use = ctx.shared_x_bo_mut ? ctx.shared_x_bo_mut : x_bo_.get();
    if (!ctx.skip_x_upload) {
      auto* x_dst = x_use->map<std::uint16_t*>();
      for (std::size_t i = 0; i < D; ++i) {
        x_dst[i] = fused_detail::F32ToBf16Rne(hidden_io[i]);
      }
      x_use->flush();
    }

    { // TEMP probe: x BO before p0 (all layers, first decode pos==8)
      static const bool probeXI = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
      if (probeXI && ctx.pos == 8) {
        x_use->invalidate();
        const auto* src = x_use->map<const std::uint16_t*>();
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/fused-probe-L%zu-xin.bin", spec_.layer_idx);
        FILE* pf = std::fopen(path, "wb");
        if (pf) { std::fwrite(src, sizeof(std::uint16_t), D, pf); std::fclose(pf); }
      }
    }
    HrxSession* sess = engine_->session();
    if (use_1disp_) {
      if (ctx.pos != last_decode_pos_ + 1u) {
        auto* st_dst = gdn_state_bo_->map<std::uint16_t*>();
        const std::size_t n_conv = qkv_dim_ / 1024u;
        for (std::size_t ch = 0; ch < n_conv; ++ch) {
          for (std::size_t t = 0; t < 3u; ++t) {
            for (std::size_t i = 0; i < 1024u; ++i) {
              const std::size_t c = ch * 1024u + i;
              st_dst[ch * 7u * 1024u + (4u + t) * 1024u + i] =
                  fused_detail::F32ToBf16Rne(ctx.gdn_conv_state[c * 3u + t]);
            }
          }
        }
        for (std::size_t h = 0; h < nvh; ++h) {
          const float* src_s = ctx.gdn_state + h * 128u * 128u;
          std::uint16_t* dst_h = st_dst + off_S_1d_ + h * 4u * 128u * 32u;
          for (std::size_t r = 0; r < 4u; ++r) {
            for (std::size_t i = 0; i < 128u; ++i) {
              for (std::size_t js = 0; js < 32u; ++js) {
                const std::size_t j = r * 32u + js;
                dst_h[r * 128u * 32u + i * 32u + js] =
                    fused_detail::F32ToBf16Rne(src_s[j * 128u + i]);
              }
            }
          }
        }
        gdn_state_bo_->flush();
      }
      last_decode_pos_ = ctx.pos;
      const std::vector<const hrx::bo*> binds1d = {
          x_use, proj_bo_.get(), rms_bo_.get(), gdn_io_bo_.get(), gdn_state_bo_.get()};
      const auto t0 = std::chrono::steady_clock::now();
      static const bool dbg1d = std::getenv("MBUFO_1D_DBG") != nullptr;
      if (dbg1d) std::fprintf(stderr, "[1d] L%zu pos=%zu\n", spec_.layer_idx, ctx.pos);
      if (!sess->RunKernelSync(key_1d_, binds1d, error)) return false;
      if (ctx.npu_ms != nullptr) {
        *ctx.npu_ms += std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
      }
      if (!ctx.skip_x_download) {
        if (sess->has_pending() && !sess->FlushPending(error)) return false;
        x_use->invalidate();
        const auto* x_src = x_use->map<const std::uint16_t*>();
        for (std::size_t i = 0; i < D; ++i) {
          hidden_io[i] = fused_detail::Bf16ToF32(x_src[i]);
        }
      }
      return true;
    }
    const bool is_hyb = (key_p0_.find("_hybrid_") != std::string::npos);
    const std::vector<const hrx::bo*> binds = is_hyb
        ? std::vector<const hrx::bo*>{x_use, proj_bo_.get(), rms_bo_.get(),
                                      rope_dummy_bo_.get(), gdn_io_bo_.get()}
        : std::vector<const hrx::bo*>{x_use, proj_bo_.get(), rms_bo_.get(),
                                      gdn_io_bo_.get()};

    const auto t0 = std::chrono::steady_clock::now();
    if (!sess->RunKernelSync(key_p0_, binds, error)) return false;
    if (ctx.npu_ms != nullptr) {
      *ctx.npu_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    }

    if (sess->has_pending() && !sess->FlushPending(error)) return false;
    gdn_io_bo_->invalidate();
    const auto* g_src = gdn_io_bo_->map<const std::uint16_t*>();
#if defined(__x86_64__) || defined(_M_X64)
    if (__builtin_cpu_supports("avx512f")) {
      GdnBf16ToF32Avx512(g_src, in_buf_.data(), m_in_);
    } else
#endif
    {
      for (std::size_t ii = 0; ii < m_in_; ++ii) {
        in_buf_[ii] = fused_detail::Bf16ToF32(g_src[ii]);
      }
    }

    { // TEMP probe (remove after fused numerics pass): dump p0 output for layer 0
      static const bool probe = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
      if (probe && spec_.layer_idx == 0) {
        static int probe_n = 0;
        if (probe_n < 2) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-p0-%d.bin", probe_n);
          FILE* pf = std::fopen(path, "wb");
          if (pf) { std::fwrite(in_buf_.data(), sizeof(float),
                                std::min<std::size_t>(in_buf_.size(), m_in_), pf);
                    std::fclose(pf); }
          ++probe_n;
        }
      }
    }
    const float* qkv_all = in_buf_.data();
    const float* z_all = in_buf_.data() + qkv_dim_;
    const float* a_all = in_buf_.data() + qkv_dim_ + gate_dim_;
    const float* b_all = in_buf_.data() + qkv_dim_ + gate_dim_ + nvh;

#if defined(__x86_64__) || defined(_M_X64)
    if (kk == 4u && (qkv_dim_ % 16u) == 0 && __builtin_cpu_supports("avx512f")) {
      GdnConv1dK4Avx512(qkv_all, ctx.gdn_conv_state, cw0_.data(), cw1_.data(),
                        cw2_.data(), cw3_.data(), qkv_conv_.data(), qkv_dim_);
    } else
#endif
    {
      for (std::size_t c = 0; c < qkv_dim_; ++c) {
        float* cs = ctx.gdn_conv_state + c * (kk - 1u);
        const float* cw = conv_w_.data() + c * kk;
        const float cur = qkv_all[c];
        float dot = cur * cw[kk - 1u];
        for (std::size_t j = 0; j + 1u < kk; ++j) dot += cs[j] * cw[j];
        qkv_conv_[c] = dot / (1.0F + std::exp(-dot));
        for (std::size_t j = 0; j + 1u < kk; ++j) {
          cs[j] = (j + 2u < kk) ? cs[j + 1u] : cur;
        }
      }
    }

    { // TEMP probe: post-conv qkv (layer 0)
      static const bool probe4 = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
      if (probe4 && spec_.layer_idx == 0) {
        static int pn4 = 0;
        if (pn4 < 2) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-conv-%d.bin", pn4);
          FILE* pf = std::fopen(path, "wb");
          if (pf) { std::fwrite(qkv_conv_.data(), sizeof(float), qkv_conv_.size(), pf); std::fclose(pf); }
          ++pn4;
        }
      }
    }
    { // TEMP probe: fused incoming state L0 before recurrent
      static const bool probeS = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
      if (probeS && spec_.layer_idx == 0) {
        static int ps = 0;
        if (ps < 2) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-fstate-%d.bin", ps);
          FILE* pf = std::fopen(path, "wb");
          if (pf) { std::fwrite(ctx.gdn_state, sizeof(float), nvh * vd_g * kd_g, pf); std::fclose(pf); }
          ++ps;
        }
      }
    }
    qwen3_detail::GdnRecurrent(qkv_conv_.data(), 1, a_all, b_all, a_log_.data(),
                               dt_bias_.data(), ctx.gdn_state, nkh, nvh, kd_g,
                               vd_g, gdn_out_.data());

    auto* g_dst = gdn_io_bo_->map<std::uint16_t*>();
#if defined(__x86_64__) || defined(_M_X64)
    const bool use_avx_gn = ((vd_g % 16u) == 0 &&
        __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bf16"));
#endif
    for (std::size_t hh = 0; hh < nvh; ++hh) {
      float* row = gdn_out_.data() + hh * vd_g;
      const float* zrow = z_all + hh * vd_g;
#if defined(__x86_64__) || defined(_M_X64)
      if (use_avx_gn) {
        GdnGatedNormBf16Avx512(row, zrow, gdn_norm_w_.data(), g_dst + hh * vd_g,
                               vd_g, spec_.rms_eps);
        continue;
      }
#endif
      double ss = 0.0;
      for (std::size_t c = 0; c < vd_g; ++c) ss += static_cast<double>(row[c]) * row[c];
      const float inv = static_cast<float>(1.0 / std::sqrt(ss / vd_g + spec_.rms_eps));
      for (std::size_t c = 0; c < vd_g; ++c) {
        const float zv = zrow[c];
        const float sz = zv / (1.0F + std::exp(-zv));
        const float val = row[c] * inv * gdn_norm_w_[c] * sz;
        g_dst[hh * vd_g + c] = fused_detail::F32ToBf16Rne(val);
      }
    }
    gdn_io_bo_->flush();
    { // TEMP probe: gated norms before p1 (layer 0)
      static const bool probe2 = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
      if (probe2 && spec_.layer_idx == 0) {
        static int pn2 = 0;
        if (pn2 < 2) {
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-gated-%d.bin", pn2);
          FILE* pf = std::fopen(path, "wb");
          if (pf) { std::fwrite(gdn_out_.data(), sizeof(float), gdn_out_.size(), pf); std::fclose(pf); }
          ++pn2;
        }
      }
    }

    const auto t1 = std::chrono::steady_clock::now();
    { // TEMP probe: gated BO contents before p1 (layer 0) - what host wrote
      static const bool probeG = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
      if (probeG && spec_.layer_idx == 0) {
        static int pg = 0;
        if (pg < 2) {
          auto* src = gdn_io_bo_->map<const std::uint16_t*>();
          char path[128];
          std::snprintf(path, sizeof(path), "/tmp/fused-probe-L0-gbo-%d.bin", pg);
          FILE* pf = std::fopen(path, "wb");
          if (pf) { std::fwrite(src, sizeof(std::uint16_t), gate_dim_, pf); std::fclose(pf); }
          ++pg;
        }
      }
    }
    if (!sess->RunKernelSync(key_p1_, binds, error)) return false;
    if (ctx.npu_ms != nullptr) {
      *ctx.npu_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t1)
                         .count();
    }

    { // TEMP probe: x BO after p1 (all layers, first decode pos==8)
      static const bool probeX = std::getenv("MBUFO_FUSED_PROBE") != nullptr;
      if (probeX && ctx.pos == 8) {
        x_use->invalidate();
        const auto* src = x_use->map<const std::uint16_t*>();
        char path[128];
        std::snprintf(path, sizeof(path), "/tmp/fused-probe-L%zu-xout.bin", spec_.layer_idx);
        FILE* pf = std::fopen(path, "wb");
        if (pf) { std::fwrite(src, sizeof(std::uint16_t), D, pf); std::fclose(pf); }
      }
    }
    if (!ctx.skip_x_download) {
      if (sess->has_pending() && !sess->FlushPending(error)) return false;
      x_use->invalidate();
      const auto* x_src = x_use->map<const std::uint16_t*>();
      for (std::size_t i = 0; i < D; ++i) {
        hidden_io[i] = fused_detail::Bf16ToF32(x_src[i]);
      }
    }
    return true;
  }

 private:
  DecodeLayerSpec spec_;
  NpuQuantGemmEngine* engine_ = nullptr;
  const NpuShardReader* reader_ = nullptr;
  bool prepared_ = false;
  std::string kernel_stem_, key_p0_, key_p1_, key_1d_;
  bool use_1disp_ = false;
  std::size_t off_params_1d_ = 0;
  std::size_t off_S_1d_ = 0;
  std::size_t last_decode_pos_ = static_cast<std::size_t>(-10);
  std::size_t qkv_dim_ = 0;
  std::size_t gate_dim_ = 0;
  std::size_t m_in_ = 0;
  std::size_t in_proj_pad_ = 0;

  std::unique_ptr<hrx::bo> x_bo_, proj_bo_, rms_bo_, rope_dummy_bo_, gdn_io_bo_, gdn_state_bo_;
  std::vector<float> conv_w_, cw0_, cw1_, cw2_, cw3_, a_log_, dt_bias_, gdn_norm_w_;
  std::vector<float> in_buf_, qkv_conv_, gdn_out_;
};

}  // namespace mbufo::core::npu
