#pragma once
// 1-xclbin 2-phase Fused Gated DeltaNet (linear_attention) Decode Layer (`IDecodeLayerOp`).
// 4 BOs per dispatch (x, proj, rms, gdn_io) <= 6 Windows limit.
// Phase 0: RMSNorm(in_w) + Q4NX in_proj (qkv, z, a, b) -> gdn_io_bo
// Host   : L2/L3 AVX-512 conv1d + GdnRecurrent + Gated RMSNorm -> gdn_io_bo
// Phase 1: Q4NX out_proj + residual + RMSNorm(post_w) + SwiGLU MLP + residual -> x_bo

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/compute/npu/npu_decode_layer.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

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
    return 5u;
  }

  [[nodiscard]] static std::string KernelStem(const DecodeLayerSpec& s) {
    if (s.hidden == 2048 && s.inter == 6144 && s.gdn_nkh == 16 &&
        s.gdn_nvh == 16 && s.gdn_kd == 128 && s.gdn_vd == 128) {
      return "qwen35_2b_hybrid";
    }
    if (s.hidden == 2560 && s.inter == 9216 && s.gdn_nkh == 16 &&
        s.gdn_nvh == 32 && s.gdn_kd == 128 && s.gdn_vd == 128) {
      return "qwen35_4b_hybrid";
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
    const auto xclbin = dir / (stem + ".xclbin");
    const auto p0 = dir / (stem + ".insts.bin");
    const auto p1 = p0;
    std::error_code ec;
    if (std::filesystem::exists(xclbin, ec)) {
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
                                 : std::string("C:/mbufo-models/npu-kernels/quant_gemm");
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
    auto load_phase = [&](const std::string& key, int phase) {
      if (sess->HasIronKernel(key)) return true;
      std::optional<std::vector<std::uint32_t>> words;
      if (spec_.hidden == 2048) {
        words = (phase == 0) ? generate_txn_qwen35_2b_hybrid_p0(0, 0)
                             : generate_txn_qwen35_2b_hybrid_p1(0, 0);
      } else {
        words = (phase == 0) ? generate_txn_qwen35_4b_hybrid_p0(0, 0)
                             : generate_txn_qwen35_4b_hybrid_p1(0, 0);
      }
      if (!words) {
        if (error != nullptr) *error = "FusedGdn: hybrid txn gen failed";
        return false;
      }
      return sess->LoadIronKernelWords(key, xclbin_path, *words, error);
    };
    if (!load_phase(key_p0_, 0) || !load_phase(key_p1_, 1)) {
      return false;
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
    gdn_io_bo_ = sess->AllocBo(
        std::max(in_proj_pad_, gate_dim_) * sizeof(std::uint16_t), error);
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
    return true;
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

    HrxSession* sess = engine_->session();
    const std::vector<const hrx::bo*> binds = {
        x_use, proj_bo_.get(), rms_bo_.get(), rope_dummy_bo_.get(), gdn_io_bo_.get()};

    const auto t0 = std::chrono::steady_clock::now();
    if (!sess->RunKernelSync(key_p0_, binds, error)) return false;
    if (ctx.npu_ms != nullptr) {
      *ctx.npu_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    }

    gdn_io_bo_->invalidate();
    const auto* g_src = gdn_io_bo_->map<const std::uint16_t*>();
    for (std::size_t i = 0; i < m_in_; ++i) {
      in_buf_[i] = fused_detail::Bf16ToF32(g_src[i]);
    }

    const float* qkv_all = in_buf_.data();
    const float* z_all = in_buf_.data() + qkv_dim_;
    const float* a_all = in_buf_.data() + qkv_dim_ + gate_dim_;
    const float* b_all = in_buf_.data() + qkv_dim_ + gate_dim_ + nvh;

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

    qwen3_detail::GdnRecurrent(qkv_conv_.data(), 1, a_all, b_all, a_log_.data(),
                               dt_bias_.data(), ctx.gdn_state, nkh, nvh, kd_g,
                               vd_g, gdn_out_.data());

    auto* g_dst = gdn_io_bo_->map<std::uint16_t*>();
    for (std::size_t hh = 0; hh < nvh; ++hh) {
      float* row = gdn_out_.data() + hh * vd_g;
      const float* zrow = z_all + hh * vd_g;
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

    const auto t1 = std::chrono::steady_clock::now();
    if (!sess->RunKernelSync(key_p1_, binds, error)) return false;
    if (ctx.npu_ms != nullptr) {
      *ctx.npu_ms += std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t1)
                         .count();
    }

    if (!ctx.skip_x_download) {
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
  std::string kernel_stem_, key_p0_, key_p1_;
  std::size_t qkv_dim_ = 0;
  std::size_t gate_dim_ = 0;
  std::size_t m_in_ = 0;
  std::size_t in_proj_pad_ = 0;

  std::unique_ptr<hrx::bo> x_bo_, proj_bo_, rms_bo_, rope_dummy_bo_, gdn_io_bo_;
  std::vector<float> conv_w_, a_log_, dt_bias_, gdn_norm_w_;
  std::vector<float> in_buf_, qkv_conv_, gdn_out_;
};

}  // namespace mbufo::core::npu
