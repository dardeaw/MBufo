#pragma once
// Per-layer OOP abstraction for NPU LLM Decode (`IDecodeLayerOp`).
//
// Enforces a unified contract across all models sharing Qwen3NpuDecoder:
//   - Device-BO closed loop with <= 6 BO bindings per submission (Windows HRX
//     MCDM BO-table cap; see docs/WINDOWS_NPU_PORT.md and
//     docs/NPU_LLM_FUSED_ARCHITECTURE.md).
//   - Hybrid-friendly per-layer dispatch (full-attention layers can run fused
//     on device while GDN / LFM3 layers run on FallbackDecodeLayerOp).
//   - Production gate via `MBUFO_NPU_REQUIRE_FUSED=1` and golden-reference
//     comparison via `MBUFO_NPU_NO_FUSED=1`.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "src/core/compute/kv_cache/gqa_kv_cache.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_2b_gdn_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_2b_hybrid_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_2b_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_4b_gdn_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_4b_hybrid_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen35_4b_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen3_2b_txn_gen.hpp"
#include "src/core/compute/npu/assets/fused_layer/qwen3_pred_txn_gen.hpp"
#include "src/core/compute/npu/npu_device_hrx.hpp"
#include "src/core/compute/npu/npu_host_bf16.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

enum class DecodeLayerKind : std::uint8_t {
  kFallback = 0,
  kFusedFullAttn = 1,
  kFusedGdn = 2,
};

struct DecodeLayerSpec {
  std::size_t layer_idx = 0;
  std::size_t hidden = 0;
  std::size_t inter = 0;
  std::size_t n_heads = 0;
  std::size_t n_kv_heads = 0;
  std::size_t head_dim = 0;
  std::size_t max_seq = 0;
  float rms_eps = 1.0e-6F;
  float rope_theta = 1000000.0F;
  float rotary_factor = 1.0F;
  bool qk_norm = true;
  bool qkv_bias = false;
  bool attn_output_gate = false;
  bool rms_zero_centered = false;
  bool has_external_rope = false;
  std::string layer_type = "full_attention";
  std::size_t gdn_nkh = 0;
  std::size_t gdn_nvh = 0;
  std::size_t gdn_kd = 0;
  std::size_t gdn_vd = 0;
  std::size_t gdn_conv_kernel = 4;
  std::string layers_prefix;
};

struct DecodeStepContext {
  std::size_t pos = 0;             ///< absolute token position (context_len)
  std::size_t max_l = 0;           ///< padded KV sequence length (max_seq)
  const float* rope_cs = nullptr;  ///< cos row [rot_half]
  const float* rope_sn = nullptr;  ///< sin row [rot_half]
  float* gdn_state = nullptr;
  float* gdn_conv_state = nullptr;
  const hrx::bo* shared_x_bo = nullptr;
  hrx::bo* shared_x_bo_mut = nullptr;
  bool skip_x_upload = false;
  bool skip_x_download = false;
  double* npu_ms = nullptr;
};

/// Single-layer Decode contract for NPU LLM models.
class IDecodeLayerOp {
 public:
  virtual ~IDecodeLayerOp() = default;

  [[nodiscard]] virtual DecodeLayerKind kind() const noexcept = 0;
  [[nodiscard]] virtual std::string_view name() const noexcept = 0;

  /// Number of BOs bound per NPU submission. Fused ops must stay <= 6 to
  /// remain compatible with the Windows HRX MCDM BO-table limit.
  [[nodiscard]] virtual std::size_t bo_bindings_per_dispatch() const noexcept = 0;

  [[nodiscard]] virtual bool Prepare(std::string* error) = 0;

  /// Copies prefilled K/V rows [0, filled) from host GqaKvCache into the
  /// layer's device KV BO (no-op for fallback ops).
  [[nodiscard]] virtual bool SyncKvFromHost(const kv::GqaKvCache& kv,
                                            std::size_t filled,
                                            std::string* error) = 0;

  /// The reverse, for a sequence that leaves the device: rows [begin, end) and
  /// recurrent state that only the device has seen (no-op for fallback ops).
  [[nodiscard]] virtual bool SyncToHost(kv::GqaKvCache* kv, std::size_t begin,
                                        std::size_t end, float* gdn_state,
                                        float* gdn_conv_state,
                                        std::string* error) = 0;

  /// Executes one decode step in-place on `hidden_io` ([hidden]).
  [[nodiscard]] virtual bool Step(std::span<float> hidden_io,
                                    const DecodeStepContext& ctx,
                                    std::string* error) = 0;
};

/// Fallback decode layer wrapping the existing host+GEMM split path.
/// Retained permanently as the §6 byte-identical golden reference and for
/// layer types not yet fused (e.g. GDN / LFM3).
class FallbackDecodeLayerOp final : public IDecodeLayerOp {
 public:
  using StepFn = std::function<bool(std::size_t layer_idx,
                                    std::span<float> hidden_io,
                                    const DecodeStepContext& ctx,
                                    std::string* error)>;

  FallbackDecodeLayerOp(std::size_t layer_idx, StepFn fn)
      : layer_idx_(layer_idx), fn_(std::move(fn)) {}

  [[nodiscard]] DecodeLayerKind kind() const noexcept override {
    return DecodeLayerKind::kFallback;
  }
  [[nodiscard]] std::string_view name() const noexcept override {
    return "fallback_split";
  }
  [[nodiscard]] std::size_t bo_bindings_per_dispatch() const noexcept override {
    return 0;
  }
  [[nodiscard]] bool Prepare(std::string* /*error*/) override {
    return static_cast<bool>(fn_);
  }
  [[nodiscard]] bool SyncToHost(kv::GqaKvCache*, std::size_t, std::size_t,
                                float*, float*, std::string*) override {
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
    if (!fn_) {
      if (error != nullptr) *error = "FallbackDecodeLayerOp missing callback";
      return false;
    }
    return fn_(layer_idx_, hidden_io, ctx, error);
  }

 private:
  std::size_t layer_idx_ = 0;
  StepFn fn_;
};

namespace fused_detail {


inline std::uint16_t F32ToBf16Rne(float v) noexcept {
  std::uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  const std::uint32_t lsb = (u >> 16) & 1u;
  u += 0x7FFFu + lsb;
  return static_cast<std::uint16_t>(u >> 16);
}

inline float Bf16ToF32(std::uint16_t b) noexcept {
  std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0F;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

/// Packs a row-major [M, K] f32 weight matrix into q4nx_block<32, 256> stream
/// order: [rnd = M/512][col = 4][half = 2][kb = K/256][c_in_half = 2][5120 B].
inline void PackQ4nxStream(const float* w, std::size_t M, std::size_t K,
                           std::uint8_t* dst) {
  const std::size_t n_rnd = M / 512;
  const std::size_t n_kb = K / 256;
  const std::size_t n_groups = K / 32;

  std::vector<std::uint16_t> sc_bf16(M * n_groups);
  std::vector<std::uint16_t> mn_bf16(M * n_groups);
  std::vector<std::uint8_t> q_u4(M * K);

  for (std::size_t r = 0; r < M; ++r) {
    for (std::size_t g = 0; g < n_groups; ++g) {
      const float* row = w + r * K + g * 32;
      float mn = row[0], mx = row[0];
      for (std::size_t k = 1; k < 32; ++k) {
        mn = std::min(mn, row[k]);
        mx = std::max(mx, row[k]);
      }
      const float sc_raw = (mx > mn) ? ((mx - mn) / 15.0F) : 1.0F;
      const std::uint16_t sb = F32ToBf16Rne(sc_raw);
      const std::uint16_t mb = F32ToBf16Rne(mn);
      sc_bf16[r * n_groups + g] = sb;
      mn_bf16[r * n_groups + g] = mb;
      const float sc_f = Bf16ToF32(sb);
      const float mn_f = Bf16ToF32(mb);
      const float inv = 1.0F / sc_f;
      for (std::size_t k = 0; k < 32; ++k) {
        const float qf = std::nearbyintf((row[k] - mn_f) * inv);
        const int qi = std::clamp(static_cast<int>(qf), 0, 15);
        q_u4[r * K + g * 32 + k] = static_cast<std::uint8_t>(qi);
      }
    }
  }

  std::size_t out_off = 0;
  for (std::size_t rnd = 0; rnd < n_rnd; ++rnd) {
    for (std::size_t ci = 0; ci < 4; ++ci) {
      for (std::size_t half = 0; half < 2; ++half) {
        for (std::size_t kb = 0; kb < n_kb; ++kb) {
          const std::size_t g0 = kb * 8;
          for (std::size_t ch = 0; ch < 2; ++ch) {
            const std::size_t core = ci * 4 + half * 2 + ch;
            const std::size_t r0 = (rnd * 16 + core) * 32;
            std::uint8_t* blk = dst + out_off;
            out_off += 5120;

            auto* sc_dst = reinterpret_cast<std::uint16_t*>(blk);
            auto* mn_dst = reinterpret_cast<std::uint16_t*>(blk + 512);
            for (std::size_t kg = 0; kg < 8; ++kg) {
              for (std::size_t m = 0; m < 32; ++m) {
                sc_dst[kg * 32 + m] = sc_bf16[(r0 + m) * n_groups + g0 + kg];
                mn_dst[kg * 32 + m] = mn_bf16[(r0 + m) * n_groups + g0 + kg];
              }
            }
            for (std::size_t strip = 0; strip < 2; ++strip) {
              std::uint8_t* q_dst = blk + 1024 + strip * 2048;
              const std::size_t r_base = r0 + strip * 16;
              for (std::size_t c = 0; c < 256; ++c) {
                const std::size_t col = kb * 256 + c;
                for (std::size_t m2 = 0; m2 < 8; ++m2) {
                  const std::uint8_t q0 = q_u4[(r_base + 2 * m2) * K + col];
                  const std::uint8_t q1 = q_u4[(r_base + 2 * m2 + 1) * K + col];
                  q_dst[c * 8 + m2] = static_cast<std::uint8_t>((q0 & 0xFu) | ((q1 & 0xFu) << 4));
                }
              }
            }
          }
        }
      }
    }
  }
}

}  // namespace fused_detail

/// Parameterized full-attention fused decode layer (5-buffer device BO contract:
/// x, proj, rms, rope_rms, kv -> 5 bindings <= 6 Windows BO cap).
class FusedDecodeLayerOp final : public IDecodeLayerOp {
 public:
  static constexpr std::size_t kMaxWindowsBoBindings = 6;
  static constexpr std::size_t kFusedBindings = 5;  // x, proj, rms, rope_rms, kv

  FusedDecodeLayerOp(DecodeLayerSpec spec, NpuQuantGemmEngine* engine,
                     const NpuShardReader* reader = nullptr)
      : spec_(std::move(spec)), engine_(engine), reader_(reader) {}

  [[nodiscard]] DecodeLayerKind kind() const noexcept override {
    return DecodeLayerKind::kFusedFullAttn;
  }
  [[nodiscard]] std::string_view name() const noexcept override {
    return kernel_name_;
  }
  [[nodiscard]] std::size_t bo_bindings_per_dispatch() const noexcept override {
    return kFusedBindings;
  }

  /// Canonical xclbin stem for a parameterized full-attention geometry.
  [[nodiscard]] static std::string KernelStem(const DecodeLayerSpec& s) {
    std::string stem = "qwen3_decode_h" + std::to_string(s.hidden) + "_i" +
                       std::to_string(s.inter) + "_hq" +
                       std::to_string(s.n_heads) + "_hk" +
                       std::to_string(s.n_kv_heads) + "_d" +
                       std::to_string(s.head_dim);
    if (s.qk_norm) stem += "_qkn";
    if (s.qkv_bias) stem += "_bias";
    if (s.attn_output_gate) stem += "_gate";
    return stem;
  }

  /// Checks whether the compiled fused xclbin + insts exist on disk for `s`.
  [[nodiscard]] static bool HasCompiledKernel(const DecodeLayerSpec& s,
                                              const std::string& kernels_dir,
                                              std::string* xclbin_out = nullptr,
                                              std::string* insts_out = nullptr) {
    if (kernels_dir.empty() || s.layer_type != "full_attention") return false;
    if (s.qkv_bias) return false;
    const bool is_q3_vl2b = (s.hidden == 2048 && s.inter == 6144 && s.n_heads == 16 &&
                            s.n_kv_heads == 8 && s.head_dim == 128 &&
                            !s.attn_output_gate && s.rotary_factor >= 1.0F);
    const bool is_q35_2b = (s.hidden == 2048 && s.inter == 6144 && s.n_heads == 8 &&
                            s.n_kv_heads == 2 && s.head_dim == 256 &&
                            s.attn_output_gate && s.rotary_factor == 0.25F);
    const bool is_q35_4b = (s.hidden == 2560 && s.inter == 9216 && s.n_heads == 16 &&
                            s.n_kv_heads == 4 && s.head_dim == 256 &&
                            s.attn_output_gate && s.rotary_factor == 0.25F);
    const bool is_q3_pred = (s.hidden == 1024 && s.inter == 3072 && s.n_heads == 16 &&
                             s.n_kv_heads == 8 && s.head_dim == 128 &&
                             !s.attn_output_gate && s.rotary_factor >= 1.0F);
    if (!is_q3_vl2b && !is_q35_2b && !is_q35_4b && !is_q3_pred) {
      return false;
    }
    const std::string stem = KernelStem(s);
    const std::filesystem::path dir =
        std::filesystem::path(kernels_dir) / "fused_layer";
    const auto xclbin = dir / (stem + ".xclbin");
    const auto insts = dir / (stem + ".insts.bin");
    std::error_code ec;
    if (std::filesystem::exists(xclbin, ec) &&
        std::filesystem::exists(insts, ec)) {
      if (xclbin_out != nullptr) *xclbin_out = xclbin.string();
      if (insts_out != nullptr) *insts_out = insts.string();
      return true;
    }
    return false;
  }

  [[nodiscard]] bool Prepare(std::string* error) override {
    static_assert(kFusedBindings <= kMaxWindowsBoBindings,
                  "FusedDecodeLayerOp exceeds Windows 6-BO submission limit");
    if (prepared_) return true;
    if (engine_ == nullptr || !engine_->ready() ||
        engine_->session() == nullptr || reader_ == nullptr) {
      if (error != nullptr) *error = "FusedDecodeLayerOp: NPU session/reader not ready";
      return false;
    }
    const std::string kdir = DefaultKernelsDir();
    if (!HasCompiledKernel(spec_, kdir, &xclbin_path_, nullptr)) {
      if (error != nullptr) {
        *error = "FusedDecodeLayerOp: missing compiled kernel for " +
                 KernelStem(spec_) + " under " + kdir + "/fused_layer";
      }
      return false;
    }
    kernel_name_ = KernelStem(spec_);
    if (std::getenv("MBUFO_NPU_NO_HYBRID") == nullptr && spec_.attn_output_gate && spec_.rotary_factor == 0.25F) {
      const std::string hname =
          (spec_.hidden == 2048) ? "qwen35_2b_hybrid" : "qwen35_4b_hybrid";
      const auto hxcl = std::filesystem::path(kdir) / "fused_layer" / (hname + ".xclbin");
      std::error_code ec;
      if (std::filesystem::exists(hxcl, ec)) {
        xclbin_path_ = hxcl.string();
        kernel_name_ = hname + "_attn";
        use_hybrid_ = true;
      }
    }
    HrxSession* sess = engine_->session();

    const std::size_t D = spec_.hidden;
    const std::size_t I = spec_.inter;
    const std::size_t DH = spec_.head_dim;
    const std::size_t DQ = spec_.n_heads * DH;
    const std::size_t DQ_PROJ = spec_.attn_output_gate ? (2 * DQ) : DQ;
    const std::size_t DK = spec_.n_kv_heads * DH;

    auto q4_bytes = [](std::size_t m, std::size_t k) {
      return (m / 32) * (k / 256) * 5120u;
    };
    const std::size_t proj_bytes = q4_bytes(DQ_PROJ + 2 * DK, D) + q4_bytes(D, DQ) +
                                   q4_bytes(2 * I, D) + q4_bytes(D, I);
    // The V half starts at max_seq rows and the kernel reads whole 16-row
    // blocks, so the last V read ends at max_seq + ceil16(max_seq) rows. The
    // 32768-row span in design.py is only a declared type: allocating it cost
    // 128 MB per layer.
    const std::size_t kv_bytes =
        (spec_.max_seq + CeilBlock(spec_.max_seq)) * DK * sizeof(std::uint16_t);

    x_bo_ = sess->AllocBo(D * sizeof(std::uint16_t), error);
    proj_bo_ = sess->AllocBo(proj_bytes, error);
    rms_bo_ = sess->AllocBo(2u * D * sizeof(std::uint16_t), error);
    rope_rms_bo_ = sess->AllocBo(3u * DH * sizeof(std::uint16_t), error);
    kv_bo_ = sess->AllocBo(kv_bytes, error);
    if (!x_bo_ || !proj_bo_ || !rms_bo_ || !rope_rms_bo_ || !kv_bo_) {
      return false;
    }

    const std::string p = spec_.layers_prefix + "." + std::to_string(spec_.layer_idx);
    std::vector<float> in_w, post_w, qn_w, kn_w;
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

    auto* rope_dst = rope_rms_bo_->map<std::uint16_t*>();
    if (spec_.qk_norm) {
      if (!reader_->ReadF32(p + ".self_attn.q_norm.weight", DH, &qn_w, error) ||
          !reader_->ReadF32(p + ".self_attn.k_norm.weight", DH, &kn_w, error)) {
        return false;
      }
      if (spec_.rms_zero_centered) {
        for (float& v : qn_w) v += 1.0F;
        for (float& v : kn_w) v += 1.0F;
      }
      for (std::size_t i = 0; i < DH; ++i) {
        rope_dst[DH + i] = fused_detail::F32ToBf16Rne(qn_w[i]);
        rope_dst[2 * DH + i] = fused_detail::F32ToBf16Rne(kn_w[i]);
      }
    } else {
      const std::uint16_t one = fused_detail::F32ToBf16Rne(1.0F);
      std::fill_n(rope_dst + DH, 2 * DH, one);
    }
    rope_rms_bo_->flush();

    // Pack QKV, O, Up+Gate (interleaved every 512 rows), Down into proj_bo_
    auto* proj_dst = proj_bo_->map<std::uint8_t*>();
    std::size_t off = 0;

    std::vector<float> qw, kw, vw, qkv;
    if (!reader_->ReadF32(p + ".self_attn.q_proj.weight", DQ_PROJ * D, &qw, error) ||
        !reader_->ReadF32(p + ".self_attn.k_proj.weight", DK * D, &kw, error) ||
        !reader_->ReadF32(p + ".self_attn.v_proj.weight", DK * D, &vw, error)) {
      return false;
    }
    qkv.reserve((DQ_PROJ + 2 * DK) * D);
    qkv.insert(qkv.end(), qw.begin(), qw.end());
    qkv.insert(qkv.end(), kw.begin(), kw.end());
    qkv.insert(qkv.end(), vw.begin(), vw.end());
    fused_detail::PackQ4nxStream(qkv.data(), DQ_PROJ + 2 * DK, D, proj_dst + off);
    off += q4_bytes(DQ_PROJ + 2 * DK, D);

    std::vector<float> ow;
    if (!reader_->ReadF32(p + ".self_attn.o_proj.weight", D * DQ, &ow, error)) {
      return false;
    }
    fused_detail::PackQ4nxStream(ow.data(), D, DQ, proj_dst + off);
    off += q4_bytes(D, DQ);

    std::vector<float> upw, gatew, ug((2 * I) * D);
    if (!reader_->ReadF32(p + ".mlp.up_proj.weight", I * D, &upw, error) ||
        !reader_->ReadF32(p + ".mlp.gate_proj.weight", I * D, &gatew, error)) {
      return false;
    }
    // qwen3_glu.cc consumes [hid (512), gate (512)] interleaved pairs
    const std::size_t n_pairs = I / 512;
    for (std::size_t pr = 0; pr < n_pairs; ++pr) {
      std::copy_n(upw.data() + pr * 512 * D, 512 * D,
                  ug.data() + (2 * pr) * 512 * D);
      std::copy_n(gatew.data() + pr * 512 * D, 512 * D,
                  ug.data() + (2 * pr + 1) * 512 * D);
    }
    fused_detail::PackQ4nxStream(ug.data(), 2 * I, D, proj_dst + off);
    off += q4_bytes(2 * I, D);

    std::vector<float> dw;
    if (!reader_->ReadF32(p + ".mlp.down_proj.weight", D * I, &dw, error)) {
      return false;
    }
    fused_detail::PackQ4nxStream(dw.data(), D, I, proj_dst + off);
    proj_bo_->flush();

    prepared_ = true;
    return true;
  }

  [[nodiscard]] bool SyncToHost(kv::GqaKvCache* kv, std::size_t begin,
                                std::size_t end, float* /*gdn_state*/,
                                float* /*gdn_conv_state*/,
                                std::string* /*error*/) override {
    if (!prepared_ || begin >= end)
      return true;
    const std::size_t DK = spec_.n_kv_heads * spec_.head_dim;
    const std::size_t row = DK * sizeof(std::uint16_t);
    const auto* src = kv_bo_->map<const std::uint16_t*>();
    float* const half[] = {kv->KMut(spec_.layer_idx),
                           kv->VMut(spec_.layer_idx)};
    for (std::size_t h = 0; h < 2; ++h) {
      const std::size_t first = h * spec_.max_seq + begin;
      hrx::bo(*kv_bo_, (end - begin) * row, first * row).invalidate();
      for (std::size_t i = 0; i < (end - begin) * DK; ++i)
        half[h][begin * DK + i] = fused_detail::Bf16ToF32(src[first * DK + i]);
    }
    return true;
  }

  [[nodiscard]] bool SyncKvFromHost(const kv::GqaKvCache& kv,
                                    std::size_t filled,
                                    std::string* /*error*/) override {
    if (!prepared_)
      return true;
    const std::size_t DK = spec_.n_kv_heads * spec_.head_dim;
    auto* dst = kv_bo_->map<std::uint16_t*>();
    PackBf16Row(kv.K(spec_.layer_idx), dst, filled * DK);
    PackBf16Row(kv.V(spec_.layer_idx), dst + spec_.max_seq * DK, filled * DK);
    FlushRows(0, filled);
    ClearRows(filled, used_rows_);
    used_rows_ = filled;
    return true;
  }

  [[nodiscard]] bool Step(std::span<float> hidden_io,
                          const DecodeStepContext& ctx,
                          std::string* error) override {
    if (!prepared_) {
      if (error != nullptr) *error = "FusedDecodeLayerOp not prepared";
      return false;
    }
    const std::size_t D = spec_.hidden;
    const std::size_t DH = spec_.head_dim;
    hrx::bo* x_use = ctx.shared_x_bo_mut ? ctx.shared_x_bo_mut : x_bo_.get();
    if (!ctx.skip_x_upload) {
      auto* x_dst = x_use->map<std::uint16_t*>();
      for (std::size_t i = 0; i < D; ++i) {
        x_dst[i] = fused_detail::F32ToBf16Rne(hidden_io[i]);
      }
      x_use->flush();
    }

    if (ctx.rope_cs != nullptr && ctx.rope_sn != nullptr) {
      const std::size_t rot_dim =
          spec_.rotary_factor >= 1.0F
              ? DH
              : std::max<std::size_t>(
                    2, static_cast<std::size_t>(DH * spec_.rotary_factor) / 2u * 2u);
      const std::size_t rot_half = rot_dim / 2u;
      auto* r_dst = rope_rms_bo_->map<std::uint16_t*>();
      for (std::size_t i = 0; i < rot_half; ++i) {
        r_dst[i] = fused_detail::F32ToBf16Rne(ctx.rope_cs[i]);
        r_dst[rot_half + i] = fused_detail::F32ToBf16Rne(ctx.rope_sn[i]);
      }
      rope_rms_bo_->flush();
    }

    // A caller that rewinds must not leave later rows of the old text behind.
    ClearRows(ctx.pos, used_rows_);
    used_rows_ = ctx.pos + 1;

    HrxSession* sess = engine_->session();
    const std::string step_key = kernel_name_ + "_pos" + std::to_string(ctx.pos) +
                                 "_m" + std::to_string(ctx.max_l);
    if (!sess->HasIronKernel(step_key)) {
      const std::int32_t p_i = static_cast<std::int32_t>(ctx.pos);
      const std::int32_t m_i = static_cast<std::int32_t>(ctx.max_l);
      std::optional<std::vector<std::uint32_t>> words;
      if (spec_.hidden == 1024 && spec_.head_dim == 128) {
        words = generate_txn_qwen3_pred(p_i, m_i);
      } else if (spec_.hidden == 2048 && spec_.head_dim == 128) {
        words = generate_txn_main_sequence(p_i, m_i);
      } else if (spec_.hidden == 2048 && spec_.head_dim == 256 && spec_.attn_output_gate) {
        words = use_hybrid_ ? generate_txn_qwen35_2b_hybrid_attn(p_i, m_i)
                            : generate_txn_qwen35_2b(p_i, m_i);
      } else if (spec_.hidden == 2560 && spec_.head_dim == 256 && spec_.attn_output_gate) {
        words = use_hybrid_ ? generate_txn_qwen35_4b_hybrid_attn(p_i, m_i)
                            : generate_txn_qwen35_4b(p_i, m_i);
      }
      if (!words) {
        if (error != nullptr) *error = "generate_txn_main_sequence failed";
        return false;
      }
      if (!sess->LoadIronKernelWords(step_key, xclbin_path_, *words, error)) {
        return false;
      }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<const hrx::bo*> binds = {
        x_use, proj_bo_.get(), rms_bo_.get(), rope_rms_bo_.get(), kv_bo_.get()};
    if (!sess->RunKernelSync(step_key, binds, error)) {
      return false;
    }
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

 private:
  [[nodiscard]] static std::string DefaultKernelsDir() {
    if (const char* env = std::getenv("MBUFO_NPU_KERNELS_DIR")) {
      if (env[0] != '\0') return std::string(env);
    }
#if defined(_WIN32)
    return "C:/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
#else
    return "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
#endif
  }

  /// The attention kernel consumes the KV cache in blocks of 16 rows.
  [[nodiscard]] static constexpr std::size_t CeilBlock(std::size_t rows) {
    return (rows + 15u) / 16u * 16u;
  }

  /// Publish rows [begin, end) of both halves instead of the whole buffer.
  void FlushRows(std::size_t begin, std::size_t end) {
    if (begin >= end)
      return;
    const std::size_t row =
        spec_.n_kv_heads * spec_.head_dim * sizeof(std::uint16_t);
    hrx::bo(*kv_bo_, (end - begin) * row, begin * row).flush();
    hrx::bo(*kv_bo_, (end - begin) * row, (spec_.max_seq + begin) * row)
        .flush();
  }

  /// Zero rows left by an earlier sequence. The kernel masks the scores of rows
  /// past the current position but still multiplies their V rows in the same
  /// 16-row block, where large stale values cost precision: results then
  /// depended on the previous request.
  void ClearRows(std::size_t begin, std::size_t end) {
    if (begin >= end)
      return;
    const std::size_t DK = spec_.n_kv_heads * spec_.head_dim;
    auto* dst = kv_bo_->map<std::uint16_t*>();
    std::fill_n(dst + begin * DK, (end - begin) * DK, std::uint16_t{0});
    std::fill_n(dst + (spec_.max_seq + begin) * DK, (end - begin) * DK,
                std::uint16_t{0});
    FlushRows(begin, end);
  }

  DecodeLayerSpec spec_;
  NpuQuantGemmEngine* engine_ = nullptr;
  const NpuShardReader* reader_ = nullptr;
  std::size_t used_rows_ = 0;  // rows of kv_bo_ that may hold data
  std::string kernel_name_ = "fused_full_attn";
  std::string xclbin_path_;
  std::unique_ptr<hrx::ext::bo> x_bo_, proj_bo_, rms_bo_, rope_rms_bo_, kv_bo_;
  bool prepared_ = false;
  bool use_hybrid_ = false;
};

}  // namespace mbufo::core::npu
