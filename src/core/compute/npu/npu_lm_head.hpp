#pragma once
// 3-BO Q4NX NPU Matvec / LMHead operator (RMSNorm + Q4NX matvec) for Qwen3 / Qwen3.5.
// Uses stock AIE2P IRON LMHead xclbin+insts (<= 3 BOs: y_out, w_q4nx, [x, gamma]).

#include <algorithm>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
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
#include <vector>

#include "src/core/compute/npu/npu_decode_layer.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"

namespace mbufo::core::npu {

#if defined(__x86_64__) || defined(_M_X64)
__attribute__((target("avx512f"))) inline std::uint32_t ArgmaxBf16Avx512(
    const std::uint16_t* y, std::size_t n) {
  std::size_t i = 0;
  std::uint32_t best_idx = 0;
  float best_val = -1e38F;
  if (n >= 16u) {
    __m512 vmax = _mm512_set1_ps(-1e38F);
    __m512i vidx = _mm512_setzero_si512();
    const __m512i vstep = _mm512_set1_epi32(16);
    __m512i vcur = _mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0);
    for (; i + 16u <= n; i += 16u) {
      __m256i vh = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(y + i));
      __m512i vi = _mm512_slli_epi32(_mm512_cvtepu16_epi32(vh), 16);
      __m512 vf = _mm512_castsi512_ps(vi);
      __mmask16 m = _mm512_cmp_ps_mask(vf, vmax, _CMP_GT_OQ);
      vmax = _mm512_mask_mov_ps(vmax, m, vf);
      vidx = _mm512_mask_mov_epi32(vidx, m, vcur);
      vcur = _mm512_add_epi32(vcur, vstep);
    }
    alignas(64) float fbuf[16];
    alignas(64) std::uint32_t ibuf[16];
    _mm512_store_ps(fbuf, vmax);
    _mm512_store_si512(ibuf, vidx);
    for (int k = 0; k < 16; ++k) {
      if (fbuf[k] > best_val || (fbuf[k] == best_val && ibuf[k] < best_idx)) {
        best_val = fbuf[k];
        best_idx = ibuf[k];
      }
    }
  }
  for (; i < n; ++i) {
    std::uint32_t u = static_cast<std::uint32_t>(y[i]) << 16;
    float v;
    std::memcpy(&v, &u, sizeof(float));
    if (v > best_val) {
      best_val = v;
      best_idx = static_cast<std::uint32_t>(i);
    }
  }
  return best_idx;
}
#endif

class NpuLmHeadOp {
 public:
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

  [[nodiscard]] static bool HasCompiledKernel(
      std::size_t dim, std::size_t vocab, const std::string& kernels_dir,
      std::size_t* vocab_pad_out = nullptr, std::string* xclbin_out = nullptr,
      std::string* insts_out = nullptr) {
    if (kernels_dir.empty() || dim == 0 || (dim % 256u) != 0 || vocab == 0) {
      return false;
    }
    const std::size_t vpad = ((vocab + 1023u) / 1024u) * 1024u;
    const std::string stem =
        "qwen3_lm_head_d" + std::to_string(dim) + "_v" + std::to_string(vpad);
    const std::filesystem::path dir =
        std::filesystem::path(kernels_dir) / "fused_layer";
    const auto xclbin = dir / (stem + ".xclbin");
    const auto insts = dir / (stem + ".insts.bin");
    std::error_code ec;
    if (std::filesystem::exists(xclbin, ec) &&
        std::filesystem::exists(insts, ec)) {
      if (vocab_pad_out != nullptr) *vocab_pad_out = vpad;
      if (xclbin_out != nullptr) *xclbin_out = xclbin.string();
      if (insts_out != nullptr) *insts_out = insts.string();
      return true;
    }
    return false;
  }

  [[nodiscard]] bool Prepare(NpuQuantGemmEngine* engine,
                             const float* head_table, std::size_t vocab,
                             std::size_t dim, const float* final_norm_w,
                             std::string* error, std::size_t stride_k = 0,
                             std::size_t k_offset = 0) {
    if (prepared_) return true;
    if (engine == nullptr || !engine->ready() || engine->session() == nullptr ||
        head_table == nullptr) {
      if (error != nullptr) *error = "NpuLmHeadOp: invalid args or session";
      return false;
    }
    std::string xclbin_path, insts_path;
    if (!HasCompiledKernel(dim, vocab, DefaultKernelsDir(), &vocab_pad_,
                           &xclbin_path, &insts_path)) {
      if (error != nullptr) {
        *error = "NpuLmHeadOp: missing compiled kernel for d=" +
                 std::to_string(dim) + " v=" + std::to_string(vocab);
      }
      return false;
    }
    dim_ = dim;
    vocab_ = vocab;
    engine_ = engine;
    HrxSession* sess = engine_->session();
    kernel_key_ = "lm_head_d" + std::to_string(dim_) + "_v" +
                  std::to_string(vocab_pad_);

    if (!sess->HasIronKernel(kernel_key_)) {
      std::ifstream ifs(insts_path, std::ios::binary | std::ios::ate);
      if (!ifs) {
        if (error != nullptr) {
          *error = "NpuLmHeadOp: failed to open " + insts_path;
        }
        return false;
      }
      const auto sz = static_cast<std::size_t>(ifs.tellg());
      ifs.seekg(0);
      std::vector<std::uint32_t> words(sz / sizeof(std::uint32_t));
      if (!ifs.read(reinterpret_cast<char*>(words.data()),
                    static_cast<std::streamsize>(words.size() * 4))) {
        if (error != nullptr) {
          *error = "NpuLmHeadOp: failed to read " + insts_path;
        }
        return false;
      }
      if (!sess->LoadIronKernelWords(kernel_key_, xclbin_path, words, error)) {
        return false;
      }
    }

    const std::size_t rounds = vocab_pad_ / 1024u;
    const std::size_t k_blocks = dim_ / 256u;
    const std::size_t w_bytes = rounds * 8u * k_blocks * 4u * 5120u;
    y_bo_ = sess->AllocBo(vocab_pad_ * sizeof(std::uint16_t), error);
    w_bo_ = sess->AllocBo(w_bytes, error);
    x_bo_ = sess->AllocBo(2u * dim_ * sizeof(std::uint16_t), error);
    if (!y_bo_ || !w_bo_ || !x_bo_) return false;

    const std::size_t row_stride = (stride_k == 0) ? dim_ : stride_k;
    PackWeights(head_table, vocab_, dim_, row_stride, k_offset, vocab_pad_,
                w_bo_->map<std::uint8_t*>());
    w_bo_->flush();

    auto* x_dst = x_bo_->map<std::uint16_t*>();
    if (final_norm_w != nullptr) {
      for (std::size_t i = 0; i < dim_; ++i) {
        x_dst[dim_ + i] = fused_detail::F32ToBf16Rne(final_norm_w[i]);
      }
    } else {
      for (std::size_t i = 0; i < dim_; ++i) {
        x_dst[dim_ + i] = 0x3F80u;  // bf16 1.0F
      }
    }
    x_bo_->flush();
    y_host_.resize(vocab_);

    prepared_ = true;
    return true;
  }

  [[nodiscard]] bool Top1Raw(const float* hidden, std::uint32_t* top1_out,
                             double* npu_ms = nullptr,
                             std::string* error = nullptr) {
    if (!RunRaw(hidden, npu_ms, error)) return false;
    const auto* y_ptr = y_bo_->map<const std::uint16_t*>();
    std::uint32_t best_idx = 0;
#if defined(__x86_64__) || defined(_M_X64)
    if (__builtin_cpu_supports("avx512f")) {
      best_idx = ArgmaxBf16Avx512(y_ptr, vocab_);
    } else
#endif
    {
      float best_val = fused_detail::Bf16ToF32(y_ptr[0]);
      for (std::size_t i = 1; i < vocab_; ++i) {
        const float v = fused_detail::Bf16ToF32(y_ptr[i]);
        if (v > best_val) {
          best_val = v;
          best_idx = static_cast<std::uint32_t>(i);
        }
      }
    }
    if (top1_out != nullptr) *top1_out = best_idx;
    return true;
  }

  [[nodiscard]] bool LogitsRaw(const float* hidden, std::vector<float>* logits,
                               double* npu_ms = nullptr,
                               std::string* error = nullptr) {
    logits->resize(vocab_);
    return ForwardRaw(hidden, vocab_, logits->data(), npu_ms, error);
  }

  /// Runs RMSNorm(x) * gamma @ W^T and copies first `out_rows` bf16->f32.
  [[nodiscard]] bool ForwardRaw(const float* x, std::size_t out_rows,
                                float* out, double* npu_ms = nullptr,
                                std::string* error = nullptr) {
    if (!RunRaw(x, npu_ms, error)) return false;
    std::memcpy(y_host_.data(), y_bo_->map<const std::uint16_t*>(),
                out_rows * sizeof(std::uint16_t));
    for (std::size_t i = 0; i < out_rows; ++i) {
      out[i] = fused_detail::Bf16ToF32(y_host_[i]);
    }
    return true;
  }

  /// Runs x @ W^T (gamma must be 1.0F) by multiplying output by rms(x).
  [[nodiscard]] bool ForwardNoNorm(const float* x, std::size_t out_rows,
                                   float* out, bool accum = false,
                                   double* npu_ms = nullptr,
                                   std::string* error = nullptr) {
    double ss = 0.0;
    for (std::size_t i = 0; i < dim_; ++i) {
      ss += static_cast<double>(x[i]) * x[i];
    }
    const float rms = static_cast<float>(
        std::sqrt(ss / static_cast<double>(dim_) + 1.0e-6));
    if (!RunRaw(x, npu_ms, error)) return false;
    std::memcpy(y_host_.data(), y_bo_->map<const std::uint16_t*>(),
                out_rows * sizeof(std::uint16_t));
    if (accum) {
      for (std::size_t i = 0; i < out_rows; ++i) {
        out[i] += fused_detail::Bf16ToF32(y_host_[i]) * rms;
      }
    } else {
      for (std::size_t i = 0; i < out_rows; ++i) {
        out[i] = fused_detail::Bf16ToF32(y_host_[i]) * rms;
      }
    }
    return true;
  }

 private:
  [[nodiscard]] bool RunRaw(const float* hidden, double* npu_ms,
                            std::string* error) {
    if (!prepared_) {
      if (error != nullptr) *error = "NpuLmHeadOp not prepared";
      return false;
    }
    auto* x_dst = x_bo_->map<std::uint16_t*>();
    for (std::size_t i = 0; i < dim_; ++i) {
      x_dst[i] = fused_detail::F32ToBf16Rne(hidden[i]);
    }
    x_bo_->flush();

    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<const hrx::bo*> binds = {y_bo_.get(), w_bo_.get(), x_bo_.get()};
    if (!engine_->session()->RunKernelSync(kernel_key_, binds, error)) {
      return false;
    }
    if (npu_ms != nullptr) {
      *npu_ms += std::chrono::duration<double, std::milli>(
                     std::chrono::steady_clock::now() - t0)
                     .count();
    }
    y_bo_->invalidate();
    return true;
  }

  static void PackWeights(const float* w, std::size_t vocab, std::size_t dim,
                          std::size_t row_stride, std::size_t k_offset,
                          std::size_t vocab_pad, std::uint8_t* dst) {
    const std::size_t rounds = vocab_pad / 1024u;
    const std::size_t k_blocks = dim / 256u;
    PoolFor(rounds, [&](std::size_t r0, std::size_t r1) {
      for (std::size_t rnd = r0; rnd < r1; ++rnd) {
      for (std::size_t col = 0; col < 8u; ++col) {
        for (std::size_t kb = 0; kb < k_blocks; ++kb) {
          const std::size_t k0 = kb * 256u;
          for (std::size_t row = 0; row < 4u; ++row) {
            const std::size_t n0 = ((rnd * 8u + col) * 4u + row) * 32u;
            const std::size_t blk_idx =
                ((rnd * 8u + col) * k_blocks + kb) * 4u + row;
            std::uint8_t* blk = dst + blk_idx * 5120u;
            auto* sc_p = reinterpret_cast<std::uint16_t*>(blk);
            auto* mn_p = reinterpret_cast<std::uint16_t*>(blk + 512u);
            std::uint8_t* q0_p = blk + 1024u;
            std::uint8_t* q1_p = blk + 3072u;

            std::uint8_t q[32][256];
            for (std::size_t r = 0; r < 32u; ++r) {
              const std::size_t n = n0 + r;
              if (n >= vocab) {
                for (std::size_t g = 0; g < 8u; ++g) {
                  sc_p[g * 32u + r] = 0x3F80u;  // bf16 1.0
                  mn_p[g * 32u + r] = 0;
                }
                std::memset(q[r], 0, 256u);
                continue;
              }
              const float* wrow = w + n * row_stride + k_offset + k0;
              for (std::size_t g = 0; g < 8u; ++g) {
                const float* wg = wrow + g * 32u;
                float mn = wg[0], mx = wg[0];
                for (std::size_t i = 1; i < 32u; ++i) {
                  mn = std::min(mn, wg[i]);
                  mx = std::max(mx, wg[i]);
                }
                const float sc_raw = (mx > mn) ? ((mx - mn) / 15.0F) : 1.0F;
                const std::uint16_t sc_b = fused_detail::F32ToBf16Rne(sc_raw);
                const std::uint16_t mn_b = fused_detail::F32ToBf16Rne(mn);
                sc_p[g * 32u + r] = sc_b;
                mn_p[g * 32u + r] = mn_b;
                const float sc_f = fused_detail::Bf16ToF32(sc_b);
                const float mn_f = fused_detail::Bf16ToF32(mn_b);
                const float inv_s = (sc_f != 0.0F) ? (1.0F / sc_f) : 0.0F;
                for (std::size_t i = 0; i < 32u; ++i) {
                  int qi = static_cast<int>(
                      std::nearbyintf((wg[i] - mn_f) * inv_s));
                  qi = std::clamp(qi, 0, 15);
                  q[r][g * 32u + i] = static_cast<std::uint8_t>(qi);
                }
              }
            }
            for (std::size_t k = 0; k < 256u; ++k) {
              for (std::size_t j = 0; j < 8u; ++j) {
                q0_p[k * 8u + j] = static_cast<std::uint8_t>(
                    (q[2u * j][k] & 0xFu) | ((q[2u * j + 1u][k] & 0xFu) << 4));
                q1_p[k * 8u + j] = static_cast<std::uint8_t>(
                    (q[16u + 2u * j][k] & 0xFu) |
                    ((q[16u + 2u * j + 1u][k] & 0xFu) << 4));
              }
            }
          }
        }
      }
      }
    }, 1);
  }

  bool prepared_ = false;
  std::size_t dim_ = 0;
  std::size_t vocab_ = 0;
  std::size_t vocab_pad_ = 0;
  NpuQuantGemmEngine* engine_ = nullptr;
  std::string kernel_key_;
  std::unique_ptr<hrx::bo> y_bo_, w_bo_, x_bo_;
  std::vector<std::uint16_t> y_host_;
};

}  // namespace mbufo::core::npu
