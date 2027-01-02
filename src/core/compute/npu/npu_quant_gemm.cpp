#include "src/core/compute/npu/npu_quant_gemm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "src/core/compute/npu/npu_host_bf16.hpp"

#include <filesystem>
#include <thread>
#include <utility>

#include "src/core/compute/npu/npu_flash_attention.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_pooling.hpp"
#include "src/core/quant/parallel.hpp"

#if defined(_WIN32)
#include <windows.h>
#else
#include <dlfcn.h>
#endif
namespace {
bool CpuBaselineOn() {
  static const bool on = std::getenv("MBUFO_NPU_CPU_BASELINE") != nullptr;
  return on;
}
thread_local bool g_cpu_pack_scope = false;  // CpuPackScope (Stage 66)
bool CpuPackOn() { return CpuBaselineOn() || g_cpu_pack_scope; }
using SgemmFn = void (*)(int, int, int, int, int, int, float, const float*, int,
                         const float*, int, float, float*, int);
// Runtime library loading (dlopen on POSIX, LoadLibrary on Windows); the
// handle is intentionally leaked so the function pointer outlives callers.
void* DlOpenLib(const char* name) {
#if defined(_WIN32)
  return static_cast<void*>(LoadLibraryA(name));
#else
  return dlopen(name, RTLD_NOW);
#endif
}
void* DlSymLib(void* handle, const char* symbol) {
#if defined(_WIN32)
  return reinterpret_cast<void*>(
      GetProcAddress(static_cast<HMODULE>(handle), symbol));
#else
  return dlsym(handle, symbol);
#endif
}
SgemmFn CpuSgemmFn() {
  static SgemmFn fn = [] {
#if defined(_WIN32)
    void* h = DlOpenLib("libopenblas.dll");
#else
    void* h = DlOpenLib("libopenblaso.so.0");
#endif
    if (h == nullptr) return SgemmFn{nullptr};
    using SetT = void (*)(int);
    if (auto st = reinterpret_cast<SetT>(DlSymLib(h, "openblas_set_num_threads")))
      st(std::getenv("MBUFO_CPU_THREADS") != nullptr ? std::atoi(std::getenv("MBUFO_CPU_THREADS")) : 16);
    return reinterpret_cast<SgemmFn>(DlSymLib(h, "cblas_sgemm"));
  }();
  return fn;
}

#include <immintrin.h>
// CPU baseline for small M (decode / short sequences): memory-bound, so split
// the weight rows across all threads; each thread streams its rows once and
// reuses every weight row (L1) for up to 8 activation rows at a time.
struct CpuSkinnyGemmRow {
  const float* A;
  const float* W;
  const float* bias;
  float* C;
  std::size_t M, N, K;
  __attribute__((target("avx512f"))) void operator()(std::size_t n) const {
    const float* w = W + n * K;
    for (std::size_t m0 = 0; m0 < M; m0 += 8) {
      const std::size_t mb = std::min<std::size_t>(8, M - m0);
      __m512 acc[8];
      for (std::size_t j = 0; j < 8; ++j) acc[j] = _mm512_setzero_ps();
      for (std::size_t k = 0; k < K; k += 16) {
        const __m512 wv = _mm512_loadu_ps(w + k);
        for (std::size_t j = 0; j < mb; ++j)
          acc[j] = _mm512_fmadd_ps(wv, _mm512_loadu_ps(A + (m0 + j) * K + k), acc[j]);
      }
      for (std::size_t j = 0; j < mb; ++j)
        C[(m0 + j) * N + n] =
            _mm512_reduce_add_ps(acc[j]) + (bias != nullptr ? bias[n] : 0.0F);
    }
  }
};

void CpuSkinnyGemm(
    const float* A, std::size_t M, const float* W, std::size_t N, std::size_t K,
    const float* bias, float* C) {
  // A pool, not OpenMP: clang-cl misaligns the __m512 stack slots of
  // OpenMP-outlined regions inside target-attributed functions (vmovaps #GP on
  // Windows), which crashed every host-conv call in the MSVC build.
  const CpuSkinnyGemmRow row{A, W, bias, C, M, N, K};
  ::mbufo::core::npu::PoolFor(
      N,
      [&](std::size_t b, std::size_t e) {
        for (std::size_t n = b; n < e; ++n)
          row(n);
      },
      8);
}
}  // namespace

namespace mbufo::core::npu {

namespace {

inline void EncodeBfp16Block8(const float vals[8],
                              std::uint8_t out[9]) noexcept {
  std::uint32_t bits[8];
  bool sign[8];
  std::uint32_t exp[8];
  std::uint32_t mant[8];
  std::uint32_t max_exp = 0;
  for (int i = 0; i < 8; ++i) {
    const float fv = std::isfinite(vals[i]) ? vals[i] : 0.0f;
    std::memcpy(&bits[i], &fv, sizeof(std::uint32_t));
    sign[i] = (bits[i] >> 31u) != 0u;
    exp[i] = (bits[i] >> 23u) & 0xFFu;
    mant[i] = (bits[i] & 0x7FFFFFu) | ((exp[i] != 0u) ? 0x800000u : 0u);
    if (exp[i] > max_exp)
      max_exp = exp[i];
  }
  out[0] = static_cast<std::uint8_t>(max_exp);
  for (int i = 0; i < 8; ++i) {
    const std::uint32_t shift = max_exp - exp[i];
    std::int8_t m = 0;
    if (shift >= 32u) {
      m = sign[i] ? static_cast<std::int8_t>(-1) : static_cast<std::int8_t>(0);
    } else {
      const std::uint32_t m32 =
          sign[i]
              ? static_cast<std::uint32_t>(-static_cast<std::int32_t>(mant[i]))
              : mant[i];
      const std::int8_t base_m = static_cast<std::int8_t>((m32 >> 17u) & 0xFFu);
      const std::int32_t shifted = static_cast<std::int32_t>(base_m) >>
                                   std::min<std::uint32_t>(shift, 31u);
      m = static_cast<std::int8_t>(shifted);
    }
    out[1 + i] = static_cast<std::uint8_t>(m);
  }
}

// Measured on XDNA2 (Q8, 64-row chunk, chained dispatch): a 1024x1024 block
// costs ~60 us and a 256x256 block ~22 us, i.e. a 256 block runs at ~0.38
// TFLOPS against ~2.3 for a 1024 block. Dimensions that are not multiples of
// 1024 used to fall back to 256 blocks for the tail (Z-Image's 3840 ran at
// 0.3 TFLOPS), so a dimension is zero-padded to the next multiple of 1024
// whenever the model below says the padded schedule is cheaper. Padded K rows
// and N columns are zero weights; Gemm zero-fills A beyond K and drops the
// output columns beyond N, so results are unchanged.
constexpr double kBlock1024Us = 60.0;
constexpr double kBlock256Us = 22.0;

[[nodiscard]] double ScheduleCostUs(std::size_t K, std::size_t N) noexcept {
  const std::size_t k1024 = (K / 1024u) * 1024u;
  const std::size_t n1024 = (N / 1024u) * 1024u;
  const std::size_t big = (k1024 / 1024u) * (n1024 / 1024u);
  const std::size_t small = (k1024 / 1024u) * ((N - n1024) / 256u) * 4u +
                            ((K - k1024) / 256u) * (N / 256u);
  return big * kBlock1024Us + small * kBlock256Us;
}

[[nodiscard]] std::size_t RoundUp1024(std::size_t v) noexcept {
  return (v + 1023u) / 1024u * 1024u;
}

void ChoosePaddedDims(std::size_t K, std::size_t N, std::size_t* Kp,
                      std::size_t* Np) noexcept {
  *Kp = K;
  *Np = N;
  double best = ScheduleCostUs(K, N);
  for (const std::size_t kc : {K, RoundUp1024(K)}) {
    for (const std::size_t nc : {N, RoundUp1024(N)}) {
      const double c = ScheduleCostUs(kc, nc);
      if (c < best) {
        best = c;
        *Kp = kc;
        *Np = nc;
      }
    }
  }
}

// Gathers the 64x64 K-major tile at (k_off, n_off) of a logical [K, N]
// matrix into `tile`, zero-filling whatever lies in the padding.
template<typename Fetch>
void GatherTileKN(std::size_t k_off, std::size_t n_off, std::size_t K,
                  std::size_t N, Fetch&& fetch, float* tile) {
  for (std::size_t k = 0; k < 64u; ++k) {
    for (std::size_t n = 0; n < 64u; ++n) {
      tile[k * 64u + n] =
          (k_off + k < K && n_off + n < N) ? fetch(k_off + k, n_off + n) : 0.0f;
    }
  }
}

/// Session name of the long-K kernel for `span` K blocks.
std::string LongKName(bool q8, std::size_t span) {
  return std::string(q8 ? "q8_lk" : "q4_lk") + std::to_string(span);
}

void BuildBlockSchedule(std::size_t K, std::size_t N, NpuQuantMode mode,
                        std::vector<QuantWeightBlock>* blocks,
                        std::size_t* total_bytes, bool host_bytes = true) {
  blocks->clear();
  *total_bytes = 0;
  const std::size_t k1024 = (K / 1024u) * 1024u;
  const std::size_t n1024 = (N / 1024u) * 1024u;
  const std::size_t b1024_bytes =
      (mode == NpuQuantMode::kQ8Bfp16) ? kQ8Block1024Bytes : kQ4Block1024Bytes;
  const std::size_t b256_bytes =
      (mode == NpuQuantMode::kQ8Bfp16) ? kQ8Block256Bytes : kQ4Block256Bytes;

  for (std::size_t k0 = 0; k0 < k1024; k0 += 1024u) {
    for (std::size_t n0 = 0; n0 < n1024; n0 += 1024u) {
      QuantWeightBlock blk;
      blk.k0 = k0;
      blk.n0 = n0;
      blk.block_dim = 1024u;
      if (host_bytes)
        blk.host_bytes.resize(b1024_bytes);
      *total_bytes += b1024_bytes;
      blocks->push_back(std::move(blk));
    }
    for (std::size_t n0 = n1024; n0 < N; n0 += 256u) {
      for (std::size_t ks = 0; ks < 1024u; ks += 256u) {
        QuantWeightBlock blk;
        blk.k0 = k0 + ks;
        blk.n0 = n0;
        blk.block_dim = 256u;
        if (host_bytes)
          blk.host_bytes.resize(b256_bytes);
        *total_bytes += b256_bytes;
        blocks->push_back(std::move(blk));
      }
    }
  }
  for (std::size_t k0 = k1024; k0 < K; k0 += 256u) {
    for (std::size_t n0 = 0; n0 < N; n0 += 256u) {
      QuantWeightBlock blk;
      blk.k0 = k0;
      blk.n0 = n0;
      blk.block_dim = 256u;
      if (host_bytes)
        blk.host_bytes.resize(b256_bytes);
      *total_bytes += b256_bytes;
      blocks->push_back(std::move(blk));
    }
  }
}

}  // namespace

void PackTileQ8Bfp16KN(const float* w_kn, std::size_t ld_n,
                       std::uint8_t* out_4608) noexcept {
  for (int n8 = 0; n8 < 8; ++n8) {
    for (int ks = 0; ks < 8; ++ks) {
      for (int t = 0; t < 8; ++t) {
        float vals[8];
        const std::size_t n = static_cast<std::size_t>(n8 * 8 + t);
        for (int s = 0; s < 8; ++s) {
          const std::size_t k = static_cast<std::size_t>(ks * 8 + s);
          vals[s] = w_kn[k * ld_n + n];
        }
        EncodeBfp16Block8(vals, out_4608 + ((n8 * 8 + ks) * 8 + t) * 9);
      }
    }
  }
}

void PackTileQ4Q4nxKN(const float* w_kn, std::size_t ld_n,
                      std::uint8_t* out_2560) noexcept {
  std::uint16_t scales[2][64];
  std::uint16_t mins[2][64];
  std::uint8_t q[64][64];

  for (int kg = 0; kg < 2; ++kg) {
    const int k_base = kg * 32;
    for (int n = 0; n < 64; ++n) {
      float w_min = w_kn[static_cast<std::size_t>(k_base) * ld_n + n];
      float w_max = w_min;
      for (int k = k_base + 1; k < k_base + 32; ++k) {
        const float v = w_kn[static_cast<std::size_t>(k) * ld_n + n];
        if (v < w_min)
          w_min = v;
        if (v > w_max)
          w_max = v;
      }
      const std::uint16_t mn_bf = FloatToBf16Rne(w_min);
      const float mn_f = Bf16BitsToFloat(mn_bf);
      const std::uint16_t sc_bf = FloatToBf16Rne((w_max - mn_f) / 15.0f);
      const float sc_f = Bf16BitsToFloat(sc_bf);
      scales[kg][n] = sc_bf;
      mins[kg][n] = mn_bf;

      for (int k = k_base; k < k_base + 32; ++k) {
        const float v = w_kn[static_cast<std::size_t>(k) * ld_n + n];
        int qi = 0;
        if (sc_f > 0.0f) {
          qi = static_cast<int>(std::rint((v - mn_f) / sc_f));
        }
        q[k][n] = static_cast<std::uint8_t>(std::clamp(qi, 0, 15));
      }
    }
  }

  std::memcpy(out_2560, scales, 256);
  std::memcpy(out_2560 + 256, mins, 256);
  std::uint8_t* p = out_2560 + 512;
  for (int nb = 0; nb < 4; ++nb) {
    for (int k = 0; k < 64; ++k) {
      for (int pair = 0; pair < 8; ++pair) {
        const std::uint8_t lo = q[k][nb * 16 + 2 * pair] & 0x0Fu;
        const std::uint8_t hi = q[k][nb * 16 + 2 * pair + 1] & 0x0Fu;
        *p++ = static_cast<std::uint8_t>(lo | (hi << 4u));
      }
    }
  }
}

void DequantTileQ4Q4nxToFloatKN(const std::uint8_t* in_2560,
                                float* out_kn_64x64) noexcept {
  std::uint16_t scales[2][64];
  std::uint16_t mins[2][64];
  std::memcpy(scales, in_2560, 256);
  std::memcpy(mins, in_2560 + 256, 256);
  const std::uint8_t* p = in_2560 + 512;
  for (int nb = 0; nb < 4; ++nb) {
    for (int k = 0; k < 64; ++k) {
      const int kg = k / 32;
      for (int pair = 0; pair < 8; ++pair) {
        const std::uint8_t byte = *p++;
        const int n0 = nb * 16 + 2 * pair;
        const int n1 = n0 + 1;
        const float q0 = static_cast<float>(byte & 0x0Fu);
        const float q1 = static_cast<float>((byte >> 4u) & 0x0Fu);
        out_kn_64x64[k * 64 + n0] = Bf16BitsToFloat(mins[kg][n0]) +
                                    Bf16BitsToFloat(scales[kg][n0]) * q0;
        out_kn_64x64[k * 64 + n1] = Bf16BitsToFloat(mins[kg][n1]) +
                                    Bf16BitsToFloat(scales[kg][n1]) * q1;
      }
    }
  }
}

bool CpuPackRequested() { return CpuPackOn(); }
CpuPackScope::CpuPackScope(bool on) : prev_(g_cpu_pack_scope) {
  if (on)
    g_cpu_pack_scope = true;
}
CpuPackScope::~CpuPackScope() { g_cpu_pack_scope = prev_; }

NpuQuantGemmEngine::NpuQuantGemmEngine() = default;
NpuQuantGemmEngine::~NpuQuantGemmEngine() {
  for (const auto& [key, v] : gv_trace_)
    std::fprintf(stderr, "[gemv-trace] %s calls=%zu avg_ms=%.3f total_ms=%.1f\n", key.c_str(), v.first,
                 v.second / static_cast<double>(v.first), v.second);
  if (stats_.calls > 0) {
    std::fprintf(stderr,
                 "[npu-gemm] calls=%llu wall=%.0fms npu=%.0fms host=%.0fms "
                 "(%.0f%% host) "
                 "%.2f TFLOPS overall\n",
                 static_cast<unsigned long long>(stats_.calls), stats_.wall_ms,
                 stats_.npu_ms, stats_.host_ms(),
                 100.0 * stats_.host_ms() / std::max(stats_.wall_ms, 1e-9),
                 stats_.flop / std::max(stats_.wall_ms, 1e-9) / 1e9);
  }
}

bool NpuQuantGemmEngine::FlashAttentionSupports(std::size_t n,
                                                std::size_t heads) {
  if (!ready_ || session_ == nullptr)
    return false;
  if (flash_ == nullptr) {
    flash_ = std::make_unique<NpuFlashAttention>(
        session_.get(),
        (std::filesystem::path(kernel_dir_).parent_path() / "flash_mha")
            .string());
    // A length change on the resident flash kernel only takes effect after
    // another xclbin ran: a one-block GEMM is that other xclbin.
    flash_->set_evict([this](std::string* e) {
      std::vector<float> w(256 * 256, 0.F), a(64 * 256, 0.F), c(64 * 256);
      if (evict_w_.blocks.empty() &&
          !PackMatrixKN(w.data(), 256, 256, NpuQuantMode::kQ8Bfp16, true,
                        &evict_w_, e))
        return false;
      return Gemm(a.data(), 64, evict_w_, c.data(), nullptr, nullptr, e);
    });
  }
  return flash_->Supports(n, heads);
}

bool NpuQuantGemmEngine::FlashAttention(const float* q, const float* k,
                                        const float* v, std::size_t n,
                                        std::size_t heads, float* ctx,
                                        std::string* error) {
  if (!FlashAttentionSupports(n, heads)) {
    if (error != nullptr)
      *error = "flash attention: no kernel for this shape";
    return false;
  }
  return flash_->Run(q, k, v, n, heads, ctx, error);
}


bool NpuQuantGemmEngine::FlashAttentionD64Supports(std::size_t n,
                                                   std::size_t heads) {
  if (!ready_ || session_ == nullptr)
    return false;
  if (flash_d64_ == nullptr) {
    flash_d64_ = std::make_unique<NpuFlashAttention>(
        session_.get(),
        (std::filesystem::path(kernel_dir_).parent_path() / "flash_mha")
            .string(),
        64);
    flash_d64_->set_evict([this](std::string* e) {
      std::vector<float> w(256 * 256, 0.F), a(64 * 256, 0.F), c(64 * 256);
      if (evict_w_.blocks.empty() &&
          !PackMatrixKN(w.data(), 256, 256, NpuQuantMode::kQ8Bfp16, true,
                        &evict_w_, e))
        return false;
      return Gemm(a.data(), 64, evict_w_, c.data(), nullptr, nullptr, e);
    });
  }
  return flash_d64_->Supports(n, heads);
}

bool NpuQuantGemmEngine::FlashAttentionD64(const float* q, const float* k,
                                           const float* v, std::size_t n,
                                           std::size_t heads, float* ctx,
                                           std::string* error, std::size_t src_row_stride) {
  if (!FlashAttentionD64Supports(n, heads)) {
    if (error != nullptr)
      *error = "flash attention d64: no kernel for this shape";
    return false;
  }
  return flash_d64_->Run(q, k, v, n, heads, ctx, error, src_row_stride);
}

bool NpuQuantGemmEngine::Init(const std::string& kernel_dir,
                              std::string* error) {
  ready_ = false;
  std::string dir = kernel_dir;
  if (dir.empty()) {
    if (const char* env = std::getenv("MBUFO_NPU_QUANT_KERNELS");
        env != nullptr && env[0] != '\0') {
      dir = env;
    } else {
#if defined(_WIN32)
      dir = "C:/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
#else
      dir = "/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm";
#endif
    }
  }
  kernel_dir_ = dir;
  session_ = HrxSession::Open(0, error);
  if (session_ == nullptr)
    return false;

  const char* kNames[4] = {"q8_256x256", "q8_1024x1024", "q4_256x256",
                           "q4_1024x1024"};
  for (const char* name : kNames) {
    const std::string xcl = dir + "/" + name + ".xclbin";
    const std::string ins = dir + "/" + name + ".insts.bin";
    if (!session_->LoadIronKernel(name, xcl, ins, error))
      return false;
  }

  // Overlay image (default on when `overlay_q8` sits next to the quant_gemm
  // kernels; MBUFO_NPU_OVERLAY_DIR picks another directory, MBUFO_NPU_NO_OVERLAY=1
  // turns it off): the m64 Q8 GEMM family and the element-wise kernels share
  // one hardware image, so alternating them costs no context switch. The names
  // stay the stock ones; only the xclbin/insts behind them change.
  overlay_ = false;
  std::string overlay_dir;
  if (const char* od = std::getenv("MBUFO_NPU_OVERLAY_DIR");
      od != nullptr && od[0] != '\0') {
    overlay_dir = od;
#if !defined(_WIN32)
  } else if (const char* off = std::getenv("MBUFO_NPU_NO_OVERLAY");
             off == nullptr || off[0] == '\0' || off[0] == '0') {
    const std::string cand = dir + "/../overlay_q8";
    if (std::filesystem::exists(cand + "/ovl.xclbin"))
      overlay_dir = cand;
#endif
  }
  if (!overlay_dir.empty()) {
    const char* od = overlay_dir.c_str();
    const std::string xcl = std::string(od) + "/ovl.xclbin";
    struct Map {
      const char* name;
      const char* variant;
    };
    static const Map kMap[] = {{"q8_1024x1024", "gemm"},
                               {"q8_1024x1024_pitch4", "pitch4"},
                               {"q8_1024x1024_sum", "sum"},
                               {"q8_1024x1024_sum_pitch4", "sum_pitch4"},
                               {"q8_1024x1024_k2", "gemm_k2"},
                               {"q8_1024x1024_k3", "gemm_k3"},
                               {"q8_1024x1024_k4", "gemm_k4"},
                               {"q8_1024x1024_wn8", "gemm_wn8"},
                               {"add_bf16_262144", "add"},
                               {"mul_bf16_262144", "mul"},
                               {"silu_bf16_262144", "silu"},
                               {"swiglu_bf16_262144", "swiglu"},
                               {"rms_norm_bf16_262144", "rms"},
                               {"rms_norm_bf16_hd128_262144", "rms128"},
                               {"rope_bf16_hd128_262144", "rope128"},
                               {"rope_bf16_hd64_262144", "rope64"},
                               {"gelu_bf16_262144", "gelu"},
                               {"ln_gamma_bf16_262144", "lng"}};
    // A Q4 overlay (generated with E32_Q4=1, marked by a `q4_overlay` file) carries
    // the q4nx GEMM family under the q4_* names; its prefill-attention and
    // wide-N variants do not exist.
    const bool q4_overlay = std::filesystem::exists(std::string(od) + "/q4_overlay");
    auto gemm_name = [&](const std::string& n) {
      return (q4_overlay && n.compare(0, 3, "q8_") == 0) ? "q4_" + n.substr(3) : n;
    };
    for (const Map& m : kMap) {
      const std::string ins = std::string(od) + "/ovl_" + m.variant + ".insts.bin";
      if (q4_overlay && !std::filesystem::exists(ins))
        continue;
      if (!session_->LoadIronKernel(gemm_name(m.name), xcl, ins, error)) {
        return false;
      }
    }
    for (const char* nm : {"q8_1024x1024_k2_pitch4", "q8_1024x1024_k3_pitch4",
                           "q8_1024x1024_k4_pitch4"}) {
      const std::string n = gemm_name(nm);
      const std::string ins = std::string(od) + "/ovl_gemm_" +
                              n.substr(n.find("_k") + 1) + ".insts.bin";
      if (std::filesystem::exists(ins) &&
          !session_->LoadIronKernel(n, xcl, ins, error))
        return false;
    }
    // 2048-wide RMSNorm (row = the same row of two consecutive device blocks):
    // replaces the stand-alone rms_norm_x2_bf16 image, which cost two hardware
    // context switches per call.
    for (const auto& [nm, var] :
         {std::pair<const char*, const char*>{"rms_norm_x2_bf16", "rms2"},
          {"rms_norm_x2_bf16_m64", "rms2_m64"}}) {
      const std::string ins = std::string(od) + "/ovl_" + var + ".insts.bin";
      if (std::filesystem::exists(ins) &&
          !session_->LoadIronKernel(nm, xcl, ins, error))
        return false;
    }
    // multi-block SwiGLU (G consecutive device blocks, first 64 rows of each)
    for (const char* g : {"2", "3", "5", "10"}) {
      const std::string ins = std::string(od) + "/ovl_swiglu_m64_g" + g + ".insts.bin";
      if (std::filesystem::exists(ins) &&
          !session_->LoadIronKernel(std::string("swiglu_bf16_m64_g") + g, xcl,
                                    ins, error))
        return false;
    }
    // m64 / m128 twins of the element-wise kernels (first 64 / 128 rows only),
    // named by replacing the "_262144" suffix with "_m64" / "_m128".
    for (const char* tw : {"m64", "m128"}) {
      for (const Map& m : kMap) {
        const std::string n(m.name);
        const std::string suffix = "_262144";
        if (n.size() <= suffix.size() ||
            n.compare(n.size() - suffix.size(), suffix.size(), suffix) != 0)
          continue;
        const std::string ins = std::string(od) + "/ovl_" + m.variant + "_" +
                                tw + ".insts.bin";
        if (!std::filesystem::exists(ins))
          continue;
        if (!session_->LoadIronKernel(
                n.substr(0, n.size() - suffix.size()) + "_" + tw, xcl, ins,
                error))
          return false;
      }
    }
    // decode attention (one query row), one variant per padded context length
    for (const char* pad : {"256", "512", "1024", "2048", "4096"}) {
      const std::string name = std::string("attn_p") + pad;
      const std::string ins = std::string(od) + "/ovl_" + name + ".insts.bin";
      if (!std::filesystem::exists(ins))
        continue;
      if (!session_->LoadIronKernel(name, xcl, ins, error))
        return false;
    }
    // bidirectional prefill attention (head_dim 64) on the GEMM cores
    for (const char* pad : {"64", "128", "256", "512"}) {
      const std::string name = std::string("pf_p") + pad;
      const std::string ins = std::string(od) + "/ovl_" + name + ".insts.bin";
      if (!std::filesystem::exists(ins))
        continue;
      if (!session_->LoadIronKernel(name, xcl, ins, error))
        return false;
    }
    // head_dim 128 GQA (Qwen3 encoders), causal
    for (const char* nm :
         {"pg_p64", "pg_p128", "pg_p256", "pg_p256b", "ph0_p64", "ph0_p128",
          "ph0_p256", "ph0_p256b", "ph1_p64", "ph1_p128", "ph1_p256",
          "ph1_p256b"}) {
      const std::string name = nm;
      const std::string ins = std::string(od) + "/ovl_" + name + ".insts.bin";
      if (!std::filesystem::exists(ins))
        continue;
      if (!session_->LoadIronKernel(name, xcl, ins, error))
        return false;
    }
    overlay_dummy_ = session_->AllocBo(4096, error);
    if (!overlay_dummy_)
      return false;
    overlay_ = true;
  }

  wide768_ = NpuWideGemm::Open(session_.get(), dir + "/../wide768");

  // Stage 63: one xclbin for every Q8 GEMV (M <= 16) K chunk: K = 1024 / 2048 / 4096 and 1..4 blocks per dispatch differ
  // only in their instruction streams (e39_gemv4_kv.py). MBUFO_NPU_NO_GEMV_KSCALE=1 keeps the Stage 53 K = 1024 kernel.
  gemv_kv_ = false;
  gv_smax_ = 4;
  gv_adapt_ = std::getenv("MBUFO_NPU_NO_GEMV_ADAPT") == nullptr;
  gv_trace_on_ = std::getenv("MBUFO_NPU_GEMV_TRACE") != nullptr;
  if (const char* km = std::getenv("MBUFO_NPU_GEMV_KMAX")) {
    const int v = std::atoi(km);
    if (v == 1 || v == 2 || v == 4)
      gv_smax_ = static_cast<std::size_t>(v);
  }
#if defined(_WIN32)
  // The Windows MCDM path-B BO table permits 6 bindings per dispatch;
  // every gemv4 variant binds 12 (4 groups x A/B/C, padded). Keep them
  // unloaded on Windows so decode uses the 3-binding q8_gemv kernels.
  const bool no_gemv4 = true;
#else
  const bool no_gemv4 = std::getenv("MBUFO_NPU_NO_GEMV4") != nullptr;
#endif
  if (std::getenv("MBUFO_NPU_NO_GEMV") == nullptr && std::getenv("MBUFO_NPU_NO_GEMV_KSCALE") == nullptr &&
      !no_gemv4 && std::filesystem::exists(dir + "/q8_gemv4_kv.xclbin")) {
    bool ok = true;
    std::string kv_err;
    for (const char* s : {"1", "2", "4"}) {
      for (const char* nb : {"1", "2", "3", "4"}) {
        const std::string nm = std::string("q8_gemv4_kv_k") + s + "_nb" + nb;
        const std::string ni = dir + "/" + nm + ".insts.bin";
        ok = ok && std::filesystem::exists(ni) &&
             session_->LoadIronKernel(nm, dir + "/q8_gemv4_kv.xclbin", ni, &kv_err);
      }
    }
    gemv_kv_ = ok;
  }

  // Optional Q8 kernels that process 128 / 256 rows per call (each streamed B
  // tile is reused 2x / 4x). Absent or failing to load only costs speed.
  for (auto& wk : wide_) {
    wk.loaded = false;
    const std::string xcl = dir + "/" + wk.name + ".xclbin";
    const std::string ins = dir + "/" + wk.name + ".insts.bin";
    std::string load_err;
    const std::string wn(wk.name);
    if ((wn == "q8_gemv_1024x1024" || wn == "q8_gemv4_1024x1024") &&
        std::getenv("MBUFO_NPU_NO_GEMV") != nullptr)
      continue;
    if (wn == "q8_gemv_1024x1024" &&
        std::filesystem::exists(dir + "/q8_gemv4_1024x1024.xclbin") && !no_gemv4)
      continue;
    if (wn == "q8_gemv4_1024x1024" && no_gemv4)
      continue;
    if (wk.lazy && std::getenv("MBUFO_NPU_NO_WIDE_NEW") != nullptr)
      continue;
    wk.loaded = std::filesystem::exists(xcl) &&
                session_->LoadIronKernel(wk.name, xcl, ins, &load_err);
    if (wk.loaded && wn == "q8_gemv4_1024x1024") {
      // 1 to 3 blocks: the same hardware image, a shorter instruction stream (block count is an RTP)
      for (const char* nb : {"1", "2", "3"}) {
        const std::string nm = std::string("q8_gemv4_nb") + nb;
        const std::string ni = dir + "/" + nm + ".insts.bin";
        if (!std::filesystem::exists(ni) ||
            !session_->LoadIronKernel(nm, xcl, ni, &load_err)) {
          gemv4_nb_ = false;
          break;
        }
        gemv4_nb_ = true;
      }
    }
  }
  // 32-core long-K kernels: all span lengths share one xclbin. The overlay has
  // its own long-K path.
  for (std::size_t q4 = 0; q4 < 2 && !overlay_; ++q4) {
    const std::string base =
        dir + (q4 != 0 ? "/q4" : "/q8") + "_c8_1024x1024_m256";
    bool ok = std::filesystem::exists(base + ".xclbin");
    std::string load_err;
    for (std::size_t span = 1; span <= kLongKMax && ok; ++span) {
      const std::string ins = base + "_k" + std::to_string(span) + ".insts.bin";
      ok = std::filesystem::exists(ins) &&
           session_->LoadIronKernel(LongKName(q4 == 0, span), base + ".xclbin",
                                    ins, &load_err);
    }
    long_k_ready_[q4] = ok;
  }
  // Stock A/B/C staging buffers are allocated on first use (upstream
  // #1800 shape): Gemm's run_phase only touches the slices marked in
  // `need` and the first b_cnt stage slots, so eager allocation of every
  // slice/batch slot (A 16+64, B/C 24+48 per format) wasted device memory
  // for callers that never reach the stock path. The first set below is
  // allocated by EnsureStockBuffers() from prep/submit; Init still fails
  // fast only for kernels that cannot load at all.

  for (auto& wk : wide_) {
    if (!wk.loaded || wk.lazy)
      continue;
    if (!EnsureWideBuffers(wk, error))
      return false;
  }

  ready_ = true;
  return true;
}

bool NpuQuantGemmEngine::EnsureStockBuffers(std::size_t dim, const bool* need,
                                            std::size_t n_slices,
                                            std::size_t batch, bool q8,
                                            std::string* error) {
  const std::size_t a_bytes =
      kQuantGemmM * dim * sizeof(std::uint16_t);
  const std::size_t c_bytes = a_bytes;
  const std::size_t b_bytes =
      dim == 1024u
          ? (q8 ? kQ8Block1024Bytes : kQ4Block1024Bytes)
          : (q8 ? kQ8Block256Bytes : kQ4Block256Bytes);
  for (std::size_t ks = 0; ks < n_slices; ++ks) {
    if (!need[ks])
      continue;
    auto& slot = dim == 1024u ? a_bo_1024_[ks] : a_bo_256_[ks];
    if (slot)
      continue;
    slot = session_->AllocBo(a_bytes, error);
    if (!slot)
      return false;
  }
  const std::size_t nc = std::min(batch, dim == 1024u ? kBatch1024 : kBatch256);
  for (std::size_t i = 0; i < nc; ++i) {
    auto& b = dim == 1024u
                  ? (q8 ? b_q8_stage_1024_[i] : b_q4_stage_1024_[i])
                  : (q8 ? b_q8_stage_256_[i] : b_q4_stage_256_[i]);
    if (!b) {
      b = session_->AllocBo(b_bytes, error);
      if (!b)
        return false;
    }
    auto& c = dim == 1024u ? c_bo_1024_[i] : c_bo_256_[i];
    if (!c) {
      c = session_->AllocBo(c_bytes, error);
      if (!c)
        return false;
    }
  }
  return true;
}

bool NpuQuantGemmEngine::AllocSliced(std::size_t bytes, std::size_t count,
                                     std::unique_ptr<hrx::bo>* out,
                                     std::string* error) {
  auto arena = session_->AllocBo(bytes * count, error);
  if (!arena)
    return false;
  for (std::size_t i = 0; i < count; ++i)
    out[i] = std::make_unique<hrx::bo>(*arena, bytes, i * bytes);
  io_arenas_.push_back(std::move(arena));
  return true;
}

bool NpuQuantGemmEngine::EnsureWideBuffers(WideKernel& wk, std::string* error) {
  if (wk.has_bufs)
    return true;
  const std::size_t n_a = wk.dim == 1024u ? kMaxK1024Slices : kMaxK256Slices;
  const std::size_t n_c = wk.dim == 1024u ? kBatch1024 : kBatch256;
  const std::size_t bytes = wk.rows * wk.dim * sizeof(std::uint16_t);
  if (!AllocSliced(bytes, n_a, wk.a_bo.data(), error) ||
      !AllocSliced(bytes, n_c, wk.c_bo.data(), error))
    return false;
  wk.has_bufs = true;
  return true;
}

bool NpuQuantGemmEngine::EnsureLongKBuffers(std::string* error) {
  const std::size_t bytes = kLongKRows * 1024u * sizeof(std::uint16_t);
  for (std::size_t set = 0; set < 2; ++set) {
    if (!lk_a_[set][0]) {
      auto arena = session_->AllocBo(bytes * kMaxK1024Slices, error);
      if (!arena)
        return false;
      for (std::size_t ks = 0; ks < kMaxK1024Slices; ++ks)
        lk_a_[set][ks] = std::make_unique<hrx::bo>(
            *arena, bytes * std::min(kLongKMax, kMaxK1024Slices - ks),
            ks * bytes);
      io_arenas_.push_back(std::move(arena));
    }
    if (!lk_c_[set][0] &&
        !AllocSliced(bytes, kBatch1024, lk_c_[set].data(), error))
      return false;
  }
  return true;
}

bool NpuQuantGemmEngine::MaterializeBlocks(QuantWeightMatrix* out,
                                           bool make_bo_resident,
                                           std::string* error) {
  if (!make_bo_resident)
    return true;
  if (!ready_ || session_ == nullptr) {
    if (error != nullptr)
      *error = "NpuQuantGemmEngine not initialized";
    return false;
  }
  if (!UploadBlocks(out, error))
    return false;
  for (auto& blk : out->blocks)
    std::vector<std::uint8_t>().swap(blk.host_bytes);
  return true;
}

std::vector<QuantWeightBlock*> NpuQuantGemmEngine::PlaceBlocks(
    QuantWeightMatrix* w) const {
  const bool q8 = w->mode == NpuQuantMode::kQ8Bfp16;
  const bool spans = long_k_ready_[q8 ? 0 : 1];
  std::vector<QuantWeightBlock*> placed;
  placed.reserve(w->blocks.size());
  for (auto& blk : w->blocks)
    placed.push_back(&blk);
  if (spans)  // the 1024 blocks of one N column next to each other in K
    std::stable_sort(placed.begin(), placed.end(),
                     [](const QuantWeightBlock* a, const QuantWeightBlock* b) {
                       if (a->block_dim != b->block_dim)
                         return a->block_dim > b->block_dim;
                       return a->n0 != b->n0 ? a->n0 < b->n0 : a->k0 < b->k0;
                     });
  const std::size_t bytes_1024 = q8 ? kQ8Block1024Bytes : kQ4Block1024Bytes;
  const std::size_t bytes_256 = q8 ? kQ8Block256Bytes : kQ4Block256Bytes;
  std::size_t off = 0;
  for (QuantWeightBlock* blk : placed) {
    const std::size_t bytes = blk->block_dim == 1024u ? bytes_1024 : bytes_256;
    blk->view = std::make_unique<hrx::bo>(*w->arena, bytes, off);
    off += bytes;
  }
  w->k_spans.clear();
  for (std::size_t i = 0; spans && i < placed.size();) {
    const QuantWeightBlock& b0 = *placed[i];
    if (b0.block_dim != 1024u)
      break;
    std::size_t s = 1;
    while (s < kLongKMax && i + s < placed.size() &&
           placed[i + s]->block_dim == 1024u && placed[i + s]->n0 == b0.n0 &&
           placed[i + s]->k0 == b0.k0 + s * 1024u)
      ++s;
    w->k_spans.push_back({b0.k0, b0.n0, s,
                          std::make_unique<hrx::bo>(*w->arena, s * bytes_1024,
                                                    b0.view->bind_offset_)});
    i += s;
  }
  return placed;
}

bool NpuQuantGemmEngine::PackCachedNK(
    const PackedWeightKey& key,
    const std::function<bool(std::vector<float>*)>& produce, std::size_t N,
    std::size_t K, NpuQuantMode mode, QuantWeightMatrix* out,
    std::string* error, bool force_1024_blocks) {
  // The overlay keeps composite copies in the arena, a host matrix has none.
  const bool on_disk = ready_ && !overlay_ && !CpuPackOn() &&
                       !key.file.empty() && N != 0 && K != 0 &&
                       N % 256u == 0u && K % 256u == 0u;
  std::array<std::uint64_t, 7> shape{};
  if (on_disk) {
    QuantWeightMatrix m;
    m.mode = mode;
    m.K = K;
    m.N = N;
    ChoosePaddedDims(K, N, &m.Kp, &m.Np);
    if (force_1024_blocks) {
      m.Kp = RoundUp1024(K);
      m.Np = RoundUp1024(N);
    }
    const std::size_t q = mode == NpuQuantMode::kQ8Bfp16 ? 0 : 1;
    shape = {N, K, m.Np, m.Kp, q, long_k_ready_[q] ? 1u : 0u, kLongKMax};
    BuildBlockSchedule(m.Kp, m.Np, mode, &m.blocks, &m.total_packed_bytes,
                       /*host_bytes=*/false);
    std::error_code ec;
    if (std::filesystem::exists(key.file, ec)) {
      m.arena = session_->AllocBo(m.total_packed_bytes, error, /*zero=*/false);
      if (!m.arena)
        return false;
      if (ReadPackedWeight(
              key, shape,
              {m.arena->map<std::uint8_t*>(), m.total_packed_bytes})) {
        PlaceBlocks(&m);
        m.arena->flush();
        *out = std::move(m);
        return true;
      }
    }
  }
  std::vector<float> w;
  if (!produce(&w))
    return false;
  if (!PackMatrixNK(w.data(), N, K, mode, true, out, error, force_1024_blocks))
    return false;
  if (on_disk && out->arena)
    WritePackedWeight(
        key, shape,
        {out->arena->map<const std::uint8_t*>(), out->total_packed_bytes});
  return true;
}

bool NpuQuantGemmEngine::UploadBlocks(QuantWeightMatrix* w,
                                      std::string* error) {
  if (!ready_ || session_ == nullptr) {
    if (error != nullptr)
      *error = "NpuQuantGemmEngine not initialized";
    return false;
  }
  if (w->arena != nullptr) {
    // composite-only long-K matrices have no per-block views by design
    if (w->long_k_s != 0 && !w->long_k.empty())
      return true;
    // a matrix repacked into an existing object has fresh blocks without views
    bool all = !w->blocks.empty();
    for (const auto& blk : w->blocks)
      all = all && blk.view != nullptr;
    if (all)
      return true;
    w->arena.reset();
    w->ResetGemvChunks();
  }
  std::size_t total = 0;
  for (const auto& blk : w->blocks) {
    if (blk.host_bytes.empty() || blk.host_bytes.size() % 4096 != 0) {
      if (error != nullptr)
        *error = "UploadBlocks: weight block has no host copy or is unaligned";
      return false;
    }
    total += blk.host_bytes.size();
  }
  // Long-K composites (overlay only): Q8, all 1024-blocks, 2..4 K blocks.
  std::size_t lk_s = 0;
  if (overlay_ && w->mode == NpuQuantMode::kQ8Bfp16 && !w->blocks.empty() &&
      w->Kp % 1024 == 0 && w->Np % 1024 == 0) {
    bool all = true;
    for (const auto& blk : w->blocks)
      all = all && blk.block_dim == 1024u;
    const std::size_t kbs = w->Kp / 1024, nbs = w->Np / 1024;
    if (all && kbs >= 2 && kbs <= 4 && w->blocks.size() == kbs * nbs)
      lk_s = kbs;
  }
  // K chunks (overlay, 5..16 K blocks): see QuantWeightMatrix::KChunk
  std::vector<std::pair<std::size_t, std::size_t>> kplan;  // (kb0, s)
  std::size_t kc_bytes = 0;
  if (overlay_ && w->mode == NpuQuantMode::kQ8Bfp16 && !w->blocks.empty() &&
      w->Kp % 1024 == 0 && w->Np % 1024 == 0) {
    bool all = true;
    for (const auto& blk : w->blocks)
      all = all && blk.block_dim == 1024u;
    const std::size_t kbs = w->Kp / 1024, nbs = w->Np / 1024;
    if (all && kbs >= 5 && kbs <= 16 && w->blocks.size() == kbs * nbs) {
      for (std::size_t kb0 = 0; kb0 < kbs;) {
        const std::size_t s = std::min<std::size_t>(4, kbs - kb0);
        kplan.push_back({kb0, s});
        if (s >= 2)
          kc_bytes += s * kQ8Block1024Bytes * nbs;
        kb0 += s;
      }
    }
  }
  const std::size_t lk_bytes = lk_s * kQ8Block1024Bytes;
  const std::size_t lk_count = lk_s != 0 ? w->Np / 1024 : 0;
  // Opt-in (MBUFO_NPU_LONGK_ONLY=1): the composite regions replace the
  // per-block copies. Only the long-K path can run such a matrix (the sum /
  // add fallbacks and several graph tests need the per-block views), so the
  // default keeps both copies.
  const bool composite_only =
      lk_s != 0 && std::getenv("MBUFO_NPU_LONGK_ONLY") != nullptr;
  w->arena = session_->AllocBo(
      (composite_only ? 0 : total) + lk_bytes * lk_count + kc_bytes, error,
      /*zero=*/false);
  if (!w->arena)
    return false;
  auto* base = w->arena->map<std::uint8_t*>();
  std::size_t off = 0;
  if (!composite_only) {
    const std::vector<QuantWeightBlock*> placed = PlaceBlocks(w);
    ::mbufo::quant::ParallelForTasks(placed.size(), [&](std::size_t i) {
      std::memcpy(base + placed[i]->view->bind_offset_,
                  placed[i]->host_bytes.data(), placed[i]->host_bytes.size());
    });
    off += total;
  }
  w->long_k.clear();
  w->long_k_s = 0;
  if (lk_s != 0) {
    w->long_k_s = lk_s;
    const std::size_t nbs = w->Np / 1024;
    for (std::size_t nb = 0; nb < nbs; ++nb) {
      std::uint8_t* dst = base + off;
      for (const auto& blk : w->blocks) {
        if (blk.n0 / 1024 != nb)
          continue;
        const std::size_t s = blk.k0 / 1024;
        for (std::size_t ct = 0; ct < 16; ++ct)  // column * 4 + n tile
          for (std::size_t kt = 0; kt < 16; ++kt)
            std::memcpy(dst + ((ct * lk_s + s) * 16 + kt) * kQ8TileBytes,
                        blk.host_bytes.data() + (ct * 16 + kt) * kQ8TileBytes,
                        kQ8TileBytes);
      }
      w->long_k.push_back(std::make_unique<hrx::bo>(*w->arena, lk_bytes, off));
      off += lk_bytes;
    }
  }
  w->k_chunks.clear();
  for (const auto& [kb0, s] : kplan) {
    QuantWeightMatrix::KChunk kc;
    kc.kb0 = kb0;
    kc.s = s;
    if (s >= 2) {
      const std::size_t nbs = w->Np / 1024;
      for (std::size_t nb = 0; nb < nbs; ++nb) {
        std::uint8_t* dst = base + off;
        for (const auto& blk : w->blocks) {
          const std::size_t kb = blk.k0 / 1024;
          if (blk.n0 / 1024 != nb || kb < kb0 || kb >= kb0 + s)
            continue;
          for (std::size_t ct = 0; ct < 16; ++ct)
            for (std::size_t kt = 0; kt < 16; ++kt)
              std::memcpy(dst + ((ct * s + (kb - kb0)) * 16 + kt) * kQ8TileBytes,
                          blk.host_bytes.data() + (ct * 16 + kt) * kQ8TileBytes,
                          kQ8TileBytes);
        }
        kc.regions.push_back(std::make_unique<hrx::bo>(
            *w->arena, s * kQ8Block1024Bytes, off));
        off += s * kQ8Block1024Bytes;
      }
    }
    w->k_chunks.push_back(std::move(kc));
  }
  w->arena->flush();
  return true;
}

bool QuantWeightMatrix::ExtractBlock(const QuantWeightBlock& blk,
                                     std::uint8_t* dst) const {
  if (long_k_s == 0 || arena == nullptr || blk.block_dim != 1024u)
    return false;
  const std::size_t nb = blk.n0 / 1024, sl = blk.k0 / 1024;
  if (nb >= long_k.size() || sl >= long_k_s)
    return false;
  const std::uint8_t* region =
      arena->map<const std::uint8_t*>() + long_k[nb]->bind_offset_;
  for (std::size_t ct = 0; ct < 16; ++ct)
    for (std::size_t kt = 0; kt < 16; ++kt)
      std::memcpy(dst + (ct * 16 + kt) * kQ8TileBytes,
                  region + ((ct * long_k_s + sl) * 16 + kt) * kQ8TileBytes,
                  kQ8TileBytes);
  return true;
}

void NpuQuantGemmEngine::DropBlocks(QuantWeightMatrix* w) noexcept {
  for (auto& blk : w->blocks) {
    blk.view.reset();
    blk.bo.reset();
  }
  w->k_chunks.clear();
  w->k_spans.clear();
  w->long_k.clear();
  w->long_k_s = 0;
  w->ResetGemvChunks();
  w->arena.reset();
}

bool NpuQuantGemmEngine::PackMatrixKN(const float* w_kn, std::size_t K,
                                      std::size_t N, NpuQuantMode mode,
                                      bool make_bo_resident,
                                      QuantWeightMatrix* out,
                                      std::string* error,
                                      bool force_1024_blocks) {
  if (out == nullptr || w_kn == nullptr)
    return false;
  if (K == 0 || N == 0 || (K % 256u != 0u) || (N % 256u != 0u)) {
    if (error != nullptr) {
      *error = "PackMatrixKN requires K and N positive multiples of 256";
    }
    return false;
  }
  if (mode != NpuQuantMode::kQ8Bfp16 && mode != NpuQuantMode::kQ4Q4nx) {
    if (error != nullptr)
      *error = "PackMatrixKN requires kQ8Bfp16 or kQ4Q4nx";
    return false;
  }

  out->mode = mode;
  if (CpuPackOn()) {
    auto t = std::make_shared<std::vector<float>>(N * K);
    for (std::size_t k = 0; k < K; ++k)
      for (std::size_t n = 0; n < N; ++n) (*t)[n * K + k] = w_kn[k * N + n];
    out->cpu_w_nk = std::move(t);
  }
  out->K = K;
  out->N = N;
  if (out->cpu_w_nk != nullptr && g_cpu_pack_scope && !std::getenv("MBUFO_DBG_KEEP_BLOCKS") && CpuSgemmFn() != nullptr) {
    out->Kp = K;  // CpuPackScope: host-only matrix, nothing is scheduled on the NPU
    out->Np = N;
    out->blocks.clear();
    out->total_packed_bytes = 0;
    return true;
  }
  ChoosePaddedDims(K, N, &out->Kp, &out->Np);
  if (force_1024_blocks) {
    out->Kp = RoundUp1024(K);
    out->Np = RoundUp1024(N);
  }
  BuildBlockSchedule(out->Kp, out->Np, mode, &out->blocks,
                     &out->total_packed_bytes);

  const std::size_t tile_bytes =
      (mode == NpuQuantMode::kQ8Bfp16) ? kQ8TileBytes : kQ4TileBytes;

  auto pack_one = [&](std::size_t bi) {
    auto& blk = out->blocks[bi];
    const std::size_t bdim = blk.block_dim;
    const std::size_t k_tiles = bdim / 64u;
    const std::size_t n_col = bdim / 4u;
    const std::size_t n_tiles_col = n_col / 64u;
    std::uint8_t* dst = blk.host_bytes.data();
    float tile_kn[64 * 64];
    for (std::size_t c = 0; c < 4u; ++c) {
      for (std::size_t nt = 0; nt < n_tiles_col; ++nt) {
        const std::size_t n_off = blk.n0 + c * n_col + nt * 64u;
        for (std::size_t kt = 0; kt < k_tiles; ++kt) {
          const std::size_t k_off = blk.k0 + kt * 64u;
          const float* tile_ptr = w_kn + k_off * N + n_off;
          std::size_t ld = N;
          if (k_off + 64u > K || n_off + 64u > N) {
            GatherTileKN(
                k_off, n_off, K, N,
                [&](std::size_t k, std::size_t n) { return w_kn[k * N + n]; },
                tile_kn);
            tile_ptr = tile_kn;
            ld = 64u;
          }
          if (mode == NpuQuantMode::kQ8Bfp16) {
            PackTileQ8Bfp16KN(tile_ptr, ld, dst);
          } else {
            PackTileQ4Q4nxKN(tile_ptr, ld, dst);
          }
          dst += tile_bytes;
        }
      }
    }
  };

  const std::size_t n_blks = out->blocks.size();
  ::mbufo::quant::ParallelForTasks(n_blks, pack_one);

  return MaterializeBlocks(out, make_bo_resident, error);
}

bool NpuQuantGemmEngine::CpuGemmNK(const float* A, std::size_t M, const float* W_nk,
                                   std::size_t N, std::size_t K, const float* bias, float* C,
                                   double* ms_accum) {
  if (A == nullptr || W_nk == nullptr || C == nullptr || M == 0 || N == 0 || K == 0 ||
      CpuSgemmFn() == nullptr)
    return false;
  const auto t0 = std::chrono::steady_clock::now();
  if (M <= 160 && K % 16 == 0) {
    CpuSkinnyGemm(A, M, W_nk, N, K, bias, C);
  } else {
    if (bias != nullptr)
      for (std::size_t m = 0; m < M; ++m) std::memcpy(C + m * N, bias, N * sizeof(float));
    CpuSgemmFn()(101, 111, 112, static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), 1.0F,
                 A, static_cast<int>(K), W_nk, static_cast<int>(K), bias != nullptr ? 1.0F : 0.0F, C,
                 static_cast<int>(N));
  }
  if (ms_accum != nullptr)
    *ms_accum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return true;
}

bool NpuQuantGemmEngine::GemmRows(const float* A, std::size_t M,
                                  const QuantWeightMatrix& W,
                                  const NpuWideGemm::Sink& sink,
                                  double* npu_ms_accum, std::string* error) {
  if (W.wide == nullptr || A == nullptr) {
    if (error != nullptr)
      *error = "NpuQuantGemmEngine: GemmRows needs a PackWideNK matrix";
    return false;
  }
  const auto start = std::chrono::steady_clock::now();
  double ms = 0;
  if (!wide768_->Run(A, M, *W.wide, sink, run_mu_, &ms, error))
    return false;
  if (npu_ms_accum != nullptr)
    *npu_ms_accum += ms;
  const std::lock_guard<std::mutex> lock(run_mu_);
  stats_.calls += 1;
  stats_.wall_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - start)
                        .count();
  stats_.npu_ms += ms;
  stats_.flop += 2.0 * double(M) * double(W.K) * double(W.N);
  return true;
}

bool NpuQuantGemmEngine::PackWideNK(const float* w_nk, std::size_t N,
                                    std::size_t K, QuantWeightMatrix* out,
                                    std::string* error) {
  if (wide768_ == nullptr || CpuPackOn() || !wide768_->Supports(K, N))
    return false;
  *out = QuantWeightMatrix{};
  out->K = out->Kp = K;
  out->N = N;
  out->wide = wide768_->Pack(w_nk, N, K, error);
  if (out->wide == nullptr)
    return false;
  out->Np = out->wide->padded_n;
  out->total_packed_bytes = out->wide->bo->size();
  return true;
}

bool NpuQuantGemmEngine::PackMatrixNK(const float* w_nk, std::size_t N,
                                      std::size_t K, NpuQuantMode mode,
                                      bool make_bo_resident,
                                      QuantWeightMatrix* out,
                                      std::string* error,
                                      bool force_1024_blocks) {
  if (out == nullptr || w_nk == nullptr)
    return false;
  if (K == 0 || N == 0 || (K % 256u != 0u) || (N % 256u != 0u)) {
    if (error != nullptr) {
      *error = "PackMatrixNK requires K and N positive multiples of 256";
    }
    return false;
  }
  out->mode = mode;
  if (CpuPackOn())
    out->cpu_w_nk = std::make_shared<std::vector<float>>(w_nk, w_nk + N * K);
  out->K = K;
  out->N = N;
  if (out->cpu_w_nk != nullptr && g_cpu_pack_scope && !std::getenv("MBUFO_DBG_KEEP_BLOCKS") && CpuSgemmFn() != nullptr) {
    out->Kp = K;  // CpuPackScope: host-only matrix, nothing is scheduled on the NPU
    out->Np = N;
    out->blocks.clear();
    out->total_packed_bytes = 0;
    return true;
  }
  ChoosePaddedDims(K, N, &out->Kp, &out->Np);
  if (force_1024_blocks) {
    out->Kp = RoundUp1024(K);
    out->Np = RoundUp1024(N);
  }
  BuildBlockSchedule(out->Kp, out->Np, mode, &out->blocks,
                     &out->total_packed_bytes);

  const std::size_t tile_bytes =
      (mode == NpuQuantMode::kQ8Bfp16) ? kQ8TileBytes : kQ4TileBytes;

  auto pack_one = [&](std::size_t bi) {
    auto& blk = out->blocks[bi];
    const std::size_t bdim = blk.block_dim;
    const std::size_t k_tiles = bdim / 64u;
    const std::size_t n_col = bdim / 4u;
    const std::size_t n_tiles_col = n_col / 64u;
    std::uint8_t* dst = blk.host_bytes.data();
    float tile_kn[64 * 64];
    for (std::size_t c = 0; c < 4u; ++c) {
      for (std::size_t nt = 0; nt < n_tiles_col; ++nt) {
        const std::size_t n_off = blk.n0 + c * n_col + nt * 64u;
        for (std::size_t kt = 0; kt < k_tiles; ++kt) {
          const std::size_t k_off = blk.k0 + kt * 64u;
          for (std::size_t n = 0; n < 64u; ++n) {
            const bool n_ok = n_off + n < N;
            const float* src_row = w_nk + (n_off + n) * K + k_off;
            for (std::size_t k = 0; k < 64u; ++k) {
              tile_kn[k * 64u + n] =
                  (n_ok && k_off + k < K) ? src_row[k] : 0.0f;
            }
          }
          if (mode == NpuQuantMode::kQ8Bfp16) {
            PackTileQ8Bfp16KN(tile_kn, 64u, dst);
          } else {
            PackTileQ4Q4nxKN(tile_kn, 64u, dst);
          }
          dst += tile_bytes;
        }
      }
    }
  };

  const std::size_t n_blks = out->blocks.size();
  ::mbufo::quant::ParallelForTasks(n_blks, pack_one);

  return MaterializeBlocks(out, make_bo_resident, error);
}

bool NpuQuantGemmEngine::PackMatrixBf16NK(
    const std::uint16_t* w_bf16_nk, std::size_t N, std::size_t K,
    NpuQuantMode mode, bool make_bo_resident, QuantWeightMatrix* out,
    std::string* error, bool force_1024_blocks) {
  if (out == nullptr || w_bf16_nk == nullptr)
    return false;
  if (K == 0 || N == 0 || (K % 256u != 0u) || (N % 256u != 0u)) {
    if (error != nullptr) {
      *error = "PackMatrixBf16NK requires K and N positive multiples of 256";
    }
    return false;
  }
  out->mode = mode;
  if (CpuPackOn()) {
    auto t = std::make_shared<std::vector<float>>(N * K);
    for (std::size_t i = 0; i < N * K; ++i) {
      const std::uint32_t b = static_cast<std::uint32_t>(w_bf16_nk[i]) << 16U;
      std::memcpy(&(*t)[i], &b, 4);
    }
    out->cpu_w_nk = std::move(t);
  }
  out->K = K;
  out->N = N;
  if (out->cpu_w_nk != nullptr && g_cpu_pack_scope && !std::getenv("MBUFO_DBG_KEEP_BLOCKS") && CpuSgemmFn() != nullptr) {
    out->Kp = K;  // CpuPackScope: host-only matrix, nothing is scheduled on the NPU
    out->Np = N;
    out->blocks.clear();
    out->total_packed_bytes = 0;
    return true;
  }
  ChoosePaddedDims(K, N, &out->Kp, &out->Np);
  if (force_1024_blocks) {
    out->Kp = RoundUp1024(K);
    out->Np = RoundUp1024(N);
  }
  BuildBlockSchedule(out->Kp, out->Np, mode, &out->blocks,
                     &out->total_packed_bytes);

  const std::size_t tile_bytes =
      (mode == NpuQuantMode::kQ8Bfp16) ? kQ8TileBytes : kQ4TileBytes;

  auto pack_one = [&](std::size_t bi) {
    auto& blk = out->blocks[bi];
    const std::size_t bdim = blk.block_dim;
    const std::size_t k_tiles = bdim / 64u;
    const std::size_t n_col = bdim / 4u;
    const std::size_t n_tiles_col = n_col / 64u;
    std::uint8_t* dst = blk.host_bytes.data();
    float tile_kn[64 * 64];
    for (std::size_t c = 0; c < 4u; ++c) {
      for (std::size_t nt = 0; nt < n_tiles_col; ++nt) {
        const std::size_t n_off = blk.n0 + c * n_col + nt * 64u;
        for (std::size_t kt = 0; kt < k_tiles; ++kt) {
          const std::size_t k_off = blk.k0 + kt * 64u;
          for (std::size_t n = 0; n < 64u; ++n) {
            const bool n_ok = n_off + n < N;
            const std::uint16_t* src_row = w_bf16_nk + (n_off + n) * K + k_off;
            for (std::size_t k = 0; k < 64u; ++k) {
              tile_kn[k * 64u + n] =
                  (n_ok && k_off + k < K) ? Bf16BitsToFloat(src_row[k]) : 0.0f;
            }
          }
          if (mode == NpuQuantMode::kQ8Bfp16) {
            PackTileQ8Bfp16KN(tile_kn, 64u, dst);
          } else {
            PackTileQ4Q4nxKN(tile_kn, 64u, dst);
          }
          dst += tile_bytes;
        }
      }
    }
  };

  const std::size_t n_blks = out->blocks.size();
  ::mbufo::quant::ParallelForTasks(n_blks, pack_one);

  return MaterializeBlocks(out, make_bo_resident, error);
}

namespace {

// Stage 64: K split of a matrix with `kbs` K blocks into chunks of s in {4, 2, 1} blocks, never larger than `smax`.
std::vector<std::size_t> GreedyKPlan(std::size_t kbs, std::size_t smax) {
  std::vector<std::size_t> plan;
  for (std::size_t kb0 = 0; kb0 < kbs;) {
    const std::size_t rem = kbs - kb0;
    std::size_t s = 1;
    if (smax >= 4 && rem >= 4)
      s = 4;
    else if (smax >= 2 && rem >= 2)
      s = 2;
    plan.push_back(s);
    kb0 += s;
  }
  return plan;
}

// Estimated device time (us) of a plan: items (N block x K chunk) of the same chunk size are packed 4 per dispatch;
// a dispatch costs fixed(s) + n * per(s).
double GemvPlanCostUs(const std::vector<std::size_t>& plan, std::size_t nbs) {
  // Chained dispatch costs (us), fitted to the per-shape gemv-trace of Stage 64 (ASR + TTS, K caps 1/2/4); a standalone
  // dispatch costs more (about 100 us fixed), but inside a chain the fixed part mostly overlaps.
  static const double kFix[3] = {30.0, 46.0, 62.0};
  static const double kPer[3] = {30.0, 53.0, 105.0};
  double total = 0.0;
  for (const std::size_t s : {std::size_t(1), std::size_t(2), std::size_t(4)}) {
    std::size_t chunks = 0;
    for (const std::size_t p : plan)
      chunks += (p == s) ? 1u : 0u;
    std::size_t items = chunks * nbs;
    const std::size_t idx = s == 1 ? 0u : (s == 2 ? 1u : 2u);
    while (items > 0) {
      const std::size_t n = std::min<std::size_t>(4, items);
      total += kFix[idx] + kPer[idx] * static_cast<double>(n);
      items -= n;
    }
  }
  return total;
}

}  // namespace

bool NpuQuantGemmEngine::BuildGemvChunks(const QuantWeightMatrix& W, std::string* error) {
  std::lock_guard<std::mutex> lk(gv_mu_);
  if (W.gv_built)
    return true;
  if (W.gv_failed)
    return false;
  auto fail = [&]() {
    W.gv_failed = true;
    return false;
  };
  const std::size_t kbs = W.Kp / 1024, nbs = W.Np / 1024;
  std::vector<const QuantWeightBlock*> grid(kbs * nbs, nullptr);
  for (const auto& blk : W.blocks) {
    const std::size_t kb = blk.k0 / 1024, nb = blk.n0 / 1024;
    if (kb >= kbs || nb >= nbs)
      return fail();
    grid[kb * nbs + nb] = &blk;
  }
  for (const auto* p : grid)
    if (p == nullptr)
      return fail();
  std::vector<QuantWeightMatrix::GvChunk> chunks;
  std::size_t bytes = 0;
  // Greedy K split (4096, then 2048, then 1024), or with MBUFO_NPU_NO_GEMV_ADAPT unset the cheapest of the greedy splits
  // for this matrix's N block count: few N blocks leave dispatches half empty, so a long K only pays off with enough of
  // them. The longest split within 3% of the cheapest wins (fewer chunks = less host accumulation).
  std::vector<std::size_t> plan = GreedyKPlan(kbs, gv_smax_);
  if (gv_adapt_) {
    double best = 1e30;
    std::vector<std::vector<std::size_t>> cands;
    for (const std::size_t sm : {std::size_t(4), std::size_t(2), std::size_t(1)}) {
      if (sm > gv_smax_)
        continue;
      cands.push_back(GreedyKPlan(kbs, sm));
      best = std::min(best, GemvPlanCostUs(cands.back(), nbs));
    }
    for (const auto& c : cands)
      if (GemvPlanCostUs(c, nbs) <= best * 1.03) {
        plan = c;
        break;
      }
  }
  {
    std::size_t kb0 = 0;
    for (const std::size_t s : plan) {
      QuantWeightMatrix::GvChunk c;
      c.kb0 = kb0;
      c.s = s;
      chunks.push_back(std::move(c));
      if (s >= 2)
        bytes += s * kQ8Block1024Bytes * nbs;
      kb0 += s;
    }
  }
  auto src_of = [&](const QuantWeightBlock& blk) -> const std::uint8_t* {
    if (!blk.host_bytes.empty())
      return blk.host_bytes.data();
    if (blk.bo)
      return blk.bo->map<const std::uint8_t*>();
    if (blk.view && W.arena)
      return W.arena->map<const std::uint8_t*>() + blk.view->bind_offset_;
    return nullptr;
  };
  if (bytes != 0) {
    W.gv_arena = session_->AllocBo(bytes, error);
    if (!W.gv_arena)
      return fail();
    auto* base = W.gv_arena->map<std::uint8_t*>();
    std::size_t off = 0;
    for (auto& c : chunks) {
      if (c.s < 2)
        continue;
      for (std::size_t nb = 0; nb < nbs; ++nb) {
        std::uint8_t* dst = base + off;
        for (std::size_t j = 0; j < c.s; ++j) {
          const std::uint8_t* src = src_of(*grid[(c.kb0 + j) * nbs + nb]);
          if (src == nullptr) {
            W.gv_arena.reset();
            return fail();
          }
          for (std::size_t ct = 0; ct < 16; ++ct)  // column * 4 + n tile
            for (std::size_t kt = 0; kt < 16; ++kt)
              std::memcpy(dst + ((ct * c.s + j) * 16 + kt) * kQ8TileBytes, src + (ct * 16 + kt) * kQ8TileBytes,
                          kQ8TileBytes);
        }
        c.regions.push_back(std::make_unique<hrx::bo>(*W.gv_arena, c.s * kQ8Block1024Bytes, off));
        off += c.s * kQ8Block1024Bytes;
      }
    }
    W.gv_arena->flush();
  }
  W.gv_chunks = std::move(chunks);
  W.gv_built = true;
  return true;
}

int NpuQuantGemmEngine::GemvKv(const float* A, std::size_t M, const QuantWeightMatrix& W, float* C,
                               double* npu_ms_accum, std::string* error) {
  const std::size_t K = W.K, N = W.N;
  if (W.Kp == 0 || W.Np == 0 || W.Kp % 1024 != 0 || W.Np % 1024 != 0 || W.cpu_w_nk != nullptr)
    return 0;
  const std::size_t kbs = W.Kp / 1024, nbs = W.Np / 1024;
  if (W.blocks.size() != kbs * nbs || kbs > kMaxK1024Slices)
    return 0;
  for (const auto& blk : W.blocks)
    if (blk.block_dim != 1024u || blk.device() == nullptr)
      return 0;
  std::string berr;
  if (!BuildGemvChunks(W, &berr))
    return 0;
  const auto& chunks = W.gv_chunks;
  const auto trace_t0 = std::chrono::steady_clock::now();
  struct TraceGuard {
    NpuQuantGemmEngine* e;
    const QuantWeightMatrix* w;
    std::chrono::steady_clock::time_point t0;
    ~TraceGuard() {
      if (!e->gv_trace_on_)
        return;
      std::string key = "K=" + std::to_string(w->K) + " N=" + std::to_string(w->N) + " plan=";
      for (const auto& c : w->gv_chunks)
        key += std::to_string(c.s) + "+";
      auto& slot = e->gv_trace_[key];
      slot.first += 1;
      slot.second += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
  } trace_guard{this, &W, trace_t0};
  std::vector<const QuantWeightBlock*> grid(kbs * nbs, nullptr);
  for (const auto& blk : W.blocks)
    grid[(blk.k0 / 1024) * nbs + blk.n0 / 1024] = &blk;

  // A: one contiguous [16][s*1024] bf16 buffer per K chunk (rows >= M and columns >= K are zero)
  for (std::size_t ci = 0; ci < chunks.size(); ++ci) {
    if (!gv_a_[ci]) {
      gv_a_[ci] = session_->AllocBo(16u * 4096u * sizeof(std::uint16_t), error);
      if (!gv_a_[ci])
        return -1;
    }
    const std::size_t width = chunks[ci].s * 1024, k0 = chunks[ci].kb0 * 1024;
    const std::size_t k_valid = k0 < K ? std::min(width, K - k0) : 0;
    auto* dst = gv_a_[ci]->map<std::uint16_t*>();
    std::memset(dst, 0, 16u * width * sizeof(std::uint16_t));
    for (std::size_t r = 0; r < M; ++r) {
      const float* src = A + r * K + k0;
      std::uint16_t* row = dst + r * width;
      for (std::size_t k = 0; k < k_valid; ++k)
        row[k] = FloatToBf16Rne(src[k]);
    }
    gv_a_[ci]->flush();
  }
  if (!gemv_scratch_c_)
    gemv_scratch_c_ = session_->AllocBo(16u * 1024u * sizeof(std::uint16_t), nullptr);

  struct Item {
    std::size_t ci, nb;
  };
  std::vector<Item> items;
  for (std::size_t ci = 0; ci < chunks.size(); ++ci)
    for (std::size_t nb = 0; nb < nbs; ++nb)
      items.push_back({ci, nb});
  const std::size_t window = gv_c_.size() / 4 * 4;
  for (std::size_t w0 = 0; w0 < items.size(); w0 += window) {
    const std::size_t w1 = std::min(items.size(), w0 + window);
    std::vector<std::pair<std::string, std::vector<const hrx::bo*>>> steps;
    for (std::size_t i = w0; i < w1;) {
      const std::size_t s = chunks[items[i].ci].s;
      std::vector<const hrx::bo*> ga, gb, gc;
      std::size_t j = i;
      while (j < w1 && ga.size() < 4 && chunks[items[j].ci].s == s) {
        const Item& it = items[j];
        if (!gv_c_[j - w0]) {
          gv_c_[j - w0] = session_->AllocBo(16u * 1024u * sizeof(std::uint16_t), error);
          if (!gv_c_[j - w0])
            return -1;
        }
        ga.push_back(gv_a_[it.ci].get());
        gb.push_back(s >= 2 ? static_cast<const hrx::bo*>(chunks[it.ci].regions[it.nb].get())
                            : grid[chunks[it.ci].kb0 * nbs + it.nb]->device());
        gc.push_back(gv_c_[j - w0].get());
        ++j;
      }
      const std::size_t n_real = ga.size();
      while (ga.size() < 4) {  // unused argument slots (the instruction stream of nb < 4 never touches them)
        ga.push_back(ga[0]);
        gb.push_back(gb[0]);
        gc.push_back(gemv_scratch_c_.get());
      }
      std::vector<const hrx::bo*> args;
      args.insert(args.end(), ga.begin(), ga.end());
      args.insert(args.end(), gb.begin(), gb.end());
      args.insert(args.end(), gc.begin(), gc.end());
      steps.push_back({"q8_gemv4_kv_k" + std::to_string(s) + "_nb" + std::to_string(n_real), std::move(args)});
      i = j;
    }
    const auto t0 = std::chrono::steady_clock::now();
    if (!session_->RunKernelChain(steps, error))
      return -1;
    if (npu_ms_accum != nullptr)
      *npu_ms_accum += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (std::size_t i = w0; i < w1; ++i) {
      const std::size_t n0 = items[i].nb * 1024, n_valid = std::min<std::size_t>(1024, N - n0);
      gv_c_[i - w0]->invalidate();
      const auto* src = gv_c_[i - w0]->map<const std::uint16_t*>();
      for (std::size_t r = 0; r < M; ++r) {
        float* dst = C + r * N + n0;
        const std::uint16_t* row = src + r * 1024;
        for (std::size_t n = 0; n < n_valid; ++n)
          dst[n] += Bf16BitsToFloat(row[n]);
      }
    }
  }
  return 1;
}

bool NpuQuantGemmEngine::Gemm(const float* A, std::size_t M,
                              const QuantWeightMatrix& W, float* C,
                              const float* bias, double* npu_ms_accum,
                              std::string* error) {
  const Output out{C, W.N, bias};
  return RunGemm(A, nullptr, M, W, {&out, 1}, npu_ms_accum, error);
}

bool NpuQuantGemmEngine::Gemm(const float* A, std::size_t M,
                              const QuantWeightMatrix& W,
                              std::span<const Output> outs,
                              double* npu_ms_accum, std::string* error) {
  std::size_t n = 0;
  for (const Output& o : outs)
    n += o.c != nullptr ? o.n : 0;
  if (W.cpu_w_nk != nullptr || n != W.N) {
    if (error != nullptr)
      *error = "Gemm: outputs do not match the packed matrix";
    return false;
  }
  return RunGemm(A, nullptr, M, W, outs, npu_ms_accum, error);
}

bool NpuQuantGemmEngine::Gemm(const FillRow& fill, std::size_t M,
                              const QuantWeightMatrix& W, float* C,
                              const float* bias, std::string* error) {
  if (W.cpu_w_nk != nullptr) {
    if (error != nullptr)
      *error = "Gemm: the matrix was packed for the host";
    return false;
  }
  const Output out{C, W.N, bias};
  return RunGemm(nullptr, &fill, M, W, {&out, 1}, nullptr, error);
}

double NpuQuantGemmEngine::BlockMicros(std::size_t M, NpuQuantMode mode) const {
  double best = static_cast<double>((M + 63u) / 64u) * 72.0;
  for (const auto& wk : wide_)
    if (wk.loaded && wk.dim == 1024u &&
        wk.q8 == (mode == NpuQuantMode::kQ8Bfp16))
      best = std::min(
          best, static_cast<double>((M + wk.rows - 1u) / wk.rows) * wk.cost_us);
  return best;
}

bool NpuQuantGemmEngine::RunGemm(const float* A, const FillRow* fill,
                                 std::size_t M, const QuantWeightMatrix& W,
                                 std::span<const Output> outs,
                                 double* npu_ms_accum, std::string* error,
                                 const StagedInfo* staged) {
  float* const C = outs.empty() ? nullptr : outs[0].c;
  const float* const bias = outs.empty() ? nullptr : outs[0].bias;
  if (!ready_ || session_ == nullptr) {
    if (error != nullptr)
      *error = "NpuQuantGemmEngine not initialized";
    return false;
  }
  if (M == 0 || W.K == 0 || W.N == 0 || (A == nullptr && fill == nullptr) ||
      C == nullptr) {
    if (error != nullptr)
      *error = "NpuQuantGemmEngine::Gemm invalid dimensions";
    return false;
  }

  if (W.cpu_w_nk != nullptr && CpuSgemmFn() != nullptr) {
    const std::size_t Kc = W.K, Nc = W.N;
    const auto cpu_t0 = std::chrono::steady_clock::now();
    struct CpuTimer {
      std::chrono::steady_clock::time_point t0;
      double* acc;
      ~CpuTimer() {
        if (acc != nullptr)
          *acc += std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0).count();
      }
    } cpu_timer{cpu_t0, npu_ms_accum};
    if (M <= 160 && Kc % 16 == 0) {
      CpuSkinnyGemm(A, M, W.cpu_w_nk->data(), Nc, Kc, bias, C);
      return true;
    }
    if (bias != nullptr) {
      for (std::size_t m = 0; m < M; ++m)
        std::memcpy(C + m * Nc, bias, Nc * sizeof(float));
    }
    CpuSgemmFn()(101, 111, 112, static_cast<int>(M), static_cast<int>(Nc),
                 static_cast<int>(Kc), 1.0F, A, static_cast<int>(Kc),
                 W.cpu_w_nk->data(), static_cast<int>(Kc),
                 bias != nullptr ? 1.0F : 0.0F, C, static_cast<int>(Nc));
    return true;
  }
  const std::size_t K = W.K;
  const std::size_t N = W.N;
  if (W.wide != nullptr)
    return GemmRows(
        A, M, W,
        [&](std::size_t row, const std::uint16_t* c) {
          for (const Output& o : outs) {
            UnpackBf16AddBiasRow(c, o.bias, o.c + row * o.n, o.n);
            c += o.n;
          }
        },
        npu_ms_accum, error);
  // A vocoder or decoder may work beside the thread that generates.
  const std::lock_guard<std::mutex> one_at_a_time(run_mu_);
  const auto stat_t0 = std::chrono::steady_clock::now();
  double npu_local = 0.0;
  double* const npu_acc = npu_ms_accum;  // caller's accumulator, if any
  struct StatGuard {
    NpuGemmStats* s;
    std::chrono::steady_clock::time_point t0;
    const double* npu_local;
    double* caller;
    double flop;
    ~StatGuard() {
      s->calls += 1;
      s->wall_ms += std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();
      s->npu_ms += *npu_local;
      if (caller != nullptr)
        *caller += *npu_local;
      s->flop += flop;
    }
  } stat_guard{&stats_, stat_t0, &npu_local, npu_acc,
               2.0 * double(M) * double(K) * double(N)};
  npu_ms_accum = &npu_local;  // the run lambdas add here; folded into the
                              // caller's value below
  if (gemv_kv_ && fill == nullptr && outs.size() == 1 && M <= 16 &&
      W.mode == NpuQuantMode::kQ8Bfp16) {
    for (std::size_t r = 0; r < M; ++r) {
      if (bias != nullptr)
        std::memcpy(C + r * N, bias, N * sizeof(float));
      else
        std::memset(C + r * N, 0, N * sizeof(float));
    }
    const int r = GemvKv(A, M, W, C, npu_ms_accum, error);
    if (r < 0)
      return false;
    if (r > 0)
      return true;
  }

  bool need_1024[kMaxK1024Slices]{};
  bool need_256[kMaxK256Slices]{};
  std::vector<const QuantWeightBlock*> blks_1024;
  std::vector<const QuantWeightBlock*> blks_256;
  for (const auto& blk : W.blocks) {
    if (blk.block_dim == 1024u) {
      const std::size_t idx = blk.k0 / 1024u;
      if (idx >= kMaxK1024Slices) {
        if (error != nullptr)
          *error = "K exceeds kMaxK1024Slices";
        return false;
      }
      need_1024[idx] = true;
      blks_1024.push_back(&blk);
    } else {
      const std::size_t idx = blk.k0 / 256u;
      if (idx >= kMaxK256Slices) {
        if (error != nullptr)
          *error = "K exceeds kMaxK256Slices";
        return false;
      }
      need_256[idx] = true;
      blks_256.push_back(&blk);
    }
  }

  const bool q8 = W.mode == NpuQuantMode::kQ8Bfp16;

  // One kernel family at a time: switching between the 1024 and 256 xclbins
  // reconfigures the hardware context (~2 ms), so all 64-row chunks of a
  // family are dispatched back to back instead of alternating per chunk.
  // `spans` (long-K kernels) replaces the blocks: a dispatch then covers
  // spans[i].s slices, and `a_span` gives the slices that share one A buffer.
  auto run_phase =
      [&](std::size_t dim, std::size_t rows,
          const std::vector<const QuantWeightBlock*>& blks,
          const std::vector<QuantWeightMatrix::KSpan>* spans,
          const std::size_t* a_span, const char* kernel, const bool* need,
          std::size_t n_slices, std::unique_ptr<hrx::bo>* a_bo0,
          std::unique_ptr<hrx::bo>* a_bo1, std::size_t batch,
          std::unique_ptr<hrx::ext::bo>* b_stage,
          std::unique_ptr<hrx::bo>* c_bo0, std::unique_ptr<hrx::bo>* c_bo1,
          const StagedInfo* staged_phase) -> bool {
    const std::size_t n_jobs = spans != nullptr ? spans->size() : blks.size();
    if (n_jobs == 0)
      return true;
    // First-use allocation. The stock A sets and both B stage sets are
    // null until touched: stock A slices are flagged in `need`, and the
    // B stage slots (shared with the wide path) are filled in submit().
    // EnsureStockBuffers covers A slices plus B slots up to `batch`;
    // submit() lazily fills any B slot beyond that (wide batches can
    // exceed the stock batch cap on their first unit).
    if (spans == nullptr &&
        !EnsureStockBuffers(dim, need, n_slices, batch, q8, error))
      return false;

    struct Unit {
      std::size_t m0, b0, b_cnt, chunk;
      bool first;
    };
    std::vector<Unit> units;
    {
      std::size_t chunk = 0;
      for (std::size_t m0 = 0; m0 < M; m0 += rows, ++chunk) {
        for (std::size_t b0 = 0; b0 < n_jobs; b0 += batch) {
          units.push_back({m0, b0, std::min<std::size_t>(batch, n_jobs - b0),
                           chunk, b0 == 0});
        }
      }
    }
    // Pipelined mode (needs a second A/C buffer set and device-resident
    // weights, so nothing is staged while a dispatch runs): while the device
    // works on unit u the host converts the activations of the next chunk and
    // accumulates the result of unit u-1.
    bool pipelined = a_bo1 != nullptr && c_bo1 != nullptr;
    for (const QuantWeightBlock* b : blks)
      if (b->device() == nullptr) {
        pipelined = false;
        break;
      }
    pipelined = pipelined && units.size() > 1 && staged_phase == nullptr;
    if (pipelined) {  // second buffer set, allocated on first use
      const std::size_t sz = rows * dim * sizeof(std::uint16_t);
      if (!a_bo1[0])
        pipelined = AllocSliced(sz, n_slices, a_bo1, nullptr);
      if (pipelined && !c_bo1[0])
        pipelined = AllocSliced(sz, batch, c_bo1, nullptr);
    }
    std::unique_ptr<hrx::bo>* const a_set[2] = {a_bo0,
                                                pipelined ? a_bo1 : a_bo0};
    std::unique_ptr<hrx::bo>* const c_set[2] = {c_bo0,
                                                pipelined ? c_bo1 : c_bo0};

    auto prep = [&](const Unit& u) {
      if (staged_phase != nullptr)
        return;  // A already staged (imported BO)
      const std::size_t m_valid = std::min<std::size_t>(rows, M - u.m0);
      std::unique_ptr<hrx::bo>* a_bo = a_set[u.chunk & 1u];
      for (std::size_t ks = 0; ks < n_slices; ++ks) {
        if (!need[ks])
          continue;
        const std::size_t k0 = ks * dim;
        const std::size_t width = a_span != nullptr ? a_span[ks] * dim : dim;
        // Columns at or beyond the logical K are padding: zero activations.
        const std::size_t k_valid = k0 < K ? std::min(width, K - k0) : 0;
        auto* a_dst = a_bo[ks]->map<std::uint16_t*>();
        if (m_valid < rows)
          std::memset(a_dst + m_valid * width, 0,
                      (rows - m_valid) * width * sizeof(std::uint16_t));
        auto pack_rows = [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            std::uint16_t* row = a_dst + r * width;
            if (fill != nullptr)
              (*fill)(u.m0 + r, k0, k_valid, row);
            else
              PackBf16Row(A + (u.m0 + r) * K + k0, row, k_valid);
            if (k_valid < width)
              std::memset(row + k_valid, 0,
                          (width - k_valid) * sizeof(std::uint16_t));
          }
        };
        if (m_valid >= 16)
          PoolFor(m_valid, pack_rows, 8);
        else
          pack_rows(0, m_valid);
        a_bo[ks]->flush();
      }
    };

    // Records (or, serially, runs) one unit's chain.
    auto submit = [&](std::size_t ui) -> bool {
      const Unit& u = units[ui];
      std::unique_ptr<hrx::bo>* a_bo = a_set[u.chunk & 1u];
      std::unique_ptr<hrx::bo>* c_bo = c_set[ui & 1u];
      std::vector<std::pair<std::string, std::vector<const hrx::bo*>>> steps;
      steps.reserve(u.b_cnt);
      const bool x4 = std::strcmp(kernel, "q8_gemv4_1024x1024") == 0;
      std::vector<const hrx::bo*> g_a, g_b, g_c;
      auto flush4 = [&]() {
        if (g_a.empty())
          return;
        if (!gemv_scratch_c_)
          gemv_scratch_c_ = session_->AllocBo(rows * dim * sizeof(std::uint16_t), nullptr);
        const std::size_t n_real = g_a.size();
        while (g_a.size() < 4) {  // unused argument slots (the instruction stream of nb<4 never touches them)
          g_a.push_back(g_a[0]);
          g_b.push_back(g_b[0]);
          g_c.push_back(gemv_scratch_c_.get());
        }
        std::vector<const hrx::bo*> args;
        args.insert(args.end(), g_a.begin(), g_a.end());
        args.insert(args.end(), g_b.begin(), g_b.end());
        args.insert(args.end(), g_c.begin(), g_c.end());
        const std::string kname =
            (n_real == 4 || !gemv4_nb_)
                ? std::string(kernel)
                : "q8_gemv4_nb" + std::to_string(n_real);
        steps.push_back({kname, std::move(args)});
        g_a.clear();
        g_b.clear();
        g_c.clear();
      };
      for (std::size_t i = 0; spans != nullptr && i < u.b_cnt; ++i) {
        const auto& sp = (*spans)[u.b0 + i];
        const hrx::bo* a_ptr =
            staged_phase != nullptr
                ? (*staged_phase->seg_views)[u.chunk * spans->size() + i].get()
                : static_cast<const hrx::bo*>(a_bo[sp.k0 / dim].get());
        steps.push_back(
            {LongKName(q8, sp.s), {a_ptr, sp.view.get(), c_bo[i].get()}});
      }
      for (std::size_t i = 0; spans == nullptr && i < u.b_cnt; ++i) {
        const QuantWeightBlock* blk = blks[u.b0 + i];
        const hrx::bo* b_ptr = nullptr;
        if (blk->device() != nullptr) {
          b_ptr = blk->device();
        } else {
          auto& stg = b_stage[i];
          if (!stg) {
            stg = session_->AllocBo(
                dim == 1024u ? (q8 ? kQ8Block1024Bytes : kQ4Block1024Bytes)
                             : (q8 ? kQ8Block256Bytes : kQ4Block256Bytes),
                error);
            if (!stg)
              return false;
          }
          if (blk->host_bytes.empty()) {  // composite-only matrix
            if (!W.ExtractBlock(*blk, stg->map<std::uint8_t*>())) {
              if (error != nullptr)
                *error = "Gemm: weight block has no host bytes, no device "
                         "view and no composite region";
              return false;
            }
          } else {
            std::memcpy(stg->map<void*>(), blk->host_bytes.data(),
                        blk->host_bytes.size());
          }
          stg->flush();
          b_ptr = stg.get();
        }
        if (x4) {
          g_a.push_back(a_bo[blk->k0 / dim].get());
          g_b.push_back(b_ptr);
          g_c.push_back(c_bo[i].get());
          if (g_a.size() == 4)
            flush4();
        } else {
          steps.push_back(
              {kernel, {a_bo[blk->k0 / dim].get(), b_ptr, c_bo[i].get()}});
        }
      }
      if (x4)
        flush4();
      return session_->RunKernelChain(steps, error);
    };

    // Accumulates a finished unit into the outputs. Blocks that share an output
    // column range (different K slices) add into the same elements, so the
    // parallel split is over rows: each thread owns whole rows. The first K
    // slice of a column range, which always comes first, writes instead of
    // adding, so the outputs need no clearing pass.
    auto accumulate = [&](std::size_t ui) {
      const Unit& u = units[ui];
      std::unique_ptr<hrx::bo>* c_bo = c_set[ui & 1u];
      const std::size_t m_valid = std::min<std::size_t>(rows, M - u.m0);
      std::array<const std::uint16_t*, 48> c_src{};
      std::array<std::size_t, 48> n0{}, n_valid{};
      std::array<bool, 48> first{};
      for (std::size_t i = 0; i < u.b_cnt; ++i) {
        n0[i] = spans != nullptr ? (*spans)[u.b0 + i].n0 : blks[u.b0 + i]->n0;
        first[i] = (spans != nullptr ? (*spans)[u.b0 + i].k0
                                     : blks[u.b0 + i]->k0) == 0;
        // Output columns at or beyond the logical N are padding: dropped.
        n_valid[i] = n0[i] < N ? std::min(dim, N - n0[i]) : 0;
        c_bo[i]->invalidate();
        c_src[i] = c_bo[i]->map<const std::uint16_t*>();
      }
      auto accum_rows = [&](std::size_t r0, std::size_t r1) {
        for (std::size_t r = r0; r < r1; ++r) {
          for (std::size_t i = 0; i < u.b_cnt; ++i) {
            const std::uint16_t* src = c_src[i] + r * dim;
            const std::size_t end = n0[i] + n_valid[i];
            std::size_t o0 = 0;  // first column of this output
            for (const Output& o : outs) {
              const std::size_t b = std::max(n0[i], o0);
              const std::size_t e = std::min(end, o0 + o.n);
              if (b < e) {
                float* dst = o.c + (u.m0 + r) * o.n + (b - o0);
                if (first[i])
                  UnpackBf16AddBiasRow(
                      src + (b - n0[i]),
                      o.bias != nullptr ? o.bias + (b - o0) : nullptr, dst,
                      e - b);
                else
                  AccumBf16Row(src + (b - n0[i]), dst, e - b);
              }
              o0 += o.n;
            }
          }
        }
      };
      if (m_valid >= 16) PoolFor(m_valid, accum_rows, 8);
      else accum_rows(0, m_valid);
    };

    if (!pipelined) {
      for (std::size_t ui = 0; ui < units.size(); ++ui) {
        if (units[ui].first)
          prep(units[ui]);
        const auto t0 = std::chrono::steady_clock::now();
        if (!submit(ui))
          return false;
        if (npu_ms_accum != nullptr) {
          *npu_ms_accum += std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - t0)
                               .count();
        }
        accumulate(ui);
      }
      return true;
    }

    // Pipelined: prep(u) -> wait(u-1) -> record+kick(u) -> accumulate(u-1).
    if (!session_->FlushPending(error))
      return false;
    struct DeferGuard {
      HrxSession* s;
      bool prev;
      ~DeferGuard() {
        std::string e;
        (void)s->FlushPending(&e);
        s->SetDeferred(prev);
      }
    } defer_guard{session_.get(), session_->deferred()};
    session_->SetDeferred(true);
    auto t_kick = std::chrono::steady_clock::now();
    auto wait_unit = [&]() -> bool {
      if (!session_->FlushPending(error))
        return false;
      if (npu_ms_accum != nullptr) {
        *npu_ms_accum += std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - t_kick)
                             .count();
      }
      return true;
    };
    for (std::size_t ui = 0; ui < units.size(); ++ui) {
      if (units[ui].first)
        prep(units[ui]);
      if (ui > 0 && !wait_unit())
        return false;
      if (!submit(ui) || !session_->Kick(error))
        return false;
      t_kick = std::chrono::steady_clock::now();
      if (ui > 0)
        accumulate(ui - 1);
    }
    if (!wait_unit())
      return false;
    accumulate(units.size() - 1);
    return true;
  };

  // Weight streaming bounds the 64-row kernel: a 1024x1024 block costs ~60 us
  // for 64 rows, ~80 us for 128 and ~120 us for 256 (the wide kernels reuse
  // each B tile 2x / 4x). Pick the kernel with the fewest estimated
  // microseconds.
  // pick(dim): the kernel of that block size and weight format with the fewest estimated microseconds.
  const bool no_wide_new = std::getenv("MBUFO_NPU_NO_WIDE_NEW") != nullptr;
  auto pick = [&](std::size_t dim, double base_us) -> WideKernel* {
    WideKernel* best_k = nullptr;
    double best = ((M + 63u) / 64u) * base_us;
    for (auto& wk : wide_) {
      if (!wk.loaded || wk.dim != dim || wk.q8 != q8)
        continue;
      if (no_wide_new && wk.lazy)
        continue;
      const double c = ((M + wk.rows - 1u) / wk.rows) * wk.cost_us;
      if (c < best) {
        best = c;
        best_k = &wk;
      }
    }
    return best_k;
  };
  // Stage 58: per-block chain costs (us per dispatch of one block, from npu_gemm_bench block-count slopes): 64-row stock
  // kernel 72 (1024 blocks) / 5.8 (Q8 256 tail) / 7.5 (Q4 256 tail); the wide entries in wide_ carry their own.
  WideKernel* wide = blks_1024.empty() ? nullptr : pick(1024u, 72.0);
  static const bool wide_trace = std::getenv("MBUFO_NPU_WIDE_TRACE") != nullptr;
  bool long_k =
      !blks_1024.empty() && long_k_ready_[q8 ? 0 : 1] && !W.k_spans.empty();
  bool lk_need[kMaxK1024Slices]{};
  std::size_t lk_span[kMaxK1024Slices]{};
  if (long_k) {
    // us per chained dispatch of 1..4 K blocks and 256 rows (Krackan)
    static constexpr double kCost[2][kLongKMax + 1] = {{0, 111, 182, 259, 316},
                                                       {0, 114, 173, 242, 294}};
    double cost = 0;
    for (const auto& sp : W.k_spans) {
      cost += kCost[q8 ? 0 : 1][sp.s];
      lk_need[sp.k0 / 1024u] = true;
      lk_span[sp.k0 / 1024u] = sp.s;
    }
    const double block_us =
        wide != nullptr ? ((M + wide->rows - 1u) / wide->rows) * wide->cost_us
                        : ((M + 63u) / 64u) * 72.0;
    long_k = ((M + kLongKRows - 1u) / kLongKRows) * cost <
             static_cast<double>(blks_1024.size()) * block_us;
  }
  if (staged != nullptr)
    long_k = true;  // staged A only exists for long-K
  if (long_k ? !EnsureLongKBuffers(error)
             : wide != nullptr && !EnsureWideBuffers(*wide, error))
    return false;
  const bool ok_1024 =
      long_k ? run_phase(1024u, kLongKRows, blks_1024, &W.k_spans, lk_span, "",
                         lk_need, kMaxK1024Slices, lk_a_[0].data(),
                         lk_a_[1].data(), kBatch1024, nullptr, lk_c_[0].data(),
                         lk_c_[1].data(), staged)
      : wide != nullptr
          ? run_phase(1024u, wide->rows, blks_1024, nullptr, nullptr,
                      wide->name, need_1024, kMaxK1024Slices, wide->a_bo.data(),
                      wide->a_bo2.data(), kBatch1024,
                      q8 ? b_q8_stage_1024_.data() : b_q4_stage_1024_.data(),
                      wide->c_bo.data(), wide->c_bo2.data(), nullptr)
          : run_phase(1024u, kQuantGemmM, blks_1024, nullptr, nullptr,
                      q8 ? "q8_1024x1024" : "q4_1024x1024", need_1024,
                      kMaxK1024Slices, a_bo_1024_.data(), a_bo2_1024_.data(),
                      kBatch1024,
                      q8 ? b_q8_stage_1024_.data() : b_q4_stage_1024_.data(),
                      c_bo_1024_.data(), c_bo2_1024_.data(), nullptr);
  if (!ok_1024)
    return false;
  WideKernel* wide256 = blks_256.empty() ? nullptr : pick(256u, q8 ? 5.8 : 7.5);
  if (wide256 != nullptr && !EnsureWideBuffers(*wide256, error))
    return false;
  if (wide_trace)
    std::fprintf(
        stderr,
        "[wide] M=%zu K=%zu N=%zu q8=%d blks1024=%zu blks256=%zu -> %s / %s\n",
        M, W.K, W.N, int(q8), blks_1024.size(), blks_256.size(),
        long_k ? "long-K"
        : wide ? wide->name
               : "stock64",
        wide256 ? wide256->name : "stock64");
  if (wide256 != nullptr)
    return run_phase(256u, wide256->rows, blks_256, nullptr, nullptr,
                     wide256->name, need_256, kMaxK256Slices,
                     wide256->a_bo.data(), wide256->a_bo2.data(), kBatch256,
                     q8 ? b_q8_stage_256_.data() : b_q4_stage_256_.data(),
                     wide256->c_bo.data(), wide256->c_bo2.data(), nullptr);
  return run_phase(256u, kQuantGemmM, blks_256, nullptr, nullptr,
                   q8 ? "q8_256x256" : "q4_256x256", need_256, kMaxK256Slices,
                   a_bo_256_.data(), nullptr, kBatch256,
                   q8 ? b_q8_stage_256_.data() : b_q4_stage_256_.data(),
                   c_bo_256_.data(), nullptr, nullptr);
}

bool NpuQuantGemmEngine::SupportsStaged(
    const QuantWeightMatrix& W) const noexcept {
  if (!ready_ || session_ == nullptr)
    return false;
  if (W.mode != NpuQuantMode::kQ8Bfp16 || W.cpu_w_nk != nullptr)
    return false;
  if (W.k_spans.empty())
    return false;
  for (const auto& blk : W.blocks) {
    if (blk.block_dim != 1024u)
      return false;
  }
  return true;
}

bool NpuQuantGemmEngine::GemmStaged(const std::uint16_t* tiled_bf16,
                                    std::size_t M, const QuantWeightMatrix& W,
                                    float* C, const float* bias,
                                    double* npu_ms_accum, std::string* error) {
  if (!SupportsStaged(W) || tiled_bf16 == nullptr || M == 0 || C == nullptr) {
    if (error != nullptr)
      *error = "GemmStaged: unsupported shape/weights";
    return false;
  }
  const std::size_t rows = kLongKRows;  // 256-row units, long-K layout
  const std::size_t chunks = (M + rows - 1) / rows;
  const std::size_t nspans = W.k_spans.size();
  std::size_t chunk_elems = 0;
  for (const auto& sp : W.k_spans)
    chunk_elems += rows * sp.s * 1024u;
  const std::size_t total_bytes = chunks * chunk_elems * sizeof(std::uint16_t);

  hrx::bo* parent = nullptr;
  {
    std::lock_guard<std::mutex> lk(run_mu_);
    const auto key =
        std::make_pair(static_cast<const void*>(tiled_bf16), total_bytes);
    auto it = staged_parents_.find(key);
    if (it == staged_parents_.end()) {
      if (staged_parents_.size() >= 8)
        staged_parents_.clear();
      auto bo = session_->ImportBo(const_cast<std::uint16_t*>(tiled_bf16),
                                   total_bytes, error);
      if (!bo)
        return false;
      it = staged_parents_.emplace(key, std::move(bo)).first;
    }
    parent = it->second.get();
  }

  std::vector<std::unique_ptr<hrx::bo>> views;
  views.reserve(chunks * nspans);
  std::size_t off = 0;
  for (std::size_t c = 0; c < chunks; ++c) {
    for (const auto& sp : W.k_spans) {
      const std::size_t seg_bytes = rows * sp.s * 1024u * sizeof(std::uint16_t);
      views.push_back(std::make_unique<hrx::bo>(*parent, seg_bytes, off));
      views.back()->flush();  // publish GPU-written pinned bytes to the NPU
      off += seg_bytes;
    }
  }
  const StagedInfo info{parent, &views};
  const Output out{C, W.N, bias};
  return RunGemm(nullptr, nullptr, M, W, {&out, 1}, npu_ms_accum, error, &info);
}

}  // namespace mbufo::core::npu
