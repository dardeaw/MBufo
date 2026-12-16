// Standalone WKQuant prefill kernel microbenchmark (gfx1151).
//
// Times the production WKQuantA8BlockedWmmaGEMMKernel at the dominant
// Qwen3.5-4B prefill shapes (Q4_K, batch=512) with directly fabricated
// tiled-Q8 activations, so staging variants can be compared without the
// full model path. Weights are synthetic Q4_K blocks (scale-rich pattern
// exercises the real unpack path).
//
//   nix develop -c tools/bench/build.sh wkquant_micro
//   /tmp/wkquant_micro [bk] [reps]
//
// Prints effective GFLOP/s (2*M*N*K) and GB/s of weight traffic for the
// <128,128,BK,4,1,Q4_K,64> instantiation. Alternating BK values in one
// process keeps allocator/cache history identical across variants.

#define ENGINE_ENABLE_HIP 1
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/hip/quant_ops.hpp"
#include "src/models/qwen/hip/kernels/prefill_quant_gemm.hpp"

#define HIP_OK(expr)                                                       \
  do {                                                                     \
    hipError_t err_ = (expr);                                              \
    if (err_ != hipSuccess) {                                              \
      std::fprintf(stderr, "%s:%d hip error: %s\n", __FILE__, __LINE__,   \
                   hipGetErrorString(err_));                               \
      std::exit(1);                                                        \
    }                                                                      \
  } while (0)

using namespace mbufo::hip;
namespace core = ::mbufo::core;

namespace {

template<int BK>
double TimeVariant(const void* w, const void* x, float* y, std::size_t batch,
                   std::size_t m, std::size_t k, hipStream_t stream, int reps) {
  const dim3 grid(static_cast<unsigned>((batch + 127) / 128),
                  static_cast<unsigned>((m + 127) / 128));
  auto launch = [&]() {
    WKQuantA8BlockedWmmaGEMMKernel<128, 128, BK, 4, 1, core::GgmlType::kQ4_K,
                                   64><<<grid, 256, 0, stream>>>(w, x, y, batch,
                                                                  m, k);
  };
  launch();
  HIP_OK(hipStreamSynchronize(stream));
  hipEvent_t a, b;
  hipEventCreate(&a);
  hipEventCreate(&b);
  hipEventRecord(a, stream);
  for (int i = 0; i < reps; ++i) launch();
  hipEventRecord(b, stream);
  HIP_OK(hipStreamSynchronize(stream));
  float ms = 0;
  hipEventElapsedTime(&ms, a, b);
  hipEventDestroy(a);
  hipEventDestroy(b);
  return ms / reps;
}

}  // namespace

int main(int argc, char** argv) {
  // Dominant Qwen3.5-4B shapes: ffn_gate/up (m=9216,k=2560),
  // attn_qkv components (m=4096,k=2560), ssm out (m=2560,k=4096).
  struct Shape {
    const char* name;
    std::size_t m, k;
  };
  const Shape shapes[] = {{"ffn_gate_up", 9216, 2560},
                          {"attn_proj", 4096, 2560},
                          {"ssm_out", 2560, 4096}};
  const std::size_t batch = 512;
  const int reps = (argc > 1) ? std::atoi(argv[1]) : 20;
  hipStream_t stream;
  HIP_OK(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));

  // Synthetic Q4_K weights: fill scales/mins with a varied pattern so the
  // unpack does real work; nibbles pseudo-random.
  for (const auto& sh : shapes) {
    const std::size_t row_bytes = (sh.k / 256) * sizeof(Q4KBlock);
    std::vector<std::uint8_t> wdata(sh.m * row_bytes);
    std::uint32_t s = 0x9e3779b9u;
    auto nxt = [&]() {
      s = s * 1664525u + 1013904223u;
      return static_cast<std::uint8_t>(s >> 24);
    };
    for (auto& byte : wdata) byte = nxt();
    // Calm the fp16 scale fields so outputs stay finite.
    const std::size_t blocks = sh.k / 256;
    for (std::size_t r = 0; r < sh.m; ++r) {
      auto* row = reinterpret_cast<Q4KBlock*>(wdata.data() + r * row_bytes);
      for (std::size_t b = 0; b < blocks; ++b) {
        row[b].d = __float2half(0.01F);
        row[b].dmin = __float2half(0.5F);
        std::memset(row[b].scales, 16, sizeof(row[b].scales));
      }
    }
    void* dw = nullptr;
    HIP_OK(hipMalloc(&dw, wdata.size()));
    HIP_OK(hipMemcpy(dw, wdata.data(), wdata.size(), hipMemcpyHostToDevice));

    // Fabricated tiled activations: random int8 bytes + unit scales/sums.
    const std::size_t xbytes =
        Q8ActTiledBytes(batch, sh.k) + Q8ActSumBytes(batch, sh.k);
    std::vector<std::uint8_t> xdata(xbytes);
    for (auto& byte : xdata)
      byte = static_cast<std::uint8_t>(nxt());
    // Zero the fp32 scale lanes inside every activation tile so outputs
    // stay finite; int8 payload bytes and sum sidecar stay pseudo-random.
    {
      const std::size_t tiles = (batch + kQ8ActTileTokens - 1) / kQ8ActTileTokens;
      const std::size_t nblocks = sh.k / 32;
      for (std::size_t t = 0; t < tiles * nblocks; ++t) {
        auto* tile = xdata.data() + t * kQ8ActTileBytes;
        std::memset(tile + kQ8ActScaleOffset, 0, 16 * sizeof(float));
        // unit scale bit pattern in the first lane lane-0 will broadcast;
        // set all to 1.0f explicitly:
        auto* scales = reinterpret_cast<float*>(tile + kQ8ActScaleOffset);
        for (int i = 0; i < 16; ++i) scales[i] = 1.0F;
      }
      // Remaining bytes after the tiled payload are the sum sidecar:
      // shrink magnitudes so offset corrections stay finite.
      auto* sums = reinterpret_cast<float*>(xdata.data() + Q8ActTiledBytes(batch, sh.k));
      const std::size_t nsums = Q8ActSumBytes(batch, sh.k) / sizeof(float);
      for (std::size_t i = 0; i < nsums; ++i) sums[i] = 0.01F;
    }
    void* dx = nullptr;
    HIP_OK(hipMalloc(&dx, xbytes));
    HIP_OK(hipMemcpy(dx, xdata.data(), xbytes, hipMemcpyHostToDevice));
    float* dy = nullptr;
    HIP_OK(hipMalloc(&dy, batch * sh.m * sizeof(float)));

    const double flops = 2.0 * batch * sh.m * sh.k;
    const double wbytes = static_cast<double>(wdata.size());
    auto report = [&](const char* label, double ms) {
      std::printf("%-12s %-8s %8.3f ms  %8.1f GFLOP/s  %6.1f GB/s(w)\n",
                  sh.name, label, ms, flops / (ms * 1e6),
                  wbytes / (ms * 1e6));
    };
    // Interleave variants to share thermal/clock state.
    double bk2 = 0, bk4 = 0, bk1 = 0;
    for (int round = 0; round < 3; ++round) {
      bk2 = TimeVariant<2>(dw, dx, dy, batch, sh.m, sh.k, stream, reps);
      bk4 = TimeVariant<4>(dw, dx, dy, batch, sh.m, sh.k, stream, reps);
      bk1 = TimeVariant<1>(dw, dx, dy, batch, sh.m, sh.k, stream, reps);
    }
    std::printf("shape %s m=%zu k=%zu batch=%zu reps=%d\n", sh.name, sh.m,
                sh.k, batch, reps);
    report("BK=2", bk2);
    report("BK=4", bk4);
    report("BK=1", bk1);

    // Correctness spot check: rerun BK=2 and ensure finite output.
    TimeVariant<2>(dw, dx, dy, batch, sh.m, sh.k, stream, 1);
    std::vector<float> yout(1024);
    HIP_OK(hipMemcpy(yout.data(), dy, yout.size() * sizeof(float),
                     hipMemcpyDeviceToHost));
    bool finite = true;
    for (float v : yout)
      finite = finite && std::isfinite(v);
    std::printf("  finite-output: %s (first=%f)\n", finite ? "yes" : "NO",
                static_cast<double>(yout[0]));

    hipFree(dw);
    hipFree(dx);
    hipFree(dy);
  }
  return 0;
}
