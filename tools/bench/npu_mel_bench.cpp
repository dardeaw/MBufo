// Log-mel frontend: the model's reference (threaded double DFT) vs a BLAS CPU
// version vs the NPU (DFT and mel filterbank as engine GEMMs).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <numbers>
#include <random>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/models/qwen3_asr/audio.hpp"

using namespace mbufo;
using namespace mbufo::core::npu;
namespace q = mbufo::models::qwen3_asr;

namespace {
constexpr std::size_t kBins = 201, kFft = 400, kMel = 128, kHop = 160;

double HzToMel(double h) {
  return h >= 1000.0 ? 15.0 + std::log(h / 1000.0) * (27.0 / std::log(6.4)) : 3.0 * h / 200.0;
}
double MelToHz(double m) {
  return m >= 15.0 ? 1000.0 * std::exp(std::log(6.4) / 27.0 * (m - 15.0)) : 200.0 * m / 3.0;
}
std::vector<float> MelBank() {  // [bin][mel]
  std::vector<double> f(kMel + 2);
  const double lo = HzToMel(0), hi = HzToMel(8000);
  for (std::size_t i = 0; i < f.size(); ++i) f[i] = MelToHz(lo + (hi - lo) * i / (kMel + 1));
  std::vector<float> r(kBins * kMel);
  for (std::size_t b = 0; b < kBins; ++b) {
    const double fr = 8000.0 * b / (kBins - 1);
    for (std::size_t m = 0; m < kMel; ++m) {
      const double l = (fr - f[m]) / (f[m + 1] - f[m]), u = (f[m + 2] - fr) / (f[m + 2] - f[m + 1]);
      r[b * kMel + m] = float(std::max(0.0, std::min(l, u)) * 2.0 / (f[m + 2] - f[m]));
    }
  }
  return r;
}
double Ms(std::chrono::steady_clock::time_point t) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
double Cos(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) { ab += double(a[i]) * b[i]; aa += double(a[i]) * a[i]; bb += double(b[i]) * b[i]; }
  return ab / std::sqrt(aa * bb);
}
std::size_t Reflect(std::int64_t i, std::int64_t n) {
  while (i < 0 || i >= n) i = i < 0 ? -i : 2 * n - i - 2;
  return std::size_t(i);
}
}  // namespace

int main(int argc, char** argv) {
  const std::size_t secs = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 10;
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0, 1);
  std::vector<float> wav(secs * 16000);
  for (std::size_t i = 0; i < wav.size(); ++i) {
    const float env = 0.3F * (0.5F + 0.5F * std::sin(i * 2e-5F));
    wav[i] = env * (std::sin(i * 0.05F) + 0.5F * std::sin(i * 0.31F)) + 0.01F * nd(rng);
  }
  if (argc > 2) {
    std::FILE* fp = std::fopen(argv[2], "rb");
    if (fp == nullptr) { std::printf("cannot open %s\n", argv[2]); return 1; }
    std::vector<std::byte> bytes;
    std::byte buf[65536];
    std::size_t n;
    while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) bytes.insert(bytes.end(), buf, buf + n);
    std::fclose(fp);
    q::AudioBuffer ab;
    std::string e;
    if (!q::DecodeWav(bytes, &ab, &e)) { std::printf("wav: %s\n", e.c_str()); return 1; }
    wav = q::ResampleMono16k(ab);
    std::printf("loaded %s: %zu samples\n", argv[2], wav.size());
  }
  // reference
  auto t = std::chrono::steady_clock::now();
  const auto ref = q::ComputeLogMelFeatures(wav);
  const double ref_ms = Ms(t);
  t = std::chrono::steady_clock::now();
  const auto ref2 = q::ComputeLogMelFeatures(wav);
  std::printf("reference (model code, threaded double DFT): %.1f ms, frames=%zu\n", Ms(t), ref.frames);
  (void)ref2; (void)ref_ms;

  // shared prep
  const std::size_t pad = 200;
  std::vector<float> padded(wav.size() + 2 * pad);
  for (std::size_t i = 0; i < padded.size(); ++i) padded[i] = wav[Reflect(std::int64_t(i) - 200, std::int64_t(wav.size()))];
  const std::size_t frames = (1 + (padded.size() - kFft) / kHop) - 1;
  const std::size_t Kp = 512, Np = 512;
  // DFT weights [N=512 (real 0..200, imag 256..456)][K=512 (400 + pad)]
  std::vector<float> dftw(Np * Kp, 0.0F);
  for (std::size_t b = 0; b < kBins; ++b)
    for (std::size_t s = 0; s < kFft; ++s) {
      const double w = 0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * s / kFft);
      const double ph = -2.0 * std::numbers::pi * double(b * s) / kFft;
      dftw[b * Kp + s] = float(w * std::cos(ph));
      dftw[(256 + b) * Kp + s] = float(w * std::sin(ph));
    }
  const auto bank = MelBank();
  std::vector<float> melw(256 * 256, 0.0F);  // [N=256 (128 used)][K=256 (201 used)]
  for (std::size_t b = 0; b < kBins; ++b)
    for (std::size_t m = 0; m < kMel; ++m) melw[m * 256 + b] = bank[b * kMel + m];

  auto finish = [&](std::vector<float>& mel /*[frames][kMel]*/) {
    std::vector<float> out(kMel * frames);
    float mx = -1e30F;
    for (std::size_t f = 0; f < frames; ++f)
      for (std::size_t m = 0; m < kMel; ++m) {
        const float v = std::log10(std::max(mel[f * 256 + m], 1e-10F));
        out[m * frames + f] = v; mx = std::max(mx, v);
      }
    for (auto& v : out) v = (std::max(v, mx - 8.0F) + 4.0F) / 4.0F;
    return out;
  };
  auto frame_matrix = [&](std::vector<float>* A) {
    A->assign(frames * Kp, 0.0F);
    ParFor(frames, [&](std::size_t b, std::size_t e) {
      for (std::size_t f = b; f < e; ++f)
        std::copy(padded.begin() + f * kHop, padded.begin() + f * kHop + kFft, A->begin() + f * Kp);
    }, 64);
  };

  std::vector<float> cpuP, cpuM;
  // CPU BLAS
  {
    const SgemmFn gemm = HostSgemmFn();
    for (int rep = 0; rep < 3; ++rep) {
      const auto t0 = std::chrono::steady_clock::now();
      std::vector<float> A, C(frames * Np), P(frames * 256, 0.0F), M(frames * 256);
      frame_matrix(&A);
      gemm(101, 111, 112, int(frames), int(Np), int(Kp), 1.0F, A.data(), int(Kp), dftw.data(), int(Kp), 0.0F, C.data(), int(Np));
      ParFor(frames, [&](std::size_t b, std::size_t e) {
        for (std::size_t f = b; f < e; ++f)
          for (std::size_t k = 0; k < kBins; ++k) {
            const float re = C[f * Np + k], im = C[f * Np + 256 + k];
            P[f * 256 + k] = re * re + im * im;
          }
      }, 64);
      gemm(101, 111, 112, int(frames), 256, 256, 1.0F, P.data(), 256, melw.data(), 256, 0.0F, M.data(), 256);
      if (rep == 2) { cpuP = P; cpuM = M; }
      const auto out = finish(M);
      if (rep == 2) std::printf("CPU BLAS: %.2f ms  cos=%.6f\n", Ms(t0), Cos(out, ref.values));
    }
  }
  // NPU
  NpuQuantGemmEngine eng;
  std::string err;
  if (!eng.Init("", &err)) { std::printf("engine init failed: %s\n", err.c_str()); return 1; }
  // hi/lo split of the DFT weights and activations (cancellation needs ~16 bits)
  std::vector<float> dft_hi = dftw, dft_lo(dftw.size());
  core::npu::graph::RoundBfp16Ebs8NK(dft_hi.data(), Np, Kp);
  for (std::size_t i = 0; i < dftw.size(); ++i) dft_lo[i] = dftw[i] - dft_hi[i];
  QuantWeightMatrix wd, wdl, wm;
  if (!eng.PackMatrixNK(dft_hi.data(), Np, Kp, NpuQuantMode::kQ8Bfp16, true, &wd, &err, true) ||
      !eng.PackMatrixNK(dft_lo.data(), Np, Kp, NpuQuantMode::kQ8Bfp16, true, &wdl, &err, true) ||
      !eng.PackMatrixNK(melw.data(), 256, 256, NpuQuantMode::kQ8Bfp16, true, &wm, &err, true)) {
    std::printf("pack failed: %s\n", err.c_str()); return 1;
  }
  for (int rep = 0; rep < 4; ++rep) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> A, C(frames * Np), P(frames * 256, 0.0F), M(frames * 256);
    frame_matrix(&A);
    double npu = 0;
    std::vector<float> Ahi(A.size()), Alo(A.size()), C2(frames * Np), C3(frames * Np);
    for (std::size_t i = 0; i < A.size(); ++i) {
      std::uint32_t b; std::memcpy(&b, &A[i], 4);
      b = (b + 0x7FFFU + ((b >> 16) & 1U)) & 0xFFFF0000U;  // bf16 RNE
      std::memcpy(&Ahi[i], &b, 4);
      Alo[i] = A[i] - Ahi[i];
    }
    if (!eng.Gemm(Ahi.data(), frames, wd, C.data(), nullptr, &npu, &err) ||
        !eng.Gemm(Alo.data(), frames, wd, C2.data(), nullptr, &npu, &err) ||
        !eng.Gemm(Ahi.data(), frames, wdl, C3.data(), nullptr, &npu, &err)) { std::printf("gemm: %s\n", err.c_str()); return 1; }
    for (std::size_t i = 0; i < C.size(); ++i) C[i] += C2[i] + C3[i];
    ParFor(frames, [&](std::size_t b, std::size_t e) {
      for (std::size_t f = b; f < e; ++f)
        for (std::size_t k = 0; k < kBins; ++k) {
          const float re = C[f * Np + k], im = C[f * Np + 256 + k];
          P[f * 256 + k] = re * re + im * im;
        }
    }, 64);
    if (!eng.Gemm(P.data(), frames, wm, M.data(), nullptr, &npu, &err)) { std::printf("gemm2: %s\n", err.c_str()); return 1; }
    if (rep == 2) { std::printf("dbg cos power=%.6f mel=%.6f\n", Cos(P, cpuP), Cos(M, cpuM)); std::vector<float> lp, lm; for (std::size_t f = 0; f < frames; ++f) for (std::size_t k = 0; k < kBins; ++k) { lp.push_back(std::log10(std::max(P[f*256+k],1e-10F))); } std::vector<float> lc; for (std::size_t f = 0; f < frames; ++f) for (std::size_t k = 0; k < kBins; ++k) lc.push_back(std::log10(std::max(cpuP[f*256+k],1e-10F))); std::printf("dbg cos log-power=%.6f\n", Cos(lp, lc)); }
    const auto out = finish(M);
    if (rep >= 2) std::printf("NPU: %.2f ms (gemm %.2f)  cos=%.6f\n", Ms(t0), npu, Cos(out, ref.values));
  }
  return 0;
}