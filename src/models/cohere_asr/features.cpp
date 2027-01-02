#include "src/models/cohere_asr/features.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <numbers>
#include <random>

#include "src/core/compute/npu/npu_host_threads.hpp"

namespace mbufo::models::cohere_asr {
namespace {

using core::npu::PoolFor;

constexpr std::size_t kMel = 128, kFft = 512, kBins = kFft / 2 + 1,
                      kWindow = 400, kHop = 160, kRate = 16000;
constexpr float kDither = 1e-5F, kPreemphasis = 0.97F;

struct Tables {
  std::array<float, kWindow> window{};
  std::array<std::complex<float>, kFft / 2> twiddle{};
  std::array<std::uint16_t, kFft> reverse{};
  /// One mel filter: weights of the bins [first, first + w.size()).
  struct Filter {
    std::size_t first{0};
    std::vector<float> w;
  };
  std::array<Filter, kMel> mel;

  Tables() {
    constexpr double pi = std::numbers::pi;
    for (std::size_t i = 0; i < kWindow; ++i)
      window[i] =
          float(0.5 - 0.5 * std::cos(2 * pi * double(i) / (kWindow - 1)));
    for (std::size_t i = 0; i < kFft / 2; ++i)
      twiddle[i] = {float(std::cos(2 * pi * double(i) / kFft)),
                    float(-std::sin(2 * pi * double(i) / kFft))};
    for (std::size_t i = 0; i < kFft; ++i) {
      std::size_t r = 0;
      for (std::size_t b = 1, v = i; b < kFft; b <<= 1, v >>= 1)
        r = (r << 1) | (v & 1);
      reverse[i] = std::uint16_t(r);
    }
    // Slaney scale: linear up to 1 kHz, then logarithmic.
    const double step = std::log(6.4) / 27.0, linear = 200.0 / 3.0;
    const auto to_hz = [&](double mel_value) {
      return mel_value < 15.0 ? mel_value * linear
                              : 1000.0 * std::exp(step * (mel_value - 15.0));
    };
    const double top = 15.0 + std::log(kRate / 2 / 1000.0) / step;
    std::array<double, kMel + 2> hz{};
    for (std::size_t i = 0; i < hz.size(); ++i)
      hz[i] = to_hz(top * double(i) / double(kMel + 1));
    for (std::size_t m = 0; m < kMel; ++m) {
      const double lo = hz[m], mid = hz[m + 1], hi = hz[m + 2];
      for (std::size_t b = 0; b < kBins; ++b) {
        const double f = double(b) * kRate / kFft;
        const double w = std::min((f - lo) / (mid - lo), (hi - f) / (hi - mid));
        if (w <= 0)
          continue;
        if (mel[m].w.empty())
          mel[m].first = b;
        mel[m].w.push_back(float(w * 2.0 / (hi - lo)));
      }
    }
  }
};

/// |FFT|^2 of one windowed frame.
void PowerSpectrum(const Tables& t, std::span<const float> wave,
                   std::ptrdiff_t start, float* power) {
  constexpr std::size_t left = (kFft - kWindow) / 2;
  std::array<std::complex<float>, kFft> x{};
  for (std::size_t i = 0; i < kWindow; ++i) {
    const std::ptrdiff_t at = start + std::ptrdiff_t(left + i);
    if (at >= 0 && at < std::ptrdiff_t(wave.size()))
      x[t.reverse[left + i]] = wave[std::size_t(at)] * t.window[i];
  }
  for (std::size_t half = 1; half < kFft; half *= 2)
    for (std::size_t base = 0; base < kFft; base += 2 * half)
      for (std::size_t k = 0; k < half; ++k) {
        const std::complex<float> w = t.twiddle[k * (kFft / 2 / half)];
        const std::complex<float> b = x[base + half + k];
        const std::complex<float> d{b.real() * w.real() - b.imag() * w.imag(),
                                    b.real() * w.imag() + b.imag() * w.real()};
        x[base + half + k] = x[base + k] - d;
        x[base + k] += d;
      }
  for (std::size_t b = 0; b < kBins; ++b)
    power[b] = x[b].real() * x[b].real() + x[b].imag() * x[b].imag();
}

}  // namespace

std::vector<float> TorchRandn(std::size_t n, std::uint32_t seed) {
  std::mt19937 rng(seed);
  const auto uniform = [&] {
    return float(rng() & ((1U << 24) - 1)) * 0x1p-24F;
  };
  const auto box_muller = [](float* d) {
    for (std::size_t j = 0; j < 8; ++j) {
      const float radius = std::sqrt(-2.0F * std::log(1.0F - d[j]));
      const float theta = 2.0F * std::numbers::pi_v<float> * d[j + 8];
      d[j] = radius * std::cos(theta);
      d[j + 8] = radius * std::sin(theta);
    }
  };
  std::vector<float> out(n);
  for (float& v : out)
    v = uniform();
  if (n < 16)
    return out;
  const std::size_t blocks = n / 16;
  PoolFor(
      blocks,
      [&](std::size_t b0, std::size_t b1) {
        for (std::size_t b = b0; b < b1; ++b)
          box_muller(out.data() + b * 16);
      },
      512);
  if (n % 16 != 0) {  // torch draws the last 16 values again
    for (std::size_t i = n - 16; i < n; ++i)
      out[i] = uniform();
    box_muller(out.data() + n - 16);
  }
  return out;
}

qwen3_asr::LogMelFeatures ComputeFeatures(std::span<const float> wave) {
  static const Tables tables;
  const std::size_t n = wave.size(), frames = n / kHop;
  qwen3_asr::LogMelFeatures out;
  if (frames < 2)
    return out;
  std::vector<float> x = TorchRandn(n, std::uint32_t(n));
  for (std::size_t i = 0; i < n; ++i)
    x[i] = wave[i] + kDither * x[i];
  for (std::size_t i = n - 1; i > 0; --i)
    x[i] -= kPreemphasis * x[i - 1];

  out.frames = frames;
  out.values.resize(kMel * frames);
  PoolFor(
      frames,
      [&](std::size_t f0, std::size_t f1) {
        std::array<float, kBins> power;
        for (std::size_t f = f0; f < f1; ++f) {
          PowerSpectrum(tables, x,
                        std::ptrdiff_t(f * kHop) - std::ptrdiff_t(kFft / 2),
                        power.data());
          for (std::size_t m = 0; m < kMel; ++m) {
            const Tables::Filter& filter = tables.mel[m];
            float sum = 0;
            for (std::size_t i = 0; i < filter.w.size(); ++i)
              sum += filter.w[i] * power[filter.first + i];
            out.values[m * frames + f] = std::log(sum + 0x1p-24F);
          }
        }
      },
      16);
  PoolFor(
      kMel,
      [&](std::size_t m0, std::size_t m1) {
        for (std::size_t m = m0; m < m1; ++m) {
          const std::span<float> row(out.values.data() + m * frames, frames);
          double mean = 0, square = 0;
          for (const float v : row)
            mean += v;
          mean /= double(frames);
          for (const float v : row)
            square += (v - mean) * (v - mean);
          const double scale =
              1.0 / (std::sqrt(square / double(frames - 1)) + 1e-5);
          for (float& v : row)
            v = float((v - mean) * scale);
        }
      },
      8);
  return out;
}

std::vector<qwen3_asr::AudioChunk> SplitAudio(std::span<const float> wave) {
  constexpr std::size_t kChunk = 35 * kRate, kSearch = 5 * kRate,
                        kEnergy = 1600;
  std::vector<qwen3_asr::AudioChunk> chunks;
  std::size_t at = 0;
  while (wave.size() - at > kChunk) {
    const std::size_t from = at + kChunk - kSearch;
    std::size_t cut = from;
    double least = std::numeric_limits<double>::infinity();
    for (std::size_t w = from; w < at + kChunk - kEnergy; w += kEnergy) {
      double energy = 0;
      for (const float v : wave.subspan(w, kEnergy))
        energy += double(v) * v;
      if (energy < least) {
        least = energy;
        cut = w;
      }
    }
    chunks.push_back({at, cut - at});
    at = cut;
  }
  chunks.push_back({at, wave.size() - at});
  return chunks;
}

}  // namespace mbufo::models::cohere_asr