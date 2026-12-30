// Shared WMMA prefill with relative bias, per-query sinks and ring windows
// against a double-precision CPU reference, for F16, Q8/Q8 and Q8/Q4 KV.
#include "src/core/compute/attention/flash_wmma_bias.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <vector>

namespace fw = mbufo::core::compute::flash_wmma_gqa;
namespace bk = mbufo::core::compute::blocked_kv;

namespace {

constexpr std::uint32_t kHeads = 6, kKvHeads = 2, kDim = 128, kRank = 16,
                        kExtent = 256;
constexpr float kScale = 0.08838834764831845F;

template<typename T>
T* Upload(const std::vector<T>& host) {
  T* device = nullptr;
  if (hipMalloc(&device, host.size() * sizeof(T)) != hipSuccess ||
      hipMemcpy(device, host.data(), host.size() * sizeof(T),
                hipMemcpyHostToDevice) != hipSuccess) {
    std::fprintf(stderr, "device upload failed\n");
    std::exit(1);
  }
  return device;
}

/// Quantizes `rows` in place (to the values the kernel should read) and returns
/// the blocked bytes.
template<typename Codec>
std::vector<std::uint8_t> Quantize(std::vector<float>& rows) {
  std::vector<std::uint8_t> out(rows.size() / 32 * Codec::kBlockBytes);
  for (std::size_t b = 0; b < rows.size() / 32; ++b) {
    float* v = rows.data() + b * 32;
    std::uint8_t* block = out.data() + b * Codec::kBlockBytes;
    float amax = 0.0F;
    for (int e = 0; e < 32; ++e)
      amax = std::max(amax, std::fabs(v[e]));
    bk::StoreScaleF16(block + Codec::kBlockBytes - 2, amax / Codec::kRange);
    const float scale = bk::LoadScaleF16(block + Codec::kBlockBytes - 2);
    for (int e = 0; e < 32; ++e) {
      if constexpr (Codec::kBlockBytes == 18) {
        const std::uint32_t nibble = Codec::EncodeNibble(v[e] / scale);
        block[e / 2] =
            static_cast<std::uint8_t>(block[e / 2] | (nibble << (4 * (e & 1))));
        v[e] = static_cast<float>(Codec::DecodeNibble(nibble)) * scale;
      } else {
        block[e] = Codec::Encode(v[e] / scale);
        v[e] = Codec::Decode(block[e]) * scale;
      }
    }
  }
  return out;
}

struct Case {
  std::uint32_t n, start, window;
  bool linear = false;  // windowed, but KV rows stored without wrapping
};

bool Check(const Case& c, int mode, bool with_sinks = true) {
  std::mt19937 rng(c.n * 31 + c.start * 7 + c.window + mode);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  auto random = [&](std::size_t count) {
    std::vector<float> v(count);
    for (float& x : v)
      x = normal(rng);
    return v;
  };
  const std::uint32_t ring = c.linear ? 0 : c.window;
  const std::uint32_t rows = ring != 0 ? ring : c.start + c.n;
  const std::vector<float> q = random(std::size_t{c.n} * kHeads * kDim),
                           sinks = random(std::size_t{c.n} * kHeads),
                           rel = random(std::size_t{c.n} * kHeads * kRank),
                           bank = random(kExtent * kRank);
  std::vector<float> k = random(std::size_t{rows} * kKvHeads * kDim),
                     v = random(k.size());

  float* d_q = Upload(q);
  float* d_sinks = Upload(sinks);
  float* d_rel = Upload(rel);
  float* d_bank = Upload(bank);
  float* d_out = Upload(std::vector<float>(q.size(), -7.0F));
  const fw::BiasPrefillInput in{d_q,      with_sinks ? d_sinks : nullptr,
                                d_rel,    d_bank,
                                d_out,    c.n,
                                c.start,  kHeads,
                                kKvHeads, kDim,
                                c.window, ring,
                                kExtent,  kScale,
                                nullptr};
  void *d_k = nullptr, *d_v = nullptr;
  bool launched = false;
  if (mode == 0) {
    auto halves = [](std::vector<float>& x) {
      std::vector<std::uint16_t> h(x.size());
      for (std::size_t i = 0; i < x.size(); ++i) {
        h[i] = bk::FloatToHalfBits(x[i]);
        x[i] = bk::HalfBitsToFloat(h[i]);
      }
      return h;
    };
    d_k = Upload(halves(k));
    d_v = Upload(halves(v));
    launched = fw::FlashWmmaPrefillBias(in, static_cast<const __half*>(d_k),
                                        static_cast<const __half*>(d_v));
  } else {
    auto* key = Upload(Quantize<bk::KvCodecQ8>(k));
    d_k = key;
    const auto kv =
        bk::MakeBlockedKvView<bk::KvCodecQ8>(key, kKvHeads * kDim, kDim);
    if (mode == 1) {
      auto* value = Upload(Quantize<bk::KvCodecQ8>(v));
      d_v = value;
      launched = fw::FlashWmmaPrefillBias(
          in, kv,
          bk::MakeBlockedKvView<bk::KvCodecQ8>(value, kKvHeads * kDim, kDim));
    } else {
      auto* value = Upload(Quantize<bk::KvCodecQ4>(v));
      d_v = value;
      launched = fw::FlashWmmaPrefillBias(
          in, kv,
          bk::MakeBlockedKvView<bk::KvCodecQ4>(value, kKvHeads * kDim, kDim));
    }
  }
  std::vector<float> got(q.size());
  const bool copied = hipMemcpy(got.data(), d_out, got.size() * sizeof(float),
                                hipMemcpyDeviceToHost) == hipSuccess;
  for (void* p : {static_cast<void*>(d_q), static_cast<void*>(d_sinks),
                  static_cast<void*>(d_rel), static_cast<void*>(d_bank),
                  static_cast<void*>(d_out), d_k, d_v})
    (void)hipFree(p);
  if (!launched || !copied) {
    std::fprintf(stderr, "launch failed\n");
    return false;
  }

  double err = 0.0, ref = 0.0;
  for (std::uint32_t t = 0; t < c.n; ++t)
    for (std::uint32_t h = 0; h < kHeads; ++h) {
      const std::uint32_t qp = c.start + t;
      const std::uint32_t lo =
          c.window != 0 && qp + 1 > c.window ? qp + 1 - c.window : 0;
      const float* qr = &q[(std::size_t{t} * kHeads + h) * kDim];
      const float* rr = &rel[(std::size_t{t} * kHeads + h) * kRank];
      std::vector<double> score(qp - lo + 1);
      double top = with_sinks ? sinks[std::size_t{t} * kHeads + h] : -INFINITY;
      for (std::uint32_t p = lo; p <= qp; ++p) {
        const float* kr =
            &k[(std::size_t{ring != 0 ? p % ring : p} * kKvHeads + h / 3) *
               kDim];
        double s = 0.0;
        for (std::uint32_t e = 0; e < kDim; ++e)
          s += double{qr[e]} * kr[e];
        s *= kScale;
        if (qp - p < kExtent)
          for (std::uint32_t e = 0; e < kRank; ++e)
            s += double{rr[e]} * bank[(qp - p) * kRank + e];
        score[p - lo] = s;
        top = std::max(top, s);
      }
      double sum =
          with_sinks ? std::exp(sinks[std::size_t{t} * kHeads + h] - top) : 0.0;
      std::vector<double> acc(kDim, 0.0);
      for (std::uint32_t p = lo; p <= qp; ++p) {
        const double w = std::exp(score[p - lo] - top);
        sum += w;
        const float* vr =
            &v[(std::size_t{ring != 0 ? p % ring : p} * kKvHeads + h / 3) *
               kDim];
        for (std::uint32_t e = 0; e < kDim; ++e)
          acc[e] += w * vr[e];
      }
      for (std::uint32_t e = 0; e < kDim; ++e) {
        const double want = acc[e] / sum,
                     d = got[(std::size_t{t} * kHeads + h) * kDim + e] - want;
        err += d * d;
        ref += want * want;
      }
    }
  const double rel_rms = std::sqrt(err / ref);
  const bool ok = rel_rms < 1e-3;  // also false for NaN
  std::printf("%s n=%u start=%u window=%u%s mode=%d rel_rms=%.2e\n",
              ok ? "ok  " : "FAIL", c.n, c.start, c.window,
              c.linear ? " linear" : "", mode, rel_rms);
  return ok;
}

}  // namespace

int main() {
  bool ok = true;
  // Around the query-tile widths (16/32/64), the bias extent, tile edges and a
  // wrapped ring.
  for (const Case c :
       {Case{1, 0, 0}, Case{17, 0, 0}, Case{33, 63, 0}, Case{100, 255, 0},
        Case{130, 700, 0}, Case{64, 1024, 0}, Case{33, 200, 512},
        Case{100, 900, 512}, Case{130, 1500, 256}, Case{700, 0, 256, true},
        Case{700, 256, 256, true}, Case{300, 101, 256, true}})
    for (int mode = 0; mode < 3; ++mode)
      ok = Check(c, mode) && ok;
  for (int mode = 0; mode < 3; ++mode)
    ok = Check(Case{17, 0, 0}, mode, false) && ok;
  fw::BiasPrefillInput bad{};
  bad.n_tokens = 1;
  bad.heads = 4;
  bad.kv_heads = 2;
  bad.head_dim = kDim;
  ok = !fw::FlashWmmaPrefillBias(bad, nullptr, nullptr) && ok;
  return ok ? 0 : 1;
}
