// Decode attention over blocked KV must give the bits of the same attention
// over the F16 planes DequantizeKvRows expands, for every block layout.

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <random>
#include <vector>

#include "src/core/compute/attention/blocked_kv.hpp"
#include "src/models/nemochonk/hip/nemochonk_kernels.hpp"

namespace {

namespace blocked = mbufo::core::compute::blocked_kv;
namespace hipk = mbufo::models::nemochonk::hipk;

constexpr int kDim = 256, kHeads = 16, kTopK = 2048, kSplits = 32;
int failures = 0;

void Check(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::cerr << "FAIL: " << what << ": " << hipGetErrorString(e) << '\n';
    std::exit(1);
  }
}

template<typename T>
T* Device(std::size_t n, const std::vector<T>* host = nullptr) {
  void* p = nullptr;
  Check(hipMalloc(&p, n * sizeof(T)), "alloc");
  if (host != nullptr)
    Check(hipMemcpy(p, host->data(), n * sizeof(T), hipMemcpyHostToDevice),
          "upload");
  return static_cast<T*>(p);
}

void Run(hipStream_t s, int keys, int rows, bool sparse, std::uint32_t kb,
         std::uint32_t vb) {
  std::mt19937 rng(keys * 31 + rows);
  std::normal_distribution<float> gauss(0.0F, 1.0F);
  const auto random = [&](std::size_t n) {
    std::vector<float> v(n);
    for (float& x : v)
      x = gauss(rng);
    return v;
  };
  const std::size_t plane = static_cast<std::size_t>(keys) * kDim;
  const auto k_host = random(plane), v_host = random(plane);
  const auto q_host = random(static_cast<std::size_t>(rows) * kHeads * kDim);
  const int pos0 = keys - rows;
  std::vector<std::int32_t> sel(static_cast<std::size_t>(rows) * kTopK);
  std::vector<std::int32_t> count(rows, kTopK);
  for (int t = 0; t < rows; ++t)
    for (int j = 0; j < kTopK; ++j)
      sel[static_cast<std::size_t>(t) * kTopK + j] = static_cast<std::int32_t>(
          static_cast<std::int64_t>(j) * (pos0 + t + 1) / kTopK);

  float* kf = Device(plane, &k_host);
  float* vf = Device(plane, &v_host);
  float* q = Device(q_host.size(), &q_host);
  auto* d_sel = Device(sel.size(), &sel);
  auto* d_count = Device(count.size(), &count);
  const std::vector<std::uint32_t> zero(1, 0U);
  auto* d_pos = Device(1, &zero);
  auto* kq = Device<std::uint8_t>(static_cast<std::size_t>(keys) * 8 * kb);
  auto* vq = Device<std::uint8_t>(static_cast<std::size_t>(keys) * 8 * vb);
  auto* ks = Device<__half>(plane);
  auto* vs = Device<__half>(plane);
  const std::size_t out_n = q_host.size();
  float* out = Device<float>(out_n);
  float* part = Device<float>(static_cast<std::size_t>(kSplits) * rows *
                              kHeads * (kDim + 2));
  const auto store = [&](const float* src, std::uint8_t* dst,
                         std::uint32_t bb) {
    blocked::QuantizeKvRows(src, kDim, kDim, dst, kDim, 1, kDim, keys,
                            blocked::KvCodec::kQ8, bb == 18 ? 7.0F : 127.0F, bb,
                            d_pos, s);
  };
  store(kf, kq, kb);
  store(vf, vq, vb);
  Check(hipStreamSynchronize(s), "store");

  const std::int32_t* use_sel = sparse ? d_sel : nullptr;
  const std::int32_t* use_count = sparse ? d_count : nullptr;
  std::vector<float> want(out_n), got(out_n);
  const auto timed = [&](auto&& body, std::vector<float>* host) {
    body();  // warm up
    Check(hipStreamSynchronize(s), "warm up");
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kReps = 5;
    for (int i = 0; i < kReps; ++i)
      body();
    Check(hipStreamSynchronize(s), "run");
    const std::chrono::duration<double, std::micro> us =
        std::chrono::steady_clock::now() - t0;
    Check(hipMemcpy(host->data(), out, out_n * sizeof(float),
                    hipMemcpyDeviceToHost),
          "download");
    return us.count() / kReps;
  };
  const double staged = timed(
      [&] {
        (void)blocked::DequantizeKvRows(kq, ks, vq, vs, keys, kDim, kb, vb,
                                        blocked::KvCodec::kQ8, s);
        hipk::Attention(s, q, kHeads * kDim, ks, vs, pos0, rows, use_sel,
                        use_count, kTopK, out, kHeads * kDim, part);
      },
      &want);
  const double direct = timed(
      [&] {
        hipk::Attention(s, q, kHeads * kDim, kq, vq, pos0, rows, use_sel,
                        use_count, kTopK, out, kHeads * kDim, part,
                        static_cast<int>(kb), static_cast<int>(vb));
      },
      &got);
  const bool same =
      std::memcmp(want.data(), got.data(), out_n * sizeof(float)) == 0;
  failures += same ? 0 : 1;
  std::cout << (same ? "ok   " : "FAIL ") << "keys=" << keys << " rows=" << rows
            << " sparse=" << sparse << " kb=" << kb << " vb=" << vb
            << " staged_us=" << staged << " direct_us=" << direct << '\n';
  for (void* p :
       {static_cast<void*>(kf), static_cast<void*>(vf), static_cast<void*>(q),
        static_cast<void*>(d_sel), static_cast<void*>(d_count),
        static_cast<void*>(d_pos), static_cast<void*>(kq),
        static_cast<void*>(vq), static_cast<void*>(ks), static_cast<void*>(vs),
        static_cast<void*>(out), static_cast<void*>(part)})
    Check(hipFree(p), "free");
}

}  // namespace

int main() {
  hipStream_t s = nullptr;
  Check(hipStreamCreate(&s), "stream");
  for (const std::uint32_t kb : {34U, 18U})
    for (const std::uint32_t vb : {34U, 18U})
      for (const int rows : {1, 4}) {
        Run(s, 300, rows, false, kb, vb);
        Run(s, 2048, rows, false, kb, vb);
        Run(s, 5001, rows, true, kb, vb);
      }
  for (const int keys : {30000, 125000})
    Run(s, keys, 4, true, 34, 34);
  Check(hipStreamDestroy(s), "stream destroy");
  return failures == 0 ? 0 : 1;
}
