// The XRT projection backend against a plain matmul: a multi-member group, a
// single-member group (its output needs both scales too) and a group that
// shares another group's packed weights, plus the errors ShareGroup reports.
#include "src/core/compute/npu/fusion_xrt_backend.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include "src/core/compute/npu/fusion_expert_offload.hpp"

namespace {

using mbufo::core::GgmlType;
using mbufo::core::engine::FusionSpec;
using mbufo::core::engine::FusionTicket;
using mbufo::core::engine::ValidateFusionSpec;
namespace npu = mbufo::core::npu;

int failures = 0;

void Check(bool ok, const std::string& what) {
  if (ok)
    return;
  ++failures;
  std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

void TestSpecValidation() {
  FusionSpec spec;
  Check(!ValidateFusionSpec(spec).ok(), "empty spec must be rejected");
  spec.kernel_family = "family";
  spec.groups.push_back(
      {.name = "g", .k = 256, .total_n = 64, .member_count = 4, .layers = 1});
  Check(ValidateFusionSpec(spec).ok(), "packed group must be accepted");
  spec.groups[0].packed_3bo = false;
  Check(!ValidateFusionSpec(spec).ok(), "unpacked group exceeds six buffers");
}

constexpr std::uint32_t kTokens = 2048, kBatch = 64;
constexpr std::uint32_t kHidden = 2304, kQ = 3072, kKv = 1024;

std::vector<float> Random(std::size_t n, float scale, std::uint32_t seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> dist(0.0F, scale);
  std::vector<float> v(n);
  for (auto& x : v)
    x = dist(rng);
  return v;
}

struct Projection {
  std::uint32_t cols;
  std::vector<float> weights;  // [cols, k]
};

npu::FusionGroupDesc Group(const char* name, std::uint32_t k,
                           const std::vector<const Projection*>& members) {
  npu::FusionGroupDesc d;
  std::uint32_t n = 0;
  for (const auto* m : members) {
    n += m->cols;
    d.members.push_back({m->cols, GgmlType::kF32});
  }
  d.shape = {.name = name,
             .tokens = kTokens,
             .k = k,
             .total_n = n,
             .member_count = static_cast<std::uint32_t>(members.size()),
             .layers = 1};
  d.input_is_f16 = true;
  return d;
}

std::vector<std::vector<float>> Run(
    mbufo::core::engine::IFusionPrefillBackend& backend, std::uint32_t group,
    std::uint32_t k, const std::vector<float>& x,
    const std::vector<const Projection*>& members, hipStream_t stream) {
  std::vector<__half> half(x.size());
  for (std::size_t i = 0; i < x.size(); ++i)
    half[i] = __float2half(x[i]);
  void* d_x = nullptr;
  Check(hipMalloc(&d_x, half.size() * sizeof(__half)) == hipSuccess, "alloc");
  Check(hipMemcpy(d_x, half.data(), half.size() * sizeof(__half),
                  hipMemcpyHostToDevice) == hipSuccess,
        "upload");
  std::vector<float*> outs(members.size(), nullptr);
  for (std::size_t m = 0; m < members.size(); ++m)
    Check(hipMalloc(&outs[m], sizeof(float) * kBatch * members[m]->cols) ==
              hipSuccess,
          "alloc");
  FusionTicket ticket;
  std::string error;
  Check(x.size() == std::size_t{kBatch} * k &&
            backend.SubmitGroupAsync(group, 0, d_x, outs, kBatch, stream,
                                     &ticket, &error) &&
            backend.DrainGroup(ticket, &error),
        "run group: " + error);
  std::vector<std::vector<float>> result;
  for (std::size_t m = 0; m < members.size(); ++m) {
    result.emplace_back(std::size_t{kBatch} * members[m]->cols);
    Check(hipMemcpyWithStream(result[m].data(), outs[m],
                              result[m].size() * sizeof(float),
                              hipMemcpyDeviceToHost, stream) == hipSuccess,
          "download");
    (void)hipFree(outs[m]);
  }
  (void)hipFree(d_x);
  return result;
}

// Relative error of the whole matrix, so a missing scale cannot pass.
void CheckMatmul(const std::vector<float>& got, const std::vector<float>& x,
                 const Projection& p, std::uint32_t k, const char* name) {
  double err = 0.0, ref = 0.0;
  for (std::uint32_t t = 0; t < kBatch; ++t) {
    for (std::uint32_t c = 0; c < p.cols; ++c) {
      double sum = 0.0;
      for (std::uint32_t i = 0; i < k; ++i)
        sum += static_cast<double>(x[std::size_t{t} * k + i]) *
               p.weights[std::size_t{c} * k + i];
      const double d = got[std::size_t{t} * p.cols + c] - sum;
      err += d * d;
      ref += sum * sum;
    }
  }
  const double rel = std::sqrt(err / ref);
  std::printf("%s relative error %.4f\n", name, rel);
  Check(rel < 0.03, std::string(name) + " differs from the matmul");
}

void TestBackend() {
  const Projection wk{kKv, Random(std::size_t{kKv} * kHidden, 0.03F, 1)};
  const Projection wv{kKv, Random(std::size_t{kKv} * kHidden, 0.05F, 2)};
  const Projection wq{kQ, Random(std::size_t{kQ} * kHidden, 0.02F, 3)};
  const Projection gate{kQ, Random(std::size_t{kQ} * kHidden, 0.04F, 4)};
  const Projection wo{kHidden, Random(std::size_t{kHidden} * kQ, 0.03F, 5)};
  const std::vector<const Projection*> all{&wk, &wv, &wq, &gate};
  const std::vector<const Projection*> tail{&wq, &gate};
  const std::vector<const Projection*> single{&wo};
  const npu::FusionGroupDesc groups[] = {Group("qkv_gate", kHidden, all),
                                         Group("attn_o", kQ, single),
                                         Group("q_gate", kHidden, tail)};
  std::string error;
  auto backend = npu::CreateXrt3BoFusionBackend("test", groups, &error);
  if (backend == nullptr) {
    Check(false, "create: " + error);
    return;
  }
  Check(!backend->ShareGroup(2, 0, 0, 2, &error),
        "sharing unpacked weights must fail");
  const void* all_w[] = {wk.weights.data(), wv.weights.data(),
                         wq.weights.data(), gate.weights.data()};
  const void* o_w[] = {wo.weights.data()};
  Check(backend->PackGroup(0, 0, all_w, &error), "pack qkv_gate: " + error);
  Check(backend->PackGroup(1, 0, o_w, &error), "pack attn_o: " + error);
  Check(!backend->ShareGroup(2, 0, 0, 1, &error),
        "sharing members that do not match must fail");
  const auto before = backend->ResidentBytes();
  Check(backend->ShareGroup(2, 0, 0, 2, &error), "share: " + error);
  Check(backend->ResidentBytes() - before < (1U << 20),
        "shared weights must not be stored again");

  hipStream_t stream = nullptr;
  Check(hipStreamCreate(&stream) == hipSuccess, "stream");
  const auto x = Random(std::size_t{kBatch} * kHidden, 1.0F, 6);
  const auto x_o = Random(std::size_t{kBatch} * kQ, 1.0F, 7);
  const auto y = Run(*backend, 0, kHidden, x, all, stream);
  const char* names[] = {"k", "v", "q", "gate"};
  for (std::size_t m = 0; m < all.size(); ++m)
    CheckMatmul(y[m], x, *all[m], kHidden, names[m]);
  CheckMatmul(Run(*backend, 1, kQ, x_o, single, stream)[0], x_o, wo, kQ, "o");
  const auto shared = Run(*backend, 2, kHidden, x, tail, stream);
  Check(shared[0] == y[2] && shared[1] == y[3],
        "shared group must repeat its owner's outputs exactly");
  (void)hipStreamDestroy(stream);
}

// The NPU takes the hottest experts, and more of them beside other GPU work.
void TestSplitExperts() {
  std::vector<std::uint32_t> counts(128);
  for (std::size_t e = 0; e < counts.size(); ++e)
    counts[e] = static_cast<std::uint32_t>(600U - 4U * e);
  constexpr std::uint32_t kStaging = 65536;
  constexpr std::uint32_t kSlots = 128;
  const auto alone = npu::SplitExperts(counts.data(), 128, kStaging, kSlots);
  const auto beside =
      npu::SplitExperts(counts.data(), 128, kStaging, kSlots, 50.0);
  Check(!alone.runs.empty() && beside.runs.size() > alone.runs.size(),
        "other GPU work must move more experts to the NPU");
  Check(npu::SplitExperts(counts.data(), 128, kStaging, 24, 50.0).runs.size() <=
            24,
        "the weight slots limit the NPU's experts");
  for (const auto& run : beside.runs) {
    Check(run.rows == counts[run.expert] && beside.gpu_counts[run.expert] == 0,
          "an expert must run on one device as a whole");
  }
  const auto again =
      npu::SplitExperts(counts.data(), 128, kStaging, kSlots, 50.0);
  Check(again.gpu_counts == beside.gpu_counts, "a split must repeat exactly");
}

}  // namespace

int main() {
  TestSpecValidation();
  TestSplitExperts();
  if (!std::filesystem::exists(npu::DefaultFusionKernelsDir())) {
    std::printf("SKIP: no Fusion kernel assets\n");
    return failures == 0 ? 77 : 1;
  }
  TestBackend();
  std::printf(failures == 0 ? "PASS\n" : "%d failure(s)\n", failures);
  return failures == 0 ? 0 : 1;
}
