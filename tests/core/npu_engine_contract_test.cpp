// Contract test of the NPU engine base (no hardware): the shared flow, the
// NPU-only gate, the placement report, and the fact that a model class that
// leaves a required piece out cannot be instantiated.
#include <cmath>
#include <cstdio>
#include <type_traits>

#include "src/core/compute/npu/engine/npu_engine.hpp"

using namespace mbufo::core::npu;
using namespace mbufo::core::npu::engine;

namespace {

int g_failures = 0;
void Check(bool ok, const char* what) {
  std::printf("[engine] %-62s %s\n", what, ok ? "ok" : "FAILED");
  if (!ok)
    ++g_failures;
}

class FakeRuntime final : public INpuRuntime {
public:
  bool ready() const override { return true; }
  std::string_view name() const override { return "fake"; }
  std::uint64_t bytes_allocated() const override { return 0; }
  bool ToDevice(NpuTensor* t, std::string*) override {
    t->where = Device::kNpu;
    return true;
  }
  bool ToHost(NpuTensor* t, std::string*) override {
    t->where = Device::kHost;
    return true;
  }
};

class TableWeights final : public IWeightSource {
public:
  bool Find(std::string_view, WeightView* out) const override {
    out->data = nullptr;
    out->rows = out->cols = 0;
    return true;
  }
};

// One configurable op: it computes with host vectors in this test; `dev` is
// what it claims to be.
class ToyOp final : public INpuOp {
public:
  ToyOp(OpKind k, Device d) : kind_(k), dev_(d) {}
  OpKind kind() const noexcept override { return kind_; }
  Device device() const noexcept override { return dev_; }
  std::string_view package() const noexcept override { return "toy"; }
  bool Prepare(const OpSpec&, OpPrepareContext& ctx, std::string*) override {
    return ctx.runtime != nullptr;
  }
  bool Run(const OpSpec& s, OpRunContext& ctx, std::string* e) override {
    auto in = [&](std::size_t i) { return ctx.tensors->Get(s.in[i]); };
    NpuTensor* out = ctx.tensors->Put(s.out[0]);
    out->where = Device::kHost;
    switch (kind_) {
      case OpKind::kEmbed:
        out->rows = ctx.ids.size();
        out->cols = 2;
        out->host.clear();
        for (auto id : ctx.ids) {
          out->host.push_back(float(id));
          out->host.push_back(1.0f);
        }
        return true;
      case OpKind::kGelu: {
        const NpuTensor* x = in(0);
        if (x == nullptr) {
          *e = "missing input";
          return false;
        }
        out->rows = x->rows;
        out->cols = x->cols;
        out->host = x->host;
        for (auto& v : out->host)
          v = v * 0.5f;
        return true;
      }
      case OpKind::kResidual: {
        const NpuTensor *a = in(0), *b = in(1);
        out->rows = a->rows;
        out->cols = a->cols;
        out->host = a->host;
        for (std::size_t i = 0; i < out->host.size(); ++i)
          out->host[i] += b->host[i];
        return true;
      }
      case OpKind::kPool: {
        const NpuTensor* x = in(0);
        out->rows = 1;
        out->cols = x->cols;
        out->host.assign(x->host.begin(),
                         x->host.begin() + x->cols);  // CLS: row 0
        return true;
      }
      default:
        *e = "unsupported";
        return false;
    }
  }
  void Release() override {}

private:
  OpKind kind_;
  Device dev_;
};

void FillLibrary(NpuOpLibrary* lib, bool gelu_on_npu) {
  for (OpKind k : {OpKind::kEmbed, OpKind::kResidual, OpKind::kPool}) {
    lib->Register(k, Device::kNpu, [k](const OpSpec&) {
      return std::make_unique<ToyOp>(k, Device::kNpu);
    });
  }
  if (gelu_on_npu)
    lib->Register(OpKind::kGelu, Device::kNpu, [](const OpSpec&) {
      return std::make_unique<ToyOp>(OpKind::kGelu, Device::kNpu);
    });
  lib->Register(OpKind::kGelu, Device::kHost, [](const OpSpec&) {
    return std::make_unique<ToyOp>(OpKind::kGelu, Device::kHost);
  });
}

class ToyEncoder final : public NpuEncoderEngine {
public:
  ToyEncoder(INpuRuntime* rt, const NpuOpLibrary* lib, PlacementPolicy p,
             bool bad_program = false, bool bad_warm = false)
      : NpuEncoderEngine(rt, lib, p),
        bad_program_(bad_program),
        bad_warm_(bad_warm) {}
  ModelSpec Describe() const override {
    return {"toy-encoder", EngineFamily::kEncoder, 16};
  }
  bool BuildProgram(ProgramBuilder& b, std::string*) override {
    b.Input("ids");
    b.Add({OpKind::kEmbed, "embed", {"ids"}, {"x"}, {}, {}});
    b.Add(
        {OpKind::kGelu, "gelu", {bad_program_ ? "nope" : "x"}, {"h"}, {}, {}});
    b.Add({OpKind::kResidual, "res", {"x", "h"}, {"y"}, {}, {}});
    b.Add({OpKind::kPool, "pool", {"y"}, {"vec"}, {}, {}});
    b.Output("vec");
    return true;
  }
  const IWeightSource* Weights() const override { return &weights_; }
  bool WarmupInputs(WarmupRequest* r) const override {
    if (bad_warm_)
      return false;
    r->ids = {1, 2};
    return true;
  }
  Pooling PoolingMode() const override { return Pooling::kCls; }
  std::string InputBuffer() const override { return "x"; }
  std::string OutputBuffer() const override { return "vec"; }

private:
  TableWeights weights_;
  bool bad_program_, bad_warm_;
};

// A model that forgets Weights(): it must not be instantiable.
class MissingWeights : public NpuEncoderEngine {
public:
  using NpuEncoderEngine::NpuEncoderEngine;
  ModelSpec Describe() const override { return {}; }
  bool BuildProgram(ProgramBuilder&, std::string*) override { return true; }
  bool WarmupInputs(WarmupRequest*) const override { return true; }
  Pooling PoolingMode() const override { return Pooling::kCls; }
  std::string InputBuffer() const override { return ""; }
  std::string OutputBuffer() const override { return ""; }
};
// A decoder that forgets the on-device sampler.
class MissingSampler : public NpuDecoderEngine {
public:
  using NpuDecoderEngine::NpuDecoderEngine;
  ModelSpec Describe() const override { return {}; }
  bool BuildProgram(ProgramBuilder&, std::string*) override { return true; }
  const IWeightSource* Weights() const override { return nullptr; }
  bool WarmupInputs(WarmupRequest*) const override { return true; }
  KvSpec KvCacheSpec() const override { return {}; }
  bool BuildDecodeStep(ProgramBuilder&, std::string*) override { return true; }
};

static_assert(std::is_abstract_v<MissingWeights>,
              "a model without Weights() must be abstract");
static_assert(std::is_abstract_v<MissingSampler>,
              "a decoder without a sampler must be abstract");
static_assert(!std::is_abstract_v<ToyEncoder>,
              "a complete model must be concrete");
static_assert(std::is_base_of_v<INpuServable, ToyEncoder>,
              "engines keep the servable lifecycle");

}  // namespace

int main() {
  FakeRuntime rt;
  NpuLoadArgs args;

  {  // 1. everything on the NPU
    NpuOpLibrary lib;
    FillLibrary(&lib, true);
    ToyEncoder e(&rt, &lib, PlacementPolicy::kNpuOnly);
    std::string err;
    Check(e.Load(args, &err),
          "NPU-only engine with all-NPU ops loads and warms");
    Check(e.Ready() && e.Status().warmed, "state is Ready and warmed");
    std::vector<float> v;
    Check(e.Encode(std::vector<std::uint32_t>{3, 4}, &v, &err),
          "Encode runs the program");
    // x = [[3,1],[4,1]]; h = x*0.5; y = x + h = 1.5x; CLS row = [4.5, 1.5]
    Check(v.size() == 2 && std::fabs(v[0] - 4.5f) < 1e-6f &&
              std::fabs(v[1] - 1.5f) < 1e-6f,
          "result is correct");
    Check(e.placement().AllOnNpu() && e.placement().CountOn(Device::kHost) == 0,
          "placement report: all ops on the NPU");
    {
      const auto entries = e.placement().Entries();
      std::size_t ops = 0, outputs = 0;
      bool gelu_counted = false;
      for (const auto& x : entries) {
        ops += x.kind != "output" ? 1 : 0;
        outputs += x.kind == "output" ? 1 : 0;
        gelu_counted = gelu_counted || (x.op == "gelu" && x.calls == 1);
      }
      Check(ops == 4 && outputs == 1 && gelu_counted,
            "placement report: four ops, the output boundary, counts the run "
            "not the warm-up");
    }
    Check(!e.Encode(std::vector<std::uint32_t>(17, 1), &v, &err),
          "too many tokens is rejected");
    e.Unload();
    Check(!e.Ready() && e.placement().Entries().empty(),
          "Unload releases the program and the report");
    Check(e.Load(args, &err) && e.Ready(), "the engine can be loaded again");
  }
  {  // 2. an op with no NPU implementation: NPU-only refuses, AllowHost reports
     // it
    NpuOpLibrary lib;
    FillLibrary(&lib, false);
    ToyEncoder strict(&rt, &lib, PlacementPolicy::kNpuOnly);
    std::string err;
    Check(!strict.Load(args, &err) && err.find("gelu") != std::string::npos &&
              err.find("NPU-only") != std::string::npos,
          "NPU-only refuses a program with a host-only op and names it");
    Check(!strict.Ready() && strict.Status().state == NpuServableState::kFailed,
          "the failed load leaves the engine Failed");
    ToyEncoder loose(&rt, &lib, PlacementPolicy::kAllowHost);
    Check(loose.Load(args, &err), "kAllowHost loads it");
    {
      std::size_t host_ops = 0, transfers = 0;
      for (const auto& x : loose.placement().Entries()) {
        host_ops += (x.device == Device::kHost && x.kind == "gelu") ? 1 : 0;
        transfers += x.kind == "transfer" ? 1 : 0;
      }
      Check(!loose.placement().AllOnNpu() && host_ops == 1 && transfers == 3,
            "the report shows the host op and the three CPU transfers around it");
    }
  }
  {  // 3. malformed program, failing warm-up
    NpuOpLibrary lib;
    FillLibrary(&lib, true);
    std::string err;
    ToyEncoder bad(&rt, &lib, PlacementPolicy::kNpuOnly, /*bad_program=*/true);
    Check(!bad.Load(args, &err) &&
              err.find("undefined buffer") != std::string::npos,
          "a program reading an undefined buffer fails at load");
    ToyEncoder nowarm(&rt, &lib, PlacementPolicy::kNpuOnly, false,
                      /*bad_warm=*/true);
    Check(!nowarm.Load(args, &err),
          "a model without a warm-up input cannot become Ready");
  }
  {  // 4. registry
    NpuOpLibrary lib;
    lib.Register(OpKind::kGelu, Device::kNpu, [](const OpSpec&) {
      return std::make_unique<ToyOp>(OpKind::kGelu, Device::kNpu);
    });
    bool threw = false;
    try {
      lib.Register(OpKind::kGelu, Device::kNpu, [](const OpSpec&) {
        return std::make_unique<ToyOp>(OpKind::kGelu, Device::kNpu);
      });
    } catch (const std::logic_error&) {
      threw = true;
    }
    Check(threw, "registering the same op twice is an error");
  }
  std::puts(g_failures == 0 ? "ENGINE_CONTRACT_PASS" : "ENGINE_CONTRACT_FAIL");
  return g_failures == 0 ? 0 : 1;
}