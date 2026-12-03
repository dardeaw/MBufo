// Op-level hardware test of the built-in NPU ops: each op against a host
// reference on random data with the activation statistics that hurt (outlier
// columns, scale far from 1).
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"

#include <cmath>
#include <cstdio>
#include <map>
#include <random>

using namespace mbufo::core::npu;
using namespace mbufo::core::npu::engine;

namespace {
class Store final : public ITensorStore {
public:
  NpuTensor* Get(const std::string& n) override {
    const auto it = m.find(n);
    return it == m.end() ? nullptr : &it->second;
  }
  NpuTensor* Put(const std::string& n) override { return &m[n]; }
  std::map<std::string, NpuTensor> m;
};
class Table final : public IWeightSource {
public:
  bool Find(std::string_view n, WeightView* o) const override {
    const auto it = t.find(std::string(n));
    if (it == t.end())
      return false;
    o->data = it->second.data();
    o->rows = 1;
    o->cols = it->second.size();
    return true;
  }
  std::map<std::string, std::vector<float>> t;
};
double Cos(const std::vector<float>& a, const std::vector<float>& b) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < a.size(); ++i)
    ab += double(a[i]) * b[i], aa += double(a[i]) * a[i],
        bb += double(b[i]) * b[i];
  return ab / std::sqrt(aa * bb);
}
}  // namespace

int main() {
  std::string err;
  HrxNpuRuntime rt;
  if (!rt.Init(&err)) {
    std::printf("runtime: %s\n", err.c_str());
    return 2;
  }
  NpuOpLibrary lib;
  RegisterBuiltinOps(&lib);
  std::mt19937 rng(5);
  std::normal_distribution<float> nd(0, 1);
  int failures = 0;

  // LayerNorm with scale/shift, plain and with outlier columns
  for (const bool outliers : {false, true}) {
    const std::size_t rows = 40, cols = 1024;
    Table w;
    w.t["g"].resize(cols);
    w.t["b"].resize(cols);
    for (std::size_t i = 0; i < cols; ++i) {
      w.t["g"][i] = 1.0f + 0.3f * nd(rng);
      w.t["b"][i] = 0.2f * nd(rng);
    }
    OpSpec spec{OpKind::kLayerNorm, "ln",           {"x"}, {"y"},
                {"g", "b"},         {{"eps", 1e-5}}};
    auto op = lib.Create(spec, Device::kNpu);
    OpPrepareContext pc{&rt, &w};
    if (!op || !op->Prepare(spec, pc, &err)) {
      std::printf("prepare: %s\n", err.c_str());
      return 2;
    }
    Store st;
    NpuTensor& x = st.m["x"];
    x.rows = rows;
    x.cols = cols;
    x.host.resize(rows * cols);
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < cols; ++c)
        x.host[r * cols + c] =
            nd(rng) * 0.5f + (outliers && (c == 7 || c == 500) ? 60.0f : 0.0f);
    std::vector<float> in = x.host;
    if (!rt.ToDevice(&x, &err))
      return 2;
    OpRunContext rc{&st, {}};
    if (!op->Run(spec, rc, &err)) {
      std::printf("run: %s\n", err.c_str());
      return 2;
    }
    NpuTensor& y = st.m["y"];
    if (!rt.ToHost(&y, &err))
      return 2;
    std::vector<float> ref(rows * cols);
    for (std::size_t r = 0; r < rows; ++r) {
      double m = 0, v = 0;
      for (std::size_t c = 0; c < cols; ++c)
        m += in[r * cols + c];
      m /= cols;
      for (std::size_t c = 0; c < cols; ++c)
        v += (in[r * cols + c] - m) * (in[r * cols + c] - m);
      v /= cols;
      for (std::size_t c = 0; c < cols; ++c)
        ref[r * cols + c] =
            float((in[r * cols + c] - m) / std::sqrt(v + 1e-5) * w.t["g"][c] +
                  w.t["b"][c]);
    }
    const double c = Cos(ref, y.host);
    std::printf("[ops] layer_norm outliers=%d cos=%.6f\n", outliers ? 1 : 0, c);
    if (c < 0.999)
      ++failures;
  }
  std::printf(failures == 0 ? "NPU_OPS_PASS\n" : "NPU_OPS_FAIL\n");
  return failures == 0 ? 0 : 1;
}