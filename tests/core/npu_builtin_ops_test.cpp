// Op-level hardware test of the built-in NPU ops: each op against a host
// reference on random data with the activation statistics that hurt (outlier
// columns, scale far from 1).
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>

#include "src/core/compute/npu/npu_host_attention.hpp"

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
  // L2Norm (host op, the shared unit-norm step of the embedding models)
  {
    OpSpec spec{OpKind::kL2Norm, "l2", {"x"}, {"y"}, {}, {}};
    auto op = lib.Create(spec, Device::kHost);
    Table w;
    OpPrepareContext pc{&rt, &w};
    if (!op || !op->Prepare(spec, pc, &err))
      return 2;
    Store st;
    NpuTensor& x = st.m["x"];
    x.rows = 5;
    x.cols = 1024;
    x.host.resize(x.rows * x.cols);
    for (auto& v : x.host)
      v = nd(rng) * 3.0f + 0.5f;
    const std::vector<float> in = x.host;
    OpRunContext rc{&st, {}};
    if (!op->Run(spec, rc, &err)) {
      std::printf("l2 run: %s\n", err.c_str());
      return 2;
    }
    double worst = 0;
    for (std::size_t r = 0; r < x.rows; ++r) {
      double n2 = 0, d = 0;
      for (std::size_t c = 0; c < x.cols; ++c)
        n2 += double(in[r * x.cols + c]) * in[r * x.cols + c];
      for (std::size_t c = 0; c < x.cols; ++c)
        d = std::max(d, std::fabs(st.m["y"].host[r * x.cols + c] -
                                  in[r * x.cols + c] / std::sqrt(n2)));
      worst = std::max(worst, d);
    }
    std::printf("[ops] l2_norm (host) max abs diff %.2e\n", worst);
    if (worst > 1e-6)
      ++failures;
    // a zero row must be refused
    std::fill(st.m["x"].host.begin(), st.m["x"].host.begin() + 1024, 0.0f);
    if (op->Run(spec, rc, &err)) {
      std::printf("[ops] l2_norm accepted a zero row\n");
      ++failures;
    }
  }
  // GroupNorm (+ fused SiLU), host op shared with the VAE decoder
  for (const bool silu : {false, true}) {
    const std::size_t pos = 300, C = 128, G = 32, cg = C / G;
    Table w;
    w.t["g"].resize(C);
    w.t["b"].resize(C);
    for (std::size_t i = 0; i < C; ++i) {
      w.t["g"][i] = 1.0f + 0.3f * nd(rng);
      w.t["b"][i] = 0.2f * nd(rng);
    }
    OpSpec spec{OpKind::kGroupNorm, "gn", {"x"}, {"y"}, {"g", "b"},
                {{"groups", 32}, {"eps", 1e-6}, {"silu", silu ? 1.0 : 0.0}}};
    auto op = lib.Create(spec, Device::kHost);
    OpPrepareContext pc{&rt, &w};
    if (!op || !op->Prepare(spec, pc, &err))
      return 2;
    Store st;
    NpuTensor& x = st.m["x"];
    x.rows = pos;
    x.cols = C;
    x.host.resize(pos * C);
    for (auto& v : x.host)
      v = nd(rng) * 2.0f + 1.0f;
    const std::vector<float> in = x.host;
    OpRunContext rc{&st, {}};
    if (!op->Run(spec, rc, &err)) {
      std::printf("gn run: %s\n", err.c_str());
      return 2;
    }
    std::vector<float> ref(pos * C);
    for (std::size_t g = 0; g < G; ++g) {
      double m = 0, v = 0;
      for (std::size_t i = 0; i < pos; ++i)
        for (std::size_t k = 0; k < cg; ++k)
          m += in[i * C + g * cg + k];
      m /= double(pos * cg);
      for (std::size_t i = 0; i < pos; ++i)
        for (std::size_t k = 0; k < cg; ++k) {
          const double d = in[i * C + g * cg + k] - m;
          v += d * d;
        }
      v /= double(pos * cg);
      for (std::size_t i = 0; i < pos; ++i)
        for (std::size_t k = 0; k < cg; ++k) {
          const std::size_t ch = g * cg + k;
          double y = (in[i * C + ch] - m) / std::sqrt(v + 1e-6) * w.t["g"][ch] +
                     w.t["b"][ch];
          if (silu)
            y = y / (1.0 + std::exp(-y));
          ref[i * C + ch] = float(y);
        }
    }
    double worst = 0;
    for (std::size_t i = 0; i < ref.size(); ++i)
      worst = std::max(worst, double(std::fabs(ref[i] - st.m["y"].host[i])));
    std::printf("[ops] group_norm silu=%d max abs diff %.2e\n", silu ? 1 : 0, worst);
    if (worst > 1e-4)
      ++failures;
  }
  // Depthwise conv1d: causal + SiLU, centred, strided, with and without bias; C=100 exercises
  // the scalar tail next to the AVX-512 body.
  for (const int mode : {0, 1, 2}) {
    const std::size_t T = 50, C = 100, K = mode == 1 ? 5 : 4;
    const std::size_t stride = mode == 2 ? 2 : 1;
    const bool causal = mode != 1, silu = mode == 0, with_bias = mode != 0;
    Table w;
    w.t["w"].resize(C * K);
    w.t["b"].resize(C);
    for (auto& v : w.t["w"]) v = 0.4f * nd(rng);
    for (auto& v : w.t["b"]) v = 0.1f * nd(rng);
    OpSpec spec{OpKind::kDepthwiseConv1d, "dw", {"x"}, {"y"},
                with_bias ? std::vector<std::string>{"w", "b"} : std::vector<std::string>{"w"},
                {{"k", double(K)}, {"stride", double(stride)}, {"causal", causal ? 1.0 : 0.0},
                 {"silu", silu ? 1.0 : 0.0}}};
    auto op = lib.Create(spec, Device::kHost);
    OpPrepareContext pc{&rt, &w};
    if (!op || !op->Prepare(spec, pc, &err))
      return 2;
    Store st;
    NpuTensor& x = st.m["x"];
    x.rows = T;
    x.cols = C;
    x.host.resize(T * C);
    for (auto& v : x.host)
      v = nd(rng);
    const std::vector<float> in = x.host;
    OpRunContext rc{&st, {}};
    if (!op->Run(spec, rc, &err)) {
      std::printf("dw run: %s\n", err.c_str());
      return 2;
    }
    const long pad = causal ? long(K) - 1 : long(K - 1) / 2;
    const std::size_t To = (T + stride - 1) / stride;
    double worst = st.m["y"].rows == To ? 0 : 1e9;
    for (std::size_t o = 0; o < To && worst < 1e8; ++o)
      for (std::size_t c = 0; c < C; ++c) {
        double a = with_bias ? w.t["b"][c] : 0.0;
        for (std::size_t j = 0; j < K; ++j) {
          const long s = long(o * stride) + long(j) - pad;
          if (s >= 0 && s < long(T))
            a += double(w.t["w"][c * K + j]) * in[std::size_t(s) * C + c];
        }
        if (silu)
          a = a / (1.0 + std::exp(-a));
        worst = std::max(worst, std::fabs(a - st.m["y"].host[o * C + c]));
      }
    std::printf("[ops] depthwise_conv1d mode=%d max abs diff %.2e\n", mode, worst);
    if (worst > 1e-5)
      ++failures;
  }
  // GatedRmsNorm (D3-Lite style: 4 heads x 128, plain weight, silu(z) gate); d=100 hits the scalar tail
  {
    for (const std::size_t d : {std::size_t{128}, std::size_t{100}}) {
      const std::size_t T = 7, H = 4, cols = H * d;
      Table w;
      w.t["w"].resize(d);
      for (auto& v : w.t["w"]) v = 1.0f + 0.2f * nd(rng);
      OpSpec spec{OpKind::kGatedRmsNorm, "grn", {"x", "z"}, {"y"}, {"w"}, {{"eps", 1e-6}}};
      auto op = lib.Create(spec, Device::kHost);
      OpPrepareContext pc{&rt, &w};
      if (!op || !op->Prepare(spec, pc, &err))
        return 2;
      Store st;
      for (const char* nm : {"x", "z"}) {
        NpuTensor& t = st.m[nm];
        t.rows = T;
        t.cols = cols;
        t.host.resize(T * cols);
        for (auto& v : t.host) v = nd(rng) * 1.5f;
      }
      const std::vector<float> xi = st.m["x"].host, zi = st.m["z"].host;
      OpRunContext rc{&st, {}};
      if (!op->Run(spec, rc, &err)) {
        std::printf("grn run: %s\n", err.c_str());
        return 2;
      }
      double worst = 0;
      for (std::size_t t = 0; t < T; ++t)
        for (std::size_t h = 0; h < H; ++h) {
          double ss = 0;
          for (std::size_t j = 0; j < d; ++j) ss += double(xi[t * cols + h * d + j]) * xi[t * cols + h * d + j];
          const double inv = 1.0 / std::sqrt(ss / d + 1e-6);
          for (std::size_t j = 0; j < d; ++j) {
            const double zz = zi[t * cols + h * d + j];
            const double ref = w.t["w"][j] * xi[t * cols + h * d + j] * inv * (zz / (1.0 + std::exp(-zz)));
            worst = std::max(worst, std::fabs(ref - st.m["y"].host[t * cols + h * d + j]));
          }
        }
      std::printf("[ops] gated_rms_norm d=%zu max abs diff %.2e\n", d, worst);
      if (worst > 1e-4)
        ++failures;
    }
  }
  // adaLN modulation (scale+shift, scale only) and gated residual (raw gate, tanh gate); D=100
  {
    const std::size_t T = 9, D = 100;
    Table w;
    OpPrepareContext pc{&rt, &w};
    Store st;
    auto fill = [&](const char* nm, std::size_t r, float sc) {
      NpuTensor& t = st.m[nm];
      t.rows = r;
      t.cols = D;
      t.host.resize(r * D);
      for (auto& v : t.host) v = nd(rng) * sc;
    };
    fill("x", T, 1.0f);
    fill("y", T, 1.0f);
    fill("sc", 1, 0.5f);
    fill("sh", 1, 0.5f);
    fill("g", 1, 1.0f);
    OpRunContext rc{&st, {}};
    auto run = [&](const OpSpec& spec) {
      auto op = lib.Create(spec, Device::kHost);
      return op && op->Prepare(spec, pc, &err) && op->Run(spec, rc, &err);
    };
    double worst = 0;
    if (!run({OpKind::kAdaLnModulate, "m1", {"x", "sc", "sh"}, {"o1"}, {}, {{"mode", 0}}})) return 2;
    if (!run({OpKind::kAdaLnModulate, "m2", {"x", "sc"}, {"o2"}, {}, {{"mode", 0}}})) return 2;
    if (!run({OpKind::kAdaLnModulate, "m3", {"x", "y", "g"}, {"o3"}, {}, {{"mode", 1}, {"tanh", 0}}})) return 2;
    if (!run({OpKind::kAdaLnModulate, "m4", {"x", "y", "g"}, {"o4"}, {}, {{"mode", 1}, {"tanh", 1}}})) return 2;
    for (std::size_t t = 0; t < T; ++t)
      for (std::size_t c = 0; c < D; ++c) {
        const double x = st.m["x"].host[t * D + c], y = st.m["y"].host[t * D + c];
        const double sc = st.m["sc"].host[c], sh = st.m["sh"].host[c], g = st.m["g"].host[c];
        worst = std::max({worst, std::fabs(x * (1 + sc) + sh - st.m["o1"].host[t * D + c]),
                          std::fabs(x * (1 + sc) - st.m["o2"].host[t * D + c]),
                          std::fabs(x + g * y - st.m["o3"].host[t * D + c]),
                          std::fabs(x + std::tanh(g) * y - st.m["o4"].host[t * D + c])});
      }
    std::printf("[ops] adaln_modulate (4 modes) max abs diff %.2e\n", worst);
    if (worst > 1e-5)
      ++failures;
  }
  // GeGLU (tanh and exact) and Snake; sizes not a multiple of 16 hit the scalar tail
  {
    const std::size_t T = 6, C = 1030;
    for (const bool exact : {false, true}) {
      Table w;
      OpPrepareContext pc{&rt, &w};
      OpSpec spec{OpKind::kGeGlu, "gg", {"g", "u"}, {"y"}, {}, {{"exact", exact ? 1.0 : 0.0}}};
      auto op = lib.Create(spec, Device::kHost);
      if (!op || !op->Prepare(spec, pc, &err))
        return 2;
      Store st;
      for (const char* nm : {"g", "u"}) {
        NpuTensor& t = st.m[nm];
        t.rows = T;
        t.cols = C;
        t.host.resize(T * C);
        for (auto& v : t.host) v = nd(rng) * 3.0f;
      }
      OpRunContext rc{&st, {}};
      if (!op->Run(spec, rc, &err))
        return 2;
      double worst = 0;
      for (std::size_t i = 0; i < T * C; ++i) {
        const double x = st.m["g"].host[i];
        const double ge = exact ? 0.5 * x * (1 + std::erf(x / std::sqrt(2.0)))
                                : 0.5 * x * (1 + std::tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)));
        worst = std::max(worst, std::fabs(ge * st.m["u"].host[i] - st.m["y"].host[i]));
      }
      std::printf("[ops] geglu exact=%d max abs diff %.2e\n", exact ? 1 : 0, worst);
      if (worst > 1e-4)
        ++failures;
    }
    const std::size_t SC = 100;
    Table w;
    w.t["a"].resize(SC);
    w.t["b"].resize(SC);
    for (auto& v : w.t["a"]) v = 0.5f * nd(rng);
    for (auto& v : w.t["b"]) v = 0.5f * nd(rng);
    OpSpec spec{OpKind::kSnake, "sn", {"x"}, {"y"}, {"a", "b"}, {}};
    auto op = lib.Create(spec, Device::kHost);
    OpPrepareContext pc{&rt, &w};
    if (!op || !op->Prepare(spec, pc, &err))
      return 2;
    Store st;
    NpuTensor& x = st.m["x"];
    x.rows = 40;
    x.cols = SC;
    x.host.resize(x.rows * SC);
    for (auto& v : x.host) v = nd(rng) * 40.0f;  // large arguments stress the range reduction
    OpRunContext rc{&st, {}};
    if (!op->Run(spec, rc, &err))
      return 2;
    double worst = 0;
    for (std::size_t r = 0; r < x.rows; ++r)
      for (std::size_t c = 0; c < SC; ++c) {
        const double xv = x.host[r * SC + c];
        const double sn = std::sin(xv * std::exp(double(w.t["a"][c])));
        const double ref = xv + sn * sn / (std::exp(double(w.t["b"][c])) + 1e-9);
        worst = std::max(worst, std::fabs(ref - st.m["y"].host[r * SC + c]) / (1.0 + std::fabs(ref)));
      }
    std::printf("[ops] snake max rel diff %.2e\n", worst);
    if (worst > 1e-3)
      ++failures;
  }
  // Attention (16 heads x 64, bidirectional) on resident matrices against the
  // host reference.
  for (const std::size_t n :
       {std::size_t{33}, std::size_t{64}, std::size_t{257}, std::size_t{600},
        std::size_t{1000}, std::size_t{9}}) {
    const std::size_t H = 16, D = 64, cols = H * D;
    OpSpec spec{
        OpKind::kAttention,
        "attn",
        {"q", "k", "v"},
        {"o"},
        {},
        {{"heads", 16}, {"kv_heads", 16}, {"head_dim", 64}, {"causal", 0}}};
    auto op = lib.Create(spec, Device::kNpu);
    Table w;
    OpPrepareContext pc{&rt, &w};
    if (!op || !op->Prepare(spec, pc, &err)) {
      std::printf("[ops] attention prepare: %s\n", err.c_str());
      ++failures;
      continue;
    }
    Store st;
    std::vector<float> qv(n * cols), kv(n * cols), vv(n * cols);
    for (auto* v : {&qv, &kv, &vv})
      for (auto& x : *v)
        x = nd(rng) * (v == &vv ? 1.0f : 2.0f);
    for (const auto& nm :
         {std::pair<const char*, std::vector<float>*>{"q", &qv},
          {"k", &kv},
          {"v", &vv}}) {
      NpuTensor& t = st.m[nm.first];
      t.rows = n;
      t.cols = cols;
      t.host = *nm.second;
      if (!rt.ToDevice(&t, &err))
        return 2;
    }
    OpRunContext rc{&st, {}};
    if (!op->Run(spec, rc, &err)) {
      std::printf("[ops] attention n=%zu run: %s\n", n, err.c_str());
      ++failures;
      continue;
    }
    NpuTensor& o = st.m["o"];
    if (!rt.ToHost(&o, &err))
      return 2;
    std::vector<float> ref(n * cols);
    HostAttentionParams ap;
    ap.n = n;
    ap.heads = H;
    ap.kv_heads = H;
    ap.head_dim = D;
    ap.scale = 1.0f / 8.0f;
    ap.causal = false;
    HostAttention(qv.data(), kv.data(), vv.data(), ap, ref.data());
    const double c = Cos(ref, o.host);
    std::size_t nans = 0, first_bad_row = n;
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t j = 0; j < cols; ++j)
        if (!std::isfinite(o.host[r * cols + j])) {
          ++nans;
          first_bad_row = std::min(first_bad_row, r);
        }
    std::printf(
        "[ops] attention n=%zu cos=%.6f nonfinite=%zu first_bad_row=%zu\n", n,
        c, nans, first_bad_row);
    if (c < 0.998)
      ++failures;
  }
  std::printf(failures == 0 ? "NPU_OPS_PASS\n" : "NPU_OPS_FAIL\n");
  return failures == 0 ? 0 : 1;
}