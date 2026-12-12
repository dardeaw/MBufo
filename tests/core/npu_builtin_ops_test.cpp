// Op-level hardware test of the built-in NPU ops: each op against a host
// reference on random data with the activation statistics that hurt (outlier
// columns, scale far from 1).
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"

#include <algorithm>
#include <chrono>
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
  // Conv2d / transposed conv / upsample / concat with every convolution geometry of PP-OCRv5 server (det + rec):
  // 1x1, 3x3 (s1, s2), 5x5, 7x7, 9x9, 1xk and kx1, 2x2 SAME, depthwise 5x5 and 3x3 with stride (2,1) / (1,2).
  // Host conv against a direct reference; the NPU conv (plain, pixel-grouped, NPU+host split) against the reference.
  {
    struct C { std::size_t h, w, cin, cout, kh, kw, sh, sw, mode, groups; };
    for (const C c : {C{24, 40, 16, 48, 3, 3, 1, 1, 0, 1}, C{31, 17, 8, 32, 3, 3, 2, 2, 0, 1}, C{20, 20, 64, 32, 1, 1, 1, 1, 0, 1},
                      C{18, 30, 8, 16, 7, 1, 1, 1, 0, 1}, C{18, 30, 8, 16, 1, 7, 1, 1, 0, 1}, C{16, 24, 8, 8, 9, 9, 1, 1, 0, 1},
                      C{17, 23, 6, 12, 5, 5, 1, 1, 0, 1}, C{9, 33, 32, 24, 1, 3, 1, 1, 0, 1}, C{15, 21, 12, 10, 2, 2, 1, 1, 1, 1},
                      C{14, 22, 32, 32, 5, 5, 1, 1, 0, 32}, C{16, 25, 48, 48, 3, 3, 2, 1, 0, 48}, C{17, 24, 16, 16, 3, 3, 1, 2, 0, 16}}) {
      Table w;
      const std::size_t cg = c.cin / c.groups, K = cg * c.kh * c.kw;
      w.t["w"].resize(c.cout * K);
      w.t["b"].resize(c.cout);
      for (auto& v : w.t["w"]) v = nd(rng) / std::sqrt(float(K));
      for (auto& v : w.t["b"]) v = 0.1f * nd(rng);
      std::vector<float> x(c.h * c.w * c.cin);
      for (auto& v : x) v = nd(rng);
      const std::size_t ph = c.kh / 2, pw = c.kw / 2;
      std::size_t pt = ph, pl = pw, pb_ = ph, pr = pw;
      if (c.mode == 1) {  // SAME: total padding k - 1 (stride 1), the odd pixel at the bottom / right
        pt = (c.kh - 1) / 2; pb_ = c.kh - 1 - pt; pl = (c.kw - 1) / 2; pr = c.kw - 1 - pl;
      }
      const std::size_t Ho = (c.h + pt + pb_ - c.kh) / c.sh + 1, Wo = (c.w + pl + pr - c.kw) / c.sw + 1;
      std::vector<float> ref(Ho * Wo * c.cout);
      for (std::size_t oy = 0; oy < Ho; ++oy)
        for (std::size_t ox = 0; ox < Wo; ++ox)
          for (std::size_t co = 0; co < c.cout; ++co) {
            double acc = w.t["b"][co];
            const std::size_t ci0 = c.groups > 1 ? co : 0;  // depthwise: output channel co reads input channel co
            for (std::size_t ky = 0; ky < c.kh; ++ky)
              for (std::size_t kx = 0; kx < c.kw; ++kx) {
                const long yy = long(oy * c.sh + ky) - long(pt), xx = long(ox * c.sw + kx) - long(pl);
                if (yy < 0 || xx < 0 || yy >= long(c.h) || xx >= long(c.w)) continue;
                for (std::size_t ci = 0; ci < cg; ++ci)
                  acc += double(x[(yy * c.w + xx) * c.cin + ci0 + ci]) * w.t["w"][(co * cg + ci) * c.kh * c.kw + ky * c.kw + kx];
              }
            ref[(oy * Wo + ox) * c.cout + co] = float(acc);
          }
      struct Variant { const char* name; Device dev; double group, share; };
      for (const Variant v : {Variant{"host", Device::kHost, 1, 0}, Variant{"npu", Device::kNpu, 1, 0},
                              Variant{"npu g4", Device::kNpu, 4, 0}, Variant{"npu+host", Device::kNpu, 2, 0.5}}) {
        if (c.groups > 1 && v.dev == Device::kNpu) continue;  // depthwise has no NPU form (declined by the library)
        OpSpec spec{OpKind::kConv, "cv", {"x"}, {"y"}, {"w", "b"},
                    {{"h", double(c.h)}, {"w", double(c.w)}, {"kh", double(c.kh)}, {"kw", double(c.kw)}, {"stride_h", double(c.sh)},
                     {"stride_w", double(c.sw)}, {"cin", double(c.cin)}, {"cout", double(c.cout)}, {"groups", double(c.groups)},
                     {"pad_mode", double(c.mode)}, {"group", v.group}, {"npu_share", v.share}}};
        auto op = lib.Create(spec, v.dev);
        OpPrepareContext pc{&rt, &w};
        if (!op || !op->Prepare(spec, pc, &err)) { std::printf("[ops] conv %s prepare: %s\n", v.name, err.c_str()); return 2; }
        Store st;
        NpuTensor& in = st.m["x"];
        in.rows = c.h * c.w; in.cols = c.cin; in.host = x;
        OpRunContext rc{&st, {}};
        if (!op->Run(spec, rc, &err)) { std::printf("[ops] conv %s run: %s\n", v.name, err.c_str()); return 2; }
        const double cs = Cos(st.m["y"].host, ref);
        std::printf("[ops] conv %-8s %zux%zu %zu->%zu k%zux%zu s%zux%zu%s g%zu cos %.6f\n", v.name, c.h, c.w, c.cin, c.cout, c.kh, c.kw, c.sh, c.sw,
                    c.mode ? " SAME" : "", c.groups, cs);
        if (cs < (v.dev == Device::kHost ? 0.999999 : 0.9995) || st.m["y"].rows != Ho * Wo) ++failures;
      }
    }
    // transposed conv 2x2 stride 2 (DB head up-sampling): reference y[2y+i, 2x+j, co] = b[co] + sum_ci x[y,x,ci] * W[ci,co,i,j]
    {
      const std::size_t h = 7, wd = 9, cin = 12, cout = 5, k = 2;
      Table w;
      w.t["w"].resize(cin * cout * k * k); w.t["b"].resize(cout);
      for (auto& v : w.t["w"]) v = nd(rng) * 0.3f;
      for (auto& v : w.t["b"]) v = nd(rng) * 0.1f;
      std::vector<float> x(h * wd * cin);
      for (auto& v : x) v = nd(rng);
      std::vector<float> ref(h * k * wd * k * cout);
      for (std::size_t yy = 0; yy < h * k; ++yy)
        for (std::size_t xx = 0; xx < wd * k; ++xx)
          for (std::size_t co = 0; co < cout; ++co) {
            double acc = w.t["b"][co];
            for (std::size_t ci = 0; ci < cin; ++ci)
              acc += double(x[((yy / k) * wd + xx / k) * cin + ci]) * w.t["w"][((ci * cout + co) * k + yy % k) * k + xx % k];
            ref[(yy * wd * k + xx) * cout + co] = float(acc);
          }
      OpSpec spec{OpKind::kConvTranspose, "ct", {"x"}, {"y"}, {"w", "b"},
                  {{"h", double(h)}, {"w", double(wd)}, {"cin", double(cin)}, {"cout", double(cout)}, {"k", 2}, {"stride", 2}}};
      auto op = lib.Create(spec, Device::kHost);
      OpPrepareContext pc{&rt, &w};
      if (!op || !op->Prepare(spec, pc, &err)) { std::printf("[ops] conv_transpose prepare: %s\n", err.c_str()); return 2; }
      Store st;
      st.m["x"].rows = h * wd; st.m["x"].cols = cin; st.m["x"].host = x;
      OpRunContext rc{&st, {}};
      if (!op->Run(spec, rc, &err)) { std::printf("[ops] conv_transpose run: %s\n", err.c_str()); return 2; }
      const double cs = Cos(st.m["y"].host, ref);
      std::printf("[ops] conv_transpose 2x2 s2 %zux%zu %zu->%zu cos %.6f\n", h, wd, cin, cout, cs);
      if (cs < 0.99999 || st.m["y"].rows != h * k * wd * k) ++failures;
    }
    // max pool (stem: k2 s1 SAME; k2 s2 explicit odd size, ceil), affine, scale, relu / swish / sigmoid
    {
      struct P { std::size_t h, w, c, k, s, mode, ceil_mode; };
      for (const P pp : {P{13, 17, 6, 2, 1, 1, 1}, P{13, 17, 6, 2, 2, 0, 0}, P{12, 18, 4, 3, 2, 1, 1}}) {
        Table w;
        std::vector<float> x(pp.h * pp.w * pp.c);
        for (auto& v : x) v = nd(rng);
        std::size_t oh, ow, pt = 0, pl = 0;
        if (pp.mode) {
          oh = (pp.h + pp.s - 1) / pp.s; ow = (pp.w + pp.s - 1) / pp.s;
          pt = (((oh - 1) * pp.s + pp.k > pp.h) ? (oh - 1) * pp.s + pp.k - pp.h : 0) / 2;
          pl = (((ow - 1) * pp.s + pp.k > pp.w) ? (ow - 1) * pp.s + pp.k - pp.w : 0) / 2;
        } else { oh = (pp.h - pp.k) / pp.s + 1; ow = (pp.w - pp.k) / pp.s + 1; }
        std::vector<float> ref(oh * ow * pp.c, -1e30F);
        for (std::size_t oy = 0; oy < oh; ++oy) for (std::size_t ox = 0; ox < ow; ++ox)
          for (std::size_t ky = 0; ky < pp.k; ++ky) for (std::size_t kx = 0; kx < pp.k; ++kx) {
            const long yy = long(oy * pp.s + ky) - long(pt), xx = long(ox * pp.s + kx) - long(pl);
            if (yy < 0 || xx < 0 || yy >= long(pp.h) || xx >= long(pp.w)) continue;
            for (std::size_t c = 0; c < pp.c; ++c)
              ref[(oy * ow + ox) * pp.c + c] = std::max(ref[(oy * ow + ox) * pp.c + c], x[(yy * pp.w + xx) * pp.c + c]);
          }
        OpSpec spec{OpKind::kMaxPool2d, "mp", {"x"}, {"y"}, {},
                    {{"h", double(pp.h)}, {"w", double(pp.w)}, {"k", double(pp.k)}, {"stride", double(pp.s)}, {"pad_mode", double(pp.mode)}, {"ceil_mode", double(pp.ceil_mode)}}};
        auto op = lib.Create(spec, Device::kHost);
        OpPrepareContext pc{&rt, &w};
        if (!op || !op->Prepare(spec, pc, &err)) { std::printf("[ops] maxpool prepare: %s\n", err.c_str()); return 2; }
        Store st; st.m["x"].rows = pp.h * pp.w; st.m["x"].cols = pp.c; st.m["x"].host = x;
        OpRunContext rc{&st, {}};
        if (!op->Run(spec, rc, &err)) { std::printf("[ops] maxpool run: %s\n", err.c_str()); return 2; }
        const bool ok = st.m["y"].rows == oh * ow && st.m["y"].host == ref;
        std::printf("[ops] max_pool2d %zux%zu k%zu s%zu %s -> %zux%zu exact %s\n", pp.h, pp.w, pp.k, pp.s, pp.mode ? "SAME" : "valid", oh, ow, ok ? "yes" : "NO");
        if (!ok) ++failures;
      }
      Table w;
      w.t["sc"] = {1.5F, -0.5F, 2.0F}; w.t["sh"] = {0.1F, 0.2F, -0.3F};
      std::vector<float> x(7 * 3);
      for (auto& v : x) v = nd(rng);
      auto run1 = [&](OpKind k, std::vector<std::string> ws, AttrMap at, std::vector<float>* y) {
        OpSpec spec{k, "e", {"x"}, {"y"}, std::move(ws), std::move(at)};
        auto op = lib.Create(spec, Device::kHost);
        OpPrepareContext pc{&rt, &w};
        if (!op || !op->Prepare(spec, pc, &err)) return false;
        Store st; st.m["x"].rows = 7; st.m["x"].cols = 3; st.m["x"].host = x;
        OpRunContext rc{&st, {}};
        if (!op->Run(spec, rc, &err)) return false;
        *y = st.m["y"].host;
        return true;
      };
      std::vector<float> y;
      bool ok = run1(OpKind::kAffine, {"sc", "sh"}, {}, &y);
      for (std::size_t i = 0; ok && i < x.size(); ++i) ok = std::fabs(y[i] - (x[i] * w.t["sc"][i % 3] + w.t["sh"][i % 3])) < 1e-6F;
      ok = ok && run1(OpKind::kScale, {}, {{"scale", 0.5}, {"bias", 1.0}}, &y);
      for (std::size_t i = 0; ok && i < x.size(); ++i) ok = std::fabs(y[i] - (x[i] * 0.5F + 1.0F)) < 1e-6F;
      ok = ok && run1(OpKind::kRelu, {}, {}, &y);
      for (std::size_t i = 0; ok && i < x.size(); ++i) ok = y[i] == (x[i] > 0 ? x[i] : 0.0F);
      ok = ok && run1(OpKind::kSilu, {}, {}, &y);
      for (std::size_t i = 0; ok && i < x.size(); ++i) ok = std::fabs(y[i] - x[i] / (1.0F + std::exp(-x[i]))) < 1e-6F;
      ok = ok && run1(OpKind::kSigmoid, {}, {}, &y);
      for (std::size_t i = 0; ok && i < x.size(); ++i) ok = std::fabs(y[i] - 1.0F / (1.0F + std::exp(-x[i]))) < 1e-6F;
      std::printf("[ops] affine / scale / relu / swish / sigmoid host: %s\n", ok ? "ok" : "FAIL");
      if (!ok) ++failures;
    }
    // upsample x2 and channel concat
    Table none;
    Store st;
    st.m["a"].rows = 6; st.m["a"].cols = 3; st.m["a"].host.resize(18);
    for (std::size_t i = 0; i < 18; ++i) st.m["a"].host[i] = float(i);
    OpSpec up{OpKind::kUpsample, "up", {"a"}, {"u"}, {}, {{"h", 2}, {"w", 3}, {"scale", 2}}};
    OpSpec cat{OpKind::kConcat, "cat", {"u", "u"}, {"c"}, {}, {}};
    OpRunContext rc{&st, {}};
    OpPrepareContext pc{&rt, &none};
    auto o1 = lib.Create(up, Device::kHost), o2 = lib.Create(cat, Device::kHost);
    if (!o1 || !o2 || !o1->Prepare(up, pc, &err) || !o2->Prepare(cat, pc, &err) || !o1->Run(up, rc, &err) || !o2->Run(cat, rc, &err)) return 2;
    // output pixel (y=3, x=5) = input (1, 2) = rows index 1*3+2 = 5 -> values 15..17
    const bool ok = st.m["u"].rows == 24 && st.m["u"].host[(3 * 6 + 5) * 3 + 1] == 16.0f && st.m["c"].cols == 6 &&
                    st.m["c"].host[(3 * 6 + 5) * 6 + 3 + 1] == 16.0f;
    std::printf("[ops] upsample+concat %s\n", ok ? "ok" : "WRONG");
    if (!ok) ++failures;
  }
  // Attention (bidirectional) on resident matrices against the host reference. Cases: BGE-M3 style 16x64, the
  // vision-encoder shapes of the NPU+CPU plan (12x64: SigLIP-Base / Vary-ViT-B; 16x64 at 1025 tokens: InternViT),
  // and 16 heads of head_dim 72 (SigLIP-SO400M) run on the d=128 kernel with each head zero-padded to 128 columns
  // and Q pre-scaled by sqrt(128/72) (a model does this once, in the q/k/v and o_proj weights).
  struct AttnCase { std::size_t H, D, real_d, n; };
  for (const AttnCase ac : {AttnCase{16, 64, 64, 33}, AttnCase{16, 64, 64, 257}, AttnCase{16, 64, 64, 1000},
                            AttnCase{16, 64, 64, 9}, AttnCase{16, 64, 64, 1025}, AttnCase{12, 64, 64, 196},
                            AttnCase{12, 64, 64, 576}, AttnCase{12, 64, 64, 1100}, AttnCase{12, 64, 64, 4000},
                            AttnCase{16, 128, 72, 256}, AttnCase{16, 128, 72, 729}}) {
    const std::size_t n = ac.n, H = ac.H, D = ac.D, Dr = ac.real_d, cols = H * D, rcols = H * Dr;
    OpSpec spec{
        OpKind::kAttention,
        "attn",
        {"q", "k", "v"},
        {"o"},
        {},
        {{"heads", double(H)}, {"kv_heads", double(H)}, {"head_dim", double(D)}, {"causal", 0}}};
    auto op = lib.Create(spec, Device::kNpu);
    Table w;
    OpPrepareContext pc{&rt, &w};
    if (!op || !op->Prepare(spec, pc, &err)) {
      std::printf("[ops] attention H=%zu D=%zu prepare: %s\n", H, D, err.c_str());
      ++failures;
      continue;
    }
    Store st;
    std::vector<float> qr(n * rcols), kr(n * rcols), vr(n * rcols);
    for (auto* v : {&qr, &kr, &vr})
      for (auto& x : *v)
        x = nd(rng) * (v == &vr ? 1.0f : 2.0f);
    const float qscale = D == Dr ? 1.0f : std::sqrt(float(D) / float(Dr));
    auto pad = [&](const std::vector<float>& src, float s) {
      if (D == Dr) return src;
      std::vector<float> dst(n * cols, 0.0f);
      for (std::size_t r = 0; r < n; ++r)
        for (std::size_t h = 0; h < H; ++h)
          for (std::size_t j = 0; j < Dr; ++j) dst[r * cols + h * D + j] = src[r * rcols + h * Dr + j] * s;
      return dst;
    };
    for (const auto& nm :
         {std::pair<const char*, std::vector<float>>{"q", pad(qr, qscale)},
          {"k", pad(kr, 1.0f)},
          {"v", pad(vr, 1.0f)}}) {
      NpuTensor& t = st.m[nm.first];
      t.rows = n;
      t.cols = cols;
      t.host = nm.second;
      if (!rt.ToDevice(&t, &err))
        return 2;
    }
    OpRunContext rc{&st, {}};
    const auto t_npu = std::chrono::steady_clock::now();
    if (!op->Run(spec, rc, &err)) {
      std::printf("[ops] attention H=%zu D=%zu n=%zu run: %s\n", H, D, n, err.c_str());
      ++failures;
      continue;
    }
    NpuTensor& o = st.m["o"];
    if (!rt.ToHost(&o, &err))
      return 2;
    const double npu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_npu).count();
    std::vector<float> ref(n * rcols);
    HostAttentionParams ap;
    ap.n = n;
    ap.heads = H;
    ap.kv_heads = H;
    ap.head_dim = Dr;
    ap.scale = 1.0f / std::sqrt(float(Dr));
    ap.causal = false;
    const auto t_host = std::chrono::steady_clock::now();
    HostAttention(qr.data(), kr.data(), vr.data(), ap, ref.data());
    const double host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_host).count();
    std::vector<float> got(n * rcols);  // drop the padding columns of each head
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t h = 0; h < H; ++h)
        for (std::size_t j = 0; j < Dr; ++j) got[r * rcols + h * Dr + j] = o.host[r * cols + h * D + j];
    const double c = Cos(ref, got);
    std::size_t nans = 0, first_bad_row = n;
    for (std::size_t r = 0; r < n; ++r)
      for (std::size_t j = 0; j < cols; ++j)
        if (!std::isfinite(o.host[r * cols + j])) {
          ++nans;
          first_bad_row = std::min(first_bad_row, r);
        }
    std::printf(
        "[ops] attention H=%zu D=%zu(real %zu) n=%zu cos=%.6f nonfinite=%zu first_bad_row=%zu  npu %.1f ms (run+ToHost)  host %.1f ms\n", H, D, Dr, n,
        c, nans, first_bad_row, npu_ms, host_ms);
    if (c < 0.998)
      ++failures;
  }
  std::printf(failures == 0 ? "NPU_OPS_PASS\n" : "NPU_OPS_FAIL\n");
  return failures == 0 ? 0 : 1;
}