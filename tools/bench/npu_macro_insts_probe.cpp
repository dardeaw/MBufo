// Probe: macro instruction streams. Concatenates the txn instruction streams of several overlay ops
// into ONE stream (one dispatch) and compares correctness and time against separate dispatches.
//   npu_macro_insts_probe [overlay_dir] [rows]
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_quant_gemm.hpp"

using namespace mbufo::core::npu;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}
static std::uint16_t ToBf(float f) {
  std::uint32_t u;
  std::memcpy(&u, &f, 4);
  u += 0x7FFFu + ((u >> 16) & 1u);
  return static_cast<std::uint16_t>(u >> 16);
}
static float FromBf(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
static std::vector<std::uint32_t> ReadWords(const std::string& p) {
  std::ifstream f(p, std::ios::binary);
  std::vector<char> b((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<std::uint32_t> w(b.size() / 4);
  std::memcpy(w.data(), b.data(), w.size() * 4);
  return w;
}
/// txn stream = 4-word header {ver, dev, num_ops, size_bytes} + ops. Concatenate the ops, fix the header.
static std::vector<std::uint32_t> Merge(const std::vector<std::vector<std::uint32_t>>& parts) {
  std::vector<std::uint32_t> out(parts[0].begin(), parts[0].begin() + 4);
  std::uint32_t ops = 0;
  for (const auto& p : parts) {
    ops += p[2];
    out.insert(out.end(), p.begin() + 4, p.end());
  }
  out[2] = ops;
  out[3] = static_cast<std::uint32_t>(out.size() * 4);
  return out;
}

/// Rewrites the argument index of every DDR-patch op (0x81) of a txn stream: idx -> map[idx], so that one op of a
/// macro stream binds its A/B/C to its own BO slots. Op layouts (words): 0x00 write 6, 0x01 blockwrite
/// (size at +3), 0x03 maskwrite 7 (size at +6), 0x80 TCT and 0x81 patch (size at +1); patch fields at +6 regaddr,
/// +8 arg index, +10 arg plus.
static std::vector<std::uint32_t> Remap(std::vector<std::uint32_t> w, const std::vector<std::uint32_t>& map,
                                        int* patches = nullptr) {
  std::size_t i = 4;
  while (i < w.size()) {
    const std::uint32_t op = w[i] & 0xff;
    std::size_t n = 0;
    if (op == 0) n = 6;
    else if (op == 1) n = w[i + 3] / 4;
    else if (op == 3) n = w[i + 6] / 4;
    else if (op == 0x80 || op == 0x81) n = w[i + 1] / 4;
    else {
      std::fprintf(stderr, "remap: unknown op 0x%x at word %zu\n", op, i);
      std::exit(3);
    }
    if (op == 0x81) {
      if (w[i + 8] >= map.size()) {
        std::fprintf(stderr, "remap: arg idx %u outside map\n", w[i + 8]);
        std::exit(3);
      }
      w[i + 8] = map[w[i + 8]];
      if (patches) ++*patches;
    }
    i += n;
  }
  return w;
}

int main(int argc, char** argv) {
  const std::string vdir = argc > 1 ? argv[1] : "/mnt/nvme-data/mbufo-models/npu-kernels/overlay_q8";
  NpuQuantGemmEngine eng;
  std::string err;
  if (!eng.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) {
    std::fprintf(stderr, "init: %s\n", err.c_str());
    return 1;
  }
  HrxSession* s = eng.session();
  const std::size_t kN = 262144, kBig = 4u << 20;
  auto a = s->AllocBo(kBig, &err);
  auto b = s->AllocBo(kBig, &err);
  auto c = s->AllocBo(kBig, &err);
  if (!a || !b || !c) {
    std::fprintf(stderr, "alloc: %s\n", err.c_str());
    return 1;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> fa(kN), fb(kN);
  auto* pa = a->map<std::uint16_t*>();
  auto* pb = b->map<std::uint16_t*>();
  for (std::size_t i = 0; i < kBig / 2; ++i) {
    pa[i] = ToBf(nd(rng));
    pb[i] = ToBf(nd(rng) * 0.5f + 1.0f);
    if (i < kN) {
      fa[i] = FromBf(pa[i]);
      fb[i] = FromBf(pb[i]);
    }
  }
  a->flush();
  b->flush();
  const std::string xcl = vdir + "/ovl.xclbin";
  const char* names[] = {"gemm", "add", "mul", "silu", "rms"};
  std::vector<std::vector<std::uint32_t>> W;
  for (const char* n : names) {
    const std::string p = vdir + "/ovl_" + n + ".insts.bin";
    if (!s->LoadIronKernel(std::string("ovl_") + n, xcl, p, &err)) {
      std::fprintf(stderr, "load %s: %s\n", n, err.c_str());
      return 1;
    }
    W.push_back(ReadWords(p));
    std::printf("%-5s insts: %zu words, %u ops, header size %u\n", n, W.back().size(), W.back()[2],
                W.back()[3]);
  }
  auto idx = [&](const char* n) {
    for (int i = 0; i < 5; ++i)
      if (std::strcmp(n, names[i]) == 0) return i;
    return 0;
  };
  using Step = std::pair<std::string, std::vector<const hrx::bo*>>;
  auto step = [&](const char* n) { return Step{std::string("ovl_") + n, {a.get(), b.get(), c.get()}}; };
  auto load_macro = [&](const std::string& name, const std::vector<const char*>& ops) {
    std::vector<std::vector<std::uint32_t>> parts;
    for (const char* o : ops) parts.push_back(W[idx(o)]);
    const auto m = Merge(parts);
    if (!s->LoadIronKernelWords(name, xcl, m, &err)) {
      std::fprintf(stderr, "load macro %s: %s\n", name.c_str(), err.c_str());
      return false;
    }
    return true;
  };
  auto cosc = [&](auto ref, std::size_t n) {
    c->invalidate();
    const auto* pc = c->map<const std::uint16_t*>();
    double dot = 0, nr = 0, ng = 0;
    for (std::size_t i = 0; i < n; ++i) {
      const double r = ref(i), g = FromBf(pc[i]);
      dot += r * g;
      nr += r * r;
      ng += g * g;
    }
    return dot / std::sqrt(nr * ng);
  };
  auto clearc = [&]() {
    std::memset(c->map<void*>(), 0, kBig);
    c->flush();
  };
  int bad = 0;
  // ---- correctness: the LAST op in the stream must win, the first one must not
  struct Case { const char* label; std::vector<const char*> ops; int kind; };
  const Case cases[] = {{"silu,mul", {"silu", "mul"}, 2}, {"mul,silu", {"mul", "silu"}, 3},
                        {"add,silu,mul,add", {"add", "silu", "mul", "add"}, 1}};
  for (const auto& cs : cases) {
    const std::string name = std::string("macro_") + cs.label;
    if (!load_macro(name, cs.ops)) return 1;
    clearc();
    if (!s->RunKernelChain({Step{name, {a.get(), b.get(), c.get()}}}, &err)) {
      std::fprintf(stderr, "run %s: %s\n", cs.label, err.c_str());
      return 1;
    }
    const double cs_ = cosc(
        [&](std::size_t i) {
          const float x = fa[i], y = fb[i];
          return cs.kind == 1 ? x + y : cs.kind == 2 ? x * y : x / (1.0f + std::exp(-x));
        },
        kN);
    std::printf("macro [%s] one dispatch: last op wins, cos=%.5f\n", cs.label, cs_);
    if (!(cs_ > 0.999)) ++bad;
  }
  // gemm inside a stream: [silu, gemm] -> the first rows*1024 outputs must equal the stand-alone gemm
  {
    {  // b as a valid Q8 block (random bf16 bytes would give NaN outputs)
      std::mt19937 r2(5);
      std::uniform_int_distribution<int> mant(-100, 100);
      auto* q = b->map<std::uint8_t*>();
      for (std::size_t i = 0; i < kQ8Block1024Bytes; ++i)
        q[i] = (i % 9 == 0) ? 118 : static_cast<std::uint8_t>(mant(r2));
      b->flush();
    }
    clearc();
    if (!s->RunKernelChain({step("gemm")}, &err)) { std::fprintf(stderr, "gemm: %s\n", err.c_str()); return 1; }
    c->invalidate();
    std::vector<std::uint16_t> ref(65536);
    std::memcpy(ref.data(), c->map<void*>(), ref.size() * 2);
    if (!load_macro("macro_silu_gemm", {"silu", "gemm"})) return 1;
    clearc();
    if (!s->RunKernelChain({Step{"macro_silu_gemm", {a.get(), b.get(), c.get()}}}, &err)) {
      std::fprintf(stderr, "run silu,gemm: %s\n", err.c_str());
      return 1;
    }
    const double g = cosc([&](std::size_t i) { return double(FromBf(ref[i])); }, ref.size());
    std::printf("macro [silu,gemm] one dispatch: gemm output (last op) vs stand-alone cos=%.5f\n", g);
    if (!(g > 0.9999)) ++bad;
  }
  // ---- BO slot remapping: op1 = silu(A) -> C, op2 = mul(C, D) -> E in ONE stream; C never goes back to the host
  {
    auto d = s->AllocBo(kBig, &err);
    auto e = s->AllocBo(kBig, &err);
    std::vector<float> fd(kN);
    auto* pd = d->map<std::uint16_t*>();
    for (std::size_t i = 0; i < kBig / 2; ++i) {
      const float v = nd(rng) * 0.5f + 1.0f;
      pd[i] = ToBf(v);
      if (i < kN) fd[i] = FromBf(pd[i]);
    }
    d->flush();
    // slots: 0=A 1=B 2=C 3=D 4=E
    int np = 0;
    const auto m = Merge({Remap(W[idx("silu")], {0, 1, 2}, &np), Remap(W[idx("mul")], {2, 3, 4}, &np)});
    if (!s->LoadIronKernelWords("macro_xbo", xcl, m, &err)) {
      std::fprintf(stderr, "load xbo: %s\n", err.c_str());
      return 1;
    }
    std::memset(e->map<void*>(), 0, kBig);
    e->flush();
    clearc();
    if (!s->RunKernelChain({Step{"macro_xbo", {a.get(), b.get(), c.get(), d.get(), e.get()}}}, &err)) {
      std::fprintf(stderr, "run xbo: %s\n", err.c_str());
      return 1;
    }
    e->invalidate();
    c->invalidate();
    const auto* pe = e->map<const std::uint16_t*>();
    const auto* pcc = c->map<const std::uint16_t*>();
    double dot = 0, nr = 0, ng = 0, dot2 = 0, nr2 = 0, ng2 = 0;
    for (std::size_t i = 0; i < kN; ++i) {
      const double x = fa[i], sx = x / (1.0 + std::exp(-x));
      const double r = sx * fd[i], g = FromBf(pe[i]);
      dot += r * g; nr += r * r; ng += g * g;
      const double g2 = FromBf(pcc[i]);
      dot2 += sx * g2; nr2 += sx * sx; ng2 += g2 * g2;
    }
    std::printf("cross-BO macro [silu(A)->C, mul(C,D)->E] (%d patches remapped): E cos=%.5f, intermediate C cos=%.5f\n", np,
                dot / std::sqrt(nr * ng), dot2 / std::sqrt(nr2 * ng2));
    if (!(dot / std::sqrt(nr * ng) > 0.999)) ++bad;
    // BO count limit: N chained ops, each with its own fresh output slot, one dispatch
    for (int nops : {3, 5, 8, 12, 16}) {
      std::vector<std::unique_ptr<hrx::ext::bo>> own;
      std::vector<const hrx::bo*> bind{a.get(), b.get()};
      std::vector<std::vector<std::uint32_t>> parts;
      std::uint32_t prev = 0;
      for (int k = 0; k < nops; ++k) {
        own.push_back(s->AllocBo(kN * 2, &err));
        bind.push_back(own.back().get());
        const std::uint32_t out = static_cast<std::uint32_t>(bind.size() - 1);
        parts.push_back(Remap(W[idx(k % 2 ? "mul" : "add")], {prev, 1, out}));
        prev = out;
      }
      const std::string nm = "macro_lim" + std::to_string(nops);
      if (!s->LoadIronKernelWords(nm, xcl, Merge(parts), &err)) {
        std::printf("BO limit: %d ops / %zu BOs: load failed (%s)\n", nops, bind.size(), err.c_str());
        break;
      }
      const bool ok = s->RunKernelChain({Step{nm, bind}}, &err);
      std::printf("BO limit: %2d ops, %2zu BOs in one dispatch: %s\n", nops, bind.size(), ok ? "ok" : err.c_str());
      if (!ok) break;
    }
  }
  // ---- timing
  auto time_steps = [&](const char* label, const std::vector<Step>& steps, bool one_chain) {
    for (int i = 0; i < 5; ++i)
      for (std::size_t k = 0; k < (one_chain ? 1u : steps.size()); ++k)
        (void)s->RunKernelChain(one_chain ? steps : std::vector<Step>{steps[k]}, &err);
    const int iters = 200;
    const auto t0 = Clock::now();
    for (int i = 0; i < iters; ++i) {
      if (one_chain) {
        (void)s->RunKernelChain(steps, &err);
      } else {
        for (const auto& st : steps) (void)s->RunKernelChain({st}, &err);
      }
    }
    const double ms = Ms(t0) / iters;
    std::printf("  %-58s %.3f ms\n", label, ms);
    return ms;
  };
  std::printf("timing (200 iterations each):\n");
  struct T { const char* label; std::vector<const char*> ops; };
  const T tl[] = {{"3 ops silu,mul,add", {"silu", "mul", "add"}},
                  {"4 ops gemm,silu,mul,add", {"gemm", "silu", "mul", "add"}},
                  {"8 ops gemm,silu,mul,add x2", {"gemm", "silu", "mul", "add", "gemm", "silu", "mul", "add"}},
                  {"16 ops (gemm,silu,mul,add)x4", {"gemm", "silu", "mul", "add", "gemm", "silu", "mul", "add", "gemm", "silu", "mul", "add", "gemm", "silu", "mul", "add"}}};
  for (const auto& t : tl) {
    std::vector<Step> st;
    for (const char* o : t.ops) st.push_back(step(o));
    std::printf("%s\n", t.label);
    const double sep = time_steps("separate chains (1 dispatch per chain)", st, false);
    const double ch = time_steps("one chain of N dispatches", st, true);
    if (!load_macro("macro_t", t.ops)) return 1;
    const double mac = time_steps("ONE macro dispatch (merged instruction stream)", {Step{"macro_t", {a.get(), b.get(), c.get()}}}, true);
    std::printf("  -> macro vs chain: %.2fx, vs separate: %.2fx\n", ch / mac, sep / mac);
    s->UnloadIronKernel("macro_t");
  }
  std::printf("%s (%d failed)\n", bad ? "PROBE_FAIL" : "PROBE_PASS", bad);
  return bad ? 1 : 0;
}