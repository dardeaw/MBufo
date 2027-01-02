#include "src/core/compute/npu/npu_op_graph.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <utility>

#include "src/core/compute/gelu/gelu.hpp"
#include "src/core/compute/layernorm/layernorm.hpp"
#include "src/core/compute/npu/dit_host_ops.hpp"
#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_bf16.hpp"
#include "src/core/compute/npu/npu_host_math.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/pooling_norm.hpp"
#include "src/core/quant/ggml_dequant.hpp"

namespace mbufo::core::npu::graph {
namespace {

using Clock = std::chrono::steady_clock;
double MsSince(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

float F16ToFloat(std::uint16_t h) {
  const std::uint32_t sign = (h >> 15U) & 1U;
  const std::uint32_t exp = (h >> 10U) & 0x1FU;
  const std::uint32_t man = h & 0x3FFU;
  float v;
  if (exp == 0) {
    v = std::ldexp(static_cast<float>(man), -24);
  } else if (exp == 31) {
    v = man == 0 ? INFINITY : NAN;
  } else {
    v = std::ldexp(static_cast<float>(man | 0x400U),
                   static_cast<int>(exp) - 25);
  }
  return sign != 0U ? -v : v;
}

float Bf16ToFloat(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16U;
  float f;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

inline float GeluTanh(float x) {
  const float u = 0.7978845608028654F * (x + 0.044715F * x * x * x);
  return 0.5F * x * (1.0F + std::tanh(u));
}


std::string Fail(std::string* error, const std::string& msg) {
  if (error != nullptr)
    *error = msg;
  return msg;
}

}  // namespace

// The engine packer (EncodeBfp16Block8) maps every 8 consecutive K values of
// one output row onto a shared block exponent and keeps 7 magnitude bits via
// an arithmetic shift, i.e. floor(v / Q) with Q = 2^(E_max - 133): a
// systematic -0.5 LSB bias. Pre-rounding each value to the nearest multiple
// of Q makes the packer's floor reproduce the rounded value exactly (the
// product q*Q is exact in fp32), halving the error and removing the bias.
void RoundBfp16Ebs8NK(float* w, std::size_t N, std::size_t K) {
  PoolFor(N, [&](std::size_t n0, std::size_t n1) {
    for (std::size_t n = n0; n < n1; ++n) {
      for (std::size_t g = 0; g + 8 <= K; g += 8) {
        float* p = w + n * K + g;
        std::uint32_t max_exp = 0;
        bool finite = true;
        for (int i = 0; i < 8; ++i) {
          if (!std::isfinite(p[i]))
            finite = false;
          std::uint32_t bits;
          std::memcpy(&bits, &p[i], sizeof(bits));
          max_exp = std::max<std::uint32_t>(max_exp, (bits >> 23U) & 0xFFU);
        }
        if (!finite || max_exp < 16U)
          continue;  // zero/denormal: leave
        const float q = std::ldexp(1.0F, static_cast<int>(max_exp) - 133);
        for (int i = 0; i < 8; ++i) {
          const float r = std::nearbyint(p[i] / q);
          p[i] = std::clamp(r, -127.0F, 127.0F) * q;
        }
      }
    }
  }, 64);
}


// ------------------------------------------------------------------ Tensor --

Tensor Tensor::ViewF32(const float* p, std::size_t rows, std::size_t cols) {
  return View(TensorKind::kF32, p, rows, cols);
}

Tensor Tensor::Owned(std::vector<float> v, std::size_t rows, std::size_t cols) {
  Tensor t;
  t.kind = TensorKind::kF32;
  t.rows = rows;
  t.cols = cols;
  t.owned = std::move(v);
  t.data = t.owned.data();
  return t;
}

Tensor Tensor::View(TensorKind kind, const void* p, std::size_t rows,
                    std::size_t cols) {
  Tensor t;
  t.kind = kind;
  t.rows = rows;
  t.cols = cols;
  t.data = p;
  return t;
}

void Tensor::ReadRow(std::size_t r, float* dst) const {
  switch (kind) {
    case TensorKind::kF32:
      std::memcpy(dst, static_cast<const float*>(data) + r * cols,
                  cols * sizeof(float));
      break;
    case TensorKind::kBf16: {
      const auto* p = static_cast<const std::uint16_t*>(data) + r * cols;
      for (std::size_t i = 0; i < cols; ++i)
        dst[i] = Bf16ToFloat(p[i]);
      break;
    }
    case TensorKind::kF16: {
      const auto* p = static_cast<const std::uint16_t*>(data) + r * cols;
      for (std::size_t i = 0; i < cols; ++i)
        dst[i] = F16ToFloat(p[i]);
      break;
    }
    case TensorKind::kQ8_0: {
      constexpr std::size_t kBlk = 34;  // fp16 scale + 32 x int8
      const auto* p =
          static_cast<const std::uint8_t*>(data) + r * (cols / 32U) * kBlk;
      mbufo::quant::DequantizeQ8_0(p, dst, cols);
      break;
    }
  }
}

void Tensor::ReadAll(std::vector<float>* out) const {
  out->resize(rows * cols);
  if (rows > 64) {
    PoolFor(rows, [&](std::size_t r0, std::size_t r1) {
      for (std::size_t r = r0; r < r1; ++r)
        ReadRow(r, out->data() + r * cols);
    }, 64);
  } else {
    for (std::size_t r = 0; r < rows; ++r)
      ReadRow(r, out->data() + r * cols);
  }
}

// ---------------------------------------------------------------- builders --

namespace {
std::string L(std::size_t i, const char* s) {
  return "L" + std::to_string(i) + "." + s;
}
Op MakeLinear(std::string in, std::string out, std::string w, std::string b) {
  Op o;
  o.kind = OpKind::kLinear;
  o.in = std::move(in);
  o.out = std::move(out);
  o.w = std::move(w);
  o.b = std::move(b);
  return o;
}
}  // namespace

Graph BuildBertClsGraph(const BertGraphConfig& c) {
  Graph g;
  g.name = "bert_cls";
  Op e;
  e.kind = OpKind::kEmbed;
  e.out = "h0";
  e.w = "tok";
  e.b = "pos";
  e.w2 = "type";
  g.ops.push_back(e);
  Op ln;
  ln.kind = OpKind::kLayerNorm;
  ln.in = "h0";
  ln.out = "h";
  ln.w = "emb_ln.w";
  ln.b = "emb_ln.b";
  ln.eps = c.eps;
  g.ops.push_back(ln);
  for (std::size_t i = 0; i < c.layers; ++i) {
    g.ops.push_back(MakeLinear("h", "q", L(i, "q.w"), L(i, "q.b")));
    g.ops.push_back(MakeLinear("h", "k", L(i, "k.w"), L(i, "k.b")));
    g.ops.push_back(MakeLinear("h", "v", L(i, "v.w"), L(i, "v.b")));
    Op a;
    a.kind = OpKind::kAttention;
    a.in = "q";
    a.in2 = "k";
    a.in3 = "v";
    a.out = "ctx";
    a.heads = a.kv_heads = static_cast<std::uint32_t>(c.heads);
    a.head_dim = static_cast<std::uint32_t>(c.hidden / c.heads);
    a.causal = false;
    g.ops.push_back(a);
    g.ops.push_back(MakeLinear("ctx", "proj", L(i, "o.w"), L(i, "o.b")));
    Op r1;
    r1.kind = OpKind::kResidual;
    r1.in = "h";
    r1.in2 = "proj";
    r1.out = "r1";
    g.ops.push_back(r1);
    Op n1;
    n1.kind = OpKind::kLayerNorm;
    n1.in = "r1";
    n1.out = "a";
    n1.w = L(i, "attn_ln.w");
    n1.b = L(i, "attn_ln.b");
    n1.eps = c.eps;
    g.ops.push_back(n1);
    g.ops.push_back(MakeLinear("a", "up", L(i, "up.w"), L(i, "up.b")));
    Op ge;
    ge.kind = OpKind::kGelu;
    ge.in = "up";
    ge.out = "up";
    g.ops.push_back(ge);
    g.ops.push_back(MakeLinear("up", "dn", L(i, "down.w"), L(i, "down.b")));
    Op r2;
    r2.kind = OpKind::kResidual;
    r2.in = "a";
    r2.in2 = "dn";
    r2.out = "r2";
    g.ops.push_back(r2);
    Op n2;
    n2.kind = OpKind::kLayerNorm;
    n2.in = "r2";
    n2.out = "h";
    n2.w = L(i, "out_ln.w");
    n2.b = L(i, "out_ln.b");
    n2.eps = c.eps;
    g.ops.push_back(n2);
  }
  Op p;
  p.kind = OpKind::kPool;
  p.in = "h";
  p.out = "cls";
  p.pool = PoolMode::kCls;
  g.ops.push_back(p);
  g.output = "cls";
  return g;
}

namespace {
void AppendQwen3Body(Graph* g, const Qwen3GraphConfig& c) {
  Op e;
  e.kind = OpKind::kEmbed;
  e.out = "h";
  e.w = "tok";
  g->ops.push_back(e);
  for (std::size_t i = 0; i < c.layers; ++i) {
    Op n1;
    n1.kind = OpKind::kRmsNorm;
    n1.in = "h";
    n1.out = "x";
    n1.w = L(i, "attn_norm.w");
    n1.eps = c.eps;
    g->ops.push_back(n1);
    g->ops.push_back(MakeLinear("x", "q", L(i, "q.w"), ""));
    g->ops.push_back(MakeLinear("x", "k", L(i, "k.w"), ""));
    g->ops.push_back(MakeLinear("x", "v", L(i, "v.w"), ""));
    Op a;
    a.kind = OpKind::kAttention;
    a.in = "q";
    a.in2 = "k";
    a.in3 = "v";
    a.out = "ctx";
    a.w2 = L(i, "q_norm.w");
    a.w3 = L(i, "k_norm.w");
    a.eps = c.eps;
    a.heads = static_cast<std::uint32_t>(c.heads);
    a.kv_heads = static_cast<std::uint32_t>(c.kv_heads);
    a.head_dim = static_cast<std::uint32_t>(c.head_dim);
    a.causal = true;
    a.rope_theta = c.rope_theta;
    g->ops.push_back(a);
    g->ops.push_back(MakeLinear("ctx", "proj", L(i, "o.w"), ""));
    Op r1;
    r1.kind = OpKind::kResidual;
    r1.in = "h";
    r1.in2 = "proj";
    r1.out = "h";
    g->ops.push_back(r1);
    Op n2;
    n2.kind = OpKind::kRmsNorm;
    n2.in = "h";
    n2.out = "x";
    n2.w = L(i, "ffn_norm.w");
    n2.eps = c.eps;
    g->ops.push_back(n2);
    g->ops.push_back(MakeLinear("x", "gate", L(i, "gate.w"), ""));
    g->ops.push_back(MakeLinear("x", "up", L(i, "up.w"), ""));
    Op sw;
    sw.kind = OpKind::kSwiGlu;
    sw.in = "gate";
    sw.in2 = "up";
    sw.out = "act";
    g->ops.push_back(sw);
    g->ops.push_back(MakeLinear("act", "dn", L(i, "down.w"), ""));
    Op r2;
    r2.kind = OpKind::kResidual;
    r2.in = "h";
    r2.in2 = "dn";
    r2.out = "h";
    g->ops.push_back(r2);
  }
  // Last-token pool BEFORE the final RMSNorm: the norm is per-row, so this is
  // identical to normalizing every row first and avoids n-1 wasted rows.
  Op p;
  p.kind = OpKind::kPool;
  p.in = "h";
  p.out = "last";
  p.pool = PoolMode::kLast;
  g->ops.push_back(p);
  Op fn;
  fn.kind = OpKind::kRmsNorm;
  fn.in = "last";
  fn.out = "last_n";
  fn.w = "out_norm.w";
  fn.eps = c.eps;
  g->ops.push_back(fn);
}
}  // namespace

Graph BuildQwen3EmbeddingGraph(const Qwen3GraphConfig& c) {
  Graph g;
  g.name = "qwen3_embedding";
  AppendQwen3Body(&g, c);
  Op l2;
  l2.kind = OpKind::kL2Norm;
  l2.in = "last_n";
  l2.out = "emb";
  g.ops.push_back(l2);
  g.output = "emb";
  return g;
}

Graph BuildQwen3RerankGraph(const Qwen3GraphConfig& c,
                            std::vector<std::uint32_t> probe_ids) {
  Graph g;
  g.name = "qwen3_rerank";
  AppendQwen3Body(&g, c);
  Op rd;
  rd.kind = OpKind::kRowDot;
  rd.in = "last_n";
  rd.out = "logits";
  rd.w = "tok";  // tied lm-head
  rd.ids = std::move(probe_ids);
  g.ops.push_back(rd);
  g.output = "logits";
  return g;
}

Graph BuildEmbGemma2Graph(const EmbGemma2GraphConfig& c) {
  Graph g;
  g.name = "embgemma2";
  Op e;
  e.kind = OpKind::kEmbed;
  e.out = "emb";
  e.w = "tok";
  e.scale = c.embed_scale;
  g.ops.push_back(e);
  auto norm = [&](const char* in, const char* out, std::string w,
                  float pre_scale = 1.0F) {
    Op n;
    n.kind = OpKind::kRmsNorm;
    n.in = in;
    n.out = out;
    n.w = std::move(w);
    n.eps = c.eps;
    n.scale = pre_scale;
    g.ops.push_back(n);
  };
  auto geglu = [&](const char* gate, const char* up, const char* out) {
    Op ge;
    ge.kind = OpKind::kGeGlu;
    ge.in = gate;
    ge.in2 = up;
    ge.out = out;
    g.ops.push_back(ge);
  };
  auto residual = [&](const char* a, const char* b, const char* out,
                      float scale) {
    Op r;
    r.kind = OpKind::kResidual;
    r.in = a;
    r.in2 = b;
    r.out = out;
    r.scale = scale;
    g.ops.push_back(r);
  };
  const float ple_pre = 1.0F / std::sqrt(static_cast<float>(c.hidden));
  for (std::size_t i = 0; i < c.layers; ++i) {
    const bool full = c.layer_is_full.at(i) != 0;
    const char* cur = i == 0 ? "emb" : "h";
    norm(cur, "x", L(i, "in_norm.w"));
    g.ops.push_back(MakeLinear("x", "q", L(i, "q.w"), ""));
    g.ops.push_back(MakeLinear("x", "k", L(i, "k.w"), ""));
    g.ops.push_back(MakeLinear("x", "v", L(i, "v.w"), ""));
    Op a;
    a.kind = OpKind::kAttention;
    a.in = "q";
    a.in2 = "k";
    a.in3 = "v";
    a.out = "ctx";
    a.w2 = L(i, "q_norm.w");
    a.w3 = L(i, "k_norm.w");
    a.v_norm = true;
    a.eps = c.eps;
    a.heads = static_cast<std::uint32_t>(c.heads);
    a.kv_heads = static_cast<std::uint32_t>(full ? c.kv_full : c.kv_local);
    a.head_dim =
        static_cast<std::uint32_t>(full ? c.head_dim_full : c.head_dim_local);
    a.causal = false;
    a.rope_theta = full ? c.rope_full : c.rope_local;
    a.window = full ? 0U : static_cast<std::uint32_t>(c.sliding_window);
    a.attn_scale = 1.0F;
    g.ops.push_back(a);
    g.ops.push_back(MakeLinear("ctx", "proj", L(i, "o.w"), ""));
    norm("proj", "pn", L(i, "post_attn.w"));
    residual(cur, "pn", "mid", 1.0F);
    norm("mid", "x", L(i, "pre_ffn.w"));
    g.ops.push_back(MakeLinear("x", "gate", L(i, "gate.w"), ""));
    g.ops.push_back(MakeLinear("x", "up", L(i, "up.w"), ""));
    geglu("gate", "up", "act");
    g.ops.push_back(MakeLinear("act", "dn", L(i, "down.w"), ""));
    norm("dn", "dnn", L(i, "post_ffn.w"));
    residual("mid", "dnn", "h", 1.0F);
    // Per-layer input block: gate the layer output with a projection of the
    // (scaled) token embedding, then apply the layer scalar.
    g.ops.push_back(MakeLinear("emb", "pg", L(i, "ple_proj.w"), ""));
    norm("pg", "pl", "ple_norm.w", ple_pre);
    g.ops.push_back(MakeLinear("h", "pgate", L(i, "ple_gate.w"), ""));
    geglu("pgate", "pl", "pact");
    g.ops.push_back(MakeLinear("pact", "py", L(i, "ple_out.w"), ""));
    norm("py", "pyn", L(i, "ple_post.w"));
    residual("h", "pyn", "h", c.layer_scalar.at(i));
  }
  norm("h", "fn", "final_norm.w");
  Op p;
  p.kind = OpKind::kPool;
  p.in = "fn";
  p.out = "mean";
  p.pool = PoolMode::kMean;
  g.ops.push_back(p);
  Op proj = MakeLinear("mean", "proj_out", "out_proj.w", "");
  proj.host_f32 = true;
  g.ops.push_back(proj);
  Op l2;
  l2.kind = OpKind::kL2Norm;
  l2.in = "proj_out";
  l2.out = "emb_out";
  g.ops.push_back(l2);
  g.output = "emb_out";
  return g;
}

// ---------------------------------------------------------------- executor --

bool GraphExecutor::Prepare(Graph graph, const WeightStore* weights,
                            std::shared_ptr<NpuQuantGemmEngine> engine,
                            LinearBackend backend, std::string* error) {
  std::lock_guard<std::mutex> lock(mu_);
  prepared_ = false;
  held_ = std::make_shared<Held>();
  bufs_.clear();
  spare_.clear();
  prefix_ids_.clear();
  prefix_kv_.clear();
  graph_ = std::move(graph);
  weights_ = weights;
  engine_ = std::move(engine);
  backend_ = backend;
  if (weights_ == nullptr) {
    Fail(error, "graph: null weight store");
    return false;
  }
  if (UsesEngine(backend_) && (engine_ == nullptr || !engine_->ready())) {
    Fail(error, "graph: NPU engine not ready");
    return false;
  }
  dev_in_.clear();
  dev_out_.clear();
  dev_bias_.clear();
  dev_.reset();
  if (backend_ == LinearBackend::kNpuDevice) {
    dev_ = std::make_unique<NpuDeviceGemm>(engine_.get());
    if (!dev_->Init(error))
      return false;
  }
  auto need = [&](const std::string& name) -> const Tensor* {
    const Tensor* t = weights_->Find(name);
    if (t == nullptr)
      Fail(error, "graph: missing weight '" + name + "'");
    return t;
  };
  PlanFusion();
  for (std::size_t index = 0; index < graph_.ops.size(); ++index) {
    const Op& op = graph_.ops[index];
    switch (op.kind) {
      case OpKind::kLinear: {
        if (fused_[index] != 1) {
          if (fused_[index] > 1 && !PackFused(index, error))
            return false;
        } else if (held_->packed.count(op.w) != 0 ||
                   held_->hostw.count(op.w) != 0) {
          // shared weight: pack once
        } else {
          const Tensor* w = need(op.w);
          if (w == nullptr)
            return false;
          if (UsesEngine(backend_) && !op.host_f32) {
            if (w->cols % 256U != 0 || w->rows % 256U != 0) {
              Fail(error, "graph: Linear '" + op.w +
                              "' needs K and N multiples of 256");
              return false;
            }
            std::vector<float> tmp;
            w->ReadAll(&tmp);
            if (std::getenv("MBUFO_NPU_GRAPH_FLOOR") == nullptr) {
              RoundBfp16Ebs8NK(tmp.data(), w->rows, w->cols);
            }
            QuantWeightMatrix qm;
            const bool wide =
                resident_weights_ && backend_ == LinearBackend::kNpuQ8 &&
                engine_->PackWideNK(tmp.data(), w->rows, w->cols, &qm, error);
            if (!wide &&
                !engine_->PackMatrixNK(
                    tmp.data(), w->rows, w->cols, NpuQuantMode::kQ8Bfp16,
                    resident_weights_ || backend_ == LinearBackend::kNpuDevice,
                    &qm, error, backend_ == LinearBackend::kNpuDevice)) {
              return false;
            }
            held_->packed.emplace(op.w, std::move(qm));
          } else {
            std::vector<float> tmp;
            w->ReadAll(&tmp);
            held_->hostw.emplace(op.w, std::move(tmp));
          }
        }
        if (!op.b.empty() && held_->bias.count(op.b) == 0) {
          const Tensor* b = need(op.b);
          if (b == nullptr)
            return false;
          std::vector<float> bv;
          b->ReadAll(&bv);
          if (backend_ == LinearBackend::kNpuDevice) {
            NpuDeviceBias db;
            if (!dev_->MakeBias(bv.data(), bv.size(), &db, error))
              return false;
            dev_bias_.emplace(op.b, std::move(db));
          }
          held_->bias.emplace(op.b, std::move(bv));
        }
        break;
      }
      case OpKind::kLayerNorm:
      case OpKind::kRmsNorm:
      case OpKind::kDepthwiseSilu:
      case OpKind::kAttention: {
        for (const std::string* nm : {&op.w, &op.w2, &op.w3, &op.b}) {
          if (nm->empty() || held_->small.count(*nm) != 0)
            continue;
          const Tensor* t = need(*nm);
          if (t == nullptr)
            return false;
          std::vector<float> v;
          t->ReadAll(&v);
          held_->small.emplace(*nm, std::move(v));
        }
        break;
      }
      case OpKind::kEmbed:
      case OpKind::kRowDot:
        if (need(op.w) == nullptr)
          return false;
        for (const std::string* nm : {&op.b, &op.w2}) {
          if (!nm->empty() && need(*nm) == nullptr)
            return false;
        }
        break;
      default:
        break;
    }
  }
  PlanTails();
  prepared_ = true;
  return true;
}

bool GraphExecutor::PrepareLane(const GraphExecutor& other,
                                std::string* error) {
  std::scoped_lock lock(mu_, other.mu_);
  prepared_ = false;
  if (!other.prepared_ || other.backend_ == LinearBackend::kNpuDevice) {
    Fail(error, "graph: no lane of this executor is possible");
    return false;
  }
  graph_ = other.graph_;
  weights_ = other.weights_;
  engine_ = other.engine_;
  backend_ = other.backend_;
  held_ = other.held_;
  fused_ = other.fused_;
  tail_ = other.tail_;
  in_tail_ = other.in_tail_;
  prepared_ = true;
  return true;
}

void GraphExecutor::PlanFusion() {
  fused_.assign(graph_.ops.size(), 1);
  // The host twin and the device-resident path take one matrix at a time.
  if (backend_ != LinearBackend::kNpuQ8 || CpuPackRequested())
    return;
  const auto joins = [&](const Op& o) {
    const Tensor* w = weights_->Find(o.w);
    return o.kind == OpKind::kLinear && !o.host_f32 && w != nullptr &&
           w->cols % 256U == 0 && w->rows % 256U == 0;
  };
  for (std::size_t i = 0; i < graph_.ops.size();) {
    std::size_t n = 1;
    if (joins(graph_.ops[i]) && graph_.ops[i].out != graph_.ops[i].in) {
      while (i + n < graph_.ops.size() && joins(graph_.ops[i + n]) &&
             graph_.ops[i + n].in == graph_.ops[i].in &&
             graph_.ops[i + n].out != graph_.ops[i].in &&
             weights_->Find(graph_.ops[i + n].w)->cols ==
                 weights_->Find(graph_.ops[i].w)->cols)
        ++n;
      fused_[i] = n;
      for (std::size_t j = 1; j < n; ++j)
        fused_[i + j] = 0;
    }
    i += n;
  }
}

void GraphExecutor::PlanTails() {
  const std::size_t count = graph_.ops.size();
  tail_.assign(count, 0);
  in_tail_.assign(count, false);
  for (std::size_t i = 0; i < count; ++i) {
    const Op& op = graph_.ops[i];
    const auto packed = held_->packed.find(op.w);
    if (op.kind != OpKind::kLinear || op.host_f32 || fused_[i] == 0 ||
        packed == held_->packed.end() || packed->second.wide == nullptr)
      continue;
    for (std::size_t j = i + fused_[i]; j < count; ++j) {
      const OpKind k = graph_.ops[j].kind;
      if (k != OpKind::kSwiGlu && k != OpKind::kGlu && k != OpKind::kResidual &&
          k != OpKind::kRmsNorm)
        break;
      in_tail_[j] = true;
      ++tail_[i];
    }
  }
}

bool GraphExecutor::RunWithTail(std::size_t index, RunStats* st,
                                std::string* error) {
  const std::size_t linears = fused_[index], first = index + linears,
                    end = first + tail_[index];
  const Buf* in = Get(graph_.ops[index].in);
  const QuantWeightMatrix& qm = held_->packed.at(graph_.ops[index].w);
  if (in == nullptr || qm.K != in->cols) {
    Fail(error, "graph: Linear '" + graph_.ops[index].w + "' K mismatch");
    return false;
  }
  const std::size_t rows = in->rows;
  // A value is a buffer that was there before, a new buffer, or, when nothing
  // after the tail reads it, a row in the scratch of the worker.
  struct Value {
    std::size_t cols{0}, scratch{0};
    const float* before{nullptr};
    std::vector<float> made;
    [[nodiscard]] const float* Row(std::size_t r, const float* s) const {
      return before != nullptr ? before + r * cols
             : made.empty()    ? s + scratch
                               : made.data() + r * cols;
    }
    [[nodiscard]] float* Out(std::size_t r, float* s) {
      return made.empty() ? s + scratch : made.data() + r * cols;
    }
  };
  struct Step {
    const Op* op;
    std::size_t a, b, out;
    const float* weight;
  };
  std::vector<Value> values;
  std::vector<std::pair<std::string, std::size_t>> names;  // latest last
  std::vector<Step> steps;
  std::size_t scratch = 0;
  const auto make = [&](std::size_t op_index, std::size_t cols) {
    const std::string& name = graph_.ops[op_index].out;
    Value v;
    v.cols = cols;
    bool again = false;
    for (std::size_t j = op_index + 1; j < end; ++j)
      again = again || graph_.ops[j].out == name;
    if (!again && ReadLater(end - 1, name)) {
      v.made = Take(rows * cols);
    } else {
      v.scratch = scratch;
      scratch += cols;
    }
    values.push_back(std::move(v));
    names.emplace_back(name, values.size() - 1);
    return values.size() - 1;
  };
  const auto find = [&](const std::string& name) -> std::size_t {
    for (auto it = names.rbegin(); it != names.rend(); ++it)
      if (it->first == name)
        return it->second;
    const Buf* b = Get(name);
    if (b == nullptr || b->rows != rows)
      return values.size();
    Value v;
    v.cols = b->cols;
    v.before = b->v.data();
    values.push_back(std::move(v));
    names.emplace_back(name, values.size() - 1);
    return values.size() - 1;
  };
  for (std::size_t j = index; j < first; ++j)
    (void)make(j, weights_->Find(graph_.ops[j].w)->rows);
  for (std::size_t j = first; j < end; ++j) {
    const Op& op = graph_.ops[j];
    Step s{&op, 0, 0, 0, nullptr};
    s.a = find(op.in);
    const bool two = op.kind == OpKind::kSwiGlu || op.kind == OpKind::kResidual;
    if (s.a < values.size())
      s.b = two ? find(op.in2) : s.a;
    if (s.a >= values.size() || s.b >= values.size() ||
        values[s.a].cols != values[s.b].cols ||
        (op.kind == OpKind::kGlu && values[s.a].cols % 2 != 0)) {
      Fail(error, "graph: shape mismatch in an op after '" +
                      graph_.ops[index].w + "'");
      return false;
    }
    if (op.kind == OpKind::kRmsNorm && !op.w.empty())
      s.weight = held_->small.at(op.w).data();
    const std::size_t cols = values[s.a].cols;
    s.out = make(j, op.kind == OpKind::kGlu ? cols / 2 : cols);
    steps.push_back(s);
  }
  const auto run_row = [&](std::size_t r, const std::uint16_t* c) {
    thread_local std::vector<float> local;
    if (local.size() < scratch)
      local.resize(scratch);
    float* s = local.data();
    for (std::size_t j = 0; j < linears; ++j) {
      const std::string& b = graph_.ops[index + j].b;
      UnpackBf16AddBiasRow(c, b.empty() ? nullptr : held_->bias.at(b).data(),
                           values[j].Out(r, s), values[j].cols);
      c += values[j].cols;
    }
    for (const Step& step : steps) {
      const float* a = values[step.a].Row(r, s);
      const float* b = values[step.b].Row(r, s);
      float* y = values[step.out].Out(r, s);
      const std::size_t n = values[step.out].cols;
      switch (step.op->kind) {
        case OpKind::kSwiGlu:
          dit::SwigluRow(a, b, y, n);
          break;
        case OpKind::kGlu:
          GluRow(a, a + n, y, n);
          break;
        case OpKind::kResidual:
          for (std::size_t i = 0; i < n; ++i)
            y[i] = (a[i] + b[i]) * step.op->scale;
          break;
        default:
          RmsNormRow(a, step.weight, n, step.op->eps, step.op->scale, y);
      }
    }
  };
  if (!engine_->GemmRows(in->v.data(), rows, qm, run_row, &st->npu_ms, error))
    return false;
  for (auto& [name, i] : names) {
    Value& v = values[i];
    if (v.made.empty())
      continue;
    Buf& b = bufs_[name];
    if (b.v.capacity() != 0)
      spare_.push_back(std::move(b.v));
    b.v = std::move(v.made);
    b.rows = rows;
    b.cols = v.cols;
    b.gen = ++gen_counter_;
  }
  return true;
}

bool GraphExecutor::PackFused(std::size_t first, std::string* error) {
  std::vector<float> all, one;
  const std::size_t K = weights_->Find(graph_.ops[first].w)->cols;
  for (std::size_t j = first; j < first + fused_[first]; ++j) {
    const Op& op = graph_.ops[j];
    weights_->Find(op.w)->ReadAll(&one);
    all.insert(all.end(), one.begin(), one.end());
    if (!op.b.empty() && held_->bias.count(op.b) == 0) {
      const Tensor* b = weights_->Find(op.b);
      if (b == nullptr) {
        Fail(error, "graph: missing weight '" + op.b + "'");
        return false;
      }
      b->ReadAll(&held_->bias[op.b]);
    }
  }
  const std::size_t N = all.size() / K;
  RoundBfp16Ebs8NK(all.data(), N, K);
  QuantWeightMatrix qm;
  if (!(resident_weights_ &&
        engine_->PackWideNK(all.data(), N, K, &qm, error)) &&
      !engine_->PackMatrixNK(all.data(), N, K, NpuQuantMode::kQ8Bfp16,
                             resident_weights_, &qm, error, false))
    return false;
  held_->packed[graph_.ops[first].w] = std::move(qm);
  return true;
}

std::vector<float> GraphExecutor::Take(std::size_t n) {
  std::vector<float> v;
  auto best = spare_.end();
  for (auto it = spare_.begin(); it != spare_.end(); ++it)
    if (best == spare_.end() ||
        (best->capacity() < n
             ? it->capacity() > best->capacity()
             : it->capacity() >= n && it->capacity() < best->capacity()))
      best = it;
  if (best != spare_.end()) {
    v = std::move(*best);
    spare_.erase(best);
  }
  if (v.capacity() < n)
    v = std::vector<float>();  // nothing worth copying
  v.resize(n);
  return v;
}

bool GraphExecutor::ReadLater(std::size_t index,
                              const std::string& name) const {
  for (std::size_t i = index + 1; i < graph_.ops.size(); ++i) {
    const Op& o = graph_.ops[i];
    if (o.in == name || o.in2 == name || o.in3 == name)
      return true;
    if (o.out == name)
      return false;
  }
  return graph_.output == name;
}

bool GraphExecutor::RunOps(std::span<const std::uint32_t> ids,
                           std::vector<float>* out, RunStats* stats,
                           std::string* error) {
  RunStats local;
  RunStats* st = stats != nullptr ? stats : &local;
  *st = RunStats{};
  const auto t0 = Clock::now();
  for (std::size_t i = 0; i < graph_.ops.size(); ++i) {
    if (in_tail_[i])
      continue;
    if (!RunOp(i, ids, st, error))
      return false;
  }
  st->total_ms = MsSince(t0);
  Buf* o = Get(graph_.output);
  if (o == nullptr) {
    Fail(error, "graph: output buffer '" + graph_.output + "' missing");
    return false;
  }
  *out = o->v;
  return true;
}

bool GraphExecutor::Run(std::span<const std::uint32_t> ids,
                        std::vector<float>* out, RunStats* stats,
                        std::string* error) {
  return RunBatch({&ids, 1}, {}, out, stats, error);
}

bool GraphExecutor::RunBatch(
    std::span<const std::span<const std::uint32_t>> texts,
    std::span<const std::uint32_t> prefix, std::vector<float>* out,
    RunStats* stats, std::string* error) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!prepared_) {
    Fail(error, "graph: not prepared");
    return false;
  }
  for (const auto& op : graph_.ops)
    if (!prefix.empty() && op.kind == OpKind::kAttention && !op.causal) {
      Fail(error, "graph: a shared prefix needs causal attention");
      return false;
    }
  segs_.clear();
  std::vector<std::uint32_t> ids;
  // Reuse the start that the last prefix had in common with this one.
  prefix_have_ = prefix_rows_ = 0;
  if (!prefix.empty()) {
    const std::size_t most = std::min(prefix.size(), prefix_ids_.size());
    while (prefix_have_ < most &&
           prefix_ids_[prefix_have_] == prefix[prefix_have_])
      ++prefix_have_;
    prefix_rows_ = prefix.size() - prefix_have_;
    prefix_ids_.clear();  // not valid again before this run succeeds
    prefix_kv_.resize(graph_.ops.size());
    if (prefix_rows_ > 0) {
      ids.insert(ids.end(), prefix.begin() + prefix_have_, prefix.end());
      segs_.push_back({0, prefix_rows_, prefix_have_});
    }
  }
  skip_texts_ = segs_.size();
  for (const auto& t : texts) {
    if (t.empty()) {
      Fail(error, "graph: empty input");
      return false;
    }
    segs_.push_back({ids.size(), ids.size() + t.size(), prefix.size()});
    ids.insert(ids.end(), t.begin(), t.end());
  }
  if (texts.empty()) {
    Fail(error, "graph: empty input");
    return false;
  }
  const bool ok = RunOps(ids, out, stats, error);
  if (ok && !prefix.empty()) {
    // A very long query is not worth its memory after the request.
    constexpr std::size_t kKeepRows = 256;
    const std::size_t keep = std::min(prefix.size(), kKeepRows);
    if (keep < prefix.size())
      for (PrefixKv& kv : prefix_kv_)
        for (std::vector<float>* v : {&kv.k, &kv.v}) {
          v->resize(v->size() / prefix.size() * keep);
          v->shrink_to_fit();
        }
    prefix_ids_.assign(prefix.begin(), prefix.begin() + keep);
  }
  return ok;
}

bool GraphExecutor::RunFrom(const std::string& input_name, const float* x,
                            std::size_t rows, std::size_t cols,
                            std::vector<float>* out, RunStats* stats,
                            std::string* error,
                            std::span<const std::size_t> lengths) {
  std::lock_guard<std::mutex> lock(mu_);
  if (!prepared_) {
    Fail(error, "graph: not prepared");
    return false;
  }
  if (x == nullptr || rows == 0 || cols == 0) {
    Fail(error, "graph: empty input");
    return false;
  }
  segs_.clear();  // without lengths: one text, however many rows an op leaves
  skip_texts_ = 0;
  std::size_t end = 0;
  for (const std::size_t n : lengths) {
    segs_.push_back({end, end + n, 0});
    end += n;
  }
  if (!lengths.empty() && end != rows) {
    Fail(error, "graph: the lengths do not add up to the rows");
    return false;
  }
  Buf& b = bufs_[input_name];
  b.v.assign(x, x + rows * cols);
  b.rows = rows;
  b.cols = cols;
  b.gen = ++gen_counter_;
  return RunOps({}, out, stats, error);
}

bool GraphExecutor::RunOp(std::size_t index, std::span<const std::uint32_t> ids,
                          RunStats* st, std::string* error) {
  const Op& op = graph_.ops[index];
  const auto t0 = Clock::now();
  auto input = [&](const std::string& name) -> Buf* {
    Buf* b = Get(name);
    if (b == nullptr)
      Fail(error, "graph: buffer '" + name + "' not produced");
    return b;
  };
  auto set = [&](const std::string& name, std::vector<float> v,
                 std::size_t rows, std::size_t cols) {
    Buf& b = bufs_[name];
    if (b.v.capacity() != 0)
      spare_.push_back(std::move(b.v));
    b.v = std::move(v);
    b.rows = rows;
    b.cols = cols;
    b.gen = ++gen_counter_;
  };
  bool ok = true;
  bool is_linear = false;
  bool is_attn = false;

  switch (op.kind) {
    case OpKind::kEmbed: {
      const Tensor* tok = weights_->Find(op.w);
      const Tensor* pos = op.b.empty() ? nullptr : weights_->Find(op.b);
      const Tensor* typ = op.w2.empty() ? nullptr : weights_->Find(op.w2);
      const std::size_t n = ids.size();
      const std::size_t d = tok->cols;
      std::size_t longest = 0;
      for (const Segment& s : segs_)
        longest = std::max(longest, s.prefix + s.end - s.begin);
      if (pos != nullptr && pos->rows < longest) {
        Fail(error, "graph: sequence longer than position table");
        return false;
      }
      std::vector<float> out = Take(n * d);
      std::vector<float> tmp(d);
      const Segment* seg = segs_.data();
      for (std::size_t t = 0; t < n; ++t) {
        while (t >= seg->end)
          ++seg;
        if (ids[t] >= tok->rows) {
          Fail(error, "graph: token id out of vocab");
          return false;
        }
        float* row = out.data() + t * d;
        tok->ReadRow(ids[t], row);
        if (pos != nullptr) {
          pos->ReadRow(seg->prefix + t - seg->begin, tmp.data());
          for (std::size_t c = 0; c < d; ++c)
            row[c] += tmp[c];
        }
        if (typ != nullptr) {
          typ->ReadRow(0, tmp.data());
          for (std::size_t c = 0; c < d; ++c)
            row[c] += tmp[c];
        }
        if (op.scale != 1.0F) {
          for (std::size_t c = 0; c < d; ++c)
            row[c] *= op.scale;
        }
      }
      set(op.out, std::move(out), n, d);
      break;
    }
    case OpKind::kLayerNorm: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      const auto& w = held_->small.at(op.w);
      const auto& b = held_->small.at(op.b);
      std::vector<float> out = Take(in->rows * in->cols);
      std::atomic<bool> norm_ok{true};
      PoolFor(
          in->rows,
          [&](std::size_t r0, std::size_t r1) {
            for (std::size_t r = r0; r < r1; ++r) {
              if (!core::ln::LayerNorm(
                      std::span<const float>(in->v.data() + r * in->cols,
                                             in->cols),
                      std::span<const float>(w.data(), in->cols),
                      std::span<const float>(b.data(), in->cols), op.eps,
                      std::span<float>(out.data() + r * in->cols, in->cols)))
                norm_ok = false;
            }
          },
          16);
      if (!norm_ok) {
        Fail(error, "graph: LayerNorm failed");
        return false;
      }
      set(op.out, std::move(out), in->rows, in->cols);
      break;
    }
    case OpKind::kRmsNorm: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      const float* w = op.w.empty() ? nullptr : held_->small.at(op.w).data();
      const float pre = op.scale;
      std::vector<float> out = Take(in->rows * in->cols);
      PoolFor(
          in->rows,
          [&](std::size_t r0, std::size_t r1) {
            for (std::size_t r = r0; r < r1; ++r) {
              RmsNormRow(in->v.data() + r * in->cols, w, in->cols, op.eps, pre,
                         out.data() + r * in->cols);
            }
          },
          16);
      set(op.out, std::move(out), in->rows, in->cols);
      break;
    }
    case OpKind::kLinear: {
      is_linear = true;
      if (fused_[index] == 0)
        break;  // written together with the first Linear of its group
      if (tail_[index] > 0) {
        if (!RunWithTail(index, st, error))
          return false;
        break;
      }
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      const float* bias = op.b.empty() ? nullptr : held_->bias.at(op.b).data();
      std::size_t N = 0;
      std::vector<float> out;
      if (fused_[index] > 1) {
        std::vector<NpuQuantGemmEngine::Output> outs;
        std::vector<std::vector<float>> data;
        for (std::size_t j = index; j < index + fused_[index]; ++j) {
          const Op& o = graph_.ops[j];
          const std::size_t n = weights_->Find(o.w)->rows;
          data.push_back(Take(in->rows * n));
          outs.push_back({data.back().data(), n,
                          o.b.empty() ? nullptr : held_->bias.at(o.b).data()});
        }
        const auto& qm = held_->packed.at(op.w);
        const std::size_t rows = in->rows;
        if (qm.K != in->cols) {
          Fail(error, "graph: Linear '" + op.w + "' K mismatch");
          return false;
        }
        if (!engine_->Gemm(in->v.data(), rows, qm, outs, &st->npu_ms, error))
          return false;
        for (std::size_t j = 0; j < outs.size(); ++j)
          set(graph_.ops[index + j].out, std::move(data[j]), rows, outs[j].n);
        break;
      }
      if (UsesEngine(backend_) && !op.host_f32) {
        const auto& qm = held_->packed.at(op.w);
        N = qm.N;
        if (qm.K != in->cols) {
          Fail(error, "graph: Linear '" + op.w + "' K mismatch");
          return false;
        }
        out = Take(in->rows * N);
        if (backend_ == LinearBackend::kNpuDevice) {
          // One upload per input buffer (q, k and v share theirs); the result
          // comes straight back.
          DevIn& di = dev_in_[op.in];
          if (di.m.bo == nullptr || di.gen != in->gen) {
            if (!dev_->Upload(in->v.data(), in->rows, in->cols, &di.m, error))
              return false;
            di.gen = in->gen;
          }
          const std::string key =
              std::to_string(in->rows) + ":" + std::to_string(N);
          NpuDeviceMatrix& dc = dev_out_[key];
          const NpuDeviceBias* db =
              op.b.empty() ? nullptr : &dev_bias_.at(op.b);
          if (!dev_->Run(di.m, qm, &dc, &st->npu_ms, error, db))
            return false;
          dev_->Download(dc, out.data());
        } else if (!engine_->Gemm(in->v.data(), in->rows, qm, out.data(), bias,
                                  &st->npu_ms, error)) {
          return false;
        }
      } else {
        const Tensor* wt = weights_->Find(op.w);
        const auto& w = held_->hostw.at(op.w);
        N = wt->rows;
        const std::size_t K = wt->cols;
        if (K != in->cols) {
          Fail(error, "graph: Linear '" + op.w + "' K mismatch");
          return false;
        }
        out.assign(in->rows * N, 0.0F);
        PoolFor(in->rows, [&](std::size_t r0, std::size_t r1) {
          for (std::size_t r = r0; r < r1; ++r) {
            const float* a = in->v.data() + r * K;
            for (std::size_t n = 0; n < N; ++n) {
              const float* b = w.data() + n * K;
              double acc = 0.0;
              for (std::size_t k = 0; k < K; ++k)
                acc += double(a[k]) * b[k];
              out[r * N + n] =
                  static_cast<float>(acc) + (bias != nullptr ? bias[n] : 0.0F);
            }
          }
        }, 4);
      }
      set(op.out, std::move(out), in->rows, N);
      break;
    }
    case OpKind::kAttention: {
      is_attn = true;
      Buf* q = input(op.in);
      Buf* k = input(op.in2);
      Buf* v = input(op.in3);
      if (q == nullptr || k == nullptr || v == nullptr)
        return false;
      const std::size_t n = q->rows;
      const std::size_t H = op.heads, KVH = op.kv_heads, hd = op.head_dim;
      if (H == 0 || KVH == 0 || hd == 0 || H % KVH != 0 || q->cols != H * hd ||
          k->cols != KVH * hd || v->cols != KVH * hd || k->rows != n ||
          v->rows != n || (hd % 2U) != 0) {
        Fail(error, "graph: Attention shape mismatch");
        return false;
      }
      const Segment whole{0, n, 0};
      const std::span<const Segment> segs =
          segs_.empty() ? std::span<const Segment>(&whole, 1) : segs_;
      if (segs.back().end != n) {
        Fail(error, "graph: Attention rows do not match the texts");
        return false;
      }
      // QK-norm (per-head RMSNorm) + RoPE rewrite Q, K and V in place when no
      // later op reads them, otherwise private copies.
      std::vector<float> own[3];
      const auto rows_of = [&](Buf* b, const std::string& name, int i,
                               bool changes) -> float* {
        const bool twice =
            (name == op.in) + (name == op.in2) + (name == op.in3) > 1;
        if (!changes || (!twice && !ReadLater(index, name)))
          return b->v.data();
        own[i] = Take(b->v.size());
        std::copy(b->v.begin(), b->v.end(), own[i].begin());
        return own[i].data();
      };
      const bool rotate = op.rope_theta > 0.0F;
      float* const qv = rows_of(q, op.in, 0, rotate || !op.w2.empty());
      float* const kv = rows_of(k, op.in2, 1, rotate || !op.w3.empty());
      float* const vv = rows_of(v, op.in3, 2, op.v_norm);
      const float* cos_sin = nullptr;
      const std::size_t h2 = hd / 2;
      if (rotate) {
        std::size_t longest = 0;
        for (const Segment& s : segs)
          longest = std::max(longest, s.prefix + s.end - s.begin);
        // cos then sin per row; kept across layers and requests.
        std::vector<float>& tab = rope_tables_[{op.rope_theta, hd}];
        if (const std::size_t have = tab.size() / hd; have < longest) {
          tab.resize(longest * hd);
          PoolFor(
              longest - have,
              [&](std::size_t r0, std::size_t r1) {
                for (std::size_t r = have + r0; r < have + r1; ++r) {
                  for (std::size_t i = 0; i < h2; ++i) {
                    const float inv_freq = static_cast<float>(
                        std::pow(static_cast<double>(op.rope_theta),
                                 -2.0 * static_cast<double>(i) /
                                     static_cast<double>(hd)));
                    const double ang = static_cast<double>(r) * inv_freq;
                    tab[r * hd + i] = static_cast<float>(std::cos(ang));
                    tab[r * hd + h2 + i] = static_cast<float>(std::sin(ang));
                  }
                }
              },
              16);
        }
        cos_sin = tab.data();
      }
      const auto prepare = [&](float* row, std::size_t heads,
                               const std::string& w, bool norm,
                               const float* cs) {
        const float* scale_row =
            w.empty() ? nullptr : held_->small.at(w).data();
        for (std::size_t h = 0; h < heads; ++h, row += hd) {
          if (norm)
            RmsNormRow(row, scale_row, hd, op.eps, 1.0F, row);
          if (cs == nullptr)
            continue;
          for (std::size_t i = 0; i < h2; ++i) {
            const float a = row[i], b = row[i + h2];
            row[i] = a * cs[i] - b * cs[h2 + i];
            row[i + h2] = b * cs[i] + a * cs[h2 + i];
          }
        }
      };
      for (const Segment& seg : segs) {
        PoolFor(
            seg.end - seg.begin,
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = seg.begin + r0; r < seg.begin + r1; ++r) {
                const float* cs =
                    rotate ? cos_sin + (seg.prefix + r - seg.begin) * hd
                           : nullptr;
                if (rotate || !op.w2.empty())
                  prepare(qv + r * H * hd, H, op.w2, !op.w2.empty(), cs);
                if (rotate || !op.w3.empty())
                  prepare(kv + r * KVH * hd, KVH, op.w3, !op.w3.empty(), cs);
                if (op.v_norm)
                  prepare(vv + r * KVH * hd, KVH, "", true, nullptr);
              }
            },
            16);
      }
      HostAttentionParams ap;
      if (segs.back().prefix > 0) {
        // Keep the prefix rows this run computed next to the cached ones.
        PrefixKv& kept = prefix_kv_[index];
        const std::size_t width = KVH * hd;
        for (auto [store, from] : {std::pair{&kept.k, kv}, {&kept.v, vv}}) {
          store->resize((prefix_have_ + prefix_rows_) * width);
          std::copy(from, from + prefix_rows_ * width,
                    store->begin() + prefix_have_ * width);
        }
        ap.prefix_k = kept.k.data();
        ap.prefix_v = kept.v.data();
      }
      const float scale = op.attn_scale >= 0.0F
                              ? op.attn_scale
                              : 1.0F / std::sqrt(static_cast<float>(hd));
      std::vector<float> ctx = Take(n * H * hd);
      ap.n = n;
      ap.heads = H;
      ap.kv_heads = KVH;
      ap.head_dim = hd;
      ap.scale = scale;
      ap.causal = op.causal;
      ap.window = op.window;
      ap.segments = segs;
      HostAttention(qv, kv, vv, ap, ctx.data());
      for (std::vector<float>& o : own)
        if (o.capacity() != 0)
          spare_.push_back(std::move(o));
      set(op.out, std::move(ctx), n, H * hd);
      break;
    }
    case OpKind::kGelu: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      std::vector<float> out = Take(in->v.size());
      PoolFor(out.size(), [&](std::size_t b, std::size_t e) {
        GeluErf(in->v.data() + b, out.data() + b, e - b);
      }, 4096);
      set(op.out, std::move(out), in->rows, in->cols);
      break;
    }
    case OpKind::kSwiGlu: {
      Buf* g = input(op.in);
      Buf* u = input(op.in2);
      if (g == nullptr || u == nullptr)
        return false;
      if (g->v.size() != u->v.size()) {
        Fail(error, "graph: SwiGlu shape mismatch");
        return false;
      }
      std::vector<float> out = Take(g->v.size());
      PoolFor(
          out.size(),
          [&](std::size_t b, std::size_t e) {
            dit::SwigluRow(g->v.data() + b, u->v.data() + b, out.data() + b,
                           e - b);
          },
          4096);
      set(op.out, std::move(out), g->rows, g->cols);
      break;
    }
    case OpKind::kGlu: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      const std::size_t n = in->cols / 2;
      if (in->cols != 2 * n) {
        Fail(error, "graph: Glu needs an even number of columns");
        return false;
      }
      std::vector<float> out = Take(in->rows * n);
      PoolFor(
          in->rows,
          [&](std::size_t r0, std::size_t r1) {
            for (std::size_t r = r0; r < r1; ++r) {
              const float* a = in->v.data() + r * 2 * n;
              GluRow(a, a + n, out.data() + r * n, n);
            }
          },
          8);
      set(op.out, std::move(out), in->rows, n);
      break;
    }
    case OpKind::kDepthwiseSilu: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      const std::size_t n = in->cols;
      const std::vector<float>& w = held_->small.at(op.w);
      const float* bias = op.b.empty() ? nullptr : held_->small.at(op.b).data();
      const std::size_t taps = w.size() / n;
      if (taps * n != w.size() || taps % 2 == 0) {
        Fail(error, "graph: DepthwiseSilu shape mismatch");
        return false;
      }
      const Segment whole{0, in->rows, 0};
      const std::span<const Segment> segs =
          segs_.empty() ? std::span<const Segment>(&whole, 1) : segs_;
      std::vector<float> out = Take(in->rows * n);
      for (const Segment& seg : segs)
        PoolFor(
            seg.end - seg.begin,
            [&](std::size_t r0, std::size_t r1) {
              for (std::size_t r = seg.begin + r0; r < seg.begin + r1; ++r) {
                float* y = out.data() + r * n;
                if (bias == nullptr)
                  std::fill_n(y, n, 0.0F);
                else
                  std::copy_n(bias, n, y);
                for (std::size_t k = 0; k < taps; ++k) {
                  const std::size_t at = r + k;  // row + taps / 2
                  if (at >= seg.begin + taps / 2 && at < seg.end + taps / 2)
                    AddProductRow(in->v.data() + (at - taps / 2) * n,
                                  w.data() + k * n, y, n);
                }
                SiluRow(y, y, n);
              }
            },
            8);
      set(op.out, std::move(out), in->rows, n);
      break;
    }
    case OpKind::kGeGlu: {
      Buf* g = input(op.in);
      Buf* u = input(op.in2);
      if (g == nullptr || u == nullptr)
        return false;
      if (g->v.size() != u->v.size()) {
        Fail(error, "graph: GeGlu shape mismatch");
        return false;
      }
      std::vector<float> out = Take(g->v.size());
      GeGlu(g->v.data(), u->v.data(), out.data(), out.size());
      set(op.out, std::move(out), g->rows, g->cols);
      break;
    }
    case OpKind::kResidual: {
      Buf* a = input(op.in);
      Buf* b = input(op.in2);
      if (a == nullptr || b == nullptr)
        return false;
      if (a->v.size() != b->v.size()) {
        Fail(error, "graph: Residual shape mismatch");
        return false;
      }
      std::vector<float> out = Take(a->v.size());
      PoolFor(
          out.size(),
          [&](std::size_t i0, std::size_t i1) {
            for (std::size_t i = i0; i < i1; ++i)
              out[i] = (a->v[i] + b->v[i]) * op.scale;
          },
          16384);
      set(op.out, std::move(out), a->rows, a->cols);
      break;
    }
    case OpKind::kPool: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      const std::size_t d = in->cols;
      const Segment whole{0, in->rows, 0};
      const std::span<const Segment> texts =
          segs_.empty() ? std::span<const Segment>(&whole, 1)
                        : std::span<const Segment>(segs_).subspan(skip_texts_);
      std::vector<float> out(texts.size() * d, 0.0F);
      for (std::size_t t = 0; t < texts.size(); ++t) {
        const auto [first, last, prefix] = texts[t];
        float* y = out.data() + t * d;
        if (op.pool != PoolMode::kMean) {
          const std::size_t r = op.pool == PoolMode::kCls ? first : last - 1;
          std::copy_n(in->v.begin() + r * d, d, y);
          continue;
        }
        for (std::size_t r = first; r < last; ++r)
          for (std::size_t c = 0; c < d; ++c)
            y[c] += in->v[r * d + c];
        for (std::size_t c = 0; c < d; ++c)
          y[c] /= static_cast<float>(last - first);
      }
      const std::size_t rows = texts.size();
      set(op.out, std::move(out), rows, d);
      break;
    }
    case OpKind::kL2Norm: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      std::vector<float> out = in->v;
      for (std::size_t r = 0; r < in->rows; ++r) {
        // the one shared implementation (also the engine library's host kL2Norm op)
        if (!(core::embedding::L2Normalize(
                  std::span<float>(out.data() + r * in->cols, in->cols)) > 0.0)) {
          Fail(error, "graph: L2Norm of zero vector");
          return false;
        }
      }
      set(op.out, std::move(out), in->rows, in->cols);
      break;
    }
    case OpKind::kRowDot: {
      Buf* in = input(op.in);
      if (in == nullptr)
        return false;
      const Tensor* w = weights_->Find(op.w);
      if (w->cols != in->cols) {
        Fail(error, "graph: RowDot width mismatch");
        return false;
      }
      const std::size_t rows = in->rows, probes = op.ids.size();
      std::vector<float> out(rows * probes);
      std::vector<float> row(w->cols);
      for (std::size_t j = 0; j < op.ids.size(); ++j) {
        if (op.ids[j] >= w->rows) {
          Fail(error, "graph: RowDot id out of range");
          return false;
        }
        w->ReadRow(op.ids[j], row.data());
        for (std::size_t r = 0; r < rows; ++r) {
          const float* x = in->v.data() + r * w->cols;
          double acc = 0.0;
          for (std::size_t c = 0; c < w->cols; ++c)
            acc += double(x[c]) * row[c];
          out[r * probes + j] = static_cast<float>(acc);
        }
      }
      set(op.out, std::move(out), rows, probes);
      break;
    }
  }
  const double ms = MsSince(t0);
  {
    struct KindStats {
      double ms[32]{};
      unsigned long n[32]{};
      ~KindStats() {
        if (std::getenv("MBUFO_NPU_KIND_STATS") == nullptr) return;
        for (int i = 0; i < 32; ++i)
          if (n[i] != 0)
            std::fprintf(stderr, "[kind-stats] kind=%d ms=%.1f calls=%lu\n", i, ms[i], n[i]);
      }
    };
    static KindStats ks;
    ks.ms[static_cast<int>(op.kind) & 31] += ms;
    ++ks.n[static_cast<int>(op.kind) & 31];
  }
  if (is_linear) {
    st->linear_ms += ms;
  } else if (is_attn) {
    st->attention_ms += ms;
  } else {
    st->other_host_ms += ms;
  }
  return ok;
}

// ----------------------------------------------------------- shared engine --

namespace {
std::mutex g_engine_mu;
std::weak_ptr<NpuQuantGemmEngine> g_engine;
}  // namespace

std::shared_ptr<NpuQuantGemmEngine> SharedQuantEngine(std::string* error) {
  std::lock_guard<std::mutex> lock(g_engine_mu);
  if (auto e = g_engine.lock())
    return e;
  auto e = std::make_shared<NpuQuantGemmEngine>();
  if (!e->Init("", error))
    return nullptr;
  g_engine = e;
  return e;
}

bool SharedQuantEngineIdle() {
  std::lock_guard<std::mutex> lock(g_engine_mu);
  return g_engine.expired();
}

void ReleaseSharedQuantEngine() {
  std::lock_guard<std::mutex> lock(g_engine_mu);
  g_engine.reset();
}

}  // namespace mbufo::core::npu::graph

namespace mbufo::core::npu::graph {

void GraphExecutor::Release() {
  std::lock_guard<std::mutex> lock(mu_);
  prepared_ = false;
  held_ = std::make_shared<Held>();  // a lane may still use the old one
  bufs_.clear();
  spare_.clear();
  prefix_ids_.clear();
  prefix_kv_.clear();
  dev_in_.clear();
  dev_out_.clear();
  dev_bias_.clear();
  dev_.reset();
  engine_.reset();
}

}  // namespace mbufo::core::npu::graph
