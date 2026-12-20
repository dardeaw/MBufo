#include "src/core/compute/npu/engine/npu_paddle_graph.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <numeric>
#include <sstream>

#include "src/core/compute/npu/npu_host_threads.hpp"
#include "src/core/compute/npu/npu_quant_gemm.hpp"
#include "src/core/compute/npu/npu_safetensors_bridge.hpp"

namespace mbufo::core::npu::engine {
namespace {

bool Fail(std::string* e, const std::string& m) {
  if (e != nullptr) *e = m;
  return false;
}

std::size_t Numel(const std::vector<std::int64_t>& s) {
  std::size_t n = 1;
  for (const auto d : s) n *= static_cast<std::size_t>(d);
  return n;
}

std::vector<double> NumList(const json::Value& v) {
  std::vector<double> out;
  if (v.is_number()) out.push_back(v.as_double());
  else if (v.is_array())
    for (const auto& x : v.items()) out.push_back(x.as_double());
  return out;
}

}  // namespace

double PaddleNode::AttrNum(const char* k, double def) const {
  const json::Value* v = attrs.find(k);
  return v == nullptr ? def : v->as_double(def);
}
std::vector<double> PaddleNode::AttrList(const char* k) const {
  const json::Value* v = attrs.find(k);
  return v == nullptr ? std::vector<double>{} : NumList(*v);
}
std::string PaddleNode::AttrStr(const char* k) const {
  const json::Value* v = attrs.find(k);
  return v == nullptr ? std::string() : v->get_str();
}
bool PaddleNode::AttrBool(const char* k, bool def) const {
  const json::Value* v = attrs.find(k);
  return v == nullptr ? def : v->as_bool(def);
}

std::shared_ptr<const PaddleGraph> PaddleGraph::Load(const std::string& dir, std::string* error) {
  std::ifstream js(dir + "/graph.json", std::ios::binary);
  if (!js) { Fail(error, "cannot open " + dir + "/graph.json"); return nullptr; }
  std::stringstream ss;
  ss << js.rdbuf();
  auto g = std::make_shared<PaddleGraph>();
  try {
    const json::Value root = json::parse(ss.str());
    const json::Value* nodes = root.find("nodes");
    if (nodes == nullptr || !nodes->is_array()) { Fail(error, "graph.json has no nodes"); return nullptr; }
    for (const auto& n : nodes->items()) {
      PaddleNode pn;
      pn.op = n.find("op") != nullptr ? n.find("op")->get_str() : "";
      if (const json::Value* a = n.find("attrs")) pn.attrs = *a;
      if (const json::Value* in = n.find("in"))
        for (const auto& r : in->items()) {
          PaddleRef ref;
          if (r.is_string()) { ref.name = r.str(); }
          else if (const json::Value* p = r.find("param")) { ref.kind = PaddleRef::Kind::kParam; ref.name = p->get_str(); }
          else if (const json::Value* c = r.find("const")) {
            ref.kind = PaddleRef::Kind::kConst;
            ref.scalar = c->is_number();
            ref.num = NumList(*c);
          }
          pn.in.push_back(std::move(ref));
        }
      if (const json::Value* out = n.find("out"))
        for (const auto& o : out->items()) pn.out.push_back(o.str());
      g->nodes.push_back(std::move(pn));
    }
  } catch (const std::exception& ex) {
    Fail(error, std::string("graph.json: ") + ex.what());
    return nullptr;
  }
  auto idx = SafetensorsIndex::Open(dir + "/model.safetensors", error);
  if (!idx) return nullptr;
  for (const auto& e : idx->entries()) {
    if (e.dtype != "F32") { Fail(error, "parameter " + e.name + " is not F32"); return nullptr; }
    std::vector<std::uint8_t> raw;
    if (!idx->ReadChunk(e, 0, static_cast<std::size_t>(e.ByteSize()), raw, error)) return nullptr;
    PaddleParam p;
    for (const auto d : e.shape) p.shape.push_back(static_cast<std::int64_t>(d));
    p.data.resize(raw.size() / sizeof(float));
    std::memcpy(p.data.data(), raw.data(), raw.size());
    g->params.emplace(e.name, std::move(p));
  }
  return g;
}

PaddleGraphRunner::PaddleGraphRunner(std::shared_ptr<const PaddleGraph> graph, const NpuOpLibrary* lib, PaddleRunOptions opt)
    : graph_(std::move(graph)), lib_(lib), opt_(opt) {
  // a combined list keeps its members alive until the node that consumes the list
  for (std::size_t i = 0; i < graph_->nodes.size(); ++i) {
    const auto& nd = graph_->nodes[i];
    for (const auto& r : nd.in)
      if (r.kind == PaddleRef::Kind::kVar) {
        last_use_[r.name] = i;
        const auto m = combine_members_.find(r.name);
        if (m != combine_members_.end())
          for (const auto& member : m->second) last_use_[member] = i;
      }
    if (nd.op == "combine" && !nd.out.empty())
      for (const auto& r : nd.in)
        if (r.kind == PaddleRef::Kind::kVar) combine_members_[nd.out[0]].push_back(r.name);
  }
}

bool PaddleGraphRunner::Find(std::string_view name, WeightView* out) const {
  const auto sy = synth_.find(std::string(name));
  if (sy != synth_.end()) {
    const auto& v = transposed_.at(std::string(name));
    out->data = v.data();
    out->rows = sy->second.first;
    out->cols = sy->second.second;
    return true;
  }
  const auto it = graph_->params.find(std::string(name));
  if (it == graph_->params.end()) return false;
  const auto& p = it->second;
  out->data = p.data.data();
  out->rows = p.shape.empty() ? 1 : static_cast<std::size_t>(p.shape[0]);
  out->cols = out->rows == 0 ? 0 : p.data.size() / out->rows;
  return true;
}

NpuTensor* PaddleGraphRunner::Get(const std::string& name) {
  const auto it = vals_.find(name);
  return it == vals_.end() ? nullptr : &it->second.t;
}
NpuTensor* PaddleGraphRunner::Put(const std::string& name) { return &vals_[name].t; }
PaddleGraphRunner::Val* PaddleGraphRunner::NewVar(const std::string& name) { return &vals_[name]; }

void PaddleGraphRunner::Fix2d(Val* v) {
  if (v->nhwc) {
    v->t.cols = static_cast<std::size_t>(v->shape[1]);
    v->t.rows = static_cast<std::size_t>(v->shape[2] * v->shape[3]);
  } else if (!v->shape.empty() && v->shape.back() > 0) {
    v->t.cols = static_cast<std::size_t>(v->shape.back());
    v->t.rows = v->t.host.size() / v->t.cols;
  } else {
    v->t.rows = 1;
    v->t.cols = v->t.host.size();
  }
  v->t.where = Device::kHost;
}

void PaddleGraphRunner::ToLogical(Val* v) {
  if (!v->nhwc) return;
  const std::size_t C = static_cast<std::size_t>(v->shape[1]), P = static_cast<std::size_t>(v->shape[2] * v->shape[3]);
  std::vector<float> y(v->t.host.size());
  const float* x = v->t.host.data();
  PoolFor(C, [&](std::size_t b, std::size_t e) {
    for (std::size_t c = b; c < e; ++c)
      for (std::size_t p = 0; p < P; ++p) y[c * P + p] = x[p * C + c];
  }, 8);
  v->t.host = std::move(y);
  v->nhwc = false;
  Fix2d(v);
}

bool PaddleGraphRunner::ToNhwc(Val* v) {
  if (v->nhwc) return true;
  if (v->shape.size() != 4 || v->shape[0] != 1) return false;
  const std::size_t C = static_cast<std::size_t>(v->shape[1]), P = static_cast<std::size_t>(v->shape[2] * v->shape[3]);
  std::vector<float> y(v->t.host.size());
  const float* x = v->t.host.data();
  PoolFor(P, [&](std::size_t b, std::size_t e) {
    for (std::size_t p = b; p < e; ++p)
      for (std::size_t c = 0; c < C; ++c) y[p * C + c] = x[c * P + p];
  }, 64);
  v->t.host = std::move(y);
  v->nhwc = true;
  Fix2d(v);
  return true;
}

PaddleGraphRunner::Val* PaddleGraphRunner::Var(const PaddleRef& r, std::string* error) {
  if (r.kind == PaddleRef::Kind::kVar) {
    const auto it = vals_.find(r.name);
    if (it == vals_.end()) { Fail(error, "undefined variable " + r.name); return nullptr; }
    return &it->second;
  }
  if (r.kind == PaddleRef::Kind::kParam) {
    auto it = param_vals_.find(r.name);
    if (it == param_vals_.end()) {
      const auto p = graph_->params.find(r.name);
      if (p == graph_->params.end()) { Fail(error, "missing parameter " + r.name); return nullptr; }
      Val v;
      v.shape = p->second.shape;
      v.t.host = p->second.data;
      Fix2d(&v);
      it = param_vals_.emplace(r.name, std::move(v)).first;
    }
    return &it->second;
  }
  // a constant: a number (shape []) or a list (an integer vector)
  Val& v = vals_["#const" + std::to_string(reinterpret_cast<std::uintptr_t>(&r))];
  v = Val{};
  v.ints = !r.scalar;
  for (const double d : r.num) v.t.host.push_back(static_cast<float>(d));
  if (r.scalar) v.shape = {};
  else v.shape = {static_cast<std::int64_t>(r.num.size())};
  Fix2d(&v);
  return &v;
}

bool PaddleGraphRunner::CallOp(std::size_t index, OpSpec spec, Device dev, std::size_t h, std::size_t w, std::string* error) {
  const auto key = std::make_tuple(index, h, w, static_cast<int>(dev));
  auto it = cache_.find(key);
  if (it == cache_.end()) {
    Prepared p;
    p.spec = std::move(spec);
    p.op = lib_->Create(p.spec, dev);
    if (!p.op) return Fail(error, std::string("no ") + DeviceName(dev) + " implementation of " + OpKindName(p.spec.kind));
    OpPrepareContext pc{opt_.runtime, this};
    if (!p.op->Prepare(p.spec, pc, error)) return false;
    it = cache_.emplace(key, std::move(p)).first;
  }
  OpRunContext rc{this, {}};
  return it->second.op->Run(it->second.spec, rc, error);
}

std::vector<std::int64_t> PaddleGraphRunner::ResolveShape(const std::vector<std::int64_t>& from, std::vector<double> to) {
  std::vector<std::int64_t> out;
  std::int64_t known = 1;
  int infer = -1;
  for (std::size_t i = 0; i < to.size(); ++i) {
    std::int64_t d = static_cast<std::int64_t>(to[i]);
    if (d == 0) d = i < from.size() ? from[i] : 1;
    if (d == -1) infer = static_cast<int>(i);
    else known *= d;
    out.push_back(d);
  }
  if (infer >= 0) {
    std::int64_t total = 1;
    for (const auto d : from) total *= d;
    out[static_cast<std::size_t>(infer)] = known == 0 ? 0 : total / known;
  }
  return out;
}

namespace {

/// Row-major permutation of an N-d tensor.
std::vector<float> Permute(const std::vector<float>& x, const std::vector<std::int64_t>& shape, const std::vector<int>& perm,
                           std::vector<std::int64_t>* out_shape) {
  const std::size_t nd = shape.size();
  out_shape->assign(nd, 0);
  for (std::size_t i = 0; i < nd; ++i) (*out_shape)[i] = shape[static_cast<std::size_t>(perm[i])];
  std::vector<std::size_t> in_stride(nd, 1), out_stride(nd, 1);
  for (std::size_t i = nd; i-- > 1;) in_stride[i - 1] = in_stride[i] * static_cast<std::size_t>(shape[i]);
  for (std::size_t i = nd; i-- > 1;) out_stride[i - 1] = out_stride[i] * static_cast<std::size_t>((*out_shape)[i]);
  std::vector<float> y(x.size());
  const std::size_t n = x.size();
  PoolFor(n, [&](std::size_t b, std::size_t e) {
    for (std::size_t o = b; o < e; ++o) {
      std::size_t rem = o, src = 0;
      for (std::size_t i = 0; i < nd; ++i) {
        const std::size_t idx = rem / out_stride[i];
        rem %= out_stride[i];
        src += idx * in_stride[static_cast<std::size_t>(perm[i])];
      }
      y[o] = x[src];
    }
  }, 4096);
  return y;
}

}  // namespace

bool PaddleGraphRunner::Run(const PaddleTensor& input, std::vector<PaddleTensor>* outputs, std::string* error) {
  vals_.clear();
  fetched_.clear();
  input_ = &input;
  for (std::size_t i = 0; i < graph_->nodes.size(); ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    prof_tag_.clear();
    std::string e;
    if (!Exec(i, &e)) return Fail(error, "node " + std::to_string(i) + " (" + graph_->nodes[i].op + "): " + e);
    if (opt_.profile)
      profile_ms_[graph_->nodes[i].op + prof_tag_] += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    for (const auto& r : graph_->nodes[i].in)
      if (r.kind == PaddleRef::Kind::kVar && last_use_[r.name] == i) vals_.erase(r.name);
  }
  for (auto it = vals_.begin(); it != vals_.end();)
    it = (it->first.rfind("#const", 0) == 0 || it->first.rfind("#param:", 0) == 0) ? vals_.erase(it) : std::next(it);
  *outputs = std::move(fetched_);
  return true;
}

bool PaddleGraphRunner::Exec(std::size_t index, std::string* e) {
  const PaddleNode& n = graph_->nodes[index];
  const std::string& op = n.op;
  auto in = [&](std::size_t i) -> Val* { return i < n.in.size() ? Var(n.in[i], e) : nullptr; };
  const std::string out0 = n.out.empty() ? std::string() : n.out[0];

  if (op == "data") {
    Val* v = NewVar(out0);
    v->shape = input_->shape;
    v->t.host = input_->data;
    Fix2d(v);
    return true;
  }
  if (op == "fetch") {
    Val* x = in(0);
    if (x == nullptr) return false;
    ToLogical(x);
    fetched_.push_back({x->shape, x->t.host});
    return true;
  }
  if (op == "conv2d" || op == "depthwise_conv2d") {
    Val* x = in(0);
    if (x == nullptr || n.in.size() < 2 || n.in[1].kind != PaddleRef::Kind::kParam) return Fail(e, "conv needs a parameter weight");
    if (!ToNhwc(x)) return Fail(e, "conv input is not an NCHW image");
    const auto& wp = graph_->params.at(n.in[1].name);
    const std::size_t cin = static_cast<std::size_t>(x->shape[1]), H = static_cast<std::size_t>(x->shape[2]), W = static_cast<std::size_t>(x->shape[3]);
    const std::size_t cout = static_cast<std::size_t>(wp.shape[0]), kh = static_cast<std::size_t>(wp.shape[2]), kw = static_cast<std::size_t>(wp.shape[3]);
    const auto st = n.AttrList("strides"), pd = n.AttrList("paddings"), dl = n.AttrList("dilations");
    if ((!dl.empty() && (dl[0] != 1 || dl[1] != 1))) return Fail(e, "dilated conv is not supported");
    const bool same = n.AttrStr("padding_algorithm") == "SAME";
    const std::size_t sh = static_cast<std::size_t>(st.at(0)), sw = static_cast<std::size_t>(st.at(1));
    const std::size_t groups = static_cast<std::size_t>(n.AttrNum("groups", 1));
    OpSpec s{OpKind::kConv, "conv" + std::to_string(index), {n.in[0].name}, {out0}, {n.in[1].name}, {}};
    if (n.in.size() > 2 && n.in[2].kind == PaddleRef::Kind::kParam) s.weights.push_back(n.in[2].name);
    s.attrs = {{"h", double(H)}, {"w", double(W)}, {"cin", double(cin)}, {"cout", double(cout)}, {"kh", double(kh)}, {"kw", double(kw)},
               {"stride_h", double(sh)}, {"stride_w", double(sw)}, {"groups", double(groups)}, {"pad_mode", same ? 1.0 : 0.0},
               {"pad_h", pd.empty() ? 0.0 : pd[0]}, {"pad_w", pd.size() < 2 ? 0.0 : pd[1]}};
    std::size_t Ho, Wo;
    if (same) { Ho = (H + sh - 1) / sh; Wo = (W + sw - 1) / sw; }
    else {
      Ho = (H + 2 * static_cast<std::size_t>(pd.at(0)) - kh) / sh + 1;
      Wo = (W + 2 * static_cast<std::size_t>(pd.at(1)) - kw) / sw + 1;
    }
    Device dev = Device::kHost;
    if (groups == 1 && opt_.runtime != nullptr && opt_.npu_conv_max_pixels > 0 && Ho * Wo <= opt_.npu_conv_max_pixels &&
        Ho * Wo * cin * cout * kh * kw >= opt_.npu_conv_min_macs && lib_->Has(OpKind::kConv, Device::kNpu))
      dev = Device::kNpu;
    s.in[0] = n.in[0].name;
    if (dev == Device::kNpu) prof_tag_ = "/npu";
    if (!CallOp(index, std::move(s), dev, H, W, e)) return false;
    Val* y = &vals_[out0];
    y->shape = {1, static_cast<std::int64_t>(cout), static_cast<std::int64_t>(Ho), static_cast<std::int64_t>(Wo)};
    y->nhwc = true;
    Fix2d(y);
    return true;
  }
  if (op == "conv2d_transpose") {
    Val* x = in(0);
    if (x == nullptr || !ToNhwc(x)) return Fail(e, "conv2d_transpose input");
    const auto& wp = graph_->params.at(n.in[1].name);
    const auto st = n.AttrList("strides");
    OpSpec s{OpKind::kConvTranspose, "convt" + std::to_string(index), {n.in[0].name}, {out0}, {n.in[1].name}, {}};
    s.attrs = {{"h", double(x->shape[2])}, {"w", double(x->shape[3])}, {"cin", double(wp.shape[0])}, {"cout", double(wp.shape[1])},
               {"kh", double(wp.shape[2])}, {"kw", double(wp.shape[3])}, {"stride", st.empty() ? 1.0 : st[0]}};
    if (!CallOp(index, std::move(s), Device::kHost, static_cast<std::size_t>(x->shape[2]), static_cast<std::size_t>(x->shape[3]), e)) return false;
    Val* y = &vals_[out0];
    y->shape = {1, wp.shape[1], x->shape[2] * wp.shape[2], x->shape[3] * wp.shape[3]};
    y->nhwc = true;
    Fix2d(y);
    return true;
  }
  if (op == "relu" || op == "swish" || op == "sigmoid" || op == "scale" || op == "affine") {
    Val* x = in(0);
    if (x == nullptr) return false;
    OpSpec s{op == "relu" ? OpKind::kRelu : op == "swish" ? OpKind::kSilu : op == "sigmoid" ? OpKind::kSigmoid
                                                                           : op == "scale" ? OpKind::kScale : OpKind::kAffine,
             op + std::to_string(index), {n.in[0].name}, {out0}, {}, {}};
    if (op == "scale") {
      if (n.in.size() < 2) return Fail(e, "scale without a factor");
      s.attrs = {{"scale", n.in[1].num.empty() ? 1.0 : n.in[1].num[0]}, {"bias", n.AttrNum("bias", 0.0)}};
    } else if (op == "affine") {
      if (!ToNhwc(x)) return Fail(e, "affine input is not an NCHW image");
      s.weights = {n.in[1].name, n.in[2].name};
    }
    const auto shape = x->shape;
    const bool nhwc = x->nhwc;
    if (!CallOp(index, std::move(s), Device::kHost, 0, 0, e)) return false;
    Val* y = &vals_[out0];
    y->shape = shape;
    y->nhwc = nhwc || op == "affine";
    Fix2d(y);
    return true;
  }
  if (op == "dropout" || op == "assign") {  // inference: identity
    Val* x = in(0);
    if (x == nullptr) return false;
    Val copy = *x;
    vals_[out0] = std::move(copy);
    return true;
  }
  if (op == "pool2d") {
    Val* x = in(0);
    if (x == nullptr || !ToNhwc(x)) return Fail(e, "pool2d input");
    if (n.in.size() < 2 || n.in[1].num.size() < 2) return Fail(e, "pool2d needs a constant kernel size");
    const std::size_t C = static_cast<std::size_t>(x->shape[1]), H = static_cast<std::size_t>(x->shape[2]), W = static_cast<std::size_t>(x->shape[3]);
    const std::size_t kh = static_cast<std::size_t>(n.in[1].num[0]), kw = static_cast<std::size_t>(n.in[1].num[1]);
    const auto st = n.AttrList("strides"), pd = n.AttrList("paddings");
    const bool same = n.AttrStr("padding_algorithm") == "SAME", ceil_mode = n.AttrBool("ceil_mode");
    const std::size_t sh = static_cast<std::size_t>(st.at(0)), sw = static_cast<std::size_t>(st.at(1));
    if (n.AttrStr("pooling_type") == "max") {
      OpSpec s{OpKind::kMaxPool2d, "pool" + std::to_string(index), {n.in[0].name}, {out0}, {}, {}};
      s.attrs = {{"h", double(H)}, {"w", double(W)}, {"kh", double(kh)}, {"kw", double(kw)}, {"stride_h", double(sh)}, {"stride_w", double(sw)},
                 {"pad_h", pd.empty() ? 0.0 : pd[0]}, {"pad_w", pd.size() < 2 ? 0.0 : pd[1]}, {"pad_mode", same ? 1.0 : 0.0}, {"ceil_mode", ceil_mode ? 1.0 : 0.0}};
      if (!CallOp(index, std::move(s), Device::kHost, H, W, e)) return false;
      Val* y = &vals_[out0];
      std::size_t Ho, Wo;
      if (same) { Ho = (H + sh - 1) / sh; Wo = (W + sw - 1) / sw; }
      else {
        const std::size_t ph = static_cast<std::size_t>(pd.at(0)), pw = static_cast<std::size_t>(pd.at(1));
        Ho = (ceil_mode ? (H + 2 * ph - kh + sh - 1) / sh : (H + 2 * ph - kh) / sh) + 1;
        Wo = (ceil_mode ? (W + 2 * pw - kw + sw - 1) / sw : (W + 2 * pw - kw) / sw) + 1;
      }
      y->shape = {1, static_cast<std::int64_t>(C), static_cast<std::int64_t>(Ho), static_cast<std::int64_t>(Wo)};
      y->nhwc = true;
      Fix2d(y);
      return true;
    }
    // average pooling, explicit zero padding only (PP-OCRv5 rec: 3x2 stride (3,2))
    if (same || (!pd.empty() && (pd[0] != 0 || pd[1] != 0))) return Fail(e, "avg pool: only unpadded windows are implemented");
    const std::size_t Ho = (ceil_mode ? (H - kh + sh - 1) / sh : (H - kh) / sh) + 1, Wo = (ceil_mode ? (W - kw + sw - 1) / sw : (W - kw) / sw) + 1;
    std::vector<float> y(Ho * Wo * C);
    PoolFor(Ho, [&](std::size_t b, std::size_t en) {
      for (std::size_t oy = b; oy < en; ++oy)
        for (std::size_t ox = 0; ox < Wo; ++ox) {
          float* out = y.data() + (oy * Wo + ox) * C;
          std::fill(out, out + C, 0.0F);
          std::size_t cnt = 0;
          for (std::size_t ky = 0; ky < kh && oy * sh + ky < H; ++ky)
            for (std::size_t kx = 0; kx < kw && ox * sw + kx < W; ++kx) {
              const float* p = x->t.host.data() + ((oy * sh + ky) * W + ox * sw + kx) * C;
              for (std::size_t c = 0; c < C; ++c) out[c] += p[c];
              ++cnt;
            }
          for (std::size_t c = 0; c < C; ++c) out[c] /= static_cast<float>(cnt);
        }
    }, 4);
    Val* o = NewVar(out0);
    o->t.host = std::move(y);
    o->shape = {1, static_cast<std::int64_t>(C), static_cast<std::int64_t>(Ho), static_cast<std::int64_t>(Wo)};
    o->nhwc = true;
    Fix2d(o);
    return true;
  }
  if (op == "nearest_interp") {
    Val* x = in(0);
    if (x == nullptr || !ToNhwc(x)) return Fail(e, "nearest_interp input");
    const auto sc = n.AttrList("scale");
    if (sc.size() < 2 || sc[0] != sc[1] || sc[0] < 1) return Fail(e, "nearest_interp: only an equal integer scale is implemented");
    OpSpec s{OpKind::kUpsample, "up" + std::to_string(index), {n.in[0].name}, {out0}, {}, {{"h", double(x->shape[2])}, {"w", double(x->shape[3])}, {"scale", sc[0]}}};
    const auto shape = x->shape;
    if (!CallOp(index, std::move(s), Device::kHost, static_cast<std::size_t>(shape[2]), static_cast<std::size_t>(shape[3]), e)) return false;
    Val* y = &vals_[out0];
    y->shape = {1, shape[1], shape[2] * static_cast<std::int64_t>(sc[0]), shape[3] * static_cast<std::int64_t>(sc[0])};
    y->nhwc = true;
    Fix2d(y);
    return true;
  }
  if (op == "combine") {
    bool all_scalar = true;
    std::vector<float> nums;
    for (const auto& r : n.in) {
      if (r.kind == PaddleRef::Kind::kConst && r.scalar) { nums.push_back(static_cast<float>(r.num[0])); continue; }
      if (r.kind == PaddleRef::Kind::kVar) {
        Val* v = Var(r, e);
        if (v == nullptr) return false;
        if (v->ints && v->t.host.size() == 1) { nums.push_back(v->t.host[0]); continue; }
      }
      all_scalar = false;
      break;
    }
    Val* v = NewVar(out0);
    if (all_scalar) {
      v->ints = true;
      v->t.host = nums;
      v->shape = {static_cast<std::int64_t>(nums.size())};
      Fix2d(v);
    } else {
      for (const auto& r : n.in) {
        if (r.kind == PaddleRef::Kind::kParam) {  // a parameter in a tensor list (class token): keep a copy under a private name
          Val* p = Var(r, e);
          if (p == nullptr) return false;
          Val copy = *p;
          vals_["#param:" + r.name] = std::move(copy);
          v->list.push_back("#param:" + r.name);
        } else if (r.kind == PaddleRef::Kind::kVar) {
          v->list.push_back(r.name);
        } else {
          return Fail(e, "combine of mixed constants and tensors");
        }
      }
    }
    return true;
  }
  if (op == "stack") {
    Val* x = in(0);
    if (x == nullptr || !x->ints) return Fail(e, "stack is only implemented for integer lists");
    Val copy = *x;
    vals_[out0] = std::move(copy);
    return true;
  }
  if (op == "concat") {
    Val* lst = in(0);
    if (lst == nullptr || lst->list.empty() || n.in.size() < 2) return Fail(e, "concat needs a combined tensor list and an axis");
    const int axis = static_cast<int>(n.in[1].num.empty() ? 0 : n.in[1].num[0]);
    std::vector<Val*> parts;
    for (const auto& name : lst->list) {
      auto it = vals_.find(name);
      if (it == vals_.end()) return Fail(e, "concat input " + name + " missing");
      parts.push_back(&it->second);
    }
    const bool image = axis == 1 && parts[0]->shape.size() == 4;
    if (image) {
      for (Val* p : parts)
        if (!ToNhwc(p)) return Fail(e, "concat input is not an NCHW image");
      OpSpec s{OpKind::kConcat, "cat" + std::to_string(index), lst->list, {out0}, {}, {}};
      std::int64_t C = 0;
      for (Val* p : parts) C += p->shape[1];
      const auto shape = parts[0]->shape;
      if (!CallOp(index, std::move(s), Device::kHost, 0, 0, e)) return false;
      Val* y = &vals_[out0];
      y->shape = {1, C, shape[2], shape[3]};
      y->nhwc = true;
      Fix2d(y);
      return true;
    }
    // generic concat of logical row-major tensors
    for (Val* p : parts) ToLogical(p);
    auto shape = parts[0]->shape;
    const std::size_t ax = static_cast<std::size_t>(axis < 0 ? axis + int(shape.size()) : axis);
    std::int64_t total = 0;
    for (Val* p : parts) total += p->shape[ax];
    shape[ax] = total;
    std::size_t outer = 1, inner = 1;
    for (std::size_t i = 0; i < ax; ++i) outer *= static_cast<std::size_t>(shape[i]);
    for (std::size_t i = ax + 1; i < shape.size(); ++i) inner *= static_cast<std::size_t>(shape[i]);
    std::vector<float> y(Numel(shape));
    std::size_t off = 0;
    for (Val* p : parts) {
      const std::size_t chunk = static_cast<std::size_t>(p->shape[ax]) * inner;
      for (std::size_t o = 0; o < outer; ++o)
        std::memcpy(&y[(o * static_cast<std::size_t>(total) * inner) + off], &p->t.host[o * chunk], chunk * sizeof(float));
      off += chunk;
    }
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "add") {
    Val* a = in(0);
    Val* b = in(1);
    if (a == nullptr || b == nullptr) return false;
    if (a->shape == b->shape && a->nhwc == b->nhwc && !a->ints) {
      OpSpec s{OpKind::kResidual, "add" + std::to_string(index), {n.in[0].name, n.in[1].name}, {out0}, {}, {}};
      if (n.in[0].kind != PaddleRef::Kind::kVar || n.in[1].kind != PaddleRef::Kind::kVar) {
        // a parameter operand has no variable name: fall through to the broadcast path
      } else {
        const auto shape = a->shape;
        const bool nhwc = a->nhwc;
        if (!CallOp(index, std::move(s), Device::kHost, 0, 0, e)) return false;
        Val* y = &vals_[out0];
        y->shape = shape;
        y->nhwc = nhwc;
        Fix2d(y);
        return true;
      }
    }
    // broadcast: the smaller operand is per-channel ([1,C,1,1] / [C]) or per-last-dim
    const bool a_big = a->t.host.size() >= b->t.host.size();
    Val* big = a_big ? a : b;
    Val* small = a_big ? b : a;
    const std::size_t sn = small->t.host.size();
    std::vector<float> y(big->t.host.size());
    if (big->nhwc) {
      if (sn != static_cast<std::size_t>(big->shape[1])) return Fail(e, "add: cannot broadcast onto an NHWC tensor");
      const std::size_t C = sn;
      PoolFor(y.size() / C, [&](std::size_t b, std::size_t en) {
        for (std::size_t r = b; r < en; ++r)
          for (std::size_t cc = 0; cc < C; ++cc) y[r * C + cc] = big->t.host[r * C + cc] + small->t.host[cc];
      }, 64);
    } else if (small->shape.size() == 4 && big->shape.size() == 4 && small->shape[2] == 1 && small->shape[3] == 1) {
      const std::size_t P = static_cast<std::size_t>(big->shape[2] * big->shape[3]);
      for (std::size_t i = 0; i < y.size(); ++i) y[i] = big->t.host[i] + small->t.host[(i / P) % sn];
    } else if (!big->shape.empty() && static_cast<std::size_t>(big->shape.back()) == sn) {
      PoolFor(y.size() / sn, [&](std::size_t b, std::size_t en) {
        for (std::size_t r = b; r < en; ++r)
          for (std::size_t cc = 0; cc < sn; ++cc) y[r * sn + cc] = big->t.host[r * sn + cc] + small->t.host[cc];
      }, 64);
    } else if (a->shape == b->shape) {
      ToLogical(a);
      ToLogical(b);
      PoolFor(y.size(), [&](std::size_t lo, std::size_t hi) {
        for (std::size_t i = lo; i < hi; ++i) y[i] = a->t.host[i] + b->t.host[i];
      }, 8192);
    } else {
      return Fail(e, "add: unsupported broadcast");
    }
    const auto shape = big->shape;
    const bool nhwc = big->nhwc;
    Val* v = NewVar(out0);
    v->shape = shape;
    v->nhwc = nhwc;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "gelu") {  // approximate = true: tanh form (SigLIP), false: erf (InternViT)
    Val* x = in(0);
    if (x == nullptr) return false;
    const bool tanh_form = n.AttrBool("approximate");
    std::vector<float> y(x->t.host.size());
    const float* xp = x->t.host.data();
    PoolFor(y.size(), [&](std::size_t b, std::size_t en) {
      for (std::size_t i = b; i < en; ++i) {
        const float v = xp[i];
        y[i] = tanh_form ? 0.5F * v * (1.0F + std::tanh(0.7978845608028654F * (v + 0.044715F * v * v * v)))
                         : 0.5F * v * (1.0F + std::erf(v * 0.7071067811865476F));
      }
    }, 4096);
    Val* v = NewVar(out0);
    v->shape = x->shape;
    v->nhwc = x->nhwc;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "multiply") {  // x * per-last-dim parameter (layer scale) or same-shape tensor
    Val* a = in(0);
    Val* b = in(1);
    if (a == nullptr || b == nullptr) return false;
    ToLogical(a);
    ToLogical(b);
    Val* big = a->t.host.size() >= b->t.host.size() ? a : b;
    Val* small = big == a ? b : a;
    const std::size_t sn = small->t.host.size();
    if (big->t.host.size() % sn != 0 || (sn != big->t.host.size() && static_cast<std::size_t>(big->shape.back()) != sn))
      return Fail(e, "multiply: unsupported broadcast");
    std::vector<float> y(big->t.host.size());
    for (std::size_t i = 0; i < y.size(); ++i) y[i] = big->t.host[i] * small->t.host[i % sn];
    const auto shape = big->shape;
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "sdpa") {  // q, k, v: [1, T, heads*head_dim]; bidirectional unless attr causal
    Val* q = in(0);
    Val* k = in(1);
    Val* v = in(2);
    if (q == nullptr || k == nullptr || v == nullptr) return false;
    ToLogical(q); ToLogical(k); ToLogical(v);
    const std::size_t T = q->t.host.size() / static_cast<std::size_t>(q->shape.back());
    OpSpec s{OpKind::kAttention, "sdpa" + std::to_string(index), {n.in[0].name, n.in[1].name, n.in[2].name}, {out0}, {},
             {{"heads", n.AttrNum("heads")}, {"kv_heads", n.AttrNum("kv_heads", n.AttrNum("heads"))}, {"head_dim", n.AttrNum("head_dim")}, {"causal", n.AttrBool("causal") ? 1.0 : 0.0}}};
    const auto shape = q->shape;
    const std::size_t Hh = static_cast<std::size_t>(n.AttrNum("heads")), Dh = static_cast<std::size_t>(n.AttrNum("head_dim"));
    Device dev = Device::kHost;
    // head size 72 (SigLIP so400m) runs on the d128 kernel: zero-pad every head to 128, pre-scale q by sqrt(128/72)
    const bool pad72 = Dh == 72 && n.in.size() == 3 && !n.AttrBool("causal");
    if (opt_.runtime != nullptr && opt_.npu_attention_min_tokens > 0 && T >= opt_.npu_attention_min_tokens && lib_->Has(OpKind::kAttention, Device::kNpu)) {
      OpSpec probe = s;
      if (pad72) probe.attrs["head_dim"] = 128.0;
      if (lib_->Create(probe, Device::kNpu) != nullptr) dev = Device::kNpu;
    }
    if (dev == Device::kNpu) {
      prof_tag_ = "/npu";
      if (pad72) {
        s.attrs["head_dim"] = 128.0;
        const float qs = std::sqrt(128.0F / 72.0F);
        auto pad = [&](Val* t, float scale) {
          std::vector<float> p(T * Hh * 128, 0.0F);
          for (std::size_t r = 0; r < T; ++r)
            for (std::size_t h = 0; h < Hh; ++h)
              for (std::size_t d = 0; d < 72; ++d) p[(r * Hh + h) * 128 + d] = t->t.host[(r * Hh + h) * 72 + d] * scale;
          t->t.host = std::move(p);
          t->t.cols = Hh * 128;
        };
        pad(q, qs); pad(k, 1.0F); pad(v, 1.0F);
      }
      for (Val* t : {q, k, v})
        if (!opt_.runtime->ToDevice(&t->t, e)) return false;
    }
    if (!CallOp(index, std::move(s), dev, T, pad72 ? 1 : 0, e)) return false;
    if (dev == Device::kNpu) {
      if (!opt_.runtime->ToHost(&vals_[out0].t, e)) return false;
      if (pad72) {
        NpuTensor& o = vals_[out0].t;
        std::vector<float> un(T * Hh * 72);
        for (std::size_t r = 0; r < T; ++r)
          for (std::size_t h = 0; h < Hh; ++h)
            for (std::size_t d = 0; d < 72; ++d) un[(r * Hh + h) * 72 + d] = o.host[(r * Hh + h) * 128 + d];
        o.host = std::move(un);
        o.cols = Hh * 72;
      }
    }    Val* y = &vals_[out0];
    y->shape = shape;
    Fix2d(y);
    return true;
  }
  if (op == "rope") {  // rotate-half rotary embedding: x [1,N,H*D] with per-token cos / sin [N, D] (vision towers)
    Val* x = in(0);
    Val* cs = in(1);
    Val* sn = in(2);
    if (x == nullptr || cs == nullptr || sn == nullptr) return false;
    ToLogical(x);
    const std::size_t Hh = static_cast<std::size_t>(n.AttrNum("heads")), D = static_cast<std::size_t>(n.AttrNum("head_dim"));
    const std::size_t N = x->t.host.size() / (Hh * D);
    if (cs->t.host.size() != N * D || sn->t.host.size() != N * D) return Fail(e, "rope: cos/sin table is not [N, head_dim]");
    std::vector<float> y(x->t.host.size());
    const float* xp = x->t.host.data();
    PoolFor(N, [&](std::size_t b, std::size_t en) {
      for (std::size_t t = b; t < en; ++t)
        for (std::size_t h = 0; h < Hh; ++h) {
          const float* xr = xp + (t * Hh + h) * D;
          float* yr = y.data() + (t * Hh + h) * D;
          const float* c = cs->t.host.data() + t * D;
          const float* s = sn->t.host.data() + t * D;
          for (std::size_t d = 0; d < D; ++d) {
            const float rot = d < D / 2 ? -xr[d + D / 2] : xr[d - D / 2];
            yr[d] = xr[d] * c[d] + rot * s[d];
          }
        }
    }, 8);
    const auto shape = x->shape;
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "pad") {  // zero padding at the end of selected dims: attr pad_end = per-dim counts
    Val* x = in(0);
    if (x == nullptr) return false;
    ToLogical(x);
    const auto pe = n.AttrList("pad_end");
    if (pe.size() != x->shape.size()) return Fail(e, "pad: pad_end needs one entry per dim");
    std::vector<std::int64_t> shape = x->shape;
    for (std::size_t i = 0; i < shape.size(); ++i) shape[i] += static_cast<std::int64_t>(pe[i]);
    std::vector<float> y(Numel(shape), 0.0F);
    const std::size_t nd = shape.size();
    std::vector<std::size_t> in_idx(nd, 0);
    std::vector<std::size_t> ostr(nd, 1);
    for (std::size_t i = nd; i-- > 1;) ostr[i - 1] = ostr[i] * static_cast<std::size_t>(shape[i]);
    const std::size_t inner = static_cast<std::size_t>(x->shape.back());
    const std::size_t rows = x->t.host.size() / inner;
    for (std::size_t r = 0; r < rows; ++r) {
      std::size_t rem = r, off = 0;
      for (std::size_t i = nd - 1; i-- > 0;) {  // dims nd-2 .. 0 of the input
        const std::size_t sz = static_cast<std::size_t>(x->shape[i]);
        off += (rem % sz) * ostr[i];
        rem /= sz;
      }
      std::memcpy(&y[off], &x->t.host[r * inner], inner * sizeof(float));
    }
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "sam_attn") {  // SAM / GOT-OCR attention with decomposed relative position bias
    Val* qkv = in(0);
    Val* rh = in(1);
    Val* rw = in(2);
    if (qkv == nullptr || rh == nullptr || rw == nullptr) return false;
    ToLogical(qkv);
    if (qkv->shape.size() != 4) return Fail(e, "sam_attn: input must be [B, H, W, 3C]");
    const std::size_t B = static_cast<std::size_t>(qkv->shape[0]), Hh = static_cast<std::size_t>(qkv->shape[1]), Ww = static_cast<std::size_t>(qkv->shape[2]);
    const std::size_t heads = static_cast<std::size_t>(n.AttrNum("heads"));
    const std::size_t C = static_cast<std::size_t>(qkv->shape[3]) / 3, D = C / heads, N = Hh * Ww;
    const float scale = static_cast<float>(n.AttrNum("scale", 1.0 / std::sqrt(static_cast<double>(D))));
    if (rh->t.host.size() != Hh * Hh * D || rw->t.host.size() != Ww * Ww * D) return Fail(e, "sam_attn: relative position tables do not match the window");
    std::vector<float> y(B * N * C);
    const float* src = qkv->t.host.data();
    auto head_task = [&](std::size_t b, std::size_t h, bool blas) {
      std::vector<float> q(N * D), k(N * D), vt(D * N), sc(N * N), relh(N * Hh), relw(N * Ww);
      for (std::size_t i = 0; i < N; ++i) {
        const float* row = src + (b * N + i) * 3 * C;
        for (std::size_t d = 0; d < D; ++d) {
          q[i * D + d] = row[h * D + d];
          k[i * D + d] = row[C + h * D + d];
          vt[d * N + i] = row[2 * C + h * D + d];
        }
      }
      for (std::size_t i = 0; i < N; ++i) {
        const std::size_t ih = i / Ww, iw = i % Ww;
        for (std::size_t kh = 0; kh < Hh; ++kh) {
          double a = 0;
          for (std::size_t d = 0; d < D; ++d) a += double(q[i * D + d]) * rh->t.host[(ih * Hh + kh) * D + d];
          relh[i * Hh + kh] = static_cast<float>(a);
        }
        for (std::size_t kw = 0; kw < Ww; ++kw) {
          double a = 0;
          for (std::size_t d = 0; d < D; ++d) a += double(q[i * D + d]) * rw->t.host[(iw * Ww + kw) * D + d];
          relw[i * Ww + kw] = static_cast<float>(a);
        }
      }
      std::vector<float> qs(q);
      for (auto& v : qs) v *= scale;
      if (blas) {
        const std::vector<float> zero(N, 0.0F);
        (void)NpuQuantGemmEngine::CpuGemmNK(qs.data(), N, k.data(), N, D, zero.data(), sc.data(), nullptr);
      } else {
        for (std::size_t i = 0; i < N; ++i)
          for (std::size_t j = 0; j < N; ++j) {
            float a = 0;
            for (std::size_t d = 0; d < D; ++d) a += qs[i * D + d] * k[j * D + d];
            sc[i * N + j] = a;
          }
      }
      for (std::size_t i = 0; i < N; ++i) {
        float* row = sc.data() + i * N;
        float m = -1e30F;
        for (std::size_t kh = 0; kh < Hh; ++kh)
          for (std::size_t kw = 0; kw < Ww; ++kw) {
            row[kh * Ww + kw] += relh[i * Hh + kh] + relw[i * Ww + kw];
            m = std::max(m, row[kh * Ww + kw]);
          }
        double sum = 0;
        for (std::size_t j = 0; j < N; ++j) { row[j] = std::exp(row[j] - m); sum += row[j]; }
        const float inv = static_cast<float>(1.0 / sum);
        for (std::size_t j = 0; j < N; ++j) row[j] *= inv;
      }
      std::vector<float> o(N * D);
      if (blas) {
        const std::vector<float> zero(D, 0.0F);
        (void)NpuQuantGemmEngine::CpuGemmNK(sc.data(), N, vt.data(), D, N, zero.data(), o.data(), nullptr);
      } else {
        for (std::size_t i = 0; i < N; ++i)
          for (std::size_t d = 0; d < D; ++d) {
            float a = 0;
            for (std::size_t j = 0; j < N; ++j) a += sc[i * N + j] * vt[d * N + j];
            o[i * D + d] = a;
          }
      }
      for (std::size_t i = 0; i < N; ++i) std::memcpy(&y[(b * N + i) * C + h * D], &o[i * D], D * sizeof(float));
    };
    if (N >= 512) {
      for (std::size_t b = 0; b < B; ++b)
        for (std::size_t h = 0; h < heads; ++h) head_task(b, h, true);
    } else {
      PoolFor(B * heads, [&](std::size_t lo, std::size_t hi) {
        for (std::size_t t = lo; t < hi; ++t) head_task(t / heads, t % heads, false);
      }, 1);
    }
    Val* v = NewVar(out0);
    v->shape = {static_cast<std::int64_t>(B), static_cast<std::int64_t>(Hh), static_cast<std::int64_t>(Ww), static_cast<std::int64_t>(C)};
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "shape64") {
    Val* x = in(0);
    if (x == nullptr) return false;
    Val* v = NewVar(out0);
    v->ints = true;
    for (const auto d : x->shape) v->t.host.push_back(static_cast<float>(d));
    v->shape = {static_cast<std::int64_t>(x->shape.size())};
    Fix2d(v);
    return true;
  }
  if (op == "slice") {
    Val* x = in(0);
    if (x == nullptr || n.in.size() < 3) return false;
    const auto axes = n.AttrList("axes"), dec = n.AttrList("decrease_axis");
    const std::int64_t a = static_cast<std::int64_t>(n.in[1].num.at(0)), b = static_cast<std::int64_t>(n.in[2].num.at(0));
    if (axes.size() != 1) return Fail(e, "slice: one axis only");
    if (x->ints) {
      Val* v = NewVar(out0);
      std::vector<float> src = x->t.host;
      v->t.host.assign(src.begin() + a, src.begin() + std::min<std::int64_t>(b, static_cast<std::int64_t>(src.size())));
      v->ints = true;
      v->shape = {static_cast<std::int64_t>(v->t.host.size())};
      Fix2d(v);
      return true;
    }
    ToLogical(x);
    const std::size_t ax = static_cast<std::size_t>(axes[0]);
    const std::int64_t len = x->shape[ax], lo = a < 0 ? a + len : a, hi = std::min<std::int64_t>(b < 0 ? b + len : b, len);
    std::size_t outer = 1, inner = 1;
    for (std::size_t i = 0; i < ax; ++i) outer *= static_cast<std::size_t>(x->shape[i]);
    for (std::size_t i = ax + 1; i < x->shape.size(); ++i) inner *= static_cast<std::size_t>(x->shape[i]);
    std::vector<float> y;
    y.reserve(outer * static_cast<std::size_t>(hi - lo) * inner);
    for (std::size_t o = 0; o < outer; ++o)
      y.insert(y.end(), x->t.host.begin() + (o * static_cast<std::size_t>(len) + static_cast<std::size_t>(lo)) * inner,
               x->t.host.begin() + (o * static_cast<std::size_t>(len) + static_cast<std::size_t>(hi)) * inner);
    auto shape = x->shape;
    shape[ax] = hi - lo;
    if (!dec.empty() && shape[ax] == 1) shape.erase(shape.begin() + static_cast<std::ptrdiff_t>(ax));
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "reshape" || op == "flatten" || op == "squeeze") {
    Val* x = in(0);
    if (x == nullptr) return false;
    ToLogical(x);
    std::vector<std::int64_t> shape;
    if (op == "reshape") {
      Val* t = in(1);
      if (t == nullptr) return false;
      std::vector<double> to(t->t.host.begin(), t->t.host.end());
      shape = ResolveShape(x->shape, to);
    } else if (op == "flatten") {
      const std::size_t s0 = static_cast<std::size_t>(n.AttrNum("start_axis")), s1 = static_cast<std::size_t>(n.AttrNum("stop_axis"));
      for (std::size_t i = 0; i < x->shape.size(); ++i) {
        if (i == s0) shape.push_back(1);
        if (i >= s0 && i <= s1) shape.back() *= x->shape[i];
        else shape.push_back(x->shape[i]);
      }
    } else {
      for (std::size_t i = 0; i < x->shape.size(); ++i) {
        bool drop = false;
        for (const double a : n.in[1].num)
          if (static_cast<std::size_t>(a < 0 ? a + double(x->shape.size()) : a) == i && x->shape[i] == 1) drop = true;
        if (!drop) shape.push_back(x->shape[i]);
      }
    }
    if (Numel(shape) != x->t.host.size()) return Fail(e, op + ": element count mismatch");
    std::vector<float> data = x->t.host;
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(data);
    Fix2d(v);
    return true;
  }
  if (op == "transpose") {
    Val* x = in(0);
    if (x == nullptr) return false;
    ToLogical(x);
    std::vector<int> perm;
    for (const double p : n.AttrList("perm")) perm.push_back(static_cast<int>(p));
    if (perm.size() != x->shape.size()) return Fail(e, "transpose: perm rank mismatch");
    std::vector<std::int64_t> shape;
    std::vector<float> y = Permute(x->t.host, x->shape, perm, &shape);
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "layer_norm") {
    Val* x = in(0);
    if (x == nullptr) return false;
    if (!(x->nhwc && static_cast<std::size_t>(n.AttrNum("begin_norm_axis")) == 1)) ToLogical(x);  // channel LN of an NHWC image needs no re-layout
    if (!x->nhwc && static_cast<std::size_t>(n.AttrNum("begin_norm_axis")) + 1 != x->shape.size()) return Fail(e, "layer_norm: only the last axis is implemented");
    OpSpec s{OpKind::kLayerNorm, "ln" + std::to_string(index), {n.in[0].name}, {out0}, {n.in[1].name, n.in[2].name}, {{"eps", n.AttrNum("epsilon", 1e-5)}}};
    const auto shape = x->shape;
    const bool was_nhwc = x->nhwc;
    if (!CallOp(index, std::move(s), Device::kHost, 0, 0, e)) return false;
    Val* y = &vals_[out0];
    y->shape = shape;
    y->nhwc = was_nhwc;
    Fix2d(y);
    return true;
  }
  if (op == "softmax") {
    Val* x = in(0);
    if (x == nullptr) return false;
    ToLogical(x);
    const int ax = static_cast<int>(n.AttrNum("axis", -1));
    if (ax != -1 && ax != static_cast<int>(x->shape.size()) - 1) return Fail(e, "softmax: only the last axis is implemented");
    const std::size_t C = static_cast<std::size_t>(x->shape.back()), R = x->t.host.size() / C;
    std::vector<float> y(x->t.host.size());
    PoolFor(R, [&](std::size_t b, std::size_t en) {
      for (std::size_t r = b; r < en; ++r) {
        const float* p = x->t.host.data() + r * C;
        float m = p[0];
        for (std::size_t c = 1; c < C; ++c) m = std::max(m, p[c]);
        double sum = 0;
        for (std::size_t c = 0; c < C; ++c) { y[r * C + c] = std::exp(p[c] - m); sum += y[r * C + c]; }
        const float inv = static_cast<float>(1.0 / sum);
        for (std::size_t c = 0; c < C; ++c) y[r * C + c] *= inv;
      }
    }, 8);
    const auto shape = x->shape;
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  if (op == "matmul") {
    Val* a = in(0);
    Val* b = in(1);
    if (a == nullptr || b == nullptr) return false;
    ToLogical(a);
    ToLogical(b);
    const bool tx = n.AttrBool("transpose_x"), ty = n.AttrBool("transpose_y");
    if (tx) return Fail(e, "matmul: transpose_x is not implemented");
    const std::size_t K = static_cast<std::size_t>(a->shape.back());
    if (n.in[1].kind == PaddleRef::Kind::kParam && b->shape.size() == 2 && !ty) {
      // x [.., K] @ W [K, N] (+ no bias here: Paddle emits a separate add): a host fp32 GEMM
      const std::size_t N = static_cast<std::size_t>(b->shape[1]);
      if (static_cast<std::size_t>(b->shape[0]) != K) return Fail(e, "matmul: K mismatch");
      const std::string nk_name = n.in[1].name + "#nk";
      auto it = transposed_.find(nk_name);
      if (it == transposed_.end()) {
        std::vector<float> nk(N * K);
        for (std::size_t k = 0; k < K; ++k)
          for (std::size_t c = 0; c < N; ++c) nk[c * K + k] = b->t.host[k * N + c];
        it = transposed_.emplace(nk_name, std::move(nk)).first;
        synth_[nk_name] = {N, K};
      }
      const std::size_t M = a->t.host.size() / K;
      if (n.in[0].kind == PaddleRef::Kind::kVar && opt_.runtime != nullptr && opt_.npu_matmul_min_macs > 0 && M * K * N >= opt_.npu_matmul_min_macs &&
          lib_->Has(OpKind::kConv, Device::kNpu)) {
        // a 1x1 convolution over M pixels: the NPU conv op pads K and N to its 256 tile, so any size works
        OpSpec s{OpKind::kConv, "mm" + std::to_string(index), {n.in[0].name}, {out0}, {nk_name},
                 {{"h", double(M)}, {"w", 1.0}, {"cin", double(K)}, {"cout", double(N)}, {"kh", 1.0}, {"kw", 1.0}, {"pad_h", 0.0}, {"pad_w", 0.0}}};
        auto shape = a->shape;
        shape.back() = static_cast<std::int64_t>(N);
        prof_tag_ = "/npu";
        if (!CallOp(index, std::move(s), Device::kNpu, M, 1, e)) return false;
        Val* y = &vals_[out0];
        y->shape = shape;
        Fix2d(y);
        return true;
      }
      const std::vector<float> zero(N, 0.0F);
      std::vector<float> y(M * N);
      if (!NpuQuantGemmEngine::CpuGemmNK(a->t.host.data(), M, it->second.data(), N, K, zero.data(), y.data(), nullptr))
        return Fail(e, "host GEMM unavailable (libopenblaso.so.0)");
      auto shape = a->shape;
      shape.back() = static_cast<std::int64_t>(N);
      Val* v = NewVar(out0);
      v->shape = shape;
      v->t.host = std::move(y);
      Fix2d(v);
      return true;
    }
    // batched activation x activation: [.., M, K] @ [.., K, N] (or [.., N, K] with transpose_y)
    const std::size_t nd = a->shape.size();
    if (nd < 2 || b->shape.size() != nd) return Fail(e, "matmul: rank mismatch");
    const std::size_t M = static_cast<std::size_t>(a->shape[nd - 2]);
    const std::size_t N = static_cast<std::size_t>(ty ? b->shape[nd - 2] : b->shape[nd - 1]);
    const std::size_t Kb = static_cast<std::size_t>(ty ? b->shape[nd - 1] : b->shape[nd - 2]);
    if (Kb != K) return Fail(e, "matmul: K mismatch");
    std::size_t batch = 1;
    for (std::size_t i = 0; i + 2 < nd; ++i) {
      if (a->shape[i] != b->shape[i]) return Fail(e, "matmul: batch dims differ");
      batch *= static_cast<std::size_t>(a->shape[i]);
    }
    std::vector<float> y(batch * M * N);
    PoolFor(batch * M, [&](std::size_t lo, std::size_t hi) {
      for (std::size_t r = lo; r < hi; ++r) {
        const std::size_t bi = r / M;
        const float* ap = a->t.host.data() + r * K;
        const float* bp = b->t.host.data() + bi * K * N;
        float* yp = y.data() + r * N;
        for (std::size_t c = 0; c < N; ++c) {
          double acc = 0;
          if (ty) for (std::size_t k = 0; k < K; ++k) acc += double(ap[k]) * bp[c * K + k];
          else for (std::size_t k = 0; k < K; ++k) acc += double(ap[k]) * bp[k * N + c];
          yp[c] = static_cast<float>(acc);
        }
      }
    }, 8);
    auto shape = a->shape;
    shape[nd - 1] = static_cast<std::int64_t>(N);
    Val* v = NewVar(out0);
    v->shape = shape;
    v->t.host = std::move(y);
    Fix2d(v);
    return true;
  }
  return Fail(e, "unsupported op " + op);
}

}  // namespace mbufo::core::npu::engine
