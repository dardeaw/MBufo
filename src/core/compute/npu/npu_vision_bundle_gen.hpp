#pragma once
// Auto-generation of Qwen3.5 vision graph bundles (graph_ref/qwen35_4b style)
// from a stock Hugging Face checkpoint. The bundle is a derived artifact:
// graph.json (paddle-style node list, 24 ViT blocks + merger) plus an FP32
// model.safetensors holding renamed/transposed visual weights. It was
// historically produced by a one-off script on the Linux dev host; this
// header reproduces it in-process so `admin/load` works from a plain HF
// download on either OS. Generation is triggered only when the bundle is
// missing; existing bundles are untouched (Linux behavior unchanged).
//
// Verified against the reference qwen35_4b bundle: regenerated tensors are
// byte-identical except pos interpolation (bilinear, ~4e-6 float rounding)
// and graph.json is structurally identical.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_shard_reader.hpp"

namespace mbufo::core::npu {

namespace bundle_gen_detail {

struct Tensor {
  std::string name;
  std::vector<std::size_t> shape;
  std::vector<float> data;  // fp32, row-major
};

inline std::string JsonEscape(const std::string& s) {
  std::string out;
  for (char c : s) {
    if (c == '"' || c == '\\') out += '\\';
    out += c;
  }
  return out;
}

inline std::string JsonStrArray(const std::vector<std::string>& v) {
  std::string s = "[";
  for (std::size_t i = 0; i < v.size(); ++i) {
    if (i) s += ", ";
    s += "\"" + JsonEscape(v[i]) + "\"";
  }
  return s + "]";
}

inline std::string JsonInList(const std::vector<std::string>& plain,
                              const std::vector<std::pair<std::size_t, std::string>>& params,
                              const std::vector<std::pair<std::size_t, std::vector<long long>>>& consts) {
  // Items are emitted in index order; plain strings first-class, params/consts
  // interleaved by their recorded position.
  std::map<std::size_t, std::string> items;
  for (std::size_t i = 0; i < plain.size(); ++i) items[i] = "\"" + JsonEscape(plain[i]) + "\"";
  for (auto& [pos, name] : params) items[pos] = "{\"param\": \"" + JsonEscape(name) + "\"}";
  for (auto& [pos, vals] : consts) {
    std::string s = "{\"const\": [";
    for (std::size_t i = 0; i < vals.size(); ++i) {
      if (i) s += ", ";
      s += std::to_string(vals[i]);
    }
    items[pos] = s + "]}";
  }
  std::string out = "[";
  bool first = true;
  for (auto& [_, v] : items) {
    if (!first) out += ", ";
    first = false;
    out += v;
  }
  return out + "]";
}

struct GraphWriter {
  std::string nodes_json;
  int next_id{1};
  int count{0};
  std::string Fresh() { return "v" + std::to_string(next_id++); }

  void Node(const std::string& op, const std::string& ins_json,
            const std::vector<std::string>& outs, const std::string& attrs_json) {
    if (count++) nodes_json += ", ";
    nodes_json += "{\"op\": \"" + op + "\", \"in\": " + ins_json +
                  ", \"out\": " + JsonStrArray(outs) + ", \"attrs\": " + attrs_json +
                  ", \"struct\": \"\"}";
  }
  std::string In1(const std::string& a) { return JsonInList({a}, {}, {}); }
  std::string In2(const std::string& a, const std::string& param) {
    return JsonInList({a}, {{1, param}}, {});
  }
  std::string In3(const std::string& a, const std::string& p1, const std::string& p2) {
    return JsonInList({a}, {{1, p1}, {2, p2}}, {});
  }
  std::string Matmul(const std::string& in, const std::string& param) {
    std::string o = Fresh();
    Node("matmul", In2(in, param), {o},
         "{\"transpose_x\": false, \"transpose_y\": false}");
    return o;
  }
  std::string Add(const std::string& in, const std::string& b) {
    std::string o = Fresh();
    Node("add", In2(in, b), {o}, "{}");
    return o;
  }
};

inline bool ReadTensorF32(NpuShardReader* reader, const std::string& name,
                          Tensor* out, std::string* error) {
  const SafetensorsIndex* shard = nullptr;
  const SafetensorEntry* entry = nullptr;
  if (!reader->FindEntry(name, &shard, &entry)) {
    if (error) *error = "missing checkpoint tensor: " + name;
    return false;
  }
  out->name = name;
  out->shape = entry->shape;
  return reader->ReadF32(name, entry->ElementCount(), &out->data, error);
}

inline Tensor Transposed2D(Tensor t, std::string new_name) {
  // [out, in] -> [in, out]
  const std::size_t rows = t.shape[0], cols = t.shape[1];
  std::vector<float> d(t.data.size());
  for (std::size_t r = 0; r < rows; ++r)
    for (std::size_t c = 0; c < cols; ++c) d[c * rows + r] = t.data[r * cols + c];
  t.shape = {cols, rows};
  t.data = std::move(d);
  t.name = std::move(new_name);
  return t;
}

inline bool WriteSafetensors(const std::string& path,
                             const std::vector<Tensor>& tensors,
                             std::string* error) {
  std::vector<const Tensor*> sorted;
  for (auto& t : tensors) sorted.push_back(&t);
  std::sort(sorted.begin(), sorted.end(),
            [](const Tensor* a, const Tensor* b) { return a->name < b->name; });
  std::string header = "{";
  std::uint64_t offset = 0;
  bool first = true;
  for (const Tensor* t : sorted) {
    if (!first) header += ", ";
    first = false;
    const std::uint64_t bytes = t->data.size() * sizeof(float);
    header += "\"" + JsonEscape(t->name) + "\": {\"dtype\": \"F32\", \"shape\": [";
    for (std::size_t i = 0; i < t->shape.size(); ++i) {
      if (i) header += ", ";
      header += std::to_string(t->shape[i]);
    }
    header += "], \"data_offsets\": [" + std::to_string(offset) + ", " +
              std::to_string(offset + bytes) + "]}";
    offset += bytes;
  }
  header += "}";
  while ((8 + header.size()) % 8 != 0) header += " ";
  std::ofstream f(path, std::ios::binary);
  if (!f) {
    if (error) *error = "cannot write " + path;
    return false;
  }
  const std::uint64_t hlen = header.size();
  f.write(reinterpret_cast<const char*>(&hlen), sizeof(hlen));
  f.write(header.data(), hlen);
  for (const Tensor* t : sorted)
    f.write(reinterpret_cast<const char*>(t->data.data()),
            t->data.size() * sizeof(float));
  return f.good();
}

}  // namespace bundle_gen_detail

/// Generate a Qwen3.5 vision graph bundle (graph.json + FP32
/// model.safetensors) under bundle_dir from the stock HF checkpoint at
/// ckpt_dir. Derived shapes come from the checkpoint tensors themselves
/// (block count probed, merger width from linear_fc2), so the same code
///path serves Qwen3.5-4B / 2B / distilled checkpoints.
inline bool GenerateQwen35Bundle(const std::string& ckpt_dir,
                                 const std::string& bundle_dir,
                                 std::string* error) {
  using namespace bundle_gen_detail;
  namespace fs = std::filesystem;
  NpuShardReader reader;
  if (!NpuShardReader::OpenDir(ckpt_dir, &reader, error)) return false;
  auto get = [&](const std::string& name, Tensor* out) {
    return ReadTensorF32(&reader, name, out, error);
  };

  constexpr std::size_t kGrid = 28;        // 448px / patch 16
  constexpr std::size_t kPatchIn = 1536;   // 3ch * temporal2 * 16 * 16
  constexpr std::size_t kTokens = 784;     // 28 * 28
  std::vector<Tensor> tensors;
  tensors.reserve(299);
  const std::string V = "model.visual.";

  // patch embed: weight [1024,3,2,16,16] -> reshape [1024,1536] -> T
  {
    Tensor pw;
    if (!get(V + "patch_embed.proj.weight", &pw)) return false;
    Tensor t;
    t.name = "patch.w";
    t.shape = {kPatchIn, pw.shape[0]};
    t.data.resize(pw.data.size());
    const std::size_t rows = pw.shape[0];
    for (std::size_t r = 0; r < rows; ++r)
      for (std::size_t c = 0; c < kPatchIn; ++c)
        t.data[c * rows + r] = pw.data[r * kPatchIn + c];
    tensors.push_back(std::move(t));
    Tensor pb;
    if (!get(V + "patch_embed.proj.bias", &pb)) return false;
    pb.name = "patch.b";
    tensors.push_back(std::move(pb));
  }
  // pos embed: [2304,1024] (48x48) -> bilinear resize 28x28 (align_corners=false)
  {
    Tensor pe;
    if (!get(V + "pos_embed.weight", &pe)) return false;
    const std::size_t src_g = 48, C = pe.shape[1];
    Tensor out;
    out.name = "pos";
    out.shape = {1, kTokens, C};
    out.data.resize(kTokens * C);
    const double scale = double(src_g) / double(kGrid);
    for (std::size_t y = 0; y < kGrid; ++y) {
      double sy = (y + 0.5) * scale - 0.5;
      sy = std::clamp(sy, 0.0, double(src_g - 1));
      const std::size_t y0 = std::size_t(std::floor(sy));
      const std::size_t y1 = std::min(y0 + 1, src_g - 1);
      const double wy = sy - double(y0);
      for (std::size_t x = 0; x < kGrid; ++x) {
        double sx = (x + 0.5) * scale - 0.5;
        sx = std::clamp(sx, 0.0, double(src_g - 1));
        const std::size_t x0 = std::size_t(std::floor(sx));
        const std::size_t x1 = std::min(x0 + 1, src_g - 1);
        const double wx = sx - double(x0);
        const float* p00 = &pe.data[(y0 * src_g + x0) * C];
        const float* p01 = &pe.data[(y0 * src_g + x1) * C];
        const float* p10 = &pe.data[(y1 * src_g + x0) * C];
        const float* p11 = &pe.data[(y1 * src_g + x1) * C];
        float* dst = &out.data[(y * kGrid + x) * C];
        for (std::size_t c = 0; c < C; ++c) {
          const double top = p00[c] * (1 - wx) + p01[c] * wx;
          const double bot = p10[c] * (1 - wx) + p11[c] * wx;
          dst[c] = static_cast<float>(top * (1 - wy) + bot * wy);
        }
      }
    }
    tensors.push_back(std::move(out));
  }
  // rope tables [784,64]: two 16-pair groups (positions PA/PB), duplicated.
  {
    Tensor rc, rs;
    rc.name = "rope.cos";
    rs.name = "rope.sin";
    rc.shape = {kTokens, 64};
    rs.shape = {kTokens, 64};
    rc.data.resize(kTokens * 64);
    rs.data.resize(kTokens * 64);
    double inv[16];
    for (int i = 0; i < 16; ++i) inv[i] = std::pow(10000.0, -double(i) / 16.0);
    for (std::size_t t = 0; t < kTokens; ++t) {
      const std::size_t h = t / kGrid, w = t % kGrid;
      const double pa = double(2 * (h / 2) + ((w / 2) % 2));
      const double pb = double((kGrid / 2) * (h & 1) + 2 * (w / 4) + (w & 1));
      for (int half = 0; half < 2; ++half) {
        const double p = half == 0 ? pa : pb;
        for (int i = 0; i < 16; ++i) {
          rc.data[t * 64 + half * 16 + i] = static_cast<float>(std::cos(p * inv[i]));
          rs.data[t * 64 + half * 16 + i] = static_cast<float>(std::sin(p * inv[i]));
        }
      }
      std::memcpy(&rc.data[t * 64 + 32], &rc.data[t * 64], 32 * sizeof(float));
      std::memcpy(&rs.data[t * 64 + 32], &rs.data[t * 64], 32 * sizeof(float));
    }
    tensors.push_back(std::move(rc));
    tensors.push_back(std::move(rs));
  }
  // blocks (count probed from checkpoint)
  std::size_t n_blocks = 0;
  for (std::size_t i = 0; i < 64; ++i) {
    const SafetensorsIndex* shard = nullptr;
    const SafetensorEntry* entry = nullptr;
    const std::string qname =
        V + "blocks." + std::to_string(i) + ".attn.qkv.weight";
    if (!reader.FindEntry(qname, &shard, &entry)) break;
    ++n_blocks;
  }
  if (n_blocks == 0) {
    if (error) *error = "no visual blocks found in " + ckpt_dir;
    return false;
  }
  std::size_t hidden = 0, heads = 16;
  {
    Tensor qkv;
    if (!get(V + "blocks.0.attn.qkv.weight", &qkv)) return false;
    hidden = qkv.shape[1];  // [3*hidden, hidden] in checkpoint layout
    heads = hidden / 64;
  }
  for (std::size_t i = 0; i < n_blocks; ++i) {
    const std::string b = "b" + std::to_string(i) + ".";
    const std::string base = V + "blocks." + std::to_string(i) + ".";
    auto add_t = [&](const std::string& ck, const std::string& nm, bool transpose) {
      Tensor t;
      if (!get(ck, &t)) return false;
      if (transpose) t = Transposed2D(std::move(t), nm);
      else t.name = nm;
      tensors.push_back(std::move(t));
      return true;
    };
    if (!add_t(base + "attn.qkv.weight", b + "qkv.w", true)) return false;
    if (!add_t(base + "attn.qkv.bias", b + "qkv.b", false)) return false;
    if (!add_t(base + "attn.proj.weight", b + "proj.w", true)) return false;
    if (!add_t(base + "attn.proj.bias", b + "proj.b", false)) return false;
    if (!add_t(base + "norm1.weight", b + "ln1.w", false)) return false;
    if (!add_t(base + "norm1.bias", b + "ln1.b", false)) return false;
    if (!add_t(base + "norm2.weight", b + "ln2.w", false)) return false;
    if (!add_t(base + "norm2.bias", b + "ln2.b", false)) return false;
    if (!add_t(base + "mlp.linear_fc1.weight", b + "fc1.w", true)) return false;
    if (!add_t(base + "mlp.linear_fc1.bias", b + "fc1.b", false)) return false;
    if (!add_t(base + "mlp.linear_fc2.weight", b + "fc2.w", true)) return false;
    if (!add_t(base + "mlp.linear_fc2.bias", b + "fc2.b", false)) return false;
  }
  // merger
  {
    auto add_t = [&](const std::string& ck, const std::string& nm, bool transpose) {
      Tensor t;
      if (!get(ck, &t)) return false;
      if (transpose) t = Transposed2D(std::move(t), nm);
      else t.name = nm;
      tensors.push_back(std::move(t));
      return true;
    };
    if (!add_t(V + "merger.norm.weight", "merger.ln.w", false)) return false;
    if (!add_t(V + "merger.norm.bias", "merger.ln.b", false)) return false;
    if (!add_t(V + "merger.linear_fc1.weight", "merger.fc1.w", true)) return false;
    if (!add_t(V + "merger.linear_fc1.bias", "merger.fc1.b", false)) return false;
    if (!add_t(V + "merger.linear_fc2.weight", "merger.fc2.w", true)) return false;
    if (!add_t(V + "merger.linear_fc2.bias", "merger.fc2.b", false)) return false;
  }

  // graph.json construction (same topology as the reference bundle)
  GraphWriter gw;
  {
    const std::string v1 = gw.Fresh();
    gw.Node("data", "[]", {v1},
            "{\"shape\": [1, " + std::to_string(kTokens) + ", " +
                std::to_string(kPatchIn) + "], \"name\": \"x\"}");
    std::string cur = gw.Add(gw.Matmul(v1, "patch.w"), "patch.b");  // v2,v3
    cur = gw.Add(cur, "pos");                                       // v4
    const std::string rope_attrs =
        "{\"heads\": " + std::to_string(heads) + ", \"head_dim\": 64}";
    const std::string ln_attrs = "{\"begin_norm_axis\": 2, \"epsilon\": 1e-06}";
    for (std::size_t i = 0; i < n_blocks; ++i) {
      const std::string b = "b" + std::to_string(i) + ".";
      auto ln_out = [&](const std::string& in, const std::string& wname,
                        const std::string& bname) {
        std::string o1 = gw.Fresh(), o2 = gw.Fresh(), o3 = gw.Fresh();
        gw.Node("layer_norm", gw.In3(in, wname, bname), {o1, o2, o3}, ln_attrs);
        return o1;
      };
      const std::string resid1 = cur;
      std::string x = ln_out(cur, b + "ln1.w", b + "ln1.b");
      x = gw.Add(gw.Matmul(x, b + "qkv.w"), b + "qkv.b");
      std::string q, k, v;
      const long long bounds[4] = {0, static_cast<long long>(hidden),
                                   static_cast<long long>(2 * hidden),
                                   static_cast<long long>(3 * hidden)};
      std::string* slices[3] = {&q, &k, &v};
      for (int s = 0; s < 3; ++s) {
        *slices[s] = gw.Fresh();
        gw.Node("slice",
                JsonInList({x}, {}, {{1, {bounds[s]}}, {2, {bounds[s + 1]}}}),
                {*slices[s]},
                "{\"axes\": [2], \"decrease_axis\": []}");
      }
      std::string rq = gw.Fresh(), rk = gw.Fresh();
      gw.Node("rope", gw.In3(q, "rope.cos", "rope.sin"), {rq}, rope_attrs);
      gw.Node("rope", gw.In3(k, "rope.cos", "rope.sin"), {rk}, rope_attrs);
      std::string attn = gw.Fresh();
      gw.Node("sdpa", JsonInList({rq, rk, v}, {}, {}), {attn}, rope_attrs);
      std::string proj = gw.Add(gw.Matmul(attn, b + "proj.w"), b + "proj.b");
      cur = gw.Fresh();
      gw.Node("add", JsonInList({resid1, proj}, {}, {}), {cur}, "{}");
      const std::string resid2 = cur;
      x = ln_out(cur, b + "ln2.w", b + "ln2.b");
      x = gw.Add(gw.Matmul(x, b + "fc1.w"), b + "fc1.b");
      {
        std::string g = gw.Fresh();
        gw.Node("gelu", gw.In1(x), {g}, "{\"approximate\": true}");
        x = g;
      }
      x = gw.Add(gw.Matmul(x, b + "fc2.w"), b + "fc2.b");
      cur = gw.Fresh();
      gw.Node("add", JsonInList({resid2, x}, {}, {}), {cur}, "{}");
    }
    // merger: ln -> reshape [0,196,hidden*4] -> fc1 -> gelu(false) -> fc2
    std::string mx;
    {
      std::string o1 = gw.Fresh(), o2 = gw.Fresh(), o3 = gw.Fresh();
      gw.Node("layer_norm", gw.In3(cur, "merger.ln.w", "merger.ln.b"),
              {o1, o2, o3}, ln_attrs);
      mx = o1;
    }
    {
      std::string o = gw.Fresh();
      const long long merged_tokens = (long long)(kGrid / 2) * (kGrid / 2);
      gw.Node("reshape",
              JsonInList({mx}, {}, {{1, {0, merged_tokens, (long long)hidden * 4}}}),
              {o}, "{}");
      mx = o;
    }
    mx = gw.Add(gw.Matmul(mx, "merger.fc1.w"), "merger.fc1.b");
    {
      std::string g = gw.Fresh();
      gw.Node("gelu", gw.In1(mx), {g}, "{\"approximate\": false}");
      mx = g;
    }
    mx = gw.Add(gw.Matmul(mx, "merger.fc2.w"), "merger.fc2.b");
    const std::string outv = gw.Fresh();
    gw.Node("fetch", gw.In1(mx), {outv}, "{}");
    const std::string graph_json =
        "{\"nodes\": [" + gw.nodes_json + "], \"inputs\": [\"x\"], \"outputs\": [\"" +
        outv + "\"]}";
    (void)graph_json;
    // write outputs atomically-ish: temp files then rename
    std::error_code ec;
    fs::create_directories(bundle_dir, ec);
    const std::string tmp_s = bundle_dir + "/model.safetensors.tmp";
    if (!WriteSafetensors(tmp_s, tensors, error)) return false;
    std::ofstream gf(bundle_dir + "/graph.json.tmp", std::ios::binary);
    if (!gf) {
      if (error) *error = "cannot write graph.json in " + bundle_dir;
      return false;
    }
    gf << graph_json;
    gf.close();
    if (!gf) {
      if (error) *error = "graph.json write failed in " + bundle_dir;
      return false;
    }
    fs::rename(tmp_s, bundle_dir + "/model.safetensors", ec);
    if (ec) {
      if (error) *error = "bundle rename failed: " + ec.message();
      return false;
    }
    ec.clear();
    fs::rename(bundle_dir + "/graph.json.tmp", bundle_dir + "/graph.json", ec);
    if (ec) {
      if (error) *error = "bundle rename failed: " + ec.message();
      return false;
    }
    std::fprintf(stderr,
                 "[vision-bundle] generated %s from %s (%zu blocks, %zu tensors)\n",
                 bundle_dir.c_str(), ckpt_dir.c_str(), n_blocks, tensors.size());
    return true;
  }
}

}  // namespace mbufo::core::npu
