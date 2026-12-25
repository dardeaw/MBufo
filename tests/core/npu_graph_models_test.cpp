// Hardware regression / accuracy driver for the NPU op-graph executor.
//
//   npu_graph_models_test bge-ref   <bge-m3.gguf> <out.txt>
//       CPU F32 CLS + existing NpuBgeRuntime (gemm_1024x1024 BF16) CLS.
//   npu_graph_models_test bge-graph <bge-m3.gguf> <ref.txt> [--host]
//       Graph (Q8 engine, or --host exact fp32) CLS vs the reference file.
//   npu_graph_models_test qwen-emb  <Qwen3-Embedding.gguf> [out.txt]
//   [--host-only]
//       NPU graph embedding vs the host-fp32 graph (same weights) + latency.
//   npu_graph_models_test qwen-rerank <Qwen3-Reranker.gguf> [--host-only]
//       NPU graph P(yes) vs the host-fp32 graph on fixed pairs + latency.
//   npu_graph_models_test gemma-emb <embeddinggemma-2.gguf> [--host-only]
//       EmbeddingGemma 2 graph (host fp32 / Q8 NPU) vs the model's CPU
//       reference.
//   npu_graph_models_test ids-emb|ids-rerank ...  (see usage)
//
// Needs the XDNA2 device (except --host-only); run one NPU process at a time.

#include <algorithm>
#include <functional>
#include "src/core/compute/npu/npu_graph_models.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "src/core/compute/npu/engine/bge_m3_engine.hpp"
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"
#include "src/core/compute/npu/engine/qwen3_embedding_engine.hpp"
#include "src/models/bge_m3/engine.hpp"
#include "src/models/bge_m3/forward.hpp"
#include "src/models/bge_reranker/engine.hpp"
#include "src/models/embeddinggemma2/engine.hpp"

namespace {

using mbufo::core::npu::NpuGraphBgeRuntime;
using mbufo::core::npu::NpuQwen3Encoder;
namespace graph = mbufo::core::npu::graph;

const std::vector<std::string> kTexts = {
    "What is the capital of France?",
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Neural processing units accelerate matrix multiplication for transformer "
    "inference by keeping quantized weights resident in on-chip memory and "
    "streaming activations through a spatial array of compute tiles. This "
    "design trades peak flexibility for energy efficiency, which matters for "
    "always-on embedding and reranking workloads on laptops and small servers.",
    "台北是台灣的首都，擁有許多夜市與捷運路線，是亞洲重要的科技中心之一。",
};

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += double(a[i]) * b[i];
    na += double(a[i]) * a[i];
    nb += double(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

bool OneCls(mbufo::models::bge_m3::EngineModel& model,
            const std::vector<std::uint32_t>& ids, std::vector<float>* cls,
            double* ms, std::string* err) {
  std::vector<std::vector<float>> rows;
  if (!model.RunNpuCls({&ids, 1}, &rows, ms, err))
    return false;
  *cls = std::move(rows.front());
  return true;
}

bool EmbedText(NpuQwen3Encoder& enc, const std::string& text,
               std::vector<float>* out, std::size_t* tokens, double* ms,
               std::string* err) {
  NpuQwen3Encoder::Ids ids;
  if (!enc.EncodeText(text, &ids, err))
    return false;
  *tokens = ids.size();
  return enc.Forward(ids, out, ms, err);
}

bool ScoreOne(NpuQwen3Encoder& enc, const std::string& query,
              const std::string& doc, float* score, std::size_t* tokens,
              double* ms, std::string* err) {
  std::vector<float> scores;
  if (!enc.Score(query, {&doc, 1}, "", &scores, tokens, ms, err))
    return false;
  *score = scores.front();
  return true;
}

// Texts of one batch, alone and behind a common start, must give what the
// exact host graph gives for each text on its own.
bool BatchMatches(mbufo::core::npu::NpuTextEncoder& npu,
                  mbufo::core::npu::NpuTextEncoder& host,
                  std::vector<std::vector<std::uint32_t>> texts, double gate,
                  std::string* err) {
  const std::vector<std::uint32_t> start = texts[2];
  for (const bool shared : {false, true}) {
    if (shared)
      for (auto& t : texts)
        t.insert(t.begin(), start.begin(), start.end());
    std::vector<std::vector<float>> rows;
    double ms = 0;
    if (!npu.ForwardBatch(texts, &rows, &ms, err))
      return false;
    double worst = 1;
    for (std::size_t i = 0; i < texts.size(); ++i) {
      std::vector<float> ref;
      if (!host.Forward(texts[i], &ref, nullptr, err))
        return false;
      worst = std::min(worst, Cosine(rows[i], ref));
    }
    std::printf("batch of %zu%s: %.1f ms, WORST cos(npu,host)=%.5f\n",
                texts.size(), shared ? " with a common start" : "", ms, worst);
    if (worst < gate) {
      *err = "batch differs from single texts";
      return false;
    }
  }
  return true;
}

void WriteVecs(const std::string& path,
               const std::map<std::string, std::vector<float>>& m) {
  std::ofstream f(path);
  f.precision(9);
  for (const auto& [k, v] : m) {
    f << k;
    for (float x : v)
      f << ' ' << x;
    f << '\n';
  }
}
std::map<std::string, std::vector<float>> ReadVecs(const std::string& path) {
  std::map<std::string, std::vector<float>> m;
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string k;
    is >> k;
    std::vector<float> v;
    float x;
    while (is >> x)
      v.push_back(x);
    m[k] = std::move(v);
  }
  return m;
}

int Bge(bool ref_mode, const std::string& gguf, const std::string& file,
        bool host) {
  std::string err;
  auto model = mbufo::models::bge_m3::ModelRegistry::Instance().Create(
      "bge-m3", gguf, &err);
  if (!model) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  std::vector<std::vector<std::uint32_t>> ids;
  for (const auto& t : kTexts) {
    auto e = model->Tokenizer().Encode(t, 2040);
    if (!e) {
      std::cerr << "tokenize failed\n";
      return 2;
    }
    ids.push_back(*e);
  }
  const auto& cfg = model->Config();
  const std::size_t H = cfg.hidden_size;
  if (ref_mode) {
    std::map<std::string, std::vector<float>> out;
    for (std::size_t i = 0; i < ids.size(); ++i) {
      auto scratch =
          mbufo::models::bge_m3::BgeM3Scratch::Create(cfg, ids[i].size());
      std::vector<float> hid(ids[i].size() * H);
      if (!mbufo::models::bge_m3::CpuForward(model->F32(), ids[i], scratch,
                                             hid)) {
        std::cerr << "cpu forward failed\n";
        return 2;
      }
      out["cpu" + std::to_string(i)] =
          std::vector<float>(hid.begin(), hid.begin() + H);
    }
    if (!model->LoadNpuWeights("", &err)) {
      std::cerr << "existing NPU load failed: " << err << "\n";
      return 2;
    }
    for (int rep = 0; rep < 2; ++rep) {
      for (std::size_t i = 0; i < ids.size(); ++i) {
        std::vector<float> cls;
        double ms = 0;
        if (!OneCls(*model, ids[i], &cls, &ms, &err)) {
          std::cerr << "existing NPU run failed: " << err << "\n";
          return 2;
        }
        if (rep == 1) {
          std::printf("existing-npu text%zu tokens=%zu ms=%.1f\n", i,
                      ids[i].size(), ms);
          out["old" + std::to_string(i)] = cls;
        }
      }
    }
    WriteVecs(file, out);
    return 0;
  }
  const auto ref = ReadVecs(file);
  NpuGraphBgeRuntime rt;
  const auto t0 = std::chrono::steady_clock::now();
  if (!rt.Init(
          model->F32(),
          host ? graph::LinearBackend::kHostF32 : graph::LinearBackend::kNpuQ8,
          &err)) {
    std::cerr << "graph init failed: " << err << "\n";
    return 2;
  }
  std::printf("graph init ms=%.0f backend=%s\n",
              std::chrono::duration<double, std::milli>(
                  std::chrono::steady_clock::now() - t0)
                  .count(),
              host ? "host-fp32" : "npu-q8");
  double worst_cpu = 1, worst_old = 1;
  for (int rep = 0; rep < 2; ++rep) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::vector<float> cls;
      double ms = 0;
      if (!rt.Forward(ids[i], &cls, &ms, &err)) {
        std::cerr << "graph run failed: " << err << "\n";
        return 2;
      }
      if (rep == 0)
        continue;  // warm
      const double c_cpu = Cosine(cls, ref.at("cpu" + std::to_string(i)));
      const auto it = ref.find("old" + std::to_string(i));
      const double c_old = it == ref.end() ? 0.0 : Cosine(cls, it->second);
      const double c_old_cpu =
          it == ref.end()
              ? 0.0
              : Cosine(it->second, ref.at("cpu" + std::to_string(i)));
      const auto& s = rt.last_stats();
      std::printf(
          "text%zu tokens=%zu ms=%.1f (npu %.1f linear %.1f attn %.1f other "
          "%.1f) cos(graph,cpu)=%.5f cos(graph,existing)=%.5f "
          "cos(existing,cpu)=%.5f\n",
          i, ids[i].size(), ms, s.npu_ms, s.linear_ms, s.attention_ms,
          s.other_host_ms, c_cpu, c_old, c_old_cpu);
      worst_cpu = std::min(worst_cpu, c_cpu);
      if (it != ref.end())
        worst_old = std::min(worst_old, c_old);
    }
  }
  std::printf("WORST cos(graph,cpu)=%.5f cos(graph,existing)=%.5f\n", worst_cpu,
              worst_old);
  return 0;
}

// bge-m3 through the engine's own NPU path (EngineModel::LoadNpuWeights /
// RunNpuCls) vs the independent CPU F32 forward. Gate: cos >= 0.998.
int BgeCheck(const std::string& gguf) {
  std::string err;
  auto model = mbufo::models::bge_m3::ModelRegistry::Instance().Create(
      "bge-m3", gguf, &err);
  if (!model) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  const auto& cfg = model->Config();
  const std::size_t H = cfg.hidden_size;
  std::vector<std::vector<float>> cpu;
  std::vector<std::vector<std::uint32_t>> ids;
  for (const auto& t : kTexts) {
    auto e = model->Tokenizer().Encode(t, 2040);
    if (!e) {
      std::cerr << "tokenize failed\n";
      return 2;
    }
    ids.push_back(*e);
    auto scratch =
        mbufo::models::bge_m3::BgeM3Scratch::Create(cfg, ids.back().size());
    std::vector<float> hid(ids.back().size() * H);
    if (!mbufo::models::bge_m3::CpuForward(model->F32(), ids.back(), scratch,
                                           hid)) {
      std::cerr << "cpu forward failed\n";
      return 2;
    }
    cpu.emplace_back(hid.begin(), hid.begin() + H);
  }
  if (!model->LoadNpuWeights("", &err)) {
    std::cerr << "npu load failed: " << err << "\n";
    return 2;
  }
  double worst = 1;
  for (int rep = 0; rep < 2; ++rep) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::vector<float> cls;
      double ms = 0;
      if (!OneCls(*model, ids[i], &cls, &ms, &err)) {
        std::cerr << "npu run failed: " << err << "\n";
        return 2;
      }
      if (rep == 0)
        continue;
      const double c = Cosine(cls, cpu[i]);
      worst = std::min(worst, c);
      std::printf("text%zu tokens=%zu ms=%.1f cos(npu,cpu)=%.5f\n", i,
                  ids[i].size(), ms, c);
    }
  }
  std::printf("WORST cos(npu,cpu)=%.5f\n", worst);
  model->UnloadNpuWeights();
  std::string after;
  std::vector<float> gone;
  if (OneCls(*model, ids[0], &gone, nullptr, &after)) {
    std::cerr << "FAIL: RunNpuCls succeeded after UnloadNpuWeights\n";
    return 1;
  }
  if (worst < 0.998) {
    std::cerr << "FAIL: worst cos " << worst << " < 0.998\n";
    return 1;
  }
  return 0;
}

// bge-m3 through the op graph with three Linear backends: exact host fp32, the
// NPU engine (host accumulation), and the device-resident path (kNpuDevice:
// bf16 activations on the NPU, sums and bias on the NPU).
int BgeDevice(const std::string& gguf, bool device_only) {
  std::string err;
  auto model = mbufo::models::bge_m3::ModelRegistry::Instance().Create(
      "bge-m3", gguf, &err);
  if (!model) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  std::vector<std::vector<std::uint32_t>> ids;
  for (const auto& t : kTexts) {
    auto e = model->Tokenizer().Encode(t, 2040);
    if (!e)
      return 2;
    ids.push_back(*e);
  }
  struct Result {
    std::vector<std::vector<float>> cls;
    std::vector<graph::RunStats> stats;
  };
  // One backend at a time: the resident weights of two NPU backends do not fit
  // next to each other.
  auto run_all = [&](graph::LinearBackend backend, Result* out) -> bool {
    NpuGraphBgeRuntime rt;
    if (!rt.Init(model->F32(), backend, &err)) {
      std::cerr << "init failed: " << err << "\n";
      return false;
    }
    for (int rep = 0; rep < 2; ++rep) {
      for (std::size_t i = 0; i < ids.size(); ++i) {
        std::vector<float> c;
        double ms = 0;
        if (!rt.Forward(ids[i], &c, &ms, &err)) {
          std::cerr << "run failed: " << err << "\n";
          return false;
        }
        if (rep == 1) {
          out->cls.push_back(std::move(c));
          out->stats.push_back(rt.last_stats());
        }
      }
    }
    return true;
  };
  Result host, q8, dev;
  if (device_only) {  // memory probe: just the device backend, no comparison
    return run_all(graph::LinearBackend::kNpuDevice, &dev) ? 0 : 2;
  }
  if (!run_all(graph::LinearBackend::kHostF32, &host) ||
      !run_all(graph::LinearBackend::kNpuQ8, &q8) ||
      !run_all(graph::LinearBackend::kNpuDevice, &dev)) {
    return 2;
  }
  double worst_dev = 1, worst_q8 = 1;
  for (std::size_t i = 0; i < ids.size(); ++i) {
    const double cq = Cosine(q8.cls[i], host.cls[i]),
                 cd = Cosine(dev.cls[i], host.cls[i]);
    worst_q8 = std::min(worst_q8, cq);
    worst_dev = std::min(worst_dev, cd);
    const auto& a = q8.stats[i];
    const auto& b = dev.stats[i];
    std::printf(
        "text%zu tokens=%zu | cos vs host: q8=%.5f device=%.5f | q8 path total "
        "%.1fms (npu %.1f linear %.1f attn %.1f other %.1f) | "
        "device path total %.1fms (npu %.1f linear %.1f attn %.1f other "
        "%.1f)\n",
        i, ids[i].size(), cq, cd, a.total_ms, a.npu_ms, a.linear_ms,
        a.attention_ms, a.other_host_ms, b.total_ms, b.npu_ms, b.linear_ms,
        b.attention_ms, b.other_host_ms);
  }
  std::printf("WORST cos vs host: q8=%.5f device=%.5f\n", worst_q8, worst_dev);
  return worst_dev < 0.998 ? 1 : 0;
}

// bge-m3 as an NpuEngine (P2): same text, reference = host fp32 graph; prints
// the placement report.
int BgeEngine(const std::string& gguf) {
  std::string err;
  auto model = mbufo::models::bge_m3::ModelRegistry::Instance().Create(
      "bge-m3", gguf, &err);
  if (!model) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  std::vector<std::vector<std::uint32_t>> ids;
  for (const auto& t : kTexts) {
    auto e = model->Tokenizer().Encode(t, 2040);
    if (!e)
      return 2;
    ids.push_back(*e);
  }
  std::vector<std::vector<float>> ref;
  {
    NpuGraphBgeRuntime rt;
    if (!rt.Init(model->F32(), graph::LinearBackend::kHostF32, &err)) {
      std::cerr << "ref init failed: " << err << "\n";
      return 2;
    }
    for (const auto& i : ids) {
      std::vector<float> c;
      double ms = 0;
      if (!rt.Forward(i, &c, &ms, &err)) {
        std::cerr << "ref run failed: " << err << "\n";
        return 2;
      }
      ref.push_back(std::move(c));
    }
  }
  namespace eng = mbufo::core::npu::engine;
  eng::HrxNpuRuntime runtime;
  if (!runtime.Init(&err)) {
    std::cerr << "runtime failed: " << err << "\n";
    return 2;
  }
  eng::NpuOpLibrary lib;
  eng::RegisterBuiltinOps(&lib);
  // NPU-only is the goal: try it first and fall back to the porting policy so
  // the report shows what is left.
  mbufo::core::npu::NpuLoadArgs args;
  auto engine_ptr = std::make_unique<eng::BgeM3Engine>(
      &runtime, &lib, &model->F32(), eng::PlacementPolicy::kNpuOnly);
  const bool npu_only = engine_ptr->Load(args, &err);
  std::printf("[engine] NPU-only load: %s%s%s\n",
              npu_only ? "ACCEPTED" : "refused (", npu_only ? "" : err.c_str(),
              npu_only ? "" : ")");
  if (!npu_only) {
    engine_ptr = std::make_unique<eng::BgeM3Engine>(
        &runtime, &lib, &model->F32(), eng::PlacementPolicy::kAllowHost);
    if (!engine_ptr->Load(args, &err)) {
      std::cerr << "engine load failed: " << err << "\n";
      return 2;
    }
  }
  eng::BgeM3Engine& engine = *engine_ptr;
  double worst = 1;
  for (int rep = 0; rep < 2; ++rep) {
    for (std::size_t i = 0; i < ids.size(); ++i) {
      std::vector<float> c;
      runtime.quant()->session()->ResetChainStats();
      const auto ops_before = engine.placement().Entries();
      const auto t0 = std::chrono::steady_clock::now();
      if (!engine.Encode(ids[i], &c, &err)) {
        std::cerr << "encode failed: " << err << "\n";
        return 2;
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      const double cs = Cosine(c, ref[i]);
      if (rep == 1) {
        worst = std::min(worst, cs);
        std::printf("[engine] text%zu tokens=%zu cos=%.5f %.1f ms\n", i,
                    ids[i].size(), cs, ms);
        if (std::getenv("MBUFO_NPU_OP_STATS") != nullptr) {
          std::map<std::string, std::pair<double, std::uint64_t>> by_kind;
          const auto ops_after = engine.placement().Entries();
          for (std::size_t k = 0; k < ops_after.size() && k < ops_before.size(); ++k) {
            auto& e2 = by_kind[ops_after[k].kind];
            e2.first += ops_after[k].ms - ops_before[k].ms;
            e2.second += ops_after[k].calls - ops_before[k].calls;
          }
          for (const auto& [kind, v] : by_kind)
            std::printf("[engine]   op %-12s %8.2f ms %4llu calls\n", kind.c_str(),
                        v.first, (unsigned long long)v.second);
        }
        if (std::getenv("MBUFO_NPU_DISPATCH_STATS") != nullptr) {
          const auto& cs2 = runtime.quant()->session()->chain_stats();
          std::printf("[engine]   %llu chains, %llu dispatches, %llu switches, %.0f ms in chains\n",
                      (unsigned long long)cs2.chains,
                      (unsigned long long)cs2.dispatches,
                      (unsigned long long)cs2.transitions, cs2.wall_ms);
          for (const auto& [name, v] : cs2.per_kernel)
            std::printf("[engine]     %-30s %5llu dispatches %5llu switches\n",
                        name.c_str(), (unsigned long long)v.first,
                        (unsigned long long)v.second);
        }
      }
    }
  }
  const auto& rep = engine.placement();
  std::printf(
      "[engine] placement: npu ops=%zu host ops=%zu | npu ms=%.1f host "
      "ms=%.1f\n",
      rep.CountOn(eng::Device::kNpu), rep.CountOn(eng::Device::kHost),
      rep.MsOn(eng::Device::kNpu), rep.MsOn(eng::Device::kHost));
  std::map<std::string, std::pair<std::size_t, double>> by_kind;
  for (const auto& e : rep.Entries()) {
    auto& s = by_kind[std::string(eng::DeviceName(e.device)) + ":" + e.kind];
    s.first += 1;
    s.second += e.ms;
  }
  for (const auto& kv : by_kind)
    std::printf("[engine]   %-22s ops=%zu ms=%.1f\n", kv.first.c_str(),
                kv.second.first, kv.second.second);
  std::printf("[engine] all ops on the NPU: %s\n",
              rep.AllOnNpu() ? "yes" : "no");
  std::printf("[engine] WORST cos %.5f\n", worst);
  // Residual sums and LayerNorm run in bf16 on the device (fp32 on the host
  // path): each device LayerNorm costs about 1e-4 of cosine, the residual
  // stream about 0.002.
  return worst < 0.993 ? 1 : 0;
}

// --no-host: NPU only (clean latency numbers; no host-fp32 reference).
int QwenEmbNoHost(const std::string& gguf) {
  std::string err;
  auto npu = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kEmbedding,
                                   graph::LinearBackend::kNpuQ8, &err);
  if (!npu) {
    std::cerr << "npu load failed: " << err << "\n";
    return 2;
  }
  for (int rep = 0; rep < 4; ++rep) {
    for (std::size_t i = 0; i < kTexts.size(); ++i) {
      std::vector<float> n;
      std::size_t toks = 0;
      double ms = 0;
      if (!EmbedText(*npu, kTexts[i], &n, &toks, &ms, &err)) {
        std::cerr << "npu embed failed: " << err << "\n";
        return 2;
      }
      if (rep < 2)
        continue;
      const auto& s = npu->last_stats();
      std::printf(
          "npu-only text%zu tokens=%zu ms=%.1f (npu %.1f linear %.1f "
          "attn %.1f other %.1f)\n",
          i, toks, ms, s.npu_ms, s.linear_ms, s.attention_ms, s.other_host_ms);
    }
  }
  return 0;
}

int QwenEmb(const std::string& gguf, const std::string& out_path,
            bool host_only) {
  std::string err;
  auto host = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kEmbedding,
                                    graph::LinearBackend::kHostF32, &err);
  if (!host) {
    std::cerr << "host load failed: " << err << "\n";
    return 2;
  }
  std::unique_ptr<NpuQwen3Encoder> npu;
  if (!host_only) {
    const auto t0 = std::chrono::steady_clock::now();
    npu = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kEmbedding,
                                graph::LinearBackend::kNpuQ8, &err);
    if (!npu) {
      std::cerr << "npu load failed: " << err << "\n";
      return 2;
    }
    std::printf("npu load ms=%.0f\n", std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - t0)
                                          .count());
  }
  std::map<std::string, std::vector<float>> out;
  double worst = 1;
  for (int rep = 0; rep < 2; ++rep) {
    for (std::size_t i = 0; i < kTexts.size(); ++i) {
      std::vector<float> h, n;
      std::size_t toks = 0;
      double hms = 0, nms = 0;
      if (!EmbedText(*host, kTexts[i], &h, &toks, &hms, &err)) {
        std::cerr << "host embed failed: " << err << "\n";
        return 2;
      }
      out["host" + std::to_string(i)] = h;
      if (!npu)
        continue;
      if (!EmbedText(*npu, kTexts[i], &n, &toks, &nms, &err)) {
        std::cerr << "npu embed failed: " << err << "\n";
        return 2;
      }
      out["npu" + std::to_string(i)] = n;
      if (rep == 0)
        continue;
      const auto& s = npu->last_stats();
      const double c = Cosine(h, n);
      worst = std::min(worst, c);
      std::printf(
          "text%zu tokens=%zu npu_ms=%.1f (npu %.1f linear %.1f attn %.1f "
          "other %.1f) host_ms=%.0f cos(npu,host)=%.5f\n",
          i, toks, nms, s.npu_ms, s.linear_ms, s.attention_ms, s.other_host_ms,
          hms, c);
    }
  }
  if (npu)
    std::printf("WORST cos(npu,host)=%.5f\n", worst);
  if (npu && worst < 0.998) {
    std::cerr << "FAIL: worst cos " << worst << " < 0.998\n";
    return 1;
  }
  if (npu) {
    std::vector<std::vector<std::uint32_t>> ids(kTexts.size());
    for (std::size_t i = 0; i < ids.size(); ++i)
      if (!npu->EncodeText(kTexts[i], &ids[i], &err))
        return 2;
    if (!BatchMatches(*npu, *host, std::move(ids), 0.998, &err)) {
      std::cerr << "FAIL: " << err << "\n";
      return 1;
    }
  }
  if (!out_path.empty())
    WriteVecs(out_path, out);
  return 0;
}

const std::vector<std::pair<std::string, std::vector<std::string>>> kRerank = {
    {"What is the capital of France?",
     {"Paris is the capital and most populous city of France.",
      "The mitochondria is the powerhouse of the cell.",
      "Berlin is the capital of Germany, located on the river Spree."}},
    {"how to speed up embedding inference on a laptop NPU",
     {"Keeping quantized weights resident on the NPU and batching rows "
      "reduces latency for embedding models.",
      "Banana bread is made with ripe bananas, flour, sugar and eggs."}},
};

// bge-reranker as an NpuEngine: the encoder program plus the classification
// head (dense, tanh, projection, sigmoid) on the device. Reference = the host
// fp32 reranker.
int RerankEngine(const std::string& gguf) {
  namespace rr = mbufo::models::bge_reranker;
  std::string err;
  auto model = rr::EngineModel::Create(gguf, &err);
  if (!model) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  rr::EngineSession session(model.get());
  namespace eng = mbufo::core::npu::engine;
  eng::HrxNpuRuntime runtime;
  if (!runtime.Init(&err)) {
    std::cerr << "runtime failed: " << err << "\n";
    return 2;
  }
  eng::NpuOpLibrary lib;
  eng::RegisterBuiltinOps(&lib);
  mbufo::core::npu::NpuLoadArgs args;
  eng::BgeM3Engine engine(&runtime, &lib, &model->Encoder().F32(),
                          eng::PlacementPolicy::kNpuOnly, &model->Head());
  if (!engine.Load(args, &err)) {
    std::cerr << "engine load failed: " << err << "\n";
    return 2;
  }
  std::printf("[rerank] NPU-only load: ACCEPTED\n");
  double worst = 0;
  bool order_ok = true;
  for (const auto& [q, docs] : kRerank) {
    std::vector<float> ref, got;
    for (const auto& d : docs) {
      auto ids = session.EncodePair(q, d, &err);
      if (!ids) {
        std::cerr << "encode pair failed: " << err << "\n";
        return 2;
      }
      auto host = session.Score(*ids, false, &err);
      std::vector<float> row;
      const auto t0 = std::chrono::steady_clock::now();
      if (!host || !engine.Encode(*ids, &row, &err)) {
        std::cerr << "score failed: " << err << "\n";
        return 2;
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      std::printf("[rerank] tokens=%zu host=%.4f npu=%.4f %.1f ms\n",
                  ids->size(), host->score, row[0], ms);
      worst = std::max(worst, std::fabs(double(host->score) - row[0]));
      ref.push_back(host->score);
      got.push_back(row[0]);
    }
    for (std::size_t i = 0; i < ref.size(); ++i)
      for (std::size_t j = i + 1; j < ref.size(); ++j)
        if ((ref[i] > ref[j]) != (got[i] > got[j]))
          order_ok = false;
  }
  const auto& rep = engine.placement();
  std::printf(
      "[rerank] all ops on the NPU: %s; max |score diff| %.4f; ranking %s\n",
      rep.AllOnNpu() ? "yes" : "no", worst, order_ok ? "preserved" : "CHANGED");
  return rep.AllOnNpu() && order_ok && worst < 0.05 ? 0 : 1;
}

int QwenEmbEngine(const std::string& gguf) {
  std::string err;
  auto host = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kEmbedding,
                                    graph::LinearBackend::kHostF32, &err);
  auto reader = mbufo::core::GgufReader::OpenFile(gguf, &err);
  if (!host || !reader) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  namespace eng = mbufo::core::npu::engine;
  eng::HrxNpuRuntime runtime;
  if (!runtime.Init(&err)) {
    std::cerr << "runtime failed: " << err << "\n";
    return 2;
  }
  eng::NpuOpLibrary lib;
  eng::RegisterBuiltinOps(&lib);
  mbufo::core::npu::NpuLoadArgs args;
  eng::Qwen3EmbeddingEngine engine(&runtime, &lib, *reader,
                                   eng::PlacementPolicy::kNpuOnly);
  reader.reset();
  if (!engine.valid() || !engine.Load(args, &err)) {
    std::cerr << "engine load failed: "
              << (engine.valid() ? err : engine.load_error()) << "\n";
    return 2;
  }
  std::printf("[qwen-emb] NPU-only load: ACCEPTED\n");
  double worst = 1;
  for (int rep = 0; rep < 2; ++rep)
    for (const auto& t : kTexts) {
      auto ids = host->tokenizer().Encode(t);
      const auto eos = host->tokenizer().GetEosTokenId();
      if (!ids.empty() && ids.back() != eos)
        ids.push_back(eos);
      std::vector<float> ref, got;
      if (!host->Forward(ids, &ref, nullptr, &err)) {
        std::cerr << "host embed failed: " << err << "\n";
        return 2;
      }
      runtime.quant()->session()->ResetChainStats();
      const auto ops_before = engine.placement().Entries();
      const auto t0 = std::chrono::steady_clock::now();
      if (!engine.Encode(ids, &got, &err)) {
        std::cerr << "engine encode failed: " << err << "\n";
        return 2;
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      double nn = 0;
      for (float v : got)
        nn += double(v) * v;
      nn = std::sqrt(nn) + 1e-30;
      double dot = 0;
      for (std::size_t i = 0; i < ref.size(); ++i)
        dot += double(ref[i]) * got[i] / nn;
      std::printf("[qwen-emb] tokens=%zu cos=%.5f %.1f ms\n", ids.size(), dot,
                  ms);
      if (rep == 1 && std::getenv("MBUFO_NPU_OP_STATS") != nullptr) {
        std::map<std::string, std::pair<double, std::uint64_t>> by_kind;
        const auto ops_after = engine.placement().Entries();
        for (std::size_t k = 0; k < ops_after.size() && k < ops_before.size(); ++k) {
          auto& e2 = by_kind[ops_after[k].kind];
          e2.first += ops_after[k].ms - ops_before[k].ms;
          e2.second += ops_after[k].calls - ops_before[k].calls;
        }
        for (const auto& [kind, v] : by_kind)
          std::printf("[qwen-emb]   op %-12s %8.2f ms %4llu calls\n", kind.c_str(), v.first, (unsigned long long)v.second);
      }
      if (rep == 1 && std::getenv("MBUFO_NPU_DISPATCH_STATS") != nullptr) {
        const auto& cs2 = runtime.quant()->session()->chain_stats();
        std::printf("[qwen-emb]   %llu chains, %llu dispatches, %llu switches, %.0f ms in chains\n",
                    (unsigned long long)cs2.chains, (unsigned long long)cs2.dispatches,
                    (unsigned long long)cs2.transitions, cs2.wall_ms);
        for (const auto& [name, v] : cs2.per_kernel)
          std::printf("[qwen-emb]     %-30s %5llu dispatches %5llu switches\n", name.c_str(), (unsigned long long)v.first, (unsigned long long)v.second);
      }
      worst = std::min(worst, dot);
    }
  const auto& rep = engine.placement();
  std::printf("[qwen-emb] all ops on the NPU: %s; worst cos %.5f\n",
              rep.AllOnNpu() ? "yes" : "no", worst);
  return rep.AllOnNpu() && worst >= 0.99 ? 0 : 1;
}

int QwenRerankEngine(const std::string& gguf) {
  std::string err;
  auto host = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kReranker,
                                    graph::LinearBackend::kHostF32, &err);
  auto reader = mbufo::core::GgufReader::OpenFile(gguf, &err);
  if (!host || !reader) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  namespace eng = mbufo::core::npu::engine;
  eng::HrxNpuRuntime runtime;
  if (!runtime.Init(&err)) {
    std::cerr << "runtime failed: " << err << "\n";
    return 2;
  }
  eng::NpuOpLibrary lib;
  eng::RegisterBuiltinOps(&lib);
  mbufo::core::npu::NpuLoadArgs args;
  eng::Qwen3EmbeddingEngine engine(&runtime, &lib, *reader,
                                   eng::PlacementPolicy::kNpuOnly,
                                   host->no_yes_ids());
  reader.reset();
  if (!engine.valid() || !engine.Load(args, &err)) {
    std::cerr << "engine load failed: "
              << (engine.valid() ? err : engine.load_error()) << "\n";
    return 2;
  }
  std::printf("[qwen-rerank] NPU-only load: ACCEPTED\n");
  double worst = 0;
  bool order_ok = true;
  for (const auto& [q, docs] : kRerank) {
    std::vector<float> ref, got;
    for (const auto& d : docs) {
      const auto ids = host->RenderPairIds(q, d);
      float hs = 0;
      std::vector<float> row;
      const auto t0 = std::chrono::steady_clock::now();
      if (!ScoreOne(*host, q, d, &hs, nullptr, nullptr, &err) ||
          !engine.Encode(ids, &row, &err)) {
        std::cerr << "score failed: " << err << "\n";
        return 2;
      }
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - t0)
                            .count();
      std::printf(
          "[qwen-rerank] tokens=%zu host=%.4f npu=%.4f (host+npu %.0f ms)\n",
          ids.size(), hs, row[0], ms);
      worst = std::max(worst, std::fabs(double(hs) - row[0]));
      ref.push_back(hs);
      got.push_back(row[0]);
    }
    for (std::size_t i = 0; i < ref.size(); ++i)
      for (std::size_t j = i + 1; j < ref.size(); ++j)
        if ((ref[i] > ref[j]) != (got[i] > got[j]) &&
            std::fabs(ref[i] - ref[j]) > 0.05)
          order_ok = false;
  }
  const auto& rep = engine.placement();
  std::printf(
      "[qwen-rerank] all ops on the NPU: %s; max |score diff| %.4f; ranking "
      "%s\n",
      rep.AllOnNpu() ? "yes" : "no", worst, order_ok ? "preserved" : "CHANGED");
  return rep.AllOnNpu() && order_ok && worst < 0.1 ? 0 : 1;
}

int QwenDecode(const std::string& gguf) {
  std::string err;
  auto reader = mbufo::core::GgufReader::OpenFile(gguf, &err);
  auto host = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kEmbedding,
                                    graph::LinearBackend::kHostF32, &err);
  if (!reader || !host) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  namespace eng = mbufo::core::npu::engine;
  eng::HrxNpuRuntime runtime;
  if (!runtime.Init(&err)) {
    std::cerr << "runtime failed: " << err << "\n";
    return 2;
  }
  eng::NpuOpLibrary lib;
  eng::RegisterBuiltinOps(&lib);
  mbufo::core::npu::NpuLoadArgs args;
  eng::Qwen3EmbeddingEngine engine(&runtime, &lib, *reader,
                                   eng::PlacementPolicy::kNpuOnly);
  reader.reset();
  engine.EnableTopK();
  // Default 8 layers: resident weights of the full model plus the LM head
  // exceed the device buffer budget; with MBUFO_NPU_WEIGHT_BUDGET_MIB set
  // (weight streaming) MBUFO_DECODE_LAYERS=0 runs all 28.
  const char* ly = std::getenv("MBUFO_DECODE_LAYERS");
  const char* cx = std::getenv("MBUFO_DECODE_CTX");  // max context (default 512)
  engine.EnableDecoder(cx != nullptr ? std::strtoul(cx, nullptr, 10) : 512,
                       ly != nullptr ? std::strtoul(ly, nullptr, 10) : 8);
  if (!engine.valid() || !engine.Load(args, &err)) {
    std::cerr << "engine load failed: "
              << (engine.valid() ? err : engine.load_error()) << "\n";
    return 2;
  }
  std::printf("[qwen-decode] NPU-only load: ACCEPTED\n");
  auto ids = host->tokenizer().Encode(kTexts[2]);
  if (const char* rp = std::getenv("MBUFO_DECODE_REPEAT")) {  // longer prompt
    const auto one_copy = ids;
    for (unsigned r = 1, e = std::strtoul(rp, nullptr, 10); r < e; ++r)
      ids.insert(ids.end(), one_copy.begin(), one_copy.end());
  }
  const std::size_t n = ids.size();
  auto argmax = [](const std::vector<float>& v) {
    return static_cast<std::uint32_t>(std::max_element(v.begin(), v.end()) -
                                      v.begin());
  };
  // greedy continuation: prefill the prompt, then 6 decode steps; each step is
  // checked against a fresh prefill of the whole sequence so far (same engine,
  // new sequence)
  std::vector<float> lg;
  if (!engine.Step(ids, 0, &lg, &err)) {
    std::cerr << "prefill failed: " << err << "\n";
    return 2;
  }
  int bad = 0, dev_bad = 0;
  double worst = 1;
  for (int step = 0; step < 6; ++step) {
    const std::uint32_t next = argmax(lg);
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<float> dec;
    std::uint32_t dev_token = 0;
    const std::uint32_t one[1] = {next};
    runtime.quant()->session()->ResetChainStats();
    const auto before_ops = engine.placement().Entries();
    if (!engine.StepToken(one, ids.size(), &dev_token, &dec, &err)) {
      std::cerr << "decode failed: " << err << "\n";
      return 2;
    }
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    if (std::getenv("MBUFO_NPU_DISPATCH_STATS") != nullptr) {
      // per op kind: time inside Run() of every op of this step (transfers and
      // the executor loop are the difference to the step total)
      std::map<std::string, std::pair<double, std::uint64_t>> by_kind;
      const auto after_ops = engine.placement().Entries();
      double sum_ops = 0;
      for (std::size_t k = 0; k < after_ops.size() && k < before_ops.size();
           ++k) {
        const double d = after_ops[k].ms - before_ops[k].ms;
        auto& e = by_kind[after_ops[k].kind];
        e.first += d;
        e.second += after_ops[k].calls - before_ops[k].calls;
        sum_ops += d;
      }
      for (const auto& [kind, v] : by_kind)
        std::printf("[qwen-decode]   op %-12s %8.2f ms  %4llu calls\n",
                    kind.c_str(), v.first, (unsigned long long)v.second);
      std::printf("[qwen-decode]   ops total %.1f ms of %.0f ms step\n", sum_ops,
                  ms);
      const auto& cs = runtime.quant()->session()->chain_stats();
      std::printf(
          "[qwen-decode]   dispatch stats: %llu chains, %llu dispatches, %llu "
          "kernel switches, %.0f ms waiting on chains of %.0f ms\n",
          (unsigned long long)cs.chains, (unsigned long long)cs.dispatches,
          (unsigned long long)cs.transitions, cs.wall_ms, ms);
      for (const auto& [name, v] : cs.per_kernel)
        std::printf("[qwen-decode]     %-34s %5llu dispatches %5llu switches\n",
                    name.c_str(), (unsigned long long)v.first,
                    (unsigned long long)v.second);
    }
    ids.push_back(next);
    std::vector<float> full;
    if (!engine.Step(ids, 0, &full,
                     &err)) {  // restarts the sequence; the cache now holds the
                               // full prefill
      std::cerr << "reference prefill failed: " << err << "\n";
      return 2;
    }
    double ab = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < dec.size(); ++i) {
      ab += double(dec[i]) * full[i];
      aa += double(dec[i]) * dec[i];
      bb += double(full[i]) * full[i];
    }
    const double cs = ab / std::sqrt(aa * bb);
    const bool same = argmax(dec) == argmax(full);
    std::printf(
        "[qwen-decode] step %d pos=%zu token=%u decode %.0f ms, logits cos vs "
        "full prefill %.5f, next token %s\n",
        step, ids.size() - 1, next, ms, cs, same ? "same" : "DIFFERENT");
    if (dev_token != argmax(dec)) {
      ++dev_bad;
      std::printf("[qwen-decode] device argmax %u != host argmax %u\n",
                  dev_token, argmax(dec));
    }
    worst = std::min(worst, cs);
    bad += same ? 0 : 1;
    lg = full;
  }
  // top-k sampling on the device: the same position again (idempotent KV
  // write); temperature 0 must give the greedy token, a hot draw must stay
  // inside the host's top-40 for the same logits.
  int topk_bad = 0;
  {
    const std::uint32_t next = argmax(lg);
    const std::uint32_t one[1] = {next};
    std::vector<float> dec;
    std::uint32_t tok = 0, greedy = 0, drawn = 0;
    if (!engine.StepToken(one, ids.size(), &tok, &dec, &err)) {
      std::cerr << "decode failed: " << err << "\n";
      return 2;
    }
    std::vector<std::uint32_t> order(dec.size());
    std::iota(order.begin(), order.end(), 0u);
    std::partial_sort(order.begin(), order.begin() + 40, order.end(),
                      [&](std::uint32_t a, std::uint32_t b) {
                        return dec[a] > dec[b] || (dec[a] == dec[b] && a < b);
                      });
    eng::Qwen3EmbeddingEngine::SampleParams cold;
    cold.temperature = 0.f;
    bool ok = engine.StepSample(one, ids.size(), cold, &greedy, &err);
    eng::Qwen3EmbeddingEngine::SampleParams hot;
    hot.temperature = 1.5f;
    hot.top_k = 40;
    hot.top_p = 1.0f;
    hot.uniform = 0.93;
    ok = ok && engine.StepSample(one, ids.size(), hot, &drawn, &err);
    const bool in40 = std::find(order.begin(), order.begin() + 40, drawn) !=
                      order.begin() + 40;
    std::printf(
        "[qwen-decode] top-k sampling: ok=%d greedy %u (argmax %u) draw %u in "
        "host top-40: %d\n",
        ok ? 1 : 0, greedy, tok, drawn, in40 ? 1 : 0);
    topk_bad = (!ok || greedy != tok || !in40) ? 1 : 0;
  }
  std::printf(
      "[qwen-decode] all ops on the NPU: %s; worst cos %.5f; token mismatches "
      "%d\n",
      engine.placement().AllOnNpu() ? "yes" : "no", worst, bad);
  return engine.placement().AllOnNpu() && topk_bad == 0 &&
                 worst > (ly != nullptr ? 0.99 : 0.998)
             ? 0
             : 1;  // near-tied logits may flip the argmax
}

int QwenRerank(const std::string& gguf, bool host_only) {
  std::string err;
  auto host = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kReranker,
                                    graph::LinearBackend::kHostF32, &err);
  if (!host) {
    std::cerr << "host load failed: " << err << "\n";
    return 2;
  }
  std::unique_ptr<NpuQwen3Encoder> npu;
  if (!host_only) {
    npu = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kReranker,
                                graph::LinearBackend::kNpuQ8, &err);
    if (!npu) {
      std::cerr << "npu load failed: " << err << "\n";
      return 2;
    }
  }
  double worst = 0;
  for (int rep = 0; rep < 2; ++rep) {
    for (const auto& [q, docs] : kRerank) {
      for (const auto& d : docs) {
        float hs = 0, ns = 0;
        std::size_t toks = 0;
        double hms = 0, nms = 0;
        if (!ScoreOne(*host, q, d, &hs, &toks, &hms, &err)) {
          std::cerr << "host rerank failed: " << err << "\n";
          return 2;
        }
        if (!npu) {
          if (rep == 1)
            std::printf("host score=%.5f tokens=%zu\n", hs, toks);
          continue;
        }
        if (!ScoreOne(*npu, q, d, &ns, &toks, &nms, &err)) {
          std::cerr << "npu rerank failed: " << err << "\n";
          return 2;
        }
        if (rep == 0)
          continue;
        worst = std::max(worst, std::fabs(double(hs) - ns));
        std::printf(
            "tokens=%zu npu_ms=%.1f host_ms=%.0f score npu=%.5f "
            "host=%.5f | %.40s\n",
            toks, nms, hms, ns, hs, d.c_str());
      }
    }
  }
  // The documents of one query as a single batch behind the shared prompt.
  for (const auto& [q, docs] : kRerank) {
    if (!npu)
      break;
    std::vector<float> scores;
    double ms = 0;
    if (!npu->Score(q, docs, "", &scores, nullptr, &ms, &err)) {
      std::cerr << "npu batch rerank failed: " << err << "\n";
      return 2;
    }
    std::printf("batch of %zu: %.1f ms\n", docs.size(), ms);
    for (std::size_t i = 0; i < docs.size(); ++i) {
      float hs = 0;
      if (!ScoreOne(*host, q, docs[i], &hs, nullptr, nullptr, &err))
        return 2;
      worst = std::max(worst, std::fabs(double(hs) - scores[i]));
    }
  }
  if (npu)
    std::printf("MAX |score_npu - score_host|=%.5f\n", worst);
  if (npu && worst > 0.01) {
    std::cerr << "FAIL: max score diff " << worst << " > 0.01\n";
    return 1;
  }
  return 0;
}

// EmbeddingGemma 2: graph (host fp32 and Q8 NPU) vs the model's own CPU
// reference, including an input longer than the 128-row legacy NPU limit.
int GemmaEmb(const std::string& gguf, bool host_only) {
  std::string err;
  auto model = mbufo::models::embeddinggemma2::EngineModel::Create(gguf, &err);
  if (!model) {
    std::cerr << "load failed: " << err << "\n";
    return 2;
  }
  const auto& cfg = model->GetConfig();
  auto make = [&](graph::LinearBackend b)
      -> std::unique_ptr<mbufo::core::npu::NpuGraphEmbGemma2> {
    auto g = std::make_unique<mbufo::core::npu::NpuGraphEmbGemma2>();
    if (!g->Init(model->GetReader(), cfg, b, &err)) {
      std::cerr << "graph init failed: " << err << "\n";
      return nullptr;
    }
    return g;
  };
  auto host = make(graph::LinearBackend::kHostF32);
  if (!host)
    return 2;
  std::unique_ptr<mbufo::core::npu::NpuGraphEmbGemma2> npu;
  if (!host_only) {
    npu = make(graph::LinearBackend::kNpuQ8);
    if (!npu)
      return 2;
  }
  std::vector<std::string> texts = kTexts;
  std::string long_text;
  const int long_n = std::getenv("MBUFO_GEMMA_LONG_SENTENCES") != nullptr
                         ? std::atoi(std::getenv("MBUFO_GEMMA_LONG_SENTENCES"))
                         : 18;
  for (int i = 0; i < long_n; ++i) {
    long_text +=
        "Sentence number " + std::to_string(i) +
        " talks about embeddings running on a neural processing unit. ";
  }
  texts.push_back(long_text);
  double worst_host = 1, worst_npu = 1;
  for (int rep = 0; rep < 2; ++rep) {
    for (std::size_t i = 0; i < texts.size(); ++i) {
      const auto ids = model->Encode(texts[i]);
      if (ids.size() > host->MaxTokens())
        continue;
      const auto ref = model->Embed(ids, &err);
      if (!ref) {
        std::cerr << "cpu reference failed: " << err << "\n";
        return 2;
      }
      std::vector<float> h, n;
      double hms = 0, nms = 0;
      if (!host->Forward(ids, &h, &hms, &err)) {
        std::cerr << "host graph failed: " << err << "\n";
        return 2;
      }
      const double ch = Cosine(h, ref->values);
      worst_host = std::min(worst_host, ch);
      if (!npu)
        continue;
      if (!npu->Forward(ids, &n, &nms, &err)) {
        std::cerr << "npu graph failed: " << err << "\n";
        return 2;
      }
      const double cn = Cosine(n, ref->values);
      if (rep == 1) {
        worst_npu = std::min(worst_npu, cn);
        std::printf(
            "text%zu tokens=%zu npu_ms=%.1f (linear %.1f attention %.1f other "
            "host %.1f) cpu_graph_ms=%.1f cos(host,cpu)=%.5f cos(npu,cpu)=%.5f\n",
            i, ids.size(), nms, npu->last_stats().linear_ms,
            npu->last_stats().attention_ms, npu->last_stats().other_host_ms, hms, ch,
            cn);
      }
    }
  }
  std::printf("WORST cos(host graph,cpu)=%.5f\n", worst_host);
  if (worst_host < 0.9999) {
    std::cerr << "FAIL: host graph deviates from the CPU reference\n";
    return 1;
  }
  if (npu) {
    std::vector<std::vector<std::uint32_t>> ids;
    for (const auto& t : kTexts)
      ids.push_back(model->Encode(t));
    if (!BatchMatches(*npu, *host, std::move(ids), 0.993, &err)) {
      std::cerr << "FAIL: " << err << "\n";
      return 1;
    }
    std::printf("WORST cos(npu graph,cpu)=%.5f\n", worst_npu);
    if (worst_npu < 0.993) {
      std::cerr << "FAIL: npu graph cos " << worst_npu << " < 0.993\n";
      return 1;
    }
  }
  return 0;
}

}  // namespace


// Qwen3-4B text encoder (Z-Image / FLUX.2) on the engine: first `layers` layers
// of the safetensors directory, every row of the raw hidden state; compared
// with a float32 reference file (T x hidden floats) when given.
int TeEngine(const std::string& dir, std::size_t layers,
             const std::string& ref_path) {
  namespace eng = mbufo::core::npu::engine;
  std::string err;
  eng::HrxNpuRuntime runtime;
  if (!runtime.Init(&err)) {
    std::cerr << "runtime failed: " << err << "\n";
    return 2;
  }
  eng::NpuOpLibrary lib;
  eng::RegisterBuiltinOps(&lib);
  eng::Qwen3EmbeddingEngine::SafetensorsConfig cfg;
  cfg.dir = dir;
  cfg.layers = layers;
  const bool use_taps = std::getenv("MBUFO_TE_TAPS") != nullptr;
  if (use_taps)
    cfg.taps = {layers - 1};
  eng::Qwen3EmbeddingEngine engine(&runtime, &lib, cfg,
                                   eng::PlacementPolicy::kNpuOnly);
  if (!engine.valid()) {
    std::cerr << "load failed: " << engine.load_error() << "\n";
    return 2;
  }
  mbufo::core::npu::NpuLoadArgs args;
  if (!engine.Load(args, &err)) {
    std::cerr << "engine load failed: " << err << "\n";
    return 2;
  }
  std::vector<std::uint32_t> ids;
  for (std::uint32_t i = 0; i < 32; ++i)
    ids.push_back(1000 + i * 131);
  std::vector<float> got;
  double ms = 0;
  for (int rep = 0; rep < 2; ++rep) {
    runtime.quant()->session()->ResetChainStats();
    const auto ops_before = engine.placement().Entries();
    const auto t0 = std::chrono::steady_clock::now();
    if (use_taps) {
      std::vector<std::vector<float>> tp;
      if (!engine.EncodeTaps(ids, &tp, &err)) {
        std::cerr << "encode taps failed: " << err << "\n";
        return 2;
      }
      got.assign(ids.size() * engine.hidden_pad(), 0.0F);
      for (std::size_t t = 0; t < ids.size(); ++t)
        std::copy(tp[0].begin() + t * 2560, tp[0].begin() + (t + 1) * 2560,
                  got.begin() + t * engine.hidden_pad());
    } else if (const char* kf = std::getenv("MBUFO_TE_KEEP_FROM")) {
      std::vector<std::uint8_t> keep(ids.size(), 1);
      for (std::size_t i = 0; i < std::strtoul(kf, nullptr, 10) && i < keep.size(); ++i)
        keep[i] = 0;
      if (!engine.EncodeKeep(ids, keep, &got, &err)) {
        std::cerr << "encode keep failed: " << err << "\n";
        return 2;
      }
    } else if (!engine.Encode(ids, &got, &err)) {
      std::cerr << "encode failed: " << err << "\n";
      return 2;
    }
    ms = std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - t0)
             .count();
    std::printf("[te-engine] layers=%zu tokens=%zu %.1f ms\n", layers,
                ids.size(), ms);
    if (rep == 1 && std::getenv("MBUFO_NPU_OP_STATS") != nullptr) {
      std::map<std::string, std::pair<double, std::uint64_t>> by_kind;
      const auto ops_after = engine.placement().Entries();
      for (std::size_t k = 0; k < ops_after.size() && k < ops_before.size(); ++k) {
        auto& e2 = by_kind[ops_after[k].kind];
        e2.first += ops_after[k].ms - ops_before[k].ms;
        e2.second += ops_after[k].calls - ops_before[k].calls;
      }
      for (const auto& [kind, v] : by_kind)
        std::printf("[te-engine]   op %-12s %8.2f ms %5llu calls\n", kind.c_str(), v.first, (unsigned long long)v.second);
    }
    if (rep == 1 && std::getenv("MBUFO_NPU_DISPATCH_STATS") != nullptr) {
      const auto& cs2 = runtime.quant()->session()->chain_stats();
      std::printf("[te-engine]   %llu chains, %llu dispatches, %llu switches, %.0f ms in chains\n",
                  (unsigned long long)cs2.chains, (unsigned long long)cs2.dispatches,
                  (unsigned long long)cs2.transitions, cs2.wall_ms);
      for (const auto& [name, v] : cs2.per_kernel)
        std::printf("[te-engine]     %-30s %5llu dispatches %5llu switches\n", name.c_str(), (unsigned long long)v.first, (unsigned long long)v.second);
    }
  }
  const std::size_t hp = engine.hidden_pad(), H = 2560, T = ids.size();
  if (got.size() != T * hp) {
    std::printf("[te-engine] unexpected output size %zu\n", got.size());
    return 1;
  }
  if (ref_path.empty())
    return 0;
  std::ifstream ifs(ref_path, std::ios::binary);
  std::vector<float> ref(T * H);
  ifs.read(reinterpret_cast<char*>(ref.data()),
           static_cast<std::streamsize>(ref.size() * sizeof(float)));
  if (!ifs.good()) {
    std::printf("[te-engine] reference file unreadable\n");
    return 1;
  }
  double worst = 1, mean = 0, pad_max = 0;
  const std::size_t skip =
      std::getenv("MBUFO_TE_KEEP_FROM") != nullptr
          ? std::strtoul(std::getenv("MBUFO_TE_KEEP_FROM"), nullptr, 10)
          : 0;
  double skipped_max = 0;
  for (std::size_t t = 0; t < T; ++t) {
    if (t < skip) {  // masked (padded) rows must come back as zeros
      for (std::size_t c = 0; c < hp; ++c)
        skipped_max = std::max(skipped_max, std::abs(double(got[t * hp + c])));
      continue;
    }
    double dot = 0, a = 0, b = 0;
    for (std::size_t c = 0; c < H; ++c) {
      const double x = got[t * hp + c], y = ref[t * H + c];
      dot += x * y;
      a += x * x;
      b += y * y;
    }
    for (std::size_t c = H; c < hp; ++c)
      pad_max = std::max(pad_max, std::abs(double(got[t * hp + c])));
    const double cs = dot / (std::sqrt(a * b) + 1e-30);
    worst = std::min(worst, cs);
    mean += cs / (T - skip);
  }
  std::printf("[te-engine] placement: %s all_on_npu=%d\n",
              engine.placement().Summary().c_str(),
              engine.placement().AllOnNpu() ? 1 : 0);
  std::printf("[te-engine] cos worst %.5f mean %.5f, max |pad column| %.4g, max |masked row| %.4g\n",
              worst, mean, pad_max, skipped_max);
  return worst > 0.98 && skipped_max == 0 ? 0 : 1;
}


// Stage 66: NPU vs host-fp32 (router twin) latency per input length for the three embedding models.
// usage: emb-route bge|qwen|gemma <gguf>   (median of 5 runs, ms; "ids" are synthetic in-vocab tokens)
int EmbRoute(const std::string& kind, const std::string& gguf) {
  // Build the CPU twin; the bench picks the side itself.
#if defined(_WIN32)
  (void)_putenv_s("MBUFO_EMB_CPU_MAX_TOKENS", "1000000");
#else
  ::setenv("MBUFO_EMB_CPU_MAX_TOKENS", "1000000", 1);
#endif
  std::string err;
  std::function<void(std::size_t)> set_max;
  std::function<bool(const std::vector<std::uint32_t>&, double*)> run;
  std::unique_ptr<mbufo::models::bge_m3::EngineModel> bge_model;
  std::unique_ptr<mbufo::models::embeddinggemma2::EngineModel> gemma_model;
  mbufo::core::npu::NpuGraphBgeRuntime bge;
  std::unique_ptr<mbufo::core::npu::NpuGraphEmbGemma2> gemma;
  std::unique_ptr<NpuQwen3Encoder> qwen;
  std::size_t maxn = 512;
  std::uint32_t eos = 1;
  if (kind == "bge") {
    bge_model = mbufo::models::bge_m3::ModelRegistry::Instance().Create("bge-m3", gguf, &err);
    if (!bge_model || !bge.Init(bge_model->F32(), graph::LinearBackend::kNpuQ8, &err)) {
      std::cerr << "bge init failed: " << err << "\n";
      return 2;
    }
    set_max = [&](std::size_t n) { bge.set_cpu_max_tokens(n); };
    run = [&](const std::vector<std::uint32_t>& ids, double* ms) {
      std::vector<float> o;
      return bge.Forward(ids, &o, ms, &err);
    };
  } else if (kind == "gemma") {
    gemma_model = mbufo::models::embeddinggemma2::EngineModel::Create(gguf, &err);
    if (!gemma_model) { std::cerr << "load failed: " << err << "\n"; return 2; }
    gemma = std::make_unique<mbufo::core::npu::NpuGraphEmbGemma2>();
    if (!gemma->Init(gemma_model->GetReader(), gemma_model->GetConfig(), graph::LinearBackend::kNpuQ8, &err)) {
      std::cerr << "gemma init failed: " << err << "\n";
      return 2;
    }
    set_max = [&](std::size_t n) { gemma->set_cpu_max_tokens(n); };
    run = [&](const std::vector<std::uint32_t>& ids, double* ms) {
      std::vector<float> o;
      return gemma->Forward(ids, &o, ms, &err);
    };
  } else {
    qwen = NpuQwen3Encoder::Load(gguf, NpuQwen3Encoder::Role::kEmbedding, graph::LinearBackend::kNpuQ8, &err);
    if (!qwen) { std::cerr << "qwen load failed: " << err << "\n"; return 2; }
    set_max = [&](std::size_t n) { qwen->set_cpu_max_tokens(n); };
    run = [&](const std::vector<std::uint32_t>& ids, double* ms) {
      std::vector<float> o;
      return qwen->Forward(ids, &o, ms, &err);
    };
  }
  std::printf("%s cpu_twin_default_max=%s\n", kind.c_str(), std::getenv("MBUFO_EMB_CPU_MAX_TOKENS"));
  for (std::size_t n : {4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 160, 200, 256, 384, 512}) {
    if (n > maxn) break;
    std::vector<std::uint32_t> ids(n);
    for (std::size_t i = 0; i < n; ++i) ids[i] = static_cast<std::uint32_t>(1000 + (i * 37) % 20000);
    ids[0] = 2;
    ids[n - 1] = eos;
    double med[2] = {0, 0};
    for (int side = 0; side < 2; ++side) {  // 0 = NPU, 1 = CPU twin
      set_max(side == 0 ? 0 : 1000000);
      std::vector<double> t;
      for (int r = 0; r < 7; ++r) {
        double ms = 0;
        if (!run(ids, &ms)) { std::cerr << "run failed: " << err << "\n"; return 2; }
        if (r >= 2) t.push_back(ms);
      }
      std::sort(t.begin(), t.end());
      med[side] = t[t.size() / 2];
    }
    std::printf("%s tokens=%zu npu=%.1f cpu=%.1f ms  -> %s (%.2fx)\n", kind.c_str(), n, med[0], med[1],
                med[1] < med[0] ? "CPU" : "NPU", med[1] < med[0] ? med[0] / med[1] : med[1] / med[0]);
    std::fflush(stdout);
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cerr << "usage: see header comment\n";
    return 2;
  }
  const std::string mode = argv[1];
  const std::string a = argv[2];
  // CTest: weights absent on this machine => skip (SKIP_RETURN_CODE 77).
  if ((mode.rfind("qwen-", 0) == 0 || mode == "gemma-emb" ||
       mode == "bge-check" || mode == "bge-device" || mode == "bge-engine" ||
       mode == "qwen-emb-engine" || mode == "qwen-rerank-engine" ||
       mode == "qwen-decode" || mode == "rerank-engine") &&
      !std::filesystem::exists(a)) {
    std::cout << "SKIP: weights not found: " << a << "\n";
    return 77;
  }
  auto has = [&](const char* f) {
    for (int i = 3; i < argc; ++i) {
      if (std::string(argv[i]) == f)
        return true;
    }
    return false;
  };
  if (mode == "te-engine")
    return TeEngine(a, argc >= 4 ? std::strtoul(argv[3], nullptr, 10) : 2,
                    argc >= 5 ? argv[4] : "");
  if (mode == "bge-ref" && argc >= 4)
    return Bge(true, a, argv[3], false);
  if (mode == "bge-graph" && argc >= 4)
    return Bge(false, a, argv[3], has("--host"));
  if (mode == "qwen-emb" && has("--no-host"))
    return QwenEmbNoHost(a);
  if (mode == "qwen-emb") {
    return QwenEmb(a, argc >= 4 && argv[3][0] != '-' ? argv[3] : "",
                   has("--host-only"));
  }
  if (mode == "qwen-rerank")
    return QwenRerank(a, has("--host-only"));
  if (mode == "gemma-emb")
    return GemmaEmb(a, has("--host-only"));
  if (mode == "bge-check")
    return BgeCheck(a);
  if (mode == "qwen-decode")
    return QwenDecode(argv[2]);
  if (mode == "qwen-rerank-engine")
    return QwenRerankEngine(argv[2]);
  if (mode == "qwen-emb-engine")
    return QwenEmbEngine(argv[2]);
  if (mode == "emb-route" && argc >= 4)
    return EmbRoute(a, argv[3]);
  if (mode == "bge-engine")
    return BgeEngine(a);
  if (mode == "rerank-engine")
    return RerankEngine(a);
  if (mode == "bge-device")
    return BgeDevice(a, argc > 3 && std::string(argv[3]) == "--device-only");
  std::cerr << "unknown mode\n";
  return 2;
}
