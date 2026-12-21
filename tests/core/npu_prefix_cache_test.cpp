// Unit tests for NPU snapshot compression (blocked_kv::KvCodecQ8),
// SHA-256 integrity, ResourceLedger-backed LRU eviction, disk persistence,
// ContinuationDeclaration validation, and shared sampling + JSON constraint
// integration (zero HIP / zero NPU hardware required).

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <random>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_blocked_kv_attn.hpp"
#include "src/core/compute/npu/npu_prefix_cache.hpp"
#include "src/core/compute/npu/npu_snapshot.hpp"
#include "src/core/engine/continuation_contract.hpp"
#include "src/core/json.hpp"
#include "src/core/json_constraint.hpp"
#include "src/core/sampling.hpp"

namespace {

int g_failures = 0;

void Check(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    ++g_failures;
  }
}

double Cosine(const std::vector<float>& a, const std::vector<float>& b) {
  double dot = 0, na = 0, nb = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
}

void TestQ8KvRoundTrip() {
  using namespace mbufo::core::npu;
  constexpr std::size_t kLayers = 4;
  constexpr std::size_t kPos = 32;
  constexpr std::size_t kKvh = 4;
  constexpr std::size_t kHd = 128;
  constexpr std::size_t kKvDim = kKvh * kHd;

  std::mt19937 rng(42);
  std::normal_distribution<float> dist(0.0F, 1.5F);
  std::vector<float> orig_k(kLayers * kPos * kKvDim);
  std::vector<float> orig_v(kLayers * kPos * kKvDim);
  for (float& x : orig_k) x = dist(rng);
  for (float& x : orig_v) x = dist(rng);

  Qwen3NpuSnapshot snap;
  snap.compat_id = "test-model|v1";
  snap.pos = kPos;
  snap.layers = kLayers;
  snap.kv_heads = kKvh;
  snap.head_dim = kHd;
  snap.kv_format = SnapshotKvFormat::kQ8Blocked;
  const std::size_t layer_bytes = kPos * snap.kv_row_bytes();
  snap.kv_k.resize(kLayers * layer_bytes);
  snap.kv_v.resize(kLayers * layer_bytes);
  snap.gdn_state = {0.5F, -1.25F, 3.0F};
  snap.gdn_conv = {0.1F, 0.2F};
  snap.lfm_conv_state = {-0.75F};
  snap.last_hidden = {1.0F, 2.0F, 3.0F, 4.0F};

  for (std::size_t l = 0; l < kLayers; ++l) {
    snap.PackKvLayer(l, orig_k.data() + l * kPos * kKvDim,
                     orig_v.data() + l * kPos * kKvDim);
  }
  Check(snap.valid_layout(), "Q8 snapshot valid_layout");
  const double ratio = static_cast<double>(snap.uncompressed_kv_bytes()) /
                       static_cast<double>(snap.kv_k.size() + snap.kv_v.size());
  Check(ratio > 3.7 && ratio < 3.8, "Q8 compression ratio ~3.76x vs FP32");

  // Unpack and verify fidelity
  std::vector<float> dec_k(orig_k.size()), dec_v(orig_v.size());
  for (std::size_t l = 0; l < kLayers; ++l) {
    snap.UnpackKvLayer(l, dec_k.data() + l * kPos * kKvDim,
                       dec_v.data() + l * kPos * kKvDim);
  }
  const double ck = Cosine(orig_k, dec_k);
  const double cv = Cosine(orig_v, dec_v);
  std::fprintf(stderr, "[test] Q8 KV round-trip cos_k=%.6f cos_v=%.6f ratio=%.2fx\n",
               ck, cv, ratio);
  Check(ck > 0.9999 && cv > 0.9999, "Q8 KV round-trip cosine > 0.9999");

  // Serialize / Deserialize + corruption + compat mismatch checks
  auto bytes = snap.Serialize();
  Qwen3NpuSnapshot loaded;
  std::string err;
  Check(Qwen3NpuSnapshot::Deserialize(bytes, "test-model|v1", &loaded, &err),
        "Serialize/Deserialize round-trip");
  Check(loaded.gdn_state == snap.gdn_state && loaded.gdn_conv == snap.gdn_conv &&
            loaded.lfm_conv_state == snap.lfm_conv_state &&
            loaded.last_hidden == snap.last_hidden,
        "Recurrent/conv/last_hidden exact FP32 round-trip");
  Check(!Qwen3NpuSnapshot::Deserialize(bytes, "other-model|v1", &loaded, &err),
        "Reject compat mismatch");
  auto bad = bytes;
  bad[bad.size() / 2] ^= 0xFF;
  Check(!Qwen3NpuSnapshot::Deserialize(bad, "test-model|v1", &loaded, &err),
        "Reject corrupted checksum");
}

void TestPrefixCacheLruAndDisk() {
  using namespace mbufo::core::npu;
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "mbufo_npu_prefix_cache_test";
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);

  auto make_snap = [](const std::string& cid, std::size_t pos) {
    auto s = std::make_shared<Qwen3NpuSnapshot>();
    s->compat_id = cid;
    s->pos = pos;
    s->layers = 2;
    s->kv_heads = 2;
    s->head_dim = 64;
    s->kv_format = SnapshotKvFormat::kQ8Blocked;
    const std::size_t lb = pos * s->kv_row_bytes();
    s->kv_k.assign(2 * lb, 7u);
    s->kv_v.assign(2 * lb, 9u);
    s->last_hidden = {static_cast<float>(pos)};
    return s;
  };

  const auto s1 = make_snap("m|v1", 64);
  const std::size_t one_sz = s1->bytes();
  // Budget fits exactly 2 entries in RAM, forcing LRU eviction on the 3rd.
  NpuPrefixCacheOptions opts;
  opts.ram_budget_bytes = one_sz * 2 + 128;
  opts.disk_budget_bytes = 64ull * 1024ull * 1024ull;
  opts.disk_dir = tmp_dir;
  {
    NpuPrefixCache cache(opts);
    const std::string k1 = NpuPrefixCache::MakeKey("m|v1", "img", "sha1", "a");
    const std::string k2 = NpuPrefixCache::MakeKey("m|v1", "img", "sha2", "b");
    const std::string k3 = NpuPrefixCache::MakeKey("m|v1", "img", "sha3", "c");
    cache.Store(k1, s1);
    cache.Store(k2, make_snap("m|v1", 64));
    // Touch k1 so k2 becomes LRU victim when k3 arrives.
    Check(cache.Lookup(k1, "m|v1") != nullptr, "k1 RAM hit");
    cache.Store(k3, make_snap("m|v1", 64));
    auto st = cache.Stats();
    Check(st.evictions_ram >= 1, "LRU eviction occurred under ResourceLedger");
    Check(st.entries_ram == 2, "RAM holds 2 entries");

    // Simulate restart: new NpuPrefixCache reads from disk!
    NpuPrefixCache restarted(opts);
    auto r = restarted.Lookup(k2, "m|v1");
    Check(r != nullptr && r->pos == 64 && r->last_hidden[0] == 64.0F,
          "Disk cache hit survives restart");
    Check(restarted.Stats().hits_disk == 1, "hits_disk == 1");
    Check(restarted.Lookup(k2, "wrong|v1") == nullptr,
          "Incompatible disk entry rejected");
  }
  std::filesystem::remove_all(tmp_dir, ec);
}

void TestContinuationContract() {
  using namespace mbufo::core::engine;
  const ContinuationDeclaration decl = {
      ContinuationFeature::Yes(),
      ContinuationFeature::Yes(),
      ContinuationFeature::Yes(),
  };
  const auto rep = ValidateContinuationContract(decl);
  Check(rep.ok(), "ValidateContinuationContract accepts NPU declaration");
}

void TestSamplingAndJsonConstraint() {
  using namespace mbufo::sampling;
  SamplingConfig greedy;
  greedy.Validate();
  Check(greedy.can_use_unmodified_argmax(), "default config uses argmax fast-path");

  SamplingConfig samp;
  samp.temperature = 0.7F;
  samp.top_k = 4;
  samp.top_p = 0.9F;
  samp.seed = 123;
  samp.repeat_penalty = 1.15F;
  samp.Validate();
  Check(!samp.can_use_unmodified_argmax(), "sampled config disables raw argmax");

  const std::vector<TokenId> init_hist = {1};
  std::vector<float> logits = {0.1F, 2.5F, 1.0F, 0.2F, -1.0F, 0.5F};
  SamplerState st1(samp, init_hist);
  SamplerState st2(samp, init_hist);
  const TokenId t1 = st1.Sample(logits);
  const TokenId t2 = st2.Sample(logits);
  Check(t1 == t2, "seeded SamplerState is deterministic");

  auto grammar = JsonConstraint::Object();
  auto vocab = std::make_shared<ConstraintVocabulary>(
      4u, [](std::uint32_t id) -> ConstraintVocabulary::Piece {
        if (id == 0) return {"{", false};
        if (id == 1) return {"\"a\":1}", false};
        if (id == 2) return {"hello", false};
        return {"", true};
      });
  auto tc = std::make_shared<TokenConstraint>();
  tc->grammar = grammar;
  tc->vocabulary = vocab;
  SamplingConfig constrained;
  constrained.constraint = tc;
  SamplerState cs(constrained);
  std::vector<float> cl = {0.0F, 0.0F, 100.0F, 0.0F};
  Check(cs.Sample(cl) == 0u, "JsonConstraint blocks invalid 'hello' token and picks '{'");
}

}  // namespace

void TestRotatedFormatsAndFusedAttn() {
  using namespace mbufo::core::npu;
  constexpr std::size_t kLayers = 2;
  constexpr std::size_t kPos = 128;
  constexpr std::size_t kKvh = 4;
  constexpr std::size_t kHd = 128;
  constexpr std::size_t kKvDim = kKvh * kHd;

  // Synthetic post-RoPE KV with sharp channel outliers (10x spike on lane 3).
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0F, 0.5F);
  std::vector<float> orig_k(kLayers * kPos * kKvDim);
  std::vector<float> orig_v(kLayers * kPos * kKvDim);
  for (std::size_t i = 0; i < orig_k.size(); ++i) {
    orig_k[i] = dist(rng);
    orig_v[i] = dist(rng);
    if ((i % 32u) == 3u) {
      orig_k[i] *= 18.0F;  // peak/RMS >> 3.5 -> triggers adaptive rotation
      orig_v[i] *= 16.0F;
    }
  }

  const SnapshotKvFormat fmts[] = {
      SnapshotKvFormat::kQ8Blocked,    SnapshotKvFormat::kQ8RotBlocked,
      SnapshotKvFormat::kK8V4Blocked,  SnapshotKvFormat::kK8V4RotBlocked,
      SnapshotKvFormat::kQ4Blocked,    SnapshotKvFormat::kQ4RotBlocked,
  };
  double ck_q4 = 0.0, ck_q4_rot = 0.0, cv_q4 = 0.0, cv_q4_rot = 0.0;
  for (auto fmt : fmts) {
    Qwen3NpuSnapshot snap;
    snap.compat_id = "rot-test|v1";
    snap.pos = kPos;
    snap.layers = kLayers;
    snap.kv_heads = kKvh;
    snap.head_dim = kHd;
    snap.kv_format = fmt;
    const std::size_t klb = kPos * snap.kv_k_row_bytes();
    const std::size_t vlb = kPos * snap.kv_v_row_bytes();
    snap.kv_k.resize(kLayers * klb);
    snap.kv_v.resize(kLayers * vlb);
    for (std::size_t l = 0; l < kLayers; ++l) {
      snap.PackKvLayer(l, orig_k.data() + l * kPos * kKvDim,
                       orig_v.data() + l * kPos * kKvDim);
    }
    Check(snap.valid_layout(), "rotated snapshot valid_layout");
    const double ratio =
        static_cast<double>(snap.uncompressed_kv_bytes()) /
        static_cast<double>(snap.kv_k.size() + snap.kv_v.size());
    std::vector<float> dec_k(orig_k.size()), dec_v(orig_v.size());
    for (std::size_t l = 0; l < kLayers; ++l) {
      snap.UnpackKvLayer(l, dec_k.data() + l * kPos * kKvDim,
                         dec_v.data() + l * kPos * kKvDim);
    }
    const double ck = Cosine(orig_k, dec_k);
    const double cv = Cosine(orig_v, dec_v);
    std::fprintf(stderr, "[test] %-10s ratio=%.2fx cos_k=%.6f cos_v=%.6f\n",
                 SnapshotKvFormatName(fmt), ratio, ck, cv);
    if (fmt == SnapshotKvFormat::kQ4Blocked) {
      ck_q4 = ck;
      cv_q4 = cv;
    } else if (fmt == SnapshotKvFormat::kQ4RotBlocked) {
      ck_q4_rot = ck;
      cv_q4_rot = cv;
    }

    // Round-trip MNPS v1 serialization
    auto raw = snap.Serialize();
    Qwen3NpuSnapshot loaded;
    std::string err;
    Check(Qwen3NpuSnapshot::Deserialize(raw, "rot-test|v1", &loaded, &err),
          "MNPS round-trip for rotated/k8v4/q4 format");

    // Zero-copy BlockedKvCache Export/Import + fused DecodeHeadBlocked parity
    // vs explicit unpacked FP32 DecodeHeadWindowF32!
    blocked_attn::BlockedKvCache bkv_cache;
    bkv_cache.Reset(fmt, kLayers, kKvh, kHd, kPos + 16u);
    Check(bkv_cache.ImportFromSnapshot(loaded),
          "BlockedKvCache zero-copy ImportFromSnapshot");
    Qwen3NpuSnapshot exported;
    exported.compat_id = "rot-test|v1";
    exported.pos = kPos;
    exported.layers = kLayers;
    exported.kv_heads = kKvh;
    exported.head_dim = kHd;
    exported.kv_format = fmt;
    Check(bkv_cache.ExportToSnapshot(&exported),
          "BlockedKvCache zero-copy ExportToSnapshot");
    Check(exported.kv_k == snap.kv_k && exported.kv_v == snap.kv_v,
          "BlockedKvCache zero-copy export byte-identical");

    std::vector<float> q(kHd), kx(kHd), vx(kHd);
    for (std::size_t c = 0; c < kHd; ++c) {
      q[c] = dist(rng);
      kx[c] = dist(rng);
      vx[c] = dist(rng);
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(kHd));
    std::vector<float> sc_buf(kPos + 1u), out_fused(kHd), out_ref(kHd);
    blocked_attn::DecodeHeadBlocked(
        fmt, q.data(), bkv_cache.KLayer(0), bkv_cache.k_row_bytes(),
        bkv_cache.k_head_bytes(), bkv_cache.VLayer(0), bkv_cache.v_row_bytes(),
        bkv_cache.v_head_bytes(), 0u, kPos, kx.data(), vx.data(), kHd, scale,
        sc_buf.data(), out_fused.data());
    blocked_attn::DecodeHeadWindowF32(
        q.data(), dec_k.data() + kHd, dec_v.data() + kHd, 0u, kPos, kKvDim,
        kx.data(), vx.data(), kHd, scale, sc_buf.data(), out_ref.data());
    float max_err = 0.0F;
    for (std::size_t c = 0; c < kHd; ++c) {
      max_err = std::max(max_err, std::fabs(out_fused[c] - out_ref[c]));
    }
    Check(max_err < 1.0e-4F,
          "DecodeHeadBlocked matches unpacked FP32 reference (< 1e-4)");

    // PrefillAppendAttnBlocked parity vs PrefillAppendAttnF32
    std::vector<float> sc_a, sc_b, out_pa(kHd), out_pa_ref(kHd);
    blocked_attn::PrefillAppendAttnBlocked(
        fmt, q.data(), bkv_cache.KLayer(0), bkv_cache.k_row_bytes(),
        bkv_cache.k_head_bytes(), bkv_cache.VLayer(0), bkv_cache.v_row_bytes(),
        bkv_cache.v_head_bytes(), 16u, kPos, kx.data(), vx.data(), 0u, 0u,
        nullptr, kKvDim, kHd, scale, &sc_a, out_pa.data());
    blocked_attn::PrefillAppendAttnF32(
        q.data(), dec_k.data() + kHd, dec_v.data() + kHd, 16u, kPos, kx.data(),
        vx.data(), 0u, 0u, nullptr, kKvDim, kHd, scale, &sc_b,
        out_pa_ref.data());
    float pa_err = 0.0F;
    for (std::size_t c = 0; c < kHd; ++c) {
      pa_err = std::max(pa_err, std::fabs(out_pa[c] - out_pa_ref[c]));
    }
    Check(pa_err < 1.0e-4F,
          "PrefillAppendAttnBlocked matches unpacked FP32 reference (< 1e-4)");
  }
  Check(ck_q4_rot > ck_q4 && cv_q4_rot > cv_q4,
        "Adaptive Hadamard rotation strictly improves Q4 outlier cosine");
}

void BenchBlockedKvDecodeAttn() {
  using namespace mbufo::core::npu;
  for (std::size_t kPos : {std::size_t(4096), std::size_t(16384)}) {
    constexpr std::size_t kKvh = 4;
    constexpr std::size_t kHd = 128;
    constexpr std::size_t kKvDim = kKvh * kHd;
    const int kIters = kPos <= 4096 ? 200 : 80;

    std::mt19937 rng(123);
    std::normal_distribution<float> dist(0.0F, 1.0F);
    std::vector<float> fk(kPos * kKvDim), fv(kPos * kKvDim);
    for (std::size_t i = 0; i < fk.size(); ++i) {
      fk[i] = dist(rng);
      fv[i] = dist(rng);
      if ((i % 32u) == 5u) {
        fk[i] *= 10.0F;
        fv[i] *= 10.0F;
      }
    }
    std::vector<float> q(kHd), kx(kHd), vx(kHd), out(kHd), sc(kPos + 1u);
    for (std::size_t c = 0; c < kHd; ++c) {
      q[c] = dist(rng);
      kx[c] = dist(rng);
      vx[c] = dist(rng);
    }
    const float scale = 1.0F / std::sqrt(static_cast<float>(kHd));
    auto now_ms = []() {
      return std::chrono::duration<double, std::milli>(
                 std::chrono::steady_clock::now().time_since_epoch())
          .count();
    };

    double t0 = now_ms();
    for (int it = 0; it < kIters; ++it) {
      blocked_attn::DecodeHeadWindowF32(q.data(), fk.data(), fv.data(), 0u,
                                        kPos, kKvDim, kx.data(), vx.data(), kHd,
                                        scale, sc.data(), out.data());
    }
    const double f32_us = (now_ms() - t0) * 1000.0 / kIters;
    std::fprintf(stderr, "[bench] seq=%5zu d=%zu f32        %.1f us/head\n",
                 kPos, kHd, f32_us);

    for (auto fmt : {SnapshotKvFormat::kQ8Blocked,
                     SnapshotKvFormat::kQ8RotBlocked,
                     SnapshotKvFormat::kK8V4RotBlocked,
                     SnapshotKvFormat::kQ4RotBlocked}) {
      blocked_attn::BlockedKvCache c;
      c.Reset(fmt, 1u, kKvh, kHd, kPos + 1u);
      c.WriteRows(0u, 0u, fk.data(), fv.data(), kPos);
      c.SetFilled(kPos);
      t0 = now_ms();
      for (int it = 0; it < kIters; ++it) {
        blocked_attn::DecodeHeadBlocked(
            fmt, q.data(), c.KLayer(0), c.k_row_bytes(), 0u, c.VLayer(0),
            c.v_row_bytes(), 0u, 0u, kPos, kx.data(), vx.data(), kHd, scale,
            sc.data(), out.data());
      }
      const double us = (now_ms() - t0) * 1000.0 / kIters;
      std::fprintf(stderr,
                   "[bench] seq=%5zu d=%zu %-10s %.1f us/head (%.2fx vs f32)\n",
                   kPos, kHd, SnapshotKvFormatName(fmt), us, f32_us / us);
    }
  }
}

int main() {
  TestQ8KvRoundTrip();
  TestRotatedFormatsAndFusedAttn();
  TestPrefixCacheLruAndDisk();
  TestContinuationContract();
  TestSamplingAndJsonConstraint();
  BenchBlockedKvDecodeAttn();
  std::printf("%s (%d failure(s))\n", g_failures == 0 ? "ALL PASS" : "FAILED",
              g_failures);
  return g_failures == 0 ? 0 : 1;
}
