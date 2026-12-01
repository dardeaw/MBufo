// Gemma4 snapshot with an MTP draft head attached (needs weights + GPU; explicit-only).
// Usage: gemma4_mtp_snapshot_test MODEL.gguf MTP.gguf [kv=f16|q8] [prompt_tokens=2600]
// The snapshot carries the last final-norm hidden row the draft head reads, so a restored session must speculate
// exactly like a session that prefilled the same prompt cold:
//  T1 restore at the prefix then speculate (no further prefill) == cold prefix + speculate
//  T2 restore at 2048 then Sync the full prompt then speculate == cold full prompt + speculate
//  T3 a snapshot taken after a speculative round (pending correction token) is refused
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "src/models/gemma4/engine.hpp"

namespace g = mbufo::models::gemma4;

namespace {
int failures = 0;
void Check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}
std::vector<std::int32_t> MakePrompt(g::Model& m, int n, int salt) {
  std::string text;
  for (int i = 0; text.size() < static_cast<std::size_t>(n) * 6; ++i)
    text += "Segment " + std::to_string(i * 7 + salt) + ": the quick brown fox number " + std::to_string(i * salt) +
            " jumps over lazy dogs near river bank " + std::to_string(i % 13) + ". ";
  auto t = m.Tokenize(text);
  t.resize(n);
  return t;
}
std::unique_ptr<g::Session> NewSession(g::Model& m, const std::string& mtp) {
  std::string err;
  auto s = m.CreateSession(&err);
  if (!s || !s->EnableMtp(mtp, &err)) {
    std::fprintf(stderr, "session/mtp: %s\n", err.c_str());
    std::exit(2);
  }
  return s;
}
// Greedy speculative rounds until at least `want` tokens were produced.
std::vector<std::int32_t> Speculate(g::Session& s, std::size_t want) {
  std::vector<std::int32_t> all;
  std::string err;
  while (all.size() < want) {
    std::vector<std::int32_t> out;
    if (!s.SpeculativeRound(0, 4, &out, &err)) {
      std::fprintf(stderr, "round: %s\n", err.c_str());
      std::exit(2);
    }
    all.insert(all.end(), out.begin(), out.end());
  }
  return all;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) return 2;
  g::ModelOptions opt;
  opt.max_context = 4096;
  if (argc > 3 && std::string(argv[3]) == "q8") opt.kv_cache_quant = "q8";
  const int N = argc > 4 ? std::atoi(argv[4]) : 2600;
  const std::string mtp = argv[2];
  std::string err;
  auto model = g::Model::Load(argv[1], opt, &err);
  if (!model) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 2; }
  std::printf("kv=%s N=%d\n", opt.kv_cache_quant.c_str(), N);
  const auto prompt = MakePrompt(*model, N, 3);
  const std::span<const std::int32_t> prefix(prompt.data(), 2048);

  // Cold references.
  auto cold_prefix = NewSession(*model, mtp);
  if (!cold_prefix->Sync(prefix, &err)) { std::fprintf(stderr, "sync: %s\n", err.c_str()); return 2; }
  const auto ref_prefix = Speculate(*cold_prefix, 24);
  auto cold_full = NewSession(*model, mtp);
  if (!cold_full->Sync(prompt, &err)) { std::fprintf(stderr, "sync: %s\n", err.c_str()); return 2; }
  const auto ref_full = Speculate(*cold_full, 24);

  auto src = NewSession(*model, mtp);
  if (!src->Sync(prefix, &err)) return 2;
  const std::size_t bytes = src->SnapshotPayloadBytes();
  Check(bytes > 0, "snapshot is available with an MTP head attached");
  auto snap = src->SaveSnapshot(&err);
  Check(snap != nullptr, "SaveSnapshot with MTP attached (" + err + ")");
  if (!snap) return 1;

  // T1
  {
    auto dst = NewSession(*model, mtp);
    Check(dst->RestoreSnapshot(*snap, &err), "T1 RestoreSnapshot into an MTP session (" + err + ")");
    const auto got = Speculate(*dst, 24);
    Check(got == ref_prefix, "T1 speculation after restore == cold prefix speculation");
  }
  // T2
  {
    auto dst = NewSession(*model, mtp);
    Check(dst->RestoreSnapshot(*snap, &err) && dst->Sync(prompt, &err), "T2 restore + Sync full prompt (" + err + ")");
    const auto got = Speculate(*dst, 24);
    Check(got == ref_full, "T2 speculation after restore+Sync == cold full-prompt speculation");
  }
  // T3: after a round the session holds a pending correction token and has no snapshotable state.
  {
    auto s = NewSession(*model, mtp);
    if (!s->Sync(prefix, &err)) return 2;
    (void)Speculate(*s, 1);
    Check(s->SnapshotPayloadBytes() == 0, "T3 no snapshot while a correction token is pending");
  }
  std::printf("%s (%d failure(s))\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
