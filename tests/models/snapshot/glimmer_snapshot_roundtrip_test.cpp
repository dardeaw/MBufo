// Glimmer session snapshot round trip (needs weights + GPU; explicit-only).
// Usage: glimmer_snapshot_roundtrip_test MODEL.gguf [kv=f16|q8]
//        [prompt_tokens=1600]
//  T1 restore at a prefill-grid boundary (1024) then Sync == cold Sync(full
//     prompt), logits bytes + greedy decode
//  T2 restore at a non-grid boundary (1000): continuation pieces differ from
//  the
//     cold grid, so only argmax must agree
//  T3 the snapshot is immutable: mutating the source session afterwards does
//  not
//     change a later restore
//  T4 payload API: size agrees with SnapshotPayloadBytes, truncated/oversized
//     payloads are rejected, empty session has none
//  T5 restoring into a session that already holds a longer state replaces it
//     completely
//  T6 a checkpoint cut at a mark inside a pass == the state synced exactly to
//     it; a pass finished early continues to the same result (use
//     prompt_tokens > 2048 to cover several chunks). Marks are multiples of 4:
//     the last row of other prompt lengths rounds differently from the same row
//     inside a longer prompt.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "src/models/glimmer/engine.hpp"

namespace g = mbufo::models::glimmer;

namespace {
int failures = 0;
using Logits = std::vector<float>;

void Check(bool ok, const std::string& what) {
  std::printf("%s %s\n", ok ? "PASS" : "FAIL", what.c_str());
  if (!ok) ++failures;
}
Logits Snap(g::Session& s) {
  auto l = s.Logits();
  return Logits(l.begin(), l.end());
}
bool Same(const Logits& a, const Logits& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * 4) == 0;
}
double MaxDiff(const Logits& a, const Logits& b) {
  double d = 0;
  for (std::size_t i = 0; i < a.size() && i < b.size(); ++i) d = std::fmax(d, std::fabs(double(a[i]) - double(b[i])));
  return d;
}
std::size_t Argmax(const Logits& l) {
  std::size_t best = 0;
  for (std::size_t i = 1; i < l.size(); ++i)
    if (l[i] > l[best]) best = i;
  return best;
}
std::vector<std::int32_t> MakePrompt(g::Model& m, int n, int salt) {
  std::string text;
  for (int i = 0; text.size() < static_cast<std::size_t>(n) * 6; ++i)
    text += "Segment " + std::to_string(i * 7 + salt) + ": the quick brown fox number " + std::to_string(i * salt) +
            " jumps over lazy dogs near river bank " + std::to_string(i % 13) + ". ";
  auto t = m.Tokenize(text, true);
  t.resize(n);
  return t;
}
std::vector<std::int32_t> Decode3(g::Session& s) {
  std::vector<std::int32_t> out;
  std::string err;
  for (int i = 0; i < 3; ++i) {
    const std::int32_t t = s.SampleGreedy();
    out.push_back(t);
    if (!s.Evaluate(t, &err)) { std::fprintf(stderr, "evaluate: %s\n", err.c_str()); std::exit(2); }
  }
  return out;
}
// Builds a session holding prompt[0, p) through Sync.
std::unique_ptr<g::Session> Prefix(g::Model& m, const std::vector<std::int32_t>& prompt, std::size_t p) {
  std::string err;
  auto s = m.CreateSession(&err);
  if (!s || !s->Sync(std::span<const std::int32_t>(prompt.data(), p), &err)) {
    std::fprintf(stderr, "prefix: %s\n", err.c_str());
    std::exit(2);
  }
  return s;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  g::ModelOptions opt;
  opt.max_context = 4096;
  if (argc > 2 && std::string(argv[2]) == "q8") opt.kv_cache_quant = "q8";
  const int N = argc > 3 ? std::atoi(argv[3]) : 1600;
  std::string err;
  auto model = g::Model::Load(argv[1], opt, &err);
  if (!model) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 2; }
  std::printf("kv=%s N=%d\n", opt.kv_cache_quant.c_str(), N);
  const auto prompt = MakePrompt(*model, N, 3);

  auto ref = model->CreateSession(&err);
  if (!ref || !ref->Sync(prompt, &err)) { std::fprintf(stderr, "sync %s\n", err.c_str()); return 2; }
  const Logits ref_logits = Snap(*ref);
  const auto ref_tokens = Decode3(*ref);

  // ---- T1: grid boundary ----
  {
    auto src = Prefix(*model, prompt, 1024);
    const Logits at_save = Snap(*src);
    auto snap = src->SaveSnapshot(&err);
    Check(snap != nullptr, "T1 SaveSnapshot at 1024 (" + err + ")");
    if (!snap) return 1;
    std::printf("     snapshot %zu bytes, length %u\n", snap->SizeBytes(), snap->length());
    auto dst = model->CreateSession(&err);
    Check(dst && dst->RestoreSnapshot(*snap, &err), "T1 RestoreSnapshot (" + err + ")");
    Check(dst->Length() == 1024, "T1 restored length == 1024");
    Check(Same(Snap(*dst), at_save), "T1 restored logits == logits at save");
    Check(dst->Sync(prompt, &err), "T1 Sync after restore (" + err + ")");
    Check(Same(Snap(*dst), ref_logits), "T1 logits after Sync == cold Sync (bitwise)");
    Check(Decode3(*dst) == ref_tokens, "T1 3 greedy tokens == cold");
  }

  // ---- T2: non-grid boundary ----
  {
    auto src = Prefix(*model, prompt, 1000);
    auto snap = src->SaveSnapshot(&err);
    auto dst = model->CreateSession(&err);
    Check(snap && dst && dst->RestoreSnapshot(*snap, &err) && dst->Sync(prompt, &err), "T2 restore at 1000 + Sync");
    const Logits got = Snap(*dst);
    std::printf("     max |diff| vs cold = %.6g\n", MaxDiff(got, ref_logits));
    Check(Argmax(got) == Argmax(ref_logits), "T2 argmax == cold");
    Check(Same(got, ref_logits), "T2 logits == cold (bitwise; glimmer prefill is chunk-shape independent)");
  }

  // ---- T3: immutability ----
  {
    auto src = Prefix(*model, prompt, 1024);
    auto snap = src->SaveSnapshot(&err);
    Check(src->Sync(prompt, &err), "T3 mutate source (extend to full prompt)");
    auto dst = model->CreateSession(&err);
    Check(snap && dst->RestoreSnapshot(*snap, &err) && dst->Length() == 1024, "T3 restore after source moved on");
    Check(dst->Sync(prompt, &err) && Same(Snap(*dst), ref_logits), "T3 continuation still == cold (bitwise)");
  }

  // ---- T4: payload API ----
  {
    auto empty = model->CreateSession(&err);
    Check(empty->SnapshotPayloadBytes() == 0, "T4 fresh session has no snapshot payload");
    Check(empty->SaveSnapshot(&err) == nullptr, "T4 SaveSnapshot on a fresh session fails");
    auto src = Prefix(*model, prompt, 1024);
    const std::size_t bytes = src->SnapshotPayloadBytes();
    std::vector<std::uint8_t> buf(bytes);
    Check(src->WriteSnapshot(buf, &err), "T4 WriteSnapshot exact size");
    std::vector<std::uint8_t> wrong(bytes + 1);
    Check(!src->WriteSnapshot(wrong, &err), "T4 WriteSnapshot rejects a wrong-size destination");
    auto dst = model->CreateSession(&err);
    Check(!dst->RestoreFromPayload(std::span<const std::uint8_t>(buf.data(), bytes - 1), &err), "T4 truncated payload rejected");
    Check(dst->Length() == 0, "T4 failed restore leaves the session empty");
    std::vector<std::uint8_t> bad = buf;
    bad[0] ^= 0xFF;
    Check(!dst->RestoreFromPayload(bad, &err), "T4 corrupt header rejected");
    Check(dst->RestoreFromPayload(buf, &err) && dst->Sync(prompt, &err) && Same(Snap(*dst), ref_logits),
          "T4 payload round trip == cold (bitwise)");
  }

  // ---- T5: restore over a longer state ----
  {
    auto src = Prefix(*model, prompt, 1024);
    auto snap = src->SaveSnapshot(&err);
    auto dst = Prefix(*model, prompt, static_cast<std::size_t>(N));
    Check(snap && dst->RestoreSnapshot(*snap, &err) && dst->Length() == 1024, "T5 restore over a longer state shortens it");
    Check(dst->Sync(prompt, &err) && Same(Snap(*dst), ref_logits), "T5 continuation == cold (bitwise)");
  }

  // ---- T6: marks and early finish ----
  {
    const std::vector<std::size_t> marks{
        700, 1024, static_cast<std::size_t>(N - 100) & ~std::size_t{3}};
    g::Session::SyncControl control{.marks = marks};
    auto src = model->CreateSession(&err);
    Check(src && src->Sync(prompt, &err, nullptr, &control) &&
              control.synced == prompt.size(),
          "T6 Sync with marks");
    Check(Same(Snap(*src), ref_logits),
          "T6 marks do not change the final logits (bitwise)");
    for (const std::size_t mark : marks) {
      auto cut = src->SaveSnapshot(&err, static_cast<std::uint32_t>(mark));
      auto exact = Prefix(*model, prompt, mark)->SaveSnapshot(&err);
      Check(cut && exact && cut->length() == mark &&
                cut->SizeBytes() == exact->SizeBytes(),
            "T6 cut at " + std::to_string(mark));
      auto a = model->CreateSession(&err), b = model->CreateSession(&err);
      if (!cut || !exact || !a->RestoreSnapshot(*cut, &err) ||
          !b->RestoreSnapshot(*exact, &err))
        return 1;
      Check(Same(Snap(*a), Snap(*b)),
            "T6 logits at the mark == exact prefix (bitwise)");
      std::vector<std::uint8_t> pa(a->SnapshotPayloadBytes()),
          pb(b->SnapshotPayloadBytes());
      Check(
          a->WriteSnapshot(pa, &err) && b->WriteSnapshot(pb, &err) && pa == pb,
          "T6 state at the mark == exact prefix (bitwise)");
    }
    Check(src->SnapshotPayloadBytes(900) == 0,
          "T6 an unmarked position has no snapshot");

    g::Session::SyncControl stop{.marks = {},
                                 .poll = [](double) { return true; }};
    auto part = model->CreateSession(&err);
    const bool stopped = part && part->Sync(prompt, &err, nullptr, &stop);
    Check(stopped && stop.synced == part->Length() &&
              (N > 2048 ? stop.synced >= 1024 && stop.synced < prompt.size()
                        : stop.synced == prompt.size()),
          "T6 early finish keeps " + std::to_string(stop.synced) + " tokens");
    Check(part->Sync(prompt, &err) && Same(Snap(*part), ref_logits),
          "T6 continuation after it == cold (bitwise)");
  }

  std::printf("%s (%d failure(s))\n", failures == 0 ? "ALL PASS" : "FAILED", failures);
  return failures == 0 ? 0 : 1;
}
