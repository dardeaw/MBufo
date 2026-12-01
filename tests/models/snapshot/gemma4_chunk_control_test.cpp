// Control experiment for the K8V4 snapshot observation (needs weights + GPU; explicit-only).
// Usage: gemma4_chunk_control_test MODEL.gguf [kv=f16|q8] [prompt_tokens=2600]
// Question: is the argmax/logit drift of a non-grid continuation caused by snapshot restore, or by the prefill chunk
// shape alone? Every variant below is compared against the cold Sync(full prompt) with the default 2048-token chunk:
//   cold-repeat      same call again                      (determinism)
//   cold-chunk-N     cold Sync with GEMMA4_CHUNK=N        (chunk shape only; no incremental path, no snapshot)
//   incr-P           Sync(prompt[:P]) then Sync(prompt)   (the engine's existing session-local incremental Sync)
//   snap-P           Sync(prompt[:P]), snapshot, restore into a new session, Sync(prompt)
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <hip/hip_runtime.h>
#include <memory>
#include <string>
#include <vector>

#include "src/models/gemma4/engine.hpp"

namespace g = mbufo::models::gemma4;
using Logits = std::vector<float>;

namespace {
Logits Snap(g::Session& s) {
  auto l = s.Logits();
  Logits host(l.size());
  if (hipMemcpy(host.data(), l.data(), l.size() * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) std::exit(2);
  return host;
}
std::size_t Argmax(const Logits& l) {
  std::size_t b = 0;
  for (std::size_t i = 1; i < l.size(); ++i)
    if (l[i] > l[b]) b = i;
  return b;
}
double MaxDiff(const Logits& a, const Logits& b) {
  double d = 0;
  for (std::size_t i = 0; i < a.size(); ++i) d = std::fmax(d, std::fabs(double(a[i]) - double(b[i])));
  return d;
}
std::vector<std::int32_t> MakePrompt(g::Model& m, int n) {
  std::string text;
  for (int i = 0; text.size() < static_cast<std::size_t>(n) * 6; ++i)
    text += "Segment " + std::to_string(i * 7 + 3) + ": the quick brown fox number " + std::to_string(i * 3) +
            " jumps over lazy dogs near river bank " + std::to_string(i % 13) + ". ";
  auto t = m.Tokenize(text);
  t.resize(n);
  return t;
}
void Row(const char* name, const Logits& got, const Logits& ref) {
  std::printf("  %-18s max|diff|=%-10.6g argmax %s  bitwise %s\n", name, MaxDiff(got, ref),
              Argmax(got) == Argmax(ref) ? "same" : "DIFFERENT", got == ref ? "identical" : "different");
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return 2;
  g::ModelOptions opt;
  opt.max_context = 4096;
  if (argc > 2 && std::string(argv[2]) == "q8") opt.kv_cache_quant = "q8";
  const int N = argc > 3 ? std::atoi(argv[3]) : 2600;
  std::string err;
  auto model = g::Model::Load(argv[1], opt, &err);
  if (!model) { std::fprintf(stderr, "load: %s\n", err.c_str()); return 2; }
  const char* v4 = std::getenv("MBUFO_KV_V4");
  std::printf("kv=%s V4=%s N=%d\n", opt.kv_cache_quant.c_str(), v4 ? v4 : "-", N);
  const auto prompt = MakePrompt(*model, N);
  const auto span = [&](std::size_t p) { return std::span<const std::int32_t>(prompt.data(), p); };

  const auto cold = [&](const char* chunk) {
    if (chunk) setenv("GEMMA4_CHUNK", chunk, 1); else unsetenv("GEMMA4_CHUNK");
    auto s = model->CreateSession(&err);
    if (!s || !s->Sync(prompt, &err)) { std::fprintf(stderr, "cold: %s\n", err.c_str()); std::exit(2); }
    unsetenv("GEMMA4_CHUNK");
    return Snap(*s);
  };
  const Logits ref = cold(nullptr);
  std::printf("reference = cold Sync, default chunk\n");
  Row("cold-repeat", cold(nullptr), ref);
  Row("cold-chunk-1000", cold("1000"), ref);
  Row("cold-chunk-512", cold("512"), ref);

  for (const std::size_t p : {std::size_t{1000}, std::size_t{2048}}) {
    auto s = model->CreateSession(&err);
    if (!s || !s->Sync(span(p), &err) || !s->Sync(prompt, &err)) { std::fprintf(stderr, "incr: %s\n", err.c_str()); return 2; }
    char name[32];
    std::snprintf(name, sizeof(name), "incr-%zu", p);
    Row(name, Snap(*s), ref);

    auto src = model->CreateSession(&err);
    if (!src || !src->Sync(span(p), &err)) return 2;
    auto snap = src->SaveSnapshot(&err);
    auto dst = model->CreateSession(&err);
    if (!snap || !dst || !dst->RestoreSnapshot(*snap, &err) || !dst->Sync(prompt, &err)) { std::fprintf(stderr, "snap: %s\n", err.c_str()); return 2; }
    std::snprintf(name, sizeof(name), "snap-%zu", p);
    const Logits got = Snap(*dst);
    Row(name, got, ref);
    if (got != Snap(*s)) std::printf("  !! snap-%zu differs from incr-%zu (restore is NOT equivalent to the session-local path)\n", p, p);
    else std::printf("  snap-%zu == incr-%zu bitwise (restore is equivalent to the engine's own incremental Sync)\n", p, p);
  }
  return 0;
}
