// Qwen3-TTS vocoder on the NPU engine.
//   npu_tts_vocoder_test <speech_tokenizer_dir> <frames> save|cmp <file>
// Codes are pseudo-random (timing and NPU-vs-CPU-baseline comparison).
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_tts_vocoder.hpp"

using namespace mbufo::core::npu;

int main(int argc, char** argv) {
  if (argc < 5) { std::printf("usage: dir frames save|cmp file\n"); return 2; }
  const std::size_t F = std::strtoull(argv[2], nullptr, 10);
  std::string err;
  NpuQuantGemmEngine eng;
  if (!eng.Init("", &err)) { std::printf("engine: %s\n", err.c_str()); return 1; }
  NpuTtsVocoder voc;
  const auto t0 = std::chrono::steady_clock::now();
  if (!voc.Open(argv[1], &eng, &err)) { std::printf("open: %s\n", err.c_str()); return 1; }
  std::printf("load %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::vector<std::uint32_t> codes(F * 16);
  std::uint64_t s = 12345;
  for (auto& c : codes) { s = s * 6364136223846793005ULL + 1442695040888963407ULL; c = std::uint32_t((s >> 33) % 2048); }
  std::vector<float> wav;
  for (int rep = 0; rep < 2; ++rep) {
    if (!voc.Decode(codes, F, &wav)) { std::printf("decode: %s\n", err.c_str()); return 1; }
    const auto& p = voc.prof;
    std::printf("decode %zu frames (%.2f s audio): %.0f ms | lin %.0f conv %.0f convT %.0f snake %.0f attn %.0f other %.0f\n",
                F, F * 0.08, p.total_ms, p.lin_ms, p.conv_ms, p.convt_ms, p.snake_ms, p.attn_ms, p.other_ms);
  }
  double e = 0; for (float v : wav) e += double(v) * v;
  std::printf("samples %zu rms %.4f\n", wav.size(), std::sqrt(e / wav.size()));
  const std::string mode = argv[3];
  if (mode == "save") {
    std::FILE* o = std::fopen(argv[4], "wb"); std::fwrite(wav.data(), 4, wav.size(), o); std::fclose(o);
  } else {
    std::FILE* r = std::fopen(argv[4], "rb");
    std::vector<float> ref(wav.size());
    if (std::fread(ref.data(), 4, ref.size(), r) != ref.size()) { std::printf("ref short\n"); return 1; }
    std::fclose(r);
    double ab = 0, aa = 0, bb = 0, d2 = 0;
    for (std::size_t i = 0; i < wav.size(); ++i) { ab += double(wav[i]) * ref[i]; aa += double(wav[i]) * wav[i]; bb += double(ref[i]) * ref[i]; d2 += double(wav[i] - ref[i]) * (wav[i] - ref[i]); }
    std::printf("cos vs ref %.6f, SNR %.1f dB\n", ab / std::sqrt(aa * bb), 10 * std::log10(bb / d2));
  }
  return 0;
}