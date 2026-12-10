// Qwen3-TTS speaker encoder: NPU vs the HIP reference.  npu_tts_speaker_encoder_test <model_dir> <ref.wav>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_tts_speaker_encoder.hpp"
#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/hip/speaker_encoder_runtime.hpp"

using namespace mbufo::core::npu;
namespace q = mbufo::models::qwen3_tts;

int main(int argc, char** argv) {
  if (argc < 3) { std::printf("usage: model_dir wav\n"); return 2; }
  const std::string dir = argv[1];
  std::ifstream f(argv[2], std::ios::binary);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
  std::vector<std::byte> bytes(raw.size());
  std::memcpy(bytes.data(), raw.data(), raw.size());
  q::AudioBuffer ab;
  std::string err;
  if (!q::DecodeWav(bytes, &ab, &err)) { std::printf("wav: %s\n", err.c_str()); return 2; }
  auto hipenc = q::hip::SpeakerEncoderHipRuntime::Create(dir, &err);
  if (!hipenc) { std::printf("hip: %s\n", err.c_str()); return 1; }
  q::hip::SpeakerEncoderOutput ref;
  auto t0 = std::chrono::steady_clock::now();
  if (!hipenc->Encode(ab, &ref, &err)) { std::printf("hip enc: %s\n", err.c_str()); return 1; }
  const double hip_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  NpuQuantGemmEngine eng;
  if (!eng.Init("", &err)) { std::printf("engine: %s\n", err.c_str()); return 1; }
  NpuTtsSpeakerEncoder npu;
  t0 = std::chrono::steady_clock::now();
  if (!npu.Open(dir, &eng, &err)) { std::printf("open: %s\n", err.c_str()); return 1; }
  std::printf("open %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  const auto wave = q::ResampleMono(ab, 24000);
  std::vector<float> emb;
  for (int rep = 0; rep < 3; ++rep) {
    if (!npu.Encode(wave, &emb)) { std::printf("npu enc: %s\n", npu.error().c_str()); return 1; }
    std::printf("npu %.0f ms (mel %.0f conv %.0f host %.0f)  hip %.0f ms\n", npu.prof.total_ms, npu.prof.mel_ms,
                npu.prof.conv_ms, npu.prof.host_ms, hip_ms);
  }
  double dot = 0, na = 0, nb = 0, maxd = 0, maxr = 0;
  for (std::size_t i = 0; i < emb.size(); ++i) {
    dot += double(emb[i]) * ref.embedding[i]; na += double(emb[i]) * emb[i]; nb += double(ref.embedding[i]) * ref.embedding[i];
    maxd = std::max(maxd, double(std::fabs(emb[i] - ref.embedding[i]))); maxr = std::max(maxr, double(std::fabs(ref.embedding[i])));
  }
  std::printf("embedding %zu: cos %.6f  max|diff| %.4f (max|ref| %.3f)\n", emb.size(), dot / std::sqrt(na * nb), maxd, maxr);
  return 0;
}