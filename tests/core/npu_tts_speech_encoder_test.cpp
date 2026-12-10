// Qwen3-TTS speech-tokenizer encoder: NPU vs the HIP reference.
//   npu_tts_speech_encoder_test <model_dir> <ref.wav>
// Prints per-group code agreement, frame counts and timings.
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_tts_speech_encoder.hpp"
#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/hip/speech_encoder_runtime.hpp"
#include "src/models/qwen3_tts/loader.hpp"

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

  auto hipenc = q::hip::SpeechEncoderHipRuntime::Create(dir, &err);
  if (!hipenc) { std::printf("hip: %s\n", err.c_str()); return 1; }
  q::hip::SpeechEncoderOutput ref;
  auto t0 = std::chrono::steady_clock::now();
  if (!hipenc->Encode(ab, &ref, &err)) { std::printf("hip enc: %s\n", err.c_str()); return 1; }
  const double hip_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

  auto loaded = q::LoadModelDirectory(dir);
  NpuQuantGemmEngine eng;
  if (!eng.Init("", &err)) { std::printf("engine: %s\n", err.c_str()); return 1; }
  NpuTtsSpeechEncoder::Params p;
  const auto& st = loaded.config.speech_tokenizer;
  p.heads = st.encoder_num_attention_heads;
  p.head_dim = st.encoder_head_dim;
  p.window = st.encoder_sliding_window;
  p.rope_theta = st.encoder_rope_theta;
  p.norm_eps = st.encoder_norm_eps;
  NpuTtsSpeechEncoder npu;
  t0 = std::chrono::steady_clock::now();
  if (!npu.Open(dir + "/speech_tokenizer", &eng, p, &err)) { std::printf("open: %s\n", err.c_str()); return 1; }
  std::printf("open %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  const auto wave = q::ResampleMono(ab, 24000);
  std::vector<std::uint32_t> codes;
  std::size_t frames = 0;
  for (int rep = 0; rep < 3; ++rep) {
    if (!npu.Encode(wave, &codes, &frames)) { std::printf("npu enc: %s\n", err.c_str()); return 1; }
    std::printf("npu encode %.0f ms (conv %.0f lin %.0f host %.0f quant %.0f)  hip %.0f ms\n", npu.prof.total_ms,
                npu.prof.conv_ms, npu.prof.lin_ms, npu.prof.host_ms, npu.prof.quant_ms, hip_ms);
  }
  std::printf("samples %zu  frames npu %zu hip %zu\n", wave.size(), frames, ref.frames);
  if (frames != ref.frames) return 1;
  std::size_t eq_all = 0, eq_g[16] = {0};
  for (std::size_t t = 0; t < frames; ++t) {
    bool all = true;
    for (std::size_t g = 0; g < 16; ++g) {
      const bool e = codes[t * 16 + g] == ref.codes[t * 16 + g];
      eq_g[g] += e;
      all = all && e;
    }
    eq_all += all;
  }
  std::printf("frames fully equal %zu/%zu\n", eq_all, frames);
  for (std::size_t g = 0; g < 16; ++g) std::printf("group %2zu agree %5.1f%%\n", g, 100.0 * double(eq_g[g]) / double(frames));
  return 0;
}
