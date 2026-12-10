// Whisper large-v3-turbo encoder on the NPU vs the same code with the GEMMs on
// the CPU (MBUFO_NPU_CPU_BASELINE=1, NPU_WHISPER_HOST_ATTN=1).
//   npu_whisper_encoder_test <ggml.bin> <wav> save <out.f32>
//   npu_whisper_encoder_test <ggml.bin> <wav> cmp  <ref.f32>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_whisper_decoder.hpp"
#include "src/models/qwen3_asr/audio.hpp"

using namespace mbufo::core::npu;
namespace q = mbufo::models::qwen3_asr;

int main(int argc, char** argv) {
  if (argc < 5) { std::printf("usage: model.bin wav save|cmp file\n"); return 2; }
  std::FILE* fp = std::fopen(argv[2], "rb");
  if (fp == nullptr) { std::printf("cannot open wav\n"); return 2; }
  std::vector<std::byte> bytes;
  std::byte buf[65536];
  std::size_t n;
  while ((n = std::fread(buf, 1, sizeof buf, fp)) > 0) bytes.insert(bytes.end(), buf, buf + n);
  std::fclose(fp);
  q::AudioBuffer ab;
  std::string err;
  if (!q::DecodeWav(bytes, &ab, &err)) { std::printf("wav: %s\n", err.c_str()); return 2; }
  auto wav = q::ResampleMono16k(ab);
  wav.resize(480000, 0.0F);
  const auto mel = q::ComputeLogMelFeatures(wav);
  std::printf("mel frames %zu\n", mel.frames);
  if (const char* dm = std::getenv("MBUFO_DUMP_MEL")) {
    if (std::FILE* mf = std::fopen(dm, "wb")) {
      std::fwrite(mel.values.data(), sizeof(float), mel.values.size(), mf);
      std::fclose(mf);
    }
  }

  NpuQuantGemmEngine eng;
  if (!eng.Init("", &err)) { std::printf("engine: %s\n", err.c_str()); return 1; }
  NpuWhisperEncoder enc;
  const auto t0 = std::chrono::steady_clock::now();
  if (!enc.Init(&eng, argv[1], &err)) { std::printf("init: %s\n", err.c_str()); return 1; }
  std::printf("init %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::vector<float> out;
  for (int rep = 0; rep < 3; ++rep) {
    if (!enc.Encode(mel.values, &out, &err)) { std::printf("encode: %s\n", err.c_str()); return 1; }
    std::printf("encode %.0f ms (conv %.0f gemm %.0f attn %.0f ln %.0f gelu %.0f)\n",
                enc.prof.total_ms, enc.prof.conv_ms, enc.prof.gemm_ms, enc.prof.flash_ms,
                enc.prof.ln_ms, enc.prof.act_ms);
    std::printf("  attn parts: prep %.0f call %.0f post %.0f\n", enc.prof.att_prep_ms, enc.prof.att_call_ms, enc.prof.att_post_ms);
  }
  {
    WhisperDecoderCpu dec;
    GgmlWhisperFile* gf = enc.file();
    const auto d0 = std::chrono::steady_clock::now();
    if (!dec.Init(gf, &err, std::getenv("WHISPER_DEC_CPU") != nullptr ? nullptr : &eng)) { std::printf("decoder init: %s\n", err.c_str()); return 1; }
    std::printf("decoder init %.1f s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - d0).count());
    for (int rep = 0; rep < 2; ++rep) {
      const auto t1 = std::chrono::steady_clock::now();
      dec.SetEncoder(out);
      const auto t2 = std::chrono::steady_clock::now();
      const auto toks = dec.Decode({50258, 50259, 50360, 50364}, 200, 50257);
      const auto t3 = std::chrono::steady_clock::now();
      std::string text;
      for (int t : toks) text += gf->vocab[std::size_t(t)];
      std::printf("  decoder gemm: layers %.0f ms, lm head %.0f ms\n", dec.prof_lin_ms, dec.prof_head_ms); dec.prof_lin_ms = dec.prof_head_ms = 0;
      std::printf("decode: cross-KV %.0f ms, %zu tokens in %.0f ms: %s\n",
                  std::chrono::duration<double, std::milli>(t2 - t1).count(), toks.size(),
                  std::chrono::duration<double, std::milli>(t3 - t2).count(), text.c_str());
    }
  }
  const std::string mode = argv[3];
  if (mode == "save") {
    std::FILE* o = std::fopen(argv[4], "wb");
    std::fwrite(out.data(), 4, out.size(), o);
    std::fclose(o);
  } else {
    std::FILE* r = std::fopen(argv[4], "rb");
    std::vector<float> ref(out.size());
    if (std::fread(ref.data(), 4, ref.size(), r) != ref.size()) { std::printf("ref short\n"); return 1; }
    std::fclose(r);
    double ab2 = 0, aa = 0, bb = 0;
    for (std::size_t i = 0; i < out.size(); ++i) { ab2 += double(out[i]) * ref[i]; aa += double(out[i]) * out[i]; bb += double(ref[i]) * ref[i]; }
    std::printf("cos vs ref = %.6f\n", ab2 / std::sqrt(aa * bb));
  }
  return 0;
}