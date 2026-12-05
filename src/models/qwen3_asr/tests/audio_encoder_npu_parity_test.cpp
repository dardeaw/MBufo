// Qwen3-ASR audio tower: NPU encoder (npu_asr_encoder.hpp) against the HIP
// encoder on real audio, then the whole transcription twice (HIP encoder, NPU
// encoder through ExternalAudioEncoderFactory) with the same text decoder.
//
//   QWEN3_ASR_MODEL_ROOT (default /mnt/nvme-data/mbufo-models/qwen3-asr-1.7b)
//   QWEN3_ASR_TEST_WAV   (default /home/dardeaw/asr_test_en.wav; any speech wav,
//                         e.g. `flite -t "text" -o x.wav`)
// Skips (77) when the model or the WAV is missing.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_asr_encoder.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/models/qwen3_asr/audio.hpp"
#include "src/models/qwen3_asr/hip/audio_encoder_runtime.hpp"
#include "src/models/qwen3_asr/hip/transcription_runtime.hpp"

namespace qa = mbufo::models::qwen3_asr;
namespace qh = mbufo::models::qwen3_asr::hip;
namespace npu = mbufo::core::npu;

static double Cos(const float* a, const float* b, std::size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (std::size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return ab / (std::sqrt(aa * bb) + 1e-30);
}

int main() {
  const char* mr = std::getenv("QWEN3_ASR_MODEL_ROOT");
  const std::string root =
      mr != nullptr ? mr : "/mnt/nvme-data/mbufo-models/qwen3-asr-1.7b";
  const char* wp = std::getenv("QWEN3_ASR_TEST_WAV");
  const std::string wav_path = wp != nullptr ? wp : "/home/dardeaw/asr_test_en.wav";
  if (!std::filesystem::is_regular_file(root + "/config.json") ||
      !std::filesystem::is_regular_file(wav_path)) {
    std::cerr << "SKIP: model or WAV unavailable\n";
    return 77;
  }
  std::ifstream f(wav_path, std::ios::binary);
  std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
  std::vector<std::byte> wav(raw.size());
  for (std::size_t i = 0; i < raw.size(); ++i)
    wav[i] = static_cast<std::byte>(static_cast<unsigned char>(raw[i]));
  std::string err;
  qa::AudioBuffer audio;
  if (!qa::DecodeWav(wav, &audio, &err)) {
    std::cerr << "FAIL: DecodeWav: " << err << "\n";
    return 1;
  }
  const auto mono = qa::ResampleMono16k(audio);
  const qa::LogMelFeatures features = qa::ComputeLogMelFeatures(mono);
  std::printf("audio %.1f s, %zu mel frames\n", mono.size() / 16000.0,
              features.frames);

  // ---- encoder level
  auto hip = qh::AudioEncoderHipRuntime::Create(root, &err);
  if (!hip) {
    std::cerr << "FAIL: HIP encoder: " << err << "\n";
    return 1;
  }
  qh::AudioEncoderTrace trace;
  if (!hip->Encode(features.values, features.frames, &trace, &err)) {
    std::cerr << "FAIL: HIP encode: " << err << "\n";
    return 1;
  }
  auto engine = npu::graph::SharedQuantEngine(&err);
  if (!engine) {
    std::cerr << "FAIL: NPU engine: " << err << "\n";
    return 1;
  }
  npu::NpuAsrEncoder enc;
  npu::NpuAsrEncoder::Config cfg;
  cfg.model_dir = root;
  cfg.device_linear = false;
  if (!enc.Init(cfg, engine, &err)) {
    std::cerr << "FAIL: NPU init: " << err << "\n";
    return 1;
  }
  std::vector<float> fe, out;
  std::size_t fe_tokens = 0, tokens = 0;
  npu::NpuAsrEncoder::Stats st;
  if (!enc.EncodeFrontend(features.values, features.frames, &fe, &fe_tokens,
                          &st, &err)) {
    std::cerr << "FAIL: NPU frontend: " << err << "\n";
    return 1;
  }
  for (int rep = 0; rep < 2; ++rep)
    if (!enc.Encode(features.values, features.frames, &out, &tokens, &st,
                    &err)) {
      std::cerr << "FAIL: NPU encode: " << err << "\n";
      return 1;
    }
  int bad = 0;
  if (tokens != trace.final.tokens || fe_tokens != trace.frontend.tokens) {
    std::printf("FAIL: token count NPU %zu vs HIP %zu\n", tokens,
                trace.final.tokens);
    return 1;
  }
  const double cf =
      Cos(fe.data(), trace.frontend.values.data(), fe.size());
  const double co = Cos(out.data(), trace.final.values.data(), out.size());
  double worst = 1.0;
  std::size_t low = 0;
  for (std::size_t t = 0; t < tokens; ++t) {
    const double ct = Cos(out.data() + t * 2048,
                          trace.final.values.data() + t * 2048, 2048);
    worst = std::min(worst, ct);
    if (ct < 0.98) {
      double na = 0, nb = 0;
      for (std::size_t i = 0; i < 2048; ++i) {
        na += double(out[t * 2048 + i]) * out[t * 2048 + i];
        nb += double(trace.final.values[t * 2048 + i]) *
              trace.final.values[t * 2048 + i];
      }
      if (low++ < 12)
        std::printf("  token %zu: cos %.4f |npu| %.2f |hip| %.2f\n", t, ct,
                    std::sqrt(na), std::sqrt(nb));
    }
  }
  std::printf("tokens with cos < 0.98: %zu of %zu\n", low, tokens);
  std::printf(
      "encoder: tokens %zu, frontend cos %.5f, final cos %.5f, worst token "
      "cos %.4f, NPU %.0f ms (frontend %.0f)\n",
      tokens, cf, co, worst, st.total_ms, st.frontend_ms);
  // A few near-silent tokens (small norm) differ in direction under Q8 noise;
  // the transcript below is the end-to-end check.
  if (cf < 0.998 || co < 0.99 || low * 20 > tokens)
    bad = 1;

  // ---- end to end (same text decoder, only the audio encoder differs)
  auto transcribe = [&](bool use_npu, qa::TranscriptionResult* res) {
    if (use_npu) {
      qh::SetExternalAudioEncoderFactory(
          [&](const std::string&, std::string*) -> qh::ExternalAudioEncoder {
            return [&](std::span<const float> mel, std::size_t frames,
                       std::vector<float>* emb, std::size_t* tok,
                       std::string* e) {
              return enc.Encode(mel, frames, emb, tok, nullptr, e);
            };
          });
    } else {
      qh::SetExternalAudioEncoderFactory({});
    }
    auto rt = qh::TranscriptionHipRuntime::Create(root, 1024U, &err);
    if (!rt)
      return false;
    return rt->Transcribe(
        qa::TranscriptionRequest{.wav = wav, .context = {}, .language = std::nullopt,
                                 .max_new_tokens = 160},
        {}, res, &err);
  };
  qa::TranscriptionResult r_hip, r_npu;
  if (!transcribe(false, &r_hip)) {
    std::cerr << "FAIL: HIP transcription: " << err << "\n";
    return 1;
  }
  if (!transcribe(true, &r_npu)) {
    std::cerr << "FAIL: NPU transcription: " << err << "\n";
    return 1;
  }
  std::printf("HIP : [%s] encoder %.0f ms, total %.0f ms\n", r_hip.text.c_str(),
              r_hip.timings.audio_encoder_ms, r_hip.timings.total_ms);
  std::printf("NPU : [%s] encoder %.0f ms, total %.0f ms\n", r_npu.text.c_str(),
              r_npu.timings.audio_encoder_ms, r_npu.timings.total_ms);
  const bool same = r_hip.text == r_npu.text;
  std::printf("transcripts %s, generated tokens HIP %zu NPU %zu\n",
              same ? "IDENTICAL" : "DIFFER", r_hip.generated_ids.size(),
              r_npu.generated_ids.size());
  if (!same)
    bad = 1;
  std::printf(bad ? "ASR_NPU_PARITY_FAIL\n" : "ASR_NPU_PARITY_OK\n");
  return bad;
}
