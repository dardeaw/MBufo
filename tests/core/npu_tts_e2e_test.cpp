// End-to-end Qwen3-TTS (Base, speaker-embedding-only prompt) with the NPU engine:
//   tokenizer -> text projection (NPU GEMM) -> prompt -> talker + predictor frame loop (NPU)
//   -> vocoder (NPU engine) -> wav.   Optional GPU cross-check ("gpu" 6th arg):
//   the HIP SynthesisHipRuntime (greedy) and the HIP SpeechDecoderHipRuntime on our codes.
//   npu_tts_e2e_test <model_dir> <ref.wav> "<text>" <out.wav> [gpu]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "src/core/compute/npu/npu_tts_vocoder.hpp"
#include "src/core/compute/npu/qwen3_tts_frame.hpp"
#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/hip/speaker_encoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/speech_decoder_runtime.hpp"
#include "src/models/qwen3_tts/hip/synthesis_runtime.hpp"
#include "src/models/qwen3_tts/hip/talker_runtime.hpp"
#include "src/models/qwen3_tts/loader.hpp"
#include "src/models/qwen3_tts/prompt.hpp"
#include "src/models/qwen3_tts/tokenizer.hpp"

using namespace mbufo::core::npu;
namespace q = mbufo::models::qwen3_tts;
using Clock = std::chrono::steady_clock;
static double Ms(Clock::time_point a) {
  return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
}

static void WriteWav(const std::string& path, const std::vector<float>& s) {
  std::ofstream o(path, std::ios::binary);
  auto w32 = [&](std::uint32_t v) { o.write(reinterpret_cast<char*>(&v), 4); };
  auto w16 = [&](std::uint16_t v) { o.write(reinterpret_cast<char*>(&v), 2); };
  o.write("RIFF", 4); w32(36 + std::uint32_t(s.size()) * 2); o.write("WAVEfmt ", 8);
  w32(16); w16(1); w16(1); w32(24000); w32(48000); w16(2); w16(16);
  o.write("data", 4); w32(std::uint32_t(s.size()) * 2);
  for (float f : s) { auto v = std::int16_t(std::lrint(std::max(-1.0F, std::min(1.0F, f)) * 32767.0F)); o.write(reinterpret_cast<char*>(&v), 2); }
}

static double Cos(const std::vector<float>& a, const std::vector<float>& b, double* snr) {
  const std::size_t n = std::min(a.size(), b.size());
  double ab = 0, aa = 0, bb = 0, dd = 0;
  for (std::size_t i = 0; i < n; ++i) { ab += double(a[i]) * b[i]; aa += double(a[i]) * a[i]; bb += double(b[i]) * b[i]; dd += double(a[i] - b[i]) * (a[i] - b[i]); }
  *snr = 10 * std::log10(bb / std::max(dd, 1e-30));
  return ab / std::sqrt(aa * bb + 1e-30);
}

int main(int argc, char** argv) {
  if (argc < 5) { std::printf("usage: model_dir ref.wav text out.wav [gpu]\n"); return 2; }
  const std::string dir = argv[1], text = argv[3], out_wav = argv[4];
  const bool gpu = argc > 5;
  std::string err;
  // reference audio
  std::ifstream rf(argv[2], std::ios::binary);
  std::vector<char> raw((std::istreambuf_iterator<char>(rf)), std::istreambuf_iterator<char>());
  q::AudioBuffer ref;
  if (!q::DecodeWav(std::as_bytes(std::span<const char>(raw)), &ref, &err)) { std::printf("wav: %s\n", err.c_str()); return 1; }

  auto loaded = q::LoadModelDirectory(dir);
  if (!loaded.ok) { std::printf("load: %s\n", loaded.error.c_str()); return 1; }
  const auto& cfg = loaded.config;
  const auto& tk = cfg.talker;
  q::Tokenizer tok;
  if (!q::Tokenizer::Load(dir, &tok, &err)) { std::printf("tok: %s\n", err.c_str()); return 1; }
  std::vector<std::uint32_t> ids;
  if (!tok.EncodeAssistantPrompt(text, &ids, &err)) { std::printf("enc: %s\n", err.c_str()); return 1; }
  std::printf("text tokens (with template) %zu\n", ids.size());

  NpuQuantGemmEngine eng;
  if (!eng.Init("/mnt/nvme-data/mbufo-models/npu-kernels/quant_gemm", &err)) { std::printf("engine: %s\n", err.c_str()); return 1; }
  NpuShardReader rd;
  if (!NpuShardReader::OpenDir(dir, &rd, &err)) { std::printf("rd: %s\n", err.c_str()); return 1; }

  // text projection weights on the NPU engine
  QuantWeightMatrix fc1, fc2;
  std::vector<float> b1, b2, w;
  auto pack = [&](const std::string& n, QuantWeightMatrix* m) {
    if (!rd.ReadF32(n + ".weight", 2048 * 2048, &w, &err)) return false;
    graph::RoundBfp16Ebs8NK(w.data(), 2048, 2048);
    return eng.PackMatrixNK(w.data(), 2048, 2048, NpuQuantMode::kQ8Bfp16, true, m, &err, true);
  };
  if (!pack("talker.text_projection.linear_fc1", &fc1) || !pack("talker.text_projection.linear_fc2", &fc2) ||
      !rd.ReadF32("talker.text_projection.linear_fc1.bias", 2048, &b1, &err) ||
      !rd.ReadF32("talker.text_projection.linear_fc2.bias", 2048, &b2, &err)) { std::printf("proj: %s\n", err.c_str()); return 1; }
  auto project = [&](std::span<const std::uint32_t> t) {
    std::vector<float> e, h, o;
    if (!rd.GatherRowsF32("talker.model.text_embedding.weight", t, 2048, &e, &err)) std::abort();
    h.resize(e.size()); o.resize(e.size());
    if (!eng.Gemm(e.data(), t.size(), fc1, h.data(), b1.data(), nullptr, &err)) std::abort();
    for (float& v : h) v = v / (1.0F + std::exp(-v));
    if (!eng.Gemm(h.data(), t.size(), fc2, o.data(), b2.data(), nullptr, &err)) std::abort();
    return o;
  };
  auto codec = [&](std::span<const std::uint32_t> t) {
    std::vector<float> e;
    if (!rd.GatherRowsF32("talker.model.codec_embedding.weight", t, 2048, &e, &err)) std::abort();
    return e;
  };

  // speaker embedding (HIP ECAPA encoder; its own item on the porting list)
  auto t0 = Clock::now();
  auto spk_rt = q::hip::SpeakerEncoderHipRuntime::Create(dir, &err);
  if (!spk_rt) { std::printf("spk: %s\n", err.c_str()); return 1; }
  q::hip::SpeakerEncoderOutput spk;
  if (!spk_rt->Encode(ref, &spk, &err)) { std::printf("spk enc: %s\n", err.c_str()); return 1; }
  const double spk_ms = Ms(t0);

  // prompt
  t0 = Clock::now();
  const std::string lang = "english";
  const auto li = tk.codec_language_id.find(lang);
  if (li == tk.codec_language_id.end()) { std::printf("no language\n"); return 1; }
  std::vector<std::uint32_t> cids = {tk.codec_think_id, tk.codec_think_bos_id, li->second, tk.codec_think_eos_id};
  std::vector<float> cod = codec(cids);
  cod.insert(cod.end(), spk.embedding.begin(), spk.embedding.end());
  const std::uint32_t suf[2] = {tk.codec_pad_id, tk.codec_bos_id};
  { auto s2 = codec(suf); cod.insert(cod.end(), s2.begin(), s2.end()); }
  const std::uint32_t sp_ids[3] = {cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id};
  const auto special = project(sp_ids);
  const auto role = project(std::span<const std::uint32_t>(ids).first(3));
  const auto txt = project(std::span<const std::uint32_t>(ids).subspan(3, ids.size() - 8));
  const std::uint32_t pad1[1] = {tk.codec_pad_id};
  const auto cpad = codec(pad1);
  q::NonIclPromptInput pin{.hidden_size = 2048, .role = role, .codec = cod, .text = txt,
                           .tts_bos = {special.data(), 2048}, .tts_eos = {special.data() + 2048, 2048},
                           .tts_pad = {special.data() + 4096, 2048}, .codec_pad = cpad};
  q::PromptOutput prompt;
  if (!q::BuildNonIclPrompt(pin, &prompt, &err)) { std::printf("prompt: %s\n", err.c_str()); return 1; }
  const double prompt_ms = Ms(t0);

  if (std::getenv("STOP1")) { std::printf("prompt tokens %zu trailing %zu ok\n", prompt.tokens, prompt.trailing_text.size()/2048); return 0; }
  // talker + predictor
  TalkerNpuDecoder talker; PredictorNpuDecoder pred;
  t0 = Clock::now();
  if (!talker.Open(dir, &eng, NpuQuantMode::kQ8Bfp16, {}, &err) || !pred.Open(dir, &eng, NpuQuantMode::kQ8Bfp16, {}, &err)) { std::printf("open: %s\n", err.c_str()); return 1; }
  std::printf("talker/predictor load %.1f s\n", Ms(t0) / 1000);
  if (std::getenv("STOP2")) { std::vector<float> hh; std::printf("opened\n"); const bool ok = talker.Prefill(prompt.embeddings, prompt.tokens, &hh, nullptr, &err); std::printf("prefill %d %s\n", ok, err.c_str()); std::vector<float> lg; ok && talker.CodecLogits(hh, &lg, nullptr, &err); std::printf("logits %zu\n", lg.size()); std::vector<std::uint32_t> fr; std::printf("predict %d\n", int(pred.PredictFrame(hh, 100, &fr, nullptr, nullptr, &err))); return 0; }
  if (std::getenv("RANDP")) { prompt.tokens = 4; prompt.embeddings.assign(4 * 2048, 0.0F); for (std::size_t i = 0; i < prompt.embeddings.size(); ++i) prompt.embeddings[i] = 0.05F * std::sin(0.37F * float(i)); prompt.trailing_text.clear(); }
  if (gpu) {
    auto gt = q::hip::TalkerHipRuntime::Create(dir, 4096, &err);
    if (!gt) { std::printf("gpu talker: %s\n", err.c_str()); return 1; }
    q::hip::VoiceClonePromptInput vin{.input_ids = ids, .reference_ids = {}, .reference_codes = {}, .speaker_embedding = spk.embedding,
                                      .reference_frames = 0, .language = lang, .icl_mode = false};
    q::hip::TalkerPromptOutput gp;
    if (!gt->BuildVoiceClonePrompt(vin, &gp, &err)) { std::printf("gpu prompt: %s\n", err.c_str()); return 1; }
    double snr0;
    std::printf("prompt: tokens npu %zu gpu %zu; embeddings cos %.6f; trailing %zu vs %zu (cos %.6f); tts_pad cos %.6f\n", prompt.tokens, gp.tokens,
                Cos(prompt.embeddings, gp.embeddings, &snr0), prompt.trailing_text.size() / 2048, gp.trailing_text.size() / 2048,
                Cos(prompt.trailing_text, gp.trailing_text, &snr0), Cos(prompt.tts_pad, gp.tts_pad, &snr0));
    q::hip::TalkerPrefillOutput gpf;
    if (!gt->Prefill(gp.embeddings, gp.tokens, &gpf, &err)) { std::printf("gpu prefill: %s\n", err.c_str()); return 1; }
    std::vector<float> hh, lg;
    if (!talker.Prefill(gp.embeddings, gp.tokens, &hh, nullptr, &err) || !talker.CodecLogits(hh, &lg, nullptr, &err)) { std::printf("npu prefill: %s\n", err.c_str()); return 1; }
    auto am = [](const std::vector<float>& v) { std::size_t b = 0; for (std::size_t i = 0; i < 2048 && i < v.size(); ++i) if (v[i] > v[b]) b = i; return b; };
    std::printf("prefill on the SAME (gpu) prompt: last-hidden cos %.5f, logits cos %.5f, argmax<2048 npu %zu gpu %zu\n",
                Cos(hh, gpf.last_hidden, &snr0), Cos(lg, gpf.logits, &snr0), am(lg), am(gpf.logits));
    {
      q::hip::CodePredictorOutput po;
      if (!gt->PredictCodeFrameTrace(gpf.last_hidden, 1995, &po, &err)) { std::printf("gpu pred: %s\n", err.c_str()); return 1; }
      std::vector<float> seed(2 * 2048), rows0;
      std::copy(gpf.last_hidden.begin(), gpf.last_hidden.begin() + 2048, seed.begin());
      const auto g0 = pred.group0_embed();
      std::copy(g0.begin() + 1995 * 2048, g0.begin() + 1996 * 2048, seed.begin() + 2048);
      if (!pred.ProjectInput(seed, 2, &rows0, &err)) return 1;
      std::vector<float> ph, hl;
      if (!pred.Prefill(rows0, 2, &ph, nullptr, &err) || !pred.HeadLogits(0, ph, &hl, nullptr, &err)) { std::printf("npu pred: %s\n", err.c_str()); return 1; }
      std::printf("predictor: projected-input cos %.6f (npu %zu gpu %zu floats); logits gpu %zu floats; head0 logits cos vs gpu[0..%zu] = ", Cos(rows0, po.projected_input, &snr0), rows0.size(), po.projected_input.size(), po.logits.size(), hl.size());
      std::vector<float> gl0(po.logits.begin(), po.logits.begin() + std::min(po.logits.size(), hl.size()));
      std::printf("%.5f\n", Cos(hl, gl0, &snr0));
      std::vector<std::uint32_t> nc; pred.PredictFrame(gpf.last_hidden, 1995, &nc, nullptr, nullptr, &err);
      std::printf("  codes gpu:"); for (auto c2 : po.codes) std::printf(" %u", c2); std::printf("\n  codes npu:"); for (auto c2 : nc) std::printf(" %u", c2); std::printf("\n");
    }
    std::vector<float> hh2, lg2;
    if (!talker.Prefill(prompt.embeddings, prompt.tokens, &hh2, nullptr, &err) || !talker.CodecLogits(hh2, &lg2, nullptr, &err)) return 1;
    std::printf("prefill on MY prompt: logits cos vs gpu %.5f, argmax npu %zu\n", Cos(lg2, gpf.logits, &snr0), am(lg2));
  }
  if (std::getenv("CMPJ")) {
    std::vector<float> hh, nh;
    if (!talker.Prefill(prompt.embeddings, prompt.tokens, &hh, nullptr, &err)) return 1;
    talker.NormHidden(hh, &nh);
    const std::uint32_t firsts[6] = {1995, 415, 1521, 1095, 77, 1300};
    std::size_t same = 0; double t_seq = 0, t_jac = 0;
    { std::vector<std::uint32_t> w1; pred.PredictFrame(nh, 5, &w1, nullptr, nullptr, &err); pred.PredictFrameJacobi(nh, 5, &w1, nullptr, &err); pred.jacobi_iters_total = 0; pred.jacobi_frames = 0; }
    for (auto fc : firsts) {
      std::vector<std::uint32_t> a, b;
      auto ta = Clock::now(); pred.PredictFrame(nh, fc, &a, nullptr, nullptr, &err); t_seq += Ms(ta);
      auto tb = Clock::now(); pred.PredictFrameJacobi(nh, fc, &b, nullptr, &err); t_jac += Ms(tb);
      same += (a == b);
      if (a != b) { std::printf("  differ first=%u\n   seq:", fc); for (auto x : a) std::printf(" %u", x); std::printf("\n   jac:"); for (auto x : b) std::printf(" %u", x); std::printf("\n"); }
    }
    std::printf("jacobi vs sequential identical on %zu/6 frames; avg iterations %.1f; seq %.0f ms/frame, jacobi %.0f ms/frame\n", same,
                double(pred.jacobi_iters_total) / std::max<std::size_t>(pred.jacobi_frames, 1), t_seq / 6, t_jac / 6);
    return 0;
  }
  TtsNpuFrameLoop loop; loop.Bind(&talker, &pred);
  TtsSampling sm; sm.sample = std::getenv("SAMPLE") != nullptr;
  std::vector<std::uint32_t> codes; std::size_t frames = 0; bool eos = false;
  t0 = Clock::now();
  if (!loop.Generate(prompt.embeddings, prompt.tokens, prompt.trailing_text, prompt.trailing_text.size() / 2048,
                     prompt.tts_pad, std::getenv("MAXF") ? std::strtoull(std::getenv("MAXF"), nullptr, 10) : 400, sm, &codes, &frames, &eos, nullptr, &err)) { std::printf("gen: %s\n", err.c_str()); return 1; }
  const double gen_ms = Ms(t0);
  std::printf("prof ms: run_layers %.0f (linear %.0f, norm-weight reads %.0f) of generate %.0f\n", qwen3_detail::g_prof[0], qwen3_detail::g_prof[1], qwen3_detail::g_prof[3], gen_ms);

  // vocoder
  NpuTtsVocoder voc;
  if (!voc.Open(dir + "/speech_tokenizer", &eng, &err)) { std::printf("voc: %s\n", err.c_str()); return 1; }
  std::vector<float> wav;
  t0 = Clock::now();
  if (!voc.Decode(codes, frames, &wav)) { std::printf("voc decode: %s\n", err.c_str()); return 1; }
  const double voc_ms = Ms(t0);
  WriteWav(out_wav, wav);
  const double audio_s = double(wav.size()) / 24000;
  std::printf("== NPU TTS: %zu frames (%.2f s audio) eos=%d\n   speaker enc (GPU) %.0f ms | prompt %.0f ms | talker+predictor %.0f ms (%.0f ms/frame) | vocoder %.0f ms\n   total after speaker %.2f s => RTF %.2f\n",
              frames, audio_s, eos, spk_ms, prompt_ms, gen_ms, gen_ms / std::max<std::size_t>(frames, 1), voc_ms,
              (prompt_ms + gen_ms + voc_ms) / 1000, (prompt_ms + gen_ms + voc_ms) / 1000 / audio_s);

  if (gpu) {
    q::hip::SpeechDecoderOutput ga;
    auto sd = q::hip::SpeechDecoderHipRuntime::Create(dir, &err);
    if (!sd || !sd->Decode(codes, frames, &ga, nullptr, &err)) { std::printf("gpu voc: %s\n", err.c_str()); return 1; }
    double snr; const double c = Cos(wav, ga.samples, &snr);
    std::printf("vocoder NPU-engine vs GPU decoder on the same codes: cos %.5f SNR %.1f dB (gpu %.0f ms)\n", c, snr, ga.decode_milliseconds);
    auto syn = q::hip::SynthesisHipRuntime::Create(dir, 4096, q::ModelVariant::kBase, &err);
    if (!syn) { std::printf("gpu syn: %s\n", err.c_str()); return 1; }
    q::SynthesisRequest rq; rq.text = text; rq.language = lang; rq.reference_audio = ref; rq.speaker_embedding_only = true;
    rq.sampling.sample = false; rq.sampling.predictor_sample = false; rq.max_new_tokens = 400;
    if (std::getenv("NO_GPU_GEN")) return 0;
    q::SynthesisResult rs;
    t0 = Clock::now();
    if (!syn->Generate(rq, {}, &rs, &err)) { std::printf("gpu gen: %s\n", err.c_str()); return 1; }
    const double gms = Ms(t0);
    const std::size_t gf = rs.codes.size() / 16;
    std::size_t same = 0, n = std::min(gf, frames) * 16;
    for (std::size_t i = 0; i < n; ++i) same += (std::uint32_t(rs.codes[i]) == codes[i]);
    std::printf("GPU greedy: %zu frames, %.0f ms total; NPU codes equal to GPU codes: %zu/%zu (first-code agreement shown below)\n", gf, gms, same, n);
    std::size_t f0 = 0; for (std::size_t f = 0; f < std::min(gf, frames); ++f) f0 += (std::uint32_t(rs.codes[f * 16]) == codes[f * 16]);
    std::printf("  group-0 codes equal %zu/%zu frames\n", f0, std::min(gf, frames));
    for (std::size_t f = 0; f < 4 && f < std::min(gf, frames); ++f) {
      std::printf("  frame %zu npu:", f); for (std::size_t g = 0; g < 16; ++g) std::printf(" %u", codes[f * 16 + g]);
      std::printf("\n  frame %zu gpu:", f); for (std::size_t g = 0; g < 16; ++g) std::printf(" %d", rs.codes[f * 16 + g]);
      std::printf("\n");
    }
    WriteWav(out_wav + ".gpu.wav", rs.samples);
  }
  return 0;
}