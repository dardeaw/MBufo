#include <optional>
#include <chrono>
#include <cstdio>
#include <cstring>
#include "src/cli/serve/qwen_tts_npu_runner.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>

#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_tts_speaker_encoder.hpp"
#include "src/core/compute/npu/npu_tts_speech_encoder.hpp"
#include "src/core/compute/npu/npu_tts_vocoder.hpp"
#include "src/core/compute/npu/qwen3_tts_frame.hpp"
#include "src/models/qwen3_tts/audio.hpp"
#include "src/models/qwen3_tts/loader.hpp"
#include "src/models/qwen3_tts/prompt.hpp"
#include "src/models/qwen3_tts/tokenizer.hpp"

namespace mbufo::server {
namespace {

namespace q = models::qwen3_tts;
using namespace core::npu;

struct State {
  std::shared_ptr<NpuQuantGemmEngine> engine;
  NpuShardReader rd;
  q::ModelConfig cfg;
  q::Tokenizer tok;
  QuantWeightMatrix fc1, fc2;
  std::vector<float> b1, b2;
  TalkerNpuDecoder talker;
  PredictorNpuDecoder pred;
  TtsNpuFrameLoop loop;
  NpuTtsVocoder voc;
  NpuTtsSpeechEncoder senc;  // ICL reference audio -> codec codes
  NpuTtsSpeakerEncoder spkenc;  // reference audio -> 2048-d speaker embedding
  std::mutex mu;
  std::string dir;
  // Cache reference-audio speaker/speech encodings (same --voice avoids ~15s NPU recompute).
  struct RefCacheEntry {
    std::uint64_t hash = 0;
    std::size_t samples_len = 0;
    std::uint32_t sample_rate = 0;
    std::vector<float> spk_emb;
    bool has_icl = false;
    std::vector<std::uint32_t> ref_codes;
    std::size_t ref_frames = 0;
    std::vector<float> rcodec;
  };
  std::vector<RefCacheEntry> ref_cache;
};

std::uint64_t HashRefAudio(const q::AudioBuffer& a) {
  std::uint64_t h = 14695981039346656037ULL;
  auto mix = [&](const void* p, std::size_t n) {
    const auto* b = static_cast<const std::uint8_t*>(p);
    for (std::size_t i = 0; i < n; ++i) {
      h ^= b[i];
      h *= 1099511628211ULL;
    }
  };
  mix(&a.sample_rate, sizeof(a.sample_rate));
  const std::size_t n = a.samples.size();
  mix(&n, sizeof(n));
  if (n > 0) {
    mix(a.samples.data(), n * sizeof(float));
  }
  return h;
}

}  // namespace

TtsServiceOptions::Runner MakeQwenTtsNpuRunner(const std::string& dir, std::string* error) {
  auto st = std::make_shared<State>();
  st->dir = dir;
  st->engine = graph::SharedQuantEngine(error);
  if (st->engine == nullptr) return {};
  std::optional<mbufo::core::npu::CpuPackScope> dbg_all_host;  // diagnostic: MBUFO_TTS_ALL_HOST=1
  if (std::getenv("MBUFO_TTS_ALL_HOST") != nullptr) dbg_all_host.emplace();
  auto loaded = q::LoadModelDirectory(dir);
  if (!loaded.ok) { if (error) *error = loaded.error; return {}; }
  st->cfg = loaded.config;
  if (!q::Tokenizer::Load(dir, &st->tok, error)) return {};
  if (!NpuShardReader::OpenDir(dir, &st->rd, error)) return {};
  std::vector<float> w;
  auto pack = [&](const std::string& n, QuantWeightMatrix* m) {
    if (!st->rd.ReadF32(n + ".weight", 2048 * 2048, &w, error)) return false;
    graph::RoundBfp16Ebs8NK(w.data(), 2048, 2048);
    return st->engine->PackMatrixNK(w.data(), 2048, 2048, NpuQuantMode::kQ8Bfp16, true, m, error, true);
  };
  if (!pack("talker.text_projection.linear_fc1", &st->fc1) || !pack("talker.text_projection.linear_fc2", &st->fc2) ||
      !st->rd.ReadF32("talker.text_projection.linear_fc1.bias", 2048, &st->b1, error) ||
      !st->rd.ReadF32("talker.text_projection.linear_fc2.bias", 2048, &st->b2, error))
    return {};
  // Stage 65/66: heterogeneous placement. Measured on this build, the 28-layer talker + 5-layer predictor decode and the
  // vocoder are 22% / 45% faster on the CPU (M=1 GEMVs are dispatch-bound on the NPU); the speaker encoder, speech
  // encoder and the text projection stay on the NPU. MBUFO_TTS_ALL_NPU=1 puts everything on the NPU again.
  const bool tts_all_npu = std::getenv("MBUFO_TTS_ALL_NPU") != nullptr;
  {
    mbufo::core::npu::CpuPackScope host_scope(!tts_all_npu);
    if (!st->talker.Open(dir, st->engine.get(), NpuQuantMode::kQ8Bfp16, {}, error) ||
        !st->pred.Open(dir, st->engine.get(), NpuQuantMode::kQ8Bfp16, {}, error))
      return {};
    st->loop.Bind(&st->talker, &st->pred);
    if (!st->voc.Open(dir + "/speech_tokenizer", st->engine.get(), error)) return {};
  }
  {
    NpuTtsSpeechEncoder::Params sp;
    const auto& stk = st->cfg.speech_tokenizer;
    sp.heads = stk.encoder_num_attention_heads;
    sp.head_dim = stk.encoder_head_dim;
    sp.window = stk.encoder_sliding_window;
    sp.rope_theta = stk.encoder_rope_theta;
    sp.norm_eps = stk.encoder_norm_eps;
    if (!st->senc.Open(dir + "/speech_tokenizer", st->engine.get(), sp, error)) return {};
  }
  if (!st->spkenc.Open(dir, st->engine.get(), error)) return {};

  return [st](const q::SynthesisRequest& req, const q::CancellationCheck& cancelled, q::SynthesisResult* res,
              std::string* err) -> bool {
    *res = {};
    auto fail = [&](const std::string& m) {
      if (err != nullptr) *err = m;
      return false;
    };
    if (req.reference_audio.samples.empty()) return fail("Base voice cloning requires reference audio");
    const bool icl = !req.speaker_embedding_only;
    if (icl && req.reference_text.empty()) return fail("Base ICL voice cloning requires reference text");
    std::lock_guard<std::mutex> lk(st->mu);
    const auto t_req0 = std::chrono::steady_clock::now();
    const auto& tk = st->cfg.talker;
    std::string e;
    std::vector<std::uint32_t> ids;
    if (!st->tok.EncodeAssistantPrompt(req.text, &ids, &e)) return fail(e);
    if (ids.size() < 9) return fail("text too short");
    auto project = [&](std::span<const std::uint32_t> t, std::vector<float>* o) {
      std::vector<float> emb, h;
      if (!st->rd.GatherRowsF32("talker.model.text_embedding.weight", t, 2048, &emb, &e)) return false;
      h.resize(emb.size());
      o->resize(emb.size());
      if (!st->engine->Gemm(emb.data(), t.size(), st->fc1, h.data(), st->b1.data(), nullptr, &e)) return false;
      for (float& v : h) v = v / (1.0F + std::exp(-v));
      return st->engine->Gemm(h.data(), t.size(), st->fc2, o->data(), st->b2.data(), nullptr, &e);
    };
    auto codec = [&](std::span<const std::uint32_t> t, std::vector<float>* o) {
      return st->rd.GatherRowsF32("talker.model.codec_embedding.weight", t, 2048, o, &e);
    };
    const std::uint64_t ref_hash = HashRefAudio(req.reference_audio);
    State::RefCacheEntry* cached = nullptr;
    for (auto& entry : st->ref_cache) {
      if (entry.hash == ref_hash &&
          entry.samples_len == req.reference_audio.samples.size() &&
          entry.sample_rate == req.reference_audio.sample_rate) {
        cached = &entry;
        break;
      }
    }
    std::vector<float> spk_emb;
    std::vector<float> wave24_buf;
    auto ensure_wave24 = [&]() -> const std::vector<float>& {
      if (wave24_buf.empty()) wave24_buf = q::ResampleMono(req.reference_audio, 24000);
      return wave24_buf;
    };
    if (cached != nullptr && !cached->spk_emb.empty()) {
      spk_emb = cached->spk_emb;
    } else {
      if (!st->spkenc.Encode(ensure_wave24(), &spk_emb)) return fail("speaker encoder: " + st->spkenc.error());
      if (cached == nullptr) {
        if (st->ref_cache.size() >= 8) st->ref_cache.erase(st->ref_cache.begin());
        st->ref_cache.push_back({ref_hash, req.reference_audio.samples.size(),
                                 req.reference_audio.sample_rate, spk_emb, false, {}, 0, {}});
        cached = &st->ref_cache.back();
      } else {
        cached->spk_emb = spk_emb;
      }
    }
    std::string lang = req.language.empty() ? "english" : req.language;
    std::transform(lang.begin(), lang.end(), lang.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    const auto li = tk.codec_language_id.find(lang);
    if (li == tk.codec_language_id.end()) return fail("unsupported language: " + lang);
    std::vector<std::uint32_t> cids = {tk.codec_think_id, tk.codec_think_bos_id, li->second, tk.codec_think_eos_id};
    std::vector<float> cod, tmp;
    if (!codec(cids, &cod)) return fail(e);
    cod.insert(cod.end(), spk_emb.begin(), spk_emb.end());
    const std::uint32_t suf[2] = {tk.codec_pad_id, tk.codec_bos_id};
    if (!codec(suf, &tmp)) return fail(e);
    cod.insert(cod.end(), tmp.begin(), tmp.end());
    const std::uint32_t sp_ids[3] = {st->cfg.tts_bos_token_id, st->cfg.tts_eos_token_id, st->cfg.tts_pad_token_id};
    std::vector<float> special, role, txt, cpad;
    if (!project(sp_ids, &special) || !project(std::span<const std::uint32_t>(ids).first(3), &role) ||
        !project(std::span<const std::uint32_t>(ids).subspan(3, ids.size() - 8), &txt))
      return fail(e);
    const std::uint32_t pad1[1] = {tk.codec_pad_id};
    if (!codec(pad1, &cpad)) return fail(e);
    q::PromptOutput prompt;
    std::vector<std::uint32_t> ref_codes;
    std::size_t ref_frames = 0;
    if (!icl) {
      q::NonIclPromptInput pin{.hidden_size = 2048, .role = role, .codec = cod, .text = txt,
                               .tts_bos = {special.data(), 2048}, .tts_eos = {special.data() + 2048, 2048},
                               .tts_pad = {special.data() + 4096, 2048}, .codec_pad = cpad};
      if (!q::BuildNonIclPrompt(pin, &prompt, &e)) return fail(e);
    } else {
      std::vector<std::uint32_t> rids;
      if (!st->tok.EncodeReferencePrompt(req.reference_text, &rids, &e)) return fail(e);
      if (rids.size() < 5) return fail("reference text too short");
      std::vector<float> rcodec;
      if (cached != nullptr && cached->has_icl) {
        ref_codes = cached->ref_codes;
        ref_frames = cached->ref_frames;
        rcodec = cached->rcodec;
      } else {
        if (!st->senc.Encode(ensure_wave24(), &ref_codes, &ref_frames)) return fail("speech encoder: " + st->senc.error());
        // codec_bos, then one summed 16-group codec embedding per reference frame
        const std::uint32_t bos1[1] = {tk.codec_bos_id};
        if (!codec(bos1, &rcodec)) return fail(e);
        std::vector<float> sum(ref_frames * 2048, 0.0F), part;
        std::vector<std::uint32_t> col(ref_frames);
        for (std::size_t g = 0; g < 16; ++g) {
          for (std::size_t f = 0; f < ref_frames; ++f) col[f] = ref_codes[f * 16 + g];
          const bool ok = g == 0 ? st->rd.GatherRowsF32("talker.model.codec_embedding.weight", col, 2048, &part, &e)
                                 : st->rd.GatherRowsF32("talker.code_predictor.model.codec_embedding." +
                                                            std::to_string(g - 1) + ".weight",
                                                        col, 2048, &part, &e);
          if (!ok) return fail(e);
          for (std::size_t i = 0; i < sum.size(); ++i) sum[i] += part[i];
        }
        rcodec.insert(rcodec.end(), sum.begin(), sum.end());
        if (cached != nullptr) {
          cached->has_icl = true;
          cached->ref_codes = ref_codes;
          cached->ref_frames = ref_frames;
          cached->rcodec = rcodec;
        }
      }
      std::vector<std::uint32_t> comb(rids.begin() + 3, rids.end() - 2);
      comb.insert(comb.end(), ids.begin() + 3, ids.end() - 5);
      std::vector<float> ctext;
      if (!project(comb, &ctext)) return fail(e);
      q::IclPromptInput iin{.hidden_size = 2048, .role = role, .codec = cod, .combined_text = ctext,
                            .reference_codec = rcodec, .tts_bos = {special.data(), 2048},
                            .tts_eos = {special.data() + 2048, 2048}, .tts_pad = {special.data() + 4096, 2048}};
      if (!q::BuildIclPrompt(iin, &prompt, &e)) return fail(e);
    }
    if (cancelled && cancelled()) return fail("cancelled");
    TtsSampling sm;
    sm.sample = req.sampling.sample;
    sm.seed = req.sampling.seed;
    sm.top_k = req.sampling.top_k;
    sm.temperature = req.sampling.temperature;
    sm.top_p = req.sampling.top_p;
    sm.repetition_penalty = req.sampling.repetition_penalty;
    std::vector<std::uint32_t> codes;
    std::size_t frames = 0;
    bool eos = false;
    static const bool tts_prof = std::getenv("MBUFO_TTS_PROF") != nullptr;
    const auto tp0 = std::chrono::steady_clock::now();
    if (tts_prof) {
      std::memset(core::npu::qwen3_detail::g_prof2, 0, sizeof(core::npu::qwen3_detail::g_prof2));
      std::memset(core::npu::qwen3_detail::g_prof, 0, sizeof(core::npu::qwen3_detail::g_prof));
    }
    if (!st->loop.Generate(prompt.embeddings, prompt.tokens,
                           prompt.trailing_text,
                           prompt.trailing_text.size() / 2048, prompt.tts_pad,
                           req.max_new_tokens, sm, &codes, &frames, &eos,
                           nullptr, &e, cancelled))
      return fail(e);
    if (cancelled && cancelled()) return fail("cancelled");
    const auto tp1 = std::chrono::steady_clock::now();
    std::vector<float> wav;
    if (icl) {
      // the reference codes are context for the generated ones; their audio is
      // not needed
      std::vector<std::uint32_t> all(ref_codes);
      all.insert(all.end(), codes.begin(), codes.end());
      if (!st->voc.Decode(all, ref_frames + frames, &wav, ref_frames))
        return fail("vocoder: " + st->voc.error());
    } else if (!st->voc.Decode(codes, frames, &wav)) {
      return fail("vocoder: " + st->voc.error());
    }
    if (tts_prof) {
      using namespace core::npu::qwen3_detail;
      const auto tp2 = std::chrono::steady_clock::now();
      auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
      std::fprintf(stderr, "[tts-prof] frames %zu | prompt+spk %.0f ms | generate %.0f ms | vocoder %.0f ms\n", frames,
                   ms(t_req0, tp0), ms(tp0, tp1), ms(tp1, tp2));
      static const char* nm[] = {"reads+resid", "in-norm", "qkv-gemm", "qknorm+rope", "attention", "o-gemm+kvcopy",
                                 "resid+post-norm", "gateup-gemm", "silu*up", "down-gemm", "kv-commit"};
      for (int r = 0; r < 2; ++r) {
        std::fprintf(stderr, "[tts-prof] %s (%.0f calls, talker+predictor layers):", r == 0 ? "decode" : "prefill", g_prof2[r][11]);
        for (int k = 0; k < 11; ++k) std::fprintf(stderr, " %s %.0f", nm[k], g_prof2[r][k]);
        std::fprintf(stderr, "\n");
      }
      std::fprintf(stderr, "[tts-prof] run_layers %.0f linear %.0f head %.0f reads %.0f\n", g_prof[0], g_prof[1], g_prof[2], g_prof[3]);
    }
    res->sample_rate = 24000;
    res->code_groups = 16;
    res->codes.assign(codes.begin(), codes.end());
    res->sample_count = wav.size();
    if (req.on_audio && !req.on_audio(wav)) return fail("cancelled");
    if (!req.on_audio) res->samples = std::move(wav);
    return true;
  };
}

}  // namespace mbufo::server
