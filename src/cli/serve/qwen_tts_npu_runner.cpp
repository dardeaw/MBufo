#include "src/cli/serve/qwen_tts_npu_runner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <utility>

#include "src/cli/serve/tts_pipeline.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/compute/npu/npu_tts_speaker_encoder.hpp"
#include "src/core/compute/npu/npu_tts_speech_encoder.hpp"
#include "src/core/compute/npu/npu_tts_vocoder.hpp"
#include "src/core/compute/npu/qwen3_tts_frame.hpp"
#include "src/models/qwen3_tts/loader.hpp"
#include "src/models/qwen3_tts/prompt.hpp"
#include "src/models/qwen3_tts/tokenizer.hpp"

namespace mbufo::server {
namespace {

namespace q = models::qwen3_tts;
using namespace core::npu;

constexpr std::size_t kHidden = 2048;
constexpr std::size_t kGroups = 16;

class QwenTtsNpu final : public TtsPipeline {
public:
  bool Open(const std::string& dir, std::string* error);

protected:
  std::uint32_t SampleRate() const override { return 24000; }
  std::uint32_t CodeGroups() const override { return kGroups; }

  bool Begin(const Request& request, std::string* error) override;
  bool EncodeSpeaker(const std::vector<float>& wave,
                     std::vector<float>* embedding,
                     std::string* error) override {
    if (speaker_encoder_.Encode(wave, embedding))
      return true;
    *error = "speaker encoder: " + speaker_encoder_.error();
    return false;
  }
  bool EncodeSpeech(const std::vector<float>& wave, Speech* speech,
                    std::string* error) override;
  bool BuildPrompt(const Request& request, const Voice& voice,
                   std::string* error) override;
  bool GenerateCodes(const Request& request, const CancellationCheck& cancelled,
                     const EmitFrame& emit, std::string* error) override;
  bool DecodeAudio(const Codes& codes, std::size_t skip, bool first,
                   std::vector<float>* wave, std::string* error) override {
    if (first)
      speech_ = {};
    const HostYieldScope yield(&generating_);
    if (vocoder_.Decode(codes.ids, codes.frames, wave, skip, &speech_))
      return true;
    *error = "vocoder: " + vocoder_.error();
    return false;
  }
  void Report(const Result& result, const Timings& timings) const override;

private:
  /// Text tokens -> talker hidden space.
  bool Project(std::span<const std::uint32_t> ids, std::vector<float>* out,
               std::string* error);
  bool CodecRows(std::span<const std::uint32_t> ids, std::vector<float>* out,
                 std::string* error) {
    return weights_.GatherRowsF32("talker.model.codec_embedding.weight", ids,
                                  kHidden, out, error);
  }

  std::shared_ptr<NpuQuantGemmEngine> engine_;
  NpuShardReader weights_;
  q::ModelConfig config_;
  q::Tokenizer tokenizer_;
  QuantWeightMatrix fc1_, fc2_;
  std::vector<float> bias1_, bias2_;
  TalkerNpuDecoder talker_;
  PredictorNpuDecoder predictor_;
  TtsNpuFrameLoop loop_;
  NpuTtsVocoder vocoder_;
  NpuTtsSpeechEncoder speech_encoder_;
  NpuTtsSpeakerEncoder speaker_encoder_;
  const bool profile_{std::getenv("MBUFO_TTS_PROF") != nullptr};

  // The current request.
  std::vector<std::uint32_t> text_ids_;
  std::uint32_t language_id_{0};
  q::PromptOutput prompt_;
  NpuTtsVocoder::Stream speech_;
  std::atomic<bool> generating_{false};
};

bool QwenTtsNpu::Open(const std::string& dir, std::string* error) {
  engine_ = graph::SharedQuantEngine(error);
  if (engine_ == nullptr)
    return false;
  // Diagnostic: MBUFO_TTS_ALL_HOST=1.
  std::optional<CpuPackScope> all_host;
  if (std::getenv("MBUFO_TTS_ALL_HOST") != nullptr)
    all_host.emplace();
  auto loaded = q::LoadModelDirectory(dir);
  if (!loaded.ok) {
    if (error != nullptr)
      *error = loaded.error;
    return false;
  }
  config_ = loaded.config;
  if (!q::Tokenizer::Load(dir, &tokenizer_, error) ||
      !NpuShardReader::OpenDir(dir, &weights_, error))
    return false;
  std::vector<float> w;
  const auto pack = [&](const std::string& name, QuantWeightMatrix* m,
                        std::vector<float>* bias) {
    if (!weights_.ReadF32(name + ".weight", kHidden * kHidden, &w, error))
      return false;
    graph::RoundBfp16Ebs8NK(w.data(), kHidden, kHidden);
    return engine_->PackMatrixNK(w.data(), kHidden, kHidden,
                                 NpuQuantMode::kQ8Bfp16, true, m, error,
                                 true) &&
           weights_.ReadF32(name + ".bias", kHidden, bias, error);
  };
  if (!pack("talker.text_projection.linear_fc1", &fc1_, &bias1_) ||
      !pack("talker.text_projection.linear_fc2", &fc2_, &bias2_))
    return false;
  // Heterogeneous placement. The NPU takes the large matrices: the prompt and
  // the reference encoders. Frame by frame both decoders use the Q8 host rows,
  // which need memory bandwidth more than arithmetic. The vocoder beside them
  // sends its wide convolutions to the NPU and stays on one thread meanwhile.
  if (!talker_.Open(dir, engine_.get(), NpuQuantMode::kQ8Bfp16, {}, error) ||
      !predictor_.Open(dir, engine_.get(), NpuQuantMode::kQ8Bfp16, {}, error))
    return false;
  loop_.Bind(&talker_, &predictor_);
  if (!vocoder_.Open(dir + "/speech_tokenizer", engine_.get(), error,
                     /*hybrid=*/true))
    return false;
  const auto& codec = config_.speech_tokenizer;
  NpuTtsSpeechEncoder::Params params;
  params.heads = codec.encoder_num_attention_heads;
  params.head_dim = codec.encoder_head_dim;
  params.window = codec.encoder_sliding_window;
  params.rope_theta = codec.encoder_rope_theta;
  params.norm_eps = codec.encoder_norm_eps;
  return speech_encoder_.Open(dir + "/speech_tokenizer", engine_.get(), params,
                              error) &&
         speaker_encoder_.Open(dir, engine_.get(), error);
}

bool QwenTtsNpu::Project(std::span<const std::uint32_t> ids,
                         std::vector<float>* out, std::string* error) {
  std::vector<float> rows, hidden;
  if (!weights_.GatherRowsF32("talker.model.text_embedding.weight", ids,
                              kHidden, &rows, error))
    return false;
  hidden.resize(rows.size());
  out->resize(rows.size());
  if (!engine_->Gemm(rows.data(), ids.size(), fc1_, hidden.data(),
                     bias1_.data(), nullptr, error))
    return false;
  for (float& v : hidden)
    v = v / (1.0F + std::exp(-v));
  return engine_->Gemm(hidden.data(), ids.size(), fc2_, out->data(),
                       bias2_.data(), nullptr, error);
}

bool QwenTtsNpu::Begin(const Request& request, std::string* error) {
  text_ids_.clear();
  if (!tokenizer_.EncodeAssistantPrompt(request.text, &text_ids_, error))
    return false;
  if (text_ids_.size() < 9) {
    *error = "text too short";
    return false;
  }
  std::string language =
      request.language.empty() ? "english" : request.language;
  std::ranges::transform(language, language.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  const auto found = config_.talker.codec_language_id.find(language);
  if (found == config_.talker.codec_language_id.end()) {
    *error = "unsupported language: " + language;
    return false;
  }
  language_id_ = found->second;
  return true;
}

bool QwenTtsNpu::EncodeSpeech(const std::vector<float>& wave, Speech* speech,
                              std::string* error) {
  Codes& codes = speech->codes;
  if (!speech_encoder_.Encode(wave, &codes.ids, &codes.frames)) {
    *error = "speech encoder: " + speech_encoder_.error();
    return false;
  }
  // codec_bos, then one summed 16-group codec embedding per reference frame.
  const std::uint32_t bos[1] = {config_.talker.codec_bos_id};
  if (!CodecRows(bos, &speech->embeddings, error))
    return false;
  std::vector<float> sum(codes.frames * kHidden, 0.0F), part;
  std::vector<std::uint32_t> column(codes.frames);
  for (std::size_t g = 0; g < kGroups; ++g) {
    for (std::size_t f = 0; f < codes.frames; ++f)
      column[f] = codes.ids[f * kGroups + g];
    if (!(g == 0 ? CodecRows(column, &part, error)
                 : weights_.GatherRowsF32(
                       "talker.code_predictor.model.codec_embedding." +
                           std::to_string(g - 1) + ".weight",
                       column, kHidden, &part, error)))
      return false;
    for (std::size_t i = 0; i < sum.size(); ++i)
      sum[i] += part[i];
  }
  speech->embeddings.insert(speech->embeddings.end(), sum.begin(), sum.end());
  return true;
}

bool QwenTtsNpu::BuildPrompt(const Request& request, const Voice& voice,
                             std::string* error) {
  const auto& talker = config_.talker;
  const std::span<const std::uint32_t> ids(text_ids_);
  const auto text_ids = ids.subspan(3, ids.size() - 8);
  const std::uint32_t prefix[4] = {talker.codec_think_id,
                                   talker.codec_think_bos_id, language_id_,
                                   talker.codec_think_eos_id};
  const std::uint32_t suffix[2] = {talker.codec_pad_id, talker.codec_bos_id};
  std::vector<float> codec, rows;
  if (!CodecRows(prefix, &codec, error) || !CodecRows(suffix, &rows, error))
    return false;
  codec.insert(codec.end(), voice.speaker.begin(), voice.speaker.end());
  codec.insert(codec.end(), rows.begin(), rows.end());

  const std::uint32_t special_ids[3] = {config_.tts_bos_token_id,
                                        config_.tts_eos_token_id,
                                        config_.tts_pad_token_id};
  std::vector<float> special, role, text;
  if (!Project(special_ids, &special, error) ||
      !Project(ids.first(3), &role, error))
    return false;
  const std::span<const float> bos(special.data(), kHidden);
  const std::span<const float> eos(special.data() + kHidden, kHidden);
  const std::span<const float> pad(special.data() + 2 * kHidden, kHidden);
  prompt_ = {};
  if (voice.speech == nullptr) {
    const std::uint32_t pad_id[1] = {talker.codec_pad_id};
    std::vector<float> codec_pad;
    if (!Project(text_ids, &text, error) ||
        !CodecRows(pad_id, &codec_pad, error))
      return false;
    return q::BuildNonIclPrompt({.hidden_size = kHidden,
                                 .role = role,
                                 .codec = codec,
                                 .text = text,
                                 .tts_bos = bos,
                                 .tts_eos = eos,
                                 .tts_pad = pad,
                                 .codec_pad = codec_pad},
                                &prompt_, error);
  }
  std::vector<std::uint32_t> reference;
  if (!tokenizer_.EncodeReferencePrompt(request.reference_text, &reference,
                                        error))
    return false;
  if (reference.size() < 5) {
    *error = "reference text too short";
    return false;
  }
  std::vector<std::uint32_t> combined(reference.begin() + 3,
                                      reference.end() - 2);
  combined.insert(combined.end(), text_ids.begin(), text_ids.end());
  if (!Project(combined, &text, error))
    return false;
  return q::BuildIclPrompt({.hidden_size = kHidden,
                            .role = role,
                            .codec = codec,
                            .combined_text = text,
                            .reference_codec = voice.speech->embeddings,
                            .tts_bos = bos,
                            .tts_eos = eos,
                            .tts_pad = pad},
                           &prompt_, error);
}

bool QwenTtsNpu::GenerateCodes(const Request& request,
                               const CancellationCheck& cancelled,
                               const EmitFrame& emit, std::string* error) {
  TtsSampling sampling;
  sampling.sample = request.sampling.sample;
  sampling.seed = request.sampling.seed;
  sampling.top_k = request.sampling.top_k;
  sampling.temperature = request.sampling.temperature;
  sampling.top_p = request.sampling.top_p;
  sampling.repetition_penalty = request.sampling.repetition_penalty;
  sampling.predictor_sample = request.sampling.predictor_sample;
  sampling.predictor_top_k = request.sampling.predictor_top_k;
  sampling.predictor_temperature = request.sampling.predictor_temperature;
  sampling.predictor_top_p = request.sampling.predictor_top_p;
  if (profile_) {
    std::memset(qwen3_detail::g_prof2, 0, sizeof(qwen3_detail::g_prof2));
    std::memset(qwen3_detail::g_prof, 0, sizeof(qwen3_detail::g_prof));
  }
  std::vector<std::uint32_t> codes;
  std::size_t frames = 0;
  bool eos = false;
  struct Busy {
    std::atomic<bool>* flag;
    ~Busy() { *flag = false; }
  } const busy{&generating_};
  generating_ = true;
  return loop_.Generate(prompt_.embeddings, prompt_.tokens,
                        prompt_.trailing_text,
                        prompt_.trailing_text.size() / kHidden, prompt_.tts_pad,
                        request.max_new_tokens, sampling, &codes, &frames, &eos,
                        nullptr, error, cancelled, emit);
}

void QwenTtsNpu::Report(const Result& result, const Timings& timings) const {
  if (!profile_)
    return;
  using namespace qwen3_detail;
  std::fprintf(stderr,
               "[tts-prof] frames %zu | prompt+spk %.0f ms | generate %.0f ms "
               "| vocoder %.0f ms, %.0f ms of it after the last frame\n",
               result.codes.size() / kGroups, timings.prompt_ms,
               timings.generate_ms, timings.vocoder_ms, timings.tail_ms);
  static constexpr std::array kNames{
      "reads+resid", "in-norm",       "qkv-gemm",        "qknorm+rope",
      "attention",   "o-gemm+kvcopy", "resid+post-norm", "gateup-gemm",
      "silu*up",     "down-gemm",     "kv-commit"};
  for (int r = 0; r < 2; ++r) {
    std::fprintf(stderr, "[tts-prof] %s (%.0f calls, talker+predictor layers):",
                 r == 0 ? "decode" : "prefill", g_prof2[r][11]);
    for (std::size_t k = 0; k < kNames.size(); ++k)
      std::fprintf(stderr, " %s %.0f", kNames[k], g_prof2[r][k]);
    std::fprintf(stderr, "\n");
  }
  std::fprintf(stderr,
               "[tts-prof] run_layers %.0f linear %.0f head %.0f reads %.0f\n",
               g_prof[0], g_prof[1], g_prof[2], g_prof[3]);
}

}  // namespace

TtsServiceOptions::Runner MakeQwenTtsNpuRunner(const std::string& dir,
                                               std::string* error) {
  auto engine = std::make_shared<QwenTtsNpu>();
  if (!engine->Open(dir, error))
    return {};
  return TtsPipeline::AsRunner(std::move(engine), error);
}

}  // namespace mbufo::server
