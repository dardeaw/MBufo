#include "src/cli/serve/cohere_asr_runner.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <filesystem>
#include <memory>

#include "src/cli/serve/asr_pipeline.hpp"
#include "src/core/compute/npu/npu_cohere_decoder.hpp"
#include "src/core/compute/npu/npu_cohere_encoder.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/models/cohere_asr/features.hpp"
#include "src/models/cohere_asr/tokenizer.hpp"

namespace mbufo::server {
namespace {

namespace cohere = models::cohere_asr;
using core::npu::CohereDecoderCpu;
using core::npu::NpuCohereEncoder;

constexpr const char* kLanguages[] = {"ar", "de", "el", "en", "es", "fr", "it",
                                      "ja", "ko", "nl", "pl", "pt", "vi", "zh"};

class CohereAsrNpu final : public AsrPipeline {
public:
  bool Open(const std::string& dir, std::string* error) {
    const std::filesystem::path root(dir);
    core::npu::CohereAsrFile file;
    if (!tokenizer_.Open((root / "tokenizer.json").string(), error) ||
        !file.Open((root / "model.safetensors").string(), error))
      return false;
    for (const char* token :
         {"<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>",
          "<|verbatim|>", "<|unklang|>", "<|endoftext|>"})
      if (tokenizer_.Special(token) < 0) {
        *error = std::string("tokenizer.json has no ") + token;
        return false;
      }
    // The same graph in fp32 on the host: the reference of the quality tests.
    const char* where = std::getenv("MBUFO_COHERE_ASR_BACKEND");
    const bool reference =
        where != nullptr && std::string_view(where) == "reference";
    std::shared_ptr<core::npu::NpuQuantGemmEngine> engine;
    if (!reference) {
      engine = core::npu::graph::SharedQuantEngine(error);
      if (engine == nullptr)
        return false;
    }
    return encoder_.Init(file, std::move(engine), reference, error) &&
           decoder_.Init(file, reference, error);
  }

protected:
  bool Begin(const Request& request, std::span<const float> wave,
             std::string* error) override {
    if (wave.empty()) {
      *error = "audio is empty";
      return false;
    }
    language_.clear();
    east_asian_ = false;
    for (auto& s : stats_)
      s = {};
    if (!request.language || request.language->empty())
      return true;
    std::string code = *request.language;
    std::transform(code.begin(), code.end(), code.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    if (std::find(std::begin(kLanguages), std::end(kLanguages), code) ==
        std::end(kLanguages)) {
      *error = "unsupported language: " + *request.language;
      return false;
    }
    language_ = code;
    return true;
  }
  std::vector<Chunk> Split(std::span<const float> wave) const override {
    return cohere::SplitAudio(wave);
  }
  std::size_t MinimumSamples(std::size_t) const override { return 1600; }
  std::string_view Separator() const override {
    return language_ == "zh" || language_ == "ja" || east_asian_ ? "" : " ";
  }
  Features ExtractFeatures(std::span<const float> samples) const override {
    return cohere::ComputeFeatures(samples);
  }
  // Everything goes through the lanes below.
  bool EncodeAudio(const Features&, Embeddings*, std::string*) override {
    return false;
  }
  bool DecodeText(const Request&, const Embeddings&, const CancellationCheck&,
                  const Publish&, ChunkText*, std::string*) override {
    return false;
  }
  std::size_t EncoderLanes() const override { return NpuCohereEncoder::kLanes; }
  std::size_t LaneChunks() const override { return kLaneChunks; }
  bool EncodeGroup(std::size_t lane, std::span<const Features> features,
                   std::vector<Embeddings>* audio,
                   std::string* error) override {
    std::vector<NpuCohereEncoder::Input> in;
    for (const Features& f : features)
      in.push_back({f.values, f.frames});
    std::vector<NpuCohereEncoder::Output> encoded;
    if (!encoder_.Encode(lane, in, &encoded, &stats_[lane], error))
      return false;
    audio->clear();
    for (NpuCohereEncoder::Output& e : encoded)
      audio->push_back({std::move(e.values), e.tokens});
    return true;
  }
  bool DecodeStream(const Request& request, const Source& next,
                    const CancellationCheck& cancelled,
                    const PublishChunk& publish, std::vector<ChunkText>* out,
                    std::string* error) override {
    const auto id = [&](const std::string& token) {
      return std::uint32_t(tokenizer_.Special(token));
    };
    const std::uint32_t prompt[] = {
        13764,  // the word boundary that opens every prompt
        id("<|startofcontext|>"),
        id("<|startoftranscript|>"),
        id("<|pnc|>"),
        id("<|verbatim|>"),
        id(language_.empty() ? "<|unklang|>" : "<|" + language_ + "|>")};
    const std::size_t room = CohereDecoderCpu::kMaxTokens - std::size(prompt);
    const std::uint32_t eos = id("<|endoftext|>");
    const bool finished = decoder_.Decode(
        [&](bool wait) -> std::optional<CohereDecoderCpu::Audio> {
          std::optional<Encoded> e = next(wait);
          if (!e)
            return std::nullopt;
          ChunkText& part = (*out)[e->chunk];
          part.language = language_;
          part.prompt_tokens = std::size(prompt);
          part.audio_tokens = e->audio.tokens;
          return CohereDecoderCpu::Audio{e->chunk, e->audio.tokens,
                                         std::move(e->audio.values)};
        },
        prompt, std::clamp<std::size_t>(request.max_new_tokens, 1, room), eos,
        [&](std::size_t chunk, std::uint32_t token, bool last) {
          ChunkText& part = (*out)[chunk];
          if (token != eos)
            part.ids.push_back(token);
          if (last || request.on_text) {
            part.text = part.raw = tokenizer_.Decode(part.ids);
            NoteScript(part.text);
          }
          return !(cancelled && cancelled()) &&
                 (!request.on_text || publish(chunk, part.text));
        });
    if (!finished)
      *error = "cancelled";
    return finished;
  }

private:
  /// Chunks stacked in one encoder run.
  static constexpr std::size_t kLaneChunks = 3;
  /// Without a requested language the text itself tells how chunks are joined.
  void NoteScript(std::string_view text) {
    if (language_.empty() && !text.empty())
      east_asian_ = cohere::IsChineseOrJapanese(text);
  }

  cohere::Tokenizer tokenizer_;
  NpuCohereEncoder encoder_;
  CohereDecoderCpu decoder_;
  std::string language_;  ///< of the current request; empty = detect
  bool east_asian_{false};
  NpuCohereEncoder::Stats stats_[NpuCohereEncoder::kLanes];
};

}  // namespace

AsrServiceOptions::Runner MakeCohereAsrNpuRunner(const std::string& model_dir,
                                                 std::string* error) {
  auto engine = std::make_shared<CohereAsrNpu>();
  if (!engine->Open(model_dir, error))
    return {};
  return AsrPipeline::AsRunner(std::move(engine), error);
}

}  // namespace mbufo::server