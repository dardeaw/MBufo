#include "src/cli/serve/yue2_service.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>

#include "src/core/json.hpp"
#include "src/models/yue2/config.hpp"
#include "src/models/yue2/noise.hpp"
#include "src/models/yue2/sampler.hpp"
#include "src/models/yue2/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/models/yue2/hip/backbone.hpp"
#include "src/models/yue2/hip/vae.hpp"
#endif

namespace mbufo::server {
namespace {

#if defined(ENGINE_ENABLE_HIP)
using namespace models::yue2;

constexpr double kMaxSeconds = 360.0;

float RoundBfloat16(float value) {
  std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
  bits += 0x7FFFU + ((bits >> 16U) & 1U);
  return std::bit_cast<float>(bits & 0xFFFF0000U);
}

double Milliseconds(std::chrono::steady_clock::time_point since) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - since)
      .count();
}

struct Stage {
  std::vector<std::uint32_t> tokens;
  bool truncated{false};
  double ms{0.0};
};

class Yue2Engine {
public:
  Yue2Engine(std::unique_ptr<TextTokenizer> tokenizer,
             std::unique_ptr<hip::Backbone> backbone,
             std::unique_ptr<hip::VaeDecoder> vae, GenerationDefaults defaults)
      : tokenizer_(std::move(tokenizer)),
        backbone_(std::move(backbone)),
        vae_(std::move(vae)),
        defaults_(defaults) {}

  [[nodiscard]] bool Validate(const Yue2Request& request, std::string* error) {
    if (request.prompt.empty()) {
      *error = "prompt is required";
      return false;
    }
    if (request.duration_seconds && (*request.duration_seconds <= 0.0 ||
                                     *request.duration_seconds > kMaxSeconds)) {
      *error = "duration_seconds must be in (0, 360]";
      return false;
    }
    if (request.guidance &&
        (*request.guidance < 0.0F || *request.guidance > 20.0F)) {
      *error = "guidance must be in [0, 20]";
      return false;
    }
    if (request.seed && *request.seed >= (1ULL << 63U)) {
      *error = "seed must be below 2^63";
      return false;
    }
    if (!request.score.empty() &&
        request.score.find_first_not_of(" \t\n\r\f\v") == std::string::npos) {
      *error = "the score is empty";
      return false;
    }
    if (!request.score.empty() && request.planning == Planning::kOff) {
      *error = "a score needs planning full or melody";
      return false;
    }
    if (request.plan_only && request.planning == Planning::kOff) {
      *error = "plan_only needs planning full or melody";
      return false;
    }
    if (!ValidateSampling(request.abc, error)) {
      *error = "abc sampling: " + *error;
      return false;
    }
    if (!ValidateSampling(request.semantic, error)) {
      *error = "semantic sampling: " + *error;
      return false;
    }
    return true;
  }

  bool Run(const Yue2Request& request,
           const std::function<bool()>& is_cancelled,
           const std::function<bool(std::string_view, std::uint64_t,
                                    std::uint64_t)>& progress,
           Yue2Result* result, std::string* error) {
    const auto start = std::chrono::steady_clock::now();
    const SongPrompt prompt{request.prompt, request.lyrics, request.planning};
    const std::uint64_t seed = request.seed.value_or(kDefaultSeed);
    result->seed = seed;
    const float guidance =
        request.guidance.value_or(DefaultGuidance(request.planning));
    const int steps = request.steps.value_or(defaults_.ode_steps);
    Sampling semantic = request.semantic;
    if (request.duration_seconds) {
      const auto frames = static_cast<std::uint32_t>(
          std::ceil(*request.duration_seconds * kFrameRate));
      semantic.max_tokens =
          std::clamp<std::uint32_t>(frames, 1, semantic.max_tokens);
      semantic.min_tokens = std::min(semantic.min_tokens, semantic.max_tokens);
    }

    // 1. Plan: a supplied score replaces it; planning off skips it.
    std::vector<std::uint32_t> abc_ids;
    Stage plan;
    std::unique_ptr<hip::KvCache> cache;
    std::vector<float> logits;
    const std::vector<std::uint32_t> plan_prefix =
        PlanPrefix(*tokenizer_, prompt);
    const bool planning =
        request.score.empty() && request.planning != Planning::kOff;
    if (planning) {
      if (plan_prefix.size() + request.abc.max_tokens > kContext) {
        *error = "prompt and planning budget exceed the 24576-token context";
        return false;
      }
      const std::size_t capacity =
          std::min(kContext, plan_prefix.size() + request.abc.max_tokens + 2 +
                                 semantic.max_tokens + 1);
      cache = backbone_->NewCache(capacity);
      backbone_->Append(*cache, plan_prefix, PhaseWindow(Phase::kAbc), &logits);
      if (!Sample(Phase::kAbc, request.abc, seed, false, 1.0F, *cache,
                  std::move(logits), nullptr, {}, is_cancelled, progress, &plan,
                  error))
        return false;
      abc_ids = plan.tokens;
    } else if (!request.score.empty()) {
      abc_ids = tokenizer_->Encode(request.score);
    }
    result->score_format = request.planning == Planning::kOff ? "" : "abc";
    result->score =
        planning ? tokenizer_->Decode(abc_ids) : std::string(request.score);
    if (request.plan_only) {
      result->truncated = plan.truncated;
      result->telemetry_json =
          Telemetry(plan, {}, 0, 0, 0, abc_ids.size(), plan_prefix.size(), seed,
                    Milliseconds(start));
      return true;
    }

    // 2. Semantic codec tokens.
    const std::vector<std::uint32_t> prefix =
        SemanticPrefix(*tokenizer_, prompt, abc_ids);
    if (prefix.size() + semantic.max_tokens > kContext) {
      *error = "prefix and semantic budget exceed the 24576-token context";
      return false;
    }
    const VocabularyWindow window = PhaseWindow(Phase::kSemantic);
    if (cache && cache->length() + 2 == prefix.size() &&
        cache->capacity() >= prefix.size() + semantic.max_tokens + 1) {
      const std::array<std::uint32_t, 2> close{kAbcEnd, kMusicStart};
      backbone_->Append(*cache, close, window, &logits);
    } else {
      cache = backbone_->NewCache(prefix.size() + semantic.max_tokens + 1);
      backbone_->Append(*cache, prefix, window, &logits);
    }
    std::unique_ptr<hip::KvCache> negative;
    std::vector<float> negative_logits;
    if (guidance != 1.0F) {
      const std::vector<std::uint32_t> unconditional =
          NegativePrefix(*tokenizer_, prompt, abc_ids);
      negative =
          backbone_->NewCache(unconditional.size() + semantic.max_tokens);
      backbone_->Append(*negative, unconditional, window, &negative_logits);
    }
    Stage codes;
    if (!Sample(Phase::kSemantic, semantic, seed,
                request.planning == Planning::kOff, guidance, *cache,
                std::move(logits), negative.get(), std::move(negative_logits),
                is_cancelled, progress, &codes, error))
      return false;
    negative.reset();
    if (codes.tokens.empty()) {
      *error = "the model ended the song before any music";
      return false;
    }

    // 3. Acoustic flow matching over every original context chunk.
    const auto acoustic_start = std::chrono::steady_clock::now();
    const std::size_t frames = codes.tokens.size();
    std::vector<float> noise = TorchRandn(frames * kLatentDim, seed);
    for (float& value : noise)
      value = RoundBfloat16(value);
    const auto ranges = ChunkRanges(frames, prefix.size());
    std::vector<float> latents;
    latents.reserve(noise.size());
    for (std::size_t chunk = 0; chunk < ranges.size(); ++chunk) {
      const auto [first, last] = ranges[chunk];
      std::unique_ptr<hip::KvCache> context;
      const std::uint32_t music_end = kMusicEnd;
      if (ranges.size() == 1) {
        backbone_->Append(*cache, {&music_end, 1}, {}, nullptr);
      } else {
        cache.reset();
        std::vector<std::uint32_t> tokens = prefix;
        tokens.insert(tokens.end(), codes.tokens.begin() + first,
                      codes.tokens.begin() + last);
        tokens.push_back(music_end);
        context = backbone_->NewCache(tokens.size());
        backbone_->Append(*context, tokens, {}, nullptr);
      }
      std::vector<float> part;
      const auto total_steps =
          static_cast<std::uint64_t>(steps) * ranges.size();
      const bool solved = backbone_->Synthesize(
          context ? *context : *cache,
          std::span<const float>(noise).subspan(first * kLatentDim,
                                                (last - first) * kLatentDim),
          steps,
          [&](int completed, int) {
            if (is_cancelled && is_cancelled())
              return false;
            return !progress ||
                   progress("acoustic", chunk * steps + completed, total_steps);
          },
          &part, error);
      if (!solved)
        return false;
      latents.insert(latents.end(), part.begin(), part.end());
    }
    cache.reset();
    const double acoustic_ms = Milliseconds(acoustic_start);

    // 4. Waveform.
    const auto decode_start = std::chrono::steady_clock::now();
    std::vector<float> audio;
    if (!vae_->Decode(
            latents,
            [&](int completed, int total) {
              if (is_cancelled && is_cancelled())
                return false;
              return !progress ||
                     progress("decode", static_cast<std::uint64_t>(completed),
                              static_cast<std::uint64_t>(total));
            },
            &audio, error))
      return false;
    for (float& sample : audio)
      sample = std::clamp(sample, -1.0F, 1.0F);
    const double decode_ms = Milliseconds(decode_start);

    result->sample_rate = SampleRate();
    result->channels = 2;
    result->samples = std::move(audio);
    result->truncated = plan.truncated || codes.truncated;
    result->telemetry_json =
        Telemetry(plan, codes, acoustic_ms, decode_ms, frames, abc_ids.size(),
                  prefix.size(), seed, Milliseconds(start));
    return true;
  }

  [[nodiscard]] std::uint32_t SampleRate() const {
    return static_cast<std::uint32_t>(vae_->config().sample_rate);
  }

private:
  bool Sample(Phase phase, const Sampling& sampling, std::uint64_t seed,
              bool legacy, float guidance, hip::KvCache& cache,
              std::vector<float> logits, hip::KvCache* negative,
              std::vector<float> negative_logits,
              const std::function<bool()>& is_cancelled,
              const std::function<bool(std::string_view, std::uint64_t,
                                       std::uint64_t)>& progress,
              Stage* stage, std::string* error) {
    const auto start = std::chrono::steady_clock::now();
    const VocabularyWindow window = PhaseWindow(phase);
    const std::uint32_t end = PhaseEndToken(phase);
    const std::string_view name = phase == Phase::kAbc ? "plan" : "semantic";
    TokenSampler sampler(phase, sampling, seed, legacy);
    bool ended = false;
    for (std::uint32_t step = 0; step < sampling.max_tokens; ++step) {
      if (is_cancelled && is_cancelled()) {
        *error = "cancelled";
        return false;
      }
      const std::uint32_t token = sampler.Next(
          logits,
          negative != nullptr ? std::span<const float>(negative_logits)
                              : std::span<const float>(),
          guidance);
      if (token == end) {
        ended = true;
        break;
      }
      stage->tokens.push_back(token);
      if (progress && !progress(name, stage->tokens.size(), 0)) {
        *error = "cancelled";
        return false;
      }
      backbone_->Append(cache, {&token, 1}, window, &logits);
      if (negative != nullptr)
        backbone_->Append(*negative, {&token, 1}, window, &negative_logits);
    }
    stage->truncated = !ended;
    stage->ms = Milliseconds(start);
    return true;
  }

  static std::string Telemetry(const Stage& plan, const Stage& codes,
                               double acoustic_ms, double decode_ms,
                               std::size_t frames, std::size_t score_tokens,
                               std::size_t prefix_tokens, std::uint64_t seed,
                               double total_ms) {
    json::Value value = json::Value::object();
    value["seed"] = static_cast<long long>(seed);
    value["plan_ms"] = plan.ms;
    value["plan_tokens"] = static_cast<long long>(plan.tokens.size());
    value["plan_truncated"] = plan.truncated;
    value["score_tokens"] = static_cast<long long>(score_tokens);
    value["prefix_tokens"] = static_cast<long long>(prefix_tokens);
    value["semantic_ms"] = codes.ms;
    value["semantic_tokens"] = static_cast<long long>(codes.tokens.size());
    value["semantic_truncated"] = codes.truncated;
    value["acoustic_ms"] = acoustic_ms;
    value["decode_ms"] = decode_ms;
    value["audio_seconds"] = static_cast<double>(frames) / kFrameRate;
    value["total_ms"] = total_ms;
    return value.dump();
  }

  std::unique_ptr<TextTokenizer> tokenizer_;
  std::unique_ptr<hip::Backbone> backbone_;
  std::unique_ptr<hip::VaeDecoder> vae_;
  GenerationDefaults defaults_;
};
#endif

}  // namespace

struct Yue2Service::Impl {
  std::string error;
#if defined(ENGINE_ENABLE_HIP)
  GenerationDefaults defaults;
#endif
#if defined(ENGINE_ENABLE_HIP)
  std::unique_ptr<Yue2Engine> engine;
#endif
};

Yue2Service::Yue2Service(Yue2ServiceOptions options)
    : impl_(std::make_unique<Impl>()) {
#if defined(ENGINE_ENABLE_HIP)
  std::string error;
  const auto paths =
      ResolveModelPaths(options.model_root, options.vae_root, &error);
  if (!paths) {
    impl_->error = error;
    return;
  }
  BackboneConfig config;
  if (!LoadBackboneConfig(paths->model, &config, &impl_->defaults, &error)) {
    impl_->error = error;
    return;
  }
  auto tokenizer = TextTokenizer::Load(paths->model / "qwen.tiktoken", &error);
  if (!tokenizer) {
    impl_->error = error;
    return;
  }
  auto vae = hip::VaeDecoder::Create(paths->vae, &error);
  if (!vae) {
    impl_->error = error;
    return;
  }
  auto backbone = hip::Backbone::Create(paths->model, config, &error);
  if (!backbone) {
    impl_->error = error;
    return;
  }
  impl_->engine =
      std::make_unique<Yue2Engine>(std::move(tokenizer), std::move(backbone),
                                   std::move(vae), impl_->defaults);
#else
  (void)options;
  impl_->error = "YuE2 requires a HIP build";
#endif
}

Yue2Service::~Yue2Service() = default;

bool Yue2Service::ready() const noexcept {
  return impl_ && impl_->error.empty();
}

const std::string& Yue2Service::initialization_error() const noexcept {
  static const std::string kEmpty;
  return impl_ ? impl_->error : kEmpty;
}

std::string Yue2Service::model_id() const {
  return "YuE2-3B";
}

models::yue2::GenerationDefaults Yue2Service::generation_defaults() const {
#if defined(ENGINE_ENABLE_HIP)
  return impl_->defaults;
#else
  return {};
#endif
}

std::uint32_t Yue2Service::sample_rate() const {
#if defined(ENGINE_ENABLE_HIP)
  return impl_->engine ? impl_->engine->SampleRate() : 0;
#else
  return 0;
#endif
}

bool Yue2Service::Generate(
    const Yue2Request& request, const std::function<bool()>& is_cancelled,
    const std::function<bool(std::string_view, std::uint64_t, std::uint64_t)>&
        progress,
    Yue2Result* result, std::string* error) {
#if defined(ENGINE_ENABLE_HIP)
  if (!ready() || !result) {
    if (error)
      *error = initialization_error().empty() ? "YuE2 is not ready"
                                              : initialization_error();
    return false;
  }
  if (!impl_->engine->Validate(request, error))
    return false;
  Yue2Request effective = request;
  // The request carries its own sampling overrides; fill unset fields from
  // the model's generation defaults only when the caller left the defaults.
  bool ok = false;
  try {
    ok = impl_->engine->Run(effective, is_cancelled, progress, result, error);
  } catch (const std::exception& exception) {
    if (error)
      *error = exception.what();
    return false;
  }
  return ok;
#else
  (void)request;
  (void)is_cancelled;
  (void)progress;
  (void)result;
  if (error)
    *error = "YuE2 requires a HIP build";
  return false;
#endif
}

}  // namespace mbufo::server
