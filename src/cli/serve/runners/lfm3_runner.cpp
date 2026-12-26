#include "src/cli/serve/inference_backend.hpp"
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"

#include <algorithm>
#include <cctype>
#include <limits>
#include <ranges>
#include <stdexcept>
#include <utility>

#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/json.hpp"
#include "src/core/reasoning.hpp"
#include "src/core/sampling.hpp"
#include "src/models/lfm3/engine.hpp"
#include "src/models/lfm3/engine_adapter.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/tokenizer.hpp"
#include "src/models/qwen/vision/prompt.hpp"

namespace mbufo::server {
namespace {
#if defined(ENGINE_ENABLE_HIP)
constexpr std::string_view kLfm3StateAbi = "lfm3-gfx1151-state-v1";

using Lfm3Model = models::lfm3::Model;
using Lfm3Session = models::lfm3::Session;

std::vector<std::int32_t> Lfm3EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("LFM3 token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

bool Lfm3EnableThinking(const ChatRequest& request) noexcept {
  if (request.reasoning.enabled.has_value()) {
    return *request.reasoning.enabled;
  }
  if (request.reasoning.effort.has_value()) {
    return *request.reasoning.effort != ReasoningEffort::kMinimal;
  }
  return true;
}

std::string Lfm3RenderValue(const tokenization::ChatMessage::ToolArgument& arg) {
  if (arg.is_string) {
    return arg.value;
  }
  return arg.value;
}

std::string Lfm3RenderToolCalls(
    const tokenization::ChatMessage& message) {
  std::string out;
  for (std::size_t i = 0; i < message.tool_calls.size(); ++i) {
    if (i != 0) out += "\n\n";
    const auto& call = message.tool_calls[i];
    out += "<tool_call>\n<function=" + call.name + ">\n";
    for (const auto& arg : call.arguments) {
      out += "<parameter=" + arg.name + ">\n" +
             Lfm3RenderValue(arg) + "\n</parameter>\n";
    }
    out += "</function>\n</tool_call>";
  }
  return out;
}

// Official LFM3-VL chat template (chat_template.jinja), reduced to the
// fields mbufo's ChatMessage carries. BOS is <|startoftext|>; tokenization
// adds it through the tokenizer options in RenderAndTokenize below.
std::string Lfm3RenderPrompt(const ChatRequest& request) {
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  const auto& messages = request.messages;
  if (messages.empty()) return {};

  std::size_t body_begin = 0;
  std::string system_prompt;
  if (messages.front().role == tokenization::ChatRole::kSystem ||
      messages.front().role == tokenization::ChatRole::kDeveloper) {
    system_prompt = messages.front().content +
                    messages.front().framing_suffix;
    body_begin = 1;
  }
  if (!tools.empty()) {
    std::string lines;
    for (const auto& tool : tools) {
      json::Value def = json::Value::object();
      def["name"] = tool.name;
      if (!tool.description.empty()) def["description"] = tool.description;
      if (!tool.parameters_json.empty()) {
        try {
          def["parameters"] = json::parse(tool.parameters_json);
        } catch (const std::exception&) {
          def["parameters"] = json::Value::object();
        }
      }
      if (!lines.empty()) lines += "\n";
      lines += def.dump();
    }
    if (!system_prompt.empty()) system_prompt += "\n\n";
    system_prompt += "<tools>\n" + lines + "\n</tools>";
    system_prompt +=
        "\n\nTo call a tool, respond with "
        "<tool_call>\n<function=tool_name>\n<parameter=argument_name>"
        "value</parameter>\n</function>\n</tool_call>";
  }

  std::string out;
  if (!system_prompt.empty()) {
    out += tokenization::kImStart;
    out += "system\n";
    out += system_prompt;
    out += tokenization::kImEnd;
    out += "\n";
  }

  // Image parts are expanded later; here keep a single placeholder token
  // text. PreparePrompt replaces each occurrence with the real features.
  const auto append_content = [&](const tokenization::ChatMessage& message) {
    if (message.images.empty()) {
      return message.content;
    }
    std::string rendered;
    std::size_t cursor = 0;
    for (const auto& image : message.images) {
      rendered.append(message.content.substr(cursor, image.offset - cursor));
      rendered += tokenization::kVisionStart;
      rendered += "<|image|>";
      rendered += tokenization::kVisionEnd;
      cursor = image.offset;
    }
    rendered.append(message.content.substr(cursor));
    return rendered;
  };

  const bool preserve_thinking =
      request.reasoning.enabled.has_value() && !*request.reasoning.enabled;
  std::int32_t last_user_index = -1;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    if (messages[i].role == tokenization::ChatRole::kUser) {
      last_user_index = static_cast<std::int32_t>(i);
    }
  }

  for (std::size_t i = body_begin; i < messages.size(); ++i) {
    const auto& message = messages[i];
    const auto role = tokenization::ToString(message.role);
    out += tokenization::kImStart;
    out += role;
    out += "\n";
    if (message.role == tokenization::ChatRole::kAssistant) {
      const bool keep_thinking =
          preserve_thinking ||
          static_cast<std::int32_t>(i) > last_user_index;
      std::string content = append_content(message);
      if (!message.thought.empty() && keep_thinking) {
        out += "<think>" + message.thought + "</think>";
      } else if (keep_thinking &&
                 content.find("</think>") == std::string::npos) {
        out += "<think></think>";
      }
      if (!keep_thinking) {
        if (const auto pos = content.find("</think>");
            pos != std::string::npos) {
          content = content.substr(pos + 9);
          const auto begin = content.find_first_not_of(" \t\r\n");
          content = begin == std::string::npos
                        ? std::string{}
                        : content.substr(begin);
          const auto end = content.find_last_not_of(" \t\r\n");
          content = end == std::string::npos ? std::string{} : content.substr(0, end + 1);
        }
        out += "<think></think>";
      }
      out += content;
      if (!message.tool_calls.empty()) {
        out += Lfm3RenderToolCalls(message);
      }
    } else if (message.role == tokenization::ChatRole::kTool) {
      out += "<tool_response>\n" + append_content(message) +
             "\n</tool_response>";
    } else {
      out += append_content(message);
    }
    out += tokenization::kImEnd;
    out += "\n";
  }

  out += tokenization::kImStart;
  out += "assistant\n";
  out += Lfm3EnableThinking(request) ? "<think>" : "<think></think>";
  return out;
}

class Lfm3TextRunnerState final : public TextRunnerState {
 public:
  explicit Lfm3TextRunnerState(const std::shared_ptr<Lfm3Model>& model) {
    std::string error;
    session_ = model->CreateSession(&error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create LFM3 session: " + error);
    }
  }
  void SetCancellationCheck(const CancellationCheck&) override {}
  void Invalidate() noexcept override { position_ = 0; }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {};
  }
  [[nodiscard]] Lfm3Session& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

 private:
  std::unique_ptr<Lfm3Session> session_;
  std::size_t position_{0};
};

class Lfm3TextRunnerSnapshot final : public TextRunnerSnapshot {
 public:
  Lfm3TextRunnerSnapshot(std::shared_ptr<Lfm3Model> model,
                         std::unique_ptr<models::lfm3::SessionSnapshot> snapshot,
                         std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}
  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return snapshot == nullptr ? 0 : snapshot->SizeBytes();
  }
  std::shared_ptr<Lfm3Model> model;
  std::unique_ptr<models::lfm3::SessionSnapshot> snapshot;
  std::size_t position;
};

Lfm3TextRunnerState& RequireLfm3State(TextRunnerState& state) {
  auto* lfm3 = dynamic_cast<Lfm3TextRunnerState*>(&state);
  if (lfm3 == nullptr) {
    throw std::logic_error("text runner state is not LFM3");
  }
  return *lfm3;
}

const Lfm3TextRunnerState& RequireLfm3State(const TextRunnerState& state) {
  const auto* lfm3 = dynamic_cast<const Lfm3TextRunnerState*>(&state);
  if (lfm3 == nullptr) {
    throw std::logic_error("text runner state is not LFM3");
  }
  return *lfm3;
}

struct Lfm3ImageContext final : TextPromptContext {
  std::vector<float> features;
  std::vector<std::uint32_t> positions;
};

class Lfm3TextRunner final : public HipTextModelRunner,
                             public ISnapshotCapable {
 public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  MBUFO_RUNNER_SERIAL_DECODE_BATCH();
  MBUFO_RUNNER_SERIAL_ADVANCE_BATCH();
  MBUFO_RUNNER_NO_MIXED_BATCH();

  Lfm3TextRunner(std::shared_ptr<Lfm3Model> model, std::uint32_t max_context)
      : model_(std::move(model)), max_context_(max_context) {}

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kLfm3StateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = false,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 0,
                .prefix_reuse = true,
                .mixed_prefill_decode = false,
            },
        .persistence = std::nullopt,
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    return {
        .resident_weights_bytes = model_->ResidentBytes(),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = HostSnapshotCeilingBytes(),
        .requires_device_runtime_lock = true,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->VocabSize();
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(), [this](std::uint32_t id) {
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), model_->IsStopToken(id)};
        });
  }

  // Native calls use the <tool_call><function=name><parameter=k> envelope
  // (see Lfm3RenderToolCalls), i.e. the Qwen dialect's XML form.
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return mbufo::models::lfm3::DecodeKernel();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kQwen;
  }

  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kLfm3);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {"</think>"}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::lfm3::DescribeAttentionGeometry(*model_),
        models::lfm3::DescribeAttentionKernels(),
        models::lfm3::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "lfm3";
    d.moe = false;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    d.continuation = {
        ContinuationFeature::Yes(), ContinuationFeature::Yes(),
        ContinuationFeature::No("runner-level snapshot only; no cache::Adapter")};
    return d;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    for (const std::int32_t id : model_->Tokenize(text, /*add_bos=*/true)) {
      tokens.push_back(static_cast<TextRunnerToken>(id));
    }
    return tokens;
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    const std::string prompt = Lfm3RenderPrompt(request);
    if (prompt.empty()) return std::nullopt;
    std::vector<TextRunnerToken> tokens;
    for (const std::int32_t id : model_->Tokenize(prompt, /*add_bos=*/true)) {
      tokens.push_back(static_cast<TextRunnerToken>(id));
    }
    return tokens;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    const bool has_images = std::ranges::any_of(
        request.messages, [](const auto& m) { return !m.images.empty(); });
    auto tokens = RenderAndTokenize(request);
    if (!tokens.has_value()) return std::nullopt;
    if (!has_images) return TextPreparedPrompt{*tokens, {}, 0};
    if (!model_->HasVision()) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj BF16 sidecar");
    }
    const auto vision_start =
        model_->tokenizer().FindSpecialToken(tokenization::kVisionStart);
    const auto vision_end =
        model_->tokenizer().FindSpecialToken(tokenization::kVisionEnd);
    const auto image_token =
        model_->tokenizer().FindSpecialToken("<|image|>");
    if (!vision_start || !vision_end || !image_token) {
      throw std::runtime_error("missing LFM3 vision framing tokens");
    }

    auto prepared = std::vector<TextRunnerToken>{};
    prepared.reserve(tokens->size());
    auto ctx = std::make_shared<Lfm3ImageContext>();
    std::size_t scan = 0;
    for (const auto& msg : request.messages) {
      for (const auto& image : msg.images) {
        while (scan < tokens->size() &&
               (*tokens)[scan] != static_cast<TextRunnerToken>(*vision_start)) {
          prepared.push_back((*tokens)[scan++]);
        }
        if (scan + 2 >= tokens->size() ||
            (*tokens)[scan + 1] != static_cast<TextRunnerToken>(*image_token) ||
            (*tokens)[scan + 2] != static_cast<TextRunnerToken>(*vision_end)) {
          throw std::runtime_error("LFM3 vision placeholder mismatch");
        }
        const core::Image decoded = core::DecodeImage(*image.bytes);
        const core::Image resized = models::qwen::vision::ResizeImage(decoded);
        models::lfm3::VisionEncoder::Result encoded;
        std::string error;
        if (!model_->EncodeImage(resized, &encoded, &error)) {
          throw std::runtime_error("LFM3 vision encode failed: " + error);
        }
        // Sequence is <vision_start> [image × N] <vision_end>: every image
        // slot (the placeholder is slot 0) is feature-injected, and
        // <vision_end> follows the whole run.
        const std::uint32_t offset =
            static_cast<std::uint32_t>(prepared.size() + 1);
        prepared.push_back((*tokens)[scan++]);      // <vision_start>
        prepared.push_back((*tokens)[scan++]);      // <|image|> slot 0
        for (std::uint32_t i = 0; i < encoded.Tokens(); ++i) {
          ctx->positions.push_back(offset + i);
        }
        ctx->features.insert(ctx->features.end(), encoded.features.begin(),
                             encoded.features.end());
        for (std::uint32_t i = 1; i < encoded.Tokens(); ++i) {
          prepared.push_back(static_cast<TextRunnerToken>(*image_token));
        }
        prepared.push_back((*tokens)[scan++]);      // <vision_end>
      }
    }
    while (scan < tokens->size()) prepared.push_back((*tokens)[scan++]);
    return TextPreparedPrompt{std::move(prepared), std::move(ctx), 0};
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    const bool has_images = std::ranges::any_of(
        request.messages, [](const auto& m) { return !m.images.empty(); });
    if (!has_images) {
      return TextModelRunner::CountPromptTokens(request);
    }
    // Exact expansion needs the encoder grid; approximate with the base
    // prompt so admission does not encode twice. PreparePrompt revalidates
    // against max_context during Prefill.
    auto tokens = RenderAndTokenize(request);
    if (!tokens) return std::nullopt;
    return tokens->size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& st = RequireLfm3State(state);
    if (!context) {
      st.session().SetImageFeatures({}, {});
      return;
    }
    const auto* ic = dynamic_cast<const Lfm3ImageContext*>(context.get());
    if (ic == nullptr) {
      throw std::invalid_argument("invalid LFM3 prompt context");
    }
    st.session().SetImageFeatures(ic->features, ic->positions);
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return Lfm3EnableThinking(request)
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    const auto ids = Lfm3EngineTokens(tokens);
    return model_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<Lfm3TextRunnerState>(model_);
  }

  [[nodiscard]] bool IsTurnStopToken(std::int32_t token) const noexcept {
    return model_->IsStopToken(token);
  }

  [[nodiscard]] std::string DecodeToken(std::int32_t token) const {
    return model_->Decode(std::span<const std::int32_t>(&token, 1));
  }

  // Concurrent prompts: per-lane Prefill in one call (PrefillLanesViaPrefill); parity, interface wired.
  [[nodiscard]] bool PrefillChunks(
      std::span<TextRunnerPrefillLane> lanes) const override {
    return PrefillLanesViaPrefill(lanes);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& lfm3 = RequireLfm3State(state);
    if (offset != lfm3.position()) {
      throw std::logic_error(
          "LFM3 prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("LFM3 prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const std::size_t next_position = offset + consumed;
    if (next_position > max_context_) {
      throw std::runtime_error("LFM3 prompt exceeds the served context");
    }
    // Extensions must not split the image run: Sync's image injection is
    // addressed by absolute position, so forwarding only to
    // next_position is exact for every boundary.
    const std::size_t computed_from =
        offset == 0 ? 0 : lfm3.session().Length();
    if (next_position > computed_from) {
      const auto prefix_tokens = prompt.first(next_position);
      const auto prefix = Lfm3EngineTokens(prefix_tokens);
      std::string error;
      if (!lfm3.session().Sync(prefix, &error)) {
        lfm3.set_position(0);
        throw std::runtime_error("LFM3 prefill failed: " + error);
      }
    }
    lfm3.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& lfm3 = RequireLfm3State(state);
    if (lfm3.position() >= max_context_) return {.stop = true, .piece = {}};
    const auto logits = lfm3.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("LFM3 token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto logprobs = sampling::CollectLogprobs(
        logits, static_cast<sampling::TokenId>(token), sampler.config().logprobs);
    if (lfm3.stop_at_eos() && IsTurnStopToken(token)) {
      return {
          .stop = true,
          .token = static_cast<TextRunnerToken>(token),
          .piece = {},
          .logprobs = std::move(logprobs),
      };
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = DecodeToken(token),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("LFM3 token ID exceeds engine range");
    }
    auto& lfm3 = RequireLfm3State(state);
    std::string error;
    if (!lfm3.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("LFM3 decode failed: " + error);
    }
    lfm3.set_position(lfm3.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    const auto& lfm3 = RequireLfm3State(state);
    return std::min<std::size_t>(lfm3.position(), lfm3.session().Length());
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& lfm3 = RequireLfm3State(state);
    const std::size_t bytes = lfm3.session().SnapshotPayloadBytes();
    if (bytes == 0) throw std::runtime_error("LFM3 snapshot has no computed state");
    return bytes;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& lfm3 = RequireLfm3State(state);
    if (CheckpointPosition(state) != lfm3.session().Length()) {
      throw std::logic_error(
          "LFM3 snapshot position does not match the computed KV length");
    }
    std::string error;
    auto snapshot = lfm3.session().SaveSnapshot(&error);
    if (snapshot == nullptr) {
      throw std::runtime_error("LFM3 snapshot failed: " + error);
    }
    return std::make_unique<Lfm3TextRunnerSnapshot>(
        model_, std::move(snapshot), lfm3.session().Length());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* lfm3_snapshot =
        dynamic_cast<const Lfm3TextRunnerSnapshot*>(&snapshot);
    if (lfm3_snapshot == nullptr || lfm3_snapshot->model.get() != model_.get() ||
        lfm3_snapshot->snapshot == nullptr) {
      throw std::invalid_argument("LFM3 snapshot does not belong to this model");
    }
    auto& restored = RequireLfm3State(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(*lfm3_snapshot->snapshot, &error)) {
      restored.set_position(0);
      throw std::runtime_error("LFM3 snapshot restore failed: " + error);
    }
    restored.set_position(lfm3_snapshot->position);
  }

 private:
  std::shared_ptr<Lfm3Model> model_;
  std::uint32_t max_context_{0};
};

}  // namespace

std::shared_ptr<TextModelRunner> MakeLfm3Runner(
    std::shared_ptr<models::lfm3::Model> model, std::uint32_t max_context) {
  return std::make_shared<Lfm3TextRunner>(std::move(model), max_context);
}

#endif
}  // namespace mbufo::server
