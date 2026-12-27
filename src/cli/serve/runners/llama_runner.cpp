#if !defined(_WIN32)
#include <unistd.h>
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#endif

#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#if defined(__GLIBC__)
#include <malloc.h>
#endif

#include <algorithm>
#include <cstdio>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>

#include "src/cli/serve/component_text_cache.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/npu_warmup.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/json.hpp"
#include "src/core/pooling_norm.hpp"
#include "src/core/sampling.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/vision/image_cache.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include "src/cli/serve/encoder_runner.hpp"
#include "src/core/compute/npu/npu_lane.hpp"
#include "src/core/compute/npu/npu_scheduler.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/core/hip/committed_backing.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/speculative/speculative_verifier.hpp"
#include "src/models/bge_m3/engine.hpp"
#include "src/models/bge_reranker/engine.hpp"
#include "src/models/deepseek_v4_flash/dspark_sampler.hpp"
#include "src/models/deepseek_v4_flash/engine.hpp"
#include "src/models/deepseek_v4_flash/engine_adapter.hpp"
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/gemma4/engine_adapter.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/gptoss/engine_adapter.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/laguna/engine.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/llama/engine_adapter.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/engine_adapter.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/engine_adapter.hpp"
#include "src/models/qwen_reranker/engine.hpp"
#ifdef MBUFO_ENABLE_NPU
#include "src/core/compute/npu/npu_graph_models.hpp"
#endif
#endif

// Process-wide NPU scheduler shared by every dual-capable encoder model.
// Lazy singleton: created on first NPU-targeted load, never at boot.
namespace mbufo::server {
namespace {
#if defined(ENGINE_ENABLE_HIP)
constexpr std::string_view kLlamaStateAbi = "llama-gfx1151-state-v1";

using LlamaModel = models::llama::Model;
using LlamaSession = models::llama::Session;

std::vector<std::int32_t> LlamaEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Llama token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

std::string LlamaToolDefs(std::span<const tokenization::ChatTool> tools) {
  // Compact by necessity: the Llama prefill kernels fault past ~130 prompt
  // tokens on q8 (~90 on f16; pre-existing engine limit, prompt path
  // included). Name+parameters only; descriptions and wrappers are dropped.
  std::string out;
  for (const auto& tool : tools) {
    out += "{\"name\": " + json::Value(tool.name).dump();
    const json::Value params = tool.parameters_json.empty()
                                   ? json::Value::object()
                                   : json::parse(tool.parameters_json);
    out += ", \"parameters\": " + params.dump() + "}\n";
  }
  return out;
}

std::string LlamaArgsJson(
    std::span<const tokenization::ChatMessage::ToolArgument> args) {
  json::Value object = json::Value::object();
  for (const auto& arg : args) {
    if (arg.is_string) {
      object[arg.name] = arg.value;
    } else {
      try {
        object[arg.name] = json::parse(arg.value);
      } catch (const std::exception&) {
        object[arg.name] = arg.value;
      }
    }
  }
  return object.dump();
}

std::string LlamaRenderPrompt(const ChatRequest& request) {
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  const auto& messages = request.messages;
  std::string system_text;
  std::size_t body_begin = 0;
  if (!messages.empty() &&
      (messages.front().role == tokenization::ChatRole::kSystem ||
       messages.front().role == tokenization::ChatRole::kDeveloper)) {
    system_text = messages.front().content + messages.front().framing_suffix;
    body_begin = 1;
  }
  std::string out = "<|begin_of_text|>";
  // No system block without system text: the tools ride in the first user
  // message, and an Environment: ipython line without builtin tools pulls
  // the model into the ipython turn-taking mode by mistake.
  if (!system_text.empty()) {
    out += "<|start_header_id|>system<|end_header_id|>\n\n";
    out += system_text;
    out += "<|eot_id|>";
  }
  bool tools_prepended = tools.empty();
  for (std::size_t i = body_begin; i < messages.size(); ++i) {
    const auto& message = messages[i];
    if (message.role == tokenization::ChatRole::kTool) {
      out += "<|start_header_id|>ipython<|end_header_id|>\n\n";
      out += message.content;
      out += "<|eot_id|>";
      continue;
    }
    if (message.role == tokenization::ChatRole::kAssistant) {
      out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
      if (!message.tool_calls.empty()) {
        // Canonical custom-tool history: the JSON call only.
        bool first_call = true;
        for (const auto& call : message.tool_calls) {
          if (!first_call)
            out += "\n";
          first_call = false;
          out += "{\"name\": " + json::Value(call.name).dump();
          out += ", \"parameters\": " + LlamaArgsJson(call.arguments) + "}";
        }
      } else {
        if (!message.thought.empty()) {
          out += message.thought;
        }
        out += message.content;
      }
      out += "<|eot_id|>";
      continue;
    }
    out += "<|start_header_id|>user<|end_header_id|>\n\n";
    if (!tools_prepended) {
      tools_prepended = true;
      out +=
          "Given these functions, answer with a JSON call "
          "{\"name\": NAME, \"parameters\": ARGS}:\n";
      out += LlamaToolDefs(tools);
      out += "\n";
    }
    out += message.content;
    out += "<|eot_id|>";
  }
  if (!tools_prepended) {
    // No user turn carries the tool block; attach it before generation.
    out += "<|start_header_id|>user<|end_header_id|>\n\n";
    out +=
        "Given these functions, answer with a JSON call "
        "{\"name\": NAME, \"parameters\": ARGS}:\n";
    out += LlamaToolDefs(tools);
    out += "<|eot_id|>";
  }
  out += "<|start_header_id|>assistant<|end_header_id|>\n\n";
  return out;
}

bool LagunaEnableThinking(const ChatRequest& request) noexcept {
  if (request.reasoning.enabled.has_value()) {
    return *request.reasoning.enabled;
  }
  if (request.reasoning.effort.has_value()) {
    return *request.reasoning.effort != ReasoningEffort::kMinimal;
  }
  return false;
}

class LlamaTextRunnerState final : public TextRunnerState {
public:
  explicit LlamaTextRunnerState(const std::shared_ptr<LlamaModel>& model) {
    std::string error;
    session_ = model->CreateSession(&error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Llama session: " + error);
    }
  }

  void SetCancellationCheck(const CancellationCheck&) override {}
  void Invalidate() noexcept override { position_ = 0; }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {};
  }

  [[nodiscard]] LlamaSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<LlamaSession> session_;
  std::size_t position_{0};
};

class LlamaTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  LlamaTextRunnerSnapshot(
      std::shared_ptr<LlamaModel> model,
      std::unique_ptr<models::llama::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return snapshot == nullptr ? 0 : snapshot->SizeBytes();
  }

  std::shared_ptr<LlamaModel> model;
  std::unique_ptr<models::llama::SessionSnapshot> snapshot;
  std::size_t position;
};

LlamaTextRunnerState& RequireLlamaState(TextRunnerState& state) {
  auto* llama = dynamic_cast<LlamaTextRunnerState*>(&state);
  if (llama == nullptr) {
    throw std::logic_error("text runner state is not Llama");
  }
  return *llama;
}

const LlamaTextRunnerState& RequireLlamaState(const TextRunnerState& state) {
  const auto* llama = dynamic_cast<const LlamaTextRunnerState*>(&state);
  if (llama == nullptr) {
    throw std::logic_error("text runner state is not Llama");
  }
  return *llama;
}

class LlamaTextRunner final : public HipTextModelRunner,
                              public ISnapshotCapable {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  // Batch execution capabilities exposed via B interfaces: serial DecodeBatch
  // (no speculative decode); native BatchedAdvanceOps, JointPrefillOps, and
  // MixedBatchOps for Q8_0 weights (returning serial / kRefused otherwise).
  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return model_->PackedLanesExact() ? &mixed_batch_ : nullptr;
  }
  [[nodiscard]] const JointPrefillCapable* JointPrefillOps()
      const noexcept override {
    return &joint_prefill_;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return model_->PackedLanesExact() ? &batched_advance_ : nullptr;
  }
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return core::compute::flash_sink::FlashSinkDecodeKernelSingleton();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kLlama;
  }

  LlamaTextRunner(std::shared_ptr<LlamaModel> model, std::uint32_t max_context)
      : model_(std::move(model)), max_context_(max_context) {
    // A turn ends at <|eot_id|>; the terminal <|end_of_text|> is covered by
    // the engine stop tokens.
    for (const char* marker : {"<|eot_id|>"}) {
      if (const auto id = model_->tokenizer().FindSpecialToken(marker)) {
        turn_stops_.push_back(static_cast<std::int32_t>(*id));
      }
    }
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kLlamaStateAbi),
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
                .mixed_prefill_decode = model_->PackedLanesExact(),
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
    std::vector<TextExecutionPlan> plans{
        {.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
    for (std::size_t width = 2; width <= 8; ++width) {
      plans.push_back(
          {.kind = TextExecutionPlanKind::kBatched, .physical_width = width});
    }
    return plans;
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(), [this](std::uint32_t id) {
          const std::int32_t token = static_cast<std::int32_t>(id);
          const std::int32_t unit[1] = {token};
          return sampling::ConstraintVocabulary::Piece{
              model_->Decode(std::span<const std::int32_t>(unit, 1)),
              model_->IsStopToken(token)};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->VocabSize();
  }

  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kLlama);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"", "", {}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::llama::DescribeAttentionGeometry(*model_),
        models::llama::DescribeAttentionKernels(),
        models::llama::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "llama";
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
    const std::string prompt = LlamaRenderPrompt(request);
    if (prompt.empty())
      return std::nullopt;
    std::vector<TextRunnerToken> tokens;
    for (const std::int32_t id : model_->Tokenize(prompt, /*add_bos=*/false)) {
      tokens.push_back(static_cast<TextRunnerToken>(id));
    }
    return tokens;
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest&) const override {
    return TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    const auto ids = LlamaEngineTokens(tokens);
    return model_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<LlamaTextRunnerState>(model_);
  }

  [[nodiscard]] bool IsTurnStopToken(std::int32_t token) const noexcept {
    if (model_->IsStopToken(token))
      return true;
    return std::ranges::find(turn_stops_, token) != turn_stops_.end();
  }

  [[nodiscard]] std::string DecodeToken(std::int32_t token) const {
    return model_->Decode(std::span<const std::int32_t>(&token, 1));
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& llama = RequireLlamaState(state);
    if (offset != llama.position()) {
      throw std::logic_error(
          "Llama prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Llama prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const std::size_t next_position = offset + consumed;
    if (next_position > max_context_) {
      throw std::runtime_error("Llama prompt exceeds the served context");
    }
    // Incremental on a canonical grid: the engine forwards only up to the last
    // grid boundary at or before the consumed position (everything once the
    // prompt is complete) and keeps the rest pending, so the forwarded pieces
    // never depend on the scheduler's budget slicing (a piece's arithmetic
    // depends on its row count).
    const std::size_t computed_from =
        offset == 0 ? 0 : llama.session().Length();
    const std::size_t computed_to = std::max(
        computed_from,
        std::size_t{LlamaSession::PrefillTarget(next_position, prompt.size())});
    if (computed_to > computed_from) {
      const auto prefix = LlamaEngineTokens(prompt.first(computed_to));
      std::string error;
      if (!llama.session().Extend(prefix, computed_from, &error)) {
        llama.set_position(0);
        throw std::runtime_error("Llama prefill failed: " + error);
      }
    }
    llama.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  // Concurrently admitted prompts: every lane that completes a canonical-grid
  // piece in this call joins one layer-synchronous pass
  // (LlamaSession::PrefillBatch); lanes with nothing to compute only advance
  // their position.
  struct JointPrefillImpl final : public JointPrefillCapable {
    const LlamaTextRunner* owner;
    explicit JointPrefillImpl(const LlamaTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus PrefillChunks(
        std::span<TextRunnerPrefillLane> lanes) const override {
      if (lanes.size() < 2)
        return BatchExecStatus::kRefused;
      struct Plan {
        std::size_t lane, consumed, from, to;
      };
      std::vector<Plan> plans;
      std::size_t rows = 0;
      const std::size_t cap = LlamaSession::PrefillBatchRows();
      std::size_t computing = 0;
      for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto& lane = lanes[i];
        auto& llama = RequireLlamaState(lane.state.get());
        if (lane.offset != llama.position() ||
            lane.offset >= lane.prompt.size() || lane.max_input_tokens == 0)
          continue;
        const std::size_t consumed =
            std::min(lane.max_input_tokens, lane.prompt.size() - lane.offset);
        const std::size_t next = lane.offset + consumed;
        if (next > owner->max_context_)
          continue;
        const std::size_t from =
            lane.offset == 0 ? 0 : llama.session().Length();
        const std::size_t to = std::max(
            from,
            std::size_t{LlamaSession::PrefillTarget(next, lane.prompt.size())});
        if (to > from) {
          if (rows + (to - from) > cap)
            continue;
          rows += to - from;
          ++computing;
        }
        plans.push_back({i, consumed, from, to});
      }
      if (computing < 2)
        return BatchExecStatus::kRefused;
      std::vector<std::vector<std::int32_t>> prefixes;
      prefixes.reserve(plans.size());
      std::vector<LlamaSession::ChunkItem> chunks;
      for (const auto& plan : plans) {
        if (plan.to <= plan.from)
          continue;
        auto& lane = lanes[plan.lane];
        prefixes.push_back(LlamaEngineTokens(lane.prompt.first(plan.to)));
        chunks.push_back({&RequireLlamaState(lane.state.get()).session(),
                          std::span<const std::int32_t>(prefixes.back()),
                          plan.from});
      }
      std::string error;
      const auto status = LlamaSession::PrefillBatch(chunks, &error);
      if (status != BatchExecStatus::kExecuted) {
        if (status == BatchExecStatus::kRefused)
          return BatchExecStatus::kRefused;
        for (const auto& plan : plans)
          RequireLlamaState(lanes[plan.lane].state.get()).set_position(0);
        throw std::runtime_error("Llama multi-prefill failed: " + error);
      }
      for (const auto& plan : plans) {
        auto& lane = lanes[plan.lane];
        const std::size_t next = lane.offset + plan.consumed;
        RequireLlamaState(lane.state.get()).set_position(next);
        lane.step = {.consumed_tokens = plan.consumed,
                     .decode_ready = next == lane.prompt.size()};
        lane.ran = true;
      }
      return BatchExecStatus::kExecuted;
    }
  };

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& llama = RequireLlamaState(state);
    if (llama.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = llama.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("Llama token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto logprobs = sampling::CollectLogprobs(logits, static_cast<sampling::TokenId>(token), sampler.config().logprobs);
    if (llama.stop_at_eos() && IsTurnStopToken(token)) {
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
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Llama token ID exceeds engine range");
    }
    auto& llama = RequireLlamaState(state);
    std::string error;
    if (!llama.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("Llama decode failed: " + error);
    }
    llama.set_position(llama.position() + 1);
  }

  // Plain-token advance for every lane through packed layer-synchronous engine
  // passes of up to 8 lanes (one weight read for the projections of all lanes;
  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const LlamaTextRunner* owner;
    explicit BatchedAdvanceImpl(const LlamaTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      constexpr std::size_t kLanes = LlamaSession::kMaxLanes;
      if (advances.size() < 2 || !owner->model_->PackedLanesExact()) {
        return BatchExecStatus::kRefused;
      }
      for (std::size_t base = 0; base < advances.size(); base += kLanes) {
        const auto group =
            advances.subspan(base, std::min(kLanes, advances.size() - base));
        const auto status = owner->AdvanceGroup(group);
        if (status == BatchExecStatus::kRefused) {
          if (base == 0) return BatchExecStatus::kRefused;
          for (const auto& a : group) {
            try {
              owner->Advance(a.state.get(), a.token);
            } catch (...) {
              if (a.failure == nullptr) throw;
              *a.failure = std::current_exception();
            }
          }
        }
      }
      return BatchExecStatus::kExecuted;
    }
  };

  struct MixedBatchImpl final : public MixedBatchCapable {
    const LlamaTextRunner* owner;
    explicit MixedBatchImpl(const LlamaTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      auto& chunk_state = RequireLlamaState(prefill_state);
      if (advances.empty() || advances.size() > LlamaSession::kMaxLanes ||
          advance_failures.size() != advances.size() ||
          offset != chunk_state.position() || offset >= prompt.size() ||
          max_input_tokens == 0 || !owner->model_->PackedLanesExact()) {
        return BatchExecStatus::kRefused;
      }
      const std::size_t consumed =
          std::min(max_input_tokens, prompt.size() - offset);
      const std::size_t next_position = offset + consumed;
      if (next_position > owner->max_context_)
        return BatchExecStatus::kRefused;
      std::vector<LlamaSession::LaneItem> items;
      items.reserve(advances.size());
      for (std::size_t i = 0; i < advances.size(); ++i) {
        if (advances[i].token > static_cast<TextRunnerToken>(
                                    std::numeric_limits<std::int32_t>::max())) {
          return BatchExecStatus::kRefused;
        }
        auto* lane = &RequireLlamaState(advances[i].state.get());
        if (lane == &chunk_state)
          return BatchExecStatus::kRefused;
        if (lane->position() + 1 > owner->max_context_)
          return BatchExecStatus::kRefused;
        items.push_back(
            {&lane->session(), static_cast<std::int32_t>(advances[i].token)});
      }
      const std::size_t computed_from =
          offset == 0 ? 0 : chunk_state.session().Length();
      const std::size_t computed_to = std::max(
          computed_from,
          std::size_t{LlamaSession::PrefillTarget(next_position, prompt.size())});
      const auto prefix = LlamaEngineTokens(prompt.first(computed_to));
      const LlamaSession::ChunkItem chunk{&chunk_state.session(),
                                          std::span<const std::int32_t>(prefix),
                                          computed_from};
      std::string error;
      bool lanes_advanced = false;
      const auto status = LlamaSession::DecodeBatchWithChunk(
          items, chunk, &error, &lanes_advanced);
      if (status != BatchExecStatus::kExecuted) {
        if (status == BatchExecStatus::kRefused)
          return BatchExecStatus::kRefused;
        if (lanes_advanced) {
          // The lanes took their step; only the chunk failed. The pool reports
          // the chunk failure after recording them.
          for (std::size_t i = 0; i < advances.size(); ++i) {
            advance_failures[i] = nullptr;
            auto& lane = RequireLlamaState(advances[i].state.get());
            lane.set_position(lane.position() + 1);
          }
          chunk_state.set_position(0);
          return BatchExecStatus::kError;
        }
        chunk_state.set_position(0);
        for (std::size_t i = 0; i < advances.size(); ++i) {
          advance_failures[i] = std::make_exception_ptr(
              std::runtime_error("Llama mixed advance failed: " + error));
        }
        return BatchExecStatus::kError;
      }
      for (std::size_t i = 0; i < advances.size(); ++i) {
        advance_failures[i] = nullptr;
        auto& lane = RequireLlamaState(advances[i].state.get());
        lane.set_position(lane.position() + 1);
      }
      chunk_state.set_position(next_position);
      chunk_step = {.consumed_tokens = consumed,
                    .decode_ready = next_position == prompt.size()};
      static const bool trace =
          std::getenv("MBUFO_LLAMA_MIXED_TRACE") != nullptr;
      if (trace) {
        std::fprintf(stderr,
                     "[llama-mixed] lanes=%zu consumed=%zu offset=%zu "
                     "computed=[%zu,%zu)\n",
                     advances.size(), consumed, offset, computed_from,
                     computed_to);
      }
      return BatchExecStatus::kExecuted;
    }

    // Llama has no multi-token (speculative) decode, so there is nothing to merge
    // a chunk into.
    [[nodiscard]] BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode>, TextRunnerState&,
        std::span<const TextRunnerToken>, std::size_t, std::size_t,
        TextPrefillStep&, std::vector<TextDecodeStep>*) const override {
      return BatchExecStatus::kRefused;
    }
  };

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  // The frontier the engine has actually computed: a prefill whose tail is
  // still pending on the canonical grid has position() ahead of Length(), and a
  // snapshot may only claim computed rows.
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    const auto& llama = RequireLlamaState(state);
    return std::min<std::size_t>(llama.position(), llama.session().Length());
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& llama = RequireLlamaState(state);
    const std::size_t bytes = llama.session().SnapshotPayloadBytes();
    if (bytes == 0)
      throw std::runtime_error("Llama snapshot has no computed state");
    return bytes;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }

  // ISnapshotCapable: native snapshot/fork contract (OOP Task 2).
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& llama = RequireLlamaState(state);
    if (CheckpointPosition(state) != llama.session().Length()) {
      throw std::logic_error(
          "Llama snapshot position does not match the computed KV length");
    }
    std::string error;
    auto snapshot = llama.session().SaveSnapshot(&error);
    if (snapshot == nullptr)
      throw std::runtime_error("Llama snapshot failed: " + error);
    return std::make_unique<LlamaTextRunnerSnapshot>(
        model_, std::move(snapshot), llama.session().Length());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* llama_snapshot =
        dynamic_cast<const LlamaTextRunnerSnapshot*>(&snapshot);
    if (llama_snapshot == nullptr ||
        llama_snapshot->model.get() != model_.get() ||
        llama_snapshot->snapshot == nullptr) {
      throw std::invalid_argument(
          "Llama snapshot does not belong to this model");
    }
    auto& restored = RequireLlamaState(state);
    std::string error;
    if (!restored.session().RestoreSnapshot(*llama_snapshot->snapshot,
                                            &error)) {
      restored.set_position(0);
      throw std::runtime_error("Llama snapshot restore failed: " + error);
    }
    restored.set_position(llama_snapshot->position);
  }

private:
  [[nodiscard]] BatchExecStatus AdvanceGroup(
      std::span<const TextRunnerAdvance> group) const {
    if (group.size() < 2) {
      return BatchExecStatus::kRefused;
    }
    std::vector<LlamaSession::LaneItem> items;
    items.reserve(group.size());
    for (std::size_t i = 0; i < group.size(); ++i) {
      if (group[i].token > static_cast<TextRunnerToken>(
                               std::numeric_limits<std::int32_t>::max())) {
        return BatchExecStatus::kRefused;  // host serial path reports per-lane error
      }
      auto& llama = RequireLlamaState(group[i].state.get());
      if (llama.position() + 1 > max_context_) {
        return BatchExecStatus::kRefused;
      }
      items.push_back(
          {&llama.session(), static_cast<std::int32_t>(group[i].token)});
    }
    std::string error;
    const auto status = LlamaSession::StepBatch(items, &error);
    if (status != BatchExecStatus::kExecuted) {
      if (status == BatchExecStatus::kRefused) {
        return BatchExecStatus::kRefused;
      }
      // Mid-pass failure: no lane can be trusted to have advanced.
      for (const auto& advance : group) {
        auto failure = std::make_exception_ptr(
            std::runtime_error("Llama batched decode failed: " + error));
        if (advance.failure == nullptr)
          std::rethrow_exception(failure);
        *advance.failure = failure;
      }
      return BatchExecStatus::kError;
    }
    for (const auto& advance : group) {
      auto& llama = RequireLlamaState(advance.state.get());
      llama.set_position(llama.position() + 1);
    }
    return BatchExecStatus::kExecuted;
  }

  std::shared_ptr<LlamaModel> model_;
  std::uint32_t max_context_{0};
  std::vector<std::int32_t> turn_stops_;
  MixedBatchImpl mixed_batch_{this};
  JointPrefillImpl joint_prefill_{this};
  BatchedAdvanceImpl batched_advance_{this};
};

// ---------------------------------------------------------------------------
// Muse Glimmer HTTP backend: plain Sync/Evaluate sessions owned per request
// slot, no speculative sidecar and no continuation snapshots in serve. Prompt
// framing mirrors the GGUF canonical template (Onyx ATEM tool format);
// tool calls round-trip through the native ATEM envelope (parsed back in
// openai_chat.cpp ParseAtemCalls).
// ---------------------------------------------------------------------------
constexpr std::string_view kGlimmerStateAbi = "glimmer-gfx1151-state-v1";

using GlimmerModel = models::glimmer::Model;
using GlimmerSession = models::glimmer::Session;

std::vector<std::int32_t> GlimmerEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Glimmer token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

// Tool namespace of first appearance, mirroring the template's namespace
// grouping for the metadata block and the recipient list.
std::vector<std::string> GlimmerToolNamespaces(
    std::span<const tokenization::ChatTool> tools) {
  std::vector<std::string> namespaces;
  for (const auto& tool : tools) {
    const auto dot = tool.name.find('.');
    const std::string ns =
        dot == std::string::npos ? tool.name : tool.name.substr(0, dot);
    if (std::ranges::find(namespaces, ns) == namespaces.end())
      namespaces.push_back(ns);
  }
  return namespaces;
}

void GlimmerAppendParam(std::string& out, std::string_view key,
                        std::string_view value) {
  out += '<';
  out += "atem:parameter";
  out += ' ';
  out += "name";
  out += '=';
  out += '"';
  out += key;
  out += '"';
  out += '>';
  out += value;
  out += '<';
  out += "/atem:parameter>";
}

std::string GlimmerToolDefs(std::span<const tokenization::ChatTool> tools) {
  std::string out = "Available tools (JSONSchema):\n// Tool metadata\n";
  out += "Sketch:\n<atem:function_calls>\n<atem:invoke name=\"NAME\">\n";
  GlimmerAppendParam(out, "ARG", "VALUE");
  out += "\n</atem:invoke>\n</atem:function_calls>\n";

  for (const auto& ns : GlimmerToolNamespaces(tools)) {
    out += "{\"name\": " + json::Value(ns).dump();
    out += ", \"description\": \"\"}\n";
  }
  out += "// Function schemas";
  for (const auto& tool : tools) {
    const json::Value params = tool.parameters_json.empty()
                                   ? json::Value::object()
                                   : json::parse(tool.parameters_json);
    out += "\n{\"name\": " + json::Value(tool.name).dump();
    out += ", \"description\": " + json::Value(tool.description).dump();
    out += ", \"parameters\": " + params.dump() + "}";
  }
  out += "Example:\nto=example_tool_name.example_function_name\n\n";
  out +=
      "<atem:function_calls>\n<atem:invoke "
      "name=\"example_tool_name.example_function_name\">\n";
  GlimmerAppendParam(out, "example_parameter_1", "value_1");
  GlimmerAppendParam(out, "example_parameter_2", "line one\nline two");
  out += "\n</atem:invoke>\n</atem:function_calls>";

  return out;
}
std::string GlimmerSystemMeta(std::span<const tokenization::ChatTool> tools) {
  std::string out = "# Valid recipients: \"self\"";
  for (const auto& ns : GlimmerToolNamespaces(tools)) {
    out += ", \"" + ns + ".*\"";
  }
  out += ", \"user\".";
  return out;
}

std::string GlimmerRenderAtemCall(
    std::string_view name,
    std::span<const tokenization::ChatMessage::ToolArgument> args) {
  std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
  out += name;
  out += "\">\n";
  for (const auto& argument : args) {
    out += std::string("<") + "atem:parameter" + " " + "name" + '=' + '"';
    out += argument.name;
    out += "\">";
    out += argument.value;
    out += "</atem:parameter>\n";
  }
  out += "</atem:invoke>\n</atem:function_calls>";
  return out;
}

std::string GlimmerRenderPrompt(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools) {
  std::string out = "<|begin_of_text|>";
  std::size_t body_begin = 0;
  std::string system_text;
  if (!messages.empty() &&
      (messages.front().role == tokenization::ChatRole::kSystem ||
       messages.front().role == tokenization::ChatRole::kDeveloper)) {
    system_text = messages.front().content + messages.front().framing_suffix;
    body_begin = 1;
  } else {
    system_text =
        "You are a helpful AI assistant.\nKnowledge cutoff: 2026-01-04.";
  }
  out += "<|start|>system<|message|>" + system_text;
  out += "\n\nReasoning strength: low.";
  if (!tools.empty()) {
    out += "\n\n" + GlimmerToolDefs(tools);
  }
  out += "\n\n" + GlimmerSystemMeta(tools) + "<|eot|>";
  for (std::size_t i = body_begin; i < messages.size(); ++i) {
    const auto& message = messages[i];
    if (message.role == tokenization::ChatRole::kTool) {
      std::string tool_name = message.name;
      if (tool_name.empty() && !message.tool_call_id.empty()) {
        for (std::size_t j = i; j-- > 0;) {
          if (messages[j].role != tokenization::ChatRole::kAssistant)
            continue;
          for (const auto& call : messages[j].tool_calls) {
            if (call.id == message.tool_call_id)
              tool_name = call.name;
          }
        }
        if (tool_name.empty())
          tool_name = message.tool_call_id;
      }
      if (tool_name.empty())
        tool_name = "unknown";
      out += "<|start|>tool " + tool_name + "<|message|>" + std::string("<") +
             "tool_output" + " " + "name" + '=' + '"';
      out += tool_name;
      out += "\">\n" + message.content + "\n</tool_output><|eot|>";
      continue;
    }
    if (message.role == tokenization::ChatRole::kAssistant) {
      if (!message.thought.empty()) {
        out += "<|start|>assistant to=self<|message|>";
        out += message.thought;
        out += "<|eom|>";
      }
      if (!message.tool_calls.empty()) {
        for (std::size_t k = 0; k < message.tool_calls.size(); ++k) {
          const auto& call = message.tool_calls[k];
          out += "<|start|>assistant to=" + call.name + "<|message|>";
          out += GlimmerRenderAtemCall(call.name, call.arguments);
          const bool last_turn =
              (k + 1 == message.tool_calls.size()) &&
              (i + 1 == messages.size() ||
               messages[i + 1].role != tokenization::ChatRole::kAssistant);
          out += last_turn ? "<|eot|>" : "<|eom|>";
        }
        continue;
      }
      const bool end_turn =
          (i + 1 == messages.size()) ||
          (messages[i + 1].role != tokenization::ChatRole::kAssistant);
      out += "<|start|>assistant to=user<|message|>" + message.content;
      out += end_turn ? "<|eot|>" : "<|eom|>";
      continue;
    }
    out += "<|start|>user<|message|>" + message.content + "<|eot|>";
  }
  out += "<|start|>assistant";
  return out;
}

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeLlamaRunner(
    std::shared_ptr<models::llama::Model> model, std::uint32_t max_context) {
  return std::make_shared<LlamaTextRunner>(std::move(model), max_context);
}

#endif

}  // namespace mbufo::server
