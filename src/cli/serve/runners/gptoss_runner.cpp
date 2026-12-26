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
#include <array>
#include <chrono>
#include <cstdio>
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
constexpr std::string_view kGptOssStateAbi = "gptoss-gfx1151-state-v1";

using GptOssModel = models::gptoss::Model;
using GptOssSession = models::gptoss::Session;

std::vector<std::int32_t> GptOssEngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("GPT-OSS token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

std::string GptOssReasoningEffort(const ChatRequest& request) {
  if (!request.reasoning.effort)
    return "medium";
  switch (*request.reasoning.effort) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kHigh:
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      return "high";
    case ReasoningEffort::kMedium:
      return "medium";
  }
  return "medium";
}

std::string GptOssCurrentDate() {
  const std::time_t now = std::time(nullptr);
  std::tm date{};
#if defined(_WIN32)
  localtime_s(&date, &now);
#else
  localtime_r(&now, &date);
#endif
  std::string out = std::to_string(date.tm_year + 1900) + "-";
  const int mon = date.tm_mon + 1;
  const int mday = date.tm_mday;
  if (mon < 10)
    out += "0";
  out += std::to_string(mon) + "-";
  if (mday < 10)
    out += "0";
  out += std::to_string(mday);
  return out;
}

// Compact JSON tool listing for the developer message. The call form is
// the model's native harmony envelope (commentary channel addressed to
// functions.<name>, JSON arguments only); telling the model to emit a
// <tool_call> JSON envelope instead makes it stop after analysis without
// emitting any call when many tools are listed.
std::string GptOssToolDefs(std::span<const tokenization::ChatTool> tools) {
  std::string out =
      "# Tools\n\nWhen you need a tool, send a message on the commentary channel addressed to that function (recipient functions.<tool_name>), constrained to JSON containing only the arguments object, and end the message with the call token. You must call the tool now; do not merely describe it.\n"
      "Available functions:\n";
  for (const auto& tool : tools) {
    out += "- " + tool.name + ": " + tool.description + "\n  Parameters: ";
    const json::Value params = tool.parameters_json.empty()
                                   ? json::Value::object()
                                   : json::parse(tool.parameters_json);
    out += params.dump() + "\n";
  }
  return out;
}

std::string GptOssArgsJson(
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

std::string GptOssRenderPrompt(const ChatRequest& request) {
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  const auto& messages = request.messages;
  std::string developer_text;
  std::size_t body_begin = 0;
  if (!messages.empty() &&
      (messages.front().role == tokenization::ChatRole::kSystem ||
       messages.front().role == tokenization::ChatRole::kDeveloper)) {
    developer_text = messages.front().content + messages.front().framing_suffix;
    body_begin = 1;
  }
  std::string out = "<|start|>system<|message|>";
  out += "You are ChatGPT, a large language model trained by OpenAI.\n";
  out += "Knowledge cutoff: 2024-06\n";
  out += "Current date: ";
  out += GptOssCurrentDate();
  out += "\n\nReasoning: ";
  out += GptOssReasoningEffort(request);
  out +=
      "\n\n# Valid channels: analysis, commentary, final. "
      "Channel must be included for every message.<|end|>";
  if (!developer_text.empty() || !tools.empty()) {
    out += "<|start|>developer<|message|>";
    if (!developer_text.empty()) {
      out += "# Instructions\n\n";
      out += developer_text;
    }
    if (!tools.empty()) {
      if (!developer_text.empty())
        out += "\n\n";
      out += GptOssToolDefs(tools);
    }
    out += "<|end|>";
  }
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
      out += "<|start|>functions." + tool_name +
             " to=assistant<|channel|>commentary<|message|>" + message.content +
             "<|end|>";
      continue;
    }
    if (message.role == tokenization::ChatRole::kAssistant) {
      // Render each channel as its own native harmony message, exactly
      // as the model generated it: analysis ends <|end|>, tool calls end
      // <|call|> (no trailing <|end|>), final answers end <|return|>.
      // Concatenating channels into one assistant block (the previous
      // form) corrupts multi-turn state and degenerates into repetition
      // loops after the first tool result.
      bool emitted = false;
      if (!message.thought.empty()) {
        out += "<|start|>assistant<|channel|>analysis<|message|>" +
               message.thought + "<|end|>";
        emitted = true;
      }
      for (const auto& call : message.tool_calls) {
        out += "<|start|>assistant<|channel|>commentary to=functions." +
               call.name + "<|constrain|>json<|message|>" +
               GptOssArgsJson(call.arguments) + "<|call|>";
        emitted = true;
      }
      if (!message.content.empty()) {
        out += "<|start|>assistant<|channel|>final<|message|>" +
               message.content + "<|return|>";
        emitted = true;
      }
      if (!emitted)
        out += "<|start|>assistant<|end|>";
      continue;
    }
    out += "<|start|>user<|message|>" + message.content + "<|end|>";
  }
  out += "<|start|>assistant";
  return out;
}

class GptOssTextRunnerState final : public TextRunnerState {
public:
  explicit GptOssTextRunnerState(const std::shared_ptr<GptOssModel>& model) {
    std::string error;
    session_ = model->CreateSession(&error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create GPT-OSS session: " + error);
    }
  }

  void SetCancellationCheck(const CancellationCheck&) override {}
  void Invalidate() noexcept override {
    position_ = 0;
    harmony_channel_ = 0;
    harmony_after_channel_ = false;
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {};
  }

  [[nodiscard]] GptOssSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

  // Harmony channel tracking for generation: 0=none, 1=analysis,
  // 2=final, 3=commentary. Updated per selected token in SelectNext.
  [[nodiscard]] int harmony_channel() const noexcept {
    return harmony_channel_;
  }
  void set_harmony_channel(int channel) noexcept {
    harmony_channel_ = channel;
  }
  [[nodiscard]] bool harmony_after_channel() const noexcept {
    return harmony_after_channel_;
  }
  void set_harmony_after_channel(bool after) noexcept {
    harmony_after_channel_ = after;
  }

private:
  std::unique_ptr<GptOssSession> session_;
  std::size_t position_{0};
  int harmony_channel_{0};
  bool harmony_after_channel_{false};
};

class GptOssTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  GptOssTextRunnerSnapshot(
      std::shared_ptr<GptOssModel> model,
      std::unique_ptr<models::gptoss::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return snapshot == nullptr ? 0 : snapshot->SizeBytes();
  }

  std::shared_ptr<GptOssModel> model;
  std::unique_ptr<models::gptoss::SessionSnapshot> snapshot;
  std::size_t position;
};

GptOssTextRunnerState& RequireGptOssState(TextRunnerState& state) {
  auto* gptoss = dynamic_cast<GptOssTextRunnerState*>(&state);
  if (gptoss == nullptr) {
    throw std::logic_error("text runner state is not GPT-OSS");
  }
  return *gptoss;
}

const GptOssTextRunnerState& RequireGptOssState(const TextRunnerState& state) {
  const auto* gptoss = dynamic_cast<const GptOssTextRunnerState*>(&state);
  if (gptoss == nullptr) {
    throw std::logic_error("text runner state is not GPT-OSS");
  }
  return *gptoss;
}

class GptOssTextRunner final : public HipTextModelRunner,
                               public ISnapshotCapable {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  // Batch contract (see TextModelRunner): serial DecodeBatch (no multi-token
  // decode); native AdvanceBatch and AdvanceBatchWithPrefillChunk (one
  // layer-synchronous engine pass, every lane on its own single-token decode
  // core, bit-identical to serial); DecodeBatchWithPrefillChunk refuses.
  MBUFO_RUNNER_SERIAL_DECODE_BATCH();

  // Plain advance of every lane in one layer-synchronous engine pass. The
  // engine validates before touching state, so a refusal reruns serially.
  void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const override {
    if (advances.size() < 2)
      return SerialAdvanceBatch(advances);
    std::vector<GptOssSession*> lanes;
    std::vector<std::int32_t> tokens;
    lanes.reserve(advances.size());
    tokens.reserve(advances.size());
    for (const auto& advance : advances) {
      if (advance.token > static_cast<TextRunnerToken>(
                              std::numeric_limits<std::int32_t>::max()))
        return SerialAdvanceBatch(
            advances);  // serial path reports the lane error
      lanes.push_back(&RequireGptOssState(advance.state.get()).session());
      tokens.push_back(static_cast<std::int32_t>(advance.token));
    }
    std::string error;
    if (!GptOssSession::EvaluateBatch(lanes, tokens, &error))
      return SerialAdvanceBatch(advances);
    for (const auto& advance : advances) {
      auto& lane = RequireGptOssState(advance.state.get());
      lane.set_position(lane.position() + 1);
    }
  }

  // Merged plain-advance + prefill chunk. Output equals Prefill (Sync) of the
  // chunk followed by the serial Advance of every lane. The chunk stays
  // inside one engine prefill block (Sync cuts blocks at multiples of the
  // chunk size from 0), so it may consume fewer tokens than budgeted. An
  // engine refusal happens before any state is touched.
  [[nodiscard]] bool AdvanceBatchWithPrefillChunk(
      std::span<const TextRunnerAdvance> advances,
      std::span<std::exception_ptr> advance_failures,
      TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      TextPrefillStep& chunk_step) const override {
    auto& chunk = RequireGptOssState(prefill_state);
    if (advances.empty() || offset != chunk.position() ||
        offset >= prompt.size() || max_input_tokens == 0)
      throw MixedBatchRefused("gptoss mixed batch preconditions unmet");
    const std::size_t consumed =
        std::min<std::size_t>({max_input_tokens, prompt.size() - offset,
                               GptOssSession::MixedChunkEnd(offset) - offset});
    const std::size_t next_position = offset + consumed;
    if (next_position > max_context_)
      throw MixedBatchRefused("gptoss mixed batch prompt exceeds context");
    std::vector<GptOssSession*> lanes;
    std::vector<std::int32_t> tokens;
    lanes.reserve(advances.size());
    tokens.reserve(advances.size());
    for (const auto& advance : advances) {
      if (advance.token > static_cast<TextRunnerToken>(
                              std::numeric_limits<std::int32_t>::max()))
        throw MixedBatchRefused("gptoss mixed batch token exceeds range");
      auto& lane = RequireGptOssState(advance.state.get());
      if (&lane == &chunk)
        throw MixedBatchRefused("gptoss mixed batch lane is the chunk state");
      lanes.push_back(&lane.session());
      tokens.push_back(static_cast<std::int32_t>(advance.token));
    }
    const auto prefix = GptOssEngineTokens(prompt.first(next_position));
    std::string error;
    if (!GptOssSession::EvaluateBatchWithChunk(lanes, tokens, &chunk.session(),
                                               prefix, offset, &error)) {
      throw MixedBatchRefused("gptoss mixed batch refused cleanly: " + error);
    }
    for (std::size_t i = 0; i < advances.size(); ++i) {
      if (i < advance_failures.size())
        advance_failures[i] = nullptr;
      auto& lane = RequireGptOssState(advances[i].state.get());
      lane.set_position(lane.position() + 1);
    }
    chunk.set_position(next_position);
    chunk_step = {.consumed_tokens = consumed,
                  .decode_ready = next_position == prompt.size()};
    static const bool trace =
        std::getenv("MBUFO_GPTOSS_MIXED_TRACE") != nullptr;
    if (trace)
      std::fprintf(stderr, "[gptoss-mixed] lanes=%zu chunk=%zu offset=%zu\n",
                   advances.size(), consumed, offset);
    return true;
  }

  // Concurrently admitted prompts: every lane's next chunk (kept inside one Sync block) runs in one
  // layer-synchronous pass (GptOssSession::PrefillBatch). Each session still runs its own kernels, so
  // this is parity with the serial path today; it wires the interface for a later cross-session GEMM stack.
  [[nodiscard]] bool PrefillChunks(
      std::span<TextRunnerPrefillLane> lanes) const override {
    // Mirrors Prefill: the engine only computes whole prefill pieces (up to the last grid boundary at or before
    // the consumed position, everything once the prompt is complete) and keeps the rest pending, so the pieces
    // never depend on how the scheduler slices its budget. Lanes with nothing to compute only advance.
    struct Plan {
      std::size_t lane, consumed, from, to;
    };
    std::vector<Plan> plans;
    std::size_t computing = 0;
    for (std::size_t i = 0; i < lanes.size(); ++i) {
      auto& lane = lanes[i];
      auto& st = RequireGptOssState(lane.state.get());
      if (lane.offset != st.position() || lane.offset >= lane.prompt.size() ||
          lane.max_input_tokens == 0)
        continue;
      std::size_t consumed = std::min(lane.max_input_tokens, lane.prompt.size() - lane.offset);
      const std::size_t next = lane.offset + consumed;
      if (next > max_context_)
        continue;
      const std::size_t from = lane.offset == 0 ? 0 : st.session().Length();
      std::size_t to = std::max(from, GptOssSession::PrefillTarget(next, lane.prompt.size()));
      if (to > from) {
        to = std::min(to, GptOssSession::MixedChunkEnd(from));  // one prefill piece per pass
        if (to <= lane.offset)
          continue;
        consumed = to - lane.offset;
        ++computing;
      }
      plans.push_back({i, consumed, from, to});
    }
    if (computing < 2)
      throw MixedBatchRefused("gptoss multi-prefill has fewer than two computing lanes");
    std::vector<std::vector<std::int32_t>> prefixes;
    prefixes.reserve(plans.size());
    std::vector<GptOssSession::ChunkItem> items;
    for (const auto& plan : plans) {
      if (plan.to <= plan.from)
        continue;
      auto& lane = lanes[plan.lane];
      prefixes.push_back(GptOssEngineTokens(lane.prompt.first(plan.to)));
      items.push_back({&RequireGptOssState(lane.state.get()).session(),
                       std::span<const std::int32_t>(prefixes.back()), plan.from});
    }
    std::string error;
    if (!GptOssSession::PrefillBatch(items, &error))
      throw MixedBatchRefused("gptoss multi-prefill refused cleanly: " + error);
    for (const auto& plan : plans) {
      auto& lane = lanes[plan.lane];
      const std::size_t next = lane.offset + plan.consumed;
      RequireGptOssState(lane.state.get()).set_position(next);
      lane.step = {.consumed_tokens = plan.consumed,
                   .decode_ready = next == lane.prompt.size()};
      lane.ran = true;
    }
    static const bool trace = std::getenv("MBUFO_GPTOSS_MIXED_TRACE") != nullptr;
    if (trace)
      std::fprintf(stderr, "[gptoss-multiprefill] lanes=%zu\n", items.size());
    return true;
  }

  // GPT-OSS has no multi-token decode, so there is no verify pass to ride.
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatchWithPrefillChunk(
      std::span<const TextRunnerDecode>, TextRunnerState&,
      std::span<const TextRunnerToken>, std::size_t, std::size_t,
      TextPrefillStep&) const override {
    RefuseMixedBatch("gptoss has no merged multi-token decode");
  }
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return core::compute::flash_sink::FlashSinkDecodeKernelSingleton();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kHarmony;
  }

  GptOssTextRunner(std::shared_ptr<GptOssModel> model,
                   std::uint32_t max_context)
      : model_(std::move(model)), max_context_(max_context) {
    // Harmony generation ends at <|return|>; the per-channel <|end|> never
    // stops output on its own.
    for (const char* marker : {"<|return|>", "<|call|>"}) {
      if (const auto id = model_->tokenizer().FindSpecialToken(marker)) {
        turn_stops_.push_back(static_cast<std::int32_t>(*id));
      }
    }
    if (const auto id = model_->tokenizer().FindSpecialToken("<|end|>"))
      end_token_id_ = static_cast<std::int32_t>(*id);
    if (const auto id = model_->tokenizer().FindSpecialToken("<|channel|>"))
      channel_token_id_ = static_cast<std::int32_t>(*id);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kGptOssStateAbi),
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
                .mixed_prefill_decode = true,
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
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kGptOss);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"", "", {}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::gptoss::DescribeAttentionGeometry(*model_),
        models::gptoss::DescribeAttentionKernels(),
        models::gptoss::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto moe_geom = models::gptoss::DescribeMoeGeometry(*model_);
    const bool is_moe = moe_geom.moe_layers > 0;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "gptoss";
    d.moe = is_moe;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    if (is_moe) {
      d.moe_geometry = moe_geom;
      d.moe_kernels = models::gptoss::DescribeMoeKernels();
    }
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
    const std::string prompt = GptOssRenderPrompt(request);
    if (prompt.empty())
      return std::nullopt;
    return Tokenize(prompt);
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest&) const override {
    return TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    const auto ids = GptOssEngineTokens(tokens);
    return model_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<GptOssTextRunnerState>(model_);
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
    auto& gptoss = RequireGptOssState(state);
    if (offset != gptoss.position()) {
      throw std::logic_error(
          "GPT-OSS prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("GPT-OSS prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const std::size_t next_position = offset + consumed;
    if (next_position > max_context_) {
      throw std::runtime_error("GPT-OSS prompt exceeds the served context");
    }
    // Incremental on the engine's canonical grid: forward only up to the last
    // grid boundary at or before the consumed position (everything once the
    // prompt is complete) on top of the retained rows, so the pieces never
    // depend on the scheduler's budget slicing and a restored snapshot is
    // continued instead of recomputed.
    if (offset == 0) {
      gptoss.set_harmony_channel(0);
      gptoss.set_harmony_after_channel(false);
    } else if (gptoss.session().Length() > 0) {
      // Continuation from a restored snapshot is not bit-identical to a
      // cold Sync for this engine: incremental forwards after a restore
      // diverge from fresh prefill (KV rows differ from layer 2 onward
      // despite identical restored prefix rows), observed as repetition
      // loops after tool calls. Roll back to 0 and recompute the prompt
      // until the divergence cause is isolated.
      std::string rollback_error;
      if (!gptoss.session().RollbackTo(0, &rollback_error))
        throw std::runtime_error("GPT-OSS KV rollback failed: " +
                                 rollback_error);
      gptoss.set_harmony_channel(0);
      gptoss.set_harmony_after_channel(false);
    }
    const std::size_t computed_from =
        offset == 0 ? 0 : gptoss.session().Length();
    const std::size_t computed_to =
        std::max(computed_from, std::size_t{GptOssSession::PrefillTarget(
                                    next_position, prompt.size())});
    if (computed_to > computed_from) {
      const auto prefix = GptOssEngineTokens(prompt.first(computed_to));
      std::string error;
      if (!gptoss.session().Extend(prefix, computed_from, &error)) {
        gptoss.set_position(0);
        throw std::runtime_error("GPT-OSS prefill failed: " + error);
      }
    }
    gptoss.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& gptoss = RequireGptOssState(state);
    if (gptoss.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = gptoss.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("GPT-OSS token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto logprobs = sampling::CollectLogprobs(logits, static_cast<sampling::TokenId>(token), sampler.config().logprobs);
    if (gptoss.stop_at_eos() && IsTurnStopToken(token)) {
      return {
          .stop = true,
          .token = static_cast<TextRunnerToken>(token),
          .piece = {},
          .logprobs = std::move(logprobs),
      };
    }
    // The model closes final messages with <|end|> in practice (not
    // only <|return|>). Inside a final channel that token ends the
    // turn; treating it as ordinary text lets generation free-run
    // into new-message repetition loops past the intended end.
    if (gptoss.stop_at_eos() && token == end_token_id_ &&
        gptoss.harmony_channel() == 2) {
      return {
          .stop = true,
          .token = static_cast<TextRunnerToken>(token),
          .piece = {},
          .logprobs = std::move(logprobs),
      };
    }
    // A new channel opening inside the final channel means the model
    // is spiraling into new-message repetition instead of ending the
    // turn (final is the terminal channel). Stop there.
    if (gptoss.stop_at_eos() && token == channel_token_id_ &&
        gptoss.harmony_channel() == 2) {
      return {
          .stop = true,
          .token = static_cast<TextRunnerToken>(token),
          .piece = {},
          .logprobs = std::move(logprobs),
      };
    }
    if (token == channel_token_id_) {
      gptoss.set_harmony_after_channel(true);
    } else if (gptoss.harmony_after_channel()) {
      const std::string piece = DecodeToken(token);
      gptoss.set_harmony_channel(piece == "analysis"   ? 1
                                 : piece == "final"    ? 2
                                 : piece == "commentary" ? 3
                                                         : 0);
      gptoss.set_harmony_after_channel(false);
    } else if (token == end_token_id_) {
      gptoss.set_harmony_channel(0);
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
      throw std::invalid_argument("GPT-OSS token ID exceeds engine range");
    }
    auto& gptoss = RequireGptOssState(state);
    std::string error;
    if (!gptoss.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("GPT-OSS decode failed: " + error);
    }
    gptoss.set_position(gptoss.position() + 1);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  // The frontier the engine has actually computed (a pending prefill tail
  // leaves position() ahead of Length()).
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    const auto& gptoss = RequireGptOssState(state);
    return std::min<std::size_t>(gptoss.position(), gptoss.session().Length());
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const std::size_t bytes =
        RequireGptOssState(state).session().SnapshotPayloadBytes();
    if (bytes == 0)
      throw std::runtime_error("GPT-OSS snapshot has no computed state");
    return bytes;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }

  // ISnapshotCapable: native snapshot/fork contract (OOP Task 2).
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& gptoss = RequireGptOssState(state);
    if (CheckpointPosition(state) != gptoss.session().Length())
      throw std::logic_error(
          "GPT-OSS snapshot position does not match the computed KV length");
    std::string error;
    auto snapshot = gptoss.session().SaveSnapshot(&error);
    if (snapshot == nullptr)
      throw std::runtime_error("GPT-OSS snapshot failed: " + error);
    return std::make_unique<GptOssTextRunnerSnapshot>(
        model_, std::move(snapshot), gptoss.session().Length());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* typed =
        dynamic_cast<const GptOssTextRunnerSnapshot*>(&snapshot);
    if (typed == nullptr || typed->model.get() != model_.get() ||
        typed->snapshot == nullptr)
      throw std::invalid_argument(
          "GPT-OSS snapshot does not belong to this model");
    auto& restored = RequireGptOssState(state);
    restored.set_harmony_channel(0);
    restored.set_harmony_after_channel(false);
    std::string error;
    if (!restored.session().RestoreSnapshot(*typed->snapshot, &error)) {
      restored.set_position(0);
      throw std::runtime_error("GPT-OSS snapshot restore failed: " + error);
    }
    restored.set_position(typed->position);
  }

private:
  std::shared_ptr<GptOssModel> model_;
  std::uint32_t max_context_{0};
  std::vector<std::int32_t> turn_stops_;
  std::int32_t end_token_id_{-1};
  std::int32_t channel_token_id_{-1};
};

// ---------------------------------------------------------------------------
// Llama HTTP backend: plain Sync/Evaluate sessions owned per request slot,
// no speculative sidecar and no continuation snapshots in serve (dense GQA,
// d=128: attention and GEMM ride the dispatcher's existing paths for q8 KV,
// local dense F16 kernel otherwise). Prompt framing mirrors `mbufo prompt`
// (Llama-3.1 headers); tools are listed in the system message and round-trip
// through the generic JSON <tool_call> envelope, as for GPT-OSS above.
// ---------------------------------------------------------------------------
constexpr std::string_view kLlamaStateAbi = "llama-gfx1151-state-v1";

using LlamaModel = models::llama::Model;
using LlamaSession = models::llama::Session;
using LagunaModel = models::laguna::Model;
using LagunaSession = models::laguna::Session;
constexpr std::string_view kLagunaStateAbi = "mbufo.laguna.state.v1";
using InklingModel = models::inkling::Model;
using InklingSession = models::inkling::Session;
constexpr std::string_view kInklingStateAbi = "mbufo.inkling.state.v1";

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

std::string LagunaRenderPrompt(const ChatRequest& request) {
  const bool enable_thinking = LagunaEnableThinking(request);
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  std::string out;
  bool rendered_tools = false;
  for (const auto& msg : request.messages) {
    if (msg.role == tokenization::ChatRole::kSystem) {
      out += "<system>" + msg.content;
      if (!rendered_tools && !tools.empty()) {
        rendered_tools = true;
        out +=
            "\n\n### Tools\n\n"
            "You may call functions to assist with the user query.\n"
            "All available function signatures are listed below:\n"
            "<available_tools>\n";
        for (const auto& tool : tools) {
          if (!tool.definition_json.empty()) {
            out += tool.definition_json + "\n";
          } else {
            out +=
                "{\"type\":\"function\",\"function\":{\"name\":\"" + tool.name +
                "\",\"parameters\":" +
                (tool.parameters_json.empty() ? "{}" : tool.parameters_json) +
                "}}\n";
          }
        }
        out += "</available_tools>";
      }
      out += msg.framing_suffix + "</system>\n";
    } else if (msg.role == tokenization::ChatRole::kUser) {
      out += "<user>" + msg.content + "</user>\n";
    } else if (msg.role == tokenization::ChatRole::kAssistant) {
      out += "<assistant>";
      if (enable_thinking) {
        out += "<think>" + msg.thought + "</think>";
      } else {
        out += "</think>";
      }
      out += msg.content + "</assistant>\n";
    } else if (msg.role == tokenization::ChatRole::kTool) {
      out += "<tool_response>" + msg.content + "</tool_response>\n";
    }
  }
  out += "<assistant>";
  out += enable_thinking ? "<think>" : "</think>";
  return out;
}

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeGptOssRunner(
    std::shared_ptr<models::gptoss::Model> model, std::uint32_t max_context) {
  return std::make_shared<GptOssTextRunner>(std::move(model), max_context);
}

#endif

}  // namespace mbufo::server
