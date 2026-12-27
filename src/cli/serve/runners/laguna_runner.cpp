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
#include "src/cli/serve/encoder_runner.hpp"
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/npu_warmup.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/compute/npu/npu_lane.hpp"
#include "src/core/compute/npu/npu_scheduler.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/core/gguf_identity.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/hip/committed_backing.hpp"
#include "src/core/hip/heap_placement.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/core/hip/host_allocations.hpp"
#include "src/core/json.hpp"
#include "src/core/pooling_norm.hpp"
#include "src/core/sampling.hpp"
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
#include "src/models/laguna/engine_adapter.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/qwen/chat_template.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/control_tokens.hpp"
#include "src/models/qwen/engine_adapter.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/vision/image_cache.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
#include "src/models/qwen38_flash_next/engine_adapter.hpp"
#include "src/models/qwen_reranker/engine.hpp"
#ifdef MBUFO_ENABLE_NPU
#include "src/core/compute/npu/npu_graph_models.hpp"
#endif

// Process-wide NPU scheduler shared by every dual-capable encoder model.
// Lazy singleton: created on first NPU-targeted load, never at boot.
namespace mbufo::server {
namespace {
#if defined(ENGINE_ENABLE_HIP)
bool LagunaEnableThinking(const ChatRequest& request) noexcept {
  if (request.reasoning.enabled.has_value()) {
    return *request.reasoning.enabled;
  }
  if (request.reasoning.effort.has_value()) {
    return *request.reasoning.effort != ReasoningEffort::kMinimal;
  }
  return false;
}
using LagunaModel = models::laguna::Model;
using LagunaSession = models::laguna::Session;
constexpr std::string_view kLagunaStateAbi = "mbufo.laguna.state.v1";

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
            "To call a function, respond with "
            "<tool_call>{\"name\": \"tool_name\", \"arguments\": "
            "{...}}</tool_call> using only that function's arguments.\n"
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
      out += msg.content;
      for (const auto& call : msg.tool_calls) {
        json::Value args = json::Value::object();
        for (const auto& arg : call.arguments) {
          if (arg.is_string) {
            args[arg.name] = arg.value;
          } else {
            try {
              args[arg.name] = json::parse(arg.value);
            } catch (const std::exception&) {
              args[arg.name] = arg.value;
            }
          }
        }
        out += "<tool_call>{\"name\":" + json::Value(call.name).dump() +
               ",\"arguments\":" + args.dump() + "}</tool_call>";
      }
      out += "</assistant>\n";
    } else if (msg.role == tokenization::ChatRole::kTool) {
      out += "<tool_response>" + msg.content + "</tool_response>\n";
    }
  }
  out += "<assistant>";
  out += enable_thinking ? "<think>" : "</think>";
  return out;
}

class LagunaTextRunnerState final : public TextRunnerState {
public:
  explicit LagunaTextRunnerState(const std::shared_ptr<LagunaModel>& model) {
    std::string error;
    session_ = model->CreateSession(&error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Laguna session: " + error);
    }
  }
  void SetCancellationCheck(const CancellationCheck&) override {}
  void Invalidate() noexcept override { position_ = 0; }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {};
  }
  [[nodiscard]] LagunaSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

private:
  std::unique_ptr<LagunaSession> session_;
  std::size_t position_{0};
};

class LagunaTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  LagunaTextRunnerSnapshot(
      std::shared_ptr<LagunaModel> model,
      std::unique_ptr<models::laguna::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return snapshot == nullptr ? 0 : snapshot->SizeBytes();
  }

  std::shared_ptr<LagunaModel> model;
  std::unique_ptr<models::laguna::SessionSnapshot> snapshot;
  std::size_t position;
};

class LagunaTextRunner final : public HipTextModelRunner,
                               public ISnapshotCapable {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  // Batch contract (see TextModelRunner): DecodeBatch is serial (no multi-token
  // decode); AdvanceBatch and the merged plain-advance + prefill chunk are
  // native. Native means one in-order engine pass with a single host sync in
  // which every lane keeps the exact single-session decode core and the chunk
  // keeps the prefill core (bit-identical to Evaluate / Sync; a fused
  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return &mixed_batch_;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }
  static constexpr std::size_t kMaxBatchLanes = 16;

  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const LagunaTextRunner* owner;
    explicit BatchedAdvanceImpl(const LagunaTextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override {
      return kMaxBatchLanes;
    }
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.size() < 2 || advances.size() > kMaxBatchLanes) {
        return BatchExecStatus::kRefused;
      }
      std::vector<LagunaSession*> lanes;
      std::vector<std::int32_t> tokens;
      lanes.reserve(advances.size());
      tokens.reserve(advances.size());
      for (const auto& advance : advances) {
        if (advance.token > static_cast<TextRunnerToken>(
                                std::numeric_limits<std::int32_t>::max())) {
          return BatchExecStatus::kRefused;
        }
        lanes.push_back(
            &dynamic_cast<LagunaTextRunnerState&>(advance.state.get())
                 .session());
        tokens.push_back(static_cast<std::int32_t>(advance.token));
      }
      std::string error;
      const auto status = LagunaSession::AdvanceBatchWithChunk(
          lanes, tokens, nullptr, {}, 0, &error);
      if (status == BatchExecStatus::kRefused) {
        return BatchExecStatus::kRefused;
      }
      if (status == BatchExecStatus::kError) {
        const auto failure = std::make_exception_ptr(
            std::runtime_error("Laguna batch decode failed: " + error));
        for (const auto& advance : advances) {
          if (!advance.failure) std::rethrow_exception(failure);
          *advance.failure = failure;
        }
        return BatchExecStatus::kError;
      }
      for (const auto& advance : advances) {
        auto& st = dynamic_cast<LagunaTextRunnerState&>(advance.state.get());
        st.set_position(st.position() + 1);
      }
      return BatchExecStatus::kExecuted;
    }
  };

  struct MixedBatchImpl final : public MixedBatchCapable {
    const LagunaTextRunner* owner;
    explicit MixedBatchImpl(const LagunaTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      auto& chunk = dynamic_cast<LagunaTextRunnerState&>(prefill_state);
      if (advances.empty() || advances.size() > kMaxBatchLanes ||
          offset != chunk.position() || offset >= prompt.size() ||
          max_input_tokens == 0)
        return BatchExecStatus::kRefused;
      const std::size_t consumed =
          std::min<std::size_t>({max_input_tokens, prompt.size() - offset,
                                 LagunaSession::MaxChunkTokens()});
      const std::size_t next_position = offset + consumed;
      if (next_position > owner->max_context_)
        return BatchExecStatus::kRefused;
      std::vector<LagunaSession*> lanes;
      std::vector<std::int32_t> tokens;
      lanes.reserve(advances.size());
      tokens.reserve(advances.size());
      for (const auto& advance : advances) {
        if (advance.token > static_cast<TextRunnerToken>(
                                std::numeric_limits<std::int32_t>::max()))
          return BatchExecStatus::kRefused;
        auto& lane =
            dynamic_cast<LagunaTextRunnerState&>(advance.state.get());
        if (&lane == &chunk) return BatchExecStatus::kRefused;
        lanes.push_back(&lane.session());
        tokens.push_back(static_cast<std::int32_t>(advance.token));
      }
      std::vector<std::int32_t> prefix;
      prefix.reserve(next_position);
      for (std::size_t i = 0; i < next_position; ++i)
        prefix.push_back(static_cast<std::int32_t>(prompt[i]));
      std::string error;
      const auto status = LagunaSession::AdvanceBatchWithChunk(
          lanes, tokens, &chunk.session(), prefix, offset, &error);
      if (status == BatchExecStatus::kRefused) {
        return BatchExecStatus::kRefused;
      }
      if (status == BatchExecStatus::kError) {
        chunk.set_position(0);
        const auto failure = std::make_exception_ptr(
            std::runtime_error("Laguna mixed advance failed: " + error));
        for (std::size_t i = 0; i < advances.size(); ++i) {
          if (i < advance_failures.size()) advance_failures[i] = failure;
        }
        return BatchExecStatus::kError;
      }
      for (std::size_t i = 0; i < advances.size(); ++i) {
        if (i < advance_failures.size()) advance_failures[i] = nullptr;
        auto& lane =
            dynamic_cast<LagunaTextRunnerState&>(advances[i].state.get());
        lane.set_position(lane.position() + 1);
      }
      chunk.set_position(next_position);
      chunk_step = {.consumed_tokens = consumed,
                    .decode_ready = next_position == prompt.size()};
      static const bool trace =
          std::getenv("MBUFO_LAGUNA_MIXED_TRACE") != nullptr;
      if (trace)
        std::fprintf(stderr, "[laguna-mixed] lanes=%zu chunk=%zu offset=%zu\n",
                     advances.size(), consumed, offset);
      return BatchExecStatus::kExecuted;
    }

    [[nodiscard]] BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode>, TextRunnerState&,
        std::span<const TextRunnerToken>, std::size_t, std::size_t,
        TextPrefillStep&, std::vector<TextDecodeStep>*) const override {
      return BatchExecStatus::kRefused;
    }
  };
  MixedBatchImpl mixed_batch_{this};
  BatchedAdvanceImpl batched_advance_{this};
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return core::compute::flash_sink::FlashSinkDecodeKernelSingleton();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kJson;
  }
  LagunaTextRunner(std::shared_ptr<LagunaModel> model,
                   std::uint32_t max_context)
      : model_(std::move(model)), max_context_(max_context) {
    for (const char* marker : {"</assistant>", "\u3008|EOS|\u3009"}) {
      if (const auto id = model_->tokenizer().FindSpecialToken(marker)) {
        turn_stops_.push_back(static_cast<std::int32_t>(*id));
      }
    }
  }
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kLagunaStateAbi),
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
    std::size_t free_bytes = 0, total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess)
      capacity = free_bytes;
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
    // Advertise batched widths so the scheduler routes plain decodes through
    // the native AdvanceBatch (DecodeBatch itself stays serial).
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
          const auto& tokenizer = model_->tokenizer();
          return sampling::ConstraintVocabulary::Piece{
              tokenizer.DecodeTokenCopy(id), model_->IsStopToken(id)};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->VocabSize();
  }
  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kLaguna);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<think>", "</think>", {}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::laguna::DescribeAttentionGeometry(*model_),
        models::laguna::DescribeAttentionKernels(),
        models::laguna::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto moe_geom = models::laguna::DescribeMoeGeometry(*model_);
    const bool is_moe = moe_geom.moe_layers > 0;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "laguna";
    d.moe = is_moe;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    if (is_moe) {
      d.moe_geometry = moe_geom;
      d.moe_kernels = models::laguna::DescribeMoeKernels();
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
    const std::string prompt = LagunaRenderPrompt(request);
    if (prompt.empty())
      return std::nullopt;
    return Tokenize(prompt);
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    return LagunaEnableThinking(request)
               ? TextGenerationBackend::InitialOutputState::kReasoning
               : TextGenerationBackend::InitialOutputState::kContent;
  }
  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::vector<std::int32_t> ids;
    ids.reserve(tokens.size());
    for (const auto t : tokens)
      ids.push_back(static_cast<std::int32_t>(t));
    return model_->Decode(ids);
  }
  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<LagunaTextRunnerState>(model_);
  }
  [[nodiscard]] bool IsTurnStopToken(std::int32_t token) const noexcept {
    if (model_->IsStopToken(token))
      return true;
    return std::ranges::find(turn_stops_, token) != turn_stops_.end();
  }
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& st = dynamic_cast<LagunaTextRunnerState&>(state);
    if (offset != st.position()) {
      throw std::logic_error(
          "Laguna prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Laguna prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const std::size_t next_position = offset + consumed;
    if (next_position > max_context_) {
      throw std::runtime_error("Laguna prompt exceeds the served context");
    }
    std::vector<std::int32_t> prefix;
    prefix.reserve(next_position);
    for (std::size_t i = 0; i < next_position; ++i) {
      prefix.push_back(static_cast<std::int32_t>(prompt[i]));
    }
    std::string err;
    if (!st.session().Sync(prefix, &err)) {
      st.set_position(0);
      throw std::runtime_error("Laguna prefill failed: " + err);
    }
    st.set_position(next_position);
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size()};
  }
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = dynamic_cast<LagunaTextRunnerState&>(state);
    if (st.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = st.session().Logits();
    if (logits.empty())
      throw std::runtime_error("Laguna token selection has no logits");
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto logprobs = sampling::CollectLogprobs(logits, static_cast<sampling::TokenId>(token), sampler.config().logprobs);
    if (st.stop_at_eos() && IsTurnStopToken(token)) {
      return {.stop = true, .token = static_cast<TextRunnerToken>(token), .piece = {}, .logprobs = std::move(logprobs)};
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = model_->Decode(std::span<const std::int32_t>(&token, 1)),
        .logprobs = std::move(logprobs),
    };
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& st = dynamic_cast<LagunaTextRunnerState&>(state);
    std::string err;
    if (!st.session().Evaluate(static_cast<std::int32_t>(token), &err)) {
      throw std::runtime_error("Laguna decode failed: " + err);
    }
    st.set_position(st.position() + 1);
  }
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return dynamic_cast<const LagunaTextRunnerState&>(state).position();
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const std::size_t bytes = dynamic_cast<const LagunaTextRunnerState&>(state)
                                  .session()
                                  .SnapshotPayloadBytes();
    if (bytes == 0)
      throw std::runtime_error("Laguna snapshot has no computed state");
    return bytes;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }

  // ISnapshotCapable: native snapshot/fork contract (OOP Task 2).
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& st = dynamic_cast<const LagunaTextRunnerState&>(state);
    if (st.position() != st.session().Length())
      throw std::logic_error(
          "Laguna snapshot position does not match the computed KV length");
    std::string err;
    auto snapshot = st.session().SaveSnapshot(&err);
    if (snapshot == nullptr)
      throw std::runtime_error("Laguna snapshot failed: " + err);
    return std::make_unique<LagunaTextRunnerSnapshot>(
        model_, std::move(snapshot), st.session().Length());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* typed =
        dynamic_cast<const LagunaTextRunnerSnapshot*>(&snapshot);
    if (typed == nullptr || typed->model.get() != model_.get() ||
        typed->snapshot == nullptr)
      throw std::invalid_argument(
          "Laguna snapshot does not belong to this model");
    auto& st = dynamic_cast<LagunaTextRunnerState&>(state);
    std::string err;
    if (!st.session().RestoreSnapshot(*typed->snapshot, &err)) {
      st.set_position(0);
      throw std::runtime_error("Laguna snapshot restore failed: " + err);
    }
    st.set_position(typed->position);
  }

private:
  std::shared_ptr<LagunaModel> model_;
  std::uint32_t max_context_{0};
  std::vector<std::int32_t> turn_stops_;
};

// ---------------------------------------------------------------------------
// Inkling-2 chat template (compiled port).
//
// The model ships its reference Jinja template as chat_template.jinja next to
// the weights (also embedded as GGUF `tokenizer.chat_template` metadata). The
// repo has no Jinja runtime - qwen/deepseek ports compile their templates the
// same way - so this is a faithful C++ port of that file:
//   * optional tool block first:
//     `<|message_system|>tool_declare<|content_xml|>{specs}<|end_message|>`
//   * `Thinking effort level: <n>` system block before the first non-system
//     message (level from request.reasoning.effort, default 0.9 = high),
//   * per-message `<|message_*|><|content_*|>...<|end_message|>` blocks with
//     the template's tool/assistant name-suffix and tool-call rules,
//   * `<|content_model_end_sampling|>` after each assistant message,
//   * no trailing generation prompt: the model emits `<|message_model|>`
//     itself as its first generated token.
// Thinking is always on for inkling (the template has no enable_thinking
// switch), so InitialOutputState stays kContent and thinking=off is not
// forced off here.
// ---------------------------------------------------------------------------
std::string InklingEffortLevelText(const ReasoningOptions& reasoning) {
  // Template effort_map: none 0.0, minimal 0.1, low 0.2, medium 0.7,
  // high 0.9, xhigh 0.99, max 0.99; undefined reasoning_effort means 0.9.
  // mbufo has no kNone effort ("none"/"off" only flips enabled, which this
  // template cannot express), so unset renders the 0.9 default.
  if (reasoning.enabled.has_value() && !*reasoning.enabled)
    return "0";
  if (!reasoning.effort.has_value())
    return "0.9";
  switch (*reasoning.effort) {
    case ReasoningEffort::kMinimal:
      return "0.1";
    case ReasoningEffort::kLow:
      return "0.2";
    case ReasoningEffort::kMedium:
      return "0.7";
    case ReasoningEffort::kHigh:
      return "0.9";
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      return "0.99";
  }
  return "0.9";
}

json::Value InklingSortedJson(const json::Value& value) {
  // Jinja tojson(sort_keys=True) spelling at every level; arrays keep order.
  if (value.is_object()) {
    auto members = value.members();
    std::sort(members.begin(), members.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    json::Value out = json::Value::object();
    for (auto& kv : members) {
      out.append_member(kv.first, InklingSortedJson(kv.second));
    }
    return out;
  }
  if (value.is_array()) {
    json::Value out = json::Value::array();
    for (const auto& item : value.items()) {
      out.push_back(InklingSortedJson(item));
    }
    return out;
  }
  return value;
}

json::Value InklingToolSpec(const tokenization::ChatTool& tool) {
  // fn = tool.function ?? tool; type defaults to "function". Keys are emitted
  // in sorted order with compact separators, matching tojson(sort_keys=True).
  json::Value params = json::Value::object();
  if (!tool.parameters_json.empty()) {
    try {
      params = InklingSortedJson(json::parse(tool.parameters_json));
      if (!params.is_object())
        params = json::Value::object();
    } catch (const std::exception&) {
      params = json::Value::object();
    }
  }
  json::Value spec = json::Value::object();
  spec.append_member("description", json::Value(tool.description));
  spec.append_member("name", json::Value(tool.name));
  spec.append_member("parameters", std::move(params));
  spec.append_member("type", json::Value("function"));
  return spec;
}

std::string InklingToolCallJson(
    const tokenization::ChatMessage::ToolCall& call) {
  // `{"name":<name>,"args":{<keys sorted>}}`, values as canonical JSON.
  std::vector<tokenization::ChatMessage::ToolArgument> args(
      call.arguments.begin(), call.arguments.end());
  std::sort(args.begin(), args.end(),
            [](const auto& a, const auto& b) { return a.name < b.name; });
  json::Value args_json = json::Value::object();
  for (const auto& arg : args) {
    if (arg.is_string) {
      args_json.append_member(arg.name, json::Value(arg.value));
    } else {
      try {
        args_json.append_member(arg.name, json::parse(arg.value));
      } catch (const std::exception&) {
        args_json.append_member(arg.name, json::Value(arg.value));
      }
    }
  }
  json::Value call_json = json::Value::object();
  call_json.append_member("name", json::Value(call.name));
  call_json.append_member("args", std::move(args_json));
  return call_json.dump();
}

std::optional<std::string> InklingRenderPrompt(const ChatRequest& request) {
  const auto tools =
      request.tool_choice == ChatRequest::ToolChoice::kNone
          ? std::span<const tokenization::ChatTool>{}
          : std::span<const tokenization::ChatTool>{request.tools};
  std::string out;
  if (!tools.empty()) {
    json::Value specs = json::Value::array();
    for (const auto& tool : tools) {
      specs.push_back(InklingToolSpec(tool));
    }
    out += "<|message_system|>tool_declare<|content_xml|>";
    out += specs.dump();
    out += "<|end_message|>";
  }
  const auto& messages = request.messages;
  const std::string effort_block =
      std::string("<|message_system|><|content_text|>Thinking effort level: ") +
      InklingEffortLevelText(request.reasoning) + "<|end_message|>";
  bool effort_emitted = false;
  for (const auto& message : messages) {
    const bool is_system = message.role == tokenization::ChatRole::kSystem ||
                           message.role == tokenization::ChatRole::kDeveloper;
    if (!effort_emitted && !is_system) {
      out += effort_block;
      effort_emitted = true;
    }
    std::string header;
    switch (message.role) {
      case tokenization::ChatRole::kSystem:
      case tokenization::ChatRole::kDeveloper:
        header = "<|message_system|>";
        break;
      case tokenization::ChatRole::kUser:
        header = "<|message_user|>";
        break;
      case tokenization::ChatRole::kAssistant:
        header = "<|message_model|>";
        break;
      case tokenization::ChatRole::kTool:
        header = "<|message_tool|>";
        break;
    }
    if (message.role == tokenization::ChatRole::kTool) {
      if (!message.name.empty()) {
        header += message.name;
      } else if (!message.tool_call_id.empty()) {
        for (const auto& prev : messages) {
          if (prev.role != tokenization::ChatRole::kAssistant)
            continue;
          for (const auto& prev_call : prev.tool_calls) {
            if (prev_call.id == message.tool_call_id &&
                !prev_call.name.empty()) {
              header += prev_call.name;
            }
          }
        }
      }
    } else if (message.role == tokenization::ChatRole::kAssistant &&
               !message.name.empty()) {
      header += message.name;
    }
    const bool is_assistant =
        message.role == tokenization::ChatRole::kAssistant;
    if (is_assistant && !message.thought.empty()) {
      out +=
          header + "<|content_thinking|>" + message.thought + "<|end_message|>";
    }
    for (std::size_t img_i = 0; img_i < message.images.size(); ++img_i) {
      out += header + "<|content_image|>";
      out += "<|unused_200054|><|end_message|>";
    }
    const std::string content =
        is_system ? message.content + message.framing_suffix : message.content;
    if (!content.empty() || (message.images.empty() &&
                             !(is_assistant && (!message.tool_calls.empty() ||
                                                !message.thought.empty())))) {
      out += header + "<|content_text|>" + content + "<|end_message|>";
    }
    if (is_assistant) {
      for (const auto& call : message.tool_calls) {
        if (!message.name.empty() && message.name != call.name) {
          return std::nullopt;
        }
        out += std::string("<|message_model|>") + call.name +
               "<|content_invoke_tool_json|>" + InklingToolCallJson(call) +
               "<|end_message|>";
      }
      out += "<|content_model_end_sampling|>";
    }
  }
  if (!effort_emitted) {
    out += effort_block;
  }
  return out;
}

void LogInklingTemplateSource(const InklingModel& model) {
  // The renderer above is a compiled port of the model's chat_template.jinja
  // (sibling of the weights, also in GGUF `tokenizer.chat_template`); there
  // is no Jinja runtime to interpret the file, so this only records which
  // reference copy was found for operators comparing template revisions.
  std::string source = "compiled-port";
  if (!model.ModelPath().empty()) {
    std::error_code ec;
    const auto sibling =
        std::filesystem::path(model.ModelPath()).parent_path() /
        "chat_template.jinja";
    if (std::filesystem::exists(sibling, ec)) {
      source += " file=" + sibling.string();
    } else {
      source += " file-missing";
    }
  }
  if (const auto gguf_template = model.GgufChatTemplate()) {
    source += " gguf_template_bytes=" + std::to_string(gguf_template->size());
  } else {
    source += " gguf-template-missing";
  }
  Logger::Info("loader", "event=inkling_template source=" + source);
}

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeLagunaRunner(
    std::shared_ptr<models::laguna::Model> model, std::uint32_t max_context) {
  return std::make_shared<LagunaTextRunner>(std::move(model), max_context);
}

#endif

}  // namespace mbufo::server
