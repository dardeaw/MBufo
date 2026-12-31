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
#include "src/cli/serve/logging.hpp"
#include "src/cli/serve/npu_warmup.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/cli/serve/text_model_runner.hpp"
#include "src/core/crypto/sha256.hpp"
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
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/inkling/engine.hpp"
#include "src/models/inkling/contract_descriptors.hpp"
#include "src/models/laguna/engine.hpp"
#include "src/models/llama/engine.hpp"
#include "src/models/qwen/continuation_adapter.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/dflash.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen38_flash_next/continuation_adapter.hpp"
#include "src/models/qwen38_flash_next/engine.hpp"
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
using InklingModel = models::inkling::Model;
using InklingSession = models::inkling::Session;
constexpr std::string_view kInklingStateAbi = "mbufo.inkling.state.v1";

std::string InklingEffortLevelText(const ReasoningOptions& reasoning,
                                   ReasoningEffort default_effort) {
  // Template effort_map: none 0.0, minimal 0.1, low 0.2, medium 0.7,
  // high 0.9, xhigh 0.99, max 0.99; undefined reasoning_effort means the
  // model default.
  // mbufo has no kNone effort ("none"/"off" only flips enabled, which this
  // template cannot express), so unset renders that default.
  if (reasoning.enabled.has_value() && !*reasoning.enabled)
    return "0";
  switch (reasoning.effort.value_or(default_effort)) {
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

std::optional<std::string> InklingRenderPrompt(const ChatRequest& request,
                                               ReasoningEffort default_effort) {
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
      InklingEffortLevelText(request.reasoning, default_effort) +
      "<|end_message|>";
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

class InklingTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  InklingTextRunnerSnapshot(
      std::shared_ptr<InklingModel> model,
      std::unique_ptr<models::inkling::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    return snapshot ? snapshot->PayloadBytes() : 0;
  }

  std::shared_ptr<InklingModel> model;
  std::unique_ptr<models::inkling::SessionSnapshot> snapshot;
  std::size_t position{0};
};

class InklingTextRunnerState final : public TextRunnerState {
public:
  explicit InklingTextRunnerState(const std::shared_ptr<InklingModel>& model) {
    std::string error;
    session_ = model->CreateSession(&error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Inkling session: " + error);
    }
  }
  void SetCancellationCheck(const CancellationCheck&) override {}
  void Invalidate() noexcept override { position_ = 0; }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {};
  }
  [[nodiscard]] InklingSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  // Where this request's generated tokens start in the session history
  // (fixed at the first decode step, reset when the state is leased).
  [[nodiscard]] bool generation_started() const noexcept {
    return gen_started_;
  }
  [[nodiscard]] std::size_t generation_start() const noexcept {
    return gen_start_;
  }
  void start_generation(std::size_t at) noexcept {
    gen_start_ = at;
    gen_started_ = true;
  }
  void reset_generation() noexcept { gen_started_ = false; }

private:
  std::unique_ptr<InklingSession> session_;
  std::size_t position_{0};
  std::size_t gen_start_{0};
  bool gen_started_{false};
};

class InklingTextRunner final : public HipTextModelRunner,
                                public ISnapshotCapable {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  // Batch capabilities exposed via B interfaces: several requests share one
  // forward pass, with or without another request's prefill chunk. With
  // DSpark, BatchedDecodeOps() drafts and verifies all proposals in one pass;
  // BatchedAdvanceOps() and MixedBatchOps() handle single-token advance and
  // merged advance + prefill chunk.
  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return &mixed_batch_;
  }
  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return use_dspark() ? &batched_decode_ : nullptr;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }

  static constexpr std::size_t kMaxBatchLanes = 16;

  struct BatchedDecodeImpl final : public BatchedDecodeCapable {
    const InklingTextRunner* owner;
    explicit BatchedDecodeImpl(const InklingTextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override {
      return kMaxBatchLanes;
    }
    [[nodiscard]] BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (decodes.size() < 2 || decodes.size() > kMaxBatchLanes)
        return BatchExecStatus::kRefused;
      if (owner->use_dspark()) {
        std::vector<TextDecodeStep> steps;
        steps.reserve(decodes.size());
        for (std::size_t at = 0; at < decodes.size();
             at += InklingSession::kMaxJointRounds) {
          const auto group = decodes.subspan(
              at,
              std::min(InklingSession::kMaxJointRounds, decodes.size() - at));
          if (group.size() == 1) {
            try {
              steps.push_back(owner->DecodeStep(
                  group[0].state.get(), group[0].max_tokens,
                  group[0].sampler.get()));
            } catch (...) {
              TextDecodeStep failed;
              failed.failure = std::current_exception();
              steps.push_back(std::move(failed));
            }
          } else {
            auto part = owner->SpeculativeBatch(group);
            std::ranges::move(part, std::back_inserter(steps));
          }
        }
        *steps_out = std::move(steps);
        return BatchExecStatus::kExecuted;
      }
      std::vector<TextRunnerAdvance> advances;
      std::vector<std::exception_ptr> failures(decodes.size());
      auto steps = owner->SelectBatch(decodes, failures, advances);
      if (!advances.empty() &&
          owner->batched_advance_.AdvanceBatch(advances) ==
              BatchExecStatus::kRefused) {
        for (const auto& a : advances) {
          try {
            owner->Advance(a.state.get(), a.token);
          } catch (...) {
            if (!a.failure) throw;
            *a.failure = std::current_exception();
          }
        }
      }
      SettleBatch(steps, failures, advances.size());
      *steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };

  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const InklingTextRunner* owner;
    explicit BatchedAdvanceImpl(const InklingTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.size() < 2 || advances.size() > kMaxBatchLanes) {
        return BatchExecStatus::kRefused;
      }
      std::vector<InklingSession*> lanes;
      std::vector<std::int32_t> tokens;
      for (const auto& advance : advances) {
        if (advance.token > static_cast<TextRunnerToken>(
                                std::numeric_limits<std::int32_t>::max())) {
          return BatchExecStatus::kRefused;
        }
        lanes.push_back(
            &dynamic_cast<InklingTextRunnerState&>(advance.state.get())
                 .session());
        tokens.push_back(static_cast<std::int32_t>(advance.token));
      }
      std::string error;
      const auto status = InklingSession::AdvanceBatchWithChunk(
          lanes, tokens, nullptr, {}, &error);
      if (status != BatchExecStatus::kExecuted) {
        if (status == BatchExecStatus::kRefused) {
          return BatchExecStatus::kRefused;
        }
        const auto failure = std::make_exception_ptr(
            std::runtime_error("Inkling batch decode failed: " + error));
        for (const auto& advance : advances) {
          if (!advance.failure)
            std::rethrow_exception(failure);
          *advance.failure = failure;
        }
        return BatchExecStatus::kError;
      }
      for (const auto& advance : advances) {
        auto& st =
            dynamic_cast<InklingTextRunnerState&>(advance.state.get());
        st.set_position(st.position() + 1);
      }
      return BatchExecStatus::kExecuted;
    }
  };

  struct MixedBatchImpl final : public MixedBatchCapable {
    const InklingTextRunner* owner;
    explicit MixedBatchImpl(const InklingTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      auto& chunk = dynamic_cast<InklingTextRunnerState&>(prefill_state);
      if (advances.empty() || advances.size() > kMaxBatchLanes ||
          offset != chunk.position() || offset >= prompt.size() ||
          max_input_tokens == 0)
        return BatchExecStatus::kRefused;
      const std::size_t consumed =
          std::min(max_input_tokens, prompt.size() - offset);
      const std::size_t next_position = offset + consumed;
      if (next_position > owner->max_context_)
        return BatchExecStatus::kRefused;
      std::vector<InklingSession*> lanes;
      std::vector<std::int32_t> tokens;
      for (const auto& advance : advances) {
        if (advance.token > static_cast<TextRunnerToken>(
                                std::numeric_limits<std::int32_t>::max()))
          return BatchExecStatus::kRefused;
        auto& lane =
            dynamic_cast<InklingTextRunnerState&>(advance.state.get());
        if (&lane == &chunk)
          return BatchExecStatus::kRefused;
        lanes.push_back(&lane.session());
        tokens.push_back(static_cast<std::int32_t>(advance.token));
      }
      std::vector<std::int32_t> prefix;
      prefix.reserve(next_position);
      for (std::size_t i = 0; i < next_position; ++i)
        prefix.push_back(static_cast<std::int32_t>(prompt[i]));
      std::string error;
      const auto status = InklingSession::AdvanceBatchWithChunk(
          lanes, tokens, &chunk.session(), prefix, &error);
      if (status != BatchExecStatus::kExecuted) {
        if (status == BatchExecStatus::kRefused)
          return BatchExecStatus::kRefused;
        chunk.set_position(0);
        const auto failure = std::make_exception_ptr(
            std::runtime_error("Inkling mixed advance failed: " + error));
        for (std::size_t i = 0; i < advances.size(); ++i) {
          if (i < advance_failures.size())
            advance_failures[i] = failure;
        }
        return BatchExecStatus::kError;
      }
      for (std::size_t i = 0; i < advances.size(); ++i) {
        if (i < advance_failures.size())
          advance_failures[i] = nullptr;
        auto& lane =
            dynamic_cast<InklingTextRunnerState&>(advances[i].state.get());
        lane.set_position(lane.position() + 1);
      }
      chunk.set_position(next_position);
      if (next_position == prompt.size())
        (void)chunk.session().MarkFrontier();
      chunk_step = {.consumed_tokens = consumed,
                    .decode_ready = next_position == prompt.size()};
      static const bool trace =
          std::getenv("MBUFO_INKLING_MIXED_TRACE") != nullptr;
      if (trace)
        std::fprintf(stderr, "[inkling-mixed] lanes=%zu chunk=%zu offset=%zu\n",
                     advances.size(), consumed, offset);
      return BatchExecStatus::kExecuted;
    }

    [[nodiscard]] BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode> decodes,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step,
        std::vector<TextDecodeStep>* decode_steps_out) const override {
      auto& chunk = dynamic_cast<InklingTextRunnerState&>(prefill_state);
      if (decodes.empty() || decodes.size() > kMaxBatchLanes ||
          offset != chunk.position() || offset >= prompt.size() ||
          max_input_tokens == 0 ||
          offset + std::min(max_input_tokens, prompt.size() - offset) >
              owner->max_context_)
        return BatchExecStatus::kRefused;
      std::vector<TextRunnerAdvance> advances;
      std::vector<std::exception_ptr> failures(decodes.size());
      auto steps = owner->SelectBatch(decodes, failures, advances);
      bool merged = false;
      if (!advances.empty()) {
        std::vector<std::exception_ptr> merged_failures(advances.size());
        const auto status = AdvanceBatchWithPrefillChunk(
            advances, merged_failures, prefill_state, prompt, offset,
            max_input_tokens, chunk_step);
        if (status == BatchExecStatus::kExecuted) {
          merged = true;
        } else if (status == BatchExecStatus::kRefused) {
          // The tokens are drawn already: finish them without the chunk.
          for (const auto& a : advances) {
            try {
              owner->Advance(a.state.get(), a.token);
            } catch (...) {
              if (!a.failure) throw;
              *a.failure = std::current_exception();
            }
          }
        } else {
          std::rethrow_exception(merged_failures.front());
        }
      }
      if (!merged)
        chunk_step = owner->Prefill(prefill_state, prompt, offset,
                                    max_input_tokens);
      SettleBatch(steps, failures, advances.size() + (merged ? 1 : 0));
      *decode_steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return mbufo::models::inkling::DecodeKernel();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kInkling;
  }
  InklingTextRunner(std::shared_ptr<InklingModel> model,
                    std::uint32_t max_context,
                    std::string dspark_model_path = {},
                    std::uint32_t max_draft_tokens = 0)
      : model_(std::move(model)),
        max_context_(max_context),
        dspark_model_path_(std::move(dspark_model_path)),
        max_draft_tokens_(max_draft_tokens) {
    LogInklingTemplateSource(*model_);
    for (const char* marker : {"</assistant>", "\u3008|EOS|\u3009"}) {
      if (const auto id = model_->tokenizer().FindSpecialToken(marker)) {
        turn_stops_.push_back(static_cast<std::int32_t>(*id));
      }
    }
    const auto special = [&](const char* name) {
      const auto id = model_->tokenizer().FindSpecialToken(name);
      return id ? static_cast<std::int32_t>(*id) : std::int32_t{-1};
    };
    tok_end_message_ = special("<|end_message|>");
    tok_message_model_ = special("<|message_model|>");
    tok_content_text_ = special("<|content_text|>");
    tok_thinking_ = special("<|content_thinking|>");
    tok_invoke_ = special("<|content_invoke_tool_json|>");
    guard_boundary_ = {tok_end_message_, tok_message_model_};
    structure_guard_ =
        core::engine::ProcessRuntimeConfig().scheduler.inkling_structure_guard &&
        tok_end_message_ >= 0 && tok_message_model_ >= 0 &&
        tok_content_text_ >= 0 && tok_thinking_ >= 0;
  }
  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kInklingStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_dspark(),
                .batched_multi_token_decode = use_dspark(),
                .batched_multi_token_decode_max_width =
                    use_dspark() ? kMaxBatchLanes : 0,
                .prefix_reuse = true,
                .mixed_prefill_decode = true,
                .prefill_checkpoint_interval = model_->MaxPrefillStep(),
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
    // Use the tokenizer's per-token copy directly (Laguna pattern), not
    // Model::Decode(span): the span API rebuilds a vector and re-enters
    // the full decode path per token, which is what stalled eager
    // vocabulary preparation at load time and got this disabled. Without
    // a vocabulary BindConstraint throws and every tool request silently
    // degrades to unconstrained generation, under which this model
    // narrates intent instead of invoking.
    return std::make_shared<const sampling::ConstraintVocabulary>(
        model_->VocabSize(),
        [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              model_->tokenizer().DecodeTokenCopy(id),
              model_->IsStopToken(static_cast<std::int32_t>(id))};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->VocabSize();
  }
  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    auto cap = mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kInkling);
    // Neutrino-2 thinks at length; low effort answers in far fewer tokens.
    if (model_->weights().config.trellis_experts)
      cap.default_effort = ReasoningEffort::kLow;
    return cap;
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"<|content_thinking|>", "<|end_message|>", {}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::inkling::DescribeAttentionGeometry(*model_),
        models::inkling::DescribeAttentionKernels(),
        models::inkling::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto moe_geom = models::inkling::DescribeMoeGeometry(*model_);
    const bool is_moe = moe_geom.moe_layers > 0;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "inkling";
    d.moe = is_moe;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    if (is_moe) {
      d.moe_geometry = moe_geom;
      d.moe_kernels = models::inkling::DescribeMoeKernels();
    }
    d.continuation = {
        ContinuationFeature::Yes(), ContinuationFeature::Yes(),
        ContinuationFeature::No("runner-level snapshot only; no cache::Adapter")};
    if (model_->fusion_active())
      d.fusion = models::inkling::DescribeFusionSpec(*model_);
    return d;
  }
  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    for (const std::int32_t id : model_->Tokenize(text, true)) {
      tokens.push_back(static_cast<TextRunnerToken>(id));
    }
    return tokens;
  }
  struct InklingImageContext final : TextPromptContext {
    std::vector<InklingSession::ImageInjection> images;
  };
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    return Render(request, nullptr);
  }
  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    auto context = std::make_shared<InklingImageContext>();
    auto tokens = Render(request, context.get());
    if (!tokens.has_value())
      return std::nullopt;
    if (context->images.empty())
      return TextPreparedPrompt{std::move(*tokens), {}, 0};
    return TextPreparedPrompt{std::move(*tokens), std::move(context), 0};
  }
  /// The request's prompt tokens, with one placeholder per image token. With
  /// `context`, also encodes the images.
  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> Render(
      const ChatRequest& request, InklingImageContext* context) const {
    using models::inkling::VisionEncoder;
    const auto prompt =
        InklingRenderPrompt(request, reasoning_capability().default_effort);
    if (!prompt.has_value() || prompt->empty())
      return std::nullopt;
    auto tokens = Tokenize(*prompt);
    if (std::ranges::all_of(request.messages,
                            [](const auto& m) { return m.images.empty(); }))
      return tokens;
    if (!model_->HasVision()) {
      throw std::invalid_argument(
          "image input requires a matching --mmproj BF16 sidecar");
    }
    const auto img_tok =
        model_->tokenizer().FindSpecialToken("<|unused_200054|>");
    const auto img_open =
        model_->tokenizer().FindSpecialToken("<|content_image|>");
    if (!img_tok.has_value() || !img_open.has_value())
      throw std::runtime_error("missing image tokens in the tokenizer");
    std::vector<TextRunnerToken> out;
    std::vector<std::uint8_t> identity;
    std::size_t scan = 0;
    for (const auto& message : request.messages) {
      for (const auto& part : message.images) {
        while (scan < tokens.size() &&
               !(tokens[scan] == static_cast<TextRunnerToken>(*img_tok) &&
                 scan != 0 &&
                 tokens[scan - 1] == static_cast<TextRunnerToken>(*img_open)))
          out.push_back(tokens[scan++]);
        if (scan == tokens.size() || !part.bytes)
          throw std::runtime_error("inkling vision placeholder mismatch");
        const core::Image image = core::DecodeImage(*part.bytes);
        const auto count =
            VisionEncoder::GridFor(image.width, image.height).Tokens();
        if (context != nullptr) {
          InklingSession::ImageInjection injection;
          injection.offset = static_cast<std::uint32_t>(out.size());
          std::string error;
          if (!model_->EncodeImage(image, &injection.embeds, &error))
            throw std::runtime_error("inkling vision encode failed: " + error);
          crypto::Sha256Hasher hasher;
          const std::uint32_t dims[2] = {image.width, image.height};
          hasher.Update(
              {reinterpret_cast<const std::uint8_t*>(dims), sizeof dims});
          hasher.Update(image.pixels);
          const auto digest = hasher.Finish();
          injection.identity.assign(digest.begin(), digest.end());
          context->cache_prefixes.push_back({out.size(), identity});
          identity.insert(identity.end(), digest.begin(), digest.end());
          context->images.push_back(std::move(injection));
        }
        out.insert(out.end(), count, static_cast<TextRunnerToken>(*img_tok));
        ++scan;
      }
    }
    out.insert(out.end(), tokens.begin() + static_cast<std::ptrdiff_t>(scan),
               tokens.end());
    if (context != nullptr)
      context->cache_identity = std::move(identity);
    return out;
  }
  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& st = dynamic_cast<InklingTextRunnerState&>(state);
    st.reset_generation();
    // A retained session that generated beyond its prompt frontier goes back
    // to the frontier now, so an exact prompt hit decodes from the prompt's
    // logits and a partial hit prefills from the frontier. The position is
    // left to the pool: it is 0 on a cold assignment (the cache resets the
    // state after or before this call) and Prefill / the first decode step
    // set it from the session.
    if (st.session().FrontierActive() &&
        st.session().Length() != st.session().CheckpointLength()) {
      std::string rewind_error;
      (void)st.session().RewindToFrontier(&rewind_error);
    }
    if (!context) {
      st.session().SetImageInjections({});
      return;
    }
    const auto* ic = dynamic_cast<const InklingImageContext*>(context.get());
    if (ic == nullptr) {
      throw std::invalid_argument("invalid Inkling prompt context");
    }
    st.session().SetImageInjections(ic->images);
  }
  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest&) const override {
    return TextGenerationBackend::InitialOutputState::kContent;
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
    return std::make_unique<InklingTextRunnerState>(model_);
  }
  [[nodiscard]] bool IsTurnStopToken(std::int32_t token) const noexcept {
    if (model_->IsStopToken(token))
      return true;
    return std::ranges::find(turn_stops_, token) != turn_stops_.end();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& st = dynamic_cast<InklingTextRunnerState&>(state);
    static const bool reuse_trace =
        std::getenv("MBUFO_INKLING_REUSE_TRACE") != nullptr;
    if (reuse_trace) {
      std::fprintf(stderr,
                   "[inkling-reuse] prefill session=%p offset=%zu prompt=%zu "
                   "position=%zu "
                   "length=%u frontier=%d checkpoint=%u max=%zu\n",
                   static_cast<const void*>(&st.session()), offset,
                   prompt.size(), st.position(), st.session().Length(),
                   st.session().FrontierActive() ? 1 : 0,
                   st.session().CheckpointLength(), max_input_tokens);
    }
    if (offset != st.position()) {
      // A retained session continues from its prompt frontier: generated
      // tokens beyond it are discarded and the frontier state restored.
      std::string rewind_error;
      if (offset == 0) {
        // Cold start on a leased state: Sync restarts the stream.
        st.set_position(0);
      } else if (st.session().FrontierActive() &&
                 offset == st.session().CheckpointLength() &&
                 (st.session().Length() == offset ||
                  st.session().RewindToFrontier(&rewind_error))) {
        st.set_position(offset);
      } else {
        throw std::logic_error(
            "Inkling prefill offset does not match retained state");
      }
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Inkling prefill has no remaining input");
    }
    std::size_t consumed = std::min(max_input_tokens, prompt.size() - offset);
    consumed = std::min<std::size_t>(
        consumed,
        st.session().PrefillStep(static_cast<std::uint32_t>(consumed)));
    const std::size_t next_position = offset + consumed;
    if (next_position > max_context_) {
      throw std::runtime_error("Inkling prompt exceeds the served context");
    }
    std::vector<std::int32_t> prefix;
    prefix.reserve(next_position);
    for (std::size_t i = 0; i < next_position; ++i) {
      prefix.push_back(static_cast<std::int32_t>(prompt[i]));
    }
    std::string err;
    if (!st.session().Sync(prefix, &err)) {
      st.set_position(0);
      throw std::runtime_error("Inkling prefill failed: " + err);
    }
    st.set_position(next_position);
    if (next_position == prompt.size())
      (void)st.session().MarkFrontier();
    return {.consumed_tokens = consumed,
            .decode_ready = next_position == prompt.size()};
  }
  // Message structure without a tool grammar. The model ends a thinking
  // message with <|end_message|> and must continue with a new
  // <|message_model|> header; skipping it (seen with --think off and no
  // tools) leaves it in a degenerate state that emits runs of
  // <|end_message|>, stray tokens and never the turn end. The tool grammar
  // enforces this for requests with tools; here the runner forces the header
  // after a thinking message and ends the turn after a text message.
  // Generation starts where the session history ends once the prompt is in.
  static void EnsureGeneration(InklingTextRunnerState& st) {
    if (!st.generation_started()) {
      st.start_generation(st.session().Length());
      st.session().ResetDraftStats();
      st.set_position(st.session().Length());
    }
  }
  enum class Guard { kNone, kForce, kStop, kRestrict };
  [[nodiscard]] Guard GuardAction(InklingTextRunnerState& st,
                                  const sampling::SamplerState& sampler,
                                  std::int32_t* forced = nullptr) const {
    if (!structure_guard_ || !st.stop_at_eos() ||
        sampler.config().constraint != nullptr) {
      return Guard::kNone;
    }
    const auto history = st.session().History();
    const std::size_t start = st.generation_start();
    const std::size_t n = history.size();
    // A reply always opens with the assistant header. Sampled requests used to
    // draw a stray token here and right after it; the first token is forced
    // and the one after the header is restricted to the two message kinds a
    // grammar-free reply may start with.
    if (n == start) {
      if (forced != nullptr)
        *forced = tok_message_model_;
      return Guard::kForce;
    }
    if (n < start)
      return Guard::kNone;
    if (n == start + 1 && history[n - 1] == tok_message_model_) {
      return Guard::kRestrict;
    }
    // 1 = the message ending at index `end` is a thinking message.
    const auto thinking_ended = [&](std::size_t end) {
      for (std::size_t i = end; i-- > start;) {
        const std::int32_t t = history[i];
        if (t == tok_thinking_)
          return true;
        if (t == tok_content_text_ || t == tok_invoke_)
          return false;
      }
      return false;
    };
    const std::int32_t last = history[n - 1];
    if (last == tok_end_message_) {
      if (thinking_ended(n - 1)) {
        if (forced != nullptr)
          *forced = tok_message_model_;
        return Guard::kForce;
      }
      return Guard::kStop;
    }
    // The header that follows a thinking message must open a text message
    // (no tools can be called without a grammar).
    if (last == tok_message_model_ && n >= start + 2 &&
        history[n - 2] == tok_end_message_ && thinking_ended(n - 2)) {
      if (forced != nullptr)
        *forced = tok_content_text_;
      return Guard::kForce;
    }
    return Guard::kNone;
  }
  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& st = dynamic_cast<InklingTextRunnerState&>(state);
    EnsureGeneration(st);
    if (st.position() >= max_context_)
      return {.stop = true, .piece = {}};
    std::int32_t forced = -1;
    switch (GuardAction(st, sampler, &forced)) {
      case Guard::kForce:
        return {
            .stop = false,
            .token = static_cast<TextRunnerToken>(forced),
            .piece = model_->Decode(std::span<const std::int32_t>(&forced, 1))};
      case Guard::kStop:
        return {.stop = true, .token = 0, .piece = {}};
      case Guard::kRestrict: {
        const auto raw = st.session().Logits();
        if (raw.empty())
          throw std::runtime_error("Inkling token selection has no logits");
        std::vector<float> masked(raw.size(),
                                  -std::numeric_limits<float>::infinity());
        masked[static_cast<std::size_t>(tok_thinking_)] =
            raw[static_cast<std::size_t>(tok_thinking_)];
        masked[static_cast<std::size_t>(tok_content_text_)] =
            raw[static_cast<std::size_t>(tok_content_text_)];
        const auto choice = static_cast<std::int32_t>(sampler.Sample(masked));
        return {
            .stop = false,
            .token = static_cast<TextRunnerToken>(choice),
            .piece = model_->Decode(std::span<const std::int32_t>(&choice, 1))};
      }
      case Guard::kNone:
        break;
    }
    const auto logits = st.session().Logits();
    if (logits.empty())
      throw std::runtime_error("Inkling token selection has no logits");
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto logprobs = sampling::CollectLogprobs(
        logits, static_cast<sampling::TokenId>(token),
        sampler.config().logprobs);
    if (st.stop_at_eos() && IsTurnStopToken(token)) {
      return {.stop = true,
              .token = static_cast<TextRunnerToken>(token),
              .piece = {},
              .logprobs = std::move(logprobs)};
    }
    return {
        .stop = false,
        .token = static_cast<TextRunnerToken>(token),
        .piece = model_->Decode(std::span<const std::int32_t>(&token, 1)),
        .logprobs = std::move(logprobs),
    };
  }
  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& st = dynamic_cast<InklingTextRunnerState&>(state);
    std::string err;
    if (!st.session().Evaluate(static_cast<std::int32_t>(token), &err)) {
      throw std::runtime_error("Inkling decode failed: " + err);
    }
    st.set_position(st.position() + 1);
  }
  // Sampled requests speculate losslessly (SpeculativeRoundSampled); the step
  // falls back to one token wherever a constraint or forced token applies.
  [[nodiscard]] bool SupportsConstrainedSpeculative() const noexcept override {
    return use_dspark();
  }
  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& st = dynamic_cast<InklingTextRunnerState&>(state);
    const auto plan = PlanRound(st, max_tokens, sampler);
    if (!plan.draft)
      return DecodeSingleStep(state, sampler);
    if (st.position() >= max_context_)
      return {.stop = true};
    const bool greedy = plan.greedy;
    const auto boundary = plan.boundary;
    const std::uint32_t n_draft = static_cast<std::uint32_t>(
        std::min<std::size_t>(max_draft_tokens_, max_tokens - 1));
    std::vector<std::int32_t> block;
    std::string error;
    bool round_ok = false;
    {
      InklingSession::JointRound round;
      round.session = &st.session();
      round.max_draft = n_draft;
      round.boundary = boundary;
      st.session().SetGreedyLogprobs(sampler.config().logprobs);
      std::optional<sampling::SamplerState> working;
      if (!greedy)
        round.sampler = &working.emplace(sampler);
      const auto round_status =
          InklingSession::SpeculativeRoundBatch(std::span(&round, 1), &error);
      if (round_status == BatchExecStatus::kExecuted) {
        if (working)
          sampler.CopyDrawStateFrom(*working);
        return FinishRound(st, round.out);
      }
      if (round_status != BatchExecStatus::kRefused)
        throw std::runtime_error("Inkling speculative decode failed: " + error);
    }
    if (greedy) {
      st.session().SetGreedyLogprobs(sampler.config().logprobs);
      round_ok =
          st.session().SpeculativeRound(n_draft, &block, &error, boundary);
    } else {
      // Sampled requests: lossless speculative sampling against a working
      // copy of the sampler; publish only the RNG / deferred residual draw.
      sampling::SamplerState working = sampler;
      round_ok = st.session().SpeculativeRoundSampled(n_draft, working, &block,
                                                      &error, boundary);
      sampler.CopyDrawStateFrom(working);
    }
    if (!round_ok || block.empty()) {
      throw std::runtime_error("Inkling speculative decode failed: " + error);
    }
    return FinishRound(st, block);
  }
  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }
  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return dynamic_cast<const InklingTextRunnerState&>(state).position();
  }
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& st = dynamic_cast<const InklingTextRunnerState&>(state);
    return st.session().SnapshotBytes(
        static_cast<std::uint32_t>(st.position()));
  }
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& st = dynamic_cast<const InklingTextRunnerState&>(state);
    const auto pos = static_cast<std::uint32_t>(st.position());
    std::string error;
    auto snap = st.session().SaveSnapshot(pos, &error);
    if (!snap) {
      throw std::runtime_error("Inkling snapshot failed: " + error);
    }
    return std::make_unique<InklingTextRunnerSnapshot>(model_, std::move(snap),
                                                       pos);
  }
  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* inkling_snap =
        dynamic_cast<const InklingTextRunnerSnapshot*>(&snapshot);
    if (inkling_snap == nullptr || inkling_snap->model != model_ ||
        !inkling_snap->snapshot) {
      throw std::invalid_argument(
          "Inkling snapshot does not belong to this model");
    }
    auto& st = dynamic_cast<InklingTextRunnerState&>(state);
    st.reset_generation();
    std::string error;
    if (!st.session().RestoreSnapshot(*inkling_snap->snapshot, &error)) {
      throw std::runtime_error("Inkling snapshot restore failed: " + error);
    }
    st.set_position(inkling_snap->position);
  }

private:
  struct RoundPlan {
    bool draft{false};
    bool greedy{false};
    std::span<const std::int32_t> boundary;
  };
  // Whether a request may draft now, and the tokens its round must stop at.
  // The sampled round draws every verify row through the request sampler, so
  // tool grammars and reasoning budgets hold inside a round; the greedy round
  // compares device argmaxes and only serves requests without them.
  [[nodiscard]] RoundPlan PlanRound(
      InklingTextRunnerState& st, std::size_t max_tokens,
      const sampling::SamplerState& sampler) const {
    if (!use_dspark() || max_tokens <= 1 || sampler.ForcedToken().has_value())
      return {};
    EnsureGeneration(st);
    if (st.position() < max_context_ &&
        GuardAction(st, sampler) != Guard::kNone)
      return {};
    const bool constrained = sampler.config().constraint != nullptr;
    // Rounds stop after a message end so the guard can steer it, and after the
    // assistant header so the next token goes through the guard's restriction.
    const bool guarded = structure_guard_ && st.stop_at_eos() && !constrained;
    return {
        .draft = true,
        .greedy = sampler.config().can_use_unmodified_argmax() &&
                  !constrained && sampler.config().reasoning_budget == nullptr,
        .boundary = guarded ? std::span<const std::int32_t>(guard_boundary_)
                    : constrained ? std::span<const std::int32_t>(turn_stops_)
                                  : std::span<const std::int32_t>{}};
  }
  // Turns the tokens a round committed into the request's step.
  [[nodiscard]] TextDecodeStep FinishRound(
      InklingTextRunnerState& st, std::span<const std::int32_t> block) const {
    TextDecodeStep step;
    const std::uint32_t drafted = st.session().LastDraftCount();
    step.draft_rounds = drafted > 0 ? 1 : 0;
    step.draft_tokens = drafted;
    step.draft_accepted_tokens = block.size() - 1;
    bool stop = false;
    step.selections.reserve(block.size());
    const auto& round_logprobs = st.session().LastRoundLogprobs();
    std::size_t lp_index = 0;
    for (const std::int32_t tok : block) {
      auto logprobs = lp_index < round_logprobs.size()
                          ? std::optional(round_logprobs[lp_index])
                          : std::nullopt;
      ++lp_index;
      if (st.stop_at_eos() && IsTurnStopToken(tok)) {
        step.terminal_logprobs = std::move(logprobs);
        stop = true;
        break;
      }
      step.selections.push_back(TextDecodeSelection{
          .stop = false,
          .token = static_cast<TextRunnerToken>(tok),
          .piece = model_->Decode(std::span<const std::int32_t>(&tok, 1)),
          .logprobs = std::move(logprobs),
      });
    }
    st.set_position(st.position() + step.selections.size());
    step.stop = stop;
    return step;
  }
  // One drafted token block per request, all verified in one pass. Requests
  // that may not draft now join it with their next token alone.
  [[nodiscard]] std::vector<TextDecodeStep> SpeculativeBatch(
      std::span<const TextRunnerDecode> decodes) const {
    const std::size_t n = decodes.size();
    std::vector<TextDecodeStep> steps(n);
    std::vector<std::exception_ptr> failures(n);
    std::vector<InklingSession::JointRound> rounds;
    std::vector<std::size_t> lane_of;
    std::vector<std::optional<sampling::SamplerState>> working(n);
    for (std::size_t i = 0; i < n; ++i) {
      try {
        auto& st =
            dynamic_cast<InklingTextRunnerState&>(decodes[i].state.get());
        auto& sampler = decodes[i].sampler.get();
        const auto plan = PlanRound(st, decodes[i].max_tokens, sampler);
        if (plan.draft && st.position() >= max_context_) {
          steps[i].stop = true;
          continue;
        }
        InklingSession::JointRound round;
        round.session = &st.session();
        if (plan.draft) {
          round.max_draft = static_cast<std::uint32_t>(std::min<std::size_t>(
              max_draft_tokens_, decodes[i].max_tokens - 1));
          round.boundary = plan.boundary;
          st.session().SetGreedyLogprobs(sampler.config().logprobs);
          if (!plan.greedy)
            round.sampler = &working[i].emplace(sampler);
        } else {
          auto selection = SelectNext(st, sampler);
          if (selection.stop) {
            steps[i].stop = true;
            steps[i].terminal_logprobs = std::move(selection.logprobs);
            continue;
          }
          round.token = static_cast<std::int32_t>(selection.token);
          steps[i].selections.push_back(std::move(selection));
        }
        rounds.push_back(std::move(round));
        lane_of.push_back(i);
      } catch (...) {
        failures[i] = std::current_exception();
      }
    }
    std::string error;
    const auto round_status =
        rounds.size() > 1
            ? InklingSession::SpeculativeRoundBatch(rounds, &error)
            : BatchExecStatus::kRefused;
    const bool ok = round_status == BatchExecStatus::kExecuted;
    const bool refused = round_status == BatchExecStatus::kRefused;
    for (std::size_t r = 0; r < rounds.size(); ++r) {
      const std::size_t i = lane_of[r];
      auto& st = dynamic_cast<InklingTextRunnerState&>(decodes[i].state.get());
      auto& sampler = decodes[i].sampler.get();
      const bool drafts = rounds[r].max_draft != 0;
      try {
        if (ok) {
          if (!drafts) {
            st.set_position(st.position() + 1);
            continue;
          }
          if (working[i])
            sampler.CopyDrawStateFrom(*working[i]);
          steps[i] = FinishRound(st, rounds[r].out);
        } else if (rounds.size() == 1 || refused) {
          // Nothing moved: a lane finishes its step alone.
          if (drafts)
            steps[i] =
                DecodeSpeculativeImpl(st, decodes[i].max_tokens, sampler);
          else
            Advance(st, static_cast<TextRunnerToken>(rounds[r].token));
        } else {
          throw std::runtime_error("Inkling joint round failed: " + error);
        }
      } catch (...) {
        failures[i] = std::current_exception();
      }
    }
    SettleBatch(steps, failures, ok ? rounds.size() : 1);
    return steps;
  }
  // Draws the next token of every lane and lists the lanes that go on.
  [[nodiscard]] std::vector<TextDecodeStep> SelectBatch(
      std::span<const TextRunnerDecode> decodes,
      std::span<std::exception_ptr> failures,
      std::vector<TextRunnerAdvance>& advances) const {
    std::vector<TextDecodeStep> steps(decodes.size());
    advances.reserve(decodes.size());
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        auto selection =
            SelectNext(decodes[i].state.get(), decodes[i].sampler.get());
        if (selection.stop) {
          steps[i].stop = true;
          steps[i].terminal_logprobs = std::move(selection.logprobs);
          continue;
        }
        advances.push_back({.state = decodes[i].state,
                            .token = selection.token,
                            .failure = &failures[i]});
        steps[i].selections.push_back(std::move(selection));
      } catch (...) {
        failures[i] = std::current_exception();
      }
    }
    return steps;
  }
  static void SettleBatch(std::span<TextDecodeStep> steps,
                          std::span<const std::exception_ptr> failures,
                          std::size_t width) {
    for (std::size_t i = 0; i < steps.size(); ++i) {
      if (failures[i]) {
        steps[i] = {};
        steps[i].failure = failures[i];
      } else {
        steps[i].execution_plan = {
            .kind = width > 1 ? TextExecutionPlanKind::kBatched
                              : TextExecutionPlanKind::kSerial,
            .physical_width = std::max<std::size_t>(width, 1)};
      }
    }
  }
  std::int32_t tok_end_message_{-1};
  std::int32_t tok_message_model_{-1};
  std::int32_t tok_content_text_{-1};
  std::int32_t tok_thinking_{-1};
  std::int32_t tok_invoke_{-1};
  std::array<std::int32_t, 2> guard_boundary_{-1, -1};
  bool structure_guard_{false};
  [[nodiscard]] bool use_dspark() const noexcept {
    return !dspark_model_path_.empty() && max_draft_tokens_ > 0 &&
           model_->HasDspark();
  }
  std::shared_ptr<InklingModel> model_;
  std::uint32_t max_context_{0};
  std::string dspark_model_path_;
  std::uint32_t max_draft_tokens_{0};
  std::vector<std::int32_t> turn_stops_;
  MixedBatchImpl mixed_batch_{this};
  BatchedDecodeImpl batched_decode_{this};
  BatchedAdvanceImpl batched_advance_{this};
};

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeInklingRunner(
    std::shared_ptr<models::inkling::Model> model, std::uint32_t max_context,
    std::string dspark_model_path, std::uint32_t max_draft_tokens) {
  return std::make_shared<InklingTextRunner>(std::move(model), max_context,
                                             std::move(dspark_model_path),
                                             max_draft_tokens);
}

#endif

}  // namespace mbufo::server
