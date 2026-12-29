#if !defined(_WIN32)
#include <unistd.h>
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#endif

#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#include "src/core/crypto/sha256.hpp"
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
#include "src/cli/serve/gemma_channels.hpp"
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
#include "src/models/embeddinggemma2/engine.hpp"
#include "src/models/gemma4/engine.hpp"
#include "src/models/gemma4/contract_descriptors.hpp"
#include "src/models/glimmer/draft_backend.hpp"
#include "src/models/glimmer/engine.hpp"
#include "src/models/gptoss/engine.hpp"
#include "src/models/inkling/engine.hpp"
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
constexpr std::string_view kGemma4StateAbi = "gemma4-gfx1151-state-v1";

using Gemma4Model = models::gemma4::Model;
using Gemma4Session = models::gemma4::Session;

std::vector<std::int32_t> Gemma4EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken token : tokens) {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Gemma4 token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(token));
  }
  return converted;
}

std::string Gemma4Trim(std::string_view text) {
  const auto begin = text.find_first_not_of(" \t\r\n");
  if (begin == std::string_view::npos)
    return {};
  const auto end = text.find_last_not_of(" \t\r\n");
  return std::string(text.substr(begin, end - begin + 1));
}

std::string Gemma4Quote(std::string_view value) {
  std::string quoted("<|\"|>");
  quoted += value;
  quoted += "<|\"|>";
  return quoted;
}

std::string Gemma4Upper(std::string value) {
  for (char& c : value) {
    if (c >= 'a' && c <= 'z')
      c = static_cast<char>(c - 'a' + 'A');
  }
  return value;
}

// Mirror of the template's format_argument macro: strings use the <|"|>
// quote token, mappings sort keys and leave them unquoted, sequences keep
// order. Used for tool declarations and for re-rendering stored tool calls.
std::string Gemma4FormatJson(const json::Value& value) {
  if (value.is_string())
    return Gemma4Quote(value.get_str());
  if (value.is_bool())
    return value.as_bool() ? "true" : "false";
  if (value.is_null())
    return "null";
  if (value.is_number())
    return value.dump();
  if (value.is_array()) {
    std::string out("[");
    bool first = true;
    for (const auto& item : value.items()) {
      if (!first)
        out += ",";
      first = false;
      out += Gemma4FormatJson(item);
    }
    out += "]";
    return out;
  }
  if (value.is_object()) {
    std::vector<const json::Value::Member*> members;
    for (const auto& member : value.members())
      members.push_back(&member);
    std::sort(members.begin(), members.end(),
              [](const json::Value::Member* a, const json::Value::Member* b) {
                return a->first < b->first;
              });
    std::string out("{");
    bool first = true;
    for (const auto* member : members) {
      if (!first)
        out += ",";
      first = false;
      out += member->first;
      out += ":";
      out += Gemma4FormatJson(member->second);
    }
    out += "}";
    return out;
  }
  return value.dump();
}

std::optional<json::Value> Gemma4TryParseJson(std::string_view text) {
  try {
    return json::parse(text);
  } catch (...) {
    return std::nullopt;
  }
}

// Mirror of the template's format_parameters entry: description, enum, type
// and nested object shapes. Array item shapes are summarized by their type
// (the tool ladder only uses flat string/integer/enum properties).
void Gemma4RenderProperty(const std::string& name, const json::Value& schema,
                          std::string& out) {
  out += name;
  out += ":{";
  bool first = true;
  const auto comma = [&] {
    if (!first)
      out += ",";
    first = false;
  };
  if (const auto* description = schema.find("description");
      description != nullptr && description->is_string() &&
      !description->get_str().empty()) {
    comma();
    out += "description:";
    out += Gemma4Quote(description->get_str());
  }
  if (const auto* enumeration = schema.find("enum"); enumeration != nullptr &&
                                                     enumeration->is_array() &&
                                                     !enumeration->empty()) {
    comma();
    out += "enum:";
    out += Gemma4FormatJson(*enumeration);
  }
  if (const auto* properties = schema.find("properties");
      properties != nullptr && properties->is_object() &&
      !properties->empty()) {
    comma();
    out += "properties:{";
    std::vector<const json::Value::Member*> members;
    for (const auto& member : properties->members())
      members.push_back(&member);
    std::sort(members.begin(), members.end(),
              [](const json::Value::Member* a, const json::Value::Member* b) {
                return a->first < b->first;
              });
    bool inner_first = true;
    for (const auto* member : members) {
      if (!inner_first)
        out += ",";
      inner_first = false;
      Gemma4RenderProperty(member->first, member->second, out);
    }
    out += "}";
  }
  if (const auto* required = schema.find("required");
      required != nullptr && required->is_array() && !required->empty()) {
    comma();
    out += "required:[";
    bool required_first = true;
    for (const auto& item : required->items()) {
      if (!required_first)
        out += ",";
      required_first = false;
      out += Gemma4Quote(item.is_string() ? item.get_str() : item.dump());
    }
    out += "]";
  }
  if (const auto* nullable = schema.find("nullable");
      nullable != nullptr && nullable->is_bool() && nullable->as_bool()) {
    comma();
    out += "nullable:true";
  }
  if (const auto* type = schema.find("type");
      type != nullptr && type->is_string() && !type->get_str().empty()) {
    comma();
    out += "type:";
    out += Gemma4Quote(Gemma4Upper(type->get_str()));
  }
  out += "}";
}

// Mirror of the template's format_function_declaration macro (the response
// declaration has no OpenAI counterpart and is omitted).
std::string Gemma4RenderTool(const tokenization::ChatTool& tool) {
  std::string out("<|tool>declaration:");
  out += tool.name;
  out += "{description:";
  out += Gemma4Quote(tool.description);
  const auto schema = Gemma4TryParseJson(tool.parameters_json);
  if (schema && schema->is_object() && !schema->empty()) {
    out += ",parameters:{";
    bool first = true;
    if (const auto* properties = schema->find("properties");
        properties != nullptr && properties->is_object() &&
        !properties->empty()) {
      first = false;
      out += "properties:{";
      std::vector<const json::Value::Member*> members;
      for (const auto& member : properties->members())
        members.push_back(&member);
      std::sort(members.begin(), members.end(),
                [](const json::Value::Member* a, const json::Value::Member* b) {
                  return a->first < b->first;
                });
      bool property_first = true;
      for (const auto* member : members) {
        if (!property_first)
          out += ",";
        property_first = false;
        Gemma4RenderProperty(member->first, member->second, out);
      }
      out += "}";
    }
    if (const auto* required = schema->find("required");
        required != nullptr && required->is_array() && !required->empty()) {
      if (!first)
        out += ",";
      first = false;
      out += "required:[";
      bool required_first = true;
      for (const auto& item : required->items()) {
        if (!required_first)
          out += ",";
        required_first = false;
        out += Gemma4Quote(item.is_string() ? item.get_str() : item.dump());
      }
      out += "]";
    }
    if (const auto* type = schema->find("type");
        type != nullptr && type->is_string() && !type->get_str().empty()) {
      if (!first)
        out += ",";
      out += "type:";
      out += Gemma4Quote(Gemma4Upper(type->get_str()));
    }
    out += "}";
  }
  out += "}<tool|>";
  return out;
}

// Mirror of the template's strip_thinking macro for replayed assistant text.
std::string Gemma4StripThinking(std::string_view text) {
  std::string out;
  std::size_t cursor = 0;
  while (cursor <= text.size()) {
    const auto end = text.find("<channel|>", cursor);
    const auto part =
        text.substr(cursor, end == std::string_view::npos ? end : end - cursor);
    const auto channel = part.find("<|channel>");
    out += channel == std::string_view::npos ? part : part.substr(0, channel);
    if (end == std::string_view::npos)
      break;
    cursor = end + sizeof("<channel|>") - 1;
  }
  return Gemma4Trim(out);
}

// Canonical Gemma 4 chat framing with enable_thinking=false: a system turn
// carrying tool declarations, per-role turns, tool calls inline on the
// assistant turn with forward-scanned tool responses (OpenAI Chat
// Completions shape, as the template's tool_calls branch does), and the
// empty-thought generation prompt.
std::string Gemma4RenderPrompt(
    std::span<const tokenization::ChatMessage> messages,
    std::span<const tokenization::ChatTool> tools, bool empty_thought_prompt) {
  std::string out;
  std::size_t body_begin = 0;
  std::string system_text;
  if (!messages.empty() &&
      (messages.front().role == tokenization::ChatRole::kSystem ||
       messages.front().role == tokenization::ChatRole::kDeveloper)) {
    system_text =
        Gemma4Trim(messages.front().content + messages.front().framing_suffix);
    body_begin = 1;
  }
  if (!system_text.empty() || !tools.empty()) {
    out += "<|turn>system\n";
    out += system_text;
    for (const auto& tool : tools)
      out += Gemma4RenderTool(tool);
    out += "<turn|>\n";
  }
  std::string previous_non_tool_role;
  for (std::size_t i = body_begin; i < messages.size(); ++i) {
    const auto& message = messages[i];
    if (message.role == tokenization::ChatRole::kTool) {
      // Standalone tool messages (no preceding assistant call) render
      // nothing, matching the template's tool-only forward scan.
      continue;
    }
    const std::string role = std::string(tokenization::ToString(message.role));
    const std::string turn_role = role == "assistant" ? "model" : role;
    const bool continue_model_turn =
        turn_role == "model" && previous_non_tool_role == "assistant";
    if (!continue_model_turn) {
      out += "<|turn>";
      out += turn_role;
      out += "\n";
    }
    if (message.role == tokenization::ChatRole::kAssistant) {
      for (const auto& call : message.tool_calls) {
        out += "<|tool_call>call:";
        out += call.name;
        out += "{";
        bool first = true;
        for (const auto& argument : call.arguments) {
          if (!first)
            out += ",";
          first = false;
          out += argument.name;
          out += ":";
          out +=
              argument.is_string ? Gemma4Quote(argument.value) : argument.value;
        }
        out += "}<tool_call|>";
      }
      bool saw_tool_response = false;
      std::size_t next = i + 1;
      for (; next < messages.size() &&
             messages[next].role == tokenization::ChatRole::kTool;
           ++next) {
        const auto& follow = messages[next];
        std::string tool_name = follow.name;
        if (!follow.tool_call_id.empty()) {
          for (const auto& call : message.tool_calls) {
            if (call.id == follow.tool_call_id) {
              tool_name = call.name;
              break;
            }
          }
        }
        if (tool_name.empty())
          tool_name = "unknown";
        out += "<|tool_response>response:";
        out += tool_name;
        out += "{value:";
        out += Gemma4Quote(Gemma4Trim(follow.content));
        out += "}<tool_response|>";
        saw_tool_response = true;
      }
      out += Gemma4StripThinking(message.content);
      if (!message.tool_calls.empty() && !saw_tool_response) {
        // History ends mid-call: the template opens the tool response the
        // model would write next instead of closing the turn.
        out += "<|tool_response>";
      } else {
        out += "<turn|>\n";
      }
      i = next - 1;
    } else {
      std::string body_text = message.content;
      if (!message.images.empty() || !message.audios.empty()) {
        struct MediaMark {
          std::size_t offset;
          const char* placeholder;
        };
        std::vector<MediaMark> marks;
        for (const auto& part : message.images)
          marks.push_back({part.offset, "<|image|>"});
        for (const auto& part : message.audios)
          marks.push_back({part.offset, "<|audio|>"});
        std::stable_sort(marks.begin(), marks.end(),
                         [](const MediaMark& a, const MediaMark& b) {
                           return a.offset < b.offset;
                         });
        std::string merged;
        std::size_t cursor = 0;
        for (const auto& mark : marks) {
          std::size_t off = std::min(mark.offset, body_text.size());
          if (off < cursor) off = cursor;
          merged += body_text.substr(cursor, off - cursor);
          merged += mark.placeholder;
          cursor = off;
        }
        merged += body_text.substr(cursor);
        body_text = std::move(merged);
      }
      out += Gemma4Trim(body_text + message.framing_suffix);
      out += "<turn|>\n";
    }
    previous_non_tool_role = role;
  }
  // The empty thought channel belongs to the 12B / 26B-A4B templates only
  // (see Model::EmptyThoughtGenerationPrompt); E2B / E4B end at the turn open.
  out += "<|turn>model\n";
  if (empty_thought_prompt)
    out += "<|channel>thought\n<channel|>";
  return out;
}

struct Gemma4ImageContext final : TextPromptContext {
  std::vector<float> embeds;                 // [tokens][hidden], all images
  std::vector<std::uint32_t> positions;      // absolute soft-token positions
};

class Gemma4TextRunnerState final : public TextRunnerState {
public:
  explicit Gemma4TextRunnerState(const std::shared_ptr<Gemma4Model>& model,
                                 const std::string& mtp_model_path = {}) {
    std::string error;
    session_ = model->CreateSession(&error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Gemma4 session: " + error);
    }
    if (!mtp_model_path.empty() &&
        !session_->EnableMtp(mtp_model_path, &error)) {
      throw std::runtime_error("Failed to enable Gemma4 MTP: " + error);
    }
  }

  ~Gemma4TextRunnerState() { ClearImages(); }

  void SetCancellationCheck(const CancellationCheck&) override {}
  std::optional<TextDecodeSelection> pending;  ///< selected, not yet run

  void Invalidate() noexcept override {
    pending.reset();
    position_ = 0;
    if (session_) session_->Invalidate();
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {};
  }

  [[nodiscard]] Gemma4Session& session() const { return *session_; }

  [[nodiscard]] bool HasImages() const { return image_ctx_ != nullptr; }

  void SetImages(std::shared_ptr<const Gemma4ImageContext> ctx) {
    ClearImages();
    image_ctx_ = std::move(ctx);
    if (image_ctx_ != nullptr && !image_ctx_->embeds.empty()) {
      const std::size_t bytes = image_ctx_->embeds.size() * sizeof(float);
      if (hipMalloc(&image_embeds_dev_, bytes) == hipSuccess &&
          hipMemcpy(image_embeds_dev_, image_ctx_->embeds.data(), bytes,
                    hipMemcpyHostToDevice) == hipSuccess) {
        session_->SetEmbedOverride(image_embeds_dev_, image_ctx_->positions);
      } else {
        if (image_embeds_dev_ != nullptr) {
          (void)hipFree(image_embeds_dev_);
          image_embeds_dev_ = nullptr;
        }
        image_ctx_.reset();
        throw std::runtime_error("Gemma4 vision embedding upload failed");
      }
    }
  }

  // SetPromptContext runs before cache restoration, and restore clears
  // the session override; re-apply it at prefill time.
  void ReapplyEmbedOverride() {
    if (image_ctx_ != nullptr && image_embeds_dev_ != nullptr)
      session_->SetEmbedOverride(image_embeds_dev_, image_ctx_->positions);
  }

  void ClearImages() {
    if (session_) session_->ClearEmbedOverride();
    if (image_embeds_dev_ != nullptr) {
      (void)hipFree(image_embeds_dev_);
      image_embeds_dev_ = nullptr;
    }
    image_ctx_.reset();
  }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] GemmaEmptyThoughtGuard& thought_guard() noexcept {
    return thought_guard_;
  }

private:
  std::unique_ptr<Gemma4Session> session_;
  GemmaEmptyThoughtGuard thought_guard_;
  std::size_t position_{0};
  std::shared_ptr<const Gemma4ImageContext> image_ctx_;
  float* image_embeds_dev_{nullptr};
};

class Gemma4TextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  Gemma4TextRunnerSnapshot(
      std::shared_ptr<Gemma4Model> model,
      std::unique_ptr<models::gemma4::SessionSnapshot> snapshot,
      std::size_t position)
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return snapshot == nullptr ? 0 : snapshot->SizeBytes();
  }

  std::shared_ptr<Gemma4Model> model;
  std::unique_ptr<models::gemma4::SessionSnapshot> snapshot;
  std::size_t position;
};

Gemma4TextRunnerState& RequireGemma4State(TextRunnerState& state) {
  auto* gemma = dynamic_cast<Gemma4TextRunnerState*>(&state);
  if (gemma == nullptr) {
    throw std::logic_error("text runner state is not Gemma4");
  }
  return *gemma;
}

const Gemma4TextRunnerState& RequireGemma4State(const TextRunnerState& state) {
  const auto* gemma = dynamic_cast<const Gemma4TextRunnerState*>(&state);
  if (gemma == nullptr) {
    throw std::logic_error("text runner state is not Gemma4");
  }
  return *gemma;
}

class Gemma4TextRunner final : public HipTextModelRunner,
                               public ISnapshotCapable {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  // Batch contract (see TextModelRunner): native DecodeBatch with MTP and
  // native AdvanceBatch; native merged plain-advance + prefill chunk (one
  // layer pass carries the decode lanes and the chunk); MTP multi-token decode
  // refuses the merge.
  // Every session's token and drafts run in one pass over the weights.
  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return !use_mtp() ? &mixed_batch_ : nullptr;
  }
  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return use_mtp() ? &batched_decode_ : nullptr;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return &batched_advance_;
  }

  struct BatchedDecodeImpl final : public BatchedDecodeCapable {
    const Gemma4TextRunner* owner;
    explicit BatchedDecodeImpl(const Gemma4TextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 16u; }
    [[nodiscard]] BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (!owner->use_mtp())
        return BatchExecStatus::kRefused;
      std::vector<TextDecodeStep> steps(decodes.size());
      std::vector<sampling::SamplerState> working;
      working.reserve(decodes.size());
      std::vector<std::size_t> ready;
      std::vector<Gemma4Session::JointLane> lanes;
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        working.emplace_back(decodes[i].sampler.get());
        try {
          auto lane = owner->Anchor(RequireGemma4State(decodes[i].state.get()),
                                    decodes[i].max_tokens, working[i], steps[i]);
          if (!lane)
            continue;
          ready.push_back(i);
          lanes.push_back(std::move(*lane));
        } catch (...) {
          steps[i].failure = std::current_exception();
        }
      }
      for (std::size_t first = 0; first < lanes.size();) {
        // Leaves every session room for a draft.
        const std::size_t width = std::min<std::size_t>(
            lanes[first].session->JointRows() / 2, lanes.size() - first);
        const auto group = std::span(lanes).subspan(first, width);
        const auto ids = std::span(ready).subspan(first, width);
        try {
          std::string error;
          if (!Gemma4Session::DraftBatch(group, &error) ||
              !Gemma4Session::VerifyBatch(group, &error))
            throw std::runtime_error("Gemma4 decode failed: " + error);
          for (std::size_t k = 0; k < width; ++k) {
            owner->Settle(group, k,
                          RequireGemma4State(decodes[ids[k]].state.get()),
                          working[ids[k]], steps[ids[k]]);
            steps[ids[k]].execution_plan = {
                .kind = width > 1 ? TextExecutionPlanKind::kBatched
                                  : TextExecutionPlanKind::kSerial,
                .physical_width = width,
            };
          }
          if (!Gemma4Session::CommitBatch(group))
            throw std::runtime_error("Gemma4 decode commit failed");
        } catch (...) {
          for (const std::size_t i : ids) {
            decodes[i].state.get().Invalidate();
            steps[i].failure = std::current_exception();
          }
        }
        first += width;
      }
      for (std::size_t i = 0; i < decodes.size(); ++i)
        decodes[i].sampler.get().CopyDrawStateFrom(working[i]);
      *steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };

  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const Gemma4TextRunner* owner;
    explicit BatchedAdvanceImpl(const Gemma4TextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.size() < 2)
        return BatchExecStatus::kRefused;
      std::size_t first = 0;
      while (advances.size() - first > 1) {
        std::vector<Gemma4Session::JointLane> lanes;
        const std::size_t width = std::min<std::size_t>(
            RequireGemma4State(advances[first].state.get())
                .session()
                .JointRows(),
            advances.size() - first);
        const auto group = advances.subspan(first, width);
        for (const auto& a : group)
          lanes.push_back(
              {.session = &RequireGemma4State(a.state.get()).session(),
               .token = static_cast<std::int32_t>(a.token)});
        std::string error;
        if (Gemma4Session::VerifyBatch(lanes, &error) &&
            Gemma4Session::CommitBatch(lanes)) {
          for (const auto& a : group) {
            auto& st = RequireGemma4State(a.state.get());
            st.set_position(st.position() + 1);
            st.thought_guard().Observe(
                owner->model_->TokenText(static_cast<std::int32_t>(a.token)));
          }
        } else {
          const auto failure = std::make_exception_ptr(
              std::runtime_error("Gemma4 decode failed: " + error));
          for (const auto& a : group) {
            a.state.get().Invalidate();
            if (a.failure == nullptr)
              std::rethrow_exception(failure);
            *a.failure = failure;
          }
        }
        first += width;
      }
      if (first < advances.size()) {
        const auto& a = advances[first];
        try {
          owner->Advance(a.state.get(), a.token);
        } catch (...) {
          if (a.failure == nullptr) throw;
          *a.failure = std::current_exception();
        }
      }
      return BatchExecStatus::kExecuted;
    }
  };

  // Merged plain-advance + prefill chunk. Output equals Prefill (Sync) of the
  // chunk followed by the serial Advance of every lane. Any engine refusal
  // happens before state is touched, returning kRefused so the scheduler runs
  // the legacy pair. MTP sessions are refused by the engine.
  struct MixedBatchImpl final : public MixedBatchCapable {
    const Gemma4TextRunner* owner;
    explicit MixedBatchImpl(const Gemma4TextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      auto& chunk = RequireGemma4State(prefill_state);
      if (chunk.HasImages())
        return BatchExecStatus::kRefused;
      if (owner->use_mtp() || advances.empty() || offset != chunk.position() ||
          offset >= prompt.size() || max_input_tokens == 0)
        return BatchExecStatus::kRefused;
      const std::size_t consumed =
          std::min<std::size_t>({max_input_tokens, prompt.size() - offset,
                                 Gemma4Session::MaxChunkTokens()});
      const std::size_t next_position = offset + consumed;
      if (next_position > owner->max_context_)
        return BatchExecStatus::kRefused;
      std::vector<Gemma4Session*> lanes;
      std::vector<std::int32_t> tokens;
      lanes.reserve(advances.size());
      tokens.reserve(advances.size());
      for (const auto& advance : advances) {
        if (advance.token > static_cast<TextRunnerToken>(
                                std::numeric_limits<std::int32_t>::max()))
          return BatchExecStatus::kRefused;
        auto& lane = RequireGemma4State(advance.state.get());
        if (&lane == &chunk)
          return BatchExecStatus::kRefused;
        lanes.push_back(&lane.session());
        tokens.push_back(static_cast<std::int32_t>(advance.token));
      }
      const auto prefix = Gemma4EngineTokens(prompt.first(next_position));
      std::string error;
      if (!Gemma4Session::DecodeBatchWithChunk(lanes, tokens, &chunk.session(),
                                               prefix, offset, &error)) {
        return BatchExecStatus::kRefused;
      }
      for (std::size_t i = 0; i < advances.size(); ++i) {
        if (i < advance_failures.size())
          advance_failures[i] = nullptr;
        auto& lane = RequireGemma4State(advances[i].state.get());
        lane.set_position(lane.position() + 1);
        lane.thought_guard().Observe(owner->model_->TokenText(tokens[i]));
      }
      chunk.set_position(next_position);
      chunk_step = {.consumed_tokens = consumed,
                    .decode_ready = next_position == prompt.size()};
      return BatchExecStatus::kExecuted;
    }

    // The engine has no MTP verify pass the chunk can ride: explicit refusal.
    [[nodiscard]] BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode>, TextRunnerState&,
        std::span<const TextRunnerToken>, std::size_t, std::size_t,
        TextPrefillStep&, std::vector<TextDecodeStep>*) const override {
      return BatchExecStatus::kRefused;
    }
  };
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return mbufo::models::gemma4::DecodeKernel();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kGemma;
  }
  Gemma4TextRunner(std::shared_ptr<Gemma4Model> model,
                   std::uint32_t max_context, std::string mtp_model_path = {},
                   std::uint32_t max_draft_tokens = 0)
      : model_(std::move(model)),
        max_context_(max_context),
        mtp_model_path_(std::move(mtp_model_path)),
        // The serve default (5) means unspecified.
        max_draft_tokens_(max_draft_tokens == 5 ? Gemma4Session::kMaxLaneDrafts
                                                : max_draft_tokens) {
    if (const auto id = model_->tokenizer().FindSpecialToken("<|channel>"))
      channel_open_id_ = static_cast<std::int32_t>(*id);
    if (model_->HasVision()) {
      // The vocabulary has no separate soft-token id; expanded positions
      // repeat <|image|> and their embeddings are overridden in Forward.
      // The begin/end markers may not be registered as special tokens in
      // the GGUF, so fall back to a vocabulary scan by piece text.
      auto find_token = [this](const char* name) -> std::int32_t {
        if (const auto id = model_->tokenizer().FindSpecialToken(name))
          return static_cast<std::int32_t>(*id);
        for (std::uint32_t id = 0; id < model_->VocabSize(); ++id) {
          if (model_->TokenText(static_cast<std::int32_t>(id)) == name)
            return static_cast<std::int32_t>(id);
        }
        return -1;
      };
      image_placeholder_id_ = find_token("<|image|>");
      image_begin_id_ = find_token("<|image>");
      image_end_id_ = find_token("<image|>");
      if (image_placeholder_id_ < 0 || image_begin_id_ < 0 || image_end_id_ < 0)
        throw std::runtime_error(
            "Gemma4 vocabulary has no <|image|> / <|image> / <image|>");
      image_soft_id_ = image_placeholder_id_;
      audio_begin_id_ = find_token("<|audio>");
      audio_end_id_ = find_token("<audio|>");
      if (audio_begin_id_ < 0 || audio_end_id_ < 0)
        throw std::runtime_error(
            "Gemma4 vocabulary has no <|audio> / <audio|>");
    }
  }

  // MTP sidecar decoding is on when a draft model path and a positive draft
  // limit were both supplied (mirrors --speculative mtp --mtp-model).
  [[nodiscard]] bool use_mtp() const noexcept {
    return !mtp_model_path_.empty() && max_draft_tokens_ > 0;
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kGemma4StateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = true,
                .fork = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp(),
                .batched_multi_token_decode = use_mtp(),
                .batched_multi_token_decode_max_width = use_mtp() ? 16U : 0U,
                .prefix_reuse = true,
                .mixed_prefill_decode = !use_mtp(),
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
          return sampling::ConstraintVocabulary::Piece{
              model_->TokenText(static_cast<std::int32_t>(id)),
              model_->IsStopToken(static_cast<std::int32_t>(id))};
        });
  }
  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->VocabSize();
  }

  [[nodiscard]] mbufo::ReasoningCapability reasoning_capability()
      const override {
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kGemma4);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"", "", {}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::gemma4::DescribeAttentionGeometry(*model_),
        models::gemma4::DescribeAttentionKernels(),
        models::gemma4::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto moe_geom = models::gemma4::DescribeMoeGeometry(*model_);
    const bool is_moe = moe_geom.moe_layers > 0;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "gemma4";
    d.moe = is_moe;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    d.moe_geometry = moe_geom;
    if (is_moe) {
      d.moe_kernels = models::gemma4::DescribeMoeKernels();
    }
    d.continuation = {
        ContinuationFeature::Yes(), ContinuationFeature::Yes(),
        ContinuationFeature::No("runner-level snapshot only; no cache::Adapter")};
    return d;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    std::vector<TextRunnerToken> tokens;
    for (const std::int32_t id : model_->tokenizer().Encode(text, [] {
           tokenization::TokenizerOptions o;
           o.add_bos = true;
           return o;
         }())) {
      if (id < 0) {
        throw std::invalid_argument(
            "Gemma4 tokenizer returned a token ID "
            "outside the engine range");
      }
      tokens.push_back(static_cast<TextRunnerToken>(id));
    }
    return tokens;
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    const auto tools =
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools};
    const std::string prompt = Gemma4RenderPrompt(
        request.messages, tools, model_->EmptyThoughtGenerationPrompt());
    if (prompt.empty())
      return std::nullopt;
    return Tokenize(prompt);
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    bool any_media = false;
    for (const auto& m : request.messages)
      if (!m.images.empty() || !m.audios.empty()) any_media = true;
    if (!any_media) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens) return std::nullopt;
      return TextPreparedPrompt{std::move(*tokens), {}};
    }
    if (!model_->HasVision())
      throw std::invalid_argument(
          "image/audio input requires the mmproj projector (--mmproj mmproj-*.gguf)");
    const auto tools =
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools};
    const std::string prompt = Gemma4RenderPrompt(
        request.messages, tools, model_->EmptyThoughtGenerationPrompt());
    if (prompt.empty()) return std::nullopt;
    // Encode media in rendered order (per message: images and audios
    // merged by content offset, matching Gemma4RenderPrompt).
    struct MediaItem {
      bool audio;
      models::gemma4::EncodedVision enc;
      std::vector<std::uint8_t> identity;  // SHA-256 of the source bytes
    };
    std::vector<MediaItem> media;
    for (const auto& m : request.messages) {
      std::size_t ii = 0, ai = 0;
      while (ii < m.images.size() || ai < m.audios.size()) {
        const bool take_image =
            ai >= m.audios.size() ||
            (ii < m.images.size() && m.images[ii].offset <= m.audios[ai].offset);
        std::string error;
        if (take_image) {
          const auto& part = m.images[ii++];
          if (!part.bytes)
            throw std::invalid_argument("image part has no data");
          const core::Image image = core::DecodeImage(*part.bytes);
          auto enc = model_->EncodeVision(image, &error);
          if (!error.empty() || enc.Tokens() == 0)
            throw std::runtime_error("Gemma4 vision encode failed: " + error);
          crypto::Sha256Hasher hasher;
          hasher.Update(*part.bytes);
          const auto digest = hasher.Finish();
          std::vector<std::uint8_t> identity(digest.begin(), digest.end());
          media.push_back({false, std::move(enc), std::move(identity)});
        } else {
          const auto& part = m.audios[ai++];
          if (!part.bytes)
            throw std::invalid_argument("audio part has no data");
          const std::vector<float> samples =
              models::gemma4::DecodeWavToMono16k(*part.bytes, &error);
          if (!error.empty() || samples.empty())
            throw std::runtime_error("Gemma4 audio decode failed: " + error);
          auto enc = model_->EncodeAudio(samples, &error);
          if (!error.empty() || enc.Tokens() == 0)
            throw std::runtime_error("Gemma4 audio encode failed: " + error);
          crypto::Sha256Hasher hasher;
          hasher.Update(*part.bytes);
          const auto digest = hasher.Finish();
          std::vector<std::uint8_t> identity(digest.begin(), digest.end());
          media.push_back({true, std::move(enc), std::move(identity)});
        }
      }
    }
    auto context = std::make_shared<Gemma4ImageContext>();
    for (const auto& item : media)
      context->embeds.insert(context->embeds.end(), item.enc.embeds.begin(),
                             item.enc.embeds.end());
    constexpr std::string_view kImageMark = "<|image|>";
    constexpr std::string_view kAudioMark = "<|audio|>";
    std::vector<TextRunnerToken> tokens;
    std::size_t media_index = 0;
    std::size_t cursor = 0;
    auto append_segment = [&](std::string_view seg, bool bos) {
      tokenization::TokenizerOptions options;
      options.add_bos = bos;
      for (const std::int32_t id : model_->tokenizer().Encode(seg, options)) {
        if (id < 0)
          throw std::invalid_argument(
              "Gemma4 tokenizer returned a token ID outside the engine range");
        tokens.push_back(static_cast<TextRunnerToken>(id));
      }
    };
    bool first = true;
    std::vector<std::uint8_t> running_identity;
    while (true) {
      const std::size_t at_img = prompt.find(kImageMark, cursor);
      const std::size_t at_aud = prompt.find(kAudioMark, cursor);
      const bool found_img = at_img != std::string_view::npos;
      const bool found_aud = at_aud != std::string_view::npos;
      if (!found_img && !found_aud) {
        append_segment(std::string_view(prompt).substr(cursor), first);
        break;
      }
      const bool take_img = found_img && (!found_aud || at_img < at_aud);
      const std::size_t at = take_img ? at_img : at_aud;
      append_segment(std::string_view(prompt).substr(cursor, at - cursor),
                     first);
      first = false;
      if (media_index >= media.size())
        throw std::logic_error("Gemma4 media placeholders outnumber inputs");
      const MediaItem& item = media[media_index++];
      if (item.audio == take_img)
        throw std::logic_error("Gemma4 media placeholder kind mismatch");
      // Cache identity: prefixes before this media span keep the running
      // hash of previous media only, so text-only prefixes stay reusable
      // while different media content never aliases (soft token ids are
      // identical across images; without this the prompt cache serves the
      // previous image's KV for a new image).
      context->cache_prefixes.push_back(
          {tokens.size(), running_identity});
      running_identity.insert(running_identity.end(), item.identity.begin(),
                              item.identity.end());
      tokens.push_back(static_cast<TextRunnerToken>(
          item.audio ? audio_begin_id_ : image_begin_id_));
      for (std::size_t i = 0; i < item.enc.Tokens(); ++i) {
        context->positions.push_back(static_cast<std::uint32_t>(tokens.size()));
        tokens.push_back(static_cast<TextRunnerToken>(image_soft_id_));
      }
      tokens.push_back(static_cast<TextRunnerToken>(
          item.audio ? audio_end_id_ : image_end_id_));
      cursor = at + (take_img ? kImageMark.size() : kAudioMark.size());
    }
    if (media_index != media.size())
      throw std::logic_error("Gemma4 media placeholders do not match inputs");
    context->cache_identity = std::move(running_identity);
    return TextPreparedPrompt{std::move(tokens), std::move(context)};
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    const auto prompt = PreparePrompt(request);
    if (!prompt) return std::nullopt;
    return prompt->tokens.size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& st = RequireGemma4State(state);
    if (!context) {
      st.ClearImages();
      return;
    }
    const auto* image = dynamic_cast<const Gemma4ImageContext*>(context.get());
    if (image == nullptr)
      throw std::invalid_argument("invalid Gemma4 prompt context");
    st.SetImages(std::shared_ptr<const Gemma4ImageContext>(
        context, image));
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest&) const override {
    // The prompt ends at the model turn open (plus a closed empty thought
    // on 12B/26B when thinking is off), but the model may still emit its
    // own <|channel>thought block first. kAuto lets the dialect filter
    // strip that envelope in both buffered and streaming paths instead of
    // leaking it into content (observed after tool results).
    return TextGenerationBackend::InitialOutputState::kAuto;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    const auto ids = Gemma4EngineTokens(tokens);
    return model_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<Gemma4TextRunnerState>(model_, mtp_model_path_);
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& gemma = RequireGemma4State(state);
    if (offset != gemma.position()) {
      throw std::logic_error(
          "Gemma4 prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Gemma4 prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min(max_input_tokens, prompt.size() - offset);
    const std::size_t next_position = offset + consumed;
    if (next_position > max_context_) {
      throw std::runtime_error("Gemma4 prompt exceeds the served context");
    }
    gemma.pending.reset();
    gemma.ReapplyEmbedOverride();
    gemma.thought_guard().Reset();
    const auto prefix = Gemma4EngineTokens(prompt.first(next_position));
    std::string error;
    if (!gemma.session().Sync(prefix, &error)) {
      gemma.set_position(0);
      throw std::runtime_error("Gemma4 prefill failed: " + error);
    }
    gemma.set_position(next_position);
    return {
        .consumed_tokens = consumed,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& gemma = RequireGemma4State(state);
    if (gemma.pending) {
      auto selection = std::move(*gemma.pending);
      gemma.pending.reset();
      return selection;
    }
    if (gemma.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = gemma.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("Gemma4 token selection has no logits");
    }
    // Logits live in device memory (unified APU address space); the host
    // sampler must read a host copy, exactly like the prompt CLI does.
    // Blocking D2H on the null stream serializes after the engine's work.
    thread_local std::vector<float> host_logits;
    if (host_logits.size() != logits.size())
      host_logits.resize(logits.size());
    if (hipMemcpy(host_logits.data(), logits.data(),
                  logits.size() * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      throw std::runtime_error("Gemma4 logit download failed");
    }
    return SelectRow(gemma, sampler, host_logits);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Gemma4 token ID exceeds engine range");
    }
    auto& gemma = RequireGemma4State(state);
    std::string error;
    if (!gemma.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("Gemma4 decode failed: " + error);
    }
    gemma.set_position(gemma.position() + 1);
    gemma.thought_guard().Observe(
        model_->TokenText(static_cast<std::int32_t>(token)));
  }

  // Verification samples every row through the request's own sampler, so any
  // request may draft.
  [[nodiscard]] bool SupportsConstrainedSpeculative() const noexcept override {
    return use_mtp();
  }

  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (!use_mtp())
      return DecodeSingleStep(state, sampler);
    const TextRunnerDecode decode{state, max_tokens, sampler};
    std::vector<TextDecodeStep> steps;
    if (batched_decode_.DecodeBatch({&decode, 1}, &steps) ==
        BatchExecStatus::kRefused) {
      return DecodeSingleStep(state, sampler);
    }
    auto step = std::move(steps.front());
    if (step.failure)
      std::rethrow_exception(step.failure);
    return step;
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto selection = SelectNext(state, sampler);
    if (!selection.stop)
      RequireGemma4State(state).pending = selection;
    return selection;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireGemma4State(state).position();
  }

  // With a 4-bit KV grid the engine is sensitive to the prefill chunk shape, so
  // a continuation restored from a position that is not a multiple of the chunk
  // differs from a cold Sync. Only grid positions are snapshotted then; the
  // pool's own 2048-token grid checkpoints land on them. Refusing here makes
  // the capture paths skip quietly.
  static void RequireSnapshotGrid(const Gemma4Session& session) {
    const std::uint32_t grid = session.SnapshotGrid();
    if (grid > 1 && session.Length() % grid != 0)
      throw std::runtime_error(
          "Gemma4 snapshot skipped: position is not on the prefill grid (4-bit "
          "KV)");
  }

  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& session = RequireGemma4State(state).session();
    RequireSnapshotGrid(session);
    const std::size_t bytes = session.SnapshotPayloadBytes();
    if (bytes == 0)
      throw std::runtime_error("Gemma4 snapshot has no snapshotable state");
    return bytes;
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }

  // ISnapshotCapable: native snapshot/fork contract (OOP Task 2).
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& gemma = RequireGemma4State(state);
    RequireSnapshotGrid(gemma.session());
    if (gemma.position() != gemma.session().Length())
      throw std::logic_error(
          "Gemma4 snapshot position does not match the computed KV length");
    std::string error;
    auto snapshot = gemma.session().SaveSnapshot(&error);
    if (snapshot == nullptr)
      throw std::runtime_error("Gemma4 snapshot failed: " + error);
    return std::make_unique<Gemma4TextRunnerSnapshot>(
        model_, std::move(snapshot), gemma.session().Length());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* typed =
        dynamic_cast<const Gemma4TextRunnerSnapshot*>(&snapshot);
    if (typed == nullptr || typed->model.get() != model_.get() ||
        typed->snapshot == nullptr)
      throw std::invalid_argument(
          "Gemma4 snapshot does not belong to this model");
    auto& restored = RequireGemma4State(state);
    restored.pending.reset();
    std::string error;
    if (!restored.session().RestoreSnapshot(*typed->snapshot, &error)) {
      restored.set_position(0);
      throw std::runtime_error("Gemma4 snapshot restore failed: " + error);
    }
    restored.set_position(typed->position);
    restored.thought_guard().Reset();
  }

private:
  [[nodiscard]] TextDecodeSelection Selection(
      const Gemma4TextRunnerState& gemma, std::int32_t token,
      std::optional<sampling::TokenLogprobs> logprobs) const {
    const bool stop = gemma.stop_at_eos() && model_->IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : model_->TokenText(token),
            .logprobs = std::move(logprobs)};
  }

  /// Selects the request's token from one row of logits.
  [[nodiscard]] TextDecodeSelection SelectRow(Gemma4TextRunnerState& gemma,
                                              sampling::SamplerState& sampler,
                                              std::span<float> logits) const {
    if (gemma.thought_guard().WithholdOpener() && channel_open_id_ >= 0 &&
        static_cast<std::size_t>(channel_open_id_) < logits.size())
      logits[static_cast<std::size_t>(channel_open_id_)] =
          -std::numeric_limits<float>::infinity();
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    return Selection(
        gemma, token,
        sampling::CollectLogprobs(logits, static_cast<sampling::TokenId>(token),
                                  sampler.config().logprobs));
  }

  /// Publishes the step's first token and returns its lane of the joint pass,
  /// or nothing at a stop.
  [[nodiscard]] std::optional<Gemma4Session::JointLane> Anchor(
      Gemma4TextRunnerState& gemma, std::size_t max_tokens,
      sampling::SamplerState& working, TextDecodeStep& step) const {
    if (max_tokens == 0)
      throw std::invalid_argument(
          "text runner decode step budget must be at least one token");
    auto anchor = SelectNext(gemma, working);
    if (anchor.stop) {
      step.stop = true;
      step.terminal_logprobs = std::move(anchor.logprobs);
      return std::nullopt;
    }
    working.Accept(anchor.token);
    gemma.thought_guard().Observe(anchor.piece);
    Gemma4Session::JointLane lane{
        .session = &gemma.session(),
        .token = static_cast<std::int32_t>(anchor.token),
        .max_drafts = static_cast<std::uint32_t>(
            std::min<std::size_t>({max_draft_tokens_, max_tokens - 1,
                                   max_context_ - gemma.position() - 1}))};
    step.selections.push_back(std::move(anchor));
    return lane;
  }

  /// Follows the target through a verified lane: every token is the request's
  /// own choice from the target's logits, and a draft is accepted when it is
  /// that choice. The first other choice becomes the next step's token.
  void Settle(std::span<Gemma4Session::JointLane> lanes, std::size_t index,
              Gemma4TextRunnerState& gemma, sampling::SamplerState& working,
              TextDecodeStep& step) const {
    auto& lane = lanes[index];
    thread_local std::vector<float> row;
    for (;;) {
      if (gemma.position() + 1 + lane.accepted >= max_context_)
        break;
      const auto& config = working.config();
      TextDecodeSelection next;
      if (config.can_use_unmodified_argmax() && !config.logprobs &&
          config.constraint == nullptr && config.reasoning_budget == nullptr &&
          !working.ForcedToken() && !working.NeedsConstraintMask() &&
          !gemma.thought_guard().WithholdOpener()) {
        next = Selection(gemma, lane.best[lane.accepted], std::nullopt);
      } else {
        row.resize(model_->VocabSize());
        if (!Gemma4Session::JointLogits(lanes, index, lane.accepted, row))
          throw std::runtime_error("Gemma4 logit download failed");
        next = SelectRow(gemma, working, row);
      }
      if (next.stop) {
        step.stop = true;
        step.terminal_logprobs = std::move(next.logprobs);
        break;
      }
      if (lane.accepted == lane.drafts.size() ||
          next.token !=
              static_cast<TextRunnerToken>(lane.drafts[lane.accepted])) {
        gemma.pending = std::move(next);
        break;
      }
      ++lane.accepted;
      working.Accept(next.token);
      gemma.thought_guard().Observe(next.piece);
      step.selections.push_back(std::move(next));
    }
    gemma.set_position(gemma.position() + 1 + lane.accepted);
    step.draft_rounds = lane.drafts.empty() ? 0 : 1;
    step.draft_tokens = lane.drafts.size();
    step.draft_accepted_tokens = lane.accepted;
  }

  std::shared_ptr<Gemma4Model> model_;
  std::uint32_t max_context_;
  std::string mtp_model_path_;
  std::uint32_t max_draft_tokens_;
  std::int32_t channel_open_id_{-1};
  std::int32_t image_placeholder_id_{-1};
  std::int32_t image_soft_id_{-1};
  std::int32_t image_begin_id_{-1};
  std::int32_t image_end_id_{-1};
  std::int32_t audio_begin_id_{-1};
  std::int32_t audio_end_id_{-1};
  MixedBatchImpl mixed_batch_{this};
  BatchedDecodeImpl batched_decode_{this};
  BatchedAdvanceImpl batched_advance_{this};
};

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeGemma4Runner(
    std::shared_ptr<models::gemma4::Model> model, std::uint32_t max_context,
    std::string mtp_model_path, std::uint32_t max_draft_tokens) {
  return std::make_shared<Gemma4TextRunner>(std::move(model), max_context,
                                            std::move(mtp_model_path),
                                            max_draft_tokens);
}

#endif

}  // namespace mbufo::server
