#if !defined(_WIN32)
#include <unistd.h>
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#endif

#include "src/cli/serve/inference_backend.hpp"
#include "src/cli/serve/runners.hpp"
#include "src/cli/serve/runners/runner_common.hpp"
#include "src/cli/serve/runners/glimmer_chat_v15.hpp"
#include "src/core/crypto/sha256.hpp"
#include "src/core/hip/pinned_copy.hpp"
#include "src/core/image.hpp"
#include "src/models/glimmer/vision.hpp"
#include <list>
#include <unordered_map>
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
#include "src/models/glimmer/contract_descriptors.hpp"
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

namespace gv = ::mbufo::models::glimmer::vision;

/// Image inputs of one request: feature rows that replace the embeddings of
/// [first, first + count) (the placeholder positions between the image markers).
struct GlimmerImageContext final : TextPromptContext {
  struct Span {
    std::size_t first{0};
    std::size_t count{0};
    std::size_t feature_row{0};
  };
  std::vector<float> features;  ///< rows of kProjDim F32, all images in order
  std::vector<Span> spans;
};

/// Draft features (the target's tapped layer outputs) of consecutive prompt
/// rows [first, first + rows).
struct GlimmerFeatureRows {
  std::size_t first{0};
  std::size_t rows{0};
  std::vector<float> values;
  [[nodiscard]] std::size_t end() const noexcept { return first + rows; }
};

class GlimmerTextRunnerState final : public TextRunnerState {
public:
  using SharedDraft = models::glimmer::GlimmerDflashDraftBackend::SharedDraft;

  /// `shared_draft` (nullable) enables DFlash speculative decoding: the state
  /// owns a draft session bound to the shared draft weights and the target
  /// session captures the tapped-layer features the draft consumes.
  explicit GlimmerTextRunnerState(
      const std::shared_ptr<GlimmerModel>& model,
      const std::shared_ptr<SharedDraft>& shared_draft = nullptr,
      std::uint32_t max_draft_tokens = 0)
      : hidden_(model->weights().config.hidden_size) {
    std::string error;
    session_ = model->CreateSession(&error);
    if (session_ == nullptr) {
      throw std::runtime_error("Failed to create Glimmer session: " + error);
    }
    if (shared_draft != nullptr) {
      draft_ = models::glimmer::GlimmerDflashDraftBackend::CreateFromShared(
          shared_draft, max_draft_tokens, &error);
      if (draft_ == nullptr) {
        throw std::runtime_error(
            "Failed to create Glimmer DFlash draft session: " + error);
      }
      if (!session_->EnableDraftTaps(draft_->TargetHiddenLayerIds(), &error)) {
        throw std::runtime_error("Failed to enable Glimmer draft taps: " +
                                 error);
      }
      feat_width_ = draft_->TargetHiddenLayerIds().size() * hidden_;
    }
  }

  void SetCancellationCheck(const CancellationCheck&) override {}
  void Invalidate() noexcept override {
    position_ = 0;
    ResetSpeculative();
  }
  [[nodiscard]] TextRunnerMeasuredResources MeasuredResources()
      const noexcept override {
    return {};
  }

  ~GlimmerTextRunnerState() override {
    if (image_dev_ != nullptr)
      (void)hipFree(image_dev_);
  }
  [[nodiscard]] bool has_images() const noexcept { return !image_rows_.empty(); }
  /// Replaces the request's image rows (device copy kept until replaced).
  void SetImages(const GlimmerImageContext* context) {
    session_->SetInputRows({}, {});
    image_rows_.clear();
    if (image_dev_ != nullptr) {
      (void)hipFree(image_dev_);
      image_dev_ = nullptr;
    }
    if (context == nullptr || context->features.empty())
      return;
    const std::size_t bytes = context->features.size() * sizeof(float);
    if (hipMalloc(&image_dev_, bytes) != hipSuccess ||
        hipMemcpy(image_dev_, context->features.data(), bytes,
                  hipMemcpyHostToDevice) != hipSuccess) {
      (void)hipGetLastError();
      throw std::runtime_error("Glimmer image rows upload failed");
    }
    for (const auto& span : context->spans)
      image_rows_.push_back({span.first, span.count,
                             image_dev_ + span.feature_row * gv::Encoder::kProjDim});
    session_->SetInputRows(
        image_rows_, std::string(context->cache_identity.begin(),
                                 context->cache_identity.end()));
  }

  [[nodiscard]] GlimmerSession& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }

  // ---- DFlash speculative state (empty unless the runner enabled a draft)
  [[nodiscard]] bool speculative_enabled() const noexcept {
    return draft_ != nullptr;
  }
  [[nodiscard]] models::glimmer::GlimmerDflashDraftBackend& draft() const {
    return *draft_;
  }
  /// True once the draft holds the prompt's features: decode may run
  /// speculative rounds.
  [[nodiscard]] bool speculative_primed() const noexcept {
    return spec_primed_;
  }
  [[nodiscard]] bool speculative_pending() const noexcept {
    return spec_pending_;
  }
  void set_speculative_pending(bool value) noexcept { spec_pending_ = value; }
  /// Committed tokens of the sequence (prompt + emitted); when pending, the
  /// last one is committed but not yet forwarded.
  [[nodiscard]] std::vector<std::int32_t>& committed() noexcept {
    return committed_;
  }
  [[nodiscard]] std::size_t feat_width() const noexcept { return feat_width_; }
  [[nodiscard]] std::uint32_t hidden() const noexcept { return hidden_; }

  glimmer_v15::OutputTranslator& recipients() noexcept { return recipients_; }

  /// Leaves speculation for the rest of this request (the pending anchor must already be forwarded).
  void StopSpeculating() noexcept {
    spec_primed_ = false;
    spec_pending_ = false;
    prime_pending_ = false;
    prime_ids_.clear();
  }

  void ResetSpeculative() noexcept {
    spec_primed_ = false;
    spec_pending_ = false;
    committed_.clear();
    feats_ = {};
    mark_feats_.clear();
    prime_pending_ = false;
    prime_ids_.clear();
    if (draft_ != nullptr)
      draft_->Reset();
  }

  // Draft features of the prompt. The draft attends inside a sliding window, so
  // only the rows just before a position where it may start matter: the end of
  // the step and each checkpoint inside it.

  /// First row the draft needs to start at `position`.
  [[nodiscard]] std::size_t FeatureStart(std::size_t position) const noexcept {
    const std::size_t rows = draft_->ContextRows();
    return position > rows ? position - rows : 0;
  }
  /// Opens a prefill step over rows [offset, end) with checkpoints at `marks`.
  void BeginFeatures(std::size_t offset, std::size_t end,
                     std::span<const std::size_t> marks) {
    const auto window = [&](std::size_t position) {
      GlimmerFeatureRows out;
      out.first = FeatureStart(position);
      if (out.first < offset)  // the rows before this step come from the
                               // previous one, as far back as it has them
        out.first =
            feats_.end() == offset ? std::max(out.first, feats_.first) : offset;
      out.rows = position - out.first;
      out.values.resize(out.rows * feat_width_);
      if (out.first < offset)
        std::copy_n(
            feats_.values.data() + (out.first - feats_.first) * feat_width_,
            (offset - out.first) * feat_width_, out.values.data());
      return out;
    };
    mark_feats_.clear();
    for (const std::size_t mark : marks)
      mark_feats_.push_back(window(mark));
    feats_ = window(end);
    step_first_ = end;
  }
  /// Rows of [start, start + n) that some window keeps.
  [[nodiscard]] std::pair<std::size_t, std::size_t> WantedFeatures(
      std::size_t start, std::size_t n) const {
    std::size_t lo = start + n, hi = start;
    const auto add = [&](const GlimmerFeatureRows& w) {
      if (std::max(w.first, start) >= std::min(w.end(), start + n))
        return;
      lo = std::min(lo, std::max(w.first, start));
      hi = std::max(hi, std::min(w.end(), start + n));
    };
    add(feats_);
    for (const auto& w : mark_feats_)
      add(w);
    return {lo, hi};
  }
  /// Rows this step really computes start at `start` (a live prefix may be
  /// skipped).
  void NoteFeatureStart(std::size_t start) noexcept {
    step_first_ = std::min(step_first_, start);
  }
  /// Stores rows [start, start + n) of one tapped layer ([n][hidden]); layers
  /// and chunks arrive in any order.
  void StoreTapRows(std::size_t slot, std::size_t start, std::size_t n,
                    const float* rows) {
    const auto store = [&](GlimmerFeatureRows& w) {
      for (std::size_t row = std::max(w.first, start);
           row < std::min(w.end(), start + n); ++row)
        std::copy_n(
            rows + (row - start) * hidden_, hidden_,
            w.values.data() + (row - w.first) * feat_width_ + slot * hidden_);
    };
    store(feats_);
    for (auto& w : mark_feats_)
      store(w);
  }
  /// Closes the step at `end` (short of the planned end when it finished
  /// early).
  void EndFeatures(std::size_t offset, std::size_t end) {
    const auto close = [&](GlimmerFeatureRows& w) {
      if (w.first >= offset &&
          w.first <
              step_first_) {  // rows a live prefix skipped were never captured
        const std::size_t skip = std::min(step_first_, w.end()) - w.first;
        w.values.erase(
            w.values.begin(),
            w.values.begin() + static_cast<std::ptrdiff_t>(skip * feat_width_));
        w.first += skip;
        w.rows -= skip;
      }
      if (w.first >= end) {
        w = GlimmerFeatureRows{.first = end};
      } else if (w.end() > end) {
        w.rows = end - w.first;
        w.values.resize(w.rows * feat_width_);
      }
    };
    close(feats_);
    for (auto& w : mark_feats_)
      close(w);
  }
  /// The feature rows a draft can start from at `position`, or null when some
  /// were never captured.
  [[nodiscard]] const GlimmerFeatureRows* FeaturesAt(
      std::size_t position) const {
    if (draft_ == nullptr)
      return nullptr;
    const auto complete = [&](const GlimmerFeatureRows& w) {
      return w.rows != 0 && w.end() == position &&
             w.first <= FeatureStart(position);
    };
    if (complete(feats_))
      return &feats_;
    for (const auto& w : mark_feats_)
      if (complete(w))
        return &w;
    return nullptr;
  }
  /// Whether a step from `offset` will capture all the rows
  /// FeaturesAt(position) needs.
  [[nodiscard]] bool WillHaveFeatures(std::size_t offset,
                                      std::size_t position) const {
    if (draft_ == nullptr)
      return false;
    const std::size_t first = FeatureStart(position);
    return first >= offset || (feats_.end() == offset && feats_.first <= first);
  }
  [[nodiscard]] std::size_t FeatureElements(std::size_t position) const {
    return (position - FeatureStart(position)) * feat_width_;
  }

  /// Primes the draft at the end of the prompt from the captured feature rows;
  /// the draft then follows the verified commits.
  [[nodiscard]] bool PrimeDraft(std::span<const TextRunnerToken> prompt) {
    prime_pending_ = false;
    prime_ids_.clear();
    const GlimmerFeatureRows* feats = FeaturesAt(prompt.size());
    if (feats == nullptr)
      return false;
    committed_.clear();
    committed_.reserve(prompt.size() + 1024);
    for (const auto token : prompt)
      committed_.push_back(static_cast<std::int32_t>(token));
    spec_pending_ = false;
    // The rows stay (host memory) so the prompt cache can snapshot them with
    // the KV: a restored prefix must be able to prime the draft again without
    // recomputing the prompt.
    spec_primed_ = draft_->PrimeWindow(
        feats->values, static_cast<std::uint32_t>(feats->first));
    return spec_primed_;
  }
  void SetPromptFeats(GlimmerFeatureRows feats) {
    feats_ = std::move(feats);
    mark_feats_.clear();
  }
  /// A restored snapshot whose prompt is already complete never reaches
  /// Prefill, so the draft would stay unprimed for the whole request.
  /// Remember the restored token ids and prime lazily at first decode
  /// (a remainder Prefill primes normally and clears this).
  void SetPrimePending(std::vector<std::int32_t> ids) {
    prime_ids_ = std::move(ids);
    prime_pending_ = true;
  }
  [[nodiscard]] bool prime_pending() const noexcept { return prime_pending_; }
  bool TryPrimeFromRestore() {
    if (!prime_pending_)
      return spec_primed_;
    prime_pending_ = false;
    std::vector<TextRunnerToken> ids;
    ids.reserve(prime_ids_.size());
    for (const std::int32_t t : prime_ids_)
      ids.push_back(static_cast<TextRunnerToken>(t));
    prime_ids_.clear();
    if (PrimeDraft(ids))
      return true;
    ResetSpeculative();
    return false;
  }

private:
  float* image_dev_{nullptr};
  std::vector<GlimmerSession::InputRows> image_rows_;
  std::unique_ptr<GlimmerSession> session_;
  glimmer_v15::OutputTranslator recipients_;
  std::size_t position_{0};
  std::uint32_t hidden_{0};
  std::size_t feat_width_{0};
  std::unique_ptr<models::glimmer::GlimmerDflashDraftBackend> draft_;
  std::vector<std::int32_t> committed_;
  GlimmerFeatureRows feats_;  ///< rows before the prefill frontier
  std::vector<GlimmerFeatureRows>
      mark_feats_;             ///< rows before each checkpoint of the last step
  std::size_t step_first_{0};  ///< first row the open step captured
  bool spec_primed_{false};
  bool spec_pending_{false};
  bool prime_pending_{false};
  std::vector<std::int32_t> prime_ids_;
};

inline std::uint16_t FloatToBf16(float v) noexcept {
  std::uint32_t bits;
  std::memcpy(&bits, &v, sizeof(bits));
  bits += 0x7FFFU + ((bits >> 16) & 1U);  // round to nearest even
  return static_cast<std::uint16_t>(bits >> 16);
}
inline float Bf16ToFloat(std::uint16_t h) noexcept {
  const std::uint32_t bits = static_cast<std::uint32_t>(h) << 16;
  float v;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

class GlimmerTextRunnerSnapshot final : public TextRunnerSnapshot {
public:
  GlimmerTextRunnerSnapshot(
      std::shared_ptr<GlimmerModel> model,
      std::unique_ptr<models::glimmer::SessionSnapshot> snapshot,
      std::size_t position, std::vector<std::uint16_t> feats = {})
      : model(std::move(model)),
        snapshot(std::move(snapshot)),
        position(position),
        feats(std::move(feats)) {}

  [[nodiscard]] std::size_t PayloadBytes() const noexcept override {
    return (snapshot == nullptr ? 0 : snapshot->SizeBytes()) + feats.size() * sizeof(std::uint16_t);
  }

  /// DFlash target features (bfloat16) of the last prompt rows before
  /// `position` that a draft needs to start there; empty without a draft.
  std::vector<std::uint16_t> feats;

  std::shared_ptr<GlimmerModel> model;
  std::unique_ptr<models::glimmer::SessionSnapshot> snapshot;
  std::size_t position;
};

GlimmerTextRunnerState& RequireGlimmerState(TextRunnerState& state) {
  auto* glimmer = dynamic_cast<GlimmerTextRunnerState*>(&state);
  if (glimmer == nullptr) {
    throw std::logic_error("text runner state is not Glimmer");
  }
  return *glimmer;
}

const GlimmerTextRunnerState& RequireGlimmerState(
    const TextRunnerState& state) {
  const auto* glimmer = dynamic_cast<const GlimmerTextRunnerState*>(&state);
  if (glimmer == nullptr) {
    throw std::logic_error("text runner state is not Glimmer");
  }
  return *glimmer;
}

class GlimmerTextRunner : public HipTextModelRunner {
public:
  const core::engine::DeviceMemoryOwner* OwnedModel() const override {
    return model_.get();
  }
  // Batch contract (see TextModelRunner): native DecodeBatch / AdvanceBatch /
  // AdvanceBatchWithPrefillChunk (all without a shared draft; with one they
  // fall back to serial or refuse); the multi-token merged entry point is an
  // explicit refusal because the DFlash verify path is per-session.
  [[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const override {
    return core::compute::flash_sink::FlashSinkDecodeKernelSingleton();
  }

  sampling::JsonConstraint::ToolFormat ToolFormat() const override {
    return sampling::JsonConstraint::ToolFormat::kAtem;
  }

  GlimmerTextRunner(std::shared_ptr<GlimmerModel> model,
                    std::uint32_t max_context,
                    std::shared_ptr<GlimmerTextRunnerState::SharedDraft>
                        shared_draft = nullptr,
                    std::uint32_t max_draft_tokens = 0)
      : model_(std::move(model)),
        max_context_(max_context),
        shared_draft_(std::move(shared_draft)),
        max_draft_tokens_(max_draft_tokens) {
    // Turn-boundary stops from the template: the end-of-turn markers end
    // generation, while the continuation marker never does on its own.
    for (const char* marker : {"<|eot|>", "<|eot_id|>"}) {
      if (const auto id = model_->tokenizer().FindSpecialToken(marker)) {
        turn_stops_.push_back(static_cast<std::int32_t>(*id));
      }
    }
  }

  /// The encoder itself loads on the first image request (resident weights
  /// must not move the sessions' device allocations).
  void EnableVision(std::string mmproj_path) {
    for (const auto& [name, slot] :
         {std::pair<const char*, std::int32_t*>{"<|image_start|>", &image_start_},
          {"<|image|>", &image_pad_},
          {"<|image_end|>", &image_end_}}) {
      const auto id = model_->tokenizer().FindSpecialToken(name);
      if (!id)
        throw std::runtime_error(std::string("Glimmer vocabulary has no ") + name);
      *slot = static_cast<std::int32_t>(*id);
    }
    vision_path_ = std::move(mmproj_path);
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    const auto tokens = RenderAndTokenize(request);
    if (!tokens)
      return std::nullopt;
    return tokens->size();
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (!HasImages(request)) {
      auto tokens = RenderAndTokenize(request);
      if (!tokens)
        return std::nullopt;
      return TextPreparedPrompt{std::move(*tokens), {}, 0};
    }
    std::vector<std::shared_ptr<const EncodedImage>> encoded;
    std::vector<std::size_t> counts;
    for (const auto& image : DecodeImages(request)) {
      encoded.push_back(Encode(image));
      counts.push_back(static_cast<std::size_t>(encoded.back()->cols) *
                       encoded.back()->rows);
    }
    std::vector<ImageSpan> spans;
    auto tokens = BuildImageTokens(request, counts, &spans);
    auto context = std::make_shared<GlimmerImageContext>();
    std::vector<std::uint8_t> running;
    for (std::size_t i = 0; i < spans.size(); ++i) {
      const auto& e = *encoded.at(i);
      if (e.features.size() != spans[i].count * gv::Encoder::kProjDim)
        throw std::logic_error("Glimmer image feature rows do not match the prompt");
      context->cache_prefixes.push_back({spans[i].first, running});
      running.insert(running.end(), e.identity.begin(), e.identity.end());
      context->spans.push_back({spans[i].first, spans[i].count,
                                context->features.size() / gv::Encoder::kProjDim});
      context->features.insert(context->features.end(), e.features.begin(),
                               e.features.end());
    }
    context->cache_identity = std::move(running);
    return TextPreparedPrompt{std::move(tokens), std::move(context), 0};
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    auto& st = RequireGlimmerState(state);
    if (!context) {
      st.SetImages(nullptr);
      return;
    }
    const auto* image = dynamic_cast<const GlimmerImageContext*>(context.get());
    if (image == nullptr)
      throw std::invalid_argument("invalid Glimmer prompt context");
    st.SetImages(image);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_->ModelName(),
        .state_abi = std::string(kGlimmerStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .incremental_prefill = true,
                .snapshot = false,
                .fork = false,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = shared_draft_ != nullptr,
                .batched_multi_token_decode = shared_draft_ != nullptr,
                .batched_multi_token_decode_max_width =
                    shared_draft_ != nullptr ? std::size_t{8} : std::size_t{0},
                .prefix_reuse = false,
                .mixed_prefill_decode = true,
                .prefill_chunks_at_frontier = true,
                .shared_prefill_chunks = true,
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
    return mbufo::CapabilityForFamily(mbufo::ReasoningFamily::kGlimmer);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {"", "", {}};
  }

  [[nodiscard]] std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const override {
    return core::engine::AttentionDeclaration{
        models::glimmer::DescribeAttentionGeometry(*model_),
        models::glimmer::DescribeAttentionKernels(),
        models::glimmer::DescribeKvSupport()};
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    const auto attn = AttentionDeclaration();
    RunnerContractDeclarations d;
    d.engine_name = "glimmer";
    d.moe = false;
    d.attention = true;
    d.attention_geometry = attn->geometry;
    d.attention_kernels = attn->kernels;
    d.kv_support = attn->kv_support;
    d.continuation = {
        ContinuationFeature::No("disabled while DFlash draft state is active"),
        ContinuationFeature::No("disabled while DFlash draft state is active"),
        ContinuationFeature::No("no cache::Adapter")};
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
    const auto tools =
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools};
    if (HasImages(request)) {
      std::vector<std::size_t> counts;
      for (const auto& image : DecodeImages(request)) {
        const auto size = gv::TargetSize(image.width, image.height);
        counts.push_back(static_cast<std::size_t>(size.width / gv::kAlign) *
                         (size.height / gv::kAlign));
      }
      return BuildImageTokens(request, counts, nullptr);
    }
    const std::string prompt =
        model_->weights().config.recipient_chat
            ? glimmer_v15::RenderPrompt(request.messages, tools,
                                        request.reasoning)
            : GlimmerRenderPrompt(request.messages, tools);
    if (prompt.empty())
      return std::nullopt;
    return Tokenize(prompt);
  }

  [[nodiscard]] TextGenerationBackend::InitialOutputState InitialOutputState(
      const ChatRequest&) const override {
    // 1.5 output is translated to `<think>..</think>answer`. Declare
    // reasoning-first: the structured parser still accepts a direct
    // ATEM marker via ReasoningToolMarkers, and the WithReasoning
    // grammar wrap lets a required call follow the think block.
    if (model_->weights().config.recipient_chat)
      return TextGenerationBackend::InitialOutputState::kReasoning;
    return TextGenerationBackend::InitialOutputState::kContent;
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    const auto ids = GlimmerEngineTokens(tokens);
    return model_->Decode(ids);
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> CreateState() const override {
    return std::make_unique<GlimmerTextRunnerState>(model_, shared_draft_,
                                                    max_draft_tokens_);
  }

  [[nodiscard]] bool IsTurnStopToken(std::int32_t token) const noexcept {
    if (model_->IsStopToken(token))
      return true;
    return std::ranges::find(turn_stops_, token) != turn_stops_.end();
  }

  [[nodiscard]] std::string DecodeToken(GlimmerTextRunnerState& glimmer,
                                        std::int32_t token) const {
    std::string piece = model_->Decode(std::span<const std::int32_t>(&token, 1));
    if (!model_->weights().config.recipient_chat)
      return piece;
    return glimmer.recipients().Feed(piece);
  }

  // Glimmer Sync replays only the delta when the prompt extends the retained
  // prefix and resynchronizes from zero otherwise, so every prefill step
  // replays the whole retained prefix through one Sync call.
  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& glimmer = RequireGlimmerState(state);
    if (offset != glimmer.position()) {
      throw std::logic_error(
          "Glimmer prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("Glimmer prefill has no remaining input");
    }
    std::size_t next_position =
        offset + std::min(max_input_tokens, prompt.size() - offset);
    if (next_position > max_context_) {
      throw std::runtime_error("Glimmer prompt exceeds the served context");
    }
    const auto prefix = GlimmerEngineTokens(prompt.first(next_position));
    std::string error;
    GlimmerSession::SyncControl control{.marks = state.prefill_marks(),
                                        .poll = state.prefill_poll()};
    if (glimmer.speculative_enabled()) {
      // DFlash: capture the tapped-layer features of every prompt row during
      // the prefill; the draft is primed with them once the prompt is complete.
      const auto tap_ids = glimmer.draft().TargetHiddenLayerIds();
      if (offset == 0) {
        glimmer.ResetSpeculative();
        // A previous request on this session may have left speculation for
        // plain batched decode (taps off); re-arm them for this prompt.
        if (!glimmer.session().EnableDraftTaps(tap_ids, &error))
          throw std::runtime_error("Glimmer draft taps failed: " + error);
        // Sync keeps the rows this session shares with its previous prompt,
        // but their draft features are gone: the draft would stay unprimed
        // for the whole request, and for every checkpoint taken from it.
        // A short shared prefix (usually just BOS) is cheaper to recompute.
        constexpr std::size_t kRecomputeShared = 256;
        const auto synced = glimmer.session().SyncedTokens();
        const auto shared =
            std::ranges::mismatch(synced, prefix).in1 - synced.begin();
        if (static_cast<std::size_t>(shared) <= kRecomputeShared)
          glimmer.session().TruncateTo(0);
      }
      glimmer.BeginFeatures(offset, next_position, state.prefill_marks());
      GlimmerSession::TapSink sink;
      sink.layers.assign(tap_ids.begin(), tap_ids.end());
      // Stage tap rows through shared pinned memory copier (avoids driver
      // pageable-page registration stalling GPU queues on long prefill).
      hip::PinnedCopier pinned_copier(nullptr, std::size_t{16} << 20);
      std::vector<float> tap_host;
      sink.fn = [&](std::uint32_t layer, const float* d_rows, std::uint32_t n,
                    std::uint32_t start) {
        glimmer.NoteFeatureStart(start);
        const auto [lo, hi] = glimmer.WantedFeatures(start, n);
        if (lo >= hi)
          return;
        for (std::size_t slot = 0; slot < sink.layers.size(); ++slot) {
          if (sink.layers[slot] != layer)
            continue;
          const std::size_t elems = (hi - lo) * glimmer.hidden();
          tap_host.resize(elems);
          if (pinned_copier.ToHost(tap_host.data(),
                                   d_rows + (lo - start) * glimmer.hidden(),
                                   elems * sizeof(float)) != hipSuccess)
            throw std::runtime_error("Glimmer DFlash feature capture failed");
          glimmer.StoreTapRows(slot, lo, hi - lo, tap_host.data());
        }
      };
      if (!glimmer.session().Sync(prefix, &error, &sink, &control)) {
        glimmer.set_position(0);
        glimmer.ResetSpeculative();
        throw std::runtime_error("Glimmer prefill failed: " + error);
      }
      next_position = control.synced;
      glimmer.EndFeatures(offset, next_position);
      if (next_position == prompt.size() &&
          !glimmer.PrimeDraft(prompt.first(next_position))) {
        // Priming refused (e.g. context too long for the draft): decode stays
        // plain autoregressive.
        glimmer.ResetSpeculative();
      }
    } else if (!glimmer.session().Sync(prefix, &error, nullptr, &control)) {
      glimmer.set_position(0);
      throw std::runtime_error("Glimmer prefill failed: " + error);
    }
    next_position = control.synced;
    glimmer.set_position(next_position);
    if (next_position == prompt.size())
      glimmer.recipients().Reset();
    return {
        .consumed_tokens = next_position - offset,
        .decode_ready = next_position == prompt.size(),
    };
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& glimmer = RequireGlimmerState(state);
    if (glimmer.position() >= max_context_)
      return {.stop = true, .piece = {}};
    const auto logits = glimmer.session().Logits();
    if (logits.empty()) {
      throw std::runtime_error("Glimmer token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    auto logprobs = sampling::CollectLogprobs(logits, static_cast<sampling::TokenId>(token), sampler.config().logprobs);
    if (glimmer.stop_at_eos() && IsTurnStopToken(token)) {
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
        .piece = DecodeToken(glimmer, token),
        .logprobs = std::move(logprobs),
    };
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    if (token > static_cast<TextRunnerToken>(
                    std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument("Glimmer token ID exceeds engine range");
    }
    auto& glimmer = RequireGlimmerState(state);
    std::string error;
    if (!glimmer.session().Evaluate(static_cast<std::int32_t>(token), &error)) {
      throw std::runtime_error("Glimmer decode failed: " + error);
    }
    glimmer.set_position(glimmer.position() + 1);
  }

  // Batched single-token decode across sessions through the engine's unified
  // mixed-batch launch. Each lane samples its current frontier on the host,
  // then every pending token advances in one DecodeBatch; a launch refusal
  // falls back to the serial base path. (The scheduler only routes here when
  // the batched multi-token capability is advertised.)
  // DFlash speculative decode: each step commits the
  // accepted drafts plus the target's own next token. The last committed token
  // stays "pending" (committed but not yet forwarded) and anchors the next
  // round, so the verify batch [pending, drafts...] is the only target forward
  // per round. Sampled requests speculate too (SamplerSelector).
  // The step itself falls back to one token where a closed grammar mask or a
  // forced token leaves nothing to draft, so the NVI gate may hand it
  // constrained requests too.
  [[nodiscard]] bool SupportsConstrainedSpeculative() const noexcept override {
    return shared_draft_ != nullptr;
  }

  // Runs a copy of the request sampler through a speculative round. Every
  // verify row that is not a plain argmax (temperature, penalties, a
  // restricting grammar or a forced reasoning end) is drawn on the host exactly
  // as the single-token path would draw it, and a draft is accepted while it
  // equals that draw. The output distribution is therefore the target's own at
  // any temperature.
  class SamplerSelector final : public GlimmerSession::SpecSelector {
  public:
    SamplerSelector(const sampling::SamplerState& sampler, std::size_t vocab)
        : working_(sampler),
          plain_(!sampler.config().uses_random_sampling() &&
                 !sampler.config().penalties_enabled()),
          vocab_(vocab) {}
    std::int32_t Choose(std::uint32_t, std::int32_t device_argmax, const float* device_row_logits) override {
      if (plain_ && !working_.NeedsConstraintMask())
        return device_argmax;
      host_.resize(vocab_);
      if (hipMemcpy(host_.data(), device_row_logits, vocab_ * sizeof(float),
                    hipMemcpyDeviceToHost) != hipSuccess)
        throw std::runtime_error("Glimmer verify row download failed");
      return static_cast<std::int32_t>(working_.Sample(host_));
    }
    void Accept(std::int32_t token) override { working_.Accept(static_cast<sampling::TokenId>(token)); }
    // The random draws of the round belong to the request; its history advances
    // when the pool accepts the tokens.
    void Publish(sampling::SamplerState& sampler) const {
      sampler.CopyDrawStateFrom(working_);
    }

   private:
    sampling::SamplerState working_;
    bool plain_;
    std::size_t vocab_;
    std::vector<float> host_;
  };

  [[nodiscard]] TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    if (max_tokens == 0) {
      throw std::invalid_argument(
          "text runner decode step budget must be at least one token");
    }
    auto& glimmer = RequireGlimmerState(state);
    if (glimmer.prime_pending())
      (void)glimmer.TryPrimeFromRestore();
    // A lazy tool grammar (requests that carry `tools`) admits the whole
    // vocabulary until a call starts, so rounds run speculatively while the
    // mask is open and the selector below applies the mask at any verify row
    // where it closes. Inside a call (mask restrictive) the step is the
    // ordinary single-token one.
    const bool speculate = shared_draft_ != nullptr &&
                           glimmer.speculative_enabled() &&
                           glimmer.speculative_primed() &&
                           !sampler.ForcedToken().has_value() &&
                           !sampler.NeedsConstraintMask();
    if (!speculate) {
      if (glimmer.speculative_pending() && !glimmer.committed().empty()) {
        // A grammar-restricted position (inside a tool call) ends this request's speculation: forward the pending
        // anchor so session length and committed tokens agree again, then decode plainly.
        std::string error;
        if (!glimmer.session().Evaluate(glimmer.committed().back(), &error))
          throw std::runtime_error("Glimmer decode failed: " + error);
        glimmer.StopSpeculating();
      }
      return DecodeSingleStep(state, sampler);
    }
    TextDecodeStep result;
    if (glimmer.position() >= max_context_) {
      result.stop = true;
      return result;
    }
    std::vector<std::int32_t> out;
    glimmer.session().SetRoundLogprobs(sampler.config().logprobs);
    std::optional<sampling::TokenLogprobs> first_logprobs;
    if (!glimmer.speculative_pending()) {
      // First token: the target's own prediction after the prompt, committed
      // and left pending.
      const auto first_logits = glimmer.session().Logits();
      const auto first_token =
          static_cast<std::int32_t>(sampler.Sample(first_logits));
      out.assign(1, first_token);
      first_logprobs = sampling::CollectLogprobs(
          first_logits, first_token, sampler.config().logprobs);
    } else {
      std::string error;
      const std::uint64_t drafted_before = glimmer.draft().drafted();
      const std::uint64_t accepted_before = glimmer.draft().accepted();
      SamplerSelector selector(sampler, glimmer.session().Logits().size());
      if (!glimmer.session().SpeculativeStep(
              glimmer.draft(), glimmer.committed(), max_draft_tokens_, &out,
              &error,
              static_cast<std::uint32_t>(std::min<std::size_t>(max_tokens, 32)),
              &selector)) {
        throw std::runtime_error("Glimmer speculative decode failed: " + error);
      }
      selector.Publish(sampler);
      result.draft_rounds = 1;
      result.draft_tokens =
          static_cast<std::size_t>(glimmer.draft().drafted() - drafted_before);
      result.draft_accepted_tokens = static_cast<std::size_t>(
          glimmer.draft().accepted() - accepted_before);
    }
    const std::size_t committed_before = glimmer.committed().size();
    const auto& session_logprobs = glimmer.session().LastRoundLogprobs();
    const std::vector<sampling::TokenLogprobs> round_logprobs =
        first_logprobs ? std::vector<sampling::TokenLogprobs>{*first_logprobs}
                       : session_logprobs;
    std::size_t lp_index = 0;
    for (const std::int32_t token : out) {
      auto logprobs = lp_index < round_logprobs.size()
                            ? std::optional(round_logprobs[lp_index])
                            : std::nullopt;
      ++lp_index;
      glimmer.committed().push_back(token);
      if (result.stop)
        continue;
      if (glimmer.stop_at_eos() && IsTurnStopToken(token)) {
        result.terminal_logprobs = std::move(logprobs);
        result.stop = true;
        continue;
      }
      // NVI contract: never sampler.Accept here; the pool accepts each
      // published selection exactly once (double Accept corrupts the
      // repetition penalty window).
      result.selections.push_back(
          TextDecodeSelection{.stop = false,
                              .token = static_cast<TextRunnerToken>(token),
                              .piece = DecodeToken(glimmer, token),
                              .logprobs = std::move(logprobs)});
    }
    FinishRound(glimmer, result.stop,
                committed_before + result.selections.size());
    return result;
  }

  // Settles a lane after a speculative round. A round may run past the stop
  // token: everything beyond the `visible` tokens is dropped, and the last
  // published token is forwarded, so the retained session covers exactly the
  // visible history.
  static void FinishRound(GlimmerTextRunnerState& glimmer, bool stop,
                          std::size_t visible) {
    auto& committed = glimmer.committed();
    glimmer.set_speculative_pending(!stop);
    if (stop) {
      committed.resize(visible);
      auto& session = glimmer.session();
      session.TruncateTo(static_cast<std::uint32_t>(visible));
      std::string error;
      if (visible != 0 && session.Length() + 1 == visible &&
          !session.Evaluate(committed.back(), &error))
        throw std::runtime_error("Glimmer decode failed: " + error);
    }
    glimmer.set_position(committed.size());
  }

  // Joint speculative decode for 2+ resident requests: every lane drafts on its
  // own draft session and ALL lanes' verify rows run in one target pass (each
  // weight read once). Lanes that have not taken their first token yet do so
  // here (a sample of the prompt logits, no forward). Returns false, with
  // nothing mutated, when any lane cannot speculate (grammar, logprobs, forced
  // token, context end) so the caller falls back to plain batched decode.
  [[nodiscard]] bool TrySpeculativeBatch(std::span<const TextRunnerDecode> decodes,
                                         std::vector<TextDecodeStep>& steps) const {
    const std::size_t n = decodes.size();
    if (n < 2 || n > 32) return false;
    for (std::size_t i = 0; i < n; ++i) {
      auto& glimmer = RequireGlimmerState(decodes[i].state.get());
      auto& sampler = decodes[i].sampler.get();
      if (glimmer.prime_pending())
        (void)glimmer.TryPrimeFromRestore();
      if (decodes[i].max_tokens == 0 || !glimmer.speculative_enabled() ||
          !glimmer.speculative_primed() || sampler.ForcedToken().has_value() ||
          sampler.config().constraint != nullptr ||
          sampler.NeedsConstraintMask() ||
          sampler.config().logprobs.has_value() ||
          glimmer.position() >= max_context_)
        return false;
    }
    std::vector<GlimmerSession::SpecBatchItem> items;
    std::vector<std::size_t> lane_of;
    std::vector<std::vector<std::int32_t>> outs(n);
    std::vector<std::uint64_t> drafted_before(n, 0), accepted_before(n, 0);
    std::vector<SamplerSelector> selectors;
    selectors.reserve(n);
    for (std::size_t i = 0; i < n; ++i) {
      auto& glimmer = RequireGlimmerState(decodes[i].state.get());
      if (!glimmer.speculative_pending()) continue;
      drafted_before[i] = glimmer.draft().drafted();
      accepted_before[i] = glimmer.draft().accepted();
      auto& selector = selectors.emplace_back(
          decodes[i].sampler.get(), glimmer.session().Logits().size());
      items.push_back(GlimmerSession::SpecBatchItem{
          .session = &glimmer.session(),
          .draft = &glimmer.draft(),
          .committed = glimmer.committed(),
          .n_draft = static_cast<std::uint32_t>(max_draft_tokens_),
          .max_emit = static_cast<std::uint32_t>(
              std::min<std::size_t>(decodes[i].max_tokens, 32)),
          .out = &outs[i],
          .selector = &selector});
      lane_of.push_back(i);
    }
    if (items.size() >= 2) {
      std::string error;
      if (!GlimmerSession::SpeculativeStepBatch(items, &error)) return false;
    } else if (items.size() == 1) {
      // A single speculating lane: its own (wider) round.
      const std::size_t i = lane_of[0];
      auto& glimmer = RequireGlimmerState(decodes[i].state.get());
      std::string error;
      if (!glimmer.session().SpeculativeStep(
              glimmer.draft(), glimmer.committed(), max_draft_tokens_, &outs[i],
              &error, items[0].max_emit, &selectors[0]))
        throw std::runtime_error("Glimmer speculative decode failed: " + error);
    }
    for (std::size_t k = 0; k < lane_of.size(); ++k)
      selectors[k].Publish(decodes[lane_of[k]].sampler.get());
    steps.assign(n, TextDecodeStep{});
    for (std::size_t i = 0; i < n; ++i) {
      auto& glimmer = RequireGlimmerState(decodes[i].state.get());
      auto& sampler = decodes[i].sampler.get();
      auto& result = steps[i];
      std::vector<std::int32_t>& out = outs[i];
      const std::size_t committed_before = glimmer.committed().size();
      if (std::find(lane_of.begin(), lane_of.end(), i) != lane_of.end()) {
        result.draft_rounds = 1;
        result.draft_tokens = static_cast<std::size_t>(glimmer.draft().drafted() - drafted_before[i]);
        result.draft_accepted_tokens = static_cast<std::size_t>(glimmer.draft().accepted() - accepted_before[i]);
      } else {
        const auto first_logits = glimmer.session().Logits();
        out.assign(1, static_cast<std::int32_t>(sampler.Sample(first_logits)));
      }
      for (const std::int32_t token : out) {
        glimmer.committed().push_back(token);
        if (result.stop) continue;
        if (glimmer.stop_at_eos() && IsTurnStopToken(token)) {
          result.stop = true;
          continue;
        }
        result.selections.push_back(TextDecodeSelection{.stop = false,
                                                       .token = static_cast<TextRunnerToken>(token),
                                                       .piece = DecodeToken(glimmer, token),
                                                       .logprobs = std::nullopt});
      }
      try {
        FinishRound(glimmer, result.stop,
                    committed_before + result.selections.size());
      } catch (...) {
        result.failure = std::current_exception();
      }
    }
    return true;
  }

  // Leaves speculation for every lane of a multi-request decode batch (see
  // DecodeBatch). A lane with a pending speculative token has not forwarded it
  // through the target yet, so its logits are stale: forward those tokens in one
  // joint pass first, then mark the lane plain.
  void DemoteSpeculation(std::span<const TextRunnerDecode> decodes) const {
    std::vector<std::int32_t> tokens;
    std::vector<std::size_t> lanes;
    tokens.reserve(decodes.size());
    // Draft feature taps make the engine refuse the joint decode pass; they
    // are only needed while speculating.
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      auto& g = RequireGlimmerState(decodes[i].state.get());
      if (g.speculative_enabled()) {
        std::string tap_error;
        (void)g.session().EnableDraftTaps(std::span<const std::uint32_t>{},
                                          &tap_error);
      }
    }
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      auto& glimmer = RequireGlimmerState(decodes[i].state.get());
      if (!glimmer.speculative_enabled())
        continue;
      if (glimmer.speculative_pending() && !glimmer.committed().empty()) {
        tokens.push_back(glimmer.committed().back());
        lanes.push_back(i);
      }
    }
    std::vector<GlimmerSession::BatchItem> items;
    items.reserve(lanes.size());
    for (std::size_t k = 0; k < lanes.size(); ++k) {
      auto& glimmer = RequireGlimmerState(decodes[lanes[k]].state.get());
      items.push_back(
          {&glimmer.session(), std::span<const std::int32_t>(&tokens[k], 1)});
    }
    std::string error;
    if (items.size() >= 2 && GlimmerSession::StepBatchExact(items, &error)) {
      // joint pass done
    } else {
      for (std::size_t k = 0; k < lanes.size(); ++k) {
        auto& glimmer = RequireGlimmerState(decodes[lanes[k]].state.get());
        if (!glimmer.session().Evaluate(tokens[k], &error))
          throw std::runtime_error("Glimmer speculation hand-off failed: " +
                                   error);
      }
    }
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      auto& glimmer = RequireGlimmerState(decodes[i].state.get());
      if (glimmer.speculative_enabled())
        glimmer.ResetSpeculative();
    }
  }

  [[nodiscard]] const MixedBatchCapable* MixedBatchOps()
      const noexcept override {
    return &mixed_batch_;
  }
  [[nodiscard]] const JointPrefillCapable* JointPrefillOps()
      const noexcept override {
    return &joint_prefill_;
  }
  [[nodiscard]] const BatchedDecodeCapable* BatchedDecodeOps()
      const noexcept override {
    return shared_draft_ != nullptr ? &batched_decode_ : nullptr;
  }
  [[nodiscard]] const BatchedAdvanceCapable* BatchedAdvanceOps()
      const noexcept override {
    return shared_draft_ == nullptr ? &batched_advance_ : nullptr;
  }

  struct BatchedDecodeImpl final : public BatchedDecodeCapable {
    const GlimmerTextRunner* owner;
    explicit BatchedDecodeImpl(const GlimmerTextRunner* o) : owner(o) {}
    [[nodiscard]] std::size_t MaxWidth() const noexcept override { return 8u; }
    [[nodiscard]] BatchExecStatus DecodeBatch(
        std::span<const TextRunnerDecode> decodes,
        std::vector<TextDecodeStep>* steps_out) const override {
      if (decodes.size() < 2) {
        return BatchExecStatus::kRefused;
      }
      // Several resident requests share one draft model, so drafting serializes
      // them (every switch re-primes the draft) and each round wastes a verify
      // pass: 4 clients measured 8 tok/s against 35 tok/s plain-batched. Past one
      // request the lanes drop to plain batched decode for the rest of their
      // generation: forward each lane's committed-but-pending token, then share
      // one weight read per step like the non-speculative runner.
      if (owner->shared_draft_ != nullptr) {
        std::vector<TextDecodeStep> spec_steps;
        if (owner->TrySpeculativeBatch(decodes, spec_steps)) {
          *steps_out = std::move(spec_steps);
          return BatchExecStatus::kExecuted;
        }
        owner->DemoteSpeculation(decodes);
      }
      std::vector<std::int32_t> pending;
      pending.reserve(decodes.size());
      std::vector<std::size_t> active;
      active.reserve(decodes.size());
      std::vector<TextDecodeStep> steps(decodes.size());
      for (std::size_t index = 0; index < decodes.size(); ++index) {
        auto& glimmer = RequireGlimmerState(decodes[index].state.get());
        if (glimmer.position() >= owner->max_context_) {
          steps[index] = {.stop = true};
          continue;
        }
        const auto logits = glimmer.session().Logits();
        if (logits.empty()) {
          TextDecodeStep failed;
          failed.failure = std::make_exception_ptr(
              std::runtime_error("Glimmer batched decode has no logits"));
          steps[index] = std::move(failed);
          continue;
        }
        const auto token = static_cast<std::int32_t>(
            decodes[index].sampler.get().Sample(logits));
        if (glimmer.stop_at_eos() && owner->IsTurnStopToken(token)) {
          steps[index] = {.stop = true};
          continue;
        }
        pending.push_back(token);
        active.push_back(index);
      }
      if (!active.empty()) {
        std::vector<GlimmerSession::BatchItem> items;
        items.reserve(active.size());
        for (std::size_t k = 0; k < active.size(); ++k) {
          auto& glimmer = RequireGlimmerState(decodes[active[k]].state.get());
          items.push_back({&glimmer.session(),
                           std::span<const std::int32_t>(&pending[k], 1)});
        }
        std::string error;
        if (!GlimmerSession::DecodeBatch(items, &error)) {
          return BatchExecStatus::kRefused;
        }
        for (std::size_t k = 0; k < active.size(); ++k) {
          const std::size_t lane = active[k];
          auto& glimmer = RequireGlimmerState(decodes[lane].state.get());
          glimmer.set_position(glimmer.position() + 1);
          steps[lane].selections.push_back(TextDecodeSelection{
              .stop = false,
              .token = static_cast<TextRunnerToken>(pending[k]),
              .piece = owner->DecodeToken(glimmer, pending[k]),
          });
        }
      }
      *steps_out = std::move(steps);
      return BatchExecStatus::kExecuted;
    }
  };

  // Plain-token advance for every lane through one layer-synchronous engine
  // pass (StepBatchExact: per-item arithmetic bit-identical to Advance). The
  // engine validates before mutating, so a refusal reruns serially with nothing
  // half-applied. A shared draft keeps the serial path (Advance there also
  // feeds the speculative bookkeeping).
  struct BatchedAdvanceImpl final : public BatchedAdvanceCapable {
    const GlimmerTextRunner* owner;
    explicit BatchedAdvanceImpl(const GlimmerTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatch(
        std::span<const TextRunnerAdvance> advances) const override {
      if (advances.size() < 2 || owner->shared_draft_ != nullptr ||
          advances.size() > kGlimmerMaxBatchLanes) {
        return BatchExecStatus::kRefused;
      }
      std::vector<std::int32_t> tokens(advances.size());
      std::vector<GlimmerSession::BatchItem> items;
      items.reserve(advances.size());
      for (std::size_t i = 0; i < advances.size(); ++i) {
        if (advances[i].token > static_cast<TextRunnerToken>(
                                    std::numeric_limits<std::int32_t>::max())) {
          return BatchExecStatus::kRefused;  // host serial path reports per-lane error
        }
        tokens[i] = static_cast<std::int32_t>(advances[i].token);
        auto& glimmer = RequireGlimmerState(advances[i].state.get());
        for (std::size_t j = 0; j < i; ++j) {
          if (&advances[j].state.get() == &advances[i].state.get()) {
            return BatchExecStatus::kRefused;
          }
        }
        items.push_back(
            {&glimmer.session(), std::span<const std::int32_t>(&tokens[i], 1)});
      }
      std::string error;
      if (!GlimmerSession::StepBatchExact(items, &error)) {
        return BatchExecStatus::kRefused;
      }
      for (const auto& advance : advances) {
        auto& glimmer = RequireGlimmerState(advance.state.get());
        glimmer.set_position(glimmer.position() + 1);
      }
      return BatchExecStatus::kExecuted;
    }
  };

  // Several prefilling requests advance one chunk each in ONE layer-synchronous engine pass (rows concatenated: every
  // weight is read once). Lanes are taken in order until the engine's chunk-row cap is full; the rest keep ran=false.
  struct JointPrefillImpl final : public JointPrefillCapable {
    const GlimmerTextRunner* owner;
    explicit JointPrefillImpl(const GlimmerTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus PrefillChunks(
        std::span<TextRunnerPrefillLane> lanes) const override {
      if (lanes.size() < 2 || lanes.size() > kGlimmerMaxBatchLanes)
        return BatchExecStatus::kRefused;
      const std::size_t cap = GlimmerSession::PrefillChunkRows();
      std::size_t total = 0;
      std::vector<std::size_t> chosen, consumed_rows;
      std::vector<std::vector<std::int32_t>> prefixes;
      for (std::size_t i = 0; i < lanes.size(); ++i) {
        auto& lane = lanes[i];
        auto& st = RequireGlimmerState(lane.state.get());
        if (st.has_images())
          return BatchExecStatus::kRefused;
        if (lane.offset != st.position() || lane.offset >= lane.prompt.size() ||
            lane.max_input_tokens == 0)
          continue;
        std::size_t consumed = std::min(
            {lane.max_input_tokens, lane.prompt.size() - lane.offset,
             kGlimmerMaxChunkRows});
        if (total + consumed > cap) {
          if (cap <= total || cap - total < 16)
            break;
          consumed = cap - total;
        }
        if (lane.offset + consumed > owner->max_context_)
          continue;
        total += consumed;
        chosen.push_back(i);
        consumed_rows.push_back(consumed);
      }
      if (chosen.size() < 2)
        return BatchExecStatus::kRefused;
      prefixes.reserve(chosen.size());
      std::vector<GlimmerSession::ChunkItem> chunks;
      chunks.reserve(chosen.size());
      std::vector<GlimmerSession::TapSink> sinks(chosen.size());
      std::vector<std::vector<float>> tap_hosts(chosen.size());
      hip::PinnedCopier pinned_copier(nullptr, std::size_t{16} << 20);
      std::vector<bool> with_taps(chosen.size(), false);
      std::string error;
      for (std::size_t k = 0; k < chosen.size(); ++k) {
        auto& lane = lanes[chosen[k]];
        auto& st = RequireGlimmerState(lane.state.get());
        const std::size_t next = lane.offset + consumed_rows[k];
        prefixes.push_back(GlimmerEngineTokens(lane.prompt.first(next)));
        GlimmerSession::TapSink* sink_ptr = nullptr;
        if (owner->shared_draft_ != nullptr && st.speculative_enabled()) {
          const auto tap_ids = st.draft().TargetHiddenLayerIds();
          if (lane.offset == 0) {
            st.ResetSpeculative();
            if (!st.session().EnableDraftTaps(tap_ids, &error))
              throw std::runtime_error("Glimmer draft taps failed: " + error);
            constexpr std::size_t kRecomputeShared = 256;
            const auto synced = st.session().SyncedTokens();
            const auto shared =
                std::ranges::mismatch(synced, prefixes.back()).in1 -
                synced.begin();
            if (static_cast<std::size_t>(shared) <= kRecomputeShared)
              st.session().TruncateTo(0);
          }
          st.BeginFeatures(lane.offset, next, lane.state.get().prefill_marks());
          auto& sink = sinks[k];
          auto& tap_host = tap_hosts[k];
          sink.layers.assign(tap_ids.begin(), tap_ids.end());
          sink.fn = [&st, &sink, &tap_host, &pinned_copier](
                        std::uint32_t layer, const float* d_rows,
                        std::uint32_t n, std::uint32_t start) {
            st.NoteFeatureStart(start);
            const auto [lo, hi] = st.WantedFeatures(start, n);
            if (lo >= hi)
              return;
            for (std::size_t slot = 0; slot < sink.layers.size(); ++slot) {
              if (sink.layers[slot] != layer)
                continue;
              const std::size_t elems = (hi - lo) * st.hidden();
              tap_host.resize(elems);
              if (pinned_copier.ToHost(tap_host.data(),
                                       d_rows + (lo - start) * st.hidden(),
                                       elems * sizeof(float)) != hipSuccess)
                throw std::runtime_error("Glimmer DFlash feature capture failed");
              st.StoreTapRows(slot, lo, hi - lo, tap_host.data());
            }
          };
          sink_ptr = &sink;
          with_taps[k] = true;
        }
        chunks.push_back({&st.session(),
                          std::span<const std::int32_t>(prefixes.back()),
                          lane.offset, sink_ptr});
      }
      const auto status = GlimmerSession::PrefillBatch(chunks, &error);
      if (status != BatchExecStatus::kExecuted) {
        if (status == BatchExecStatus::kRefused)
          return BatchExecStatus::kRefused;
        for (std::size_t k = 0; k < chosen.size(); ++k) {
          auto& st = RequireGlimmerState(lanes[chosen[k]].state.get());
          st.set_position(0);
          if (with_taps[k])
            st.ResetSpeculative();
        }
        throw std::runtime_error("Glimmer multi-prefill failed: " + error);
      }
      for (std::size_t k = 0; k < chosen.size(); ++k) {
        auto& lane = lanes[chosen[k]];
        auto& st = RequireGlimmerState(lane.state.get());
        const std::size_t next = lane.offset + consumed_rows[k];
        if (with_taps[k]) {
          st.EndFeatures(lane.offset, next);
          if (next == lane.prompt.size() &&
              !st.PrimeDraft(lane.prompt.first(next))) {
            st.ResetSpeculative();
          }
        }
        st.set_position(next);
        lane.step = {.consumed_tokens = consumed_rows[k],
                     .decode_ready = next == lane.prompt.size()};
        lane.ran = true;
      }
      return BatchExecStatus::kExecuted;
    }
  };

  // Merged plain-advance + prefill chunk: the chunk rows ride the same
  // layer-synchronous engine pass as the single-token advances. Bit-identical
  // to Prefill (Sync of the same delta) followed by AdvanceBatch; the chunk is
  // capped at the engine's 512-row step, which only matters when the scheduler
  // budget exceeds it (the remainder goes through the next call). Refuses with
  // nothing mutated for shapes the engine step cannot host.
  struct MixedBatchImpl final : public MixedBatchCapable {
    const GlimmerTextRunner* owner;
    explicit MixedBatchImpl(const GlimmerTextRunner* o) : owner(o) {}
    [[nodiscard]] BatchExecStatus AdvanceBatchWithPrefillChunk(
        std::span<const TextRunnerAdvance> advances,
        std::span<std::exception_ptr> advance_failures,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step) const override {
      static const bool trace =
          std::getenv("MBUFO_GLIMMER_MIXED_TRACE") != nullptr;
      const auto refuse = [&](const char* why) {
        if (trace)
          std::fprintf(stderr, "[glimmer-mixed] refused: %s\n", why);
        return BatchExecStatus::kRefused;
      };
      auto& chunk_state = RequireGlimmerState(prefill_state);
      if (chunk_state.has_images())
        return refuse("glimmer mixed batch does not carry image rows");
      if (trace)
        std::fprintf(stderr,
                     "[glimmer-mixed] enter lanes=%zu offset=%zu pos=%zu\n",
                     advances.size(), offset, chunk_state.position());
      if (owner->shared_draft_ != nullptr || advances.empty() ||
          advances.size() + 1 > kGlimmerMaxBatchLanes ||
          offset != chunk_state.position() || offset >= prompt.size() ||
          max_input_tokens == 0) {
        return refuse("glimmer mixed batch preconditions unmet");
      }
      const std::size_t consumed = std::min(
          {max_input_tokens, prompt.size() - offset, kGlimmerMaxChunkRows});
      const std::size_t next_position = offset + consumed;
      if (next_position > owner->max_context_)
        return refuse("glimmer mixed chunk exceeds the served context");
      std::vector<std::int32_t> tokens(advances.size());
      std::vector<GlimmerSession::BatchItem> items;
      items.reserve(advances.size());
      for (std::size_t i = 0; i < advances.size(); ++i) {
        if (advances[i].token > static_cast<TextRunnerToken>(
                                    std::numeric_limits<std::int32_t>::max())) {
          return refuse("glimmer mixed token exceeds engine range");
        }
        tokens[i] = static_cast<std::int32_t>(advances[i].token);
        auto* lane = &RequireGlimmerState(advances[i].state.get());
        if (lane == &chunk_state)
          return refuse("glimmer mixed batch lane is the prefill state");
        for (std::size_t j = 0; j < i; ++j) {
          if (&advances[j].state.get() == &advances[i].state.get())
            return refuse("glimmer mixed batch has a duplicate lane");
        }
        items.push_back(
            {&lane->session(), std::span<const std::int32_t>(&tokens[i], 1)});
      }
      const auto prefix = GlimmerEngineTokens(prompt.first(next_position));
      GlimmerSession::ChunkItem chunk{
          &chunk_state.session(), std::span<const std::int32_t>(prefix), offset};
      std::string error;
      const auto status =
          GlimmerSession::DecodeBatchWithChunk(items, chunk, &error);
      if (status != BatchExecStatus::kExecuted) {
        if (status == BatchExecStatus::kRefused)
          return refuse(error.c_str());
        // The engine validated up front, so a failure here is mid-pass: no lane
        // can be trusted to have advanced.
        chunk_state.set_position(0);
        for (std::size_t i = 0; i < advances.size(); ++i) {
          advance_failures[i] = std::make_exception_ptr(
              std::runtime_error("Glimmer mixed advance failed: " + error));
        }
        return BatchExecStatus::kError;
      }
      for (std::size_t i = 0; i < advances.size(); ++i) {
        advance_failures[i] = nullptr;
        auto& lane = RequireGlimmerState(advances[i].state.get());
        lane.set_position(lane.position() + 1);
      }
      chunk_state.set_position(next_position);
      chunk_step = {.consumed_tokens = consumed,
                    .decode_ready = next_position == prompt.size()};
      if (trace) {
        std::fprintf(stderr, "[glimmer-mixed] lanes=%zu chunk=%zu offset=%zu\n",
                     advances.size(), consumed, offset);
      }
      return BatchExecStatus::kExecuted;
    }

    // Speculative-mixed step (L3.4) for Glimmer DFlash: runs the active
    // speculative decode lanes (SpeculativeStepBatch for 2+ lanes, or the
    // single-lane speculative round for 1) and the prefill chunk with full
    // TapSink feature capture so draft priming remains exact. Refuses cleanly
    // with nothing mutated when preconditions do not hold.
    [[nodiscard]] BatchExecStatus DecodeBatchWithPrefillChunk(
        std::span<const TextRunnerDecode> decodes,
        TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
        std::size_t offset, std::size_t max_input_tokens,
        TextPrefillStep& chunk_step,
        std::vector<TextDecodeStep>* steps_out) const override {
      static const bool trace =
          std::getenv("MBUFO_GLIMMER_MIXED_TRACE") != nullptr;
      const auto refuse = [&](const char* why) {
        if (trace)
          std::fprintf(stderr, "[glimmer-mixed-spec] refused: %s\n", why);
        return BatchExecStatus::kRefused;
      };
      if (owner->shared_draft_ == nullptr || steps_out == nullptr ||
          decodes.empty() || decodes.size() > kGlimmerMaxBatchLanes)
        return refuse("unsupported shape or draft disabled");
      auto& chunk_state = RequireGlimmerState(prefill_state);
      if (chunk_state.has_images() || offset != chunk_state.position() ||
          offset >= prompt.size() || max_input_tokens == 0)
        return refuse("prefill chunk preconditions unmet");
      const std::size_t chunk_cap = std::min<std::size_t>(
          {max_input_tokens, prompt.size() - offset, kGlimmerMaxChunkRows});
      if (offset + chunk_cap > owner->max_context_)
        return refuse("prefill chunk exceeds served context");
      for (std::size_t i = 0; i < decodes.size(); ++i) {
        auto* st = &decodes[i].state.get();
        if (st == nullptr || st == &prefill_state)
          return refuse("invalid or shared decode session");
        for (std::size_t j = 0; j < i; ++j) {
          if (&decodes[j].state.get() == st)
            return refuse("duplicate decode session");
        }
      }
      // Run decoders first so any eligibility refusal leaves prefill untouched.
      if (decodes.size() >= 2) {
        std::vector<TextDecodeStep> steps;
        if (!owner->TrySpeculativeBatch(decodes, steps))
          return refuse("TrySpeculativeBatch refused");
        for (auto& step : steps) {
          step.execution_plan = {
              .kind = TextExecutionPlanKind::kBatched,
              .physical_width = decodes.size() + 1};
        }
        *steps_out = std::move(steps);
      } else {
        auto& g = RequireGlimmerState(decodes[0].state.get());
        auto& s = decodes[0].sampler.get();
        if (g.prime_pending())
          (void)g.TryPrimeFromRestore();
        if (decodes[0].max_tokens == 0 || !g.speculative_enabled() ||
            !g.speculative_primed() || s.ForcedToken().has_value() ||
            s.config().constraint != nullptr || s.NeedsConstraintMask() ||
            s.config().logprobs.has_value() || g.position() >= owner->max_context_)
          return refuse("single decode lane ineligible");
        std::vector<TextDecodeStep> steps(1);
        steps[0] = owner->DecodeSpeculativeImpl(decodes[0].state.get(),
                                                decodes[0].max_tokens, s);
        steps[0].execution_plan = {
            .kind = TextExecutionPlanKind::kBatched,
            .physical_width = 2};
        *steps_out = std::move(steps);
      }
      chunk_step = owner->Prefill(prefill_state, prompt, offset, chunk_cap);
      if (trace) {
        std::fprintf(stderr,
                     "[glimmer-mixed-spec] lanes=%zu chunk=%zu offset=%zu\n",
                     decodes.size(), chunk_step.consumed_tokens, offset);
      }
      return BatchExecStatus::kExecuted;
    }
  };

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    return SelectNext(state, sampler);
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireGlimmerState(state).position();
  }

protected:
  static constexpr std::size_t kGlimmerMaxBatchLanes =
      32;  ///< engine mixed-batch block limit
  static constexpr std::size_t kGlimmerMaxChunkRows =
      512;  ///< engine per-step row limit
  std::shared_ptr<GlimmerModel> model_;
  std::uint32_t max_context_;
  std::shared_ptr<GlimmerTextRunnerState::SharedDraft>
      shared_draft_;  ///< non-null: DFlash speculative decode
  std::uint32_t max_draft_tokens_{0};
  // Turn-boundary stops from the template's turn closers.
  std::vector<std::int32_t> turn_stops_;

  std::string vision_path_;
  mutable std::mutex vision_mutex_;
  mutable std::unique_ptr<gv::Encoder> vision_;
  gv::Encoder& Vision() const {
    const std::lock_guard lock(vision_mutex_);
    if (!vision_) {
      std::string error;
      vision_ = gv::Encoder::Load(vision_path_, &error);
      if (!vision_)
        throw std::runtime_error("Glimmer vision projector failed to load: " + error);
    }
    return *vision_;
  }
  std::int32_t image_start_{-1}, image_pad_{-1}, image_end_{-1};
  struct EncodedImage {
    std::uint32_t cols{0};
    std::uint32_t rows{0};
    std::vector<float> features;
    std::vector<std::uint8_t> identity;  ///< sha256 of weights id + pixels
  };
  struct ImageSpan {
    std::size_t first;
    std::size_t count;
  };
  mutable std::mutex image_mutex_;
  mutable std::list<std::pair<std::string, std::shared_ptr<const EncodedImage>>>
      image_lru_;
  mutable std::unordered_map<std::string, decltype(image_lru_)::iterator>
      image_index_;
  mutable std::size_t image_bytes_{0};
  static constexpr std::size_t kImageCacheBytes = std::size_t{512} << 20;

  static bool HasImages(const ChatRequest& request) {
    for (const auto& m : request.messages)
      if (!m.images.empty())
        return true;
    return false;
  }

  [[nodiscard]] std::vector<core::Image> DecodeImages(
      const ChatRequest& request) const {
    if (vision_path_.empty())
      throw std::invalid_argument(
          "image input requires the vision projector (--mmproj mmproj-*.gguf)");
    std::vector<core::Image> out;
    for (const auto& m : request.messages)
      for (const auto& image : m.images) {
        if (!image.bytes)
          throw std::invalid_argument("image part has no data");
        out.push_back(core::DecodeImage(*image.bytes));
      }
    return out;
  }

  [[nodiscard]] std::shared_ptr<const EncodedImage> Encode(
      const core::Image& image) const {
    crypto::Sha256Hasher hasher;
    const std::string& id = Vision().identity();
    hasher.Update({reinterpret_cast<const std::uint8_t*>(id.data()), id.size()});
    const std::uint32_t dims[2] = {image.width, image.height};
    hasher.Update({reinterpret_cast<const std::uint8_t*>(dims), sizeof dims});
    hasher.Update(image.pixels);
    const auto digest = hasher.Finish();
    const std::string key(reinterpret_cast<const char*>(digest.data()),
                          digest.size());
    {
      const std::lock_guard lock(image_mutex_);
      const auto found = image_index_.find(key);
      if (found != image_index_.end()) {
        image_lru_.splice(image_lru_.begin(), image_lru_, found->second);
        return found->second->second;
      }
    }
    const auto pre = gv::Preprocess(image);
    auto out = std::make_shared<EncodedImage>();
    std::string error;
    if (!Vision().Encode(pre, &out->features, &error))
      throw std::runtime_error("Glimmer vision encode failed: " + error);
    out->cols = pre.cols;
    out->rows = pre.rows;
    out->identity.assign(digest.begin(), digest.end());
    const std::lock_guard lock(image_mutex_);
    if (image_index_.find(key) == image_index_.end()) {
      image_bytes_ += out->features.size() * sizeof(float);
      image_lru_.emplace_front(key, out);
      image_index_[key] = image_lru_.begin();
      while (image_bytes_ > kImageCacheBytes && image_lru_.size() > 1) {
        image_bytes_ -= image_lru_.back().second->features.size() * sizeof(float);
        image_index_.erase(image_lru_.back().first);
        image_lru_.pop_back();
      }
    }
    return out;
  }

  /// The chat prompt with every image replaced by
  /// <|image_start|> + counts[i] placeholder rows + <|image_end|>.
  [[nodiscard]] std::vector<TextRunnerToken> BuildImageTokens(
      const ChatRequest& request, const std::vector<std::size_t>& counts,
      std::vector<ImageSpan>* spans) const {
    static constexpr std::string_view kMarker = "\x01\x02GLIMMER_IMAGE\x02\x01";
    const auto tools =
        request.tool_choice == ChatRequest::ToolChoice::kNone
            ? std::span<const tokenization::ChatTool>{}
            : std::span<const tokenization::ChatTool>{request.tools};
    std::vector<tokenization::ChatMessage> messages = request.messages;
    for (auto& m : messages) {
      if (m.images.empty())
        continue;
      std::string content;
      std::size_t cursor = 0;
      for (const auto& image : m.images) {
        const std::size_t at = std::min(image.offset, m.content.size());
        if (at < cursor)
          throw std::invalid_argument("image offsets must be ascending");
        content.append(m.content, cursor, at - cursor);
        content.append(kMarker);
        cursor = at;
      }
      content.append(m.content, cursor, std::string::npos);
      m.content = std::move(content);
    }
    const std::string prompt =
        model_->weights().config.recipient_chat
            ? glimmer_v15::RenderPrompt(messages, tools, request.reasoning)
            : GlimmerRenderPrompt(messages, tools);
    std::vector<TextRunnerToken> out;
    std::size_t pos = 0, image = 0;
    bool first = true;
    for (;;) {
      const std::size_t at = prompt.find(kMarker, pos);
      const std::string piece =
          prompt.substr(pos, at == std::string::npos ? std::string::npos : at - pos);
      if (!piece.empty() || first)
        for (const std::int32_t id : model_->Tokenize(piece, first))
          out.push_back(static_cast<TextRunnerToken>(id));
      first = false;
      if (at == std::string::npos)
        break;
      if (image >= counts.size())
        throw std::logic_error("more image markers than images");
      out.push_back(static_cast<TextRunnerToken>(image_start_));
      if (spans != nullptr)
        spans->push_back({out.size(), counts[image]});
      out.insert(out.end(), counts[image], static_cast<TextRunnerToken>(image_pad_));
      out.push_back(static_cast<TextRunnerToken>(image_end_));
      ++image;
      pos = at + kMarker.size();
    }
    if (image != counts.size())
      throw std::logic_error("an image marker was lost in the chat template");
    return out;
  }
  MixedBatchImpl mixed_batch_{this};
  JointPrefillImpl joint_prefill_{this};
  BatchedDecodeImpl batched_decode_{this};
  BatchedAdvanceImpl batched_advance_{this};
};

// Plain (draft-less) Glimmer sessions: the whole computed state lives in the
// engine session, so it can be snapshotted and forked. With a DFlash draft the
// primed draft state lives outside the session; the snapshot also carries the prompt features (bf16) so a
// restored prefix can prime the draft again (the base
// class) stays snapshot-free; ValidateRunner ties the capability flags to this
// inheritance.
class GlimmerSnapshotTextRunner final : public GlimmerTextRunner,
                                        public ISnapshotCapable {
public:
  using GlimmerTextRunner::GlimmerTextRunner;

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    auto descriptor = GlimmerTextRunner::Descriptor();
    descriptor.capabilities.snapshot = true;
    descriptor.capabilities.fork = true;
    descriptor.capabilities.prefix_reuse = true;
    descriptor.capabilities.prefill_marks = true;
    descriptor.capabilities.prefill_poll = true;
    descriptor.capabilities.in_pass_checkpoint = true;
    return descriptor;
  }

  [[nodiscard]] std::optional<RunnerContractDeclarations>
  ContractDeclarations() const override {
    using core::engine::ContinuationFeature;
    auto d = GlimmerTextRunner::ContractDeclarations();
    d->continuation = {
        ContinuationFeature::Yes(), ContinuationFeature::Yes(),
        ContinuationFeature::No("runner-level snapshot only; no cache::Adapter")};
    return d;
  }

  [[nodiscard]] const CooperativePrefillCapable* CooperativePrefillOps()
      const noexcept override {
    return &cooperative_prefill_;
  }

  struct CooperativePrefillImpl final : public CooperativePrefillCapable {
    [[nodiscard]] bool SupportsPoll() const noexcept override { return true; }
    [[nodiscard]] bool SupportsMarks() const noexcept override { return true; }
  };
  CooperativePrefillImpl cooperative_prefill_;

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const override {
    return CaptureSnapshot(state);
  }

  // Checkpoints inside a prefill step are cut from the finished state: KV rows
  // and draft features below a position never change afterwards, and Sync keeps
  // the logits of the marked positions.
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> SnapshotAt(
      const TextRunnerState& state, std::size_t position) const override {
    return Capture(RequireGlimmerState(state), position);
  }
  [[nodiscard]] std::size_t SnapshotBytesAt(
      const TextRunnerState& state, std::size_t position) const override {
    const auto& glimmer = RequireGlimmerState(state);
    const std::size_t bytes = glimmer.session().SnapshotPayloadBytes(
        static_cast<std::uint32_t>(position));
    if (bytes == 0)
      throw std::runtime_error("Glimmer snapshot position was not marked");
    return bytes + FeatureBytes(glimmer, position);
  }
  [[nodiscard]] std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      std::size_t position) const override {
    if (position <= offset || position >= prompt.size() ||
        position - offset >= max_input_tokens)
      return std::nullopt;
    const auto& glimmer = RequireGlimmerState(state);
    const std::size_t feats = glimmer.speculative_enabled() &&
                                      glimmer.WillHaveFeatures(offset, position)
                                  ? glimmer.FeatureElements(position)
                                  : 0;
    return glimmer.session().SnapshotBytesFor(position) +
           feats * sizeof(std::uint16_t);
  }
  [[nodiscard]] TextPrefillStep PrefillThrough(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens, std::size_t position,
      std::unique_ptr<TextRunnerSnapshot>* captured,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& = {})
      const override {
    std::vector<std::size_t> marks(state.prefill_marks().begin(),
                                   state.prefill_marks().end());
    if (!std::ranges::binary_search(marks, position))
      marks.insert(std::ranges::upper_bound(marks, position), position);
    state.SetPrefillMarks(std::move(marks));
    auto step = Prefill(state, prompt, offset, max_input_tokens);
    if (offset + step.consumed_tokens > position) {
      const auto started = std::chrono::steady_clock::now();
      *captured = SnapshotAt(state, position);
      step.checkpoint_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - started)
                               .count();
    }
    return step;
  }

  // ISnapshotCapable: native snapshot/fork contract (OOP Task 2).
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const override {
    const auto& glimmer = RequireGlimmerState(state);
    const std::size_t bytes = glimmer.session().SnapshotPayloadBytes();
    if (bytes == 0)
      throw std::runtime_error("Glimmer snapshot has no snapshotable state");
    return bytes + FeatureBytes(glimmer, glimmer.position());
  }

  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const override {
    const auto& glimmer = RequireGlimmerState(state);
    if (glimmer.position() != glimmer.session().Length())
      throw std::logic_error(
          "Glimmer snapshot position does not match the computed KV length");
    return Capture(glimmer, glimmer.position());
  }

  void RestoreOrFork(TextRunnerState& state,
                     const TextRunnerSnapshot& snapshot) const override {
    const auto* typed =
        dynamic_cast<const GlimmerTextRunnerSnapshot*>(&snapshot);
    if (typed == nullptr || typed->model.get() != model_.get() ||
        typed->snapshot == nullptr)
      throw std::invalid_argument(
          "Glimmer snapshot does not belong to this model");
    auto& restored = RequireGlimmerState(state);
    std::string error;
    restored.ResetSpeculative();
    // A fully restored prompt never reaches Prefill's completion reset: the
    // recipient translator must not inherit the previous request's stream
    // state (a leftover in-body translator passes the next response's
    // "to=self<|message|>" header through verbatim).
    restored.recipients().Reset();
    if (!restored.session().RestoreSnapshot(*typed->snapshot, &error)) {
      restored.set_position(0);
      throw std::runtime_error("Glimmer snapshot restore failed: " + error);
    }
    restored.set_position(typed->position);
    if (restored.speculative_enabled()) {
      // Taps back on (a demoted lane had them off) and the prompt features of the restored rows, so the draft can
      // be primed once the rest of the prompt is prefilled. A snapshot without matching features simply leaves
      // the draft unprimed (plain decode for this request).
      const auto tap_ids = restored.draft().TargetHiddenLayerIds();
      if (!restored.session().EnableDraftTaps(tap_ids, &error))
        throw std::runtime_error("Glimmer draft taps failed: " + error);
      const std::size_t rows = typed->feats.size() / restored.feat_width();
      GlimmerFeatureRows feats{.first = typed->position - rows, .rows = rows};
      feats.values.resize(typed->feats.size());
      for (std::size_t i = 0; i < typed->feats.size(); ++i)
        feats.values[i] = Bf16ToFloat(typed->feats[i]);
      restored.SetPromptFeats(std::move(feats));
      const auto synced = restored.session().SyncedTokens();
      if (rows != 0 && synced.size() == typed->position)
        restored.SetPrimePending({synced.begin(), synced.end()});
    }
  }

private:
  [[nodiscard]] static std::size_t FeatureBytes(
      const GlimmerTextRunnerState& glimmer, std::size_t position) {
    const auto* rows = glimmer.FeaturesAt(position);
    return rows == nullptr ? 0 : rows->values.size() * sizeof(std::uint16_t);
  }
  [[nodiscard]] std::unique_ptr<TextRunnerSnapshot> Capture(
      const GlimmerTextRunnerState& glimmer, std::size_t position) const {
    std::string error;
    auto snapshot = glimmer.session().SaveSnapshot(
        &error, static_cast<std::uint32_t>(position));
    if (snapshot == nullptr)
      throw std::runtime_error("Glimmer snapshot failed: " + error);
    std::vector<std::uint16_t> feats;
    if (const auto* rows = glimmer.FeaturesAt(position)) {
      feats.resize(rows->values.size());
      for (std::size_t i = 0; i < feats.size(); ++i)
        feats[i] = FloatToBf16(rows->values[i]);
    }
    return std::make_unique<GlimmerTextRunnerSnapshot>(
        model_, std::move(snapshot), position, std::move(feats));
  }
};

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
      out += Gemma4Trim(message.content + message.framing_suffix);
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

#endif  // ENGINE_ENABLE_HIP
}  // namespace

#if defined(ENGINE_ENABLE_HIP)

std::shared_ptr<TextModelRunner> MakeGlimmerRunner(
    std::shared_ptr<models::glimmer::Model> model, std::uint32_t max_context,
    const std::shared_ptr<void>& shared_draft, std::uint32_t draft_tokens,
    const std::string& vision_model_path) {
  auto shared = std::static_pointer_cast<GlimmerTextRunnerState::SharedDraft>(
      shared_draft);
  if (!vision_model_path.empty() && !std::filesystem::exists(vision_model_path))
    throw std::runtime_error("Glimmer vision projector not found: " + vision_model_path);
  auto runner = std::make_shared<GlimmerSnapshotTextRunner>(
      std::move(model), max_context, std::move(shared), draft_tokens);
  if (!vision_model_path.empty())
    runner->EnableVision(vision_model_path);
  return runner;
}

#endif

}  // namespace mbufo::server
