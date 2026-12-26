#ifndef MBUFO_SERVER_TEXT_MODEL_RUNNER_HPP_
#define MBUFO_SERVER_TEXT_MODEL_RUNNER_HPP_

#include <cstddef>
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "src/cache/adapter.hpp"
#include "src/cache/ledger.hpp"
#include "src/cli/serve/continuation_cache.hpp"
#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/continuation_contract.hpp"
#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/core/reasoning.hpp"
#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_publication_wait.hpp"
#include "src/core/sampling.hpp"

namespace mbufo::expert_stream {
class Store;  // Full definition (HIP) included by runners that own one.
}  // namespace mbufo::expert_stream

namespace mbufo::server {

struct ComponentCacheResources;

using TextRunnerToken = ContinuationToken;

/// Pure-data contract bundle reported by production text runners and enforced
/// at load time before a runner is admitted to serving.
struct RunnerContractDeclarations {
  std::string engine_name;
  bool moe{false};
  bool attention{true};
  std::optional<core::engine::AttentionGeometry> attention_geometry;
  std::optional<core::engine::AttentionKernelInfo> attention_kernels;
  std::optional<core::engine::KvSupport> kv_support;
  std::optional<core::engine::MoeGeometry> moe_geometry;
  std::optional<core::engine::MoeKernelInfo> moe_kernels;
  core::engine::ContinuationDeclaration continuation;
};

struct RunnerValidationReport {
  std::vector<std::string> problems;
  std::vector<std::string> warnings;
  [[nodiscard]] bool ok() const noexcept { return problems.empty(); }
};

class TextModelRunner;

/// Validates a runner's pure-data Attention, MoE, Continuation, and
/// Descriptor consistency declarations (structural, CPU-runnable).
[[nodiscard]] RunnerValidationReport ValidateRunnerContracts(
    const TextModelRunner& runner);

/// Immutable model-owned input which travels with one scheduled request.
/// Cache identity supplements token IDs for inputs such as image embeddings.
struct TextPromptContext {
  virtual ~TextPromptContext() = default;
  std::vector<std::uint8_t> cache_identity;
  std::vector<ContinuationInputPrefix> cache_prefixes;
  [[nodiscard]] std::span<const std::uint8_t> CacheIdentity(
      std::size_t token_count) const {
    return PrefixInputIdentity(cache_identity, cache_prefixes, token_count);
  }
};

struct TextPreparedPrompt {
  std::vector<TextRunnerToken> tokens;
  std::shared_ptr<const TextPromptContext> context;
  /// Snapshot before mutable assistant framing. Zero uses the complete prompt.
  std::size_t cache_prefix_tokens{0};
};

struct TextRunnerRamCacheOptions {
  static constexpr std::size_t kAutomaticMaxBytes = std::size_t{32} << 30;
  static constexpr std::size_t kMaxEntries = 128;
  /// Zero selects min(model snapshot budget, 32 GiB), after session allocation.
  /// Explicit limits may exceed that budget up to the model's ceiling, which
  /// keeps kHostSnapshotHeadroomBytes of host RAM free.
  std::size_t capacity_bytes{0};
  /// Zero uses the default 4 GiB headroom. Positive replaces it everywhere
  /// the headroom applies (ceiling, shortfall) and selects the ceiling as
  /// the automatic budget, without the 32 GiB cap. Set once at process
  /// startup via SetHostReserveBytes() before any runner is built.
  std::size_t reserve_bytes{0};
};

struct TextRunnerDiskCacheOptions {
  static constexpr std::size_t kDefaultCapacityBytes =
      std::size_t{8} * 1024U * 1024U * 1024U;
  std::filesystem::path directory;
  std::size_t capacity_bytes{kDefaultCapacityBytes};
  /// Zero selects 1/8 of available host RAM, capped at capacity_bytes.
  std::size_t staging_capacity_bytes{0};
  /// Shared prefixes shorter than this are cheaper to prefill than to restore.
  std::size_t shared_prefix_min_tokens{128};
  /// Bound on shared-prefix snapshots written while prefilling one request.
  std::size_t shared_prefix_max_boundaries{4};
  /// Minimum token advance before a checkpoint is worth persisting.
  ///
  /// Continuations advance by a few hundred tokens per turn, so persisting
  /// every turn rewrites a largely identical snapshot. The tokens between two
  /// checkpoints are cheaper to re-prefill than that write. Zero disables the
  /// gate.
  std::size_t min_checkpoint_step_tokens{2048};
};

/// MemAvailable from /proc/meminfo text minus CmaFree, in bytes. Free CMA
/// pages count as available but only hold movable pages, not GPU
/// allocations; the kernel's KHO scratch area can make that several GiB.
/// Nullopt when MemAvailable is missing.
[[nodiscard]] std::optional<std::uint64_t> MeminfoAvailableBytes(
    std::string_view meminfo);
/// `host_available` bounded by every cgroup v2 memory limit from the process's
/// cgroup (named in `membership_text`, the /proc/self/cgroup contents) up to
/// `root`. Inactive file pages in memory.stat are reclaimable page cache and
/// are not counted as used; without that line, memory.current is used as is.
[[nodiscard]] std::uint64_t CgroupAvailableBytes(
    const std::filesystem::path& root, std::string_view membership_text,
    std::uint64_t host_available);
/// Sets the process-wide host reserve (--cache-ram-reserve-bytes). Call once
/// during startup, before any runner is built; zero restores the default.
/// Later calls are ignored: budget functions may run concurrently.
void SetHostReserveBytes(std::size_t bytes);
/// True once a non-default reserve has been configured.
[[nodiscard]] bool HostReserveConfigured();
/// The RAM always left to the OS and other processes: the configured
/// reserve, or kHostSnapshotHeadroomBytes when none was set.
[[nodiscard]] std::uint64_t HostReserveBytes();
/// Automatic snapshot budget: half the host RAM available after loading
/// (excluding free CMA pages), after cgroup limits; or the ceiling when a
/// reserve is configured (see HostSnapshotCeilingBytes).
[[nodiscard]] std::size_t HostSnapshotBudgetBytes();
/// Default RAM left to the OS and other processes by an explicit cache
/// limit; --cache-ram-reserve-bytes replaces it (HostReserveBytes()).
inline constexpr std::uint64_t kHostSnapshotHeadroomBytes = std::uint64_t{4}
                                                            << 30;
/// Most an explicit --cache-ram-bytes may claim: available host RAM minus
/// the host reserve.
[[nodiscard]] std::size_t HostSnapshotCeilingBytes();

enum class TextExecutionPlanKind : std::uint8_t {
  kSerial,
  kBatched,
};

struct TextExecutionPlan {
  TextExecutionPlanKind kind{TextExecutionPlanKind::kSerial};
  std::size_t physical_width{1};

  bool operator==(const TextExecutionPlan&) const = default;
};

struct TextRunnerCapabilities {
  bool incremental_prefill{false};
  bool snapshot{false};
  bool fork{false};
  bool final_token_advance_required{true};
  bool incremental_text_is_exact{false};
  bool multi_token_decode{false};
  bool batched_multi_token_decode{false};
  /// Zero means no physical-width limit.
  std::size_t batched_multi_token_decode_max_width{0};
  bool prefix_reuse{true};
  bool in_pass_checkpoint{false};
  /// A completed prefill step leaves a consistent state, so a cancelled
  /// request can keep it as a live prefix for a superseding request.
  bool partial_prefill_retention{false};
  /// Interrupted prefill rolls back to its entry frontier without consuming
  /// input, so cancellation need not wait for the whole pass.
  bool prefill_rollback{false};
  /// Backend implements AdvanceBatchWithPrefillChunk (mixed decode + prefill).
  bool mixed_prefill_decode{false};
  /// Runner honors TextRunnerState's prefill yield: a prompt pass may split
  /// into layer groups and run the callback between them.
  bool layered_prefill{false};
  /// PrefillChunks may run a chunk that ends at a capture frontier (prompt snapshot / checkpoint) short of the
  /// prompt end: the captures run after the step. Verified per engine against sequential output.
  bool prefill_chunks_at_frontier{false};
  /// PrefillChunks reads each weight once for all its lanes, so prompts that
  /// wait while the first batch forms are cheaper together than in turn.
  bool shared_prefill_chunks{false};
  /// Prefill honors the state's prefill marks: SnapshotAt can cut the
  /// continuation state of each mark after the step, so cache checkpoints do
  /// not split the pass.
  bool prefill_marks{false};
  /// Prefill honors the state's prefill poll: a long step ends within about one
  /// chunk's time when asked, so a lone prompt may run in one step without
  /// holding up admission or cancellation.
  bool prefill_poll{false};
};

/// Model-owned compatibility identity for restart-safe snapshots.
///
/// The bytes are canonical and opaque to serving code. They must cover every
/// model, tokenizer, template, layout, precision, context-policy, and adapter
/// property that can change restored continuation semantics. Executable
/// revisions are intentionally excluded when they retain the same state ABI.
struct TextRunnerPersistenceDescriptor {
  std::vector<std::uint8_t> compatibility_identity;
  std::uint32_t payload_version{0};

  bool operator==(const TextRunnerPersistenceDescriptor&) const = default;
};

struct TextRunnerDescriptor {
  std::string model_id;
  std::string state_abi;
  std::uint32_t max_context{0};
  TextRunnerCapabilities capabilities;
  std::optional<TextRunnerPersistenceDescriptor> persistence;
};

/// Optional byte claims made before state allocation.
///
/// A missing value is an explicit "not yet measurable" claim. When both the
/// aggregate state capacity and per-request state are known, the common pool
/// validates the requested concurrency before creating model-private state.
struct TextRunnerResourceClaim {
  std::optional<std::size_t> resident_weights_bytes;
  std::optional<std::size_t> state_capacity_bytes;
  std::optional<std::size_t> per_request_state_bytes;
  std::optional<std::size_t> temporary_scratch_bytes;
  /// Aggregate bytes currently available for immutable retained snapshots.
  ///
  /// The pool queries this again after creating all mutable request states.
  std::optional<std::size_t> retained_snapshot_capacity_bytes;
  /// Most an explicit RAM-cache limit may claim. Missing means the automatic
  /// retained_snapshot_capacity_bytes is also the ceiling.
  std::optional<std::size_t> retained_snapshot_ceiling_bytes;
  bool requires_device_runtime_lock{false};
  /// Experimental: a runner that streams mixture-of-experts weights through
  /// `expert_stream::Store` lets serving size its expert cache together with
  /// the prompt cache. Once the sessions and the prompt cache's backing exist,
  /// serving grants the store what it holds plus the host memory available,
  /// less `headroom_bytes` and the prompt-cache budget still to commit, and
  /// calls `Store::Fit` with it.
  struct ExpertCacheClaim {
    /// The store to size; it must outlive the runner's sessions. Null: the
    /// runner does not stream experts and the other fields are ignored.
    mbufo::expert_stream::Store* store{nullptr};
    /// Host memory left free after the expert cache: buffers the first prompt
    /// still allocates, transient prefill peaks and margin against swap.
    std::size_t headroom_bytes{0};
    /// The automatic RAM prompt-cache budget per session while experts stream:
    /// it bounds `retained_snapshot_capacity_bytes` times the sessions. An
    /// explicit --cache-ram-bytes replaces it. Missing keeps the automatic
    /// budget as without streaming.
    std::optional<std::size_t> prompt_cache_share_per_session_bytes;
  };
  /// Declared last so positional initializers keep their meaning.
  ExpertCacheClaim expert_cache{};
};

/// The automatic RAM prompt-cache budget the claim allows for `sessions`:
/// `retained_snapshot_capacity_bytes`, bounded by the expert-cache claim's
/// share per session when it streams experts.
[[nodiscard]] inline std::size_t AutomaticRetainedBytes(
    const TextRunnerResourceClaim& claim, std::size_t sessions) {
  const auto measured = claim.retained_snapshot_capacity_bytes.value_or(0);
  const auto& experts = claim.expert_cache;
  if (!experts.store || !experts.prompt_cache_share_per_session_bytes)
    return measured;
  const auto share = *experts.prompt_cache_share_per_session_bytes;
  const auto most = std::numeric_limits<std::size_t>::max();
  const auto total =
      sessions && share > most / sessions ? most : share * sessions;
  return std::min(measured, total);
}

struct TextRunnerMeasuredResources {
  std::optional<std::size_t> per_request_state_bytes;
  std::optional<std::size_t> temporary_scratch_bytes;
};

struct TextPrefillStep {
  std::size_t consumed_tokens{0};
  bool decode_ready{false};
  double checkpoint_ms{0};
  bool interrupted{false};
};

/// Hashed n-gram embedding rows a request gathered. Each row was copied from
/// a duplicate in the same gather, served by the row cache or read from disk.
struct TextRunnerNgramRows {
  std::uint64_t rows{0};
  std::uint64_t dedup_rows{0};
  std::uint64_t cache_hits{0};
  std::uint64_t disk_reads{0};
};

// Clean refusal from a fused batch entry point: nothing executed, all
// pending selections intact, the caller runs the legacy pair instead.
// Anything else thrown means partial work (see per-lane failures).
struct MixedBatchRefused : std::logic_error {
  using std::logic_error::logic_error;
};

struct TextDecodeSelection {
  bool stop{false};
  std::optional<sampling::TokenLogprobs> terminal_logprobs;
  TextRunnerToken token{0};
  std::string piece;
  std::optional<sampling::TokenLogprobs> logprobs;
};

struct TextDecodeStep {
  std::vector<TextDecodeSelection> selections;
  /// Number of speculative verification rounds actually executed.
  std::size_t draft_rounds{0};
  std::size_t draft_tokens{0};
  std::size_t draft_accepted_tokens{0};
  /// Of draft_tokens: proposals copied from the context (prompt lookup).
  std::size_t lookup_tokens{0};
  std::size_t lookup_accepted_tokens{0};
  bool stop{false};
  std::optional<sampling::TokenLogprobs> terminal_logprobs;
  /// Execution actually used for this request, including model-owned subgroup
  /// dispatch. A runner's advertised maximum is not evidence of batching.
  TextExecutionPlan execution_plan{};
  std::exception_ptr failure{};
};

/// Model-private state driven only through TextModelRunner work units.
class TextRunnerState : public ContinuationState {
public:
  using CancellationCheck = std::function<bool()>;

  void SetStopAtEos(bool value) noexcept { stop_at_eos_ = value; }
  [[nodiscard]] bool stop_at_eos() const noexcept { return stop_at_eos_; }

  /// Prompt tokens past the next Prefill's frontier, up to the frontier
  /// planned after it. A runner may read their inputs ahead during that call
  /// but never consumes them. Empty outside a prefill step.
  void SetPrefillLookahead(std::span<const TextRunnerToken> tokens) noexcept {
    prefill_lookahead_ = tokens;
  }
  [[nodiscard]] std::span<const TextRunnerToken> prefill_lookahead()
      const noexcept {
    return prefill_lookahead_;
  }
  /// The whole prompt's token count during a prefill step, 0 outside one. A
  /// step's prompt ends at its own frontier, which may be a cache boundary
  /// short of this. A caller driving the runner outside the serve cache
  /// leaves it 0; treat 0 as the step's own prompt end.
  void SetPrefillPromptEnd(std::size_t tokens) noexcept {
    prefill_prompt_end_ = tokens;
  }
  [[nodiscard]] std::size_t prefill_prompt_end() const noexcept {
    return prefill_prompt_end_;
  }

  /// Installs a request-scoped cancellation check for model calls that can
  /// yield internally. Implementations that only yield between work units may
  /// keep the default no-op behavior.
  virtual void SetCancellationCheck(const CancellationCheck&) {}

  /// Layer groups the next prefill pass splits into (1 = unsplit), and the
  /// callback the pass runs between groups. Set by the scheduler only for
  /// runners whose executor supports splitting; empty callback = no yield.
  void SetPrefillYield(std::size_t groups,
                       std::function<void()> yield) noexcept {
    prefill_yield_groups_ = groups;
    prefill_yield_ = std::move(yield);
  }
  [[nodiscard]] std::size_t prefill_yield_groups() const noexcept {
    return prefill_yield_groups_;
  }
  void YieldPrefill() const {
    if (prefill_yield_)
      prefill_yield_();
  }

  /// Checkpoint positions inside the coming step (ascending). Honored under the
  /// prefill_marks capability.
  void SetPrefillMarks(std::vector<std::size_t> marks) noexcept {
    prefill_marks_ = std::move(marks);
  }
  [[nodiscard]] std::span<const std::size_t> prefill_marks() const noexcept {
    return prefill_marks_;
  }
  /// Called during a prefill step with the fraction done; true asks the step to
  /// consume less than granted and return soon. Honored under the prefill_poll
  /// capability.
  using PrefillPoll = std::function<bool(double)>;
  void SetPrefillPoll(PrefillPoll poll) noexcept {
    prefill_poll_ = std::move(poll);
  }
  [[nodiscard]] const PrefillPoll& prefill_poll() const noexcept {
    return prefill_poll_;
  }

  /// Actual request-owned allocations when the provider can measure them.
  [[nodiscard]] virtual TextRunnerMeasuredResources MeasuredResources()
      const noexcept {
    return {};
  }

private:
  bool stop_at_eos_{true};
  std::span<const TextRunnerToken> prefill_lookahead_;
  std::size_t prefill_prompt_end_{};
  std::size_t prefill_yield_groups_{1};
  std::function<void()> prefill_yield_;
  std::vector<std::size_t> prefill_marks_;
  PrefillPoll prefill_poll_;
};

/// Immutable model-owned continuation payload.
///
/// Common serving code may account for the payload but must not inspect or
/// reinterpret its bytes.
class TextRunnerSnapshot : public ContinuationSnapshot {
public:
  TextRunnerSnapshot() = default;
  ~TextRunnerSnapshot() override = default;

  TextRunnerSnapshot(const TextRunnerSnapshot&) = delete;
  TextRunnerSnapshot& operator=(const TextRunnerSnapshot&) = delete;
  TextRunnerSnapshot(TextRunnerSnapshot&&) = delete;
  TextRunnerSnapshot& operator=(TextRunnerSnapshot&&) = delete;
};

struct TextRunnerAdvance {
  std::reference_wrapper<TextRunnerState> state;
  TextRunnerToken token{0};
  std::exception_ptr* failure{nullptr};
};

/// One request of a multi-prefill pass (TextModelRunner::PrefillChunks).
struct TextRunnerPrefillLane {
  std::reference_wrapper<TextRunnerState> state;
  std::span<const TextRunnerToken> prompt;  ///< prompt through the frontier
  std::size_t offset{0};                    ///< first row of this chunk
  std::size_t max_input_tokens{0};
  TextPrefillStep step{};  ///< out: consumed rows / decode_ready when ran
  bool ran{false};         ///< out: the lane advanced
};

struct TextRunnerDecode {
  std::reference_wrapper<TextRunnerState> state;
  std::size_t max_tokens{0};
  std::reference_wrapper<sampling::SamplerState> sampler;
};

/// Coarse text-model adapter used by cache, scheduling, and HTTP layers.
///
/// Prefill and Advance are the only model execution work units. SelectNext
/// exposes the already-computed frontier token separately so streaming does
/// not wait for the following decode forward pass.
///
/// Snapshot capability contract (OOP Task 2): runners with native
/// snapshot/fork support MUST inherit ISnapshotCapable; the capability flags
/// in Descriptor() must match. Runners on the component-cache path
/// (UsesComponentCache()) are exempt: their snapshots flow through the
/// component adapter, not these methods. ValidateRunner enforces the match
/// at startup so a hand-filled bool can never drift from the implementation.
class ISnapshotCapable {
 public:
  virtual ~ISnapshotCapable() = default;
  [[nodiscard]] virtual std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const = 0;
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot> CaptureSnapshot(
      const TextRunnerState& state) const = 0;
  virtual void RestoreOrFork(TextRunnerState& state,
                             const TextRunnerSnapshot& snapshot) const = 0;
};

class TextModelRunner {
public:
  TextModelRunner() = default;
  virtual ~TextModelRunner() = default;

  TextModelRunner(const TextModelRunner&) = delete;
  TextModelRunner& operator=(const TextModelRunner&) = delete;
  TextModelRunner(TextModelRunner&&) = delete;
  TextModelRunner& operator=(TextModelRunner&&) = delete;

  [[nodiscard]] virtual TextRunnerDescriptor Descriptor() const = 0;
  [[nodiscard]] virtual TextRunnerResourceClaim ResourceClaim() const = 0;
  [[nodiscard]] virtual std::vector<TextExecutionPlan> SupportedPlans()
      const = 0;

  /// Prepared before serving and shared by all constrained requests.
  /// A null vocabulary means the runner does not support structured output.
  [[nodiscard]] virtual std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const {
    return nullptr;
  }
  [[nodiscard]] virtual sampling::JsonConstraint::ToolFormat ToolFormat()
      const {
    return sampling::JsonConstraint::ToolFormat::kJson;
  }
  /// Every runner MUST declare its F16 flash-decode kernel through the
  /// shared interface (pure virtual: a new runner cannot compile until
  /// it names its decode-attention kernel). Runners whose decode does
  /// not ride the F16 flash path return a named legacy kernel.
  [[nodiscard]] virtual const core::compute::flash_sink::IFlashDecodeKernel&
  FlashDecodeKernel() const = 0;
  /// Reuse a compiled grammar bound to this runner's vocabulary.
  [[nodiscard]] std::shared_ptr<const sampling::TokenConstraint> BindConstraint(
      std::shared_ptr<const sampling::JsonConstraint> grammar) const;
  /// Builds the vocabulary BindConstraint uses now rather than in the first
  /// constrained request; later calls reuse it. Returns its token count.
  /// Returns zero when the runner has no structured output. Build failures
  /// propagate to the caller.
  std::size_t PrepareConstraintVocabulary() const;

  /// Reasoning tags for a token budget, as llama.cpp's chat format for the
  /// model defines them: `forced_end` is emitted once the budget is spent and
  /// any of `ends` closes reasoning early.
  struct ReasoningTags {
    std::string_view start;
    std::string_view forced_end;
    std::vector<std::string_view> ends;
  };
  [[nodiscard]] virtual ReasoningTags ReasoningBudgetTags() const {
    return {"<think>", "</think>", {"</think>"}};
  }
  /// Machine-readable thinking contract of this runner's model family.
  /// Pure virtual: a new runner MUST declare its family capability via
  /// mbufo::CapabilityForFamily (it does not compile otherwise), so a new
  /// model can never silently fall through the agent interlock.
  [[nodiscard]] virtual mbufo::ReasoningCapability reasoning_capability()
      const = 0;
  /// Pure-data Attention, MoE, and Continuation declarations checked by the
  /// unified serve load gate. HipTextModelRunner makes this pure virtual so
  /// no production GPU LLM runner can compile without answering.
  [[nodiscard]] virtual std::optional<RunnerContractDeclarations>
  ContractDeclarations() const {
    return std::nullopt;
  }
  /// Pure-data Attention + Split-K + KV-mode support declaration (Phase A2).
  /// HipTextModelRunner makes this pure virtual so every production GPU LLM
  /// runner must report AttentionGeometry, AttentionKernelInfo, and KvSupport.
  [[nodiscard]] virtual std::optional<core::engine::AttentionDeclaration>
  AttentionDeclaration() const {
    return std::nullopt;
  }
  /// Free every device allocation owned through this runner (weights, KV,
  /// scratch). The default implementation forwards to OwnedModel() so each
  /// family only supplies its model pointer; families that must drop a
  /// session first override ReleaseAllDeviceMemory() itself. Pure virtual
  /// hook OwnedModel() keeps the "cannot compile until it implements
  /// compliant release" property. Must be idempotent and safe after partial
  /// load failure. Called by the backend before dropping the model.
  virtual const core::engine::DeviceMemoryOwner* OwnedModel() const = 0;
  virtual void ReleaseAllDeviceMemory() const {
    if (const auto* model = OwnedModel(); model != nullptr) {
      model->ReleaseAllDeviceMemory();
    }
  }
  /// Zero when the vocabulary cannot be enumerated.
  [[nodiscard]] virtual std::uint32_t VocabularySize() const { return 0; }
  /// Shared Qwen weights for serve-side embedding/rerank features. Null for
  /// non-Qwen families; the Qwen runner overrides. (Replaces a backend
  /// dynamic_cast to the concrete Qwen runner.)
  [[nodiscard]] virtual std::shared_ptr<const void> QwenSharedWeights() const {
    return nullptr;
  }
  /// Rerank bundle: (shared Qwen weights, heap execution-policy copy).
  /// Empty for non-Qwen families. The backend unwraps it for the reranker
  /// factory so it never needs the concrete Qwen runner type.
  [[nodiscard]] virtual std::pair<std::shared_ptr<const void>, std::shared_ptr<const void>>
  QwenRerankBundle() const {
    return {nullptr, nullptr};
  }
  /// A budget for a prompt that opens reasoning, or null when the tags are not
  /// single tokens in this vocabulary.
  [[nodiscard]] std::shared_ptr<const sampling::ReasoningBudget>
  BuildReasoningBudget(std::size_t tokens,
                       std::span<const TextRunnerToken> prompt) const;

  [[nodiscard]] virtual std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const = 0;
  /// Tokenizes control text such as `</think>` as the template renders it.
  [[nodiscard]] virtual std::vector<TextRunnerToken> TokenizeControl(
      std::string_view text) const {
    return Tokenize(text);
  }
  [[nodiscard]] virtual std::optional<std::vector<TextRunnerToken>>
  RenderAndTokenize(const ChatRequest& request) const = 0;
  /// The prompt text before tokenization. Empty when the runner cannot
  /// render without tokenizing (the default for most families).
  [[nodiscard]] virtual std::optional<std::string> RenderPrompt(
      const ChatRequest&) const {
    return std::nullopt;
  }
  [[nodiscard]] virtual std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const {
    for (const auto& message : request.messages) {
      if (!message.images.empty()) {
        throw std::invalid_argument("model does not support image input");
      }
    }
    auto tokens = RenderAndTokenize(request);
    if (!tokens)
      return std::nullopt;
    return TextPreparedPrompt{std::move(*tokens), {}};
  }
  /// Size a prompt without execution-context admission or inference. Image
  /// runners override this to include their model's visual token expansion.
  [[nodiscard]] virtual std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const {
    // Use the text-only preparation here, including its capability check,
    // without constructing a derived runner's cache metadata.
    const auto prompt = TextModelRunner::PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }
  /// Called before cache restoration, prefill or selection, including
  /// a complete prefix hit. Must replace, never inherit, the previous request.
  virtual void SetPromptContext(
      TextRunnerState&,
      std::shared_ptr<const TextPromptContext> context) const {
    if (context != nullptr) {
      throw std::invalid_argument("model does not support this prompt context");
    }
  }
  [[nodiscard]] virtual TextGenerationBackend::InitialOutputState
  InitialOutputState(const ChatRequest&) const {
    return TextGenerationBackend::InitialOutputState::kAuto;
  }
  [[nodiscard]] virtual std::string Decode(
      std::span<const TextRunnerToken> tokens) const = 0;

  [[nodiscard]] virtual std::unique_ptr<TextRunnerState> CreateState()
      const = 0;

  [[nodiscard]] virtual bool UsesComponentCache() const { return false; }
  [[nodiscard]] virtual std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger&, std::size_t) const;
  [[nodiscard]] virtual std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter&, cache::Slot&) const;
  virtual void ReconcileComponentState(TextRunnerState&, std::size_t) const;
  /// Whether restored component state can select its next token. A boundary
  /// captured between prefill passes cannot, so it serves only longer prompts.
  [[nodiscard]] virtual bool HasDecodeFrontier(const TextRunnerState&) const {
    return true;
  }
  /// Whether the state, live or restored, continues a prompt of
  /// `prompt_tokens`. A model that skips work on rows far from the prompt's
  /// end may keep only what longer prompts need; the cache serves a refused
  /// prompt from a shallower boundary.
  [[nodiscard]] virtual bool CanContinue(const TextRunnerState&,
                                         std::size_t /*prompt_tokens*/) const {
    return true;
  }
  /// Called when the pool goes idle: release transient per-prompt resources
  /// (for example wide prefill rows) so memory returns to caches.
  virtual void Idle() const {}

  /// Optional first-token preview without advancing model state. The caller
  /// supplies a copy of the sampler; normal decoding must reproduce the token.
  /// This lets serving publish a token before capturing its prompt snapshot.
  [[nodiscard]] virtual std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState&, sampling::SamplerState&) const {
    return std::nullopt;
  }
  /// Reconciles model-private metadata after an exact mutable or restored
  /// prefix is leased. The default runner state needs no additional work.
  virtual void PreparePrefixReuse(
      TextRunnerState& state, std::span<const TextRunnerToken> prefix) const {
    (void)state;
    (void)prefix;
  }
  /// Cumulative n-gram rows gathered through this state; models without an
  /// n-gram table report none.
  [[nodiscard]] virtual TextRunnerNgramRows NgramRows(
      const TextRunnerState& state) const {
    (void)state;
    return {};
  }
  /// Tells a request state that its next execution will use a multi-request
  /// batch. Runners with request-local speculative state may discard work that
  /// the batched path cannot consume.
  virtual void PrepareBatchExecution(TextRunnerState& state) const {
    (void)state;
  }
  /// Processes at most max_input_tokens, yielding after one model-owned
  /// chunk even when the scheduler grants the whole remaining prompt.
  [[nodiscard]] virtual TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const = 0;
  /// Returns a claim only when this chunk can capture the boundary and keep
  /// prefilling beyond it. Admission happens before allocating checkpoint
  /// state.
  [[nodiscard]] virtual std::optional<std::size_t> PrefillCheckpointBytes(
      const TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t) const {
    return std::nullopt;
  }
  /// Snapshot of the state as it was after `position` tokens, a mark of the
  /// last prefill step (prefill_marks capability), and its payload size.
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot> SnapshotAt(
      const TextRunnerState&, std::size_t) const {
    throw std::logic_error("runner does not support prefill marks");
  }
  [[nodiscard]] virtual std::size_t SnapshotBytesAt(const TextRunnerState&,
                                                    std::size_t) const {
    throw std::logic_error("runner does not support prefill marks");
  }
  /// Component runners invoke the consumer synchronously while the coherent
  /// boundary is readable. It must drain captures before execution resumes.
  /// Native snapshot runners leave the consumer empty.
  [[nodiscard]] virtual TextPrefillStep PrefillThrough(
      TextRunnerState&, std::span<const TextRunnerToken>, std::size_t,
      std::size_t, std::size_t, std::unique_ptr<TextRunnerSnapshot>*,
      const std::function<std::unique_ptr<TextRunnerSnapshot>()>& = {}) const {
    throw std::logic_error("runner does not support in-pass checkpoints");
  }
  [[nodiscard]] virtual TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const = 0;
  virtual void Advance(TextRunnerState& state, TextRunnerToken token) const = 0;
  // NVI gate (OOP contract Task 1): speculative multi-token decode must
  // never run under an active tool/JSON constraint, reasoning budget, forced
  // token or constraint mask. Subclasses implement DecodeSpeculativeImpl;
  // this final entry point routes constrained requests to the single-token
  // path (SelectNext + Advance) and validates the speculative contract
  // (committed selections advance the runner position exactly once each).
  [[nodiscard]] virtual TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const final;
 protected:
  // True only when the runner's speculative loop fully participates in the
  // sampler's verification (constraint mask applied to every draft accept).
  // Only runners whose SpeculativeVerifier threads the SamplerState through
  // the whole verify loop may return true; the default is single-step.
  [[nodiscard]] virtual bool SupportsConstrainedSpeculative() const noexcept {
    return false;
  }
  // Speculative multi-token implementation. Must not call sampler.Accept:
  // the pool accepts each published selection exactly once. Must advance the
  // runner position by step.selections.size() (committed tokens only), never
  // by the raw draft block size. Fallbacks inside an Impl MUST call
  // DecodeSingleStep (never TextModelRunner::DecodeStep, which would
  // re-enter this Impl through the NVI gate and recurse forever).
  [[nodiscard]] virtual TextDecodeStep DecodeSpeculativeImpl(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const;
  // Non-virtual single-token path shared by the NVI gate and by Impl
  // fallbacks. Samples exactly one token through the sampler and advances
  // once; never dispatches back into DecodeSpeculativeImpl.
  [[nodiscard]] TextDecodeStep DecodeSingleStep(
      TextRunnerState& state, sampling::SamplerState& sampler) const;
 public:
  // Batch execution contract. These four entry points are pure virtual on
  // purpose: a runner cannot compile until it has decided, for each one,
  // between a native merged implementation and an explicit fallback. The
  // fallbacks are the MBUFO_RUNNER_* macros below (serial loop, or a
  // MixedBatchRefused throw); a new model can no longer silently inherit "no
  // batching". The scheduler reads TextRunnerCapabilities to know which
  // entry points are native; the capability flags must match what is declared.
  //
  /// One decode step for every lane. Native runners fuse the lanes into one
  /// weight pass (batched_multi_token_decode when they also verify drafts);
  /// the fallback is SerialDecodeBatch.
  [[nodiscard]] virtual std::vector<TextDecodeStep> DecodeBatch(
      std::span<const TextRunnerDecode> decodes) const = 0;
  /// Plain-token advance for every lane. Fallback: SerialAdvanceBatch.
  virtual void AdvanceBatch(
      std::span<const TextRunnerAdvance> advances) const = 0;
  /// Merged plain-advance + prefill-chunk step. Native runners return true on
  /// full merge, or false when advances completed/recorded failures while the
  /// chunk did not run. Runners that cannot merge declare it with
  /// MBUFO_RUNNER_NO_MIXED_BATCH, which throws MixedBatchRefused with nothing
  /// mutated. Plain advances only.
  [[nodiscard]] virtual bool AdvanceBatchWithPrefillChunk(
      std::span<const TextRunnerAdvance> advances,
      std::span<std::exception_ptr> advance_failures,
      TextRunnerState& prefill_state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens,
      TextPrefillStep& chunk_step) const = 0;
  /// Merged multi-token decode step + prefill chunk: every decode runs one
  /// MTP step and the chunk rides the same verify pass. Native runners return
  /// one step per decode (failures per lane) and fill chunk_step, or throw
  /// after partial work. Runners that cannot merge declare it with
  /// MBUFO_RUNNER_NO_MIXED_BATCH (throws MixedBatchRefused, nothing mutated).
  [[nodiscard]] virtual std::vector<TextDecodeStep>
  DecodeBatchWithPrefillChunk(std::span<const TextRunnerDecode> decodes,
                              TextRunnerState& prefill_state,
                              std::span<const TextRunnerToken> prompt,
                              std::size_t offset, std::size_t max_input_tokens,
                              TextPrefillStep& chunk_step) const = 0;
  /// Several requests each prefill their next chunk in ONE backend pass (the rows are concatenated so every weight
  /// is read once). Lanes the runner could not fit keep ran=false. Return false after partial work; throw
  /// MixedBatchRefused with nothing mutated when the runner cannot do this (the default).
  [[nodiscard]] virtual bool PrefillChunks(std::span<TextRunnerPrefillLane>) const {
    throw MixedBatchRefused("runner has no multi-request prefill");
  }
  /// Ready-made PrefillChunks body for engines without a cross-session pass yet: every eligible lane runs this
  /// runner's own Prefill inside one call (identical arithmetic by construction). Opt in with
  /// `bool PrefillChunks(lanes) const override { return PrefillLanesViaPrefill(lanes); }`; replace it with a real
  /// merged pass when the engine can stack lanes. Refuses (nothing mutated) with fewer than two eligible lanes.
  [[nodiscard]] bool PrefillLanesViaPrefill(std::span<TextRunnerPrefillLane> lanes) const {
    if (std::getenv("MBUFO_NO_LANE_PREFILL") != nullptr)
      throw MixedBatchRefused("per-lane multi-prefill disabled by env");
    std::size_t eligible = 0;
    for (const auto& lane : lanes)
      if (lane.offset < lane.prompt.size() && lane.max_input_tokens != 0)
        ++eligible;
    if (eligible < 2)
      throw MixedBatchRefused("fewer than two eligible prefill lanes");
    for (auto& lane : lanes) {
      if (lane.offset >= lane.prompt.size() || lane.max_input_tokens == 0)
        continue;
      lane.step = Prefill(lane.state.get(), lane.prompt, lane.offset, lane.max_input_tokens);
      lane.ran = !lane.step.interrupted && lane.step.consumed_tokens != 0;
    }
    if (std::getenv("MBUFO_MIXED_TRACE") != nullptr)
      std::fprintf(stderr, "[multiprefill-via-prefill] lanes=%zu\n", eligible);
    return true;
  }
  /// Explicit fallbacks for runners with no native batch path (see the
  /// MBUFO_RUNNER_* macros after this class).
  [[nodiscard]] std::vector<TextDecodeStep> SerialDecodeBatch(
      std::span<const TextRunnerDecode> decodes) const;
  void SerialAdvanceBatch(std::span<const TextRunnerAdvance> advances) const;
  [[noreturn]] static void RefuseMixedBatch(const char* reason);
  [[nodiscard]] virtual std::size_t CheckpointPosition(
      const TextRunnerState& state) const = 0;
  /// Retain a safe executed frontier when cancellation interrupts publication
  /// of a completed speculative block. Called with cancellation checks cleared.
  virtual void PrepareCancellation(TextRunnerState&) const {}
  enum class DeviceProbeStatus { kUsable, kPending, kLost };
  /// Submit or poll one private device probe without waiting. Called only by
  /// the scheduler between work units. Pending work is reused, never queued
  /// again.
  [[nodiscard]] virtual DeviceProbeStatus PollDevice() const {
    return DeviceProbeStatus::kUsable;
  }
  /// Bounded check, run only after a failed work unit, that the execution
  /// device still accepts work. False means the context is permanently lost;
  /// a probe that is still pending at its bound reports true.
  [[nodiscard]] virtual bool DeviceUsable() const { return true; }

  /// Captures an immutable exact continuation at CheckpointPosition(state).
  ///
  /// The default implementations fail explicitly for runners that do not
  /// advertise the corresponding capabilities.
  [[nodiscard]] virtual std::size_t SnapshotPayloadBytes(
      const TextRunnerState& state) const;
  /// May run on a capture worker while this state is frozen. Must not mutate
  /// shared execution scratch; other sessions may execute concurrently.
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot> Snapshot(
      const TextRunnerState& state) const;
  /// Complete state before returning so export cannot introduce device copies
  /// while the session resumes prefill. Defaults to the ordinary snapshot.
  [[nodiscard]] virtual std::unique_ptr<TextRunnerSnapshot>
  SnapshotForPersistence(const TextRunnerState& state) const;

  virtual void RestoreOrFork(TextRunnerState& state,
                             const TextRunnerSnapshot& snapshot) const;

  /// Returns the exact serialized bytes required by a persistent snapshot.
  ///
  /// Persistent serialization is separate from the in-memory snapshot layout:
  /// a provider may retain GPU-private state in RAM while exposing a compact,
  /// versioned disk representation.
  [[nodiscard]] virtual std::size_t PersistentSnapshotPayloadBytes(
      const TextRunnerSnapshot& snapshot) const;

  /// Serializes one immutable snapshot into exactly-sized common-store staging.
  ///
  /// Returns the number of initialized bytes. It must equal
  /// PersistentSnapshotPayloadBytes(snapshot).
  [[nodiscard]] virtual std::size_t SerializePersistentSnapshot(
      const TextRunnerSnapshot& snapshot,
      std::span<std::uint8_t> destination) const;

  using SnapshotSink = std::function<void(std::span<const std::uint8_t>)>;
  /// Reads only immutable snapshot storage. May run on the persistence worker.
  /// Host-backed providers stream directly without another payload allocation.
  virtual void StreamPersistentSnapshot(const TextRunnerSnapshot& snapshot,
                                        const SnapshotSink& sink) const;

  /// Restores a version-compatible serialized payload into an existing state.
  virtual void RestorePersistentSnapshot(
      TextRunnerState& state, std::span<const std::uint8_t> payload) const;

private:
  mutable std::mutex constraint_mutex_;
  mutable std::shared_ptr<const sampling::ConstraintVocabulary>
      constraint_vocabulary_;
  mutable std::vector<std::shared_ptr<const sampling::TokenConstraint>>
      constraints_;
  mutable std::shared_ptr<const std::vector<bool>> partial_utf8_;
};

// Explicit "no native batch path" declarations for TextModelRunner subclasses.
// Use them inside the class body instead of omitting the override: the base
// entry points are pure virtual, so every runner states its choice.
#define MBUFO_RUNNER_SERIAL_DECODE_BATCH()                                    \
  [[nodiscard]] std::vector<::mbufo::server::TextDecodeStep> DecodeBatch(     \
      std::span<const ::mbufo::server::TextRunnerDecode> decodes_)            \
      const override {                                                        \
    return SerialDecodeBatch(decodes_);                                       \
  }
#define MBUFO_RUNNER_SERIAL_ADVANCE_BATCH()                                   \
  void AdvanceBatch(std::span<const ::mbufo::server::TextRunnerAdvance>       \
                        advances_) const override {                           \
    SerialAdvanceBatch(advances_);                                            \
  }
#define MBUFO_RUNNER_NO_MIXED_BATCH()                                         \
  [[nodiscard]] bool AdvanceBatchWithPrefillChunk(                            \
      std::span<const ::mbufo::server::TextRunnerAdvance>,                    \
      std::span<std::exception_ptr>, ::mbufo::server::TextRunnerState&,       \
      std::span<const ::mbufo::server::TextRunnerToken>, std::size_t,         \
      std::size_t, ::mbufo::server::TextPrefillStep&) const override {        \
    RefuseMixedBatch("runner has no merged advance+prefill");                 \
  }                                                                           \
  [[nodiscard]] std::vector<::mbufo::server::TextDecodeStep>                  \
  DecodeBatchWithPrefillChunk(                                                \
      std::span<const ::mbufo::server::TextRunnerDecode>,                     \
      ::mbufo::server::TextRunnerState&,                                      \
      std::span<const ::mbufo::server::TextRunnerToken>, std::size_t,         \
      std::size_t, ::mbufo::server::TextPrefillStep&) const override {        \
    RefuseMixedBatch("runner has no merged multi-token decode");              \
  }


/// Bounded pool of opaque runner states with exact-prefix continuation reuse.
class TextRunnerPool {
public:
  using CancellationCheck = std::function<bool()>;

  class Request {
  public:
    struct CommitMetrics {
      std::optional<ComponentCacheMetrics> component_cache;
      std::size_t snapshot_bytes{0};
      double snapshot_ms{0.0};
      std::size_t disk_queued_bytes{0};
      double disk_enqueue_ms{0.0};
      /// Shared-prefix snapshots queued for persistence during prefill.
      std::size_t shared_prefix_snapshots{0};
      std::size_t shared_prefix_bytes{0};
      std::size_t shared_prefix_failures{0};
      double shared_prefix_ms{0.0};
    };

    Request();
    ~Request();

    Request(const Request&) = delete;
    Request& operator=(const Request&) = delete;
    Request(Request&&) noexcept;
    Request& operator=(Request&&) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept;
    [[nodiscard]] bool cache_hit() const noexcept;
    [[nodiscard]] ContinuationLookup cache_lookup() const noexcept;
    [[nodiscard]] std::size_t cached_prompt_tokens() const noexcept;
    [[nodiscard]] std::size_t cache_restore_bytes() const noexcept;
    [[nodiscard]] double cache_restore_ms() const noexcept;
    [[nodiscard]] bool cache_disk_hit() const noexcept;
    /// N-gram rows gathered since this request leased its state.
    [[nodiscard]] TextRunnerNgramRows ngram_rows() const;
    [[nodiscard]] std::optional<ComponentCacheMetrics> component_cache_metrics()
        const;
    [[nodiscard]] std::size_t prompt_tokens() const noexcept;
    [[nodiscard]] bool prefill_complete() const noexcept;
    [[nodiscard]] std::span<const TextRunnerToken> prompt() const noexcept;
    /// Prompt tokens already in model state, restored or prefilled.
    [[nodiscard]] std::size_t prefill_position() const noexcept;
    [[nodiscard]] std::span<const std::uint8_t> input_identity(
        std::size_t token_count) const;

    /// Lets another request reuse this prompt's first common_tokens.
    ///
    /// Returns the position, at most common_tokens, where this request will
    /// publish a RAM checkpoint before prefilling past it, reusing a planned
    /// checkpoint within kSharedCheckpointSlack tokens. Zero when the runner
    /// cannot snapshot or this request is no longer before that position.
    /// Other requests depend on it, waiting now or arriving later, so it is
    /// retained with continuation priority rather than as an optional copy.
    [[nodiscard]] std::size_t ShareCheckpoint(std::size_t common_tokens);
    /// A planned checkpoint this close to the shared position is cheaper to
    /// use than capturing another one: followers prefill the gap themselves.
    static std::size_t SharedCheckpointSlack() {
      // MBUFO_SHARED_CHECKPOINT_SLACK overrides (default 4, was 64).
      static const std::size_t v = [] {
        const char* e = std::getenv("MBUFO_SHARED_CHECKPOINT_SLACK");
        const long n = e != nullptr ? std::atol(e) : 4;
        return n >= 0 ? static_cast<std::size_t>(n) : std::size_t{4};
      }();
      return v;
    }
    /// A shared prefix must add at least this many tokens to what a request
    /// can already restore before it waits for a peer or captures an extra
    /// checkpoint for later requests. Shorter gaps cost less to prefill again.
    static std::size_t SharedPrefixMinTokens() {
      // MBUFO_SHARED_PREFIX_MIN overrides (default 64, was 512): short shared system prompts only pay off when the
      // checkpoint is cheap, so engines with small state can lower it.
      static const std::size_t v = [] {
        const char* e = std::getenv("MBUFO_SHARED_PREFIX_MIN");
        const long n = e != nullptr ? std::atol(e) : 64;
        return n >= 1 ? static_cast<std::size_t>(n) : std::size_t{64};
      }();
      return v;
    }

    void PrepareBatchExecution();
    /// Split the next prefill pass into `groups` layer groups, running
    /// `yield` between them. Groups of 1 (or an empty callback) leave the
    /// pass unsplit. Effective only when the runner advertises layered
    /// prefill; the callback must not touch this request's state.
    void SetPrefillYield(std::size_t groups, std::function<void()> yield);
    /// Installs the coming Prefill call's poll
    /// (TextRunnerState::SetPrefillPoll).
    void SetPrefillPoll(TextRunnerState::PrefillPoll poll);
    [[nodiscard]] TextPrefillStep Prefill(std::size_t max_input_tokens);
    /// Merged plain-advance + prefill-chunk step (P3): coworkers are prepared
    /// decode requests whose pending selections ride the same batch. Returns
    /// nullopt (nothing mutated beyond idempotent pinning) when the chunk is
    /// not vanilla; coworker failures mirror AdvanceBatch semantics.
    [[nodiscard]] std::optional<TextPrefillStep> PrefillWithCoworkers(
        std::size_t max_input_tokens, std::span<Request*> coworkers,
        std::span<std::exception_ptr> coworker_failures);
    /// Prefill step whose chunk rides one multi-token decode step of
    /// `decoders` (MTP). Budget clipping and post-step captures follow
    /// Prefill exactly (never an in-pass capture). nullopt, with nothing
    /// mutated, when the merge is refused; `decode_steps` gets one step per
    /// decoder on success (lane failures inside the steps).
    [[nodiscard]] std::optional<TextPrefillStep> PrefillWithDecoders(
        std::size_t max_input_tokens, std::span<Request*> decoders,
        std::span<const std::size_t> max_tokens,
        std::vector<TextDecodeStep>& decode_steps);
    /// Advance one chunk of every request in ONE backend pass (see TextModelRunner::PrefillChunks). One optional step
    /// per request; nullopt = it did not run. All nullopt when fewer than two can join or the runner refuses.
    [[nodiscard]] static std::vector<std::optional<TextPrefillStep>> PrefillMany(std::span<Request*> reqs,
                                                                                 std::size_t max_input_tokens);
    [[nodiscard]] TextDecodeSelection SelectNext();
    void Advance();
    [[nodiscard]] TextDecodeStep DecodeStep(std::size_t max_tokens);

    /// Publishes a reusable continuation boundary.
    ///
    /// Snapshot-capable runners keep the immutable prompt frontier and the
    /// final live state. Mutable-state runners publish their reported
    /// checkpoint.
    CommitMetrics Commit();
    /// Release a cancelled request, retaining only completed model work and
    /// an already captured prompt snapshot. Does not advance or sample tokens.
    CommitMetrics Cancel() noexcept;
    [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken();
    void CapturePromptSnapshot();
    /// Starts capture and polls completion without blocking other sessions.
    [[nodiscard]] bool PreparePromptSnapshot();
    [[nodiscard]] bool SnapshotPending() const;
    void Invalidate() noexcept;

  private:
    friend class TextRunnerPool;
    struct Impl;

    explicit Request(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
  };

  TextRunnerPool(
      std::shared_ptr<TextModelRunner> runner, std::size_t state_count,
      std::optional<TextRunnerDiskCacheOptions> disk_cache = std::nullopt,
      TextRunnerRamCacheOptions ram_cache = {});
  ~TextRunnerPool();

  TextRunnerPool(const TextRunnerPool&) = delete;
  TextRunnerPool& operator=(const TextRunnerPool&) = delete;
  TextRunnerPool(TextRunnerPool&&) = delete;
  TextRunnerPool& operator=(TextRunnerPool&&) = delete;

  [[nodiscard]] const TextModelRunner& runner() const noexcept;
  [[nodiscard]] std::size_t capacity() const noexcept;
  [[nodiscard]] TextExecutionPlan SelectDecodePlan(
      std::size_t ready_requests) const;
  [[nodiscard]] std::vector<TextDecodeStep> DecodeBatch(
      std::span<Request*> requests, std::span<const std::size_t> max_tokens,
      const TextExecutionPlan& plan);
  std::vector<std::exception_ptr> AdvanceBatch(std::span<Request*> requests,
                                               const TextExecutionPlan& plan);
  [[nodiscard]] Request Acquire(
      std::vector<TextRunnerToken> prompt,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      std::shared_ptr<const TextPromptContext> context = {},
      bool reuse_prompt = true, std::size_t cache_prefix_tokens = 0,
      bool stop_at_eos = true, bool capture = true);
  [[nodiscard]] Request Acquire(std::vector<TextRunnerToken> prompt,
                                const CancellationCheck& is_cancelled = {});
  /// Longest RAM-retained prefix of prompt that Acquire could reuse, without
  /// leasing a state. An upper bound: Acquire may still prefer a shorter one.
  [[nodiscard]] std::size_t CachedPrefixTokens(
      std::span<const TextRunnerToken> prompt,
      const TextPromptContext* context) const;
  /// A disk job is still writing a prefix of prompt much deeper than any
  /// restorable checkpoint; admission may wait for it instead of prefilling.
  [[nodiscard]] std::optional<TextPendingPublication> PendingPublication(
      std::span<const TextRunnerToken> prompt, const TextPromptContext* context,
      std::uint64_t checkpoint_id = 0) const;
  [[nodiscard]] std::optional<DiskCacheSnapshot> ListDiskCache() const;
  [[nodiscard]] DiskCacheDeleteResult RetireDiskCache(
      const std::vector<std::uint64_t>& ids, bool delete_all,
      bool delete_incompatible);
  /// Drops every retained cache slot (and the Sessions they own)
  /// before the runner's device memory is released. Must run before
  /// ReleaseAllDeviceMemory on eject/reload.
  void ClearRetainedCaches();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

/// Build output constraints and attach server-authored instructions as framing,
/// preserving client message content and the model's native prompt layout.
[[nodiscard]] std::optional<ChatRequest> ConstrainChatRequest(
    const ChatRequest& request, const TextModelRunner& runner,
    sampling::SamplingConfig* sampling,
    std::optional<sampling::JsonConstraint::ToolFormat>* tool_format = nullptr);

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_TEXT_MODEL_RUNNER_HPP_
