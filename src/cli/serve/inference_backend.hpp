#ifndef MBUFO_SERVER_INFERENCE_BACKEND_HPP_
#define MBUFO_SERVER_INFERENCE_BACKEND_HPP_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/cli/serve/text_generation_backend.hpp"
#include "src/cli/serve/text_generation_scheduler.hpp"
#include "src/core/engine/attention_contract.hpp"
#include "src/core/engine/moe_contract.hpp"
#include "src/models/qwen/dflash_policy.hpp"

namespace mbufo::hip {
class QwenGpuModel;
}

namespace mbufo::models::deepseek_v4_flash {
class Model;
}

namespace mbufo::models::gemma4 {
class Model;
}

namespace mbufo::models::glimmer {
class Model;
}

namespace mbufo::models::gptoss {
class Model;
}

namespace mbufo::models::llama {
class Model;
}
namespace mbufo::models::lfm3 {
class Model;
}
namespace mbufo::models::flint {
class Model;
}
namespace mbufo::models::laguna {
class Model;
}
namespace mbufo::models::deepseek41flash {
class Model;
}
namespace mbufo::models::hy4_flash {
class ServingModel;
}

namespace mbufo::models::inkling {
class Model;
}

namespace mbufo::models::qwen38_flash_next {
class Model;
}

namespace mbufo::tokenization {
class QwenTokenizer;
}

namespace mbufo::server {

enum class TextSpeculativeBackend : std::uint8_t {
  kDisabled,
  kDFlash,
  kDSpark,
  kMtp,  ///< Qwen MTP draft block
};

struct TextSpeculativeConfig {
  TextSpeculativeBackend backend{TextSpeculativeBackend::kDisabled};
  std::string draft_model_path;
  std::uint32_t max_draft_tokens{7};
  std::uint32_t min_draft_tokens{1};
  speculative::DFlashDraftPolicy dflash_policy{
      speculative::DFlashDraftPolicy::kAdaptive};
};

struct TextDiskCacheConfig {
  std::filesystem::path directory;
  std::size_t capacity_bytes{TextRunnerDiskCacheOptions::kDefaultCapacityBytes};
  /// Zero selects the automatic host RAM budget after session allocation.
  std::size_t staging_capacity_bytes{0};
  std::string model_artifact_fingerprint;
  std::string draft_model_artifact_fingerprint;
};

/// Thread-safe HTTP inference facade over shared immutable GPU model resources
/// and a bounded pool of request-owned executor sessions.
class InferenceBackend final : public TextGenerationBackend {
public:
  using TextGenerationBackend::chat;
  using TextGenerationBackend::complete;
  using TextGenerationBackend::start_chat;

  InferenceBackend();
  ~InferenceBackend() override;

  /// Eject contract: forward device-memory release to the runner/engine so
  /// dropping this backend actually returns device residency. Idempotent.
  void ReleaseDeviceMemory() const override;
  /// Drops retained cache slots (destroying their Sessions) so a later
  /// ReleaseDeviceMemory cannot free the Model out from under them.
  void ClearRetainedCaches() override;
  [[nodiscard]] std::size_t device_resident_bytes() const override;

  InferenceBackend(const InferenceBackend&) = delete;
  InferenceBackend& operator=(const InferenceBackend&) = delete;
  InferenceBackend(InferenceBackend&&) = delete;
  InferenceBackend& operator=(InferenceBackend&&) = delete;

  /// Loads weights from a GGUF file. Returns false and sets *error on failure.
  /// `enable_yarn` opts Flash-Next into static YaRN, required for (and only
  /// accepted with) a `max_context` above its native context.
  bool load(const std::string& model_path, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            const TextSpeculativeConfig& speculative_config = {},
            const TextDiskCacheConfig& disk_cache_config = {},
            const std::string& vision_model_path = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            const std::string& kv_cache_quant = "f16",
            bool enable_yarn = false,
            bool kv_cache_quant_supplied = false,
            const std::string& device_target = "gpu",
            const std::string& npu_quant = {},
            const std::shared_ptr<const std::atomic<bool>>& load_cancel = {});

#if defined(ENGINE_ENABLE_HIP)
  /// Installs a previously loaded model without duplicating mapped weights.
  bool load(std::shared_ptr<const hip::QwenGpuModel> model, std::string* error,
            std::uint32_t max_context = 0, std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            const std::string& kv_cache_quant = {},
            bool kv_cache_quant_supplied = false);

  /// Installs a previously loaded DeepSeek model with request-owned sessions.
  bool load(std::shared_ptr<models::deepseek_v4_flash::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            std::optional<core::engine::AttentionGeometry> attention_geometry =
                std::nullopt,
            std::optional<core::engine::MoeGeometry> moe_geometry =
                std::nullopt);

  /// Installs a previously loaded DeepSeek V4.1 model with request-owned
  /// sessions.
  bool load(std::shared_ptr<models::hy4_flash::ServingModel> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            std::optional<core::engine::AttentionGeometry> attention_geometry = std::nullopt,
            std::optional<core::engine::MoeGeometry> moe_geometry = std::nullopt);

  bool load(std::shared_ptr<models::deepseek41flash::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            std::optional<core::engine::AttentionGeometry> attention_geometry =
                std::nullopt,
            std::optional<core::engine::MoeGeometry> moe_geometry =
                std::nullopt);

  /// Installs a previously loaded Qwen3.8-Flash-Next model with
  /// request-owned sessions, the model's tokenizer, and host-memory
  /// continuation snapshots.
  bool load(std::shared_ptr<models::qwen38_flash_next::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});

  /// Installs a previously loaded Gemma4 model with request-owned
  /// Sync/Evaluate sessions. Gemma4 reprocesses the prompt from position 0
  /// and exposes no continuation snapshots, so the persistent disk cache is
  /// rejected and only the process-local RAM pool is used.
  bool load(std::shared_ptr<models::gemma4::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs a previously loaded Muse Glimmer model with request-owned
  /// Sync/Evaluate sessions. Glimmer prefills incrementally over the
  /// retained prefix and exposes no continuation snapshots, so the
  /// persistent disk cache is rejected and only the process-local RAM
  /// pool is used.
  bool load(std::shared_ptr<models::glimmer::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {},
            const std::string& vision_model_path = {});
  /// Installs a previously loaded GPT-OSS model with request-owned
  /// Sync/Evaluate sessions. GPT-OSS prefills incrementally over the
  /// retained prefix and exposes no continuation snapshots, so the
  /// persistent disk cache is rejected and only the process-local RAM
  /// pool is used.
  bool load(std::shared_ptr<models::gptoss::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs a previously loaded Llama model with request-owned
  /// Sync/Evaluate sessions. Llama prefills incrementally over the
  /// retained prefix and exposes no continuation snapshots, so the
  /// persistent disk cache is rejected and only the process-local RAM
  /// pool is used.
  bool load(std::shared_ptr<models::flint::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  bool load(std::shared_ptr<models::laguna::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  bool load(std::shared_ptr<models::inkling::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  bool load(std::shared_ptr<models::llama::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
  /// Installs a previously loaded LFM3 model with request-owned
  /// Sync/Evaluate sessions and native snapshots. The persistent disk
  /// cache is rejected until its payload version is pinned.
  bool load(std::shared_ptr<models::lfm3::Model> model,
            std::string* error, std::uint32_t max_context = 0,
            std::size_t session_count = 1,
            TextPrefillPolicy prefill_policy = {},
            TextSchedulerPolicy scheduler_policy = {},
            TextSpeculativeConfig speculative_config = {},
            TextDiskCacheConfig disk_cache_config = {},
            TextRunnerRamCacheOptions ram_cache_config = {});
#endif

  /// Stable model identifier used in API responses.
  [[nodiscard]] std::string model_id() const override;
  [[nodiscard]] std::vector<std::string> model_ids() const override;
  [[nodiscard]] bool ready() const override;
  [[nodiscard]] bool device_lost() const override;
  [[nodiscard]] bool supports_images() const override;
  [[nodiscard]] std::string model_path() const override;
  [[nodiscard]] std::string device_target() const override;
  [[nodiscard]] std::optional<DiskCacheSnapshot> disk_cache_snapshot()
      const override;
  DiskCacheDeleteResult retire_disk_cache(
      const std::vector<std::uint64_t>& ids, bool delete_all,
      bool delete_incompatible) override;
  [[nodiscard]] std::string build_info() const override;
  [[nodiscard]] SamplingDefaults sampling_defaults() const override;
  [[nodiscard]] std::uint32_t max_context() const override;
  [[nodiscard]] std::vector<SessionState> session_states() const override;
  [[nodiscard]] ReasoningOptions reasoning_defaults() const override;
  [[nodiscard]] ReasoningCapability reasoning_capability() const override;
  [[nodiscard]] InitialOutputState initial_output_state(
      const ChatRequest& request) const override;
  /// The first name is primary; the rest are additional served names.
  void set_model_ids(std::vector<std::string> model_ids);
  void set_served_artifact(const std::string& model_path,
                           const std::string& build_info);
  void set_sampling_defaults(std::size_t max_tokens,
                             const sampling::SamplingConfig& sampling,
                             sampling::SamplingOverrides supplied =
                                 sampling::SamplingOverrides::All());
  bool set_reasoning_defaults(const ReasoningOptions& reasoning) override;

  /// Plain text completion (no chat framing).
  Result complete(std::string_view prompt, std::size_t max_tokens,
                  const sampling::SamplingConfig& sampling,
                  const CancellationCheck& is_cancelled = {},
                  const TokenCallback& on_token = {},
                  std::string_view client_id = "anonymous",
                  const std::vector<std::string>& stop_sequences = {},
                  bool cache_prompt = true,
                  bool cache_capture = true) override;

  /// Framed chat conversation; returns the assistant reply.
  Result chat(const ChatRequest& request, std::size_t max_tokens,
              const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {},
              const TokenCallback& on_token = {}) override;

  std::shared_ptr<GenerationRequest> start_chat(
      const ChatRequest& request, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {},
      bool stream_output = false) override;

  std::shared_ptr<GenerationRequest> start_complete(
      std::string_view prompt, std::size_t max_tokens,
      const sampling::SamplingConfig& sampling,
      const CancellationCheck& is_cancelled = {}, bool stream_output = false,
      bool ignore_eos = false, std::string_view client_id = "anonymous",
      const std::vector<std::string>& stop_sequences = {},
      bool return_progress = false, bool cache_prompt = true,
      bool cache_capture = true) override;

  Result chat(const std::vector<tokenization::ChatMessage>& messages,
              std::size_t max_tokens, const sampling::SamplingConfig& sampling,
              const CancellationCheck& is_cancelled = {});

  /// Token count of raw text (no generation).
  [[nodiscard]] std::size_t count_tokens(std::string_view text) const override;
  [[nodiscard]] std::optional<std::vector<std::uint32_t>> tokenize(
      std::string_view text) const override;

  /// Prompt tokens of a chat request as generation would prepare them.
  [[nodiscard]] std::optional<std::size_t> count_chat_tokens(
      const ChatRequest& request) const override;
  [[nodiscard]] std::optional<std::string> render_chat_prompt(
      const ChatRequest& request) const override;

  /// Embeddings for POST /v1/embeddings, dispatched to the loaded model's
  /// EmbeddingRunner (EmbeddingGemma 2, bge-m3, Qwen3-Embedding); every other
  /// model kind refuses explicitly via `error`.
  [[nodiscard]] std::optional<std::vector<EmbeddingResult>> EmbedBatch(
      const std::vector<std::string>& texts, std::string* error) override;

  /// Rerank dispatch: the BERT cross-encoder when a bert artifact is
  /// loaded, the Qwen yes/no head for Qwen dense artifacts, an explicit
  /// refusal otherwise.
  [[nodiscard]] std::optional<RerankResult> Rerank(
      const std::string& query, const std::vector<std::string>& documents,
      std::string* error) override;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_INFERENCE_BACKEND_HPP_
