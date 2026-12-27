#ifndef MBUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_
#define MBUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_

#include "src/core/hip/session_state.hpp"
#include "src/core/hip/state_region.hpp"
#include "src/mem/state_declaration.hpp"
#include <array>
#include "src/core/engine/device_memory_owner.hpp"
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "src/core/model_config.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/qwen/continuation_hooks.hpp"
#include "src/models/qwen/forward.hpp"
#include "src/models/qwen/generator.hpp"
#include "src/models/qwen/state.hpp"
#include "src/models/qwen/tokenizer.hpp"

#if defined(ENGINE_ENABLE_HIP)
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "src/core/hip/detail/hip_graph_decode_executor.hpp"
#include "src/models/qwen/hip/execution_policy.hpp"
#include "src/models/qwen/hip/ops/gemm.hpp"
#include "src/models/qwen/hip/ops/ssm.hpp"
#include "src/models/qwen/hip/ops/token.hpp"
#include "src/models/qwen/hip/prompt_hidden_buffer.hpp"
#include "src/models/qwen/vision/device_input.hpp"

namespace mbufo::hip {

class QwenPrefillCancelled final : public std::runtime_error {
public:
  QwenPrefillCancelled() : std::runtime_error("Qwen prefill cancelled") {}
};

class HipblasLtGemm;
class QwenGpuExecutor;

struct QwenGpuBatchItem {
  QwenGpuExecutor* executor{nullptr};
  tokenization::TokenId token_id{0};
  std::uint32_t position{0};
};

/// One session's prompt chunk inside a cross-session prefill batch.
struct QwenPromptBatchItem {
  QwenGpuExecutor* executor{nullptr};
  std::span<const tokenization::TokenId> tokens;
  std::uint32_t start_pos{0};
  bool compute_logits{true};
};

struct QwenGpuVerificationItem {
  QwenGpuExecutor* executor{nullptr};
  std::span<const tokenization::TokenId> tokens;
  std::uint32_t position{0};
  bool capture_logits{false};
};

struct QwenSampledVerificationResult {
  tokenization::TokenId token{0};
  bool accepted{false};
};

struct QwenGpuWeightRegion {
  // Original reader address for tensor offsets; host_copy owns GPU-visible
  // immutable bytes, backed by transparent huge pages when available.
  const void* host_data{nullptr};
  void* device_data{nullptr};
  void* host_copy{nullptr};
  std::size_t size{0};
};

struct QwenGpuMemoryUsage {
  std::size_t request_state_bytes{0};
  std::size_t temporary_scratch_bytes{0};

  [[nodiscard]] std::size_t TotalBytes() const noexcept {
    return request_state_bytes + temporary_scratch_bytes;
  }
};

/// Immutable GPU-visible Qwen model resources shared by executor sessions.
class QwenGpuModel final : public core::engine::DeviceMemoryOwner {
public:
  QwenGpuModel(std::shared_ptr<const core::GgufReader> reader,
               models::QwenModelWeights weights,
               std::shared_ptr<const tokenization::QwenTokenizer> tokenizer,
               std::vector<QwenGpuWeightRegion> weight_regions,
               std::shared_ptr<models::qwen::vision::Encoder> vision = {});
  ~QwenGpuModel();
  void ReleaseAllDeviceMemory() const override;

  QwenGpuModel(const QwenGpuModel&) = delete;
  QwenGpuModel& operator=(const QwenGpuModel&) = delete;
  QwenGpuModel(QwenGpuModel&&) = delete;
  QwenGpuModel& operator=(QwenGpuModel&&) = delete;

  [[nodiscard]] static std::shared_ptr<const QwenGpuModel> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr,
      std::shared_ptr<models::qwen::vision::Encoder> vision = {});

  [[nodiscard]] const std::shared_ptr<models::qwen::vision::Encoder>&
  VisionEncoder() const noexcept {
    return vision_;
  }
  [[nodiscard]] const models::QwenModelWeights& GetWeights() const noexcept {
    return weights_;
  }
  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer()
      const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }
  /// The GGUF the weights came from. Lets serve-side features (embeddings)
  /// read artifact-declared metadata such as `<arch>.pooling_type` without
  /// duplicating the reader.
  [[nodiscard]] const core::GgufReader& GetReader() const noexcept {
    return *reader_;
  }
  [[nodiscard]] std::size_t GetWeightRegionCount() const noexcept {
    return weight_regions_.size();
  }
  [[nodiscard]] std::size_t GetResidentBytes() const noexcept;

private:
  // Keep the mapped GGUF storage alive until every registered region is
  // released.
  std::shared_ptr<const core::GgufReader> reader_;
  models::QwenModelWeights weights_;
  std::shared_ptr<const tokenization::QwenTokenizer> tokenizer_;
  mutable std::vector<QwenGpuWeightRegion> weight_regions_;
  std::shared_ptr<models::qwen::vision::Encoder> vision_;
  // Load-time converted MoE weights (Q6_K down -> Q8_0 for the routed core,
  // which has no Q6_K instantiation). Device-owned; freed with the model.
  mutable std::vector<void*> moe_converted_;
  mutable std::size_t moe_converted_bytes_{0};
};

class QwenGpuSnapshot final {
public:
  ~QwenGpuSnapshot();

  QwenGpuSnapshot(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot& operator=(const QwenGpuSnapshot&) = delete;
  QwenGpuSnapshot(QwenGpuSnapshot&&) = delete;
  QwenGpuSnapshot& operator=(QwenGpuSnapshot&&) = delete;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    return payload_bytes_ + vision_layout_.images.size() *
                                sizeof(models::qwen::vision::ImageGrid);
  }
  [[nodiscard]] std::uint32_t ValidContext() const noexcept {
    return valid_context_;
  }
  [[nodiscard]] QwenKvCacheStorage KvStorage() const noexcept {
    return kv_storage_;
  }
  [[nodiscard]] QwenRecurrentStateStorage RecurrentStateStorage()
      const noexcept {
    return recurrent_state_storage_;
  }
  [[nodiscard]] std::size_t CompactPayloadBytes() const;
  [[nodiscard]] std::size_t SerializeCompact(
      std::span<std::uint8_t> destination) const;
  [[nodiscard]] static models::qwen::vision::RopeLayout ReadRopeLayout(
      std::span<const std::uint8_t> payload);

private:
  QwenGpuSnapshot() = default;

  void* d_kv_f32_{nullptr};
  void* d_kv_f16_{nullptr};
  void* d_ssm_conv_{nullptr};
  void* d_ssm_deltanet_{nullptr};
  std::size_t kv_elements_per_plane_{0};
  std::size_t conv_elements_{0};
  std::size_t deltanet_elements_{0};
  std::size_t conv_elements_per_layer_{0};
  std::size_t deltanet_elements_per_layer_{0};
  std::uint32_t num_layers_{0};
  std::uint32_t attention_layers_{0};
  std::uint32_t full_attention_interval_{0};
  std::uint32_t kv_width_{0};
  std::uint32_t max_context_{0};
  std::uint32_t valid_context_{0};
  std::size_t payload_bytes_{0};
  QwenKvCacheStorage kv_storage_{QwenKvCacheStorage::kFp32};
  QwenRecurrentStateStorage recurrent_state_storage_{
      QwenRecurrentStateStorage::kFp32};

  friend class QwenGpuArena;
  friend class QwenGpuExecutor;
  models::qwen::vision::RopeLayout vision_layout_;
};

/// Shared decode-lifetime workspaces over stable arena allocations.
struct QwenDecodeScratch {
  std::span<float> hidden;
  std::span<float> normed;
  std::span<float> logits;
  std::span<hip_bfloat16> bf16;
  std::span<hip_bfloat16> weight_bf16;
  std::span<std::uint32_t> prompt_tokens;

  /// Aliases the first element of QwenSsmScratch::alpha. It is legal only
  /// after all layer execution has completed, during the sampling/output epoch.
  std::span<std::uint32_t> sampled_token;

  /// Shared Q8_1 prequant scratch (§4.2, caller-owned arena bytes sized by
  /// NarrowQ80PrequantScratchBytes). Fixed-size; independent of batch.
  std::span<std::uint8_t> preq_q81;
};

struct QwenAttentionScratch {
  std::span<float> q;
  std::span<float> k;
  std::span<float> v;
  std::span<float> output;
  std::span<float> split_k;
};

struct QwenSsmScratch {
  std::span<float> qkv;
  std::span<float> conv_out;
  std::span<float> gate;
  std::span<float> out;
  std::span<float> alpha;
  std::span<float> beta;
};

struct QwenFfnScratch {
  std::span<float> gate;
  std::span<float> up;
  std::span<float> activation;
  std::span<float> out;
};

/// Device scratch for one qwen35moe layer invocation, carved from a single
/// arena-owned block sized by QwenMoeScratchBytes (IsMoE arenas only).
struct QwenMoeScratch {
  std::span<float> router;            // [B * N]
  std::span<std::int32_t> ids;        // [S]
  std::span<float> weights;           // [S]
  std::span<std::uint32_t> counts;    // [N]
  std::span<std::int32_t> pad_bounds;  // [N + 1]
  std::span<std::int32_t> cursors;     // [N]
  std::span<std::int32_t> rows_token;  // [C]
  std::span<std::int32_t> rows_slot;   // [C]
  std::span<std::int32_t> tiles;       // [Tcap]
  std::span<std::uint32_t> n_tiles;    // [1]
  std::span<__half> x_half;           // [B * H]
  std::span<float> gate_e;            // [S * E]
  std::span<__half> up_half;          // [S * E]
  std::span<float> down_e;            // [S * H]
  std::span<float> shexp_gate;        // [B * Sh]
  std::span<float> shexp_up;          // [B * Sh]
  std::span<float> shexp_act;         // [B * Sh]
  std::span<float> shexp_out;         // [B * H]
  std::span<float> shexp_glogit;      // [B]
  std::span<hip_bfloat16> x_bf16;     // [B * H]
  // Byte view aliased over the x_bf16 storage for Q8_1 activation staging
  // (sequential use only; sized generously since x_bf16 holds B*H bf16).
  std::span<std::uint8_t> x_q8;
};

[[nodiscard]] inline std::size_t QwenMoeScratchAlign16(
    std::size_t bytes) noexcept {
  return (bytes + 15) & ~static_cast<std::size_t>(15);
}

// Total bytes of the single MoE scratch block (B = arena max batch,
// S = B * top_k, C = S + N * 15, Tcap = C / 16 + N + 1).
[[nodiscard]] inline std::size_t QwenMoeScratchBytes(
    const core::ModelConfig& config, std::size_t max_batch) noexcept {
  const std::size_t b = max_batch;
  const std::size_t n = config.expert_count;
  const std::size_t k = config.expert_used_count;
  const std::size_t h = config.hidden_size;
  const std::size_t e = config.expert_ffn_size;
  const std::size_t s = config.shared_expert_ffn_size;
  if (n == 0 || k == 0 || h == 0 || e == 0 || s == 0 || b == 0) {
    return 0;
  }
  const std::size_t slots = b * k;
  const std::size_t compact = slots + n * 15;
  const std::size_t tile_cap = compact / 16 + n + 1;
  std::size_t total = 0;
  total += QwenMoeScratchAlign16(b * n * sizeof(float));
  total += QwenMoeScratchAlign16(slots * sizeof(std::int32_t));
  total += QwenMoeScratchAlign16(slots * sizeof(float));
  total += QwenMoeScratchAlign16(n * sizeof(std::uint32_t));
  total += QwenMoeScratchAlign16((n + 1) * sizeof(std::int32_t));
  total += QwenMoeScratchAlign16(n * sizeof(std::int32_t));
  total += QwenMoeScratchAlign16(compact * sizeof(std::int32_t));
  total += QwenMoeScratchAlign16(compact * sizeof(std::int32_t));
  total += QwenMoeScratchAlign16(tile_cap * sizeof(std::int32_t));
  total += QwenMoeScratchAlign16(sizeof(std::uint32_t));
  total += QwenMoeScratchAlign16(b * h * sizeof(__half));
  total += QwenMoeScratchAlign16(slots * e * sizeof(float));
  total += QwenMoeScratchAlign16(slots * e * sizeof(__half));
  total += QwenMoeScratchAlign16(slots * h * sizeof(float));
  total += QwenMoeScratchAlign16(b * s * sizeof(float));
  total += QwenMoeScratchAlign16(b * s * sizeof(float));
  total += QwenMoeScratchAlign16(b * s * sizeof(float));
  total += QwenMoeScratchAlign16(b * h * sizeof(float));
  total += QwenMoeScratchAlign16(b * sizeof(float));
  total += QwenMoeScratchAlign16(b * h * sizeof(hip_bfloat16));
  return total;
}

[[nodiscard]] inline QwenMoeScratch MakeQwenMoeScratchView(
    void* base, const core::ModelConfig& config,
    std::size_t max_batch) noexcept {
  const std::size_t b = max_batch;
  const std::size_t n = config.expert_count;
  const std::size_t k = config.expert_used_count;
  const std::size_t h = config.hidden_size;
  const std::size_t e = config.expert_ffn_size;
  const std::size_t s = config.shared_expert_ffn_size;
  const std::size_t slots = b * k;
  const std::size_t compact = slots + n * 15;
  const std::size_t tile_cap = compact / 16 + n + 1;
  QwenMoeScratch view{};
  if (base == nullptr) {
    return view;
  }
  auto carve = [&](std::size_t bytes) {
    auto* ptr = static_cast<std::uint8_t*>(base);
    base = ptr + QwenMoeScratchAlign16(bytes);
    return ptr;
  };
  view.router = {reinterpret_cast<float*>(carve(b * n * sizeof(float))),
                 b * n};
  view.ids = {reinterpret_cast<std::int32_t*>(carve(slots * 4)), slots};
  view.weights = {reinterpret_cast<float*>(carve(slots * 4)), slots};
  view.counts = {reinterpret_cast<std::uint32_t*>(carve(n * 4)), n};
  view.pad_bounds = {reinterpret_cast<std::int32_t*>(carve((n + 1) * 4)),
                     n + 1};
  view.cursors = {reinterpret_cast<std::int32_t*>(carve(n * 4)), n};
  view.rows_token = {reinterpret_cast<std::int32_t*>(carve(compact * 4)),
                     compact};
  view.rows_slot = {reinterpret_cast<std::int32_t*>(carve(compact * 4)),
                    compact};
  view.tiles = {reinterpret_cast<std::int32_t*>(carve(tile_cap * 4)),
                tile_cap};
  view.n_tiles = {reinterpret_cast<std::uint32_t*>(carve(4)), 1};
  view.x_half = {reinterpret_cast<__half*>(carve(b * h * 2)), b * h};
  view.gate_e = {reinterpret_cast<float*>(carve(slots * e * 4)), slots * e};
  view.up_half = {reinterpret_cast<__half*>(carve(slots * e * 2)), slots * e};
  view.down_e = {reinterpret_cast<float*>(carve(slots * h * 4)), slots * h};
  view.shexp_gate = {reinterpret_cast<float*>(carve(b * s * 4)), b * s};
  view.shexp_up = {reinterpret_cast<float*>(carve(b * s * 4)), b * s};
  view.shexp_act = {reinterpret_cast<float*>(carve(b * s * 4)), b * s};
  view.shexp_out = {reinterpret_cast<float*>(carve(b * h * 4)), b * h};
  view.shexp_glogit = {reinterpret_cast<float*>(carve(b * 4)), b};
  view.x_bf16 = {reinterpret_cast<hip_bfloat16*>(carve(b * h * 2)), b * h};
  view.x_q8 = {reinterpret_cast<std::uint8_t*>(view.x_bf16.data()),
               b * h * sizeof(hip_bfloat16)};
  return view;
}

/// Typed non-owning capability views over stable Qwen GPU arena allocations.
/// The nested aggregates carry element counts without owning memory or changing
/// any address used by kernels or graph capture.
struct QwenGpuScratchView {
  QwenDecodeScratch decode;
  QwenAttentionScratch attention;
  QwenSsmScratch ssm;
  QwenFfnScratch ffn;
};

static_assert(std::is_trivially_copyable_v<QwenDecodeScratch>);
static_assert(std::is_trivially_copyable_v<QwenAttentionScratch>);
static_assert(std::is_trivially_copyable_v<QwenSsmScratch>);
static_assert(std::is_trivially_copyable_v<QwenFfnScratch>);
static_assert(std::is_trivially_copyable_v<QwenMoeScratch>);
static_assert(std::is_trivially_copyable_v<QwenGpuScratchView>);
static_assert(std::is_same_v<decltype(QwenDecodeScratch::sampled_token),
                             std::span<std::uint32_t>>);

template<typename T>
[[nodiscard]] constexpr T* OffsetIfPresent(T* pointer,
                                           std::size_t offset) noexcept {
  return pointer == nullptr ? nullptr : pointer + offset;
}

/// Preallocated, zero-allocation GPU execution arena on gfx1151.
class QwenGpuArena {
public:
  explicit QwenGpuArena(
      const core::ModelConfig& config, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  ~QwenGpuArena();

  QwenGpuArena(const QwenGpuArena&) = delete;
  QwenGpuArena& operator=(const QwenGpuArena&) = delete;
  QwenGpuArena(QwenGpuArena&&) noexcept;
  QwenGpuArena& operator=(QwenGpuArena&&) noexcept;

  void Reset();
  /// Pins the live recurrent state for rollback. Neither save nor restore
  /// copies anything: the state lives in one of two buffers, and the first
  /// pass after either call reads the pinned buffer and writes the other one.
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Names the buffers one recurrent-state pass reads and writes. Call exactly
  /// once per forward, replay or prefill pass, before its first launch; every
  /// launch of the pass then writes `*_out`, so the pinned buffer survives
  /// until the next SaveState.
  [[nodiscard]] QwenRecurrentStateIo BeginRecurrentWrite();
  /// Buffer indices of the most recent BeginRecurrentWrite, for graph keys.
  [[nodiscard]] std::uint64_t RecurrentIoIdentity() const noexcept;
  [[nodiscard]] bool BeginSsmReplayCapture();
  void DisableSsmReplayCapture();
  void MarkSsmReplayPosition(std::uint32_t position) noexcept;
  [[nodiscard]] bool CanReplaySsmPosition(
      std::uint32_t position) const noexcept;
  [[nodiscard]] SsmReplayCapture GetSsmReplayCapture() const noexcept;
  [[nodiscard]] bool IsSsmReplayCaptureActive() const noexcept {
    return replay_capture_active_;
  }
  [[nodiscard]] const float* GetReplayQkv(std::uint32_t layer,
                                          std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayAlpha(std::uint32_t layer,
                                            std::uint32_t position) const;
  [[nodiscard]] const float* GetReplayBeta(std::uint32_t layer,
                                           std::uint32_t position) const;

  float* d_hidden{nullptr};
  float* d_normed{nullptr};
  float* d_q{nullptr};
  float* d_k{nullptr};
  float* d_v{nullptr};
  float* d_attn_out{nullptr};
  float* d_ffn_gate{nullptr};
  float* d_ffn_up{nullptr};
  float* d_ffn_act{nullptr};
  float* d_ffn_out{nullptr};
  float* d_ssm_qkv{nullptr};
  float* d_conv_out{nullptr};
  float* d_ssm_gate{nullptr};
  float* d_ssm_out{nullptr};
  float* d_alpha_buf{nullptr};
  float* d_beta_buf{nullptr};
  // opt-c170-deltanet-rowsplit prologue scratch: 3 floats per (token, key head)
  // for the k/q norms and the unnormalized k . q, and 2 floats per (token,
  // value head) for the decay and beta gates.
  float* d_ssm_kq_scales{nullptr};
  float* d_ssm_alpha_beta{nullptr};
  float* d_logits{nullptr};
  // K and V planes of [layer][position][width], one of the two per policy.
  // Both point into kv_region_, backed as positions are written.
  void* d_attention_kv_f16{nullptr};
  float* d_kv_cache{nullptr};
  // Shared blocked-Q8 attention KV (blocked_q8_attention policy only, null in
  // f16): per attention layer, max_context rows of
  // num_key_value_heads * ((head_dim + 31) / 32) * 34 bytes. Prefill keeps
  // the F16 plane canonical and appends the same rows here; decode reads
  // here through the shared blocked direct-read kernel.
  std::uint8_t* d_attention_kv_blocked_k{nullptr};
  std::uint8_t* d_attention_kv_blocked_v{nullptr};
  // Device-side prefill chunk base position for the blocked write kernel.
  // Decode reuses the existing device position scalar instead.
  std::uint32_t* d_blocked_pos{nullptr};
  // Mirrors of the live recurrent buffers (see BeginRecurrentWrite); reassigned
  // whenever the live buffer changes, so snapshots and resets read and write
  // the current state without knowing about the rollback pair.
  float* d_ssm_conv_state{nullptr};
  void* d_ssm_deltanet_state{nullptr};
  std::uint32_t* d_prompt_tokens{nullptr};
  float* d_target_layer_features{nullptr};

  hipStream_t stream{nullptr};
  hipblasHandle_t hipblas_handle{nullptr};
  std::unique_ptr<HipblasLtGemm> hipblaslt_gemm;
  void* d_scratch_bf16{nullptr};
  float* d_split_k_attention{nullptr};
  float* d_split_k_qtile{nullptr};
  void* d_preq_q81{nullptr};
  std::size_t preq_q81_bytes{0};
  hip_bfloat16* d_weights_bf16{nullptr};
  void* d_scratch_q8_act{nullptr};
  // Single-block MoE scratch (IsMoE arenas only, sized by
  // QwenMoeScratchBytes for the arena max batch).
  void* d_moe_scratch{nullptr};
  std::size_t moe_scratch_bytes_{0};

  [[nodiscard]] std::uint32_t GetMaxBatch() const noexcept {
    return max_batch_;
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return max_context_;
  }
  [[nodiscard]] std::size_t GetAttentionKvPlaneElements() const noexcept {
    // Qwen27B reaches 2^32 elements per plane at context 262144.
    return static_cast<std::size_t>(config_.FullAttentionLayerCount()) *
           config_.num_key_value_heads * max_context_ * config_.head_dim;
  }
  [[nodiscard]] bool UsesBlockedKv() const noexcept {
    return policy_.UsesBlockedAttentionKv();
  }
  // Bytes of one blocked-Q8 token row: one 34-byte block (32 int8 codes +
  // f16 scale) per 32-element group of every KV head. Matches the shared
  // blocked_kv layout, so the shared write/read kernels index it directly.
  [[nodiscard]] std::size_t BlockedKvRowBytesK() const noexcept {
    const std::size_t head_blocks =
        (static_cast<std::size_t>(config_.head_dim) + 31) / 32;
    return static_cast<std::size_t>(config_.num_key_value_heads) *
           head_blocks * policy_.KeyBlockBytes();
  }
  [[nodiscard]] std::size_t BlockedKvRowBytesV() const noexcept {
    const std::size_t head_blocks =
        (static_cast<std::size_t>(config_.head_dim) + 31) / 32;
    return static_cast<std::size_t>(config_.num_key_value_heads) *
           head_blocks * policy_.ValueBlockBytes();
  }
  [[nodiscard]] std::size_t BlockedKvLayerBytesK() const noexcept {
    return static_cast<std::size_t>(max_context_) * BlockedKvRowBytesK();
  }
  [[nodiscard]] std::size_t BlockedKvLayerBytesV() const noexcept {
    return static_cast<std::size_t>(max_context_) * BlockedKvRowBytesV();
  }
  [[nodiscard]] std::size_t BlockedKvRowBytes() const noexcept {
    return BlockedKvRowBytesK();
  }
  [[nodiscard]] std::size_t BlockedKvLayerBytes() const noexcept {
    return BlockedKvLayerBytesK();
  }
  [[nodiscard]] QwenRecurrentStateStorage GetRecurrentStateStorage()
      const noexcept {
    return policy_.recurrent_state_storage;
  }
  /// The state of one arena the core allocates (mem::SessionState): the
  /// attention K/V, one region whose segments are FP16 planes
  /// [layer][position][width] or FP32 planes [layer][head][position][dim].
  [[nodiscard]] static mem::StateDeclaration DeclareState(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy);
  /// Attention K/V bytes at `max_context` (DeclareState): the demand-mapped
  /// part of EstimateMemoryUsage().
  [[nodiscard]] static std::size_t KvBytes(const core::ModelConfig& config,
                                           std::uint32_t max_context,
                                           QwenExecutionPolicy policy);
  /// The account of this arena's K/V region (shared session state).
  [[nodiscard]] const std::shared_ptr<mem::StateAccount>& state_account()
      const noexcept {
    return account_;
  }
  /// Backs the K/V rows of positions below `end`, plus a tile of rows past
  /// it, before they are written or read; maps further ahead on the page
  /// pool's thread. Every writer calls it first, cache restores included.
  /// Throws std::bad_alloc when no memory is left.
  void EnsureKvRows(std::uint32_t end);
  /// Makes rows [first, end) private to this session before they are written:
  /// the RAM cache and other sessions may share their pages. Follows
  /// EnsureKvRows() and the continuation hooks, between launches. The rows
  /// may be written only after SettleKvRows(), which serves every session
  /// prepared before it.
  void PrepareKvWrite(std::uint32_t first, std::uint32_t end);
  void SettleKvRows();
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  [[nodiscard]] static std::size_t RecurrentStateBytes(
      const core::ModelConfig& config, QwenExecutionPolicy policy);
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;

  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context);
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);
  [[nodiscard]] QwenGpuScratchView GetScratchView(
      std::size_t batch_size = 1) noexcept;
  [[nodiscard]] QwenMoeScratch GetMoeScratchView() const noexcept;
  void SetTargetLayerCapture(std::span<const std::uint32_t> target_layer_ids);
  [[nodiscard]] std::span<const std::uint32_t> GetTargetLayerCapture()
      const noexcept {
    return target_layer_ids_;
  }
  [[nodiscard]] std::optional<std::size_t> GetTargetLayerCaptureIndex(
      std::uint32_t layer) const noexcept;

private:
  void FreeAll() noexcept;
  friend class models::qwen::ContinuationAdapter;
  friend class QwenGpuExecutor;
  void AllocateRecurrentSnapshot();
  void SyncLivePointers() noexcept;
  [[nodiscard]] bool AllocateSsmReplayLog();

  /// The declared state (DeclareState); account_ and kv_region_ are its.
  std::unique_ptr<mem::SessionState> state_;
  std::shared_ptr<mem::StateAccount> account_;
  std::shared_ptr<mem::Region> kv_region_;
  static constexpr std::size_t kKvTileRows = 2048;
  core::ModelConfig config_;
  std::uint32_t max_context_;
  std::uint32_t max_batch_;
  QwenExecutionPolicy policy_;
  std::vector<std::uint32_t> target_layer_ids_;
  // Buffer 0 comes from the constructor; buffer 1 is allocated by the first
  // SaveState. `live_recurrent_` holds the current state, `saved_recurrent_`
  // the pinned one (meaningful while has_saved_state_), `source_recurrent_`
  // the buffer the most recent pass read.
  std::array<float*, 2> d_ssm_conv_buffers_{};
  std::array<void*, 2> d_ssm_deltanet_buffers_{};
  std::uint8_t live_recurrent_{0};
  std::uint8_t saved_recurrent_{0};
  std::uint8_t source_recurrent_{0};
  float* d_ssm_replay_qkv_{nullptr};
  float* d_ssm_replay_alpha_{nullptr};
  float* d_ssm_replay_beta_{nullptr};
  std::uint32_t* d_ssm_replay_enabled_{nullptr};
  std::uint32_t saved_context_{0};
  std::uint32_t replay_last_position_{0};
  std::size_t replay_captured_positions_{0};
  bool has_saved_state_{false};
  bool replay_capture_active_{false};
};

/// End-to-end GPU model executor running directly on the gfx1151 RDNA 3.5 CUs.
class QwenGpuExecutor {
public:
  explicit QwenGpuExecutor(
      std::shared_ptr<const QwenGpuModel> model,
      std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  ~QwenGpuExecutor();

  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> Create(
      std::shared_ptr<const QwenGpuModel> model,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());

  [[nodiscard]] static std::unique_ptr<QwenGpuExecutor> CreateFromGguf(
      std::shared_ptr<const core::GgufReader> reader,
      std::string* error_msg = nullptr, std::uint32_t max_context = 4096,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());

  /// Generates tokens auto-regressively on GPU with streaming callback.
  std::vector<tokenization::TokenId> Generate(
      std::span<const tokenization::TokenId> prompt_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  /// Continues generation from an exact retained prompt prefix.
  ///
  /// The executor state must represent prompt_tokens[0:cached_prefix_tokens].
  /// A zero prefix is a cold prefill over the complete prompt.
  std::vector<tokenization::TokenId> GenerateFromPrefix(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::size_t cached_prefix_tokens,
      const models::GenerationOptions& options,
      const std::function<bool(tokenization::TokenId, std::string_view)>&
          on_token = nullptr);

  [[nodiscard]] const core::ModelConfig& GetConfig() const noexcept {
    return weights_.config;
  }

  [[nodiscard]] const tokenization::QwenTokenizer& GetTokenizer()
      const noexcept {
    return *tokenizer_;
  }

  [[nodiscard]] const QwenGpuModel& GetModel() const noexcept {
    return *model_;
  }

  [[nodiscard]] const std::shared_ptr<const QwenGpuModel>& GetSharedModel()
      const noexcept {
    return model_;
  }

  [[nodiscard]] const QwenExecutionPolicy& GetExecutionPolicy() const noexcept {
    return policy_;
  }

  /// Runs one single token forward step on GPU, returning next token ID.
  [[nodiscard]] tokenization::TokenId ForwardToken(
      tokenization::TokenId token_id, std::uint32_t pos,
      bool compute_logits = true);

  /// Advances two to eight independent retained sessions in one
  /// layer-synchronous decode step. Stateless projections share weight reads;
  /// every row still addresses its own KV cache and recurrent state.
  [[nodiscard]] static std::vector<tokenization::TokenId> ForwardTokenBatch(
      std::span<const QwenGpuBatchItem> items);

  /// Runs two to eight independent sessions' prompt chunks as one pass over
  /// their concatenated rows, so every weight is read once. Each session
  /// keeps its own KV cache, recurrent state, captures and logits. The rows
  /// together must fit GetMaxPromptBatch.
  [[nodiscard]] static std::vector<tokenization::TokenId> ForwardPromptBatchMulti(
      std::span<const QwenPromptBatchItem> items);

  /// True when ForwardPromptSegments can serve this model: dense (all full
  /// attention) Qwen with head_dim 128, F16 attention KV and the fused
  /// QK-norm/RoPE/KV-write plus WMMA flash attention routes. Static so a
  /// runner can answer before it owns an executor.
  [[nodiscard]] static bool SupportsPromptSegments(
      const core::ModelConfig& config, const QwenExecutionPolicy& policy);

  /// Runs several independent sequences (concatenated in `tokens`, lengths in
  /// `lengths`) as ONE prefill: every projection, norm and FFN runs once over
  /// all rows (one weight read), while attention is launched per sequence over
  /// that sequence's own rows with positions restarting at 0, so each
  /// sequence's arithmetic equals its stand-alone ForwardPromptBatch. No
  /// logits; the KV plane is scratch afterwards (callers Reset()). Needs
  /// SupportsPromptSegments and sum(lengths) <= GetMaxPromptBatch. With
  /// SetPromptHiddenCapture(true) the concatenated [sum(lengths), hidden]
  /// block is available from GetPromptHiddenStates.
  void ForwardPromptSegments(std::span<const tokenization::TokenId> tokens,
                             std::span<const std::uint32_t> lengths);

  /// Runs batched prompt prefill on GPU, returning the first predicted token
  /// ID.
  [[nodiscard]] tokenization::TokenId ForwardPromptBatch(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos = 0, bool compute_logits = true);

  /// Verifies a chunk of speculative draft candidate tokens in a single
  /// parallel prefill forward pass on the GPU.
  [[nodiscard]] std::vector<tokenization::TokenId> ForwardVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits = false);
  /// Shares exact projections across independent speculative chunks. Each
  /// sequence retains its own causal attention, recurrence and replay state.
  [[nodiscard]] static std::vector<std::vector<tokenization::TokenId>>
  ForwardVerificationBatch(std::span<const QwenGpuVerificationItem> items);
  void CommitVerificationChunk(
      std::span<const tokenization::TokenId> committed_tokens,
      std::uint32_t start_pos);
  [[nodiscard]] std::span<const float> GetVerificationHiddenStates()
      const noexcept {
    return h_verification_hidden_;
  }
  [[nodiscard]] std::span<const float> GetVerificationLogits() const noexcept {
    return h_verification_logits_;
  }
  [[nodiscard]] std::span<const float> CopyVerificationLogits(std::size_t row);

  /// Copies the logits produced by the most recent forward pass to host memory.
  [[nodiscard]] std::span<const float> CopyLastLogits();

  /// Samples the most recent device-resident logit row and transfers one token.
  [[nodiscard]] tokenization::TokenId SampleLastLogits(
      sampling::SamplerState& sampler);

  /// Restores a saved frontier row and samples with the same GPU operations
  /// as a fresh autoregressive request.
  [[nodiscard]] tokenization::TokenId SampleCachedLogits(
      std::span<const float> logits, sampling::SamplerState& sampler);

  /// Samples one row from the most recent verification batch without copying
  /// its vocabulary-sized logits to the host.
  [[nodiscard]] tokenization::TokenId SampleVerificationLogits(
      std::size_t row, sampling::SamplerState& sampler);

  /// Performs one exact sampled-speculation accept/residual decision on the
  /// GPU, returning only the decision and selected token.
  [[nodiscard]] QwenSampledVerificationResult VerifySampledToken(
      std::size_t row, tokenization::TokenId draft_token,
      std::span<const tokenization::TokenId> draft_candidate_ids,
      std::span<const float> draft_candidate_probabilities,
      double draft_token_probability, sampling::SamplerState& sampler);

  /// Pins the prompt-capture bound for `layer_count` captured layers up front,
  /// so no request pays for the pinned allocation. A ledger is charged for
  /// the pinned bytes while the executor holds them.
  void ReservePromptHiddenCapture(std::size_t layer_count,
                                  cache::ResourceLedger* ledger = nullptr);
  [[nodiscard]] std::size_t PromptHiddenChargedBytes() const noexcept {
    return h_prompt_hidden_.ChargedBytes();
  }

  /// Enables host capture of every final-layer prompt hidden state. Disabled
  /// by default so ordinary prefill does not incur device-to-host copies.
  void SetPromptHiddenCapture(
      bool enabled, std::span<const std::uint32_t> target_layer_ids = {});

  /// Returns the flattened [prompt_tokens, hidden_size] capture from the most
  /// recent ForwardPromptBatch call.
  [[nodiscard]] std::span<const float> GetPromptHiddenStates() const noexcept {
    return h_prompt_hidden_.View();
  }

  /// Copies the final-layer hidden state from the most recent forward pass.
  [[nodiscard]] std::span<const float> CopyLastHidden();

  [[nodiscard]] std::uint32_t GetMaxPromptBatch() const noexcept {
    return arena_.GetMaxBatch();
  }
  [[nodiscard]] std::uint32_t GetMaxContext() const noexcept {
    return arena_.GetMaxContext();
  }
  [[nodiscard]] static QwenGpuMemoryUsage EstimateMemoryUsage(
      const core::ModelConfig& config, std::uint32_t max_context,
      QwenExecutionPolicy policy = QwenExecutionPolicy::Production());
  [[nodiscard]] QwenGpuMemoryUsage GetMemoryUsage() const;
  void SetCancellationCheck(std::function<bool()> check) {
    cancellation_check_ = std::move(check);
    vision_input_.SetCancellationCheck(cancellation_check_);
  }
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t valid_context) const;
  /// Splits the following prompt passes into at most `groups` layer groups
  /// of about equal depth and calls `yield` between them, once the queued
  /// layers have finished; other sessions may decode there on their own
  /// executors. One group, or an empty `yield`, restores unsplit passes.
  void SetPrefillYield(std::size_t groups, std::function<void()> yield);
  void ConfigureVision(
      std::shared_ptr<const models::qwen::vision::Prompt> prompt,
      std::shared_ptr<models::qwen::vision::Encoder> encoder);
  [[nodiscard]] models::qwen::vision::DeviceInput& VisionInput() noexcept {
    return vision_input_;
  }
  [[nodiscard]] const models::qwen::vision::RopeLayout& VisionLayout()
      const noexcept {
    return vision_input_.layout();
  }
  [[nodiscard]] std::unique_ptr<QwenGpuSnapshot> SaveSnapshot(
      std::uint32_t valid_context);
  void RestoreSnapshot(const QwenGpuSnapshot& snapshot);
  void RestoreCompactSnapshot(std::span<const std::uint8_t> payload,
                              std::uint32_t expected_valid_context);

  /// Resets GPU state. Any reset failure is retained and rethrown by the next
  /// fallible operation; invalidation/cleanup itself remains noexcept.
  void Reset() noexcept;
  void SaveState(std::uint32_t valid_context);
  void RestoreState();
  /// Ends replay capture after the last verification chunk.
  void FinishVerification();

private:
  friend class models::qwen::ContinuationAdapter;
  models::qwen::ContinuationHooks* continuation_hooks_{nullptr};
  void CheckPrefillCancellation() const;
  void PrefillLayerCheckpoint(std::uint32_t layer);
  std::function<bool()> cancellation_check_;
  std::vector<std::uint32_t> yield_layers_;  ///< yield before these, ascending
  std::function<void()> yield_;
  std::array<hipEvent_t, 2> prefill_events_{};
  void CheckReset() const {
    if (reset_failure_)
      std::rethrow_exception(reset_failure_);
    if (continuation_hooks_)
      continuation_hooks_->BeforeExecution();
  }
  std::exception_ptr reset_failure_;
  void ReplaySsmState(std::uint32_t position, std::uint32_t count = 1);
  void EnsureVerificationLogits(std::size_t batch_size);
  [[nodiscard]] GpuSamplingParameters PrepareGpuSamplingParameters(
      const sampling::SamplerState& sampler);

  [[nodiscard]] tokenization::TokenId ForwardPromptChunk(
      std::span<const tokenization::TokenId> prompt_tokens,
      std::uint32_t start_pos, bool compute_logits);
  // One session's rows inside a prompt pass; `row` is its first row in the
  // concatenated batch.
  struct PromptLane {
    QwenGpuExecutor* executor{nullptr};
    std::uint32_t start_pos{0};
    std::size_t row{0};
    std::size_t rows{0};
    bool compute_logits{true};
    std::size_t capture_offset{0};
    QwenRecurrentStateIo recurrent{};
    tokenization::TokenId next{0};
  };
  static constexpr std::size_t kMaxPromptLanes = 8;
  /// Runs `lanes`' concatenated prompt rows through this session's arena and
  /// stream; KV, recurrence, captures and logits stay with each lane.
  void ForwardPromptRows(std::span<const tokenization::TokenId> prompt_tokens,
                         std::span<PromptLane> lanes);
  /// Clears the prompt-hidden capture and reserves it for `rows`.
  void PreparePromptCapture(std::size_t rows);
  [[nodiscard]] std::vector<tokenization::TokenId>
  ForwardDecodeEquivalentVerificationChunk(
      std::span<const tokenization::TokenId> candidate_tokens,
      std::uint32_t start_pos, bool capture_logits);

  std::shared_ptr<const QwenGpuModel> model_;
  const models::QwenModelWeights& weights_;
  const tokenization::QwenTokenizer* tokenizer_;
  const QwenExecutionPolicy policy_;
  QwenGpuArena arena_;
  const detail::HipGraphCaptureKey graph_key_;
  detail::HipGraphDecodeExecutor graph_executor_;
  models::qwen::vision::DeviceInput vision_input_;
  std::vector<float> h_logits_;
  PromptHiddenBuffer h_prompt_hidden_;
  std::vector<float> h_verification_hidden_;
  std::vector<float> h_verification_logits_;
  std::vector<float> h_last_hidden_;
  float* d_verification_logits_{nullptr};
  std::size_t verification_logits_capacity_{0};
  std::size_t last_verification_rows_{0};
  std::size_t last_hidden_offset_{0};
  float* d_target_layer_features_{nullptr};
  GpuSamplingWorkspace sampling_workspace_;
  std::optional<tokenization::TokenId> next_token_;
  bool capture_prompt_hidden_{false};
  // Non-empty only inside ForwardPromptSegments: per-sequence row counts.
  std::span<const std::uint32_t> prompt_segments_{};
  bool replaying_ssm_state_{false};
};

}  // namespace mbufo::hip

#endif  // defined(ENGINE_ENABLE_HIP)

#endif  // MBUFO_MODELS_QWEN_HIP_EXECUTOR_HPP_
