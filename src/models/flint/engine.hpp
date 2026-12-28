#ifndef MBUFO_MODELS_FLINT_ENGINE_HPP_
#define MBUFO_MODELS_FLINT_ENGINE_HPP_

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/engine/engine_batch.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/models/flint/weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::models::flint {

struct ModelOptions {
  std::uint32_t max_context = 32768;
  std::string kv_cache_quant = "f16";
  /// Explicit per-side 4-bit KV grid switches (used when kv_cache_quant == "q8").
  std::optional<bool> kv_key_4bit;
  std::optional<bool> kv_value_4bit;
  /// Cooperative load cancellation; checked between weight-upload layers.
  std::shared_ptr<const std::atomic<bool>> load_cancel;
};

class Session;

/// HIP runtime for `flint` GGUF models (Recursive Flint v1.1 39.8B-A2.5B) on
/// gfx1151. Supports 2 dense + 47 sigmoid-routed MoE layers (256 experts,
/// top-6 + shared expert), hybrid SWA-513/RoPE + Full/NoPE GQA with learned
/// per-head attention sinks, all 5 KV modes, and component continuation cache.
class Model final : public std::enable_shared_from_this<Model>,
                    public core::engine::DeviceMemoryOwner {
 public:
  ~Model();
  void ReleaseAllDeviceMemory() const override;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(
      std::string_view text, bool add_bos) const;
  [[nodiscard]] std::vector<std::int32_t> TokenizeControl(
      std::string_view text) const;
  [[nodiscard]] std::string Decode(
      std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] std::uint32_t KvModeTag() const noexcept;
  [[nodiscard]] std::uint32_t KRowBytes() const noexcept;
  [[nodiscard]] std::uint32_t VRowBytes() const noexcept;
  [[nodiscard]] bool KvBlocked() const noexcept {
    return options_.kv_cache_quant == "q8";
  }
  [[nodiscard]] std::string ModelName() const;
  [[nodiscard]] const ModelWeights& weights() const noexcept {
    return *weights_;
  }
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;

  struct RegisteredRegion {
    const void* host_data{nullptr};
    void* device_data{nullptr};
    void* host_copy{nullptr};
    std::size_t size{0};
  };

 private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  mutable std::vector<RegisteredRegion> registered_regions_;
  mutable std::vector<void*> device_allocations_;

  friend class Session;
};

class Session final {
 public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr);
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos,
                             std::string* error_msg = nullptr);
  struct TapSink {
    std::vector<std::uint32_t> layers;
    /// Called after each tapped layer with device row-major [n_tokens, hidden].
    std::function<void(std::uint32_t layer, const float* d_rows,
                       std::uint32_t n_tokens, std::uint32_t start_pos)>
        fn;
  };
  static constexpr std::uint32_t kMaxVerify = 8;
  static constexpr std::uint32_t kMaxVerifyBatch = 64;
  struct VerifyBatchItem {
    Session* session{nullptr};
    std::span<const std::int32_t> tokens;
    std::uint32_t start_pos{0};
    const TapSink* tap_sink{nullptr};
  };
  [[nodiscard]] bool ForwardWithTaps(std::span<const std::int32_t> tokens,
                                     std::uint32_t start_pos,
                                     const TapSink* tap_sink,
                                     std::string* error_msg = nullptr);
  /// Runs a speculative verify batch [anchor, d_1..d_k] (n <= kMaxVerify),
  /// captures optional layer taps, writes all-row logits into
  /// VerifyLogitsDevice(), and populates host argmax per row in `best_out`.
  [[nodiscard]] bool Verify(std::span<const std::int32_t> tokens,
                            std::uint32_t start_pos,
                            std::vector<std::int32_t>& best_out,
                            std::string* error_msg = nullptr,
                            const TapSink* tap_sink = nullptr);
  /// Runs a joint speculative verify across 2..kMaxVerify lanes (total rows <=
  /// kMaxVerifyBatch), sharing dense weights and routed MoE GEMMs once across
  /// all rows while running per-lane KV storage, attention, and optional layer
  /// taps (enqueued on items[0].session->Stream()). Writes all-row logits into
  /// items[0].session->VerifyBatchLogitsDevice() and populates `best_out` and
  /// `row_offsets_out`.
  [[nodiscard]] static bool VerifyBatch(
      std::span<const VerifyBatchItem> items,
      std::vector<std::vector<std::int32_t>>& best_out,
      std::vector<std::uint32_t>& row_offsets_out,
      std::string* error_msg = nullptr);
  [[nodiscard]] const float* VerifyLogitsDevice() const noexcept {
    return d_verify_logits_;
  }
  [[nodiscard]] const float* VerifyBatchLogitsDevice() const noexcept {
    return d_verify_batch_logits_;
  }
  void TruncateTo(std::uint32_t tokens) noexcept;
  [[nodiscard]] std::span<const float> Logits() const noexcept;
  [[nodiscard]] std::vector<float>& HostLogits() noexcept {
    return host_logits_;
  }
  [[nodiscard]] const std::vector<std::int32_t>& History() const noexcept {
    return history_;
  }
  [[nodiscard]] std::uint32_t Length() const noexcept;
  [[nodiscard]] std::int32_t SampleGreedy();

  /// Component-cache hooks used by flint::ContinuationAdapter.
  using WriteHook = void (*)(void* user, std::uint32_t first,
                             std::uint32_t end);
  void SetWriteHook(WriteHook hook, void* user) noexcept {
    write_hook_ = hook;
    write_user_ = user;
  }
  void Reset();
  [[nodiscard]] std::int32_t* BeginRestore(std::uint32_t tokens);
  [[nodiscard]] hipStream_t Stream() const noexcept { return stream_; }
  [[nodiscard]] void* KPlane(std::uint32_t layer) const noexcept;
  [[nodiscard]] void* VPlane(std::uint32_t layer) const noexcept;
  [[nodiscard]] std::size_t AllocatedBytes() const noexcept {
    return allocated_bytes_;
  }

  /// Rows one prefill step may carry.
  [[nodiscard]] static constexpr std::size_t MaxChunkTokens() noexcept {
    return 4096;
  }

  /// Advance every lane by one token and, optionally, run one prefill chunk,
  /// enqueued back-to-back on one stream with one host synchronization.
  [[nodiscard]] static core::engine::BatchExecStatus AdvanceBatchWithChunk(
      std::span<Session* const> lanes, std::span<const std::int32_t> tokens,
      Session* chunk, std::span<const std::int32_t> prefix, std::size_t offset,
      std::string* error_msg = nullptr);

 private:
  friend class Model;
  explicit Session(std::shared_ptr<Model> model);
  [[nodiscard]] bool EnqueueForward(std::span<const std::int32_t> tokens,
                                    std::uint32_t start_pos, hipStream_t stream,
                                    std::string* error_msg,
                                    const TapSink* tap_sink = nullptr,
                                    bool all_row_logits = false);
  [[nodiscard]] bool EnqueueLogitsCopy(hipStream_t stream,
                                       std::string* error_msg);
  [[nodiscard]] bool Init(std::string* error_msg);
  [[nodiscard]] bool ForwardTokens(std::span<const std::int32_t> tokens,
                                   std::uint32_t start_pos,
                                   std::string* error_msg);

  std::shared_ptr<Model> model_;
  hipStream_t stream_{nullptr};

  // Per-layer F16 KV cache [max_context, n_kv_heads, head_dim]
  std::vector<void*> k_cache_;
  std::vector<void*> v_cache_;
  // Per-layer blocked quantized KV cache + shared F16 staging pair
  std::vector<std::uint8_t*> k_bk_;
  std::vector<std::uint8_t*> v_bv_;
  __half* stage_k_{nullptr};
  __half* stage_v_{nullptr};
  std::uint32_t* d_pos_{nullptr};
  bool kv_blocked_{false};
  bool kv_key_4bit_{false};
  bool kv_value_4bit_{false};
  std::uint32_t k_bb_{34};
  std::uint32_t v_bb_{34};

  // Activation & MoE scratch buffers
  std::int32_t* d_tokens_{nullptr};
  std::int32_t* d_argmax_{nullptr};
  float* d_hidden_{nullptr};
  float* d_normed_{nullptr};
  float* d_q_{nullptr};
  float* d_k_{nullptr};
  float* d_v_{nullptr};
  float* d_qkv_{nullptr};
  float* d_attn_out_{nullptr};
  float* d_proj_out_{nullptr};
  float* d_mlp_gate_{nullptr};
  float* d_mlp_up_{nullptr};
  float* d_mlp_out_{nullptr};
  float* d_shared_out_{nullptr};
  float* d_router_logits_{nullptr};
  std::int32_t* d_exp_ids_{nullptr};
  float* d_exp_weights_{nullptr};
  float* d_act_scratch_{nullptr};
  float* d_down_e_{nullptr};
  __half* d_x16_{nullptr};
  __half* d_routed_act16_{nullptr};
  std::uint32_t* d_exp_counts_{nullptr};
  std::int32_t* d_pad_bounds_{nullptr};
  std::int32_t* d_cursors_{nullptr};
  std::int32_t* d_rows_token_{nullptr};
  std::int32_t* d_rows_slot_{nullptr};
  std::int32_t* d_tiles_{nullptr};
  std::uint32_t* d_n_tiles_{nullptr};
  std::uint32_t* d_rtr_counter_{nullptr};
  void* d_unique_exp_{nullptr};
  std::uint32_t* d_n_unique_{nullptr};
  std::uint8_t* d_tok_flags_{nullptr};
  void* d_q8_tiled_{nullptr};
  std::size_t q8_tiled_bytes_{0};
  __half* d_wdq_scratch_{nullptr};
  std::size_t wdq_scratch_bytes_{0};
  float* d_attn_partials_{nullptr};
  std::size_t attn_partials_bytes_{0};
  void* d_preq_scratch_{nullptr};
  std::size_t preq_scratch_bytes_{0};
  float* d_logits_{nullptr};
  float* d_verify_logits_{nullptr};
  std::int32_t* d_verify_argmax_{nullptr};
  void* d_verify_argmax_parts_{nullptr};
  float* d_verify_batch_logits_{nullptr};
  std::uint32_t verify_batch_logits_cap_{0};
  std::int32_t* d_verify_batch_argmax_{nullptr};
  void* d_verify_batch_argmax_parts_{nullptr};

  std::size_t routed_compact_rows_{0};
  std::size_t tile_cap_{0};
  std::size_t allocated_bytes_{0};
  std::vector<std::int32_t> history_;
  std::vector<float> host_logits_;

  WriteHook write_hook_{nullptr};
  void* write_user_{nullptr};
};

}  // namespace mbufo::models::flint

#endif  // MBUFO_MODELS_FLINT_ENGINE_HPP_
