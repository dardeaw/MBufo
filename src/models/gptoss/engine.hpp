#ifndef MBUFO_MODELS_GPTOSS_ENGINE_HPP_
#define MBUFO_MODELS_GPTOSS_ENGINE_HPP_

#include <cstdint>
#include "src/core/engine/device_memory_owner.hpp"
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include "src/core/gguf_reader.hpp"
#include "src/models/gptoss/weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::models::gptoss {

struct ModelOptions {
  std::uint32_t max_context = 8192;
  // KV cache format: "f16" (default dense path) or "q8" (shared blocked
  // INT8 layout, post-RoPE per-32-block scale; stored with the shared
  // blocked_kv::QuantizeKvRows and served back through the shared
  // blocked_kv::DequantizeKvRows into the exact sink/window kernel).
  std::string kv_cache_quant = "f16";
  // Explicit 4-bit key/value grid flags (replaces legacy env globals).
  std::optional<bool> kv_key_4bit;
  std::optional<bool> kv_value_4bit;
};

class Session;
class SessionSnapshot;

/// One hipHostRegister-pinned GGUF mapping for zero-copy weight access
/// (GPTOSS_ZERO_COPY=1). The Model owns the reader (mmap) plus one
/// registration per region; tensors resolve device pointers into these
/// mappings instead of taking a hipMalloc + H2D mirror copy.
struct ZeroCopyMap {
  const void* host{nullptr};
  void* device{nullptr};
  void* handle{nullptr};  ///< base passed to hipHostRegister, for unregister
  std::size_t size{0};
};

/// Minimal single-model runtime for `gpt-oss` GGUF artifacts (GPT-OSS MoE:
/// 20B probe; 120B shares the code path). GEMM rides the shared core
/// (narrow-prequant decode / DenseF16Gemm prefill, fused decode variants);
/// MoE decode takes the fused core pair with the routed/vec sequence as
/// fallback; attention is a model-local dense F16 kernel (sinks + sliding
/// window) over f16 or dequantized-q8 KV.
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
  [[nodiscard]] std::string Decode(
      std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::int32_t EosToken() const noexcept;
  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept;
  [[nodiscard]] std::uint32_t VocabSize() const noexcept;
  [[nodiscard]] std::uint32_t MaxContext() const noexcept {
    return options_.max_context;
  }
  [[nodiscard]] std::string ModelName() const;
  [[nodiscard]] const ModelWeights& weights() const noexcept {
    return *weights_;
  }
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;

 private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  // Engine-owned device mirrors of converted weight tensors plus merged
  // MoE slabs (freed in ~Model). Tensors served zero-copy from the pinned
  // GGUF mappings (zc_maps_) never enter this list.
  mutable std::vector<void*> device_allocations_;
  // Pinned GGUF mappings for zero-copy weight access (empty unless
  // GPTOSS_ZERO_COPY=1); unregistered in ~Model before the reader dies.
  // Mapping lifetime is held by reader_ above, so device pointers derived
  // from these maps stay valid for the Model lifetime.
  mutable std::vector<ZeroCopyMap> zc_maps_;
  // rocBLAS handle for batched-GEMM attention (null when unavailable).
  // rocBLAS handle for batched-GEMM attention (null when unavailable).
  mutable hipblasHandle_t blas_handle_{nullptr};

  friend class Session;
};

/// One conversation's context. Sync feeds a prompt; Evaluate appends one
/// token; the logits of the last token are kept for sampling.
class Session final {
 public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Reprocesses the prompt in 128-token chunks.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr);
  /// Appends one token and runs one forward step.
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  /// Runs a forward over `tokens` starting at `start_pos`.
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos,
                             std::string* error_msg = nullptr);
  /// Plain advance of every lane (one token each) in one layer-synchronous
  /// pass. Each lane runs its own single-token decode core on its own
  /// buffers, so the result is bit-identical to Evaluate per lane. Returns
  /// false with nothing mutated when validation fails.
  [[nodiscard]] static bool EvaluateBatch(std::span<Session*> lanes,
                                          std::span<const std::int32_t> tokens,
                                          std::string* error_msg = nullptr);
  /// EvaluateBatch plus one session's prefill chunk in the same layer pass.
  /// `chunk_prefix` is the chunk session's prompt through the end of the
  /// chunk (Sync semantics); the chunk is the prefill block that ends at
  /// chunk_prefix.size(): Sync cuts blocks at multiples of MaxChunkTokens()
  /// from 0, so the pass recomputes rows [block_start, size) with block_start
  /// = ((size-1)/K)*K, which must not exceed `chunk_offset` and must lie
  /// within the session's already-prefilled length. Use MixedChunkEnd() to
  /// pick a size that stays inside one block. Output equals Sync of the
  /// prefix followed by serial Evaluate of each lane, bit for bit. Returns
  /// false with nothing mutated on any validation failure.
  [[nodiscard]] static bool EvaluateBatchWithChunk(
      std::span<Session*> lanes, std::span<const std::int32_t> tokens,
      Session* chunk_session, std::span<const std::int32_t> chunk_prefix,
      std::size_t chunk_offset, std::string* error_msg = nullptr);
  /// One prefill chunk of one session (prefix through the END of the chunk, `offset` its first row).
  struct ChunkItem {
    Session* session{nullptr};
    std::span<const std::int32_t> prefix;
    std::size_t offset{0};
  };
  /// Several sessions' prefill chunks in one layer-synchronous pass (each session runs its own Forward kernels, so
  /// every chunk is bit-identical to its stand-alone Extend; only the layer loop is shared). Each chunk must stay
  /// inside one prefill block (see MixedChunkEnd). False with nothing mutated on any validation failure.
  [[nodiscard]] static bool PrefillBatch(std::span<const ChunkItem> items, std::string* error_msg = nullptr);
  /// Largest prefix end a merged chunk starting at `offset` may reach (the
  /// end of the Sync block containing `offset`).
  [[nodiscard]] static std::size_t MixedChunkEnd(std::size_t offset);
  [[nodiscard]] std::span<const float> Logits() const noexcept;
  [[nodiscard]] std::uint32_t Length() const noexcept;
  /// Drop computed rows after `length` (they are overwritten by the next
  /// Forward). The pool restores a snapshot longer than the common
  /// prefix with the next prompt; without rollback the stale rows of the
  /// previous generation's divergent continuation stay live and corrupt
  /// the reused prefix (observed as repetition loops after tool calls).
  bool RollbackTo(std::size_t length, std::string* error_msg = nullptr);
  /// Drops the rows a cold Sync would compute differently: a partial last block
  /// and rows decoded one token at a time. Logits differ slightly with the
  /// block size, so prefill continues from here to match a cold prompt.
  void RollbackToGrid() noexcept;
  [[nodiscard]] std::int32_t SampleGreedy();

  /// Forwards prompt[offset, prompt.size()) on top of the retained prefix (`offset` must equal Length(), or be 0 for a
  /// restart: Extend(prompt, 0) == Sync(prompt)). Pieces end at multiples of MaxChunkTokens() so a continuation from a
  /// grid boundary is bit-identical to a cold Sync.
  [[nodiscard]] bool Extend(std::span<const std::int32_t> prompt, std::size_t offset, std::string* error_msg = nullptr);
  /// How far the engine may compute when the serving layer has consumed `reported` prompt tokens: the last grid
  /// boundary at or before it (everything once the prompt is complete); the remainder stays pending.
  [[nodiscard]] static std::size_t PrefillTarget(std::size_t reported, std::size_t prompt_size) noexcept;

  /// Snapshot of the computed state: header + last logits + KV rows [0, Length()) of every layer, copied as stored
  /// (F16 planes or blocked-Q8 rows), so a restore is bit-exact. SnapshotPayloadBytes() is 0 when nothing is computed.
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const noexcept;
  [[nodiscard]] bool WriteSnapshot(std::span<std::uint8_t> destination, std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreFromPayload(std::span<const std::uint8_t> payload, std::string* error_msg = nullptr);
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot, std::string* error_msg = nullptr);

 private:
  Session(std::shared_ptr<Model> model);

  [[nodiscard]] static bool RunLayerSynchronous(
      std::span<Session*> lanes, std::span<const std::int32_t> tokens,
      Session* chunk, std::span<const std::int32_t> chunk_tokens,
      std::uint32_t chunk_start);

  static void ForwardLayer(Session& s, std::uint32_t il, std::uint32_t n,
                           std::uint32_t start_pos, hipStream_t stream);
  static void ForwardFinish(Session& s, std::uint32_t n,
                            std::uint32_t start_pos, hipStream_t stream);

  std::shared_ptr<Model> model_;
  struct Impl;
  std::unique_ptr<Impl> impl_;

  friend class Model;
};

/// Immutable host copy of one session's computed state (see Session::WriteSnapshot).
class SessionSnapshot final {
 public:
  [[nodiscard]] std::size_t SizeBytes() const noexcept { return payload_.size(); }
  [[nodiscard]] std::uint32_t length() const noexcept { return length_; }

 private:
  SessionSnapshot() = default;
  friend class Session;
  std::vector<std::uint8_t> payload_;
  std::uint32_t length_{0};
};

}  // namespace mbufo::models::gptoss

#endif  // MBUFO_MODELS_GPTOSS_ENGINE_HPP_
