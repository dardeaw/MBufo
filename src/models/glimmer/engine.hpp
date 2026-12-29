#ifndef MBUFO_MODELS_GLIMMER_ENGINE_HPP_
#define MBUFO_MODELS_GLIMMER_ENGINE_HPP_

#include <atomic>
#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/speculative/draft_plan.hpp"
#include "src/core/engine/engine_batch.hpp"
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/models/glimmer/weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::speculative {
class IDraftBackend;
}  // namespace mbufo::speculative

namespace mbufo::models::glimmer {

class SessionSnapshot;

struct ModelOptions {
  std::uint32_t max_context = 32768;
  // KV cache format: "f16" (dense planes, default) or "q8" (shared blocked
  // grid, post-RoPE rows quantized straight in; SWA layers pre-shift past
  // the window, mirroring the llama q8 path).
  std::string kv_cache_quant = "f16";
  // Explicit 4-bit key/value grid flags (replaces legacy env globals).
  std::optional<bool> kv_key_4bit;
  std::optional<bool> kv_value_4bit;
  /// Cooperative load cancellation; checked between weight-upload layers.
  /// Null = never cancel.
  std::shared_ptr<const std::atomic<bool>> load_cancel;
};

class Session;

/// Minimal single-model runtime for `muse-glimmer` GGUF artifacts (dense
/// GQA decoder with SWA layers, QK-norm, attention output gate and
/// post-norms; e.g. Muse Glimmer 30B) on gfx1151. GEMM rides the shared core
/// (GemvBatched decode / DenseF16Gemm prefill); attention is a local dense
/// F16 kernel with SWA windowing, with the single-session and multi-session
/// (DecodeBatch) fast paths routed through the shared unified mixed-batch
/// launcher (refusal falls back to the legacy cores, F16 semantics intact).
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

  // Caller-owned mixed-batch attention arena (§4.2): one buffer shared by
  // every unified attention launch, regrown when a wider batch needs more.
  // All glimmer launches run on stream 0 (same serial discipline as the
  // gemma4 mixed-batch path), so no locking is needed.
  [[nodiscard]] bool EnsureMixedScratch(std::size_t need,
                                        std::string* error_msg);

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  // Engine-owned device mirrors of every weight tensor (freed in ~Model).
  mutable std::vector<void*> device_allocations_;
  mutable void* mixed_scratch_{nullptr};
  mutable std::size_t mixed_scratch_bytes_{0};
  mutable speculative::PassCostCalibrator verify_costs_;

  friend class Session;
};

/// One conversation's context. Sync feeds a prompt; Evaluate appends one
/// token; the logits of the last token are kept for sampling.
class Session final {
 public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// One session's rows inside a DecodeBatch launch: 1 token is a decode
  /// row, N tokens are prefill-chunk rows. Every item must share one model
  /// (hence one KV codec); the attention phase runs a single unified
  /// launch and falls back to the legacy per-item cores on refusal.
  struct BatchItem {
    Session* session{nullptr};
    std::span<const std::int32_t> tokens;
  };

  /// Per-layer hidden-state tap fired inside the forward layer loop
  /// (covers Forward and DecodeBatch uniformly). `d_rows` points at the
  /// layer's output residual rows on device ([n][hidden]); the callback
  /// must copy synchronously if it needs the data past the call.
  struct TapSink {
    std::vector<std::uint32_t> layers;
    std::function<void(std::uint32_t layer, const float* d_rows,
                       std::uint32_t n, std::uint32_t start)>
        fn;
  };

  /// Runs one forward step for every item (variable rows per session) and
  /// leaves each session's logits on its last row. Refusal inside the
  /// unified attention launch falls back to the legacy per-session cores,
  /// so the result matches the serial per-session forwards token-for-token.
  [[nodiscard]] static bool DecodeBatch(std::span<BatchItem> items,
                                        std::string* error_msg = nullptr);

  /// One prefill chunk riding a DecodeBatch pass. `prompt` is the prompt
  /// prefix through the END of the chunk, `offset` the first row of the chunk,
  /// so the chunk is prompt[offset, prompt.size()) (1..512 rows).
  struct ChunkItem {
    Session* session{nullptr};
    std::span<const std::int32_t> prompt;
    std::size_t offset{0};
    TapSink* tap{nullptr};
  };

  /// Layer-synchronous batch step whose per-item arithmetic is bit-identical
  /// to running Evaluate (1 token) / Sync (a chunk) on each item serially.
  [[nodiscard]] static bool StepBatchExact(std::span<BatchItem> items,
                                           std::string* error_msg = nullptr);

  /// DecodeBatch with one session's prefill chunk in the same layer-
  /// synchronous pass; bit-identical to Sync(prompt) on the chunk session plus
  /// Evaluate on every decode session (StepBatchExact arithmetic). Returns kRefused
  /// (nothing mutated) when the chunk is not exactly what Sync would forward
  /// (retained prefix mismatch, offset/length drift), the chunk exceeds 512
  /// rows, the batch exceeds the item limit, a session is shared between the
  /// decodes and the chunk, or KV capacity is short. Returns kError on failure.
  [[nodiscard]] static core::engine::BatchExecStatus DecodeBatchWithChunk(
      std::span<BatchItem> decodes, const ChunkItem& chunk,
      std::string* error_msg = nullptr);

  /// Rows one prefill chunk (and so one PrefillBatch pass) can hold.
  [[nodiscard]] static std::uint32_t PrefillChunkRows();
  /// Several sessions prefill their next chunk in ONE layer-synchronous pass: the rows of all chunks are concatenated
  /// so every projection reads each weight once (attention stays per session). Same status contract as
  /// DecodeBatchWithChunk; total rows must fit one prefill chunk.
  [[nodiscard]] static core::engine::BatchExecStatus PrefillBatch(
      std::span<const ChunkItem> chunks, std::string* error_msg = nullptr);

  /// Optional controls of one Sync call.
  struct SyncControl {
    /// Ascending prefix lengths (inside the forwarded range) whose continuation
    /// state SaveSnapshot can cut after the call, so a cache checkpoint does
    /// not have to end a prefill pass.
    std::span<const std::size_t> marks;
    /// Polled between device passes with the fraction done; true asks for an
    /// early finish. The call then keeps only the leading chunks it can still
    /// complete within about one chunk's time, never less than one.
    std::function<bool(double)> poll;
    /// Out: prompt tokens synced (all of them unless finished early).
    std::size_t synced{0};
  };
  /// Reprocesses the prompt in 512-token chunks. Append-only growth
  /// (the new prompt extends the previously synced prefix) forwards only
  /// the delta; anything else falls back to a full resync from 0.
  /// When `tap` is set, its layers fire per chunk (prompt feature taps
  /// for draft priming).
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr,
                          TapSink* tap = nullptr,
                          SyncControl* control = nullptr);
  /// Rows that replace the token embeddings of [first, first + count) (image
  /// features, [count][hidden] F32 on the device, valid until replaced). `key`
  /// identifies the content: a different key forgets the synced prefix so
  /// stale KV rows are never reused for other pixels.
  struct InputRows {
    std::size_t first{0};
    std::size_t count{0};
    const float* rows{nullptr};
  };
  void SetInputRows(std::span<const InputRows> rows, const std::string& key);
  /// Appends one token and runs one forward step.
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  /// Runs a forward over `tokens` starting at `start_pos`.
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos,
                             std::string* error_msg = nullptr,
                             bool all_logits = false,
                             TapSink* tap = nullptr);
  /// Batched verify: forward `tokens` and return the greedy token for EVERY
  /// position (used by speculative verification). `vbest` must hold `n`.
  /// When `tap` is set, its layers fire once for the whole block (covers
  /// the verify rows for draft feature capture).
  [[nodiscard]] bool Verify(std::span<const std::int32_t> tokens,
                            std::uint32_t start_pos,
                            std::vector<std::int32_t>& vbest,
                            std::string* error_msg = nullptr,
                            TapSink* tap = nullptr);
  /// One temperature-0 speculative round against an independent draft
  /// backend (e.g. glimmer-dflash): the draft proposes from its primed
  /// state, the target verifies the drafts in a single batched forward,
  /// greedy prefix-accept commits the matched drafts plus the target
  /// bonus token (forwarded, so its features exist for the next round),
  /// and the commit (accepted + bonus rows) is appended to the draft.
  ///
  /// `prefix` is the fully committed sequence: prefix.size() == Length().
  /// The driver appends every element of `out`. The session and the draft
  /// stay in lockstep (a plain step advances both when the draft cannot
  /// propose). Requires EnableDraftTaps with the backend's tap layers.
  [[nodiscard]] bool SpeculativeRound(speculative::IDraftBackend& draft,
                                     std::span<const std::int32_t> prefix,
                                     std::uint32_t n_draft,
                                     std::vector<std::int32_t>* out,
                                     std::string* error_msg = nullptr);
  /// One temperature-0 speculative step in the llama.cpp draft-dflash flow
  /// ("pending anchor"): `committed` is every committed token and its LAST
  /// element is the pending anchor, committed but not yet forwarded
  /// (committed.size() == Length() + 1). The draft proposes up to n_draft
  /// tokens after the anchor, the target verifies [anchor, drafts...] in ONE
  /// batched forward (<= 32 rows), greedy prefix-accept commits the matching
  /// drafts and the target's own next token (the bonus) becomes the new pending
  /// anchor: no separate bonus forward. `out` receives the newly committed
  /// tokens [accepted drafts..., bonus]; the driver appends them to
  /// `committed`. Afterwards Length() covers the anchor and the accepted drafts
  /// and Logits() are the distribution whose argmax is the bonus. Requires
  /// EnableDraftTaps with the backend's tap layers and a primed draft.
  /// Decides what the target "says" at each verify row when the plain device
  /// argmax is not the whole story (sampling, penalties, a grammar that
  /// restricts some positions). Choose() gets the row's device logits and the
  /// device argmax; Accept() is told every draft token that was accepted so the
  /// selector's own state can follow.
  struct SpecSelector {
    virtual ~SpecSelector() = default;
    virtual std::int32_t Choose(std::uint32_t row, std::int32_t device_argmax, const float* device_row_logits) = 0;
    virtual void Accept(std::int32_t token) = 0;
  };
  [[nodiscard]] bool SpeculativeStep(speculative::IDraftBackend& draft, std::span<const std::int32_t> committed,
                                     std::uint32_t n_draft, std::vector<std::int32_t>* out,
                                     std::string* error_msg = nullptr, std::uint32_t max_emit = 32,
                                     SpecSelector* selector = nullptr);
  /// One lane of a joint speculative round (see SpeculativeStepBatch).
  struct SpecBatchItem {
    Session* session{nullptr};
    speculative::IDraftBackend* draft{nullptr};
    std::span<const std::int32_t> committed;  ///< as SpeculativeStep: last element is the pending anchor
    std::uint32_t n_draft{0};
    std::uint32_t max_emit{32};
    std::vector<std::int32_t>* out{nullptr};  ///< receives [accepted drafts..., bonus]
    SpecSelector* selector{
        nullptr};  ///< as SpeculativeStep; null takes the argmax
  };
  /// SpeculativeStep for 2..N sessions at once: every lane drafts on its own, then ALL lanes' verify rows
  /// ([anchor, drafts...]) run in ONE layer-synchronous target pass (each weight is read once), then every lane
  /// commits exactly like SpeculativeStep. Total verify rows are capped at 32, so each lane drafts at most
  /// 32 / lanes - 1 tokens. Returns false with nothing mutated when a lane is not eligible (no logprobs, primed
  /// draft, tap setup, capacity) so the caller can run the lanes one by one.
  [[nodiscard]] static bool SpeculativeStepBatch(std::span<SpecBatchItem> items, std::string* error_msg = nullptr);
  /// Enables tapped-layer last-row staging for draft feature capture
  /// (allocates [layers][hidden] device staging; every forward refreshes
  /// the tapped rows). `layers` are zero-based tapped layer outputs and
  /// must match the draft backend's tap list.
  [[nodiscard]] bool EnableDraftTaps(std::span<const std::uint32_t> layers,
                                     std::string* error_msg = nullptr);
  /// Copies the staged tapped-layer last rows ([layers][hidden] host).
  [[nodiscard]] bool CopyTappedRow(std::span<float> host_out,
                                   std::string* error_msg = nullptr) const;
  [[nodiscard]] std::span<const float> Logits() const noexcept;
  [[nodiscard]] const std::vector<sampling::TokenLogprobs>&
  LastRoundLogprobs() const noexcept;
  void SetRoundLogprobs(std::optional<std::uint32_t> count);
  [[nodiscard]] std::uint32_t Length() const noexcept;
  /// Tokens forwarded into KV so far (the snapshot's synced ledger); empty after speculative surgery.
  [[nodiscard]] std::span<const std::int32_t> SyncedTokens() const noexcept;
  /// Forgets the K/V rows past `n` (speculative rounds can run a few tokens past a stop). No-op when n >= Length().
  void TruncateTo(std::uint32_t n) noexcept;
  [[nodiscard]] std::int32_t SampleGreedy();

  /// Snapshot of the computed state: header + synced-token ledger + last logits
  /// + KV rows [0, Length()) of every layer (F16 planes or blocked Q8 rows,
  /// copied as stored). Returns 0 bytes when nothing is computed or when the
  /// length no longer equals the synced prompt (tokens were Evaluate()d past
  /// it). The DFlash draft keeps its own state outside this session, so a
  /// runner with a draft must not snapshot. `length` (0 = Length()) cuts the
  /// state at an earlier position; its last logits exist only for the marks of
  /// the Sync that computed it.
  [[nodiscard]] std::size_t SnapshotPayloadBytes(
      std::uint32_t length = 0) const noexcept;
  /// Payload size of any `length`-token state of this model and KV format.
  [[nodiscard]] std::size_t SnapshotBytesFor(std::size_t length) const noexcept;
  [[nodiscard]] bool WriteSnapshot(std::span<std::uint8_t> destination,
                                   std::string* error_msg = nullptr,
                                   std::uint32_t length = 0) const;
  [[nodiscard]] bool RestoreFromPayload(std::span<const std::uint8_t> payload, std::string* error_msg = nullptr);
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(
      std::string* error_msg = nullptr, std::uint32_t length = 0) const;
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot, std::string* error_msg = nullptr);

 private:
  Session(std::shared_ptr<Model> model);

  /// DecodeBatch body. `exact` runs every item's attention through the same
  /// per-session core Forward/Evaluate use (FlashSinkDecode for one row,
  /// WMMA flash for a chunk) instead of the unified launcher, whose
  /// arithmetic differs in the last bits; the layer-synchronous schedule is
  /// the same.
  /// Single-token decode of 2..kMaxVerify sessions in one joint pass: the
  /// QKV, output, FFN and head GEMMs run once over all sessions' rows (the
  /// weights are read once); RoPE, the KV write and attention stay
  /// per-session. False with nothing mutated when the batch is not eligible.
  [[nodiscard]] static bool DecodeBatchJoint(std::span<BatchItem> items);
  struct VerifyItem {
    Session* session{nullptr};
    std::span<const std::int32_t> tokens;  ///< [anchor, drafts...], forwarded at the session's Length()
    TapSink* tap{nullptr};
  };
  /// Joint multi-row verify: one layer-synchronous pass over every item's rows (weights read once). Per-item argmax
  /// goes to `vbest[i]`; the logits of item i's rows stay in item 0's verify_logits at `row_offset[i]`. Sessions'
  /// lengths are NOT advanced.
  [[nodiscard]] static bool VerifyBatch(std::span<VerifyItem> items, std::vector<std::vector<std::int32_t>>& vbest,
                                        std::vector<std::uint32_t>& row_offset, std::string* error_msg);
  [[nodiscard]] static bool DecodeBatchImpl(std::span<BatchItem> items,
                                            bool exact,
                                            std::string* error_msg);

  static void ForwardLayerPre(Session& s, std::uint32_t il, std::uint32_t n,
                              std::uint32_t start_pos, hipStream_t stream);
  static bool AttentionF16Fast(Session& s, std::uint32_t il, const float* q,
                               float* out, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream);
  static void ForwardLayerAttn(Session& s, std::uint32_t il, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream,
                               bool try_unified);
  static void ForwardLayerPost(Session& s, std::uint32_t il, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream,
                               TapSink* tap = nullptr);
  // Blocked-KV SWA pointer shift: advances the cache base past rows that
  // fell out of the window and rebases the position, keeping dense-causal
  // semantics for the caller (gemma4 SwaShiftedKV convention).
  static void SwaShiftedKV(Session& s, std::uint32_t il, std::uint32_t window,
                           std::uint32_t start_pos, hipStream_t stream,
                           const std::uint8_t*& k2, const std::uint8_t*& v2,
                           const std::uint32_t*& sp, std::uint32_t& rebased);
  static void ForwardFinish(Session& s, std::uint32_t n,
                            std::uint32_t start_pos, hipStream_t stream,
                            bool all_logits = false);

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

}  // namespace mbufo::models::glimmer

#endif  // MBUFO_MODELS_GLIMMER_ENGINE_HPP_
