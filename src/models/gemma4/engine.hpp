#ifndef MBUFO_MODELS_GEMMA4_ENGINE_HPP_
#include "src/models/gemma4/vision.hpp"
#define MBUFO_MODELS_GEMMA4_ENGINE_HPP_

#include <hip/hip_runtime.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/attention/flash_decode_kernel.hpp"
#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/speculative/draft_plan.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/sampling.hpp"
#include "src/models/gemma4/mtp.hpp"
#include "src/models/gemma4/weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::models::gemma4 {

/// Shared decode-attention kernel for this engine (blocked Split-K
/// ladder + F16 fallback). Declared here so the runner's
/// FlashDecodeKernel() override returns the exact object the decode
/// loop executes.
[[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
DecodeKernel();

struct ModelOptions {
  std::uint32_t max_context = 8192;
  std::uint32_t decode_concurrency = 1;
  // KV cache format: "f16" (default, legacy path) or "q8" (shared blocked
  // INT8 layout on SWA d == 256 layers; full d == 512 layers stay F16).
  std::string kv_cache_quant = "f16";
  // Explicit 4-bit key/value grid selection (preferred over process-global
  // MBUFO_KV_Q4 / MBUFO_KV_V4 env vars; nullopt keeps standalone env fallback).
  std::optional<bool> kv_key_4bit;
  std::optional<bool> kv_value_4bit;
  // Optional unified-vision projector (mmproj-*.gguf). Empty = text-only.
  std::string vision_model_path;
};

class Session;
class SessionSnapshot;
class GemmaMtpDraftBackend;
struct GemmaTargetVerify;

/// Minimal single-model runtime for Gemma 4 26B A4B on gfx1151. Weights
/// stream from the mapped GGUF file through the Flash-Next mmq GEMM kernels;
/// KV caches live in device memory per session.
class Model final : public std::enable_shared_from_this<Model>,
                  public core::engine::DeviceMemoryOwner {
public:
  struct Impl;
  ~Model();
  void ReleaseAllDeviceMemory() const override;
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  [[nodiscard]] static std::shared_ptr<Model> Load(
      const std::string& model_path, const ModelOptions& options,
      std::string* error_msg = nullptr);

  [[nodiscard]] std::unique_ptr<Session> CreateSession(
      std::string* error_msg = nullptr);

  [[nodiscard]] std::vector<std::int32_t> Tokenize(std::string_view text) const;
  [[nodiscard]] std::string Decode(std::span<const std::int32_t> tokens) const;
  [[nodiscard]] std::string TokenText(std::int32_t token) const;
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

  /// Whether the model's own chat template closes the generation prompt with
  /// the empty thought channel (`<|channel>thought\n<channel|>`) when thinking
  /// is off. The 12B and 26B-A4B templates do; the E2B / E4B templates end the
  /// prompt at `<|turn>model\n`, and adding the channel to those makes the
  /// model emit stray `<channel|>` markers and keep generating past its answer.
  [[nodiscard]] bool EmptyThoughtGenerationPrompt() const;

  [[nodiscard]] bool HasVision() const noexcept { return vision_ != nullptr; }
  [[nodiscard]] EncodedVision EncodeVision(const core::Image& image,
                                           std::string* error) const;
  [[nodiscard]] EncodedVision EncodeAudio(const std::vector<float>& samples16k,
                                          std::string* error) const;

private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  // tokenizer.ggml.suppress_tokens: never sampled (12B lists <image|> and
  // <audio|>, which otherwise appear mid-reply).
  std::vector<std::uint32_t> suppressed_tokens_;
  // Caller-owned arena for Session::DecodeBatch unified launches (§4.2:
  // allocated on first use, freed in ~Model).
  mutable void* mixed_scratch_{nullptr};
  mutable std::size_t mixed_scratch_bytes_{0};
  // Device allocations owned for the model lifetime (pre-dequantized /
  // pre-converted weight copies + mirrored uploads). Freed in ~Model so
  // eject actually returns UMA residency; previously these were cleared
  // without freeing and leaked ~100GiB across load/eject cycles.
  mutable std::vector<void*> device_allocations_;
  mutable speculative::PassCostCalibrator verify_costs_;
  // The MTP head its sessions share, and the file it came from.
  std::weak_ptr<MtpDrafter> mtp_;
  std::string mtp_path_;
  std::unique_ptr<Gemma4Vision> vision_;

  friend class Session;
};

/// One conversation's context. Sync feeds a prompt; Evaluate appends one
/// token; the logits of the last token are kept for sampling.
class Session final {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  /// Reprocesses the prompt; append-only growth over the previously synced
  /// prefix forwards only the delta (incremental prefix: O(n) instead of
  /// the v1 full O(n^2) replay). Anything else fully resyncs from 0.
  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr);
  /// Appends one token and runs one forward step.
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  /// Replace token embeddings at absolute positions with rows of
  /// dev_embeds (vision soft tokens) during subsequent forwards.
  void SetEmbedOverride(const float* dev_embeds,
                        std::span<const std::uint32_t> positions);
  void ClearEmbedOverride();
  // Drop all retained computation (length, ledger, KV origins, overrides)
  // so the next Sync reprocesses from position 0. Used when the serving
  // cache reuses this session for an unrelated prompt.
  void Invalidate();
  /// One decode step for a batch of sessions on the same model: per layer,
  /// every session runs QKV projection + KV store, one unified mixed-batch
  /// attention launch (mbufo::core::compute::mixed_batch) covers the batch,
  /// then every session runs wo + FFN. Full d=512 layers stay F16; blocked
  /// SWA layers ride the unified blocked dispatch. Sessions with MTP enabled
  /// are refused (use Evaluate instead). Returns false on validation
  /// failure; a per-layer unified refusal falls back to the legacy
  /// single-session core internally, so output matches serial Evaluate.
  [[nodiscard]] static bool DecodeBatch(std::span<Session*> sessions,
                                        std::span<const std::int32_t> tokens,
                                        std::string* error_msg = nullptr);
  /// DecodeBatch plus one more session's prefill chunk in the same layer
  /// pass. `chunk_prefix` is the chunk session's full prompt through the end
  /// of the chunk (Sync semantics); it must continue that session's synced
  /// prefix exactly at `chunk_offset` and add 1..MaxChunkTokens() tokens.
  /// Returns false with nothing mutated on any validation failure (the
  /// caller then runs Sync + DecodeBatch separately). Output equals Sync of
  /// the chunk followed by serial Evaluate of each lane (bit-identical; the
  /// lanes use the single-session attention cores, not the unified launch). MTP sessions refused.
  [[nodiscard]] static bool DecodeBatchWithChunk(
      std::span<Session*> sessions, std::span<const std::int32_t> tokens,
      Session* chunk_session, std::span<const std::int32_t> chunk_prefix,
      std::size_t chunk_offset, std::string* error_msg = nullptr);
  /// Largest prompt delta one Sync/Forward chunk (and so one mixed chunk)
  /// covers; honors GEMMA4_CHUNK.
  [[nodiscard]] static std::uint32_t MaxChunkTokens();
  /// Runs a forward over `tokens` starting at `start_pos`.
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos,
                             std::string* error_msg = nullptr,
                             bool all_logits = false);
  /// Attaches a Gemma 4 MTP draft head (speculative decoding for Evaluate).
  [[nodiscard]] bool EnableMtp(const std::string& drafts_path,
                               std::string* error_msg = nullptr);
  [[nodiscard]] bool MtpEnabled() const noexcept;
  /// One speculative round: drafts up to `n_draft` tokens after `last_token`,
  /// verifies them with the target in a single batched forward, keeps the
  /// longest matching prefix plus the target's correction token, rolls the KV
  /// back, and appends the accepted tokens to `out`.
  [[nodiscard]] bool SpeculativeRound(std::int32_t last_token,
                                      std::uint32_t n_draft,
                                      std::vector<std::int32_t>* out,
                                      std::string* error_msg = nullptr);
  /// One session of a joint pass: its next token and the drafts after it.
  struct JointLane {
    Session* session{nullptr};
    std::int32_t token{0};
    std::uint32_t max_drafts{0};
    std::vector<std::int32_t> drafts;  ///< DraftBatch
    std::vector<std::int32_t> best;    ///< VerifyBatch: argmax after each row
    std::uint32_t row{0};              ///< first of its rows in the pass
    std::uint32_t accepted{0};         ///< caller, before CommitBatch

    [[nodiscard]] std::uint32_t Rows() const noexcept {
      return 1U + static_cast<std::uint32_t>(drafts.size());
    }
  };
  /// Most drafts of one session in a joint pass.
  static constexpr std::uint32_t kMaxLaneDrafts = 7;
  /// Rows (tokens and drafts of all sessions) one joint pass takes.
  [[nodiscard]] std::uint32_t JointRows() const;
  /// Drafts for every lane with max_drafts > 0, all lanes in each step of the
  /// MTP head, and keeps the drafts worth verifying: those most likely to be
  /// accepted, by the head's own probabilities.
  [[nodiscard]] static bool DraftBatch(std::span<JointLane> lanes,
                                       std::string* error_msg = nullptr);
  /// Runs every lane's token and drafts in one pass that reads each weight
  /// once. The sessions stay where they were until CommitBatch; a failure
  /// leaves them invalid.
  [[nodiscard]] static bool VerifyBatch(std::span<JointLane> lanes,
                                        std::string* error_msg = nullptr);
  /// The logits after `draft` accepted drafts of a verified lane.
  [[nodiscard]] static bool JointLogits(std::span<const JointLane> lanes,
                                        std::size_t lane, std::size_t draft,
                                        std::span<float> out);
  /// Keeps each lane's token and `accepted` drafts, as if evaluated alone.
  [[nodiscard]] static bool CommitBatch(std::span<const JointLane> lanes);
  /// Resolves the anchor token for an MTP round (pending correction or a
  /// fresh greedy sample) and snapshots its target hidden state, mirroring
  /// the preamble of SpeculativeRound. Used by the unified draft backend.
  [[nodiscard]] std::int32_t ResolveDraftAnchor() const;
  [[nodiscard]] std::span<const float> Logits() const noexcept;
  [[nodiscard]] const std::vector<sampling::TokenLogprobs>&
  LastRoundLogprobs() const noexcept;
  void SetRoundLogprobs(std::optional<std::uint32_t> count);
  [[nodiscard]] std::uint32_t Length() const noexcept;
  [[nodiscard]] std::int32_t SampleGreedy() const;

  /// Snapshot of the computed state: header + per-layer KV layout + synced-token ledger + last logits row + KV rows
  /// [0, Length()) of every layer that owns a cache (F16 planes or blocked rows, copied as stored), plus the last
  /// final-norm hidden row the MTP draft head consumes. Works with an MTP head attached; not available (0 bytes)
  /// mid speculative round (a pending correction token) or with nothing computed.
  /// Token multiple a snapshot should sit on for an exact continuation: MaxChunkTokens() when a 4-bit KV grid
  /// (MBUFO_KV_Q4 / MBUFO_KV_V4) is active, because those grids are sensitive to the prefill chunk shape and a
  /// continuation from a non-grid offset then differs from a cold Sync; 1 (any position) otherwise.
  [[nodiscard]] std::uint32_t SnapshotGrid() const noexcept;
  [[nodiscard]] std::size_t SnapshotPayloadBytes() const noexcept;
  [[nodiscard]] bool WriteSnapshot(std::span<std::uint8_t> destination, std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreFromPayload(std::span<const std::uint8_t> payload, std::string* error_msg = nullptr);
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot, std::string* error_msg = nullptr);

private:
  Session(std::shared_ptr<Model> model);

  std::shared_ptr<Model> model_;
  struct Impl;
  std::unique_ptr<Impl> impl_;

  [[nodiscard]] static bool DecodeBatchImpl(
      std::span<Session*> sessions, std::span<const std::int32_t> tokens,
      Session* chunk, std::span<const std::int32_t> chunk_prefix,
      std::size_t chunk_offset, std::string* error_msg);
  // Single-layer phases factored out of Forward so DecodeBatch can run them
  // batch-wide with one unified attention launch in the middle.
  /// Per-layer inputs of the E-models (no-op when the model has no per-layer embeddings).
  static void BuildPle(Session& s, std::uint32_t n, hipStream_t stream,
                         bool media_chunk = false);
  static void ForwardLayerPre(Session& s, std::uint32_t il, std::uint32_t n,
                              std::uint32_t start_pos, hipStream_t stream);
  static void ProjectQkv(Session& s, std::uint32_t il, std::uint32_t n,
                         hipStream_t stream);
  static void StoreQkv(Session& s, std::uint32_t il, std::uint32_t n,
                       std::uint32_t start_pos, float* q, float* k, float* v,
                       hipStream_t stream);
  static void AttendRows(Session& s, std::uint32_t il, std::uint32_t n,
                         std::uint32_t start_pos, const float* q, float* out,
                         hipStream_t stream);
  /// The KV caches the MTP head reads for a session of `length` tokens.
  [[nodiscard]] bool DraftSource(std::uint32_t length,
                                 MtpDrafter::Target* target,
                                 MtpDrafter::Lane* lane,
                                 std::string* error_msg);
  static void ForwardLayerAttn(Session& s, std::uint32_t il, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream);
  static void ForwardLayerPost(Session& s, std::uint32_t il, std::uint32_t n,
                               std::uint32_t start_pos, hipStream_t stream);
  static void ForwardFinish(Session& s, std::uint32_t n,
                            std::uint32_t start_pos, bool all_logits,
                            hipStream_t stream);
  // SWA pointer-shift/rebase shared by the legacy core and DecodeBatch:
  // dense-causal (k2, v2, sp, rebased) for keys [0, rebased + n).
  static void SwaShiftedKV(Session& s, std::uint32_t kv_layer,
                            std::uint32_t window, std::uint32_t start_pos,
                            hipStream_t stream, const std::uint8_t*& k2,
                            const std::uint8_t*& v2, const std::uint32_t*& sp,
                            std::uint32_t& rebased);

  friend class Model;
  friend class GemmaMtpDraftBackend;
  friend struct GemmaTargetVerify;

  /// Commits a verified round: assigns [cur, accepted drafts], moves the KV
  /// length, and stages the correction token. Moved verbatim out of
  /// SpeculativeRound (the accept comparison itself stays in the round).
  [[nodiscard]] bool CommitMtpRound(const std::vector<std::int32_t>& vtoks,
                                    const std::int32_t* vbest,
                                    std::uint32_t accepted,
                                    std::uint32_t old_length,
                                    std::vector<std::int32_t>* out);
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

}  // namespace mbufo::models::gemma4

#endif  // MBUFO_MODELS_GEMMA4_ENGINE_HPP_
