#ifndef MBUFO_MODELS_INKLING_ENGINE_HPP_
#define MBUFO_MODELS_INKLING_ENGINE_HPP_

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/compute/attention/flash_decode_kernel.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/engine/device_memory_owner.hpp"
#include "src/core/engine/engine_batch.hpp"
#include "src/core/engine/fusion_contract.hpp"
#include "src/core/gguf_reader.hpp"
#include "src/core/image.hpp"
#include "src/core/sampling.hpp"
#include "src/core/speculative/draft_plan.hpp"
#include "src/models/inkling/dspark.hpp"
#include "src/models/inkling/vision.hpp"
#include "src/models/inkling/weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

namespace mbufo::hip {
class PinnedCopier;
}

namespace mbufo::models::inkling {

/// Shared decode-attention kernel for this engine (F16/Q8 split-K
/// decode variants). Declared here so the runner's FlashDecodeKernel()
/// override returns the exact object the decode loop executes.
[[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
DecodeKernel();

struct ModelOptions {
  std::uint32_t max_context = 32768;
  std::string kv_cache_quant = "f16";
  // True when kv_cache_quant was explicitly supplied (CLI flag / /admin
  // field) rather than a mapped default. Lets the session tell "default
  // q8" apart from an explicit q4-family request that arrived as "q8".
  bool kv_cache_quant_supplied = false;
  // Explicit 4-bit key/value grid selection (replaces process-global
  // MBUFO_KV_Q4/MBUFO_KV_V4 propagation from ResolveArchKv; nullopt keeps
  // standalone env fallback).
  std::optional<bool> kv_key_4bit;
  std::optional<bool> kv_value_4bit;
  std::string vision_model_path;
  std::string dspark_model_path;
  // Execution target selected by Admin/CLI ("gpu" or "fusion").
  std::string device_target = "gpu";
};

class Session;

/// HIP runtime for `inkling2` GGUF models (Inkling-2-Mini: 128 experts top-8,
/// loop-core message passing, NVFP4 experts converted to Q8_0 once at load).
/// Forward covers the full v2 schedule (sliding + global layers, static and
/// dynamic sconv, per-token sinks, rel-bias gather, sigmoid top-8 MoE with the
/// fused situ activation, 3-pass loop with message gates) through shared core
/// GEMM/SoftCap/Argmax launchers; only the genuinely model-unique elementwise
/// kernels live in src/models/inkling/kernels/.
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
  [[nodiscard]] const std::string& KvCacheQuant() const noexcept {
    return options_.kv_cache_quant;
  }
  [[nodiscard]] bool KvCacheQuantSupplied() const noexcept {
    return options_.kv_cache_quant_supplied;
  }
  [[nodiscard]] std::optional<bool> KvKey4Bit() const noexcept {
    return options_.kv_key_4bit;
  }
  [[nodiscard]] std::optional<bool> KvValue4Bit() const noexcept {
    return options_.kv_value_4bit;
  }
  [[nodiscard]] std::string ModelName() const;
  [[nodiscard]] const ModelWeights& weights() const noexcept {
    return *weights_;
  }
  [[nodiscard]] const tokenization::QwenTokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] const std::string& ModelPath() const noexcept { return model_path_; }
  [[nodiscard]] std::optional<std::string_view> GgufChatTemplate() const {
    if (reader_ == nullptr) return std::nullopt;
    return reader_->GetMetadataString("tokenizer.chat_template");
  }
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  [[nodiscard]] bool fusion_active() const noexcept {
    return fusion_ != nullptr;
  }
  [[nodiscard]] std::uint32_t fusion_min_tokens() const noexcept {
    return fusion_min_tokens_;
  }
  [[nodiscard]] bool HasVision() const noexcept { return vision_ != nullptr; }
  [[nodiscard]] bool HasDspark() const noexcept { return dspark_ != nullptr; }
  /// Chunks that advance together in a fusion prefill (Session::ChunkGroup),
  /// each with its own layer and expert scratch.
  static constexpr std::uint32_t kGroupChunks = 2;
  /// Most tokens one prefill step takes (Session::PrefillStep).
  [[nodiscard]] std::uint32_t MaxPrefillStep() const noexcept;
  [[nodiscard]] std::uint32_t MaxDraftTokens() const noexcept {
    return dspark_ ? dspark_->MaxDraft() : 0;
  }
  [[nodiscard]] bool EncodeImage(const core::Image& image,
                                 std::vector<float>* out,
                                 std::string* error_msg) const {
    if (vision_ == nullptr) {
      if (error_msg != nullptr) *error_msg = "inkling: vision not loaded";
      return false;
    }
    return vision_->Encode(image, out, error_msg);
  }

  struct RegisteredRegion {
    const void* host_data{nullptr};
    void* device_data{nullptr};
    void* host_copy{nullptr};
    std::size_t size{0};
    // True when host_copy is a heap buffer owned elsewhere (converted_f16_):
    // hipHostUnregister on teardown, but never munmap.
    bool heap_backed{false};
  };

 private:
  Model() = default;

  ModelOptions options_;
  std::string model_path_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  // Load-time transposed F32 copies (rel_bias, stored [1024,16]-major
  // in GGUF, bit-exact vs the HF [16,1024] transpose); same heap-region
  // mechanism as converted_f16_.
  std::vector<std::vector<float>> converted_f32_;
  // Load-time converted F16 copies (Q8_0/BF16 dense sources);
  // TensorRef::data points into these buffers, which outlive the reader
  // mapping. (NVFP4 experts go to converted_q80_ instead, below.)
  std::vector<std::vector<std::uint16_t>> converted_f16_;
  // Load-time converted Q8_0 copies (NVFP4 experts, blk.0-19): dequant
  // NVFP4->F32 with per-expert scale, then core stock QuantizeQ8_0. The MoE
  // consume side is type-driven (QuantGemmPrefill/GemvBatched on
  // TensorRef::type), so these ride the same Q8 path as blk.20-23 experts.
  std::vector<std::vector<std::uint8_t>> converted_q80_;
  mutable std::vector<RegisteredRegion> registered_regions_;
  std::unique_ptr<VisionEncoder> vision_;
  std::unique_ptr<DsparkModel> dspark_;
  std::unique_ptr<core::engine::IFusionPrefillBackend> fusion_;
  std::uint32_t fusion_min_tokens_{1024};
  // Second set of forward scratch for paired prefill chunks (see
  // Session::ForwardPair). Set when the NPU serves experts.
  std::vector<std::unique_ptr<Session>> prefill_lanes_;
  // Shared by every session's joint speculative rounds; allocated by the
  // first one.
  struct JointScratch {
    std::unique_ptr<DsparkBatch> drafter;  // null: lanes draft one at a time
    float* logits{nullptr};                // [DsparkBatch::kMaxRows, vocab]
    std::int32_t* argmax{nullptr};
    void* argmax_scratch{nullptr};
  };
  JointScratch joint_;
  [[nodiscard]] bool EnsureJointScratch(std::uint32_t vocab_rows,
                                        std::string* error_msg);
  mutable std::vector<void*> device_allocations_;

  friend class Session;
};

/// Which image fills the placeholder rows at `offset`.
struct ImageMark {
  std::uint32_t offset{0};
  std::vector<std::uint8_t> identity;
  bool operator==(const ImageMark&) const = default;
};

struct SessionSnapshot {
  std::uint32_t pos{0};
  std::vector<ImageMark> images;
  std::uint32_t sconv_slot{0};
  std::vector<std::int32_t> history;
  std::vector<float> host_logits;
  struct Plane {
    std::vector<std::uint8_t> k;
    std::vector<std::uint8_t> v;
  };
  std::vector<Plane> planes;
  struct SconvLayer {
    std::vector<float> k;
    std::vector<float> v;
    std::vector<float> pa;
    std::vector<float> pm;
  };
  std::vector<SconvLayer> sconv;
  float dspark_adapt_ema{0.50F};
  std::uint32_t dspark_adapt_cooldown{0U};
  bool has_dspark{false};
  DsparkSession::Snapshot dspark;

  [[nodiscard]] std::size_t PayloadBytes() const noexcept {
    std::size_t total = history.size() * sizeof(std::int32_t) +
                        host_logits.size() * sizeof(float);
    for (const auto& p : planes) {
      total += p.k.size() + p.v.size();
    }
    for (const auto& l : sconv) {
      total += (l.k.size() + l.v.size() + l.pa.size() + l.pm.size()) *
               sizeof(float);
    }
    if (has_dspark) total += dspark.PayloadBytes();
    return total;
  }
};

/// Buffers whose contents live within one layer visit. Each chunk of a prefill
/// group has a set.
struct LayerScratch {
  float* d_normed_{nullptr};  // [chunk, h]
  float* d_fuse_a_{nullptr};  // [chunk, h] (fused stream staging)
  float* d_fuse_b_{nullptr};  // [chunk, h]
  float* d_fuse_c_{nullptr};  // [chunk, h]
  float* d_q_{nullptr};       // [chunk, qdim]
  float* d_k_{nullptr};       // [chunk, kvdim]
  float* d_v_{nullptr};       // [chunk, kvdim]
  float* d_rel_{nullptr};     // [chunk, heads*16]
  float* d_sink_{nullptr};    // [chunk, heads]
  float* d_gate_{nullptr};    // [chunk, qdim] (o-gate logits)
  float* d_attn_out_{nullptr};
  float* d_attn_splitk_{nullptr};  // [chunk, qdim]
  float* d_proj_out_{nullptr};     // [chunk, h]
  float* d_conv_delta_{nullptr};   // [chunk, 32] (dynamic sconv weight proj)
  float* d_tau_{nullptr};          // [chunk] host-filled LogScale taus
  __half* d_x16_{nullptr};         // [chunk, max(h, qdim, fused)]
  __half* d_wdq_{nullptr};         // dequant scratch (max m*k)
  void* d_preq_{nullptr};          // GemvDecode prequant scratch
  std::size_t preq_bytes_{0};
  std::size_t wdq_elems_{0};
  float* d_moe_out_{nullptr};  // [expert rows (>= chunk), h]
  float* d_pair_{nullptr};     // [chunk, 2h]
  float* d_g64_{nullptr};      // [chunk, 64]
  float* d_fg_{nullptr};       // [chunk, h]
  float* d_mg_{nullptr};       // [chunk, h]
  float* d_msg_{nullptr};      // [chunk, h] loop message: query stream
  float* d_kvmsg_{nullptr};    // [chunk, h] loop message: key stream
  float* d_msgv_{nullptr};     // [chunk, h] loop message: value stream
  float* d_msgm_{nullptr};     // [chunk, h] loop message: mlp stream
  std::uint8_t* d_linear_k_{nullptr};
  std::uint8_t* d_linear_v_{nullptr};
};

/// Buffers of one expert batch: its rows, their routing and the outputs.
struct ExpertScratch {
  float* d_router_logits_{nullptr};  // [chunk, experts]
  std::int32_t* d_exp_ids_{nullptr};     // [chunk * topk]
  float* d_exp_weights_{nullptr};        // [chunk * topk]
  // MoE per-expert staging (max one chunk of rows per expert).
  __half* d_expert_in16_{nullptr};  // [expert rows, h]
  float* d_expert_gu_{nullptr};     // [chunk, fused]
  float* d_expert_act_{nullptr};    // [chunk, ff]
  __half* d_expert_act16_{nullptr}; // [chunk, ff]
  float* d_expert_down_{nullptr};   // [chunk, h]
  // Trellis activation staging: rotated+int8-quantized vectors and one
  // scale per 576-weight tile. Sized for [slots, hidden] worst case.
  std::int8_t* d_trellis_q_{nullptr};
  float* d_trellis_scale_{nullptr};
  float* d_trellis_part_{nullptr};  // [slots<=64, tiles<=4, rows] split partials
  std::uint32_t* d_moe_counts_{nullptr};
  std::int32_t* d_moe_pad_bounds_{nullptr};
  std::int32_t* d_moe_cursors_{nullptr};
  std::int32_t* d_moe_rows_token_{nullptr};
  std::int32_t* d_moe_rows_slot_{nullptr};
  std::int32_t* d_moe_tiles_{nullptr};
  std::uint32_t* d_moe_n_tiles_{nullptr};
  std::size_t moe_tile_cap_{0};
};

class Session final : private LayerScratch, private ExpertScratch {
public:
  ~Session();
  Session(const Session&) = delete;
  Session& operator=(const Session&) = delete;

  struct ImageInjection {
    std::uint32_t offset{0};
    std::vector<float> embeds;
    std::vector<std::uint8_t> identity;
  };
  void SetImageInjections(std::vector<ImageInjection> imgs) {
    image_injections_ = std::move(imgs);
  }

  [[nodiscard]] bool Sync(std::span<const std::int32_t> prompt,
                          std::string* error_msg = nullptr);
  [[nodiscard]] bool Evaluate(std::int32_t token,
                              std::string* error_msg = nullptr);
  [[nodiscard]] bool Forward(std::span<const std::int32_t> tokens,
                             std::uint32_t start_pos,
                             std::string* error_msg = nullptr);
  /// How many of the `remaining` prompt tokens one Forward call should take:
  /// one chunk, or two where chunks run in pairs.
  [[nodiscard]] std::uint32_t PrefillStep(std::uint32_t remaining) const;
  [[nodiscard]] std::span<const float> Logits() const noexcept;
  [[nodiscard]] std::uint32_t Length() const noexcept;
  /// Advance several decode lanes by one token each and optionally extend
  /// `chunk` to `prefix`. All rows share one forward pass, so every weight is
  /// read once; attention, KV and conv state stay per session. Returns kRefused
  /// when a precondition failed before any state moved.
  [[nodiscard]] static core::engine::BatchExecStatus AdvanceBatchWithChunk(
      std::span<Session* const> lanes, std::span<const std::int32_t> tokens,
      Session* chunk, std::span<const std::int32_t> prefix,
      std::string* error_msg = nullptr);
  /// One lane of a joint speculative round.
  struct JointRound {
    Session* session{nullptr};
    /// Proposals allowed this round. 0 advances the lane by `token` alone.
    std::uint32_t max_draft{0};
    std::int32_t token{0};
    /// Draws every row of a drafting lane; null takes the argmax.
    sampling::SamplerState* sampler{nullptr};
    std::span<const std::int32_t> boundary;
    /// Committed tokens.
    std::vector<std::int32_t> out;
  };
  // Probability that a lane's first k + 1 proposals are all accepted.
  using DraftChain = std::array<float, DsparkModel::kMaxDraft>;
  static constexpr std::size_t kMaxJointRounds = DsparkBatch::kMaxLanes;
  /// Runs one round for up to kMaxJointRounds sessions: every lane drafts in
  /// one pass, and one target pass verifies the proposals worth a row. A lone
  /// session needs a drafter that reports confidence. Returns kRefused when a
  /// precondition failed before any state moved.
  [[nodiscard]] static core::engine::BatchExecStatus SpeculativeRoundBatch(
      std::span<JointRound> rounds, std::string* error_msg = nullptr);
  [[nodiscard]] std::int32_t SampleGreedy();
  /// `boundary` lists tokens after which a round must not commit further
  /// tokens (the caller steers generation at them, e.g. message ends): the
  /// accepted block is cut right after the first one and the state rolled back.
  [[nodiscard]] bool SpeculativeRound(std::uint32_t n_draft,
                                      std::vector<std::int32_t>* out_tokens,
                                      std::string* error_msg = nullptr,
                                      std::span<const std::int32_t> boundary = {});
  [[nodiscard]] std::span<const std::int32_t> History() const noexcept {
    return history_;
  }
  /// Prompt-frontier checkpoint. When a prompt prefill completes the session
  /// snapshots the only state that cannot be re-derived by truncating the
  /// token history: the SWA ring planes (rows get overwritten by generation),
  /// the rolling short-conv states and the frontier logits. The next request
  /// that shares the whole prompt rewinds to it (RewindToFrontier) instead of
  /// re-prefilling, so an agent turn only prefills its new suffix.
  [[nodiscard]] bool MarkFrontier(std::string* error_msg = nullptr);
  [[nodiscard]] bool RewindToFrontier(std::string* error_msg = nullptr);
  [[nodiscard]] bool FrontierActive() const noexcept { return frontier_active_; }
  /// Position at which this session's state can be reused: the frontier while
  /// generated tokens extend beyond it, the full length otherwise.
  [[nodiscard]] std::size_t SnapshotBytes(std::uint32_t pos) const noexcept;
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(
      std::uint32_t pos, std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snap,
                                     std::string* error_msg = nullptr);
  [[nodiscard]] std::uint32_t CheckpointLength() const noexcept {
    return frontier_active_ ? frontier_len_
                            : static_cast<std::uint32_t>(history_.size());
  }
  /// Number of tokens the drafter proposed in the last speculative round
  /// (0 when the adaptive controller chose a plain decode step).
  [[nodiscard]] std::uint32_t LastDraftCount() const noexcept {
    return last_draft_n_;
  }
  /// Per-token logprobs collected by the last speculative round (empty when
  /// logprobs were not requested). Row i is the target distribution that
  /// produced out_tokens[i].
  [[nodiscard]] const std::vector<sampling::TokenLogprobs>&
  LastRoundLogprobs() const noexcept {
    return last_round_logprobs_;
  }
  /// Sampled (temperature / top-k / top-p / penalties) speculative round.
  /// The drafter proposes a deterministic block (q = one-hot), each proposal
  /// d is accepted with probability p_target(d) and a rejection draws the
  /// replacement from the residual (p without d), which is deferred into
  /// `sampler` so the next round starts from it: the emitted stream follows
  /// the target's sampling distribution exactly. `sampler` is the tentative
  /// working copy; it accepts every committed token of the round.
  [[nodiscard]] bool SpeculativeRoundSampled(
      std::uint32_t n_draft, sampling::SamplerState& sampler,
      std::vector<std::int32_t>* out_tokens, std::string* error_msg = nullptr,
      std::span<const std::int32_t> boundary = {});

 private:
  explicit Session(std::shared_ptr<Model> model);
  [[nodiscard]] bool Init(std::string* error_msg);
  // Stream and forward scratch only: a lane that advances other sessions.
  enum class ScratchRole : std::uint8_t {
    kSession,  // everything
    kLane,     // everything a chunk needs: no logits
  };
  [[nodiscard]] bool InitScratch(ScratchRole role, std::string* error_msg);
  [[nodiscard]] std::size_t ScratchBytes() const noexcept;
  [[nodiscard]] bool AllocDraftTaps(std::string* error_msg);
  // Consecutive chunks that advance together, each from its own host thread, on
  // one stream: work queued later sees what was queued before. A layer visit
  // marks the points the next chunk depends on; a chunk reads KV rows and conv
  // states only after the one before it wrote them. Each chunk has its own
  // expert batch, so the NPU serves one chunk's experts while the GPU computes
  // the other's attention.
  struct ChunkGroup {
    enum Stage : std::uint32_t {
      kKvStored,   // attention launched, KV rows and conv state written
      kAttnAdded,  // attention output drained, post-attention conv state
                   // written
      kMoeAdded,   // post-expert conv state written
      kStages,
    };
    ChunkGroup(Session* session, std::uint32_t chunks, std::uint32_t rows,
               std::uint32_t visits)
        : owner(session),
          count(chunks),
          chunk_rows(rows),
          marks(static_cast<std::size_t>(visits) * chunks * kStages, 0) {}
    void Fail();
    Session* owner;  // whose state the chunks advance
    std::uint32_t count;
    std::uint32_t chunk_rows;  // rows of every chunk but the last
    std::mutex mu;
    std::condition_variable changed;
    std::vector<char> marks;    // [visit][chunk][stage], set once queued
    std::uint32_t captured{0};  // chunks whose rows the drafter has
    bool failed{false};
  };
  struct ChunkOrder {
    ChunkGroup* group{nullptr};
    std::uint32_t index{0};
    std::uint32_t visit{0};
    // The only chunk whose logits matter.
    [[nodiscard]] bool Last() const noexcept {
      return index + 1U == group->count;
    }
  };
  ChunkOrder* order_{nullptr};  // set while a group runs
  // Marks a stage of the current visit as queued; waits for one of `chunk`'s.
  void MarkStage(ChunkGroup::Stage stage);
  [[nodiscard]] bool AwaitStage(ChunkGroup::Stage stage, std::uint32_t chunk);
  // Waits for a stage of the chunk `back` places earlier, if there is one.
  [[nodiscard]] bool AwaitEarlier(ChunkGroup::Stage stage, std::uint32_t back);
  // Runs `tokens` as a group: the GPU works on one chunk while the NPU serves
  // the other.
  [[nodiscard]] bool ForwardGroup(std::span<const std::int32_t> tokens,
                                  std::uint32_t start_pos,
                                  std::string* error_msg);
  [[nodiscard]] bool GroupsChunks(std::uint32_t tokens) const noexcept;
  [[nodiscard]] bool CaptureDraftContext(const Session& from,
                                         std::uint32_t start_pos,
                                         std::uint32_t n,
                                         std::string* error_msg);
  // One prefill/decode chunk; layers 0-5 run once, loop-core layers 6-17 run
  // three passes with message fusion on passes 2/3, layers 18-23 run once.
  [[nodiscard]] bool ForwardChunk(std::span<const std::int32_t> tokens,
                                  std::uint32_t start_pos,
                                  std::string* error_msg,
                                  bool all_logits = false);
  [[nodiscard]] bool ForwardWithAllLogits(
      std::span<const std::int32_t> tokens, std::uint32_t start_pos,
      std::vector<std::int32_t>* out_argmax, std::string* error_msg);
  // A verify pass writes its rows over the oldest rows of the full KV rings.
  // Those come back into the window when proposals are rejected, so a round
  // keeps them; RestoreSconvPrefix puts back the ones it did not commit.
  [[nodiscard]] bool KeepRingRows(std::uint32_t pos, std::uint32_t n,
                                  hipStream_t stream, std::string* error_msg);
  [[nodiscard]] bool CopyRingRows(std::uint32_t first, std::uint32_t last,
                                  bool restore, hipStream_t stream,
                                  std::string* error_msg);
  [[nodiscard]] bool RestoreSconvPrefix(std::uint32_t prefix_idx,
                                        std::string* error_msg);
  bool save_sconv_prefixes_{false};
  // Rows [row, row + n) of a forward pass, belonging to one session and
  // starting at its position `pos`.
  struct Segment {
    Session* session;
    std::uint32_t row;
    std::uint32_t n;
    std::uint32_t pos;
  };
  static constexpr std::uint32_t kMaxSegments = 17;  // 16 lanes + one chunk
  std::vector<Segment> segs_;
  bool joint_{false};  // segs_ covers several sessions; this one leads
  bool joint_all_logits_{false};  // logits of every row, not the last ones
  [[nodiscard]] static bool AdvanceJoint(
      std::span<Session* const> lanes, std::span<const std::int32_t> tokens,
      Session* chunk, std::span<const std::int32_t> chunk_tokens,
      std::string* error_msg);
  [[nodiscard]] bool JointLogits(std::string* error_msg);
  [[nodiscard]] bool FinishJoint(std::string* error_msg);
  // Stores one segment's K/V rows and attends over its session's cache.
  [[nodiscard]] bool AttendSegment(
      const Segment& seg, const LayerWeights& lw, std::uint32_t kv_plane,
      std::uint32_t window, std::chrono::steady_clock::time_point& prof_lt,
      std::string* error_msg);
  // Single physical layer on [n, hidden] hidden (in/out same buffer OK).
  // msg_q/k/v/m are per-token [n, hidden] loop messages for this layer
  // (nullptr on pass 1 / non-loop layers); snap_bank/snap_count track
  // boundary snapshots for res-attention.
  [[nodiscard]] bool ForwardLayer(std::uint32_t layer, float* hidden,
                                std::uint32_t n, std::uint32_t start_pos,
                                const float* msg_q, const float* msg_k,
                                const float* msg_v, const float* msg_m,
                                float* snap_bank, std::uint32_t snap_stride,
                                std::uint32_t* snap_count,
                                std::string* error_msg);
  // Split-layer state carried from ForwardLayerFront to ForwardLayerBack.
  struct LayerSplitCtx {
    bool split_qkv_mix{false};
    bool wide{false};
    bool projected{true};
    bool qin_prequantized{false};
    bool qin_f16_ready{false};
    bool multi_gate_rel_done{false};
    const float* q_in{nullptr};
    std::chrono::steady_clock::time_point prof_lt{};
    // Deferred NPU slice jobs submitted during the front half (bank mode).
    core::compute::gemm::SliceBankCtx bank;
    bool gate_projected{false};    // bank mode: gate slice submitted in front
    bool fusion_qkvg_done{false};  // fusion mode: qkv+gate ran on NPU
    bool fusion_rel_sink_done{
        false};  // fusion mode: rel+sink overlapped w/ qkvg
  };
  bool ForwardLayerFront(std::uint32_t layer, float* hidden, std::uint32_t n,
                         std::uint32_t start_pos, const float* msg_q,
                         const float* msg_k, const float* msg_v,
                         const float* msg_m, float* snap_bank,
                         std::uint32_t snap_stride, std::uint32_t* snap_count,
                         LayerSplitCtx& ctx, std::string* error_msg);
  bool ForwardLayerBack(std::uint32_t layer, float* hidden, std::uint32_t n,
                        std::uint32_t start_pos, const float* msg_q,
                        const float* msg_k, const float* msg_v,
                        const float* msg_m, float* snap_bank,
                        std::uint32_t snap_stride, std::uint32_t* snap_count,
                        LayerSplitCtx& ctx, std::string* error_msg);

  // MoE block (shared by the FFN path): router + per-expert dense GEMMs +
  // situ activation + weighted scatter-add. Reads ffn_in [n, hidden], writes
  // moe_out [n, hidden].
  [[nodiscard]] bool ForwardMoe(const LayerWeights& lw, const float* ffn_in,
                                const __half* ffn_in16, float* moe_out,
                                std::uint32_t n, std::uint32_t layer,
                                std::string* error_msg);
  // Trellis-packed expert path (Neutrino-2): router ids/weights are
  // already in d_exp_ids_/d_exp_weights_; activations are rotated +
  // int8-quantized per tile by the core trellis launcher and experts are
  // decoded on the fly. Decode (n<=8) uses the slots kernel; wider
  // batches use the grouped per-expert kernel.
  [[nodiscard]] bool ForwardMoeTrellis(const LayerWeights& lw,
                                       const float* ffn_in,
                                       const __half* ffn_in16, float* moe_out,
                                       std::uint32_t n, std::uint32_t layer,
                                       std::string* error_msg);
  // Gated stream fusion into `out` (loop layers, passes 2/3).
  // Whether a layer's bank mixes, loop messages and fused streams are F16 rows.
  // The residual stream and the snapshot bank stay F32.
  [[nodiscard]] bool HalfMixes(std::uint32_t layer, std::uint32_t n) const;
  [[nodiscard]] bool FuseHidden(const float* h, const float* msg,
                                const LoopTensors& lt, float* out,
                                std::uint32_t n, bool half,
                                std::string* error_msg);
  // Zero the rolling sconv states and snapshot counters (chunk at position 0).
  void ResetStreamState();

  std::shared_ptr<Model> model_;
  hipStream_t stream_{nullptr};

  static constexpr std::uint32_t kChunk = 2048;
  std::uint32_t max_snaps_{12};  // bank slots; one more than are pushed
  static constexpr std::uint32_t kTopK = 8;
  // Below this the routed buckets are too small to keep the NPU busy.
  static constexpr std::uint32_t kExpertOffloadMinTokens = 512;

  std::vector<float> host_logits_;
  std::vector<float> host_all_logits_;
  // Adaptive draft length (see ChooseDraftLen): decayed accepted-token and
  // rejection counts give the per-position acceptance MLE p = A / (A + R).
  // The prior is high enough that a reply starts by drafting.
  static constexpr double kDraftPriorAccepted = 3.0;
  static constexpr double kDraftPriorRejected = 1.0;
  double dspark_acc_sum_{kDraftPriorAccepted};
  double dspark_rej_sum_{kDraftPriorRejected};
  std::uint32_t dspark_plain_streak_{0};
  // Censored per-step acceptance and drafter calibration for joint rounds.
  speculative::MeasuredAcceptModel joint_accept_{0.85, 0.65, 2.0};
  // Rounds without a draft before proposals are looked at again; doubles while
  // none is worth a row.
  static constexpr std::uint32_t kMinProbe = 4;
  static constexpr std::uint32_t kMaxProbe = 8;
  std::uint32_t joint_probe_every_{kMinProbe};
  std::uint32_t last_draft_n_{0};
  std::vector<sampling::TokenLogprobs> last_round_logprobs_;
  std::optional<std::uint32_t> greedy_logprobs_;
public:
  /// Forgets the acceptance history; called when a new reply starts.
  void ResetDraftStats() noexcept {
    dspark_acc_sum_ = kDraftPriorAccepted;
    dspark_rej_sum_ = kDraftPriorRejected;
    dspark_plain_streak_ = 0;
    joint_accept_.Reset();
    joint_probe_every_ = kMinProbe;
  }
  void SetGreedyLogprobs(std::optional<std::uint32_t> count) {
    greedy_logprobs_ = count;
  }
private:
  [[nodiscard]] std::uint32_t ChooseDraftLen(std::uint32_t max_n);
  void UpdateDraftStats(std::uint32_t n_draft, std::uint32_t accepted);
  // Verify lengths with the most expected tokens per unit of time. `limits`
  // holds each lane's cap. `drafted` lanes already paid for their proposals;
  // 0 charges each chosen lane for drafting. `eagle` selects Eagle3's costs.
  static void PlanJointDrafts(bool eagle, std::span<const DraftChain> chains,
                              std::span<const std::uint32_t> limits,
                              std::size_t drafted,
                              std::span<std::uint32_t> drafts);
  // Drops the padding rows at the end of the vocabulary from `rows` rows.
  [[nodiscard]] bool MaskPadding(float* logits, std::size_t rows,
                                 std::string* error_msg);
  // Accepts a prefix of `drafts` against the verify rows (host logits, one
  // vocabulary per row) and returns its length. Updates the acceptance history
  // and the round's logprobs.
  [[nodiscard]] std::uint32_t VerifySampled(
      const float* rows, std::int32_t t0, std::span<const std::int32_t> drafts,
      sampling::SamplerState& sampler, std::span<const std::int32_t> boundary);
  std::vector<std::int32_t> history_;
  // Frontier checkpoint (see MarkFrontier).
  std::uint32_t frontier_len_{0};
  bool frontier_active_{false};
  std::vector<ImageMark> history_images_;  // images whose rows history_ holds
  bool rewound_{false};
  std::uint32_t rewound_len_{0};
  std::vector<void*> frontier_allocs_;
  std::vector<void*> fr_plane_k_, fr_plane_v_;  // per KV plane, nullptr = global
  std::vector<void*> fr_sc_k_, fr_sc_v_, fr_sc_pa_, fr_sc_pm_;  // per layer
  std::vector<float> fr_logits_;

  // Device arena (all sized by kChunk / context at Init).
  std::vector<void*> arena_;
  std::int32_t* d_tokens_{nullptr};
  std::uint32_t* d_pos_{nullptr};
  // (d_store_pos_ declared with the Q8 members above)
  hipGraph_t decode_graph_{nullptr};
  hipGraphExec_t decode_graph_exec_{nullptr};
  bool capture_by_pos_{false};
  float* d_hidden_{nullptr};     // [chunk, h]
  float* d_prevbank_{nullptr};  // [chunk, 2, h] frozen prev-pass bank
  float* d_snaps_{
      nullptr};  // [chunk, max_snaps - 1, h] token-major snapshot bank
  // Per-pass sconv slot selected by ForwardChunk (0/1/2 for passes 1/2/3).
  std::uint32_t sconv_slot_{0};
  // Per-layer KV planes (F16, or blocked-Q8 rows when kv_q8_) and sconv
  // rolling states (F32).
  std::vector<void*> k_cache_;  // per layer: F16 [rows, kvdim] half, Q8 [rows, row_stride_] bytes
  std::vector<void*> v_cache_;
  std::vector<void*> sconv_k_;  // per layer: [pass_slots, kvdim*3] float
  std::vector<void*> sconv_v_;
  std::vector<void*> sconv_pa_;  // post-attn: [pass_slots, h*3] float
  std::vector<void*> sconv_pm_;  // post-mlp:  [pass_slots, h*3] float
  std::vector<void*> kv_backup_k_;  // loop layers: [chunk, kvdim] half (Q8: [chunk, row_stride_] bytes)
  std::vector<void*> kv_backup_v_;
  // Blocked KV modes: F16 (all-half planes), Q8 (34B blocks both sides)
  // or K8V4 (34B keys, 18B packed-nibble values). The layout is the shared
  // blocked_kv format (see blocked_kv_codec.hpp); keys always stay 8-bit
  // (post-RoPE outliers need the range), values may pack to 4-bit.
  // Attention fused-dequantizes on read through the trait codec.
  enum class KvMode : std::uint8_t { kF16, kQ8, kK8V4, kK4V8, kQ4 };
  KvMode kv_mode_ = KvMode::kF16;
  std::uint32_t kv_row_stride_k_ = 0;  // per-token K row bytes
  std::uint32_t kv_row_stride_v_ = 0;  // per-token V row bytes
  // Prefill staging for windowed layers: the last window of rows followed by
  // the new chunk, so a chunk may exceed the ring without evicting its own
  // keys.
  std::uint32_t* d_store_pos_{nullptr};  // blocked store slot scalar (non-graph)
  // Logits / sampling.
  float* d_logits_{nullptr};
  float* d_all_logits_{nullptr};
  std::int32_t* d_argmax_{nullptr};
  std::int32_t* d_all_argmax_{nullptr};
  std::uint8_t* d_ring_rows_{nullptr};  // [plane, block] K rows, then V rows
  std::uint32_t ring_base_{0};
  std::uint32_t ring_rows_{0};
  void* d_argmax_scratch_{nullptr};
  std::uint32_t vocab_rows_{0};
  std::vector<ImageInjection> image_injections_;
  // DSpark speculative decoding state.
  std::unique_ptr<DsparkSession> dspark_;
  float dspark_adapt_ema_{0.50F};
  std::uint32_t dspark_adapt_cooldown_{0U};
  float* d_dspark_h5_{nullptr};
  float* d_dspark_h23_{nullptr};
  float* d_dspark_h41_{nullptr};
  // Eagle3 taps ([chunk, h] each): loop pass1/2/3 outputs + final-norm
  // output, captured in ForwardChunk when the draft kind is eagle3.
  float* d_eagle1_{nullptr};
  float* d_eagle2_{nullptr};
  float* d_eagle3_{nullptr};
  bool eagle_taps_{false};
  std::vector<void*> sconv_bk_k_;
  std::vector<void*> sconv_bk_v_;
  std::vector<void*> sconv_bk_pa_;
  std::vector<void*> sconv_bk_pm_;
  mutable std::unique_ptr<mbufo::hip::PinnedCopier> snap_copier_;

  friend class Model;
};

}  // namespace mbufo::models::inkling

#endif  // MBUFO_MODELS_INKLING_ENGINE_HPP_
