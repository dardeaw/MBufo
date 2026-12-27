#ifndef MBUFO_MODELS_LFM3_ENGINE_HPP_
#define MBUFO_MODELS_LFM3_ENGINE_HPP_

#include <cstdint>

#include "src/core/engine/device_memory_owner.hpp"
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include <hip/hip_runtime.h>

#include "src/core/gguf_reader.hpp"
#include "src/models/lfm3/vision.hpp"
#include "src/models/lfm3/weights.hpp"
#include "src/models/qwen/tokenizer.hpp"

#include "src/core/compute/attention/flash_decode_kernel.hpp"

namespace mbufo::models::lfm3 {

/// Shared decode-attention kernel for this engine (WMMA flash w/ scalar
/// window fallback). Declared here so the runner's FlashDecodeKernel()
/// override returns the exact object the decode loop executes.
[[nodiscard]] const core::compute::flash_sink::IFlashDecodeKernel&
DecodeKernel();

struct ModelOptions {
  std::uint32_t max_context = 8192;
  /// KV cache format: "f16" or "q8" (with optional 4-bit K/V overrides below).
  std::string kv_cache_quant = "f16";
  /// Explicit per-side 4-bit KV grid switches (used when kv_cache_quant == "q8").
  std::optional<bool> kv_key_4bit;
  std::optional<bool> kv_value_4bit;
  /// Optional mmproj vision sidecar (GPU vision). Empty = text-only.
  std::string vision_model_path;
};

class Session;
class SessionSnapshot;

/// HIP runtime for `lfm3` GGUF artifacts (LFM3-VL-2B text decoder on
/// gfx1151): 24 hybrid layers (gated short-conv / full / sliding attention),
/// sandwich RMSNorms, per-head sigmoid attention gate, per-type zero-tail
/// RoPE. Weights mirror BF16->F16 at load (the shared core GEMM contract);
/// KV is F16 dense; conv layers carry a [kernel-1, hidden] rolling state.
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
  [[nodiscard]] bool HasVision() const noexcept { return vision_ != nullptr; }
  /// Encodes one (already resized) image; requires --mmproj at load.
  [[nodiscard]] bool EncodeImage(const struct core::Image& image,
                                 VisionEncoder::Result* out,
                                 std::string* error_msg);
  [[nodiscard]] const ModelOptions& options() const noexcept {
    return options_;
  }

 private:
  Model() = default;

  ModelOptions options_;
  std::shared_ptr<core::GgufReader> reader_;
  std::unique_ptr<ModelWeights> weights_;
  std::unique_ptr<tokenization::QwenTokenizer> tokenizer_;
  std::unique_ptr<VisionEncoder> vision_;
  // Engine-owned device mirrors of every weight tensor (freed in ~Model).
  mutable std::vector<void*> device_allocations_;

  friend class Session;
};

/// One conversation's context. Sync feeds a prompt (append-only extension
/// forwards only the delta); Evaluate appends one token; the logits of the
/// last committed token are kept for sampling. Image features can be
/// injected at image-token positions via SetImageFeatures before Sync.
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
  [[nodiscard]] std::span<const float> Logits() const noexcept;
  [[nodiscard]] std::uint32_t Length() const noexcept;
  [[nodiscard]] std::int32_t SampleGreedy();

  /// Replaces hidden states at `image_token_positions` (absolute positions
  /// in the next Sync span) with encoded vision features. Must be called
  /// before Sync on a fresh (or reset) session; positions count merged
  /// image tokens in raster order.
  void SetImageFeatures(std::vector<float> features,
                        std::vector<std::uint32_t> image_token_positions);

  [[nodiscard]] std::size_t SnapshotPayloadBytes() const;
  [[nodiscard]] bool WriteSnapshot(std::span<std::uint8_t> dst,
                                   std::string* error_msg) const;
  [[nodiscard]] bool RestoreFromPayload(
      std::span<const std::uint8_t> payload, std::string* error_msg);
  [[nodiscard]] std::unique_ptr<SessionSnapshot> SaveSnapshot(
      std::string* error_msg = nullptr) const;
  [[nodiscard]] bool RestoreSnapshot(const SessionSnapshot& snapshot,
                                     std::string* error_msg = nullptr);

 private:
  explicit Session(std::shared_ptr<Model> model, std::string* error_msg);
  friend class Model;
  [[nodiscard]] bool ForwardSpan(const std::int32_t* ids, std::uint32_t n,
                                 std::uint32_t start_pos,
                                 std::string* error_msg);

  struct Impl;
  std::shared_ptr<Model> model_;
  std::unique_ptr<Impl> impl_;
};

/// Immutable host copy of one session's computed state.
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

}  // namespace mbufo::models::lfm3

#endif  // MBUFO_MODELS_LFM3_ENGINE_HPP_
