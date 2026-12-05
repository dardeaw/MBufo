#pragma once
// The base of every NPU inference engine.
//
//   INpuServable          lifecycle contract (Load / Unload / Status; Open,
//   Warm, Close pure virtual)
//     NpuEngine           the shared flow: Open = build the program, resolve
//     every op on the NPU, bind weights,
//                         prepare; Warm = one real run of a tiny valid input;
//                         Close = release everything. A model can only fill in
//                         the declarations below; it cannot skip a step.
//       NpuEncoderEngine    tokens -> one vector (embedding, rerank,
//       classification) NpuDecoderEngine    causal LM with a KV cache (ASR
//       thinker, TTS talker/predictor, text encoder) NpuDiffusionEngine
//       denoising loop over a DiT plus a codec (FLUX, Z-Image, H3)
//
// What every model MUST implement is pure virtual here, so a class that forgets
// one cannot be instantiated. What the base provides is final or non-virtual,
// so a model cannot change the flow.

#include <chrono>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "src/core/compute/npu/engine/npu_op.hpp"
#include "src/core/compute/npu/engine/npu_op_library.hpp"
#include "src/core/compute/npu/engine/npu_placement.hpp"
#include "src/core/compute/npu/engine/npu_program.hpp"
#include "src/core/compute/npu/npu_servable.hpp"

namespace mbufo::core::npu::engine {

/// Whether an op may run somewhere other than the NPU. kNpuOnly is the goal and
/// the default; kAllowHost exists so a model can be ported op by op while the
/// placement report shows what is left.
enum class PlacementPolicy : std::uint8_t { kNpuOnly, kAllowHost };

enum class EngineFamily : std::uint8_t {
  kEncoder,
  kDecoder,
  kDiffusion,
  kCodec
};

struct ModelSpec {
  std::string id;
  EngineFamily family{EngineFamily::kEncoder};
  std::size_t max_tokens{0};
};

/// What a model hands the base to run a warm-up: a tiny valid request.
struct WarmupRequest {
  std::vector<std::uint32_t> ids;
};

struct ProgramIO {
  std::vector<std::uint32_t> ids;
  std::size_t pos0{0};  ///< decoders: the position of ids[0]; 0 starts a new sequence
  std::map<std::string, NpuTensor>
      tensors;  ///< named inputs in, named outputs out
};

class NpuEngine : public INpuServable {
public:
  // ---------------------------------------------------------------- required
  // of every model
  [[nodiscard]] virtual ModelSpec Describe() const = 0;
  /// Declare the program with ProgramBuilder; no computation, no weights.
  [[nodiscard]] virtual bool BuildProgram(ProgramBuilder& builder,
                                          std::string* error) = 0;
  /// The weights the ops will ask for by name.
  [[nodiscard]] virtual const IWeightSource* Weights() const = 0;
  [[nodiscard]] virtual bool WarmupInputs(WarmupRequest* out) const = 0;

  // ---------------------------------------------------------------- provided
  [[nodiscard]] std::string_view id() const noexcept final { return spec_.id; }
  [[nodiscard]] const NpuProgram& program() const noexcept { return program_; }
  [[nodiscard]] const PlacementReport& placement() const noexcept {
    return placement_;
  }
  [[nodiscard]] PlacementPolicy policy() const noexcept { return policy_; }

  /// Runs the program once. Thread-compatible, not thread-safe: the NPU serves
  /// one job at a time.
  [[nodiscard]] bool RunProgram(ProgramIO* io, std::string* error);

protected:
  NpuEngine(INpuRuntime* runtime, const NpuOpLibrary* library,
            PlacementPolicy policy = PlacementPolicy::kNpuOnly)
      : runtime_(runtime), library_(library), policy_(policy) {}

  bool Open(const NpuLoadArgs& args, std::string* error) final;
  bool Warm(std::string* error) final;
  void Close() final;

  /// Hooks with a default: a family or model may add steps around the fixed
  /// flow.
  virtual bool OnOpen(const NpuLoadArgs&, std::string*) { return true; }
  virtual void OnClose() {}

private:
  class Store;
  INpuRuntime* runtime_;
  const NpuOpLibrary* library_;
  PlacementPolicy policy_;
  ModelSpec spec_;
  NpuProgram program_;
  PlacementReport placement_;
  std::vector<std::unique_ptr<INpuOp>> ops_;
};

// ------------------------------------------------------------------------------------------------
// families

/// tokens -> one vector.
class NpuEncoderEngine : public NpuEngine {
public:
  enum class Pooling : std::uint8_t { kCls, kMean, kLast };
  /// Must be implemented: which buffers the program reads and writes, and how
  /// the output is pooled.
  [[nodiscard]] virtual Pooling PoolingMode() const = 0;
  [[nodiscard]] virtual std::string InputBuffer()
      const = 0;  ///< program input that receives the embedded tokens
  [[nodiscard]] virtual std::string OutputBuffer()
      const = 0;  ///< program output holding the vector

  /// The public call: validates the length and runs the program.
  [[nodiscard]] bool Encode(std::span<const std::uint32_t> ids,
                            std::vector<float>* out, std::string* error);
  /// Encode with a key-keep mask (padding): `keep[i] != 0` marks real tokens,
  /// which must form one contiguous run (left or right padding). Padded keys
  /// are never attended: only the run is executed, at positions
  /// [first, last), and the rows of padded positions come back as zeros
  /// (`out` keeps ids.size() rows, `row_width` values each).
  [[nodiscard]] bool EncodeKeep(std::span<const std::uint32_t> ids,
                                std::span<const std::uint8_t> keep,
                                std::vector<float>* out, std::string* error);

protected:
  using NpuEngine::NpuEngine;
};

/// Causal LM: a prefill program and a one-token decode program sharing a KV
/// cache that stays on the device.
class NpuDecoderEngine : public NpuEngine {
public:
  struct KvSpec {
    std::size_t layers{0};
    std::size_t kv_heads{0};
    std::size_t head_dim{0};
    std::size_t max_context{0};
  };
  [[nodiscard]] virtual KvSpec KvCacheSpec() const = 0;
  /// The program that decodes one token against the cache (BuildProgram
  /// declares the prefill).
  [[nodiscard]] virtual bool BuildDecodeStep(ProgramBuilder& builder,
                                             std::string* error) = 0;
  /// On-device sampling is part of the contract: the next token is chosen by an
  /// op, not by host code.
  [[nodiscard]] virtual std::string SamplerOutputBuffer() const = 0;

protected:
  using NpuEngine::NpuEngine;
};

/// Denoising loop over a DiT, followed by a codec that turns latents into
/// pixels or samples.
class NpuDiffusionEngine : public NpuEngine {
public:
  [[nodiscard]] virtual std::size_t StepCount() const = 0;
  /// The program of one denoising step (BuildProgram declares the
  /// conditioning/text path).
  [[nodiscard]] virtual bool BuildDenoiseStep(ProgramBuilder& builder,
                                              std::string* error) = 0;
  /// The decoder from latents to the output signal; it is a program too, so it
  /// is held to the same placement rule.
  [[nodiscard]] virtual bool BuildCodec(ProgramBuilder& builder,
                                        std::string* error) = 0;

protected:
  using NpuEngine::NpuEngine;
};

}  // namespace mbufo::core::npu::engine