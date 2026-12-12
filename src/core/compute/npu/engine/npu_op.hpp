#pragma once
// The op interface. A model's program (npu_program.hpp) only names ops; how an
// op runs, on which device and with which kernel package is the op
// implementation's business, found through NpuOpLibrary.

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/compute/npu/engine/npu_placement.hpp"

namespace mbufo::core::npu::engine {

enum class OpKind : std::uint8_t {
  kEmbed,
  kLinear,
  kLayerNorm,
  kRmsNorm,
  kQkNorm,
  kRope,
  kAttention,
  kGelu,
  kSilu,
  kSwiGlu,
  kGeGlu,
  kResidual,
  kPool,
  kL2Norm,
  kSoftmax,
  kArgmax,
  kConv,
  kTanh,
  kSigmoid,
  kGroupNorm,
  kDepthwiseConv1d,
  kGatedRmsNorm,
  kAdaLnModulate,
  kSnake,
  kUpsample,
  kConcat,
  kConvTranspose,
  kRelu,
  kAffine,
  kScale,
  kMaxPool2d,
  kCount
};

[[nodiscard]] const char* OpKindName(OpKind k) noexcept;

using AttrMap = std::map<std::string, double>;

/// One step of a program: what to compute, from which named buffers, with which
/// named weights.
struct OpSpec {
  OpKind kind{OpKind::kResidual};
  std::string name;  ///< unique within the program
  std::vector<std::string> in;
  std::vector<std::string> out;
  std::vector<std::string> weights;
  AttrMap attrs;
  [[nodiscard]] double Attr(const std::string& k, double fallback = 0.0) const {
    const auto it = attrs.find(k);
    return it == attrs.end() ? fallback : it->second;
  }
};

/// A named activation. Which side holds the data is `where`; an op that needs
/// the other side must be given a converter by its implementation (the
/// placement report shows the boundary).
struct NpuTensor {
  std::size_t rows{0};
  std::size_t cols{0};
  Device where{Device::kHost};
  std::vector<float> host;  ///< valid when where == kHost
  std::shared_ptr<void>
      device;  ///< opaque device handle, valid when where == kNpu
};

struct WeightView {
  const float* data{nullptr};
  std::size_t rows{0};
  std::size_t cols{0};
};

/// Where an engine's weights come from (a GGUF reader, a safetensors shard set,
/// a test table ...).
class IWeightSource {
public:
  virtual ~IWeightSource() = default;
  [[nodiscard]] virtual bool Find(std::string_view name,
                                  WeightView* out) const = 0;
};

/// The device a runtime exposes to its ops. The hardware implementation wraps
/// the shared quant GEMM engine and the device GEMM; tests use a fake.
class INpuRuntime {
public:
  virtual ~INpuRuntime() = default;
  [[nodiscard]] virtual bool ready() const = 0;
  [[nodiscard]] virtual std::string_view name() const = 0;
  [[nodiscard]] virtual std::uint64_t bytes_allocated() const = 0;
  /// Move an activation between the host and the device. Both are CPU work (conversion and re-layout), which is
  /// why the base counts them and the NPU-only policy refuses them between ops.
  [[nodiscard]] virtual bool ToDevice(NpuTensor* t, std::string* error) = 0;
  [[nodiscard]] virtual bool ToHost(NpuTensor* t, std::string* error) = 0;
  /// Deferred submission (see HrxSession::SetDeferred): while on, ops enqueue
  /// their dispatches without waiting; `Flush` submits and waits for all of
  /// them. Default: synchronous runtimes ignore both.
  virtual void SetDeferred(bool /*on*/) {}
  [[nodiscard]] virtual bool Flush(std::string* /*error*/) { return true; }
};

struct OpPrepareContext {
  INpuRuntime* runtime{nullptr};
  const IWeightSource* weights{nullptr};
};

class ITensorStore {
public:
  virtual ~ITensorStore() = default;
  [[nodiscard]] virtual NpuTensor* Get(const std::string& name) = 0;
  virtual NpuTensor* Put(const std::string& name) = 0;
};

struct OpRunContext {
  ITensorStore* tensors{nullptr};
  std::span<const std::uint32_t>
      ids;  ///< token ids of this request (embedding lookups)
  std::size_t pos0{0};  ///< position of the first row (decoders: rows already in the KV cache)
};

class INpuOp {
public:
  virtual ~INpuOp() = default;
  [[nodiscard]] virtual OpKind kind() const noexcept = 0;
  /// Where this implementation computes. kHost is only legal in an engine with
  /// the kAllowHost policy.
  [[nodiscard]] virtual Device device() const noexcept = 0;
  /// The kernel package (the xclbin family) it needs. Ops of one package
  /// alternate for free; a different package costs a hardware-context switch
  /// (~1.25 ms), so a planner groups by it and the report can count switches.
  [[nodiscard]] virtual std::string_view package() const noexcept = 0;
  [[nodiscard]] virtual bool Prepare(const OpSpec& spec, OpPrepareContext& ctx,
                                     std::string* error) = 0;
  [[nodiscard]] virtual bool Run(const OpSpec& spec, OpRunContext& ctx,
                                 std::string* error) = 0;
  virtual void Release() = 0;
};

}  // namespace mbufo::core::npu::engine