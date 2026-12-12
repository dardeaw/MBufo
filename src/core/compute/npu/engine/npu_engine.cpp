#include "src/core/compute/npu/engine/npu_engine.hpp"

#include <algorithm>
#include <map>

namespace mbufo::core::npu::engine {

const char* OpKindName(OpKind k) noexcept {
  switch (k) {
    case OpKind::kEmbed:
      return "embed";
    case OpKind::kLinear:
      return "linear";
    case OpKind::kLayerNorm:
      return "layer_norm";
    case OpKind::kRmsNorm:
      return "rms_norm";
    case OpKind::kQkNorm:
      return "qk_norm";
    case OpKind::kRope:
      return "rope";
    case OpKind::kAttention:
      return "attention";
    case OpKind::kGelu:
      return "gelu";
    case OpKind::kSilu:
      return "silu";
    case OpKind::kSwiGlu:
      return "swiglu";
    case OpKind::kGeGlu:
      return "geglu";
    case OpKind::kResidual:
      return "residual";
    case OpKind::kPool:
      return "pool";
    case OpKind::kL2Norm:
      return "l2_norm";
    case OpKind::kSoftmax:
      return "softmax";
    case OpKind::kArgmax:
      return "argmax";
    case OpKind::kConv:
      return "conv";
    case OpKind::kTanh:
      return "tanh";
    case OpKind::kSigmoid:
      return "sigmoid";
    case OpKind::kGroupNorm:
      return "group_norm";
    case OpKind::kDepthwiseConv1d:
      return "depthwise_conv1d";
    case OpKind::kGatedRmsNorm:
      return "gated_rms_norm";
    case OpKind::kAdaLnModulate:
      return "adaln_modulate";
    case OpKind::kSnake:
      return "snake";
    case OpKind::kUpsample:
      return "upsample";
    case OpKind::kConcat:
      return "concat";
    case OpKind::kConvTranspose:
      return "conv_transpose";
    case OpKind::kRelu:
      return "relu";
    case OpKind::kAffine:
      return "affine";
    case OpKind::kScale:
      return "scale";
    case OpKind::kMaxPool2d:
      return "max_pool2d";
    case OpKind::kCount:
      break;
  }
  return "?";
}

namespace {
bool Fail(std::string* e, std::string m) {
  if (e != nullptr)
    *e = std::move(m);
  return false;
}
std::string TransferName(const std::string& op, const std::string& buf) {
  return "transfer:" + op + ":" + buf;
}
}  // namespace

class NpuEngine::Store final : public ITensorStore {
public:
  explicit Store(ProgramIO* io) : io_(io) {}
  NpuTensor* Get(const std::string& name) override {
    const auto it = io_->tensors.find(name);
    return it == io_->tensors.end() ? nullptr : &it->second;
  }
  NpuTensor* Put(const std::string& name) override {
    return &io_->tensors[name];
  }

private:
  ProgramIO* io_;
};

bool NpuEngine::Open(const NpuLoadArgs& args, std::string* error) {
  if (runtime_ == nullptr || !runtime_->ready())
    return Fail(error, "NPU runtime not ready");
  if (library_ == nullptr)
    return Fail(error, "no op library");
  spec_ = Describe();
  if (spec_.id.empty())
    return Fail(error, "Describe() returned an empty model id");

  ProgramBuilder builder;
  if (!BuildProgram(builder, error))
    return false;
  program_ = builder.Build();
  if (!program_.Validate(error))
    return false;

  // Resolve every op: the NPU implementation, else (kAllowHost only) the host
  // one. Nothing else is legal.
  placement_.Clear();
  ops_.clear();
  std::map<std::string, Device>
      where;  // where each buffer lives as the program runs
  const auto is_request_input = [&](const std::string& n) {
    return std::find(program_.inputs().begin(), program_.inputs().end(), n) !=
           program_.inputs().end();
  };
  for (const auto& spec : program_.ops()) {
    std::unique_ptr<INpuOp> op = library_->Create(spec, Device::kNpu);
    if (op == nullptr) {
      if (policy_ == PlacementPolicy::kNpuOnly) {
        return Fail(
            error,
            std::string("op '") + spec.name + "' (" + OpKindName(spec.kind) +
                ") has no NPU implementation and the policy is NPU-only");
      }
      op = library_->Create(spec, Device::kHost);
      if (op == nullptr)
        return Fail(error, std::string("op '") + spec.name + "' (" +
                               OpKindName(spec.kind) +
                               ") has no implementation");
    }
    if (op->kind() != spec.kind)
      return Fail(
          error, "op implementation of the wrong kind for '" + spec.name + "'");
    // A buffer that is on the other side of the op's device is converted by the
    // CPU: that is a recorded cost, and under NPU-only it is a refusal (between
    // ops; the final output boundary is exempt, see below).
    for (const auto& in : spec.in) {
      // A request input (the token ids) is consumed where its first reader
      // runs: that is the program's boundary.
      if (where.count(in) == 0 && is_request_input(in))
        where[in] = op->device();
      if (where[in] == op->device())
        continue;
      if (policy_ == PlacementPolicy::kNpuOnly) {
        return Fail(error, "buffer '" + in + "' crosses between " +
                               DeviceName(where[in]) + " and " +
                               DeviceName(op->device()) + " at op '" +
                               spec.name + "' and the policy is NPU-only");
      }
      placement_.Declare(TransferName(spec.name, in), "transfer",
                         Device::kHost);
      where[in] = op->device();
    }
    placement_.Declare(spec.name, OpKindName(spec.kind), op->device());
    for (const auto& out : spec.out)
      where[out] = op->device();
    ops_.push_back(std::move(op));
  }
  // The result has to reach the caller: that last move is the program's
  // boundary, not a CPU stage between ops.
  for (const auto& out : program_.outputs()) {
    if (where[out] != Device::kHost)
      placement_.Declare("output:" + out, "output", Device::kNpu);
  }

  OpPrepareContext pctx{runtime_, Weights()};
  if (pctx.weights == nullptr)
    return Fail(error, "model returned no weight source");
  for (std::size_t i = 0; i < ops_.size(); ++i) {
    std::string e;
    if (!ops_[i]->Prepare(program_.ops()[i], pctx, &e)) {
      const std::string name = program_.ops()[i].name;  // Close() clears the program
      Close();
      return Fail(error, "prepare '" + name + "': " + e);
    }
  }
  return OnOpen(args, error);
}

bool NpuEngine::Warm(std::string* error) {
  WarmupRequest req;
  if (!WarmupInputs(&req))
    return Fail(error, "model gave no warm-up input");
  ProgramIO io;
  io.ids = std::move(req.ids);
  const bool ok = RunProgram(&io, error);
  placement_.ResetTimes();  // the warm-up run is not a measurement
  return ok;
}

void NpuEngine::Close() {
  OnClose();
  for (auto& op : ops_) {
    if (op)
      op->Release();
  }
  ops_.clear();
  program_ = NpuProgram{};
  placement_.Clear();
}

bool NpuEngine::RunProgram(ProgramIO* io, std::string* error) {
  if (ops_.empty())
    return Fail(error, "engine is not open");
  Store store(io);
  OpRunContext ctx{&store, std::span<const std::uint32_t>(io->ids), io->pos0};
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point a) {
    return std::chrono::duration<double, std::milli>(Clock::now() - a).count();
  };
  // Deferred submission across ops (default on; MBUFO_NPU_NO_DEFER=1 or
  // MBUFO_NPU_DEFER=0 turns it off): the device ops of a layer enqueue into one
  // stream and only host-visible points wait.
  static const bool defer = [] {
    const char* off = std::getenv("MBUFO_NPU_NO_DEFER");
    if (off != nullptr && off[0] != '\0' && off[0] != '0')
      return false;
    const char* v = std::getenv("MBUFO_NPU_DEFER");
    return v == nullptr || v[0] == '\0' || v[0] != '0';
  }();
  const auto DeferrableKind = [](OpKind k) {
    return k == OpKind::kLinear || k == OpKind::kRmsNorm ||
           k == OpKind::kQkNorm || k == OpKind::kRope ||
           k == OpKind::kSwiGlu || k == OpKind::kAttention ||
           k == OpKind::kLayerNorm || k == OpKind::kGelu;
  };
  for (std::size_t i = 0; i < ops_.size(); ++i) {
    const OpSpec& spec = program_.ops()[i];
    for (const auto& in : spec.in) {
      NpuTensor* t = store.Get(in);
      if (t == nullptr) {
        if (std::find(program_.inputs().begin(), program_.inputs().end(), in) !=
            program_.inputs().end())
          continue;
        return Fail(error, "op '" + spec.name + "': buffer '" + in +
                               "' does not exist");
      }
      if (t->where == ops_[i]->device())
        continue;
      const auto t0 = Clock::now();
      std::string e;
      if (!runtime_->Flush(&e))
        return Fail(error, "op '" + spec.name + "': flush: " + e);
      const bool moved = ops_[i]->device() == Device::kNpu
                             ? runtime_->ToDevice(t, &e)
                             : runtime_->ToHost(t, &e);
      if (!moved)
        return Fail(error,
                    "op '" + spec.name + "': transfer of '" + in + "': " + e);
      placement_.AddTime(TransferName(spec.name, in), ms(t0));
    }
    const auto t0 = Clock::now();
    std::string e;
    const bool defer_op = defer && DeferrableKind(ops_[i]->kind());
    if (!defer_op && !runtime_->Flush(&e))
      return Fail(error, "op '" + spec.name + "': flush: " + e);
    runtime_->SetDeferred(defer_op);
    const bool ran = ops_[i]->Run(spec, ctx, &e);
    runtime_->SetDeferred(false);
    if (!ran) {
      std::string fe;
      (void)runtime_->Flush(&fe);
      return Fail(error, "op '" + spec.name + "': " + e);
    }
    placement_.AddTime(spec.name, ms(t0));
  }
  {
    std::string e;
    if (!runtime_->Flush(&e))
      return Fail(error, "flush at the end of the program: " + e);
  }
  for (const auto& out : program_.outputs()) {
    NpuTensor* t = store.Get(out);
    if (t == nullptr || t->where == Device::kHost)
      continue;
    const auto t0 = Clock::now();
    std::string e;
    if (!runtime_->ToHost(t, &e))
      return Fail(error, "output '" + out + "': " + e);
    placement_.AddTime("output:" + out, ms(t0));
  }
  return true;
}

bool NpuEncoderEngine::Encode(std::span<const std::uint32_t> ids,
                              std::vector<float>* out, std::string* error) {
  const std::size_t limit = Describe().max_tokens;
  if (ids.empty() || (limit != 0 && ids.size() > limit))
    return Fail(error, "invalid input length");
  ProgramIO io;
  io.ids.assign(ids.begin(), ids.end());
  if (!RunProgram(&io, error))
    return false;
  const auto it = io.tensors.find(OutputBuffer());
  if (it == io.tensors.end() || it->second.where != Device::kHost)
    return Fail(error, "output buffer missing or not on the host");
  *out = it->second.host;
  return true;
}

bool NpuEncoderEngine::EncodeKeep(std::span<const std::uint32_t> ids,
                                  std::span<const std::uint8_t> keep,
                                  std::vector<float>* out, std::string* error) {
  if (ids.empty() || keep.size() != ids.size())
    return Fail(error, "EncodeKeep: ids / keep size mismatch");
  std::size_t a = 0, b = ids.size();
  while (a < b && keep[a] == 0)
    ++a;
  while (b > a && keep[b - 1] == 0)
    --b;
  if (a == b)
    return Fail(error, "EncodeKeep: no kept token");
  for (std::size_t i = a; i < b; ++i) {
    if (keep[i] == 0)
      return Fail(error, "EncodeKeep: kept tokens are not contiguous");
  }
  const std::size_t limit = Describe().max_tokens;
  if (limit != 0 && b - a > limit)
    return Fail(error, "invalid input length");
  ProgramIO io;
  io.ids.assign(ids.begin() + a, ids.begin() + b);
  io.pos0 = a;  // RoPE positions count the padding in front of the run
  if (!RunProgram(&io, error))
    return false;
  const auto it = io.tensors.find(OutputBuffer());
  if (it == io.tensors.end() || it->second.where != Device::kHost)
    return Fail(error, "output buffer missing or not on the host");
  const auto& h = it->second.host;
  if (h.size() % (b - a) != 0)
    return Fail(error, "EncodeKeep: output is not row-shaped");
  const std::size_t w = h.size() / (b - a);
  out->assign(ids.size() * w, 0.0F);
  std::copy(h.begin(), h.end(), out->begin() + a * w);
  return true;
}

}  // namespace mbufo::core::npu::engine