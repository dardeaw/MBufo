#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <mutex>
#include <vector>

#include "src/core/compute/gelu/gelu.hpp"
#include "src/core/compute/layernorm/layernorm.hpp"
#include "src/core/compute/npu/engine/npu_builtin_ops_internal.hpp"
#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_adaln.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_host_conv1d.hpp"
#include "src/core/compute/npu/npu_host_conv2d.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"
#include "src/core/pooling_norm.hpp"

namespace mbufo::core::npu::engine {

struct HrxNpuRuntime::Pool {
  std::mutex mu;
  std::map<std::pair<std::size_t, std::size_t>,
           std::vector<std::unique_ptr<NpuDeviceMatrix>>>
      free;
};

bool HrxNpuRuntime::Init(std::string* error) {
  quant_ = graph::SharedQuantEngine(error);
  if (quant_ == nullptr)
    return false;
  auto g = std::make_unique<NpuDeviceGemm>(quant_.get());
  if (!g->Init(error)) {
    quant_.reset();
    return false;
  }
  gemm_ = std::move(g);
  pool_ = std::make_shared<Pool>();
  if (const char* mb = std::getenv("MBUFO_NPU_WEIGHT_BUDGET_MIB"))
    weight_budget_ = std::strtoull(mb, nullptr, 10) << 20;
  if (const char* q4 = std::getenv("MBUFO_NPU_WEIGHT_Q4"))
    q4_weights_ = q4[0] == '1';
  return true;
}

bool HrxNpuRuntime::EnsureWeight(QuantWeightMatrix* w, std::string* error) {
  for (auto it = weight_lru_.begin(); it != weight_lru_.end(); ++it) {
    if (it->first == w) {
      weight_lru_.splice(weight_lru_.begin(), weight_lru_, it);
      return true;
    }
  }
  std::uint64_t bytes = 0;
  for (const auto& b : w->blocks)
    bytes += b.host_bytes.size();
  while (!weight_lru_.empty() && weight_used_ + bytes > weight_budget_) {
    auto& victim = weight_lru_.back();
    NpuQuantGemmEngine::DropBlocks(victim.first);
    weight_used_ -= victim.second;
    weight_lru_.pop_back();
  }
  if (!quant_->UploadBlocks(w, error))
    return false;
  weight_lru_.emplace_front(w, bytes);
  weight_used_ += bytes;
  ++weight_uploads_;
  return true;
}

void HrxNpuRuntime::ForgetWeight(QuantWeightMatrix* w) noexcept {
  for (auto it = weight_lru_.begin(); it != weight_lru_.end(); ++it) {
    if (it->first == w) {
      weight_used_ -= it->second;
      weight_lru_.erase(it);
      return;
    }
  }
}

NpuDeviceFlash* HrxNpuRuntime::Flash(std::size_t head_dim, bool causal,
                                     std::size_t kv_heads) {
  if (!ready())
    return nullptr;
  auto& slot = flash_[{head_dim, causal, kv_heads}];
  if (slot == nullptr) {
    const auto dir =
        std::filesystem::path(quant_->kernel_dir()).parent_path() / "flash_mha";
    slot = std::make_unique<NpuDeviceFlash>(quant_->session(), dir.string(),
                                            head_dim, causal, kv_heads);
    // Evicting the flash program: one dispatch of the GELU kernel (another
    // xclbin) on a scratch block.
    slot->set_evict([this](std::string* e) {
      if (!gemm_->HasGelu())
        return Fail(e, "device flash needs the GELU kernel to switch lengths");
      if (evict_in_ == nullptr) {
        evict_in_ = std::make_unique<NpuDeviceMatrix>();
        evict_out_ = std::make_unique<NpuDeviceMatrix>();
        if (!gemm_->Allocate(1, 1024, evict_in_.get(), e) ||
            !gemm_->Allocate(1, 1024, evict_out_.get(), e))
          return false;
      }
      double ms = 0;
      return gemm_->Gelu(*evict_in_, evict_out_.get(), &ms, e);
    });
  }
  return slot->bundle_count() == 0 ? nullptr : slot.get();
}

void HrxNpuRuntime::Shutdown() {
  flash_.clear();
  evict_in_.reset();
  evict_out_.reset();
  pool_.reset();
  gemm_.reset();
  quant_.reset();
}

std::uint64_t HrxNpuRuntime::bytes_allocated() const {
  return quant_ != nullptr ? quant_->session()->allocated_bytes() : 0;
}

std::shared_ptr<NpuDeviceMatrix> HrxNpuRuntime::Acquire(std::size_t rows,
                                                        std::size_t cols,
                                                        std::string* error) {
  if (!ready()) {
    Fail(error, "runtime not ready");
    return nullptr;
  }
  // Pooled by padded size: sequences of 89 and 92 tokens share buffers (a
  // distinct pool per length exhausted the device memory after a few requests).
  const std::size_t key_rows = (rows + 511) / 512 * 512;
  std::unique_ptr<NpuDeviceMatrix> m;
  {
    std::lock_guard<std::mutex> lk(pool_->mu);
    auto& v = pool_->free[{key_rows, cols}];
    if (!v.empty()) {
      m = std::move(v.back());
      v.pop_back();
    }
  }
  if (m == nullptr)
    m = std::make_unique<NpuDeviceMatrix>();
  // a fresh matrix is sized here; a pooled one only has its logical rows set
  if (!gemm_->Allocate(rows, cols, m.get(), error))
    return nullptr;
  std::weak_ptr<Pool> weak = pool_;
  return std::shared_ptr<NpuDeviceMatrix>(
      m.release(), [weak, key_rows, cols](NpuDeviceMatrix* p) {
        std::unique_ptr<NpuDeviceMatrix> owned(p);
        if (auto pool = weak.lock()) {
          std::lock_guard<std::mutex> lk(pool->mu);
          pool->free[{key_rows, cols}].push_back(std::move(owned));
        }
      });
}

void HrxNpuRuntime::SetDeferred(bool on) {
  if (quant_ != nullptr)
    quant_->session()->SetDeferred(on);
}

bool HrxNpuRuntime::Flush(std::string* error) {
  return quant_ == nullptr || quant_->session()->FlushPending(error);
}

bool HrxNpuRuntime::ToDevice(NpuTensor* t, std::string* error) {
  if (t->where == Device::kNpu)
    return true;
  auto m = Acquire(t->rows, t->cols, error);
  if (m == nullptr)
    return false;
  if (!gemm_->Upload(t->host.data(), t->rows, t->cols, m.get(), error))
    return false;
  t->device = std::move(m);
  t->host.clear();
  t->host.shrink_to_fit();
  t->where = Device::kNpu;
  return true;
}

bool HrxNpuRuntime::ToHost(NpuTensor* t, std::string* error) {
  if (t->where == Device::kHost)
    return true;
  const auto m = std::static_pointer_cast<NpuDeviceMatrix>(t->device);
  if (m == nullptr)
    return Fail(error, "tensor has no device data");
  t->host.assign(t->rows * t->cols, 0.0F);
  gemm_->Download(*m, t->host.data());
  t->device.reset();
  t->where = Device::kHost;
  return true;
}

void RegisterBuiltinOps(NpuOpLibrary* lib) {
  lib->Register(OpKind::kLinear, Device::kNpu,
                [](const OpSpec&) { return MakeNpuLinearOp(); });
  lib->Register(OpKind::kEmbed, Device::kNpu,
                [](const OpSpec&) { return MakeNpuEmbedBoundary(); });
  lib->Register(OpKind::kEmbed, Device::kHost,
                [](const OpSpec&) { return MakeHostEmbed(); });
  using Act = NpuDeviceGemm::Act;
  lib->Register(OpKind::kGelu, Device::kNpu, [](const OpSpec&) {
    return MakeNpuGeluOp(OpKind::kGelu, Act::kGelu);
  });
  lib->Register(OpKind::kTanh, Device::kNpu, [](const OpSpec&) {
    return MakeNpuGeluOp(OpKind::kTanh, Act::kTanh);
  });
  lib->Register(OpKind::kSigmoid, Device::kNpu, [](const OpSpec&) {
    return MakeNpuGeluOp(OpKind::kSigmoid, Act::kSigmoid);
  });
  lib->Register(OpKind::kSilu, Device::kNpu, [](const OpSpec&) {
    return MakeNpuGeluOp(OpKind::kSilu, Act::kSilu);
  });
  lib->Register(OpKind::kRmsNorm, Device::kNpu,
                [](const OpSpec&) { return MakeNpuRmsNormOp(); });
  lib->Register(OpKind::kQkNorm, Device::kNpu,
                [](const OpSpec&) { return MakeNpuQkNormOp(); });
  lib->Register(OpKind::kArgmax, Device::kNpu,
                [](const OpSpec&) { return MakeNpuArgMaxOp(); });
  lib->Register(OpKind::kRope, Device::kNpu,
                [](const OpSpec&) { return MakeNpuRopeOp(); });
  lib->Register(OpKind::kSwiGlu, Device::kNpu,
                [](const OpSpec&) { return MakeNpuSwiGluOp(); });
  lib->Register(OpKind::kLayerNorm, Device::kNpu,
                [](const OpSpec&) { return MakeNpuLayerNormOp(); });
  lib->Register(OpKind::kLayerNorm, Device::kHost,
                [](const OpSpec&) { return MakeHostLayerNorm(); });
  lib->Register(OpKind::kGelu, Device::kHost,
                [](const OpSpec&) { return MakeHostGelu(); });
  lib->Register(OpKind::kL2Norm, Device::kHost,
                [](const OpSpec&) { return MakeHostL2Norm(); });
  lib->Register(OpKind::kGroupNorm, Device::kHost,
                [](const OpSpec&) { return MakeHostGroupNorm(); });
  lib->Register(OpKind::kDepthwiseConv1d, Device::kHost,
                [](const OpSpec&) { return MakeHostDepthwiseConv1d(); });
  lib->Register(OpKind::kGatedRmsNorm, Device::kHost,
                [](const OpSpec&) { return MakeHostGatedRmsNorm(); });
  lib->Register(OpKind::kAdaLnModulate, Device::kHost,
                [](const OpSpec&) { return MakeHostAdaLnModulate(); });
  lib->Register(OpKind::kGeGlu, Device::kHost,
                [](const OpSpec&) { return MakeHostGeGlu(); });
  lib->Register(OpKind::kSnake, Device::kHost,
                [](const OpSpec&) { return MakeHostSnake(); });
  lib->Register(OpKind::kConv, Device::kHost,
                [](const OpSpec&) { return MakeHostConv2d(); });
  lib->Register(OpKind::kConv, Device::kNpu,
                [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
                  if (sp.Attr("groups", 1) != 1)
                    return nullptr;  // depthwise stays on the host
                  return MakeNpuConv2dOp();
                });
  lib->Register(OpKind::kConvTranspose, Device::kHost,
                [](const OpSpec&) { return MakeHostConvTranspose2d(); });
  for (const OpKind k : {OpKind::kRelu, OpKind::kSilu, OpKind::kSigmoid})
    lib->Register(k, Device::kHost,
                  [k](const OpSpec&) { return MakeHostActivation(k); });
  lib->Register(OpKind::kScale, Device::kHost,
                [](const OpSpec&) { return MakeHostScale(); });
  lib->Register(OpKind::kAffine, Device::kHost,
                [](const OpSpec&) { return MakeHostAffine(); });
  lib->Register(OpKind::kMaxPool2d, Device::kHost,
                [](const OpSpec&) { return MakeHostMaxPool2d(); });
  lib->Register(OpKind::kUpsample, Device::kHost,
                [](const OpSpec&) { return MakeHostUpsample(); });
  lib->Register(OpKind::kConcat, Device::kHost,
                [](const OpSpec&) { return MakeHostConcat(); });
  lib->Register(OpKind::kResidual, Device::kHost,
                [](const OpSpec&) { return MakeHostResidual(); });
  lib->Register(OpKind::kAttention, Device::kNpu,
                [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
                  const double heads = sp.Attr("heads");
                  const double hd = sp.Attr("head_dim");
                  const bool gqa = sp.Attr("kv_heads", heads) != heads;
                  // d=64: bidirectional multi-head; d=128: causal
                  // (grouped-query allowed) or bidirectional multi-head, when
                  // bundles exist
                  if (hd != 64.0 && hd != 128.0)
                    return nullptr;
                  if (hd == 64.0 && (sp.Attr("causal") != 0.0 || gqa))
                    return nullptr;
                  if (hd == 128.0 && sp.Attr("causal") == 0.0 && gqa)
                    return nullptr;
                  if (sp.Attr("max_context") != 0.0)
                    return MakeNpuCachedAttentionOp();
                  return MakeNpuAttentionOp();
                });
  lib->Register(OpKind::kAttention, Device::kHost,
                [](const OpSpec&) { return MakeHostAttention(); });
  lib->Register(OpKind::kPool, Device::kNpu,
                [](const OpSpec& sp) -> std::unique_ptr<INpuOp> {
                  const int mode = static_cast<int>(sp.Attr("mode"));
                  if (mode == 1)
                    return MakeNpuMeanPoolBoundary();
                  if (mode == 3)
                    return MakeNpuLastRowOp();
                  if (mode == 4)
                    return MakeNpuRowPoolBoundary(false, true);
                  return MakeNpuRowPoolBoundary(mode == 2);
                });
  lib->Register(OpKind::kPool, Device::kHost,
                [](const OpSpec&) { return MakeHostPool(); });
}

}  // namespace mbufo::core::npu::engine
