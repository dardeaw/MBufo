#include "src/core/compute/npu/npu_host_act.hpp"
#include "src/core/compute/npu/npu_host_adaln.hpp"
#include "src/core/compute/npu/npu_conv2d.hpp"
#include "src/core/compute/npu/npu_host_conv2d.hpp"
#include "src/core/compute/npu/npu_host_conv1d.hpp"
#include "src/core/compute/npu/npu_host_norm.hpp"
#include "src/core/pooling_norm.hpp"
#include "src/core/compute/npu/engine/npu_builtin_ops.hpp"

#include <algorithm>
#include <limits>
#include <cmath>
#include <cstring>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <vector>

#include "src/core/compute/gelu/gelu.hpp"
#include "src/core/compute/layernorm/layernorm.hpp"
#include "src/core/compute/npu/npu_host_attention.hpp"
#include "src/core/compute/npu/npu_op_graph.hpp"

namespace mbufo::core::npu::engine {
namespace {

bool Fail(std::string* e, std::string m) {
  if (e != nullptr)
    *e = std::move(m);
  return false;
}

// ----------------------------------------------------------------------------------------------
// runtime pool

}  // namespace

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


namespace {
#include "src/core/compute/npu/engine/npu_builtin_device.inc"
#include "src/core/compute/npu/engine/npu_builtin_host.inc"
#include "src/core/compute/npu/engine/npu_builtin_norm.inc"
}  // namespace

#include "src/core/compute/npu/engine/npu_builtin_register.inc"

}  // namespace mbufo::core::npu::engine
