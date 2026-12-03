#pragma once
// Registry of op implementations: (OpKind, Device) -> factory. A default library is filled by RegisterBuiltinOps
// (npu_builtin_ops.hpp); tests build their own.

#include <functional>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "src/core/compute/npu/engine/npu_op.hpp"

namespace mbufo::core::npu::engine {

class NpuOpLibrary {
 public:
  /// Gets the spec so an implementation can decline (return null) for a configuration it does not support, for
  /// example a pooling mode; the engine then looks for another device's implementation.
  using Factory = std::function<std::unique_ptr<INpuOp>(const OpSpec&)>;

  /// Registering the same (kind, device) twice is a programming error.
  void Register(OpKind kind, Device device, Factory factory) {
    const auto key = std::make_pair(kind, device);
    if (!factories_.emplace(key, std::move(factory)).second) {
      throw std::logic_error(std::string("duplicate op registration: ") + OpKindName(kind) + "/" + DeviceName(device));
    }
  }
  [[nodiscard]] bool Has(OpKind kind, Device device) const { return factories_.count({kind, device}) != 0; }
  [[nodiscard]] std::unique_ptr<INpuOp> Create(const OpSpec& spec, Device device) const {
    const auto it = factories_.find({spec.kind, device});
    return it == factories_.end() ? nullptr : it->second(spec);
  }

 private:
  std::map<std::pair<OpKind, Device>, Factory> factories_;
};

}  // namespace mbufo::core::npu::engine