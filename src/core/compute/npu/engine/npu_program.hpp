#pragma once
// A model is a program: named input buffers, a list of op specs, named outputs.
// The builder checks that every op reads something that exists, so a malformed
// program fails at load, not in the middle of a request.

#include <set>
#include <string>
#include <utility>
#include <vector>

#include "src/core/compute/npu/engine/npu_op.hpp"

namespace mbufo::core::npu::engine {

class NpuProgram {
public:
  [[nodiscard]] const std::vector<OpSpec>& ops() const noexcept { return ops_; }
  [[nodiscard]] const std::vector<std::string>& inputs() const noexcept {
    return inputs_;
  }
  [[nodiscard]] const std::vector<std::string>& outputs() const noexcept {
    return outputs_;
  }
  [[nodiscard]] bool empty() const noexcept { return ops_.empty(); }

  [[nodiscard]] bool Validate(std::string* error) const {
    std::set<std::string> defined(inputs_.begin(), inputs_.end());
    std::set<std::string> names;
    for (const auto& op : ops_) {
      if (op.name.empty() || !names.insert(op.name).second)
        return Fail(error, "op name empty or duplicated: '" + op.name + "'");
      for (const auto& in : op.in) {
        if (defined.count(in) == 0)
          return Fail(error, "op '" + op.name + "' reads undefined buffer '" +
                                 in + "'");
      }
      if (op.out.empty())
        return Fail(error, "op '" + op.name + "' has no output");
      for (const auto& o : op.out)
        defined.insert(o);
    }
    for (const auto& o : outputs_) {
      if (defined.count(o) == 0)
        return Fail(error, "program output '" + o + "' is never produced");
    }
    if (outputs_.empty())
      return Fail(error, "program has no output");
    return true;
  }

private:
  friend class ProgramBuilder;
  static bool Fail(std::string* e, std::string m) {
    if (e != nullptr)
      *e = std::move(m);
    return false;
  }
  std::vector<OpSpec> ops_;
  std::vector<std::string> inputs_, outputs_;
};

class ProgramBuilder {
public:
  ProgramBuilder& Input(std::string name) {
    p_.inputs_.push_back(std::move(name));
    return *this;
  }
  ProgramBuilder& Add(OpSpec op) {
    p_.ops_.push_back(std::move(op));
    return *this;
  }
  ProgramBuilder& Output(std::string name) {
    p_.outputs_.push_back(std::move(name));
    return *this;
  }
  [[nodiscard]] NpuProgram Build() { return std::move(p_); }

private:
  NpuProgram p_;
};

}  // namespace mbufo::core::npu::engine