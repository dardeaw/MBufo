#pragma once
// Where every op of an engine runs and how long it took (P0 of
// docs/NPU_ALL_NPU_HANDOFF.md). The base class fills it in; the NPU-only policy
// and the acceptance report both read it.

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace mbufo::core::npu::engine {

enum class Device : std::uint8_t { kNpu = 0, kHost = 1, kGpu = 2 };

[[nodiscard]] inline const char* DeviceName(Device d) noexcept {
  switch (d) {
    case Device::kNpu:
      return "npu";
    case Device::kHost:
      return "host";
    case Device::kGpu:
      return "gpu";
  }
  return "?";
}

struct PlacementEntry {
  std::string op;    ///< the op's name in the program
  std::string kind;  ///< OpKind name
  Device device{Device::kHost};
  std::uint64_t calls{0};
  double ms{0.0};
};

class PlacementReport {
public:
  void Declare(const std::string& op, const std::string& kind, Device d) {
    auto& e = entries_[op];
    e.op = op;
    e.kind = kind;
    e.device = d;
    order_.push_back(op);
  }
  void AddTime(const std::string& op, double ms) {
    const auto it = entries_.find(op);
    if (it == entries_.end())
      return;
    it->second.calls += 1;
    it->second.ms += ms;
  }
  void ResetTimes() {
    for (auto& kv : entries_)
      kv.second.calls = 0, kv.second.ms = 0.0;
  }
  void Clear() {
    entries_.clear();
    order_.clear();
  }

  /// One-paragraph runtime device report: op counts and measured ms per
  /// device, plus every op that is not on the NPU (name, kind, device).
  [[nodiscard]] std::string Summary() const {
    std::string out;
    for (Device d : {Device::kNpu, Device::kHost, Device::kGpu}) {
      out += std::string(DeviceName(d)) + ": " + std::to_string(CountOn(d)) +
             " ops " + std::to_string(static_cast<long>(MsOn(d))) + " ms; ";
    }
    for (const auto& kv : entries_) {
      if (kv.second.device != Device::kNpu)
        out += "\n  not on npu: " + kv.second.op + " (" + kv.second.kind +
               ", " + DeviceName(kv.second.device) + ")";
    }
    return out;
  }

  /// True when no op is declared on the host or the GPU.
  [[nodiscard]] bool AllOnNpu() const {
    for (const auto& kv : entries_) {
      if (kv.second.device != Device::kNpu)
        return false;
    }
    return true;
  }
  [[nodiscard]] double MsOn(Device d) const {
    double ms = 0;
    for (const auto& kv : entries_) {
      if (kv.second.device == d)
        ms += kv.second.ms;
    }
    return ms;
  }
  [[nodiscard]] std::size_t CountOn(Device d) const {
    std::size_t n = 0;
    for (const auto& kv : entries_)
      n += kv.second.device == d ? 1 : 0;
    return n;
  }
  [[nodiscard]] std::vector<PlacementEntry> Entries() const {
    std::vector<PlacementEntry> out;
    for (const auto& name : order_)
      out.push_back(entries_.at(name));
    return out;
  }
  /// One line per op: "name kind device calls ms".
  [[nodiscard]] std::string Format() const {
    std::string s;
    for (const auto& e : Entries()) {
      s += e.op + " " + e.kind + " " + DeviceName(e.device) +
           " calls=" + std::to_string(e.calls) + " ms=" + std::to_string(e.ms) +
           "\n";
    }
    return s;
  }

private:
  std::map<std::string, PlacementEntry> entries_;
  std::vector<std::string> order_;
};

}  // namespace mbufo::core::npu::engine