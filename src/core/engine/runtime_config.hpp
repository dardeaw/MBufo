#ifndef MBUFO_CORE_ENGINE_RUNTIME_CONFIG_HPP_
#define MBUFO_CORE_ENGINE_RUNTIME_CONFIG_HPP_

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

namespace mbufo::core::engine {

/// Typed KV cache options passed explicitly from serving resolution into model
/// loaders, replacing implicit process-global environment propagation.
struct KvRuntimeConfig {
  std::string mode = "k8v4";
  std::optional<bool> key_4bit;
  std::optional<bool> value_4bit;
  std::uint32_t key_rotate_mode = 2;  // 0=off, 1=all, 2=adaptive
};

/// Typed scheduler / shared-prefix defaults for runtime policy convergence.
struct SchedulerRuntimeConfig {
  std::size_t shared_prefix_min_tokens = 64;
  std::size_t shared_checkpoint_slack_tokens = 4;
};

/// Canonical typed runtime configuration surface for progressive B-2 env
/// convergence. Subsystems migrate fields here one batch at a time under the
/// contract_audit.py behavioral env regression cap.
struct RuntimeConfig {
  KvRuntimeConfig kv;
  SchedulerRuntimeConfig scheduler;
};

/// Reads process-level RuntimeConfig defaults once from the environment.
/// Subsystems consume typed fields from here instead of calling std::getenv
/// inside core headers or model loops.
[[nodiscard]] inline const RuntimeConfig& ProcessRuntimeConfig() {
  static const RuntimeConfig cfg = [] {
    RuntimeConfig out;
    if (const char* e = std::getenv("MBUFO_SHARED_CHECKPOINT_SLACK")) {
      const long n = std::atol(e);
      if (n >= 0) out.scheduler.shared_checkpoint_slack_tokens = static_cast<std::size_t>(n);
    }
    if (const char* e = std::getenv("MBUFO_SHARED_PREFIX_MIN")) {
      const long n = std::atol(e);
      if (n >= 1) out.scheduler.shared_prefix_min_tokens = static_cast<std::size_t>(n);
    }
    return out;
  }();
  return cfg;
}

}  // namespace mbufo::core::engine

#endif  // MBUFO_CORE_ENGINE_RUNTIME_CONFIG_HPP_
