#ifndef MBUFO_SERVER_KV_DEFAULTS_HPP_
#define MBUFO_SERVER_KV_DEFAULTS_HPP_

// Single source of truth for the default KV-cache quantization (frozen
// baseline change: q4 -> k8v4, 2026-12-13; k8v4 over k4v8 per
// docs/KV-V4.md decode KL/argmax at equal bytes). CLI (--kv-quant), the Admin
// API, and admin_ops defaults all reference kDefaultKvQuant so the three
// sites cannot drift apart again. Guarded by kv_defaults_test.

#include <string_view>

namespace mbufo::server {

/// Frozen default KV mode. k8v4 = 8-bit keys + 4-bit values on the
/// blocked-Q8 codec (passed explicitly via ModelOptions::kv_key_4bit/kv_value_4bit).
inline constexpr std::string_view kDefaultKvQuant = "k8v4";

/// Frozen default K4 key rotation (MBUFO_KV_Q4_ROT). Hadamard+sign
/// rotation keeps 4-bit key outliers from collapsing a block's scale;
/// adaptive mode 2 rotates only blocks with peak/RMS > 3.5 and is the
/// shipped code default (unset env -> adaptive), so a release without
/// any environment setup still gets it. The kernel-side parser is
/// KvKeyRotateModeFor in core/compute/attention/blocked_kv.hpp; this
/// constant only records the frozen product default next to the KV one.
inline constexpr std::string_view kDefaultKvKeyRotation = "adaptive";

/// KV mode applied when a load supplies no kv value. Only MLA
/// compressed-latent architectures (deepseek4, deepseek41) fall back to
/// their native fixed mode ("f16"); every other GPU chat engine accepts the
/// frozen default. Explicitly supplied values are never rewritten here
/// (unsupported explicit values still error).
[[nodiscard]] inline std::string_view DefaultKvQuantForArchitecture(
    std::string_view arch) {
  if (arch == "deepseek4" || arch == "deepseek4-dspark" ||
      arch == "deepseek41" || arch == "deepseek41-dspark" ||
      arch == "hy_v4_flash")
    return "f16";
  return kDefaultKvQuant;
}

}  // namespace mbufo::server

#endif  // MBUFO_SERVER_KV_DEFAULTS_HPP_
