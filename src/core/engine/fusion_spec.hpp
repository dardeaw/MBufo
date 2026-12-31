#ifndef MBUFO_CORE_ENGINE_FUSION_SPEC_HPP_
#define MBUFO_CORE_ENGINE_FUSION_SPEC_HPP_

// The declarative part of the Fusion contract (fusion_contract.hpp): plain data
// and its validation, without HIP or NPU headers, so every build checks it.

#include <cstdint>
#include <string>
#include <vector>

namespace mbufo::core::engine {

/// One fixed-shape prefill projection group (e.g. q/k/v/gate sharing an input,
/// or o projection, or future dense FFN gate/up/down).
struct FusionGroupShape {
  std::string name;  ///< logical group name, e.g. "qkv_gate", "attn_o"
  std::uint32_t tokens{2048};  ///< aligned prefill chunk width
  std::uint32_t k{0};          ///< shared input dimension
  std::uint32_t n_tile{1024};  ///< NPU tile width
  std::uint32_t total_n{
      0};  ///< sum of output cols packed into 1 contiguous W/C BO
  std::uint32_t member_count{1};  ///< number of projections fused in this group
  std::uint32_t layers{0};  ///< number of physical layers carrying this group
  bool packed_3bo{true};  ///< true = 1xA + 1xW + 1xC BO (Windows <= 6 BO safe)
};

/// Declarative Fusion specification exposed by a model (checked at load time
/// and by contract audits without requiring a GPU or NPU).
struct FusionSpec {
  std::vector<FusionGroupShape> groups;
  std::uint32_t min_tokens{1536};
  bool supports_bank{false};  ///< supports front/back chunk interleaving
  bool supports_split_experts{false};  ///< supports disjoint MoE expert offload
  std::uint64_t extra_resident_bytes{
      0};                     ///< estimated NPU packed W + staging bytes
  std::string kernel_family;  ///< required IRON/XRT asset family name
};

struct FusionContractReport {
  std::vector<std::string> problems;
  [[nodiscard]] bool ok() const noexcept { return problems.empty(); }
};

/// Structural validation of a declared FusionSpec (no GPU/NPU required).
[[nodiscard]] inline FusionContractReport ValidateFusionSpec(
    const FusionSpec& spec) {
  FusionContractReport r;
  if (spec.kernel_family.empty()) {
    r.problems.push_back("fusion: kernel_family must not be empty");
  }
  if (spec.groups.empty()) {
    r.problems.push_back("fusion: at least one FusionGroupShape is required");
  }
  for (const auto& g : spec.groups) {
    if (g.name.empty()) {
      r.problems.push_back("fusion: group name must not be empty");
    }
    if (g.tokens == 0 || g.k == 0 || g.n_tile == 0 || g.total_n == 0) {
      r.problems.push_back("fusion: group '" + g.name + "' has zero dimension");
    }
    if (g.member_count == 0 || g.layers == 0) {
      r.problems.push_back("fusion: group '" + g.name +
                           "' must have member_count > 0 and layers > 0");
    }
    if (!g.packed_3bo && g.member_count > 2) {
      r.problems.push_back(
          "fusion: group '" + g.name +
          "' with >2 members must use packed_3bo (Windows 6-BO limit)");
    }
  }
  return r;
}

}  // namespace mbufo::core::engine

#endif  // MBUFO_CORE_ENGINE_FUSION_SPEC_HPP_
