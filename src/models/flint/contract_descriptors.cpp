#include "src/models/flint/contract_descriptors.hpp"

#include "src/models/flint/engine.hpp"

namespace mbufo::models::flint {

core::engine::AttentionGeometry DescribeAttentionGeometry(const Model& model) {
  const auto& cfg = model.weights().config;
  core::engine::AttentionGeometry g;
  for (std::uint32_t l = 0; l < cfg.num_layers; ++l) {
    core::engine::AttentionGroup a;
    a.heads = cfg.num_q_heads;
    a.kv_heads = cfg.num_kv_heads;
    a.head_dim = cfg.head_dim;
    a.window = cfg.is_swa_layer[l] ? cfg.sliding_window : 0U;
    a.sink = true;
    g.AddLayer(a);
  }
  return g;
}

core::engine::AttentionKernelInfo DescribeAttentionKernels() {
  core::engine::AttentionKernelInfo k;
  k.decode = {
      core::engine::AttentionKernelOrigin::kCore,
      "core flash_sink decode (d=128, learned per-head sinks, SWA-513/Full)",
      "",
      "",
      true,
      core::engine::SplitKOrigin::kCore,
      ""};
  k.prefill = {
      core::engine::AttentionKernelOrigin::kCore,
      "core flash_wmma_gqa prefill (d=128, learned per-head sinks, SWA-513/Full)",
      "",
      "",
      true,
      core::engine::SplitKOrigin::kCore,
      ""};
  return k;
}

core::engine::KvSupport DescribeKvSupport() {
  core::engine::KvSupport kv;
  kv.native_modes = core::engine::kKvAllFive;
  kv.default_fallback = core::engine::KvMode::kK8V4;
  return kv;
}

core::engine::MoeGeometry DescribeMoeGeometry(const Model& model) {
  const auto& w = model.weights();
  const auto& cfg = w.config;
  core::engine::MoeGeometry g;
  g.experts = cfg.expert_count;
  g.top_k = cfg.expert_used_count;
  g.hidden = cfg.hidden_size;
  g.expert_ff = cfg.expert_ffn_size;
  g.shared_ff = cfg.shared_expert_ffn_size;
  for (const auto& l : w.layers) {
    if (!l.is_moe) continue;
    g.AddLayer(static_cast<int>(l.ffn_gate_exps.type),
               static_cast<int>(l.ffn_up_exps.type),
               static_cast<int>(l.ffn_down_exps.type));
  }
  return g;
}

core::engine::MoeKernelInfo DescribeMoeKernels() {
  core::engine::MoeKernelInfo k;
  k.origin = core::engine::MoeKernelOrigin::kCoreRowDot;
  k.gate_up_kernel = "core LaunchDecodeMoeKQuant / RoutedF16Gemm";
  k.down_kernel = "core LaunchDecodeMoeKQuant / RoutedF16Gemm";
  k.masks_inactive_slots = true;
  k.graph_capture_safe = true;
  return k;
}

core::engine::ContinuationDeclaration DescribeContinuation() {
  using core::engine::ContinuationFeature;
  return {
      ContinuationFeature::Yes(),
      ContinuationFeature::Yes(),
      ContinuationFeature::Yes(),
  };
}

}  // namespace mbufo::models::flint
