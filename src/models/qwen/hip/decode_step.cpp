#if defined(ENGINE_ENABLE_HIP)
#include <cstdlib>
#include "src/core/compute/attention/flash_decode_kernel.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/engine_adapter.hpp"

#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/blocked_q8.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include <stdexcept>

#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/moe.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/modules/modules.hpp"

namespace mbufo::hip {

void EmitDecodeRouteTelemetry(const models::QwenModelWeights& weights,
                              const QwenExecutionPolicy& policy) {
  if (!detail::DispatchTelemetryEnabled()) {
    return;
  }
  for (std::uint32_t layer_index = 0; layer_index < weights.config.num_layers;
       ++layer_index) {
    const auto& layer = weights.layers[layer_index];
    const auto resolution = ResolveQwenLayerRouteWithReasons(
        policy, QwenExecutionMode::kDecode, layer.is_full_attention);
    detail::EmitQwenRouteResolution(
        "decode", layer_index, layer.is_full_attention ? "attention" : "ssm",
        resolution.plan.Fingerprint(),
        static_cast<std::uint32_t>(resolution.rejected));
  }
}

struct QwenDecodeAux {
  float* q_data;
  float* k_data;
  float* v_data;
  float* gate_data;
  float* out_data;
  float* splitk_data;
  float* kv_cache;
  std::uint16_t* kv_f16;
  std::uint8_t* blocked_k;
  std::uint8_t* blocked_v;
  float* splitk_qtile;
  const std::uint32_t* d_in_pos;
  std::size_t total_k;
  std::uint32_t attn_layer_idx;
  std::uint32_t max_context;
  std::size_t blocked_layer_bytes_k;
  std::size_t blocked_layer_bytes_v;
  std::size_t sequence_length;
  std::uint32_t heads;
  std::uint32_t kv_heads;
  std::uint32_t head_dim;
  std::uint32_t k_block_bytes;
  std::uint32_t v_block_bytes;
  bool blocked_path;
  bool blocked_splitk;
  bool use_split_k_decode;
  bool fused_qknorm_rope_kv;
};

class QwenFlashDecodeKernel final
    : public ::mbufo::core::compute::flash_sink::IFlashDecodeKernel {
 public:
  [[nodiscard]] bool Decode(
      const ::mbufo::core::compute::flash_sink::FlashDecodeArgs& a) const override {
    const auto* aux = static_cast<const QwenDecodeAux*>(a.aux);
    auto* stream = static_cast<hipStream_t>(a.stream);
      // Softmax Attention + Gating
      if (aux->blocked_path) {
        // Blocked direct-read (fused dequant, 1/sqrt(d) scale, no F16
        // staging) plus the SiLU gate; single-split, so no merge pass.
        // Split-K stays on the F16 path only.
        ReadQwenBlockedAttention(
            aux->q_data,
            aux->blocked_k +
                static_cast<std::size_t>(aux->attn_layer_idx) *
                    aux->blocked_layer_bytes_k,
            aux->blocked_v +
                static_cast<std::size_t>(aux->attn_layer_idx) *
                    aux->blocked_layer_bytes_v,
            aux->gate_data, aux->out_data, 1, aux->d_in_pos,
            aux->heads, aux->kv_heads,
            aux->head_dim, stream,
            aux->blocked_splitk ? static_cast<std::uint32_t>(aux->sequence_length) : 0U,
            aux->blocked_splitk ? aux->splitk_qtile : nullptr,
            aux->blocked_splitk ? 8 * detail::DecodeAttentionScratchElements(
                                     aux->heads, aux->head_dim) *
                                 sizeof(float)
                           : 0,
            aux->k_block_bytes, aux->v_block_bytes);
      } else if (aux->use_split_k_decode) {
        LaunchAttention(
            aux->q_data, aux->k_data,
            aux->v_data, aux->gate_data,
            aux->kv_cache, OffsetIfPresent(aux->kv_cache, aux->total_k),
            aux->kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(aux->kv_f16), aux->total_k),
            aux->out_data, aux->attn_layer_idx, a.start_pos, aux->max_context,
            aux->heads, aux->kv_heads,
            aux->head_dim, stream, aux->splitk_data,
            aux->fused_qknorm_rope_kv);
      } else {
        LaunchAttention(
            aux->q_data, aux->k_data,
            aux->v_data, aux->gate_data,
            aux->kv_cache, OffsetIfPresent(aux->kv_cache, aux->total_k),
            aux->kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(aux->kv_f16), aux->total_k),
            aux->out_data, aux->attn_layer_idx, aux->d_in_pos,
            aux->max_context, aux->heads,
            aux->kv_heads, aux->head_dim, stream,
            aux->fused_qknorm_rope_kv);
      }

    return true;
  }
  [[nodiscard]] std::string_view Name() const override {
    return "qwen_blocked_splitk";
  }
};

void ExecuteDecodeStep(QwenGpuArena& arena,
                       const models::QwenModelWeights& weights,
                       const QwenExecutionPolicy& policy,
                       tokenization::TokenId token_id, std::uint32_t pos,
                       bool compute_logits,
                       QwenRecurrentStateIo recurrent_state,
                       models::qwen::vision::DeviceInput* image_input) {
  const auto* rope = image_input != nullptr ? image_input->rope() : nullptr;
  (void)token_id;
  const auto& config = weights.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  auto scratch = arena.GetScratchView();
  auto& decode_scratch = scratch.decode;
  auto& attention_scratch = scratch.attention;
  auto& ssm_scratch = scratch.ssm;
  auto& ffn_scratch = scratch.ffn;
  const std::size_t sequence_length = static_cast<std::size_t>(pos) + 1;
  // Blocked-Q8 decode read: row-chunk Split-K by default (MBUFO_QWEN_BLOCKED_NO_SPLITK=1 restores the single-block scan, whose
  // 16 blocks leave most CUs idle at long context). Past 128 tokens this step already runs outside the HIP graph
  // (use_split_k_decode below); a graph captured below that replays correctly because a row of up to 128 keys is one chunk.
  static const bool kNoBlockedSplitK = std::getenv("MBUFO_QWEN_BLOCKED_NO_SPLITK") != nullptr;
  const bool blocked_splitk = !kNoBlockedSplitK && policy.UsesBlockedAttentionKv() && arena.d_split_k_qtile != nullptr;
  const bool use_split_k_decode = detail::IsSplitKDecodeAttentionSupported(
      sequence_length, config.num_attention_heads, config.num_key_value_heads,
      config.head_dim);

  // GPU parameter buffers
  const std::uint32_t* d_in_token = decode_scratch.prompt_tokens.data();
  const std::uint32_t* d_in_pos = decode_scratch.prompt_tokens.data() + 1;
  auto* d_out_token = decode_scratch.sampled_token.data();

  // 1. Embedding lookup
  LaunchEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                        d_in_token, decode_scratch.hidden.data(), hidden_size,
                        arena.stream);

  if (image_input != nullptr)
    image_input->Inject(decode_scratch.hidden.data(), pos, 1, hidden_size, 1,
                        arena.stream);

  // 2. Layer stack
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    const auto& layer = weights.layers[l];
    const auto route_plan = ResolveQwenLayerRoute(
        policy, QwenExecutionMode::kDecode, layer.is_full_attention);
    // §4.2: the shared prequant scratch rides the module context so the
    // module-routed GEMVs (attn_output, ffn_down) use the caller arena; the
    // buffer is allocated outside graph capture, capture only uses it.
    const mbufo::models::qwen::HipModuleContext module_ctx(
        static_cast<void*>(arena.stream), l, pos, arena.d_preq_q81,
        arena.preq_q81_bytes);

    {
      // Pre-RMSNorm, routed through the norm module (HIP backend). Same
      // kernel, same args, same arena slices (d_hidden in, d_normed out);
      // behavior identical to the former inline `LaunchRMSNorm` call.
      const auto norm_view =
          mbufo::models::qwen::MakeAttnNormView(layer, config);
      mbufo::models::qwen::NormForward(
          module_ctx, norm_view, decode_scratch.hidden, decode_scratch.normed);
    }

    if (layer.is_full_attention) {
      // Full attention path
      const std::size_t total_k = arena.GetAttentionKvPlaneElements();
      const std::uint32_t attn_layer_idx = l / config.full_attention_interval;

      LaunchFusedQKVProjections(
          layer.attn_q.data, layer.attn_q.type, layer.attn_k.data,
          layer.attn_k.type, layer.attn_v.data, layer.attn_v.type,
          decode_scratch.normed.data(), ssm_scratch.qkv.data(),
          attention_scratch.k.data(), attention_scratch.v.data(),
          q_projection_size, kv_size, hidden_size, arena.stream);
      // De-interleave Q and Gate from attn_q projection
      LaunchUnpackQG(ssm_scratch.qkv.data(), attention_scratch.q.data(),
                     ssm_scratch.gate.data(), config.num_attention_heads,
                     config.head_dim, arena.stream);

      // QK-Norm + RoPE + KV-cache write fused into one kernel
      // (opt-c010-qk-rope-kv). The unfused chain stays wired behind the
      // policy toggle as the independent reference.
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (fused_qknorm_rope_kv) {
        LaunchFusedQKNormRoPEKvWrite(
            attention_scratch.q.data(), attention_scratch.k.data(),
            attention_scratch.v.data(),
            static_cast<const float*>(layer.attn_q_norm.data),
            static_cast<const float*>(layer.attn_k_norm.data),
            attention_scratch.q.data(), attention_scratch.k.data(),
            arena.d_kv_cache, OffsetIfPresent(arena.d_kv_cache, total_k),
            arena.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(arena.d_attention_kv_f16), total_k),
            attn_layer_idx, d_in_pos, arena.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, config.rotary_dim, config.rope_theta, 1e-6F,
            arena.stream, rope);
      } else {
        if (!layer.attn_q_norm.empty()) {
          LaunchPerHeadRMSNorm(
              attention_scratch.q.data(),
              static_cast<const float*>(layer.attn_q_norm.data),
              attention_scratch.q.data(), config.num_attention_heads,
              config.head_dim, 1e-6F, arena.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchPerHeadRMSNorm(
              attention_scratch.k.data(),
              static_cast<const float*>(layer.attn_k_norm.data),
              attention_scratch.k.data(), config.num_key_value_heads,
              config.head_dim, 1e-6F, arena.stream);
        }

        // RoPE (using device pos pointer for graph capture invariance)
        LaunchRoPE(attention_scratch.q.data(), attention_scratch.k.data(),
                   config.num_attention_heads, config.num_key_value_heads,
                   config.head_dim, config.rotary_dim, d_in_pos,
                   config.rope_theta, arena.stream, rope);
      }

      // Blocked-Q8 sidecar (q8 policy only): the fused/unfused write above
      // keeps the F16 plane canonical, and the same final rows are appended
      // to the layer's blocked cache here. Both branches leave the final
      // rows in attention_scratch.k/v.
      if (policy.UsesBlockedAttentionKv()) {
        WriteQwenBlockedKv(
            attention_scratch.k.data(), attention_scratch.v.data(),
            arena.d_attention_kv_blocked_k +
                static_cast<std::size_t>(attn_layer_idx) *
                    arena.BlockedKvLayerBytesK(),
            arena.d_attention_kv_blocked_v +
                static_cast<std::size_t>(attn_layer_idx) *
                    arena.BlockedKvLayerBytesV(),
            1, config.num_key_value_heads, config.head_dim, d_in_pos,
            arena.stream, policy.KeyBlockBytes(), policy.ValueBlockBytes(),
            policy.KeyRange(), policy.ValueRange());
      }

      {
        const QwenDecodeAux aux{
            attention_scratch.q.data(), attention_scratch.k.data(),
            attention_scratch.v.data(), ssm_scratch.gate.data(),
            ssm_scratch.out.data(), attention_scratch.split_k.data(),
            arena.d_kv_cache,
            static_cast<std::uint16_t*>(arena.d_attention_kv_f16),
            arena.d_attention_kv_blocked_k, arena.d_attention_kv_blocked_v,
            arena.d_split_k_qtile, d_in_pos, total_k, attn_layer_idx,
            arena.GetMaxContext(), arena.BlockedKvLayerBytesK(),
            arena.BlockedKvLayerBytesV(), sequence_length,
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, policy.KeyBlockBytes(), policy.ValueBlockBytes(),
            policy.UsesBlockedAttentionKv(), blocked_splitk,
            use_split_k_decode, fused_qknorm_rope_kv};
        (void)::mbufo::models::qwen::DecodeKernel().Decode(
            {aux.q_data, aux.k_data, aux.v_data, nullptr, aux.out_data, 1, pos,
             pos + 1, config.num_attention_heads, config.num_key_value_heads,
             config.head_dim, 0, 1.0F, arena.stream, aux.splitk_data, 0,
             &aux});
      }
      // Output projection, routed through the quant_gemm module (HIP
      // backend). Same kernel, same args, same arena slices (d_ssm_out in,
      // d_attn_out out); behavior-identical to the former inline `LaunchGEMV`.
      mbufo::models::qwen::QuantGemm(
          module_ctx, layer.attn_output, ssm_scratch.out.first(attention_size),
          hidden_size, attention_size, attention_scratch.output);
    } else {
      // SSM path

      LaunchFusedSSMInputProjections(
          layer.attn_qkv.data, layer.attn_qkv.type, layer.attn_gate.data,
          layer.attn_gate.type, layer.ssm_alpha.data, layer.ssm_alpha.type,
          layer.ssm_beta.data, layer.ssm_beta.type,
          decode_scratch.normed.data(), ssm_scratch.qkv.data(),
          ssm_scratch.gate.data(), ssm_scratch.alpha.data(),
          ssm_scratch.beta.data(), hidden_size, ssm_qkv_size, ssm_inner_size,
          time_step_rank, arena.stream);
      LaunchSSMConvRecurrence(
          ssm_scratch.qkv.data(),
          static_cast<const float*>(layer.ssm_conv1d.data), recurrent_state,
          ssm_scratch.conv_out.data(), ssm_scratch.alpha.data(),
          ssm_scratch.beta.data(), static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data),
          static_cast<const float*>(layer.ssm_norm.data),
          ssm_scratch.gate.data(), ssm_scratch.out.data(),
          config.SsmLayerIndex(l), ssm_qkv_size, config.ssm_group_count,
          config.ssm_time_step_rank, config.ssm_state_size,
          config.SsmValueSize(), arena.stream, arena.GetSsmReplayCapture(),
          arena.GetRecurrentStateStorage());

      LaunchGEMV(layer.ssm_out.data, layer.ssm_out.type, ssm_scratch.out.data(),
                 attention_scratch.output.data(), hidden_size, ssm_inner_size,
                 arena.stream, arena.d_preq_q81, arena.preq_q81_bytes);
    }

    {
      mbufo::models::qwen::ResidualAdd(module_ctx, decode_scratch.hidden,
                                      attention_scratch.output);

      {
        // FFN Pre-RMSNorm
        LaunchRMSNorm(decode_scratch.hidden.data(),
                      static_cast<const float*>(layer.ffn_norm.data),
                      decode_scratch.normed.data(), hidden_size, 1e-6F,
                      arena.stream);
      }
    }

    // Fused SwiGLU FFN (routed MoE on qwen35moe layers)
    if (layer.is_moe) {
      std::string moe_error;
      if (!MoeForwardHip(config, layer, decode_scratch.normed.data(), nullptr,
                         ffn_scratch.out.data(), 1, arena.GetMoeScratchView(),
                         arena.stream, arena.hipblas_handle,
                         arena.d_preq_q81, arena.preq_q81_bytes, &moe_error)) {
        throw std::runtime_error("Qwen MoE decode failed: " + moe_error);
      }
    } else {
      // Non-fused FFN, routed through the module. Same fused SwiGLU kernel +
      // same down GEMV as the former inline calls; behavior identical. The
      // module reads the arena device spans (x = d_normed, act_scratch =
      // d_ffn_act, out = d_ffn_out) directly.
      const auto ffn_view = mbufo::models::qwen::MakeFfnView(layer, config);
      mbufo::models::qwen::FfnForward(
          module_ctx, ffn_view, decode_scratch.normed, ffn_scratch.gate,
          ffn_scratch.up, ffn_scratch.activation, ffn_scratch.out);
    }

    // Residual Add
    mbufo::models::qwen::ResidualAdd(module_ctx, decode_scratch.hidden,
                                    ffn_scratch.out);

    if (const auto tap_index = arena.GetTargetLayerCaptureIndex(l);
        tap_index.has_value()) {
      HIP_CHECK(hipMemcpyAsync(
          arena.d_target_layer_features + (*tap_index * hidden_size),
          decode_scratch.hidden.data(), hidden_size * sizeof(float),
          hipMemcpyDeviceToDevice, arena.stream));
    }
  }

  if (compute_logits) {
    // 3. Final Output Norm
    LaunchRMSNorm(decode_scratch.hidden.data(),
                  static_cast<const float*>(weights.output_norm.data),
                  decode_scratch.normed.data(), hidden_size, 1e-6F,
                  arena.stream);

    // 4. LM Head Logits GEMV on final token
    LaunchGEMV(weights.output.data, weights.output.type,
               decode_scratch.normed.data(), decode_scratch.logits.data(),
               vocab_size, hidden_size, arena.stream, arena.d_preq_q81,
               arena.preq_q81_bytes);

    // 5. Parallel GPU Argmax
    LaunchBatchedGPUArgmax(decode_scratch.logits.data(), d_out_token, 1,
                           vocab_size, ffn_scratch.out, arena.stream);
  }
}

}  // namespace mbufo::hip

const ::mbufo::core::compute::flash_sink::IFlashDecodeKernel&
::mbufo::models::qwen::DecodeKernel() {
  static const ::mbufo::hip::QwenFlashDecodeKernel kInstance;
  return kInstance;
}
#endif  // defined(ENGINE_ENABLE_HIP)
