#if defined(ENGINE_ENABLE_HIP)
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

#include "src/core/compute/attention/attention_dispatcher.hpp"
#include "src/core/compute/attention/flash_wmma_gqa.hpp"
#include "src/core/compute/attention/flash_wmma_large.hpp"
#include "src/core/compute/attention/fused_fa_gqa128.hpp"
#include "src/core/hip/detail/dispatch_telemetry.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/gemm_route.hpp"
#include "src/models/qwen/hip/blocked_q8.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/moe.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/models/qwen/hip/ops/prefill_fp16.hpp"

namespace mbufo::hip {
namespace {
bool UseQwen27bFp16Prefill(const models::QwenModelWeights& weights,
                           std::size_t batch) {
  const auto& config = weights.config;
  // Large Qwen27B low-bit prefill is qualified independently from the Q8
  // target and from the small-batch decode/verification kernels.
  // ROCmFP4's sub-threshold fallback (dequantize whole weight -> BF16 scratch
  // -> hipBLASLt) re-dequantizes ALL weights on every forward: a ~2.4s fixed
  // cost that dominates short prompts (measured on gfx1151: 13-token TTFT 2.5s
  // vs 0.7s on the in-kernel-decode FP16 WMMA path, which is bit-identical to
  // the fallback from batch 13 up). So FP4 uses WMMA for essentially all
  // prefill; only sub-8-token prompts (rare) fall back. Other low-bit types
  // keep 1024 because their fallback is already the fast int8 WMMA.
  // MBUFO_HALF_PREFILL_MIN_BATCH overrides for tuning.
  static const std::size_t kEnvMin = [] {
    const char* e = std::getenv("MBUFO_HALF_PREFILL_MIN_BATCH");
    const unsigned long v = e ? std::strtoul(e, nullptr, 10) : 0UL;
    return v >= 2UL ? static_cast<std::size_t>(v) : 0UL;
  }();
  const bool fp4 =
      !weights.layers.empty() &&
      (weights.layers[0].ffn_gate.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
       weights.layers[0].ffn_gate.type == core::GgmlType::kQ4_0_ROCMFP4);
  const std::size_t kMinBatch = kEnvMin ? kEnvMin : (fp4 ? 8UL : 1024UL);
  if (batch < kMinBatch || config.hidden_size != 5120 ||
      config.intermediate_size != 17408 || config.num_layers != 64 ||
      config.AttentionSize() != 6144 || config.ssm_inner_size != 6144)
    return false;
  const auto supported = [](const models::QwenTensorRef& tensor) {
    return tensor.type == core::GgmlType::kQ8_0 ||
           detail::IsNativeWmmaQuant(tensor.type) ||
           tensor.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
           tensor.type == core::GgmlType::kQ4_0_ROCMFP4;
  };
  bool low_bit_ffn = false;
  for (const auto& layer : weights.layers) {
    if (!supported(layer.ffn_gate) || !supported(layer.ffn_up) ||
        !supported(layer.ffn_down))
      return false;
    low_bit_ffn |= detail::IsNativeWmmaQuant(layer.ffn_gate.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_up.type) ||
                   detail::IsNativeWmmaQuant(layer.ffn_down.type) ||
                   layer.ffn_gate.type == core::GgmlType::kQ4_0_ROCMFP4_FAST ||
                   layer.ffn_gate.type == core::GgmlType::kQ4_0_ROCMFP4;
    if (layer.is_full_attention) {
      if (!supported(layer.attn_q) || !supported(layer.attn_k) ||
          !supported(layer.attn_v) || !supported(layer.attn_output))
        return false;
    } else if (!supported(layer.attn_qkv) || !supported(layer.attn_gate) ||
               !supported(layer.ssm_alpha) || !supported(layer.ssm_beta) ||
               !supported(layer.ssm_out))
      return false;
  }
  return low_bit_ffn;
}

// Fused GQA flash prefill (core fused_fa_gqa128) for the exact (16Q, 8KV,
// d=128) dense geometry (e.g. Qwen3-Embedding): route through the shared
// attention dispatcher; anything the dispatcher does not route (or the
// launcher refuses) returns false and the caller keeps the existing
// wmma -> tiled -> baseline chain. MBUFO_ATTN_DISPATCH=0 forces legacy.
bool TryLaunchFusedFaGqa128(
    const float* q, const float* k, const float* v, const float* gate,
    float* k_cache, float* v_cache, void* k_cache_f16, void* v_cache_f16,
    float* out_context, std::uint32_t layer_idx, std::uint32_t start_pos,
    std::size_t batch_size, std::uint32_t max_context,
    std::uint32_t num_heads, std::uint32_t num_kv_heads,
    std::uint32_t head_dim, hipStream_t stream, bool skip_kv_write) {
  namespace attn_disp = mbufo::core::compute::attention_dispatcher;
  attn_disp::AttentionDispatchInput din;
  din.q_len = static_cast<std::uint32_t>(batch_size);
  din.kv_len = start_pos + static_cast<std::uint32_t>(batch_size);
  din.head_dim = head_dim;
  din.heads = num_heads;
  din.kv_heads = num_kv_heads;
  din.k_codec = attn_disp::DispatchCodec::kF16;
  din.v_codec = attn_disp::DispatchCodec::kF16;
  if (attn_disp::RouteAttention(
          din, attn_disp::AttentionDispatchPolicy::WithEnvDefaults()) !=
      attn_disp::AttentionRoute::kFusedFaGqa128) {
    return false;
  }
  return mbufo::core::compute::fused_fa_gqa128::LaunchFusedFaGqa128(
      q, k, v, gate, k_cache, v_cache, k_cache_f16, v_cache_f16, out_context,
      layer_idx, start_pos, batch_size, max_context, num_heads, num_kv_heads,
      head_dim, stream, skip_kv_write);
}

// head_dim 128 dense prefill (Qwen3-Embedding / Qwen3-Reranker, small Qwen3 decoders): the core WMMA flash kernel over the F16 plane
// the fused QK-norm/RoPE kernel already filled. It replaces the fused-FA kernel, which ran at ~3 TFLOPs on these shapes and took 42%
// of an embedding request. MBUFO_QWEN_NO_WMMA128=1 keeps the previous route.
bool TryLaunchFlashWmma128(const float* q, void* kv_f16, std::size_t total_k, float* out, const float* q_gate,
                           std::uint32_t attn_layer_idx, std::uint32_t start_pos, std::size_t batch_size,
                           std::uint32_t max_context, std::uint32_t heads, std::uint32_t kv_heads,
                           std::uint32_t head_dim, bool kv_written, hipStream_t stream) {
  if (head_dim != 128 || !kv_written || kv_f16 == nullptr || std::getenv("MBUFO_QWEN_NO_WMMA128") != nullptr ||
      !mbufo::core::compute::flash_wmma_gqa::IsFlashWmmaSupported(heads, kv_heads, head_dim)) {
    return false;
  }
  const std::size_t layer_off =
      static_cast<std::size_t>(attn_layer_idx) * max_context * static_cast<std::size_t>(kv_heads) * head_dim;
  const auto* k = static_cast<const __half*>(kv_f16) + layer_off;
  const auto* v = reinterpret_cast<const __half*>(static_cast<const std::uint16_t*>(kv_f16) + total_k) + layer_off;
  if (!mbufo::core::compute::flash_wmma_gqa::FlashWmmaPrefill(
          q, k, v, nullptr, out, static_cast<std::uint32_t>(batch_size), start_pos, heads, kv_heads, head_dim, 0,
          1.0F / std::sqrt(static_cast<float>(head_dim)), stream)) {
    return false;
  }
  if (q_gate != nullptr) {
    LaunchSigmoidGateMultiply(out, q_gate, batch_size * heads * head_dim, stream);
  }
  return true;
}
}  // namespace

tokenization::TokenId QwenGpuExecutor::ForwardPromptChunk(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::uint32_t start_pos, bool compute_logits) {
  if (prompt_tokens.empty())
    return 0;
  PromptLane lane{.executor = this,
                  .start_pos = start_pos,
                  .rows = prompt_tokens.size(),
                  .compute_logits = compute_logits};
  ForwardPromptRows(prompt_tokens, std::span(&lane, 1));
  return lane.next;
}

void QwenGpuExecutor::ForwardPromptRows(
    std::span<const tokenization::TokenId> prompt_tokens,
    std::span<PromptLane> lanes) {
  CheckReset();
  const auto& config = weights_.config;
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t batch_size = prompt_tokens.size();
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  const float eps = 1e-6F;

  if (batch_size > arena_.GetMaxBatch()) {
    throw std::length_error("prompt chunk exceeds the GPU batch length");
  }
  std::array<models::qwen::ContinuationWrite, kMaxPromptLanes> writes;
  for (std::size_t i = 0; i < lanes.size(); ++i) {
    const auto& lane = lanes[i];
    const auto end = lane.start_pos + static_cast<std::uint32_t>(lane.rows);
    lane.executor->arena_.EnsureKvRows(end);
    writes[i].Begin(lane.executor->continuation_hooks_, lane.start_pos, end);
    lane.executor->arena_.PrepareKvWrite(lane.start_pos, end);
  }
  arena_.SettleKvRows();
  auto scratch = arena_.GetScratchView(batch_size);
  // Blocked-Q8 sidecar (q8 policy only): device copy of the chunk base
  // position for the blocked write kernel. Prefill is eager, so one H2D
  // per chunk on the arena stream is safe (no graph capture here).
  if (policy_.UsesBlockedAttentionKv()) {
    for (const auto& lane : lanes)
      HIP_CHECK(hipMemcpyAsync(lane.executor->arena_.d_blocked_pos,
                               &lane.start_pos, sizeof(lane.start_pos),
                               hipMemcpyHostToDevice, arena_.stream));
  }
  const auto attention_workspace =
      arena_.GetScratchView(arena_.GetMaxBatch()).ffn;
  for (auto& lane : lanes) {
    auto& executor = *lane.executor;
    const std::size_t captured_layers =
        executor.arena_.GetTargetLayerCapture().size();
    lane.capture_offset = executor.h_prompt_hidden_.Size();
    if (executor.capture_prompt_hidden_ && captured_layers > 0)
      executor.h_prompt_hidden_.Resize(
          lane.capture_offset + lane.rows * captured_layers * hidden_size);
  }

  // 1. Copy prompt token IDs to GPU
  std::vector<std::uint32_t> host_tokens(prompt_tokens.begin(),
                                         prompt_tokens.end());
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));

  // 2. Batched Embedding lookup: d_hidden [B, hidden_size]
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      batch_size, hidden_size, arena_.stream);

  for (const auto& lane : lanes)
    lane.executor->vision_input_.Inject(
        scratch.decode.hidden.data() + lane.row * hidden_size, lane.start_pos,
        lane.rows, hidden_size, 1, arena_.stream);

  const bool half_prefill = UseQwen27bFp16Prefill(weights_, batch_size);
  const auto gemm_weight = [&](const models::QwenTensorRef& w,
                               const void* bf16_input, const float* fp32_input,
                               float* output, std::size_t m, std::size_t k,
                               const void* q8_act = nullptr) {
    if (half_prefill) {
      LaunchBatchedQuantGEMMFp16(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
      return;
    }
    // Phase C-3 note: prefill shapes stay on this legacy fine triage
    // (quant-direct WMMA / hipblas / exact-fp32 / dequant+hipblaslt). The
    // shared dispatcher only takes W8A8-varlen-covered shapes, which need
    // tiled-Q8 activations this path does not stage; the hipblaslt runner
    // stays declined (staged but unwired).
    const auto resolution = models::qwen::ResolveQwenGemmRoute(
        {.type = w.type,
         .batch_size = batch_size,
         .m = m,
         .k = k,
         .mode = models::qwen::QwenGemmMode::kHipPrefill});
    if (!resolution.accepted()) {
      std::abort();
    }
    switch (resolution.route) {
      case models::qwen::QwenGemmRoute::kHipPrefillF16DequantBf16: {
        LaunchDequantizeToBf16(w.type, w.data, arena_.d_weights_bf16, m * k,
                               arena_.stream);
        if (arena_.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024 &&
            arena_.hipblaslt_gemm->RunBf16(arena_.d_weights_bf16, bf16_input,
                                          output, batch_size, m, k,
                                          arena_.stream)) {
        } else if (batch_size == 1) {
          LaunchExactBf16GEMMFp32SmallBatch(arena_.d_weights_bf16, fp32_input,
                                            output, batch_size, m, k,
                                            arena_.stream);
        } else {
          LaunchHipblasGEMMBF16(arena_.hipblas_handle, arena_.d_weights_bf16,
                                bf16_input, output, batch_size, m, k,
                                arena_.stream);
        }
        return;
      }
      case models::qwen::QwenGemmRoute::kHipPrefillBf16Fp32:
        // Preserve FP32 activation precision and a fixed reduction order.
        LaunchExactBf16GEMMFp32SmallBatch(w.data, fp32_input, output,
                                          batch_size, m, k, arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillF32Blas:
        LaunchHipblasGEMM(arena_.hipblas_handle, w.data, false, fp32_input,
                          output, batch_size, m, k, arena_.d_scratch_bf16,
                          arena_.stream);
        return;
      case models::qwen::QwenGemmRoute::kHipPrefillQuantDirect: {
        if (w.type == core::GgmlType::kQ8_0 ||
            detail::IsNativeWmmaQuant(w.type)) {
          // Route Q8_0 and every K-quant/IQ format the UD-Q4_K_XL shard uses
          // through the native W-quant x A8 WMMA matrix-core kernel with zero
          // scratch dequantization. Without the second half of this condition
          // the K-quants fell into the branch below, which dequantizes the
          // whole weight matrix to a BF16 scratch buffer and then runs a BF16
          // hipBLASLt GEMM -- paying the dequant AND giving up the 2x matrix
          // -core throughput of the int8 path.
          if (q8_act != nullptr) {
            LaunchBatchedQuantGEMMPreQuantized(w.type, w.data, q8_act, output,
                                               batch_size, m, k, arena_.stream);
          } else {
            LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output,
                                   batch_size, m, k, arena_.stream);
          }
        } else if (batch_size > 1) {
          LaunchDequantizeToBf16(w.type, w.data, arena_.d_weights_bf16, m * k,
                                 arena_.stream);
          if (arena_.hipblaslt_gemm != nullptr && m >= 1024 && k >= 1024 &&
              arena_.hipblaslt_gemm->RunBf16(arena_.d_weights_bf16, bf16_input,
                                             output, batch_size, m, k,
                                             arena_.stream)) {
            // hipBLASLt executed successfully
          } else {
            LaunchHipblasGEMMBF16(arena_.hipblas_handle, arena_.d_weights_bf16,
                                  bf16_input, output, batch_size, m, k,
                                  arena_.stream);
          }
        } else {
          LaunchBatchedQuantGEMM(w.type, w.data, bf16_input, output, batch_size,
                                 m, k, arena_.stream);
        }
        return;
      }
      default:
        std::abort();
    }
  };

  // 3. Layer stack. One recurrent pass per chunk.
  for (auto& lane : lanes)
    lane.recurrent = lane.executor->arena_.BeginRecurrentWrite();
  for (std::uint32_t l = 0; l < config.num_layers; ++l) {
    PrefillLayerCheckpoint(l);
    const auto& layer = weights_.layers[l];
    // Cache updates retain every row. The final layer's query/FFN outputs
    // only feed the last token unless this layer is explicitly captured.
    // Keep its original 256-token GEMM tile, including the original tail mask
    // and FP16 rounding boundaries.
    const bool final_output_tile =
        lanes.size() == 1 && half_prefill && l + 1 == config.num_layers &&
        (!capture_prompt_hidden_ ||
         (!arena_.GetTargetLayerCapture().empty() &&
          !arena_.GetTargetLayerCaptureIndex(l).has_value()));
    const std::size_t output_first_row =
        final_output_tile ? ((batch_size - 1) / 256) * 256 : 0;
    const std::size_t output_rows = batch_size - output_first_row;
    float* const output_hidden =
        arena_.d_hidden + output_first_row * hidden_size;
    const auto route_resolution = ResolveQwenLayerRouteWithReasons(
        policy_, QwenExecutionMode::kPrefill, layer.is_full_attention);
    const auto& route_plan = route_resolution.plan;
    detail::EmitQwenRouteResolution(
        "prefill", l, layer.is_full_attention ? "attention" : "ssm",
        route_plan.Fingerprint(),
        static_cast<std::uint32_t>(route_resolution.rejected));

    // opt-q4kxl: "reads the tiled Q8_1 activation" is the property every gate
    // below actually cares about, and it is no longer synonymous with Q8_0.
    // The K-quant/IQ formats in the UD-Q4_K_XL shard take the same
    // pre-quantized WMMA route, so they must drive the same fusion decisions --
    // a gate left at `== kQ8_0` would leave the activation buffer unwritten
    // under a route that reads it.
    const auto reads_q8_act = [&](const models::QwenTensorRef& w) {
      return !half_prefill && (w.type == core::GgmlType::kQ8_0 ||
                               detail::IsNativeWmmaQuant(w.type));
    };
    const auto is_q8 = reads_q8_act;
    // opt-c173-norm-quant: when every projection reading a norm is Q8_0 the
    // FP32 normed row and the BF16 staging copy are both dead, so the norm can
    // write the tiled Q8_1 activation directly and skip two round trips.
    const bool norm_feeds_q8_only =
        IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        (layer.is_full_attention
             ? (is_q8(layer.attn_q) && is_q8(layer.attn_k) &&
                is_q8(layer.attn_v))
             : (is_q8(layer.attn_qkv) && is_q8(layer.attn_gate) &&
                is_q8(layer.ssm_alpha) && is_q8(layer.ssm_beta)));
    // Where these hold, the BF16 and FP32 buffers passed to gemm_weight below
    // are stale: the route for a Q8_0 tensor always reads the quantized
    // activation, and the flags are exactly the condition that every consumer
    // is Q8_0, so no route can reach them.
    const bool ffn_feeds_q8_only =
        IsFusedRMSNormQuantizeQ8_1Supported(hidden_size) &&
        is_q8(layer.ffn_gate) && is_q8(layer.ffn_up);

    // Pre-layer RMSNorm (generates BF16 into d_scratch_bf16 directly)
    if (half_prefill) {
      LaunchBatchedRMSNormFp16(arena_.d_hidden, nullptr,
                               static_cast<const float*>(layer.attn_norm.data),
                               nullptr, arena_.d_scratch_bf16, batch_size,
                               hidden_size, eps, arena_.stream);
    } else if (norm_feeds_q8_only) {
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, /*residual=*/nullptr,
          static_cast<const float*>(layer.attn_norm.data), /*sum_out=*/nullptr,
          arena_.d_scratch_q8_act, batch_size, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.attn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, batch_size,
                           hidden_size, eps, arena_.stream);
    }

    if (layer.is_full_attention) {
      // The quantized activation is read only by Q8_0 projections; when q/k/v
      // are all BF16 (as in the Q8_K_XL artifact) nothing consumes it, and when
      // they are all Q8_0 the fused norm already wrote it.
      if (!norm_feeds_q8_only &&
          (reads_q8_act(layer.attn_q) || reads_q8_act(layer.attn_k) ||
           reads_q8_act(layer.attn_v))) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      // Dense decoders (e.g. Qwen3-Embedding) carry a plain Q projection and
      // project it straight into d_q. Hybrid layers instead unpack the fused
      // head-interleaved Q+gate rows. The attention kernels below skip the
      // sigmoid gate multiply when the gate pointer is null.
      const bool dense_attention = config.IsDenseQwenAttention();
      if (dense_attention) {
        gemm_weight(layer.attn_q, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_q, attention_size, hidden_size,
                    arena_.d_scratch_q8_act);
      } else {
        gemm_weight(layer.attn_q, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_ssm_qkv, q_projection_size, hidden_size,
                    arena_.d_scratch_q8_act);
        LaunchBatchedUnpackQG(arena_.d_ssm_qkv, arena_.d_q, arena_.d_ssm_gate,
                              batch_size, config.num_attention_heads,
                              config.head_dim, arena_.stream);
      }
      gemm_weight(layer.attn_k, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_k, kv_size, hidden_size, arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_v, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_v, kv_size, hidden_size, arena_.d_scratch_q8_act);

      const float* q_gate = dense_attention ? nullptr : arena_.d_ssm_gate;

      const std::size_t total_k = arena_.GetAttentionKvPlaneElements();
      const std::uint32_t attn_layer_idx = l / config.full_attention_interval;

      // QK-Norm + RoPE + KV-cache write fused into one kernel
      // (opt-c010-qk-rope-kv). The unfused chain stays wired behind the policy
      // toggle as the independent reference.
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (!prompt_segments_.empty()) {
        // Segmented prefill (embedding batch): shared projections above and
        // below, attention per sequence. Each sequence writes its K/V at
        // slots 0..len (positions restart), attends, and the next sequence
        // may overwrite the slots: stream order keeps that race-free and the
        // plane is scratch for an embedding forward.
        std::size_t row_offset = 0;
        for (const std::uint32_t length : prompt_segments_) {
          LaunchBatchedFusedQKNormRoPEKvWrite(
              arena_.d_q + row_offset * attention_size,
              arena_.d_k + row_offset * kv_size,
              arena_.d_v + row_offset * kv_size,
              static_cast<const float*>(layer.attn_q_norm.data),
              static_cast<const float*>(layer.attn_k_norm.data),
              arena_.d_q + row_offset * attention_size,
              arena_.d_k + row_offset * kv_size, arena_.d_kv_cache,
              OffsetIfPresent(arena_.d_kv_cache, total_k),
              arena_.d_attention_kv_f16,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(arena_.d_attention_kv_f16),
                  total_k),
              attn_layer_idx, 0, length, arena_.GetMaxContext(),
              config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, config.rotary_dim, config.rope_theta, eps,
              arena_.stream, vision_input_.rope());
          if (!TryLaunchFlashWmma128(
                  arena_.d_q + row_offset * attention_size,
                  arena_.d_attention_kv_f16, total_k,
                  arena_.d_ssm_out + row_offset * attention_size, nullptr,
                  attn_layer_idx, 0, length, arena_.GetMaxContext(),
                  config.num_attention_heads, config.num_key_value_heads,
                  config.head_dim, true, arena_.stream)) {
            throw std::runtime_error(
                "segmented prefill: WMMA flash attention refused a sequence");
          }
          row_offset += length;
        }
      } else {
        for (const auto& lane : lanes) {
          auto& kv = lane.executor->arena_;
          const std::uint32_t start_pos = lane.start_pos;
          const std::size_t batch_size = lane.rows;
          const std::size_t lane_kv_plane = kv.GetAttentionKvPlaneElements();
          float* const lane_q = arena_.d_q + lane.row * attention_size;
          float* const lane_k = arena_.d_k + lane.row * kv_size;
          float* const lane_v = arena_.d_v + lane.row * kv_size;
          float* const lane_out = arena_.d_ssm_out + lane.row * attention_size;
          const float* const lane_gate =
              OffsetIfPresent(q_gate, lane.row * attention_size);
          if (fused_qknorm_rope_kv) {
            LaunchBatchedFusedQKNormRoPEKvWrite(
                lane_q, lane_k, lane_v,
                static_cast<const float*>(layer.attn_q_norm.data),
                static_cast<const float*>(layer.attn_k_norm.data), lane_q,
                lane_k, kv.d_kv_cache,
                OffsetIfPresent(kv.d_kv_cache, lane_kv_plane),
                kv.d_attention_kv_f16,
                OffsetIfPresent(
                    static_cast<std::uint16_t*>(kv.d_attention_kv_f16),
                    lane_kv_plane),
                attn_layer_idx, start_pos, batch_size, kv.GetMaxContext(),
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, config.rotary_dim, config.rope_theta, eps,
                arena_.stream, lane.executor->vision_input_.rope());
          } else {
            if (!layer.attn_q_norm.empty()) {
              LaunchBatchedPerHeadRMSNorm(
                  lane_q, static_cast<const float*>(layer.attn_q_norm.data),
                  lane_q, batch_size, config.num_attention_heads,
                  config.head_dim, eps, arena_.stream);
            }
            if (!layer.attn_k_norm.empty()) {
              LaunchBatchedPerHeadRMSNorm(
                  lane_k, static_cast<const float*>(layer.attn_k_norm.data),
                  lane_k, batch_size, config.num_key_value_heads,
                  config.head_dim, eps, arena_.stream);
            }

            LaunchBatchedRoPE(
                lane_q, lane_k, batch_size, config.num_attention_heads,
                config.num_key_value_heads, config.head_dim, config.rotary_dim,
                start_pos, config.rope_theta, arena_.stream,
                lane.executor->vision_input_.rope());
          }

          // Blocked-Q8 sidecar (q8 policy only): the fused/unfused write above
          // keeps the F16 plane canonical for the legacy prefill read below,
          // and the same final rows are appended to the layer's blocked cache
          // here for later blocked decode reads. Both branches leave the final
          // rows in lane_k/d_v.
          if (policy_.UsesBlockedAttentionKv()) {
            WriteQwenBlockedKv(lane_k, lane_v,
                               kv.d_attention_kv_blocked_k +
                                   static_cast<std::size_t>(attn_layer_idx) *
                                       kv.BlockedKvLayerBytesK(),
                               kv.d_attention_kv_blocked_v +
                                   static_cast<std::size_t>(attn_layer_idx) *
                                       kv.BlockedKvLayerBytesV(),
                               static_cast<std::uint32_t>(batch_size),
                               config.num_key_value_heads, config.head_dim,
                               kv.d_blocked_pos, arena_.stream,
                               policy_.KeyBlockBytes(),
                               policy_.ValueBlockBytes(), policy_.KeyRange(),
                               policy_.ValueRange());
          }

          const std::size_t visible_context =
              static_cast<std::size_t>(start_pos) + batch_size;
          // One masked WMMA pass covers the visible prefix and causal diagonal.
          // Unsupported shapes use the tiled or scalar fallback below.
          // opt-c180-kv-resync: the fused QK-norm/RoPE kernel above already
          // wrote this chunk's K and V into the selected canonical cache plane.
          // Earlier chunks and all three decode paths maintain that same plane.
          // The attention launcher's own pack pass would therefore rewrite
          // identical bytes, and an FP16 prefix sync would reconvert a prefix
          // that already matches -- work that grows linearly with depth. The
          // unfused fallback below only applies RoPE in place and never touches
          // the cache, so it still needs the pack.
          const bool kv_already_written = fused_qknorm_rope_kv;
          const bool wmma128_attention = TryLaunchFlashWmma128(
              lane_q, kv.d_attention_kv_f16, lane_kv_plane, lane_out, lane_gate,
              attn_layer_idx, start_pos, batch_size, kv.GetMaxContext(),
              config.num_attention_heads, config.num_key_value_heads,
              config.head_dim, kv_already_written, arena_.stream);
          const bool fused_fa_attention =
              wmma128_attention ||
              TryLaunchFusedFaGqa128(
                  lane_q, lane_k, lane_v, lane_gate, kv.d_kv_cache,
                  OffsetIfPresent(kv.d_kv_cache, lane_kv_plane),
                  kv.d_attention_kv_f16,
                  OffsetIfPresent(
                      static_cast<std::uint16_t*>(kv.d_attention_kv_f16),
                      lane_kv_plane),
                  lane_out, attn_layer_idx, start_pos, batch_size,
                  kv.GetMaxContext(), config.num_attention_heads,
                  config.num_key_value_heads, config.head_dim, arena_.stream,
                  kv_already_written);
          const bool wmma_attention =
              !fused_fa_attention &&
              LaunchQwenWmmaAttention(
                  lane_q, lane_k, lane_v, lane_gate, kv.d_kv_cache,
                  OffsetIfPresent(kv.d_kv_cache, lane_kv_plane),
                  kv.d_attention_kv_f16,
                  OffsetIfPresent(
                      static_cast<std::uint16_t*>(kv.d_attention_kv_f16),
                      lane_kv_plane),
                  lane_out, attn_layer_idx, start_pos, batch_size,
                  kv.GetMaxContext(), config.num_attention_heads,
                  config.num_key_value_heads, config.head_dim, arena_.stream,
                  /*lse_out=*/nullptr, /*key_begin=*/0,
                  /*skip_kv_write=*/kv_already_written,
                  attention_workspace.gate, attention_workspace.up,
                  output_first_row);
          if (fused_fa_attention) {
            detail::EmitAttentionDispatch("prefill_fused_fa_gqa128", "");
          }
          if (wmma_attention) {
            detail::EmitAttentionDispatch("prefill_wmma", "");
          }
          // Geometries the Qwen3.8-27B tile / WMMA kernels above do not serve
          // (Qwen3.5-35B-A3B: 16 heads over 2 kv heads) used to fall to the
          // scalar score-row kernel (70% of a 6K prefill): the core large-head
          // WMMA flash kernel over the F16 plane the fused QK-norm/RoPE kernel
          // already filled (MBUFO_QWEN_NO_LARGE_WMMA=1 keeps the old fallback).
          // The sigmoid gate is applied after.
          bool large_wmma = false;
          if (!fused_fa_attention && !wmma_attention && kv_already_written &&
              kv.d_attention_kv_f16 != nullptr &&
              std::getenv("MBUFO_QWEN_NO_LARGE_WMMA") == nullptr &&
              core::compute::flash_wmma_large::IsFlashWmmaLargeSupported(
                  config.num_attention_heads, config.num_key_value_heads,
                  config.head_dim)) {
            const std::size_t kv_width =
                static_cast<std::size_t>(config.num_key_value_heads) *
                config.head_dim;
            const std::size_t layer_off =
                static_cast<std::size_t>(attn_layer_idx) * kv.GetMaxContext() *
                kv_width;
            large_wmma = core::compute::flash_wmma_large::FlashWmmaLargePrefill(
                lane_q,
                static_cast<const __half*>(kv.d_attention_kv_f16) + layer_off,
                reinterpret_cast<const __half*>(OffsetIfPresent(
                    static_cast<std::uint16_t*>(kv.d_attention_kv_f16),
                    lane_kv_plane)) +
                    layer_off,
                lane_out, static_cast<std::uint32_t>(batch_size), start_pos,
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, 0,
                1.0F / std::sqrt(static_cast<float>(config.head_dim)),
                arena_.stream);
            if (large_wmma && lane_gate != nullptr)
              LaunchSigmoidGateMultiply(
                  lane_out, lane_gate,
                  batch_size * config.num_attention_heads * config.head_dim,
                  arena_.stream);
            if (large_wmma)
              detail::EmitAttentionDispatch("prefill_wmma_large", "");
          }

          if (!fused_fa_attention && !wmma_attention && !large_wmma) {
            bool tiled_attention = false;
            detail::DispatchPrefillAttention(
                visible_context,
                [&] {
                  tiled_attention = LaunchBatchedAttentionTile(
                      lane_q, lane_k, lane_v, lane_gate, kv.d_kv_cache,
                      OffsetIfPresent(kv.d_kv_cache, lane_kv_plane),
                      kv.d_attention_kv_f16,
                      OffsetIfPresent(
                          static_cast<std::uint16_t*>(kv.d_attention_kv_f16),
                          lane_kv_plane),
                      lane_out, attn_layer_idx, start_pos, batch_size,
                      kv.GetMaxContext(), config.num_attention_heads,
                      config.num_key_value_heads, config.head_dim,
                      arena_.stream);
                  return tiled_attention;
                },
                [&] {
                  LaunchBatchedAttention(
                      lane_q, lane_k, lane_v, lane_gate, kv.d_kv_cache,
                      OffsetIfPresent(kv.d_kv_cache, lane_kv_plane),
                      kv.d_attention_kv_f16,
                      OffsetIfPresent(
                          static_cast<std::uint16_t*>(kv.d_attention_kv_f16),
                          lane_kv_plane),
                      lane_out, attn_layer_idx, start_pos, batch_size,
                      kv.GetMaxContext(), config.num_attention_heads,
                      config.num_key_value_heads, config.head_dim,
                      arena_.stream, fused_qknorm_rope_kv, nullptr,
                      {arena_.d_split_k_qtile,
                       8 * detail::DecodeAttentionScratchElements(
                               config.num_attention_heads, config.head_dim)});
                });
            if (tiled_attention) {
              detail::EmitAttentionDispatch("prefill_tiled", "");
            } else if (!detail::BatchedAttentionScoresFitLds(visible_context)) {
              detail::EmitAttentionDispatch(
                  kv.d_kv_cache != nullptr ? "prefill_online_fp32"
                                           : "prefill_online_fp16",
                  "prefill_baseline: score_rows_exceed_lds");
            } else {
              detail::EmitAttentionDispatch(
                  "prefill_baseline",
                  detail::ShouldAttemptOptimizedAttention(visible_context)
                      ? "prefill_tiled: rejected"
                      : "prefill_tiled: below_threshold");
            }
          }
        }  // lanes
      }  // !prompt_segments_.empty()

      // opt-c172-fp32-quant: the Q8_0 route reads only the quantized
      // activation, so the BF16 staging buffer is dead. Quantizing straight
      // from FP32 drops one launch and one round trip (about 75 MB per layer
      // at batch 2048) and keeps the activation's full precision going into the
      // Q8_1 codes instead of rounding to BF16 first.
      if (half_prefill) {
        LaunchFloatToFp16(arena_.d_ssm_out + output_first_row * attention_size,
                          arena_.d_scratch_bf16, output_rows * attention_size,
                          arena_.stream);
      } else if (reads_q8_act(layer.attn_output)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            attention_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * attention_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     attention_size, arena_.stream);
      }
      if (half_prefill) {
        LaunchBatchedQuantGEMMResidualFp16(
            layer.attn_output.type, layer.attn_output.data,
            arena_.d_scratch_bf16, output_hidden, output_rows, hidden_size,
            attention_size, arena_.stream);
      } else {
        gemm_weight(layer.attn_output, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, attention_size,
                    arena_.d_scratch_q8_act);
      }
    } else {
      if (!half_prefill && !norm_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      gemm_weight(layer.attn_qkv, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_qkv, ssm_qkv_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.attn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_ssm_gate, ssm_inner_size, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_alpha, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_alpha_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      gemm_weight(layer.ssm_beta, arena_.d_scratch_bf16, arena_.d_normed,
                  arena_.d_beta_buf, time_step_rank, hidden_size,
                  arena_.d_scratch_q8_act);
      // The row-split recurrence parallelizes independent state rows. Its
      // epilogue emits the activation consumed by ssm_out directly.
      // Its tiled Q8_1 output covers the whole batch, so several sessions
      // quantize together after their recurrences.
      const bool ssm_epilogue_q8 = lanes.size() == 1 &&
                                   reads_q8_act(layer.ssm_out) &&
                                   IsFusedSSMEpilogueQuantizeQ8_1Supported(
                                       config.SsmValueSize(), ssm_inner_size);
      const bool ssm_row_split = detail::ShouldUseSsmRowSplitRecurrence(
          IsDeltaNetRowSplitSupported(config.ssm_state_size,
                                      config.SsmValueSize()),
          arena_.d_ssm_kq_scales != nullptr &&
              arena_.d_ssm_alpha_beta != nullptr);
      for (const auto& lane : lanes) {
        auto& state_arena = lane.executor->arena_;
        const std::size_t batch_size = lane.rows;
        float* const lane_qkv = arena_.d_ssm_qkv + lane.row * ssm_qkv_size;
        float* const lane_gate = arena_.d_ssm_gate + lane.row * ssm_inner_size;
        float* const lane_alpha =
            arena_.d_alpha_buf + lane.row * time_step_rank;
        float* const lane_beta = arena_.d_beta_buf + lane.row * time_step_rank;
        float* const lane_out = arena_.d_ssm_out + lane.row * ssm_inner_size;
        if (state_arena.IsSsmReplayCaptureActive()) {
          LaunchCaptureBatchedSsmReplay(lane_qkv, lane_alpha, lane_beta,
                                        state_arena.GetSsmReplayCapture(),
                                        config.SsmLayerIndex(l), lane.start_pos,
                                        batch_size, ssm_qkv_size,
                                        time_step_rank, arena_.stream);
        }

        if (ssm_row_split) {
          LaunchBatchedSSMConvRecurrenceRowSplit(
              lane_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
              lane.recurrent, arena_.d_conv_out, lane_alpha, lane_beta,
              static_cast<const float*>(layer.ssm_a.data),
              static_cast<const float*>(layer.ssm_dt.data),
              static_cast<const float*>(layer.ssm_norm.data), lane_gate,
              lane_out, ssm_epilogue_q8 ? arena_.d_scratch_q8_act : nullptr,
              arena_.d_ssm_kq_scales, arena_.d_ssm_alpha_beta,
              config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
              config.ssm_group_count, config.ssm_time_step_rank,
              config.ssm_state_size, config.SsmValueSize(), arena_.stream,
              arena_.GetRecurrentStateStorage(),
              half_prefill ? static_cast<std::uint16_t*>(
                                 static_cast<void*>(arena_.d_scratch_bf16)) +
                                 lane.row * ssm_inner_size
                           : nullptr);
        } else {
          LaunchBatchedSSMConvRecurrence(
              lane_qkv, static_cast<const float*>(layer.ssm_conv1d.data),
              lane.recurrent, arena_.d_conv_out, lane_alpha, lane_beta,
              static_cast<const float*>(layer.ssm_a.data),
              static_cast<const float*>(layer.ssm_dt.data),
              static_cast<const float*>(layer.ssm_norm.data), lane_gate,
              lane_out, config.SsmLayerIndex(l), batch_size, ssm_qkv_size,
              config.ssm_group_count, config.ssm_time_step_rank,
              config.ssm_state_size, config.SsmValueSize(), arena_.stream,
              arena_.GetRecurrentStateStorage());
        }
      }  // lanes

      if (half_prefill) {
        if (!ssm_row_split) {
          LaunchFloatToFp16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                            batch_size * ssm_inner_size, arena_.stream);
        }
      } else if (ssm_row_split && ssm_epilogue_q8) {
        // The recurrence epilogue already wrote the quantized activation.
      } else if (reads_q8_act(layer.ssm_out)) {
        LaunchQuantizeActivationQ8_1FromFp32(
            arena_.d_ssm_out, arena_.d_scratch_q8_act, batch_size,
            ssm_inner_size, arena_.stream);
      } else {
        LaunchFloatToBfloat16(arena_.d_ssm_out, arena_.d_scratch_bf16,
                              batch_size * ssm_inner_size, arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     ssm_inner_size, arena_.stream);
      }
      if (half_prefill) {
        LaunchBatchedQuantGEMMResidualFp16(
            layer.ssm_out.type, layer.ssm_out.data, arena_.d_scratch_bf16,
            arena_.d_hidden, batch_size, hidden_size, ssm_inner_size,
            arena_.stream);
      } else {
        gemm_weight(layer.ssm_out, arena_.d_scratch_bf16, arena_.d_ssm_out,
                    arena_.d_attn_out, hidden_size, ssm_inner_size,
                    arena_.d_scratch_q8_act);
      }
    }

    if (half_prefill) {
      LaunchBatchedRMSNormFp16(output_hidden, nullptr,
                               static_cast<const float*>(layer.ffn_norm.data),
                               nullptr, arena_.d_scratch_bf16, output_rows,
                               hidden_size, eps, arena_.stream);
    } else if (layer.is_moe) {
      // Routed MoE (qwen35moe): the post-attention residual and norm run
      // unfolded, then the shared routed core (router, experts, shared
      // expert, epilogue) writes arena_.d_ffn_out.
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.ffn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, batch_size,
                           hidden_size, eps, arena_.stream);
      std::string moe_error;
      if (!MoeForwardHip(config, layer, arena_.d_normed,
                         arena_.d_scratch_bf16, arena_.d_ffn_out,
                         static_cast<std::uint32_t>(batch_size),
                         arena_.GetMoeScratchView(), arena_.stream,
                         arena_.hipblas_handle, nullptr, 0, &moe_error)) {
        throw std::runtime_error("Qwen MoE prefill failed: " + moe_error);
      }
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);
    } else if (ffn_feeds_q8_only) {
      // The post-attention residual add folds into the norm: one pass reads the
      // hidden state and the attention output, writes the updated hidden state
      // for the next residual link, and emits the Q8_1 activation.
      LaunchBatchedFusedRMSNormQuantizeQ8_1(
          arena_.d_hidden, arena_.d_attn_out,
          static_cast<const float*>(layer.ffn_norm.data), arena_.d_hidden,
          arena_.d_scratch_q8_act, batch_size, hidden_size, eps, arena_.stream);
    } else {
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_attn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);

      // FFN RMSNorm (generates BF16 into d_scratch_bf16 directly)
      LaunchBatchedRMSNorm(arena_.d_hidden,
                           static_cast<const float*>(layer.ffn_norm.data),
                           arena_.d_normed, arena_.d_scratch_bf16, batch_size,
                           hidden_size, eps, arena_.stream);
    }

    // Which buffer holds the Q8_1 form of the SwiGLU output ffn_down consumes.
    // The fused epilogue below moves it out of the shared activation scratch.
    const void* ffn_down_q8_act = arena_.d_scratch_q8_act;
    const void* ffn_down_input = arena_.d_scratch_bf16;

    if (!layer.is_moe) {
      if (!half_prefill && !ffn_feeds_q8_only) {
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     hidden_size, arena_.stream);
      }
      // opt-c192-swiglu-epilogue: when ffn_down also reads the Q8_1 activation,
      // the whole gate -> up -> SwiGLU -> quantize chain collapses into the two
      // projections, because the up projection can apply SwiGLU against the
      // already-written gate and emit the quantized activation from its own
      // accumulator. The FP32 up intermediate is then dead, so its allocation
      // is where the Q8_1 result goes -- reusing it keeps resident memory flat
      // and avoids writing the [batch, k] activation the same kernel is
      // reading.
      const bool fused_dual_swiglu =
          reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
          layer.ffn_gate.type == layer.ffn_up.type &&
          reads_q8_act(layer.ffn_down) &&
          IsFusedSwiGluGemmEpilogueSupported(
              layer.ffn_gate.type, batch_size, intermediate_size,
              batch_size * intermediate_size * sizeof(float));
      if (half_prefill) {
        const bool paired = TryLaunchBatchedDualQuantGEMMSwiGLUFp16(
            layer.ffn_gate.type, layer.ffn_up.type, layer.ffn_gate.data,
            layer.ffn_up.data, arena_.d_scratch_bf16, arena_.d_ffn_up,
            output_rows, intermediate_size, hidden_size, arena_.stream);
        if (!paired) {
          LaunchBatchedQuantGEMMFp16(layer.ffn_gate.type, layer.ffn_gate.data,
                                     arena_.d_scratch_bf16, arena_.d_ffn_gate,
                                     output_rows, intermediate_size,
                                     hidden_size, arena_.stream);
          LaunchBatchedQuantGEMMSwiGLUFp16(
              layer.ffn_up.type, layer.ffn_up.data, arena_.d_scratch_bf16,
              arena_.d_ffn_gate, arena_.d_ffn_up, output_rows,
              intermediate_size, hidden_size, arena_.stream);
        }
        ffn_down_input = arena_.d_ffn_up;
      } else if (fused_dual_swiglu) {
        LaunchBatchedDualQuantGEMMSwiGLUQuantizeQ8_1(
            layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
            arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
            batch_size, intermediate_size, hidden_size, arena_.stream);
        ffn_down_q8_act = arena_.d_ffn_up;
      } else if (reads_q8_act(layer.ffn_gate) && reads_q8_act(layer.ffn_up) &&
                 layer.ffn_gate.type == layer.ffn_up.type) {
        LaunchBatchedDualQuantGEMMPreQuantized(
            layer.ffn_gate.type, layer.ffn_gate.data, layer.ffn_up.data,
            arena_.d_scratch_q8_act, arena_.d_ffn_gate, arena_.d_ffn_up,
            batch_size, intermediate_size, hidden_size, arena_.stream);
      } else {
        gemm_weight(layer.ffn_gate, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_ffn_gate, intermediate_size, hidden_size,
                    arena_.d_scratch_q8_act);

        gemm_weight(layer.ffn_up, arena_.d_scratch_bf16, arena_.d_normed,
                    arena_.d_ffn_up, intermediate_size, hidden_size,
                    arena_.d_scratch_q8_act);
      }

      // opt-c164-swiglu-quant: when ffn_down reads Q8_0 the only consumer of
      // the activation is the quantized buffer, so SwiGLU can write it
      // directly. That drops the FP32 activation and BF16 scratch round trips
      // (about 500 MB per layer at batch 2048) and one kernel launch. Other
      // ffn_down formats still need the FP32/BF16 forms, so they keep the
      // unfused chain.
      if (half_prefill || fused_dual_swiglu) {
        // The up projection's epilogue already wrote the quantized activation.
      } else if (reads_q8_act(layer.ffn_down)) {
        LaunchBatchedFusedSwiGLUQuantizeQ8_1(
            arena_.d_ffn_gate, arena_.d_ffn_up, arena_.d_scratch_q8_act,
            batch_size, intermediate_size, arena_.stream);
      } else {
        LaunchBatchedSwiGLUActivation(arena_.d_ffn_gate, arena_.d_ffn_up,
                                      arena_.d_ffn_act, arena_.d_scratch_bf16,
                                      batch_size * intermediate_size,
                                      arena_.stream);
        LaunchQuantizeActivationQ8_1(arena_.d_scratch_bf16,
                                     arena_.d_scratch_q8_act, batch_size,
                                     intermediate_size, arena_.stream);
      }
    }

    // Dense down + residual tail: skipped on MoE layers (MoeForwardHip wrote
    // arena_.d_ffn_out and linked the residual in the norm branch above).
    if (!layer.is_moe) {
    if (half_prefill) {
      LaunchBatchedQuantGEMMResidualFp16(
          layer.ffn_down.type, layer.ffn_down.data, ffn_down_input,
          output_hidden, output_rows, hidden_size, intermediate_size,
          arena_.stream);
    } else {
      gemm_weight(layer.ffn_down, ffn_down_input, arena_.d_ffn_act,
                  arena_.d_ffn_out, hidden_size, intermediate_size,
                  ffn_down_q8_act);
      LaunchBatchedResidualAdd(arena_.d_hidden, arena_.d_ffn_out,
                               arena_.d_hidden, batch_size, hidden_size,
                               arena_.stream);
    }
    }

    for (const auto& lane : lanes) {
      auto& executor = *lane.executor;
      if (!executor.capture_prompt_hidden_)
        continue;
      const auto tap_index = executor.arena_.GetTargetLayerCaptureIndex(l);
      if (!tap_index.has_value())
        continue;
      const std::size_t stride =
          executor.arena_.GetTargetLayerCapture().size() * hidden_size;
      HIP_CHECK(hipMemcpy2DAsync(
          executor.h_prompt_hidden_.Data() + lane.capture_offset +
              *tap_index * hidden_size,
          stride * sizeof(float),
          scratch.decode.hidden.data() + lane.row * hidden_size,
          hidden_size * sizeof(float), hidden_size * sizeof(float), lane.rows,
          hipMemcpyDeviceToHost, arena_.stream));
      // Bound the work queued past a tap, as the blocking pageable copy
      // did, so cancelling a prefill stays prompt.
      if (cancellation_check_)
        HIP_CHECK(hipStreamSynchronize(arena_.stream));
    }
  }

  for (std::size_t i = 0; i < lanes.size(); ++i) {
    auto& lane = lanes[i];
    auto& executor = *lane.executor;
    const float* const lane_hidden =
        scratch.decode.hidden.data() + lane.row * hidden_size;
    if (executor.capture_prompt_hidden_) {
      if (executor.arena_.GetTargetLayerCapture().empty()) {
        const std::size_t old_size = executor.h_prompt_hidden_.Size();
        const std::size_t chunk_elements = lane.rows * hidden_size;
        executor.h_prompt_hidden_.Resize(old_size + chunk_elements);
        HIP_CHECK(hipMemcpyAsync(executor.h_prompt_hidden_.Data() + old_size,
                                 lane_hidden, chunk_elements * sizeof(float),
                                 hipMemcpyDeviceToHost, arena_.stream));
      }
      HIP_CHECK(hipStreamSynchronize(arena_.stream));
    }
    const float* final_hidden = lane_hidden + (lane.rows - 1) * hidden_size;
    auto lane_scratch = executor.arena_.GetScratchView(lane.rows);
    if (&executor == this) {
      last_hidden_offset_ = (lane.row + lane.rows - 1) * hidden_size;
    } else {
      // Peers read their last hidden row and logits from their own arena.
      HIP_CHECK(hipMemcpyAsync(lane_scratch.decode.hidden.data(), final_hidden,
                               hidden_size * sizeof(float),
                               hipMemcpyDeviceToDevice, arena_.stream));
      final_hidden = lane_scratch.decode.hidden.data();
      executor.last_hidden_offset_ = 0;
    }
    const auto end = lane.start_pos + static_cast<std::uint32_t>(lane.rows);
    if (!lane.compute_logits) {
      if (lanes.size() > 1)
        HIP_CHECK(hipStreamSynchronize(arena_.stream));
      writes[i].Commit(end, false);
      continue;
    }

    // Output norm, LM head and argmax for the final token. The sampled-token
    // view enters its documented alias epoch only after all SSM layer uses of
    // alpha have completed.
    LaunchRMSNorm(
        final_hidden, static_cast<const float*>(weights_.output_norm.data),
        lane_scratch.decode.normed.data(), hidden_size, eps, arena_.stream);
    LaunchGEMV(weights_.output.data, weights_.output.type,
               lane_scratch.decode.normed.data(),
               lane_scratch.decode.logits.data(), vocab_size, hidden_size,
               arena_.stream, executor.arena_.d_preq_q81,
               executor.arena_.preq_q81_bytes);
    auto* d_out_token = lane_scratch.decode.sampled_token.data();
    LaunchGPUArgmax(lane_scratch.decode.logits.data(), d_out_token, vocab_size,
                    arena_.stream);
    std::uint32_t next_token_id = 0;
    HIP_CHECK(hipMemcpyAsync(&next_token_id, d_out_token, sizeof(std::uint32_t),
                             hipMemcpyDeviceToHost, arena_.stream));
    HIP_CHECK(hipStreamSynchronize(arena_.stream));
    lane.next = CheckedSampleToken(next_token_id, config.vocab_size);
    writes[i].Commit(end, true);
  }
}

bool QwenGpuExecutor::SupportsPromptSegments(
    const core::ModelConfig& config, const QwenExecutionPolicy& policy) {
  if (!config.IsDenseQwenAttention() || config.head_dim != 128 ||
      config.full_attention_interval != 1 ||
      std::getenv("MBUFO_QWEN_NO_WMMA128") != nullptr ||
      policy.UsesBlockedAttentionKv() || !policy.UsesFp16AttentionKv() ||
      !mbufo::core::compute::flash_wmma_gqa::IsFlashWmmaSupported(
          config.num_attention_heads, config.num_key_value_heads,
          config.head_dim)) {
    return false;
  }
  const auto route = ResolveQwenLayerRouteWithReasons(
      policy, QwenExecutionMode::kPrefill, /*is_full_attention=*/true);
  return route.plan.fuse_qk_norm_rope_kv &&
         detail::IsFusedQkNormSupported(config.head_dim);
}

void QwenGpuExecutor::ForwardPromptSegments(
    std::span<const tokenization::TokenId> tokens,
    std::span<const std::uint32_t> lengths) {
  CheckReset();
  CheckPrefillCancellation();
  if (!SupportsPromptSegments(weights_.config, policy_) ||
      UseQwen27bFp16Prefill(weights_, tokens.size())) {
    throw std::logic_error("segmented prefill is not supported by this model");
  }
  std::size_t total = 0;
  for (const std::uint32_t length : lengths) {
    if (length == 0 || length > arena_.GetMaxContext())
      throw std::length_error("segmented prefill: bad sequence length");
    total += length;
  }
  if (total != tokens.size() || total == 0 || total > arena_.GetMaxBatch()) {
    throw std::length_error(
        "segmented prefill: rows exceed the GPU batch or mismatch lengths");
  }
  replaying_ssm_state_ = false;
  arena_.DisableSsmReplayCapture();
  if (capture_prompt_hidden_) {
    h_prompt_hidden_.Clear();
    const std::size_t captured_layers =
        std::max<std::size_t>(arena_.GetTargetLayerCapture().size(), 1U);
    const std::size_t row = captured_layers * weights_.config.hidden_size;
    h_prompt_hidden_.Reserve(tokens.size() * row,
                             std::size_t{GetMaxPromptBatch()} * row);
  }
  prompt_segments_ = lengths;
  try {
    (void)ForwardPromptChunk(tokens, 0, false);
  } catch (...) {
    prompt_segments_ = {};
    throw;
  }
  prompt_segments_ = {};
}

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  // Blocked-Q8 verification is maintained by the batched decode-equivalent
  // path (F16 plane plus blocked sidecars), matching q8 AR decode exactly.
  return ForwardDecodeEquivalentVerificationChunk(candidate_tokens, start_pos,
                                                  capture_logits);
}

void QwenGpuExecutor::CommitVerificationChunk(
    std::span<const tokenization::TokenId> committed_tokens,
    std::uint32_t start_pos) {
  if (committed_tokens.empty()) {
    return;
  }
  CheckReset();
  if (start_pos > arena_.GetMaxContext() ||
      committed_tokens.size() > arena_.GetMaxContext() - start_pos)
    throw std::length_error("committed Qwen chunk exceeds context");
  models::qwen::ContinuationWrite write(
      continuation_hooks_, start_pos,
      start_pos + static_cast<std::uint32_t>(committed_tokens.size()));
  std::size_t replayed = 0;
  if (replaying_ssm_state_) {
    while (replayed < committed_tokens.size() &&
           arena_.CanReplaySsmPosition(start_pos +
                                       static_cast<std::uint32_t>(replayed)))
      ++replayed;
    if (replayed != 0)
      ReplaySsmState(start_pos, static_cast<std::uint32_t>(replayed));
  }
  replaying_ssm_state_ = false;
  if (replayed == committed_tokens.size()) {
    write.Commit(
        start_pos + static_cast<std::uint32_t>(committed_tokens.size()), false);
    return;
  }
  arena_.DisableSsmReplayCapture();

  const bool capture_hidden = capture_prompt_hidden_;
  capture_prompt_hidden_ = false;
  try {
    // Unrecorded rows must use the original decode arithmetic. Prefill
    // projections can round differently and leave a different recurrent state.
    for (std::size_t row = replayed; row < committed_tokens.size(); ++row)
      (void)ForwardToken(committed_tokens[row],
                         start_pos + static_cast<std::uint32_t>(row), false);
  } catch (...) {
    capture_prompt_hidden_ = capture_hidden;
    throw;
  }
  capture_prompt_hidden_ = capture_hidden;
  write.Commit(start_pos + static_cast<std::uint32_t>(committed_tokens.size()),
               false);
}

// Several sessions' prompt chunks as one pass over concatenated rows: every
// projection, norm and FFN reads its weights once for all sessions, while
// attention and the recurrence run per session on that session's own state.
std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardPromptBatchMulti(
    std::span<const QwenPromptBatchItem> items) {
  if (items.size() < 2 || items.size() > kMaxPromptLanes)
    throw std::invalid_argument(
        "Qwen prompt batch needs two to eight sessions");
  QwenGpuExecutor* coordinator = items.front().executor;
  if (coordinator == nullptr)
    throw std::invalid_argument("Qwen prompt batch contains a null session");
  std::vector<PromptLane> lanes;
  std::vector<tokenization::TokenId> tokens;
  lanes.reserve(items.size());
  for (const auto& item : items) {
    QwenGpuExecutor* executor = item.executor;
    if (executor == nullptr ||
        executor->model_.get() != coordinator->model_.get() ||
        executor->policy_.Fingerprint() != coordinator->policy_.Fingerprint())
      throw std::invalid_argument(
          "Qwen prompt batch sessions are not execution-compatible");
    if (item.tokens.empty())
      throw std::length_error("Qwen prompt batch contains an empty chunk");
    if (std::size_t{item.start_pos} + item.tokens.size() >
        executor->arena_.GetMaxContext())
      throw std::length_error("prompt exceeds the GPU context length");
    for (const auto& lane : lanes)
      if (lane.executor == executor)
        throw std::invalid_argument(
            "Qwen prompt batch contains a duplicate session");
    lanes.push_back({.executor = executor,
                     .start_pos = item.start_pos,
                     .row = tokens.size(),
                     .rows = item.tokens.size(),
                     .compute_logits = item.compute_logits});
    tokens.insert(tokens.end(), item.tokens.begin(), item.tokens.end());
  }
  if (tokens.size() > coordinator->arena_.GetMaxBatch())
    throw std::length_error("Qwen prompt batch exceeds the GPU batch length");
  for (const auto& lane : lanes) {
    auto& executor = *lane.executor;
    executor.CheckReset();
    executor.CheckPrefillCancellation();
    executor.replaying_ssm_state_ = false;
    executor.arena_.DisableSsmReplayCapture();
    executor.PreparePromptCapture(lane.rows);
    // The pass runs on the coordinator's stream; finish peers' queued work.
    HIP_CHECK(hipStreamSynchronize(executor.arena_.stream));
  }
  coordinator->ForwardPromptRows(tokens, lanes);
  std::vector<tokenization::TokenId> next;
  next.reserve(lanes.size());
  for (const auto& lane : lanes)
    next.push_back(lane.next);
  return next;
}

}  // namespace mbufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
