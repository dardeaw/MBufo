#if defined(ENGINE_ENABLE_HIP)
#include <string>
#include <cstdlib>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "src/core/compute/attention/attention_dispatcher.hpp"
#include "src/core/hip/hip_utils.hpp"
#include "src/models/qwen/hip/blocked_q8.hpp"
#include "src/models/qwen/hip/detail/attention_policy.hpp"
#include "src/models/qwen/hip/detail/decode_step.hpp"
#include "src/models/qwen/hip/executor.hpp"
#include "src/models/qwen/hip/moe.hpp"
#include "src/models/qwen/hip/ops.hpp"
#include "src/core/compute/gemm/gemm.hpp"

namespace mbufo::hip {
namespace {

constexpr std::size_t kMaxDecodeBatch = 16;

[[nodiscard]] constexpr bool SupportsExactSharedProjection(
    core::GgmlType type) noexcept {
  // These formats preserve scalar FP32 arithmetic while sharing weight loads.
  return type == core::GgmlType::kQ8_0 || type == core::GgmlType::kQ8_K ||
         detail::IsNativeWmmaQuant(type) ||
         type == core::GgmlType::kQ4_0_ROCMFP4 ||
         type == core::GgmlType::kQ4_0_ROCMFP4_FAST;
}

// Diagnostic: MBUFO_QWEN_BATCH_GEMV=all (or a comma list of GGML type ids)
// routes the shared batched projections through the per-row single-token GEMV
// instead, to bisect which projection makes a batched lane differ from solo.
[[nodiscard]] bool ForcePerRowGemv(core::GgmlType type) {
  static const std::string spec = [] {
    const char* e = std::getenv("MBUFO_QWEN_BATCH_GEMV");
    return e != nullptr ? std::string(e) : std::string();
  }();
  if (spec.empty()) return false;
  if (spec == "all") return true;
  std::size_t begin = 0;
  while (begin <= spec.size()) {
    const auto end = std::min(spec.find(',', begin), spec.size());
    if (end > begin &&
        std::atoi(spec.substr(begin, end - begin).c_str()) ==
            static_cast<int>(type))
      return true;
    begin = end + 1;
  }
  return false;
}

// Projection roles of the single-token decode step. Solo decode runs the
// float-activation roles through fused kernels (QKV, SSM input, FFN gate/up)
// and the remaining roles through GEMV with the shared Q8_1 prequant scratch.
enum ProjectionRole : int {
  kRoleOther = -1,
  kRoleAttnQ = 0,
  kRoleAttnK,
  kRoleAttnV,
  kRoleAttnOutput,
  kRoleSsmQkv,
  kRoleSsmGate,
  kRoleSsmControl,
  kRoleSsmOut,
  kRoleFfnGateUp,
  kRoleFfnDown,
  kRoleLmHead,
};

constexpr int kVerifyRoleBase = 32;

// Q8_0 projections of a masked role skip the Q8_1 prequant narrow route (an
// INT8-activation kernel) and use the exact FP32-activation shared kernel,
// which is what solo decode's fused QKV / SSM-input / gate-up kernels compute.
// MBUFO_QWEN_BATCH_Q8_FLOAT: hex mask over ProjectionRole for ForwardTokenBatch
// (default 0x177: every role solo decode computes in a fused FP32-activation
// kernel: attention q/k/v, the three SSM input projections, FFN gate/up; the
// SSM control role alone made a batched Qwen3.5-9B lane differ from solo, and
// attention q/k/v is what a batched Qwen3.8-27B lane needed).
// MBUFO_QWEN_VERIFY_Q8_FLOAT: same for ForwardVerificationBatch (default 0, the
// DFlash verify arithmetic is unchanged unless asked).
[[nodiscard]] bool Q8FloatRole(int role) {
  static const auto parse = [](const char* name, std::uint32_t fallback) {
    const char* e = std::getenv(name);
    return e != nullptr ? static_cast<std::uint32_t>(std::strtoul(e, nullptr, 16))
                        : fallback;
  };
  static const std::uint32_t decode_mask = parse("MBUFO_QWEN_BATCH_Q8_FLOAT", 0x177U);
  static const std::uint32_t verify_mask = parse("MBUFO_QWEN_VERIFY_Q8_FLOAT", 0U);
  if (role < 0) return false;
  return role >= kVerifyRoleBase ? ((verify_mask >> (role - kVerifyRoleBase)) & 1U) != 0
                                 : ((decode_mask >> role) & 1U) != 0;
}

// Verification wider than eight rows: the shared kernel reads the weights once
// per 32 rows, the exact one once per eight.
[[nodiscard]] bool UseWideProjection(core::GgmlType type, std::size_t rows,
                                     int role) {
  constexpr std::size_t kMinRows = 9;
  return role >= kVerifyRoleBase && rows >= kMinRows &&
         detail::IsNativeWmmaQuant(type);
}

void LaunchProjection(const models::QwenTensorRef& weight, const float* input,
                      float* output, std::size_t batch_size,
                      std::size_t output_size, std::size_t input_size,
                      hipStream_t stream,
                      const QwenGpuScratchView& scratch, int role = kRoleOther) {
  if (ForcePerRowGemv(weight.type)) {
    for (std::size_t row = 0; row < batch_size; ++row) {
      LaunchGEMV(weight.data, weight.type, input + (row * input_size),
                 output + (row * output_size), output_size, input_size, stream,
                 nullptr, 0);
    }
    return;
  }
  // preq-q81: Q8_0 narrow batch shapes run shared quantize -> narrow-GEMV
  // on the caller-arena scratch (§4.2); misses keep the exact shared /
  // legacy paths below bit-identical.
  if (weight.type == core::GgmlType::kQ8_0 && batch_size >= 1 &&
      batch_size <= 8 && !Q8FloatRole(role) &&
      core::compute::gemm::DecideNarrowDecodePrequantRoute(
          /*weight_q8_0=*/true, /*gated=*/false, batch_size, input_size,
          output_size) ==
          core::compute::gemm::NarrowDecodeRoute::kNarrowQ80Prequant &&
      core::compute::gemm::LaunchNarrowQ80Prequant(
          weight.data, input, output, input_size, output_size, batch_size,
          scratch.decode.preq_q81.data(),
          scratch.decode.preq_q81.size_bytes(), stream)) {
    return;
  }
  if (UseWideProjection(weight.type, batch_size, role) &&
      core::compute::gemm::GemvDecode(
          weight.data, static_cast<int>(weight.type), input, output, batch_size,
          output_size, input_size, nullptr, 0,
          stream) == core::quant::Status::kOk)
    return;
  if (SupportsExactSharedProjection(weight.type)) {
    LaunchBatchedQuantGEMMFp32(weight.type, weight.data, input, output,
                               batch_size, output_size, input_size, stream);
    return;
  }
  if (weight.type == core::GgmlType::kBF16) {
    LaunchExactBf16GEMMFp32SmallBatch(weight.data, input, output, batch_size,
                                      output_size, input_size, stream);
    return;
  }

  // Per-row fallback serves only non-Q8_0 types (exact-shared covers Q8_0),
  // so the prequant branch is dead here; keep the legacy path (no scratch).
  for (std::size_t row = 0; row < batch_size; ++row) {
    LaunchGEMV(weight.data, weight.type, input + (row * input_size),
               output + (row * output_size), output_size, input_size, stream,
               nullptr, 0);
  }
}

void LaunchFfnActivation(const models::QwenLayerWeights& layer,
                         const QwenGpuScratchView& scratch,
                         std::size_t batch_size, std::size_t intermediate_size,
                         std::size_t hidden_size, hipStream_t stream,
                         int role_base = -1) {
  const int role = role_base >= 0 ? kRoleFfnGateUp + role_base : kRoleOther;
  const auto& gate = layer.ffn_gate;
  const auto& up = layer.ffn_up;
  const bool packed_format = gate.type == core::GgmlType::kQ4_K ||
                             gate.type == core::GgmlType::kQ5_K ||
                             gate.type == core::GgmlType::kQ6_K ||
                             gate.type == core::GgmlType::kIQ4_XS ||
                             gate.type == core::GgmlType::kQ8_0;
  if (batch_size >= 2 && intermediate_size == 17408 && hidden_size == 5120 &&
      packed_format && gate.type == up.type &&
      gate.num_elements == intermediate_size * hidden_size &&
      up.num_elements == gate.num_elements) {
    const std::size_t matrix_bytes = gate.EncodedSizeBytes();
    const std::size_t packed_elements = 2 * batch_size * intermediate_size;
    if (gate.available_bytes >= 2 * matrix_bytes &&
        static_cast<const std::byte*>(gate.data) + matrix_bytes == up.data) {
      if (!UseWideProjection(gate.type, batch_size, role) &&
          TryLaunchPackedQuantSwiGLUFp32(
              gate.type, gate.data, scratch.decode.normed.data(),
              scratch.ffn.activation.data(), batch_size, intermediate_size,
              hidden_size, stream))
        return;
      if (scratch.decode.weight_bf16.size_bytes() >=
          packed_elements * sizeof(float)) {
        // Adjacent GGUF tensors form one matrix with twice as many output rows.
        // Exact projections do not need dequantization scratch; reuse it until
        // SwiGLU has consumed the packed gate/up rows on this stream.
        auto* const packed =
            reinterpret_cast<float*>(scratch.decode.weight_bf16.data());
        LaunchProjection(gate, scratch.decode.normed.data(), packed, batch_size,
                         2 * intermediate_size, hidden_size, stream, scratch,
                         role);
        LaunchPackedSwiGLUActivation(packed, scratch.ffn.activation.data(),
                                     batch_size, intermediate_size, stream);
        return;
      }
    }
  }
  LaunchProjection(gate, scratch.decode.normed.data(), scratch.ffn.gate.data(),
                   batch_size, intermediate_size, hidden_size, stream, scratch,
                   role);
  LaunchProjection(up, scratch.decode.normed.data(), scratch.ffn.up.data(),
                   batch_size, intermediate_size, hidden_size, stream, scratch,
                   role);
  LaunchBatchedSwiGLUActivation(scratch.ffn.gate.data(), scratch.ffn.up.data(),
                                scratch.ffn.activation.data(), nullptr,
                                batch_size * intermediate_size, stream);
}

struct SsmControls {
  const float* alpha;
  const float* beta;
  std::size_t row_stride;
};

SsmControls LaunchSsmControls(const models::QwenLayerWeights& layer,
                              const QwenGpuScratchView& scratch,
                              std::size_t batch_size,
                              std::size_t time_step_rank,
                              std::size_t hidden_size, hipStream_t stream,
                              int role_base = -1) {
  const int role = role_base >= 0 ? kRoleSsmControl + role_base : kRoleOther;
  const auto& alpha = layer.ssm_alpha;
  const auto& beta = layer.ssm_beta;
  if (time_step_rank == 48 && hidden_size == 5120 &&
      alpha.type == core::GgmlType::kQ8_0 && beta.type == alpha.type &&
      alpha.num_elements == time_step_rank * hidden_size &&
      beta.num_elements == alpha.num_elements) {
    const std::size_t matrix_bytes = alpha.EncodedSizeBytes();
    const std::size_t row_stride = 2 * time_step_rank;
    if (alpha.available_bytes >= 2 * matrix_bytes &&
        static_cast<const std::byte*>(alpha.data) + matrix_bytes == beta.data &&
        scratch.decode.weight_bf16.size_bytes() >=
            batch_size * row_stride * sizeof(float)) {
      // Adjacent control matrices share one launch. Recurrence already accepts
      // a row stride, so it can consume the interleaved output directly.
      auto* const packed =
          reinterpret_cast<float*>(scratch.decode.weight_bf16.data());
      LaunchProjection(alpha, scratch.decode.normed.data(), packed, batch_size,
                       row_stride, hidden_size, stream, scratch, role);
      return {packed, packed + time_step_rank, row_stride};
    }
  }
  LaunchProjection(alpha, scratch.decode.normed.data(),
                   scratch.ssm.alpha.data(), batch_size, time_step_rank,
                   hidden_size, stream, scratch, role);
  LaunchProjection(beta, scratch.decode.normed.data(), scratch.ssm.beta.data(),
                   batch_size, time_step_rank, hidden_size, stream, scratch,
                   role);
  return {scratch.ssm.alpha.data(), scratch.ssm.beta.data(), time_step_rank};
}

}  // namespace

std::vector<tokenization::TokenId> QwenGpuExecutor::ForwardTokenBatch(
    std::span<const QwenGpuBatchItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckReset();
  if (items.size() < 2 || items.size() > kMaxDecodeBatch) {
    throw std::invalid_argument(
        "Qwen GPU decode batch requires two to eight sessions");
  }

  QwenGpuExecutor* coordinator = items.front().executor;
  if (coordinator == nullptr) {
    throw std::invalid_argument(
        "Qwen GPU decode batch contains a null session");
  }
  // Batched draft/speculative decode under q8 is explicitly unsupported (the
  // verify path maintains only the F16 plane). Refuse loudly.
  if (coordinator->policy_.UsesBlockedAttentionKv()) {
    throw std::logic_error(
        "blocked-Q8 attention does not support batched decode; use "
        "QWEN_KV_QUANT=f16");
  }
  const auto* shared_model = coordinator->model_.get();
  const std::uint64_t shared_policy = coordinator->policy_.Fingerprint();
  for (std::size_t index = 0; index < items.size(); ++index) {
    QwenGpuExecutor* executor = items[index].executor;
    if (executor == nullptr || executor->model_.get() != shared_model ||
        executor->policy_.Fingerprint() != shared_policy) {
      throw std::invalid_argument(
          "Qwen GPU decode batch sessions are not execution-compatible");
    }
    if (items[index].position >= executor->arena_.GetMaxContext()) {
      throw std::length_error(
          "token position exceeds a batched Qwen session context");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor) {
        throw std::invalid_argument(
            "Qwen GPU decode batch contains a duplicate session");
      }
    }
  }
  if (items.size() > coordinator->arena_.GetMaxBatch()) {
    throw std::length_error(
        "Qwen GPU decode width exceeds the coordinator arena capacity");
  }

  bool capture_replay = false;
  for (const auto& item : items)
    item.executor->arena_.EnsureKvRows(item.position + 1);
  std::array<models::qwen::ContinuationWrite, kMaxDecodeBatch> writes;
  for (std::size_t i = 0; i < items.size(); ++i)
    if (auto* hooks = items[i].executor->continuation_hooks_)
      hooks->BeforeWrite(items[i].position, items[i].position + 1);
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Arm(items[i].executor->continuation_hooks_);
  for (const auto& item : items)
    item.executor->arena_.PrepareKvWrite(item.position, item.position + 1);
  coordinator->arena_.SettleKvRows();
  for (const auto& item : items) {
    auto& executor = *item.executor;
    if (executor.replaying_ssm_state_) {
      executor.replaying_ssm_state_ = false;
      executor.arena_.DisableSsmReplayCapture();
    }
    // Replay and capture-flag updates may still be queued on a session's
    // stream. The coordinator takes ownership only after they finish.
    if (&executor != coordinator) {
      HIP_CHECK(hipStreamSynchronize(executor.arena_.stream));
    }
    capture_replay |= executor.arena_.IsSsmReplayCaptureActive();
    executor.arena_.MarkSsmReplayPosition(item.position);
    executor.last_hidden_offset_ = 0;
  }

  const std::size_t batch_size = items.size();
  const auto& weights = coordinator->weights_;
  const auto& config = weights.config;
  auto& arena = coordinator->arena_;
  const auto scratch = arena.GetScratchView(batch_size);
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;

  // Phase A: the shared attention-dispatcher policy for this decode batch
  // (measured thresholds + MBUFO_ATTN_* env overrides).
  const auto attn_policy = ::mbufo::core::compute::attention_dispatcher::
      AttentionDispatchPolicy::WithEnvDefaults();
  std::array<std::uint32_t, kMaxDecodeBatch> host_tokens{};
  std::array<std::uint32_t, kMaxDecodeBatch> host_positions{};
  std::array<SsmSequenceState, kMaxDecodeBatch> ssm_sequences{};
  for (std::size_t row = 0; row < batch_size; ++row) {
    host_tokens[row] = items[row].token_id;
    host_positions[row] = items[row].position;
    auto& state_arena = items[row].executor->arena_;
    auto replay = state_arena.GetSsmReplayCapture();
    replay.position = scratch.decode.prompt_tokens.data() + row;
    ssm_sequences[row] = {state_arena.BeginRecurrentWrite(), replay,
                          static_cast<std::uint32_t>(row), 1};
  }
  HIP_CHECK(hipMemcpyAsync(
      scratch.decode.prompt_tokens.data(), host_tokens.data(),
      batch_size * sizeof(std::uint32_t), hipMemcpyHostToDevice, arena.stream));
  LaunchBatchedEmbeddingLookup(weights.token_embd.data, weights.token_embd.type,
                               scratch.decode.prompt_tokens.data(),
                               scratch.decode.hidden.data(), batch_size,
                               hidden_size, arena.stream);
  for (std::size_t row = 0; row < items.size(); ++row) {
    items[row].executor->vision_input_.Inject(
        scratch.decode.hidden.data() + row * hidden_size, items[row].position,
        1, hidden_size, 1, arena.stream);
  }
  if (capture_replay) {
    // Embedding has consumed the token IDs. Reuse the buffer for the actual
    // per-session positions until every recurrent layer has captured its row.
    HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                             host_positions.data(),
                             batch_size * sizeof(std::uint32_t),
                             hipMemcpyHostToDevice, arena.stream));
  }

  EmitDecodeRouteTelemetry(weights, coordinator->policy_);
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    const auto& layer = weights.layers[layer_index];
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.attn_norm.data),
                         scratch.decode.normed.data(), nullptr, batch_size,
                         hidden_size, 1e-6F, arena.stream);

    if (layer.is_full_attention) {
      LaunchProjection(layer.attn_q, scratch.decode.normed.data(),
                       scratch.ssm.qkv.data(), batch_size, q_projection_size,
                       hidden_size, arena.stream, scratch, kRoleAttnQ);
      LaunchProjection(layer.attn_k, scratch.decode.normed.data(),
                       scratch.attention.k.data(), batch_size, kv_size,
                       hidden_size, arena.stream, scratch, kRoleAttnK);
      LaunchProjection(layer.attn_v, scratch.decode.normed.data(),
                       scratch.attention.v.data(), batch_size, kv_size,
                       hidden_size, arena.stream, scratch, kRoleAttnV);
      LaunchBatchedUnpackQG(scratch.ssm.qkv.data(), scratch.attention.q.data(),
                            scratch.ssm.gate.data(), batch_size,
                            config.num_attention_heads, config.head_dim,
                            arena.stream);

      if (!layer.attn_q_norm.empty()) {
        LaunchBatchedPerHeadRMSNorm(
            scratch.attention.q.data(),
            static_cast<const float*>(layer.attn_q_norm.data),
            scratch.attention.q.data(), batch_size, config.num_attention_heads,
            config.head_dim, 1e-6F, arena.stream);
      }
      if (!layer.attn_k_norm.empty()) {
        LaunchBatchedPerHeadRMSNorm(
            scratch.attention.k.data(),
            static_cast<const float*>(layer.attn_k_norm.data),
            scratch.attention.k.data(), batch_size, config.num_key_value_heads,
            config.head_dim, 1e-6F, arena.stream);
      }

      const std::uint32_t attention_layer =
          layer_index / config.full_attention_interval;
      for (std::size_t row = 0; row < batch_size; ++row) {
        auto& state_arena = items[row].executor->arena_;
        const std::size_t total_k = state_arena.GetAttentionKvPlaneElements();
        float* query = scratch.attention.q.data() + (row * attention_size);
        float* key = scratch.attention.k.data() + (row * kv_size);
        float* value = scratch.attention.v.data() + (row * kv_size);
        float* gate = scratch.ssm.gate.data() + (row * attention_size);
        float* context = scratch.ssm.out.data() + (row * attention_size);
        const std::uint32_t position = items[row].position;

        LaunchRoPE(query, key, config.num_attention_heads,
                   config.num_key_value_heads, config.head_dim,
                   config.rotary_dim, position, config.rope_theta, arena.stream,
                   items[row].executor->vision_input_.rope());
        // Phase A: route decode attention through the shared dispatcher.
        // This batch is F16-only (blocked throws above), so the dispatcher
        // returns kLegacy and the LaunchAttention path below runs unchanged;
        // the consult is the single policy choke point (MBUFO_ATTN_DISPATCH=0
        // kill-switch included).
        namespace attn_disp = ::mbufo::core::compute::attention_dispatcher;
        attn_disp::AttentionDispatchInput attn_in;
        attn_in.q_len = 1;
        attn_in.kv_len = position + 1;
        attn_in.head_dim = config.head_dim;
        attn_in.heads = config.num_attention_heads;
        attn_in.kv_heads = config.num_key_value_heads;
        attn_in.window = 0;  // decode rows are dense-causal here
        const attn_disp::AttentionRoute attn_route =
            attn_disp::RouteAttention(attn_in, attn_policy);
        (void)attn_route;  // F16-only batch: always kLegacy today.
        const bool use_split_k = detail::IsSplitKDecodeAttentionSupported(
            static_cast<std::size_t>(position) + 1, config.num_attention_heads,
            config.num_key_value_heads, config.head_dim);
        LaunchAttention(
            query, key, value, gate, state_arena.d_kv_cache,
            OffsetIfPresent(state_arena.d_kv_cache, total_k),
            state_arena.d_attention_kv_f16,
            OffsetIfPresent(
                static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                total_k),
            context, attention_layer, position, state_arena.GetMaxContext(),
            config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, arena.stream,
            use_split_k ? arena.d_split_k_attention : nullptr);
      }
      LaunchProjection(layer.attn_output, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       attention_size, arena.stream, scratch, kRoleAttnOutput);
    } else {
      LaunchProjection(layer.attn_qkv, scratch.decode.normed.data(),
                       scratch.ssm.qkv.data(), batch_size, ssm_qkv_size,
                       hidden_size, arena.stream, scratch, kRoleSsmQkv);
      LaunchProjection(layer.attn_gate, scratch.decode.normed.data(),
                       scratch.ssm.gate.data(), batch_size, ssm_inner_size,
                       hidden_size, arena.stream, scratch, kRoleSsmGate);
      const auto controls =
          LaunchSsmControls(layer, scratch, batch_size, time_step_rank,
                            hidden_size, arena.stream, 0);

      LaunchSSMConvRecurrenceBatch(
          scratch.ssm.qkv.data(),
          static_cast<const float*>(layer.ssm_conv1d.data),
          scratch.ssm.conv_out.data(), controls.alpha, controls.beta,
          static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data),
          static_cast<const float*>(layer.ssm_norm.data),
          scratch.ssm.gate.data(), scratch.ssm.out.data(),
          std::span(ssm_sequences).first(batch_size),
          config.SsmLayerIndex(layer_index), ssm_qkv_size,
          config.ssm_group_count, config.ssm_time_step_rank,
          config.ssm_state_size, config.SsmValueSize(), controls.row_stride,
          ssm_inner_size, arena.stream, arena.GetRecurrentStateStorage());

      LaunchProjection(layer.ssm_out, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       ssm_inner_size, arena.stream, scratch, kRoleSsmOut);
    }

    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.attention.output.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena.stream);
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.ffn_norm.data),
                         scratch.decode.normed.data(), nullptr, batch_size,
                         hidden_size, 1e-6F, arena.stream);

    if (layer.is_moe) {
      // Routed MoE (qwen35moe) via the shared routed core; the residual
      // link below is shared with the dense path.
      std::string moe_error;
      if (!MoeForwardHip(config, layer, scratch.decode.normed.data(), nullptr,
                         scratch.ffn.out.data(),
                         static_cast<std::uint32_t>(batch_size),
                         arena.GetMoeScratchView(), arena.stream,
                         arena.hipblas_handle, scratch.decode.preq_q81.data(),
                         scratch.decode.preq_q81.size_bytes(), &moe_error)) {
        throw std::runtime_error("Qwen MoE batch decode failed: " + moe_error);
      }
    } else {
      LaunchFfnActivation(layer, scratch, batch_size, intermediate_size,
                          hidden_size, arena.stream, 0);
      LaunchProjection(layer.ffn_down, scratch.ffn.activation.data(),
                       scratch.ffn.out.data(), batch_size, hidden_size,
                       intermediate_size, arena.stream, scratch, kRoleFfnDown);
    }
    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.ffn.out.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena.stream);

    for (std::size_t row = 0; row < batch_size; ++row) {
      auto& state_arena = items[row].executor->arena_;
      if (const auto tap = state_arena.GetTargetLayerCaptureIndex(layer_index);
          tap.has_value()) {
        HIP_CHECK(hipMemcpyAsync(
            state_arena.d_target_layer_features + (*tap * hidden_size),
            scratch.decode.hidden.data() + (row * hidden_size),
            hidden_size * sizeof(float), hipMemcpyDeviceToDevice,
            arena.stream));
      }
    }
  }

  LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                       static_cast<const float*>(weights.output_norm.data),
                       scratch.decode.normed.data(), nullptr, batch_size,
                       hidden_size, 1e-6F, arena.stream);
  coordinator->EnsureVerificationLogits(batch_size);
  LaunchProjection(weights.output, scratch.decode.normed.data(),
                   coordinator->d_verification_logits_, batch_size, vocab_size,
                   hidden_size, arena.stream, scratch, kRoleLmHead);
  LaunchBatchedGPUArgmax(coordinator->d_verification_logits_,
                         scratch.decode.prompt_tokens.data(), batch_size,
                         vocab_size, scratch.ffn.out, arena.stream);

  std::array<std::uint32_t, kMaxDecodeBatch> host_frontiers{};
  HIP_CHECK(hipMemcpyAsync(
      host_frontiers.data(), scratch.decode.prompt_tokens.data(),
      batch_size * sizeof(std::uint32_t), hipMemcpyDeviceToHost, arena.stream));
  for (std::size_t row = 0; row < batch_size; ++row) {
    auto& state_arena = items[row].executor->arena_;
    if (&state_arena != &arena || row != 0) {
      HIP_CHECK(hipMemcpyAsync(
          state_arena.d_hidden,
          scratch.decode.hidden.data() + (row * hidden_size),
          hidden_size * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
    }
    HIP_CHECK(hipMemcpyAsync(
        state_arena.d_logits,
        coordinator->d_verification_logits_ + (row * vocab_size),
        vocab_size * sizeof(float), hipMemcpyDeviceToDevice, arena.stream));
  }
  HIP_CHECK(hipStreamSynchronize(arena.stream));

  for (std::size_t row = 0; row < batch_size; ++row)
    (void)CheckedSampleToken(host_frontiers[row], vocab_size);
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Commit(items[i].position + 1, true);
  return {host_frontiers.begin(),
          host_frontiers.begin() + static_cast<std::ptrdiff_t>(batch_size)};
}

std::vector<tokenization::TokenId>
QwenGpuExecutor::ForwardDecodeEquivalentVerificationChunk(
    std::span<const tokenization::TokenId> candidate_tokens,
    std::uint32_t start_pos, bool capture_logits) {
  if (candidate_tokens.empty()) {
    h_verification_hidden_.clear();
    h_verification_logits_.clear();
    last_verification_rows_ = 0;
    return {};
  }
  const QwenGpuVerificationItem item{this, candidate_tokens, start_pos,
                                     capture_logits};
  auto predictions = ForwardVerificationBatch(std::span(&item, 1));
  return std::move(predictions.front());
}

std::vector<std::vector<tokenization::TokenId>>
QwenGpuExecutor::ForwardVerificationBatch(
    std::span<const QwenGpuVerificationItem> items) {
  for (const auto& item : items)
    if (item.executor)
      item.executor->CheckReset();
  if (items.empty() || items.size() > kMaxDecodeBatch ||
      items.front().executor == nullptr) {
    throw std::invalid_argument(
        "Qwen verification requires one to eight sessions");
  }
  auto& coordinator = *items.front().executor;
  auto& arena_ = coordinator.arena_;
  const auto& weights_ = coordinator.weights_;
  const auto& config = weights_.config;
  // Blocked-Q8 verification: the fused write below keeps the F16 plane
  // canonical; the same final rows are appended to the layer blocked cache
  // and the read goes through the shared blocked direct-read kernel, exactly
  // like the single-row decode path. Positional writes need no rollback.
  const bool use_blocked_kv = coordinator.policy_.UsesBlockedAttentionKv();
  // Same rule as the single-token decode step (verification must read exactly what AR decode reads).
  static const bool kNoBlockedSplitK = std::getenv("MBUFO_QWEN_BLOCKED_NO_SPLITK") != nullptr;
  const bool blocked_splitk = !kNoBlockedSplitK && use_blocked_kv && arena_.d_split_k_qtile != nullptr;
  const bool capture_prompt_hidden_ = coordinator.capture_prompt_hidden_;
  const auto policy = coordinator.policy_.Fingerprint();
  constexpr std::size_t kMaxRows = kMaxDecodeBatch * kMaxDecodeBatch;
  std::array<std::size_t, kMaxDecodeBatch> offsets{};
  std::size_t batch_size = 0;
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    const auto* executor = item.executor;
    if (executor == nullptr || executor->model_ != coordinator.model_ ||
        executor->policy_.Fingerprint() != policy ||
        executor->capture_prompt_hidden_ != capture_prompt_hidden_ ||
        !std::ranges::equal(executor->arena_.GetTargetLayerCapture(),
                            arena_.GetTargetLayerCapture()) ||
        item.tokens.empty() || item.tokens.size() > kMaxDecodeBatch) {
      throw std::invalid_argument(
          "Qwen verification has incompatible sessions or token counts");
    }
    for (std::size_t previous = 0; previous < index; ++previous) {
      if (items[previous].executor == executor)
        throw std::invalid_argument("Qwen verification repeats a session");
    }
    if (item.position > executor->arena_.GetMaxContext() ||
        item.tokens.size() > executor->arena_.GetMaxContext() - item.position) {
      throw std::length_error("Qwen verification exceeds a session context");
    }
    offsets[index] = batch_size;
    batch_size += item.tokens.size();
  }
  if (batch_size > arena_.GetMaxBatch()) {
    throw std::length_error(
        "Qwen verification exceeds coordinator scratch capacity");
  }
  for (const auto& item : items)
    item.executor->arena_.EnsureKvRows(
        item.position + static_cast<std::uint32_t>(item.tokens.size()));
  std::array<models::qwen::ContinuationWrite, kMaxDecodeBatch> writes;
  for (std::size_t i = 0; i < items.size(); ++i)
    if (auto* hooks = items[i].executor->continuation_hooks_)
      hooks->BeforeWrite(items[i].position,
                         items[i].position + static_cast<std::uint32_t>(
                                                 items[i].tokens.size()));
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Arm(items[i].executor->continuation_hooks_);
  for (const auto& item : items)
    item.executor->arena_.PrepareKvWrite(
        item.position,
        item.position + static_cast<std::uint32_t>(item.tokens.size()));
  arena_.SettleKvRows();
  for (const auto& item : items) {
    auto& executor = *item.executor;
    if (&executor != &coordinator)
      HIP_CHECK(hipStreamSynchronize(executor.arena_.stream));
    executor.replaying_ssm_state_ = false;
    executor.last_verification_rows_ = item.tokens.size();
    executor.h_verification_hidden_.clear();
    executor.h_verification_logits_.clear();
  }
  const auto scratch = arena_.GetScratchView(batch_size);
  const std::size_t hidden_size = config.hidden_size;
  const std::size_t intermediate_size = config.intermediate_size;
  const std::size_t vocab_size = config.vocab_size;
  const std::size_t attention_size = config.AttentionSize();
  const std::size_t kv_size =
      static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim;
  const std::size_t q_projection_size = 2 * attention_size;
  const std::size_t ssm_qkv_size = config.SsmQkvSize();
  const std::size_t ssm_inner_size = config.ssm_inner_size;
  const std::size_t time_step_rank = config.ssm_time_step_rank;
  const std::size_t captured_layer_count =
      arena_.GetTargetLayerCapture().size();
  const std::size_t feature_width = captured_layer_count * hidden_size;
  const std::size_t feature_elements =
      capture_prompt_hidden_ ? batch_size * feature_width : 0;
  const std::size_t feature_rows =
      feature_elements / vocab_size + (feature_elements % vocab_size != 0);
  // The last FFN releases this scratch before the vocabulary projection.
  // Reuse it for the combined rows; each session retains only its own logits.
  const auto full_gate = arena_.GetScratchView(arena_.GetMaxBatch()).ffn.gate;
  const bool reuse_gate =
      items.size() > 1 && full_gate.size() >= batch_size * vocab_size;
  coordinator.EnsureVerificationLogits(std::max(
      reuse_gate ? items.front().tokens.size() : batch_size, feature_rows));
  auto* const feature_buffer = coordinator.d_verification_logits_;
  auto* const logits_buffer =
      reuse_gate ? full_gate.data() : coordinator.d_verification_logits_;
  for (const auto& item : items) {
    if (item.executor != &coordinator)
      item.executor->EnsureVerificationLogits(item.tokens.size());
    if (capture_prompt_hidden_)
      item.executor->h_verification_hidden_.resize(
          item.tokens.size() * (feature_width ? feature_width : hidden_size));
  }
  std::array<std::uint32_t, kMaxRows> host_tokens{};
  std::array<std::uint32_t, kMaxRows> host_positions{};
  std::array<SsmSequenceState, kMaxDecodeBatch> ssm_sequences{};
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& state_arena = item.executor->arena_;
    auto replay = state_arena.GetSsmReplayCapture();
    replay.position = scratch.decode.prompt_tokens.data() + offsets[index];
    ssm_sequences[index] = {state_arena.BeginRecurrentWrite(), replay,
                            static_cast<std::uint32_t>(offsets[index]),
                            static_cast<std::uint32_t>(item.tokens.size())};
    for (std::size_t row = 0; row < item.tokens.size(); ++row) {
      const auto position = item.position + static_cast<std::uint32_t>(row);
      host_tokens[offsets[index] + row] = item.tokens[row];
      host_positions[offsets[index] + row] = position;
      item.executor->arena_.MarkSsmReplayPosition(position);
    }
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_tokens.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  LaunchBatchedEmbeddingLookup(
      weights_.token_embd.data, weights_.token_embd.type,
      scratch.decode.prompt_tokens.data(), scratch.decode.hidden.data(),
      batch_size, hidden_size, arena_.stream);
  for (std::size_t index = 0; index < items.size(); ++index) {
    items[index].executor->vision_input_.Inject(
        scratch.decode.hidden.data() + offsets[index] * hidden_size,
        items[index].position, items[index].tokens.size(), hidden_size, 1,
        arena_.stream);
  }
  HIP_CHECK(hipMemcpyAsync(scratch.decode.prompt_tokens.data(),
                           host_positions.data(),
                           batch_size * sizeof(std::uint32_t),
                           hipMemcpyHostToDevice, arena_.stream));
  EmitDecodeRouteTelemetry(weights_, coordinator.policy_);
  for (std::uint32_t layer_index = 0; layer_index < config.num_layers;
       ++layer_index) {
    const auto& layer = weights_.layers[layer_index];
    const auto route_plan =
        ResolveQwenLayerRoute(coordinator.policy_, QwenExecutionMode::kDecode,
                              layer.is_full_attention);

    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.attn_norm.data),
                         scratch.decode.normed.data(), nullptr, batch_size,
                         hidden_size, 1e-6F, arena_.stream);

    if (layer.is_full_attention) {
      LaunchProjection(layer.attn_q, scratch.decode.normed.data(),
                       scratch.ssm.qkv.data(), batch_size, q_projection_size,
                       hidden_size, arena_.stream, scratch, kVerifyRoleBase + kRoleAttnQ);
      LaunchProjection(layer.attn_k, scratch.decode.normed.data(),
                       scratch.attention.k.data(), batch_size, kv_size,
                       hidden_size, arena_.stream, scratch, kVerifyRoleBase + kRoleAttnK);
      LaunchProjection(layer.attn_v, scratch.decode.normed.data(),
                       scratch.attention.v.data(), batch_size, kv_size,
                       hidden_size, arena_.stream, scratch, kVerifyRoleBase + kRoleAttnV);
      LaunchBatchedUnpackQG(scratch.ssm.qkv.data(), scratch.attention.q.data(),
                            scratch.ssm.gate.data(), batch_size,
                            config.num_attention_heads, config.head_dim,
                            arena_.stream);

      const std::uint32_t attention_layer =
          layer_index / config.full_attention_interval;
      const bool fused_qknorm_rope_kv =
          route_plan.fuse_qk_norm_rope_kv &&
          detail::IsFusedQkNormSupported(config.head_dim);
      if (!fused_qknorm_rope_kv) {
        if (!layer.attn_q_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              scratch.attention.q.data(),
              static_cast<const float*>(layer.attn_q_norm.data),
              scratch.attention.q.data(), batch_size,
              config.num_attention_heads, config.head_dim, 1e-6F,
              arena_.stream);
        }
        if (!layer.attn_k_norm.empty()) {
          LaunchBatchedPerHeadRMSNorm(
              scratch.attention.k.data(),
              static_cast<const float*>(layer.attn_k_norm.data),
              scratch.attention.k.data(), batch_size,
              config.num_key_value_heads, config.head_dim, 1e-6F,
              arena_.stream);
        }
      }

      for (std::size_t index = 0; index < items.size(); ++index) {
        const auto& item = items[index];
        auto& state_arena = item.executor->arena_;
        const std::size_t offset = offsets[index];
        const std::size_t sequence_size = item.tokens.size();
        const std::uint32_t start_pos = item.position;
        const std::size_t total_k = state_arena.GetAttentionKvPlaneElements();
        if (fused_qknorm_rope_kv) {
          LaunchBatchedFusedQKNormRoPEKvWrite(
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.attention.k.data() + offset * kv_size),
              (scratch.attention.v.data() + offset * kv_size),
              static_cast<const float*>(layer.attn_q_norm.data),
              static_cast<const float*>(layer.attn_k_norm.data),
              (scratch.attention.q.data() + offset * attention_size),
              (scratch.attention.k.data() + offset * kv_size),
              state_arena.d_kv_cache,
              OffsetIfPresent(state_arena.d_kv_cache, total_k),
              state_arena.d_attention_kv_f16,
              OffsetIfPresent(
                  static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                  total_k),
              attention_layer, start_pos, sequence_size,
              state_arena.GetMaxContext(), config.num_attention_heads,
              config.num_key_value_heads, config.head_dim, config.rotary_dim,
              config.rope_theta, 1e-6F, arena_.stream,
              item.executor->vision_input_.rope());
          if (use_blocked_kv) {
            // Mirror ExecuteDecodeStep: append the same final rows to the
            // blocked sidecar, then read through the blocked direct-read
            // kernel so verification matches q8 AR decode exactly. Rows of
            // one item are contiguous, so the row-position word at this
            // item offset is the scalar base both kernels dereference.
            const std::uint32_t* d_item_pos =
                scratch.decode.prompt_tokens.data() + offsets[index];
            std::uint8_t* blocked_k = state_arena.d_attention_kv_blocked_k +
                static_cast<std::size_t>(attention_layer) *
                    state_arena.BlockedKvLayerBytesK();
            std::uint8_t* blocked_v = state_arena.d_attention_kv_blocked_v +
                static_cast<std::size_t>(attention_layer) *
                    state_arena.BlockedKvLayerBytesV();
            WriteQwenBlockedKv(
                scratch.attention.k.data() + offset * kv_size,
                scratch.attention.v.data() + offset * kv_size, blocked_k,
                blocked_v, static_cast<std::uint32_t>(sequence_size),
                config.num_key_value_heads, config.head_dim, d_item_pos,
                arena_.stream, coordinator.policy_.KeyBlockBytes(),
                coordinator.policy_.ValueBlockBytes(),
                coordinator.policy_.KeyRange(),
                coordinator.policy_.ValueRange());
            ReadQwenBlockedAttention(
                scratch.attention.q.data() + offset * attention_size, blocked_k,
                blocked_v, scratch.ssm.gate.data() + offset * attention_size,
                scratch.ssm.out.data() + offset * attention_size,
                static_cast<std::uint32_t>(sequence_size), d_item_pos,
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, arena_.stream,
                blocked_splitk ? start_pos + static_cast<std::uint32_t>(sequence_size) : 0U,
                blocked_splitk ? arena_.d_split_k_qtile : nullptr,
                blocked_splitk ? 8 * detail::DecodeAttentionScratchElements(
                                         config.num_attention_heads, config.head_dim) *
                                     sizeof(float)
                               : 0,
                coordinator.policy_.KeyBlockBytes(),
                coordinator.policy_.ValueBlockBytes());
          } else {
            // Exact verification projections do not use weight dequantization
            // scratch. Reuse it for independent split-K rows without allocating
            // another buffer or changing the scalar decode workspace.
            auto attention_scratch = scratch.attention.split_k;
            if (scratch.decode.weight_bf16.size_bytes() >=
                sequence_size * attention_scratch.size_bytes()) {
              attention_scratch = {
                  reinterpret_cast<float*>(scratch.decode.weight_bf16.data()),
                  sequence_size * attention_scratch.size()};
            }
            LaunchCausalDecodeAttention(
                (scratch.attention.q.data() + offset * attention_size),
                (scratch.ssm.gate.data() + offset * attention_size),
                state_arena.d_kv_cache,
                OffsetIfPresent(state_arena.d_kv_cache, total_k),
                state_arena.d_attention_kv_f16,
                OffsetIfPresent(
                    static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                    total_k),
                (scratch.ssm.out.data() + offset * attention_size),
                attention_layer, start_pos, sequence_size,
                state_arena.GetMaxContext(), config.num_attention_heads,
                config.num_key_value_heads, config.head_dim, arena_.stream,
                attention_scratch);
          }
        } else {
          if (use_blocked_kv) {
            throw std::logic_error(
                "blocked-Q8 verification requires the fused QK-norm/RoPE/KV "
                "write path");
          }
          for (std::size_t row = 0; row < sequence_size; ++row) {
            float* const query =
                (scratch.attention.q.data() + offset * attention_size) +
                (row * attention_size);
            float* const key = (scratch.attention.k.data() + offset * kv_size) +
                               (row * kv_size);
            const std::uint32_t position = host_positions[offset + row];
            LaunchRoPE(query, key, config.num_attention_heads,
                       config.num_key_value_heads, config.head_dim,
                       config.rotary_dim, position, config.rope_theta,
                       arena_.stream, item.executor->vision_input_.rope());
            LaunchAttention(
                query, key,
                (scratch.attention.v.data() + offset * kv_size) + row * kv_size,
                (scratch.ssm.gate.data() + offset * attention_size) +
                    row * attention_size,
                state_arena.d_kv_cache,
                OffsetIfPresent(state_arena.d_kv_cache, total_k),
                state_arena.d_attention_kv_f16,
                OffsetIfPresent(
                    static_cast<std::uint16_t*>(state_arena.d_attention_kv_f16),
                    total_k),
                (scratch.ssm.out.data() + offset * attention_size) +
                    row * attention_size,
                attention_layer, position, state_arena.GetMaxContext(),
                config.num_attention_heads, config.num_key_value_heads,
                config.head_dim, arena_.stream,
                state_arena.d_split_k_attention);
          }
        }
      }
      LaunchProjection(layer.attn_output, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       attention_size, arena_.stream, scratch, kVerifyRoleBase + kRoleAttnOutput);
    } else {
      LaunchProjection(layer.attn_qkv, scratch.decode.normed.data(),
                       scratch.ssm.qkv.data(), batch_size, ssm_qkv_size,
                       hidden_size, arena_.stream, scratch, kVerifyRoleBase + kRoleSsmQkv);
      LaunchProjection(layer.attn_gate, scratch.decode.normed.data(),
                       scratch.ssm.gate.data(), batch_size, ssm_inner_size,
                       hidden_size, arena_.stream, scratch, kVerifyRoleBase + kRoleSsmGate);
      const auto controls =
          LaunchSsmControls(layer, scratch, batch_size, time_step_rank,
                            hidden_size, arena_.stream, kVerifyRoleBase);
      LaunchSSMConvRecurrenceBatch(
          scratch.ssm.qkv.data(),
          static_cast<const float*>(layer.ssm_conv1d.data),
          scratch.ssm.conv_out.data(), controls.alpha, controls.beta,
          static_cast<const float*>(layer.ssm_a.data),
          static_cast<const float*>(layer.ssm_dt.data),
          static_cast<const float*>(layer.ssm_norm.data),
          scratch.ssm.gate.data(), scratch.ssm.out.data(),
          std::span(ssm_sequences).first(items.size()),
          config.SsmLayerIndex(layer_index), ssm_qkv_size,
          config.ssm_group_count, config.ssm_time_step_rank,
          config.ssm_state_size, config.SsmValueSize(), controls.row_stride,
          ssm_inner_size, arena_.stream, arena_.GetRecurrentStateStorage());

      LaunchProjection(layer.ssm_out, scratch.ssm.out.data(),
                       scratch.attention.output.data(), batch_size, hidden_size,
                       ssm_inner_size, arena_.stream, scratch, kVerifyRoleBase + kRoleSsmOut);
    }

    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.attention.output.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena_.stream);
    LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                         static_cast<const float*>(layer.ffn_norm.data),
                         scratch.decode.normed.data(), nullptr, batch_size,
                         hidden_size, 1e-6F, arena_.stream);

    LaunchFfnActivation(layer, scratch, batch_size, intermediate_size,
                        hidden_size, arena_.stream, kVerifyRoleBase);
    LaunchProjection(layer.ffn_down, scratch.ffn.activation.data(),
                     scratch.ffn.out.data(), batch_size, hidden_size,
                     intermediate_size, arena_.stream, scratch, kVerifyRoleBase + kRoleFfnDown);
    LaunchBatchedResidualAdd(
        scratch.decode.hidden.data(), scratch.ffn.out.data(),
        scratch.decode.hidden.data(), batch_size, hidden_size, arena_.stream);
    if (capture_prompt_hidden_) {
      if (const auto tap = arena_.GetTargetLayerCaptureIndex(layer_index);
          tap.has_value()) {
        float* const destination = feature_buffer + (*tap * hidden_size);
        HIP_CHECK(hipMemcpy2DAsync(destination, feature_width * sizeof(float),
                                   scratch.decode.hidden.data(),
                                   hidden_size * sizeof(float),
                                   hidden_size * sizeof(float), batch_size,
                                   hipMemcpyDeviceToDevice, arena_.stream));
      }
    }
  }

  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t offset = offsets[index];
    if (capture_prompt_hidden_ && captured_layer_count > 0) {
      HIP_CHECK(
          hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         feature_buffer + offset * feature_width,
                         item.tokens.size() * feature_width * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream));
      HIP_CHECK(hipMemcpyAsync(
          executor.arena_.d_target_layer_features,
          feature_buffer + (offset + item.tokens.size() - 1) * feature_width,
          feature_width * sizeof(float), hipMemcpyDeviceToDevice,
          arena_.stream));
    } else if (capture_prompt_hidden_) {
      HIP_CHECK(
          hipMemcpyAsync(executor.h_verification_hidden_.data(),
                         scratch.decode.hidden.data() + offset * hidden_size,
                         item.tokens.size() * hidden_size * sizeof(float),
                         hipMemcpyDeviceToHost, arena_.stream));
    }
    if (&executor == &coordinator) {
      executor.last_hidden_offset_ = (item.tokens.size() - 1) * hidden_size;
    } else {
      HIP_CHECK(hipMemcpyAsync(
          executor.arena_.d_hidden,
          scratch.decode.hidden.data() +
              (offset + item.tokens.size() - 1) * hidden_size,
          hidden_size * sizeof(float), hipMemcpyDeviceToDevice, arena_.stream));
      executor.last_hidden_offset_ = 0;
    }
  }
  LaunchBatchedRMSNorm(scratch.decode.hidden.data(),
                       static_cast<const float*>(weights_.output_norm.data),
                       scratch.decode.normed.data(), nullptr, batch_size,
                       hidden_size, 1e-6F, arena_.stream);
  LaunchProjection(weights_.output, scratch.decode.normed.data(), logits_buffer,
                   batch_size, vocab_size, hidden_size, arena_.stream, scratch, kVerifyRoleBase + kRoleLmHead);
  auto* const d_out_tokens = scratch.decode.prompt_tokens.data();
  LaunchBatchedGPUArgmax(logits_buffer, d_out_tokens, batch_size, vocab_size,
                         scratch.ffn.out, arena_.stream);
  std::array<tokenization::TokenId, kMaxRows> host_predictions{};
  HIP_CHECK(hipMemcpyAsync(host_predictions.data(), d_out_tokens,
                           batch_size * sizeof(tokenization::TokenId),
                           hipMemcpyDeviceToHost, arena_.stream));
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    auto& executor = *item.executor;
    const std::size_t count = item.tokens.size() * vocab_size;
    const auto* logits = logits_buffer + offsets[index] * vocab_size;
    if (logits != executor.d_verification_logits_) {
      HIP_CHECK(hipMemcpyAsync(executor.d_verification_logits_, logits,
                               count * sizeof(float), hipMemcpyDeviceToDevice,
                               arena_.stream));
    }
    if (item.capture_logits) {
      executor.h_verification_logits_.resize(count);
      HIP_CHECK(hipMemcpyAsync(executor.h_verification_logits_.data(), logits,
                               count * sizeof(float), hipMemcpyDeviceToHost,
                               arena_.stream));
    }
  }
  HIP_CHECK(hipStreamSynchronize(arena_.stream));
  for (std::size_t row = 0; row < batch_size; ++row)
    (void)CheckedSampleToken(host_predictions[row], vocab_size);
  std::vector<std::vector<tokenization::TokenId>> predictions;
  predictions.reserve(items.size());
  for (std::size_t index = 0; index < items.size(); ++index) {
    const auto& item = items[index];
    predictions.emplace_back(
        host_predictions.begin() + offsets[index],
        host_predictions.begin() + offsets[index] + item.tokens.size());
  }
  for (std::size_t i = 0; i < items.size(); ++i)
    writes[i].Commit(
        items[i].position + static_cast<std::uint32_t>(items[i].tokens.size()),
        false);
  return predictions;
}

}  // namespace mbufo::hip
#endif  // defined(ENGINE_ENABLE_HIP)
