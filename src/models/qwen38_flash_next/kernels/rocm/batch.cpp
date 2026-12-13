#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "qfn_mmq.h"
#include "src/core/compute/attention/mixed_batch_attn.hpp"
#include "src/core/compute/gemm/gemm.hpp"
#include "src/core/hip/managed_alloc.hpp"
#include "src/models/qwen38_flash_next/draft_vocab.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/executor.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen38_flash_next/mtp_sampling.hpp"

namespace mbufo::models::qwen38_flash_next::rocm {
namespace {

constexpr std::uint32_t kBatchSessions = 32;
// Total packed rows per ForwardBatch. Packed scratch is sized for
// max_batch (PrefillThroughCapacity, 4224); the binding constraint is
// batch_logits_. Per-item rows above kWmmaQueryRows (16) fall back to
// legacy per-item cores inside the same batch.
constexpr std::uint32_t kMaxBatchRows = 1024;
constexpr std::uint32_t kMaxBatchItemRows = 1024;
constexpr std::uint32_t kDecodeRows = 8;

namespace {
// Mixed-batch attention (on by default; MBUFO_MIXED_BATCH=0 opts out): one
// WmmaMixedAttention over packed decode + prefill-chunk rows instead of
// per-item launches. Validated envelope: decode bit-exact, chunk family
// noise (see docs/MIXED_BATCH.md); any refusal falls back to legacy cores.
bool UseMixedBatch() {
  static const bool on = [] {
    const char* e = std::getenv("MBUFO_MIXED_BATCH");
    return e == nullptr || e[0] != '0';
  }();
  return on;
}
[[nodiscard]] bool EnvOn(const char* name) {
  const char* e = std::getenv(name);
  return e != nullptr && e[0] != '\0' && e[0] != '0';
}
// Speculative (MTP verify) items join the packed mixed attention by default;
// MBUFO_MIXED_SPEC=0 keeps them on per-item cores. Measured on current code:
// verify chains match the per-item cores to 2e-6 (F16 kernel) and byte for
// byte (blocked q8/q4), with C2/C4 acceptance unchanged. The earlier 92%->46%
// collapse came from the retired WmmaMixedAttention route.
// MBUFO_MIXED_CHECK=1 also runs the per-item cores on the same rows and logs
// the largest output difference per layer. MBUFO_MIXED_LOG=1 prints one line
// per mixed launch.
bool MixedSpec() {
  static const bool on = [] {
    const char* e = std::getenv("MBUFO_MIXED_SPEC");
    return e == nullptr || e[0] == '\0' || e[0] != '0';
  }();
  return on;
}
bool MixedCheck() {
  static const bool on = EnvOn("MBUFO_MIXED_CHECK");
  return on;
}
bool MixedLog() {
  static const bool on = EnvOn("MBUFO_MIXED_LOG");
  return on;
}
// int8 WMMA mixed path (blocked K/V read directly, no F16 staging).
// Gated behind MBUFO_KV_I8 (separate from MBUFO_KV_WMMA so single-session
// routing is untouched during validation); only the int8 codec layout is
// supported (E4M3 bytes are not int8 codes, so kFp8 keeps staging).
// Default on (MBUFO_KV_I8 unset or nonzero); MBUFO_KV_I8=0 restores staging.
bool UseWmmaI8() {
  static const bool on = [] {
    const char* e = std::getenv("MBUFO_KV_I8");
    return e == nullptr || e[0] == '\0' || e[0] != '0';
  }();
  return on;
}
[[nodiscard]] std::uint32_t MixedKvKeyBytes() {
  const char* q4 = std::getenv("MBUFO_KV_Q4");
  const bool is_q4 = q4 != nullptr && *q4 != '\0' && *q4 != '0';
  return is_q4 ? kKvKey4BitBlockBytes : kKvKeyBlockBytes;
}
[[nodiscard]] std::uint32_t MixedKvValueBytes() {
  const char* v4 = std::getenv("MBUFO_KV_V4");
  const bool is_v4 = v4 != nullptr && *v4 != '\0' && *v4 != '0';
  return is_v4 ? kKvValue4BitBlockBytes : kKvKeyBlockBytes;
}
[[nodiscard]] float MixedKvKeyRange(KvFormat format) {
  if (format == KvFormat::kFp8)
    return 448.0F;
  const char* q4 = std::getenv("MBUFO_KV_Q4");
  return (q4 != nullptr && *q4 != '\0' && *q4 != '0') ? 7.0F : 127.0F;
}
[[nodiscard]] float MixedKvValueRange(KvFormat format) {
  if (format == KvFormat::kFp8)
    return 448.0F;
  const char* v4 = std::getenv("MBUFO_KV_V4");
  return (v4 != nullptr && *v4 != '\0' && *v4 != '0') ? 7.0F : 127.0F;
}
}  // namespace

bool Fail(std::string* error, const std::string& message) {
  if (error != nullptr) {
    *error = message;
  }
  return false;
}

bool Check(hipError_t status, std::string* error) {
  return status == hipSuccess || Fail(error, std::string("batched forward: ") +
                                                 hipGetErrorString(status));
}

// A cancelled row stops touching its private state. Shared projections retain
// their row layout so cancellation cannot change a peer's arithmetic/order.
template<class Item>
bool AnyActive(std::span<const Item> items) {
  bool active = false;
  for (const auto& item : items)
    active |= item.session->CheckCancellation(nullptr);
  return active;
}

WeightType EmbeddingType(core::GgmlType type) {
  switch (type) {
    case core::GgmlType::kBF16:
      return WeightType::kBF16;
    case core::GgmlType::kF16:
      return WeightType::kF16;
    case core::GgmlType::kQ8_0:
      return WeightType::kQ8_0;
    case core::GgmlType::kF32:
      return WeightType::kF32;
    default:
      throw std::logic_error("unsupported Flash-Next embedding format");
  }
}

}  // namespace

Executor::Scratch Executor::RowScratch(const Scratch& b,
                                       std::uint32_t offset) const {
  const Config& c = config();
  const std::size_t r = offset;
  auto s = b;
  s.tokens += r;
  s.res += r * c.HcDim();
  s.xn += r * c.HcDim();
  s.xn_half += r * c.HcDim();
  s.lo += r * c.hc_low_rank;
  s.hc_gate += r * c.HcDim();
  s.mixed += r * c.hidden_size;
  s.inject += r * c.hc_count * HcInjectParts(c.hidden_size);
  s.block_out += r * c.hidden_size;
  s.qkv += r * c.SsmConvChannels();
  s.z += r * c.SsmValueDim();
  s.qkvz += r * (c.SsmConvChannels() + c.SsmValueDim());
  s.alpha_beta += r * 2 * c.ssm_num_v_heads;
  s.qn += r * c.SsmKeyDim();
  s.kn += r * c.SsmKeyDim();
  s.gdn_raw += r * c.SsmValueDim();
  s.gdn_out += r * c.SsmValueDim();
  s.qg += r * (2 * c.AttentionQDim() + 2 * c.AttentionKvDim());
  s.q += r * c.AttentionQDim();
  s.attn_gate += r * c.AttentionQDim();
  s.k += r * c.AttentionKvDim();
  s.v += r * c.AttentionKvDim();
  s.iq += r * c.indexer_heads * c.indexer_head_dim;
  s.ik += r * c.indexer_head_dim;
  s.mask += r * mask_words_;
  s.ctx += r * c.AttentionQDim();
  if (c.ple_layer >= 0) {
    s.ple_emb += r * c.PleEmbeddingDim();
    s.ple_key += r * c.HcDim();
    s.ple_value += r * c.hidden_size;
    s.ple_query += r * c.HcDim();
    s.ple_gated += r * c.HcDim();
    s.ple_norm += r * c.HcDim();
    s.ple_conv += r * c.HcDim();
  }
  s.router += r * (c.num_experts + 1);
  s.ids += r * c.num_experts_used;
  s.weights += r * c.num_experts_used;
  s.gate_e += r * c.num_experts_used * c.expert_ff;
  s.up_e += r * c.num_experts_used * c.expert_ff;
  s.down_e += r * c.num_experts_used * c.hidden_size;
  s.shexp_gate += r * c.shared_expert_ff;
  s.shexp_up += r * c.shared_expert_ff;
  s.shexp_out += r * c.hidden_size;
  s.shexp_half += r * c.shared_expert_ff;
  if (has_mtp()) {
    s.mtp_h += r * c.HcDim();
    s.mtp_embd += r * c.hidden_size;
    // This allocation aliases qkvz, but has a different row stride.
    s.mtp_eproj += r * c.hidden_size;
    s.mtp_res += r * c.HcDim();
  }
  // Activation staging, attention partials and convolution staging have
  // one consumer at a time on stream_. They remain at the allocation base.
  return s;
}

void Executor::UseScratch(const Scratch& scratch) const {
  s_ = scratch;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  xn_half_ = false;
  moe_pending_ = false;
}

bool Executor::AllocateBatch(std::string* error) const {
  // Logit rows for the whole batch (kMaxBatchRows covers decodes plus any
  // chunk riders). This stays >= kBatchSessions * vocab: the MTP-heads path
  // stages prefix projections in the buffer tail.
  const std::size_t logit_bytes = static_cast<std::size_t>(kMaxBatchRows) *
                                  config().vocab_size * sizeof(float);
  return batch_logits_ != nullptr ||
         Check(hip::AllocateDevice(&batch_logits_, logit_bytes), error);
}

bool Executor::HcMixBatch(const DeviceMixer& m, const float* res, bool normed,
                          float* mixed, float* inject, std::uint32_t rows,
                          std::string* error) const {
  const auto& c = config();
  xn_half_ = false;
  DropReadyQ8();  // the batched route rewrites xn and mixed unfused
  if (!normed)
    RmsNormRows(res, m.norm.f32(), s_.xn, rows, c.HcDim(), c.hc_count,
                c.rms_eps, stream_);
  if (!DenseBatch(m.down, s_.xn, s_.lo, rows, error))
    return false;
  SiluScale(s_.lo, 1.0F / static_cast<float>(c.hc_count),
            std::size_t{rows} * c.hc_low_rank, stream_);
  if (!DenseBatch(m.up, s_.lo, s_.hc_gate, rows, error))
    return false;
  const bool fused_inject = inject != nullptr && !m.inject.empty() &&
                            m.inject.type == core::GgmlType::kF32;
  q8t_src_ = nullptr;
  half_src_ = nullptr;
  // Keep each row's scalar epilogue/reduction independently of the total
  // row count, including prompt replay and concatenated decode batches.
  HcMixEpilogue(s_.xn, s_.hc_gate, fused_inject ? m.inject.f32() : nullptr,
                mixed, inject, rows, c.hidden_size, c.hc_count, stream_);
  inject_parts_ = fused_inject ? HcInjectParts(c.hidden_size) : 1;
  if (inject != nullptr && !m.inject.empty() && !fused_inject) {
    if (!DenseBatch(m.inject, s_.xn, inject, rows, error))
      return false;
  }
  return true;
}

void Executor::CombineBatch(float* res, const float* gamma,
                            std::uint32_t rows) const {
  const auto& c = config();
  DropReadyQ8();
  HcCombine(res, s_.block_out, s_.inject, inject_parts_, gamma, s_.xn, rows,
            c.hidden_size, c.hc_count, c.rms_eps, stream_, true);
}

bool Executor::MtpForwardBatch(std::span<const MtpBatchItem> items,
                               std::string* error) const {
  RoundsGuard rounds(*this);
  const Config& c = config();
  DropReadyQ8();
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "invalid MTP body batch");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<std::uint32_t, kBatchSessions> final_rows{};
  std::uint32_t rows = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = item.tokens.size();
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || n == 0 || n > kDecodeRows ||
        (item.hidden_row < 0 &&
         (n != 1 || !item.session->mtp_.residual_valid || item.kv_only)) ||
        (item.hidden_row >= 0 &&
         static_cast<std::uint32_t>(item.hidden_row) + n >
             options_.max_speculative) ||
        item.session->mtp_.position + n > item.session->max_context_) {
      return Fail(error, "invalid MTP body request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session)
        return Fail(error, "MTP body requests must be independent");
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size)
        return Fail(error, "MTP token out of range");
    }
    offsets[i] = rows;
    rows += n;
    final_rows[i] = rows - 1;
  }
  if (rows > options_.max_batch)
    return Fail(error, "MTP body batch exceeds executor capacity");
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    const auto& item = items.front();
    return MtpForward(*item.session, item.tokens, item.hidden_row,
                      {.kv_only = item.kv_only}, error);
  }
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled() && session.continuation_hooks_) {
      const auto end = session.mtp_.position +
                       static_cast<std::uint32_t>(item.tokens.size());
      session.continuation_hooks_->BeforeWrite(
          true, session.mtp_.position, end, session.mtp_.blocks,
          end > c.indexer_top_k ? end / c.compress_ratio : session.mtp_.blocks);
    }
  }
  for (const auto& item : items)
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
  if (!AllocateBatch(error) ||
      (batch_controls_ == nullptr &&
       !Check(host_allocations_.Allocate(
                  &batch_controls_, kBatchSessions * sizeof(Session::Control)),
              error))) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto& session = *item.session;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, item.hidden_row,
                          session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
  }
  const Scratch base = s_;
  const auto& l = model_->mtp();
  const bool cache_only =
      !l.attn_qkv.empty() &&
      std::ranges::all_of(items, [](const auto& item) { return item.kv_only; });
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error))
      return false;
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens,
                base.mtp_embd, rows, c.hidden_size, 1, stream_);
    RmsNormRows(base.mtp_embd, l.nextn_enorm.f32(), base.mtp_embd, rows,
                c.hidden_size, 1, c.rms_eps, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      if (!Check(hipMemcpyAsync(session.control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error))
        return false;
      MtpHidden(session.mtp_.target_hidden, session.mtp_.h,
                &session.control_->hidden_row, s_.mtp_h, n, c.HcDim(), stream_);
    }
    RmsNormRows(base.mtp_h, l.nextn_hnorm.f32(), base.mtp_h, rows, c.HcDim(), 1,
                c.rms_eps, stream_);
    UseScratch(base);
    // Persistent draft KV uses the same projections for every prompt split,
    // catch-up length and number of independent sessions.
    if (!DenseBatch(l.nextn_fc_embedding, base.mtp_embd, base.mtp_eproj, rows,
                    error) ||
        !DenseBatch(l.nextn_fc_hidden, base.mtp_h, base.mtp_res,
                    rows * c.hc_count, error))
      return false;
    MtpAddEmbedding(base.mtp_eproj, base.mtp_res, rows, c.hidden_size,
                    c.hc_count, stream_);
    if (!HcMixBatch(l.hc_attn, base.mtp_res, false, base.mixed,
                    cache_only ? nullptr : base.inject, rows, error))
      return false;
    if (cache_only) {
      // A copy or ordinary target step needs only predictor KV. Batch the
      // same invariant projections, then stop before queries, attention,
      // the output projection and FFN whose residual would be discarded.
      auto kv = l.attn_qkv;
      const TensorRef layout{.type = kv.type, .cols = kv.cols};
      kv.data = static_cast<std::uint8_t*>(kv.data) +
                std::size_t{2} * c.AttentionQDim() * layout.RowBytes();
      kv.rows = 2 * c.AttentionKvDim();
      if (!DenseBatch(kv, base.mixed, base.qg, rows, error) ||
          !DenseBatch(l.indexer_k, base.mixed, base.ik, rows, error))
        return false;
      for (std::size_t i = 0; i < items.size(); ++i) {
        auto& session = *items[i].session;
        if (!session.CheckCancellation(nullptr))
          continue;
        ++session.mutation_epoch_;
        session.mtp_.residual_valid = false;
        const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
        const auto capacity = session.index_capacity_;
        // Blocked KV has no F16 draft caches: quantize into the blocked
        // draft rows like the single-session catch-up does, else the F16
        // pointers are null and the kernel writes into unmapped pages.
        const bool proj_ok =
            KvBlocked(options_.kv_format)
                ? PrepareAttentionKv(
                      base.qg + std::size_t{offsets[i]} * kv.rows, kv.rows,
                      nullptr, l.attn_k_norm.f32(), nullptr, nullptr,
                      session.mtp_.k_cache_kv, session.mtp_.v_cache_kv,
                      KvCodecOf(options_.kv_format),
                      MixedKvKeyRange(options_.kv_format),
                      MixedKvValueRange(options_.kv_format), MixedKvKeyBytes(),
                      MixedKvValueBytes(), n, 0, c.num_kv_heads, c.head_dim,
                      c.rotary_dim, &session.control_->mtp_position,
                      c.rope_theta, c.rms_eps, stream_,
                      session.vision_input_.rope())
                : PrepareAttention(
                      base.qg + std::size_t{offsets[i]} * kv.rows, kv.rows,
                      nullptr, l.attn_k_norm.f32(), nullptr, nullptr,
                      session.mtp_.k_cache, session.mtp_.v_cache, n, 0,
                      c.num_kv_heads, c.head_dim, c.rotary_dim,
                      &session.control_->mtp_position, c.rope_theta, c.rms_eps,
                      stream_, session.vision_input_.rope());
        if (!proj_ok)
          return Fail(error, "batched MTP cache projection failed");
        StoreRows(base.ik + std::size_t{offsets[i]} * c.indexer_head_dim,
                  session.mtp_.index_k, n, c.indexer_head_dim,
                  &session.control_->mtp_position, capacity, stream_);
        if (session.mtp_.position + n > c.indexer_top_k) {
          const auto pool = (session.mtp_.position + n) / c.compress_ratio -
                            session.mtp_.blocks;
          PoolIndexerBlocks(session.mtp_.index_k, l.indexer_k_norm.f32(),
                            session.mtp_.block_k, &session.control_->mtp_blocks,
                            &session.control_->mtp_position, n, pool,
                            c.compress_ratio, c.indexer_head_dim, c.rotary_dim,
                            c.rope_theta, c.rms_eps, capacity, stream_,
                            session.vision_input_.rope());
        }
      }
      return true;
    }
    if (!l.attn_qkv.empty()) {
      if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, rows, error))
        return false;
    } else if (!DenseBatch(l.attn_q, base.mixed, base.qg, rows, error) ||
               !DenseBatch(l.attn_k, base.mixed, base.k, rows, error) ||
               !DenseBatch(l.attn_v, base.mixed, base.v, rows, error)) {
      return false;
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      auto& session = *items[i].session;
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      auto view = RowScratch(base, offsets[i]);
      if (l.attn_qkv.empty())
        view.qg = base.qg + std::size_t{offsets[i]} * 2 * c.AttentionQDim();
      UseScratch(view);
      if (!session.CheckCancellation(nullptr)) {
        if (!Check(hipMemsetAsync(
                       s_.ctx, 0,
                       std::size_t{n} * c.AttentionQDim() * sizeof(float),
                       stream_),
                   error))
          return false;
        continue;
      }
      ++session.mutation_epoch_;
      session.mtp_.residual_valid = false;
      Session::AttentionState attention;
      attention.rope = session.vision_input_.rope();
      attention.k_cache = session.mtp_.k_cache;
      attention.v_cache = session.mtp_.v_cache;
      attention.k_cache_kv = session.mtp_.k_cache_kv;
      attention.v_cache_kv = session.mtp_.v_cache_kv;
      attention.index_k = session.mtp_.index_k;
      attention.block_k = session.mtp_.block_k;
      const bool sparse = session.mtp_.position + n > c.indexer_top_k;
      const auto complete = (session.mtp_.position + n) / c.compress_ratio;
      const auto pool = sparse ? complete - session.mtp_.blocks : 0;
      if (!Attention(l, attention, s_.mixed, s_.block_out, n,
                     &session.control_->mtp_position,
                     &session.control_->mtp_blocks, session.mtp_.position, pool,
                     session.max_context_, sparse, error, false, true, false, 0,
                     session, false, true))
        return false;
    }
    // Attention retains every catch-up KV row. Only each final residual
    // contributes to the next proposal, so compact those rows into idle
    // trunk scratch before the output projection and FFN. A one-row tail
    // in the original eight-row projection has different scalar rounding.
    const bool compact_tail = rows > kDecodeRows && rows % kDecodeRows != 1;
    Scratch tail = base;
    if (compact_tail) {
      tail.mtp_res = base.res;
      tail.ctx = base.qg;
      tail.inject = base.mtp_h;
      for (std::size_t i = 0; i < items.size(); ++i) {
        const auto r = final_rows[i];
        const auto copy = [&](float* dst, const float* src, std::size_t width) {
          return Check(hipMemcpyAsync(dst + i * width, src + r * width,
                                      width * sizeof(float),
                                      hipMemcpyDeviceToDevice, stream_),
                       error);
        };
        if (!copy(tail.mtp_res, base.mtp_res, c.HcDim()) ||
            !copy(tail.ctx, base.ctx, c.AttentionQDim()) ||
            !copy(tail.inject, base.inject, c.hc_count * inject_parts_))
          return false;
      }
    }
    const auto tail_rows =
        compact_tail ? static_cast<std::uint32_t>(items.size()) : rows;
    UseScratch(tail);
    if (!DenseBatch(l.attn_out, tail.ctx, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, l.hc_ffn.norm.f32(), tail_rows);
    if (!HcMixBatch(l.hc_ffn, tail.mtp_res, true, tail.mixed, tail.inject,
                    tail_rows, error))
      return false;
    if (!AnyActive(items))
      return true;
    if (!MoeBatch(l, tail.mixed, tail.block_out, tail_rows, error))
      return false;
    CombineBatch(tail.mtp_res, nullptr, tail_rows);
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!items[i].session->CheckCancellation(nullptr) || items[i].kv_only)
        continue;
      if (!Check(
              hipMemcpyAsync(
                  items[i].session->mtp_.h,
                  tail.mtp_res + (compact_tail ? i : final_rows[i]) * c.HcDim(),
                  c.HcDim() * sizeof(float), hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (const auto& item : items) {
    if (item.session->Cancelled())
      continue;
    item.session->mtp_.position += item.tokens.size();
    item.session->mtp_.residual_valid = !item.kv_only;
    if (item.session->mtp_.position > c.indexer_top_k)
      item.session->mtp_.blocks =
          item.session->mtp_.position / c.compress_ratio;
  }
  return true;
}

bool Executor::MtpHeads(std::span<const MtpHeadItem> items,
                        std::string* error) const {
  selected_logits_ = nullptr;
  if (!has_mtp() || items.empty() || items.size() > kBatchSessions ||
      items.size() > options_.max_batch) {
    return Fail(error, "invalid MTP head batch");
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        !item.session->mtp_enabled_ || item.session->mtp_.position == 0 ||
        !item.session->mtp_.residual_valid || item.output.kv_only ||
        item.output.trace != nullptr ||
        (item.output.token == nullptr && item.output.candidates == nullptr)) {
      return Fail(error, "invalid MTP head request");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "MTP head requests must be independent");
      }
    }
  }
  const auto& head = model_->mtp().nextn_head;
  if (!AnyActive(items))
    return true;
  if (items.size() == 1) {
    for (const auto& item : items) {
      if (!item.session->CheckCancellation(nullptr))
        continue;
      if (!MtpHead(head, item.session->mtp_.h, item.output.token != nullptr,
                   item.output.candidates != nullptr,
                   UseDraftSubset(*item.session, item.output.draft_subset)
                       ? item.session
                       : nullptr,
                   error) ||
          !Check(hipStreamSynchronize(stream_), error)) {
        return false;
      }
      if (item.output.token != nullptr)
        *item.output.token = *mtp_token_host_;
      if (item.output.candidates != nullptr)
        *item.output.candidates = *mtp_candidates_host_;
    }
    return true;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_candidates_host_ == nullptr) {
    if (!Check(host_allocations_.Allocate(
                   &batch_candidates_host_,
                   kBatchSessions * sizeof(MtpCandidateLogits)),
               error))
      return false;
    for (std::uint32_t i = 0; i < kBatchSessions; ++i)
      std::construct_at(batch_candidates_host_ + i);
  }
  const auto n = static_cast<std::uint32_t>(items.size());
  // Each request keeps the head it chose. A small-head row's logits are the
  // prefix rows then the table rows, kSmall wide. When every row reads the
  // small head they go through one projection over the shared prefix, then
  // one over each request's own table. A mixed batch reads the full head
  // anyway, so all rows go through it once (main's cost) and each small-head
  // row gathers its table rows from its own full logits.
  const auto& prefix_head = model_->draft_output();
  const auto& full_head = model_->output();
  const std::size_t vocab = full_head.rows;
  const std::size_t prefix = prefix_head.rows;
  const std::size_t kSmall = prefix + kMtpDraftExtraRows;
  std::array<std::uint32_t, kBatchSessions> slot{};
  std::uint32_t subset_rows = 0;
  for (std::uint32_t i = 0; i < n; ++i)
    subset_rows +=
        UseDraftSubset(*items[i].session, items[i].output.draft_subset);
  // The prefix projection lands in the buffer's tail, then moves to its rows.
  if (subset_rows != 0 &&
      subset_rows * (kSmall + prefix) + (n - subset_rows) * vocab >
          kBatchSessions * vocab)
    subset_rows = 0;
  const bool mixed = subset_rows != 0 && subset_rows != n;
  for (std::uint32_t i = 0, a = 0, b = subset_rows; i < n; ++i)
    slot[i] = subset_rows != 0 && UseDraftSubset(*items[i].session,
                                                 items[i].output.draft_subset)
                  ? a++
                  : b++;
  const auto rows_of = [&](std::uint32_t i) {
    return static_cast<std::uint32_t>(slot[i] < subset_rows ? kSmall : vocab);
  };
  const auto logits_of = [&](std::uint32_t i) {
    if (mixed)
      return batch_logits_ + slot[i] * vocab;
    return slot[i] < subset_rows ? batch_logits_ + slot[i] * kSmall
                                 : batch_logits_ + subset_rows * kSmall +
                                       (slot[i] - subset_rows) * vocab;
  };
  const Scratch base = s_;
  const auto body = [&]() {
    if (!AnyActive(items))
      return true;
    for (std::uint32_t i = 0; i < n; ++i) {
      RmsNormRows(items[i].session->mtp_.h, head.norm.f32(),
                  base.xn + std::size_t{slot[i]} * config().HcDim(), 1,
                  config().HcDim(), config().hc_count, config().rms_eps,
                  stream_);
    }
    UseScratch(base);
    if (!HcMixBatch(head, nullptr, true, base.mixed, nullptr, n, error))
      return false;
    if (!AnyActive(items))
      return true;
    static_assert(kMtpDraftExtraRows <= 1024, "GatherDraftLogits is one block");
    if (mixed) {
      if (!DenseBatch(full_head, base.mixed, batch_logits_, n, error))
        return false;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (slot[i] < subset_rows)
          GatherDraftLogits(logits_of(i), items[i].session->mtp_.draft_ids,
                            static_cast<std::uint32_t>(prefix),
                            kMtpDraftExtraRows, stream_);
      }
    } else if (subset_rows != 0) {
      float* staged = batch_logits_ + kBatchSessions * vocab -
                      std::size_t{subset_rows} * prefix;
      if (!DenseBatch(prefix_head, base.mixed, staged, subset_rows, error) ||
          !Check(
              hipMemcpy2DAsync(batch_logits_, kSmall * sizeof(float), staged,
                               prefix * sizeof(float), prefix * sizeof(float),
                               subset_rows, hipMemcpyDeviceToDevice, stream_),
              error))
        return false;
      for (std::uint32_t i = 0; i < n; ++i) {
        if (slot[i] >= subset_rows)
          continue;
        const Session& session = *items[i].session;
        if (!Dense(DraftTable(session),
                   base.mixed + std::size_t{slot[i]} * full_head.cols,
                   logits_of(i) + prefix, 1, error))
          return false;
        MaskDraftLogits(logits_of(i) + prefix, session.mtp_.draft_ids,
                        kMtpDraftExtraRows, stream_);
      }
    }
    if (subset_rows == 0 &&
        !DenseBatch(full_head, base.mixed, batch_logits_, n, error))
      return false;
    for (std::uint32_t i = 0; i < n; ++i) {
      if (!items[i].session->CheckCancellation(nullptr))
        continue;
      const auto rows = rows_of(i);
      const std::int32_t* table =
          slot[i] < subset_rows ? items[i].session->mtp_.draft_ids : nullptr;
      const auto count = std::min<std::size_t>(rows, kMtpCandidates);
      if (items[i].output.candidates == nullptr) {
        Argmax(logits_of(i), s_.mtp_argmax, s_.mtp_token, 1, rows, stream_);
        if (table != nullptr)
          RemapDraftIds(reinterpret_cast<std::uint32_t*>(s_.mtp_token), 1,
                        static_cast<std::uint32_t>(prefix), table, stream_);
        if (!Check(hipMemcpyAsync(batch_candidates_host_[i].ids.data(),
                                  s_.mtp_token, sizeof(std::int32_t),
                                  hipMemcpyDeviceToHost, stream_),
                   error))
          return false;
        continue;
      }
      MtpTopCandidates(logits_of(i), s_.mtp_ids, s_.mtp_scratch_ids,
                       s_.mtp_scores, rows, stream_);
      if (table != nullptr)
        RemapDraftIds(s_.mtp_ids, static_cast<std::uint32_t>(count),
                      static_cast<std::uint32_t>(prefix), table, stream_);
      if (!Check(hipMemcpyAsync(batch_candidates_host_ + i, s_.mtp_ids,
                                offsetof(MtpCandidateLogits, logits) +
                                    count * sizeof(float),
                                hipMemcpyDeviceToHost, stream_),
                 error)) {
        return false;
      }
      batch_candidates_host_[i].size = count;
    }
    return true;
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error))
    return false;
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    if (items[i].output.token != nullptr)
      *items[i].output.token = batch_candidates_host_[i].ids[0];
    if (items[i].output.candidates != nullptr)
      *items[i].output.candidates = batch_candidates_host_[i];
  }
  return true;
}

bool Executor::QuantizeBatch(const float* x, std::uint32_t rows,
                             std::uint32_t cols, std::string* error) const {
  // Quantize once for all independent rows. The prefill staging allocation
  // is idle during batch decoding; borrow it without adding another buffer.
  const auto padded = (rows + kDecodeRows - 1) / kDecodeRows * kDecodeRows;
  const auto bytes = qfn_mmq_q8_1_bytes(padded, cols);
  if (bytes > Q8TiledBytes(options_.max_batch, model_->max_q8_cols()))
    return Fail(error, "batched projection exceeds activation scratch");
  void* quantized = s_.x_q8t;
  q8t_src_ = nullptr;
  if (padded != rows &&
      !Check(
          hipMemsetAsync(static_cast<std::uint8_t*>(quantized) +
                             qfn_mmq_q8_1_bytes(rows, cols),
                         0, qfn_mmq_q8_1_bytes(padded - rows, cols), stream_),
          error))
    return false;
  return qfn_mmq_quantize_q8_1(x, quantized, rows, cols, stream_) == 0 ||
         Fail(error, "batched activation quantization failed");
}

bool Executor::DenseBatch(const DeviceTensor& w, const float* x, float* out,
                          std::uint32_t rows, std::string* error) const {
  if (rows <= kDecodeRows)
    return Dense(w, x, out, rows, error);
  // Batches wider than one vec tile (a prefill chunk riding decode rows) take
  // the prefill GEMM routes (F16 WMMA or W8A8), which read each weight once
  // for all rows; the vec route below re-reads per 32-row piece and was ~2x
  // slower for a 512-row chunk. Packed batch scratch is rewritten in place
  // between layers, so the staging caches are dropped before the call.
  if (rows > 64) {
    q8t_src_ = nullptr;
    half_src_ = nullptr;
    return Dense(w, x, out, rows, error);
  }
  if (w.type != core::GgmlType::kQ8_0) {
    core::compute::gemm::fn_compat::SmallGemm(
        w.data, static_cast<int>(EmbeddingType(w.type)), x, out, rows, w.rows,
        w.cols, stream_);
    return true;
  }
  if (!QuantizeBatch(x, rows, w.cols, error))
    return false;
  // Narrow-gemm note: rows above kDecodeRows keep the MMQ tiled route
  // (a scalar fallback would lose the vec tiling); rows <= kDecodeRows go
  // through Dense above, which routes contract shapes to the shared
  // narrow-Q8 core (the verbatim MMQ kernel) and keeps the rest on MMQ.
  const auto project = [&](std::uint32_t first, std::uint32_t count) {
    const auto* input = static_cast<const std::uint8_t*>(s_.x_q8t) +
                        qfn_mmq_q8_1_bytes(first, w.cols);
    return qfn_mmq_q8_0_dense_vec_preq(
               w.data, nullptr, input,
               out + static_cast<std::size_t>(first) * w.rows, w.rows, count,
               w.cols, stream_) == 0 ||
           Fail(error, "batched Q8 projection failed");
  };
  if (w.rows == 320 && w.cols == 10240) {
    const auto full = rows / kDecodeRows * kDecodeRows;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  // Three matrix tiles help 33–48 rows; four tiles cost more than two
  // 32-row launches. Small outputs with long K sweeps stay at eight.
  const auto chunk =
      ((w.cols == 2560 && w.rows >= 1024) || (w.cols == 320 && w.rows == 10240))
          ? (w.cols == 2560 && w.rows >= 8192 && rows > 32 && rows <= 48 ? 48U
                                                                         : 32U)
          : kDecodeRows;
  if (chunk == 32 && rows >= 64) {
    const auto full = rows / 32 * 32;
    return project(0, full) && (full == rows || project(full, rows - full));
  }
  for (std::uint32_t r = 0; r < rows; r += chunk) {
    if (!project(r, std::min(chunk, rows - r)))
      return false;
  }
  return true;
}

bool Executor::GatedDenseBatch(const DeviceTensor& up, const DeviceTensor& gate,
                               const float* x, float* out, std::uint32_t rows,
                               std::string* error) const {
  const Scratch base = s_;
  const bool q8 = up.type == core::GgmlType::kQ8_0 &&
                  gate.type == core::GgmlType::kQ8_0 && up.rows == gate.rows &&
                  up.cols == gate.cols;
  if (q8 && !QuantizeBatch(x, rows, up.cols, error))
    return false;
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    const auto n = std::min(kDecodeRows, rows - r);
    if (q8) {
      const auto* input = static_cast<const std::uint8_t*>(base.x_q8t) +
                          qfn_mmq_q8_1_bytes(r, up.cols);
      if (qfn_mmq_q8_0_dense_vec_preq(up.data, gate.data, input,
                                      out + std::size_t{r} * up.rows, up.rows,
                                      n, up.cols, stream_) != 0)
        return Fail(error, "batched gated Q8 projection failed");
    } else {
      UseScratch(RowScratch(base, r));
      const bool ok =
          GatedDense(up, gate, x + std::size_t{r} * up.cols,
                     out + std::size_t{r} * up.rows, n, nullptr, error);
      UseScratch(base);
      if (!ok)
        return false;
    }
  }
  return true;
}

bool Executor::MoeBatch(const DeviceLayer& l, const float* x, float* out,
                        std::uint32_t rows, std::string* error) const {
  if (rows <= kDecodeRows)
    return Moe(l, x, out, rows, error);
  const auto& c = config();
  const Scratch base = s_;
  if (!DenseBatch(l.router, x, base.router, rows, error))
    return false;
  RouterTopK(base.router, c.num_experts + 1, base.ids, base.weights, rows,
             c.num_experts, c.num_experts_used, stream_);

  if (rows > 32) {
    // Mirror single-Forward Moe(): route-matched shared expert (F16 GEMM when
    // DenseF16Route fires, else Q8-tiled/plain) so big batches match prefill
    // numerics. Small batches keep the always-Q8 GatedDenseBatch below, which
    // matches single-decode bit-exactly. UseScratch(base) because GatedDense
    // stages through member scratch (s_.shexp_gate/half, q8t memo).
    UseScratch(base);
    shexp_half_ready_ = false;
    bool shexp_ok = GatedDense(l.shexp_up, l.shexp_gate, x, s_.shexp_up, rows,
                               &l.shexp_down, error);
    if (shexp_ok && shexp_half_ready_) {
      shexp_half_ready_ = false;
      if (!DenseF16Gemm(l.shexp_down.data, s_.shexp_half, s_.shexp_out, rows,
                        l.shexp_down.rows, l.shexp_down.cols, stream_)) {
        shexp_ok = false;
        Fail(error, "shared expert F16 GEMM failed");
      }
    } else if (shexp_ok) {
      shexp_ok = Dense(l.shexp_down, s_.shexp_up, s_.shexp_out, rows, error);
    } else {
      shexp_half_ready_ = false;
    }
    UseScratch(base);
    if (!shexp_ok)
      return false;
  } else if (!GatedDenseBatch(l.shexp_up, l.shexp_gate, x, base.shexp_up, rows,
                              error) ||
             !DenseBatch(l.shexp_down, base.shexp_up, base.shexp_out, rows,
                         error)) {
    return false;
  }
  // Batches wider than one vec tile (a prefill chunk riding decode rows):
  // one routed F16 WMMA pass streams each touched expert once for all rows
  // instead of once per 64-row tile. MoeExperts defers its epilogue to the
  // next Combine when out == s_.block_out, but ForwardBatch follows with
  // CombineBatch, which does not fold it; the epilogue therefore runs here.
  // (That missed fold is what dropped the whole MoE output in the earlier
  // whole-batch WMMA attempt.) MBUFO_BATCH_WMMA_MOE=0 keeps the vec tiles.
  static const bool batch_wmma_moe = [] {
    const char* e = std::getenv("MBUFO_BATCH_WMMA_MOE");
    return e == nullptr || e[0] == '\0' || e[0] != '0';
  }();
  if (batch_wmma_moe && rows > 64 && WmmaExperts(l, rows)) {
    ExpertCounts(base.ids, base.expert_counts, rows, c.num_experts,
                 c.num_experts_used, stream_);
    if (!Check(hipMemcpyAsync(counts_host_, base.expert_counts,
                              c.num_experts * sizeof(std::uint32_t),
                              hipMemcpyDeviceToHost, stream_),
               error) ||
        !Check(hipEventRecord(counts_ready_, stream_), error))
      return false;
    if (!MoeExpertsWide(l, x, out, rows, error))
      return false;
    if (moe_pending_) {
      moe_pending_ = false;
      MoeEpilogueVec4F16(reinterpret_cast<const __half*>(s_.down_e), s_.weights,
                         s_.shexp_out, s_.router + c.num_experts,
                         c.num_experts + 1, out, rows, c.num_experts_used,
                         c.hidden_size, stream_);
    }
    return true;
  }
  // Small batches keep the single-decode-matched kernels bit-exactly:
  // Q4_K vector fast path (vec cap 64, used to 32) and the tiled MoeExperts
  // loop. Above 32 rows Q4_K batches use 64-row vec tiles (exact).
  if (rows <= 32 && l.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
      l.ffn_up_exps.type == core::GgmlType::kQ4_K) {
    // Share expert weights across request boundaries while retaining the
    // scalar Q8 activation quantization and dot-product reduction.
    if (qfn_mmq_moe_gated_vec(static_cast<int>(l.ffn_gate_exps.type),
                              l.ffn_gate_exps.data, l.ffn_up_exps.data, x,
                              base.ids, base.gate_e, c.expert_ff, c.hidden_size,
                              rows, c.num_experts, c.num_experts_used,
                              stream_) != 0 ||
        qfn_mmq_moe_vec(
            static_cast<int>(l.ffn_down_exps.type), l.ffn_down_exps.data,
            base.gate_e, base.ids, base.down_e, c.hidden_size, c.expert_ff,
            rows * c.num_experts_used, c.num_experts, 1, stream_) != 0)
      return Fail(error, "batched routed vector projection failed");
    core::compute::gemm::fn_compat::MoeEpilogue(
        base.down_e, base.weights, base.shexp_out, base.router + c.num_experts,
        c.num_experts + 1, out, rows, c.num_experts_used, c.hidden_size,
        stream_);
    return true;
  }
  if (rows > 32 && l.ffn_gate_exps.type == core::GgmlType::kQ4_K &&
      l.ffn_up_exps.type == core::GgmlType::kQ4_K) {
    // Big Q4_K batches: 64-row tiles through the proven vec fast path
    // (MMVQ cap). Per-row independent, so tiling is exact; the WMMA route
    // stays out until its batch numerics are characterized.
    for (std::uint32_t r = 0; r < rows; r += 64) {
      const std::uint32_t tt = std::min<std::uint32_t>(64, rows - r);
      const std::size_t row_off = static_cast<std::size_t>(r);
      if (qfn_mmq_moe_gated_vec(
              static_cast<int>(l.ffn_gate_exps.type), l.ffn_gate_exps.data,
              l.ffn_up_exps.data, x + row_off * c.hidden_size,
              base.ids + row_off * c.num_experts_used,
              base.gate_e + row_off * c.num_experts_used * c.expert_ff,
              c.expert_ff, c.hidden_size, tt, c.num_experts, c.num_experts_used,
              stream_) != 0 ||
          qfn_mmq_moe_vec(
              static_cast<int>(l.ffn_down_exps.type), l.ffn_down_exps.data,
              base.gate_e + row_off * c.num_experts_used * c.expert_ff,
              base.ids + row_off * c.num_experts_used,
              base.down_e + row_off * c.num_experts_used * c.hidden_size,
              c.hidden_size, c.expert_ff, tt * c.num_experts_used,
              c.num_experts, 1, stream_) != 0) {
        return Fail(error, "batched routed vector projection failed");
      }
    }
    core::compute::gemm::fn_compat::MoeEpilogue(
        base.down_e, base.weights, base.shexp_out, base.router + c.num_experts,
        c.num_experts + 1, out, rows, c.num_experts_used, c.hidden_size,
        stream_);
    return true;
  }
  for (std::uint32_t r = 0; r < rows; r += kDecodeRows) {
    UseScratch(RowScratch(base, r));
    const bool ok = MoeExperts(l, x + std::size_t{r} * c.hidden_size,
                               out + std::size_t{r} * c.hidden_size,
                               std::min(kDecodeRows, rows - r), error);
    UseScratch(base);
    if (!ok)
      return false;
  }
  return true;
}

bool Executor::ForwardBatch(std::span<const BatchItem> items,
                            std::string* error) const {
  RoundsGuard rounds(*this);
  selected_logits_ = nullptr;
  DropReadyQ8();
  const Config& c = config();
  if (items.empty() || items.size() > kBatchSessions) {
    return Fail(error, "decode batch must contain 1..32 sessions");
  }
  std::array<std::uint32_t, kBatchSessions> offsets{};
  std::array<bool, kBatchSessions> sparse{};
  std::array<std::uint32_t, kBatchSessions> complete{};
  std::uint32_t rows = 0;
  std::uint32_t max_tokens = 0;
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (item.session == nullptr || item.session->owner_ != this ||
        item.tokens.empty() || item.tokens.size() > kMaxBatchItemRows ||
        (item.speculative && item.tokens.size() > options_.max_speculative) ||
        item.session->position_ + item.tokens.size() >
            item.session->max_context_) {
      return Fail(error, "invalid session or chain in decode batch");
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (items[j].session == item.session) {
        return Fail(error, "decode batch contains a duplicate session");
      }
    }
    for (const auto token : item.tokens) {
      if (token < 0 || static_cast<std::uint32_t>(token) >= c.vocab_size) {
        return Fail(error, "token out of range");
      }
    }
    offsets[i] = rows;
    rows += static_cast<std::uint32_t>(item.tokens.size());
    max_tokens =
        std::max(max_tokens, static_cast<std::uint32_t>(item.tokens.size()));
    const auto end = item.session->position_ + item.tokens.size();
    sparse[i] = c.compress_ratio > 0 && end > c.indexer_top_k;
    complete[i] = c.compress_ratio > 0 ? end / c.compress_ratio : 0;
  }
  // Packed scratch fits max_batch rows, but batch_logits_ only fits
  // kMaxBatchRows total logit rows (MTP-heads tail staging needs at least
  // kBatchSessions * vocab below it, which 1024 rows cover).
  if (rows == 0 || rows > kMaxBatchRows || rows > options_.max_batch) {
    return Fail(error, "decode batch exceeds executor capacity");
  }
  // Logit rows: all rows, except that a trailing prefill chunk (a
  // non-speculative item longer than max_speculative) contributes only its
  // last row, selected at offset offsets[last] (see the head below).
  const bool trailing_chunk =
      !items.back().speculative &&
      items.back().tokens.size() > options_.max_speculative;
  const std::uint32_t logit_rows =
      trailing_chunk ? offsets[items.size() - 1] + 1 : rows;
  // Wide mode: a trailing prefill chunk runs ForwardBody's fused prefill
  // arithmetic (row-wise mixers, combines and MoE over every row in the
  // prefill phase; its own attention / GDN with fused projections), while
  // the leading decode / verify items keep their batched per-item cores in
  // the decode phase. MBUFO_BATCH_WIDE_CHUNK=0 keeps the decode-family path.
  //
  // Cost of merging, measured 2026-11-15 (rocprofv3 --kernel-trace
  // --hip-runtime-trace; passes sliced at hipStreamSynchronize). A 512-row
  // chunk plus 3 decoders' 6 verify rows takes 506 ms of GPU time against 454
  // ms for the same chunk step with MBUFO_MIXED_MTP=0 (another pair: 516 vs
  // 462). Breakdown of the first pair: routed GEMM +14, mul_mat_vec_q_dense +12
  // (new kernel: the decode rows likely re-stream the dense weights through
  // the MMQ GEMV), W8A8 +7 and GDN +4 (launch counts double: 384 vs 192 and
  // 288 vs 144, the decode rows run their own pass), prefill attention +6
  // (only +1.5 in the second pair), HC combine +3, the rest +6. A standalone
  // pp512 is 410-415 ms (`mbufo bench -p 512`, MTP on or off), so the merged
  // step sits 70-100 ms above "chunk plus a few rows"; alternating mode also
  // pays a separate ~100 ms decode step, so merging wins only ~0-30 ms of GPU
  // time per step and its value is the smoother ITL. One decoder with 6 rows
  // costs the same as three decoders with 6 rows: the overhead follows the
  // decode phase existing, not the decoder count. Running the decode rows
  // through the chunk's own projection GEMMs would remove most of it (about
  // 4-5% of the step) but changes the verify rows' numerics; not done.
  // Re-measuring this: `mbufo serve --sessions 4` (with 2 the third concurrent
  // request gets 503); wait for the loader's load_completed log line
  // (/v1/models answers earlier); start 3 streaming decoders, then a
  // ~10K-token prompt whose first line is a unique nonce (otherwise the prefix
  // cache hides the prefill); do not name a shell variable LINES (bash sets it
  // to the terminal height). Under rocprofv3 the server hangs at exit after
  // flushing its db: send TERM, wait ~60 s, then KILL. The production unit
  // holds ~100 GB, so stop it first and make sure it is started again; match
  // the test process by its port, not by its binary name.
  static const bool wide_chunk_enabled = [] {
    const char* e = std::getenv("MBUFO_BATCH_WIDE_CHUNK");
    return e == nullptr || e[0] == '\0' || e[0] != '0';
  }();
  const std::size_t chunk_index = items.size() - 1;
  const bool wide = wide_chunk_enabled && trailing_chunk && rows > 64 &&
                    items.back().tokens.size() > kDecodeRows;
  const std::uint32_t lead = offsets[chunk_index];
  std::uint32_t gdn_max_tokens = max_tokens;
  if (wide) {
    gdn_max_tokens = 0;
    for (std::size_t i = 0; i < chunk_index; ++i)
      gdn_max_tokens = std::max(
          gdn_max_tokens, static_cast<std::uint32_t>(items[i].tokens.size()));
  }
  const std::uint32_t proj_rows = wide ? lead : rows;
  // MTP parity with single Forward (kPrefill): a non-speculative multi-row
  // item is a prefill chunk, which requires a consumed predictor frontier and
  // a predictor-KV feed below. Legacy refuses loudly here, before any GPU
  // work; 1-row advances and speculative verify chains never take this path
  // (single decode/verify never checks or feeds), so existing batch shapes see
  // zero behavior change.
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    if (!item.speculative && item.tokens.size() > 1 &&
        item.session->mtp_enabled_ &&
        MtpPosition(*item.session) != item.session->position_) {
      return Fail(error,
                  "MTP must consume the preceding frontier before prefill");
    }
  }
  if (!AnyActive(items))
    return true;
  for (const auto& item : items) {
    auto& session = *item.session;
    if (!session.Cancelled() && session.continuation_hooks_) {
      const auto end =
          session.position_ + static_cast<std::uint32_t>(item.tokens.size());
      session.continuation_hooks_->BeforeWrite(
          false, session.position_, end, session.blocks_,
          end > c.indexer_top_k ? end / c.compress_ratio : session.blocks_);
    }
  }
  for (const auto& item : items) {
    if (!item.session->Cancelled())
      item.session->PreserveSnapshots(item.session->position_,
                                      item.session->mtp_.position);
    if (item.speculative &&
        !EnsureRollback(*item.session, item.tokens.size() - 1, error))
      return false;
  }
  if (!AllocateBatch(error)) {
    return false;
  }
  if (batch_controls_ == nullptr &&
      !Check(host_allocations_.Allocate(
                 &batch_controls_, kBatchSessions * sizeof(Session::Control)),
             error)) {
    return false;
  }
  const bool batch_gdn =
      items.size() > 1 && c.ssm_head_dim == 128 && c.ssm_conv_kernel == 4;
  if (batch_gdn) {
    const std::size_t bytes =
        std::size_t{c.num_layers} * kBatchSessions * sizeof(GdnBatchItem);
    if ((batch_gdn_host_ == nullptr &&
         !Check(host_allocations_.Allocate(&batch_gdn_host_, bytes,
                                           hipHostMallocMapped),
                error)) ||
        (batch_gdn_ == nullptr &&
         !Check(hipHostGetDevicePointer(reinterpret_cast<void**>(&batch_gdn_),
                                        batch_gdn_host_, 0),
                error)))
      return false;
  }
  if (ple_pending_ && !WaitPle(error)) {
    return false;
  }
  FinishPrefetch();
  batch_rows_ = 0;
  ngram_owners_.clear();
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    auto& session = *item.session;
    ++session.mutation_epoch_;
    session.spec_base_ = session.position_;
    session.spec_tokens_ = item.speculative ? item.tokens.size() : 0;
    batch_controls_[i] = {session.position_, session.blocks_,
                          session.mtp_.position, -1, session.mtp_.blocks};
    std::copy(item.tokens.begin(), item.tokens.end(),
              tokens_host_ + offsets[i]);
    if (c.ple_layer >= 0) {
      ngram_owners_.push_back(
          {item.tokens.size() * c.ple_heads, &session.ngram_counters_});
      for (std::size_t t = 0; t < item.tokens.size(); ++t) {
        HashNgramRows(
            c, session.ngram_, item.tokens.subspan(t, 1),
            std::span(host_rows_)
                .subspan((offsets[i] + t) * c.ple_heads, c.ple_heads));
        if (item.speculative && t + 1 < item.tokens.size()) {
          session.ngram_snapshots_[t] = session.ngram_;
        }
      }
    }
  }
  if (c.ple_layer >= 0) {
    if (ngram_ == nullptr ||
        !ngram_->StartRead(std::span(host_rows_).first(rows * c.ple_heads),
                           std::span(host_emb_, static_cast<std::size_t>(rows) *
                                                    c.PleEmbeddingDim()),
                           ngram_owners_)) {
      return Fail(error, "batched n-gram read could not start");
    }
    ple_pending_ = true;
  }

  const Scratch base = s_;
  // Every exit restores the ordinary single-session scratch view. Enqueued
  // work is drained before a caller can reuse its pinned staging buffers.
  const auto body = [&]() -> bool {
    if (!AnyActive(items))
      return true;
    // NOTE (2026-10-17): whole-batch prefill_phase was tried and reverted
    // (~10x gap regression via unisolated subsystem interaction). Batches stay
    // phase-false (proven envelope).
    for (std::size_t i = 0; i < items.size(); ++i) {
      if (!Check(hipMemcpyAsync(items[i].session->control_, batch_controls_ + i,
                                sizeof(Session::Control), hipMemcpyHostToDevice,
                                stream_),
                 error)) {
        return false;
      }
    }
    if (!Check(hipMemcpyAsync(base.tokens, tokens_host_,
                              rows * sizeof(std::int32_t),
                              hipMemcpyHostToDevice, stream_),
               error)) {
      return false;
    }
    EmbedTokens(model_->token_embd().data,
                EmbeddingType(model_->token_embd().type), base.tokens, base.res,
                rows, c.hidden_size, c.hc_count, stream_);
    for (std::size_t i = 0; i < items.size(); ++i) {
      items[i].session->vision_input_.Inject(
          base.res + std::size_t{offsets[i]} * c.HcDim(),
          items[i].session->position_, items[i].tokens.size(), c.hidden_size,
          c.hc_count, stream_);
    }
    const auto& layers = model_->layers();
    bool normed = false;
    for (std::uint32_t il = 0; il < c.num_layers; ++il) {
      if (!AnyActive(items))
        return true;
      const auto& l = layers[il];
      if (c.IsPleLayer(il) && !WaitPle(error))
        return false;
      // Wide mode keeps the scratch view (and the F16 norm the previous
      // combine handed to this mixer) untouched outside the PLE layer.
      if (!wide || c.IsPleLayer(il)) {
        for (std::size_t i = 0; i < items.size(); ++i) {
          const auto& item = items[i];
          const auto n = static_cast<std::uint32_t>(item.tokens.size());
          UseScratch(RowScratch(base, offsets[i]));
          if (!item.session->Cancelled() && c.IsPleLayer(il) &&
              !Ple(l, *item.session, n, s_.res, item.speculative, error,
                   true)) {
            return false;
          }
        }
        UseScratch(base);
      }
      if (wide ? !WideMixer(l.hc_attn, normed, rows, error)
               : !HcMixBatch(l.hc_attn, base.res, normed, base.mixed,
                             base.inject, rows, error))
        return false;
      if (dflash2())
        CaptureDflash(il, base.res, base.mixed, rows, false, nullptr);
      // Wide mode projects only the leading decode rows here; the chunk
      // projects its own rows inside WideChunkCore.
      if (proj_rows == 0) {
      } else if (l.linear) {
        if ((!l.ssm_in.empty() ? !DenseBatch(l.ssm_in, base.mixed, base.qkvz,
                                             proj_rows, error)
                               : (!DenseBatch(l.ssm_qkv, base.mixed, base.qkv,
                                              proj_rows, error) ||
                                  !DenseBatch(l.ssm_gate, base.mixed, base.z,
                                              proj_rows, error))) ||
            !DenseBatch(l.ssm_alpha_beta, base.mixed, base.alpha_beta,
                        proj_rows, error)) {
          return false;
        }
      } else if (!l.attn_qkv.empty()) {
        if (!DenseBatch(l.attn_qkv, base.mixed, base.qg, proj_rows, error)) {
          return false;
        }
      } else {
        // Separate Q/gate has a shorter row stride than the stacked buffer.
        // This model normally stacks QKV; keep the separate shape explicit.
        if (!DenseBatch(l.attn_q, base.mixed, base.qg, proj_rows, error) ||
            !DenseBatch(l.attn_k, base.mixed, base.k, proj_rows, error) ||
            !DenseBatch(l.attn_v, base.mixed, base.v, proj_rows, error)) {
          return false;
        }
      }
      std::uint32_t gdn_active = 0;
      // Mixed-batch attention: all items must be dense rows (sparse batches
      // keep the per-item cores). Speculative verify chains are included
      // unless MBUFO_MIXED_SPEC=0 (see MixedSpec()).
      bool use_mixed =
          !wide && !l.linear && UseMixedBatch() && items.size() >= 2 &&
          (MixedSpec() ||
           !std::any_of(items.begin(), items.end(),
                        [](const BatchItem& it) { return it.speculative; }));
      if (use_mixed) {
        for (std::size_t i = 0; i < items.size(); ++i) {
          const auto& item = items[i];
          if (item.session->Cancelled() || sparse[i] || item.tokens.empty()) {
            use_mixed = false;
            break;
          }
        }
      }
      // The int8 route needs blocked int8 caches (kQ8) and reads them
      // directly; every other layout keeps the F16 staging route below.
      // Rotated K blocks (negated scale flag) cannot be read by the
      // blocked-direct i8 route; they take the F16 staging route below,
      // whose DequantizeKvRows honors the flag. Mixed fusion itself
      // (packed rows, one launch) is unaffected.
      const bool i8_mixed =
          use_mixed && UseWmmaI8() && KvBlocked(options_.kv_format) &&
          options_.kv_format == KvFormat::kQ8 &&
          mbufo::core::compute::blocked_kv::KvKeyRotateModeFor([] {
            const char* e = std::getenv("MBUFO_KV_Q4_ROT");
            return e == nullptr ? std::string_view{} : std::string_view{e};
          }()) == 0;
      const std::uint32_t i8_kbb = MixedKvKeyBytes();
      const std::uint32_t i8_vbb = MixedKvValueBytes();
      for (std::size_t i = 0; i < items.size(); ++i) {
        if (wide && i == chunk_index)
          continue;
        const auto& item = items[i];
        auto& session = *item.session;
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        auto view = RowScratch(base, offsets[i]);
        if (!l.linear && l.attn_qkv.empty()) {
          view.qg = base.qg + static_cast<std::size_t>(offsets[i]) * 2 *
                                  c.AttentionQDim();
        }
        UseScratch(view);
        if (!session.CheckCancellation(nullptr)) {
          auto* output = l.linear ? s_.gdn_out : s_.ctx;
          const auto width = l.linear ? c.SsmValueDim() : c.AttentionQDim();
          if (!Check(hipMemsetAsync(output, 0,
                                    std::size_t{n} * width * sizeof(float),
                                    stream_),
                     error))
            return false;
          continue;
        }
        if (l.linear) {
          if (batch_gdn) {
            const auto& state = session.linear_[il];
            batch_gdn_host_[il * kBatchSessions + i] = {
                l.ssm_in.empty() ? view.qkv : view.qkvz,
                l.ssm_in.empty() ? view.z : view.qkvz + c.SsmConvChannels(),
                view.alpha_beta, state.conv_state,
                // Short convolution saves history in registers, so each
                // request needs only its own token rows of staging.
                base.conv_scratch +
                    std::size_t{offsets[i]} * c.SsmConvChannels(),
                view.qn, view.kn, view.gdn_raw, state.state, view.gdn_out,
                item.speculative ? state.state_snapshots : RollbackRows{},
                item.speculative ? state.conv_snapshots : RollbackRows{}, n};
            gdn_active |= 1U << i;
          } else if (!LinearAttention(l, session.linear_[il], s_.mixed,
                                      s_.block_out, n, item.speculative, error,
                                      true, false)) {
            return false;
          }
        } else {
          const auto pool = sparse[i] && complete[i] > session.blocks_
                                ? complete[i] - session.blocks_
                                : 0;
          if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                         &session.control_->position, &session.control_->blocks,
                         session.position_, pool, session.max_context_,
                         sparse[i], error, false, true, false, 0, session,
                         use_mixed, item.speculative)) {
            return false;
          }
        }
      }

      if (use_mixed) {
        // All items projected above (deferred): one unified mixed-batch
        // launch over the packed rows, then the shared output gate.
        // Refusal reruns the legacy per-item cores below (projections rerun
        // idempotently).
        const std::uint32_t kv_row = c.AttentionKvDim();
        for (std::size_t i = 0; i < items.size(); ++i) {
          const auto& item = items[i];
          auto& session = *item.session;
          const auto n = static_cast<std::uint32_t>(item.tokens.size());
          const auto& ks = session.attention_[il];
          if (KvBlocked(options_.kv_format) && !i8_mixed) {
            // Blocked sessions read their persistent F16 staging; ensure
            // it covers the live rows first, else the whole batch falls
            // back.
            const std::uint32_t need = session.position_ + n;
            if (!EnsureKvStaging(session,
                                 const_cast<Session::AttentionState&>(ks), need,
                                 kv_row, error)) {
              use_mixed = false;
              break;
            }
          }
        }
        if (!use_mixed) {
          // Staging ensure failed above: rerun the legacy per-item cores.
          for (std::size_t i = 0; i < items.size(); ++i) {
            const auto& item = items[i];
            auto& session = *item.session;
            const auto n = static_cast<std::uint32_t>(item.tokens.size());
            auto view = RowScratch(base, offsets[i]);
            if (!l.linear && l.attn_qkv.empty()) {
              view.qg = base.qg + static_cast<std::size_t>(offsets[i]) * 2 *
                                      c.AttentionQDim();
            }
            UseScratch(view);
            const auto pool = sparse[i] && complete[i] > session.blocks_
                                  ? complete[i] - session.blocks_
                                  : 0;
            if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out, n,
                           &session.control_->position,
                           &session.control_->blocks, session.position_, pool,
                           session.max_context_, sparse[i], error, false, true,
                           false, 0, session, false, item.speculative)) {
              return false;
            }
          }
          UseScratch(base);
        } else {
          // Unified mixed-batch attention (§4.1): the caller only knows the
          // core interface (mbufo::core::compute::mixed_batch). F16 rows —
          // plain caches or blocked caches via F16 staging — fuse in one
          // varlen launch; blocked-direct (i8) rows are refused by the
          // launcher (non-SWA geometry) and take the legacy cores below.
          // Speculative/MTP-verify chains never reach here (excluded from
          // use_mixed above) and stay on legacy by design: the packed mixed
          // row family differs from the single-session family the MTP draft
          // was built against (docs/MIXED_BATCH.md P1).
          namespace mb = ::mbufo::core::compute::mixed_batch;
          mb::MixedBlk ublks[kBatchSessions];
          const std::uint32_t qdim = c.AttentionQDim();
          const auto codec =
              i8_mixed ? mb::MixedKvCodec::kQ8 : mb::MixedKvCodec::kF16;
          for (std::size_t i = 0; i < items.size(); ++i) {
            const auto& item = items[i];
            auto& session = *item.session;
            const auto n = static_cast<std::uint32_t>(item.tokens.size());
            const auto& ks = session.attention_[il];
            const __half* k_ptr = ks.k_cache;
            const __half* v_ptr = ks.v_cache;
            if (KvBlocked(options_.kv_format)) {
              if (i8_mixed) {
                // Blocked-direct read: no staging traffic, pointers are
                // reinterpreted by block bytes inside the launcher.
                k_ptr = reinterpret_cast<const __half*>(ks.k_cache_kv);
                v_ptr = reinterpret_cast<const __half*>(ks.v_cache_kv);
              } else {
                k_ptr = ks.kv_stage_k_ ? ks.kv_stage_k_ : session.kv_stage_k_;
                v_ptr = ks.kv_stage_v_ ? ks.kv_stage_v_ : session.kv_stage_v_;
              }
            }
            const std::size_t qo = static_cast<std::size_t>(offsets[i]) * qdim;
            ublks[i].q = base.q + qo;
            ublks[i].k = k_ptr;
            ublks[i].v = v_ptr;
            // The blocked launcher refuses a fused gate; it is applied after
            // the launch below. The F16 kernel fuses it.
            ublks[i].gate = i8_mixed ? nullptr : base.attn_gate + qo;
            ublks[i].out = base.ctx + qo;
            ublks[i].kv_len = session.position_ + n;
            ublks[i].q_pos_base = session.position_;
            ublks[i].n_rows = n;
            // Blocked sides name their own grid: 18-byte blocks are kQ4.
            ublks[i].k_codec = !i8_mixed       ? codec
                               : i8_kbb == 18U ? mb::MixedKvCodec::kQ4
                                               : mb::MixedKvCodec::kQ8;
            ublks[i].v_codec = !i8_mixed       ? codec
                               : i8_vbb == 18U ? mb::MixedKvCodec::kQ4
                                               : mb::MixedKvCodec::kQ8;
            ublks[i].head_dim = c.head_dim;
            ublks[i].heads = c.num_heads;
            ublks[i].kv_heads = c.num_kv_heads;
            // Explicit 1/sqrt(d): the blocked launcher branch reads 0 as 1.0
            // (other models' convention), the F16 kernel as 1/sqrt(d).
            ublks[i].score_scale =
                1.0F / std::sqrt(static_cast<float>(c.head_dim));
            ublks[i].q_stride = 0;
            ublks[i].k_stride = 0;
            ublks[i].v_stride = 0;
            ublks[i].gate_stride = 0;
            ublks[i].out_stride = 0;
            ublks[i].window = 0;
            ublks[i].key_block_bytes = i8_mixed ? i8_kbb : kKvKeyBlockBytes;
            ublks[i].value_block_bytes = i8_mixed ? i8_vbb : kKvKeyBlockBytes;
          }
          if (mixed_scratch_ == nullptr) {
            // Caller-owned arena (§4.2): allocated once, freed with
            // allocations_ at teardown.
            const std::size_t need = mb::MixedBatchScratchBytes(kBatchSessions);
            void* p = nullptr;
            if (!Check(hipMalloc(&p, need), error))
              return false;
            mixed_scratch_ = p;
            mixed_scratch_bytes_ = need;
            allocations_.push_back(p);
          }
          const bool mx_ok =
              mb::LaunchMixedBatchAttention(ublks, items.size(), mixed_scratch_,
                                            mixed_scratch_bytes_, stream_);
          if (MixedLog()) {
            std::size_t spec_items = 0;
            for (const auto& it : items)
              spec_items += it.speculative ? 1 : 0;
            fprintf(stderr,
                    "[mixed] il=%u rows=%u blks=%zu spec=%zu ok=%d i8=%d\n", il,
                    rows, items.size(), spec_items, (int)mx_ok, (int)i8_mixed);
          }
          // The blocked kernels return the raw attention output; only the F16
          // kernel fuses the sigmoid output gate.
          if (mx_ok && i8_mixed) {
            SigmoidMul(base.ctx, base.attn_gate,
                       static_cast<std::size_t>(rows) * qdim, stream_);
          }
          std::vector<float> mixed_host;
          if (mx_ok && MixedCheck()) {
            mixed_host.resize(static_cast<std::size_t>(rows) * qdim);
            if (!Check(hipMemcpyAsync(mixed_host.data(), base.ctx,
                                      mixed_host.size() * sizeof(float),
                                      hipMemcpyDeviceToHost, stream_),
                       error) ||
                !Check(hipStreamSynchronize(stream_), error))
              return false;
          }
          if (!mx_ok || !mixed_host.empty()) {
            for (std::size_t i = 0; i < items.size(); ++i) {
              const auto& item = items[i];
              auto& session = *item.session;
              const auto n = static_cast<std::uint32_t>(item.tokens.size());
              auto view = RowScratch(base, offsets[i]);
              if (!l.linear && l.attn_qkv.empty()) {
                view.qg = base.qg + static_cast<std::size_t>(offsets[i]) * 2 *
                                        c.AttentionQDim();
              }
              UseScratch(view);
              const auto pool = sparse[i] && complete[i] > session.blocks_
                                    ? complete[i] - session.blocks_
                                    : 0;
              if (!Attention(l, session.attention_[il], s_.mixed, s_.block_out,
                             n, &session.control_->position,
                             &session.control_->blocks, session.position_, pool,
                             session.max_context_, sparse[i], error, false,
                             true, false, 0, session, false,
                             item.speculative)) {
                return false;
              }
            }
            UseScratch(base);
            if (!mixed_host.empty()) {
              std::vector<float> legacy_host(mixed_host.size());
              if (!Check(hipMemcpyAsync(legacy_host.data(), base.ctx,
                                        legacy_host.size() * sizeof(float),
                                        hipMemcpyDeviceToHost, stream_),
                         error) ||
                  !Check(hipStreamSynchronize(stream_), error))
                return false;
              for (std::size_t i = 0; i < items.size(); ++i) {
                const std::size_t r0 = std::size_t{offsets[i]} * qdim;
                const std::size_t cnt = items[i].tokens.size() * qdim;
                double max_abs = 0.0, max_ref = 0.0;
                for (std::size_t k = r0; k < r0 + cnt; ++k) {
                  max_abs = std::max(max_abs, std::fabs(double(mixed_host[k]) -
                                                        legacy_host[k]));
                  max_ref =
                      std::max(max_ref, std::fabs(double(legacy_host[k])));
                }
                fprintf(stderr,
                        "[mixed-check] il=%u item=%zu n=%zu spec=%d pos=%u "
                        "max_abs=%.3e max_ref=%.3e\n",
                        il, i, items[i].tokens.size(),
                        (int)items[i].speculative, items[i].session->position_,
                        max_abs, max_ref);
              }
            }
          }
          if (mx_ok) {
            ++mixed_batches_;
          }
        }
        UseScratch(base);
      }
      if (wide) {
        // The chunk: its own fused projections, core and output projection
        // on its row view, in the prefill phase.
        const auto& item = items[chunk_index];
        auto& session = *item.session;
        const auto n = static_cast<std::uint32_t>(item.tokens.size());
        UseScratch(RowScratch(base, lead));
        if (session.CheckCancellation(nullptr)) {
          const auto pool =
              sparse[chunk_index] && complete[chunk_index] > session.blocks_
                  ? complete[chunk_index] - session.blocks_
                  : 0;
          if (!WideChunkCore(l, il, session, n, sparse[chunk_index], pool,
                             error))
            return false;
        } else if (!Check(hipMemsetAsync(
                              s_.block_out, 0,
                              std::size_t{n} * c.hidden_size * sizeof(float),
                              stream_),
                          error)) {
          return false;
        }
        UseScratch(base);
      }
      if (l.linear && batch_gdn && gdn_active != 0) {
        const auto offset = il * kBatchSessions;
        if (!GatedDeltaNetBatch(
                batch_gdn_ + offset, items.size(), gdn_max_tokens, gdn_active,
                l.ssm_in.empty() ? c.SsmConvChannels() : l.ssm_in.rows,
                l.ssm_in.empty() ? c.SsmValueDim() : l.ssm_in.rows,
                l.ssm_conv1d.f32(), l.ssm_a.f32(), l.ssm_dt.f32(),
                l.ssm_norm.f32(), c.ssm_num_k_heads, c.ssm_num_v_heads,
                c.rms_eps, stream_))
          return Fail(error, "batched GatedDeltaNet launch failed");
      }
      UseScratch(base);
      if (proj_rows != 0 && !DenseBatch(l.linear ? l.ssm_out : l.attn_out,
                                        l.linear ? base.gdn_out : base.ctx,
                                        base.block_out, proj_rows, error)) {
        return false;
      }
      if (wide) {
        bool next_normed = false;
        if (!WideFfn(l, il, rows, &next_normed, error))
          return false;
        normed = next_normed;
        continue;
      }
      CombineBatch(base.res, l.hc_ffn.norm.f32(), rows);
      if (!HcMixBatch(l.hc_ffn, base.res, true, base.mixed, base.inject, rows,
                      error))
        return false;
      if (!MoeBatch(l, base.mixed, base.block_out, rows, error))
        return false;
      const float* next_norm =
          il + 1 < c.num_layers
              ? (c.IsPleLayer(il + 1) ? nullptr
                                      : layers[il + 1].hc_attn.norm.f32())
              : model_->hc_head().norm.f32();
      // CombineBatch does not fold a deferred MoE epilogue; MoeBatch settles
      // its own epilogue before returning, so block_out is final here.
      CombineBatch(base.res, next_norm, rows);
      normed = next_norm != nullptr;
    }
    for (std::size_t i = 0; i < items.size(); ++i) {
      const auto n = static_cast<std::uint32_t>(items[i].tokens.size());
      UseScratch(RowScratch(base, offsets[i]));
      // Stage final residuals for immediate MTP drafting, exactly as the
      // single Forward does: the last min(n, max_speculative) rows. The MTP
      // tail below feeds tokens[1:] only, so the predictor stays one position
      // behind and the next DraftReplay reads the chunk's last kept row here;
      // skipping the copy for long chunks left that row stale.
      const std::uint32_t kept = std::min(n, options_.max_speculative);
      if (!items[i].session->Cancelled() && items[i].session->mtp_enabled_ &&
          !Check(hipMemcpyAsync(
                     items[i].session->mtp_.target_hidden,
                     s_.res + static_cast<std::size_t>(n - kept) * c.HcDim(),
                     static_cast<std::size_t>(kept) * c.HcDim() * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_),
                 error)) {
        return false;
      }
    }
    UseScratch(base);
    if (logit_rows != rows) {
      // A trailing prefill chunk needs only its last row's logits (as the
      // single Forward's n_logits = 1): head rows are every leading row plus
      // that one, compacted so its logits land at row `lead`.
      const auto lead = offsets[items.size() - 1];
      const auto chunk_n =
          static_cast<std::uint32_t>(items.back().tokens.size());
      if (lead > 0 && !HcMixBatch(model_->hc_head(), base.res, false,
                                  base.mixed, nullptr, lead, error))
        return false;
      return HcMixBatch(
                 model_->hc_head(),
                 base.res +
                     static_cast<std::size_t>(lead + chunk_n - 1) * c.HcDim(),
                 false,
                 base.mixed + static_cast<std::size_t>(lead) * c.hidden_size,
                 nullptr, 1, error) &&
             DenseBatch(model_->output(), base.mixed, batch_logits_, logit_rows,
                        error);
    }
    return HcMixBatch(model_->hc_head(), base.res, false, base.mixed, nullptr,
                      rows, error) &&
           DenseBatch(model_->output(), base.mixed, batch_logits_, rows, error);
  };
  bool ok = false;
  try {
    ok = body();
  } catch (...) {
    (void)hipStreamSynchronize(stream_);
    UseScratch(base);
    throw;
  }
  const auto status = hipStreamSynchronize(stream_);
  UseScratch(base);
  if (!ok || !Check(status, error)) {
    return false;
  }
  for (std::size_t i = 0; i < items.size(); ++i) {
    if (items[i].session->Cancelled())
      continue;
    items[i].session->position_ += items[i].tokens.size();
    if (sparse[i]) {
      items[i].session->blocks_ = complete[i];
    }
  }
  // Predictor-KV feed for prefill chunks, mirroring single Forward: the trunk
  // residual rows are still hot in packed scratch (RowScratch packs res by
  // HcDim, chunk last or not). PrefillPhase is already false in batch context,
  // so the legacy draft_phase guard would be a no-op here.
  for (std::size_t i = 0; i < items.size(); ++i) {
    const auto& item = items[i];
    const auto n = static_cast<std::uint32_t>(item.tokens.size());
    if (item.speculative || n <= 1 || !item.session->mtp_enabled_ ||
        item.session->Cancelled() || std::getenv("MX_NO_MTP_TAIL") != nullptr)
      continue;
    const float* residual =
        base.res + static_cast<std::size_t>(offsets[i]) * c.HcDim();
    if (!MtpForward(*item.session, item.tokens.subspan(1), 0, {.kv_only = true},
                    error, residual)) {
      return false;
    }
  }
  batch_rows_ = logit_rows;
  return true;
}

bool Executor::SelectBatchLogits(std::uint32_t offset, std::uint32_t rows,
                                 float* logits, std::string* error) const {
  if (rows == 0 || rows > options_.max_logit_rows || offset > batch_rows_ ||
      rows > batch_rows_ - offset) {
    return Fail(error, "logit rows outside the completed decode batch");
  }
  const std::size_t count =
      static_cast<std::size_t>(rows) * config().vocab_size;
  selected_logits_ =
      batch_logits_ + static_cast<std::size_t>(offset) * config().vocab_size;
  if (logits != nullptr) {
    if (!Check(hipMemcpyAsync(logits_host_, selected_logits_,
                              count * sizeof(float), hipMemcpyDeviceToHost,
                              stream_),
               error) ||
        !Check(hipStreamSynchronize(stream_), error)) {
      return false;
    }
    std::copy_n(logits_host_, count, logits);
  }
  return true;
}

}  // namespace mbufo::models::qwen38_flash_next::rocm
