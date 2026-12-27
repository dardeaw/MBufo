#ifndef MBUFO_MODELS_HY4_FLASH_BATCH_HPP_
#define MBUFO_MODELS_HY4_FLASH_BATCH_HPP_

// Mixed-batch & joint-prefill planner for Hy4-Flash (hy_v4_flash).
//
// Design matches MBufo's Inkling AdvanceJoint + Qwen joint-prefill pattern:
//   - Packs active decode lanes, speculative verify rows, and one or more
//     prefill prompt chunks into a single contiguous row tensor.
//   - Shared stages (Engram lookup/prefetch, dense/iHC mixes, LatentMoE)
//     execute once across all packed rows so weights are read once per pass.
//   - Per-segment stages (11 sparse MLA + compressed indexer, 31 SWA 512-token
//     ring buffers) loop over Hy4Segment entries into each session's own KV.
//   - Pure planning helper validates SWA chunk bounds, context limits, and
//     session uniqueness before any state advances.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "src/core/engine/attention_contract.hpp"
#include "src/models/hy4_flash/config.hpp"

namespace mbufo::models::hy4_flash {

class Session;

enum class Hy4SegmentKind : std::uint8_t {
  kDecode,        ///< Single-token decode lane (n == 1)
  kVerify,        ///< Speculative verify lane (1 + drafts)
  kPrefillChunk,  ///< Prompt prefill chunk (multiple prompts may share a pass)
};

struct Hy4Segment {
  Session* session{nullptr};
  std::uint32_t row{0};       ///< First row inside the packed joint tensor
  std::uint32_t n{0};         ///< Number of tokens in this segment
  std::uint32_t pos{0};       ///< Starting KV position in `session`
  Hy4SegmentKind kind{Hy4SegmentKind::kDecode};
  std::span<const std::int32_t> tokens{};
};

struct Hy4PrefillRequest {
  Session* session{nullptr};
  std::span<const std::int32_t> tokens{};
  std::uint32_t start_pos{0};
};

struct Hy4JointStats {
  std::uint32_t total_rows{0};
  std::uint32_t decode_rows{0};
  std::uint32_t verify_rows{0};
  std::uint32_t prefill_rows{0};
  std::uint32_t decode_segments{0};
  std::uint32_t verify_segments{0};
  std::uint32_t prefill_segments{0};
};

struct Hy4JointBatchPlan {
  static constexpr std::uint32_t kMaxSegments = 17;  // up to 16 lanes + chunk(s)
  std::vector<Hy4Segment> segments;
  std::vector<std::int32_t> packed_tokens;
  Hy4JointStats stats{};

  [[nodiscard]] bool empty() const noexcept { return segments.empty(); }
  [[nodiscard]] std::uint32_t total_rows() const noexcept {
    return static_cast<std::uint32_t>(packed_tokens.size());
  }
};

/// Validates and packs decode/verify/prefill segments into one joint pass.
/// Enforces:
///   - non-null unique sessions, non-empty token spans,
///   - `pos + n <= max_context`,
///   - `kPrefillChunk` respects SWA window chunk contract (split if larger),
///   - at most `Hy4JointBatchPlan::kMaxSegments` segments per pass.
[[nodiscard]] inline bool BuildHy4JointBatchPlan(
    std::span<const Hy4Segment> raw_segments, std::uint32_t max_context,
    const Hy4Config& cfg, Hy4JointBatchPlan* out_plan,
    std::string* error_msg = nullptr) {
  if (out_plan == nullptr) {
    if (error_msg != nullptr) *error_msg = "hy4_flash batch plan: null output";
    return false;
  }
  out_plan->segments.clear();
  out_plan->packed_tokens.clear();
  out_plan->stats = {};

  if (raw_segments.empty()) return true;
  if (raw_segments.size() > Hy4JointBatchPlan::kMaxSegments) {
    if (error_msg != nullptr) {
      *error_msg = "hy4_flash batch plan: too many segments";
    }
    return false;
  }

  std::size_t total = 0;
  for (std::size_t i = 0; i < raw_segments.size(); ++i) {
    const auto& seg = raw_segments[i];
    if (seg.session == nullptr || seg.tokens.empty()) {
      if (error_msg != nullptr) {
        *error_msg = "hy4_flash batch plan: null session or empty segment";
      }
      return false;
    }
    for (std::size_t j = 0; j < i; ++j) {
      if (raw_segments[j].session == seg.session) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash batch plan: duplicate session in batch";
        }
        return false;
      }
    }
    const auto n = static_cast<std::uint32_t>(seg.tokens.size());
    if (seg.pos > max_context || n > max_context - seg.pos) {
      if (error_msg != nullptr) {
        *error_msg = "hy4_flash batch plan: segment exceeds max_context";
      }
      return false;
    }
    if (seg.kind == Hy4SegmentKind::kPrefillChunk) {
      const std::string swa_err =
          mbufo::core::engine::ValidateChunkAgainstWindow(n, cfg.sliding_window);
      if (!swa_err.empty()) {
        if (error_msg != nullptr) {
          *error_msg = "hy4_flash batch plan: " + swa_err;
        }
        return false;
      }
    }
    total += n;
  }

  out_plan->segments.reserve(raw_segments.size());
  out_plan->packed_tokens.reserve(total);
  for (const auto& seg : raw_segments) {
    Hy4Segment packed = seg;
    packed.row = static_cast<std::uint32_t>(out_plan->packed_tokens.size());
    packed.n = static_cast<std::uint32_t>(seg.tokens.size());
    out_plan->packed_tokens.insert(out_plan->packed_tokens.end(),
                                   seg.tokens.begin(), seg.tokens.end());
    packed.tokens = std::span<const std::int32_t>(
        out_plan->packed_tokens.data() + packed.row, packed.n);
    out_plan->segments.push_back(packed);

    out_plan->stats.total_rows += packed.n;
    switch (packed.kind) {
      case Hy4SegmentKind::kDecode:
        out_plan->stats.decode_rows += packed.n;
        ++out_plan->stats.decode_segments;
        break;
      case Hy4SegmentKind::kVerify:
        out_plan->stats.verify_rows += packed.n;
        ++out_plan->stats.verify_segments;
        break;
      case Hy4SegmentKind::kPrefillChunk:
        out_plan->stats.prefill_rows += packed.n;
        ++out_plan->stats.prefill_segments;
        break;
    }
  }
  return true;
}

/// Splits a set of prefill requests into SWA-safe chunks (`<= window - 1`) and
/// returns one or more joint-prefill plans so arriving prompts share forward
/// passes and weight reads cleanly.
[[nodiscard]] inline bool BuildHy4JointPrefillPlans(
    std::span<const Hy4PrefillRequest> requests, std::uint32_t max_context,
    const Hy4Config& cfg, std::vector<Hy4JointBatchPlan>* out_plans,
    std::string* error_msg = nullptr) {
  if (out_plans == nullptr) {
    if (error_msg != nullptr) *error_msg = "hy4_flash prefill plans: null output";
    return false;
  }
  out_plans->clear();
  if (requests.empty()) return true;

  const std::uint32_t max_chunk =
      cfg.sliding_window > 1 ? cfg.sliding_window - 1 : 511;

  std::vector<std::uint32_t> offsets(requests.size(), 0);
  for (;;) {
    std::vector<Hy4Segment> wave;
    wave.reserve(requests.size());
    for (std::size_t i = 0; i < requests.size(); ++i) {
      const auto& req = requests[i];
      if (req.session == nullptr) {
        if (error_msg != nullptr) *error_msg = "hy4_flash prefill plans: null session";
        return false;
      }
      if (offsets[i] >= req.tokens.size()) continue;
      const std::uint32_t rem =
          static_cast<std::uint32_t>(req.tokens.size()) - offsets[i];
      const std::uint32_t take = rem < max_chunk ? rem : max_chunk;
      Hy4Segment seg;
      seg.session = req.session;
      seg.pos = req.start_pos + offsets[i];
      seg.n = take;
      seg.kind = Hy4SegmentKind::kPrefillChunk;
      seg.tokens = req.tokens.subspan(offsets[i], take);
      wave.push_back(seg);
      offsets[i] += take;
      if (wave.size() == Hy4JointBatchPlan::kMaxSegments) break;
    }
    if (wave.empty()) break;
    Hy4JointBatchPlan plan;
    if (!BuildHy4JointBatchPlan(wave, max_context, cfg, &plan, error_msg)) {
      return false;
    }
    out_plans->push_back(std::move(plan));
  }
  return true;
}

}  // namespace mbufo::models::hy4_flash

#endif  // MBUFO_MODELS_HY4_FLASH_BATCH_HPP_
