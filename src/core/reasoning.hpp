#ifndef MBUFO_CORE_REASONING_HPP_
#define MBUFO_CORE_REASONING_HPP_

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "src/core/json.hpp"

namespace mbufo {

/// Provider-neutral reasoning levels accepted by the HTTP and CLI surfaces.
///
/// Model formatters map these levels onto their native, smaller effort sets.
enum class ReasoningEffort : std::uint8_t {
  kMinimal,
  kLow,
  kMedium,
  kHigh,
  kXHigh,
  kMax,
};

struct ReasoningOptions {
  std::optional<bool> enabled;
  std::optional<ReasoningEffort> effort;
  std::optional<bool> preserve_thinking;
  /// Reasoning tokens before the end of thinking is forced (#266).
  std::optional<std::size_t> budget_tokens;
};

/// How well the server can introspect a model family's thinking.
///
/// This is the base (底座) contract every serving path and every agent
/// speaks: transports parse the wire dialects into ReasoningOptions, resolve
/// them against the capability published here, and advertise the outcome on
/// /v1/models plus per-response feedback. Unknown families fail safe to
/// kUnknown (pass-through, never fail-fast).
enum class ThinkingSupport : std::uint8_t {
  /// The server cannot introspect this family: options pass through to the
  /// native template unchanged. Effort is never collapsed and enabled is
  /// never rejected; a budget applies only when the runner's tags allow it.
  kUnknown,
  /// The family template honors the contract (it may still lack an off
  /// switch or effort steps — see can_disable / native_efforts).
  kNative,
  /// The family cannot think at all: explicit enabled=true is a 400.
  kNone,
};

/// Machine-readable thinking contract of one model family, advertised on
/// /v1/models and enforced per request.
struct ReasoningCapability {
  ThinkingSupport support = ThinkingSupport::kUnknown;
  /// False for reasoning-only families (inkling, gpt-oss): an explicit
  /// enabled=false is rejected instead of silently ignored, because the
  /// template would otherwise run in a degenerate state.
  bool can_disable = true;
  /// Any way of asking for no thinking (off, "none", a zero budget or a server
  /// default off) runs at the lowest native effort instead of being refused.
  bool off_means_lowest_effort = false;
  /// False when the family has no effort steps: the requested effort passes
  /// through untouched and the native template default applies when unset.
  bool can_select_effort = false;
  /// Whether a token budget is enforced for this family.
  bool supports_budget = false;
  /// Effort steps the family actually distinguishes, ascending. Requested
  /// levels collapse to the nearest level at or below the request.
  std::vector<ReasoningEffort> native_efforts{};
  /// Effort applied when the request leaves effort unset. Must match the
  /// renderer's own fallback.
  ReasoningEffort default_effort = ReasoningEffort::kXHigh;
  /// On/off applied when the request leaves enabled unset. All serving
  /// families today default to thinking on.
  bool default_enabled = true;
  /// Hard ceiling applied to token budgets; nullopt = unbounded.
  std::optional<std::size_t> max_budget_tokens{};
};

/// Model families served over HTTP. A new family MUST extend this enum and
/// CapabilityForFamily, and its runner MUST override
/// TextModelRunner::reasoning_capability (pure virtual: it does not compile
/// otherwise). Transports stay untouched.
enum class ReasoningFamily : std::uint8_t {
  kUnknown,
  kQwen,
  kDeepSeek,
  kFlashNext,
  kQwen4,
  kGptOss,
  kInkling,
  kLaguna,
  kLlama,
  kGlimmer,
  kGemma4,
  kLfm3,
  kHy4Flash,
  kFlint,
  kNemoChonk,
};

inline std::optional<ReasoningEffort> TryParseReasoningEffort(
    std::string_view name) noexcept {
  if (name == "minimal") return ReasoningEffort::kMinimal;
  if (name == "low") return ReasoningEffort::kLow;
  if (name == "medium") return ReasoningEffort::kMedium;
  if (name == "high") return ReasoningEffort::kHigh;
  if (name == "xhigh") return ReasoningEffort::kXHigh;
  if (name == "max") return ReasoningEffort::kMax;
  return std::nullopt;
}

inline std::string_view ReasoningEffortName(ReasoningEffort effort) noexcept {
  switch (effort) {
    case ReasoningEffort::kMinimal:
      return "minimal";
    case ReasoningEffort::kLow:
      return "low";
    case ReasoningEffort::kMedium:
      return "medium";
    case ReasoningEffort::kHigh:
      return "high";
    case ReasoningEffort::kXHigh:
      return "xhigh";
    case ReasoningEffort::kMax:
      return "max";
  }
  return "max";
}

/// Single source of truth mapping each family to its contract. Runners,
/// backends, /v1/models and the admin surface all read this function.
inline ReasoningCapability CapabilityForFamily(ReasoningFamily family) {
  ReasoningCapability cap;
  switch (family) {
    case ReasoningFamily::kQwen:
    case ReasoningFamily::kFlashNext:
      cap.support = ThinkingSupport::kNative;
      cap.can_select_effort = true;
      cap.supports_budget = true;
      cap.native_efforts = {ReasoningEffort::kLow, ReasoningEffort::kMedium,
                            ReasoningEffort::kXHigh};
      cap.default_effort = ReasoningEffort::kXHigh;
      return cap;
    case ReasoningFamily::kQwen4:
      // Same steps as the Qwen family, but the model always thinks.
      cap = CapabilityForFamily(ReasoningFamily::kFlashNext);
      cap.can_disable = false;
      cap.off_means_lowest_effort = true;
      return cap;
    case ReasoningFamily::kDeepSeek:
      cap.support = ThinkingSupport::kNative;
      cap.can_select_effort = true;
      cap.supports_budget = true;
      cap.native_efforts = {ReasoningEffort::kLow, ReasoningEffort::kHigh,
                            ReasoningEffort::kMax};
      cap.default_effort = ReasoningEffort::kHigh;
      return cap;
    case ReasoningFamily::kGptOss:
      // Harmony reasons on low/medium/high only; there is no off switch.
      // Budget tags are empty, so budgets are not enforced.
      cap.support = ThinkingSupport::kNative;
      cap.can_disable = false;
      cap.can_select_effort = true;
      cap.native_efforts = {ReasoningEffort::kLow, ReasoningEffort::kMedium,
                            ReasoningEffort::kHigh};
      cap.default_effort = ReasoningEffort::kMedium;
      return cap;
    case ReasoningFamily::kInkling:
      // Thinking is always on (no enable_thinking switch); enabled=false
      // would drive the template into a degenerate state, so it is refused.
      // Effort renders as a continuous level, default 0.9 = high.
      cap.support = ThinkingSupport::kNative;
      cap.can_disable = false;
      cap.can_select_effort = true;
      cap.supports_budget = true;
      cap.native_efforts = {ReasoningEffort::kMinimal, ReasoningEffort::kLow,
                            ReasoningEffort::kMedium, ReasoningEffort::kHigh,
                            ReasoningEffort::kXHigh};
      cap.default_effort = ReasoningEffort::kHigh;
      return cap;
    case ReasoningFamily::kLaguna:
      // Native template behavior is not introspected yet: pass options
      // through, enforce a budget when the runner tags allow it.
      cap.supports_budget = true;
      return cap;
    case ReasoningFamily::kGlimmer:
    case ReasoningFamily::kGemma4:
      // Same pass-through, but the budget tags are empty so budgets do
      // not apply either. Advertised honestly as kUnknown.
      return cap;
    case ReasoningFamily::kLfm3:
      // Official LFM3 template can open <think> by default; budgets are
      // enforced by the runner's think tags.
      cap.support = ThinkingSupport::kNative;
      cap.supports_budget = true;
      return cap;
    case ReasoningFamily::kHy4Flash:
      // Hy4-Flash template strictly accepts no_think or high.
      cap.support = ThinkingSupport::kNative;
      cap.can_disable = true;
      cap.can_select_effort = true;
      cap.supports_budget = true;
      cap.native_efforts = {ReasoningEffort::kHigh};
      cap.default_effort = ReasoningEffort::kHigh;
      return cap;
    case ReasoningFamily::kFlint:
      // Flint v1.1 uses <think>/<\/think> blocks (no effort steps).
      cap.support = ThinkingSupport::kNative;
      cap.can_disable = true;
      cap.supports_budget = true;
      return cap;
    case ReasoningFamily::kNemoChonk:
      // NemoChonk template accepts low/high/max (default high); budget tags
      // are empty so token budgets are not enforced.
      cap.support = ThinkingSupport::kNative;
      cap.can_disable = false;
      cap.can_select_effort = true;
      cap.supports_budget = false;
      cap.native_efforts = {ReasoningEffort::kLow, ReasoningEffort::kHigh,
                            ReasoningEffort::kMax};
      cap.default_effort = ReasoningEffort::kHigh;
      return cap;
    case ReasoningFamily::kLlama:
    case ReasoningFamily::kUnknown:
      return cap;
  }
  return cap;
}

/// What the resolver actually applied, echoed back so agents can verify the
/// interlock instead of trusting it blindly.
struct ReasoningApplied {
  bool enabled = true;
  ReasoningEffort effort = ReasoningEffort::kXHigh;
  bool effort_mapped = false;
  bool budget_clamped = false;
  std::optional<std::size_t> budget_tokens{};
};

/// Merge request options over server defaults and enforce the family
/// capability. Fills unset fields from defaults, collapses effort to the
/// nearest native level at or below the request, and clamps budgets.
/// Returns false plus an error for explicit requests the family cannot
/// honor (fail-fast beats silent lies). Never fails for kUnknown.
inline bool ResolveEffectiveReasoning(const ReasoningCapability& cap,
                                      ReasoningOptions* options,
                                      const ReasoningOptions& defaults,
                                      ReasoningApplied* applied,
                                      std::string* error) {
  // Fill unset fields from the server defaults (they may stay unset: the
  // family templates keep their own fallbacks, and nullopt must keep
  // meaning "no opinion" exactly as before). Capability defaults are
  // read-only inputs for reporting, never written back.
  // Only an explicit per-request demand to disable thinking fails fast
  // on always-on families. A server-level default off is a preference, not
  // a demand: it yields to the model instead of breaking every request.
  const bool explicit_off =
      options->enabled.has_value() && !*options->enabled;
  if (!options->enabled.has_value()) options->enabled = defaults.enabled;
  if (!options->effort.has_value()) options->effort = defaults.effort;
  if (!options->preserve_thinking.has_value())
    options->preserve_thinking = defaults.preserve_thinking;
  if (!options->budget_tokens.has_value())
    options->budget_tokens = defaults.budget_tokens;

  bool raised = false;
  if (cap.off_means_lowest_effort && !cap.native_efforts.empty() &&
      (!options->enabled.value_or(cap.default_enabled) ||
       options->budget_tokens == std::size_t{0})) {
    options->enabled = true;
    options->effort = cap.native_efforts.front();
    if (options->budget_tokens == std::size_t{0})
      options->budget_tokens = std::nullopt;
    raised = true;
  }

  const bool enabled = options->enabled.value_or(cap.default_enabled);
  const ReasoningEffort reported_effort =
      options->effort.value_or(cap.default_effort);
  if (!enabled) {
    // Refuse only an explicit per-request off on families that would
    // otherwise run degenerate: silent off is a lie, but a soft server
    // default yields and thinking stays on.
    if (explicit_off &&
        ((cap.support == ThinkingSupport::kNative && !cap.can_disable) ||
         cap.support == ThinkingSupport::kNone)) {
      if (error != nullptr)
        *error =
            "model does not support disabling thinking (thinking is always "
            "on for this model family)";
      return false;
    }
    if (!explicit_off && cap.support == ThinkingSupport::kNative &&
        !cap.can_disable) {
      // Soft server default off yields to an always-on family: clear it so
      // the native template default applies instead of driving the template
      // into its degenerate no-think state. Families that can disable
      // thinking (or unknown ones) honor the default off as before.
      options->enabled = std::nullopt;
      if (applied != nullptr) {
        applied->enabled = true;
        applied->effort = reported_effort;
        applied->effort_mapped = false;
        applied->budget_clamped = false;
        applied->budget_tokens = options->budget_tokens;
      }
      return true;
    }
    options->enabled = false;
    if (applied != nullptr) {
      applied->enabled = false;
      applied->effort = reported_effort;
      applied->effort_mapped = false;
      applied->budget_clamped = false;
      applied->budget_tokens = std::nullopt;
    }
    return true;
  }
  if (options->enabled.has_value()) options->enabled = true;

  ReasoningEffort effort = reported_effort;
  bool mapped = raised;
  // An effort below the family's smallest native step (minimal on
  // families whose steps start at low) means no measurable thinking:
  // disable it outright where the family allows disabling, instead of
  // collapsing up to brief-thinking. Small models reliably loop inside
  // an unbounded brief-think block under greedy decoding (Qwen3.5-2B
  // verified looping at 2048 tokens); the no-think render answers
  // immediately. Families that cannot disable keep the collapse.
  if (options->effort.has_value() && cap.can_select_effort && cap.can_disable &&
      !cap.native_efforts.empty() &&
      static_cast<std::uint8_t>(effort) <
          static_cast<std::uint8_t>(cap.native_efforts.front())) {
    options->enabled = false;
    if (applied != nullptr) {
      applied->enabled = false;
      applied->effort = effort;
      applied->effort_mapped = true;
      applied->budget_clamped = false;
      applied->budget_tokens = std::nullopt;
    }
    return true;
  }
  if (options->effort.has_value() && cap.can_select_effort &&
      !cap.native_efforts.empty()) {
    ReasoningEffort best = cap.native_efforts.front();
    for (const auto native : cap.native_efforts) {
      if (static_cast<std::uint8_t>(native) <=
          static_cast<std::uint8_t>(effort)) {
        best = native;
      } else {
        break;
      }
    }
    mapped = mapped || best != effort;
    effort = best;
    options->effort = effort;
  }

  std::optional<std::size_t> budget = options->budget_tokens;
  bool clamped = false;
  if (budget.has_value() && cap.max_budget_tokens.has_value() &&
      *budget > *cap.max_budget_tokens) {
    budget = cap.max_budget_tokens;
    options->budget_tokens = budget;
    clamped = true;
  }
  // A budget the family cannot enforce is reported as absent rather than
  // silently kept: feedback honesty without new errors.
  if (!cap.supports_budget) budget = std::nullopt;
  if (applied != nullptr) {
    applied->enabled = true;
    applied->effort = effort;
    applied->effort_mapped = mapped;
    applied->budget_clamped = clamped;
    applied->budget_tokens = budget;
  }
  return true;
}

inline json::Value ReasoningCapabilityJson(const ReasoningCapability& cap) {
  json::Value out = json::Value::object();
  const char* support = "unknown";
  if (cap.support == ThinkingSupport::kNative) support = "native";
  if (cap.support == ThinkingSupport::kNone) support = "none";
  out["support"] = support;
  out["can_disable"] = cap.can_disable;
  out["can_select_effort"] = cap.can_select_effort;
  out["supports_budget"] = cap.supports_budget;
  json::Value efforts = json::Value::array();
  for (const auto effort : cap.native_efforts)
    efforts.push_back(std::string(ReasoningEffortName(effort)));
  out["efforts"] = std::move(efforts);
  out["default_effort"] = std::string(ReasoningEffortName(cap.default_effort));
  out["default_enabled"] = cap.default_enabled;
  if (cap.max_budget_tokens.has_value())
    out["max_budget_tokens"] = static_cast<std::size_t>(*cap.max_budget_tokens);
  else
    out["max_budget_tokens"] = json::Value(nullptr);
  return out;
}

/// models.dev-shaped `reasoning_options` array derived from the same capability,
/// so OpenAI-compatible clients that read models.dev can expand their effort menu
/// without a per-provider table:
///   [{"type":"effort","values":[...]}, {"type":"budget_tokens","min":..,"max":..}]
inline json::Value ReasoningOptionsJson(const ReasoningCapability& cap) {
  json::Value out = json::Value::array();
  if (cap.support == ThinkingSupport::kNative && cap.can_select_effort &&
      !cap.native_efforts.empty()) {
    json::Value effort = json::Value::object();
    effort["type"] = "effort";
    json::Value values = json::Value::array();
    if (cap.can_disable)
      values.push_back(std::string("none"));
    for (const auto e : cap.native_efforts)
      values.push_back(std::string(ReasoningEffortName(e)));
    effort["values"] = std::move(values);
    out.push_back(std::move(effort));
  } else if (cap.support == ThinkingSupport::kNative && !cap.can_select_effort) {
    json::Value toggle = json::Value::object();
    toggle["type"] = "toggle";
    out.push_back(std::move(toggle));
  }
  if (cap.supports_budget) {
    json::Value budget = json::Value::object();
    budget["type"] = "budget_tokens";
    budget["min"] = 1;
    if (cap.max_budget_tokens.has_value())
      budget["max"] = static_cast<std::size_t>(*cap.max_budget_tokens);
    else
      budget["max"] = json::Value(nullptr);
    out.push_back(std::move(budget));
  }
  return out;
}

inline json::Value ReasoningAppliedJson(const ReasoningApplied& applied) {
  json::Value out = json::Value::object();
  out["enabled"] = applied.enabled;
  out["effort"] = std::string(ReasoningEffortName(applied.effort));
  out["effort_mapped"] = applied.effort_mapped;
  out["budget_clamped"] = applied.budget_clamped;
  if (applied.budget_tokens.has_value())
    out["budget_tokens"] =
        static_cast<std::size_t>(*applied.budget_tokens);
  else
    out["budget_tokens"] = json::Value(nullptr);
  return out;
}

}  // namespace mbufo

#endif  // MBUFO_CORE_REASONING_HPP_
