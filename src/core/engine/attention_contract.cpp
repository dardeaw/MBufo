#include "src/core/engine/attention_contract.hpp"

#include <cctype>
#include <string>

namespace mbufo::core::engine {

const char* AttentionKindName(AttentionKind kind) noexcept {
  switch (kind) {
    case AttentionKind::kSoftmaxGqa: return "softmax-gqa";
    case AttentionKind::kMla: return "mla";
    case AttentionKind::kLinearRecurrent: return "linear-recurrent";
  }
  return "?";
}

const char* AttentionKernelOriginName(AttentionKernelOrigin origin) noexcept {
  return origin == AttentionKernelOrigin::kCore ? "core" : "model-private";
}

const char* AttentionKvFormatName(AttentionKvFormat format) noexcept {
  switch (format) {
    case AttentionKvFormat::kF16: return "f16";
    case AttentionKvFormat::kBlockedQ8: return "blocked-q8";
    case AttentionKvFormat::kEither: return "f16|blocked-q8";
    case AttentionKvFormat::kModelSpecific: return "model-specific";
  }
  return "?";
}

const char* SplitKOriginName(SplitKOrigin origin) noexcept {
  switch (origin) {
    case SplitKOrigin::kCore: return "core";
    case SplitKOrigin::kModelPrivate: return "model-private";
    case SplitKOrigin::kNone: return "none";
  }
  return "?";
}

const char* KvModeName(KvMode mode) noexcept {
  switch (mode) {
    case KvMode::kF16: return "f16";
    case KvMode::kQ8: return "q8";
    case KvMode::kK8V4: return "k8v4";
    case KvMode::kK4V8: return "k4v8";
    case KvMode::kQ4: return "q4";
    case KvMode::kNone: return "none";
  }
  return "?";
}

std::optional<KvMode> ParseKvMode(std::string_view text) noexcept {
  auto eq = [&](std::string_view lit) {
    if (text.size() != lit.size()) return false;
    for (std::size_t i = 0; i < text.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(text[i])) != lit[i]) return false;
    }
    return true;
  };
  if (eq("f16") || eq("fp16")) return KvMode::kF16;
  if (eq("q8")) return KvMode::kQ8;
  if (eq("k8v4")) return KvMode::kK8V4;
  if (eq("k4v8")) return KvMode::kK4V8;
  if (eq("q4")) return KvMode::kQ4;
  return std::nullopt;
}

std::string KvModeMaskString(KvMode mask) {
  std::string out;
  constexpr KvMode kAll[] = {KvMode::kF16, KvMode::kQ8, KvMode::kK8V4, KvMode::kK4V8, KvMode::kQ4};
  for (KvMode m : kAll) {
    if (HasKvMode(mask, m)) {
      if (!out.empty()) out += "|";
      out += KvModeName(m);
    }
  }
  return out.empty() ? std::string("none") : out;
}

namespace {

void CheckPath(const char* which, const AttentionPathInfo& p, bool core_ok, bool is_decode, AttentionContractReport* r) {
  const std::string w = which;
  if (p.kernel.empty()) r->problems.push_back(w + " attention kernel is not described");
  if (p.origin == AttentionKernelOrigin::kModelPrivate && p.private_reason.empty())
    r->problems.push_back(w + " attention uses private kernels but gives no private_reason");
  if (p.origin == AttentionKernelOrigin::kCore) {
    if (!core_ok)
      r->problems.push_back(w + " attention claims core kernels but the geometry has non-softmax or core-unsupported layers");
    if (is_decode && !p.row_invariant)
      r->problems.push_back(w + " attention claims core kernels but is not row invariant (core kernels guarantee it)");
  }
  if (is_decode) {
    if (p.split_k_origin == SplitKOrigin::kCore && !core_ok)
      r->problems.push_back("decode split_k_origin claims core kernels without compatible softmax GQA layers");
    if ((p.split_k_origin == SplitKOrigin::kModelPrivate || p.split_k_origin == SplitKOrigin::kNone) &&
        p.split_k_reason.empty())
      r->problems.push_back("decode split_k_origin '" + std::string(SplitKOriginName(p.split_k_origin)) +
                            "' requires a non-empty split_k_reason");
  }
}

void CheckKvSupport(const KvSupport& kv, const AttentionGeometry& g, AttentionContractReport* r) {
  if (kv.native_modes == KvMode::kNone) {
    r->problems.push_back("kv_support.native_modes must not be empty");
    return;
  }
  if (kv.default_fallback == KvMode::kNone || !HasKvMode(kv.native_modes, kv.default_fallback))
    r->problems.push_back("kv_support.default_fallback (" + std::string(KvModeName(kv.default_fallback)) +
                          ") must be included in native_modes (" + KvModeMaskString(kv.native_modes) + ")");
  if (!HasKvMode(kv.native_modes, KvMode::kK8V4) && kv.fallback_reason.empty())
    r->problems.push_back("kv_support lacks frozen default k8v4 and gives no fallback_reason");
  for (const auto& m : kv.explicit_mappings) {
    if (m.requested == KvMode::kNone || !HasKvMode(kv.native_modes, m.effective))
      r->problems.push_back("kv_support mapping must map a valid mode into native_modes");
    if (m.reason.empty())
      r->problems.push_back("kv_support explicit mapping must include a non-empty reason");
  }
  const KvMode blocked_modes = KvMode::kQ8 | KvMode::kK8V4 | KvMode::kK4V8 | KvMode::kQ4;
  if (static_cast<std::uint8_t>(kv.native_modes & blocked_modes) != 0) {
    for (const auto& grp : g.groups) {
      if (grp.kind == AttentionKind::kSoftmaxGqa && grp.head_dim % 32 != 0 &&
          grp.kv_format != AttentionKvFormat::kF16) {
        r->problems.push_back("blocked KV modes require head_dim % 32 == 0 on softmax layers");
      }
    }
  }
  if (!HasKvMode(kv.native_modes, kKvBaseline)) {
    if (kv.baseline_gap_reason.empty()) {
      r->problems.push_back("kv_support misses baseline modes (f16|q8|k8v4) and gives no baseline_gap_reason");
    } else {
      r->warnings.push_back("kv baseline gap (native=" + KvModeMaskString(kv.native_modes) +
                            "): " + kv.baseline_gap_reason);
    }
  }
}

}  // namespace

AttentionContractReport ValidateAttentionContract(const AttentionGeometry& g, const AttentionKernelInfo& k) {
  AttentionContractReport r;
  if (g.groups.empty()) {
    r.problems.push_back("no attention layers declared (engines without attention register with attention = false)");
    return r;
  }
  bool core_ok = false;  // a core claim needs softmax layers the core kernels can serve
  bool has_softmax = false, softmax_specific = false;
  for (const auto& a : g.groups) {
    const std::string tag = std::string(AttentionKindName(a.kind)) + " group";
    if (a.layers == 0) r.problems.push_back(tag + " has zero layers");
    if (a.kind == AttentionKind::kSoftmaxGqa) {
      has_softmax = true;
      if (a.heads == 0 || a.head_dim == 0) r.problems.push_back(tag + " has zero heads or head_dim");
      if (a.kv_heads == 0 || (a.heads != 0 && a.heads % a.kv_heads != 0))
        r.problems.push_back(tag + ": heads must be a positive multiple of kv_heads");
      const bool q8 = a.kv_format == AttentionKvFormat::kBlockedQ8 || a.kv_format == AttentionKvFormat::kEither;
      if (q8 && a.head_dim % 32 != 0)
        r.problems.push_back(tag + ": blocked-Q8 KV needs head_dim % 32 == 0 (declare kF16 or kModelSpecific)");
      if (a.kv_format == AttentionKvFormat::kModelSpecific) softmax_specific = true;
    } else {
      if (a.sink) r.problems.push_back(tag + ": a softmax sink only exists on softmax attention");
      if (a.window != 0) r.problems.push_back(tag + ": a sliding window only exists on softmax attention");
    }
  }
  core_ok = has_softmax && !softmax_specific;
  CheckPath("decode", k.decode, core_ok, /*is_decode=*/true, &r);
  CheckPath("prefill", k.prefill, core_ok, /*is_decode=*/false, &r);
  return r;
}

AttentionContractReport ValidateAttentionDeclaration(const AttentionDeclaration& decl) {
  AttentionContractReport r = ValidateAttentionContract(decl.geometry, decl.kernels);
  CheckKvSupport(decl.kv_support, decl.geometry, &r);
  return r;
}

bool ResolveKvMode(const KvSupport& support,
                   std::string_view requested_mode,
                   bool supplied,
                   KvMode* effective_out,
                   std::string* note_out,
                   std::string* error_out) {
  if (note_out != nullptr) note_out->clear();
  const auto parsed = ParseKvMode(requested_mode);
  if (!parsed.has_value()) {
    if (error_out != nullptr) {
      *error_out = "Unsupported --kv-quant '" + std::string(requested_mode) +
                   "' (expected f16, q8, k8v4, k4v8, or q4)";
    }
    return false;
  }
  if (HasKvMode(support.native_modes, *parsed)) {
    if (effective_out != nullptr) *effective_out = *parsed;
    return true;
  }
  for (const auto& mapping : support.explicit_mappings) {
    if (mapping.requested == *parsed && HasKvMode(support.native_modes, mapping.effective)) {
      if (effective_out != nullptr) *effective_out = mapping.effective;
      if (note_out != nullptr) {
        *note_out = "mapped kv mode '" + std::string(KvModeName(*parsed)) + "' -> '" +
                    KvModeName(mapping.effective) + "': " + mapping.reason;
      }
      return true;
    }
  }
  if (!supplied) {
    if (!HasKvMode(support.native_modes, support.default_fallback)) {
      if (error_out != nullptr) {
        *error_out = "Engine default_fallback KV mode '" +
                     std::string(KvModeName(support.default_fallback)) +
                     "' is not in native_modes (" + KvModeMaskString(support.native_modes) + ")";
      }
      return false;
    }
    if (effective_out != nullptr) *effective_out = support.default_fallback;
    if (note_out != nullptr) {
      *note_out = "default kv mode '" + std::string(KvModeName(*parsed)) +
                  "' unsupported natively (" + KvModeMaskString(support.native_modes) +
                  "); using declared fallback '" + KvModeName(support.default_fallback) +
                  "'" + (support.fallback_reason.empty() ? "" : " (" + support.fallback_reason + ")");
    }
    return true;
  }
  if (error_out != nullptr) {
    *error_out = "Engine does not support --kv-quant '" + std::string(KvModeName(*parsed)) +
                 "' (supported natively: " + KvModeMaskString(support.native_modes) +
                 (support.fallback_reason.empty() ? ")" : "; " + support.fallback_reason + ")");
  }
  return false;
}

std::string ValidateChunkAgainstWindow(std::uint32_t prefill_chunk,
                                       std::uint32_t window) {
  if (window == 0) return {};
  if (prefill_chunk == 0)
    return "prefill chunk must be at least one token";
  if (prefill_chunk >= window)
    return "prefill chunk (" + std::to_string(prefill_chunk) +
           ") must be smaller than the sliding window (" +
           std::to_string(window) + "); equal-or-larger chunks silently " +
           "corrupt SWA attention at the chunk boundary";
  return {};
}

}  // namespace mbufo::core::engine