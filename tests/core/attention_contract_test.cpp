// Structural (CPU-only) tests for the A2 Attention contract, split-K origin,
// KvSupport declaration, and ResolveKvMode strictness (no silent ignore).
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include "src/core/engine/attention_contract.hpp"
#include "src/core/json.hpp"

namespace {

using mbufo::core::engine::AttentionDeclaration;
using mbufo::core::engine::AttentionGeometry;
using mbufo::core::engine::AttentionGroup;
using mbufo::core::engine::AttentionKernelInfo;
using mbufo::core::engine::AttentionKernelOrigin;
using mbufo::core::engine::AttentionKind;
using mbufo::core::engine::AttentionKvFormat;
using mbufo::core::engine::KvMapping;
using mbufo::core::engine::KvMode;
using mbufo::core::engine::KvModeMaskString;
using mbufo::core::engine::KvModeName;
using mbufo::core::engine::KvSupport;
using mbufo::core::engine::ParseKvMode;
using mbufo::core::engine::ResolveKvMode;
using mbufo::core::engine::SplitKOrigin;
using mbufo::core::engine::ValidateAttentionContract;
using mbufo::core::engine::ValidateAttentionDeclaration;
using mbufo::core::engine::ValidateChunkAgainstWindow;
using mbufo::core::engine::kKvAllFive;
using mbufo::core::engine::kKvBaseline;

int failures = 0;

void Expect(bool cond, const char* what) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++failures;
  }
}

AttentionGeometry MakeGqaGeometry(std::uint32_t head_dim = 256,
                                  AttentionKvFormat fmt = AttentionKvFormat::kEither) {
  AttentionGeometry g;
  AttentionGroup grp;
  grp.kind = AttentionKind::kSoftmaxGqa;
  grp.heads = 16;
  grp.kv_heads = 4;
  grp.head_dim = head_dim;
  grp.kv_format = fmt;
  g.AddLayer(grp);
  return g;
}

AttentionKernelInfo MakeCoreKernels() {
  AttentionKernelInfo k;
  k.decode = {AttentionKernelOrigin::kCore, "core row-chunk split-K", "", "",
              true, SplitKOrigin::kCore, ""};
  k.prefill = {AttentionKernelOrigin::kCore, "core flash WMMA", "", "", false};
  return k;
}

AttentionKernelInfo MakePrivateKernels(SplitKOrigin split_k = SplitKOrigin::kModelPrivate,
                                       const char* split_k_reason = "private split-K") {
  AttentionKernelInfo k;
  k.decode = {AttentionKernelOrigin::kModelPrivate, "private decode", "custom op",
              "", false, split_k, split_k_reason};
  k.prefill = {AttentionKernelOrigin::kModelPrivate, "private prefill", "custom op",
               "", false};
  return k;
}

KvSupport BaselineSupport() {
  return KvSupport{kKvBaseline, KvMode::kK8V4, "", "", {}};
}

}  // namespace

int main() {
  // 1. Core / private split-K origin rules.
  Expect(ValidateAttentionContract(MakeGqaGeometry(), MakeCoreKernels()).ok(),
         "core GQA + core split-K validates");
  Expect(ValidateAttentionContract(MakeGqaGeometry(), MakePrivateKernels()).ok(),
         "private decode + private split-K with reasons validates");
  Expect(!ValidateAttentionContract(MakeGqaGeometry(),
                                    MakePrivateKernels(SplitKOrigin::kModelPrivate, ""))
              .ok(),
         "private split-K without split_k_reason is rejected");
  Expect(!ValidateAttentionContract(MakeGqaGeometry(),
                                    MakePrivateKernels(SplitKOrigin::kNone, ""))
              .ok(),
         "kNone split-K without split_k_reason is rejected");

  AttentionGeometry mla;
  AttentionGroup mla_grp;
  mla_grp.kind = AttentionKind::kMla;
  mla_grp.heads = 64;
  mla_grp.head_dim = 192;
  mla_grp.kv_format = AttentionKvFormat::kModelSpecific;
  mla.AddLayer(mla_grp);
  Expect(ValidateAttentionContract(
             mla, MakePrivateKernels(SplitKOrigin::kNone, "MLA compressed KV"))
             .ok(),
         "MLA with kNone split-K + reason validates");
  Expect(!ValidateAttentionContract(
              mla, MakePrivateKernels(SplitKOrigin::kCore, ""))
              .ok(),
         "MLA claiming kCore split-K is rejected");

  // 2. KvSupport & warn-only baseline tracking.
  {
    AttentionDeclaration d{MakeGqaGeometry(), MakeCoreKernels(), BaselineSupport()};
    const auto r = ValidateAttentionDeclaration(d);
    Expect(r.ok() && r.warnings.empty(), "kKvBaseline declaration passes without warnings");
  }
  {
    KvSupport q8_only{KvMode::kF16 | KvMode::kQ8, KvMode::kQ8, "no k8v4 yet",
                      "tracked for B-1", {}};
    AttentionDeclaration d{MakeGqaGeometry(), MakeCoreKernels(), q8_only};
    const auto r = ValidateAttentionDeclaration(d);
    Expect(r.ok() && !r.warnings.empty(),
           "missing kKvBaseline with baseline_gap_reason validates with warning");
  }
  {
    KvSupport missing_reason{KvMode::kF16, KvMode::kF16, "", "gap", {}};
    AttentionDeclaration d{MakeGqaGeometry(), MakeCoreKernels(), missing_reason};
    Expect(!ValidateAttentionDeclaration(d).ok(),
           "missing k8v4 without fallback_reason is rejected");
  }
  {
    KvSupport missing_gap{KvMode::kF16, KvMode::kF16, "f16 only", "", {}};
    AttentionDeclaration d{MakeGqaGeometry(), MakeCoreKernels(), missing_gap};
    Expect(!ValidateAttentionDeclaration(d).ok(),
           "missing kKvBaseline without baseline_gap_reason is rejected");
  }
  {
    KvSupport bad_fallback{KvMode::kF16, KvMode::kQ8, "f16 only", "gap", {}};
    AttentionDeclaration d{MakeGqaGeometry(), MakeCoreKernels(), bad_fallback};
    Expect(!ValidateAttentionDeclaration(d).ok(),
           "default_fallback not in native_modes is rejected");
  }
  {
    KvSupport non_div32{KvMode::kF16 | KvMode::kQ8, KvMode::kQ8, "no k8v4", "gap", {}};
    AttentionDeclaration d{MakeGqaGeometry(/*head_dim=*/100, AttentionKvFormat::kEither),
                           MakeCoreKernels(), non_div32};
    Expect(!ValidateAttentionDeclaration(d).ok(),
           "blocked KV modes on head_dim % 32 != 0 are rejected");
  }

  // 3. ResolveKvMode strictness (B5: never silently ignore or downgrade explicit modes).
  {
    const KvSupport f16_only{KvMode::kF16, KvMode::kF16, "F16 KV only", "gap", {}};
    KvMode out = KvMode::kNone;
    std::string note, err;
    Expect(ResolveKvMode(f16_only, "f16", true, &out, &note, &err) &&
               out == KvMode::kF16 && note.empty(),
           "explicit supported f16 resolves cleanly");
    Expect(!ResolveKvMode(f16_only, "q8", true, &out, &note, &err) && !err.empty(),
           "explicit unsupported q8 on F16-only engine fails loudly");
    Expect(!ResolveKvMode(f16_only, "k8v4", true, &out, &note, &err) && !err.empty(),
           "explicit unsupported k8v4 on F16-only engine fails loudly");
    Expect(ResolveKvMode(f16_only, "k8v4", false, &out, &note, &err) &&
               out == KvMode::kF16 && !note.empty(),
           "unsupplied default k8v4 uses declared default_fallback with note");
  }
  {
    const KvSupport all_five{kKvAllFive, KvMode::kK8V4, "", "", {}};
    KvMode out = KvMode::kNone;
    std::string note, err;
    for (const char* mode : {"f16", "q8", "k8v4", "k4v8", "q4"}) {
      Expect(ResolveKvMode(all_five, mode, true, &out, &note, &err),
             "all-five engine accepts every mode");
    }
    Expect(!ResolveKvMode(all_five, "fp8", true, &out, &note, &err),
           "unknown mode string is rejected");
  }
  {
    const KvSupport with_map{
        KvMode::kF16 | KvMode::kQ8,
        KvMode::kQ8,
        "no 4-bit",
        "no k8v4",
        {KvMapping{KvMode::kK8V4, KvMode::kQ8, "explicit test mapping"}}};
    KvMode out = KvMode::kNone;
    std::string note, err;
    Expect(ResolveKvMode(with_map, "k8v4", true, &out, &note, &err) &&
               out == KvMode::kQ8 && !note.empty(),
           "explicit_mapping maps k8v4 -> q8 with note");
  }

  // 4. ParseKvMode / Mask formatting / SWA window check.
  Expect(ParseKvMode("FP16") == KvMode::kF16 && ParseKvMode("K8V4") == KvMode::kK8V4,
         "ParseKvMode is case-insensitive");
  Expect(KvModeMaskString(kKvBaseline) == "f16|q8|k8v4",
         "KvModeMaskString formats kKvBaseline cleanly");
  Expect(ValidateChunkAgainstWindow(64, 128).empty() &&
             !ValidateChunkAgainstWindow(128, 128).empty(),
         "ValidateChunkAgainstWindow enforces strict < window");

  // 5. Golden matrix JSON integrity + per-engine KV resolution test (all 13 engines).
#ifdef MBUFO_SOURCE_DIR
  const std::filesystem::path golden_path =
      std::filesystem::path(MBUFO_SOURCE_DIR) / "tests/contracts/attention_golden.json";
  std::ifstream in(golden_path);
  Expect(in.is_open(), "attention_golden.json exists");
  if (in.is_open()) {
    std::ostringstream buf;
    buf << in.rdbuf();
    const auto parsed = mbufo::json::parse(buf.str());
    Expect(parsed.is_object(), "attention_golden.json parses as object");
    const auto* engines = parsed.find("engines");
    Expect(engines != nullptr && engines->is_array() && engines->size() == 13,
           "attention_golden.json freezes all 13 LLM engines");
    if (engines != nullptr && engines->is_array()) {
      for (const auto& row : engines->items()) {
        const std::string engine_name = row.member_str("engine");
        const std::string dec = row.member_str("decode_origin");
        const std::string sk = row.member_str("split_k_origin");
        const auto* baseline_v = row.find("meets_kv_baseline");
        const bool baseline = baseline_v != nullptr && baseline_v->as_bool();
        Expect(!engine_name.empty(), "golden engine name non-empty");
        Expect(dec == "core" || dec == "model-private", "valid decode_origin");
        Expect(sk == "core" || sk == "model-private" || sk == "none", "valid split_k_origin");
        if (!baseline) {
          Expect(!row.member_str("baseline_gap_reason").empty(),
                 "non-baseline golden engine documents baseline_gap_reason");
        }

        // Verify KV resolution across all 5 modes + unsupplied default for each golden engine.
        const auto* native_arr = row.find("kv_native_modes");
        const std::string fallback_str = row.member_str("kv_default_fallback");
        const KvMode fallback_mode = ParseKvMode(fallback_str).value_or(KvMode::kNone);
        Expect(native_arr != nullptr && native_arr->is_array() &&
                   fallback_mode != KvMode::kNone,
               "golden engine defines kv_native_modes and valid kv_default_fallback");
        if (native_arr != nullptr && native_arr->is_array() &&
            fallback_mode != KvMode::kNone) {
          KvMode native_mask = KvMode::kNone;
          for (const auto& mval : native_arr->items()) {
            const KvMode m = ParseKvMode(mval.str()).value_or(KvMode::kNone);
            Expect(m != KvMode::kNone, "valid kv_native_modes entry");
            native_mask = native_mask | m;
          }
          const KvSupport support{
              native_mask,
              fallback_mode,
              (native_mask & KvMode::kK8V4) == KvMode::kNone ? "non-k8v4 engine" : "",
              baseline ? "" : row.member_str("baseline_gap_reason"),
              {},
          };
          KvMode effective = KvMode::kNone;
          std::string note, err;
          Expect(ResolveKvMode(support, "k8v4", /*supplied=*/false, &effective,
                               &note, &err),
                 "unsupplied default KV resolves for golden engine");
          Expect(effective == fallback_mode,
                 "unsupplied default resolves to golden kv_default_fallback");
          if (fallback_mode != KvMode::kK8V4) {
            Expect(!note.empty(), "fallback away from k8v4 emits [kv-contract] note");
          }
          std::printf("[kv-contract] golden-check %s: effective=%s native=%s\n",
                      engine_name.c_str(),
                      std::string(KvModeName(effective)).c_str(),
                      KvModeMaskString(native_mask).c_str());
          for (const char* mode_name : {"f16", "q8", "k8v4", "k4v8", "q4"}) {
            const KvMode cand = ParseKvMode(mode_name).value_or(KvMode::kNone);
            const bool is_native = (native_mask & cand) != KvMode::kNone;
            KvMode exp_eff = KvMode::kNone;
            std::string exp_note, exp_err;
            const bool ok = ResolveKvMode(support, mode_name, /*supplied=*/true,
                                          &exp_eff, &exp_note, &exp_err);
            Expect(ok == is_native,
                   "explicit KV mode resolution matches golden kv_native_modes");
            if (is_native) {
              Expect(exp_eff == cand, "explicit supported KV mode honors requested mode");
            } else {
              Expect(!exp_err.empty(), "explicit unsupported KV mode reports rejection error");
            }
          }
        }
      }
    }
  }
#endif

  if (failures == 0) std::puts("attention_contract_test: all passed");
  return failures == 0 ? 0 : 1;
}
