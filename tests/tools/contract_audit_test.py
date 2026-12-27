#!/usr/bin/env python3
"""CPU-only regression checks for tools/ci/contract_audit.py."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "contract_audit", ROOT / "tools/ci/contract_audit.py"
)
AUDIT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIT)


class ContractAuditTest(unittest.TestCase):
    def test_repo_passes_a3_invariants(self):
        report = AUDIT.generate_audit(ROOT)
        errors = AUDIT.check_invariants(report)
        self.assertEqual(errors, [], errors)
        self.assertEqual(report["phase"], "A3")
        self.assertEqual(len(report["llm_matrix"]), 14)
        self.assertEqual(report["a2_attention"]["engine_count"], 14)
        self.assertEqual(report["a2_attention"]["serve_early_kv_rewrites"], 0)
        self.assertEqual(report["a2_attention"]["baseline_ok"], 12)
        self.assertEqual(report["a2_attention"]["exempt_count"], 2)
        self.assertEqual(report["a2_attention"]["unexempt_baseline_gaps"], [])
        self.assertEqual(report["a2_attention"]["mapping_kv_drift"], [])
        self.assertEqual(report["a2_attention"]["bare_json_openers"], [])
        self.assertEqual(report["a2_attention"]["kv_grid_env_mutations"], 0)
        self.assertGreaterEqual(report["a2_attention"]["resolve_arch_kv_calls"], 12)
        self.assertEqual(report["a2_attention"]["uncovered_llm_loaders"], [])
        self.assertGreaterEqual(report["a2_attention"]["llm_loader_count"], 18)
        self.assertTrue(report["a3_execution"]["batch_exec_status_enum"])
        self.assertEqual(len(report["a3_execution"]["b_interfaces"]), 5)
        self.assertTrue(report["a3_execution"]["probe_runner_defined"])
        self.assertTrue(report["a3_execution"]["scheduler_uses_runner_plan"])
        self.assertEqual(
            report["guards"]["kv_codec"]["violation_count"], 0
        )
        self.assertEqual(
            report["guards"]["header_ifdef_members"], []
        )
        self.assertGreater(
            report["p0_tables"]["env_vars"]["unique_count"], 100
        )
        self.assertEqual(
            report["p0_tables"]["arch_branches"]["branch_count"], 0
        )
        self.assertGreaterEqual(
            report["p0_tables"]["arch_branches"]["table_count"], 20
        )
        self.assertEqual(
            report["p0_tables"]["exceptions_and_refused"]["runner_macro_total"], 0
        )
        self.assertEqual(
            report["p0_tables"]["exceptions_and_refused"]["mixed_batch_refused_total"], 0
        )
        self.assertEqual(
            report["p0_tables"]["exceptions_and_refused"]["refused_out_param_total"], 0
        )
        oop = report["runner_oop_audit"]
        self.assertEqual(oop["runner_count"], 13)
        self.assertEqual(oop["unregistered_runner_files"], [])
        self.assertEqual(oop["violations"], [])
        self.assertEqual(oop["empty_reason_hits"], [])
        self.assertLessEqual(
            report["guards"]["kv_codec"]["grandfathered_hit_count"],
            AUDIT.MAX_KV_CODEC_GRANDFATHERED,
        )
        self.assertLessEqual(
            report["p0_tables"]["env_vars"]["behavioral_count"],
            AUDIT.MAX_BEHAVIORAL_ENV_VARS,
        )

    def test_header_ifdef_member_detector_catches_violation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            hdr = root / "src/cli/serve/bad.hpp"
            hdr.parent.mkdir(parents=True, exist_ok=True)
            hdr.write_text(
                "class Bad {\n"
                "#ifdef MBUFO_ENABLE_NPU\n"
                "  int npu_only_;\n"
                "#endif\n"
                "};\n",
                encoding="utf-8",
            )
            hits = AUDIT.scan_header_ifdef_members(root)
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["file"], "src/cli/serve/bad.hpp")
            self.assertEqual(hits[0]["line"], 3)

    def test_runner_oop_scanner_catches_drift_and_empty_reasons(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runner = root / "src/cli/serve/runners/llama_runner.cpp"
            runner.parent.mkdir(parents=True, exist_ok=True)
            runner.write_text(
                "class FakeRunner : public HipTextModelRunner {\n"
                "  const MixedBatchCapable* MixedBatchOps() const override { return nullptr; }\n"
                "  void Bad() { SerialAdvanceBatch(*this, {}); }\n"
                "  TextRunnerDescriptor Descriptor() const override {\n"
                "    return {.capabilities = {.mixed_prefill_decode = false, .shared_prefill_chunks = true}};\n"
                "  }\n"
                "  std::optional<RunnerContractDeclarations> ContractDeclarations() const override { return {}; }\n"
                "  std::optional<AttentionDeclaration> AttentionDeclaration() const override { return {}; }\n"
                "};\n",
                encoding="utf-8",
            )
            adapter = root / "src/models/llama/engine_adapter.cpp"
            adapter.parent.mkdir(parents=True, exist_ok=True)
            adapter.write_text(
                'auto f = ContinuationFeature::No("");\n'
                'kv.fallback_reason = "";\n',
                encoding="utf-8",
            )
            oop = AUDIT.scan_runner_oop_contracts(root)
            self.assertEqual(oop["runner_count"], 1)
            joined = "\n".join(oop["violations"])
            self.assertIn("reasoning_capability()", joined)
            self.assertIn("ToolFormat()", joined)
            self.assertIn("MixedBatchOps()", joined)
            self.assertIn("JointPrefillOps()", joined)
            self.assertIn("SerialAdvanceBatch()", joined)
            self.assertIn("prompt cache capability 'snapshot'", joined)
            self.assertIn("prompt cache capability 'prefix_reuse'", joined)
            self.assertIn("prompt cache capability 'fork'", joined)
            self.assertIn("missing prompt cache backend", joined)
            self.assertEqual(len(oop["empty_reason_hits"]), 2)

    def test_regression_caps_fail_check_invariants(self):
        report = AUDIT.generate_audit(ROOT)
        report["p0_tables"]["env_vars"]["behavioral_count"] = AUDIT.MAX_BEHAVIORAL_ENV_VARS + 1
        report["guards"]["kv_codec"]["grandfathered_hit_count"] = AUDIT.MAX_KV_CODEC_GRANDFATHERED + 1
        errors = AUDIT.check_invariants(report)
        self.assertTrue(any("behavioral MBUFO_* getenv" in e for e in errors), errors)
        self.assertTrue(any("kv_codec grandfathered" in e for e in errors), errors)

    def test_kv_baseline_unexempt_gap_fails_invariants(self):
        report = AUDIT.generate_audit(ROOT)
        report["a2_attention"]["unexempt_baseline_gaps"] = ["fake_engine"]
        report["a2_attention"]["mapping_kv_drift"] = ["fake(fake): ['f16'] != ['f16', 'q8']"]
        report["a2_attention"]["bare_json_openers"] = ["bare prefix '<tool_call' in kJsonOpeners"]
        errors = AUDIT.check_invariants(report)
        self.assertTrue(
            any("failing KV baseline without formal exemption" in e for e in errors),
            errors,
        )
        self.assertTrue(any("model_mapping.json kv_cache drifted" in e for e in errors), errors)
        self.assertTrue(any("kJsonOpeners regression" in e for e in errors), errors)

    def test_backdoor_registry_catches_regressions(self):
        report = AUDIT.generate_audit(ROOT)
        bd = report["backdoor_registry"]
        self.assertEqual(bd["tool_format_mismatches"], [])
        self.assertEqual(bd["text_model_runner_hpp_getenv_hits"], [])
        self.assertTrue(bd["b15_sidecar_known_table"])
        self.assertTrue(bd["b15_warmup_switch_exhaustive"])
        report["backdoor_registry"]["tool_format_mismatches"] = ["fake: unknown ToolFormat::kBad"]
        report["backdoor_registry"]["private_tool_scanner_files"].append("src/models/fake/tool_calls.cpp")
        report["backdoor_registry"]["text_model_runner_hpp_getenv_hits"] = ["MBUFO_BAD"]
        report["backdoor_registry"]["b15_warmup_switch_exhaustive"] = False
        errors = AUDIT.check_invariants(report)
        self.assertTrue(any("ToolFormat() <-> IChatDialect" in e for e in errors), errors)
        self.assertTrue(any("private tool_calls.cpp" in e for e in errors), errors)
        self.assertTrue(any("text_model_runner.hpp" in e for e in errors), errors)
        self.assertTrue(any("B15 sidecar" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
