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
        self.assertEqual(len(report["llm_matrix"]), 13)
        self.assertEqual(report["a2_attention"]["engine_count"], 13)
        self.assertEqual(report["a2_attention"]["serve_early_kv_rewrites"], 0)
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


if __name__ == "__main__":
    unittest.main()
