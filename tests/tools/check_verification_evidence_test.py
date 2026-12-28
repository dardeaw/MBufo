from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ci"))
import check_verification_evidence as gate


RAW = "evidence/raw.json"


def body(
    binary: str = "b" * 64,
    raw: str = RAW,
    verdict: str = "passed",
    skip: str = "none",
    repro: str = "repro/regression.json",
) -> str:
    return "\n".join(
        [
            f"- Binary SHA-256: {binary}",
            f"- Raw JSON evidence path: {raw}",
            f"- Verdict: {verdict}",
            f"- Required suites SKIP: {skip}",
            f"- Minimal repro / regression evidence: {repro}",
        ]
    )


def na_body() -> str:
    return body(
        binary="N/A (docs-only)",
        raw="N/A (docs-only)",
        verdict="N/A (docs-only)",
        skip="N/A (docs-only)",
        repro="N/A (docs-only)",
    )


def new_model_entry() -> dict:
    return {
        "id": "new-model",
        "manifest": "docs/models/new-model/manifest.json",
        "quality": "docs/models/new-model/QUALITY.md",
        "ledger": "docs/models/new-model/quality.jsonl",
        "suites": ["text", "cache"],
    }


def ledger_row(suites: list[str] | None = None) -> dict:
    suites = suites or ["text", "cache"]
    return {
        "entry_id": "entry-1",
        "verdict": "passed",
        "evidence": {"path": RAW, "sha256": "a" * 64},
        "report": {
            "verdict": "passed",
            "results": [{"suite": suite, "status": "PASS"} for suite in suites],
        },
    }


class EvidenceGateTest(unittest.TestCase):
    def test_docs_only_na_fields_pass(self) -> None:
        errors = gate.evaluate_pr(na_body(), ["docs/Tools.md"], {"models": []}, set(), lambda _: None)
        self.assertEqual(errors, [])

    def test_missing_template_fields_fail(self) -> None:
        errors = gate.evaluate_pr("", ["docs/Tools.md"], {"models": []}, set(), lambda _: None)
        self.assertTrue(any("missing PR field" in error for error in errors))

    def test_new_engine_requires_devlab_evidence_fields(self) -> None:
        entry = new_model_entry()
        del entry["ledger"]
        errors = gate.evaluate_pr(
            body(), ["docs/models/new-model/QUALITY.md"],
            {"models": [entry]}, {"new-model"}, lambda _: None,
        )
        self.assertTrue(any("missing ledger" in error for error in errors))

    def test_complete_new_engine_passes(self) -> None:
        entry = new_model_entry()
        files = {
            entry["manifest"]: json.dumps({"engines": [{"id": "new-model"}]}),
            entry["quality"]: "# New model quality\n",
            entry["ledger"]: json.dumps(ledger_row()) + "\n",
        }
        errors = gate.evaluate_pr(
            body(), ["docs/models/new-model/QUALITY.md"],
            {"models": [entry]}, {"new-model"}, files.get,
        )
        self.assertEqual(errors, [])

    def test_new_engine_missing_required_suite_fails(self) -> None:
        entry = new_model_entry()
        files = {
            entry["manifest"]: json.dumps({"engines": [{}]}),
            entry["quality"]: "# New model quality\n",
            entry["ledger"]: json.dumps(ledger_row(["text"])) + "\n",
        }
        errors = gate.evaluate_pr(
            body(), ["docs/models/new-model/QUALITY.md"],
            {"models": [entry]}, {"new-model"}, files.get,
        )
        self.assertTrue(any("cache" in error for error in errors))

    def test_maintenance_source_requires_evidence(self) -> None:
        errors = gate.evaluate_pr(
            na_body(), ["src/models/hy4_flash/runtime/example.cpp"],
            {"models": []}, set(), lambda _: None,
        )
        self.assertTrue(any("evidence required" in error for error in errors))

    def test_maintenance_source_with_evidence_passes(self) -> None:
        errors = gate.evaluate_pr(
            body(), ["src/models/hy4_flash/runtime/example.cpp"],
            {"models": []}, set(), lambda _: None,
        )
        self.assertEqual(errors, [])

    def test_invalid_skip_reason_fails(self) -> None:
        errors = gate.evaluate_pr(
            body(skip="cache"), ["src/models/example.cpp"],
            {"models": []}, set(), lambda _: None,
        )
        self.assertTrue(any("needs a reason" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
