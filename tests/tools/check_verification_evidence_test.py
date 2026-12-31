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

    def limited(self, status: str = "FAIL", extra=None, environment=None,
                mode: str = "off", **override) -> list[str]:
        limitation = {
            "suite": "text", "check": "chat", "cause": "model",
            "reference": "llama.cpp 4066b9d40",
            "evidence": {"path": "evidence/llama.json", "sha256": "c" * 64},
            "note": "same repetition",
        }
        limitation.update(override)
        row = ledger_row()
        row["verdict"] = "failed"
        row["report"] = {"verdict": "failed", "results": [
            {"suite": "text", "name": "chat", "status": status},
            {"suite": "cache", "name": "reuse", "status": "PASS"},
        ] + ([extra] if extra else []), "speculative_mode": mode}
        row["environment"] = environment or {}
        row["limitations"] = [limitation]
        entry = new_model_entry()
        files = {
            entry["manifest"]: json.dumps({"engines": [{}]}),
            entry["quality"]: "# q\n",
            entry["ledger"]: json.dumps(row) + "\n",
        }
        return gate.evaluate_pr(
            body(verdict="model-limited"), ["docs/models/new-model/QUALITY.md"],
            {"models": [entry]}, {"new-model"}, files.get,
        )

    def test_model_limitation_with_reference_passes(self) -> None:
        self.assertEqual(self.limited(), [])

    def test_missing_draft_model_excuses_only_the_draft_skip(self) -> None:
        skip = {"suite": "draft", "name": "concurrent_draft_execution", "status": "SKIP"}
        none = {"draft_model": "none"}
        change = ["docs/models/new-model/quality.jsonl"]
        self.assertEqual(self.limited(extra=skip, environment=none), [])
        self.assertTrue(gate.has_no_draft_model(
            {"environment": none, "report": {"speculative_mode": "off"}}))
        row = ledger_row()
        row.update(verdict="failed", limitations=[{
            "suite": "text", "check": "chat", "cause": "model",
            "reference": "llama.cpp 4066b9d40",
            "evidence": {"path": "evidence/llama.json", "sha256": "c" * 64},
            "note": "same repetition"}])

        def accepted(extra, environment, mode) -> bool:
            row["environment"] = environment
            row["report"] = {"speculative_mode": mode, "results": [
                {"suite": "text", "name": "chat", "status": "FAIL"}, extra]}
            return not gate.evaluate_pr(
                body(verdict="model-limited"), change, {"models": []}, set(),
                lambda _: json.dumps(row) + "\n")

        self.assertTrue(accepted(skip, none, "off"))
        self.assertFalse(accepted(skip, {}, "off"))
        self.assertFalse(accepted(skip, none, "mtp"))
        self.assertFalse(accepted({**skip, "status": "ERROR"}, none, "off"))
        self.assertFalse(accepted({**skip, "status": "FAIL"}, none, "off"))
        self.assertFalse(accepted({**skip, "suite": "vision", "name": "image"}, none, "off"))

    def test_error_cannot_be_excused(self) -> None:
        self.assertTrue(self.limited(status="ERROR"))

    def test_engine_cause_is_rejected(self) -> None:
        self.assertTrue(self.limited(cause="engine"))

    def test_limitation_without_reference_run_is_rejected(self) -> None:
        self.assertTrue(self.limited(reference="looks fine"))

    def test_limitation_must_name_the_failed_check(self) -> None:
        self.assertTrue(self.limited(check="other"))

    def test_model_limited_change_needs_a_ledger_row(self) -> None:
        errors = gate.evaluate_pr(
            body(verdict="model-limited"), ["src/models/x/a.cpp"],
            {"models": []}, set(), lambda _: None,
        )
        self.assertTrue(any("model-limited" in error for error in errors))


if __name__ == "__main__":
    unittest.main()
