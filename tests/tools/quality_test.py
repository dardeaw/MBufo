"""CPU-only tests for the G1–G10 quality tools (no servers or weights)."""
from __future__ import annotations

import datetime as dt
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests" / "functional"))

from mbufo.model_bench.config import BenchConfig  # noqa: E402
from mbufo.model_bench.release import write_release  # noqa: E402
from mbufo.quality import cards, freshness, ledger, mutation  # noqa: E402
from mbufo.quality.oracle import GGUFReference, compare_logits  # noqa: E402
from mbufo.quality.verdict import FAILED, INCONCLUSIVE, PASSED, report_verdict  # noqa: E402
from mbufo.verify.checks import GateReport, GateResult  # noqa: E402
from mbufo.verify.cli import _validate_isolated_url  # noqa: E402
import phases as functional_phases  # noqa: E402


def write_gguf(path: Path, tensor_type: int = 0) -> None:
    """Minimal valid GGUF with one F32 [2,3] output.weight tensor."""
    name = b"output.weight"
    header = b"GGUF" + struct.pack("<IQQ", 3, 1, 0)
    header += struct.pack("<Q", len(name)) + name
    header += struct.pack("<I", 2) + struct.pack("<QQ", 3, 2)
    header += struct.pack("<I", tensor_type) + struct.pack("<Q", 0)
    data_offset = (len(header) + 31) // 32 * 32
    payload = header + b"\0" * (data_offset - len(header))
    if tensor_type == 0:
        payload += struct.pack("<6f", 1, 2, 3, 4, 5, 6)
    path.write_bytes(payload)


class VerdictTest(unittest.TestCase):
    def test_three_state_precedence_and_bare_boolean(self) -> None:
        self.assertEqual(report_verdict({"status": "passed"}), PASSED)
        self.assertEqual(report_verdict({"status": "skipped"}), INCONCLUSIVE)
        self.assertEqual(report_verdict({"status": "error"}), FAILED)
        self.assertEqual(report_verdict({"passed": True}), INCONCLUSIVE)
        self.assertEqual(report_verdict({"results": [
            {"status": "PASS"}, {"status": "SKIP"}
        ]}), INCONCLUSIVE)
        self.assertEqual(report_verdict({"status": "passed", "report": {
            "results": [{"status": "SKIP"}]
        }}), INCONCLUSIVE)

    def test_gate_report_skip_is_not_a_pass(self) -> None:
        report = GateReport(url="http://127.0.0.1:18741", model="demo")
        self.assertEqual(report.status, INCONCLUSIVE)
        report.results.append(GateResult("admin", "optional", "SKIP", 0, "unavailable"))
        self.assertEqual(report.status, INCONCLUSIVE)
        self.assertFalse(report.passed)
        self.assertEqual(report.to_dict()["verdict"], INCONCLUSIVE)
        report.results.append(GateResult("text", "bad", "FAIL", 0, "bad"))
        self.assertEqual(report.status, FAILED)

    def test_live_gate_requires_an_isolated_loopback_url(self) -> None:
        _validate_isolated_url("http://127.0.0.1:18741")
        _validate_isolated_url("http://localhost:18741")
        for value in (None, "http://127.0.0.1:8741", "http://127.0.0.1:8742",
                      "https://example.com:18741"):
            with self.assertRaises(ValueError):
                _validate_isolated_url(value)

    def test_abba_arm_order(self) -> None:
        self.assertEqual(functional_phases.arm_order(0), ("base", "head"))
        self.assertEqual(functional_phases.arm_order(1), ("head", "base"))
        self.assertEqual(functional_phases.verdict([(100, 110), (100, 120)]), "slower")
        self.assertEqual(functional_phases.verdict([(100, 110), (100, 101)]), "noisy")


class LedgerTest(unittest.TestCase):
    def test_append_only_jsonl_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            evidence = root / "report.json"
            payload = {
                "engine": "demo", "status": "passed", "passed": True,
                "command": ["serve", "llm"], "report": {"results": [{"status": "PASS"}]},
            }
            evidence.write_text(json.dumps(payload), encoding="utf-8")
            quality = root / "QUALITY.md"
            quality.write_text("# hand-written\n\nKeep this section.\n", encoding="utf-8")
            jsonl = root / "quality.jsonl"
            entry = ledger.append_report(
                payload, quality=quality, ledger=jsonl, evidence=evidence, model="demo",
            )
            self.assertEqual(entry["verdict"], PASSED)
            self.assertEqual(len(entry["written"]), 2)
            original = quality.read_text(encoding="utf-8")
            self.assertTrue(original.startswith("# hand-written\n\nKeep this section.\n"))
            self.assertIn("MBufo verification", original)
            # The same evidence ID is idempotent and never rewrites the card.
            again = ledger.append_report(
                payload, quality=quality, ledger=jsonl, evidence=evidence, model="demo",
            )
            self.assertEqual(again["written"], [])
            self.assertEqual(quality.read_text(encoding="utf-8"), original)
            self.assertEqual(len(jsonl.read_text(encoding="utf-8").splitlines()), 1)


class CardTest(unittest.TestCase):
    def test_devlab_card_and_manifest(self) -> None:
        available = cards.load_cards(ROOT / "devlab.json")
        self.assertIn("qwen3.8-flash-next", available)
        card = available["qwen3.8-flash-next"]
        text = cards.render_card(card, ROOT)
        self.assertIn("A/B/B/A", text) if "A/B/B/A" in text else self.assertIn("abba", text)
        with tempfile.TemporaryDirectory() as directory:
            manifest = cards.verification_manifest(card, ROOT, {
                "gguf": str(Path(directory) / "target.gguf"),
                "mtp": str(Path(directory) / "draft.gguf"),
            })
            row = manifest["engines"][0]
            self.assertEqual(row["id"], "qwen3.8-flash-next")
            self.assertEqual(row["speculative"], "mtp")
            self.assertTrue(row["model"].endswith("target.gguf"))
            self.assertTrue(row["draft_model"].endswith("draft.gguf"))
            with self.assertRaises(ValueError):
                cards.verification_manifest(card, ROOT, {"gguf": "target.gguf"})

    def test_suites_follow_the_category(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "devlab.json"
            for category, suite, valid in (("asr", "asr", True), ("llm", "text", True),
                                           ("llm", "asr", False), ("asr", "text", False)):
                path.write_text(json.dumps({"schema": cards.SCHEMA, "models": [
                    {"id": "m", "category": category, "suites": [suite], "benchmarks": "b"}]}),
                    encoding="utf-8")
                if valid:
                    self.assertIn("m", cards.load_cards(path))
                else:
                    with self.assertRaises(ValueError):
                        cards.load_cards(path)


class FreshnessTest(unittest.TestCase):
    def test_fresh_stale_missing_and_revision(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "artifact.json"
            base = {
                "artifactType": "model-bench-table", "measuredOn": "2026-12-27",
                "source": {"revision": "abc"}, "rows": {},
            }
            path.write_text(json.dumps(base), encoding="utf-8")
            now = "2026-12-27T12:00:00+00:00"
            self.assertEqual(freshness.check_freshness(root, paths=[path], now=now,
                                                       revision="abc")["status"], PASSED)
            stale = dict(base, measuredOn="2026-11-01")
            path.write_text(json.dumps(stale), encoding="utf-8")
            self.assertEqual(freshness.check_freshness(root, paths=[path], now=now)["status"], FAILED)
            missing = dict(base)
            del missing["measuredOn"]
            path.write_text(json.dumps(missing), encoding="utf-8")
            self.assertEqual(freshness.check_freshness(root, paths=[path], now=now)["status"], INCONCLUSIVE)
            path.write_text(json.dumps(base), encoding="utf-8")
            self.assertEqual(freshness.check_freshness(root, paths=[path], now=now,
                                                       revision="different")["status"], FAILED)


class OracleTest(unittest.TestCase):
    def test_independent_gguf_linear_and_logits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tiny.gguf"
            write_gguf(path)
            with GGUFReference(path) as reference:
                tensor = reference.tensor("output.weight")
                self.assertEqual(tensor.shape, (2, 3))
                logits = reference.logits([[1, 0, 0]])
                self.assertEqual(logits.tolist(), [[1.0, 4.0]])
            self.assertEqual(compare_logits(logits, logits)["status"], PASSED)
            changed = compare_logits(logits, [[100, -100]])
            self.assertEqual(changed["status"], FAILED)
            self.assertFalse(changed["metrics"]["same_top1"])
            nonfinite = compare_logits(logits, [[float("nan"), 4]])
            self.assertEqual(nonfinite["status"], FAILED)

    def test_unsupported_tensor_is_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "unsupported.gguf"
            write_gguf(path, tensor_type=39)
            with GGUFReference(path) as reference:
                with self.assertRaises(ValueError):
                    reference.tensor("output.weight")

    def test_each_logit_row_is_compared_independently(self) -> None:
        reference = [[1, 0, 0], [0, 1, 0]]
        same = compare_logits(reference, reference)
        self.assertEqual(same["status"], PASSED)
        self.assertEqual(same["row_count"], 2)
        changed = compare_logits(reference, [[1, 0, 0], [100, -100, 0]])
        self.assertEqual(changed["status"], FAILED)
        self.assertEqual(changed["failing_rows"], [1])
        self.assertFalse(changed["metrics"]["same_top1"])
        self.assertTrue(changed["rows"][0]["same_top1"])
        self.assertFalse(changed["rows"][1]["same_top1"])
        self.assertEqual(compare_logits(1, 1)["status"], FAILED)


class MutationTest(unittest.TestCase):
    def test_original_passes_and_mutant_is_killed(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "tools").mkdir()
            (repo / "tests").mkdir()
            (repo / "tools" / "demo.py").write_text("def value():\n    return 1\n", encoding="utf-8")
            (repo / "tests" / "test_demo.py").write_text(
                "from demo import value\n"
                "def test_value():\n    assert value() == 1\n", encoding="utf-8",
            )
            # unittest discovery does not collect a bare function; use a tiny
            # executable test command that works on every Python version.
            command = [sys.executable, "-c",
                       "from demo import value; assert value() == 1"]
            result = mutation.run_mutation(
                repo, "tools/demo.py", "return 1", "return 2", command, timeout=30,
            )
            self.assertEqual(result["status"], PASSED, result)
            self.assertEqual(result["original"]["returncode"], 0)
            self.assertNotEqual(result["mutant"]["returncode"], 0)

    def test_original_timeout_is_inconclusive(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            repo = Path(directory)
            (repo / "tools").mkdir()
            (repo / "tools" / "demo.py").write_text("def value():\n    return 1\n", encoding="utf-8")
            result = mutation.run_mutation(
                repo, "tools/demo.py", "return 1", "return 2",
                [sys.executable, "-c", "import time; time.sleep(2)"], timeout=0.05,
            )
            self.assertEqual(result["status"], INCONCLUSIVE, result)
            self.assertTrue(result["original"]["timeout"])


class ReleaseTest(unittest.TestCase):
    def test_release_json_svg_and_stale_exclusion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "docs" / "models" / "demo" / "artifacts"
            artifacts.mkdir(parents=True)
            artifact = {
                "artifactType": "model-bench-table", "table": "single-ar",
                "target": "mbufo", "mode": None, "measuredOn": "2026-12-27",
                "source": {"revision": "abc"}, "rows": {"0": {"pp": 12.5}},
            }
            (artifacts / "single-ar-mbufo.json").write_text(json.dumps(artifact), encoding="utf-8")
            config = BenchConfig(model="demo", root=root, data={"category": "llm"})
            output = root / "release"
            report = write_release(config, output, now="2026-12-27T12:00:00+00:00",
                                   revision="abc")
            self.assertEqual(report["status"], PASSED)
            self.assertTrue((output / "release-benchmarks.json").is_file())
            self.assertEqual(len(report["charts"]), 1)
            self.assertTrue((output / report["charts"][0]).read_text().startswith("<svg"))
            stale = dict(artifact, measuredOn="2026-01-01")
            (artifacts / "single-ar-mbufo.json").write_text(json.dumps(stale), encoding="utf-8")
            stale_output = root / "release-stale"
            stale_report = write_release(config, stale_output, now="2026-12-27T12:00:00+00:00")
            self.assertEqual(stale_report["status"], FAILED)
            self.assertEqual(stale_report["charts"], [])

    def test_release_never_hides_a_stale_row_and_preflights_collisions(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = root / "docs" / "models" / "demo" / "artifacts"
            artifacts.mkdir(parents=True)
            config = BenchConfig(model="demo", root=root, data={"category": "llm"})

            def artifact(table: str, measured: str) -> dict:
                return {
                    "artifactType": "model-bench-table", "table": table,
                    "target": "mbufo", "mode": None, "measuredOn": measured,
                    "source": {"revision": "abc"}, "rows": {"0": {"pp": 12.5}},
                }

            (artifacts / "a.json").write_text(json.dumps(artifact("a", "2026-12-27")), encoding="utf-8")
            (artifacts / "b.json").write_text(json.dumps(artifact("b", "2026-01-01")), encoding="utf-8")
            mixed = write_release(config, root / "mixed", now="2026-12-27T12:00:00+00:00")
            self.assertEqual(mixed["status"], FAILED)
            self.assertEqual(len(mixed["charts"]), 1)
            self.assertEqual(mixed["artifacts"][0]["freshness"], PASSED)
            self.assertEqual(mixed["artifacts"][1]["freshness"], FAILED)

            # The second chart already exists.  The first chart must not be
            # written before the overwrite refusal is discovered.
            (artifacts / "b.json").write_text(json.dumps(artifact("b", "2026-12-27")), encoding="utf-8")
            collision = root / "collision"
            collision.mkdir()
            (collision / "b-mbufo-default.svg").write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                write_release(config, collision, now="2026-12-27T12:00:00+00:00")
            self.assertFalse((collision / "a-mbufo-default.svg").exists())
            self.assertEqual((collision / "b-mbufo-default.svg").read_text(encoding="utf-8"), "keep")

            stale_only = root / "stale-only"
            (artifacts / "a.json").write_text(json.dumps(artifact("a", "2026-01-01")), encoding="utf-8")
            (artifacts / "b.json").unlink()
            allowed = write_release(config, stale_only, now="2026-12-27T12:00:00+00:00",
                                    allow_stale=True)
            self.assertEqual(allowed["status"], FAILED)
            self.assertEqual(len(allowed["charts"]), 1)


if __name__ == "__main__":
    unittest.main()
