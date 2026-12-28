"""Unit tests for tools/mbufo/verify golden-loop (no GPU weights, no servers)."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from mbufo.verify import loop  # noqa: E402
from mbufo.verify.cli import build_parser  # noqa: E402


class GoldenLoopTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.golden = self.root / "attention_golden.json"
        self.golden.write_text(
            json.dumps({"engines": [{"engine": "alpha"}, {"engine": "beta"}]}),
            encoding="utf-8",
        )
        self.models = self.root / "models"
        self.models.mkdir()

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def write_manifest(self, rows: list[dict]) -> Path:
        path = self.root / "manifest.json"
        path.write_text(json.dumps({"engines": rows}), encoding="utf-8")
        return path

    def parse(self, *args: str):
        return build_parser().parse_args(["--golden-loop", *args])

    def test_load_golden_engines(self) -> None:
        self.assertEqual(loop.load_golden_engines(self.golden), ["alpha", "beta"])

    def test_free_port_avoids_forbidden_ports(self) -> None:
        for _ in range(20):
            port = loop.free_port()
            self.assertGreater(port, 0)
            self.assertNotIn(port, loop.FORBIDDEN_PORTS)

    def test_discover_assets_prefers_first_shard_and_ignores_cache(self) -> None:
        engine_dir = self.models / "hy4-flash"
        (engine_dir / ".cache").mkdir(parents=True)
        (engine_dir / "model-00002-of-00002.gguf").write_bytes(b"2")
        (engine_dir / "model-00001-of-00002.gguf").write_bytes(b"1")
        (engine_dir / "mmproj-test.gguf").write_bytes(b"m")
        (engine_dir / "dflash-test.gguf").write_bytes(b"d")
        (engine_dir / ".cache" / "ignored.gguf").write_bytes(b"x")
        found = loop.discover_assets(self.models)
        assets = found["hy4-flash"]
        self.assertTrue(assets["model"].endswith("model-00001-of-00002.gguf"))
        self.assertTrue(assets["mmproj"].endswith("mmproj-test.gguf"))
        self.assertTrue(assets["draft_model"].endswith("dflash-test.gguf"))
        self.assertNotIn(".cache", assets["model"])

    def test_discover_assets_resolves_symlink(self) -> None:
        real = self.root / "real-models"
        (real / "alpha").mkdir(parents=True)
        (real / "alpha" / "alpha.gguf").write_bytes(b"a")
        link = self.root / "models-link"
        link.symlink_to(real, target_is_directory=True)
        found = loop.discover_assets(link)
        self.assertIn("alpha", found)
        self.assertTrue(found["alpha"]["model"].endswith("alpha.gguf"))

    def test_manifest_overrides_and_missing_engine_is_skipped(self) -> None:
        manifest = self.write_manifest([{"id": "alpha", "model": "/tmp/alpha.gguf", "sessions": 1}])
        specs = loop.specs_from_sources(self.golden, manifest, self.models)
        by_id = {spec.id: spec for spec in specs}
        self.assertEqual(by_id["alpha"].model, "/tmp/alpha.gguf")
        self.assertEqual(by_id["alpha"].sessions, 1)
        self.assertIsNone(by_id["beta"].model)
        self.assertIn("no model asset", by_id["beta"].reason)

    def test_serve_command_and_draft_requirement(self) -> None:
        spec = loop.EngineSpec(
            id="alpha",
            model="/tmp/alpha.gguf",
            mmproj="/tmp/mmproj.gguf",
            draft_model="/tmp/draft.gguf",
            speculative="dflash2",
            sessions=1,
            extra_serve_args=["--foo", "bar"],
        )
        cmd = loop.serve_command(spec, Path("/bin/mbufo"), 12345)
        self.assertEqual(cmd[:4], ["/bin/mbufo", "serve", "--host", "127.0.0.1"])
        self.assertIn("12345", cmd)
        self.assertEqual(cmd[cmd.index("--sessions") + 1], "1")
        self.assertIn("--dflash-model", cmd)
        self.assertIn("--mmproj", cmd)
        self.assertEqual(cmd[-2:], ["--foo", "bar"])
        self.assertNotIn("8741", cmd)
        self.assertNotIn("8742", cmd)
        bad = loop.EngineSpec(id="bad", model="/tmp/bad.gguf", speculative="mtp")
        with self.assertRaises(ValueError):
            loop.serve_command(bad, Path("/bin/mbufo"), 12345)

    def test_skipped_engine_writes_json_without_server(self) -> None:
        out = self.root / "out"
        out.mkdir()
        spec = loop.EngineSpec(id="beta", reason="no model asset")
        status = loop.run_engine(
            spec,
            binary=Path("/bin/false"),
            out_dir=out,
            suites=loop.ALL_SUITES,
            expect_vision="auto",
            max_tokens=16,
            cache_words=8,
            max_recompute_ratio=0.25,
            request_timeout=1,
            startup_timeout=1,
            min_device_free_mib=None,
            max_rss_mib=None,
        )
        self.assertEqual(status, "skipped")
        payload = json.loads((out / "beta.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["status"], "skipped")
        self.assertEqual(payload["verdict"], "inconclusive")
        self.assertFalse(payload["passed"])

    def test_cli_dry_run_and_overwrite_refusal(self) -> None:
        manifest = self.write_manifest([{"id": "beta", "reason": "test only"}])
        out = self.root / "cli-out"
        args = self.parse(
            "--golden", str(self.golden),
            "--engines-manifest", str(manifest),
            "--models-dir", str(self.models),
            "--only", "beta",
            "--out", str(out),
        )
        # A missing asset is retained as inconclusive, not a successful run.
        self.assertEqual(loop.run_from_args(args), 2)
        report = out / "beta.json"
        self.assertTrue(report.exists())
        before = report.read_text(encoding="utf-8")
        self.assertEqual(loop.run_from_args(args), 2)
        self.assertEqual(report.read_text(encoding="utf-8"), before)
        dry = self.parse(
            "--golden", str(self.golden),
            "--engines-manifest", str(manifest),
            "--models-dir", str(self.models),
            "--only", "beta",
            "--dry-run",
        )
        self.assertEqual(loop.run_from_args(dry), 0)


if __name__ == "__main__":
    unittest.main()
