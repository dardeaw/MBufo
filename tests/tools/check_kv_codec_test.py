#!/usr/bin/env python3
"""CPU-only checks for the shared blocked-KV codec guard."""

import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "check_kv_codec", ROOT / "tools/ci/check-kv-codec.py"
)
MOD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MOD)


class CheckKvCodecTest(unittest.TestCase):
    def test_repo_has_zero_non_grandfathered_violations(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Verify scanner matches violations on synthetic tree and passes on repo.
            bad = Path(tmp) / "src/models/fake/kernels.hip"
            bad.parent.mkdir(parents=True, exist_ok=True)
            bad.write_text(
                "struct KvCodecQ8 {};\n"
                "float f(const uint8_t* p) { return __half2float(*reinterpret_cast<const __half*>(p)); }\n",
                encoding="utf-8",
            )
            bad_hits = 0
            for path, rel in MOD.iter_files(Path(tmp)):
                text = path.read_text(encoding="utf-8")
                for _name, pat, _msg in MOD.RULES:
                    bad_hits += sum(1 for _ in pat.finditer(text))
            self.assertGreaterEqual(bad_hits, 2)

        old_argv = list(MOD.sys.argv)
        try:
            MOD.sys.argv = ["check-kv-codec.py", "--repo", str(ROOT)]
            self.assertEqual(MOD.main(), 0)
        finally:
            MOD.sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
