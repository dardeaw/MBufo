"""Offline tests for the reference comparison."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

from mbufo.quality import parity  # noqa: E402


def embedder(vector: list[float]):
    return lambda path, payload: {"data": [{"embedding": vector}]}


def reranker(scores: list[float]):
    return lambda path, payload: {"results": [
        {"index": i, "relevance_score": s} for i, s in enumerate(scores)]}


class ParityTest(unittest.TestCase):
    def test_metrics(self) -> None:
        self.assertAlmostEqual(parity.cosine([1.0, 0.0], [2.0, 0.0]), 1.0)
        self.assertAlmostEqual(parity.rank_correlation([3, 2, 1], [30, 20, 10]), 1.0)
        self.assertAlmostEqual(parity.rank_correlation([3, 2, 1], [1, 2, 3]), -1.0)
        self.assertEqual(parity.cer("Hello, World!", "hello world"), 0.0)
        self.assertEqual(parity.cer("台北", "臺北"), 0.5)

    def test_embedding_threshold_depends_on_basis(self) -> None:
        close = embedder([1.0, 0.07])
        same = parity.check_embeddings(close, embedder([1.0, 0.0]), "m", "r", "same")
        original = parity.check_embeddings(close, embedder([1.0, 0.0]), "m", "r", "original")
        self.assertEqual({row["status"] for row in same}, {"FAIL"})
        self.assertEqual({row["status"] for row in original}, {"PASS"})

    def test_a_broken_reply_is_a_failed_row(self) -> None:
        rows = parity.check_embeddings(embedder([0.0, 0.0]), embedder([1.0, 0.0]), "m", "r", "same")
        self.assertEqual(len(rows), len(parity.EMBED_SAMPLES))
        self.assertEqual({row["status"] for row in rows}, {"FAIL"})

    def test_rerank_needs_the_same_order(self) -> None:
        good = parity.check_rerank(reranker([5, 4, 3, 2, 1]), reranker([9, 8, 7, 6, 5]), "m", "r", "same")
        swapped = parity.check_rerank(reranker([4, 5, 3, 2, 1]), reranker([5, 4, 3, 2, 1]), "m", "r", "same")
        self.assertEqual({row["status"] for row in good}, {"PASS"})
        self.assertEqual({row["status"] for row in swapped}, {"FAIL"})

    def test_text_error_is_compared_with_the_reference(self) -> None:
        manifest = [{"file": "a.wav", "text": "abcdefghij"}]
        same_errors = parity.check_text("asr", manifest, lambda i: "abcdefghiX",
                                        lambda i: "abcdefghiY", "same")
        worse = parity.check_text("asr", manifest, lambda i: "abcdefghXX",
                                  lambda i: "abcdefghij", "same")
        self.assertEqual(same_errors[0]["status"], "PASS")
        self.assertEqual(worse[0]["status"], "FAIL")

    def test_sample_digest_covers_the_sample_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "m.json"
            (Path(directory) / "a.wav").write_bytes(b"one")
            manifest.write_text(json.dumps([{"file": "a.wav", "text": "x"}]))
            first = parity.sample_digest("asr", manifest)
            (Path(directory) / "a.wav").write_bytes(b"two")
            self.assertNotEqual(first, parity.sample_digest("asr", manifest))


if __name__ == "__main__":
    unittest.main()
