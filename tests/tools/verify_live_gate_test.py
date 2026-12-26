"""Unit tests for tools/mbufo/verify (live gate checks without GPU weights)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from mbufo.verify.checks import (  # noqa: E402
    GateFailure,
    assert_clean_text,
    find_text_defect,
    make_split_png_b64,
    run_live_gate,
)
from mbufo.verify.client import ServerError, StreamResult, assemble_stream  # noqa: E402


class FakeClient:
    """In-memory mock client exercising every gate branch."""

    def __init__(
        self,
        *,
        speculative_mode: str = "mtp",
        supports_images: bool = True,
        draft_tokens: int = 12,
        cached_tokens: int = 1000,
        vision_reply: str = "Left half is red, right half is blue.",
        leak_text: str | None = None,
    ) -> None:
        self.base_url = "http://127.0.0.1:18741"
        self.speculative_mode = speculative_mode
        self.supports_images = supports_images
        self.draft_tokens = draft_tokens
        self.cached_tokens = cached_tokens
        self.vision_reply = vision_reply
        self.leak_text = leak_text
        self._cache_calls = 0

    def health(self) -> dict:
        return {"status": "ok"}

    def models(self) -> dict:
        mods = ["text", "image"] if self.supports_images else ["text"]
        return {
            "object": "list",
            "data": [
                {
                    "id": "demo-model",
                    "object": "model",
                    "context_length": 32768,
                    "architecture": {"input_modalities": mods},
                }
            ],
        }

    def admin_models(self) -> dict:
        return {
            "models": [
                {
                    "id": "demo-model",
                    "speculative_mode": self.speculative_mode,
                    "supports_images": self.supports_images,
                    "kv_cache_quant": "k8v4",
                    "context_length": 32768,
                }
            ],
            "memory": {"process_rss_mib": 1024, "device_free_mib": 90000},
            "loading": {"active": False},
        }

    def _usage(self, prompt_tokens: int = 1200, comp: int = 8, cached: int = 0) -> dict:
        return {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp,
            "cached_tokens": cached,
            "prompt_tokens_details": {"cached_tokens": cached},
            "draft_tokens": self.draft_tokens,
            "draft_tokens_accepted": self.draft_tokens // 2,
        }

    def chat(self, payload: dict) -> dict:
        msg_content = payload["messages"][0]["content"]
        if isinstance(msg_content, list):
            if not self.supports_images:
                raise ServerError(400, "model does not support images")
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": self.vision_reply, "reasoning_content": ""},
                    }
                ],
                "usage": self._usage(256, 12),
            }
        text = str(msg_content)
        if "1234 + 5678" in text:
            reply = self.leak_text or "6912"
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": reply}}],
                "usage": self._usage(32, 4),
            }
        if "Count from 1 to 9" in text:
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": "1 2 3 4"}}],
                "usage": self._usage(32, 4),
            }
        if payload.get("tool_choice") == "none":
            return {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": "Cannot check live weather right now."},
                    }
                ],
                "usage": self._usage(40, 8),
            }
        if "Reference notes " in text:
            self._cache_calls += 1
            salt = text.split("Reference notes ", 1)[1].split(".", 1)[0]
            cached = 0 if self._cache_calls == 1 else self.cached_tokens
            ans = f"OK {salt}" if "reply with OK" in text else f"Reference {salt}"
            return {
                "choices": [{"finish_reason": "stop", "message": {"content": ans}}],
                "usage": self._usage(1200, 6, cached=cached),
            }
        return {
            "choices": [{"finish_reason": "stop", "message": {"content": "ok"}}],
            "usage": self._usage(),
        }

    def chat_stream(self, payload: dict) -> StreamResult:
        msgs = payload["messages"]
        if payload.get("max_tokens") == 8:
            return StreamResult("Once upon a", "", [], "length", self._usage(20, 8), True)
        if payload.get("tools"):
            if any(m.get("role") == "tool" for m in msgs):
                last_tool = [m for m in msgs if m.get("role") == "tool"][-1]["content"]
                if "Taipei" in last_tool:
                    return StreamResult(
                        "Taipei is 24 C and sunny.", "", [], "stop", self._usage(90, 8, cached=50), True
                    )
                tool_turns = sum(1 for m in msgs if m.get("role") == "tool")
                if tool_turns >= 2:
                    return StreamResult(
                        "Read 2 files.", "", [], "stop", self._usage(2500, 5, cached=1200), True
                    )
                call = {
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"parts/b.txt"}'},
                }
                return StreamResult("", "", [call], "tool_calls", self._usage(1300, 6, cached=1100), True)
            user_text = str(msgs[-1]["content"])
            if "parts/a.txt" in user_text:
                call = {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": '{"path":"parts/a.txt"}'},
                }
                return StreamResult("", "", [call], "tool_calls", self._usage(80, 6, cached=0), True)
            call = {
                "id": "call_w",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": json.dumps({"city": "Taipei", "unit": "C"}),
                },
            }
            return StreamResult("", "", [call], "tool_calls", self._usage(60, 8), True)
        return StreamResult("Red, blue, green.", "", [], "stop", self._usage(20, 5), True)


class VerifyLiveGateTests(unittest.TestCase):
    def test_clean_text_catches_leaks_and_garble(self) -> None:
        self.assertIsNone(find_text_defect("All normal text 123."))
        self.assertIn("leaked control tag", find_text_defect("hi <|im_end|>"))
        self.assertIn("leaked control tag", find_text_defect("<｜DSML｜function_calls>"))
        self.assertIn("U+FFFD", find_text_defect("bad \ufffd char"))
        self.assertIn("private-use", find_text_defect("x \ue001 y"))
        with self.assertRaises(GateFailure):
            assert_clean_text("   ", "empty check")

    def test_assemble_stream_validates_frames(self) -> None:
        res = assemble_stream(
            [
                {"id": "1", "choices": [{"delta": {"role": "assistant", "content": "hi"}}]},
                {
                    "id": "1",
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {"index": 0, "id": "c1", "function": {"name": "f", "arguments": '{"a":'}}
                                ]
                            }
                        }
                    ],
                },
                {
                    "id": "1",
                    "choices": [
                        {
                            "delta": {"tool_calls": [{"index": 0, "function": {"arguments": "1}"}}]},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
                {"id": "1", "choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 2}},
                "[DONE]",
            ]
        )
        self.assertEqual(res.finish_reason, "tool_calls")
        self.assertEqual(res.tool_calls[0]["function"]["arguments"], '{"a":1}')

    def test_png_generator_produces_valid_png_header(self) -> None:
        import base64

        raw = base64.b64decode(make_split_png_b64())
        self.assertTrue(raw.startswith(b"\x89PNG\r\n\x1a\n"))

    def test_full_gate_passes_healthy_server(self) -> None:
        report = run_live_gate(FakeClient(), "demo-model")
        self.assertTrue(report.passed, [r for r in report.results if r.status == "FAIL"])

    def test_draft_gate_fails_when_speculative_loaded_but_zero_drafts(self) -> None:
        report = run_live_gate(FakeClient(speculative_mode="mtp", draft_tokens=0), "demo-model")
        self.assertFalse(report.passed)
        failed = [r for r in report.results if r.status == "FAIL"]
        self.assertEqual([r.suite for r in failed], ["draft"])

    def test_cache_gate_fails_when_no_reuse(self) -> None:
        report = run_live_gate(FakeClient(cached_tokens=0), "demo-model", suites=("discovery", "cache"))
        self.assertFalse(report.passed)
        self.assertTrue(any(r.suite == "cache" and r.status == "FAIL" for r in report.results))

    def test_text_only_vision_rejection_passes_on_4xx(self) -> None:
        report = run_live_gate(
            FakeClient(supports_images=False),
            "demo-model",
            suites=("discovery", "vision"),
        )
        self.assertTrue(report.passed)

    def test_leaked_tag_fails_text_gate(self) -> None:
        report = run_live_gate(
            FakeClient(leak_text="6912 <|message_model|>"),
            "demo-model",
            suites=("discovery", "text"),
        )
        self.assertFalse(report.passed)


if __name__ == "__main__":
    unittest.main()
