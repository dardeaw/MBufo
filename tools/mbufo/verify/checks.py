"""Modular live-server verification gates for MBufo."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import random
import re
import struct
import time
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from mbufo import control_tokens
from mbufo.quality.verdict import FAILED, INCONCLUSIVE, PASSED, combine

from .client import (
    LiveClient,
    ServerError,
    extract_cached_tokens,
    extract_draft_counts,
)

ALL_SUITES = ("discovery", "text", "tools", "cache", "vision", "draft", "admin")

LEAK_PATTERNS = (
    "<image|>",
    "<|image>",
    "<|image|>",
    "<audio|>",
    "<|message_model|>",
    "<|message_user|>",
    "<|message_system|>",
    "<|message_tool|>",
    "<|content_thinking|>",
    "<|content_text|>",
    "<|content_invoke_tool_json|>",
    "<|content_model_end_sampling|>",
    "<|content_xml|>",
    "<|end_message|>",
    "<|tool_call>",
    "<tool_call|>",
    "<tool_call>",
    "</tool_call>",
    "<tool_call:opensource>",
    "</tool_call:opensource>",
    "<tool_calls:opensource>",
    "</tool_calls:opensource>",
    "<｜DSML｜",
    "<atem:",
    control_tokens.kEndOfText,
    control_tokens.kImStart,
    control_tokens.kImEnd,
    control_tokens.kVisionStart,
    control_tokens.kVisionEnd,
)

GARBLED_PATTERNS = (
    "appears garbled",
    "might have been a bit garbled",
    "mix of random words",
    "random characters",
    "cannot understand your message",
)

WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "unit": {"type": "string", "enum": ["C", "F"]},
            },
            "required": ["city", "unit"],
        },
    },
}

READ_TOOL = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read a text file and return its contents.",
        "parameters": {
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    },
}


# Reasoning models think before they answer; a budget the thought alone can use
# up reports an empty reply that says nothing about the engine.
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TIMEOUT_S = 900


class GateFailure(AssertionError):
    """Raised when a verification gate fails an invariant."""


@dataclass
class GateResult:
    """Outcome of a single verification check."""

    suite: str
    name: str
    status: str  # PASS | FAIL | SKIP | BUDGET (the last two are inconclusive)
    elapsed_s: float
    detail: str
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class GateReport:
    """Full live-gate verification report for one served model."""

    url: str
    model: str
    results: list[GateResult] = field(default_factory=list)
    draft_tokens: int = 0
    draft_tokens_accepted: int = 0
    speculative_mode: str = "unknown"
    supports_images: bool | None = None
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout_s: int = DEFAULT_TIMEOUT_S

    @property
    def status(self) -> str:
        """Three-state verdict; no evidence and skipped checks are inconclusive."""
        return combine({
            "PASS": PASSED,
            "FAIL": FAILED,
            "SKIP": INCONCLUSIVE,
            "BUDGET": INCONCLUSIVE,
        }.get(result.status, INCONCLUSIVE) for result in self.results)

    @property
    def passed(self) -> bool:
        # Backwards-compatible boolean, but only a positive three-state pass
        # counts.  A SKIP can no longer hide missing verification evidence.
        return self.status == PASSED

    def to_dict(self) -> dict[str, Any]:
        return {
            "url": self.url,
            "model": self.model,
            "status": self.status,
            "verdict": self.status,
            "passed": self.passed,
            "budget": {"max_tokens": self.max_tokens, "timeout_s": self.timeout_s},
            "speculative_mode": self.speculative_mode,
            "supports_images": self.supports_images,
            "draft_tokens": self.draft_tokens,
            "draft_tokens_accepted": self.draft_tokens_accepted,
            "results": [
                {
                    "suite": r.suite,
                    "name": r.name,
                    "status": r.status,
                    "elapsed_s": round(r.elapsed_s, 3),
                    "detail": r.detail,
                    "metrics": r.metrics,
                }
                for r in self.results
            ],
        }


def compute_repetition_ratio(text: str, n: int = 4) -> tuple[float, int]:
    """Compute n-gram repetition ratio (0.0..1.0) and total n-gram count across word/CJK tokens."""
    units = re.findall(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]", text)
    if len(units) < n:
        return 0.0, 0
    grams = [tuple(units[i : i + n]) for i in range(len(units) - n + 1)]
    total = len(grams)
    return (total - len(set(grams))) / total, total


def find_text_defect(text: str) -> str | None:
    """Return a defect description if text leaks control tags, repeats excessively, or garbles."""
    if not text:
        return None
    for pat in LEAK_PATTERNS:
        if pat in text:
            return f"leaked control tag {pat!r}"
    low = text.lower()
    for pat in GARBLED_PATTERNS:
        if pat in low:
            return f"garbled refusal pattern {pat!r}"
    if "\ufffd" in text:
        return "contains U+FFFD replacement character"
    if re.search(r"[\ue000-\uf8ff]", text):
        return f"contains private-use garbage in {text[:60]!r}"
    if re.search(r"[\U00010000-\U0010ffff]", text.strip()[:8]):
        return f"starts with stray supplementary token garbage {text[:40]!r}"
    if re.search(r"([A-Za-z0-9\u4e00-\u9fff][^,\n]{1,24}?)\1{4,}", text):
        return f"excessive consecutive phrase repetition in {text[:60]!r}"
    rep_ratio, total_grams = compute_repetition_ratio(text)
    if total_grams >= 20 and rep_ratio > 0.45:
        return f"high 4-gram repetition ratio={rep_ratio:.2f} (total_4grams={total_grams})"
    return None


def assert_clean_text(text: str, what: str, allow_empty: bool = False) -> None:
    """Assert text is non-empty (unless allowed), readable, and free of leaks/garble."""
    if not text.strip():
        if allow_empty:
            return
        raise GateFailure(f"{what} is empty")
    defect = find_text_defect(text)
    if defect:
        raise GateFailure(f"{what}: {defect}")
    if not re.search(r"[A-Za-z0-9\u4e00-\u9fff]", text):
        raise GateFailure(f"{what} has no readable characters: {text[:80]!r}")


def make_split_png_b64(width: int = 128, height: int = 128) -> str:
    """Build a crisp left-red / right-blue RGB PNG as a base64 string (stdlib only)."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + kind
            + data
            + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
        )

    half = width // 2
    row = b"\x00" + (b"\xff\x00\x00" * half) + (b"\x00\x00\xff" * (width - half))
    raw = zlib.compress(row * height)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", raw)
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(png).decode("ascii")


# The cache checks need long prompts, not hard ones. Without this line a thinking
# model spends thousands of tokens looking for meaning in the random words.
FILLER_NOTE = "The words below are random filler with no meaning. Do not analyse them.\n"


def _words(count: int, seed: int) -> str:
    rng = random.Random(seed)
    vocab = (
        "alpha bravo charlie delta echo foxtrot golf "
        "hotel india juliet kilo lima mike"
    ).split()
    return " ".join(f"{rng.choice(vocab)}{rng.randint(0, 99)}" for _ in range(count))


def _check_weather_call(call: dict[str, Any]) -> dict[str, Any]:
    fn = call.get("function") or {}
    name = fn.get("name", "")
    if name != "get_weather":
        raise GateFailure(f"expected tool 'get_weather', got {name!r}")
    raw_args = fn.get("arguments", "")
    try:
        args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
    except ValueError as exc:
        raise GateFailure(f"invalid tool JSON arguments {raw_args!r}: {exc}") from exc
    if not isinstance(args, dict):
        raise GateFailure(f"tool arguments must be JSON object, got {type(args).__name__}")
    city = str(args.get("city", ""))
    unit = str(args.get("unit", ""))
    if "taipei" not in city.lower():
        raise GateFailure(f"expected city Taipei, got {args!r}")
    if unit != "C":
        raise GateFailure(f"expected unit 'C', got {args!r}")
    return args


class _BudgetWatch:
    """Notes whether the latest reply spent the whole budget without answering."""

    def __init__(self, client: LiveClient, budget: int) -> None:
        self._client = client
        self._budget = budget
        self.exhausted = False

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)

    def chat(self, payload: dict[str, Any], *args: Any, **kwargs: Any) -> dict[str, Any]:
        response = self._client.chat(payload, *args, **kwargs)
        choice = (response.get("choices") or [{}])[0]
        message = choice.get("message") or {}
        self._note(payload, choice.get("finish_reason"), message.get("content"),
                   message.get("tool_calls"), message.get("reasoning_content"))
        return response

    def chat_stream(self, payload: dict[str, Any], *args: Any, **kwargs: Any) -> Any:
        stream = self._client.chat_stream(payload, *args, **kwargs)
        self._note(payload, stream.finish_reason, stream.content,
                   stream.tool_calls, stream.reasoning)
        return stream

    def _note(self, payload: dict[str, Any], finish: Any, content: Any,
              calls: Any, reasoning: Any) -> None:
        # A check that sets its own small budget is testing the limit itself,
        # and a looping thought is a defect however the reply ended.
        self.exhausted = (
            payload.get("max_tokens") == self._budget
            and finish == "length"
            and not (content or "").strip()
            and not calls
            and find_text_defect(reasoning or "") is None
        )


class _Runner:
    def __init__(
        self,
        client: LiveClient,
        model: str,
        report: GateReport,
        expect_speculative: str = "auto",
        expect_vision: str = "auto",
        max_tokens: int = DEFAULT_MAX_TOKENS,
        cache_words: int = 1450,
        max_recompute_ratio: float = 0.25,
        server_log: Path | None = None,
        min_device_free_mib: int | None = None,
        max_rss_mib: int | None = None,
    ) -> None:
        self.client = _BudgetWatch(client, max_tokens)
        self.model = model
        self.report = report
        self.expect_speculative = expect_speculative
        self.expect_vision = expect_vision
        self.max_tokens = max_tokens
        self.cache_words = cache_words
        self.max_recompute_ratio = max_recompute_ratio
        self.server_log = server_log
        self.min_device_free_mib = min_device_free_mib
        self.max_rss_mib = max_rss_mib
        self.admin_snapshot: dict[str, Any] | None = None

    def _track_usage(self, usage: dict[str, Any] | None) -> None:
        p, a = extract_draft_counts(usage)
        self.report.draft_tokens += p
        self.report.draft_tokens_accepted += a

    def _run_case(self, suite: str, name: str, fn: Callable[[], tuple[str, dict[str, Any]] | str]) -> None:
        t0 = time.monotonic()
        self.client.exhausted = False
        try:
            out = fn()
            if isinstance(out, tuple):
                detail, metrics = out
            else:
                detail, metrics = out, {}
            self.report.results.append(
                GateResult(suite, name, "PASS", time.monotonic() - t0, detail, metrics)
            )
        except _SkipCase as skip:
            self.report.results.append(
                GateResult(suite, name, "SKIP", time.monotonic() - t0, str(skip))
            )
        except Exception as exc:
            status, detail = "FAIL", str(exc)
            if self.client.exhausted:
                status = "BUDGET"
                detail = (f"output budget of {self.max_tokens} tokens spent before "
                          f"any answer; rerun with a larger --max-tokens ({detail})")
            self.report.results.append(
                GateResult(suite, name, status, time.monotonic() - t0, detail)
            )

    def run_discovery(self) -> None:
        def _probe() -> tuple[str, dict[str, Any]]:
            h = self.client.health()
            if h.get("status") != "ok":
                raise GateFailure(f"/health unexpected: {h!r}")
            listing = self.client.models()
            entries = [m for m in listing.get("data", []) if m.get("id") == self.model]
            if not entries:
                raise GateFailure(f"model {self.model!r} missing from /v1/models")
            entry = entries[0]
            modalities = (entry.get("architecture") or {}).get("input_modalities") or ["text"]
            self.report.supports_images = "image" in modalities

            admin = self.client.admin_models()
            self.admin_snapshot = admin
            spec_mode = "unknown"
            kv = "unknown"
            ctx = entry.get("context_length")
            if admin is not None:
                rows = [m for m in admin.get("models", []) if m.get("id") == self.model]
                if rows:
                    row = rows[0]
                    spec_mode = str(row.get("speculative_mode") or "off")
                    kv = str(row.get("kv_cache_quant") or "unknown")
                    ctx = row.get("context_length", ctx)
                    if "supports_images" in row:
                        self.report.supports_images = bool(row["supports_images"])
            self.report.speculative_mode = spec_mode
            if (
                self.expect_speculative != "auto"
                and spec_mode != "unknown"
                and spec_mode != self.expect_speculative
            ):
                raise GateFailure(
                    f"expected speculative_mode={self.expect_speculative!r}, "
                    f"loaded {spec_mode!r}"
                )
            return (
                f"ctx={ctx} kv={kv} spec={spec_mode} modalities={modalities}",
                {
                    "context_length": ctx,
                    "kv_cache_quant": kv,
                    "speculative_mode": spec_mode,
                    "input_modalities": modalities,
                },
            )

        self._run_case("discovery", "health_and_metadata", _probe)

    def run_text(self) -> None:
        def _nonstream() -> str:
            resp = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Compute 1234 + 5678. Reply with just the number.",
                        }
                    ],
                }
            )
            self._track_usage(resp.get("usage"))
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            assert_clean_text(reasoning, "nonstream reasoning", allow_empty=True)
            assert_clean_text(content, "nonstream content")
            if "6912" not in content:
                raise GateFailure(f"expected 6912 in {content!r}")
            return f"finish={choice.get('finish_reason')}"

        def _stream(temp: float, prompt: str, label: str) -> str:
            st = self.client.chat_stream(
                {
                    "model": self.model,
                    "temperature": temp,
                    "top_p": 0.95 if temp > 0 else 1.0,
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                }
            )
            self._track_usage(st.usage)
            assert_clean_text(st.reasoning, f"{label} reasoning", allow_empty=True)
            assert_clean_text(st.content, f"{label} content")
            if st.finish_reason != "stop":
                raise GateFailure(f"expected finish=stop, got {st.finish_reason!r}")
            return f"finish={st.finish_reason} tokens={st.usage.get('completion_tokens')}"

        def _stop() -> str:
            resp = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "stop": ["5"],
                    "messages": [
                        {
                            "role": "user",
                            "content": "Count from 1 to 9 separated by spaces, nothing else.",
                        }
                    ],
                }
            )
            self._track_usage(resp.get("usage"))
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            assert_clean_text(msg.get("reasoning_content") or "", "stop reasoning", allow_empty=True)
            assert_clean_text(content, "stop content", allow_empty=True)
            if "5" in content:
                raise GateFailure(f"stop sequence '5' leaked into content: {content!r}")
            if choice.get("finish_reason") != "stop":
                raise GateFailure(f"expected finish=stop, got {choice.get('finish_reason')!r}")
            return "stop sequence honoured"

        def _max_tokens() -> str:
            st = self.client.chat_stream(
                {
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": 8,
                    "messages": [
                        {
                            "role": "user",
                            "content": "Write a long story about a lighthouse keeper.",
                        }
                    ],
                }
            )
            self._track_usage(st.usage)
            assert_clean_text(st.reasoning, "max_tokens reasoning", allow_empty=True)
            assert_clean_text(st.content, "max_tokens content", allow_empty=True)
            comp = (st.usage or {}).get("completion_tokens", 0)
            if st.finish_reason != "length" or comp > 8:
                raise GateFailure(
                    f"expected finish=length and completion_tokens<=8, got finish={st.finish_reason!r} comp={comp}"
                )
            return f"finish=length completion_tokens={comp}"

        def _exact_contains(prompt: str, expected_parts: tuple[str, ...], label: str) -> str:
            resp = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "user", "content": prompt}],
                }
            )
            self._track_usage(resp.get("usage"))
            choice = resp["choices"][0]
            msg = choice["message"]
            content = msg.get("content") or ""
            reasoning = msg.get("reasoning_content") or ""
            assert_clean_text(reasoning, f"{label} reasoning", allow_empty=True)
            assert_clean_text(content, f"{label} content")
            if choice.get("finish_reason") != "stop":
                raise GateFailure(f"{label} expected finish=stop, got {choice.get('finish_reason')!r}")
            missing = [p for p in expected_parts if p not in content]
            if missing:
                raise GateFailure(f"{label} missing expected {missing!r} in {content!r}")
            rep, grams = compute_repetition_ratio(content)
            return f"finish=stop matched={len(expected_parts)}/{len(expected_parts)} rep={rep:.2f} (n={grams})"

        self._run_case("text", "chat_nonstream_greedy", _nonstream)
        self._run_case(
            "text",
            "chat_zh_fact",
            lambda: _exact_contains(
                "請用繁體中文簡短回答：一年有哪四個季節？請包含「春夏秋冬」四個字。",
                ("春", "夏", "秋", "冬"),
                "zh_fact",
            ),
        )
        self._run_case(
            "text",
            "chat_code_trace",
            lambda: _exact_contains(
                "What does this Python snippet print? Reply with just the output.\n"
                "```python\ns = \"abc-xyz\"\nprint(s.upper())\n```",
                ("ABC-XYZ",),
                "code_trace",
            ),
        )
        self._run_case(
            "text",
            "chat_code_write",
            lambda: _exact_contains(
                "Write a minimal Python function named `is_even(n)` that returns True if n is even and False otherwise.",
                ("def is_even", "return"),
                "code_write",
            ),
        )
        self._run_case(
            "text",
            "chat_stream_greedy",
            lambda: _stream(0.0, "Say hello in five words.", "stream_greedy"),
        )
        self._run_case(
            "text",
            "chat_stream_sampled",
            lambda: _stream(0.4, "Name three colours, comma separated.", "stream_sampled"),
        )
        self._run_case("text", "stop_sequence", _stop)
        self._run_case("text", "max_tokens", _max_tokens)

    def run_tools(self) -> None:
        weather_msgs = [
            {
                "role": "system",
                "content": "You have tools. Call get_weather when asked about weather.",
            },
            {
                "role": "user",
                "content": "What is the weather in Taipei right now? Use Celsius.",
            },
        ]
        captured_call: dict[str, Any] = {}

        def _noop() -> str:
            resp = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "tools": [WEATHER_TOOL],
                    "tool_choice": "none",
                    "messages": [
                        {
                            "role": "user",
                            "content": "Check the weather in Taipei or explain you cannot check right now.",
                        }
                    ],
                }
            )
            self._track_usage(resp.get("usage"))
            choice = resp["choices"][0]
            msg = choice["message"]
            tcs = msg.get("tool_calls") or []
            if tcs or choice.get("finish_reason") == "tool_calls":
                raise GateFailure(f"tool_choice=none emitted tool call: {tcs!r}")
            assert_clean_text(msg.get("reasoning_content") or "", "tools_noop reasoning", allow_empty=True)
            assert_clean_text(msg.get("content") or "", "tools_noop content")
            return "tool_choice=none suppressed calls"

        def _tool_stream(temp: float, label: str) -> str:
            st = self.client.chat_stream(
                {
                    "model": self.model,
                    "temperature": temp,
                    "max_tokens": self.max_tokens,
                    "tools": [WEATHER_TOOL],
                    "tool_choice": "auto",
                    "messages": weather_msgs,
                }
            )
            self._track_usage(st.usage)
            assert_clean_text(st.reasoning, f"{label} reasoning", allow_empty=True)
            assert_clean_text(st.content, f"{label} content", allow_empty=True)
            if st.reasoning.rstrip().endswith("get_weather"):
                raise GateFailure("tool name leaked into reasoning_content")
            if st.finish_reason != "tool_calls" or len(st.tool_calls) != 1:
                raise GateFailure(
                    f"expected 1 tool_call & finish=tool_calls, got n={len(st.tool_calls)} finish={st.finish_reason!r} content={st.content[:120]!r}"
                )
            args = _check_weather_call(st.tool_calls[0])
            captured_call["call"] = st.tool_calls[0]
            return f"args={json.dumps(args)}"

        def _roundtrip() -> str:
            call = captured_call.get("call") or {
                "id": "call_gate_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": '{"city":"Taipei","unit":"C"}',
                },
            }
            msgs = weather_msgs + [
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or "call_gate_1",
                    "name": "get_weather",
                    "content": json.dumps(
                        {"city": "Taipei", "temperature_c": 24, "condition": "sunny"}
                    ),
                },
            ]
            st = self.client.chat_stream(
                {
                    "model": self.model,
                    "temperature": 0,
                    "max_tokens": self.max_tokens,
                    "tools": [WEATHER_TOOL],
                    "messages": msgs,
                }
            )
            self._track_usage(st.usage)
            assert_clean_text(st.reasoning, "roundtrip reasoning", allow_empty=True)
            assert_clean_text(st.content, "roundtrip content")
            if st.finish_reason != "stop":
                raise GateFailure(f"roundtrip finish_reason={st.finish_reason!r}")
            if "24" not in st.content:
                raise GateFailure(f"expected '24' in roundtrip reply: {st.content!r}")
            return "tool result round-trip ok"

        self._run_case("tools", "tools_noop", _noop)
        self._run_case(
            "tools", "tool_stream_greedy", lambda: _tool_stream(0.0, "tool_stream_greedy")
        )
        self._run_case(
            "tools", "tool_stream_sampled", lambda: _tool_stream(0.4, "tool_stream_sampled")
        )
        self._run_case("tools", "tool_roundtrip", _roundtrip)

    def run_cache(self) -> None:
        def _prefix_reuse() -> tuple[str, dict[str, Any]]:
            salt = str(int(time.time()))
            prefix = (
                f"Reference notes {salt}.\n"
                + FILLER_NOTE
                + _words(self.cache_words, 17)
                + "\nEnd of filler."
            )
            q_a = prefix + "\nQuestion: reply with OK and the reference number."
            q_b = prefix + "\nQuestion: what reference number appeared at the top? Reply briefly."
            q_c = prefix + "\nQuestion: repeat only the reference number you read above."

            # Only C has to finish its answer. A, its repeat and B measure prefix
            # reuse; letting a thinking model finish them took most of the gate.
            # Low effort for all four: at the default effort some models copy the
            # whole filler into their reasoning before answering C. It must match
            # across requests because templates render it ahead of the prefix.
            probe_tokens = min(256, self.max_tokens)

            def _text(reply: dict[str, Any]) -> tuple[str, str]:
                message = reply["choices"][0]["message"]
                return (
                    (message.get("reasoning_content") or "").strip(),
                    (message.get("content") or "").strip(),
                )

            r1 = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": probe_tokens,
                    "messages": [{"role": "user", "content": q_a}],
                }
            )
            self._track_usage(r1.get("usage"))
            u1 = r1.get("usage") or {}
            p1 = int(u1.get("prompt_tokens") or 0)
            c1 = (r1["choices"][0]["message"].get("content") or "").strip()
            assert_clean_text(c1, "cache A cold", allow_empty=True)

            r2 = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": probe_tokens,
                    "messages": [{"role": "user", "content": q_a}],
                }
            )
            self._track_usage(r2.get("usage"))
            u2 = r2.get("usage") or {}
            p2 = int(u2.get("prompt_tokens") or p1)
            cached2 = extract_cached_tokens(u2)
            c2 = (r2["choices"][0]["message"].get("content") or "").strip()
            assert_clean_text(c2, "cache A repeat", allow_empty=True)

            r3 = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": probe_tokens,
                    "messages": [{"role": "user", "content": q_b}],
                }
            )
            self._track_usage(r3.get("usage"))
            u3 = r3.get("usage") or {}
            cached3 = extract_cached_tokens(u3)
            c3 = (r3["choices"][0]["message"].get("content") or "").strip()
            assert_clean_text(c3, "cache B extend", allow_empty=True)

            r4 = self.client.chat(
                {
                    "model": self.model,
                    "temperature": 0,
                    "reasoning_effort": "low",
                    "max_tokens": self.max_tokens,
                    "messages": [{"role": "user", "content": q_c}],
                }
            )
            self._track_usage(r4.get("usage"))
            u4 = r4.get("usage") or {}
            cached4 = extract_cached_tokens(u4)
            c4 = (r4["choices"][0]["message"].get("content") or "").strip()
            assert_clean_text(c4, "cache C learned-branch")

            if p1 <= 0:
                raise GateFailure(f"invalid prompt_tokens={p1}")
            recomputed_repeat = max(0, p2 - cached2)
            repeat_ratio = recomputed_repeat / max(1, p2)
            if cached2 <= 0 or repeat_ratio >= self.max_recompute_ratio:
                raise GateFailure(
                    f"repeat prompt recompute ratio too high: recomputed={recomputed_repeat}/{p2} "
                    f"({repeat_ratio:.3f} >= {self.max_recompute_ratio:.3f}, cached={cached2})"
                )
            best_extend = max(cached3, cached4)
            recomputed_extend = max(0, p1 - best_extend)
            extend_ratio = recomputed_extend / p1
            if best_extend <= 0 or extend_ratio >= self.max_recompute_ratio:
                raise GateFailure(
                    f"extended prefix recompute ratio too high: recomputed={recomputed_extend}/{p1} "
                    f"({extend_ratio:.3f} >= {self.max_recompute_ratio:.3f}, cached3={cached3}, cached4={cached4})"
                )
            if _text(r1) != _text(r2):
                raise GateFailure(f"greedy repeat diverged: cold={_text(r1)!r} warm={_text(r2)!r}")
            if salt not in c4:
                raise GateFailure(f"cache C lost reference number {salt}: c4={c4!r}")
            return (
                f"prompt={p1} recomputed_repeat={recomputed_repeat}/{p2} ({repeat_ratio:.1%}) "
                f"recomputed_extend={recomputed_extend}/{p1} ({extend_ratio:.1%})",
                {
                    "prompt_tokens": p1,
                    "cached_repeat": cached2,
                    "recomputed_repeat": recomputed_repeat,
                    "recompute_repeat_ratio": repeat_ratio,
                    "cached_extend": best_extend,
                    "cached_extend_b": cached3,
                    "cached_extend_c": cached4,
                    "recomputed_extend": recomputed_extend,
                    "recompute_extend_ratio": extend_ratio,
                },
            )

        def _tool_loop_cache() -> tuple[str, dict[str, Any]]:
            big = _words(self.cache_words, 23)
            messages: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": (
                        "You are a coding agent. Call read_file once per turn for "
                        "parts/a.txt, parts/b.txt, then answer how many files you read.\n"
                        + FILLER_NOTE
                        + big
                    ),
                },
                {
                    "role": "user",
                    "content": "Read parts/a.txt then parts/b.txt one at a time, then reply with the count.",
                },
            ]
            prompts: list[int] = []
            cached: list[int] = []
            for turn in range(1, 6):
                st = self.client.chat_stream(
                    {
                        "model": self.model,
                        "temperature": 0,
                        "max_tokens": self.max_tokens,
                        "tools": [READ_TOOL],
                        "tool_choice": "auto",
                        "messages": messages,
                    }
                )
                self._track_usage(st.usage)
                assert_clean_text(st.reasoning, f"loop turn {turn} reasoning", allow_empty=True)
                prompts.append(int((st.usage or {}).get("prompt_tokens") or 0))
                cached.append(extract_cached_tokens(st.usage))
                if st.finish_reason != "tool_calls":
                    assert_clean_text(st.content, "loop final content")
                    break
                if not st.tool_calls:
                    raise GateFailure(f"turn {turn} finish=tool_calls with empty calls")
                call = st.tool_calls[0]
                messages.append(
                    {
                        "role": "assistant",
                        "content": st.content or None,
                        "tool_calls": [call],
                    }
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call["id"],
                        "content": FILLER_NOTE + big + "\n" + _words(40, turn),
                    }
                )
            if len(prompts) < 2:
                raise GateFailure(f"tool loop ended too early: prompts={prompts}")
            recomputed_turns: list[int] = []
            max_turn_ratio = 0.0
            for i in range(1, len(prompts)):
                prefix_len = prompts[i - 1]
                recomputed = max(0, prefix_len - cached[i])
                ratio = recomputed / max(1, prefix_len)
                recomputed_turns.append(recomputed)
                max_turn_ratio = max(max_turn_ratio, ratio)
                if prefix_len <= 0 or cached[i] <= 0 or ratio >= self.max_recompute_ratio:
                    raise GateFailure(
                        f"turn {i + 1} prefix recompute ratio too high: recomputed={recomputed}/{prefix_len} "
                        f"({ratio:.3f} >= {self.max_recompute_ratio:.3f}, cached={cached[i]})"
                    )
            return (
                f"turns={len(prompts)} prompts={prompts} cached={cached} max_recompute={max_turn_ratio:.1%}",
                {
                    "prompts": prompts,
                    "cached": cached,
                    "recomputed": recomputed_turns,
                    "max_recompute_ratio": max_turn_ratio,
                },
            )

        def _server_log_cache() -> str:
            if self.server_log is None:
                raise _SkipCase("no --server-log given")
            text = self.server_log.read_text(encoding="utf-8", errors="replace")
            if "reservation_mismatch" in text:
                raise GateFailure("server log contains reservation_mismatch")
            kv_eff = re.findall(r"\[kv-contract\][^\n]*effective=([a-z0-9_]+)", text)
            if kv_eff:
                return f"no reservation_mismatch; kv-contract effective={','.join(kv_eff)}"
            return "no reservation_mismatch in server log"

        self._run_case("cache", "prefix_reuse", _prefix_reuse)
        self._run_case("cache", "tool_loop_cache", _tool_loop_cache)
        if self.server_log is not None:
            self._run_case("cache", "server_log_cache_audit", _server_log_cache)

    def run_vision(self) -> None:
        def _vision() -> str:
            wants = self.expect_vision
            has_img = self.report.supports_images
            if has_img is None:
                listing = self.client.models()
                entries = [m for m in listing.get("data", []) if m.get("id") == self.model]
                if entries:
                    mods = (entries[0].get("architecture") or {}).get("input_modalities") or []
                    has_img = "image" in mods
                    self.report.supports_images = has_img
            if wants == "on" and has_img is False:
                raise GateFailure("model does not advertise image modality (--expect-vision on)")
            use_vision = (wants == "on") or (wants == "auto" and bool(has_img))

            b64 = make_split_png_b64()
            payload = {
                "model": self.model,
                "temperature": 0,
                "max_tokens": self.max_tokens,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                            {
                                "type": "text",
                                "text": (
                                    "What color is the left half and what color is the right half "
                                    "of this image? Answer briefly using color names."
                                ),
                            },
                        ],
                    }
                ],
            }
            if not use_vision:
                try:
                    self.client.chat(payload)
                except ServerError as exc:
                    if 400 <= exc.status < 500:
                        return f"text-only model rejected image cleanly (HTTP {exc.status})"
                    raise GateFailure(f"expected 4xx for text-only image request, got HTTP {exc.status}")
                raise GateFailure("text-only model accepted image request with HTTP 200")

            resp = self.client.chat(payload)
            self._track_usage(resp.get("usage"))
            msg = resp["choices"][0]["message"]
            content = msg.get("content") or ""
            assert_clean_text(msg.get("reasoning_content") or "", "vision reasoning", allow_empty=True)
            assert_clean_text(content, "vision content")
            low = content.lower()
            if "red" not in low or "blue" not in low:
                raise GateFailure(f"vision failed left-red/right-blue check: {content!r}")
            return f"recognized red+blue ({content.strip()[:80]!r})"

        self._run_case("vision", "image_color_split", _vision)

    def run_draft(self) -> None:
        def _draft_gate() -> tuple[str, dict[str, Any]]:
            mode = self.report.speculative_mode
            want = self.expect_speculative
            proposed = self.report.draft_tokens
            accepted = self.report.draft_tokens_accepted
            metrics = {
                "speculative_mode": mode,
                "draft_tokens": proposed,
                "draft_tokens_accepted": accepted,
            }
            if want == "off":
                if proposed > 0:
                    raise GateFailure(f"expected speculative=off, but executed {proposed} draft tokens")
                return "speculative=off verified (0 draft_tokens)", metrics
            if want != "auto":
                if proposed <= 0:
                    raise GateFailure(
                        f"expected speculative={want!r} to execute drafts, got draft_tokens=0"
                    )
                return f"mode={mode} draft_tokens={proposed} accepted={accepted}", metrics
            # auto mode
            if mode == "off":
                if proposed > 0:
                    raise GateFailure(f"loaded speculative_mode=off, yet draft_tokens={proposed}")
                return "loaded mode=off (0 draft_tokens)", metrics
            if mode == "unknown":
                if proposed > 0:
                    return f"draft_tokens={proposed} accepted={accepted} (no /admin/models)", metrics
                raise _SkipCase("speculative_mode unknown (/admin/models unavailable) and draft_tokens=0")
            if proposed <= 0:
                raise GateFailure(
                    f"loaded speculative_mode={mode!r}, but draft_tokens=0 (draft not actually running)"
                )
            return f"mode={mode} draft_tokens={proposed} accepted={accepted}", metrics

        self._run_case("draft", "speculative_execution", _draft_gate)

        def _concurrent_draft() -> tuple[str, dict[str, Any]]:
            mode = self.report.speculative_mode
            want = self.expect_speculative
            if want == "off" or (want == "auto" and mode in ("off", "unknown")):
                raise _SkipCase(f"speculative_mode={mode!r} (not active)")
            prompts = (
                "Write a concise technical explanation of how CPU branch prediction works, covering bimodal counters and global history tables.",
                "Write a concise technical explanation of how a B-tree index works, covering node structure, lookup, and node splits.",
            )
            # Reasoning models can spend hundreds of tokens before any content, so
            # use the configured budget like the other checks.
            max_tok = self.max_tokens

            def _one(prompt: str) -> dict[str, Any]:
                resp = self.client.chat(
                    {
                        "model": self.model,
                        "temperature": 0,
                        "max_tokens": max_tok,
                        "messages": [{"role": "user", "content": prompt}],
                    }
                )
                choice = resp["choices"][0]
                content = choice["message"].get("content") or ""
                reasoning = choice["message"].get("reasoning_content") or ""
                assert_clean_text(reasoning, "concurrent draft reasoning", allow_empty=True)
                assert_clean_text(content, "concurrent draft content")
                usage = resp.get("usage") or {}
                p, a = extract_draft_counts(usage)
                ct = int(usage.get("completion_tokens") or 0)
                return {"draft_tokens": p, "draft_accepted": a, "completion_tokens": ct}

            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                results = list(pool.map(_one, prompts))
            for r in results:
                self._track_usage(
                    {
                        "draft_tokens": r["draft_tokens"],
                        "draft_tokens_accepted": r["draft_accepted"],
                    }
                )
            metrics = {
                "lane0": results[0],
                "lane1": results[1],
            }
            for idx, r in enumerate(results):
                p = r["draft_tokens"]
                ct = r["completion_tokens"]
                min_expected = max(1, ct // 4)
                if p < min_expected:
                    raise GateFailure(
                        f"concurrent lane {idx} dropped speculative decoding: "
                        f"draft_tokens={p} < min {min_expected} (completion_tokens={ct})"
                    )
            return (
                f"C2 draft_tokens=({results[0]['draft_tokens']},{results[1]['draft_tokens']}) "
                f"accepted=({results[0]['draft_accepted']},{results[1]['draft_accepted']})",
                metrics,
            )

        self._run_case("draft", "concurrent_draft_execution", _concurrent_draft)

    def run_admin(self) -> None:
        def _admin() -> tuple[str, dict[str, Any]]:
            admin = self.admin_snapshot if self.admin_snapshot is not None else self.client.admin_models()
            if admin is None:
                raise _SkipCase("/admin/models not exposed (404)")
            loading = admin.get("loading") or {}
            if loading.get("active"):
                raise GateFailure(f"loading still active: {loading!r}")
            mem = admin.get("memory") or {}
            rss = mem.get("process_rss_mib")
            dev_free = mem.get("device_free_mib")
            if self.min_device_free_mib is not None and (dev_free or 0) < self.min_device_free_mib:
                raise GateFailure(
                    f"device_free_mib={dev_free} < min {self.min_device_free_mib}"
                )
            if self.max_rss_mib is not None and (rss or 0) > self.max_rss_mib:
                raise GateFailure(f"process_rss_mib={rss} > max {self.max_rss_mib}")
            return (
                f"rss={rss}MiB device_free={dev_free}MiB loaded={len(admin.get('models') or [])}",
                {"process_rss_mib": rss, "device_free_mib": dev_free},
            )

        self._run_case("admin", "memory_and_state", _admin)


class _SkipCase(Exception):
    """Internal signal for non-applicable optional checks."""


def run_live_gate(
    client: LiveClient,
    model: str,
    suites: tuple[str, ...] = ALL_SUITES,
    expect_speculative: str = "auto",
    expect_vision: str = "auto",
    max_tokens: int = DEFAULT_MAX_TOKENS,
    cache_words: int = 1450,
    max_recompute_ratio: float = 0.25,
    server_log: Path | None = None,
    min_device_free_mib: int | None = None,
    max_rss_mib: int | None = None,
) -> GateReport:
    """Run the selected verification suites against one served model."""
    report = GateReport(url=client.base_url, model=model, max_tokens=max_tokens,
                        timeout_s=getattr(client, "timeout", DEFAULT_TIMEOUT_S))
    runner = _Runner(
        client=client,
        model=model,
        report=report,
        expect_speculative=expect_speculative,
        expect_vision=expect_vision,
        max_tokens=max_tokens,
        cache_words=cache_words,
        max_recompute_ratio=max_recompute_ratio,
        server_log=server_log,
        min_device_free_mib=min_device_free_mib,
        max_rss_mib=max_rss_mib,
    )
    wanted = set(suites)
    if "discovery" in wanted:
        runner.run_discovery()
    if "text" in wanted:
        runner.run_text()
    if "tools" in wanted:
        runner.run_tools()
    if "cache" in wanted:
        runner.run_cache()
    if "vision" in wanted:
        runner.run_vision()
    if "draft" in wanted:
        runner.run_draft()
    if "admin" in wanted:
        runner.run_admin()
    return report
