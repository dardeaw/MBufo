"""Stdlib HTTP and SSE client for MBufo OpenAI-compatible and Admin endpoints."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any


class ServerError(RuntimeError):
    """HTTP or transport failure returned by an MBufo endpoint."""

    def __init__(self, status: int, message: str, body: Any = None) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.body = body


@dataclass
class StreamResult:
    """Assembled OpenAI-compatible streaming chat completion response."""

    content: str
    reasoning: str
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    usage: dict[str, Any] | None
    saw_done: bool


def extract_cached_tokens(usage: dict[str, Any] | None) -> int:
    """Return cached prompt token count across OpenAI/MBufo usage shapes."""
    if not usage:
        return 0
    details = usage.get("prompt_tokens_details") or usage.get("input_tokens_details") or {}
    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
        return int(details["cached_tokens"])
    val = usage.get("cached_tokens")
    return int(val) if isinstance(val, int) else 0


def extract_draft_counts(usage: dict[str, Any] | None) -> tuple[int, int]:
    """Return (draft_tokens, draft_tokens_accepted) from a usage object."""
    if not usage:
        return 0, 0
    proposed = usage.get("draft_tokens")
    accepted = usage.get("draft_tokens_accepted")
    return (
        int(proposed) if isinstance(proposed, int) else 0,
        int(accepted) if isinstance(accepted, int) else 0,
    )


def assemble_stream(frames: list[Any]) -> StreamResult:
    """Validate SSE frame sequence and assemble content, reasoning, calls, and usage."""
    if not frames or frames[-1] != "[DONE]":
        raise ValueError("SSE stream does not end with [DONE]")
    chunks = frames[:-1]
    if not chunks:
        raise ValueError("SSE stream has no JSON data frames")

    ids = {c.get("id") for c in chunks if isinstance(c, dict) and c.get("id") is not None}
    if len(ids) > 1:
        raise ValueError(f"chunk ids differ within one stream: {sorted(ids)!r}")

    first_choices = chunks[0].get("choices") or []
    if not first_choices:
        raise ValueError("first SSE chunk has no choices")
    first_delta = first_choices[0].get("delta") or {}
    if first_delta.get("role") != "assistant":
        raise ValueError(f"first SSE chunk lacks assistant role: {first_delta!r}")

    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    finishes: list[str] = []
    usage: dict[str, Any] | None = None

    for chunk in chunks:
        if "error" in chunk:
            raise ValueError(f"error frame inside SSE stream: {chunk['error']!r}")
        if chunk.get("usage"):
            usage = chunk["usage"]
            if chunk.get("choices"):
                raise ValueError("final usage frame must have empty choices")
            continue
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("reasoning_content"):
                reasoning_parts.append(delta["reasoning_content"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = calls.setdefault(
                    idx,
                    {
                        "id": None,
                        "type": tc.get("type") or "function",
                        "function": {"name": "", "arguments": ""},
                        "_named": 0,
                    },
                )
                if tc.get("id"):
                    if slot["id"] is not None and slot["id"] != tc["id"]:
                        raise ValueError(f"conflicting tool_call id for index {idx}")
                    slot["id"] = tc["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                    slot["_named"] += 1
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
            if choice.get("finish_reason"):
                finishes.append(choice["finish_reason"])

    if len(finishes) != 1:
        raise ValueError(f"expected exactly one finish_reason, got {finishes!r}")
    if usage is None:
        raise ValueError("missing final usage frame despite include_usage=true")

    ordered_calls: list[dict[str, Any]] = []
    for idx in sorted(calls):
        entry = calls[idx]
        if not entry["id"] or not entry["function"]["name"] or entry["_named"] != 1:
            raise ValueError(f"tool_call {idx} missing unique id/name: {entry!r}")
        ordered_calls.append(
            {
                "id": entry["id"],
                "type": entry["type"],
                "function": entry["function"],
            }
        )

    return StreamResult(
        content="".join(content_parts),
        reasoning="".join(reasoning_parts),
        tool_calls=ordered_calls,
        finish_reason=finishes[0],
        usage=usage,
        saw_done=True,
    )


class LiveClient:
    """Thin urllib client for a running MBufo server."""

    def __init__(self, base_url: str, timeout: int = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8") if payload is not None else None
        headers = {"Content-Type": "application/json"} if payload is not None else {}
        req = urllib.request.Request(
            self.base_url + path, data=body, headers=headers, method=method
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw)
            except ValueError:
                parsed = raw
            raise ServerError(exc.code, raw[:300], parsed) from exc

    def health(self) -> dict[str, Any]:
        return self.request_json("GET", "/health", timeout=15)

    def models(self) -> dict[str, Any]:
        return self.request_json("GET", "/v1/models", timeout=20)

    def admin_models(self) -> dict[str, Any] | None:
        try:
            return self.request_json("GET", "/admin/models", timeout=20)
        except ServerError as exc:
            if exc.status == 404:
                return None
            raise

    def chat(
        self, payload: dict[str, Any], timeout: int | None = None
    ) -> dict[str, Any]:
        body = dict(payload, stream=False)
        return self.request_json("POST", "/v1/chat/completions", body, timeout=timeout)

    def chat_stream(
        self, payload: dict[str, Any], timeout: int | None = None
    ) -> StreamResult:
        body = dict(payload, stream=True, stream_options={"include_usage": True})
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        frames: list[Any] = []
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:
                ctype = resp.headers.get("Content-Type", "")
                if not ctype.startswith("text/event-stream"):
                    raise ValueError(f"unexpected stream Content-Type: {ctype!r}")
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    frames.append("[DONE]" if data == "[DONE]" else json.loads(data))
        except urllib.error.HTTPError as exc:
            raw = exc.read().decode("utf-8", errors="replace")
            raise ServerError(exc.code, raw[:300], raw) from exc
        return assemble_stream(frames)
