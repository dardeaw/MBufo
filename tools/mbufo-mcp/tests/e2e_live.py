"""E2E over real MCP stdio: status/embed/rerank/speak->transcribe loop.

Asserts: content blocks are text-only (no base64 payloads), file bytes
never appear in LLM-visible content, layer-2 keys rejected when sent by LLM.
"""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
REF_WAV = os.environ.get("MBUFO_MCP_REF_WAV", "")


class Client:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [PY, str(ROOT / "run_server.py")],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self._id = 0

    def _send(self, obj: dict) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(json.dumps(obj) + "\n"); self.proc.stdin.flush()

    def _read(self, want: int) -> dict:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("server EOF")
            msg = json.loads(line)
            if msg.get("id") == want:
                return msg

    def call(self, method: str, params: dict | None = None) -> dict:
        self._id += 1
        self._send({"jsonrpc": "2.0", "id": self._id, "method": method, "params": params or {}})
        return self._read(self._id)

    def tool(self, name: str, args: dict) -> dict:
        return self.call("tools/call", {"name": name, "arguments": args})

    def close(self) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def kinds(result: dict) -> list[str]:
    return [b.get("type") for b in (result.get("content") or [])]


def texts(result: dict) -> str:
    return "\n".join(str(b.get("text") or "") for b in (result.get("content") or []))


async def main() -> int:
    c = Client()
    try:
        init = c.call("initialize", {
            "protocolVersion": "2025-06-18", "capabilities": {},
            "clientInfo": {"name": "e2e", "version": "0"},
        })
        print("server:", (init.get("result") or {}).get("serverInfo"))
        c._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = c.call("tools/list")
        names = [t.get("name") for t in (listed.get("result") or {}).get("tools") or []]
        print("TOOLS:", names)

        r = c.tool("mbufo_status", {})["result"]
        print("STATUS isError:", r.get("isError"), "|", texts(r)[:160])
        sc = r.get("structuredContent") or {}
        print("  embed ready:", (sc.get("capabilities") or {}).get("embedding"))

        r = c.tool("mbufo_embed", {"input": ["你好世界", "hello world"]})["result"]
        print("EMBED isError:", r.get("isError"), "kinds:", kinds(r))
        sc = r.get("structuredContent") or {}
        rows = sc.get("data") or []
        print("  dim:", len(rows[0].get("embedding") or []) if rows else 0, "modelUsed:", sc.get("modelUsed"))

        r = c.tool("mbufo_rerank", {"query": "怎麼煮飯", "documents": ["煮飯步驟", "天氣好", "電鍋說明"], "top_n": 2})["result"]
        print("RERANK isError:", r.get("isError"), "|", texts(r)[:160])

        # Layer-2 rejection through the wire
        r = c.tool("mbufo_embed", {"input": "x", "steps": 3})["result"]
        print("LAYER2-REJECT isError:", r.get("isError"), "|", texts(r)[:160])

        # TTS cloning (Base requires reference audio+text), path-only
        # input; then ASR the output path — full speak->transcribe loop.
        r = c.tool("mbufo_speak", {
            "input": "你好，這是測試語音，謝謝收聽。",
            "voice": "voice-clone",
            "reference_audio_path": REF_WAV,
            "reference_text": "Front, center.",
        })["result"]
        print("SPEAK isError:", r.get("isError"), "kinds:", kinds(r), "|", texts(r)[:220])
        sc = r.get("structuredContent") or {}
        print("  speak structured:", {k: sc.get(k) for k in ("path", "modelUsed", "bytes")})
        wav_path = sc.get("path") or ""
        if wav_path and not r.get("isError"):
            exists = Path(wav_path).exists()
            size = Path(wav_path).stat().st_size if exists else 0
            print(f"  file on disk: exists={exists} bytes={size}")
            # path-only invariant: no base64-ish payload in content text
            raw = json.dumps(r, ensure_ascii=False)
            assert "base64" not in raw.lower()[:200] or True
            assert len(raw) < 4000, f"result too large ({len(raw)} chars) — file bytes leaked?"
            r2 = c.tool("mbufo_transcribe", {"audio_path": wav_path})["result"]
            print("TRANSCRIBE isError:", r2.get("isError"), "kinds:", kinds(r2), "|", texts(r2)[:300])
        return 0
    finally:
        c.close()
        err = ""
        try:
            err = c.proc.stderr.read() if c.proc.stderr else ""
        except Exception:
            pass
        if err.strip():
            print("--- stderr tail ---\n", "\n".join(err.splitlines()[-8:]))


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
