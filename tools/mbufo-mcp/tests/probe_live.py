"""Live probe: start the real server over stdio and exercise it.

Usage: .venv/bin/python tests/probe_live.py [--call-status]
Expects mbufo running at MBUFO_BASE_URL (default 127.0.0.1:8741).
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


async def main() -> int:
    proc = subprocess.Popen(
        [PY, str(ROOT / "run_server.py")],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, bufsize=1,
    )
    def send(obj: dict) -> None:
        line = json.dumps(obj)
        print(">>", line[:300])
        assert proc.stdin is not None
        proc.stdin.write(line + "\n"); proc.stdin.flush()

    def read_until(want_id: int) -> dict:
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("server EOF")
            line = line.strip()
            if not line:
                continue
            print("<<", line[:1200])
            msg = json.loads(line)
            if msg.get("id") == want_id:
                return msg

    try:
        send({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "probe", "version": "0"},
        }})
        init = read_until(1)
        print("serverInfo:", (init.get("result") or {}).get("serverInfo"))
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        listed = read_until(2)
        tools = (listed.get("result") or {}).get("tools") or []
        print("TOOLS:", [t.get("name") for t in tools])
        if "--call-embed" in sys.argv:
            send({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "mbufo_embed", "arguments": {"input": ["你好世界", "hello world"]}}})
            called_e = read_until(4)
            result_e = called_e.get("result") or {}
            print("EMBED isError:", result_e.get("isError"))
            print("EMBED structuredContent keys:", list((result_e.get("structuredContent") or {}).keys()))
            sc = result_e.get("structuredContent") or {}
            data_rows = sc.get("data") or []
            if data_rows:
                print("EMBED dim:", len(data_rows[0].get("embedding") or []), "modelUsed:", sc.get("modelUsed"))
        if "--call-status" in sys.argv:
            send({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "mbufo_status", "arguments": {}}})
            called = read_until(3)
            result = called.get("result") or {}
            print("isError:", result.get("isError"))
            for block in result.get("content") or []:
                print("content:", str(block)[:1500])
            print("structuredContent:", json.dumps(result.get("structuredContent"), ensure_ascii=False)[:2000])
        return 0
    finally:
        try:
            proc.stdin.close()  # type: ignore[union-attr]
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
        err = proc.stderr.read() if proc.stderr else ""
        if err.strip():
            print("--- server stderr ---\n", err[:3000])


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
