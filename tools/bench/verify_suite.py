#!/usr/bin/env python3
"""Unified, model-agnostic correctness suite for MBufo.

Works with any text/MoE/dense model (Qwen4, Flash-Next, Qwen3.8-27B, Gemma4, etc.).

Suites:
  1. numeric     - `mbufo bench --validate-prefill N` (finite, winner rank, cosine, rmse)
  2. semantic    - Short non-tool chat prompts (coherence, entity recall, no garbled/refusal)
  3. tools_noop  - Tools schema attached on non-tool prompts & tool_choice="none" (no misfire)
  4. tool_ladder - Long-context tool-call accuracy via tools/bench/tool_ladder.py

Speed measurement lives in the standard harnesses (see docs/BENCHMARKS.md):
single-stream PP/TG in tools/bench/v2fast_bench.py, multi-stream
throughput + fairness/ITL in tools/bench/serving_bench.py.

Examples:
  # MoE model with speculative decoding:
  python3 tools/bench/verify_suite.py \\
    --bin ./build/release/mbufo \\
    --gguf /path/to/moe.gguf \\
    --speculative dflash2 --draft-model /path/to/dflash2.gguf

  # Dense 27B model (capped tool ladder so cold prefill completes quickly):
  python3 tools/bench/verify_suite.py \\
    --bin ./build/release/mbufo \\
    --gguf /path/to/dense-27b.gguf \\
    --tool-lengths 0,2048,8192

  # Against an already-running server (:8741):
  python3 tools/bench/verify_suite.py \\
    --url http://127.0.0.1:8741 \\
    --suites semantic,tools_noop,tool_ladder
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


GARBLED_PATTERNS = (
    "appears garbled",
    "might have been a bit garbled",
    "mix of random words",
    "random characters",
    "cannot understand your message",
)

SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send an email to a recipient.",
            "parameters": {
                "type": "object",
                "properties": {
                    "to": {"type": "string"},
                    "subject": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["to", "subject", "body"],
            },
        },
    },
]

MAX_TOKENS = 4096
TIMEOUT_S = 900


def budget_exhausted(response: dict[str, Any]) -> bool:
    """True when the reply spent the whole budget without answering."""
    choice = response["choices"][0]
    message = choice["message"]
    return (choice.get("finish_reason") == "length"
            and not (message.get("content") or "").strip()
            and not message.get("tool_calls"))


def http_json(url: str, payload: dict[str, Any] | None = None, timeout: int = TIMEOUT_S) -> dict[str, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def wait_ready(base_url: str, proc: subprocess.Popen[bytes] | None = None, timeout_s: int = 240) -> str:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited early with code {proc.returncode}")
        for path in ("/ready", "/health"):
            try:
                urllib.request.urlopen(base_url + path, timeout=2).read()
                models = http_json(base_url + "/v1/models", timeout=5)
                return models["data"][0]["id"]
            except Exception:
                pass
        time.sleep(1)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout_s}s")


def run_numeric(args: argparse.Namespace) -> tuple[bool, dict[str, Any]]:
    print("\n=== [1/5] Numeric Validation (--validate-prefill) ===")
    if not args.bin or not args.gguf:
        print("SKIP: --bin and --gguf are required for numeric validation")
        return True, {"skipped": True}
    cmd = [
        args.bin, "bench", "-m", args.gguf,
        "-p", str(args.validate_tokens), "-n", "1",
        "--validate-prefill", str(args.validate_tokens),
    ]
    env = os.environ.copy()
    env.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=600)
    out = proc.stdout + "\n" + proc.stderr
    print(out.strip())
    m = re.search(
        r"tokens=(\d+)\s+finite=(\d+)\s+scalar_winner_rank=(\d+)\s+rmse=([0-9.]+)\s+cosine=([0-9.]+)\s+max_error=([0-9.]+)",
        out,
    )
    if proc.returncode != 0 or not m:
        return False, {"passed": False, "returncode": proc.returncode}
    info = {
        "tokens": int(m.group(1)),
        "finite": int(m.group(2)),
        "scalar_winner_rank": int(m.group(3)),
        "rmse": float(m.group(4)),
        "cosine": float(m.group(5)),
        "max_error": float(m.group(6)),
    }
    ok = info["finite"] == 1 and info["scalar_winner_rank"] == 1 and info["cosine"] >= args.min_cosine
    info["passed"] = ok
    print(f"RESULT: {'PASS' if ok else 'FAIL'} {info}")
    return ok, info


def run_semantic(base_url: str, model_id: str) -> tuple[bool, dict[str, Any]]:
    print("\n=== [2/5] Semantic Validation (Short Non-Tool Chat) ===")
    cases = [
        {
            "name": "email_db7",
            "prompt": "Email ops@example.com about the disk being full on db-7. Keep it short.",
            "must_any": ["db-7", "disk"],
        },
        {
            "name": "email_server9",
            "prompt": "Send an email to bob@example.com saying server-9 CPU is at 99%. Keep it brief.",
            "must_any": ["server-9", "99%", "bob"],
        },
        {
            "name": "math_fact",
            "prompt": "What is the capital of Japan and what is 17 * 6? Answer in one short sentence.",
            "must_any": ["tokyo", "102"],
        },
    ]
    all_ok = True
    results = []
    for c in cases:
        resp = http_json(
            base_url + "/v1/chat/completions",
            {
                "model": model_id,
                "messages": [{"role": "user", "content": c["prompt"]}],
                "temperature": 0.0,
                # Reasoning models spend part of the budget thinking before
                # the answer; 128 tokens left them with empty content.
                "max_tokens": MAX_TOKENS,
            },
        )
        msg = resp["choices"][0]["message"]
        content = (msg.get("content") or "").strip()
        low = content.lower()
        garbled = any(p in low for p in GARBLED_PATTERNS)
        has_entity = any(tok in low for tok in c["must_any"])
        ok = bool(content) and not garbled and has_entity
        all_ok = all_ok and ok
        preview = content.replace("\n", " ")[:100]
        spent = budget_exhausted(resp)
        print(f"  {c['name']:14s} {'PASS' if ok else 'BUDGET' if spent else 'FAIL'}  {preview!r}")
        results.append({"name": c["name"], "passed": ok, "garbled": garbled, "preview": preview,
                        "budget_exhausted": spent})
    return all_ok, {"passed": all_ok, "cases": results}


def run_tools_noop(base_url: str, model_id: str) -> tuple[bool, dict[str, Any]]:
    print("\n=== [3/5] Tools No-Op / Suppression Test ===")
    cases = [
        {
            "name": "no_tool_needed",
            "prompt": "What is 2 + 2? Answer directly in one sentence without calling any tool.",
            "extra": {"tools": SAMPLE_TOOLS},
        },
        {
            "name": "tcp_handshake",
            "prompt": "In two sentences, explain what a TCP 3-way handshake does. Do not use any tools.",
            "extra": {"tools": SAMPLE_TOOLS},
        },
        {
            "name": "tool_choice_none",
            "prompt": "Check the weather in Taipei or just say you cannot check it right now.",
            "extra": {"tools": SAMPLE_TOOLS, "tool_choice": "none"},
        },
    ]
    all_ok = True
    results = []
    for c in cases:
        body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": c["prompt"]}],
            "temperature": 0.0,
            "max_tokens": MAX_TOKENS,
        }
        body.update(c["extra"])
        resp = http_json(base_url + "/v1/chat/completions", body)
        choice = resp["choices"][0]
        msg = choice["message"]
        tool_calls = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()
        finish = choice.get("finish_reason")
        ok = len(tool_calls) == 0 and finish != "tool_calls" and bool(content)
        all_ok = all_ok and ok
        print(f"  {c['name']:18s} {'PASS' if ok else 'FAIL'}  finish={finish} tool_calls={len(tool_calls)} text={content[:70]!r}")
        results.append({"name": c["name"], "passed": ok, "finish": finish, "tool_calls": len(tool_calls)})
    return all_ok, {"passed": all_ok, "cases": results}


def run_tool_loop(
    base_url: str,
    model_id: str,
    ctx_reps: int = 5400,
    trials: int = 5,
) -> tuple[bool, dict[str, Any]]:
    print(f"\n=== [4b/5] Long-Context Tool-Call Loop & Hallucination Check (reps={ctx_reps}, trials={trials}) ===")
    tools = [{
        "type": "function",
        "function": {
            "name": "read_step",
            "description": "Read a file path",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }]
    filler = "In distributed systems, consistency models trade latency for guarantees. " * ctx_reps

    # Part A: deterministic multi-turn tool loop (a.txt -> NOT_FOUND -> b.txt -> 42719)
    msgs: list[dict[str, Any]] = [{
        "role": "user",
        "content": f"Notes:\n{filler}\n\nCall read_step on 'a.txt'. If it says NOT_FOUND, call read_step on 'b.txt'. Reply with the number only.",
    }]
    loop_ok = True
    steps_info: list[dict[str, Any]] = []
    for expected_path, tool_resp in [("a.txt", "NOT_FOUND"), ("b.txt", "42719")]:
        resp = http_json(base_url + "/v1/chat/completions", {
            "model": model_id,
            "messages": msgs,
            "tools": tools,
            "temperature": 0.0,
            "presence_penalty": 0.0,
            "max_tokens": MAX_TOKENS,
        })
        m = resp["choices"][0]["message"]
        tcs = m.get("tool_calls") or []
        content = (m.get("content") or "").strip()
        step_ok = len(tcs) > 0 and expected_path in (tcs[0].get("function", {}).get("arguments") or "") and not content
        loop_ok = loop_ok and step_ok
        steps_info.append({"expected": expected_path, "passed": step_ok, "content": content[:60], "tcs": len(tcs)})
        if not tcs:
            break
        msgs.append({"role": "assistant", "content": m.get("content") or "", "tool_calls": tcs})
        msgs.append({"role": "tool", "tool_call_id": tcs[0]["id"], "content": tool_resp})

    final_text = ""
    if len(msgs) >= 5:
        resp = http_json(base_url + "/v1/chat/completions", {
            "model": model_id,
            "messages": msgs,
            "tools": tools,
            "temperature": 0.0,
            "presence_penalty": 0.0,
            "max_tokens": MAX_TOKENS,
        })
        final_text = (resp["choices"][0]["message"].get("content") or "").strip()
    final_ok = "42719" in final_text
    loop_ok = loop_ok and final_ok
    print(f"  multi_turn_loop    {'PASS' if loop_ok else 'FAIL'}  final={final_text!r} steps={steps_info}")

    # Part B: sampled stability (catches hallucinated 'Failed to fetch' / leaked thinking)
    sample_pass = 0
    failures: list[dict[str, Any]] = []
    for trial in range(trials):
        resp = http_json(base_url + "/v1/chat/completions", {
            "model": model_id,
            "messages": [{
                "role": "user",
                "content": f"Notes:\n{filler}\n\n[trial={trial}] Call read_step on 'a.txt'. If it says NOT_FOUND, call read_step on 'b.txt'. Keep going until you get a number, then reply with that number only.",
            }],
            "tools": tools,
            "temperature": 0.4,
            "top_p": 0.8,
            "top_k": 20,
            "presence_penalty": 0.0,
            "max_tokens": MAX_TOKENS,
        })
        ch = resp["choices"][0]
        m = ch["message"]
        tcs = m.get("tool_calls") or []
        if len(tcs) > 0:
            sample_pass += 1
        else:
            failures.append({"trial": trial, "finish": ch.get("finish_reason"), "text": (m.get("content") or "")[:80]})
    sample_ok = sample_pass == trials
    print(f"  sampled_stability  {'PASS' if sample_ok else 'FAIL'}  {sample_pass}/{trials} PASS" + (f" failures={failures}" if failures else ""))

    all_ok = loop_ok and sample_ok
    return all_ok, {
        "passed": all_ok,
        "multi_turn_loop": {"passed": loop_ok, "final": final_text, "steps": steps_info},
        "sampled_stability": {"passed": sample_ok, "pass_count": sample_pass, "trials": trials, "failures": failures},
    }


def run_tool_ladder(base_url: str, model_id: str, lengths: str) -> tuple[bool, dict[str, Any]]:
    print(f"\n=== [4/5] Tool Ladder ({lengths}) ===")
    ladder_py = Path(__file__).with_name("tool_ladder.py")
    cmd = [
        sys.executable, str(ladder_py),
        "--url", base_url + "/v1/chat/completions",
        "--model", model_id,
        "--lengths", lengths,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    print(proc.stdout.strip())
    if proc.stderr.strip():
        print(proc.stderr.strip(), file=sys.stderr)
    ok = proc.returncode == 0
    return ok, {"passed": ok, "lengths": lengths, "returncode": proc.returncode}



def main() -> int:
    ap = argparse.ArgumentParser(description="Generic MBufo model verification & benchmark suite")
    ap.add_argument("--url", help="Existing OpenAI-compatible server base URL (e.g. http://127.0.0.1:8741)")
    ap.add_argument("--model", help="Served model ID (auto-detected from /v1/models if omitted)")
    ap.add_argument("--bin", help="Path to mbufo binary (for offline bench/validate or auto-serving)")
    ap.add_argument("--gguf", help="Path to GGUF model (for offline bench/validate or auto-serving)")
    ap.add_argument("--speculative", default="none", choices=["none", "mtp", "dflash2", "dspark"],
                    help="Speculative backend when auto-serving")
    ap.add_argument("--draft-model", help="Path to speculative draft GGUF when auto-serving")
    ap.add_argument("--kv", default="q8", choices=["f16", "q8", "q4"], help="KV quant when auto-serving")
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--port", type=int, default=8749)
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--suites", default="all",
                    help="Comma-separated: numeric,semantic,tools_noop,tool_ladder,tool_loop or all")
    ap.add_argument("--validate-tokens", type=int, default=128)
    ap.add_argument("--min-cosine", type=float, default=0.98)
    ap.add_argument("--tool-lengths", default="0,2048,8192,16384",
                    help="Context lengths for tool_ladder (cap lower for dense models)")
    ap.add_argument("--loop-ctx-reps", type=int, default=5400, help="Filler repetitions for tool_loop (~60K at 5400)")
    ap.add_argument("--loop-trials", type=int, default=5, help="Sampled stability trials for tool_loop")
    ap.add_argument("--out", help="Optional JSON summary output path")
    args = ap.parse_args()

    wanted = {"numeric", "semantic", "tools_noop", "tool_ladder", "tool_loop"} if args.suites == "all" else {
        s.strip() for s in args.suites.split(",") if s.strip()
    }
    need_http = bool(wanted & {"semantic", "tools_noop", "tool_ladder", "tool_loop"})

    report: dict[str, Any] = {"budget": {"max_tokens": MAX_TOKENS, "timeout_s": TIMEOUT_S}}
    all_passed = True

    if "numeric" in wanted:
        ok, info = run_numeric(args)
        report["numeric"] = info
        all_passed = all_passed and ok

    proc: subprocess.Popen[bytes] | None = None
    base_url = args.url.rstrip("/") if args.url else None
    model_id = args.model

    try:
        if need_http and not base_url:
            if not args.bin or not args.gguf:
                raise SystemExit("Need either --url or (--bin and --gguf) for HTTP suites")
            base_url = f"http://127.0.0.1:{args.port}"
            cmd = [
                args.bin, "serve", "--port", str(args.port), "--sessions", str(args.sessions),
                "llm", "-m", args.gguf, "-c", str(args.context), "--think", "off", "--kv-quant", args.kv,
            ]
            if args.speculative != "none":
                cmd += ["--speculative", args.speculative]
                if args.draft_model:
                    flag = "--dflash-model" if args.speculative == "dflash2" else (
                        "--dspark-model" if args.speculative == "dspark" else "--mtp-model"
                    )
                    cmd += [flag, args.draft_model]
            env = os.environ.copy()
            env.setdefault("LD_LIBRARY_PATH", "/opt/rocm/lib")
            env.setdefault("MBUFO_KV_WMMA", "1")
            env.setdefault("MBUFO_KV_I8", "2")
            proc = subprocess.Popen(cmd, stdout=open("/tmp/verify_suite_server.log", "w"), stderr=subprocess.STDOUT, env=env)
            model_id = wait_ready(base_url, proc)
        elif need_http and base_url and not model_id:
            model_id = wait_ready(base_url)

        if "semantic" in wanted and base_url and model_id:
            ok, info = run_semantic(base_url, model_id)
            report["semantic"] = info
            all_passed = all_passed and ok

        if "tools_noop" in wanted and base_url and model_id:
            ok, info = run_tools_noop(base_url, model_id)
            report["tools_noop"] = info
            all_passed = all_passed and ok

        if "tool_ladder" in wanted and base_url and model_id:
            ok, info = run_tool_ladder(base_url, model_id, args.tool_lengths)
            report["tool_ladder"] = info
            all_passed = all_passed and ok

        if "tool_loop" in wanted and base_url and model_id:
            ok, info = run_tool_loop(base_url, model_id, args.loop_ctx_reps, args.loop_trials)
            report["tool_loop"] = info
            all_passed = all_passed and ok

    finally:
        if proc is not None:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except Exception:
                proc.kill()

    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    print(f"\n=== OVERALL: {'PASS' if all_passed else 'FAIL'} ===")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
