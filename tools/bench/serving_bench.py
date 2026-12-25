#!/usr/bin/env python3
"""Multi-stream serving benchmark (docs/BENCHMARKS.md standard harness).

Two modes:

  throughput  Concurrency sweep: aggregate tok/s plus per-request
              TTFT / inter-token latency (ITL) distributions, via the
              shared engine in tools/mbufo/serving_bench.py. All engine
              flags pass through after the mode, e.g.:
                serving_bench.py throughput --base-url http://127.0.0.1:8741 \\
                    --model <served-model-name> --concurrency 1,2,4,8 ...
              Every request sends MIXED_PROMPT below (half code copying,
              half prose) unless --prompt, --prompt-file or --suite is given.

  fairness    Scheduling-fairness probe (README S1 anti-starvation):
              short-request TTFT and resident-decoder ITL (median/max)
              while a long prefill runs; reports degradation ratios.
                serving_bench.py fairness [--url http://127.0.0.1:8741] \\
                    --model <served-model-name> [--out fairness-probe.json]

Single-stream PP/TG lives in tools/bench/v2fast_bench.py; correctness
suites in tools/bench/verify_suite.py; per-model BENCHMARKS.md tables
are rendered by tools/bench/model-bench.py.
"""
import argparse
import json
import statistics
import sys
import threading
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


# The copied function fills about half of a 128-token reply, the article the rest.
MIXED_PROMPT = """First repeat this code exactly, with no comments and no code fence:

def order_total(prices, tax_rate, discount):
    total = 0
    for price in prices:
        total = total + price
    total = total - discount
    total = total * (1 + tax_rate)
    return round(total, 2)

def order_summary(names, prices, tax_rate, discount):
    lines = []
    for name, price in zip(names, prices):
        lines.append(f"{name}: {price:.2f}")
    total = order_total(prices, tax_rate, discount)
    lines.append(f"Total: {total:.2f}")
    return lines

Then write a long article, in plain paragraphs, explaining how rainbows form."""


def run_throughput(argv: list[str]) -> int:
    from mbufo.serving_bench import main as engine_main

    custom = ("--prompt", "--prompt-file", "--suite")
    if not any(arg.split("=", 1)[0] in custom for arg in argv):
        argv = ["--prompt", MIXED_PROMPT, "--prompt-repeat", "1",
                "--workload-id", "mixed-copy-prose-v1", *argv]
    return engine_main(argv)


def _stream(base: str, model: str, prompt: str, max_tokens: int,
            result: dict, key: str) -> None:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.time()
    first = None
    stamps = []
    nchunks = 0
    try:
        with urllib.request.urlopen(req, timeout=1200) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                now = time.time()
                if first is None:
                    first = now
                stamps.append(now)
                nchunks += 1
    except Exception as e:  # noqa: BLE001 - probe records the error per phase
        result[key] = {"error": repr(e), "ttft_ms": None, "itls_ms": []}
        return
    gaps = [round((b - a) * 1000, 2) for a, b in zip(stamps, stamps[1:])]
    result[key] = {
        "ttft_ms": round((first - t0) * 1000, 1) if first else None,
        "wall_ms": round((time.time() - t0) * 1000, 1),
        "chunks": nchunks,
        "itl_median_ms": round(statistics.median(gaps), 2) if gaps else None,
        "itl_max_ms": round(max(gaps), 2) if gaps else None,
        "itl_min_ms": round(min(gaps), 2) if gaps else None,
        "gaps_ms": gaps,
    }


def run_fairness(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(
        prog="serving_bench.py fairness",
        description="S1 anti-starvation probe: short TTFT + resident ITL under a long prefill")
    ap.add_argument("--url", default="http://127.0.0.1:8741",
                    help="Server base URL (no trailing /v1/chat/completions)")
    ap.add_argument("--model", required=True, help="Served model ID")
    ap.add_argument("--out", default="fairness-probe.json", help="JSON output path")
    a = ap.parse_args(argv)
    base = a.url.rstrip("/")

    short = "Say hello in one short sentence."
    long_prompt = ("The quick brown fox jumps over the lazy dog. " * 6500)  # ~65k tokens
    resident_prompt = ("Write a detailed essay about how schedulers work in operating "
                       "systems. Keep writing technical detail without stopping.")

    out: dict = {}
    _stream(base, a.model, short, 16, out, "isolated_short")
    print("isolated_short:", {k: v for k, v in out["isolated_short"].items() if k != "gaps_ms"}, flush=True)

    resident = threading.Thread(
        target=_stream, args=(base, a.model, resident_prompt, 768, out, "resident"), daemon=True)
    resident.start()
    time.sleep(3)  # let resident get into decode

    prefill = threading.Thread(
        target=_stream, args=(base, a.model, long_prompt, 16, out, "long_prefill"), daemon=True)
    prefill.start()
    time.sleep(1.5)  # long prefill now in flight

    short_t = threading.Thread(
        target=_stream, args=(base, a.model, short, 16, out, "short_under_prefill"), daemon=True)
    short_t.start()

    resident.join(timeout=1200)
    prefill.join(timeout=1200)
    short_t.join(timeout=1200)

    for k in ("resident", "long_prefill", "short_under_prefill"):
        r = out.get(k, {})
        print(k + ":", {kk: vv for kk, vv in r.items() if kk != "gaps_ms"}, flush=True)

    iso = out.get("isolated_short", {}).get("ttft_ms")
    under = out.get("short_under_prefill", {}).get("ttft_ms")
    failed = any(out.get(k, {}).get("error") for k in
                 ("isolated_short", "resident", "long_prefill", "short_under_prefill"))
    if iso and under:
        print(f"FAIRNESS short-TTFT degradation ratio: {under/iso:.2f}x  (isolated {iso}ms -> under-prefill {under}ms)")
    res = out.get("resident", {})
    if res.get("itl_median_ms"):
        print(f"RESIDENT ITL: median {res['itl_median_ms']}ms max {res['itl_max_ms']}ms "
              f"(max gap occurs while long prefill runs = starvation symptom if huge)")

    with open(a.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved {a.out}")
    return 1 if failed else 0


def main() -> int:
    if len(sys.argv) < 2 or sys.argv[1] in ("-h", "--help"):
        print(__doc__)
        return 0 if len(sys.argv) >= 2 else 2
    mode, rest = sys.argv[1], sys.argv[2:]
    if mode == "throughput":
        return run_throughput(rest)
    if mode == "fairness":
        return run_fairness(rest)
    print(f"unknown mode {mode!r}; expected 'throughput' or 'fairness'", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
