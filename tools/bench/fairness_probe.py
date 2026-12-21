#!/usr/bin/env python3
"""Fairness probe mirroring the README S1 anti-starvation workload:
short-request TTFT and resident-decoder inter-token latency (ITL) while
a long prefill runs. The standard scheduling-fairness check for MBufo
serving (see docs/BENCHMARKS.md).

Usage: fairness_probe.py [base_url] [model]
  defaults: http://127.0.0.1:8741 (mbufo serve llm), model as argv[2]
Phases:
 1. isolated short TTFT
 2. resident long decode (thread) with median/max ITL recorded
 3. while resident decodes: launch long prefill (thread), then fire short request
Outputs degradation ratios: short TTFT under prefill / isolated, resident max ITL gap.
Writes ./fairness-probe.json.
"""
import json, sys, threading, time, urllib.request, statistics

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8741"
MODEL = sys.argv[2] if len(sys.argv) > 2 else "halogen-qwen3.8-flash-next"

def stream(prompt, max_tokens, result, key):
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
    }
    req = urllib.request.Request(
        BASE + "/v1/chat/completions",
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
    except Exception as e:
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

SHORT = "Say hello in one short sentence."
LONG_PROMPT = ("The quick brown fox jumps over the lazy dog. " * 6500)  # ~65k tokens
RESIDENT = ("Write a detailed essay about how schedulers work in operating "
            "systems. Keep writing technical detail without stopping.")

out = {}

# Phase 1: isolated short
stream(SHORT, 16, out, "isolated_short")
print("isolated_short:", {k: v for k, v in out["isolated_short"].items() if k != "gaps_ms"}, flush=True)

# Phase 2+3: resident decode, then long prefill, then short under prefill
resident = threading.Thread(target=stream, args=(RESIDENT, 768, out, "resident"), daemon=True)
resident.start()
time.sleep(3)  # let resident get into decode

prefill = threading.Thread(target=stream, args=(LONG_PROMPT, 16, out, "long_prefill"), daemon=True)
prefill.start()
time.sleep(1.5)  # long prefill now in flight

short = threading.Thread(target=stream, args=(SHORT, 16, out, "short_under_prefill"), daemon=True)
short.start()

resident.join(timeout=1200)
prefill.join(timeout=1200)
short.join(timeout=1200)

for k in ("resident", "long_prefill", "short_under_prefill"):
    r = out.get(k, {})
    print(k + ":", {kk: vv for kk, vv in r.items() if kk != "gaps_ms"}, flush=True)

iso = out.get("isolated_short", {}).get("ttft_ms")
under = out.get("short_under_prefill", {}).get("ttft_ms")
if iso and under:
    print(f"FAIRNESS short-TTFT degradation ratio: {under/iso:.2f}x  (isolated {iso}ms -> under-prefill {under}ms)")
res = out.get("resident", {})
if res.get("itl_median_ms"):
    print(f"RESIDENT ITL: median {res['itl_median_ms']}ms max {res['itl_max_ms']}ms "
          f"(max gap occurs while long prefill runs = starvation symptom if huge)")

with open("fairness-probe.json", "w") as f:
    json.dump(out, f, indent=2)
print("saved ./fairness-probe.json")
