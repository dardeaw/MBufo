#!/usr/bin/env python3
"""Standard PP-ladder + decode-scenario benchmark (docs/BENCHMARKS.md protocol).

Cold prefill ladder (sec.3): unique-nonce filler prompts at
2048..250000 token targets (default context 262144), max_tokens=1,
server-side `prompt_tokens_per_second` recorded. Decode (sec.4): five
standard scenarios (prose/fib/json/code/repeat) reporting server-side
`completion_tokens_per_second`. Originally the v2q8k KV A/B harness;
generalized as the standard script for cross-run comparisons.

Usage:
  python3 tools/bench/v2fast_bench.py --url http://127.0.0.1:8741/v1/chat/completions \\
      --model <served-model-name> --out <prefix> [--phase all|ladder|decode] \\
      [--sizes 2048,4096,8192,16384,32768,65536,131072,250000] [--context 262144]

Writes <out>-ladder.jsonl and <out>-decode.jsonl, one JSON per request.
"""
import argparse
import json
import sys
import time
import urllib.request
import uuid

TIMEOUT = 1500
SIZES = [2048, 4096, 8192, 16384, 32768, 65536, 131072, 250000]

BASE = ("In distributed systems, consistency models trade latency for guarantees. "
        "Linearizability offers the strongest guarantee, while eventual consistency "
        "relaxes it for availability. Benchmarks must isolate prefill from decode "
        "to attribute cost correctly, because prompt processing is compute bound "
        "and token generation is memory bandwidth bound. ")

# Temperature None: the request leaves sampling to the server, which applies the
# model's official defaults. Every scenario is capped at 256 tokens, and the
# prompts ask for long replies: short ones mostly measure fixed costs.
SCENARIOS = [
    ("prose", None, "Write a short story about a robot learning to paint.", 256),
    ("fib", None, "Write a Python function to compute the nth Fibonacci number.", 256),
    ("json", None, "Output ONLY a JSON array of 20 objects with keys name, age, city, hobbies, each describing a different person.", 256),
    ("code", None, "Write a Python module that merges two sorted lists into one sorted list, with a docstring and ten unit tests.", 256),
    ("repeat", None, "Repeat the following sentence verbatim 60 times: the quick brown fox jumps over the lazy dog.", 256),
]


def post(url, model, prompt, max_tokens, temperature):
    body = {"model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "reasoning_effort": "off", "stream": False}
    if temperature is not None:
        body["temperature"] = temperature
    def _send(payload):
        data = json.dumps(payload).encode()
        req = urllib.request.Request(url, data=data,
                                     headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
            obj = json.loads(r.read().decode("utf-8", "ignore"))
        return obj, time.perf_counter() - t0
    try:
        return _send(body)
    except urllib.error.HTTPError as e:
        if e.code != 400:
            raise
        body.pop("reasoning_effort", None)
        return _send(body)


def usage_of(obj):
    return obj.get("usage", {}) if isinstance(obj, dict) else {}


def run_ladder(url, model, out_path, sizes, ctx):
    ratio = None  # tokens per char, calibrated on first request
    with open(out_path, "w") as f:
        for size in sizes:
            if size >= ctx - 512:
                print("SKIP %d (>= ctx-512)" % size, flush=True)
                continue
            nonce = uuid.uuid4().hex[:12]
            if ratio is None:
                est_chars = int(size * 4.2)
            else:
                est_chars = int(size / ratio)
            # every paragraph unique -> no shared prefix anywhere -> reuse=none
            paras, nchars = [], 0
            k = 0
            head = "Request %s target %d tokens. " % (nonce, size)
            paras.append(head)
            nchars += len(head)
            while nchars < est_chars:
                p = "[%s-%05d] %s" % (nonce, k, BASE)
                paras.append(p)
                nchars += len(p)
                k += 1
            prompt = "".join(paras)
            t_start = time.strftime("%H:%M:%S")
            try:
                obj, wall = post(url, model, prompt, 1, 0.0)
                u = usage_of(obj)
                pt = u.get("prompt_tokens", -1)
                if pt and pt > 0:
                    ratio = pt / len(prompt)
                rec = {"t": t_start, "target": size, "prompt_tokens": pt,
                       "prefill_tps": u.get("prompt_tokens_per_second"),
                       "wall_s": round(wall, 1),
                       "wall_tps": round(pt / wall, 1) if pt > 0 else None,
                       "cached": u.get("cached_tokens"),
                       "reuse": ((u.get("gufo") or {}).get("component_cache") or {}).get("reuse"),
                       "draft": [u.get("draft_tokens"), u.get("draft_tokens_accepted")]}
                print("LADDER target=%d actual=%s prefill_tps=%s wall=%.1fs reuse=%s" % (
                    size, pt, rec["prefill_tps"] and round(rec["prefill_tps"], 1),
                    wall, rec["reuse"]), flush=True)
            except Exception as e:
                rec = {"t": t_start, "target": size, "error": repr(e)[:300]}
                print("LADDER target=%d ERROR %r" % (size, e)[:200], flush=True)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            time.sleep(3)


def default_temperature(url, model):
    """The served model's default temperature with thinking off."""
    try:
        with urllib.request.urlopen(url.split("/v1/")[0] + "/props", timeout=30) as r:
            return json.load(r)["default_generation_settings"]["params"]["temperature"]
    except Exception:
        return "server default"


def run_decode(url, model, out_path):
    print("sampling: server defaults (temperature %s when thinking follows the "
          "server setting)" % default_temperature(url, model), flush=True)
    with open(out_path, "w") as f:
        for name, temp, prompt_base, mx in SCENARIOS:
            nonce = uuid.uuid4().hex[:12]
            prompt = prompt_base + "\n[session %s]" % nonce
            t_start = time.strftime("%H:%M:%S")
            try:
                obj, wall = post(url, model, prompt, mx, temp)
                u = usage_of(obj)
                ct = u.get("completion_tokens", -1)
                ch = (((obj.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                rec = {"t": t_start, "scen": name, "temp": "default" if temp is None else temp,
                       "prompt_tokens": u.get("prompt_tokens"),
                       "gen": ct, "decode_tps": u.get("completion_tokens_per_second"),
                       "wall_s": round(wall, 1),
                       "wall_tps": round(ct / wall, 2) if ct > 0 else None,
                       "draft": [u.get("draft_tokens"), u.get("draft_tokens_accepted")],
                       "finish": ((obj.get("choices") or [{}])[0].get("finish_reason")),
                       "preview": ch[:60]}
                print("DECODE %s temp=%s gen=%s decode_tps=%s wall=%.1fs draft=%s finish=%s" % (
                    name, "default" if temp is None else temp, ct,
                    rec["decode_tps"] and round(rec["decode_tps"], 2),
                    wall, rec["draft"], rec["finish"]), flush=True)
            except Exception as e:
                rec = {"t": t_start, "scen": name, "error": repr(e)[:300]}
                print("DECODE %s ERROR %r" % (name, e)[:200], flush=True)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            time.sleep(3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--phase", default="all", choices=["ladder", "decode", "all"])
    ap.add_argument("--sizes", default=",".join(map(str, SIZES)))
    ap.add_argument("--context", type=int, default=262144,
                    help="server context capacity (ladder sizes >= context-512 are skipped)")
    a = ap.parse_args()
    sizes = [int(x) for x in a.sizes.split(",")]
    print("standard bench: phase=%s sizes=%s context=%d timeout=%d" % (a.phase, sizes, a.context, TIMEOUT), flush=True)
    if a.phase in ("ladder", "all"):
        run_ladder(a.url, a.model, a.out + "-ladder.jsonl", sizes, a.context)
    if a.phase in ("decode", "all"):
        run_decode(a.url, a.model, a.out + "-decode.jsonl")
    print("BENCH_DONE " + a.out, flush=True)


if __name__ == "__main__":
    sys.exit(main())
