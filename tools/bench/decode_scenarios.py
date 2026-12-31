#!/usr/bin/env python3
"""Decode throughput of five chat scenarios (README speed table) over HTTP.

Starts MBufo with the given model and MTP sidecar, sends each scenario three
times through /v1/chat/completions with the server defaults (thinking off) and
reports the median decode rate from the server's own `timings`. A scenario gets
no median when any reply is shorter than MIN_TOKENS: fixed per-request costs
would skew it.
"""
import argparse, json, statistics, subprocess, time, urllib.request

MIN_TOKENS = 256

SCENARIOS = {
    "prose": ("Write a long essay about the history of the printing press.", {"temperature": 0.4}, MIN_TOKENS),
    "fibonacci": ("Write a Python function that returns the n-th Fibonacci number using memoization, then explain every line in detail.", {"temperature": 0.4}, MIN_TOKENS),
    "json": ("Return a JSON object with the key people: an array of 30 fictional people, each with the keys name, age and city.", {"temperature": 0, "response_format": {"type": "json_object"}}, MIN_TOKENS),
    "greedy_code": ("Write a Python function that merges two sorted lists, then explain every line in detail.", {"temperature": 0}, MIN_TOKENS),
    "repetitive": ("Write the word banana 200 times separated by spaces.", {"temperature": 0}, MIN_TOKENS),
}

def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--bin", required=True); a.add_argument("--gguf", required=True); a.add_argument("--mtp", required=True)
    a.add_argument("--context", type=int, default=262144); a.add_argument("--out", required=True)
    a.add_argument("--port", type=int, default=58760); a.add_argument("--kv", default="f16"); a.add_argument("--reps", type=int, default=3)
    a.add_argument("--speculative", choices=["mtp", "dflash2", "none"], default="mtp")
    o = a.parse_args()
    cmd = [o.bin, "serve", "--port", str(o.port), "--sessions", "1", "llm", "--model", o.gguf, "--context", str(o.context),
           "--served-model-name", "bench", "--think", "off", "--kv-quant", o.kv]
    if o.speculative == "mtp": cmd += ["--speculative", "mtp", "--mtp-model", o.mtp]
    elif o.speculative == "dflash2": cmd += ["--speculative", "dflash2", "--dflash-model", o.mtp]
    proc = subprocess.Popen(cmd, stdout=open(o.out + ".log", "w"), stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{o.port}"
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(base + "/ready", timeout=2); break
            except Exception:
                if proc.poll() is not None: raise SystemExit("server exited early")
                time.sleep(2)
        res = {}
        for name, (prompt, extra, n) in SCENARIOS.items():
            rates, acc, toks = [], [], []
            for _ in range(o.reps + 1):  # first is warm-up
                d = post(base + "/v1/chat/completions", dict({"model": "bench", "max_tokens": n,
                         "messages": [{"role": "user", "content": prompt}]}, **extra))
                t = d["timings"]
                rates.append(t["predicted_per_second"]); toks.append(t["predicted_n"])
                if t.get("draft_n"): acc.append(t["draft_n_accepted"] / t["draft_n"])
            rates = rates[1:]
            short = min(toks[1:]) < MIN_TOKENS
            if short: print(f"warn: {name} replied with fewer than {MIN_TOKENS} tokens", flush=True)
            res[name] = {"tg_median": None if short else round(statistics.median(rates), 1), "tg": [round(r, 1) for r in rates],
                         "tokens": toks[1:], "accept": round(statistics.mean(acc), 3) if acc else None}
            print(name, res[name], flush=True)
        json.dump(res, open(o.out, "w"), indent=1)
    finally:
        proc.terminate()
        try: proc.wait(60)
        except Exception: proc.kill()

main()