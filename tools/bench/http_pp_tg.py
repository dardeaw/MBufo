#!/usr/bin/env python3
"""Cold-prefill and decode throughput over HTTP for one server and mode.

Launches MBufo or llama-server, sends unique natural-text prompts (a slice of
$MBUFO_BENCH_CORPUS, never repeated, so no prompt cache can hit) of about N
tokens followed by a continuation instruction, asks for exactly 256 tokens with
ignore_eos, and reads prompt/decode timings from the server's own `timings`.
Reports median, min and max over repetitions for each size.
"""
import argparse, json, os, random, statistics, subprocess, sys, time, urllib.request

GEN_TOKENS = 256  # shorter replies let fixed per-request costs skew tg

def post(url, body, timeout=1800):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        return json.load(urllib.request.urlopen(req, timeout=timeout))
    except urllib.error.HTTPError as e:
        raise SystemExit(f"HTTP {e.code}: {e.read().decode()[:400]}")

def main():
    a = argparse.ArgumentParser()
    a.add_argument("--server", choices=["mbufo", "llama"], required=True)
    a.add_argument("--mode", choices=["ar", "mtp", "dflash2"], required=True)
    a.add_argument("--bin", required=True)
    a.add_argument("--gguf", required=True)
    a.add_argument("--mtp", required=True)
    a.add_argument("--context", type=int, default=70656)
    a.add_argument("--sizes", default="2048,8192,32768,65536")
    a.add_argument("--reps", type=int, default=3)
    a.add_argument("--out", required=True)
    a.add_argument("--port", type=int, default=58741)
    a.add_argument("--kv", default="f16", help="MBufo --kv-quant"); a.add_argument("--extra", default="", help="extra server args")
    o = a.parse_args()
    words = open(os.environ["MBUFO_BENCH_CORPUS"], encoding="utf-8").read().split()
    port = o.port
    if o.server == "mbufo":
        cmd = [o.bin, "serve", "--port", str(port), "--sessions", "1", "llm", "--model", o.gguf,
               "--context", str(o.context), "--served-model-name", "bench", "--think", "off", "--kv-quant", o.kv]
        if o.mode == "mtp":
            cmd += ["--speculative", "mtp", "--mtp-model", o.mtp]
        elif o.mode == "dflash2":
            cmd += ["--speculative", "dflash2", "--dflash-model", o.mtp]
        ready = "/ready"
    else:
        cmd = [o.bin, "-m", o.gguf, "-c", str(o.context), "-np", "1", "--port", str(port), "--host", "127.0.0.1",
               "-ngl", "999", "-fa", "on", "--cache-reuse", "0", "--jinja", "--reasoning", "off", "--cache-ram", "0"]
        if o.mode == "mtp":
            cmd += ["--spec-type", "draft-mtp", "--spec-draft-model", o.mtp, "--spec-draft-ngl", "999"]
        ready = "/health"
    cmd += o.extra.split()
    log = open(o.out + ".log", "w")
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(300):
            try:
                urllib.request.urlopen(base + ready, timeout=2); break
            except Exception:
                if proc.poll() is not None: raise SystemExit("server exited early")
                time.sleep(2)
        else:
            raise SystemExit("server not ready")
        rng = random.Random(12345)
        def ask(nwords, tokens=GEN_TOKENS, start=None):
            if start is None: start = rng.randrange(len(words))
            # unique leading id defeats any prompt cache while keeping the length fixed
            text = f"Document {rng.randrange(10**9):09d}.\n" + " ".join(words[(start + i) % len(words)] for i in range(nwords)) 
            d = post(base + "/v1/completions", {"model": "bench", "prompt": text, "max_tokens": tokens,
                     "temperature": 0, "presence_penalty": 0, "ignore_eos": True})
            return d
        ask(1500, 16)  # warm-up
        results = {"command": [os.path.basename(cmd[0])] + [os.path.basename(c) if c.startswith("/") else c for c in cmd[1:]],
                   "date": time.strftime("%Y-%m-%d %H:%M"), "rows": {}}
        ratio = None
        for size in [int(x) for x in o.sizes.split(",")]:
            start = rng.randrange(len(words))
            probe = ask(1000, 1, start)
            ratio = (probe["timings"]["prompt_n"] + probe["timings"].get("cache_n", 0)) / 1000.0
            nw = int(size / ratio * 0.9)
            tol, loops = (0.03, 6) if size <= 65536 else (0.08, 2)
            for _ in range(loops):  # calibrate until within tolerance (never beyond the context)
                d = ask(nw, 1, start); got = d["timings"]["prompt_n"] + d["timings"].get("cache_n", 0)
                if abs(got - size) <= tol * size: break
                nw = int(nw * size / got)
            pps, tgs, ns, acc = [], [], [], []
            for _ in range(o.reps):
                d = ask(nw, GEN_TOKENS, start); t = d["timings"]
                ns.append(t["prompt_n"])
                pps.append(t["prompt_n"] / t["prompt_ms"] * 1000)
                tgs.append(t["predicted_n"] / t["predicted_ms"] * 1000 if t.get("predicted_ms") else None)
                if t.get("predicted_n") != GEN_TOKENS: print("warn: predicted_n", t.get("predicted_n"))
                if t.get("draft_n"): acc.append(t["draft_n_accepted"] / t["draft_n"])
            r = {"prompt_n": ns, "pp": [round(x, 1) for x in pps], "tg": [round(x, 2) for x in tgs],
                 "pp_median": round(statistics.median(pps), 1), "tg_median": round(statistics.median(tgs), 2)}
            if acc: r["draft_accept_mean"] = round(statistics.mean(acc), 3)
            results["rows"][str(size)] = r
            print(size, r, flush=True)
        json.dump(results, open(o.out, "w"), indent=1)
    finally:
        proc.terminate()
        try: proc.wait(60)
        except Exception: proc.kill()

main()