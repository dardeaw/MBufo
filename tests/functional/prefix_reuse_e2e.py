#!/usr/bin/env python3
"""End-to-end prefix-reuse check against a private mbufo server (not the production port).
Pass the KV mode with --kv-quant (f16, q8, k8v4, ...): the CLI owns the 4-bit grids and overrides MBUFO_KV_Q4/V4.
Needs weights + GPU; run it only while the production service is idle (it checks MemAvailable first).
usage: e2e.py MODEL_GGUF TAG [extra serve args...]   env: E2E_PORT (default 18741)
Phase 1 (server 1): A cold, A again, B = A + more text   -> cached-token deltas, latencies, outputs
Phase 2 (server 2, empty cache): B cold                  -> reference output for B
"""
import json, os, re, subprocess, sys, time, urllib.request

BIN = os.path.expanduser("~/git/mbufo-contract/build/contract/mbufo")
PORT = int(os.environ.get("E2E_PORT", "18741"))
model, tag, extra = sys.argv[1], sys.argv[2], sys.argv[3:]
base = f"http://127.0.0.1:{PORT}"
env = dict(os.environ, LD_LIBRARY_PATH="/opt/rocm/lib")

def avail_gb():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"):
            return int(l.split()[1]) / 1048576

def start():
    need = os.path.getsize(model) / 2**30 + 8
    if avail_gb() < need:
        sys.exit(f"[{tag}] SKIP: only {avail_gb():.1f} GiB available, need {need:.1f}")
    log = open(os.path.expanduser(f"~/e2e_{tag}.log"), "ab")
    p = subprocess.Popen([BIN, "serve", "llm", "-m", model, "-c", "8192", "-j", "2", "-i", "127.0.0.1", "-p", str(PORT),
                          "--cache-ram-bytes", str(2 << 30), "--think", "off"] + extra, env=env, stdout=log, stderr=log)
    for _ in range(300):
        time.sleep(1)
        if p.poll() is not None:
            sys.exit(f"[{tag}] server exited early rc={p.returncode} (see e2e_{tag}.log)")
        try:
            if urllib.request.urlopen(base + "/health", timeout=2).status == 200:
                return p
        except Exception:
            pass
    p.kill(); sys.exit(f"[{tag}] server did not become healthy")

def stop(p):
    p.terminate()
    try: p.wait(60)
    except Exception: p.kill(); p.wait()
    time.sleep(2)

def metric(name):
    txt = urllib.request.urlopen(base + "/metrics", timeout=5).read().decode()
    m = re.search(r"^%s (\S+)" % re.escape(name), txt, re.M)
    return float(m.group(1)) if m else float("nan")

def counters():
    return metric("llamacpp:prompt_tokens_total"), metric("llamacpp:prompt_tokens_cached_total")

def chat(model_id, content):
    body = json.dumps({"model": model_id, "messages": [{"role": "user", "content": content}],
                       "max_tokens": 24, "temperature": 0, "stream": False}).encode()
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(base + "/v1/chat/completions", body,
                   {"Content-Type": "application/json"}), timeout=600).read())
    return r["choices"][0]["message"]["content"], time.time() - t, r.get("usage", {})

def model_id():
    return json.loads(urllib.request.urlopen(base + "/v1/models", timeout=5).read())["data"][0]["id"]

salt = str(int(time.time()))
A = "Reference notes %s.\n" % salt + "".join(
    f"Segment {i}: the quick brown fox number {i*3} jumps over lazy dogs near river bank {i%13}. " for i in range(120))
B = A + "\nQuestion: summarise the notes above in one short sentence."

def step(name, mid, text):
    p0, c0 = counters()
    out, dt, usage = chat(mid, text)
    p1, c1 = counters()
    print(f"[{tag}] {name:<10} {dt:6.2f}s  prompt_tokens+={p1-p0:.0f}  cached+={c1-c0:.0f}  usage={usage.get('prompt_tokens')}  out={out!r}")
    return out

print(f"[{tag}] model={os.path.basename(model)} extra={extra}")
srv = start()
try:
    mid = model_id()
    a1 = step("A cold", mid, A)
    a2 = step("A again", mid, A)
    bw = step("B warm", mid, B)
finally:
    stop(srv)
srv = start()
try:
    mid = model_id()
    bc = step("B cold", mid, B)
finally:
    stop(srv)
print(f"[{tag}] RESULT A1==A2: {a1 == a2} | B warm == B cold: {bw == bc}")
