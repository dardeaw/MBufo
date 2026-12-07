import json, sys, time, threading, urllib.request
PORT = sys.argv[1]
PROSE = ["Write a detailed essay about the history of the Silk Road and its effect on trade.",
 "Explain how photosynthesis works to a curious teenager, with analogies.",
 "Describe a day in the life of a lighthouse keeper in the 1800s as a short story.",
 "Discuss the pros and cons of remote work for software teams.",
 "Write about the causes and consequences of the French Revolution.",
 "Explain how a modern CPU executes instructions, from fetch to retire.",
 "Describe the water cycle and why it matters for agriculture.",
 "Write a travel guide for a week in Japan covering food, culture and transit."]
CODE = ["Write a Python function that merges overlapping intervals, with docstring and tests.",
 "Write a C++ class implementing an LRU cache with O(1) operations.",
 "Write a Rust function to parse a CSV line handling quoted fields.",
 "Write a JavaScript debounce utility with TypeScript types and usage example.",
 "Write a SQL schema and queries for a library management system.",
 "Write a Go HTTP server with graceful shutdown and a health endpoint.",
 "Write a bash script that backs up a directory with rotation of old archives.",
 "Write a Python dataclass based event system with subscribe and publish."]
def ask(prompt, temp, uid, mt):
    b = json.dumps({"model": "bench", "temperature": temp, "max_tokens": mt, "messages": [{"role": "user", "content": "[id=%s] %s" % (uid, prompt)}]}).encode()
    t = time.time()
    d = json.loads(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%s/v1/chat/completions" % PORT, b, {"Content-Type": "application/json"}), timeout=900).read())
    return d["usage"], time.time() - t
ask("hi", 0, "w", 8)
first = True
for name, prompts, temp in [w for w in (("prose t0.4", PROSE, 0.4), ("code t0", CODE, 0.0)) if w[0].startswith(__import__("os").environ.get("MC_WL", ""))]:
    for c in [int(x) for x in __import__("os").environ.get("MC_CONCS", "1,2,3,4,6,8").split(",")]:
        accs = []; drs = []; toks = 0; wall = 0.0; rounds = 3
        for r in range(rounds):
            res = [None] * c
            def run(i):
                res[i] = ask(prompts[(i + r) % 8], temp, "%s-%d-%d-%d" % (name[:2], c, r, i), 192)
            ths = [threading.Thread(target=run, args=(i,)) for i in range(c)]
            t0 = time.time()
            [t.start() for t in ths]; [t.join() for t in ths]
            wall += time.time() - t0
            for u, dt in res:
                accs.append(u.get("draft_tokens_accepted", 0)); drs.append(u.get("draft_tokens", 0)); toks += u["completion_tokens"]
        a, d = sum(accs), sum(drs)
        print("%-11s c=%d  accept=%s drafted/token=%.2f  total_tok/s=%.1f  per-stream=%.1f" % (
            name, c, ("%.0f%%" % (100.0 * a / d)) if d else "n/a", d / max(toks, 1), toks / wall, toks / wall / c), flush=True)
        if first:
            print("usage keys:", [k for k in u.keys()]); first = False
