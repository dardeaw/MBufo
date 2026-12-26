#!/usr/bin/env bash
# Neutrino-2 packed-vs-dense greedy parity + tok/s check (run on gfx1151 host).
# Usage: neutrino2_parity_check.sh <mbufo-binary> <packed.gguf> <dense.gguf> [port]
set -uo pipefail
BIN="${1:?mbufo binary}"; PACKED="${2:?packed gguf}"; DENSE="${3:?dense gguf}"
PORT="${4:-18099}"
export LD_LIBRARY_PATH=/opt/rocm/lib:${LD_LIBRARY_PATH:-}
ask() {  # $1=model $2=tag
  local model="$1" tag="$2"
  "$BIN" serve -m "$model" -i 127.0.0.1 -p "$PORT" --kv-quant q8 >"/tmp/neutrino-serve-${tag}.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 120); do
    curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && break
    sleep 2
  done
  local t0 t1
  t0=$(date +%s.%N)
  curl -sf "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"model":"'"$tag"'","messages":[{"role":"user","content":"What is 17+25? Answer briefly."}],"temperature":0,"max_tokens":64}' \
    > "/tmp/neutrino-${tag}.json" 2>&1 || echo "CURL_FAIL $tag"
  t1=$(date +%s.%N)
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  python3 -c "
import json,sys
try:
    d=json.load(open('/tmp/neutrino-${tag}.json'))
    txt=d['choices'][0]['message']['content']
    usage=d.get('usage',{})
    print('${tag}:', repr(txt[:120]))
    print('${tag} usage:', usage, 'wall_s=%.2f' % (${t1}-${t0}))
except Exception as e:
    print('${tag}: PARSE_FAIL', e)
"
}
ask "$PACKED" packed
ask "$DENSE" dense
python3 - <<'PY'
import json
def txt(p):
    return json.load(open(p))['choices'][0]['message']['content']
try:
    a, b = txt('/tmp/neutrino-packed.json'), txt('/tmp/neutrino-dense.json')
    print("PARITY_EXACT" if a == b else "PARITY_DIFF")
    print("packed:", repr(a[:200]))
    print("dense :", repr(b[:200]))
except Exception as e:
    print("PARITY_FAIL", e)
PY
