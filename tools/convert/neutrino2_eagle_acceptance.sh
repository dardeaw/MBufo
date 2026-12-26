#!/usr/bin/env bash
# Eagle3 draft acceptance test on the gfx1151 host.
# Usage: neutrino2_eagle_acceptance.sh <mbufo-binary> <models-dir>
# Compares: neutrino+eagle, base+eagle, base+dspark(native).
set -uo pipefail
BIN="${1:?mbufo binary}"; DIR="${2:?models dir}"; PORT="${3:-18099}"
export LD_LIBRARY_PATH=/opt/rocm/lib:${LD_LIBRARY_PATH:-}
ask() {  # $1=model $2=tag $3=draft-args...
  local model="$1" tag="$2"; shift 2
  "$BIN" serve -m "$model" -i 127.0.0.1 -p "$PORT" --kv-quant q8 -c 8192 -j 1 \
    --served-model-name "$tag" "$@" >"/tmp/eagle-serve-${tag}.log" 2>&1 &
  local pid=$!
  for i in $(seq 1 90); do
    curl -sf "http://127.0.0.1:${PORT}/v1/models" >/dev/null 2>&1 && break
    sleep 2
  done
  for q in arith code prose; do
    case $q in
      arith) PROMPT="What is 17+25? Answer briefly.";;
      code)  PROMPT="Write a Python function to compute fibonacci numbers.";;
      prose) PROMPT="Write a short paragraph about autumn leaves.";;
    esac
    curl -s "http://127.0.0.1:${PORT}/v1/chat/completions" -H 'Content-Type: application/json' \
      -d "{\"model\":\"$tag\",\"messages\":[{\"role\":\"user\",\"content\":\"$PROMPT\"}],\"temperature\":0,\"max_tokens\":128}" \
      > "/tmp/eagle-${tag}-${q}.json" 2>&1 || echo "CURL_FAIL $tag $q"
    python3 - "$tag" "$q" <<'PY'
import json, sys
tag, q = sys.argv[1], sys.argv[2]
try:
    d = json.load(open(f"/tmp/eagle-{tag}-{q}.json"))
    u = d.get("usage", {})
    m = u.get("mbufo", {})
    print(f"{tag}/{q}: draft {m.get('draft_tokens_accepted',0)}/{m.get('draft_tokens',0)} "
          f"decode_tps={u.get('completion_tokens_per_second')} out={d['choices'][0]['message']['content'][:60]!r}")
except Exception as e:
    print(f"{tag}/{q}: PARSE_FAIL {e}")
PY
  done
  kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
  sleep 3
}
ask "$DIR/neutrino-2-packed.gguf" neut-eagle --speculative dspark --dspark-model "$DIR/neutrino-2-draft.gguf" -d 3
ask "$DIR/neutrino-2-packed.gguf" neut-plain
ask "$DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf" base-eagle --speculative dspark --dspark-model "$DIR/neutrino-2-draft.gguf" -d 3
ask "$DIR/Inkling-2-Mini-UD-Q4_K_XL.gguf" base-dspark --speculative dspark --dspark-model "$DIR/dspark-Inkling-2-Mini-Q8_0.gguf" -d 7
echo ACCEPTANCE_DONE
