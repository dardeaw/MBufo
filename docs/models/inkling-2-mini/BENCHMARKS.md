# Inkling-2-Mini benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-24
with the standard harness (`tools/bench/v2fast_bench.py --phase all`) on
commit `8991ae11`. Weights:
`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M` +
`Inkling-2-Mini-DFlash2-Q4_K_M` sidecar (speculative decoding on),
`--kv-quant f16`, `-c 262144`, `--sessions 1`.

Deviation from the standard conditions: Inkling thinking is always on —
the server rejects `reasoning_effort: "off"` with `invalid_reasoning`
(HTTP 400), so the harness copy used here omits the `reasoning_effort`
field and decode rates include reasoning tokens. Prefill rates are
unaffected (max_tokens=1 rungs).

## llama.cpp comparison

Not available: there is no llama.cpp reference for this architecture on
this machine (the earlier card compared greedy output against a
transformers CPU reference for parity only, not speed). This card records
MBufo only.

## Correctness smoke

All five decode scenarios completed with the token cap hit
(`finish=length`); the JSON scenario produced a full 128-token completion.
No reference-engine output comparison was re-run in this pass.

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,759 | 1,974 tok/s | 1.0 s |
| 4096 | 3,962 | 1,889 tok/s | 2.2 s |
| 8192 | 8,647 | 1,759 tok/s | 5.0 s |
| 16384 | 15,935 | 1,780 tok/s | 9.1 s |
| 32768 | 32,762 | 1,702 tok/s | 19.5 s |
| 65536 | 65,564 | 1,547 tok/s | 42.4 s |
| 131072 | 132,944 | 1,288 tok/s | 103.3 s |
| 250000 | 246,543 | 1,001 tok/s | 246.5 s |

The 2026-12-22 card (v1.2.0) read 1,139 tok/s at 2K, 504 at 128K and 322 at
250K. Quote the per-rung numbers, not a single rate.

With `--kv-quant q8 --sessions 2`, one word-list prompt per length and 256
generated tokens, against `e1b27a0d`:

| Prompt tokens | Prefill before / after | Decode before / after |
| ---: | ---: | ---: |
| 2,350 | 1,263 / 1,925 tok/s | 32.3 / 34.1 tok/s |
| 9,527 | 1,179 / 1,950 tok/s | 31.0 / 32.9 tok/s |
| 38,276 | 891 / 1,737 tok/s | 27.1 / 28.7 tok/s |
| 152,093 | 430 / 1,149 tok/s | 18.6 / 19.2 tok/s |

Both builds returned the number hidden in the text at every length.

## KV cache modes

Measured 2026-12-25 without speculative decoding, greedy, word-list prompts.
Speeds are the medians of three requests:

| Mode | Prefill 2K / 8K / 26K | Decode |
| --- | ---: | ---: |
| `f16` | 1,962 / 2,015 / 1,906 tok/s | 36 tok/s |
| `q8` | 1,912 / 1,962 / 1,833 tok/s | 36 tok/s |
| `k8v4` | 1,906 / 1,939 / 1,834 tok/s | 36 tok/s |

The `q8` and `k8v4` rows, and the 2K to 250K table above, predate the
loop-layer prefill fix described in [Quality](QUALITY.md). On `f16` speed before
and after the fix is within 3% (2,012 / 2,082 / 1,954 before it, one run each).

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second` (includes reasoning tokens),
DFlash2 on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 33.8 tok/s | none (draft disengaged at temp > 0) |
| fibonacci | 0.4 | 256 | 33.8 tok/s | none |
| json | 0 | 128 | 36.6 tok/s | 40 / 92 |
| greedy code | 0 | 128 | 33.2 tok/s | 8 / 43 |
| repetitive | 0 | 256 | 36.9 tok/s | 67 / 142 |

The rows above predate sampled drafting. Since 2026-12-25 sampled requests
draft too, and the draft policy uses the measured step costs (F16 KV,
`-c 32768`, 256 tokens, mean of 4 seeds):

| Prompt | Temp | Before | After |
| --- | ---: | ---: | ---: |
| short story | 0 | 34.7 | 35.2 |
| short story | 0.4 | 33.8 | 33.9 |
| fibonacci | 0 | 41.7 | 43.2 |
| fibonacci | 0.4 | 33.8 | 41.7 |
| LRU cache | 0 | 35.9 | 37.5 |
| LRU cache | 0.4 | 33.8 | 33.9 |

## Verification suite

Not re-run in this pass. The DFlash2 drafter port (2026-12-16) remains
the reference for draft correctness; see git history.
