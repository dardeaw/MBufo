# Qwen3.8 Flash-Next benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-22
with the standard harness (`tools/bench/v2fast_bench.py --phase all`) against
`mbufo-v1.2.0-r17` (build `5dbb65eb`). Weights:
`Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k` +
`mtp-Qwen3.8-Flash-Next-shared-Q8_0` sidecar (adaptive MTP on),
`--kv-quant f16`, `-c 262144`, `--sessions 1`, thinking off, quiet machine
(no other benchmark or request running during the runs).

## llama.cpp comparison

Not re-run in this pass. Earlier qualified comparisons (September-October
2026, llama.cpp `b11069` AR / `6fcaa16f` MTP) are superseded by this card;
the October single-user sweeps remain in git history. This card records the
current build only.

## Correctness smoke

All five decode scenarios below completed in a single stream with the
expected finish reasons (prose/code hit the token cap, fib/json/repeat
stopped cleanly; repetitive stopped at 10 tokens). No reference-engine
output comparison was re-run in this pass.

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,809 | 1,416 tok/s | 1.4 s |
| 4096 | 4,159 | 1,688 tok/s | 2.5 s |
| 8192 | 8,099 | 1,651 tok/s | 4.9 s |
| 16384 | 16,166 | 1,647 tok/s | 9.9 s |
| 32768 | 32,810 | 1,620 tok/s | 20.3 s |
| 65536 | 67,310 | 1,579 tok/s | 42.7 s |
| 131072 | 129,312 | 1,523 tok/s | 85.0 s |
| 250000 | 246,627 | 1,461 tok/s | 168.9 s |

Below about 4K tokens the per-pass overhead reads lower, as on the other
cards; from 4K to 250K prefill decays gently from about 1.69K to 1.46K tok/s.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, MTP on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 43.2 tok/s | 91 / 194 |
| fibonacci | 0.4 | 212 | 53.8 tok/s | 119 / 194 |
| json | 0 | 46 | 57.4 tok/s | 29 / 41 |
| greedy code | 0 | 128 | 68.2 tok/s | 96 / 134 |
| repetitive | 0 | 10 | 82.6 tok/s | 8 / 8 |

## Sampled decode follow-up, October 21

Superseded by the 2026-12-22 card above. The October focused comparison
(production `0c03748a` vs candidate `1d3b8c68`, identical outputs across
276 matched measurements) remains available in git history.

## Verification suite

Not re-run in this pass.
