# Qwen4-35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-22
with the standard harness (`tools/bench/v2fast_bench.py --phase all`) against
`mbufo-v1.2.0-r17` (build `5dbb65eb`). Weights: `UD-Q4_K_M` (2 shards) +
`Qwen4-35B-A3B-DFlash2-Q4_K_M` sidecar (speculative decoding on),
`--kv-quant f16`, `-c 262144`, `--sessions 1`, thinking off.

## llama.cpp comparison

Not re-run in this pass. The last qualified comparison (2026-12-05/06,
llama.cpp `4066b9d40`, F16 KV, median of 3, 128 greedy tokens) read:

| Prompt tokens | MBufo pp (AR) | llama.cpp pp (AR) | MBufo tg (AR) | llama.cpp tg (AR) |
| ---: | ---: | ---: | ---: | ---: |
| ~2K | 3,090 | 1,088 | 62.0 | 40.6 |
| ~8K | 3,099 | 1,043 | 61.8 | 38.7 |
| ~32K | 2,981 | 851 | 61.6 | 34.8 |
| ~62K | 2,900 | 691 | 60.3 | 30.9 |

Re-measured 2026-12-25 at 2,033 prompt tokens (HTTP, blocked-Q8 KV, no drafts,
two interleaved runs of three requests each): 3,067 tok/s prefill and 63.5 tok/s
decode, against 3,038 and 62.8 before the 40-block hyper-connection kernel.
`mbufo bench` `tg256`, three interleaved rounds: `UD-Q4_K_M` 67.3 -> 68.1,
`Q8_0` 61.1 -> 61.8 tok/s.

With the Q8_0 MTP sidecar the same protocol read MBufo 2,771-3,044 tok/s
prefill and 81-157 tok/s decode against llama.cpp 631-1,025 tok/s and
36-62 tok/s. Artifacts: `artifacts/pp-tg-{mbufo,llama}-{ar,mtp}.json`
(examples retained from that run; this card supersedes the older sections).

## Correctness smoke

All five decode scenarios below completed in a single stream with the
expected finish reasons (prose/fib/code hit the token cap, json/repeat
stopped cleanly; the repeat prompt stopped at 54 tokens with a refusal to
repeat verbatim). No reference-engine output comparison was re-run in this
pass. `verify_suite.py` tool ladder was likewise not re-run here (it passed
18/18 on this model in the release-qualification pass; see README).

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,794 | 3,000 tok/s | 0.6 s |
| 4096 | 4,113 | 3,132 tok/s | 1.3 s |
| 8192 | 8,295 | 3,082 tok/s | 2.7 s |
| 16384 | 16,395 | 3,026 tok/s | 5.4 s |
| 32768 | 31,872 | 2,969 tok/s | 10.8 s |
| 65536 | 66,422 | 2,871 tok/s | 23.2 s |
| 131072 | 131,100 | 2,730 tok/s | 48.1 s |
| 250000 | 250,018 | 2,524 tok/s | 99.1 s |

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, DFlash2 on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 77.0 tok/s | 97 / 223 |
| fibonacci | 0.4 | 256 | 121.3 tok/s | 163 / 199 |
| json | 0 | 50 | 80.5 tok/s | 19 / 25 |
| greedy code | 0 | 128 | 133.0 tok/s | 83 / 89 |
| repetitive | 0 | 54 | 69.5 tok/s | 15 / 18 |

## Verification suite

Not re-run in this pass. The numeric suite is Qwen-executor-only and was
covered by the release check-pr run for this build.
