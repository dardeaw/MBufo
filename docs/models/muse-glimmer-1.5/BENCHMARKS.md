# Muse-Glimmer-1.5-30B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `.55`, measured 2026-12-22
with the standard harness (`tools/bench/v2fast_bench.py`) against
`mbufo-v1.2.0-r17` (build `5dbb65eb`). Weights: `UD-Q4_K_XL` +
`draft/dflash-Q4_K_M` sidecar (DFlash2 on), `--kv-quant f16`,
`-c 262144`, `--sessions 1`, thinking off where the model admits it.

## llama.cpp comparison

Not re-run in this pass. The last qualified comparison (2026-12-21, local
llama.cpp HIP `3f4c934`, greedy) read: identical-prefix correctness on three
short prompts (502/751, 455/457, 762/764 chars compared; differences are
late, at near-tied logits); 1-client decode 12.6 vs 13.7 tok/s; 4-client
aggregate decode 51.7 vs 46.8-47.1 tok/s with DFlash2 on both sides.
Prefill on synthetic cold prompts was 460-470 tok/s against llama.cpp's
388-439 tok/s at 2.7K-10K tokens. See git history for the full card.

## Correctness smoke

All five decode scenarios below completed in a single stream; at temp 0
the DFlash2 draft engages on structured/repetitive output (json/code/
repeat), while prose/fibonacci at temp 0.4 run plain (draft disengaged,
13.1 tok/s, matching the plain-decode rate measured previously at
12.8 tok/s). No reference-engine output comparison was re-run in this pass.

## Single-stream cold prefill, 2K to 32K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,677 | 521 tok/s | 3.3 s |
| 4096 | 4,002 | 469 tok/s | 8.5 s |
| 8192 | 8,155 | 478 tok/s | 16.8 s |
| 16384 | 16,272 | 462 tok/s | 34.9 s |
| 32768 | 32,148 | 436 tok/s | 73.4 s |
| 65536 | 65,427 | 407 tok/s | 160.3 s |

The 131072 rung did not complete within the harness's 1500 s client
timeout on this pass (effective rate fell below 90 tok/s and was still
falling; the 250K rung was not attempted). Quote prefill only through
64K from this pass. The earlier card's 10K-token profile (tiled F16 WMMA
GEMM 73% of kernel time, about 35 TFLOPS) remains the reference for where
the time goes at moderate sizes. Note: speculative prefill at 64K
initially stalled for over 10 minutes (vs 137 s plain) because
prompt-snapshot captures copy the whole KV + prompt features through
pageable staging on the request path; that is fixed in this build
(pinned staging + payload gates, see the v1.3.4 changelog).

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, DFlash2 on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 13.2 tok/s | none (draft disengaged at temp > 0) |
| fibonacci | 0.4 | 248 | 13.2 tok/s | none |
| json | 0 | 109 | 52.5 tok/s | 94 / 285 |
| greedy code | 0 | 128 | 60.6 tok/s | 108 / 256 |
| repetitive | 0 | 211 | 54.1 tok/s | 176 / 540 |

## Verification suite

Not re-run in this pass. Previously (2026-12-21):
`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder`
passed plain (ladder 9/9 at 0 / 2048 / 8192 tokens) and with DFlash2
(6/6 at 0 / 2048). The numeric suite does not apply (Glimmer is not the
Qwen executor).
