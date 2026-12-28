# Flint v1.1 (39.8B-A2.5B) benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory (120 GiB GTT addressable).
`tools/bench/v2fast_bench.py` for one stream and
`tools/bench/serving_bench.py throughput` for several. Weights:
`Flint-v1.1-UD-Q4_K_XL.gguf` (23.38 GiB) with the
`Flint-DFlash2-Q4_K_M.gguf` (229 MB) drafter (`--draft-tokens 7`),
`--kv-quant f16`, `--think off`.

## llama.cpp comparison

Not supported by llama.cpp.

## Correctness smoke

| Prompt | UD-Q4_K_XL (DFlash2 k=7) |
| --- | --- |
| Capital of France / Japan, one sentence | correct |
| Python IPv4 validator | valid code |
| Traditional-Chinese MoE explanation, 3 sentences | correct, 3 sentences |

Note: Flint v1.1 still emits literal `<think>...</think>` inside `content`
when `--think off` / `reasoning_effort="off"` is requested, because the prompt
renderer does not prefill an empty `<think></think>` block. Smoke checks ran
with `max_tokens=1024` so thinking finished cleanly.

## Cold load and memory footprint

| Config | Engine load | Ready (`/health`) | GTT used delta | RSS |
| --- | ---: | ---: | ---: | ---: |
| `--sessions 1 -c 262144` (DFlash2 k=7) | 2.76 s | 3.13 s | 29.77 GiB | 27,102 MiB |
| `--sessions 8 -c 32768` (DFlash2 k=7) | 3.02 s | 3.39 s | 36.39 GiB | 27,285 MiB |

## Single-stream cold prefill, 2K to 246K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,503 | 3,471 tok/s | 0.6 s |
| 4096 | 4,241 | 3,376 tok/s | 1.4 s |
| 8192 | 8,338 | 3,317 tok/s | 2.6 s |
| 16384 | 16,144 | 3,124 tok/s | 5.3 s |
| 32768 | 33,298 | 2,498 tok/s | 13.5 s |
| 65536 | 65,544 | 1,836 tok/s | 35.9 s |
| 131072 | 133,121 | 1,177 tok/s | 115.3 s |
| 250000 | 246,227 | 739 tok/s | 334.1 s |

Prefill peaks at 3.3-3.5K tok/s from 2K to 16K tokens, then scales down linearly
with context length (2.5K at 32K, 1.8K at 64K, 1.2K at 128K, 739 tok/s at 246K)
due to the 14 Full/NoPE attention layers' quadratic prefill cost.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second` (server default temperature `0`),
DFlash2 (`k=7`) vs plain decode (`spec=off`):

| Scenario | Temp | Tokens | DFlash2 k=7 | Plain (`spec=off`) | Draft accepted / proposed |
| --- | ---: | ---: | ---: | ---: | --- |
| prose | 0 | 256 | 47.9 tok/s | 66.8 tok/s | 106 / 1,020 |
| fib | 0 | 256 | 60.9 tok/s | 66.6 tok/s | 140 / 802 |
| json | 0 | 75 | **85.5 tok/s** | 66.9 tok/s | 50 / 182 |
| code | 0 | 128 | 61.7 tok/s | 65.9 tok/s | 67 / 408 |
| repeat | 0 | 256 | 54.8 tok/s | 66.7 tok/s | 123 / 900 |

Plain decode is flat at 65.9-66.9 tok/s across all five scenarios. Because
`v2fast_bench.py` hits the literal `<think>` preamble on `prose`, `fib`,
`code`, and `repeat` (lower draft acceptance than structured `json` or direct
code), DFlash2 trails plain decode on those four short-cap runs while reaching
85.5 tok/s on `json`. On targeted non-`v2fast` prompts without the preamble
mismatch, DFlash2 reached 74.8 tok/s (`math_512`), 83.6 tok/s (`avl_1024`),
and 155.2 tok/s (`quicksort` 32t burst; single 7/7 round 210 tok/s).

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, default prompt (repeat code, then
write an article), 256 output tokens, temp 0, 1 warm-up and 2 repetitions per
level.

With DFlash2 (`k=7`) on:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 81.7 | 86.9 | 11.6 / 12.6 ms | 3.13 / 3.37 s | 1,276 |
| 2 | 4 | 88.8 | 100.8 | 19.3 / 22.3 ms | 5.26 / 6.01 s | 1,274 |
| 4 | 8 | 77.1 | 75.7 | 48.6 / 49.8 ms | 13.12 / 13.37 s | 1,238 |
| 8 | 16 | 71.9 | 79.9 | 92.3 / 113.9 ms | 25.14 / 29.84 s | 1,259 |

Draft acceptance across `C1-C8`: `354 / 1,075` (C1), `737 / 1,946` (C2),
`1,381 / 4,512` (C4), `2,668 / 9,749` (C8).

With plain decode (`spec=off`) on:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 63.3 | 65.7 | 15.3 / 15.4 ms | 4.04 / 4.07 s | 1,282 |
| 2 | 4 | 63.6 | 33.0 | 30.7 / 31.0 ms | 8.04 / 8.05 s | 1,312 |
| 4 | 8 | 63.5 | 16.4 | 61.6 / 62.4 ms | 16.10 / 16.14 s | 1,259 |
| 8 | 16 | 63.7 | 8.3 | 122.2 / 122.9 ms | 31.93 / 32.19 s | 1,033 |

Note: Flint does not yet implement `batched_multi_token_decode`, so concurrent
requests serialize per-request decode steps cleanly (zero HTTP 500 errors).
DFlash2 outperforms plain decode at every concurrency level (peak 88.8 tok/s at
C2, 71.9 vs 63.7 tok/s at C8).

## Long-context verify attention (`FlashSinkVerifySplitKernel128`)

Coalesced 4-warp / 8 KB LDS multi-token verify attention (`n <= 8` tokens share
one K/V cache read) reduced round latency on real ~11K-21K OpenCode-length
prompts:

| Prompt length | v1 (1-warp, no LDS) | v2 (4-warp, 8 KB LDS) |
| --- | ---: | ---: |
| ~13.4K (`p=13,424`) | 68.0 ms/round (`28.7 tok/s`) | **47.9 ms/round (`41.1 tok/s`)** |
| ~21.2K (`p=21,224`) | 86.1 ms/round (`20.9 tok/s`) | **53.9 ms/round (`42.8 tok/s`)** |

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192` passes (semantic 3/3, tools no-op 3/3, tool ladder
9/9, RAM prefix cache 6/6) with DFlash2 (`k=7`) and native
`ToolFormat::kFlint` XML tool-call constraints on.
