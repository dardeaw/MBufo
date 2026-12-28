# Muse-Glimmer-1.5-30B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `tools/bench/v2fast_bench.py`.
Weights: `UD-Q4_K_XL` +
`draft/dflash-Q4_K_M` sidecar (DFlash2 on), `--kv-quant f16`,
`-c 262144`, `--sessions 1`, thinking off where the model admits it.

## Correctness smoke

Pass: `tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder` passes plain
(ladder 9/9 at 0 / 2048 / 8192 tokens) and with DFlash2 (6/6 at 0 / 2048). Against llama.cpp,
greedy text is identical up to late, nearly tied tokens.

## Single-stream cold prefill, 2K to 32K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,727 | 550 tok/s (median of 3) | 3.2 s |
| 4096 | 4,114 | 564 tok/s | 7.3 s |
| 8192 | 7,825 | 565 tok/s | 13.7 s |
| 16384 | 16,450 | 560 tok/s | 29.2 s |
| 32768 | 25,315 | 551 tok/s (median of 5) | 45.9 s |
| 65536 | 67,378 | 512 tok/s | 131.3 s |
| 131072 | 123,342 | 459 tok/s | 268.4 s |
| 250000 | 261,426 | 361 tok/s | 723.3 s |

With `--kv-quant q8 --sessions 2`, one word-list prompt per length and 256
generated tokens:

| Prompt tokens | Prefill | Decode |
| ---: | ---: | ---: |
| 2,092 | 540 tok/s | 40.1 tok/s |
| 8,092 | 558 tok/s | 16.9 tok/s |
| 32,092 | 556 tok/s | 14.1 tok/s |
| 127,192 | 459 tok/s | 10.3 tok/s |
| 247,192 | 374 tok/s | 7.2 tok/s |

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, DFlash2 on, the model's official
sampling (temp 1.0, top-p 0.95, top-k 64):

| Scenario | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | --- |
| prose | 256 | 18.6 tok/s | 131 / 1,803 |
| fibonacci | 256 | 68.2 tok/s | 222 / 469 |
| json | 66 | 54.6 tok/s | 56 / 165 |
| code | 128 | 33.3 tok/s | 92 / 519 |
| repetitive | 256 | 42.3 tok/s | 200 / 816 |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, DFlash2 sidecar on. The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up and 2 repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 54.7 | 67.0 | 15.0 / 15.0 ms | 4.68 / 4.75 s | 292 |
| 2 | 4 | 64.2 | 41.5 | 24.2 / 25.6 ms | 7.79 / 8.10 s | 237 |
| 4 | 8 | 83.5 | 27.9 | 39.4 / 41.5 ms | 12.17 / 12.28 s | 230 |
| 8 | 16 | 91.6 | 14.8 | 71.6 / 76.7 ms | 22.02 / 22.45 s | 201 |

## Against llama.cpp, both engines at their defaults

UD-Q4_K_XL, DFlash2 on both sides, greedy, 384 generated tokens, one session. MBufo:
blocked-Q8 KV and its default draft length. llama.cpp `4066b9d40` (HIP): F16 KV,
default batch size and draft length.

| | MBufo | llama.cpp | Delta |
| --- | ---: | ---: | ---: |
| Prefill, ~2K tokens | 540 tok/s | 392 tok/s | +38% |
| Decode, essay | 25.6 tok/s | 26.6 tok/s | -4% |
| Decode, Python class | 39.5 tok/s | 28.0 tok/s | +41% |
| Decode, JSON array | 102.4 tok/s | 35.4 tok/s | +189% |
| Decode, three requests together | 40.4 tok/s | 29.5 tok/s | +37% |

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder --tool-lengths 0,2048`
passes (`semantic` 3/3, `tools_noop` 3/3, `tool_ladder` 6/6) with DFlash and speculative-mixed
batching enabled. Four-way concurrent greedy parity (`MBUFO_MIXED_BATCH=1` vs `0`) matches
4/4 exact byte-identical outputs.
