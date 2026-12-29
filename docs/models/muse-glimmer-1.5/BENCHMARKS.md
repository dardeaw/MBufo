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
| prose | 256 | 18.9 tok/s | 131 / 1,771 |
| fibonacci | 256 | 60.1 tok/s | 216 / 581 |
| json | 66 | 54.8 tok/s | 61 / 165 |
| code | 128 | 54.6 tok/s | 105 / 301 |
| repetitive | 214 | 50.5 tok/s | 176 / 585 |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, DFlash2 sidecar on. The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up and 2 repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 69.7 | 92.1 | 11.0 / 11.3 ms | 3.67 / 3.82 s | 283 |
| 2 | 4 | 106.5 | 69.7 | 14.5 / 15.0 ms | 4.70 / 4.83 s | 335 |
| 4 | 8 | 122.2 | 39.0 | 26.2 / 26.7 ms | 8.32 / 8.45 s | 413 |
| 8 | 16 | 123.0 | 19.0 | 53.6 / 53.8 ms | 16.63 / 16.67 s | 455 |

## Against llama.cpp, both engines at their defaults

UD-Q4_K_XL, DFlash2 on both sides, greedy, 384 generated tokens, one session. MBufo:
blocked-Q8 KV and its default draft length. llama.cpp `4066b9d40` (HIP): F16 KV,
default batch size and draft length.

| | MBufo | llama.cpp | Delta |
| --- | ---: | ---: | ---: |
| Prefill, ~2K tokens | 538 tok/s | 392 tok/s | +37% |
| Decode, essay | 20.8 tok/s | 26.6 tok/s | -22% |
| Decode, Python class | 32.9 tok/s | 28.0 tok/s | +18% |
| Decode, JSON array | 37.9 tok/s | 35.4 tok/s | +7% |
| Decode, three requests together | 50.9 tok/s | 29.5 tok/s | +72% |

MBufo column re-measured with standalone greedy prompts (384 output tokens,
`--kv-quant q8`, DFlash2 on); exact original prompts are not stored in the
repository, so deltas are recomputed against the recorded llama.cpp `4066b9d40`
column.

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder --tool-lengths 0,2048`
passes (`semantic` 3/3, `tools_noop` 3/3, `tool_ladder` 6/6) with DFlash and speculative-mixed
batching enabled. Four-way concurrent greedy parity (`MBUFO_MIXED_BATCH=1` vs `0`) matches
4/4 exact byte-identical outputs.
