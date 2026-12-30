# Qwen4-35B-A3B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `tools/bench/v2fast_bench.py --phase all`.
Weights: `UD-Q4_K_M` (2 shards) +
`Qwen4-35B-A3B-DFlash2-Q4_K_M` sidecar (speculative decoding on),
`--kv-quant f16`, `-c 262144`, `--sessions 1`, thinking off.

## llama.cpp comparison

llama.cpp `4066b9d40`, F16 KV, 128 greedy tokens, no drafts:

| Prompt tokens | MBufo pp (AR) | llama.cpp pp (AR) | MBufo tg (AR) | llama.cpp tg (AR) |
| ---: | ---: | ---: | ---: | ---: |
| ~2K | 3,090 | 1,088 | 62.0 | 40.6 |
| ~8K | 3,099 | 1,043 | 61.8 | 38.7 |
| ~32K | 2,981 | 851 | 61.6 | 34.8 |
| ~62K | 2,900 | 691 | 60.3 | 30.9 |

With blocked-Q8 KV and 2,033 prompt tokens: 3,067 tok/s prefill, 63.5 tok/s decode.

With the Q8_0 MTP sidecar: MBufo 2,771-3,044 tok/s
prefill and 81-157 tok/s decode against llama.cpp 631-1,025 tok/s and
36-62 tok/s.

## Correctness smoke

Pass: `verify_suite.py` tool ladder 18/18.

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

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, DFlash2 sidecar on. The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 123.1 | 134.4 | 7.5 / 7.8 ms | 2.08 / 2.15 s | 1,393 |
| 2 | 4 | 138.7 | 79.3 | 12.7 / 13.3 ms | 3.59 / 3.74 s | 1,341 |
| 4 | 20 | 167.4 | 51.6 | 20.5 / 22.4 ms | 5.66 / 6.20 s | 1,356 |
| 8 | 40 | 191.9 | 30.9 | 34.2 / 39.2 ms | 9.78 / 10.53 s | 1,356 |

## Unsloth Dynamic v3.5 files

The tables above were measured on the previous `UD-Q4_K_M` files. Single stream, `-c 262144`, `--sessions 1`, f16 KV, DFlash2, server sampling defaults, one run each ([raw](artifacts/v35-bench.json)):

| Measure | previous UD-Q4_K_M | v3.5 UD-Q4_K_M | v3.5 UD-Q4_K_XL |
| --- | ---: | ---: | ---: |
| Prefill, 2048 target (tok/s) | 2,718 | 2,854 | 2,866 |
| Prefill, 8192 target (tok/s) | 2,898 | 2,976 | 2,841 |
| Prefill, 32768 target (tok/s) | 2,884 | 2,826 | 2,910 |
| Prefill, 131072 target (tok/s) | 2,692 | 2,675 | 2,689 |
| Prefill, 250000 target (tok/s) | 2,523 | 2,504 | 2,529 |
| Decode, prose (tok/s) | 82 | 84 | 88 |
| Decode, fib (tok/s) | 126 | 131 | 147 |
| Decode, json (tok/s) | 136 | 122 | 128 |
| Decode, code (tok/s) | 111 | 159 | 120 |
| Decode, repeat (tok/s) | 172 | 143 | 147 |
