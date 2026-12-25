# Qwen3.8 Flash-Next benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `tools/bench/v2fast_bench.py --phase all`.
Weights:
`Qwen3.8-Flash-Next-ROCmFP4-FAST-v2q8k` +
`mtp-Qwen3.8-Flash-Next-shared-Q8_0` sidecar (adaptive MTP on),
`--kv-quant f16`, `-c 262144`, `--sessions 1`, thinking off.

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

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, MTP on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 43.2 tok/s | 91 / 194 |
| fibonacci | 0.4 | 212 | 53.8 tok/s | 119 / 194 |
| json | 0 | 46 | 57.4 tok/s | 29 / 41 |
| greedy code | 0 | 128 | 68.2 tok/s | 96 / 134 |
| repetitive | 0 | 10 | 82.6 tok/s | 8 / 8 |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, MTP sidecar on. The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up and 2 repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 62.7 | 68.2 | 14.8 / 15.1 ms | 4.08 / 4.18 s | 684 |
| 2 | 4 | 81.7 | 46.1 | 21.9 / 22.2 ms | 6.22 / 6.29 s | 686 |
| 4 | 8 | 98.9 | 28.8 | 36.5 / 38.1 ms | 10.26 / 10.43 s | 682 |
| 8 | 16 | 115.0 | 17.5 | 62.3 / 65.4 ms | 17.44 / 17.79 s | 687 |
