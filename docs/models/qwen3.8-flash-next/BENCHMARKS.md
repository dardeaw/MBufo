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

Server: `--sessions 8 -c 32768`, kv f16, MTP sidecar on. Homogeneous corpus,
`canonical-serving-v1`, 128 output tokens, temp 0, 1 warm-up and 3
repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 3 | 44.4 | 53.5 | 18.9 / 20.4 ms | 2.82 / 3.01 s | 1,048 |
| 2 | 6 | 52.7 | 32.7 | 30.9 / 32.2 ms | 4.76 / 4.94 s | 1,040 |
| 4 | 12 | 64.3 | 21.2 | 53.1 / 55.8 ms | 7.81 / 8.20 s | 1,031 |
| 8 | 24 | 74.0 | 13.3 | 88.2 / 99.6 ms | 13.35 / 14.01 s | 1,035 |
