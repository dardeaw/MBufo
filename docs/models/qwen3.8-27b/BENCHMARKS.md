# Qwen27B benchmarks

AMD Strix Halo `gfx1151`, 128 GB unified memory. MBufo versus llama.cpp
`b11069`, using the same Q4_K_XL / Q8_K_XL targets and Q4_K_M DFlash2 draft.
MBufo uses its adaptive controller. HTTP, greedy, thinking off.

Positive gain favors MBufo.
[Quality and measurement details](QUALITY.md) · [Model identities](artifacts/model-identities.json)

## Standard harness

`tools/bench/v2fast_bench.py` through the HTTP server: DFlash2 `Q4_K_M` draft,
`--kv-quant f16`, `-c 262144`, one session, cold prompts, thinking off in the
request, server default sampling (temp 1.0, top-p 0.95, top-k 20).

| Prompt target | UD-Q4_K_XL prefill | Q4_0 ROCmFP4-FAST prefill |
| ---: | ---: | ---: |
| 2K | 564 tok/s | 438 tok/s |
| 8K | 582 tok/s | 542 tok/s |
| 32K | 529 tok/s | 530 tok/s |
| 64K | 476 tok/s | 476 tok/s |
| 128K | 391 tok/s | 383 tok/s |

| Scenario | UD-Q4_K_XL decode | accepted / proposed | ROCmFP4-FAST decode | accepted / proposed |
| --- | ---: | --- | ---: | --- |
| prose | 21.5 tok/s | 142 / 424 | 20.7 tok/s | 152 / 472 |
| fibonacci | 50.6 tok/s | 172 / 190 | 44.8 tok/s | 151 / 175 |
| json | 42.0 tok/s | 44 / 65 | 38.8 tok/s | 45 / 65 |
| code | 52.6 tok/s | 104 / 112 | 47.4 tok/s | 104 / 115 |
| repetitive | 54.2 tok/s | 90 / 95 | 49.5 tok/s | 90 / 95 |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, DFlash2 sidecar on. Homogeneous corpus,
`canonical-serving-v1`, 128 output tokens, temp 0, 1 warm-up and 3
repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 3 | 21.2 | 27.0 | 37.4 / 38.5 ms | 6.02 / 6.15 s | 342 |
| 2 | 6 | 29.6 | 21.7 | 48.4 / 49.9 ms | 8.51 / 8.73 s | 366 |
| 4 | 12 | 34.8 | 13.4 | 79.0 / 85.9 ms | 14.45 / 15.61 s | 379 |
| 8 | 24 | 45.7 | 8.7 | 116.9 / 126.1 ms | 21.60 / 24.00 s | 528 |
