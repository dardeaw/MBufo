# Agnes 3.1 Flash benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. Weights: `Q4_K_M` (2 shards)
with the Q8_0 MTP sidecar. F16 KV and thinking off unless noted.

## llama.cpp comparison

llama.cpp `4066b9d40` with F16 KV, MBufo with Q8 KV, no drafts on either side,
256 greedy tokens ([raw](artifacts/vs-llama-Q4_K_M.json)). The first and last
rows are the mean of two runs; prompts differ in length by up to 5%.

| Prompt tokens | MBufo prefill | llama.cpp prefill | MBufo decode | llama.cpp decode |
| ---: | ---: | ---: | ---: | ---: |
| ~2.6K | 2,525 | 938 | 54.5 | 35.0 |
| ~10.6K | 2,481 | 914 | 53.9 | 33.7 |
| ~43K | 2,347 | 702 | 54.0 | 29.1 |

## Cold prefill, 2K to 250K

`v2fast_bench.py`, `-c 262144 --sessions 1`, one request per size, no prefix
reuse ([raw](artifacts/bench-Q4_K_M.json)):

| Target | Actual tokens | Prefill | Wall |
| ---: | ---: | ---: | ---: |
| 2048 | 2,084 | 2,440 tok/s | 0.9 s |
| 4096 | 3,834 | 2,401 tok/s | 1.6 s |
| 8192 | 7,697 | 2,481 tok/s | 3.0 s |
| 16384 | 16,784 | 2,407 tok/s | 6.9 s |
| 32768 | 31,672 | 2,360 tok/s | 13.3 s |
| 65536 | 67,035 | 2,300 tok/s | 29.1 s |
| 131072 | 130,860 | 2,180 tok/s | 60.0 s |
| 250000 | 243,155 | 2,047 tok/s | 118.7 s |

## Decode

Same server, the model's default sampling, one run each, 256 tokens per
reply. Exception: the Fibonacci reply without a draft ended after 190.

| Scenario | Tokens | MTP | Draft accepted / proposed | No draft |
| --- | ---: | ---: | ---: | ---: |
| prose | 256 | 62.8 tok/s | 72 / 172 | 57.2 tok/s |
| Fibonacci | 256 | 87.7 tok/s | 156 / 250 | 56.9 tok/s |
| JSON | 256 | 107.4 tok/s | 186 / 268 | 55.8 tok/s |
| code | 256 | 88.1 tok/s | 150 / 214 | 56.5 tok/s |
| repetitive | 256 | 109.6 tok/s | 194 / 262 | 56.0 tok/s |

## Multi-stream throughput

`serving_bench.py throughput`, `--sessions 8 -c 32768`, MTP, 256 output tokens,
temperature 0, 1 warm-up ([raw](artifacts/concurrent-Q4_K_M.json)):

| Concurrency | Requests | Output tok/s (total) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 65.9 | 68.7 | 14.6 / 15.1 ms | 4.04 / 4.10 s |
| 2 | 6 | 81.3 | 44.0 | 22.9 / 23.2 ms | 6.23 / 6.33 s |
| 4 | 12 | 106.9 | 30.3 | 33.8 / 35.6 ms | 9.27 / 9.71 s |
| 8 | 24 | 129.2 | 18.7 | 55.8 / 60.4 ms | 15.43 / 16.01 s |
