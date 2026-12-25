# Inkling-2-Mini benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `tools/bench/v2fast_bench.py --phase all`.
Weights:
`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M` +
`Inkling-2-Mini-DFlash2-Q4_K_M` sidecar (speculative decoding on),
`--kv-quant f16`, `-c 262144`, `--sessions 1`.

Thinking is always on, so decode rates include reasoning tokens. The server
rejects `reasoning_effort: "off"` with `invalid_reasoning` (HTTP 400).

## llama.cpp comparison

Not supported by llama.cpp.

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,759 | 1,974 tok/s | 1.0 s |
| 4096 | 3,962 | 1,889 tok/s | 2.2 s |
| 8192 | 8,647 | 1,759 tok/s | 5.0 s |
| 16384 | 15,935 | 1,780 tok/s | 9.1 s |
| 32768 | 32,762 | 1,702 tok/s | 19.5 s |
| 65536 | 65,564 | 1,547 tok/s | 42.4 s |
| 131072 | 132,944 | 1,288 tok/s | 103.3 s |
| 250000 | 246,543 | 1,001 tok/s | 246.5 s |

With `--kv-quant q8 --sessions 2`, one word-list prompt per length and 256
generated tokens:

| Prompt tokens | Prefill | Decode |
| ---: | ---: | ---: |
| 2,350 | 1,925 tok/s | 34.1 tok/s |
| 9,527 | 1,950 tok/s | 32.9 tok/s |
| 38,276 | 1,737 tok/s | 28.7 tok/s |
| 152,093 | 1,149 tok/s | 19.2 tok/s |

The number hidden in the text was returned at every length.

## KV cache modes

Without speculative decoding, greedy, word-list prompts:

| Mode | Prefill 2K / 8K / 26K | Decode |
| --- | ---: | ---: |
| `f16` | 1,962 / 2,015 / 1,906 tok/s | 36 tok/s |
| `q8` | 1,912 / 1,962 / 1,833 tok/s | 36 tok/s |
| `k8v4` | 1,906 / 1,939 / 1,834 tok/s | 36 tok/s |

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second` (includes reasoning tokens),
DFlash2 on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| json | 0 | 128 | 36.6 tok/s | 40 / 92 |
| greedy code | 0 | 128 | 33.2 tok/s | 8 / 43 |
| repetitive | 0 | 256 | 36.9 tok/s | 67 / 142 |

With `-c 32768`, 256 tokens, mean of 4 seeds:

| Prompt | Temp | Decode |
| --- | ---: | ---: |
| short story | 0 | 35.2 tok/s |
| short story | 0.4 | 33.9 tok/s |
| fibonacci | 0 | 43.2 tok/s |
| fibonacci | 0.4 | 41.7 tok/s |
| LRU cache | 0 | 37.5 tok/s |
| LRU cache | 0.4 | 33.9 tok/s |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, DFlash2 sidecar on. The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up and 2 repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 34.6 | 36.3 | 27.8 / 28.5 ms | 7.40 / 7.59 s | 759 |
| 2 | 4 | 46.6 | 26.0 | 38.8 / 41.9 ms | 10.52 / 11.32 s | 770 |
| 4 | 8 | 61.5 | 17.3 | 58.4 / 62.0 ms | 16.17 / 17.09 s | 766 |
| 8 | 16 | 81.0 | 12.0 | 83.8 / 90.9 ms | 23.91 / 25.73 s | 768 |
