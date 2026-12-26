# Inkling-2-Mini benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory, `tools/bench/v2fast_bench.py --phase all`.
Weights:
`Inkling-2-Mini-h6-lbf16-UD-Q4_K_M` +
`neutrino-2-draft.gguf` Eagle3 sidecar (the default draft, speculative on),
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
| 2048 | 1,709 | 2,091 tok/s | 0.9 s |
| 4096 | 4,031 | 2,014 tok/s | 2.1 s |
| 8192 | 8,408 | 1,820 tok/s | 4.7 s |
| 16384 | 16,663 | 1,836 tok/s | 9.2 s |
| 32768 | 31,880 | 1,779 tok/s | 18.1 s |
| 65536 | 63,676 | 1,630 tok/s | 39.1 s |
| 131072 | 134,919 | 1,333 tok/s | 101.3 s |
| 250000 | 253,572 | 1,019 tok/s | 249.0 s |

With `--kv-quant q8 --sessions 2`, one word-list prompt per length (hidden
number at the tail; the answer is checked at every length):

| Prompt tokens | Prefill | Decode |
| ---: | ---: | ---: |
| 2,241 | 1,767 tok/s | 35.2 tok/s |
| 8,967 | 1,790 tok/s | 23.3 tok/s |
| 35,871 | 1,652 tok/s | 21.8 tok/s |
| 142,484 | 1,060 tok/s | 12.3 tok/s |

The number hidden in the text was returned at every length.

## KV cache modes

Without speculative decoding, greedy, word-list prompts:

| Mode | Prefill 2K / 8K / 26K | Decode |
| --- | ---: | ---: |
| `f16` | 2,117 / 1,860 / 1,775 tok/s | 40 tok/s |
| `q8` | 2,045 / 1,841 / 1,681 tok/s | 40 tok/s |
| `k8v4` | 2,058 / 1,848 / 1,730 tok/s | 40 tok/s |

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second` (includes reasoning tokens),
Eagle3 on (default):

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| json | 0 | 128 | 51.5 tok/s | 56 / 120 |
| greedy code | 0 | 128 | 47.6 tok/s | 84 / 203 |
| repetitive | 0 | 256 | 63.5 tok/s | 193 / 301 |

With `-c 32768`, 256 tokens, mean of 4 seeds:

| Prompt | Temp | Decode |
| --- | ---: | ---: |
| short story | 0 | 29.0 tok/s |
| short story | 0.4 | 32.6 tok/s |
| fibonacci | 0 | 53.4 tok/s |
| fibonacci | 0.4 | 45.6 tok/s |
| LRU cache | 0 | 64.1 tok/s |
| LRU cache | 0.4 | 36.5 tok/s |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, Eagle3 sidecar on (default). The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up and 2 repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 46.3 | 49.2 | 20.5 / 20.5 ms | 5.53 / 5.54 s | 780 |
| 2 | 4 | 52.2 | 37.9 | 26.7 / 42.1 ms | 7.41 / 11.34 s | 783 |
| 4 | 8 | 64.1 | 20.7 | 48.9 / 64.3 ms | 13.43 / 17.02 s | 783 |
| 8 | 16 | 104.8 | 20.5 | 50.6 / 73.0 ms | 14.53 / 19.30 s | 694 |
