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
1 warm-up:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 64.0 | 69.5 | 14.4 / 14.4 ms | 4.00 / 4.00 s | 702 |
| 2 | 4 | 83.3 | 47.0 | 21.5 / 21.8 ms | 6.13 / 6.21 s | 677 |
| 4 | 20 | 99.5 | 29.2 | 35.9 / 37.8 ms | 10.14 / 10.34 s | 673 |
| 8 | 40 | 112.5 | 17.1 | 62.8 / 67.4 ms | 17.78 / 18.33 s | 685 |

## DFlash2 against MTP

Same target file, `-c 32768 --sessions 4 --kv-quant q8`,
thinking off, 400 output tokens, one run per draft on an otherwise idle
machine. Drafts: `Qwen3.8-Flash-Next-DFlash2-Q4_K_M` and
`mtp-Qwen3.8-Flash-Next-shared-Q8_0`. Geometric mean of each request's decode
tok/s over eight prompts (code, Chinese, JSON, math, prose, C++, SQL,
explanation); four at a time in the C4 rows.

| Case | MTP | DFlash2 | Change |
| --- | ---: | ---: | ---: |
| 1 request, sampled (7 prompts) | 46.8 | 64.0 | +37% |
| 1 request, greedy | 57.7 | 68.4 | +19% |
| 4 requests, sampled, each | 20.4 | 23.4 | +15% |
| 4 requests, greedy, each | 25.1 | 27.0 | +8% |
| 15.7K-token prompt, greedy (2 prompts) | 48.6 | 56.9 | +17% |

The first row leaves out the C++ prompt, whose sampled answer stopped after 44
tokens with MTP. Least free memory during the run was 27.0 GB with MTP and
34.8 GB with DFlash2.

Greedy text is not always the same as without a draft on this file, with either
draft: of eight single requests, MTP matched plain decoding on three and
DFlash2 on one. Each first difference was between two likely next tokens.
