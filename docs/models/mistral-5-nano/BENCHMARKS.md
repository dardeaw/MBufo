# Mistral 5 Nano (95B-A7B Preview) benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. `tools/bench/v2fast_bench.py` for one
stream and `tools/bench/serving_bench.py throughput` for several. Weights: `MXFP4_MOE` with the
Q8_0 MTP sidecar, `--kv-quant q8`, thinking off.

## llama.cpp comparison

Not supported by llama.cpp.

## Correctness smoke (both quantizations)

| Prompt | MXFP4_MOE | UD-Q4_K_XL |
| --- | --- | --- |
| Capital of France / Japan, one sentence | correct | correct |
| Python IPv4 validator | valid code | valid code |
| Traditional-Chinese MoE explanation, 3 sentences | correct, 3 sentences | not run |

Greedy output is byte-identical between plain and MTP decoding.

## Single-stream cold prefill, 2K to 246K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung:

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,689 | 2,040 tok/s | 0.9 s |
| 4096 | 3,864 | 2,021 tok/s | 2.0 s |
| 8192 | 8,600 | 1,982 tok/s | 4.4 s |
| 16384 | 15,694 | 2,114 tok/s | 7.5 s |
| 32768 | 35,314 | 2,012 tok/s | 17.7 s |
| 65536 | 61,805 | 2,147 tok/s | 29.0 s |
| 131072 | 133,093 | 2,079 tok/s | 64.3 s |
| 250000 | 246,276 | 1,957 tok/s | 126.3 s |

Prefill is flat at about 2.0-2.1K tok/s from 2K to 246K tokens (spread
1,957-2,147, +-5%). Prompts under about 1K tokens read lower (1.2-1.8K tok/s)
because of fixed per-pass cost, not throughput.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, MTP on:

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 48.8 tok/s | 118 / 300 |
| fibonacci | 0.4 | 256 | 65.1 tok/s | 161 / 251 |
| json | 0 | 103 | 79.1 tok/s | 63 / 96 |
| greedy code | 0 | 128 | 70.9 tok/s | 71 / 115 |
| repetitive | 0 | 256 | 65.7 tok/s | 135 / 237 |

Without MTP, decode is 38 tok/s.

## Single-stream decode after a long prompt

`-c 262144 --sessions 1 --kv-quant q8`, temperature 0, 300 output tokens, one request
per row ([raw data](artifacts/long-context-compare-MXFP4_MOE.json)):

| Prompt tokens | Draft | Decode |
| ---: | --- | ---: |
| 20,441 | MTP | 66.0 tok/s |
| 30,424 | MTP | 62.2 tok/s |
| 127,547 | MTP | 63.6 tok/s |
| 20,441 | off | 37.9 tok/s |
| 87,554 | off | 36.9 tok/s |

Each sparse-attention layer decodes only the rows it attends to (at most 2,048) from
the quantized KV cache, so attention time does not grow with the context.

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, MTP sidecar on. The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up and 2 repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 98.2 | 108.8 | 9.3 / 9.3 ms | 2.61 / 2.61 s | 808 |
| 2 | 4 | 131.1 | 76.1 | 13.8 / 14.2 ms | 3.90 / 3.91 s | 812 |
| 4 | 8 | 143.1 | 46.7 | 24.0 / 25.7 ms | 6.98 / 7.17 s | 794 |
| 8 | 16 | 145.2 | 28.3 | 40.8 / 45.7 ms | 13.33 / 14.09 s | 787 |

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192` passes (tool ladder 9/9) with MTP on.
