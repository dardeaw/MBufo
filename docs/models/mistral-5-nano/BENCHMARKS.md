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

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, MTP sidecar on. The tool's
default prompt (repeat code, then write an article), 256 output tokens, temp 0,
1 warm-up and 2 repetitions per level:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 70.8 | 76.3 | 13.2 / 13.3 ms | 3.62 / 3.66 s | 802 |
| 2 | 4 | 89.0 | 52.7 | 19.3 / 20.7 ms | 5.42 / 5.77 s | 802 |
| 4 | 8 | 99.6 | 29.9 | 34.8 / 36.4 ms | 9.88 / 10.28 s | 801 |
| 8 | 16 | 143.3 | 21.1 | 47.9 / 48.3 ms | 14.24 / 14.33 s | 800 |

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192` passes (tool ladder 9/9) with MTP on.
