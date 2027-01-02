# Mistral 5 Nano (95B-A7B Preview) benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. `tools/bench/v2fast_bench.py` for one
stream and `tools/bench/serving_bench.py throughput` for several. Weights: `MXFP4_MOE` with the
Q8_0 MTP sidecar, `--kv-quant q8`. Default thinking
is on, so decode counts reasoning tokens. Raw data:
[bench-MXFP4_MOE.json](artifacts/bench-MXFP4_MOE.json).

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
| 2048 | 1,689 | 1,894 tok/s | 0.9 s |
| 4096 | 3,983 | 1,975 tok/s | 2.1 s |
| 8192 | 8,328 | 1,871 tok/s | 4.5 s |
| 16384 | 16,420 | 2,191 tok/s | 7.5 s |
| 32768 | 32,808 | 2,189 tok/s | 15.1 s |
| 65536 | 65,515 | 2,096 tok/s | 31.4 s |
| 131072 | 127,211 | 2,048 tok/s | 62.2 s |
| 250000 | 250,038 | 1,930 tok/s | 129.8 s |

Prefill stays between 1,871 and 2,191 tok/s from 2K to 250K tokens. A prompt of up to
32,768 tokens runs in one pass. The 8K row is the first prompt over 4,096 tokens after the
load and includes mapping the wide scratch once. Prompts under about 1K tokens read lower
because of fixed per-pass cost.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, MTP on:

| Scenario | Temp | Tokens | Decode (median of 3) | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | 0.4 | 256 | 54.1 tok/s | 116 / 223 |
| fibonacci | 0.4 | 256 | 71.1 tok/s | 160 / 217 |
| json | 0 | 107 | 75.9 tok/s | 64 / 104 |
| greedy code | 0 | 256 | 78.4 tok/s | 155 / 219 |
| repetitive | 0 | 256 | 69.5 tok/s | 139 / 232 |

The same prompts as `v2fast_bench.py`, with a 256-token limit in every row; the JSON answer
ends by itself. Without MTP, decode is 38-40 tok/s.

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
| 1 | 2 | 92.0 | 101.4 | 9.93 / 9.98 ms | 2.78 / 2.80 s | 814 |
| 2 | 4 | 120.2 | 70.7 | 15.08 / 15.70 ms | 4.21 / 4.40 s | 796 |
| 4 | 8 | 127.1 | 39.0 | 28.16 / 29.30 ms | 7.86 / 8.08 s | 761 |
| 8 | 16 | 148.8 | 25.6 | 44.06 / 48.23 ms | 13.03 / 13.96 s | 798 |

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192,16384` passes (tool ladder 12/12) with MTP on.
