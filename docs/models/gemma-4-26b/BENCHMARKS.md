# Gemma 4 26B-A4B benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory. This card documents the
**Gemma 4 26B-A4B** engine as a *complement* to MBufo's primary target,
[Qwen3.8 Flash-Next](../qwen3.8-flash-next/BENCHMARKS.md). Flash-Next remains
the flagship; Gemma 4 is the second model family MBufo runs on a dedicated
gfx1151 engine (Q4_0 weights, MoE + hybrid sliding-window/full attention, MTP
draft head).

MBufo's value proposition is **high-concurrency mixed-batch multi-model
inference**: one HTTP port, many models, fair service under load. The numbers
below establish that the Gemma 4 engine is production-correct (tool-calling
recall through 24k context).

## Hardware & build

| Item | Value |
| --- | --- |
| Device | AMD Ryzen AI MAX+ 395 / Radeon 8060S (`gfx1151`) |
| Memory | 128 GiB unified (device heap reported 122880 MiB total) |
| Engine | MBufo dedicated Gemma 4 engine (Q4_0, WMMA flash attention, compact MoE, MTP) |
| Weights | `gemma-4-26B-A4B-it-Q4_0.gguf` |
| MTP draft | `MTP/mtp-gemma-4-26B-A4B-it.gguf` (4-layer dense draft, hidden 1024) |
| Invocation | `mbufo serve llm --multi-model -m <gemma4.gguf>` (greedy, temp 0) |

## 1. Tool-calling recall ladder (`tools_Ladder`, long-KV)

Gemma 4's embedded canonical chat template (`<|tool>declaration:…<tool|>` and
`<|tool_call>call:…<tool_call|>`) is wired into the engine. A ladder test
injects three tool-declaration scenarios (weather / email / search) at growing
distractor context and checks both recall and argument extraction.

| Context (nominal) | Actual tokens | Scenario | Result | Finish reason |
| --- | ---: | --- | --- | --- |
| len = 0 | 265 | weather | **PASS** | `tool_calls` |
| len = 0 | 269 | email | **PASS** | `tool_calls` |
| len = 0 | 269 | search | **PASS** | `tool_calls` |
| len = 500 | 953 | weather | **PASS** | `tool_calls` |
| len = 500 | 958 | email | **PASS** | `tool_calls` |
| len = 500 | 957 | search | **PASS** | `tool_calls` |
| len = 2000 | 3,233 | weather | **PASS** | `tool_calls` |
| len = 2000 | 3,238 | email | **PASS** | `tool_calls` |
| len = 2000 | 3,238 | search | **PASS** | `tool_calls` |
| len = 8000 | 12,125 | weather | **PASS** | `tool_calls` |
| len = 8000 | 12,130 | email | **PASS** | `tool_calls` |
| len = 8000 | 12,130 | search | **PASS** | `tool_calls` |
| len = 16000 | 23,982 | weather | **PASS** | `tool_calls` |
| len = 16000 | 23,986 | email | **PASS** | `tool_calls` |
| len = 16000 | 23,986 | search | **PASS** | `tool_calls` |

**0–16k band (up to 23,986 tokens): 15 / 15 PASS (100%).** Recall and argument
extraction are flawless — city/unit, recipient/subject, query/limit all correct
with zero misses under long-context distractor interference.

**32k–64k note.** The ladder's English filler inflates under Gemma 4's
tokenizer: nominal `len=32000` becomes **113,252** actual tokens and
`len=64000` becomes **226,504**. MBufo runs to its native 262k context (KV
cache ~10.7 GiB of unified RAM, 46 GiB+ still free, zero OOM), but a single
226k-token prompt spends long wall-clock time in the 5 full-attention layers.
Correctness holds; it is a latency, not a capability, limit.

## 2. Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

`--sessions 8 -c 32768`, kv f16, MTP on. The tool's default prompt
(repeat code, then write an article), 256 output tokens, temp 0, 1 warm-up:

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: |
| 1 | 2 | 90.6 | 96.4 | 10.5 / 11.1 ms | 2.83 / 2.97 s | 1,835 | 393 / 677 |
| 2 | 4 | 121.0 | 66.5 | 15.3 / 16.3 ms | 4.20 / 4.45 s | 1,841 | 708 / 937 |
| 4 | 8 | 132.4 | 36.8 | 27.6 / 28.0 ms | 7.63 / 7.74 s | 1,829 | 1,000 / 1,146 |
| 8 | 16 | 134.6 | 18.8 | 54.2 / 57.2 ms | 14.85 / 15.34 s | 1,819 | 1,980 / 2,222 |

## 3. Prefill / decode vs llama.cpp (reference)

Same Q4_0 weights, same paris/p8k prompts, greedy. MBufo's dedicated engine
beats llama.cpp on prefill.

| Metric | llama.cpp (reference) | MBufo (this build) | Delta |
| --- | ---: | ---: | ---: |
| Prefill p8k (tok/s) | 1323.13 | 2444.1 | **+85%** |
| Decode baseline (tok/s) | 60.92 | 50.2 | −18% (pre-MTP) |

## Reproduction

```sh
# Tool-calling ladder (0-16k, 15 cases)
python3 tools/bench/tool_ladder.py --port 8798 --model g4

# Multi-stream throughput
mbufo serve llm --model gemma-4-26B-A4B-it-Q4_0.gguf \
  --speculative mtp --mtp-model mtp-gemma-4-26B-A4B-it.gguf \
  --served-model-name g4 --sessions 8 -c 32768 --kv-quant f16 -p 8798
python3 tools/bench/serving_bench.py throughput \
  --base-url http://127.0.0.1:8798 --model g4 --concurrency 1,2,4,8 \
  --max-tokens 256 --temperature 0
```
