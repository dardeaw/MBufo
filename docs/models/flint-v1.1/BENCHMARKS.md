# Flint v1.1 (39.8B-A2.5B) benchmarks

AMD Strix Halo `gfx1151`, 128 GiB unified memory (120 GiB GTT addressable).
`tools/bench/v2fast_bench.py` for one stream and
`tools/bench/serving_bench.py throughput` for several. Weights:
`Flint-v1.1-UD-Q4_K_XL.gguf` (23.38 GiB) with the
`Flint-DFlash2-Q4_K_M.gguf` (229 MB) drafter (`--draft-tokens 7`),
`--kv-quant f16`, `--think off`.

## llama.cpp comparison

Not supported by llama.cpp.

## Correctness smoke

| Prompt | UD-Q4_K_XL (DFlash2 k=7) |
| --- | --- |
| Capital of France / Japan, one sentence | correct |
| Python IPv4 validator | valid code |
| Traditional-Chinese MoE explanation, 3 sentences | correct, 3 sentences |

Note: Flint v1.1 still emits literal `<think>...</think>` inside `content`
when `--think off` / `reasoning_effort="off"` is requested, because the prompt
renderer does not prefill an empty `<think></think>` block. Smoke checks ran
with `max_tokens=1024` so thinking finished cleanly. Concurrent `C4` coherence
check (`france`, `japan`, `17 * 6`, Python square lambda) returned 4/4 exact
answers under `ForwardBatch`.

## Cold load and memory footprint

| Config | Engine load | Ready (`/health`) | GTT used delta | RSS |
| --- | ---: | ---: | ---: | ---: |
| `--sessions 1 -c 262144` (DFlash2 k=7) | 2.76 s | 3.13 s | 29.77 GiB | 27,102 MiB |
| `--sessions 8 -c 32768` (DFlash2 k=7) | 3.02 s | 3.39 s | 36.39 GiB | 27,285 MiB |

## Single-stream cold prefill, 2K to 258K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung, using the double-buffered
`FlashWmmaDbl32Kernel` (`regs=190`, `spill=0`, 32 waves/WGP on `gfx1151`):

| Target | Actual tokens | Prefill | Wall |
| --- | ---: | ---: | ---: |
| 2048 | 1,577 | 3,393 tok/s | 0.6 s |
| 4096 | 4,049 | 3,653 tok/s | 1.2 s |
| 8192 | 8,209 | 3,351 tok/s | 2.6 s |
| 16384 | 16,915 | 3,026 tok/s | 5.7 s |
| 32768 | 32,323 | 2,666 tok/s | 12.4 s |
| 65536 | 64,536 | 2,026 tok/s | 32.4 s |
| 131072 | 131,138 | 1,353 tok/s | 98.0 s |
| 250000 | 257,803 | 827 tok/s | 312.4 s |

Flint v1.1 uses **14 dense Full/NoPE attention layers** (unlike sparse-index
models such as Qwen4-35B-A3B), so long-context prefill is bound by exact
$O(L^2)$ attention FLOPs. `FlashWmmaDbl32Kernel` raised sustained attention
compute from **28.1 to 36.8 TFLOP/s** (+30.9%, 66% of Strix Halo's measured
55.6 TFLOP/s pure `v_wmma_f32_16x16x16_f16` ceiling), lifting prefill at 64K
from 1,836 to 2,026 tok/s, 128K from 1,177 to 1,353 tok/s (+15.0%), and 250K
from 739 tok/s (246K) to 827 tok/s (258K, ~+17% length-normalized).

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second` (server default temperature `0`),
DFlash2 (`k=7`) vs plain decode (`spec=off`):

| Scenario | Temp | Tokens | DFlash2 k=7 | Plain (`spec=off`) | Draft accepted / proposed |
| --- | ---: | ---: | ---: | ---: | --- |
| prose | 0 | 256 | 48.8 tok/s | 66.8 tok/s | 109 / 1,004 |
| fib | 0 | 256 | 64.1 tok/s | 66.6 tok/s | 144 / 771 |
| json | 0 | 80 | **85.2 tok/s** | 66.9 tok/s | 53 / 196 |
| code | 0 | 128 | **72.8 tok/s** | 65.9 tok/s | 75 / 347 |
| repeat | 0 | 256 | 56.3 tok/s | 66.7 tok/s | 128 / 871 |

Plain decode is flat at 65.9-66.9 tok/s across all five scenarios. Because
`v2fast_bench.py` hits the literal `<think>` preamble on `prose`, `fib`, and
`repeat` (lower draft acceptance than structured `json` or code), DFlash2
trails plain decode on those three short-cap runs while reaching 85.2 tok/s on
`json` and 72.8 tok/s on `code`. On targeted non-`v2fast` prompts without the
preamble mismatch, DFlash2 reached 74.8 tok/s (`math_512`), 83.6 tok/s
(`avl_1024`), and 155.2 tok/s (`quicksort` 32t burst; single 7/7 round
210 tok/s).

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, default prompt (repeat code, then
write an article), 256 output tokens, temp 0, 1 warm-up and 2 repetitions per
level. `ForwardBatch` shares dense weights once across all concurrent lanes
and unions MoE routed experts via `MoeVerifyQ4KQ5KUnique`.

With DFlash2 (`k=7`) on (`C1` runs DFlash2; `C2+` transitions to shared-weight
`ForwardBatch`):

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 91.4 | 97.2 | 10.3 / 10.4 ms | 2.80 / 2.80 s | 1,293 |
| 2 | 4 | 102.7 | 55.3 | 18.2 / 18.9 ms | 4.97 / 5.15 s | 1,283 |
| 4 | 8 | 154.8 | 43.3 | 23.2 / 23.2 ms | 6.59 / 6.62 s | 1,272 |
| 8 | 16 | **192.7** | 27.8 | 37.4 / 38.6 ms | 10.56 / 10.71 s | 1,282 |

With plain decode (`spec=off`) on (`C1-C8` all use `ForwardBatch`):

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 63.8 | 66.1 | 15.2 / 15.2 ms | 4.01 / 4.02 s | 1,332 |
| 2 | 4 | 100.4 | 53.8 | 19.1 / 19.3 ms | 5.08 / 5.10 s | 1,324 |
| 4 | 8 | 153.4 | 42.0 | 24.7 / 25.7 ms | 6.65 / 6.80 s | 1,319 |
| 8 | 16 | **187.6** | 26.0 | 39.4 / 40.8 ms | 10.79 / 10.95 s | 1,153 |

Compared to the earlier serial loop (`C8` 71.9 tok/s DFlash2 / 63.7 tok/s
plain), `ForwardBatch` lifts `C8` aggregate output by **2.68x** (DFlash2) and
**2.95x** (plain) while cutting `C8` ITL p50 from 92.3 / 122.2 ms down to
37.4 / 39.4 ms.

## Long-context verify attention (`FlashSinkVerifySplitKernel128`)

Coalesced 4-warp / 8 KB LDS multi-token verify attention (`n <= 8` tokens share
one K/V cache read) reduced round latency on real ~11K-21K OpenCode-length
prompts:

| Prompt length | v1 (1-warp, no LDS) | v2 (4-warp, 8 KB LDS) |
| --- | ---: | ---: |
| ~13.4K (`p=13,424`) | 68.0 ms/round (`28.7 tok/s`) | **47.9 ms/round (`41.1 tok/s`)** |
| ~21.2K (`p=21,224`) | 86.1 ms/round (`20.9 tok/s`) | **53.9 ms/round (`42.8 tok/s`)** |

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder
--tool-lengths 0,2048,8192` passes (semantic 3/3, tools no-op 3/3, tool ladder
9/9, RAM prefix cache 6/6) with DFlash2 (`k=7`), `FlashWmmaDbl32Kernel`,
`ForwardBatch`, and native `ToolFormat::kFlint` XML tool-call constraints on.
