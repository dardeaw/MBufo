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
| prose | 0 | 256 | 62.9 tok/s | 66.8 tok/s | 141 / 779 |
| fib | 0 | 256 | **110.3 tok/s** | 66.6 tok/s | 190 / 451 |
| json | 0 | 80 | **124.7 tok/s** | 66.9 tok/s | 62 / 133 |
| code | 0 | 128 | **86.7 tok/s** | 65.9 tok/s | 84 / 296 |
| repeat | 0 | 256 | **70.6 tok/s** | 66.7 tok/s | 153 / 703 |

Plain decode is flat at 65.9-66.9 tok/s across all five scenarios. With the
`lane.start_pos = L` DFlash2 alignment fix (pending anchor placed at `L`
instead of overwriting `L - 1`), `Flint-DFlash2-Q4_K_M.gguf` reaches 42-47%
acceptance on `fib` / `json`, 54% on `serving_bench` `C1` (`402 / 744`), and
47.7% (`116.3 tok/s`) on `avl_512` — matching published BF16 SGLang
acceptance lengths (3.49-4.53) and outperforming `Flint-DFlash2-Q8_0.gguf`
across every scenario.

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 32768`, kv f16, default prompt (repeat code, then
write an article), 256 output tokens, temp 0, 1 warm-up and 2 repetitions per
level. `ForwardBatch` shares dense weights once across all concurrent lanes
and unions MoE routed experts via `MoeVerifyQ4KQ5KUnique`.

With DFlash2 (`k=7`) on (`C1-C8` all run merged DFlash2 drafting via `ProposeBlocks`, `VerifyBatch`, and `PrimeRowsBatch`; `C2` caps draft width at `k=3` so `total_rows <= 8` stays on `MoeVerifyQ4KQ5KUnique`):

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s | Draft accept |
| --- | ---: | ---: | ---: | --- | --- | ---: | --- |
| 1 | 3 | **113.5** | 123.2 | 8.2 / 8.3 ms | 2.24 / 2.28 s | 1,310 | 602 / 1,135 (53.0%) |
| 2 | 6 | **129.4** | 73.3 | 13.7 / 14.5 ms | 3.83 / 4.08 s | 1,309 | 1,046 / 1,445 (72.4%) |
| 4 | 12 | **180.1** | 51.9 | 19.4 / 20.5 ms | 5.61 / 5.90 s | 1,291 | 2,342 / 4,534 (51.7%) |
| 8 | 24 | **218.0** | 33.7 | 31.0 / 32.8 ms | 8.95 / 9.47 s | 1,300 | 4,682 / 8,960 (52.3%) |

With plain decode (`spec=off`) on (`C1-C8` all use `ForwardBatch`):

| Concurrency | Requests | Output tok/s (aggregate) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| 1 | 2 | 63.8 | 66.1 | 15.2 / 15.2 ms | 4.01 / 4.02 s | 1,332 |
| 2 | 4 | 100.4 | 53.8 | 19.1 / 19.3 ms | 5.08 / 5.10 s | 1,324 |
| 4 | 8 | 153.4 | 42.0 | 24.7 / 25.7 ms | 6.65 / 6.80 s | 1,319 |
| 8 | 16 | **187.6** | 26.0 | 39.4 / 40.8 ms | 10.79 / 10.95 s | 1,153 |

Concurrent `C4` coherence under merged DFlash2 passed 4/4 exact answers (`paris`, `tokyo`, `102`, `lambda x: x**2`), and `tools/ci/verify_live_gate.py --suites discovery,text,draft --expect-speculative dflash2` passed 11/11 including `concurrent_draft_execution` (`C2 draft_tokens=(205,198) accepted=(65,92)`).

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
