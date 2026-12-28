# Hy4.1-Flash benchmarks

AMD Strix Halo `gfx1151`, 120 GiB GTT unified memory, `tools/bench/v2fast_bench.py --phase all`
and `tools/bench/serving_bench.py throughput`.
Weights: `Hy4.1-flash-Q4_K_M-00001-of-00002.gguf` (+ Engram shard 2 `F8_E4M3` on local NVMe) +
`AngelSlim/Hy4-flash-DFly2-B6` (`model.safetensors`, KV/Index share, default `--draft-tokens 5`),
`--kv-quant f16` (native fallback), `-c 262144` (`--sessions 1`) / `-c 8192` (`--sessions 8`),
default runtime configuration (no `HY4_*` env overrides).

## Memory footprint & cold load

| Configuration | Resident / Used | Free GTT | Cold load |
| --- | ---: | ---: | ---: |
| `--sessions 1 -c 262144` + DFly2-B6 | 105,553 / 122,880 MiB | ~16.9 GiB | 19.7 s |
| `--sessions 8 -c 8192` + DFly2-B6 | 109,291 / 122,880 MiB | ~13.3 GiB | 20.5 s |

Target model weights occupy `90.91 GiB` resident (41 MoE routers kept in BF16 with
pre-converted FP16 copy, 103 MiB LM-head screening sketch, built-in `nextn` BF16
`6.97 GiB` layer stays on disk).

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, balanced multi-pass chunking (`kMaxChunk = 8192`):

| Target | Actual tokens | Prefill | Wall | Notes |
| --- | ---: | ---: | ---: | --- |
| 2048 | 1,599 | 886.3 tok/s | 1.9 s | Single pass (`overlap_shared` active for `n < 4096`) |
| 4096 | 4,132 | 976.3 tok/s | 4.3 s | Single pass |
| 8192 | 8,349 | 950.3 tok/s | 8.8 s | Balanced 2 passes (`4,175 + 4,174`) |
| 16384 | 16,388 | 956.5 tok/s | 17.2 s | Balanced 3 passes (`5,463 + 5,463 + 5,462`) |
| 32768 | 31,270 | 933.7 tok/s | 33.6 s | Balanced 4 passes |
| 65536 | 67,557 | 898.0 tok/s | 75.3 s | Balanced 9 passes |
| 131072 | 129,063 | 841.6 tok/s | 153.4 s | Balanced 16 passes |
| 250000 | 257,723 | 762.1 tok/s | 338.3 s | Balanced 32 passes |

Single-pass `8K` source-code prompts (`n = 8,146`) measure `939.7–954.1 tok/s`
(`8.60–8.73 s`) at sustained clocks (`~2.3 GHz / 111 W`), with cool/boost peaks up to
`1,021.7 tok/s` (`n = 7,959`, `7.85 s`). A 21,016-token C++ summary prompt completes
at `937.5 tok/s`.

Key prefill kernels enabled by default on `gfx1151`:

- `KLoop::kAhead = 1` (reduces `Q6_K` routed VGPR pressure `196 -> 188`, lifting occupancy `7 -> 8` waves/SIMD and `Q4_K` `8 -> 9`).
- `regw_q8_ag_kernel` with double-buffered `Q8_0` block loads, dispatched for SWA/DSA `attn_gate` (`m >= 8192, k == 3072`) and SWA `wq_b` (`m >= 16384, k == 1024`).
- `dense_q8_wo_kernel` (specialized `Q8_0` output projection without gate/`w2`/chunk div-mod overhead).
- `MlaPrefill32_T32_2WG` (fused-Q WMMA scoring, `no-real-true16`, `exp2f`, `__launch_bounds__(256)`).
- Balanced multi-pass prompt chunking in `Session::Evaluate` (eliminates tiny tail passes such as `8,192 + 22`).
- `routed_f16_kernel` (`__launch_bounds__(kThreads)`), `MlaAbsorbT` (fused `q_rope`), `IndexerScoreWmma`, `RouteFast512`, and BF16 `iHC` residual with FP16 intermediates for `n >= 4096`.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, DFly2-B6 on via `DecodeSpeculativeImpl()`
(default `--draft-tokens 5`):

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | default | 256 | 21.11 tok/s | 133 / 606 (21.9%) |
| fibonacci | default | 256 | 48.16 tok/s | 202 / 266 (75.9%) |
| json | default | 33 | 26.23 tok/s | 22 / 65 (33.8%) |
| greedy code | default | 128 | 50.07 tok/s | 102 / 129 (79.1%) |
| repetitive | default | 201 | 57.41 tok/s | 168 / 170 (98.8%) |

### Draft-depth note (`DFly2-B6` on `Hy4.1-Flash`)

Until `Hy4.1-flash-DFly2.1-B8` is published, `--draft-tokens 5` gives the best
code/JSON balance; `--draft-tokens 3` trades code speed for faster prose:

| `--draft-tokens` | Prose | Code | JSON |
| ---: | ---: | ---: | ---: |
| 3 | 22.17 tok/s (81/327) | 41.83 tok/s (136/167) | 34.55 tok/s (115/183) |
| 5 (default) | 19.03 tok/s (85/520) | 46.75 tok/s (150/205) | 36.01 tok/s (128/240) |
| 7 | 16.89 tok/s (85/520) | 42.19 tok/s (150/205) | 33.83 tok/s (128/240) |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 8192`, kv f16, DFly2-B6 (`--speculative dspark`), default
prompt (repeat code, then write an article), 256 output tokens, temp 0, 1 warm-up:

| Concurrency | Requests | Output tok/s (aggregate) | Aggregate tok/s (incl. prompt) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s | Draft accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 29.43 | 53.81 | 31.52 | 31.20 / 32.37 ms | 8.70 / 8.99 s | 382.68 | 358 / 762 (47.0%) |
| 2 | 4 | 38.31 | 69.44 | 21.65 | 45.81 / 49.32 ms | 12.92 / 13.81 s | 384.91 | 710 / 1551 (45.8%) |
| 4 | 8 | 54.22 | 98.70 | 15.91 | 62.50 / 66.00 ms | 18.37 / 19.28 s | 382.74 | 1308 / 2231 (58.6%) |
| 8 | 16 | 64.07 | 116.13 | 9.22 | 108.45 / 111.42 ms | 31.34 / 32.06 s | 341.49 | 1872 / 2327 (80.4%) |

## Hy4 family side-by-side (`Q4_K_M`, DFly2-B6)

| Metric | Hy4-Flash Q4_K_M | Hy4.1-Flash Q4_K_M |
| --- | ---: | ---: |
| Prefill 2K | 872.6 tok/s | **886.3 tok/s** |
| Prefill 4K | 968.6 tok/s | **976.3 tok/s** |
| Prefill 8K | **961.2 tok/s** | 950.3 tok/s |
| Prefill 16K | 948.1 tok/s | **956.5 tok/s** |
| Prefill 32K | 927.0 tok/s | **933.7 tok/s** |
| Prefill 64K | 889.0 tok/s | **898.0 tok/s** |
| Prefill 128K | 835.3 tok/s | **841.6 tok/s** |
| Prefill 250K | 752.6 tok/s | **762.1 tok/s** |
| Decode prose | 19.08 tok/s | **21.11 tok/s** |
| Decode fibonacci | 45.53 tok/s | **48.16 tok/s** |
| Decode json | **32.91 tok/s** | 26.23 tok/s |
| Decode greedy code | **52.42 tok/s** | 50.07 tok/s |
| Decode repetitive | 31.71 tok/s | **57.41 tok/s** |
| C1 output / agg | 25.53 / 45.58 tok/s | **29.33 / 52.58 tok/s** |
| C2 output / agg | 32.33 / 57.72 tok/s | **36.66 / 65.74 tok/s** |
| C4 output / agg | 43.82 / 78.23 tok/s | **53.42 / 95.78 tok/s** |
| C8 output / agg | 59.69 / 106.55 tok/s | **64.07 / 116.13 tok/s** |

*Hy4-Flash values are from its original benchmark run prior to the shared `KLoop::kAhead = 1`,
double-buffered `regw_q8_ag_kernel`, `dense_q8_wo_kernel`, fused-Q `MlaPrefill32_T32_2WG`,
and balanced chunking optimizations measured on Hy4.1-Flash.*

## Verification suite

`tools/bench/verify_suite.py --suites semantic,tools_noop,tool_ladder --tool-lengths 0,2048`
passes (`semantic` 3/3, `tools_noop` 3/3, `tool_ladder` 6/6, `cache=ram` 3/3) with DFly2-B6
and mixed batching enabled. Four-way concurrent greedy parity (`MBUFO_MIXED_BATCH=1` vs `0`)
matches 4/4 exact byte-identical outputs.
