# Hy4-Flash benchmarks

AMD Strix Halo `gfx1151`, 120 GiB GTT unified memory, `tools/bench/v2fast_bench.py --phase all`
and `tools/bench/serving_bench.py throughput`.
Weights:
`Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf` (+ Engram shard 2 `F8_E4M3` on local NVMe) +
`AngelSlim/Hy4-flash-DFly2-B6` (`model.safetensors`, KV/Index share, `conf = 0`, `anchor = 0`),
`--kv-quant f16` (native fallback), `-c 262144` (`--sessions 1`) / `-c 8192` (`--sessions 8`),
thinking off for `v2fast_bench.py`.


> **Note:** Subsequent shared `hy4_flash` engine optimizations (`KLoop::kAhead = 1`, double-buffered `regw_q8_ag_kernel`, `dense_q8_wo_kernel`, fused-Q `MlaPrefill32_T32_2WG`, and balanced multi-pass chunking) are benchmarked on [Hy4.1-Flash](../hy4.1-flash/BENCHMARKS.md). The Hy4-Flash numbers below remain from its original measured run.

## Memory footprint & cold load

| Configuration | Resident / Used | Free GTT | Cold load |
| --- | ---: | ---: | ---: |
| `--sessions 1 -c 262144` + DFly2-B6 | 105,565 / 122,880 MiB | ~16.9 GiB | 17.8 s |
| `--sessions 8 -c 8192` + DFly2-B6 | 109,291 / 122,880 MiB | ~13.3 GiB | 21.7 s |

Target model weights occupy `90.91 GiB` resident (41 MoE routers kept in BF16 with pre-converted FP16 copy in the second half of the allocation,
103 MiB LM-head screening sketch, built-in `nextn` 3.71 GiB layer stays on disk);
DFly2-B6 adds `1,950.99 MiB`.

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung (default runtime configuration,
`kMaxChunk = 8192`):

| Target | Actual tokens | Prefill | Wall | Notes |
| --- | ---: | ---: | ---: | --- |
| 2048 | 1,624 | 872.6 tok/s | 1.9 s | Single pass (`overlap_shared` active for `n < 4096`) |
| 4096 | 4,128 | 968.6 tok/s | 4.4 s | Single pass |
| 8192 | 8,214 | 961.2 tok/s | 8.6 s | 2 passes (`8,192 + 22` tail) |
| 16384 | 16,389 | 948.1 tok/s | 17.3 s | 3 passes (`8,192 + 8,192 + 5` tail) |
| 32768 | 33,226 | 927.0 tok/s | 35.9 s | 5 passes (`4 x 8,192 + 458` tail) |
| 65536 | 65,525 | 889.0 tok/s | 73.8 s | 8 passes |
| 131072 | 125,294 | 835.3 tok/s | 150.1 s | 16 passes |
| 250000 | 250,029 | 752.6 tok/s | 332.3 s | 31 passes |

Single-pass `8K` (`n = 8,174`, fits within `kMaxChunk = 8192` without a tail pass) reaches
`980.3–1,013.4 tok/s` (`8.07–8.34 s` warm-to-cold range). Diverse source-code prompts reach
`980.1 tok/s` at `n = 5,884` and `975.2 tok/s` at `n = 7,963`.

Key prefill kernels enabled by default on `gfx1151`:

- `MlaPrefill32_T32_2WG` (`kTile = 32`, `no-real-true16`, `exp2f`, `__launch_bounds__(256, 4)`).
- `MlaAbsorbT` (fused `q_rope`, reusing `xs` LDS for RoPE `cos/sin`).
- `IndexerScoreWmma` (WMMA FP16 sparse indexer scoring; standalone `n = 4096` x 11 layers: `326 -> 26 ms`, `cos = 0.99999995`, `inf_mismatch = 0`).
- `KLoop` XOR-swizzled `kPitch = 64` FP16 staging (32 KiB double-buffer in `dense_f16_kernel`).
- `regw_q8_ag_kernel` (`attn_gate`, `cr = 4, ct = 8`) and `regw_f16_kernel` (FP16 routers).
- `RouteFast512` (single-wave32 exact tie-broken top-16 routing), BF16 `s.h` hyper-connection residual (`HcMixVec8_BF16` + `HcApplyVec8_BF16`), and FP16 batched intermediates (`s.q`, `s.gate`, `s.ffn_a`, `s.y`, `s.shared` for `n >= 4096` non-Engram boundaries; override with `HY4_HC_BF16=0` or `HY4_NO_OVERLAP=0`).

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, DFly2-B6 on via
`DecodeSpeculativeImpl()` (server default sampling):

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | default | 256 | 19.08 tok/s | 119 / 680 (17.5%) |
| fibonacci | default | 256 | 45.53 tok/s | 201 / 273 (73.6%) |
| json | default | 26 | 32.91 tok/s | 20 / 40 (50.0%) |
| greedy code | default | 128 | 52.42 tok/s | 103 / 122 (84.4%) |
| repetitive | default | 30 | 31.71 tok/s | 22 / 50 (44.0%) |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 8192`, kv f16, DFly2-B6 (`--speculative dspark`). The
tool's default prompt (repeat code, then write an article), 256 output tokens,
temp 0, 1 warm-up (`DecodeSpeculativeImpl()` enabled for C1 and batched C2-C8):

| Concurrency | Requests | Output tok/s (aggregate) | Aggregate tok/s (incl. prompt) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s | Draft accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 25.53 | 45.58 | 24.48 | 40.51 / 40.56 ms | 10.98 / 10.99 s | 379.26 | 489 / 1368 (35.7%) |
| 2 | 6 | 32.33 | 57.72 | 19.18 | 52.33 / 64.12 ms | 14.56 / 17.56 s | 371.29 | 987 / 2711 (36.4%) |
| 4 | 12 | 43.82 | 78.23 | 12.62 | 81.06 / 90.12 ms | 22.56 / 24.50 s | 371.59 | 1797 / 3991 (45.0%) |
| 8 | 24 | 59.69 | 106.55 | 9.05 | 119.12 / 128.36 ms | 33.16 / 34.31 s | 373.44 | 2625 / 3748 (70.0%) |

## Direct DFly2-B6 speculative parity & depth sweep (standalone harness)

Measured directly against `hy4_flash::Model` + `Drafter` (`max_ctx = 4096`,
4 distinct coding prompts, `384 tok/stream`, greedy `temp = 0`).
Greedy parity vs AR: **`256 / 256`**.

| Concurrency | Mode | Wall (s) | Wall tok/s | Decode tok/s | Slowest tok/s | Accepted / Drafted | tok/round |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | blind-5 | 17.72 | 21.66 | 22.02 | 21.66 | 211 / 865 (24.4%) | 2.22 |
| C1 | fixed-2 | 14.73 | 26.06 | 26.59 | 26.06 | 188 / 392 (48.0%) | 1.96 |
| C2 | fixed-2 | 20.87 | 36.79 | 37.73 | 18.40 | 392 / 750 (52.3%) | 2.05 |
| C3 | jplan-0.35 | 27.71 | 41.57 | 42.85 | 13.86 | 552 / 1034 (53.4%) | 1.93 |
| C4 | fixed-2 | 33.61 | 45.70 | 47.20 | 11.43 | 771 / 1524 (50.6%) | 2.02 |
