# Hy4-Flash benchmarks

AMD Strix Halo `gfx1151`, 120 GiB GTT unified memory, `tools/bench/v2fast_bench.py --phase all`
and `tools/bench/serving_bench.py throughput`.
Weights:
`Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf` (+ Engram shard 2 `F8_E4M3` on local NVMe) +
`AngelSlim/Hy4-flash-DFly2-B6` (`model.safetensors`, KV/Index share, `conf = 0`, `anchor = 0`),
`--kv-quant f16` (native fallback), `-c 262144` (`--sessions 1`) / `-c 8192` (`--sessions 8`),
thinking off for `v2fast_bench.py`, `IndexerScoreWmma` enabled on `gfx1151`.

## Memory footprint & cold load

| Configuration | Resident / Used | Free GTT | Cold load |
| --- | ---: | ---: | ---: |
| `--sessions 1 -c 262144` + DFly2-B6 | 105,565 / 122,880 MiB | ~16.9 GiB | 17.8 s |
| `--sessions 8 -c 8192` + DFly2-B6 | 109,291 / 122,880 MiB | ~13.3 GiB | 21.7 s |

Target model weights occupy `90.91 GiB` resident (41 MoE routers kept in BF16,
103 MiB LM-head screening sketch, built-in `nextn` 3.71 GiB layer stays on disk);
DFly2-B6 adds `1,950.99 MiB`.

## Single-stream cold prefill, 2K to 250K (`v2fast_bench.py`, `-c 262144`, `--sessions 1`)

Unique-nonce filler (no prefix reuse), `max_tokens=1`, server-side
`prompt_tokens_per_second`, one request per rung (`IndexerScoreWmma` active):

| Target | Actual tokens | Prefill | Wall | Baseline (FP32 indexer) | Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1,623 | 718.4 tok/s | 2.3 s | 711.5 tok/s | +1.0% |
| 4096 | 4,003 | 780.2 tok/s | 5.2 s | 764.8 tok/s | +2.0% |
| 8192 | 8,163 | 783.0 tok/s | 10.5 s | 726.7 tok/s | +7.7% |
| 16384 | 16,858 | 753.9 tok/s | 22.4 s | 694.8 tok/s | +8.5% |
| 32768 | 32,248 | 746.4 tok/s | 43.3 s | 594.1 tok/s | **+25.6%** |
| 65536 | 66,505 | 727.6 tok/s | 91.5 s | 528.2 tok/s (51K tok) | **+37.8%** |
| 131072 | 129,136 | 700.1 tok/s | 184.5 s | — | — |
| 250000 | 249,982 | 639.9 tok/s | 390.8 s | — | — |

Standalone `hy4_indexer_score` microbenchmark (`n = 4096` tokens x 11 layers):
`326 -> 26 ms` at 4K (**12.5x**), `1,311 -> 101 ms` at 16K (**13.0x**),
`2,619 -> 206 ms` at 32K (**12.7x**), `4,809 -> 405 ms` at 65K (**11.9x**).
Numerical parity vs CPU FP32 reference: `cos = 0.99999995`, `inf_mismatch = 0`,
`max_abs = 0.007814`.

## Single-stream decode scenarios (`v2fast_bench.py --phase decode`)

Server-side `completion_tokens_per_second`, DFly2-B6 on via
`DecodeSpeculativeImpl()` (server default sampling):

| Scenario | Temp | Tokens | Decode | Draft accepted / proposed |
| --- | ---: | ---: | ---: | --- |
| prose | default | 256 | 19.77 tok/s | 124 / 646 (19.2%) |
| fibonacci | default | 256 | 45.84 tok/s | 201 / 273 (73.6%) |
| json | default | 57 | 30.04 tok/s | 39 / 95 (41.1%) |
| greedy code | default | 128 | 52.48 tok/s | 103 / 122 (84.4%) |
| repetitive | default | 29 | 44.07 tok/s | 24 / 35 (68.6%) |

## Multi-stream throughput (`serving_bench.py throughput`, C1-C8)

Server: `--sessions 8 -c 8192`, kv f16, DFly2-B6 (`--speculative dspark`). The
tool's default prompt (repeat code, then write an article), 256 output tokens,
temp 0, 1 warm-up (measured prior to enabling C1 `DecodeSpeculativeImpl()`):

| Concurrency | Requests | Output tok/s (aggregate) | Aggregate tok/s (incl. prompt) | Per-stream decode tok/s | ITL p50 / p95 | Request p50 / p95 | Prefill tok/s | Draft accepted / proposed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 3 | 18.50 | 33.31 | 19.34 | 51.70 / 52.04 ms | 13.81 / 13.89 s | 356.29 | 0 / 0 |
| 2 | 6 | 30.65 | 55.19 | 20.36 | 49.03 / 64.04 ms | 13.82 / 17.80 s | 355.97 | 870 / 2100 (41.4%) |
| 4 | 12 | 42.19 | 75.98 | 12.44 | 82.47 / 91.80 ms | 23.04 / 24.95 s | 353.17 | 1794 / 3830 (46.8%) |
| 8 | 24 | 56.88 | 102.43 | 8.50 | 121.87 / 132.12 ms | 34.94 / 36.04 s | 356.26 | 2557 / 3864 (66.2%) |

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
