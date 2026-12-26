# Hy4-Flash Benchmarks

Measured on AMD Strix Halo (`gfx1151`, 120 GiB GTT unified memory, ROCm 7.2.4)
with `Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf` (+ Engram shard 2
`F8_E4M3` on local NVMe) and `AngelSlim/Hy4-flash-DFly2-B6` (`model.safetensors`,
KV/Index share, `max_draft = 5`, `conf = 0`, `anchor = 0`).

## Memory Footprint & Cold Load

| Stage | Resident / Used | Free GTT |
| --- | ---: | ---: |
| Baseline | — | 119.99 / 120.00 GiB |
| Target model loaded (NVMe, `14.74 s`, `max_chunk = 8192`) | 90.91 GiB | 20.32 GiB |
| + DFly2-B6 drafter (`model.safetensors`) | +1950.99 MiB | 16.80 GiB |
| + 4 sessions (`max_ctx = 4096`) with taps | +0.38 GiB | 16.42 GiB |

The built-in `nextn` draft layer (3.71 GiB) remains on disk when DFly2 is used.
41 MoE routers stay in BF16 and the LM head uses a 103 MiB screening sketch.

## Single-Stream AR Baseline & Greedy Parity

- Prompt (`:opensource` chat template): 32 tokens, prefill `263.7 ms` (`121.4 tok/s`).
- AR decode (greedy, 64 tokens, no drafter): `3115.8 ms` (`20.54 tok/s`).
- AR reference (256 tokens, coding prompt): `12.67 s` (`20.21 tok/s`).
- **DFly2-B6 greedy parity vs AR:** `256 / 256` exact token match across all
  draft depths (`cap = 1..5`).

## Per-Slot Conditional Acceptance (C1, 256 tokens)

Because `AngelSlim/Hy4-flash-DFly2-B6` ships without a confidence head
(`conf = 0`), unconditional `cap = 5` wastes verify compute on late slots.

| Draft Cap | Wall (s) | tok/s | Accepted / Drafted | tok/round | Conditional Slot Acceptance |
| ---: | ---: | ---: | ---: | ---: | --- |
| 1 | 10.39 | 24.64 | 96 / 160 (60.0%) | 1.60 | `s0=60.0%` |
| **2** | **9.83** | **26.03** | **124 / 264 (47.0%)** | **1.94** | `s0=59.8%`, `s1=57.7%` |
| 3 | 10.34 | 24.76 | 134 / 366 (36.6%) | 2.10 | `s0=59.0%`, `s1=54.9%`, `s2=59.0%` |
| 4 | 11.20 | 22.85 | 137 / 476 (28.8%) | 2.15 | `s0=58.8%`, `s1=55.1%`, `s2=55.3%`, `s3=38.1%` |
| 5 | 12.10 | 21.16 | 140 / 580 (24.1%) | 2.21 | `s0=60.3%`, `s1=53.6%`, `s2=54.1%`, `s3=35.0%`, `s4=85.7%` |

## DFly2-B6 Draft Mode Concurrency (C1–C4)

Method: 4 distinct coding prompts, `384` generated tokens per stream,
`max_ctx = 4096`, greedy (`temperature = 0`), `DraftBatch` + `DecodeBatch`
budget capped at `Model::kVecMax = 16` tokens/round. Wall clock includes prefill.

### Comparison: Blind `cap = 5` vs `fixed-2` vs Adaptive `jplan-0.35`

| Concurrency | Mode | Wall (s) | Wall tok/s | Decode tok/s | Slowest tok/s | Accepted / Drafted | tok/round |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | blind-5 | 17.72 | 21.66 | 22.02 | 21.66 | 211 / 865 (24.4%) | 2.22 |
| C1 | **fixed-2** | **14.73** | **26.06** | **26.59** | **26.06** | **188 / 392 (48.0%)** | **1.96** |
| C1 | jplan-0.35 | 15.03 | 25.55 | 26.03 | 25.55 | 169 / 332 (50.9%) | 1.79 |
| C2 | blind-5 | 25.77 | 29.80 | 30.40 | 14.90 | 449 / 1590 (28.2%) | 2.42 |
| C2 | **fixed-2** | **20.87** | **36.79** | **37.73** | **18.40** | **392 / 750 (52.3%)** | **2.05** |
| C2 | jplan-0.35 | 21.16 | 36.30 | 37.31 | 18.15 | 373 / 692 (53.9%) | 1.95 |
| C3 | blind-5 | 30.80 | 37.40 | 38.36 | 12.47 | 665 / 1981 (33.6%) | 2.38 |
| C3 | fixed-2 | 27.89 | 41.30 | 42.53 | 13.77 | 586 / 1128 (52.0%) | 2.04 |
| C3 | **jplan-0.35** | **27.71** | **41.57** | **42.85** | **13.86** | **552 / 1034 (53.4%)** | **1.93** |
| C4 | blind-5 | 35.45 | 43.32 | 44.58 | 10.83 | 833 / 2173 (38.3%) | 2.19 |
| C4 | **fixed-2** | **33.61** | **45.70** | **47.20** | **11.43** | **771 / 1524 (50.6%)** | **2.02** |
| C4 | jplan-0.35 | 33.86 | 45.36 | 46.83 | 11.34 | 720 / 1363 (52.8%) | 1.89 |

Capping per-lane draft depth to `2` when the drafter lacks a confidence head
doubles acceptance (`24.4–38.3% → 48.0–52.3%`) and lifts throughput by
**+20.3%** at C1 (`21.66 → 26.06`), **+23.5%** at C2 (`29.80 → 36.79`),
**+11.1%** at C3 (`37.40 → 41.57` with `jplan-0.35`), and **+5.5%** at C4
(`43.32 → 45.70`, decode peak `47.20 tok/s`).
