# Hy4-Flash Benchmarks

Measured on AMD Strix Halo (`gfx1151`, 120 GiB GTT unified memory, ROCm 7.2.4)
with `Hy4-flash-Q4_K_M_MTP_Q8_0-00001-of-00002.gguf` (+ Engram shard 2
`F8_E4M3` on local NVMe) and `AngelSlim/Hy4-flash-DFly2-B6` (`model.safetensors`,
KV/Index share, `max_draft = 5`).

## Memory Footprint & Cold Load

| Stage | Resident / Used | Free GTT |
| --- | ---: | ---: |
| Baseline | — | 119.99 / 120.00 GiB |
| Target model loaded (NVMe, `14.74 s`, `max_chunk = 8192`) | 90.91 GiB | 20.32 GiB |
| + DFly2-B6 drafter (`model.safetensors`) | +1950.99 MiB | 16.80 GiB |
| + 4 sessions (`max_ctx = 4096`) with taps | +0.38 GiB | 16.42 GiB |

The built-in `nextn` draft layer (3.71 GiB) remains on disk when DFly2 is used.
41 MoE routers stay in BF16 and the LM head uses a 103 MiB screening sketch.

## Single-Stream AR Baseline

- Prompt (`:opensource` chat template): 32 tokens, prefill `263.7 ms` (`121.4 tok/s`).
- Decode (greedy, 64 tokens, no drafter): `3115.8 ms` (`20.54 tok/s`).

## DFly2-B6 Draft Mode Concurrency (C1–C4)

Method: 4 distinct coding prompts, `384` generated tokens per stream,
`max_ctx = 4096`, greedy (`temperature = 0`), `DraftBatch` + `DecodeBatch`
budget capped at `Model::kVecMax = 16` tokens/round (`min_accept = 0.55`).
Wall clock includes prefill.

| Concurrency | Wall (s) | Prefill (s) | Decode (s) | Wall tok/s | Decode tok/s | Slowest tok/s | Draft Accepted / Drafted | tok/round |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| C1 | 17.72 | 0.28 | 17.44 | 21.66 | 22.02 | 21.66 | 211 / 865 (24.4%) | 2.22 |
| C2 | 25.77 | 0.51 | 25.26 | 29.80 | 30.40 | 14.90 | 449 / 1590 (28.2%) | 2.42 |
| C3 | 30.80 | 0.77 | 30.03 | 37.40 | 38.36 | 12.47 | 665 / 1981 (33.6%) | 2.38 |
| C4 | 35.45 | 1.00 | 34.46 | 43.32 | 44.58 | 10.83 | 833 / 2173 (38.3%) | 2.19 |

C1 → C4 scales aggregate throughput by **2.00x** (`21.66 → 43.32 tok/s`). Note
that DFly2-B6 (`model.safetensors`) reports `conf = 0, anchor = 0` in this
runtime; total draft budget capping scales acceptance from `24.4%` at C1 to
`38.3%` at C4.
