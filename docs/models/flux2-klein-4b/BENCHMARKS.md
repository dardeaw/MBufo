# FLUX.2-klein-4B benchmarks (NPU + CPU VAE)

Execution path: **XDNA2 NPU** DiT + text encoder with **CPU `PoolFor` VAE** (`da1902f4`). FLM v1.0.16 comparison: **N/A**.

## `.55` Strix Halo (Linux, XDNA2, Phase 5, 2026-12-20)

`512×512`, `4` steps, `seed=42` — **CPU VAE vs NPU VAE A/B**:

| VAE placement | VAE time | Warm total | Verdict |
| --- | ---: | ---: | --- |
| **CPU VAE (`PoolFor`)** | **2,508.6 ms** | **23.59 s** | **Winner (1.89x faster VAE)** |
| NPU VAE | 4,745.1 ms | 25.60 s | Rejected |

## Windows (Krackan XDNA2, `:8741` `windows-hip` build, 2026-12-19)

`512×512`, `4` steps, `seed=42`, diffusers layout (`C:\mt\mbufo-models\flux2-klein-4b`):

| Threads | Cold total | Warm total | VAE (cold / warm) | Warm breakdown |
| --- | ---: | ---: | ---: | --- |
| 1T (no OpenMP) | 86.00 s | 67.09 s | 7.57 / 7.24 s | — |
| **8T `PoolFor` (`da1902f4`)** | **73.13 s** | **61.17 s** | **6.52 / 5.98 s** | `prompt 20.61 s` / `denoise 34.58 s` / `vae 5.98 s` |

## Correctness

| Check | Result |
| --- | --- |
| Windows 1T vs 8T output determinism (`seed=42`) | **Identical response size** (`resp_bytes = 541,139`) |
| `.55` & Windows end-to-end PNG generation | PASS |
