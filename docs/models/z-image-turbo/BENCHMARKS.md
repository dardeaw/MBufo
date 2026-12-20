# Z-Image-Turbo benchmarks (NPU + CPU VAE)

Execution path: **XDNA2 NPU** DiT + text encoder with **CPU `PoolFor` VAE** (`da1902f4`). FLM v1.0.16 comparison: **N/A**.

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

`512×512`, `4` steps, `seed=42` — **CPU VAE vs NPU VAE A/B**:

| VAE placement | VAE time | Warm total | Verdict |
| --- | ---: | ---: | --- |
| **CPU VAE (`PoolFor`)** | **2,472.8 ms** | **34.99 s** | **Winner (1.97x faster VAE)** |
| NPU VAE | 4,859.7 ms | 36.47 s | Rejected |

## Windows (Krackan XDNA2)

End-to-end smoke PASS; detailed timing not re-measured after `da1902f4`.

## Correctness

| Check | Result |
| --- | --- |
| `.55` `512×512`, 4 steps, `seed=42` PNG generation | PASS |
| Windows HTTP smoke | PASS |
