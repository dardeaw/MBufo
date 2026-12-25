# FLUX.2-klein-4B benchmarks (NPU)

Execution path: **XDNA2 NPU** DiT, text encoder and VAE convolutions; the VAE's
norms and attention run on the CPU. FLM v1.0.16 comparison: **N/A**.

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

## Windows, faster DiT (Krackan XDNA2, 22 GB RAM, 2026-12-24)

`512×512`, `4` steps, `seed=42`, one server, two different prompts in a row:

| Build | Request | Prompt | Denoise | Total |
| --- | --- | ---: | ---: | ---: |
| v1.4.0 | First, incl. weight packing | 29.3 s | 76.7 s | 116.3 s |
| v1.4.0 | Second, new prompt | 4.8 s | 48.7 s | 62.2 s |
| **Current** | First, incl. weight packing | 21.8 s | 36.8 s | **66.5 s** |
| **Current** | Second, new prompt | 2.8 s | 17.5 s | **27.0 s** |

Peak private memory is 12.3 GB. The gain comes from submitting GEMM chains
together, pipelined overlap, threaded AVX-512 host work and reused buffers; see
the [checklist](../../WINDOWS_NPU_PORT.md#npu-engine-checklist-for-new-models).
Speed on Linux has not been re-measured with these changes.

## VAE on the NPU (Krackan XDNA2, 2026-12-25)

Each matrix row now computes a patch of output pixels, so the 1024 x 1024
kernels run full. Decode time of the VAE alone:

| Output | Host fp32 | **NPU (default)** |
| --- | ---: | ---: |
| `512×512` | 5.70 s | **2.10 s** |
| `1024×1024` | — | 8.66 s |

Images match the host decode at 53.5 dB (`512×512`) and 52.3 dB (`256×384`) PSNR.
The first decode after loading also packs the weights (about 0.6 s); the server's
warm-up does that. The `.55` table above compares the former one-pixel-per-row
NPU path; the new one has not been measured on Linux.

## Correctness

| Check | Result |
| --- | --- |
| Windows 1T vs 8T output determinism (`seed=42`) | **Identical response size** (`resp_bytes = 541,139`) |
| `.55` & Windows end-to-end PNG generation | PASS |
| Faster DiT vs v1.4.0, two fixed-seed images | Same scene and text; not byte-identical (PSNR 28.4 / 31.8 dB, measured before pipelining was enabled) |

## Text encoder in Q4 (default since 2026-12-25)

Windows 22 GB host, 512x512, 4 steps, seed 42. Q4 is the default because it needs less memory.

| | Q8 | Q4 (default) |
| --- | ---: | ---: |
| Prompt encoding, weights already packed (one run) | 3.44 s | 3.39 s |
| Peak working set | 10.5 GB | 8.5 GB |

Q4 saves about 2 GB and no time. Two simple prompts looked equally good, but with a
prompt asking for "a stack of two red books" Q8 drew two books and Q4 drew one
(one seed).

## Linux re-measured (`.55` Strix Halo, 2026-12-25)

`512×512`, default steps, one request over HTTP: **11.5 s** (23.59 s on 2026-12-20).
