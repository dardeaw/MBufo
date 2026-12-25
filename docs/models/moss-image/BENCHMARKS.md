# MOSS-Image-SFT benchmarks

AMD Strix Halo gfx1151, XDNA2 NPU, `serve image --backend npu`,
`OpenMOSS-Team/MOSS-Image-SFT` safetensors. Wall time per complete image;
warm runs exclude model loading (first request includes weight packing).

| Mode | Output | Steps | Quant | Wall time | Notes |
| --- | --- | ---: | --- | ---: | --- |
| **Generation, defaults** | 512×512 | 9 | Q4 | **52.5 s** (warm) | three new prompts: 52.5, 52.4, 52.4 s; model load and warm-up 21.5 s |
| Generation | 512×512 | 12 | Q8 | 140 s (first, incl. pack) | fox-at-dawn smoke |
| Generation | 512×512 | 12 | Q8 | 205 s (first after rebuild) | jobs API run |
| Generation | 512×512 | 12 | Q4 | 213 s (first) | `MBUFO_MOSS_QUANT=q4` |
| Generation | 1024×1024 | 50 | Q8 | 2845.6 s (warm) | steps of the reference pipeline, not the MBufo default; prompt 18.3 s, denoise 2819.1 s, VAE 8.1 s |

The 42-block DiT at 1024² is 4096 image tokens + text, two forwards per
step (CFG). Denoising dominates; use the jobs API for these runs.

| Mode | Output | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation, warm | 1024×1024 | 50 | 18.3 | 2819.1 | 8.1 | 2845.6 |
| Generation, warm | 512×512 | 50 | TODO | TODO | TODO | TODO |

Concurrent requests are isolated and queued (queue capacity 1 for jobs;
the synchronous API serializes on the backend mutex). Do not report the
12-step smoke runs as normal generation performance.

## Windows (Krackan XDNA2, 22 GB RAM)

512×512, 12 steps, seed 42, `windows-hip` build:

| Build | Quant | Request | Prompt (s) | Denoising (s) | VAE (s) | Total (s) | Peak private memory |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| v1.4.0 | Q4 | First | — | — | — | Stopped at 260 s, host memory exhausted | — |
| Current | Q4 | First, incl. weight packing | 36.4 | 142.1 | 4.6 | 183.3 | 11.6 GB |
| Current | Q4 | Second, new prompt | 1.1 | 120.6 | 4.3 | 126.1 | 11.2 GB |

The packed text encoder stays in memory between prompts only while the host
has room for it and the DiT; otherwise each new prompt streams it from disk
(about 32 s here).

The default is 9 steps since 2026-12-25. With two prompts and one seed, 9 steps looked
on par with 12 (small details such as sign colors differ); an earlier ladder found mild
softening at 8 and visible degradation at 6 and below.

## Correctness

FLM v1.0.16 comparison: **N/A**. See [QUALITY.md](QUALITY.md) for TE layerwise cosine (`≥ 0.9993` for L0–30, final `0.946`), DiT block cosine (`1.0` for blocks 0–40, `0.9994` for block 41), step-0 velocity cosine (`0.9994`), and visual 512×512 verification.
