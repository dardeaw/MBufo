# MOSS-Image-SFT benchmarks

AMD Strix Halo gfx1151, XDNA2 NPU, `serve image --backend npu`,
`OpenMOSS-Team/MOSS-Image-SFT` safetensors. Wall time per complete image;
warm runs exclude model loading (first request includes weight packing).

| Mode | Output | Steps | Quant | Wall time | Notes |
| --- | --- | ---: | --- | ---: | --- |
| Generation | 512×512 | 12 | Q8 | 140 s (first, incl. pack) | fox-at-dawn smoke |
| Generation | 512×512 | 12 | Q8 | 205 s (first after rebuild) | jobs API run |
| Generation | 512×512 | 12 | Q4 | 213 s (first) | `MBUFO_MOSS_QUANT=q4` |
| Generation | 1024×1024 | 50 | Q8 | 2845.6 s (warm) | reference default; prompt 18.3 s, denoise 2819.1 s, VAE 8.1 s |

The 42-block DiT at 1024² is 4096 image tokens + text, two forwards per
step (CFG). Denoising dominates; use the jobs API for these runs.

| Mode | Output | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation, warm | 1024×1024 | 50 | 18.3 | 2819.1 | 8.1 | 2845.6 |
| Generation, warm | 512×512 | 50 | TODO | TODO | TODO | TODO |

Concurrent requests are isolated and queued (queue capacity 1 for jobs;
the synchronous API serializes on the backend mutex). Do not report the
12-step smoke runs as normal generation performance.
