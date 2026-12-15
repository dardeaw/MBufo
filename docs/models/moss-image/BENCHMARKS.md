# MOSS-Image-SFT benchmarks

AMD Strix Halo gfx1151, XDNA2 NPU, `serve image --backend npu`,
`OpenMOSS-Team/MOSS-Image-SFT` safetensors. Wall time per complete image;
warm runs exclude model loading (first request includes weight packing).

| Mode | Output | Steps | Quant | Wall time | Notes |
| --- | --- | ---: | --- | ---: | --- |
| Generation | 512×512 | 12 | Q8 | 140 s (first, incl. pack) | fox-at-dawn smoke |
| Generation | 512×512 | 12 | Q8 | 205 s (first after rebuild) | jobs API run |
| Generation | 512×512 | 12 | Q4 | 213 s (first) | `MBUFO_MOSS_QUANT=q4` |
| Generation | 1024×1024 | 50 | Q8 | TODO | reference default still measuring |

TODO cells below need a warm measurement with the production binary
before being quoted as steady-state numbers. The 42-block DiT at
1024² is 4096 image tokens + text, two forwards per step (CFG), so
wall time scales roughly 4× vs 512² at equal steps.

| Mode | Output | Steps | Prompt (s) | Denoising (s) | VAE (s) | Total (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Generation, warm | 1024×1024 | 50 | TODO | TODO | TODO | TODO |
| Generation, warm | 512×512 | 50 | TODO | TODO | TODO | TODO |

Concurrent requests are isolated and queued (queue capacity 1 for jobs;
the synchronous API serializes on the backend mutex). Do not report the
12-step smoke runs as normal generation performance.
