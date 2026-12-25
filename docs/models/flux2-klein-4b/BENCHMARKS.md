# FLUX.2-klein-4B benchmarks (NPU)

Defaults: 512×512, 4 steps, text encoder in Q4. FLM does not support this model.

| Platform | One image |
| --- | ---: |
| Strix Halo | **11.2–12.0 s** |
| Windows (Krackan, 22 GB RAM) | **13.9–14.3 s** |

Loading takes 16.5 s on Strix Halo. Peak memory on Windows is 8.5 GB with the Q4 text encoder and 10.5 GB with Q8.

## Correctness

| Check | Result |
| --- | --- |
| VAE against FP32 | 53.5 dB PSNR at 512×512 |
| Fixed-seed image | Same scene and text |
