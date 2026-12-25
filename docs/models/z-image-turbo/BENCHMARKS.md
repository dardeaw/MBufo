# Z-Image-Turbo benchmarks (NPU)

Defaults: 512×512, 5 steps, text encoder in Q4. FLM does not support this model.

| Platform | One image |
| --- | ---: |
| Strix Halo | **19.8–20.2 s** |
| Windows (Krackan, 22 GB RAM) | 41.2–41.9 s |

Loading takes 22.0 s on Strix Halo. Peak memory is 10.0 GB.

## Steps

| Steps | Windows (Krackan) | Quality |
| ---: | ---: | --- |
| 9 | — | Reference |
| 7 | 55.0–56.4 s | Same |
| 6 | 47.9–52.0 s | Same |
| **5** | **41.2–41.9 s** | Same, small background details differ |
| 4 | 33.6–34.4 s | Faint grid in fine texture |
| 3 | 26.8–27.8 s | Visible grid |

## Correctness

VAE against FP32: 51.3 dB PSNR at 512×512.
