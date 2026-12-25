# Z-Image-Turbo benchmarks (NPU)

Defaults: 512×512, 5 steps, text encoder in Q4. FLM does not support this model.

| Platform | One image |
| --- | ---: |
| Strix Halo | **19.8–20.2 s** |
| Windows (Krackan, 22 GB RAM) | **22.5–24.7 s** |

Loading takes 22.0 s on Strix Halo. Peak memory is 10.0 GB.

## Steps

| Steps | Quality |
| ---: | --- |
| 9 | Reference |
| 7 | Same |
| 6 | Same |
| **5** | Same, small background details differ |
| 4 | Faint grid in fine texture |
| 3 | Visible grid |

## Correctness

VAE against FP32: 51.3 dB PSNR at 512×512.
