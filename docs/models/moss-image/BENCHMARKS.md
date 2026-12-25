# MOSS-Image-SFT benchmarks (NPU)

`serve image --backend npu`, `OpenMOSS-Team/MOSS-Image-SFT` safetensors.
Defaults: 512×512, 9 steps, Q4. FLM does not support this model.

| Platform | One image |
| --- | ---: |
| Strix Halo | **52.3 s** |

Loading takes 21.5 s. The jobs API runs longer requests in the background.

## Correctness

See [QUALITY.md](QUALITY.md).
