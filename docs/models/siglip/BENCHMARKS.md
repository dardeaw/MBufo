# SigLIP benchmarks (NPU + CPU)

Execution path: `PaddleGraphRunner` vision tower (NPU flash attention for long sequences; `head_dim 72` padded to `128`). FLM v1.0.16 comparison: **N/A**.

## Measured Performance (100 images, `npu_vision_v1`, from [README](README.md))

| Model | Host runner (100 images) | NPU attention (100 images) | Speedup |
| --- | ---: | ---: | ---: |
| `siglip-base` | 9.8 s | **9.4 s** | 1.04x |
| `siglip-so400m` | 132.5 s | **80.9 s** | **1.64x** |

## Correctness (100 English image/caption pairs)

| Model | torch i2t / t2i | Host runner | NPU attention |
| --- | --- | --- | --- |
| `siglip-base` | `0.99 / 1.00` | Identical (cos **1.000000**) | Identical recall (min cos **0.99982**) |
| `siglip-so400m` | `0.99 / 0.99` | Identical (cos **1.000000**) | Identical recall (min cos **0.99975**) |

- Windows `siglip-base` smoke PASS (`34f65530`, bundle generator in `tools/`).
