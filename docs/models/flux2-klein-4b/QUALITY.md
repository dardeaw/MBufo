# FLUX.2 Klein 4B quality

Reference: the source model in full precision (FP32).

| Check | Result |
| --- | --- |
| VAE, 512x512 | 53.5 dB PSNR |

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

The whole pipeline from the same initial noise. The VAE alone does not show that the diffusion model is correct.
