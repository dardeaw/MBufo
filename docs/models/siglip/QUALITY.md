# SigLIP quality

Reference: the source model in PyTorch.

| Check | Result |
| --- | --- |
| `siglip-base`, recall image to text / text to image, 100 pairs | 0.99 / 1.00, same as the reference |
| `siglip-base`, embedding cosine | 0.99982 or better |
| `siglip-so400m`, recall image to text / text to image, 100 pairs | 0.99 / 0.99, same as the reference |
| `siglip-so400m`, embedding cosine | 0.99975 or better |

This meets the project's threshold for quantized weights (at least 0.99).

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

Captions in languages other than English. The text tower ran in PyTorch, so only the vision tower is covered.
