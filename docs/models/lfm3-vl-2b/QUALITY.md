# LFM3-VL 2B quality

Reference: `transformers`.

| Check | Result |
| --- | --- |
| Projector feature cosine, against FP32 | 0.9994 |
| GPU vision tower cosine | 0.999999 |
| Invoice number, direct question (no reference run) | 12/12 |

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

Text replies against the reference, and the chat gate.
