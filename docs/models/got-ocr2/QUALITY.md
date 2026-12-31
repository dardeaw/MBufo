# GOT-OCR2 quality

Reference: `transformers`, FP32.

| Check | Result |
| --- | --- |
| Vision graph cosine | 1.0000000 |
| Identical replies, 10 pages of up to 600 tokens | 8/10 |
| Character error rate, 10 pages | 8.98% (reference 9.10%) |

This meets the project's threshold for quantized weights (error rate at most 0.02 above the reference).

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

At least 20 samples, which the method requires; only 10 pages were used. Both error rates are high because the model writes its own layout markup.
