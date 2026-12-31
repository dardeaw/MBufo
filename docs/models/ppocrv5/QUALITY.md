# PP-OCRv5 quality

Reference: Paddle on the CPU, FP32.

| Check | Result |
| --- | --- |
| Graph output cosine | 1.0 |
| Recognition character error rate, 300 synthetic lines | 1.63% (reference 1.49%) |
| Detection, 60 synthetic pages | recall 96.7%, precision 89.8% |
| Character error rate of matched lines, 60 synthetic pages | 2.46% |

This meets the project's threshold for quantized weights (error rate at most 0.02 above the reference).

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

Photographs and scans. Blurred, low-contrast and distorted invoices are weak, with error rates of roughly 20 to 55%. Detection was not compared with the reference.
