# D3-Decide quality

Reference: the source model in full precision (FP32).

| Check | Result |
| --- | --- |
| NPU Q8, same answer, 64 questions | 63/64 |
| NPU Q8, mean probability error, 64 questions | 0.007 |

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

The project has no threshold for yes/no models.
