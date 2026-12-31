# Qwen3-Reranker quality

Reference: the source model in full precision (FP32).

| Check | Result |
| --- | --- |
| Largest score difference, alone and batched | 0.0007 |

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

Rank correlation on the fixed sample set. The recorded ranking check has one query and three documents.
