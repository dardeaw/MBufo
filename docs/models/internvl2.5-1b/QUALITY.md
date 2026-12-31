# InternVL2.5 1B quality

Reference: `transformers`, FP32.

| Check | Result |
| --- | --- |
| Identical greedy replies, 50 items of 32 tokens | 39/50 |
| Counting | 15/15, same as the reference |
| Multiple choice | 13/15, same as the reference |

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

Long replies, video, and the chat gate.
