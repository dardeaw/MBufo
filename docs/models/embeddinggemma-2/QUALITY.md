# EmbeddingGemma 2 quality

Reference: the source model in full precision (FP32).

| Check | Result |
| --- | --- |
| NPU Q8, embedding cosine, 16 sentences | 0.9993 or better |
| GPU GGUF, embedding cosine, 6 texts | 1.000000 |

This meets the project's threshold for quantized weights (at least 0.99).

These results were added to the model card on or before 2026-12-25, before `verify_parity.py`
existed. The repository has no raw report for them, and they have not been
repeated with v1.9.9. See the [quality method](../../QUALITY_METHOD.md).

## Not measured

Code and very long inputs from the fixed sample set.
