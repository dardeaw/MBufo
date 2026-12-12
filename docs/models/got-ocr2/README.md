# GOT-OCR2 (NPU + CPU)

Status: end-to-end validated through `npu_vlm_run`; not yet a `mbufo serve` model.

- Weights: `got-ocr2-hf`. Vision: SAM ViTDet encoder at 1024 px (window 14 with padding, global attention at layers 2/5/8/11, decomposed relative position) plus conv projector.
- Language: Qwen2 (hidden 1024, 16 heads and 16 KV heads, 24 layers, tied embeddings, vocab 151860) on the NPU Q8 decoder.
- Placement: SAM attention runs on the host because the NPU flash kernel has no bias input; this dominates vision time (about 5.9 s per page). Decode is 27 to 31 ms per token.

## Measured (10 pages, every 6th of the 60-page set, up to 600 tokens)

| Check | Result |
| --- | --- |
| Vision graph vs transformers | cosine 1.0000000 (max diff 3.9e-5) |
| Identical token streams | 8 of 10 |
| CER against ground truth | NPU 8.98% (233/2594), transformers fp32 9.10% (236/2594) |

The absolute CER is high for both because GOT emits its own layout markup; compare NPU against the reference, not against zero.
