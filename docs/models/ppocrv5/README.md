# PP-OCRv5 (NPU + CPU)

Status: validated through test drivers (`npu_ppocr_eval`, `npu_paddle_graph_run`); not yet a `mbufo serve` model.

- Weights: PaddlePaddle PP-OCRv5 det + rec, exported once to `graph.json` + safetensors by `src/core/compute/npu/assets/e35_paddle_pir_export.py`.
- Engine: `NpuPpOcr` (`engine/npu_ppocr.*`) on `PaddleGraphRunner` (`engine/npu_paddle_graph.*`), NHWC internally.
- Placement: convolution and most matmul run on the host (measured faster than the NPU at these sizes); attention runs on the NPU flash kernel only for sequences of about 600 tokens or more. The NPU benefit for this model is therefore small.

## Measured (frozen set `npu_vision_v1`, synthetic pages and lines)

| Check | Result |
| --- | --- |
| Graph vs Paddle CPU | cosine 1.0 |
| Recognition, 300 lines | CER 1.63% (Paddle FP32 1.49%) |
| Detection, 60 pages | recall 96.7%, precision 89.8%, matched-line CER 2.46% |
| Speed | about 2.7 s per page (host) |

## Known gaps

Blurred, low-contrast and perspective-distorted invoices are weak (CER roughly 20 to 55%). Scope is the synthetic set, not a broad OCR benchmark.
