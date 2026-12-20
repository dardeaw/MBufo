# PP-OCRv5 benchmarks (NPU + CPU)

Execution path: `NpuPpOcr` on `PaddleGraphRunner` (host conv/matmul; NPU flash attention for sequences ≥ 600 tokens). FLM v1.0.16 comparison: **N/A**.

## Measured Performance (`npu_vision_v1`, from [README](README.md))

- ~**2.7 s / page** (host-dominated; NPU benefit is small at these shapes).
- Windows HTTP smoke: PASS (`34f65530`).

## Correctness

| Check | Result |
| --- | --- |
| Graph vs Paddle CPU | Cosine **1.0** |
| Recognition (300 synthetic lines) | CER **1.63%** (Paddle FP32 **1.49%**) |
| Detection (60 synthetic pages) | Recall **96.7%**, precision **89.8%**, matched-line CER **2.46%** |
| Known gap | Blurred/low-contrast/perspective-distorted invoices: CER ~20–55% |
