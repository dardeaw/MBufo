# PP-OCRv5 benchmarks (NPU + CPU)

One page takes about **2.7 s** on Strix Halo. FLM does not support this model.

## Correctness

| Check | Result |
| --- | --- |
| Graph against Paddle CPU | Cosine 1.0 |
| Recognition, 300 synthetic lines | CER 1.63% (Paddle FP32 1.49%) |
| Detection, 60 synthetic pages | Recall 96.7%, precision 89.8%, matched-line CER 2.46% |
