# GOT-OCR2 benchmarks (NPU + CPU)

Execution path: **XDNA2 NPU** Q8 decoder + host SAM attention (bias unsupported on NPU flash kernel). FLM v1.0.16 comparison: **N/A**.

## Measured Performance (from [README](README.md) & Windows smoke)

| Platform | Stage | Result | Notes |
| --- | --- | --- | --- |
| Linux (`.55`) | Vision (SAM ViTDet, 1024 px) | ~5.9 s / page | Host attention |
| Linux (`.55`) | Decode | 27–31 ms / tok | NPU Q8 (`qkv_bias=true`, not fused yet) |
| Windows (`:8741`) | `/v1/ocr` chart (`build_got_bundle.py`) | ~32 s | `1aaca157` |

## Correctness

| Check | Result |
| --- | --- |
| Vision graph vs transformers | Cosine **1.0000000** (max diff `3.9e-5`) |
| 10-page set (up to 600 tokens) | **8/10** identical token streams; CER **8.98%** vs transformers FP32 **9.10%** |
| Windows `/v1/ocr` chart smoke | PASS (`B83 / A28 / C15`) |
