# LFM3-VL-2B benchmarks (NPU LM + host vision / GPU GGUF)

Dual-path model: **NPU** (`lfm3-vl-2b-npu`, safetensors LM on NPU Q4NX + host FP32 vision) and **GPU (HIP)** (`LFM3-VL-2B-Q8_0.gguf` / `BF16.gguf`). FLM v1.0.16 comparison: **N/A**.

## NPU (`.55`, from [README](README.md))

- Host vision (1040 patches, thread pool): ~**3.5 s** (down from ~7 s scalar).
- Decode (NPU Q4NX fallback, excluded from `FusedDecodeLayerOp` via `!cfg_.lfm3`): ~**7 tok/s**.
- Not yet re-measured after Phase 1–5 `PoolFor` updates.

## GPU (HIP) (`.55`, 2026-12-16, from `perf-2026-12-16.md`)

| Artifact | `pp512` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: |
| `LFM3-VL-2B-BF16.gguf` (F16 device) | 3,526 | 36.0 |
| **`LFM3-VL-2B-Q8_0.gguf`** | **4,808–5,159** | **82.8–85.5** |

## Correctness

| Check | Result |
| --- | --- |
| NPU projector features vs transformers FP32 | Cosine **0.9994** (NPU GEMM rejected at cos 0.40) |
| NPU chart smoke (`640×420` 「各組得分」) | Prior run: 28/10/75 read correctly (83 merged). **2026-12-20 `.55` Sweep A regression: garbled / non-UTF-8 output with both `MBUFO_NPU_Q4_HEAD=1` and default Q8 head** — needs investigation before NPU production use |
| GPU vision layer-by-layer vs transformers | Cosine ≈ **1.000000**, projector **0.999999**; chart reads `戊28 / 乙83 / 甲10 / 丙75` |
| Windows NPU smoke | PASS |
