# InternVL2.5-1B benchmarks (NPU + CPU)

Execution path: **XDNA2 NPU** Q8 decoder (`qkv_bias=true`, not yet in `FusedDecodeLayerOp`) + `PaddleGraphRunner` InternViT-300M (448 px, 1025 tokens). FLM v1.0.16 comparison: **N/A**.

## Status

- End-to-end validated through `npu_vlm_run` and Windows HTTP smoke (`34f65530`).
- Not yet re-measured on `.55` after Phase 1–5 `PoolFor` updates (pending `qkv_bias` fused kernel geometry).

## Correctness (50-item smoke set, 32 new tokens, greedy vs transformers FP32)

| Check | Result |
| --- | --- |
| Identical token streams | **39/50** (near-tie Q8 flips; task accuracy unchanged) |
| Counting | **15/15** (matches reference) |
| Multiple choice | **13/15** (matches reference) |
| Windows smoke | PASS |
