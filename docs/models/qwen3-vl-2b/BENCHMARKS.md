# Qwen3-VL-2B benchmarks (NPU)

Execution path: **XDNA2 NPU + CPU heterogeneous** (`/v1/vision`, 28/28 `FusedDecodeLayerOp` on `.55`, `qwen3_2b` geometry, default CPU Q8 `HostLmHead` after Phase 5).

FLM v1.0.16 comparison: **N/A** (not benchmarked / no matching FLM build tested).

## `.55` Strix Halo (Linux, XDNA2, Phase 1–5, 2026-12-20)

| Stage / Run | PP (`pt=496`) | TG (wall / true decode) | Notes |
| --- | ---: | ---: | --- |
| Previous fused baseline (2026-12-17) | — | 25.50 tok/s (`39.21 ms/tok`) | 1.85x vs Q8 `72.48 ms/tok` |
| **Phase 5 (`PoolFor` + Q8 `HostLmHead` VNNI)** | **468 ms (1,059.8 tok/s)** | **31.12 / 31.17 tok/s** | **+22.2%** decode vs `25.50 tok/s` |

## Windows (Krackan XDNA2)

Graph bundle self-generated via `tools/build_qwen3vl_bundle.py` (merged-order pos/RoPE fix verified). Speed without `fused_layer/*.xclbin` not separately timed after Phase 5.

## Correctness

| Check | Result |
| --- | --- |
| `.55` `chart_00.png` (Phase 5, 2026-12-20) | **No garble** — correctly reads `各組得分: 戊 28, 乙 83, 甲 10, 丙 75` |
| Windows bundle smoke (`build_qwen3vl_bundle.py`) | PASS — chart read correctly |
| 50-item smoke set (32 new tokens, greedy vs transformers FP32, see [README](README.md)) | **50/50** identical token streams; counting **15/15**, multiple choice **12/15**; text-only LM **8/8** & **24/24** |
