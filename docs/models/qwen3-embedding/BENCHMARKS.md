# Qwen3-Embedding 0.6B benchmarks (NPU)

Execution path: **XDNA2 NPU** (`dim=1024`, Q8; GPU HIP path also available for GGUF).

FLM v1.0.16 comparison: **N/A** (no matching FLM model).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

| Model | Cold | Warm | Output dim |
| --- | ---: | ---: | ---: |
| `qwen3-embedding` (NPU Q8) | 104.2 ms | **77.0 ms** | 1024 |

## Correctness

| Check | Result |
| --- | --- |
| `.55` NPU Q8 smoke | PASS (valid 1024-d embedding vector) |
| Windows HTTP smoke (`qwen3-embedding-0.6b` Q8_0 GGUF) | PASS |
