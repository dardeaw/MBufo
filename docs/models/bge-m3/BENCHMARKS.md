# BGE-M3 benchmarks (NPU)

Execution path: **XDNA2 NPU** (`dim=1024`, Q8; GPU HIP path also available for GGUF).

FLM v1.0.16 comparison: **N/A** (no matching FLM model).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

| Model | Cold | Warm | Output dim |
| --- | ---: | ---: | ---: |
| `bge-m3` (NPU Q8) | 96.6 ms | **59.9 ms** | 1024 |

## Correctness

| Check | Result |
| --- | --- |
| `.55` NPU Q8 smoke | PASS (valid 1024-d normalized embedding) |
| Windows HTTP smoke (`bge-m3` Q8_0 GGUF) | PASS |
