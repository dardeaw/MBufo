# EmbeddingGemma 2 benchmarks (NPU)

Execution path: **XDNA2 NPU** (`dim=768`; supports `npu_bf16` / `npu_q8` / `npu_q4` on the NPU card, plus GGUF GPU HIP path).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

Same machine, same session vs **`FLM v1.0.16`** (`embed-gemma:300m`):

| Model | MBufo Cold | MBufo Warm | FLM v1.0.16 Warm | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `embeddinggemma-2` (`dim=768`, Q8) | 94.1 ms | **75.7 ms** | 170.7 ms | **2.25x faster** |

## Historical GPU (HIP) Reference (from `README.md`)

On Strix Halo GPU (`BF16` GGUF, text path): ~10 ms for 15–23 tokens, 76 ms for 908 tokens (`11.9K tok/s`). FLM/llama.cpp GPU reference N/A.

## Correctness

| Check | Result |
| --- | --- |
| `.55` NPU Q8 smoke (`dim=768`) | PASS (valid 768-d embedding vector) |
| Windows HTTP smoke | PASS |
| PyTorch FP32 reference (GPU GGUF path, 6 texts 4–908 tok) | Cosine **1.000000** |
