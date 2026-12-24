# BGE-M3 benchmarks (NPU)

Execution path: **XDNA2 NPU** (`dim=1024`, Q8; GPU HIP path also available for GGUF).

FLM v1.0.16 comparison: **N/A** (no matching FLM model).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

| Model | Cold | Warm | Output dim |
| --- | ---: | ---: | ---: |
| `bge-m3` (NPU Q8) | 96.6 ms | **59.9 ms** | 1024 |

## Windows (Krackan XDNA2, 2026-12-25)

One Q8 GGUF on the NPU. Random token ids, best of repeated
runs, called directly on the NPU runtime (no HTTP or tokenizer).

| Tokens | Before | Now |
| ---: | ---: | ---: |
| 10 | 163.6 ms | **33.9 ms** |
| 64 | 87.0 ms | **69.8 ms** |
| 200 | 291.8 ms | **148.3 ms** |
| 551 | 1,538.7 ms | **552.2 ms** |
| 2,100 | not supported on the NPU | 3.5 s |

Short inputs used to run on a CPU copy of the model, which is slower than the NPU
on this machine. The server now times both once at load and frees the copy when the
NPU wins (5.6 to 4.6 GB of private memory). Longer inputs gain from vectorized host attention.

Inputs up to the model's 8,192-token window now stay on the NPU; the limit was 2,048.

## Correctness

| Check | Result |
| --- | --- |
| Cosine against the same graph in FP32 (6 lengths, 10-330 tokens) | 0.9993-0.9997, same as before the change |
| `.55` NPU Q8 smoke | PASS (valid 1024-d normalized embedding) |
| Windows HTTP smoke (`bge-m3` Q8_0 GGUF) | PASS |
