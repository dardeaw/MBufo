# Qwen3-Embedding 0.6B benchmarks (NPU)

Execution path: **XDNA2 NPU** (`dim=1024`, Q8; GPU HIP path also available for GGUF).

FLM v1.0.16 comparison: **N/A** (no matching FLM model).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

| Model | Cold | Warm | Output dim |
| --- | ---: | ---: | ---: |
| `qwen3-embedding` (NPU Q8) | 104.2 ms | **77.0 ms** | 1024 |

## Windows (Krackan XDNA2, 2026-12-25)

One Q8 GGUF on the NPU. Random token ids, best of repeated
runs, called directly on the NPU runtime (no HTTP or tokenizer).

| Tokens | Before | Now |
| ---: | ---: | ---: |
| 10 | 236.9 ms | **55.3 ms** |
| 64 | 117.1 ms | **92.7 ms** |
| 200 | 404.3 ms | **229.1 ms** |
| 551 | 2,039.4 ms | **787.0 ms** |

Short inputs used to run on a CPU copy of the model, which is slower than the NPU
on this machine. The server now times both once at load and frees the copy when the
NPU wins (4.2 to 2.6 GB of private memory). Longer inputs gain from vectorized host attention.

## Correctness

| Check | Result |
| --- | --- |
| Cosine against the same graph in FP32 (6 lengths, 10-330 tokens) | 0.9991-0.9997 (0.9994-0.9996 before the change) |
| `.55` NPU Q8 smoke | PASS (valid 1024-d embedding vector) |
| Windows HTTP smoke (`qwen3-embedding-0.6b` Q8_0 GGUF) | PASS |
