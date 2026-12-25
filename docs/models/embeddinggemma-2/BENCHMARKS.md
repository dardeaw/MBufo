# EmbeddingGemma 2 benchmarks (NPU)

Execution path: **XDNA2 NPU** (`dim=768`; supports `npu_bf16` / `npu_q8` / `npu_q4` on the NPU card, plus GGUF GPU HIP path).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

Same machine, same session vs **`FLM v1.0.16`** (`embed-gemma:300m`):

| Model | MBufo Cold | MBufo Warm | FLM v1.0.16 Warm | Speedup |
| --- | ---: | ---: | ---: | ---: |
| `embeddinggemma-2` (`dim=768`, Q8) | 94.1 ms | **75.7 ms** | 170.7 ms | **2.25x faster** |

## Historical GPU (HIP) Reference (from `README.md`)

On Strix Halo GPU (`BF16` GGUF, text path): ~10 ms for 15–23 tokens, 76 ms for 908 tokens (`11.9K tok/s`). FLM/llama.cpp GPU reference N/A.

## Windows (Krackan XDNA2, 2026-12-25)

Op-graph runtime. Random token ids, best of
repeated runs, called directly on the runtime.

| Tokens | Before | Now |
| ---: | ---: | ---: |
| 500 | 1,581.2 ms | **506.0 ms** |
| 2,100 | not supported on the NPU | 3.1 s |

Inputs over 512 tokens were sent to the GPU even when the model was loaded with
`device: npu`. On a machine without the rocBLAS library files this ended the server
process. The NPU now takes the model's whole 8,192-token window.

## Windows, one batch per request (Krackan XDNA2, 2026-12-25)

All texts of a request run as one NPU batch, matrices that read the same input are
one dispatch, and host attention works on packed keys. Compared with the version
before this change.

Through `/v1/embeddings` (HTTP and tokenizer included), best of five:

| Request | Before | Now |
| --- | ---: | ---: |
| 1 text | 65 ms | **39 ms** |
| 10 texts | 624 ms | **246 ms** |
| 1 text of about 400 words | 425 ms | **329 ms** |

One text, called directly on the runtime, best of four:

| Tokens | Before | Now |
| ---: | ---: | ---: |
| 8 | 61 ms | **12 ms** |
| 61 | 82 ms | **71 ms** |
| 130 | 117 ms | **117 ms** |
| 256 | 155 ms | **146 ms** |
| 512 | 339 ms | **318 ms** |
| 1,024 | 1,224 ms | **701 ms** |

Every length now runs on the shared op graph. Up to 512 tokens, Before is the dedicated
runtime, which is only used when Q4 weights are requested. Cosine against FP32: 0.9993 or
better on 16 real sentences, alone and batched.

## Correctness

| Check | Result |
| --- | --- |
| Op graph against FP32 (6 lengths, 10-330 tokens) | Cosine 0.9996-0.9999, same as before the change |
| `.55` NPU Q8 smoke (`dim=768`) | PASS (valid 768-d embedding vector) |
| Windows HTTP smoke | PASS |
| PyTorch FP32 reference (GPU GGUF path, 6 texts 4–908 tok) | Cosine **1.000000** |

## Against FLM v1.0.16 (`.55` Strix Halo, 2026-12-25)

FLM offers `embed-gemma:300m`, not EmbeddingGemma 2, so this compares servers rather
than the same weights. `/v1/embeddings`, median of six, every text new.

| | MBufo | FLM |
| --- | ---: | ---: |
| One text, 25–34 tokens | **21 ms** | 168 ms |
| One text, about 225 tokens | **91–92 ms** | 222 ms |
| 10 texts | **159–164 ms** | 1,729 ms |
| 16 clients, finished requests/s | **69–75** | 6 |
| Refused of 64 | **0** | 24 |
