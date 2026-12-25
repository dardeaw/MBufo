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

## Windows, one batch per request (Krackan XDNA2, 2026-12-25)

All texts of a request run as one NPU batch, matrices that read the same input are
one dispatch, and host attention works on packed keys. Compared with the version
before this change.

Through `/v1/embeddings` (HTTP and tokenizer included), best of five:

| Request | Before | Now |
| --- | ---: | ---: |
| 10 texts | 351 ms | **133 ms** |
| 1 text of about 400 words | 327 ms | **265 ms** |

One text, called directly on the runtime, best of four:

| Tokens | Before | Now |
| ---: | ---: | ---: |
| 61 | 53 ms | **48 ms** |
| 130 | 100 ms | **68 ms** |
| 256 | 191 ms | **100 ms** |
| 512 | 422 ms | **234 ms** |
| 1,024 | 1,243 ms | **612 ms** |

A single text of about 20 tokens gains little: old and new builds run in turn, three times each, took 93-97 and 84-94 ms
for two such texts.
Cosine against FP32 on 16 real sentences: 0.9993 or better, alone and batched.

## Correctness

| Check | Result |
| --- | --- |
| Cosine against the same graph in FP32 (6 lengths, 10-330 tokens) | 0.9993-0.9997, same as before the change |
| `.55` NPU Q8 smoke | PASS (valid 1024-d normalized embedding) |
| Windows HTTP smoke (`bge-m3` Q8_0 GGUF) | PASS |

## Linux re-measured (`.55` Strix Halo, 2026-12-25)

3 short texts per request: **36 ms** (Q8), 37 ms (Q4).
