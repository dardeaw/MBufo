# Qwen3-Reranker 0.6B benchmarks (NPU primary + GPU HIP note)

Execution path: **XDNA2 NPU** (Q8, `/v1/reranking`; GPU HIP path also documented in [README](README.md)).

FLM v1.0.16 comparison: **N/A** (no matching FLM model).

## `.55` Strix Halo (Linux, XDNA2, Phase 4–5, 2026-12-20)

3 documents via `/v1/reranking`:

| Model | Cold | Warm | Notes |
| --- | ---: | ---: | --- |
| `qwen3-reranker` (NPU Q8) | 288.5 ms | **271.3 ms** | `/v1/reranking` |

## GPU (HIP) Reference (2026-12-15, `gfx1151`, see [README](README.md))

3 pairs (257 prompt tokens each):

| Artifact | Prefill (3 pairs) | P(yes) Paris / Berlin / Flour |
| --- | ---: | --- |
| F16 | 235.9 ms | `1.00 / 0.00 / 0.00` |
| Q8_0 | **45.8 ms** | `0.9978 / 0.00075 / 0.0000085` |

## Windows (Krackan XDNA2, 2026-12-25)

Four documents, three short and one of about 550 tokens, over `/v1/reranking`, best of
three: 3,058 ms before, **1,305 ms** now. The ranking is the same.

## Windows, one batch per request (Krackan XDNA2, 2026-12-25)

All documents of a request run as one NPU batch, and the prompt start they
share is computed once.
Through `/v1/reranking` (HTTP and tokenizer included), short documents, best of five:

| Documents | Before | Now |
| ---: | ---: | ---: |
| 1 | 133 ms | **73 ms** |
| 2 | 276 ms | **72 ms** |
| 10 | 1,273 ms | **196 ms** |

Largest score difference to FP32: 0.0007, alone and batched.

## Correctness

| Check | Result |
| --- | --- |
| `.55` NPU `/v1/reranking` smoke (3 docs) | PASS |
| Windows NPU `/v1/reranking` smoke (`pooling_type=4` fix) | PASS |
| GPU batch-path ranking after unified-attention fixes (2026-12-15) | PASS — Paris `0.9973` vs Berlin `0.00087`, bit-stable |

## Linux re-measured (`.55` Strix Halo, 2026-12-25)

3 documents: **54 ms** (Q8 and F16); 271 ms on 2026-12-20.
