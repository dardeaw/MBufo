# Qwen3-Reranker 0.6B benchmarks

`/v1/reranking`, short documents. FLM does not support this model.

## NPU

| Strix Halo | Time |
| --- | ---: |
| 3 documents, Q8 or F16 | 54 ms |

| Windows (Krackan), Q8 | Time |
| --- | ---: |
| 1 document | 73 ms |
| 2 documents | 72 ms |
| 10 documents | 196 ms |

## GPU (HIP, `gfx1151`)

3 pairs of 257 tokens:

| Weights | Time |
| --- | ---: |
| F16 | 235.9 ms |
| Q8_0 | 45.8 ms |

## Correctness

Largest score difference to FP32: 0.0007, alone and batched.
