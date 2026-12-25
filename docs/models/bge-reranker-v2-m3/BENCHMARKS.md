# BGE-Reranker-v2-M3 benchmarks (NPU)

`/v1/reranking`, short documents. FLM does not support this model.

| Strix Halo | Time |
| --- | ---: |
| 3 documents, Q8 | 51 ms |
| 3 documents, Q4 | 40 ms |

| Windows (Krackan), Q8 | Time |
| --- | ---: |
| 1 document | 53 ms |
| 2 documents | 61 ms |
| 10 documents | 155 ms |

## Correctness

Pass: the ranking is the same alone and batched.
