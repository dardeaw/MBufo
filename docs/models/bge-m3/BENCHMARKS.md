# BGE-M3 benchmarks (NPU)

`/v1/embeddings`, Q8, 1024 dimensions. FLM does not support this model.

## Strix Halo

| Request | Time |
| --- | ---: |
| 3 texts, Q8 | 36 ms |
| 3 texts, Q4 | 37 ms |

## Windows (Krackan)

| Request | Time |
| --- | ---: |
| 10 texts | 133 ms |
| 1 text of about 400 words | 265 ms |

One text, runtime only:

| Tokens | Time |
| ---: | ---: |
| 61 | 48 ms |
| 130 | 68 ms |
| 256 | 100 ms |
| 512 | 234 ms |
| 1,024 | 612 ms |
| 2,100 | 3.5 s |

## Correctness

Against FP32 on real sentences, alone and batched: cosine 0.9993 or better.
