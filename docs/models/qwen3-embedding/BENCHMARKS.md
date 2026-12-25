# Qwen3-Embedding 0.6B benchmarks (NPU)

`/v1/embeddings`, Q8, 1024 dimensions. FLM does not support this model.

## Strix Halo

| Request | Time |
| --- | ---: |
| 3 texts | 48 ms |

## Windows (Krackan)

| Request | Time |
| --- | ---: |
| 1 text | 62 ms |
| 10 texts | 175 ms |
| 1 text of about 400 words | 270 ms |

One text, runtime only:

| Tokens | Time |
| ---: | ---: |
| 61 | 64 ms |
| 130 | 85 ms |
| 256 | 129 ms |
| 512 | 279 ms |
| 1,024 | 689 ms |

## Correctness

Against FP32 on real sentences, alone and batched: cosine 0.9992 or better.
