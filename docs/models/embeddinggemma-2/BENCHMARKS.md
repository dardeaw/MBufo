# EmbeddingGemma 2 benchmarks (NPU)

`/v1/embeddings`, Q8, 768 dimensions.

## Strix Halo

FLM serves `embed-gemma:300m`.

| | MBufo | FLM v1.0.16 | vs FLM |
| --- | ---: | ---: | ---: |
| One text, 25–34 tokens | **21 ms** | 168 ms | 8x |
| One text, about 225 tokens | **91–92 ms** | 222 ms | 2.4x |
| 10 texts | **159–164 ms** | 1,729 ms | 10.7x |
| 16 clients, finished requests/s | **69–75** | 6 | 12x |
| 16 clients, refused of 64 | **0** | 24 | |

## Windows (Krackan)

| Request | Time |
| --- | ---: |
| 1 text | 39 ms |
| 10 texts | 246 ms |
| 1 text of about 400 words | 329 ms |

## Correctness

| Check | Result |
| --- | --- |
| NPU Q8 against FP32, 16 sentences | Cosine 0.9993 or better |
| GPU GGUF against PyTorch FP32, 6 texts | Cosine 1.000000 |
