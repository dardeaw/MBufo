# LFM3-VL-2B benchmarks

Every request has a new 640 × 480 image; the first token includes the vision tower. FLM does not support this model.

## Strix Halo

| | |
| --- | ---: |
| First token | 1.06 s |
| Output | 56.5 tok/s |
| 4 clients, 60 tokens each, all done | 6.1 s |

GPU:

| Weights | Prefill, 512 tokens | Decode, 128 tokens |
| --- | ---: | ---: |
| `Q8_0` | 4,808–5,159 tok/s | 82.8–85.5 tok/s |
| `BF16` | 3,526 tok/s | 36.0 tok/s |

## Windows (Krackan)

First token 1.80–1.92 s. Replies of up to 200 tokens:

| Clients | Total tok/s |
| ---: | ---: |
| 1 | 27.7 |
| 2 | 45.6 |
| 4 | 73.9 |
| 8 | 72.2 |

## Correctness

| Check | Result |
| --- | --- |
| Projector features against Transformers FP32 | cosine 0.9994 |
| GPU vision tower against Transformers | cosine 0.999999 |
| Invoice number, direct question | 12/12 |

Batched replies are identical to single ones.
