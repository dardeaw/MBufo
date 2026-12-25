# GOT-OCR2 benchmarks

Every request has a new 640 × 480 image; the first token includes the vision tower. FLM does not support this model.

## Strix Halo

| | |
| --- | ---: |
| First token | 0.79 s |
| Output | 155 tok/s |
| 4 clients, all done | 3.8 s |

## Windows (Krackan)

First token 1.57–1.73 s. Pages of 25 tokens:

| Clients | Total tok/s |
| ---: | ---: |
| 1 | 76.7 |
| 2 | 80.0 |
| 4 | 85.4 |
| 8 | 88.6 |

## Correctness

| Check, against Transformers FP32 | Result |
| --- | --- |
| 10 pages of up to 600 tokens | 8/10 identical |
| Character error rate | 8.98% (reference 9.10%) |

Batched replies are identical to single ones.
