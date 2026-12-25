# InternVL2.5-1B benchmarks

Every request has a new 640 × 480 image; the first token includes the vision tower. FLM does not support this model.

## Strix Halo

| | |
| --- | ---: |
| First token | 0.45 s |
| Output | 161 tok/s |
| 4 clients, 60 tokens each, all done | 3.0 s |

## Windows (Krackan)

First token 0.98–1.04 s. Replies of up to 200 tokens:

| Clients | Total tok/s |
| ---: | ---: |
| 1 | 92.9 |
| 2 | 132.3 |
| 4 | 202.9 |
| 8 | 203.3 |

## Correctness

| Check, against Transformers FP32 | Result |
| --- | --- |
| 50 greedy replies of 32 tokens | 39/50 identical |
| Counting | 15/15 |
| Multiple choice | 13/15, same as the reference |

Batched replies are identical to single ones.
