# Qwen3-VL-2B benchmarks

Every request has a new 640 × 480 image; the first token includes the vision tower. FLM does not support this model.

## Strix Halo

| | |
| --- | ---: |
| First token | 0.53 s |
| Output | 51.5 tok/s |
| 4 clients, total | 81 tok/s |

## Windows (Krackan)

First token 0.95–1.02 s. Replies of up to 200 tokens:

| Clients | Total tok/s |
| ---: | ---: |
| 1 | 30.4 |
| 2 | 33.5 |
| 4 | 62.9 |
| 8 | 65.5 |

## Correctness

| Check, against Transformers FP32 | Result |
| --- | --- |
| 50 greedy replies of 32 tokens | 50/50 identical |
| Counting | 15/15 |
| Multiple choice | 12/15, same as the reference |
